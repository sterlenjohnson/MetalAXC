// Container-style CPU budgeting & dynamic thermal/context governor.
// See cpu_budget.h for environment variables and API.

#include "cpu_budget.h"

#include <ctype.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <time.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#endif

#define SG_CPU_MAX_POOL 16u

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static double mono_s(void) {
    return (double)mono_ns() * 1e-9;
}

static void sleep_s(double sec) {
    if (!(sec > 0.0)) return;
    if (sec > 0.5) sec = 0.5;
    struct timespec ts;
    ts.tv_sec = (time_t)sec;
    ts.tv_nsec = (long)((sec - (double)ts.tv_sec) * 1e9);
    if (ts.tv_nsec < 0) ts.tv_nsec = 0;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    nanosleep(&ts, NULL);
}

// Exact total CPU time (user + system) across all live + terminated threads in this process.
double sg_cpu_process_time_s(void) {
    double total = 0.0;
    task_thread_times_info_data_t live;
    mach_msg_type_number_t count = TASK_THREAD_TIMES_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_THREAD_TIMES_INFO, (task_info_t)&live, &count) == KERN_SUCCESS) {
        total += (double)live.user_time.seconds + (double)live.user_time.microseconds * 1e-6;
        total += (double)live.system_time.seconds + (double)live.system_time.microseconds * 1e-6;
    }
    mach_task_basic_info_data_t basic;
    count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&basic, &count) == KERN_SUCCESS) {
        total += (double)basic.user_time.seconds + (double)basic.user_time.microseconds * 1e-6;
        total += (double)basic.system_time.seconds + (double)basic.system_time.microseconds * 1e-6;
    }
    return total;
}

static int read_xcpm(const char *name) {
    int v = 0;
    size_t n = sizeof(v);
    return sysctlbyname(name, &v, &n, NULL, 0) == 0 && n == sizeof(v) ? v : -1;
}

static int read_gpu_temp_c(void) {
#ifdef __APPLE__
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) {
        return -1;
    }
    int best = -1;
    io_object_t svc;
    while ((svc = IOIteratorNext(it)) != 0) {
        CFTypeRef stats = IORegistryEntryCreateCFProperty(svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (stats != NULL && CFGetTypeID(stats) == CFDictionaryGetTypeID()) {
            CFTypeRef tv = CFDictionaryGetValue((CFDictionaryRef)stats, CFSTR("Temperature(C)"));
            if (tv != NULL && CFGetTypeID(tv) == CFNumberGetTypeID()) {
                int c = 0;
                if (CFNumberGetValue((CFNumberRef)tv, kCFNumberIntType, &c) && c > best) best = c;
            }
        }
        if (stats != NULL) CFRelease(stats);
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return best;
#else
    return -1;
#endif
}

// ---- Spec parsing ----------------------------------------------------------

bool sg_cpu_parse_spec(const char *spec, sg_cpu_target *out) {
    if (out != NULL) *out = (sg_cpu_target){ 0 };
    if (spec == NULL || out == NULL) return false;
    while (isspace((unsigned char)*spec)) spec++;
    if (*spec == '\0') return false;
    if (strcmp(spec, "0") == 0 || strcmp(spec, "off") == 0 || strcmp(spec, "none") == 0) {
        out->active = false;
        return true;
    }
    const char *at = strchr(spec, '@');
    if (at != NULL) {
        char *end1 = NULL;
        errno = 0;
        const unsigned long t = strtoul(spec, &end1, 10);
        if (errno == ERANGE || end1 == spec || end1 != at || t < 1 || t > SG_CPU_MAX_POOL) return false;
        char *end2 = NULL;
        errno = 0;
        const double pct = strtod(at + 1, &end2);
        if (errno == ERANGE || end2 == at + 1 || !isfinite(pct)) return false;
        const bool has_pct = (*end2 == '%');
        if (has_pct) end2++;
        while (isspace((unsigned char)*end2)) end2++;
        if (*end2 != '\0') return false;
        // Accept 0.01..1.0 (fraction) or 1%..100% / 1.01..100 (percent)
        const double duty = has_pct ? (pct / 100.0) : (pct > 1.0 ? pct / 100.0 : pct);
        if (duty < 0.01 - 1e-9 || duty > 1.0 + 1e-9) return false;
        out->active = true;
        out->threads = (uint32_t)t;
        out->duty = duty > 1.0 ? 1.0 : duty < 0.01 ? 0.01 : duty;
        out->eff_cpus = (double)t * out->duty;
        return true;
    }
    char *end = NULL;
    errno = 0;
    const double eff = strtod(spec, &end);
    if (errno == ERANGE || end == spec || !isfinite(eff)) return false;
    while (isspace((unsigned char)*end)) end++;
    if (*end != '\0') return false;
    if (eff < 0.0) return false;
    if (eff == 0.0) {
        out->active = false;
        return true;
    }
    if (eff < 0.01 - 1e-9 || eff > (double)SG_CPU_MAX_POOL + 1e-9) return false;
    const double eff_c = eff < 0.01 ? 0.01 : eff > (double)SG_CPU_MAX_POOL ? (double)SG_CPU_MAX_POOL : eff;
    uint32_t thr = (uint32_t)ceil(eff_c - 1e-9);
    if (thr < 1) thr = 1;
    if (thr > SG_CPU_MAX_POOL) thr = SG_CPU_MAX_POOL;
    double duty = eff_c / (double)thr;
    if (duty > 1.0) duty = 1.0;
    if (duty < 0.01) duty = 0.01;
    out->active = true;
    out->threads = thr;
    out->duty = duty;
    out->eff_cpus = eff_c;
    return true;
}

bool sg_cpu_parse_range(const char *spec, double *lo_out, double *hi_out) {
    if (lo_out != NULL) *lo_out = 0.0;
    if (hi_out != NULL) *hi_out = 0.0;
    if (spec == NULL || lo_out == NULL || hi_out == NULL) return false;
    while (isspace((unsigned char)*spec)) spec++;
    if (*spec == '\0') return false;

    // Shorthand band syntax: "7.x", "7.*", or "7.dyn" -> [7.01, 7.99] (for 0..15).
    const char *dot = strchr(spec, '.');
    if (dot != NULL && (strcmp(dot, ".x") == 0 || strcmp(dot, ".*") == 0 || strcmp(dot, ".dyn") == 0)) {
        char *end = NULL;
        errno = 0;
        const unsigned long base = strtoul(spec, &end, 10);
        if (errno == ERANGE || end == spec || end != dot || base >= SG_CPU_MAX_POOL) return false;
        *lo_out = (double)base + 0.01;
        *hi_out = (double)base + 0.99;
        return true;
    }

    // Explicit range syntax: "7.01-7.99" or "7.01..7.99".
    const char *sep = strstr(spec, "..");
    size_t sep_len = 2;
    if (sep == NULL) {
        sep = strchr(spec + 1, '-');   // skip leading sign if any
        sep_len = 1;
    }
    if (sep == NULL) return false;

    char *end1 = NULL, *end2 = NULL;
    errno = 0;
    const double lo = strtod(spec, &end1);
    if (errno == ERANGE || end1 == spec || end1 != sep || !isfinite(lo)) return false;
    errno = 0;
    const double hi = strtod(sep + sep_len, &end2);
    if (errno == ERANGE || end2 == sep + sep_len || !isfinite(hi)) return false;
    while (isspace((unsigned char)*end2)) end2++;
    if (*end2 != '\0') return false;
    if (lo < 0.01 - 1e-9 || hi > (double)SG_CPU_MAX_POOL + 1e-9 || !(lo < hi - 1e-9)) return false;
    *lo_out = lo < 0.01 ? 0.01 : lo;
    *hi_out = hi > (double)SG_CPU_MAX_POOL ? (double)SG_CPU_MAX_POOL : hi;
    return true;
}

// ---- Dynamic policy (pure function) ----------------------------------------

static double lerp(double a, double b, double t) {
    if (t <= 0.0) return a;
    if (t >= 1.0) return b;
    return a + (b - a) * t;
}

static double clamp01(double x) {
    return x < 0.0 ? 0.0 : x > 1.0 ? 1.0 : x;
}

// Quantize to 0.01 resolution while keeping the fractional part strictly on the
// .01..99 scale (never landing on an exact .00 integer, so CFS headroom stays active).
static double snap_frac_01_99(double eff, uint32_t max_t) {
    const int hi = (int)max_t * 100 - 1;   // e.g. 1599 -> 15.99t on 16t hardware
    int q = (int)llround(eff * 100.0);
    if (q < 1) q = 1;
    if (q > hi) q = hi;
    if (q % 100 == 0) {
        // Nudge off exact integers onto .99 (or .01 if at 0), preserving fractional headroom.
        q = (q >= 100) ? (q - 1) : 1;
    }
    return (double)q / 100.0;
}

static double context_scale_prefill(uint32_t ctx) {
    // Log2 ramp: 1.0 at <=2k, ~0.91 at 4k, ~0.73 at 16k, 0.55 at >=64k
    if (ctx <= 2048u) return 1.0;
    if (ctx >= 65536u) return 0.55;
    const double t = (log2((double)ctx) - 11.0) / 5.0;   // 2^11=2048 .. 2^16=65536
    return lerp(1.0, 0.55, clamp01(t));
}

static double context_base_decode(uint32_t ctx, double cap) {
    double base;
    if (ctx <= 4096u) base = 3.5;
    else if (ctx <= 32768u) base = lerp(3.5, 2.0, (double)(ctx - 4096u) / (32768.0 - 4096.0));
    else if (ctx <= 65536u) base = lerp(2.0, 1.25, (double)(ctx - 32768u) / 32768.0);
    else base = 1.25;
    return base > cap ? cap : base;
}

static double raw_thermal_pressure(int gpu_c, int xcpm_cpu, int xcpm_gpu) {
    const int xcpm = xcpm_cpu > xcpm_gpu ? xcpm_cpu : xcpm_gpu;
    const bool have_gpu  = gpu_c >= 0;
    const bool have_xcpm = xcpm >= 0;
    const double p_gpu  = have_gpu  ? clamp01(((double)gpu_c - 65.0) / (84.0 - 65.0)) : 0.0;
    const double p_xcpm = have_xcpm ? clamp01(((double)xcpm  - 95.0) / (150.0 - 95.0)) : 0.0;
    if (have_gpu && have_xcpm) return 0.65 * p_gpu + 0.35 * p_xcpm;
    if (have_gpu)  return p_gpu;
    if (have_xcpm) return p_xcpm;
    return 0.0;
}

void sg_cpu_dynamic_compute(const sg_cpu_dyn_in *in, sg_cpu_dyn_state *st, sg_cpu_target *out) {
    if (in == NULL || st == NULL || out == NULL) return;
    const double raw_p = raw_thermal_pressure(in->gpu_temp_c, in->xcpm_cpu, in->xcpm_gpu);
    if (!st->initialized) {
        st->pressure = raw_p;
        st->last_now_s = in->now_s;
        st->initialized = true;
    } else {
        double dt = in->now_s - st->last_now_s;
        if (dt < 0.0) dt = 0.0;
        st->last_now_s = in->now_s;
        if (raw_p > st->pressure) {
            // Fast attack on heating (~2s time constant, min step 0.5 when dt >= 0.5s).
            const double alpha = dt > 0.0 ? 1.0 - exp(-dt / 2.0) : 0.5;
            st->pressure += (raw_p - st->pressure) * (alpha < 0.35 && dt >= 0.5 ? 0.35 : alpha);
        } else if (raw_p < st->pressure) {
            // Slow release on cooling (~18s time constant) to prevent clock sawtoothing.
            const double alpha = dt > 0.0 ? 1.0 - exp(-dt / 18.0) : 0.0;
            st->pressure += (raw_p - st->pressure) * alpha;
        }
        st->pressure = clamp01(st->pressure);
    }
    st->band = st->pressure >= 0.80 ? 3 : st->pressure >= 0.55 ? 2 : st->pressure >= 0.25 ? 1 : 0;

    uint32_t max_t = in->max_threads ? in->max_threads : SG_CPU_MAX_POOL;
    if (max_t > SG_CPU_MAX_POOL) max_t = SG_CPU_MAX_POOL;
    // Dynamic .01..99 fractional scale: start at max_t - 0.01 (e.g. 15.99t on 16t)
    // and glide continuously down in 0.01 steps without landing on whole integers.
    const double peak = (double)max_t - 0.01;
    double min_c = in->min_cpus > 0.0 ? in->min_cpus : 0.50;
    if (min_c < 0.01) min_c = 0.01;
    if (min_c > peak) min_c = peak;

    double eff = peak;
    const bool has_band = (in->range_hi > in->range_lo + 1e-9) && (in->range_lo >= 0.01 - 1e-9);
    if (has_band) {
        // Explicit dynamic fractional band (e.g. 7.01..7.99): glide smoothly from hi (cool/short)
        // to lo (hot/long) across combined thermal (70%) + context (30%) pressure.
        const double lo = in->range_lo < 0.01 ? 0.01 : in->range_lo;
        const double hi = in->range_hi > peak ? peak : in->range_hi;
        const double ctx_p = in->active_ctx <= 2048u ? 0.0 :
                             in->active_ctx >= 65536u ? 1.0 :
                             clamp01((log2((double)in->active_ctx) - 11.0) / 5.0);
        const double u = clamp01(0.70 * st->pressure + 0.30 * ctx_p);
        eff = hi > lo ? lerp(hi, lo, u) : lo;
        eff = snap_frac_01_99(eff, max_t);
        if (eff < lo) eff = snap_frac_01_99(lo, max_t);
        if (eff > hi) eff = snap_frac_01_99(hi, max_t);
    } else {
        if (in->phase == SG_CPU_PHASE_LOAD) {
            const double load_floor = peak < 4.50 ? peak : 4.50;
            eff = lerp(peak, load_floor, st->pressure);
        } else if (in->phase == SG_CPU_PHASE_PREFILL) {
            const double ctx_s   = context_scale_prefill(in->active_ctx);
            const double therm_s = lerp(1.0, 0.25, st->pressure);
            const double floor_base = peak >= 8.0 ? 2.99 : (peak < 1.99 ? peak : 1.99);
            const double p_floor = floor_base > min_c ? floor_base : min_c;
            eff = peak * ctx_s * therm_s;
            if (eff < p_floor) eff = p_floor;
        } else {
            const double base    = context_base_decode(in->active_ctx, peak);
            const double therm_s = lerp(1.0, 0.40, st->pressure);
            eff = base * therm_s;
            if (eff < min_c) eff = min_c;
        }
        if (eff < min_c) eff = min_c;
        eff = snap_frac_01_99(eff, max_t);
    }

    out->active = true;
    out->eff_cpus = eff;
    if (has_band && (in->range_hi - in->range_lo) <= 1.0 + 1e-6 && in->style != SG_CPU_STYLE_DUTY) {
        // Single-band .01..99 glide (e.g. 7.01..7.99): hold constant ceil(eff) workers (8w)
        // so worker count never thrashes while fractional duty slides smoothly.
        uint32_t thr = (uint32_t)ceil(eff - 1e-9);
        if (thr < 1u) thr = 1u;
        if (thr > max_t) thr = max_t;
        out->threads = thr;
        out->duty = eff / (double)thr;
        if (out->duty < 0.01) out->duty = 0.01;
        if (out->duty > 0.9999) out->duty = 0.9999;
        out->eff_cpus = (double)out->threads * out->duty;
    } else if (in->style == SG_CPU_STYLE_DUTY) {
        out->threads = max_t;
        out->duty = eff / (double)max_t;
        if (out->duty < 0.01) out->duty = 0.01;
        if (out->duty > 0.9999) out->duty = 0.9999;
        out->eff_cpus = (double)out->threads * out->duty;
    } else if (in->style == SG_CPU_STYLE_HYBRID) {
        // Hybrid: keep wider burst concurrency (16->8w on prefill, 4->2w on decode, 1w when eff < 0.50)
        // while modulating fractional eff_cpus on the .01..99 scale.
        uint32_t thr;
        if (in->phase == SG_CPU_PHASE_DECODE) {
            if (eff < 0.50) {
                thr = 1u;
            } else {
                uint32_t d_hi = max_t < 4u ? max_t : 4u;
                uint32_t d_lo = max_t < 2u ? max_t : 2u;
                thr = (uint32_t)lround(lerp((double)d_hi, (double)d_lo, st->pressure));
            }
        } else {
            uint32_t p_lo = max_t >= 8u ? 8u : max_t;
            thr = (uint32_t)lround(lerp((double)max_t, (double)p_lo, st->pressure));
        }
        const uint32_t min_thr = (uint32_t)ceil(eff - 1e-9);
        if (thr < min_thr) thr = min_thr;
        if (thr < 1u) thr = 1u;
        if (thr > max_t) thr = max_t;
        out->threads = thr;
        out->duty = eff / (double)thr;
        if (out->duty < 0.01) out->duty = 0.01;
        if (out->duty > 0.9999) out->duty = 0.9999;
        out->eff_cpus = (double)out->threads * out->duty;
    } else {
        uint32_t thr = (uint32_t)ceil(eff - 1e-9);
        if (thr < 1) thr = 1;
        if (thr > max_t) thr = max_t;
        out->threads = thr;
        out->duty = eff / (double)thr;
        if (out->duty < 0.01) out->duty = 0.01;
        if (out->duty > 0.9999) out->duty = 0.9999;
        out->eff_cpus = (double)out->threads * out->duty;
    }
}

// ---- Runtime state & bounded pthread pool ----------------------------------

typedef struct {
    bool   active;
    double lo;
    double hi;
} sg_cpu_range;

typedef struct {
    // Configuration
    bool          inited;
    bool          enabled;
    bool          dynamic;
    bool          has_range;
    sg_cpu_style  dyn_style;
    uint32_t      max_threads;
    double        min_cpus;
    double        period_s;
    double        breath_max;   // opt-in GPU tile breath cap (0 = off)
    bool          decode_utility_qos;
    bool          trace;
    sg_cpu_target fixed[3];     // LOAD, PREFILL, DECODE
    sg_cpu_range  range[3];     // optional per-phase dynamic fractional band (e.g. 7.01..7.99)

    // Phase & sensors (cur_phase and active_ctx are lock-free atomics for zero-overhead set_phase)
    pthread_mutex_t      ctrl_mu;
    atomic_int           cur_phase;
    atomic_uint_fast32_t active_ctx;
    double               last_sensor_s;
    int                  gpu_temp_c;
    int                  xcpm_cpu;
    int                  xcpm_gpu;
    sg_cpu_dyn_state     dyn_st;
    atomic_bool          sensor_busy;
    atomic_uint_fast64_t next_sensor_ns;
    atomic_uint_fast64_t next_dyn_ns[3];
    atomic_uint_fast32_t cached_ctx[3];
    atomic_uint_fast64_t cached_tgt[3];   // bit-packed sg_cpu_target for lock-free reads

    // CFS-like process-wide CPU quota window with 1-period burst credit (lock-free fast path via atomics)
    pthread_mutex_t  quota_mu;
    double           win_wall_s;
    double           win_cpu_s;
    double           credit_cpu_s;
    double           pause_until_s;
    double           trace_wall_s;
    double           trace_cpu_s;
    _Alignas(64) atomic_uint_fast64_t pause_until_ns;
    atomic_uint_fast64_t next_quota_ns;

    // Persistent worker pool (per-worker condvars avoid thundering herd on 1-2 worker decode)
    _Alignas(64) pthread_mutex_t pool_mu;
    pthread_cond_t  worker_cv[SG_CPU_MAX_POOL];
    pthread_cond_t  done_cv;
    pthread_t       workers[SG_CPU_MAX_POOL];
    uint32_t        n_spawned;
    uint64_t        job_gen;
    sg_cpu_fn       job_fn;
    void           *job_ctx;
    size_t          job_count;
    uint32_t        job_workers;     // number of pool workers woken for current job
    sg_cpu_phase    job_phase;
    sg_cpu_target   job_target;
    bool            job_utility_qos;
    bool            pool_busy;       // re-entrancy guard (falls back to caller/GCD if nested)
    _Alignas(64) atomic_size_t        job_next;
    _Alignas(64) atomic_uint_fast32_t job_done;
} cpu_budget_mgr;

static cpu_budget_mgr G;
static pthread_once_t G_once = PTHREAD_ONCE_INIT;

static void init_once(void) {
    pthread_mutex_init(&G.ctrl_mu, NULL);
    pthread_mutex_init(&G.quota_mu, NULL);
    pthread_mutex_init(&G.pool_mu, NULL);
    for (uint32_t i = 0; i < SG_CPU_MAX_POOL; i++) pthread_cond_init(&G.worker_cv[i], NULL);
    pthread_cond_init(&G.done_cv, NULL);

    int ncpu = read_xcpm("hw.logicalcpu");
    G.max_threads = (ncpu >= 1 && ncpu <= (int)SG_CPU_MAX_POOL) ? (uint32_t)ncpu : SG_CPU_MAX_POOL;
    G.min_cpus = 0.50;
    G.period_s = 0.020;   // 20 ms CFS-style window
    G.gpu_temp_c = -1;
    G.xcpm_cpu = -1;
    G.xcpm_gpu = -1;
    G.decode_utility_qos = false;
    G.breath_max = 0.0;

    const char *v;
    if ((v = getenv("SG_CPU_MAX_THREADS")) != NULL) {
        int m = atoi(v);
        if (m >= 1 && m <= (int)SG_CPU_MAX_POOL) G.max_threads = (uint32_t)m;
    }
    if ((v = getenv("SG_CPU_MIN_THREADS")) != NULL) {
        double m = atof(v);
        if (isfinite(m) && m >= 0.01 && m <= (double)SG_CPU_MAX_POOL) G.min_cpus = m;
    }
    if ((v = getenv("SG_CPU_PERIOD_MS")) != NULL) {
        double ms = atof(v);
        if (isfinite(ms) && ms >= 5.0 && ms <= 200.0) G.period_s = ms * 1e-3;
    }
    if ((v = getenv("SG_CPU_BREATH")) != NULL && *v != '\0') {
        if (strcmp(v, "on") == 0 || strcmp(v, "1") == 0) {
            G.breath_max = 0.15;
        } else if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) {
            G.breath_max = 0.0;
        } else {
            double b = atof(v);
            if (isfinite(b) && b > 0.0 && b <= 0.5) G.breath_max = b;
        }
    }
    if ((v = getenv("SG_CPU_DECODE_QOS")) != NULL) {
        if (strcmp(v, "utility") == 0) G.decode_utility_qos = true;
        else if (strcmp(v, "default") == 0) G.decode_utility_qos = false;
    }
    if ((v = getenv("SG_CPU_TRACE")) != NULL && atoi(v) != 0) {
        G.trace = true;
    }
    G.dyn_style = SG_CPU_STYLE_HYBRID;
    if ((v = getenv("SG_CPU_DYNAMIC_STYLE")) != NULL) {
        if (strcmp(v, "duty") == 0) G.dyn_style = SG_CPU_STYLE_DUTY;
        else if (strcmp(v, "threads") == 0) G.dyn_style = SG_CPU_STYLE_THREADS;
        else if (strcmp(v, "hybrid") == 0) G.dyn_style = SG_CPU_STYLE_HYBRID;
    }
    if ((v = getenv("SG_CPU_MODE")) != NULL) {
        if (strcmp(v, "dynamic") == 0) {
            G.dynamic = true;
            G.enabled = true;
        } else if (strcmp(v, "fixed") == 0) {
            G.enabled = true;
        }
    }
    const char *env_names[3] = { "SG_CPU_LOAD", "SG_CPU_PREFILL", "SG_CPU_DECODE" };
    for (int i = 0; i < 3; i++) {
        v = getenv(env_names[i]);
        if (v != NULL && *v != '\0') {
            double lo = 0.0, hi = 0.0;
            if (sg_cpu_parse_range(v, &lo, &hi)) {
                G.range[i] = (sg_cpu_range){ .active = true, .lo = lo, .hi = hi };
                G.has_range = true;
                G.enabled = true;
            } else if (!sg_cpu_parse_spec(v, &G.fixed[i])) {
                fprintf(stderr, "cpu_budget: ignoring invalid %s=%s (use e.g. 4.5, 8@50, 7.01-7.99, or 7.x)\n", env_names[i], v);
            } else if (G.fixed[i].active) {
                G.enabled = true;
            }
        }
    }
    // Convenience: SG_CPU_THREADS (+ optional SG_CPU_DUTY) applies to prefill & decode if per-phase unset.
    const char *vt = getenv("SG_CPU_THREADS"), *vd = getenv("SG_CPU_DUTY");
    if (vt != NULL && *vt != '\0') {
        double lo = 0.0, hi = 0.0;
        if ((vd == NULL || *vd == '\0') && sg_cpu_parse_range(vt, &lo, &hi)) {
            if (!G.fixed[SG_CPU_PHASE_PREFILL].active && !G.range[SG_CPU_PHASE_PREFILL].active)
                G.range[SG_CPU_PHASE_PREFILL] = (sg_cpu_range){ .active = true, .lo = lo, .hi = hi };
            if (!G.fixed[SG_CPU_PHASE_DECODE].active && !G.range[SG_CPU_PHASE_DECODE].active)
                G.range[SG_CPU_PHASE_DECODE] = (sg_cpu_range){ .active = true, .lo = lo, .hi = hi };
            G.has_range = true;
            G.enabled = true;
        } else {
            char buf[64];
            if (vd != NULL && *vd != '\0') snprintf(buf, sizeof(buf), "%s@%s", vt, vd);
            else snprintf(buf, sizeof(buf), "%s", vt);
            sg_cpu_target tmp;
            if (sg_cpu_parse_spec(buf, &tmp) && tmp.active) {
                if (!G.fixed[SG_CPU_PHASE_PREFILL].active && !G.range[SG_CPU_PHASE_PREFILL].active)
                    G.fixed[SG_CPU_PHASE_PREFILL] = tmp;
                if (!G.fixed[SG_CPU_PHASE_DECODE].active && !G.range[SG_CPU_PHASE_DECODE].active)
                    G.fixed[SG_CPU_PHASE_DECODE] = tmp;
                G.enabled = true;
            }
        }
    }

    const double now = mono_s(), cpu = sg_cpu_process_time_s();
    G.win_wall_s = now;
    G.win_cpu_s = cpu;
    G.trace_wall_s = now;
    G.trace_cpu_s = cpu;
    G.inited = true;

    if (G.enabled && G.trace) {
        const char *st_name = G.dyn_style == SG_CPU_STYLE_DUTY ? "duty" :
                              G.dyn_style == SG_CPU_STYLE_HYBRID ? "hybrid" : "threads";
        fprintf(stderr, "cpu_budget: enabled (mode=%s, style=%s, max_t=%u, period=%.0fms, breath=%.0f%%)\n",
                G.dynamic ? "dynamic" : "fixed", st_name, G.max_threads, G.period_s * 1e3, G.breath_max * 100.0);
    }
}

static void ensure_init(void) {
    pthread_once(&G_once, init_once);
}

bool sg_cpu_enabled(void) {
    ensure_init();
    return G.enabled;
}

static inline uint64_t pack_target(const sg_cpu_target *t) {
    const uint64_t act = t->active ? 1ull : 0ull;
    const uint64_t thr = (uint64_t)(t->threads & 0x3Fu);
    const uint64_t d   = (uint64_t)llround(clamp01(t->duty) * 1e6);
    const uint64_t e   = (uint64_t)llround((t->eff_cpus < 0.0 ? 0.0 : t->eff_cpus > 32.0 ? 32.0 : t->eff_cpus) * 1e6);
    return act | (thr << 1) | ((d & 0x1FFFFFull) << 7) | ((e & 0x3FFFFFFull) << 28);
}

static inline sg_cpu_target unpack_target(uint64_t p) {
    sg_cpu_target t;
    t.active   = (p & 1ull) != 0;
    t.threads  = (uint32_t)((p >> 1) & 0x3Fu);
    t.duty     = (double)((p >> 7) & 0x1FFFFFull) * 1e-6;
    t.eff_cpus = (double)((p >> 28) & 0x3FFFFFFull) * 1e-6;
    return t;
}

// Polls IOKit/sysctl outside ctrl_mu so concurrent callers never stall on kernel/IOKit locks.
static void maybe_refresh_sensors(uint64_t now_ns) {
    if (now_ns < atomic_load_explicit(&G.next_sensor_ns, memory_order_relaxed)) return;
    if (atomic_exchange_explicit(&G.sensor_busy, true, memory_order_acq_rel)) return;
    if (now_ns >= atomic_load_explicit(&G.next_sensor_ns, memory_order_relaxed)) {
        const int xc = read_xcpm("machdep.xcpm.cpu_thermal_level");
        const int xg = read_xcpm("machdep.xcpm.gpu_thermal_level");
        const int gt = read_gpu_temp_c();
        const uint64_t done_ns = mono_ns();
        pthread_mutex_lock(&G.ctrl_mu);
        G.xcpm_cpu = xc;
        G.xcpm_gpu = xg;
        G.gpu_temp_c = gt;
        G.last_sensor_s = (double)done_ns * 1e-9;
        pthread_mutex_unlock(&G.ctrl_mu);
        atomic_store_explicit(&G.next_sensor_ns, done_ns + 500000000ull, memory_order_release);
    }
    atomic_store_explicit(&G.sensor_busy, false, memory_order_release);
}

void sg_cpu_set_phase(sg_cpu_phase phase, uint32_t active_ctx, uint32_t tile_tokens) {
    (void)tile_tokens;
    ensure_init();
    if (!G.enabled) return;
    // Lock-free atomic update only: never run IOKit/sysctl sensor reads on the Metal
    // command-encoder hot path (sensors refresh lazily inside sg_cpu_current_target).
    atomic_store_explicit(&G.cur_phase, (int)phase, memory_order_relaxed);
    if (active_ctx > 0) atomic_store_explicit(&G.active_ctx, active_ctx, memory_order_relaxed);
}

sg_cpu_target sg_cpu_current_target(sg_cpu_phase phase) {
    ensure_init();
    if (!G.enabled) return (sg_cpu_target){ 0 };
    if (phase < 0 || phase > SG_CPU_PHASE_DECODE) phase = SG_CPU_PHASE_PREFILL;
    // Explicit per-phase fixed override wins over dynamic when set.
    if (G.fixed[phase].active) return G.fixed[phase];
    if (!G.dynamic && !G.range[phase].active) return (sg_cpu_target){ 0 };

    const uint64_t now_ns = mono_ns();
    const uint32_t ctx = atomic_load_explicit(&G.active_ctx, memory_order_relaxed);
    if (now_ns < atomic_load_explicit(&G.next_dyn_ns[phase], memory_order_acquire) &&
        ctx == atomic_load_explicit(&G.cached_ctx[phase], memory_order_relaxed)) {
        return unpack_target(atomic_load_explicit(&G.cached_tgt[phase], memory_order_acquire));
    }

    maybe_refresh_sensors(now_ns);
    pthread_mutex_lock(&G.ctrl_mu);
    const double now = (double)now_ns * 1e-9;
    const sg_cpu_dyn_in in = {
        .phase       = phase,
        .style       = G.dyn_style,
        .active_ctx  = ctx,
        .max_threads = G.max_threads,
        .min_cpus    = G.min_cpus,
        .gpu_temp_c  = G.gpu_temp_c,
        .xcpm_cpu    = G.xcpm_cpu,
        .xcpm_gpu    = G.xcpm_gpu,
        .now_s       = now,
        .range_lo    = G.range[phase].active ? G.range[phase].lo : 0.0,
        .range_hi    = G.range[phase].active ? G.range[phase].hi : 0.0,
    };
    sg_cpu_target out = { 0 };
    sg_cpu_dynamic_compute(&in, &G.dyn_st, &out);
    pthread_mutex_unlock(&G.ctrl_mu);
    atomic_store_explicit(&G.cached_tgt[phase], pack_target(&out), memory_order_release);
    atomic_store_explicit(&G.cached_ctx[phase], ctx, memory_order_relaxed);
    atomic_store_explicit(&G.next_dyn_ns[phase], now_ns + 50000000ull, memory_order_release);   // 50 ms cache
    return out;
}

double sg_cpu_thermal_breath(double busy_s) {
    ensure_init();
    if (!G.enabled || !G.dynamic || !(G.breath_max > 0.0) || !(busy_s > 0.0)) return 0.0;
    maybe_refresh_sensors(mono_ns());
    pthread_mutex_lock(&G.ctrl_mu);
    const double p = G.dyn_st.initialized ? G.dyn_st.pressure : raw_thermal_pressure(G.gpu_temp_c, G.xcpm_cpu, G.xcpm_gpu);
    pthread_mutex_unlock(&G.ctrl_mu);
    // Opt-in smooth GPU tile breath above p=0.45 (~73 C): ramps 0% -> breath_max before SMC cliff.
    if (p <= 0.45) return 0.0;
    return busy_s * G.breath_max * clamp01((p - 0.45) / 0.55);
}

// Enforce process-wide CFS-style quota with a lock-free atomic fast path so
// 16-worker inner loops never contend on quota_mu or task_info().
static void throttle_target(sg_cpu_phase phase, const sg_cpu_target *tgt) {
    if (!tgt->active || tgt->duty >= 0.99999) return;

    const uint64_t now_ns = mono_ns();
    const uint64_t pause_ns = atomic_load_explicit(&G.pause_until_ns, memory_order_relaxed);
    if (now_ns < pause_ns) {
        sleep_s((double)(pause_ns - now_ns) * 1e-9);
        return;
    }
    if (now_ns < atomic_load_explicit(&G.next_quota_ns, memory_order_relaxed)) {
        return;
    }

    double sleep_for = 0.0;
    bool log_now = false;
    double pct_cpu = 0.0;

    if (pthread_mutex_trylock(&G.quota_mu) != 0) return;   // another worker is sampling right now
    const uint64_t cur_ns = mono_ns();
    const double now = (double)cur_ns * 1e-9;
    const double cpu = sg_cpu_process_time_s();
    const double quota = tgt->eff_cpus * G.period_s;
    const uint64_t step_ns = (uint64_t)(G.period_s * 0.25 * 1e9);   // sample ~4x per period

    if (now < G.pause_until_s) {
        sleep_for = G.pause_until_s - now;
    } else {
        const double wall_dt = now - G.win_wall_s;
        const double cpu_dt  = cpu - G.win_cpu_s;
        if (cpu_dt > 0.0 && tgt->eff_cpus > 0.0 && (cpu_dt >= quota || wall_dt >= G.period_s)) {
            // CFS leaky-bucket with 1-period burst credit: prevents false stalls on short
            // GPU-staging bursts after idle CPU gaps while holding sustained CPU to eff_cpus.
            const double earned = wall_dt * tgt->eff_cpus;
            G.credit_cpu_s += earned - cpu_dt;
            if (G.credit_cpu_s > quota) G.credit_cpu_s = quota;
            if (G.credit_cpu_s < 0.0) {
                sleep_for = (-G.credit_cpu_s) / tgt->eff_cpus;
                if (sleep_for > G.period_s) sleep_for = G.period_s;
                G.credit_cpu_s += sleep_for * tgt->eff_cpus;
                if (G.credit_cpu_s < -quota) G.credit_cpu_s = -quota;
            }
            G.pause_until_s = now + sleep_for;
            G.win_wall_s    = G.pause_until_s;
            G.win_cpu_s     = cpu;
            atomic_store_explicit(&G.pause_until_ns,
                                  cur_ns + (uint64_t)(sleep_for * 1e9), memory_order_relaxed);
        }
        atomic_store_explicit(&G.next_quota_ns,
                              cur_ns + (uint64_t)(sleep_for * 1e9) + (step_ns > 1000000ull ? step_ns : 1000000ull),
                              memory_order_relaxed);
    }

    if (G.trace && now - G.trace_wall_s >= 2.0) {
        const double tw = now - G.trace_wall_s;
        pct_cpu = tw > 0.0 ? ((cpu - G.trace_cpu_s) / tw) * 100.0 : 0.0;
        G.trace_wall_s = now;
        G.trace_cpu_s  = cpu;
        log_now = true;
    }
    pthread_mutex_unlock(&G.quota_mu);

    if (log_now) {
        static const char *const PN[3] = { "load", "prefill", "decode" };
        const int p_idx = (phase >= 0 && phase <= SG_CPU_PHASE_DECODE) ? (int)phase : SG_CPU_PHASE_PREFILL;
        pthread_mutex_lock(&G.ctrl_mu);
        const int gpu_c = G.gpu_temp_c, xcpm_c = G.xcpm_cpu;
        const double press = G.dyn_st.pressure;
        pthread_mutex_unlock(&G.ctrl_mu);
        fprintf(stderr, "cpu_budget: phase=%s ctx=%u gpu=%dC xcpm=%d p=%.2f target=%.2ft (%uw @ %.1f%%) actual=%.0f%%\n",
                PN[p_idx], (unsigned)atomic_load_explicit(&G.active_ctx, memory_order_relaxed),
                gpu_c, xcpm_c, press,
                tgt->eff_cpus, tgt->threads, tgt->duty * 100.0, pct_cpu);
    }
    if (sleep_for > 0.00015) sleep_s(sleep_for);
}

void sg_cpu_throttle_point(sg_cpu_phase phase) {
    ensure_init();
    if (!G.enabled) return;
    if (phase < 0 || phase > SG_CPU_PHASE_DECODE) phase = SG_CPU_PHASE_PREFILL;
    const sg_cpu_target tgt = sg_cpu_current_target(phase);
    throttle_target(phase, &tgt);
}

static void run_worker_loop(sg_cpu_phase phase, const sg_cpu_target *tgt, sg_cpu_fn fn, void *ctx, size_t count) {
    size_t done_local = 0;
    for (;;) {
        const size_t i = atomic_fetch_add_explicit(&G.job_next, 1, memory_order_relaxed);
        if (i >= count) break;
        fn(ctx, i);
        done_local++;
        if (tgt->duty < 0.99999 && (done_local & 3u) == 0u) {
            throttle_target(phase, tgt);
        }
    }
}

static void *pool_worker_main(void *arg) {
    const uint32_t id = (uint32_t)(uintptr_t)arg;
    uint64_t seen_gen = 0;
    bool cur_utility = false;
    for (;;) {
        pthread_mutex_lock(&G.pool_mu);
        while (G.job_gen == seen_gen || id >= G.job_workers) {
            pthread_cond_wait(&G.worker_cv[id], &G.pool_mu);
        }
        seen_gen = G.job_gen;
        const sg_cpu_fn     fn      = G.job_fn;
        void *const         ctx     = G.job_ctx;
        const size_t        count   = G.job_count;
        const uint32_t      workers = G.job_workers;
        const sg_cpu_phase  phase   = G.job_phase;
        const sg_cpu_target tgt     = G.job_target;
        const bool          util    = G.job_utility_qos;
        pthread_mutex_unlock(&G.pool_mu);

        if (util != cur_utility) {
            pthread_set_qos_class_self_np(util ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0);
            cur_utility = util;
        }
        run_worker_loop(phase, &tgt, fn, ctx, count);

        if (atomic_fetch_add_explicit(&G.job_done, 1, memory_order_acq_rel) + 1 == workers) {
            pthread_mutex_lock(&G.pool_mu);
            pthread_cond_signal(&G.done_cv);
            pthread_mutex_unlock(&G.pool_mu);
        }
    }
    return NULL;
}

static void ensure_workers_locked(uint32_t need) {
    if (need > SG_CPU_MAX_POOL - 1) need = SG_CPU_MAX_POOL - 1;
    while (G.n_spawned < need) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
        if (pthread_create(&G.workers[G.n_spawned], &attr, pool_worker_main,
                           (void *)(uintptr_t)G.n_spawned) != 0) {
            pthread_attr_destroy(&attr);
            break;
        }
        pthread_attr_destroy(&attr);
        G.n_spawned++;
    }
}

static void cpu_for_impl(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx, bool io_bound) {
    if (count == 0 || fn == NULL) return;
    ensure_init();
    if (!G.enabled) {
        dispatch_apply(count, dispatch_get_global_queue(io_bound ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            fn(ctx, i);
        });
        return;
    }

    const sg_cpu_target tgt = sg_cpu_current_target(phase);
    if (!tgt.active) {
        dispatch_apply(count, dispatch_get_global_queue(io_bound ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            fn(ctx, i);
        });
        return;
    }

    uint32_t use_threads = tgt.threads;
    if (io_bound) {
        // I/O-bound work (NVMe pread / GPU-blocking bounce fill) mostly blocks in kernel I/O;
        // keep enough concurrent threads for SSD queue depth while CFS enforces CPU quota.
        uint32_t io_min = G.max_threads < 8u ? G.max_threads : 8u;
        if (use_threads < io_min) use_threads = io_min;
        if (use_threads > G.max_threads) use_threads = G.max_threads;
    }
    if (use_threads < 1) use_threads = 1;
    if ((size_t)use_threads > count) use_threads = (uint32_t)count;

    if (use_threads == 1) {
        for (size_t i = 0; i < count; i++) {
            fn(ctx, i);
            if (tgt.duty < 0.99999 && ((i + 1) & 3u) == 0u) throttle_target(phase, &tgt);
        }
        throttle_target(phase, &tgt);
        return;
    }

    pthread_mutex_lock(&G.pool_mu);
    if (G.pool_busy) {
        // Nested sg_cpu_for: run sequentially on caller to avoid pool deadlock.
        pthread_mutex_unlock(&G.pool_mu);
        for (size_t i = 0; i < count; i++) {
            fn(ctx, i);
            if (tgt.duty < 0.99999 && ((i + 1) & 3u) == 0u) throttle_target(phase, &tgt);
        }
        return;
    }
    G.pool_busy = true;
    const uint32_t wake = use_threads - 1;
    ensure_workers_locked(wake);
    const uint32_t actual_wake = wake <= G.n_spawned ? wake : G.n_spawned;

    atomic_store_explicit(&G.job_next, 0, memory_order_relaxed);
    atomic_store_explicit(&G.job_done, 0, memory_order_relaxed);
    G.job_fn          = fn;
    G.job_ctx         = ctx;
    G.job_count       = count;
    G.job_workers     = actual_wake;
    G.job_phase       = phase;
    G.job_target      = tgt;
    G.job_utility_qos = !io_bound && (phase == SG_CPU_PHASE_DECODE) && G.decode_utility_qos;
    G.job_gen++;
    pthread_mutex_unlock(&G.pool_mu);
    for (uint32_t w = 0; w < actual_wake; w++) pthread_cond_signal(&G.worker_cv[w]);

    // Calling thread participates as worker 0.
    run_worker_loop(phase, &tgt, fn, ctx, count);

    pthread_mutex_lock(&G.pool_mu);
    while (atomic_load_explicit(&G.job_done, memory_order_acquire) < actual_wake) {
        pthread_cond_wait(&G.done_cv, &G.pool_mu);
    }
    G.pool_busy = false;
    pthread_mutex_unlock(&G.pool_mu);

    throttle_target(phase, &tgt);
}

void sg_cpu_for(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx) {
    cpu_for_impl(phase, count, fn, ctx, false);
}

void sg_cpu_for_io(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx) {
    cpu_for_impl(phase, count, fn, ctx, true);
}
