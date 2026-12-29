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

static double mono_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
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
        if (*end2 == '%') end2++;
        while (isspace((unsigned char)*end2)) end2++;
        if (*end2 != '\0') return false;
        // Accept either 0.05..1.0 (fraction) or 5..100 (percent)
        const double duty = pct > 1.0 ? pct / 100.0 : pct;
        if (duty < 0.05 || duty > 1.0) return false;
        out->active = true;
        out->threads = (uint32_t)t;
        out->duty = duty;
        out->eff_cpus = (double)t * duty;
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
    if (eff < 0.1 || eff > (double)SG_CPU_MAX_POOL) return false;
    uint32_t thr = (uint32_t)ceil(eff - 1e-9);
    if (thr < 1) thr = 1;
    if (thr > SG_CPU_MAX_POOL) thr = SG_CPU_MAX_POOL;
    double duty = eff / (double)thr;
    if (duty > 1.0) duty = 1.0;
    if (duty < 0.05) duty = 0.05;
    out->active = true;
    out->threads = thr;
    out->duty = duty;
    out->eff_cpus = eff;
    return true;
}

// ---- Dynamic policy (pure function) ----------------------------------------

static double lerp(double a, double b, double t) {
    if (t <= 0.0) return a;
    if (t >= 1.0) return b;
    return a + (b - a) * t;
}

static double context_base_cpus(sg_cpu_phase phase, uint32_t ctx, uint32_t max_t) {
    const double cap = max_t > 0 ? (double)max_t : 8.0;
    if (phase == SG_CPU_PHASE_LOAD) return cap;
    if (phase == SG_CPU_PHASE_DECODE) {
        // Short ctx: 2.0t, medium (16k): 1.5t, long (64k+): 1.0t
        double base;
        if (ctx <= 4096u) base = 2.0;
        else if (ctx <= 32768u) base = lerp(2.0, 1.5, (double)(ctx - 4096u) / (32768.0 - 4096.0));
        else if (ctx <= 65536u) base = lerp(1.5, 1.0, (double)(ctx - 32768u) / 32768.0);
        else base = 1.0;
        return base > cap ? cap : base;
    }
    // Prefill: short (<=4k): min(6.0, cap), medium (16k): 4.5, long (64k+): 3.0
    double p_short = cap < 6.0 ? cap : 6.0;
    double p_med   = cap < 4.5 ? cap : 4.5;
    double p_long  = cap < 3.0 ? cap : 3.0;
    if (ctx <= 4096u) return p_short;
    if (ctx <= 16384u) return lerp(p_short, p_med, (double)(ctx - 4096u) / (16384.0 - 4096.0));
    if (ctx <= 65536u) return lerp(p_med, p_long, (double)(ctx - 16384u) / (65536.0 - 16384.0));
    return p_long;
}

static int raw_thermal_band(int gpu_c, int xcpm_cpu, int xcpm_gpu) {
    const int xcpm = xcpm_cpu > xcpm_gpu ? xcpm_cpu : xcpm_gpu;
    int b = 0;
    if ((gpu_c >= 80) || (xcpm > 130)) b = 3;
    else if ((gpu_c >= 75) || (xcpm > 115)) b = 2;
    else if ((gpu_c >= 68) || (xcpm > 100)) b = 1;
    return b;
}

// Lower-threshold check with 4C / 8-level hysteresis so step-up does not oscillate.
static int cool_thermal_band(int gpu_c, int xcpm_cpu, int xcpm_gpu) {
    const int xcpm = xcpm_cpu > xcpm_gpu ? xcpm_cpu : xcpm_gpu;
    int b = 0;
    if ((gpu_c >= 76) || (xcpm > 122)) b = 3;
    else if ((gpu_c >= 71) || (xcpm > 107)) b = 2;
    else if ((gpu_c >= 64) || (xcpm > 92)) b = 1;
    return b;
}

void sg_cpu_dynamic_compute(const sg_cpu_dyn_in *in, sg_cpu_dyn_state *st, sg_cpu_target *out) {
    if (in == NULL || st == NULL || out == NULL) return;
    static const double SCALE[4] = { 1.00, 0.75, 0.55, 0.35 };
    const double HOLD_S = 15.0;

    const int rb = raw_thermal_band(in->gpu_temp_c, in->xcpm_cpu, in->xcpm_gpu);
    const int cb = cool_thermal_band(in->gpu_temp_c, in->xcpm_cpu, in->xcpm_gpu);

    if (rb > st->band) {
        // Step down CPU budget immediately when heating up.
        st->band = rb;
        st->band_since_s = in->now_s;
        st->cool_since_s = 0.0;
    } else if (cb < st->band) {
        // Require sustained cool readings below hysteresis threshold before stepping back up.
        if (st->cool_since_s <= 0.0) {
            st->cool_since_s = in->now_s;
        } else if (in->now_s - st->cool_since_s >= HOLD_S) {
            st->band = cb;
            st->band_since_s = in->now_s;
            st->cool_since_s = 0.0;
        }
    } else {
        st->cool_since_s = 0.0;
    }

    uint32_t max_t = in->max_threads ? in->max_threads : 8u;
    if (max_t > SG_CPU_MAX_POOL) max_t = SG_CPU_MAX_POOL;
    double min_c = in->min_cpus > 0.0 ? in->min_cpus : 1.0;
    if (min_c > (double)max_t) min_c = (double)max_t;

    double eff = context_base_cpus(in->phase, in->active_ctx, max_t) * SCALE[st->band];
    if (eff < min_c) eff = min_c;
    if (eff > (double)max_t) eff = (double)max_t;

    out->active = true;
    out->eff_cpus = eff;
    if (in->style == SG_CPU_STYLE_DUTY) {
        out->threads = max_t;
        out->duty = eff / (double)max_t;
        if (out->duty < 0.10) out->duty = 0.10;
        if (out->duty > 1.0) out->duty = 1.0;
        out->eff_cpus = (double)out->threads * out->duty;
    } else {
        uint32_t thr = (uint32_t)ceil(eff - 1e-9);
        if (thr < 1) thr = 1;
        if (thr > max_t) thr = max_t;
        out->threads = thr;
        out->duty = eff / (double)thr;
        if (out->duty < 0.10) out->duty = 0.10;
        if (out->duty > 1.0) out->duty = 1.0;
    }
}

// ---- Runtime state & bounded pthread pool ----------------------------------

typedef struct {
    // Configuration
    bool          inited;
    bool          enabled;
    bool          dynamic;
    sg_cpu_style  dyn_style;
    uint32_t      max_threads;
    double        min_cpus;
    double        period_s;
    bool          decode_utility_qos;
    bool          trace;
    sg_cpu_target fixed[3];     // LOAD, PREFILL, DECODE

    // Phase & sensors
    pthread_mutex_t  ctrl_mu;
    sg_cpu_phase     cur_phase;
    uint32_t         active_ctx;
    double           last_sensor_s;
    int              gpu_temp_c;
    int              xcpm_cpu;
    int              xcpm_gpu;
    sg_cpu_dyn_state dyn_st;

    // CFS-like process-wide CPU quota window
    pthread_mutex_t quota_mu;
    double          win_wall_s;
    double          win_cpu_s;
    double          pause_until_s;
    double          trace_wall_s;
    double          trace_cpu_s;

    // Persistent worker pool
    pthread_mutex_t pool_mu;
    pthread_cond_t  pool_cv;
    pthread_cond_t  done_cv;
    pthread_t       workers[SG_CPU_MAX_POOL];
    uint32_t        n_spawned;
    uint64_t        job_gen;
    sg_cpu_fn       job_fn;
    void           *job_ctx;
    size_t          job_count;
    atomic_size_t   job_next;
    uint32_t        job_workers;     // number of pool workers woken for current job
    uint32_t        job_done;
    sg_cpu_phase    job_phase;
    sg_cpu_target   job_target;
    bool            job_utility_qos;
    bool            pool_busy;       // re-entrancy guard (falls back to caller/GCD if nested)
} cpu_budget_mgr;

static cpu_budget_mgr G;
static pthread_once_t G_once = PTHREAD_ONCE_INIT;

static void init_once(void) {
    pthread_mutex_init(&G.ctrl_mu, NULL);
    pthread_mutex_init(&G.quota_mu, NULL);
    pthread_mutex_init(&G.pool_mu, NULL);
    pthread_cond_init(&G.pool_cv, NULL);
    pthread_cond_init(&G.done_cv, NULL);

    G.max_threads = 8;
    G.min_cpus = 1.0;
    G.period_s = 0.020;   // 20 ms CFS-style window
    G.gpu_temp_c = -1;
    G.xcpm_cpu = -1;
    G.xcpm_gpu = -1;
    G.decode_utility_qos = true;

    const char *v;
    if ((v = getenv("SG_CPU_MAX_THREADS")) != NULL) {
        int m = atoi(v);
        if (m >= 1 && m <= (int)SG_CPU_MAX_POOL) G.max_threads = (uint32_t)m;
    }
    if ((v = getenv("SG_CPU_MIN_THREADS")) != NULL) {
        double m = atof(v);
        if (isfinite(m) && m >= 0.25 && m <= (double)SG_CPU_MAX_POOL) G.min_cpus = m;
    }
    if ((v = getenv("SG_CPU_PERIOD_MS")) != NULL) {
        double ms = atof(v);
        if (isfinite(ms) && ms >= 5.0 && ms <= 200.0) G.period_s = ms * 1e-3;
    }
    if ((v = getenv("SG_CPU_DECODE_QOS")) != NULL && strcmp(v, "default") == 0) {
        G.decode_utility_qos = false;
    }
    if ((v = getenv("SG_CPU_TRACE")) != NULL && atoi(v) != 0) {
        G.trace = true;
    }
    if ((v = getenv("SG_CPU_DYNAMIC_STYLE")) != NULL && strcmp(v, "duty") == 0) {
        G.dyn_style = SG_CPU_STYLE_DUTY;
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
            if (!sg_cpu_parse_spec(v, &G.fixed[i])) {
                fprintf(stderr, "cpu_budget: ignoring invalid %s=%s (use e.g. 4.5 or 8@50)\n", env_names[i], v);
            } else if (G.fixed[i].active) {
                G.enabled = true;
            }
        }
    }
    // Convenience: SG_CPU_THREADS + SG_CPU_DUTY applies to prefill & decode if per-phase unset.
    const char *vt = getenv("SG_CPU_THREADS"), *vd = getenv("SG_CPU_DUTY");
    if (vt != NULL && *vt != '\0') {
        char buf[64];
        if (vd != NULL && *vd != '\0') snprintf(buf, sizeof(buf), "%s@%s", vt, vd);
        else snprintf(buf, sizeof(buf), "%s", vt);
        sg_cpu_target tmp;
        if (sg_cpu_parse_spec(buf, &tmp) && tmp.active) {
            if (!G.fixed[SG_CPU_PHASE_PREFILL].active) G.fixed[SG_CPU_PHASE_PREFILL] = tmp;
            if (!G.fixed[SG_CPU_PHASE_DECODE].active)  G.fixed[SG_CPU_PHASE_DECODE] = tmp;
            G.enabled = true;
        }
    }

    const double now = mono_s(), cpu = sg_cpu_process_time_s();
    G.win_wall_s = now;
    G.win_cpu_s = cpu;
    G.trace_wall_s = now;
    G.trace_cpu_s = cpu;
    G.inited = true;

    if (G.enabled && G.trace) {
        fprintf(stderr, "cpu_budget: enabled (mode=%s, style=%s, max_t=%u, period=%.0fms)\n",
                G.dynamic ? "dynamic" : "fixed",
                G.dyn_style == SG_CPU_STYLE_DUTY ? "duty" : "threads",
                G.max_threads, G.period_s * 1e3);
    }
}

static void ensure_init(void) {
    pthread_once(&G_once, init_once);
}

bool sg_cpu_enabled(void) {
    ensure_init();
    return G.enabled;
}

static void refresh_sensors_locked(double now) {
    if (now - G.last_sensor_s < 0.5 && G.last_sensor_s > 0.0) return;
    G.last_sensor_s = now;
    G.xcpm_cpu = read_xcpm("machdep.xcpm.cpu_thermal_level");
    G.xcpm_gpu = read_xcpm("machdep.xcpm.gpu_thermal_level");
    G.gpu_temp_c = read_gpu_temp_c();
}

void sg_cpu_set_phase(sg_cpu_phase phase, uint32_t active_ctx, uint32_t tile_tokens) {
    (void)tile_tokens;
    ensure_init();
    if (!G.enabled) return;
    pthread_mutex_lock(&G.ctrl_mu);
    G.cur_phase = phase;
    if (active_ctx > 0) G.active_ctx = active_ctx;
    if (G.dynamic || G.trace) refresh_sensors_locked(mono_s());
    pthread_mutex_unlock(&G.ctrl_mu);
}

sg_cpu_target sg_cpu_current_target(sg_cpu_phase phase) {
    ensure_init();
    if (!G.enabled) return (sg_cpu_target){ 0 };
    if (phase < 0 || phase > SG_CPU_PHASE_DECODE) phase = SG_CPU_PHASE_PREFILL;
    // Explicit per-phase fixed override wins over dynamic when set.
    if (G.fixed[phase].active) return G.fixed[phase];
    if (!G.dynamic) return (sg_cpu_target){ 0 };

    pthread_mutex_lock(&G.ctrl_mu);
    const double now = mono_s();
    refresh_sensors_locked(now);
    const sg_cpu_dyn_in in = {
        .phase       = phase,
        .style       = G.dyn_style,
        .active_ctx  = G.active_ctx,
        .max_threads = G.max_threads,
        .min_cpus    = G.min_cpus,
        .gpu_temp_c  = G.gpu_temp_c,
        .xcpm_cpu    = G.xcpm_cpu,
        .xcpm_gpu    = G.xcpm_gpu,
        .now_s       = now,
    };
    sg_cpu_target out = { 0 };
    sg_cpu_dynamic_compute(&in, &G.dyn_st, &out);
    pthread_mutex_unlock(&G.ctrl_mu);
    return out;
}

double sg_cpu_thermal_breath(double busy_s) {
    ensure_init();
    if (!G.enabled || !G.dynamic || !(busy_s > 0.0)) return 0.0;
    pthread_mutex_lock(&G.ctrl_mu);
    refresh_sensors_locked(mono_s());
    const int band = G.dyn_st.band;
    pthread_mutex_unlock(&G.ctrl_mu);
    // Only add an inter-tile thermal breath when hot/clamped (keeps cool runs full speed).
    if (band == 2) return busy_s * 0.10;   // ~91% GPU duty when hot (75-80C)
    if (band >= 3) return busy_s * 0.25;   // ~80% GPU duty when clamped (>80C / xcpm>130)
    return 0.0;
}

// Enforce process-wide CFS-style quota: allowed CPU time in period = eff_cpus * period_s.
static void throttle_target(sg_cpu_phase phase, const sg_cpu_target *tgt) {
    if (!tgt->active || tgt->duty >= 0.999) return;
    double sleep_for = 0.0;
    bool log_now = false;
    double pct_cpu = 0.0;

    pthread_mutex_lock(&G.quota_mu);
    const double now = mono_s();
    const double cpu = sg_cpu_process_time_s();
    const double quota = tgt->eff_cpus * G.period_s;

    if (now < G.pause_until_s) {
        // Container period quota already exhausted by another worker: pause together until refill.
        sleep_for = G.pause_until_s - now;
    } else {
        const double wall_dt = now - G.win_wall_s;
        const double cpu_dt  = cpu - G.win_cpu_s;
        if (wall_dt >= G.period_s) {
            if (cpu_dt > quota * 1.05 && tgt->eff_cpus > 0.0) {
                const double need_wall = cpu_dt / tgt->eff_cpus;
                if (need_wall > wall_dt) sleep_for = need_wall - wall_dt;
                if (sleep_for > G.period_s) sleep_for = G.period_s;
            }
            G.pause_until_s = now + sleep_for;
            G.win_wall_s    = G.pause_until_s;
            G.win_cpu_s     = cpu;
        } else if (cpu_dt >= quota) {
            sleep_for = G.period_s - wall_dt;
            if (sleep_for < 0.0) sleep_for = 0.0;
            G.pause_until_s = now + sleep_for;
            G.win_wall_s    = G.pause_until_s;
            G.win_cpu_s     = cpu;
        }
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
        fprintf(stderr, "cpu_budget: phase=%s ctx=%u gpu=%dC xcpm=%d target=%.2ft (%uw @ %.0f%%) actual=%.0f%%\n",
                PN[phase], G.active_ctx, G.gpu_temp_c, G.xcpm_cpu,
                tgt->eff_cpus, tgt->threads, tgt->duty * 100.0, pct_cpu);
    }
    if (sleep_for > 0.0002) sleep_s(sleep_for);
}

void sg_cpu_throttle_point(sg_cpu_phase phase) {
    ensure_init();
    if (!G.enabled) return;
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
        if (tgt->duty < 0.999 && (done_local & 3u) == 0u) {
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
            pthread_cond_wait(&G.pool_cv, &G.pool_mu);
        }
        seen_gen = G.job_gen;
        const sg_cpu_fn     fn    = G.job_fn;
        void *const         ctx   = G.job_ctx;
        const size_t        count = G.job_count;
        const sg_cpu_phase  phase = G.job_phase;
        const sg_cpu_target tgt   = G.job_target;
        const bool          util  = G.job_utility_qos;
        pthread_mutex_unlock(&G.pool_mu);

        if (util != cur_utility) {
            pthread_set_qos_class_self_np(util ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0);
            cur_utility = util;
        }
        run_worker_loop(phase, &tgt, fn, ctx, count);

        pthread_mutex_lock(&G.pool_mu);
        if (++G.job_done == G.job_workers) {
            pthread_cond_signal(&G.done_cv);
        }
        pthread_mutex_unlock(&G.pool_mu);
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

void sg_cpu_for(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx) {
    if (count == 0 || fn == NULL) return;
    ensure_init();
    if (!G.enabled) {
        dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            fn(ctx, i);
        });
        return;
    }

    const sg_cpu_target tgt = sg_cpu_current_target(phase);
    if (!tgt.active) {
        dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            fn(ctx, i);
        });
        return;
    }

    uint32_t use_threads = tgt.threads;
    if (use_threads < 1) use_threads = 1;
    if ((size_t)use_threads > count) use_threads = (uint32_t)count;

    if (use_threads == 1) {
        for (size_t i = 0; i < count; i++) {
            fn(ctx, i);
            if (tgt.duty < 0.999 && ((i + 1) & 3u) == 0u) throttle_target(phase, &tgt);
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
            if (tgt.duty < 0.999 && ((i + 1) & 3u) == 0u) throttle_target(phase, &tgt);
        }
        return;
    }
    G.pool_busy = true;
    const uint32_t wake = use_threads - 1;
    ensure_workers_locked(wake);
    const uint32_t actual_wake = wake <= G.n_spawned ? wake : G.n_spawned;

    atomic_store_explicit(&G.job_next, 0, memory_order_relaxed);
    G.job_fn          = fn;
    G.job_ctx         = ctx;
    G.job_count       = count;
    G.job_workers     = actual_wake;
    G.job_done        = 0;
    G.job_phase       = phase;
    G.job_target      = tgt;
    G.job_utility_qos = (phase == SG_CPU_PHASE_DECODE) && G.decode_utility_qos;
    G.job_gen++;
    if (actual_wake > 0) pthread_cond_broadcast(&G.pool_cv);
    pthread_mutex_unlock(&G.pool_mu);

    // Calling thread participates as worker 0.
    run_worker_loop(phase, &tgt, fn, ctx, count);

    pthread_mutex_lock(&G.pool_mu);
    while (G.job_done < actual_wake) {
        pthread_cond_wait(&G.done_cv, &G.pool_mu);
    }
    G.pool_busy = false;
    pthread_mutex_unlock(&G.pool_mu);

    throttle_target(phase, &tgt);
}
