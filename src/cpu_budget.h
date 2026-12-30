#ifndef SENGINE_CPU_BUDGET_H
#define SENGINE_CPU_BUDGET_H

// Container-style CPU budgeting and dynamic thermal/context governor.
//
// Models the process like a Docker container with a CFS-style CPU quota
// (--cpus=4.5 -> 450% CPU) plus bounded concurrency (so unused cores stay in
// deep C-states on the 2019 16" MacBook Pro's shared CPU+GPU heat pipe).
//
// Environment variables:
//   SG_CPU_PREFILL=<spec>       fixed: "4.5", "15.99", "8@50"; or dynamic range: "7.01-7.99", "7.01..7.99", "7.x"
//   SG_CPU_DECODE=<spec>        fixed: "1.5", "0.99", "4@25"; or dynamic range: "1.01-1.99", "0.x"
//   SG_CPU_LOAD=<spec>          optional fixed or range quota during model load (default: unbounded)
//   SG_CPU_MODE=off|fixed|dynamic
//   SG_CPU_DYNAMIC_STYLE=hybrid|threads|duty (default: hybrid: dynamic .01..99 fractional t across 0.01..max-0.01)
//   SG_CPU_MAX_THREADS=N        upper worker cap (default: hw.logicalcpu up to 16)
//   SG_CPU_MIN_THREADS=N        lower effective-CPU floor in dynamic mode (default: 0.50, range 0.01..16)
//   SG_CPU_PERIOD_MS=M          CFS-style quota window in ms (default: 20, range 5..200)
//   SG_CPU_BREATH=0|1|<frac>    opt-in GPU tile thermal breath in dynamic mode (default: 0/off; 1 -> up to 15%)
//   SG_CPU_DECODE_QOS=default|utility   optional utility QoS on decode (default: default for full TG)
//   SG_CPU_TRACE=1              log target/actual %CPU, temp, xcpm, and phase periodically

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    SG_CPU_PHASE_LOAD    = 0,
    SG_CPU_PHASE_PREFILL = 1,
    SG_CPU_PHASE_DECODE  = 2,
} sg_cpu_phase;

typedef enum {
    SG_CPU_STYLE_THREADS = 0,   // N = ceil(eff_cpus), duty = eff_cpus / N
    SG_CPU_STYLE_DUTY    = 1,   // N = max_threads,    duty = eff_cpus / N
    SG_CPU_STYLE_HYBRID  = 2,   // glides 16w@98% -> 8w@50% on prefill, 2-4w on decode
} sg_cpu_style;

typedef struct {
    bool     active;        // false -> unbounded
    uint32_t threads;       // concurrent worker cap (1..16)
    double   duty;          // fraction of wall period allowed per worker (0.05..1.0)
    double   eff_cpus;      // effective cores = threads * duty (e.g. 4.5 -> 450% CPU)
} sg_cpu_target;

typedef struct {
    sg_cpu_phase phase;
    sg_cpu_style style;
    uint32_t     active_ctx;    // pos + T
    uint32_t     max_threads;   // upper cap (e.g. 8)
    double       min_cpus;      // floor (e.g. 1.0)
    int          gpu_temp_c;    // discrete GPU C (<0 if unavailable)
    int          xcpm_cpu;      // machdep.xcpm.cpu_thermal_level (<0 if unavailable)
    int          xcpm_gpu;      // machdep.xcpm.gpu_thermal_level (<0 if unavailable)
    double       now_s;         // monotonic timestamp for hysteresis
    double       range_lo;      // optional dynamic band lower bound (e.g. 7.01), 0 if unset
    double       range_hi;      // optional dynamic band upper bound (e.g. 7.99), 0 if unset
} sg_cpu_dyn_in;

typedef struct {
    int    band;            // 0=cool, 1=warm, 2=hot, 3=clamped
    double pressure;        // smoothed continuous thermal pressure in [0.0, 1.0]
    double last_now_s;      // last update timestamp for asymmetric EMA
    bool   initialized;
} sg_cpu_dyn_state;

typedef void (*sg_cpu_fn)(void *ctx, size_t idx);

// Parse "4.5" -> (5 threads, 0.90 duty, 4.5 eff) or "8@50" -> (8 threads, 0.50 duty, 4.0 eff).
// "0" or "off" returns active=false. Returns false on invalid input.
bool sg_cpu_parse_spec(const char *spec, sg_cpu_target *out);

// Parse a dynamic fractional range: "7.01-7.99", "7.01..7.99", or "7.x" (7.01..7.99).
// Returns true iff spec is a valid dynamic range with 0.01 <= lo < hi <= 16.0.
bool sg_cpu_parse_range(const char *spec, double *lo_out, double *hi_out);

// Pure deterministic dynamic policy step (for both runtime and unit tests).
void sg_cpu_dynamic_compute(const sg_cpu_dyn_in *in, sg_cpu_dyn_state *st, sg_cpu_target *out);

// Whether any CPU budget / dynamic mode is enabled via environment variables.
bool sg_cpu_enabled(void);

// Notify the governor of the active inference phase and context length (pos + T).
void sg_cpu_set_phase(sg_cpu_phase phase, uint32_t active_ctx, uint32_t tile_tokens);

// Run fn(ctx, 0..count-1) under the active phase's thread cap and CFS-like CPU quota.
void sg_cpu_for(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx);

// I/O-bound variant (e.g. NVMe pread of SSD-resident experts): keeps >=8 concurrent
// threads for SSD queue depth while still enforcing the phase's CFS CPU quota.
void sg_cpu_for_io(sg_cpu_phase phase, size_t count, sg_cpu_fn fn, void *ctx);

#ifdef __BLOCKS__
static inline void sg_cpu_block_trampoline(void *ctx, size_t idx) {
#ifdef __OBJC__
    void (^__unsafe_unretained const *bp)(size_t) = (void (^__unsafe_unretained const *)(size_t))ctx;
#else
    void (^const *bp)(size_t) = (void (^const *)(size_t))ctx;
#endif
    (*bp)(idx);
}
static inline void sg_cpu_apply(sg_cpu_phase phase, size_t count, void (^block)(size_t)) {
#ifdef __OBJC__
    void (^__unsafe_unretained b)(size_t) = block;
    sg_cpu_for(phase, count, sg_cpu_block_trampoline, (void *)&b);
#else
    sg_cpu_for(phase, count, sg_cpu_block_trampoline, (void *)&block);
#endif
}
static inline void sg_cpu_apply_io(sg_cpu_phase phase, size_t count, void (^block)(size_t)) {
#ifdef __OBJC__
    void (^__unsafe_unretained b)(size_t) = block;
    sg_cpu_for_io(phase, count, sg_cpu_block_trampoline, (void *)&b);
#else
    sg_cpu_for_io(phase, count, sg_cpu_block_trampoline, (void *)&block);
#endif
}
#endif

// Current effective target for `phase` (useful for telemetry or I/O worker sizing).
sg_cpu_target sg_cpu_current_target(sg_cpu_phase phase);

// Recommended extra GPU thermal breath (seconds) after a tile of `busy_s` in dynamic mode.
double sg_cpu_thermal_breath(double busy_s);

// Enforce the process-wide CPU quota once at a caller-chosen checkpoint (e.g. between chunks).
void sg_cpu_throttle_point(sg_cpu_phase phase);

// Process cumulative CPU time (user + sys across all threads, seconds) via Mach task_info.
double sg_cpu_process_time_s(void);

#endif
