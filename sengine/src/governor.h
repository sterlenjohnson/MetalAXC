#ifndef SENGINE_GOVERNOR_H
#define SENGINE_GOVERNOR_H

// Engine-side thermal & RAM governor bridge.
//
// Keeps deep macOS system monitoring (AppleSMC, AMD IOAccelerator GPU stats,
// XCPM, Mach VM pressure, PowerGovernor coordination) OUT of the inference
// engine in a separate Rust helper process (`govd` / `sengine-gov`), while
// giving the engine:
//   1. A lock-free atomic shared-memory control block (`sg_gov_shm`) for live
//      telemetry export and zero-overhead lever actuation.
//   2. Startup RAM/VRAM budget sizing from live Mach VM statistics so mlock
//      never triggers macOS compressor thrashing or swap death.
//   3. GGUF mmap page-cache shedding (`sg_gguf_shed_cache`) after weight load
//      and on memory-pressure trim requests.
//   4. A lightweight 1 Hz local fallback (XCPM + OSThermalPressure + VM
//      memorystatus) when no external helper is attached.

#include "gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SG_GOV_MAGIC        0x53474F56u  // "SGOV"
#define SG_GOV_VERSION      2u
#define SG_GOV_DEFAULT_PATH "/tmp/sengine-gov.shm"

typedef enum {
    SG_GOV_PHASE_IDLE    = 0,
    SG_GOV_PHASE_LOAD    = 1,
    SG_GOV_PHASE_PREFILL = 2,
    SG_GOV_PHASE_DECODE  = 3,
} sg_gov_phase;

typedef enum {
    SG_GOV_STATE_NORMAL   = 0,
    SG_GOV_STATE_WARM     = 1,
    SG_GOV_STATE_HOT      = 2,
    SG_GOV_STATE_CRITICAL = 3,
} sg_gov_state;

// Shared-memory control block (exact 216-byte fixed-width layout, zero
// implicit padding, matched by Rust `govd` via #[repr(C)]). All dynamic fields
// are read/written atomically.
typedef struct {
    // Header (16 bytes, offsets 0..16)
    uint32_t magic;
    uint32_t version;
    uint32_t size;
    uint32_t reserved0;

    // Engine -> Governor telemetry (72 bytes, offsets 16..88)
    uint32_t engine_pid;
    uint32_t engine_phase;          // sg_gov_phase
    uint64_t engine_heartbeat_ns;   // CLOCK_MONOTONIC ns
    uint64_t tokens_done;
    uint32_t tok_per_s_x100;        // e.g. 925 = 9.25 tok/s
    uint32_t last_step_us;          // last decode token or prefill ubatch us
    uint32_t vram_budget_mb;
    uint32_t host_wired_mb;
    uint32_t cache_hit_x10;         // e.g. 665 = 66.5%
    uint32_t ple_pages;
    uint32_t cur_ub;
    uint32_t cur_brake_us;
    uint32_t cur_parallel_stage;    // 0 = serial, 1 = parallel
    uint32_t cur_cold_mode;         // 0 = swap, 1 = cold admission
    uint64_t trim_ack_seq;          // last cmd_mem_trim_seq handled

    // Governor -> Engine commands (48 bytes)
    uint32_t gov_pid;
    uint32_t gov_state;             // sg_gov_state
    uint64_t gov_heartbeat_ns;      // CLOCK_MONOTONIC ns
    uint32_t cmd_brake_us;          // inter-token duty-cycle brake (0..500000 us)
    uint32_t cmd_ub_cap;            // 0 = no cap, else max prefill ubatch
    uint32_t cmd_parallel_stage;    // 0 = auto, 1 = force serial, 2 = force parallel
    uint32_t cmd_cold_mode;         // 0 = auto, 1 = force cold (skip swap churn)
    uint32_t cmd_max_vram_mb;       // 0 = auto, else VRAM budget cap in MiB
    uint32_t cmd_max_host_mb;       // 0 = auto, else wired host budget cap in MiB
    uint64_t cmd_mem_trim_seq;      // bumped by governor to request page-cache shed

    // Governor-published system telemetry (80 bytes)
    int32_t  sys_cpu_temp_c_x10;    // TCXC/TCMX, -1000 if unavailable
    int32_t  sys_gpu_temp_c_x10;    // TGDD/IOAccel, -1000 if unavailable
    int32_t  sys_vrm_temp_c_x10;    // TGVP/Tm0P, -1000 if unavailable
    int32_t  sys_pipe_temp_c_x10;   // Th2H/Th1H heatpipe, -1000 if unavailable
    int32_t  sys_phpc_w_x10;        // PHPC combined CPU+GPU rail W * 10, -1 if unavail
    int32_t  sys_xcpm_cpu_lvl;      // machdep.xcpm.cpu_thermal_level, -1 if unavail
    int32_t  sys_xcpm_gpu_lvl;      // machdep.xcpm.gpu_thermal_level, -1 if unavail
    int32_t  sys_cpu_speed_limit;   // IOPMCopyCPUPowerStatus 0..100, -1 if unavail
    int32_t  sys_thermal_pressure;  // OSThermalPressureLevel 0..4, -1 if unavail
    int32_t  sys_bdvt;              // SMC BDVT BD PROCHOT flag, -1 if unavail
    int32_t  sys_mem_pressure;      // 1=norm, 2=warn, 4=crit, -1=unavail
    int32_t  sys_mem_headroom_pct;  // kern.memorystatus_level 0..100, -1 if unavail
    uint32_t sys_fan_rpm_avg;       // average RPM across fans, 0 if unavail
    uint32_t sys_gpu_vram_free_mb;  // IOAccelerator vramFreeBytes / MiB
    uint32_t sys_gpu_vram_evict_ms; // IOAccelerator vramEvictionWaitTime / ms
    uint32_t sys_mem_avail_mb;      // free + inactive MiB
    uint32_t sys_mem_comp_mb;       // compressor occupied MiB
    uint32_t sys_swap_used_mb;      // swap used MiB
    uint32_t sys_fan_target_rpm;    // 0 = auto/uncontrolled, else commanded avg RPM
    uint32_t sys_fan_mode;          // 0=off/auto, 1=curve, 2=manual/max, 3=ro_fallback
} sg_gov_shm;

_Static_assert(sizeof(sg_gov_shm) == 216, "sg_gov_shm ABI size must stay 216 bytes");

// Active control decisions returned to the engine on each step.
typedef struct {
    uint32_t brake_us;           // applied duty-cycle brake
    uint32_t ub_cap;             // 0 = uncapped, else max ubatch
    int      parallel_stage;     // -1 = engine default, 0 = serial, 1 = parallel
    int      cold_mode;          // -1 = engine default, 0 = swap, 1 = cold admission
    uint32_t state;              // sg_gov_state
    bool     external_attached;  // true when sengine-gov helper heartbeat is live
    bool     trimmed;            // true if page-cache trim ran on this step
} sg_gov_ctrl;

typedef struct sg_gov sg_gov;

// Opens/maps the shared-memory control block (pass NULL to use $SG_GOV_SHM or
// SG_GOV_DEFAULT_PATH). Returns NULL only on OOM; if shm cannot be opened,
// returns a local-only governor handle so fallback protection still works.
sg_gov *sg_gov_open(const char *shm_path);
void    sg_gov_close(sg_gov *g);

// True when the external sengine-gov daemon has a fresh heartbeat (< 3 s).
bool sg_gov_external_alive(const sg_gov *g);

// Computes safe VRAM and wired-host budgets (in GiB) from live Mach VM memory
// availability, memory pressure level, and any external helper caps.
// Never raises caller-supplied budgets; only lowers them when RAM is tight.
void sg_gov_safe_budgets(const sg_gov *g, double *vram_gib, double *host_gib);

// Records static startup footprints and current phase in the control block.
void sg_gov_set_footprint(sg_gov *g, uint32_t vram_mb, uint32_t host_wired_mb,
                          uint32_t ple_pages);
void sg_gov_set_phase(sg_gov *g, sg_gov_phase phase);

// Called once per decode token or prefill ubatch:
//  - Publishes telemetry to shm.
//  - Reads commands from the external helper (or runs 1 Hz local fallback).
//  - Executes requested GGUF mmap cache trim if `gguf != NULL`.
//  - Sleeps for `brake_us` if `apply_brake` is true.
sg_gov_ctrl sg_gov_step(sg_gov *g, sg_gov_phase phase, uint64_t tokens_done,
                        uint32_t step_us, uint32_t cur_ub, uint32_t cache_hit_x10,
                        bool cur_parallel, bool cur_cold, bool apply_brake,
                        sg_gguf *gguf);

// Read-only view of the mapped control block (for diagnostics/tests).
const sg_gov_shm *sg_gov_shm_ptr(const sg_gov *g);

#endif
