// Engine-side thermal & RAM governor bridge. See governor.h.

#include "governor.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <notify.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

_Static_assert(sizeof(_Atomic uint32_t) == sizeof(uint32_t), "atomic u32 size mismatch");
_Static_assert(sizeof(_Atomic uint64_t) == sizeof(uint64_t), "atomic u64 size mismatch");
_Static_assert(sizeof(_Atomic int32_t) == sizeof(int32_t), "atomic i32 size mismatch");

#define GOV_STALE_NS        3000000000ull  // 3 s: external helper considered stale
#define GOV_LOCAL_POLL_NS   1000000000ull  // 1 Hz local fallback sysctl cadence
#define GOV_MAX_BRAKE_US    500000u        // hard cap 500 ms/step so engine never stalls

struct sg_gov {
    sg_gov_shm *shm;
    int         fd;
    bool        enabled;
    uint32_t    own_pid;
    uint64_t    last_local_ns;
    uint64_t    local_trim_ack;
    sg_gov_ctrl last_local;
    bool        logged_attach;
    int         therm_tok;
    bool        has_therm_tok;
};

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint32_t load_u32(const uint32_t *p) {
    return atomic_load_explicit((const _Atomic uint32_t *)p, memory_order_relaxed);
}
static inline void store_u32(uint32_t *p, uint32_t v) {
    atomic_store_explicit((_Atomic uint32_t *)p, v, memory_order_relaxed);
}
static inline uint64_t load_u64(const uint64_t *p) {
    return atomic_load_explicit((const _Atomic uint64_t *)p, memory_order_acquire);
}
static inline void store_u64(uint64_t *p, uint64_t v) {
    atomic_store_explicit((_Atomic uint64_t *)p, v, memory_order_release);
}
static inline void store_i32(int32_t *p, int32_t v) {
    atomic_store_explicit((_Atomic int32_t *)p, v, memory_order_relaxed);
}

static bool sysctl_i32(const char *name, int32_t *out) {
    int32_t val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname(name, &val, &len, NULL, 0) != 0) {
        return false;
    }
    *out = val;
    return true;
}

// Queries Mach VM stats for total physical RAM, wired, compressed, and
// available RAM (free_count already includes speculative_count on Darwin).
static bool query_mac_ram(uint64_t *total_mb, uint64_t *avail_mb,
                          uint64_t *wired_mb, uint64_t *comp_mb) {
    uint64_t memsize = 0;
    size_t mlen = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &mlen, NULL, 0) != 0 || memsize == 0) {
        return false;
    }
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) != KERN_SUCCESS) {
        return false;
    }
    vm_size_t page = 4096;
    (void)host_page_size(mach_host_self(), &page);
    const uint64_t p = page ? (uint64_t)page : 4096ull;
    const uint64_t free_b  = (uint64_t)vm.free_count * p;
    const uint64_t inact_b = (uint64_t)vm.inactive_count * p;
    const uint64_t wired_b = (uint64_t)vm.wire_count * p;
    const uint64_t comp_b  = (uint64_t)vm.compressor_page_count * p;
    if (total_mb) *total_mb = memsize / 1048576ull;
    if (avail_mb) *avail_mb = (free_b + inact_b) / 1048576ull;
    if (wired_mb) *wired_mb = wired_b / 1048576ull;
    if (comp_mb)  *comp_mb  = comp_b / 1048576ull;
    return true;
}

static void shm_init_defaults(sg_gov_shm *s) {
    memset(s, 0, sizeof(*s));
    s->magic   = SG_GOV_MAGIC;
    s->version = SG_GOV_VERSION;
    s->size    = (uint32_t)sizeof(*s);
    s->sys_cpu_temp_c_x10   = -1000;
    s->sys_gpu_temp_c_x10   = -1000;
    s->sys_vrm_temp_c_x10   = -1000;
    s->sys_pipe_temp_c_x10  = -1000;
    s->sys_phpc_w_x10       = -1;
    s->sys_xcpm_cpu_lvl     = -1;
    s->sys_xcpm_gpu_lvl     = -1;
    s->sys_cpu_speed_limit  = -1;
    s->sys_thermal_pressure = -1;
    s->sys_bdvt             = -1;
    s->sys_mem_pressure     = -1;
    s->sys_mem_headroom_pct = -1;
}

sg_gov *sg_gov_open(const char *shm_path) {
    sg_gov *g = calloc(1, sizeof(*g));
    if (g == NULL) {
        return NULL;
    }
    g->fd = -1;
    g->own_pid = (uint32_t)getpid();
    const char *env_off = getenv("SG_GOV");
    g->enabled = (env_off == NULL || atoi(env_off) != 0);
    g->last_local.parallel_stage = -1;
    g->last_local.cold_mode = -1;

    if (!g->enabled) {
        return g;
    }

    if (notify_register_check("com.apple.system.thermalpressurelevel", &g->therm_tok) == NOTIFY_STATUS_OK) {
        g->has_therm_tok = true;
    }

    const char *path = shm_path;
    if (path == NULL || path[0] == '\0') {
        path = getenv("SG_GOV_SHM");
    }
    if (path == NULL || path[0] == '\0') {
        path = SG_GOV_DEFAULT_PATH;
    }

    const int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd >= 0) {
        struct stat st;
        bool ok = (fstat(fd, &st) == 0);
        if (ok && (size_t)st.st_size < sizeof(sg_gov_shm)) {
            ok = (ftruncate(fd, (off_t)sizeof(sg_gov_shm)) == 0);
        }
        if (ok) {
            void *m = mmap(NULL, sizeof(sg_gov_shm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (m != MAP_FAILED) {
                g->fd = fd;
                g->shm = (sg_gov_shm *)m;
                if (g->shm->magic != SG_GOV_MAGIC || g->shm->version != SG_GOV_VERSION ||
                    g->shm->size != (uint32_t)sizeof(sg_gov_shm)) {
                    shm_init_defaults(g->shm);
                }
                store_u32(&g->shm->engine_pid, g->own_pid);
                store_u32(&g->shm->engine_phase, SG_GOV_PHASE_IDLE);
                store_u64(&g->shm->engine_heartbeat_ns, mono_ns());
                return g;
            }
        }
        close(fd);
    }
    return g;
}

void sg_gov_close(sg_gov *g) {
    if (g == NULL) {
        return;
    }
    if (g->has_therm_tok) {
        notify_cancel(g->therm_tok);
        g->has_therm_tok = false;
    }
    if (g->shm != NULL) {
        if (load_u32(&g->shm->engine_pid) == g->own_pid) {
            store_u32(&g->shm->engine_phase, SG_GOV_PHASE_IDLE);
            store_u32(&g->shm->engine_pid, 0);
            store_u64(&g->shm->engine_heartbeat_ns, mono_ns());
        }
        munmap(g->shm, sizeof(sg_gov_shm));
        g->shm = NULL;
    }
    if (g->fd >= 0) {
        close(g->fd);
        g->fd = -1;
    }
    free(g);
}

bool sg_gov_external_alive(const sg_gov *g) {
    if (g == NULL || !g->enabled || g->shm == NULL) {
        return false;
    }
    if (load_u32(&g->shm->gov_pid) == 0) {
        return false;
    }
    const uint64_t hb = load_u64(&g->shm->gov_heartbeat_ns);
    const uint64_t now = mono_ns();
    return hb != 0 && now >= hb && (now - hb) <= GOV_STALE_NS;
}

void sg_gov_safe_budgets(const sg_gov *g, double *vram_gib, double *host_gib) {
    if (g == NULL || !g->enabled) {
        return;
    }

    // 1. Honor explicit external governor caps if the helper is alive.
    if (sg_gov_external_alive(g)) {
        const uint32_t vcap = load_u32(&g->shm->cmd_max_vram_mb);
        const uint32_t hcap = load_u32(&g->shm->cmd_max_host_mb);
        if (vram_gib != NULL && vcap > 0) {
            const double vg = (double)vcap / 1024.0;
            if (vg < *vram_gib) *vram_gib = vg;
        }
        if (host_gib != NULL && hcap > 0) {
            const double hg = (double)hcap / 1024.0;
            if (hg < *host_gib) *host_gib = hg;
        }
    }

    // 2. Live Mach VM check: never wire past what macOS can hold without swap death.
    uint64_t total_mb = 0, avail_mb = 0, wired_mb = 0, comp_mb = 0;
    if (host_gib != NULL && query_mac_ram(&total_mb, &avail_mb, &wired_mb, &comp_mb)) {
        int32_t pressure = 1, headroom = 100;
        (void)sysctl_i32("kern.memorystatus_vm_pressure_level", &pressure);
        (void)sysctl_i32("kern.memorystatus_level", &headroom);
        // Reserve OS + active app headroom (3.0 GiB nominal, 4.0 GiB warn,
        // 5.0 GiB critical) plus existing wired + compressor footprint.
        const uint64_t reserve_mb = (pressure >= 4 || headroom <= 15) ? 5120ull
                                  : (pressure >= 2 || headroom <= 30) ? 4096ull
                                  : 3072ull;
        const uint64_t non_reclaimable_mb = wired_mb + comp_mb + reserve_mb;
        if (total_mb > non_reclaimable_mb) {
            const double safe_gib = (double)(total_mb - non_reclaimable_mb) / 1024.0;
            if (safe_gib < *host_gib) {
                fprintf(stderr, "gov: capping wired host pool %.2f -> %.2f GiB "
                                "(RAM %llu MiB total, %llu wired, %llu comp, pressure=%d, headroom=%d%%)\n",
                        *host_gib, safe_gib,
                        (unsigned long long)total_mb, (unsigned long long)wired_mb,
                        (unsigned long long)comp_mb, pressure, headroom);
                *host_gib = safe_gib;
            }
        } else {
            fprintf(stderr, "gov: RAM tight (%llu wired + %llu comp of %llu MiB); "
                            "capping wired host pool to 1.00 GiB\n",
                    (unsigned long long)wired_mb, (unsigned long long)comp_mb,
                    (unsigned long long)total_mb);
            if (*host_gib > 1.0) *host_gib = 1.0;
        }
    }
}

void sg_gov_set_footprint(sg_gov *g, uint32_t vram_mb, uint32_t host_wired_mb,
                          uint32_t ple_pages) {
    if (g == NULL || g->shm == NULL) return;
    store_u32(&g->shm->vram_budget_mb, vram_mb);
    store_u32(&g->shm->host_wired_mb, host_wired_mb);
    store_u32(&g->shm->ple_pages, ple_pages);
    store_u64(&g->shm->engine_heartbeat_ns, mono_ns());
}

void sg_gov_set_phase(sg_gov *g, sg_gov_phase phase) {
    if (g == NULL || g->shm == NULL) return;
    store_u32(&g->shm->engine_phase, (uint32_t)phase);
    store_u64(&g->shm->engine_heartbeat_ns, mono_ns());
}

// Lightweight 1 Hz standalone fallback when sengine-gov is not running:
// reads Darwin OSThermalPressureLevel, XCPM thermal levels, and VM pressure/
// headroom (zero IOKit overhead) and applies a smooth preventive brake.
static sg_gov_ctrl gov_local_eval(sg_gov *g, uint64_t now_ns, bool *want_trim) {
    *want_trim = false;
    if (now_ns - g->last_local_ns < GOV_LOCAL_POLL_NS) {
        return g->last_local;
    }
    g->last_local_ns = now_ns;

    int32_t cpu_lvl = -1, gpu_lvl = -1, mem_p = -1, headroom = -1, therm_p = -1;
    (void)sysctl_i32("machdep.xcpm.cpu_thermal_level", &cpu_lvl);
    (void)sysctl_i32("machdep.xcpm.gpu_thermal_level", &gpu_lvl);
    (void)sysctl_i32("kern.memorystatus_vm_pressure_level", &mem_p);
    (void)sysctl_i32("kern.memorystatus_level", &headroom);
    if (g->has_therm_tok) {
        uint64_t st = 0;
        if (notify_get_state(g->therm_tok, &st) == NOTIFY_STATUS_OK) {
            therm_p = (int32_t)st;
        }
    }

    sg_gov_ctrl c;
    memset(&c, 0, sizeof(c));
    c.parallel_stage = -1;
    c.cold_mode = -1;
    c.state = SG_GOV_STATE_NORMAL;

    // Darwin macOS OSThermalPressureLevel: 0=Nominal, 1=Moderate, 2=Heavy, 3=Trapping.
    // OSThermalPressure=1 is normal on the 2019 MBP at ~66C with CPU_Speed_Limit=100%,
    // and ml_batch buffers are statically allocated at startup, so shrinking ub_cap
    // saves 0 RAM while multiplying MoE PCIe H2D traffic by 8-32x.
    const int32_t peak = cpu_lvl > gpu_lvl ? cpu_lvl : gpu_lvl;
    if (therm_p >= 3 || peak >= 99) {
        c.state = SG_GOV_STATE_CRITICAL;
        c.brake_us = 100000;   // 100 ms cooldown pacing
        c.ub_cap = 256;
        c.parallel_stage = 0;  // stop CPU staging bursts stealing shared heat pipe
        c.cold_mode = 1;       // avoid swap churn
    } else if (therm_p >= 2 || peak >= 95) {
        c.state = SG_GOV_STATE_HOT;
        c.brake_us = 35000;    // 35 ms smooth preventive brake
        c.ub_cap = 0;
        c.parallel_stage = 0;
    } else if (peak >= 90) {
        c.state = SG_GOV_STATE_WARM;
        c.brake_us = 10000;    // 10 ms gentle brake
        c.ub_cap = 0;
    }

    // Memory pressure ladder: 1=Normal, 2=Warn, 4=Critical; headroom 0..100%.
    if (mem_p >= 4 || (headroom >= 0 && headroom <= 15)) {
        if (c.state < SG_GOV_STATE_CRITICAL) c.state = SG_GOV_STATE_CRITICAL;
        c.cold_mode = 1;
        *want_trim = true;
    } else if (mem_p >= 2 || (headroom >= 0 && headroom <= 30)) {
        if (c.state < SG_GOV_STATE_WARM) c.state = SG_GOV_STATE_WARM;
        *want_trim = true;
    }

    if (g->shm != NULL) {
        store_i32(&g->shm->sys_xcpm_cpu_lvl, cpu_lvl);
        store_i32(&g->shm->sys_xcpm_gpu_lvl, gpu_lvl);
        store_i32(&g->shm->sys_thermal_pressure, therm_p);
        store_i32(&g->shm->sys_mem_pressure, mem_p);
        store_i32(&g->shm->sys_mem_headroom_pct, headroom);
    }
    g->last_local = c;
    return c;
}

static void sleep_us(uint32_t us) {
    if (us == 0) return;
    if (us > GOV_MAX_BRAKE_US) us = GOV_MAX_BRAKE_US;
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000u);
    req.tv_nsec = (long)(us % 1000000u) * 1000L;
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {}
}

sg_gov_ctrl sg_gov_step(sg_gov *g, sg_gov_phase phase, uint64_t tokens_done,
                        uint32_t step_us, uint32_t cur_ub, uint32_t cache_hit_x10,
                        bool cur_parallel, bool cur_cold, bool apply_brake,
                        sg_gguf *gguf) {
    sg_gov_ctrl c;
    memset(&c, 0, sizeof(c));
    c.parallel_stage = -1;
    c.cold_mode = -1;
    if (g == NULL || !g->enabled) {
        return c;
    }

    const uint64_t now = mono_ns();
    const bool ext = sg_gov_external_alive(g);
    bool want_trim = false;

    if (ext) {
        if (!g->logged_attach) {
            fprintf(stderr, "gov: attached to external sengine-gov (pid %u)\n",
                    load_u32(&g->shm->gov_pid));
            g->logged_attach = true;
        }
        c.external_attached = true;
        c.state = load_u32(&g->shm->gov_state);
        c.brake_us = load_u32(&g->shm->cmd_brake_us);
        if (c.brake_us > GOV_MAX_BRAKE_US) c.brake_us = GOV_MAX_BRAKE_US;
        c.ub_cap = load_u32(&g->shm->cmd_ub_cap);
        const uint32_t ps = load_u32(&g->shm->cmd_parallel_stage);
        c.parallel_stage = ps == 1 ? 0 : ps == 2 ? 1 : -1;
        const uint32_t cm = load_u32(&g->shm->cmd_cold_mode);
        c.cold_mode = cm == 1 ? 1 : -1;
        const uint64_t tseq = load_u64(&g->shm->cmd_mem_trim_seq);
        if (tseq > g->local_trim_ack) {
            want_trim = true;
            g->local_trim_ack = tseq;
        }
    } else {
        if (g->logged_attach) {
            fprintf(stderr, "gov: external sengine-gov heartbeat stale; using local fallback\n");
            g->logged_attach = false;
        }
        c = gov_local_eval(g, now, &want_trim);
    }

    if (want_trim) {
        if (gguf != NULL) {
            sg_gguf_shed_cache(gguf);
        }
        c.trimmed = true;
    }

    if (g->shm != NULL) {
        const uint32_t tps_x100 = step_us > 0
            ? (uint32_t)((100000000ull + step_us / 2) / step_us)
            : 0u;
        store_u32(&g->shm->engine_pid, g->own_pid);
        store_u32(&g->shm->engine_phase, (uint32_t)phase);
        store_u64(&g->shm->tokens_done, tokens_done);
        store_u32(&g->shm->tok_per_s_x100, tps_x100);
        store_u32(&g->shm->last_step_us, step_us);
        store_u32(&g->shm->cache_hit_x10, cache_hit_x10);
        store_u32(&g->shm->cur_ub, cur_ub);
        store_u32(&g->shm->cur_brake_us, c.brake_us);
        store_u32(&g->shm->cur_parallel_stage, cur_parallel ? 1u : 0u);
        store_u32(&g->shm->cur_cold_mode, cur_cold ? 1u : 0u);
        if (c.trimmed) {
            store_u64(&g->shm->trim_ack_seq, g->local_trim_ack);
        }
        store_u64(&g->shm->engine_heartbeat_ns, now);
    }

    if (apply_brake && c.brake_us > 0) {
        sleep_us(c.brake_us);
    }
    return c;
}

const sg_gov_shm *sg_gov_shm_ptr(const sg_gov *g) {
    return g != NULL ? g->shm : NULL;
}
