// sengine-gov: standalone macOS thermal, VRAM, and RAM governor helper for sengine.
//
// Subcommands:
//   probe  [--json]                                       live hardware + VM snapshot
//   run    [--shm PATH] [--interval-ms 200] [--csv PATH]  5 Hz control loop over SHM
//   status [--shm PATH]                                   inspect live SHM state

mod fan;
mod gpu;
mod policy;
mod shm;
mod smc;
mod sys;

use fan::{FanController, FanWriteStatus};
use gpu::{GpuClient, GpuSnapshot};
use policy::{Decision, FanPolicyMode, Policy};
use shm::{
    monotonic_ns, SgGovShm, ShmRegion, FAN_MODE_CURVE, FAN_MODE_MANUAL, FAN_MODE_OFF,
    FAN_MODE_RO_FALLBACK, PHASE_DECODE, PHASE_PREFILL, SG_GOV_DEFAULT_PATH, SG_GOV_MAGIC,
    SG_GOV_VERSION,
};
use smc::{SmcClient, SmcSnapshot};
use sys::{SysClient, SysSnapshot};

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn kill(pid: i32, sig: i32) -> i32;
}

fn pid_exists(pid: u32) -> bool {
    pid != 0 && unsafe { kill(pid as i32, 0) } == 0
}

extern "C" fn on_sig(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        signal(2, on_sig); // SIGINT
        signal(15, on_sig); // SIGTERM
    }
}

fn fmt_opt_f1(v: Option<f64>, unit: &str) -> String {
    match v {
        Some(x) => format!("{x:.1}{unit}"),
        None => "n/a".to_string(),
    }
}

fn fmt_opt_i(v: Option<i32>, unit: &str) -> String {
    match v {
        Some(x) => format!("{x}{unit}"),
        None => "n/a".to_string(),
    }
}

fn fmt_opt_u(v: Option<u32>, unit: &str) -> String {
    match v {
        Some(x) => format!("{x}{unit}"),
        None => "n/a".to_string(),
    }
}

fn cmd_probe(json: bool) -> i32 {
    let smc_c = SmcClient::open();
    let gpu_c = GpuClient::open();
    let sys_c = SysClient::open();
    let fan_c = FanController::open();

    let smc = smc_c.as_ref().map(SmcClient::sample).unwrap_or_default();
    let gpu = gpu_c.as_ref().map(GpuClient::sample).unwrap_or_default();
    let sys = sys_c.sample();
    let (vram_cap, host_cap) = Policy::recommend_startup_budgets(&sys, &gpu);

    if json {
        println!(
            "{{\"smc\":{{\"avail\":{},\"cpu_c\":{},\"cpu_key\":\"{}\",\"gpu_c\":{},\"gpu_key\":\"{}\",\"vrm_c\":{},\"vrm_key\":\"{}\",\"pipe_c\":{},\"pipe_key\":\"{}\",\"cpu_w\":{},\"gpu_w\":{},\"phpc_w\":{},\"sys_w\":{},\"fan_rpm\":{},\"fan_pct\":{},\"bdvt\":{},\"lid_closed\":{}}},\"gpu\":{{\"avail\":{},\"temp_c\":{},\"power_w\":{},\"core_mhz\":{},\"mem_mhz\":{},\"act_pct\":{},\"vram_used_mb\":{},\"vram_free_mb\":{},\"gart_used_mb\":{},\"vram_evict_ms\":{}}},\"sys\":{{\"xcpm_cpu\":{},\"xcpm_gpu\":{},\"cpu_speed_limit\":{},\"thermal_pressure\":{},\"mem_pressure\":{},\"mem_headroom_pct\":{},\"ram_total_mb\":{},\"ram_avail_mb\":{},\"ram_wired_mb\":{},\"ram_comp_mb\":{},\"ram_ext_mb\":{},\"swap_used_mb\":{}}},\"recommended\":{{\"max_vram_mb\":{},\"max_host_mb\":{}}}}}",
            smc.available,
            json_opt_f(smc.cpu_temp_c), smc.cpu_temp_key,
            json_opt_f(smc.gpu_temp_c), smc.gpu_temp_key,
            json_opt_f(smc.vrm_temp_c), smc.vrm_temp_key,
            json_opt_f(smc.pipe_temp_c), smc.pipe_temp_key,
            json_opt_f(smc.cpu_w),
            json_opt_f(smc.gpu_w),
            json_opt_f(smc.phpc_w),
            json_opt_f(smc.sys_w),
            json_opt_f(smc.fan_rpm_avg),
            json_opt_f(smc.fan_pct_avg),
            json_opt_u8(smc.bdvt),
            json_opt_bool(smc.lid_closed),
            gpu.available,
            json_opt_f(gpu.temp_c),
            json_opt_f(gpu.total_power_w),
            json_opt_u32(gpu.core_clock_mhz),
            json_opt_u32(gpu.mem_clock_mhz),
            json_opt_u32(gpu.activity_pct),
            json_opt_u32(gpu.vram_in_use_mb),
            json_opt_u32(gpu.vram_free_mb),
            json_opt_u32(gpu.gart_used_mb),
            json_opt_u32(gpu.vram_evict_wait_ms),
            json_opt_i32(sys.xcpm_cpu_lvl),
            json_opt_i32(sys.xcpm_gpu_lvl),
            json_opt_i32(sys.cpu_speed_limit),
            json_opt_i32(sys.thermal_pressure),
            json_opt_i32(sys.mem_pressure),
            json_opt_i32(sys.mem_headroom_pct),
            sys.total_ram_mb,
            sys.mem_avail_mb,
            sys.mem_wired_mb,
            sys.mem_comp_mb,
            sys.mem_external_mb,
            sys.swap_used_mb,
            vram_cap,
            host_cap
        );
        return 0;
    }

    println!("=== sengine-gov hardware probe ===");
    println!(
        "AppleSMC ({}): CPU {} [{}] | GPU {} [{}] | VRM {} [{}] | Pipe {} [{}] | Chassis {}",
        if smc.available { "ok" } else { "unavail" },
        fmt_opt_f1(smc.cpu_temp_c, "C"),
        smc.cpu_temp_key,
        fmt_opt_f1(smc.gpu_temp_c, "C"),
        smc.gpu_temp_key,
        fmt_opt_f1(smc.vrm_temp_c, "C"),
        smc.vrm_temp_key,
        fmt_opt_f1(smc.pipe_temp_c, "C"),
        smc.pipe_temp_key,
        fmt_opt_f1(smc.chassis_temp_c, "C"),
    );
    println!(
        "Power & Fans : CPU {} | GPU {} | PHPC {} | Sys {} | Fans({}) {} ({}) [mode={} range={}..{}rpm] | BDVT={} | Lid={}",
        fmt_opt_f1(smc.cpu_w, "W"),
        fmt_opt_f1(smc.gpu_w, "W"),
        fmt_opt_f1(smc.phpc_w, "W"),
        fmt_opt_f1(smc.sys_w, "W"),
        smc.fan_count,
        fmt_opt_f1(smc.fan_rpm_avg, "rpm"),
        fmt_opt_f1(smc.fan_pct_avg, "%"),
        match smc.fan_manual {
            Some(true) => "manual",
            Some(false) => "auto",
            None => "n/a",
        },
        smc.fan_min_rpm_avg.map(|v| format!("{v:.0}")).unwrap_or_else(|| "?".into()),
        smc.fan_max_rpm_avg.map(|v| format!("{v:.0}")).unwrap_or_else(|| "?".into()),
        smc.bdvt.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
        match smc.lid_closed {
            Some(true) => "CLOSED",
            Some(false) => "open",
            None => "n/a",
        }
    );
    println!("Fan Control  : {}", fan_c.summary());
    println!(
        "AMD GPU ({}) : {} | {} | Core {} | Mem {} | Act {} | VRAM used {} free {} | GART {}/{} | EvictWait {}",
        if gpu.available { "ok" } else { "unavail" },
        fmt_opt_f1(gpu.temp_c, "C"),
        fmt_opt_f1(gpu.total_power_w, "W"),
        fmt_opt_u(gpu.core_clock_mhz, "MHz"),
        fmt_opt_u(gpu.mem_clock_mhz, "MHz"),
        fmt_opt_u(gpu.activity_pct, "%"),
        fmt_opt_u(gpu.vram_in_use_mb, "MiB"),
        fmt_opt_u(gpu.vram_free_mb, "MiB"),
        fmt_opt_u(gpu.gart_used_mb, "MiB"),
        fmt_opt_u(gpu.gart_size_mb, "MiB"),
        fmt_opt_u(gpu.vram_evict_wait_ms, "ms"),
    );
    println!(
        "macOS Thermal: XCPM cpu={} gpu={} | CPU_Speed_Limit={} | OSThermalPressure={}",
        fmt_opt_i(sys.xcpm_cpu_lvl, ""),
        fmt_opt_i(sys.xcpm_gpu_lvl, ""),
        fmt_opt_i(sys.cpu_speed_limit, "%"),
        fmt_opt_i(sys.thermal_pressure, ""),
    );
    println!(
        "macOS Memory : Total {}MiB | Avail {}MiB | Wired {}MiB | Comp {}MiB | FileCache {}MiB | Swap {}/{}MiB | Press={} | Headroom={}",
        sys.total_ram_mb,
        sys.mem_avail_mb,
        sys.mem_wired_mb,
        sys.mem_comp_mb,
        sys.mem_external_mb,
        sys.swap_used_mb,
        sys.swap_total_mb,
        fmt_opt_i(sys.mem_pressure, ""),
        fmt_opt_i(sys.mem_headroom_pct, "%"),
    );
    println!(
        "Recommended  : max_vram_mb={} (0=auto) | max_host_mb={} MiB",
        vram_cap, host_cap
    );
    0
}

fn json_opt_f(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.2}")).unwrap_or_else(|| "null".into())
}
fn json_opt_i32(v: Option<i32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}
fn json_opt_u32(v: Option<u32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}
fn json_opt_u8(v: Option<u8>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}
fn json_opt_bool(v: Option<bool>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn fan_mode_name(mode: u32) -> &'static str {
    match mode {
        FAN_MODE_OFF => "auto",
        FAN_MODE_CURVE => "curve",
        FAN_MODE_MANUAL => "manual",
        FAN_MODE_RO_FALLBACK => "ro_fallback",
        _ => "unknown",
    }
}

fn parse_fan_policy(s: &str) -> Option<FanPolicyMode> {
    match s {
        "off" => Some(FanPolicyMode::Off),
        "auto" => Some(FanPolicyMode::Auto),
        "curve" => Some(FanPolicyMode::Curve),
        "max" => Some(FanPolicyMode::Max),
        other => other.parse::<u32>().ok().map(FanPolicyMode::FixedRpm),
    }
}

fn publish_to_shm(
    s: &SgGovShm,
    dec: &Decision,
    smc: &SmcSnapshot,
    gpu: &GpuSnapshot,
    sys: &SysSnapshot,
    fan_mode_code: u32,
    fan_applied_rpm: u32,
) {
    let temp_x10 = |v: Option<f64>| -> i32 {
        v.map(|c| (c * 10.0).round() as i32).unwrap_or(-1000)
    };

    s.sys_cpu_temp_c_x10.store(temp_x10(smc.cpu_temp_c), Ordering::Relaxed);
    s.sys_gpu_temp_c_x10
        .store(temp_x10(smc.gpu_temp_c.or(gpu.temp_c)), Ordering::Relaxed);
    s.sys_vrm_temp_c_x10.store(temp_x10(smc.vrm_temp_c), Ordering::Relaxed);
    s.sys_pipe_temp_c_x10.store(temp_x10(smc.pipe_temp_c), Ordering::Relaxed);
    s.sys_phpc_w_x10.store(
        smc.phpc_w.map(|w| (w * 10.0).round() as i32).unwrap_or(-1),
        Ordering::Relaxed,
    );
    s.sys_xcpm_cpu_lvl.store(sys.xcpm_cpu_lvl.unwrap_or(-1), Ordering::Relaxed);
    s.sys_xcpm_gpu_lvl.store(sys.xcpm_gpu_lvl.unwrap_or(-1), Ordering::Relaxed);
    s.sys_cpu_speed_limit
        .store(sys.cpu_speed_limit.unwrap_or(-1), Ordering::Relaxed);
    s.sys_thermal_pressure
        .store(sys.thermal_pressure.unwrap_or(-1), Ordering::Relaxed);
    s.sys_bdvt
        .store(smc.bdvt.map(|v| v as i32).unwrap_or(-1), Ordering::Relaxed);
    s.sys_mem_pressure.store(sys.mem_pressure.unwrap_or(-1), Ordering::Relaxed);
    s.sys_mem_headroom_pct
        .store(sys.mem_headroom_pct.unwrap_or(-1), Ordering::Relaxed);
    s.sys_fan_rpm_avg
        .store(smc.fan_rpm_avg.map(|r| r.round().max(0.0) as u32).unwrap_or(0), Ordering::Relaxed);
    s.sys_gpu_vram_free_mb
        .store(gpu.vram_free_mb.unwrap_or(0), Ordering::Relaxed);
    s.sys_gpu_vram_evict_ms
        .store(gpu.vram_evict_wait_ms.unwrap_or(0), Ordering::Relaxed);
    s.sys_mem_avail_mb.store(sys.mem_avail_mb, Ordering::Relaxed);
    s.sys_mem_comp_mb.store(sys.mem_comp_mb, Ordering::Relaxed);
    s.sys_swap_used_mb.store(sys.swap_used_mb, Ordering::Relaxed);
    s.sys_fan_target_rpm.store(fan_applied_rpm, Ordering::Relaxed);
    s.sys_fan_mode.store(fan_mode_code, Ordering::Relaxed);

    s.cmd_brake_us.store(dec.brake_us, Ordering::Relaxed);
    s.cmd_ub_cap.store(dec.ub_cap, Ordering::Relaxed);
    s.cmd_parallel_stage.store(dec.parallel_stage, Ordering::Relaxed);
    s.cmd_cold_mode.store(dec.cold_mode, Ordering::Relaxed);
    s.cmd_max_vram_mb.store(dec.max_vram_mb, Ordering::Relaxed);
    s.cmd_max_host_mb.store(dec.max_host_mb, Ordering::Relaxed);
    s.cmd_mem_trim_seq.store(dec.trim_seq, Ordering::Relaxed);
    s.gov_state.store(dec.state, Ordering::Relaxed);
    s.gov_pid.store(std::process::id(), Ordering::Relaxed);
    // Publish heartbeat last with Release ordering so engine sees a consistent snapshot.
    s.gov_heartbeat_ns.store(monotonic_ns(), Ordering::Release);
}

fn cmd_run(
    shm_path: &str,
    interval_ms: u64,
    csv_path: Option<&str>,
    quiet: bool,
    max_ticks: Option<u64>,
    fan_mode: FanPolicyMode,
) -> i32 {
    install_signal_handlers();
    let reg = match ShmRegion::open(shm_path, true) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sengine-gov: {e}");
            return 1;
        }
    };
    let smc_c = SmcClient::open();
    let gpu_c = GpuClient::open();
    let sys_c = SysClient::open();
    let mut fan_c = FanController::open();
    let mut fan_ro_logged = false;
    let mut pol = Policy::new();

    let mut csv_file = match csv_path {
        Some(p) => match OpenOptions::new().create(true).append(true).open(p) {
            Ok(mut f) => {
                let _ = writeln!(
                    f,
                    "t_s,state,ram_band,reason,cpu_c,gpu_c,vrm_c,pipe_c,phpc_w,fan_rpm,fan_tgt_rpm,fan_mode,xcpm_cpu,xcpm_gpu,speed_lim,os_press,bdvt,mem_avail_mb,mem_comp_mb,swap_mb,headroom_pct,vram_free_mb,brake_us,ub_cap,trim_seq,eng_pid,eng_phase,tok_done,tok_s,eng_foot_mb"
                );
                Some(f)
            }
            Err(e) => {
                eprintln!("sengine-gov: cannot open csv {p}: {e}");
                return 1;
            }
        },
        None => None,
    };

    if !quiet {
        eprintln!(
            "sengine-gov: running pid={} shm={} interval={}ms (smc={} gpu={} fan={:?} [{}])",
            std::process::id(),
            shm_path,
            interval_ms,
            smc_c.is_some(),
            gpu_c.is_some(),
            fan_mode,
            fan_c.summary()
        );
    }

    let start = Instant::now();
    let mut last = Instant::now();
    let mut last_print = Instant::now() - Duration::from_secs(10);
    let mut ticks: u64 = 0;

    while !STOP.load(Ordering::SeqCst) {
        let now = Instant::now();
        let dt_s = if ticks == 0 {
            interval_ms as f64 / 1000.0
        } else {
            now.duration_since(last).as_secs_f64()
        };
        last = now;

        let s = reg.get();
        let eng_pid = s.engine_pid.load(Ordering::Acquire);
        let eng_hb = s.engine_heartbeat_ns.load(Ordering::Acquire);
        let eng_alive = eng_pid != 0
            && (monotonic_ns().saturating_sub(eng_hb) < 5_000_000_000 || pid_exists(eng_pid));
        let eng_phase = s.engine_phase.load(Ordering::Relaxed);
        let eng_active =
            eng_alive && (eng_phase == PHASE_PREFILL || eng_phase == PHASE_DECODE);

        let smc = smc_c.as_ref().map(SmcClient::sample).unwrap_or_default();
        let gpu = gpu_c.as_ref().map(GpuClient::sample).unwrap_or_default();
        let sys = sys_c.sample();
        let dec = pol.step_with_phase(dt_s, &smc, &gpu, &sys, eng_active, fan_mode);

        let (fan_mode_code, fan_applied_rpm) = match fan_mode {
            FanPolicyMode::Off => (FAN_MODE_OFF, 0),
            FanPolicyMode::Auto => {
                if fan_c.available() {
                    let _ = fan_c.release_to_auto();
                }
                (FAN_MODE_OFF, 0)
            }
            FanPolicyMode::Curve | FanPolicyMode::Max | FanPolicyMode::FixedRpm(_) => {
                let nominal_mode = if matches!(fan_mode, FanPolicyMode::Curve) {
                    FAN_MODE_CURVE
                } else {
                    FAN_MODE_MANUAL
                };
                match dec.fan_target_pct {
                    None => {
                        let _ = fan_c.restore_saved();
                        (
                            if fan_c.write_blocked {
                                FAN_MODE_RO_FALLBACK
                            } else {
                                nominal_mode
                            },
                            0,
                        )
                    }
                    Some(pct) => {
                        let status = match fan_mode {
                            FanPolicyMode::FixedRpm(rpm) => fan_c.set_target_rpm(rpm),
                            _ => fan_c.set_target_pct(pct),
                        };
                        match status {
                            FanWriteStatus::Applied { avg_rpm }
                            | FanWriteStatus::SkippedDeadband { avg_rpm } => {
                                (nominal_mode, avg_rpm)
                            }
                            FanWriteStatus::ReadOnlyFallback(reason) => {
                                if !fan_ro_logged && !quiet {
                                    eprintln!("sengine-gov: fan control fallback (read-only): {reason}");
                                    fan_ro_logged = true;
                                }
                                (FAN_MODE_RO_FALLBACK, 0)
                            }
                            FanWriteStatus::Unavailable(reason) => {
                                if !fan_ro_logged && !quiet {
                                    eprintln!("sengine-gov: fan control unavailable: {reason}");
                                    fan_ro_logged = true;
                                }
                                (FAN_MODE_RO_FALLBACK, 0)
                            }
                            FanWriteStatus::AutoRestored => (FAN_MODE_OFF, 0),
                        }
                    }
                }
            }
        };

        publish_to_shm(s, &dec, &smc, &gpu, &sys, fan_mode_code, fan_applied_rpm);

        let tok_done = s.tokens_done.load(Ordering::Relaxed);
        let tok_s = s.tok_per_s_x100.load(Ordering::Relaxed) as f64 / 100.0;
        let eng_mem = if eng_alive {
            SysClient::proc_mem(eng_pid)
        } else {
            None
        };

        if let Some(f) = csv_file.as_mut() {
            let _ = writeln!(
                f,
                "{:.2},{},{},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.0},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{}",
                start.elapsed().as_secs_f64(),
                ShmRegion::state_name(dec.state),
                dec.ram_band.as_str(),
                dec.reason,
                smc.cpu_temp_c.unwrap_or(-1.0),
                smc.gpu_temp_c.or(gpu.temp_c).unwrap_or(-1.0),
                smc.vrm_temp_c.unwrap_or(-1.0),
                smc.pipe_temp_c.unwrap_or(-1.0),
                smc.phpc_w.unwrap_or(-1.0),
                smc.fan_rpm_avg.unwrap_or(0.0),
                fan_applied_rpm,
                fan_mode_name(fan_mode_code),
                sys.xcpm_cpu_lvl.unwrap_or(-1),
                sys.xcpm_gpu_lvl.unwrap_or(-1),
                sys.cpu_speed_limit.unwrap_or(-1),
                sys.thermal_pressure.unwrap_or(-1),
                smc.bdvt.map(|v| v as i32).unwrap_or(-1),
                sys.mem_avail_mb,
                sys.mem_comp_mb,
                sys.swap_used_mb,
                sys.mem_headroom_pct.unwrap_or(-1),
                gpu.vram_free_mb.unwrap_or(0),
                dec.brake_us,
                dec.ub_cap,
                dec.trim_seq,
                if eng_alive { eng_pid } else { 0 },
                if eng_alive { ShmRegion::phase_name(eng_phase) } else { "none" },
                tok_done,
                tok_s,
                eng_mem.map(|m| m.phys_footprint_mb).unwrap_or(0),
            );
            let _ = f.flush();
        }

        if !quiet && now.duration_since(last_print) >= Duration::from_secs(1) {
            last_print = now;
            eprintln!(
                "[{:6.1}s] {:8} ram={:6} ({:14}) | CPU {:4.1}C GPU {:4.1}C VRM {:4.1}C Pipe {:4.1}C PHPC {:4.1}W Fan {:4.0}->{}({}) | XCPM {}/{} Spd {}% | Avail {}M Comp {}M Swap {}M Hr {}% | brake={:.1}ms ub={} trim={} | eng={}",
                start.elapsed().as_secs_f64(),
                ShmRegion::state_name(dec.state),
                dec.ram_band.as_str(),
                dec.reason,
                smc.cpu_temp_c.unwrap_or(0.0),
                smc.gpu_temp_c.or(gpu.temp_c).unwrap_or(0.0),
                smc.vrm_temp_c.unwrap_or(0.0),
                smc.pipe_temp_c.unwrap_or(0.0),
                smc.phpc_w.unwrap_or(0.0),
                smc.fan_rpm_avg.unwrap_or(0.0),
                fan_applied_rpm,
                fan_mode_name(fan_mode_code),
                sys.xcpm_cpu_lvl.unwrap_or(-1),
                sys.xcpm_gpu_lvl.unwrap_or(-1),
                sys.cpu_speed_limit.unwrap_or(-1),
                sys.mem_avail_mb,
                sys.mem_comp_mb,
                sys.swap_used_mb,
                sys.mem_headroom_pct.unwrap_or(-1),
                dec.brake_us as f64 / 1000.0,
                dec.ub_cap,
                dec.trim_seq,
                if eng_alive {
                    format!(
                        "pid={} {} tok={} {:.2}t/s foot={}M",
                        eng_pid,
                        ShmRegion::phase_name(eng_phase),
                        tok_done,
                        tok_s,
                        eng_mem.map(|m| m.phys_footprint_mb).unwrap_or(0)
                    )
                } else {
                    "detached".to_string()
                }
            );
        }

        ticks += 1;
        if let Some(m) = max_ticks {
            if ticks >= m {
                break;
            }
        }
        thread::sleep(Duration::from_millis(interval_ms));
    }

    // Always restore fans before exiting.
    let _ = fan_c.restore_saved();

    // Clear active brake & mark governor detached on clean shutdown.
    let s = reg.get();
    s.cmd_brake_us.store(0, Ordering::Relaxed);
    s.cmd_ub_cap.store(0, Ordering::Relaxed);
    s.cmd_parallel_stage.store(0, Ordering::Relaxed);
    s.cmd_cold_mode.store(0, Ordering::Relaxed);
    s.sys_fan_target_rpm.store(0, Ordering::Relaxed);
    s.sys_fan_mode.store(FAN_MODE_OFF, Ordering::Relaxed);
    s.gov_heartbeat_ns.store(0, Ordering::Release);
    if !quiet {
        eprintln!("sengine-gov: stopped cleanly (fans restored)");
    }
    0
}

fn cmd_fan(arg: &str) -> i32 {
    let smc_c = SmcClient::open();
    let mut fan_c = FanController::open();
    match arg {
        "status" => {
            let smc = smc_c.as_ref().map(SmcClient::sample).unwrap_or_default();
            println!("=== sengine-gov fan status ===");
            println!(
                "Fans    : count={} avg={} ({}) mode={} range={}..{} rpm",
                smc.fan_count,
                fmt_opt_f1(smc.fan_rpm_avg, "rpm"),
                fmt_opt_f1(smc.fan_pct_avg, "%"),
                match smc.fan_manual {
                    Some(true) => "manual",
                    Some(false) => "auto",
                    None => "n/a",
                },
                smc.fan_min_rpm_avg.map(|v| format!("{v:.0}")).unwrap_or_else(|| "?".into()),
                smc.fan_max_rpm_avg.map(|v| format!("{v:.0}")).unwrap_or_else(|| "?".into()),
            );
            println!("Control : {}", fan_c.summary());
            for f in fan_c.fans() {
                println!(
                    "  F{}: target={} mode={} range={}..{} rpm (global_FS={})",
                    f.index,
                    f.target_key,
                    f.mode_key.as_deref().unwrap_or("FS!"),
                    f.min_rpm,
                    f.max_rpm,
                    fan_c.has_global_mode()
                );
            }
            0
        }
        "auto" => match fan_c.release_to_auto() {
            FanWriteStatus::AutoRestored => {
                println!("sengine-gov: fans released to automatic control");
                0
            }
            FanWriteStatus::ReadOnlyFallback(r) => {
                eprintln!("sengine-gov: fan write blocked (try sudo): {r}");
                1
            }
            FanWriteStatus::Unavailable(r) => {
                eprintln!("sengine-gov: fan control unavailable: {r}");
                1
            }
            _ => 0,
        },
        "max" => {
            let res = fan_c.set_target_pct(100.0);
            // Keep target written only if explicitly requested via CLI; prevent Drop restore.
            if let FanWriteStatus::Applied { avg_rpm } | FanWriteStatus::SkippedDeadband { avg_rpm } = res {
                println!("sengine-gov: fans set to max ({avg_rpm} rpm avg); run `sengine-gov fan auto` to restore");
                std::mem::forget(fan_c);
                0
            } else {
                eprintln!("sengine-gov: failed to set max fan speed: {res:?}");
                1
            }
        }
        other => {
            let Ok(rpm) = other.parse::<u32>() else {
                eprintln!("usage: sengine-gov fan [status|auto|max|<rpm>]");
                return 1;
            };
            let res = fan_c.set_target_rpm(rpm);
            if let FanWriteStatus::Applied { avg_rpm } | FanWriteStatus::SkippedDeadband { avg_rpm } = res {
                println!("sengine-gov: fans set to {avg_rpm} rpm avg; run `sengine-gov fan auto` to restore");
                std::mem::forget(fan_c);
                0
            } else {
                eprintln!("sengine-gov: failed to set fan RPM {rpm}: {res:?}");
                1
            }
        }
    }
}

fn cmd_status(shm_path: &str) -> i32 {
    let reg = match ShmRegion::open(shm_path, false) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sengine-gov: cannot open {shm_path}: {e}");
            return 1;
        }
    };
    let s = reg.get();
    if s.magic.load(Ordering::Acquire) != SG_GOV_MAGIC
        || s.version.load(Ordering::Acquire) != SG_GOV_VERSION
    {
        eprintln!("sengine-gov: {shm_path} has invalid header");
        return 1;
    }
    let now = monotonic_ns();
    let gov_hb = s.gov_heartbeat_ns.load(Ordering::Acquire);
    let eng_hb = s.engine_heartbeat_ns.load(Ordering::Acquire);
    let gov_age_ms = if gov_hb > 0 {
        now.saturating_sub(gov_hb) / 1_000_000
    } else {
        u64::MAX
    };
    let eng_age_ms = if eng_hb > 0 {
        now.saturating_sub(eng_hb) / 1_000_000
    } else {
        u64::MAX
    };
    let t_str = |v: i32| -> String {
        if v <= -999 {
            "n/a".into()
        } else {
            format!("{:.1}C", v as f64 / 10.0)
        }
    };

    println!("=== sengine-gov status ({shm_path}) ===");
    println!(
        "Governor : pid={} state={} alive={} (age {}ms)",
        s.gov_pid.load(Ordering::Relaxed),
        ShmRegion::state_name(s.gov_state.load(Ordering::Relaxed)),
        gov_age_ms < 3000,
        if gov_age_ms == u64::MAX { 0 } else { gov_age_ms }
    );
    println!(
        "Levers   : brake={:.1}ms ub_cap={} par={} cold={} trim_seq={} (ack={}) caps=vram:{}M/host:{}M",
        s.cmd_brake_us.load(Ordering::Relaxed) as f64 / 1000.0,
        s.cmd_ub_cap.load(Ordering::Relaxed),
        s.cmd_parallel_stage.load(Ordering::Relaxed),
        s.cmd_cold_mode.load(Ordering::Relaxed),
        s.cmd_mem_trim_seq.load(Ordering::Relaxed),
        s.trim_ack_seq.load(Ordering::Relaxed),
        s.cmd_max_vram_mb.load(Ordering::Relaxed),
        s.cmd_max_host_mb.load(Ordering::Relaxed),
    );
    let eng_pid = s.engine_pid.load(Ordering::Relaxed);
    let eng_alive = eng_pid != 0 && (eng_age_ms < 5000 || pid_exists(eng_pid));
    println!(
        "Engine   : pid={} phase={} alive={} (age {}ms) | tok={} ({:.2} tok/s, last {:.1}ms) | hit={:.1}% | vram={}M host={}M",
        eng_pid,
        ShmRegion::phase_name(s.engine_phase.load(Ordering::Relaxed)),
        eng_alive,
        if eng_age_ms == u64::MAX { 0 } else { eng_age_ms },
        s.tokens_done.load(Ordering::Relaxed),
        s.tok_per_s_x100.load(Ordering::Relaxed) as f64 / 100.0,
        s.last_step_us.load(Ordering::Relaxed) as f64 / 1000.0,
        s.cache_hit_x10.load(Ordering::Relaxed) as f64 / 10.0,
        s.vram_budget_mb.load(Ordering::Relaxed),
        s.host_wired_mb.load(Ordering::Relaxed),
    );
    println!(
        "Sensors  : CPU {} GPU {} VRM {} Pipe {} | PHPC {:.1}W | Fan {}rpm (tgt={} mode={}) | XCPM {}/{} | Spd {}% | Press {} | BDVT {}",
        t_str(s.sys_cpu_temp_c_x10.load(Ordering::Relaxed)),
        t_str(s.sys_gpu_temp_c_x10.load(Ordering::Relaxed)),
        t_str(s.sys_vrm_temp_c_x10.load(Ordering::Relaxed)),
        t_str(s.sys_pipe_temp_c_x10.load(Ordering::Relaxed)),
        s.sys_phpc_w_x10.load(Ordering::Relaxed) as f64 / 10.0,
        s.sys_fan_rpm_avg.load(Ordering::Relaxed),
        s.sys_fan_target_rpm.load(Ordering::Relaxed),
        fan_mode_name(s.sys_fan_mode.load(Ordering::Relaxed)),
        s.sys_xcpm_cpu_lvl.load(Ordering::Relaxed),
        s.sys_xcpm_gpu_lvl.load(Ordering::Relaxed),
        s.sys_cpu_speed_limit.load(Ordering::Relaxed),
        s.sys_thermal_pressure.load(Ordering::Relaxed),
        s.sys_bdvt.load(Ordering::Relaxed),
    );
    println!(
        "Memory   : Avail {}MiB Comp {}MiB Swap {}MiB | Press {} | Headroom {}% | VRAM free {}MiB evict {}ms",
        s.sys_mem_avail_mb.load(Ordering::Relaxed),
        s.sys_mem_comp_mb.load(Ordering::Relaxed),
        s.sys_swap_used_mb.load(Ordering::Relaxed),
        s.sys_mem_pressure.load(Ordering::Relaxed),
        s.sys_mem_headroom_pct.load(Ordering::Relaxed),
        s.sys_gpu_vram_free_mb.load(Ordering::Relaxed),
        s.sys_gpu_vram_evict_ms.load(Ordering::Relaxed),
    );
    0
}

fn usage() -> i32 {
    eprintln!(
        "usage: sengine-gov <command> [options]\n\
         \n\
         commands:\n\
           probe  [--json]                                       live SMC + GPU + XCPM + VM snapshot\n\
           run    [--shm PATH] [--interval-ms N] [--csv PATH]    run external thermal/RAM/fan governor loop\n\
                  [--fan curve|auto|max|off|<rpm>] [--quiet] [--ticks N]\n\
           fan    [status|auto|max|<rpm>]                        inspect or set SMC fan mode\n\
           status [--shm PATH]                                   inspect live shared-memory state"
    );
    1
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        std::process::exit(usage());
    }
    let default_shm = std::env::var("SG_GOV_SHM").unwrap_or_else(|_| SG_GOV_DEFAULT_PATH.to_string());
    let rc = match args[1].as_str() {
        "probe" => {
            let json = args[2..].iter().any(|a| a == "--json");
            cmd_probe(json)
        }
        "run" => {
            let mut shm_path = default_shm;
            let mut interval_ms: u64 = 200;
            let mut csv_path: Option<String> = None;
            let mut quiet = false;
            let mut max_ticks: Option<u64> = None;
            let mut fan_mode = FanPolicyMode::Curve;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--shm" if i + 1 < args.len() => {
                        shm_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--interval-ms" if i + 1 < args.len() => {
                        interval_ms = args[i + 1].parse().unwrap_or(200).clamp(50, 5000);
                        i += 2;
                    }
                    "--csv" if i + 1 < args.len() => {
                        csv_path = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--ticks" if i + 1 < args.len() => {
                        max_ticks = args[i + 1].parse().ok();
                        i += 2;
                    }
                    "--fan" if i + 1 < args.len() => {
                        fan_mode = parse_fan_policy(&args[i + 1])
                            .unwrap_or_else(|| std::process::exit(usage()));
                        i += 2;
                    }
                    "--quiet" => {
                        quiet = true;
                        i += 1;
                    }
                    _ => std::process::exit(usage()),
                }
            }
            cmd_run(
                &shm_path,
                interval_ms,
                csv_path.as_deref(),
                quiet,
                max_ticks,
                fan_mode,
            )
        }
        "fan" => {
            let arg = args.get(2).map(|s| s.as_str()).unwrap_or("status");
            cmd_fan(arg)
        }
        "status" => {
            let mut shm_path = default_shm;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--shm" && i + 1 < args.len() {
                    shm_path = args[i + 1].clone();
                    i += 2;
                } else {
                    std::process::exit(usage());
                }
            }
            cmd_status(&shm_path)
        }
        _ => usage(),
    };
    std::process::exit(rc);
}
