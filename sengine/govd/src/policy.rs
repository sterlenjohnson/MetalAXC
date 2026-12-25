// Pure predictive thermal + 4-state anti-swap-death RAM controller.
//
// Goal: keep the 2019 16" MacBook Pro (i9-9880H + Radeon Pro 5600M, 16 GB RAM)
// smoothly below macOS's 800 MHz SMC PROCHOT wall and out of compressor/swap
// death by acting 3 seconds ahead of sensor peaks and trimming GGUF mmap UBC
// pages before memorystatus triggers Jetsam / swap thrashing.

use crate::gpu::GpuSnapshot;
use crate::shm::{STATE_CRITICAL, STATE_HOT, STATE_NORMAL, STATE_WARM};
use crate::smc::SmcSnapshot;
use crate::sys::SysSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamBand {
    Green,
    Yellow,
    Orange,
    Red,
}

impl RamBand {
    pub fn as_str(self) -> &'static str {
        match self {
            RamBand::Green => "GREEN",
            RamBand::Yellow => "YELLOW",
            RamBand::Orange => "ORANGE",
            RamBand::Red => "RED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanPolicyMode {
    Off,
    Auto,
    Curve,
    Max,
    FixedRpm(u32),
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct Decision {
    pub state: u32,
    pub ram_band: RamBand,
    pub brake_us: u32,
    pub ub_cap: u32,         // 0 = uncapped
    pub parallel_stage: u32, // 0 = auto, 1 = force serial
    pub cold_mode: u32,      // 0 = auto, 1 = force cold admission
    pub max_vram_mb: u32,    // 0 = auto
    pub max_host_mb: u32,    // 0 = auto
    pub trim_seq: u64,
    pub fan_target_pct: Option<f64>, // None = release to saved/auto
    pub fan_target_rpm: u32,
    pub cpu_pred_c: f64,
    pub gpu_pred_c: f64,
    pub vrm_pred_c: f64,
    pub pipe_pred_c: f64,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Copy, Default)]
struct EmaDeriv {
    ema: f64,
    slope: f64, // deg/s
    init: bool,
}

impl EmaDeriv {
    fn update(&mut self, val: Option<f64>, dt_s: f64) -> f64 {
        let Some(v) = val else {
            return if self.init { self.ema } else { 0.0 };
        };
        if !self.init || dt_s <= 0.0 {
            self.ema = v;
            self.slope = 0.0;
            self.init = true;
            return v;
        }
        let alpha = (dt_s / 1.0).clamp(0.10, 0.55);
        let prev = self.ema;
        self.ema = prev + alpha * (v - prev);
        let inst_slope = ((self.ema - prev) / dt_s).clamp(-6.0, 6.0);
        self.slope = 0.70 * self.slope + 0.30 * inst_slope;
        // Look 3 seconds ahead, only amplifying positive heating trends.
        let lookahead = if self.slope > 0.0 {
            (self.slope * 3.0).min(8.0)
        } else {
            0.0
        };
        self.ema + lookahead
    }
}

pub struct Policy {
    cpu_f: EmaDeriv,
    gpu_f: EmaDeriv,
    vrm_f: EmaDeriv,
    pipe_f: EmaDeriv,
    cur_brake_us: f64,
    cur_fan_pct: f64,
    fan_manual_engaged: bool,
    fan_cooldown_s: f64,
    trim_seq: u64,
    last_trim_s: f64,
    elapsed_s: f64,
    prev_swapouts: Option<u64>,
    prev_vram_evict_ms: Option<u32>,
}

impl Policy {
    pub fn new() -> Self {
        Self {
            cpu_f: EmaDeriv::default(),
            gpu_f: EmaDeriv::default(),
            vrm_f: EmaDeriv::default(),
            pipe_f: EmaDeriv::default(),
            cur_brake_us: 0.0,
            cur_fan_pct: 0.0,
            fan_manual_engaged: false,
            fan_cooldown_s: 0.0,
            trim_seq: 0,
            last_trim_s: -100.0,
            elapsed_s: 0.0,
            prev_swapouts: None,
            prev_vram_evict_ms: None,
        }
    }

    pub fn recommend_startup_budgets(sys: &SysSnapshot, gpu: &GpuSnapshot) -> (u32, u32) {
        // Only impose a host cap when RAM is actually tight/pressured;
        // otherwise return 0 (auto) so the engine's own budget applies.
        let floor_mb: u32 = 2560;
        let head = sys.mem_avail_mb.saturating_sub(floor_mb);
        let mem_p = sys.mem_pressure.unwrap_or(1);
        let headroom = sys.mem_headroom_pct.unwrap_or(100);
        let max_host_mb = if mem_p >= 4 {
            head.clamp(2048, 3584)
        } else if mem_p >= 2 || headroom < 25 {
            head.clamp(2560, 5120)
        } else {
            0
        };
        // On AMD Navi 12 (5600M, 8176 MiB physical VRAM), driver `vramFreeBytes`
        // excludes orphaned/reclaimable pools. Use `vram_in_use_mb` instead and
        // only cap when another GPU client (e.g. display on dGPU) holds > 1.6 GiB.
        let max_vram_mb = if let Some(in_use_mb) = gpu.vram_in_use_mb {
            if in_use_mb > 1600 {
                8176u32.saturating_sub(in_use_mb).saturating_sub(512).max(3584)
            } else {
                0
            }
        } else {
            0
        };
        (max_vram_mb, max_host_mb)
    }

    #[allow(dead_code)]
    pub fn step(
        &mut self,
        dt_s: f64,
        smc: &SmcSnapshot,
        gpu: &GpuSnapshot,
        sys: &SysSnapshot,
    ) -> Decision {
        self.step_with_phase(dt_s, smc, gpu, sys, false, FanPolicyMode::Curve)
    }

    pub fn step_with_phase(
        &mut self,
        dt_s: f64,
        smc: &SmcSnapshot,
        gpu: &GpuSnapshot,
        sys: &SysSnapshot,
        engine_active: bool,
        fan_mode: FanPolicyMode,
    ) -> Decision {
        let dt = dt_s.clamp(0.05, 5.0);
        self.elapsed_s += dt;

        let gpu_temp = smc.gpu_temp_c.or(gpu.temp_c);
        let cpu_pred = self.cpu_f.update(smc.cpu_temp_c, dt);
        let gpu_pred = self.gpu_f.update(gpu_temp, dt);
        let vrm_pred = self.vrm_f.update(smc.vrm_temp_c, dt);
        let pipe_pred = self.pipe_f.update(smc.pipe_temp_c, dt);

        let xcpm_cpu = sys.xcpm_cpu_lvl.unwrap_or(0);
        let xcpm_gpu = sys.xcpm_gpu_lvl.unwrap_or(0);
        let os_press = sys.thermal_pressure.unwrap_or(0);
        let speed_lim = sys.cpu_speed_limit.unwrap_or(100);
        let bdvt = smc.bdvt.unwrap_or(0);
        let phpc_w = smc.phpc_w.unwrap_or(0.0);

        // ---- Thermal band --------------------------------------------------
        let mut therm_state = STATE_NORMAL;
        let mut target_brake_us: f64 = 0.0;
        let mut reason = "nominal";

        let no_smc_cpu = smc.cpu_temp_c.is_none();
        let no_smc_gpu = gpu_temp.is_none();
        let xcpm_cpu_hot = xcpm_cpu >= 88 && (no_smc_cpu || cpu_pred >= 82.0);
        let xcpm_gpu_hot = xcpm_gpu >= 75 && (no_smc_gpu || gpu_pred >= 76.0);
        let xcpm_cpu_warm = xcpm_cpu >= 78 && (no_smc_cpu || cpu_pred >= 75.0);
        let xcpm_gpu_warm = xcpm_gpu >= 55 && (no_smc_gpu || gpu_pred >= 70.0);

        if bdvt != 0
            || os_press >= 3
            || speed_lim < 55
            || cpu_pred >= 94.0
            || gpu_pred >= 88.0
            || vrm_pred >= 93.0
            || pipe_pred >= 83.0
        {
            therm_state = STATE_CRITICAL;
            target_brake_us = if bdvt != 0 || os_press >= 3 {
                140_000.0
            } else {
                95_000.0
            };
            reason = if bdvt != 0 {
                "bd_prochot"
            } else if vrm_pred >= 93.0 {
                "vrm_critical"
            } else if gpu_pred >= 88.0 {
                "gpu_critical"
            } else if speed_lim < 55 {
                "cpu_speed_limit"
            } else {
                "thermal_critical"
            };
        } else if os_press >= 2
            || speed_lim < 80
            || cpu_pred >= 89.0
            || gpu_pred >= 83.0
            || vrm_pred >= 88.0
            || pipe_pred >= 78.0
            || xcpm_cpu_hot
            || xcpm_gpu_hot
        {
            therm_state = STATE_HOT;
            // Proportional brake inside HOT band (20..65 ms).
            let excess = [
                (cpu_pred - 89.0) / 5.0,
                (gpu_pred - 83.0) / 5.0,
                (vrm_pred - 88.0) / 5.0,
                (pipe_pred - 78.0) / 5.0,
                if xcpm_cpu_hot { (xcpm_cpu as f64 - 88.0) / 12.0 } else { 0.0 },
                if speed_lim < 80 { 0.7 } else { 0.0 },
                if os_press >= 2 { 0.8 } else { 0.0 },
            ]
            .into_iter()
            .fold(0.0_f64, f64::max)
            .clamp(0.0, 1.0);
            target_brake_us = 20_000.0 + excess * 45_000.0;
            reason = if vrm_pred >= 88.0 {
                "vrm_hot"
            } else if gpu_pred >= 83.0 {
                "gpu_hot"
            } else if pipe_pred >= 78.0 {
                "heatpipe_hot"
            } else {
                "cpu_hot"
            };
        } else if os_press >= 1
            || speed_lim < 95
            || cpu_pred >= 82.0
            || gpu_pred >= 76.0
            || vrm_pred >= 80.0
            || pipe_pred >= 72.0
            || xcpm_cpu_warm
            || xcpm_gpu_warm
            || (phpc_w > 78.0 && (cpu_pred >= 78.0 || gpu_pred >= 72.0))
        {
            therm_state = STATE_WARM;
            let excess = [
                (cpu_pred - 82.0) / 7.0,
                (gpu_pred - 76.0) / 7.0,
                (vrm_pred - 80.0) / 8.0,
                (pipe_pred - 72.0) / 6.0,
                if xcpm_cpu_warm { (xcpm_cpu as f64 - 78.0) / 15.0 } else { 0.0 },
                if os_press >= 1 { 0.35 } else { 0.0 },
            ]
            .into_iter()
            .fold(0.0_f64, f64::max)
            .clamp(0.0, 1.0);
            target_brake_us = 4_000.0 + excess * 12_000.0;
            reason = if phpc_w > 78.0 {
                "rail_power_warm"
            } else if vrm_pred >= 80.0 {
                "vrm_warm"
            } else {
                "thermal_warm"
            };
        }

        // ---- 4-state Anti-Swap-Death RAM & VRAM state machine --------------
        let swapouts_delta = match self.prev_swapouts {
            Some(prev) => sys.swapouts_total.saturating_sub(prev),
            None => 0,
        };
        self.prev_swapouts = Some(sys.swapouts_total);

        let vram_evict_delta = match (self.prev_vram_evict_ms, gpu.vram_evict_wait_ms) {
            (Some(prev), Some(cur)) => cur.saturating_sub(prev),
            _ => 0,
        };
        self.prev_vram_evict_ms = gpu.vram_evict_wait_ms;

        let mem_p = sys.mem_pressure.unwrap_or(1);
        let head_pct = sys.mem_headroom_pct.unwrap_or(50);

        let ram_band = if mem_p >= 4 || head_pct < 10 || (sys.mem_avail_mb > 0 && sys.mem_avail_mb < 700) {
            RamBand::Red
        } else if mem_p >= 2
            || swapouts_delta >= 64
            || vram_evict_delta > 5
            || head_pct < 13
            || (sys.mem_avail_mb > 0 && sys.mem_avail_mb < 1000)
        {
            RamBand::Orange
        } else if head_pct < 35
            || sys.mem_comp_mb >= 3500
            || (sys.mem_avail_mb > 0 && sys.mem_avail_mb < 2800)
        {
            RamBand::Yellow
        } else {
            RamBand::Green
        };

        let ram_state = match ram_band {
            RamBand::Green => STATE_NORMAL,
            RamBand::Yellow => STATE_WARM,
            RamBand::Orange => STATE_HOT,
            RamBand::Red => STATE_CRITICAL,
        };

        if ram_band == RamBand::Red {
            if target_brake_us < 80_000.0 {
                target_brake_us = 80_000.0;
                reason = "ram_red";
            }
        } else if ram_band == RamBand::Orange {
            if target_brake_us < 18_000.0 {
                target_brake_us = 18_000.0;
                reason = if vram_evict_delta > 5 {
                    "vram_eviction"
                } else {
                    "ram_orange"
                };
            }
        }

        // Request GGUF mmap page-cache trim whenever RAM is Yellow+ (rate-limited).
        let trim_cooldown = match ram_band {
            RamBand::Red => 1.5,
            RamBand::Orange => 3.0,
            RamBand::Yellow => 6.0,
            RamBand::Green => 30.0,
        };
        if (ram_band != RamBand::Green || sys.mem_external_mb >= 3072)
            && self.elapsed_s - self.last_trim_s >= trim_cooldown
        {
            self.trim_seq += 1;
            self.last_trim_s = self.elapsed_s;
        }

        // Asymmetric slew on brake_us: fast attack (catch spikes), smooth release.
        if target_brake_us > self.cur_brake_us {
            let max_up = 40_000.0 * (dt / 0.2).max(1.0);
            self.cur_brake_us = (self.cur_brake_us + max_up).min(target_brake_us);
        } else {
            let max_down = 6_000.0 * (dt / 0.2).max(1.0);
            self.cur_brake_us = (self.cur_brake_us - max_down).max(target_brake_us);
        }

        let state = therm_state.max(ram_state);
        let ub_cap = match state {
            STATE_CRITICAL => 256,
            _ => 0,
        };
        let parallel_stage = match state {
            STATE_HOT | STATE_CRITICAL => 1, // force serial staging to cut CPU thermal burst
            _ => 0,
        };
        let cold_mode = match state {
            STATE_WARM | STATE_HOT | STATE_CRITICAL => 1, // skip swap churn, reduce PCIe/VRM heat
            _ => 0,
        };
        let (max_vram_mb, max_host_mb) = Self::recommend_startup_budgets(sys, gpu);

        // ---- Predictive fan curve ------------------------------------------
        let min_rpm = smc.fan_min_rpm_avg.unwrap_or(1800.0);
        let max_rpm = smc.fan_max_rpm_avg.unwrap_or(5250.0).max(min_rpm);
        let (fan_target_pct, fan_target_rpm) = match fan_mode {
            FanPolicyMode::Off | FanPolicyMode::Auto => {
                self.cur_fan_pct = 0.0;
                self.fan_manual_engaged = false;
                self.fan_cooldown_s = 0.0;
                (None, 0)
            }
            FanPolicyMode::Max => {
                self.cur_fan_pct = 100.0;
                self.fan_manual_engaged = true;
                self.fan_cooldown_s = 0.0;
                (Some(100.0), max_rpm.round() as u32)
            }
            FanPolicyMode::FixedRpm(rpm) => {
                let bounded = (rpm as f64).clamp(min_rpm, max_rpm);
                let pct = if max_rpm > min_rpm {
                    (bounded - min_rpm) / (max_rpm - min_rpm) * 100.0
                } else {
                    100.0
                };
                self.cur_fan_pct = pct;
                self.fan_manual_engaged = true;
                self.fan_cooldown_s = 0.0;
                (Some(pct), bounded.round() as u32)
            }
            FanPolicyMode::Curve => {
                let mut hot_c = 0.0_f64;
                if cpu_pred > 0.0 {
                    hot_c = hot_c.max(cpu_pred);
                }
                if gpu_pred > 0.0 {
                    hot_c = hot_c.max(gpu_pred + 4.0);
                }
                if vrm_pred > 0.0 {
                    hot_c = hot_c.max(vrm_pred + 2.0);
                }
                if pipe_pred > 0.0 {
                    hot_c = hot_c.max(pipe_pred + 10.0);
                }

                // Piecewise linear target %: <=55C->0%, 65C->55%, 75C->78%, >=84C->100%.
                let curve_pct = if hot_c <= 55.0 {
                    0.0
                } else if hot_c < 65.0 {
                    (hot_c - 55.0) / 10.0 * 55.0
                } else if hot_c < 75.0 {
                    55.0 + (hot_c - 65.0) / 10.0 * 23.0
                } else if hot_c < 84.0 {
                    78.0 + (hot_c - 75.0) / 9.0 * 22.0
                } else {
                    100.0
                };

                let mut raw_target = curve_pct;
                if bdvt != 0 || state == STATE_CRITICAL {
                    raw_target = 100.0;
                } else if engine_active {
                    raw_target = raw_target.max(55.0);
                }

                if bdvt != 0 || state == STATE_CRITICAL {
                    self.cur_fan_pct = 100.0;
                    self.fan_manual_engaged = true;
                    self.fan_cooldown_s = 0.0;
                    (Some(100.0), max_rpm.round() as u32)
                } else if engine_active || hot_c >= 62.0 {
                    self.fan_cooldown_s = 0.0;
                    if !self.fan_manual_engaged {
                        self.cur_fan_pct = raw_target;
                        self.fan_manual_engaged = true;
                    } else if raw_target > self.cur_fan_pct {
                        let max_up = 25.0 * dt;
                        self.cur_fan_pct = (self.cur_fan_pct + max_up).min(raw_target);
                    } else {
                        let max_down = 6.0 * dt;
                        self.cur_fan_pct = (self.cur_fan_pct - max_down).max(raw_target);
                    }
                    let rpm = (min_rpm + (max_rpm - min_rpm) * (self.cur_fan_pct / 100.0))
                        .round() as u32;
                    (Some(self.cur_fan_pct), rpm)
                } else if self.fan_manual_engaged {
                    self.fan_cooldown_s += dt;
                    let max_down = 6.0 * dt;
                    self.cur_fan_pct = (self.cur_fan_pct - max_down).max(raw_target);
                    if self.fan_cooldown_s >= 10.0 {
                        self.fan_manual_engaged = false;
                        self.fan_cooldown_s = 0.0;
                        self.cur_fan_pct = 0.0;
                        (None, 0)
                    } else {
                        let rpm = (min_rpm + (max_rpm - min_rpm) * (self.cur_fan_pct / 100.0))
                            .round() as u32;
                        (Some(self.cur_fan_pct), rpm)
                    }
                } else {
                    self.cur_fan_pct = 0.0;
                    (None, 0)
                }
            }
        };

        Decision {
            state,
            ram_band,
            brake_us: self.cur_brake_us.round().clamp(0.0, 250_000.0) as u32,
            ub_cap,
            parallel_stage,
            cold_mode,
            max_vram_mb,
            max_host_mb,
            trim_seq: self.trim_seq,
            fan_target_pct,
            fan_target_rpm,
            cpu_pred_c: cpu_pred,
            gpu_pred_c: gpu_pred,
            vrm_pred_c: vrm_pred,
            pipe_pred_c: pipe_pred,
            reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cool_inputs() -> (SmcSnapshot, GpuSnapshot, SysSnapshot) {
        let smc = SmcSnapshot {
            available: true,
            cpu_temp_c: Some(60.0),
            gpu_temp_c: Some(55.0),
            vrm_temp_c: Some(58.0),
            pipe_temp_c: Some(50.0),
            phpc_w: Some(40.0),
            bdvt: Some(0),
            ..Default::default()
        };
        let gpu = GpuSnapshot {
            available: true,
            temp_c: Some(55.0),
            vram_free_mb: Some(7200),
            vram_evict_wait_ms: Some(0),
            ..Default::default()
        };
        let sys = SysSnapshot {
            xcpm_cpu_lvl: Some(20),
            xcpm_gpu_lvl: Some(15),
            cpu_speed_limit: Some(100),
            thermal_pressure: Some(0),
            mem_pressure: Some(1),
            mem_headroom_pct: Some(65),
            total_ram_mb: 16384,
            mem_avail_mb: 6500,
            mem_comp_mb: 1200,
            ..Default::default()
        };
        (smc, gpu, sys)
    }

    #[test]
    fn nominal_stays_unthrottled() {
        let mut p = Policy::new();
        let (smc, gpu, sys) = cool_inputs();
        let d = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d.state, STATE_NORMAL);
        assert_eq!(d.ram_band, RamBand::Green);
        assert_eq!(d.brake_us, 0);
        assert_eq!(d.ub_cap, 0);
        assert_eq!(d.parallel_stage, 0);
        assert_eq!(d.cold_mode, 0);
    }

    #[test]
    fn bd_prochot_triggers_immediate_critical_brake() {
        let mut p = Policy::new();
        let (mut smc, gpu, sys) = cool_inputs();
        smc.bdvt = Some(1);
        let d1 = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d1.state, STATE_CRITICAL);
        assert_eq!(d1.reason, "bd_prochot");
        assert!(d1.brake_us >= 35_000);
        assert_eq!(d1.ub_cap, 256);
        assert_eq!(d1.parallel_stage, 1);
        assert_eq!(d1.cold_mode, 1);
    }

    #[test]
    fn vrm_rise_triggers_warm_and_hot_before_prochot() {
        let mut p = Policy::new();
        let (mut smc, gpu, sys) = cool_inputs();
        smc.vrm_temp_c = Some(83.0);
        let dw = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(dw.state, STATE_WARM);
        assert!(dw.brake_us > 0);
        assert_eq!(dw.cold_mode, 1);

        smc.vrm_temp_c = Some(90.0);
        let dh = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(dh.state, STATE_HOT);
        assert_eq!(dh.ub_cap, 0);
        assert_eq!(dh.parallel_stage, 1);
    }

    #[test]
    fn ram_pressure_escalates_and_trims_with_cooldown() {
        let mut p = Policy::new();
        let (smc, gpu, mut sys) = cool_inputs();
        sys.mem_headroom_pct = Some(25);
        sys.mem_comp_mb = 4200;
        let d1 = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d1.ram_band, RamBand::Yellow);
        assert_eq!(d1.trim_seq, 1);

        // Next 200 ms step should respect trim cooldown.
        let d2 = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d2.trim_seq, 1);

        // Swapouts escalate immediately to Orange.
        sys.swapouts_total = 128;
        let d3 = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d3.ram_band, RamBand::Orange);
        assert_eq!(d3.state, STATE_HOT);
        assert!(d3.brake_us >= 15_000);

        // Critical memory pressure -> Red.
        sys.mem_pressure = Some(4);
        let d4 = p.step(0.2, &smc, &gpu, &sys);
        assert_eq!(d4.ram_band, RamBand::Red);
        assert_eq!(d4.state, STATE_CRITICAL);
    }

    #[test]
    fn smooth_release_when_cooled() {
        let mut p = Policy::new();
        let (mut smc, gpu, sys) = cool_inputs();
        smc.cpu_temp_c = Some(96.0);
        for _ in 0..4 {
            p.step(0.2, &smc, &gpu, &sys);
        }
        let hot = p.step(0.2, &smc, &gpu, &sys);
        assert!(hot.brake_us >= 80_000);

        smc.cpu_temp_c = Some(60.0);
        let mut prev = hot.brake_us;
        for _ in 0..40 {
            let d = p.step(0.2, &smc, &gpu, &sys);
            assert!(d.brake_us <= prev);
            prev = d.brake_us;
        }
        assert_eq!(prev, 0);
    }

    #[test]
    fn fan_curve_preemptive_floor_and_bdvt() {
        let mut p = Policy::new();
        let (mut smc, gpu, sys) = cool_inputs();
        smc.fan_min_rpm_avg = Some(1800.0);
        smc.fan_max_rpm_avg = Some(5250.0);

        // Cool + idle -> auto (None)
        let d_idle = p.step_with_phase(0.2, &smc, &gpu, &sys, false, FanPolicyMode::Curve);
        assert!(d_idle.fan_target_pct.is_none());
        assert_eq!(d_idle.fan_target_rpm, 0);

        // Cool + active inference -> preemptive 55% floor immediately
        let d_act = p.step_with_phase(0.2, &smc, &gpu, &sys, true, FanPolicyMode::Curve);
        assert!((d_act.fan_target_pct.unwrap() - 55.0).abs() < 1e-6);
        assert!(d_act.fan_target_rpm >= 3600);

        // Rising CPU/GPU hits 100% before thermal critical
        smc.cpu_temp_c = Some(85.0);
        for _ in 0..10 {
            p.step_with_phase(0.5, &smc, &gpu, &sys, true, FanPolicyMode::Curve);
        }
        let d_hot = p.step_with_phase(0.5, &smc, &gpu, &sys, true, FanPolicyMode::Curve);
        assert!((d_hot.fan_target_pct.unwrap() - 100.0).abs() < 1e-6);
        assert_eq!(d_hot.fan_target_rpm, 5250);

        // BD PROCHOT -> immediate 100%
        let mut p2 = Policy::new();
        let (mut smc2, gpu2, sys2) = cool_inputs();
        smc2.bdvt = Some(1);
        let d_bd = p2.step_with_phase(0.2, &smc2, &gpu2, &sys2, false, FanPolicyMode::Curve);
        assert_eq!(d_bd.fan_target_pct, Some(100.0));
    }

    #[test]
    fn fan_curve_cooldown_hold_and_release() {
        let mut p = Policy::new();
        let (mut smc, gpu, sys) = cool_inputs();
        smc.cpu_temp_c = Some(50.0);
        smc.gpu_temp_c = Some(48.0);
        smc.vrm_temp_c = Some(45.0);
        smc.pipe_temp_c = Some(42.0);
        // Engage via active inference
        let d0 = p.step_with_phase(0.2, &smc, &gpu, &sys, true, FanPolicyMode::Curve);
        assert!(d0.fan_target_pct.unwrap() >= 55.0);
        // Hold for < 10 s after going idle
        let d_hold = p.step_with_phase(5.0, &smc, &gpu, &sys, false, FanPolicyMode::Curve);
        assert!(d_hold.fan_target_pct.is_some());
        // Release after >= 10 s total cooldown
        let d_rel = p.step_with_phase(5.5, &smc, &gpu, &sys, false, FanPolicyMode::Curve);
        assert!(d_rel.fan_target_pct.is_none());
        assert_eq!(d_rel.fan_target_rpm, 0);
    }
}
