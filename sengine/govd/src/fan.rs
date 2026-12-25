// Safe AppleSMC fan controller matching ChargeGuard/SMCFanController.swift.
//
// Supports both:
//   - Older Intel Macs with global `FS! ` (`ui16` 2-byte bitmask) mode key.
//   - T2 Intel Macs like MacBookPro16,4 with per-fan `F{i}Md` (`ui8 ` 1-byte)
//     and `F{i}Tg` (`flt ` LE f32 or `fpe2` BE u16<<2) keys.
//
// Safety invariants:
//   - Saves original `FS! ` / `F{i}Md` / `F{i}Tg` bytes BEFORE the first write.
//   - Unconditionally restores saved state on `Drop`, clean shutdown, or when
//     releasing fans after cooldown.
//   - Gracefully falls back to read-only telemetry mode when non-root / SMC
//     returns permission denied (never fails the daemon).

use crate::smc::{encode_rpm_bytes, fourcc, SmcClient, SmcKeyInfo, SmcWriteError};

const RPM_DEADBAND: u32 = 50;

#[derive(Debug, Clone)]
pub struct FanInfo {
    pub index: usize,
    pub target_key: String,
    pub target_info: SmcKeyInfo,
    pub mode_key: Option<String>,
    pub mode_info: Option<SmcKeyInfo>,
    pub min_rpm: u32,
    pub max_rpm: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FanWriteStatus {
    Applied { avg_rpm: u32 },
    SkippedDeadband { avg_rpm: u32 },
    AutoRestored,
    Unavailable(String),
    ReadOnlyFallback(String),
}

#[inline]
pub fn is_rpm_type(info: SmcKeyInfo) -> bool {
    (info.data_type == fourcc("flt ") && info.data_size == 4)
        || (info.data_type == fourcc("fpe2") && info.data_size == 2)
}

#[inline]
pub fn is_global_mode(info: SmcKeyInfo) -> bool {
    info.is_writable() && info.data_size == 2 && info.data_type == fourcc("ui16")
}

#[inline]
pub fn is_per_fan_mode(info: SmcKeyInfo) -> bool {
    info.is_writable()
        && info.data_size == 1
        && (info.data_type == fourcc("ui8 ") || info.data_type == fourcc("ui8\0"))
}

#[inline]
pub fn clamp_fan_rpm(rpm: u32, min_rpm: u32, max_rpm: u32) -> u32 {
    let lo = min_rpm;
    let hi = max_rpm.max(lo);
    rpm.clamp(lo, hi)
}

#[inline]
pub fn pct_to_rpm(pct: f64, min_rpm: u32, max_rpm: u32) -> u32 {
    let p = pct.clamp(0.0, 100.0) / 100.0;
    let lo = min_rpm as f64;
    let hi = (max_rpm.max(min_rpm)) as f64;
    (lo + (hi - lo) * p).round().max(0.0) as u32
}

#[inline]
pub fn within_deadband(prev: &[u32], next: &[u32], deadband: u32) -> bool {
    prev.len() == next.len()
        && prev
            .iter()
            .zip(next.iter())
            .all(|(a, b)| a.abs_diff(*b) <= deadband)
}

pub struct FanController {
    smc: Option<SmcClient>,
    global_mode_info: Option<SmcKeyInfo>,
    fans: Vec<FanInfo>,
    saved_global_mode: Option<Vec<u8>>,
    saved_fan_modes: Vec<(String, SmcKeyInfo, Vec<u8>)>,
    saved_fan_targets: Vec<(String, SmcKeyInfo, Vec<u8>)>,
    last_written_rpm: Vec<u32>,
    manual_active: bool,
    pub write_blocked: bool,
    blocked_reason: String,
}

impl FanController {
    pub fn open() -> Self {
        let smc = SmcClient::open();
        let mut fc = Self {
            smc,
            global_mode_info: None,
            fans: Vec::new(),
            saved_global_mode: None,
            saved_fan_modes: Vec::new(),
            saved_fan_targets: Vec::new(),
            last_written_rpm: Vec::new(),
            manual_active: false,
            write_blocked: false,
            blocked_reason: String::new(),
        };
        fc.discover();
        fc
    }

    fn discover(&mut self) {
        let Some(smc) = self.smc.as_ref() else {
            self.blocked_reason = "AppleSMC unavailable".to_string();
            return;
        };
        let global_info = smc.key_info("FS! ").filter(|i| is_global_mode(*i));
        let fnum = match smc.read_u8("FNum") {
            Some(n) => (n as usize).min(8),
            None => {
                self.blocked_reason = "FNum key unavailable".to_string();
                return;
            }
        };
        let mut fans = Vec::new();
        for i in 0..fnum {
            let tg_key = format!("F{i}Tg");
            let md_key = format!("F{i}Md");
            let mn_key = format!("F{i}Mn");
            let mx_key = format!("F{i}Mx");

            let Some(tg_info) = smc.key_info(&tg_key) else {
                continue;
            };
            if !tg_info.is_writable() || !is_rpm_type(tg_info) {
                continue;
            }
            let md_info = smc.key_info(&md_key).filter(|m| is_per_fan_mode(*m));
            if global_info.is_none() && md_info.is_none() {
                continue;
            }
            let min_rpm = smc
                .read_f64(&mn_key)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v.round() as u32)
                .unwrap_or(1500);
            let max_rpm = smc
                .read_f64(&mx_key)
                .filter(|v| v.is_finite() && *v > 500.0)
                .map(|v| v.round() as u32)
                .unwrap_or(5500)
                .max(min_rpm);
            fans.push(FanInfo {
                index: i,
                target_key: tg_key,
                target_info: tg_info,
                mode_key: if md_info.is_some() {
                    Some(md_key)
                } else {
                    None
                },
                mode_info: md_info,
                min_rpm,
                max_rpm,
            });
        }
        if fans.is_empty() {
            self.blocked_reason =
                "No writable fan target/mode keys exposed (may require root)".to_string();
        }
        self.global_mode_info = global_info;
        self.fans = fans;
    }

    pub fn available(&self) -> bool {
        self.smc.is_some() && !self.fans.is_empty() && !self.write_blocked
    }

    pub fn fans(&self) -> &[FanInfo] {
        &self.fans
    }

    pub fn has_global_mode(&self) -> bool {
        self.global_mode_info.is_some()
    }

    pub fn summary(&self) -> String {
        if self.write_blocked {
            return format!("read-only fallback ({})", self.blocked_reason);
        }
        if self.fans.is_empty() {
            return if self.blocked_reason.is_empty() {
                "no controllable fans detected".to_string()
            } else {
                self.blocked_reason.clone()
            };
        }
        let mode = if self.global_mode_info.is_some() {
            "FS! global"
        } else {
            "per-fan F*Md"
        };
        let ranges: Vec<String> = self
            .fans
            .iter()
            .map(|f| format!("F{}: {}..{} rpm", f.index, f.min_rpm, f.max_rpm))
            .collect();
        format!("{} fan(s) via {mode} ({})", self.fans.len(), ranges.join(", "))
    }

    fn save_originals_once(&mut self) {
        let Some(smc) = self.smc.as_ref() else {
            return;
        };
        if let Some(ginfo) = self.global_mode_info {
            if self.saved_global_mode.is_none() {
                if let Some((_dt, sz, b)) = smc.read_raw("FS! ") {
                    if sz == ginfo.data_size {
                        self.saved_global_mode = Some(b[..sz as usize].to_vec());
                    }
                }
            }
        }
        if self.saved_fan_targets.is_empty() {
            for f in &self.fans {
                if let Some((_dt, sz, b)) = smc.read_raw(&f.target_key) {
                    if sz == f.target_info.data_size {
                        self.saved_fan_targets
                            .push((f.target_key.clone(), f.target_info, b[..sz as usize].to_vec()));
                    }
                }
            }
        }
        if self.global_mode_info.is_none() && self.saved_fan_modes.is_empty() {
            for f in &self.fans {
                if let (Some(mk), Some(mi)) = (&f.mode_key, f.mode_info) {
                    if let Some((_dt, sz, b)) = smc.read_raw(mk) {
                        if sz == mi.data_size {
                            self.saved_fan_modes
                                .push((mk.clone(), mi, b[..sz as usize].to_vec()));
                        }
                    }
                }
            }
        }
    }

    fn apply_targets(&mut self, targets: Vec<u32>) -> FanWriteStatus {
        if self.write_blocked {
            return FanWriteStatus::ReadOnlyFallback(self.blocked_reason.clone());
        }
        if self.smc.is_none() || self.fans.is_empty() {
            return FanWriteStatus::Unavailable(self.blocked_reason.clone());
        }
        let avg_rpm = if targets.is_empty() {
            0
        } else {
            (targets.iter().map(|&v| v as u64).sum::<u64>() / targets.len() as u64) as u32
        };
        if self.manual_active && within_deadband(&self.last_written_rpm, &targets, RPM_DEADBAND) {
            return FanWriteStatus::SkippedDeadband { avg_rpm };
        }

        self.save_originals_once();

        let Some(smc) = self.smc.as_ref() else {
            return FanWriteStatus::Unavailable("AppleSMC unavailable".to_string());
        };
        let mut mode_val: u16 = if self.global_mode_info.is_some() {
            self.saved_global_mode
                .as_ref()
                .filter(|b| b.len() == 2)
                .map(|b| u16::from_be_bytes([b[0], b[1]]))
                .unwrap_or(0)
        } else {
            0
        };

        let mut wrote_any = false;
        for (fan, &rpm) in self.fans.iter().zip(targets.iter()) {
            let Some(bytes) = encode_rpm_bytes(rpm, fan.target_info) else {
                continue;
            };
            if let Err(e) = smc.write_raw(&fan.target_key, fan.target_info, &bytes) {
                return self.handle_write_err(e, wrote_any);
            }
            wrote_any = true;
            if self.global_mode_info.is_some() {
                mode_val |= 1u16 << (fan.index as u16);
            } else if let (Some(mk), Some(mi)) = (&fan.mode_key, fan.mode_info) {
                if let Err(e) = smc.write_raw(mk, mi, &[1u8]) {
                    return self.handle_write_err(e, wrote_any);
                }
            }
        }
        if let Some(ginfo) = self.global_mode_info {
            let mb = mode_val.to_be_bytes();
            if let Err(e) = smc.write_raw("FS! ", ginfo, &mb) {
                return self.handle_write_err(e, wrote_any);
            }
        }

        self.last_written_rpm = targets;
        self.manual_active = true;
        FanWriteStatus::Applied { avg_rpm }
    }

    fn handle_write_err(&mut self, err: SmcWriteError, wrote_any: bool) -> FanWriteStatus {
        let msg = err.to_string();
        if err.is_permission_denied() {
            self.write_blocked = true;
            self.blocked_reason = msg.clone();
            if wrote_any {
                let _ = self.restore_saved();
            }
            return FanWriteStatus::ReadOnlyFallback(msg);
        }
        if wrote_any {
            let _ = self.restore_saved();
        }
        FanWriteStatus::Unavailable(msg)
    }

    pub fn set_target_pct(&mut self, pct: f64) -> FanWriteStatus {
        let targets: Vec<u32> = self
            .fans
            .iter()
            .map(|f| pct_to_rpm(pct, f.min_rpm, f.max_rpm))
            .collect();
        self.apply_targets(targets)
    }

    pub fn set_target_rpm(&mut self, rpm: u32) -> FanWriteStatus {
        let targets: Vec<u32> = self
            .fans
            .iter()
            .map(|f| clamp_fan_rpm(rpm, f.min_rpm, f.max_rpm))
            .collect();
        self.apply_targets(targets)
    }

    pub fn restore_saved(&mut self) -> bool {
        let has_saved = self.saved_global_mode.is_some()
            || !self.saved_fan_modes.is_empty()
            || !self.saved_fan_targets.is_empty();
        if !has_saved {
            self.manual_active = false;
            self.last_written_rpm.clear();
            return true;
        }
        let mut ok = true;
        if let Some(smc) = self.smc.as_ref() {
            if let (Some(ginfo), Some(bytes)) =
                (self.global_mode_info, self.saved_global_mode.as_ref())
            {
                if smc.write_raw("FS! ", ginfo, bytes).is_err() {
                    ok = false;
                }
            }
            for (key, info, bytes) in &self.saved_fan_targets {
                if smc.write_raw(key, *info, bytes).is_err() {
                    ok = false;
                }
            }
            for (key, info, bytes) in &self.saved_fan_modes {
                if smc.write_raw(key, *info, bytes).is_err() {
                    ok = false;
                }
            }
        }
        self.saved_global_mode = None;
        self.saved_fan_modes.clear();
        self.saved_fan_targets.clear();
        self.last_written_rpm.clear();
        self.manual_active = false;
        ok
    }

    pub fn release_to_auto(&mut self) -> FanWriteStatus {
        if self.write_blocked {
            return FanWriteStatus::ReadOnlyFallback(self.blocked_reason.clone());
        }
        if self.smc.is_none() || self.fans.is_empty() {
            return FanWriteStatus::Unavailable(self.blocked_reason.clone());
        }
        // If we have saved state from before our first write, restore it.
        if self.saved_global_mode.is_some()
            || !self.saved_fan_modes.is_empty()
            || !self.saved_fan_targets.is_empty()
        {
            self.restore_saved();
        }
        // Explicitly force mode keys to 0 (Auto) as required for `fan auto`.
        let Some(smc) = self.smc.as_ref() else {
            return FanWriteStatus::Unavailable("AppleSMC unavailable".to_string());
        };
        if let Some(ginfo) = self.global_mode_info {
            if let Err(e) = smc.write_raw("FS! ", ginfo, &[0u8, 0u8]) {
                return self.handle_write_err(e, false);
            }
        } else {
            for fan in &self.fans {
                if let (Some(mk), Some(mi)) = (&fan.mode_key, fan.mode_info) {
                    if let Err(e) = smc.write_raw(mk, mi, &[0u8]) {
                        return self.handle_write_err(e, false);
                    }
                }
            }
        }
        self.last_written_rpm.clear();
        self.manual_active = false;
        FanWriteStatus::AutoRestored
    }
}

impl Drop for FanController {
    fn drop(&mut self) {
        if self.manual_active
            || self.saved_global_mode.is_some()
            || !self.saved_fan_modes.is_empty()
            || !self.saved_fan_targets.is_empty()
        {
            let _ = self.restore_saved();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_and_pct_mapping_asymmetric_fans() {
        // Real MacBookPro16,4 fan bounds: F0 1836..5453, F1 1700..5049.
        assert_eq!(clamp_fan_rpm(500, 1836, 5453), 1836);
        assert_eq!(clamp_fan_rpm(9000, 1836, 5453), 5453);
        assert_eq!(clamp_fan_rpm(4000, 1836, 5453), 4000);

        assert_eq!(pct_to_rpm(0.0, 1836, 5453), 1836);
        assert_eq!(pct_to_rpm(100.0, 1836, 5453), 5453);
        assert_eq!(pct_to_rpm(50.0, 1836, 5453), 3645);

        assert_eq!(pct_to_rpm(0.0, 1700, 5049), 1700);
        assert_eq!(pct_to_rpm(100.0, 1700, 5049), 5049);
        assert_eq!(pct_to_rpm(50.0, 1700, 5049), 3375);

        assert_eq!(pct_to_rpm(120.0, 1700, 5049), 5049);
        assert_eq!(pct_to_rpm(-10.0, 1700, 5049), 1700);
    }

    #[test]
    fn deadband_suppression() {
        assert!(within_deadband(&[3500, 3200], &[3540, 3150], RPM_DEADBAND));
        assert!(!within_deadband(&[3500, 3200], &[3560, 3200], RPM_DEADBAND));
        assert!(!within_deadband(&[3500], &[3500, 3200], RPM_DEADBAND));
    }
}
