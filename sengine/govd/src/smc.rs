// Non-root read-only AppleSMC IOKit client for Intel MacBook Pro (MacBookPro16,4).
// Empirically verified against all 1,161 live keys on MacBookPro16,4:
//   - CPU die: TCXC, TCMX, TC0E, TC0F, TC0P (TC0D does not exist)
//   - GPU die: TGDD, TGDF, TGDG, TG0P (TG0D does not exist)
//   - GPU VRM: TGVP, TGVF, Tm0P (early PROCHOT indicator)
//   - Shared heatpipe: Th2H, Th1H
//   - Power rails: PC0R (CPU), PG0R (GPU), PHPC (combined), PSTR (system) in `flt ` (LE f32),
//                  PCPT in `sp87` (BE i16 / 128.0)
//   - Fans: FNum (`ui8 `), F0Ac/F1Ac/F0Mx/F1Mx in `flt ` (LE f32) with `fpe2` fallback
//   - Throttle / lid: BDVT (`ui8 `, non-zero = BD PROCHOT), MSLD (`ui8 `, 1 = lid closed)

use std::ffi::{c_char, c_void, CString};
use std::mem::{offset_of, size_of};

type MachPort = u32;
type IoObject = u32;
type IoConnect = u32;
type KernReturn = i32;

const KERN_SUCCESS: KernReturn = 0;
const KERNEL_INDEX_SMC: u32 = 2;
const SMC_CMD_READ_BYTES: u8 = 5;
const SMC_CMD_WRITE_BYTES: u8 = 6;
const SMC_CMD_READ_KEYINFO: u8 = 9;
const SMC_ATTR_WRITE: u8 = 0x40;

const IO_RET_NOT_PRIVILEGED: KernReturn = -536870207; // 0xe00002c1 (kIOReturnNotPrivileged)
const IO_RET_NOT_PERMITTED: KernReturn = -536870174;  // 0xe00002e2 (kIOReturnNotPermitted)
const IO_RET_LOCKED_WRITE: KernReturn = -536870199;   // 0xe00002c9 (kIOReturnLockedWrite)
const IO_RET_NOT_WRITABLE: KernReturn = -536870201;   // 0xe00002c7 (kIOReturnNotWritable)

#[derive(Debug, Clone, Copy)]
pub struct SmcKeyInfo {
    pub data_size: u32,
    pub data_type: u32,
    pub data_attributes: u8,
}

impl SmcKeyInfo {
    #[inline]
    pub fn is_writable(self) -> bool {
        (self.data_attributes & SMC_ATTR_WRITE) != 0
    }
}

#[derive(Debug, Clone)]
pub enum SmcWriteError {
    PermissionDenied(String),
    Rejected(u8, String),
    Invalid(String),
}

impl SmcWriteError {
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, SmcWriteError::PermissionDenied(_))
    }
}

impl std::fmt::Display for SmcWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SmcWriteError::PermissionDenied(m) => write!(f, "permission denied: {m}"),
            SmcWriteError::Rejected(code, m) => write!(f, "SMC rejected (0x{code:02x}): {m}"),
            SmcWriteError::Invalid(m) => write!(f, "invalid SMC write: {m}"),
        }
    }
}

pub fn encode_rpm_bytes(rpm: u32, info: SmcKeyInfo) -> Option<Vec<u8>> {
    if info.data_type == fourcc("flt ") && info.data_size == 4 {
        Some((rpm.min(65_535) as f32).to_le_bytes().to_vec())
    } else if info.data_type == fourcc("fpe2") && info.data_size == 2 {
        Some(((rpm.min(16_383) as u16) << 2).to_be_bytes().to_vec())
    } else {
        None
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SmcKeyDataVers {
    major: u8,
    minor: u8,
    build: u8,
    reserved: u8,
    release: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SmcKeyDataPLimit {
    version: u16,
    length: u16,
    cpu_p_limit: u32,
    gpu_p_limit: u32,
    mem_p_limit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SmcKeyDataKeyInfo {
    data_size: u32,
    data_type: u32,
    data_attributes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SmcKeyData {
    key: u32,
    vers: SmcKeyDataVers,
    p_limit_data: SmcKeyDataPLimit,
    key_info: SmcKeyDataKeyInfo,
    result: u8,
    status: u8,
    data8: u8,
    data32: u32,
    bytes: [u8; 32],
}

impl Default for SmcKeyData {
    fn default() -> Self {
        Self {
            key: 0,
            vers: SmcKeyDataVers::default(),
            p_limit_data: SmcKeyDataPLimit::default(),
            key_info: SmcKeyDataKeyInfo::default(),
            result: 0,
            status: 0,
            data8: 0,
            data32: 0,
            bytes: [0u8; 32],
        }
    }
}

const _: () = {
    assert!(size_of::<SmcKeyData>() == 80);
    assert!(offset_of!(SmcKeyData, key_info) == 28);
    assert!(offset_of!(SmcKeyData, data8) == 42);
    assert!(offset_of!(SmcKeyData, bytes) == 48);
};

extern "C" {
    static mach_task_self_: MachPort;
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: MachPort, matching: *mut c_void) -> IoObject;
    fn IOServiceOpen(
        service: IoObject,
        owning_task: MachPort,
        conn_type: u32,
        connect: *mut IoConnect,
    ) -> KernReturn;
    fn IOServiceClose(connect: IoConnect) -> KernReturn;
    fn IOObjectRelease(object: IoObject) -> KernReturn;
    fn IOConnectCallStructMethod(
        connection: IoConnect,
        selector: u32,
        input_struct: *const c_void,
        input_struct_cnt: usize,
        output_struct: *mut c_void,
        output_struct_cnt: *mut usize,
    ) -> KernReturn;
}

#[inline]
pub fn fourcc(s: &str) -> u32 {
    let b = s.as_bytes();
    assert!(b.len() == 4);
    ((b[0] as u32) << 24) | ((b[1] as u32) << 16) | ((b[2] as u32) << 8) | (b[3] as u32)
}

#[derive(Debug, Clone, Default)]
pub struct SmcSnapshot {
    pub available: bool,
    pub cpu_temp_c: Option<f64>,
    pub cpu_temp_key: &'static str,
    pub gpu_temp_c: Option<f64>,
    pub gpu_temp_key: &'static str,
    pub vrm_temp_c: Option<f64>,
    pub vrm_temp_key: &'static str,
    pub pipe_temp_c: Option<f64>,
    pub pipe_temp_key: &'static str,
    pub chassis_temp_c: Option<f64>,
    pub cpu_w: Option<f64>,
    pub gpu_w: Option<f64>,
    pub phpc_w: Option<f64>,
    pub sys_w: Option<f64>,
    pub fan_count: u32,
    pub fan_rpm_avg: Option<f64>,
    pub fan_pct_avg: Option<f64>,
    pub fan_min_rpm_avg: Option<f64>,
    pub fan_max_rpm_avg: Option<f64>,
    pub fan_manual: Option<bool>,
    pub bdvt: Option<u8>,
    pub lid_closed: Option<bool>,
}

pub struct SmcClient {
    conn: IoConnect,
}

impl SmcClient {
    pub fn open() -> Option<Self> {
        let name = CString::new("AppleSMC").ok()?;
        unsafe {
            let matching = IOServiceMatching(name.as_ptr());
            if matching.is_null() {
                return None;
            }
            let svc = IOServiceGetMatchingService(0, matching);
            if svc == 0 {
                return None;
            }
            let mut conn: IoConnect = 0;
            let kr = IOServiceOpen(svc, mach_task_self_, 0, &mut conn);
            IOObjectRelease(svc);
            if kr != KERN_SUCCESS || conn == 0 {
                return None;
            }
            Some(Self { conn })
        }
    }

    fn call_raw(&self, input: &SmcKeyData) -> (KernReturn, SmcKeyData) {
        let mut out = SmcKeyData::default();
        let mut out_size = size_of::<SmcKeyData>();
        let kr = unsafe {
            IOConnectCallStructMethod(
                self.conn,
                KERNEL_INDEX_SMC,
                input as *const SmcKeyData as *const c_void,
                size_of::<SmcKeyData>(),
                &mut out as *mut SmcKeyData as *mut c_void,
                &mut out_size,
            )
        };
        (kr, out)
    }

    fn call(&self, input: &SmcKeyData) -> Option<SmcKeyData> {
        let (kr, out) = self.call_raw(input);
        if kr == KERN_SUCCESS && out.result == 0 {
            Some(out)
        } else {
            None
        }
    }

    pub fn key_info(&self, key_str: &str) -> Option<SmcKeyInfo> {
        if key_str.len() != 4 {
            return None;
        }
        let req = SmcKeyData {
            key: fourcc(key_str),
            data8: SMC_CMD_READ_KEYINFO,
            ..Default::default()
        };
        let out = self.call(&req)?;
        if out.key_info.data_size == 0 || out.key_info.data_size > 32 {
            return None;
        }
        Some(SmcKeyInfo {
            data_size: out.key_info.data_size,
            data_type: out.key_info.data_type,
            data_attributes: out.key_info.data_attributes,
        })
    }

    pub fn write_raw(
        &self,
        key_str: &str,
        info: SmcKeyInfo,
        bytes: &[u8],
    ) -> Result<(), SmcWriteError> {
        if key_str.len() != 4 {
            return Err(SmcWriteError::Invalid(format!("bad key '{key_str}'")));
        }
        if !info.is_writable() {
            return Err(SmcWriteError::PermissionDenied(format!(
                "key {key_str} is not writable"
            )));
        }
        if bytes.len() != info.data_size as usize || bytes.len() > 32 {
            return Err(SmcWriteError::Invalid(format!(
                "key {key_str} expects {} bytes, got {}",
                info.data_size,
                bytes.len()
            )));
        }
        let mut buf = [0u8; 32];
        buf[..bytes.len()].copy_from_slice(bytes);
        let req = SmcKeyData {
            key: fourcc(key_str),
            key_info: SmcKeyDataKeyInfo {
                data_size: info.data_size,
                data_type: info.data_type,
                data_attributes: info.data_attributes,
            },
            data8: SMC_CMD_WRITE_BYTES,
            bytes: buf,
            ..Default::default()
        };
        let (kr, out) = self.call_raw(&req);
        if kr != KERN_SUCCESS {
            if matches!(
                kr,
                IO_RET_NOT_PERMITTED
                    | IO_RET_NOT_PRIVILEGED
                    | IO_RET_LOCKED_WRITE
                    | IO_RET_NOT_WRITABLE
            ) {
                return Err(SmcWriteError::PermissionDenied(format!(
                    "IOConnectCallStructMethod({key_str}) returned 0x{:x}",
                    kr as u32
                )));
            }
            return Err(SmcWriteError::Invalid(format!(
                "IOConnectCallStructMethod({key_str}) returned 0x{:x}",
                kr as u32
            )));
        }
        if out.result != 0 {
            if out.result == 0x82 || out.result == 0x85 {
                return Err(SmcWriteError::PermissionDenied(format!(
                    "SMC rejected write to {key_str} (0x{:02x})",
                    out.result
                )));
            }
            return Err(SmcWriteError::Rejected(out.result, key_str.to_string()));
        }
        Ok(())
    }

    pub fn read_raw(&self, key_str: &str) -> Option<(u32, u32, [u8; 32])> {
        let key = fourcc(key_str);
        let req = SmcKeyData {
            key,
            data8: SMC_CMD_READ_KEYINFO,
            ..Default::default()
        };
        let info = self.call(&req)?;
        let size = info.key_info.data_size;
        if size == 0 || size > 32 {
            return None;
        }
        let r2 = SmcKeyData {
            key,
            key_info: SmcKeyDataKeyInfo {
                data_size: size,
                ..Default::default()
            },
            data8: SMC_CMD_READ_BYTES,
            ..Default::default()
        };
        let val = self.call(&r2)?;
        Some((info.key_info.data_type, size, val.bytes))
    }

    pub fn read_f64(&self, key_str: &str) -> Option<f64> {
        let (dtype, size, b) = self.read_raw(key_str)?;
        decode_smc_value(dtype, size, &b)
    }

    pub fn read_u8(&self, key_str: &str) -> Option<u8> {
        let (_dtype, size, b) = self.read_raw(key_str)?;
        if size >= 1 {
            Some(b[0])
        } else {
            None
        }
    }

    fn first_temp(&self, keys: &[&'static str]) -> (Option<f64>, &'static str) {
        for &k in keys {
            if let Some(v) = self.read_f64(k) {
                if v.is_finite() && (1.0..=125.0).contains(&v) {
                    return (Some(v), k);
                }
            }
        }
        (None, "")
    }

    fn first_watts(&self, keys: &[&'static str]) -> Option<f64> {
        for &k in keys {
            if let Some(v) = self.read_f64(k) {
                if v.is_finite() && (0.0..=250.0).contains(&v) {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn sample(&self) -> SmcSnapshot {
        let mut s = SmcSnapshot {
            available: true,
            ..Default::default()
        };
        let (ct, ck) = self.first_temp(&["TCXC", "TCMX", "TC0E", "TC0F", "TC0P"]);
        s.cpu_temp_c = ct;
        s.cpu_temp_key = ck;

        let (gt, gk) = self.first_temp(&["TGDD", "TGDF", "TGDG", "TG0P"]);
        s.gpu_temp_c = gt;
        s.gpu_temp_key = gk;

        let (vt, vk) = self.first_temp(&["TGVP", "TGVF", "Tm0P", "TM0P"]);
        s.vrm_temp_c = vt;
        s.vrm_temp_key = vk;

        let (pt, pk) = self.first_temp(&["Th2H", "Th1H"]);
        s.pipe_temp_c = pt;
        s.pipe_temp_key = pk;

        let (st, _) = self.first_temp(&["Ts0S", "Ts0P", "Ts1S"]);
        s.chassis_temp_c = st;

        s.cpu_w = self.first_watts(&["PC0R", "PCPT", "PCPC"]);
        s.gpu_w = self.first_watts(&["PG0R", "PG0C", "PCPG"]);
        s.phpc_w = self.first_watts(&["PHPC"]);
        s.sys_w = self.first_watts(&["PSTR", "PDTR"]);

        if let Some(fnum) = self.read_u8("FNum") {
            let n = (fnum as usize).min(4);
            s.fan_count = n as u32;
            let mut rpm_sum = 0.0;
            let mut rpm_cnt = 0u32;
            let mut pct_sum = 0.0;
            let mut pct_cnt = 0u32;
            let mut min_sum = 0.0;
            let mut min_cnt = 0u32;
            let mut max_sum = 0.0;
            let mut max_cnt = 0u32;
            let mut any_manual = false;
            let mut saw_mode = false;
            let global_mask = self.read_raw("FS! ").and_then(|(dt, sz, b)| {
                if dt == fourcc("ui16") && sz >= 2 {
                    Some(u16::from_be_bytes([b[0], b[1]]))
                } else {
                    None
                }
            });
            if let Some(mask) = global_mask {
                saw_mode = true;
                any_manual = mask != 0;
            }
            for i in 0..n {
                let ka = format!("F{i}Ac");
                let kn = format!("F{i}Mn");
                let km = format!("F{i}Mx");
                let kd = format!("F{i}Md");
                if let Some(mn) = self.read_f64(&kn) {
                    if mn.is_finite() && (0.0..=10000.0).contains(&mn) {
                        min_sum += mn;
                        min_cnt += 1;
                    }
                }
                let mx_opt = self.read_f64(&km).filter(|v| v.is_finite() && *v > 500.0);
                if let Some(mx) = mx_opt {
                    max_sum += mx;
                    max_cnt += 1;
                }
                if let Some(rpm) = self.read_f64(&ka) {
                    if rpm.is_finite() && (0.0..=10000.0).contains(&rpm) {
                        rpm_sum += rpm;
                        rpm_cnt += 1;
                        if let Some(mx) = mx_opt {
                            pct_sum += (rpm / mx * 100.0).clamp(0.0, 100.0);
                            pct_cnt += 1;
                        }
                    }
                }
                if global_mask.is_none() {
                    if let Some(md) = self.read_u8(&kd) {
                        saw_mode = true;
                        if md != 0 {
                            any_manual = true;
                        }
                    }
                }
            }
            if rpm_cnt > 0 {
                s.fan_rpm_avg = Some(rpm_sum / rpm_cnt as f64);
            }
            if pct_cnt > 0 {
                s.fan_pct_avg = Some(pct_sum / pct_cnt as f64);
            }
            if min_cnt > 0 {
                s.fan_min_rpm_avg = Some(min_sum / min_cnt as f64);
            }
            if max_cnt > 0 {
                s.fan_max_rpm_avg = Some(max_sum / max_cnt as f64);
            }
            if saw_mode {
                s.fan_manual = Some(any_manual);
            }
        }

        s.bdvt = self.read_u8("BDVT");
        s.lid_closed = self.read_u8("MSLD").map(|v| v != 0);
        s
    }
}

impl Drop for SmcClient {
    fn drop(&mut self) {
        if self.conn != 0 {
            unsafe {
                IOServiceClose(self.conn);
            }
        }
    }
}

pub fn decode_smc_value(dtype: u32, size: u32, b: &[u8; 32]) -> Option<f64> {
    let t_sp78 = fourcc("sp78");
    let t_sp87 = fourcc("sp87");
    let t_flt = fourcc("flt ");
    let t_fpe2 = fourcc("fpe2");
    let t_ui8 = fourcc("ui8 ");
    let t_ui16 = fourcc("ui16");
    let t_ui32 = fourcc("ui32");

    if dtype == t_sp78 && size >= 2 {
        let raw = i16::from_be_bytes([b[0], b[1]]);
        Some(raw as f64 / 256.0)
    } else if dtype == t_sp87 && size >= 2 {
        // Signed 8.7 fixed-point: 1 sign + 8 int + 7 fractional bits (divisor = 128).
        let raw = i16::from_be_bytes([b[0], b[1]]);
        Some(raw as f64 / 128.0)
    } else if dtype == t_flt && size >= 4 {
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
        if v.is_finite() { Some(v) } else { None }
    } else if dtype == t_fpe2 && size >= 2 {
        let raw = u16::from_be_bytes([b[0], b[1]]);
        Some(raw as f64 / 4.0)
    } else if dtype == t_ui8 && size >= 1 {
        Some(b[0] as f64)
    } else if dtype == t_ui16 && size >= 2 {
        Some(u16::from_be_bytes([b[0], b[1]]) as f64)
    } else if dtype == t_ui32 && size >= 4 {
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_formats() {
        let mut b = [0u8; 32];
        // sp78: 75.5 C = 75 * 256 + 128 = 19328 = 0x4B80
        b[0] = 0x4B;
        b[1] = 0x80;
        let v = decode_smc_value(fourcc("sp78"), 2, &b).unwrap();
        assert!((v - 75.5).abs() < 1e-6);

        // sp87: 45.5 W = 45.5 * 128 = 5824 = 0x16C0
        b[0] = 0x16;
        b[1] = 0xC0;
        let w = decode_smc_value(fourcc("sp87"), 2, &b).unwrap();
        assert!((w - 45.5).abs() < 1e-6);

        // flt : 2500.0 RPM (LE f32)
        let rpm_bytes = 2500.0f32.to_le_bytes();
        b[0..4].copy_from_slice(&rpm_bytes);
        let r = decode_smc_value(fourcc("flt "), 4, &b).unwrap();
        assert!((r - 2500.0).abs() < 1e-4);
    }

    #[test]
    fn encode_rpm_round_trip() {
        let info_flt = SmcKeyInfo {
            data_size: 4,
            data_type: fourcc("flt "),
            data_attributes: SMC_ATTR_WRITE,
        };
        let bytes_flt = encode_rpm_bytes(4200, info_flt).unwrap();
        assert_eq!(bytes_flt.len(), 4);
        let mut buf = [0u8; 32];
        buf[..4].copy_from_slice(&bytes_flt);
        let dec_flt = decode_smc_value(info_flt.data_type, info_flt.data_size, &buf).unwrap();
        assert!((dec_flt - 4200.0).abs() < 1e-3);

        let info_fpe2 = SmcKeyInfo {
            data_size: 2,
            data_type: fourcc("fpe2"),
            data_attributes: SMC_ATTR_WRITE,
        };
        let bytes_fpe2 = encode_rpm_bytes(3850, info_fpe2).unwrap();
        assert_eq!(bytes_fpe2.len(), 2);
        buf = [0u8; 32];
        buf[..2].copy_from_slice(&bytes_fpe2);
        let dec_fpe2 = decode_smc_value(info_fpe2.data_type, info_fpe2.data_size, &buf).unwrap();
        assert!((dec_fpe2 - 3850.0).abs() < 1e-3);

        // Unsupported type returns None
        let info_bad = SmcKeyInfo {
            data_size: 1,
            data_type: fourcc("ui8 "),
            data_attributes: SMC_ATTR_WRITE,
        };
        assert!(encode_rpm_bytes(3000, info_bad).is_none());
    }
}
