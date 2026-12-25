// Lock-free shared-memory control block matching C `sg_gov_shm` in src/governor.h.
// Exact 216-byte #[repr(C)] layout with zero implicit padding.

use std::ffi::CString;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

pub const SG_GOV_MAGIC: u32 = 0x5347_4F56; // "SGOV"
pub const SG_GOV_VERSION: u32 = 2;
pub const SG_GOV_DEFAULT_PATH: &str = "/tmp/sengine-gov.shm";
pub const SG_GOV_SHM_SIZE: usize = 216;

pub const PHASE_IDLE: u32 = 0;
pub const PHASE_LOAD: u32 = 1;
pub const PHASE_PREFILL: u32 = 2;
pub const PHASE_DECODE: u32 = 3;

pub const STATE_NORMAL: u32 = 0;
pub const STATE_WARM: u32 = 1;
pub const STATE_HOT: u32 = 2;
pub const STATE_CRITICAL: u32 = 3;

#[repr(C)]
pub struct SgGovShm {
    // Header (16 bytes, offsets 0..16)
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub size: AtomicU32,
    pub reserved0: AtomicU32,

    // Engine -> Governor telemetry (72 bytes, offsets 16..88)
    pub engine_pid: AtomicU32,
    pub engine_phase: AtomicU32,
    pub engine_heartbeat_ns: AtomicU64,
    pub tokens_done: AtomicU64,
    pub tok_per_s_x100: AtomicU32,
    pub last_step_us: AtomicU32,
    pub vram_budget_mb: AtomicU32,
    pub host_wired_mb: AtomicU32,
    pub cache_hit_x10: AtomicU32,
    pub ple_pages: AtomicU32,
    pub cur_ub: AtomicU32,
    pub cur_brake_us: AtomicU32,
    pub cur_parallel_stage: AtomicU32,
    pub cur_cold_mode: AtomicU32,
    pub trim_ack_seq: AtomicU64,

    // Governor -> Engine commands (48 bytes, offsets 88..136)
    pub gov_pid: AtomicU32,
    pub gov_state: AtomicU32,
    pub gov_heartbeat_ns: AtomicU64,
    pub cmd_brake_us: AtomicU32,
    pub cmd_ub_cap: AtomicU32,
    pub cmd_parallel_stage: AtomicU32,
    pub cmd_cold_mode: AtomicU32,
    pub cmd_max_vram_mb: AtomicU32,
    pub cmd_max_host_mb: AtomicU32,
    pub cmd_mem_trim_seq: AtomicU64,

    // Governor-published system telemetry (80 bytes, offsets 136..216)
    pub sys_cpu_temp_c_x10: AtomicI32,
    pub sys_gpu_temp_c_x10: AtomicI32,
    pub sys_vrm_temp_c_x10: AtomicI32,
    pub sys_pipe_temp_c_x10: AtomicI32,
    pub sys_phpc_w_x10: AtomicI32,
    pub sys_xcpm_cpu_lvl: AtomicI32,
    pub sys_xcpm_gpu_lvl: AtomicI32,
    pub sys_cpu_speed_limit: AtomicI32,
    pub sys_thermal_pressure: AtomicI32,
    pub sys_bdvt: AtomicI32,
    pub sys_mem_pressure: AtomicI32,
    pub sys_mem_headroom_pct: AtomicI32,
    pub sys_fan_rpm_avg: AtomicU32,
    pub sys_gpu_vram_free_mb: AtomicU32,
    pub sys_gpu_vram_evict_ms: AtomicU32,
    pub sys_mem_avail_mb: AtomicU32,
    pub sys_mem_comp_mb: AtomicU32,
    pub sys_swap_used_mb: AtomicU32,
    pub sys_fan_target_rpm: AtomicU32, // 0 = auto/uncontrolled, else commanded avg RPM
    pub sys_fan_mode: AtomicU32,       // FAN_MODE_*
}

const _: () = {
    assert!(size_of::<SgGovShm>() == SG_GOV_SHM_SIZE);
    assert!(offset_of!(SgGovShm, engine_pid) == 16);
    assert!(offset_of!(SgGovShm, trim_ack_seq) == 80);
    assert!(offset_of!(SgGovShm, gov_pid) == 88);
    assert!(offset_of!(SgGovShm, cmd_mem_trim_seq) == 128);
    assert!(offset_of!(SgGovShm, sys_cpu_temp_c_x10) == 136);
};

// Minimal POSIX FFI (zero external crates).
const O_RDWR: i32 = 0x0002;
const O_CREAT: i32 = 0x0200;
const PROT_READ: i32 = 0x01;
const PROT_WRITE: i32 = 0x02;
const MAP_SHARED: i32 = 0x0001;
const CLOCK_MONOTONIC: i32 = 6; // macOS CLOCK_MONOTONIC

pub const FAN_MODE_OFF: u32 = 0;
pub const FAN_MODE_CURVE: u32 = 1;
pub const FAN_MODE_MANUAL: u32 = 2;
pub const FAN_MODE_RO_FALLBACK: u32 = 3;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

pub fn monotonic_ns() -> u64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        if clock_gettime(CLOCK_MONOTONIC, &mut ts) == 0 {
            (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64)
        } else {
            0
        }
    }
}

pub struct ShmRegion {
    ptr: *mut SgGovShm,
    fd: i32,
}

unsafe impl Send for ShmRegion {}

impl ShmRegion {
    pub fn open(path: &str, create: bool) -> Result<Self, String> {
        let cpath = CString::new(path).map_err(|_| "invalid shm path".to_string())?;
        let flags = if create { O_RDWR | O_CREAT } else { O_RDWR };
        let fd = unsafe { open(cpath.as_ptr(), flags, 0o600u32) };
        if fd < 0 {
            return Err(format!("open({path}) failed: {}", std::io::Error::last_os_error()));
        }
        if create {
            let rc = unsafe { ftruncate(fd, SG_GOV_SHM_SIZE as i64) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                unsafe { close(fd) };
                return Err(format!("ftruncate({path}) failed: {err}"));
            }
        }
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                SG_GOV_SHM_SIZE,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };
        // MAP_FAILED is (void*)-1
        if raw.is_null() || raw as isize == -1 {
            let err = std::io::Error::last_os_error();
            unsafe { close(fd) };
            return Err(format!("mmap({path}) failed: {err}"));
        }
        let shm = raw as *mut SgGovShm;
        if create {
            unsafe {
                let r = &*shm;
                if r.magic.load(Ordering::Acquire) != SG_GOV_MAGIC
                    || r.version.load(Ordering::Acquire) != SG_GOV_VERSION
                    || r.size.load(Ordering::Acquire) != SG_GOV_SHM_SIZE as u32
                {
                    ptr::write_bytes(raw as *mut u8, 0, SG_GOV_SHM_SIZE);
                    r.size.store(SG_GOV_SHM_SIZE as u32, Ordering::Relaxed);
                    r.version.store(SG_GOV_VERSION, Ordering::Relaxed);
                    r.magic.store(SG_GOV_MAGIC, Ordering::Release);
                }
            }
        }
        Ok(Self { ptr: shm, fd })
    }

    pub fn get(&self) -> &SgGovShm {
        unsafe { &*self.ptr }
    }

    pub fn phase_name(phase: u32) -> &'static str {
        match phase {
            PHASE_IDLE => "idle",
            PHASE_LOAD => "load",
            PHASE_PREFILL => "prefill",
            PHASE_DECODE => "decode",
            _ => "unknown",
        }
    }

    pub fn state_name(state: u32) -> &'static str {
        match state {
            STATE_NORMAL => "NORMAL",
            STATE_WARM => "WARM",
            STATE_HOT => "HOT",
            STATE_CRITICAL => "CRITICAL",
            _ => "UNKNOWN",
        }
    }
}

impl Drop for ShmRegion {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                munmap(self.ptr as *mut std::ffi::c_void, SG_GOV_SHM_SIZE);
            }
            if self.fd >= 0 {
                close(self.fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_abi_layout() {
        assert_eq!(size_of::<SgGovShm>(), 216);
        assert_eq!(offset_of!(SgGovShm, magic), 0);
        assert_eq!(offset_of!(SgGovShm, engine_pid), 16);
        assert_eq!(offset_of!(SgGovShm, engine_heartbeat_ns), 24);
        assert_eq!(offset_of!(SgGovShm, trim_ack_seq), 80);
        assert_eq!(offset_of!(SgGovShm, gov_pid), 88);
        assert_eq!(offset_of!(SgGovShm, cmd_mem_trim_seq), 128);
        assert_eq!(offset_of!(SgGovShm, sys_cpu_temp_c_x10), 136);
        assert_eq!(offset_of!(SgGovShm, sys_fan_target_rpm), 208);
        assert_eq!(offset_of!(SgGovShm, sys_fan_mode), 212);
    }

    #[test]
    fn shm_roundtrip() {
        let path = format!("/tmp/sengine_gov_rust_test_{}.shm", std::process::id());
        let reg = ShmRegion::open(&path, true).expect("open shm");
        let s = reg.get();
        assert_eq!(s.magic.load(Ordering::Acquire), SG_GOV_MAGIC);
        assert_eq!(s.version.load(Ordering::Acquire), SG_GOV_VERSION);
        assert_eq!(s.size.load(Ordering::Acquire), 216);
        s.gov_pid.store(1234, Ordering::Release);
        assert_eq!(s.gov_pid.load(Ordering::Acquire), 1234);
        drop(reg);
        let _ = std::fs::remove_file(&path);
    }
}
