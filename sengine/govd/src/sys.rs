// Non-root macOS system thermal, CPU power status, Mach VM, swap, and process rusage readers.

use std::ffi::{c_char, c_void, CString};
use std::mem::{offset_of, size_of};
use std::ptr;

type MachPort = u32;
type KernReturn = i32;
type CFTypeRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFStringRef = *const c_void;
type CFNumberRef = *const c_void;
// CoreFoundation uses signed long CFIndex and unsigned-char Boolean on the
// 64-bit macOS ABIs supported by sengine.
type CFIndex = std::ffi::c_long;
type CFBoolean = u8;
const _: () = assert!(size_of::<CFIndex>() == size_of::<i64>());

const KERN_SUCCESS: KernReturn = 0;
const HOST_VM_INFO64: i32 = 4;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT32_TYPE: CFIndex = 3;
const RUSAGE_INFO_V4: i32 = 4;

// macOS `vm_statistics64` rev2 prefix (160 bytes = 40 * u32). The tag-storage
// fields that follow are not needed; HOST_VM_INFO64_REV2_COUNT is exactly this
// prefix size, so the kernel can fill it without writing past the allocation.
#[repr(C)]
#[derive(Default)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
    swapped_count: u64,
}

const _: () = {
    assert!(size_of::<VmStatistics64>() == 160);
    assert!(offset_of!(VmStatistics64, total_uncompressed_pages_in_compressor) == 144);
    assert!(offset_of!(VmStatistics64, swapped_count) == 152);
};

#[repr(C)]
#[derive(Default)]
struct XswUsage {
    xsu_total: u64,
    xsu_avail: u64,
    xsu_used: u64,
    xsu_pagesize: u32,
    xsu_encrypted: u32,
}

// Exact macOS `struct rusage_info_v4` (296 bytes). The fields after
// ri_phys_footprint are padding for this reader, but remain part of the ABI.
#[repr(C)]
struct RusageInfoV4 {
    ri_uuid: [u8; 16],
    ri_user_time: u64,
    ri_system_time: u64,
    ri_pkg_idle_wkups: u64,
    ri_interrupt_wkups: u64,
    ri_pageins: u64,
    ri_wired_size: u64,
    ri_resident_size: u64,
    ri_phys_footprint: u64,
    _rest: [u64; 27],
}

const _: () = {
    assert!(size_of::<RusageInfoV4>() == 296);
    assert!(offset_of!(RusageInfoV4, ri_phys_footprint) == 72);
};

extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *const c_void,
        newlen: usize,
    ) -> i32;
    fn mach_host_self() -> MachPort;
    fn host_page_size(host: MachPort, page_size: *mut usize) -> KernReturn;
    fn host_statistics64(
        host: MachPort,
        flavor: i32,
        info_out: *mut i32,
        count: *mut u32,
    ) -> KernReturn;
    fn notify_register_check(name: *const c_char, out_token: *mut i32) -> u32;
    fn notify_get_state(token: i32, state64: *mut u64) -> u32;
    fn notify_cancel(token: i32) -> u32;
    fn IOPMCopyCPUPowerStatus(cpu_power_status: *mut CFDictionaryRef) -> i32;
    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> CFStringRef;
    fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(number: CFNumberRef, the_type: CFIndex, value_ptr: *mut c_void) -> CFBoolean;
    fn CFRelease(cf: CFTypeRef);
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
}

#[derive(Debug, Clone, Default)]
pub struct SysSnapshot {
    pub xcpm_cpu_lvl: Option<i32>,
    pub xcpm_gpu_lvl: Option<i32>,
    pub cpu_speed_limit: Option<i32>,
    pub cpu_scheduler_limit: Option<i32>,
    pub thermal_pressure: Option<i32>, // 0=Nominal, 1=Moderate, 2=Heavy, 3=Trapping, 4=Sleeping
    pub mem_pressure: Option<i32>,     // 1=Normal, 2=Warn, 4=Critical
    pub mem_headroom_pct: Option<i32>, // kern.memorystatus_level 0..100
    pub total_ram_mb: u32,
    pub mem_avail_mb: u32, // free (incl. speculative) + inactive
    pub mem_wired_mb: u32,
    pub mem_comp_mb: u32,
    pub mem_external_mb: u32,
    pub swap_total_mb: u32,
    pub swap_used_mb: u32,
    pub swapouts_total: u64,
    pub decompressions_total: u64,
}

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub struct ProcMem {
    pub phys_footprint_mb: u32,
    pub resident_mb: u32,
    pub wired_mb: u32,
}

pub struct SysClient {
    thermal_tok: i32,
    thermal_ok: bool,
    page_size: u64,
    total_ram_mb: u32,
}

impl SysClient {
    pub fn open() -> Self {
        let mut tok: i32 = 0;
        let ok = unsafe {
            let name = CString::new("com.apple.system.thermalpressurelevel").unwrap();
            notify_register_check(name.as_ptr(), &mut tok) == 0
        };
        let mut ps: usize = 4096;
        unsafe {
            let _ = host_page_size(mach_host_self(), &mut ps);
        }
        let total_ram_mb = sysctl_u64("hw.memsize")
            .map(|b| (b / (1024 * 1024)) as u32)
            .unwrap_or(16384);
        Self {
            thermal_tok: tok,
            thermal_ok: ok,
            page_size: ps as u64,
            total_ram_mb,
        }
    }

    pub fn sample(&self) -> SysSnapshot {
        let mut s = SysSnapshot {
            total_ram_mb: self.total_ram_mb,
            xcpm_cpu_lvl: sysctl_i32("machdep.xcpm.cpu_thermal_level"),
            xcpm_gpu_lvl: sysctl_i32("machdep.xcpm.gpu_thermal_level"),
            mem_pressure: sysctl_i32("kern.memorystatus_vm_pressure_level"),
            mem_headroom_pct: sysctl_i32("kern.memorystatus_level"),
            ..Default::default()
        };

        if self.thermal_ok {
            let mut st: u64 = 0;
            if unsafe { notify_get_state(self.thermal_tok, &mut st) } == 0 {
                s.thermal_pressure = Some(st as i32);
            }
        }

        // IOPMCopyCPUPowerStatus -> CPU_Speed_Limit, CPU_Scheduler_Limit
        unsafe {
            let mut dict: CFDictionaryRef = ptr::null();
            if IOPMCopyCPUPowerStatus(&mut dict) == 0 && !dict.is_null() {
                s.cpu_speed_limit = cf_dict_i32(dict, "CPU_Speed_Limit");
                s.cpu_scheduler_limit = cf_dict_i32(dict, "CPU_Scheduler_Limit");
                CFRelease(dict as CFTypeRef);
            }
        }

        // Mach VM statistics64
        let mut vm = VmStatistics64::default();
        let mut count = (size_of::<VmStatistics64>() / size_of::<u32>()) as u32;
        let kr = unsafe {
            host_statistics64(
                mach_host_self(),
                HOST_VM_INFO64,
                &mut vm as *mut VmStatistics64 as *mut i32,
                &mut count,
            )
        };
        if kr == KERN_SUCCESS {
            let ps = self.page_size;
            let mb = |pages: u32| ((pages as u64).saturating_mul(ps) / (1024 * 1024)) as u32;
            // free_count already includes speculative_count on macOS.
            s.mem_avail_mb = mb(vm.free_count.saturating_add(vm.inactive_count));
            s.mem_wired_mb = mb(vm.wire_count);
            s.mem_comp_mb = mb(vm.compressor_page_count);
            s.mem_external_mb = mb(vm.external_page_count);
            s.swapouts_total = vm.swapouts;
            s.decompressions_total = vm.decompressions;
        }

        // Swap usage
        let mut sw = XswUsage::default();
        let mut sw_len = size_of::<XswUsage>();
        if let Ok(cname) = CString::new("vm.swapusage") {
            let rc = unsafe {
                sysctlbyname(
                    cname.as_ptr(),
                    &mut sw as *mut XswUsage as *mut c_void,
                    &mut sw_len,
                    ptr::null(),
                    0,
                )
            };
            if rc == 0 {
                s.swap_total_mb = (sw.xsu_total / (1024 * 1024)) as u32;
                s.swap_used_mb = (sw.xsu_used / (1024 * 1024)) as u32;
            }
        }

        s
    }

    pub fn proc_mem(pid: u32) -> Option<ProcMem> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let mut info: RusageInfoV4 = std::mem::zeroed();
            if proc_pid_rusage(pid as i32, RUSAGE_INFO_V4, &mut info as *mut _ as *mut c_void) == 0 {
                Some(ProcMem {
                    phys_footprint_mb: (info.ri_phys_footprint / (1024 * 1024)) as u32,
                    resident_mb: (info.ri_resident_size / (1024 * 1024)) as u32,
                    wired_mb: (info.ri_wired_size / (1024 * 1024)) as u32,
                })
            } else {
                None
            }
        }
    }
}

impl Drop for SysClient {
    fn drop(&mut self) {
        if self.thermal_ok {
            unsafe {
                notify_cancel(self.thermal_tok);
            }
        }
    }
}

fn sysctl_i32(name: &str) -> Option<i32> {
    let cname = CString::new(name).ok()?;
    let mut val: i32 = 0;
    let mut len = size_of::<i32>();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut i32 as *mut c_void,
            &mut len,
            ptr::null(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let cname = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut len = size_of::<u64>();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut u64 as *mut c_void,
            &mut len,
            ptr::null(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}

unsafe fn cf_dict_i32(dict: CFDictionaryRef, key: &str) -> Option<i32> {
    let ck = CString::new(key).ok()?;
    let cf_k = CFStringCreateWithCString(ptr::null(), ck.as_ptr(), K_CF_STRING_ENCODING_UTF8);
    if cf_k.is_null() {
        return None;
    }
    let val = CFDictionaryGetValue(dict, cf_k);
    CFRelease(cf_k);
    if val.is_null() {
        return None;
    }
    let mut out: i32 = 0;
    if CFNumberGetValue(val, K_CF_NUMBER_SINT32_TYPE, &mut out as *mut i32 as *mut c_void) != 0 {
        Some(out)
    } else {
        None
    }
}
