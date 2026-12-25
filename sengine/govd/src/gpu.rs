// Non-root AMD Radeon Pro 5600M IOAccelerator telemetry reader.
// Reads PerformanceStatistics from AMDRadeonX6000_AMDNavi12GraphicsAccelerator
// (falling back to generic IOAccelerator if needed).

use std::ffi::{c_char, c_void, CString};
use std::ptr;

type MachPort = u32;
type IoObject = u32;
type CFTypeRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFStringRef = *const c_void;
type CFNumberRef = *const c_void;
// CoreFoundation uses signed long CFIndex and unsigned-char Boolean on the
// 64-bit macOS ABIs supported by sengine.
type CFIndex = std::ffi::c_long;
type CFBoolean = u8;
const _: () = assert!(std::mem::size_of::<CFIndex>() == std::mem::size_of::<i64>());

const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT64_TYPE: CFIndex = 4;
const K_CF_NUMBER_FLOAT64_TYPE: CFIndex = 6;

extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: MachPort, matching: *mut c_void) -> IoObject;
    fn IOObjectRelease(object: IoObject) -> i32;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CFStringRef,
        allocator: *const c_void,
        options: u32,
    ) -> CFTypeRef;

    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> CFStringRef;
    fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(number: CFNumberRef, the_type: CFIndex, value_ptr: *mut c_void) -> CFBoolean;
    fn CFGetTypeID(cf: CFTypeRef) -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFRelease(cf: CFTypeRef);
}

#[derive(Debug, Clone, Default)]
pub struct GpuSnapshot {
    pub available: bool,
    pub temp_c: Option<f64>,
    pub total_power_w: Option<f64>,
    pub core_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub activity_pct: Option<u32>,
    pub vram_in_use_mb: Option<u32>,
    pub vram_free_mb: Option<u32>,
    pub vram_orphan_mb: Option<u32>,
    pub gart_size_mb: Option<u32>,
    pub gart_used_mb: Option<u32>,
    pub vram_evict_wait_ms: Option<u32>,
}

pub struct GpuClient {
    service: IoObject,
    perf_key: CFStringRef,
}

unsafe impl Send for GpuClient {}

impl GpuClient {
    pub fn open() -> Option<Self> {
        // Prefer the discrete AMD Navi 12 (5600M) accelerator explicitly so we
        // never read Intel UHD 630 stats by mistake.
        let candidates = [
            "AMDRadeonX6000_AMDNavi12GraphicsAccelerator",
            "AMDRadeonX6000_AMDGraphicsAccelerator",
            "IOAccelerator",
        ];
        unsafe {
            let mut svc: IoObject = 0;
            for cls in candidates {
                if let Ok(cname) = CString::new(cls) {
                    let m = IOServiceMatching(cname.as_ptr());
                    if !m.is_null() {
                        svc = IOServiceGetMatchingService(0, m);
                        if svc != 0 {
                            break;
                        }
                    }
                }
            }
            if svc == 0 {
                return None;
            }
            let k = CString::new("PerformanceStatistics").ok()?;
            let perf_key = CFStringCreateWithCString(ptr::null(), k.as_ptr(), K_CF_STRING_ENCODING_UTF8);
            if perf_key.is_null() {
                IOObjectRelease(svc);
                return None;
            }
            Some(Self {
                service: svc,
                perf_key,
            })
        }
    }

    pub fn sample(&self) -> GpuSnapshot {
        let mut s = GpuSnapshot::default();
        unsafe {
            let prop = IORegistryEntryCreateCFProperty(self.service, self.perf_key, ptr::null(), 0);
            if prop.is_null() {
                return s;
            }
            if CFGetTypeID(prop) == CFDictionaryGetTypeID() {
                s.available = true;
                s.temp_c = cf_dict_f64(prop, "Temperature(C)");
                s.total_power_w = cf_dict_f64(prop, "Total Power(W)");
                s.core_clock_mhz = cf_dict_i64(prop, "Core Clock(MHz)").map(|v| v.max(0) as u32);
                s.mem_clock_mhz = cf_dict_i64(prop, "Memory Clock(MHz)").map(|v| v.max(0) as u32);
                s.activity_pct = cf_dict_i64(prop, "GPU Activity(%)")
                    .or_else(|| cf_dict_i64(prop, "Device Utilization %"))
                    .map(|v| v.clamp(0, 100) as u32);
                s.vram_in_use_mb = cf_dict_i64(prop, "inUseVidMemoryBytes")
                    .or_else(|| cf_dict_i64(prop, "vramUsedBytes"))
                    .map(|b| (b.max(0) as u64 / (1024 * 1024)) as u32);
                s.vram_free_mb = cf_dict_i64(prop, "vramFreeBytes")
                    .map(|b| (b.max(0) as u64 / (1024 * 1024)) as u32);
                s.vram_orphan_mb = cf_dict_i64(prop, "orphanedReusableVidMemoryBytes")
                    .map(|b| (b.max(0) as u64 / (1024 * 1024)) as u32);
                s.gart_size_mb = cf_dict_i64(prop, "gartSizeBytes")
                    .map(|b| (b.max(0) as u64 / (1024 * 1024)) as u32);
                s.gart_used_mb = cf_dict_i64(prop, "gartUsedBytes")
                    .map(|b| (b.max(0) as u64 / (1024 * 1024)) as u32);
                s.vram_evict_wait_ms = cf_dict_i64(prop, "vramEvictionWaitTime")
                    .map(|ns| (ns.max(0) as u64 / 1_000_000) as u32);
            }
            CFRelease(prop);
        }
        s
    }
}

impl Drop for GpuClient {
    fn drop(&mut self) {
        unsafe {
            if !self.perf_key.is_null() {
                CFRelease(self.perf_key);
            }
            if self.service != 0 {
                IOObjectRelease(self.service);
            }
        }
    }
}

unsafe fn cf_dict_i64(dict: CFDictionaryRef, key: &str) -> Option<i64> {
    let ck = CString::new(key).ok()?;
    let cf_k = CFStringCreateWithCString(ptr::null(), ck.as_ptr(), K_CF_STRING_ENCODING_UTF8);
    if cf_k.is_null() {
        return None;
    }
    let val = CFDictionaryGetValue(dict, cf_k);
    CFRelease(cf_k);
    if val.is_null() || CFGetTypeID(val) != CFNumberGetTypeID() {
        return None;
    }
    let mut out: i64 = 0;
    if CFNumberGetValue(val, K_CF_NUMBER_SINT64_TYPE, &mut out as *mut i64 as *mut c_void) != 0 {
        Some(out)
    } else {
        None
    }
}

unsafe fn cf_dict_f64(dict: CFDictionaryRef, key: &str) -> Option<f64> {
    let ck = CString::new(key).ok()?;
    let cf_k = CFStringCreateWithCString(ptr::null(), ck.as_ptr(), K_CF_STRING_ENCODING_UTF8);
    if cf_k.is_null() {
        return None;
    }
    let val = CFDictionaryGetValue(dict, cf_k);
    CFRelease(cf_k);
    if val.is_null() || CFGetTypeID(val) != CFNumberGetTypeID() {
        return None;
    }
    let mut out: f64 = 0.0;
    if CFNumberGetValue(val, K_CF_NUMBER_FLOAT64_TYPE, &mut out as *mut f64 as *mut c_void) != 0
        && out.is_finite()
    {
        Some(out)
    } else {
        None
    }
}
