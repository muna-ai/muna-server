/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! NVIDIA: NVML for device metrics (one handle for the process lifetime),
//! the node image's CUDA runtime for startup validation and context warmup.

use std::ffi::{c_char, c_int, CStr};
use std::path::PathBuf;
use std::sync::OnceLock;
use libloading::{Library, Symbol};
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::Nvml;

use super::family::{GpuFamily, GpuVendor};
use super::platform::{DeviceMetrics, Platform, WarmReport};

pub(crate) struct Cuda {
    nvml: Nvml,
    /// Keep the validated runtime and its primary contexts alive for engines.
    runtime: OnceLock<Library>,
}

impl Cuda {

    /// `Some` when NVML initializes; `None` on hosts without an NVIDIA
    /// driver.
    pub(crate) fn probe() -> Option<Self> {
        match init_nvml() {
            Ok(nvml) => Some(Self { nvml, runtime: OnceLock::new() }),
            Err(e) => {
                tracing::debug!(error = %e, "NVML unavailable; not an NVIDIA host");
                None
            }
        }
    }
}

impl Platform for Cuda {

    fn vendor(&self) -> GpuVendor {
        GpuVendor::Nvidia
    }

    fn warm(&self) -> Result<Option<WarmReport>, String> {
        if self.runtime.get().is_some() {
            return Ok(None);
        }
        // The fleet's NVIDIA images and predictors use CUDA 13. NVML and
        // cuInit alone can succeed on a host too old for that runtime.
        // Keep this SONAME aligned with the CUDA major in the node image.
        let host_driver = self.nvml.sys_driver_version().unwrap_or_else(|_| "unknown".into());
        // SAFETY: the node image supplies the CUDA runtime; signatures below
        // match cuda_runtime_api.h, and the library outlives every symbol call.
        let lib = unsafe { Library::new("libcudart.so.13") }
            .map_err(|e| format!("Cannot load CUDA 13 runtime (host driver {host_driver}): {e}"))?;
        let devices = unsafe {
            let runtime_version: Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
                lib.get(b"cudaRuntimeGetVersion\0").map_err(|e| e.to_string())?;
            let driver_version: Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
                lib.get(b"cudaDriverGetVersion\0").map_err(|e| e.to_string())?;
            let device_count: Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
                lib.get(b"cudaGetDeviceCount\0").map_err(|e| e.to_string())?;
            let set_device: Symbol<unsafe extern "C" fn(c_int) -> c_int> =
                lib.get(b"cudaSetDevice\0").map_err(|e| e.to_string())?;
            let error_name: Symbol<unsafe extern "C" fn(c_int) -> *const c_char> =
                lib.get(b"cudaGetErrorName\0").map_err(|e| e.to_string())?;
            let error_string: Symbol<unsafe extern "C" fn(c_int) -> *const c_char> =
                lib.get(b"cudaGetErrorString\0").map_err(|e| e.to_string())?;
            let mut runtime = 0;
            let mut driver = 0;
            let runtime_status = runtime_version(&mut runtime);
            // Informational: a forward-compatibility library may advertise a
            // newer API even when initialization fails against the kernel.
            let _ = driver_version(&mut driver);
            let versions = format!("host driver {host_driver}, CUDA runtime {}.{}, driver API {}.{}",
                runtime / 1000, runtime % 1000 / 10, driver / 1000, driver % 1000 / 10);
            let check = |code: c_int, what: &str| -> Result<(), String> {
                if code == 0 { return Ok(()); }
                let text = |ptr: *const c_char| {
                    if ptr.is_null() { "unknown".into() }
                    else { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
                };
                Err(format!("{what}: {} ({code}): {} ({versions})",
                    text(error_name(code)), text(error_string(code))))
            };
            check(runtime_status, "cudaRuntimeGetVersion")?;
            let mut count: c_int = 0;
            check(device_count(&mut count), "cudaGetDeviceCount")?;
            if count <= 0 {
                return Err(format!("CUDA runtime exposes no usable GPUs ({versions})"));
            }
            for index in 0..count {
                // Since CUDA 12, cudaSetDevice initializes this device's
                // runtime and primary context. No kernels or model loads.
                check(set_device(index), &format!("cudaSetDevice({index})"))?;
            }
            tracing::info!(runtime_version = runtime, driver_api_version = driver,
                host_driver, devices = count, "CUDA startup validation passed");
            count as usize
        };
        let _ = self.runtime.set(lib);
        Ok(Some(WarmReport { devices }))
    }

    fn devices(&self) -> Vec<DeviceMetrics> {
        let count = self.nvml.device_count().unwrap_or(0);
        (0..count)
            .filter_map(|i| {
                let device = self.nvml.device_by_index(i).ok()?;
                let name = device.name().unwrap_or_else(|_| "unknown".into());
                let mem = device.memory_info().ok()?;
                let util = device.utilization_rates().ok();
                let temp = device.temperature(TemperatureSensor::Gpu).ok();
                Some(DeviceMetrics {
                    index: i,
                    vendor: GpuVendor::Nvidia,
                    family: GpuFamily::from_device_name(&name),
                    name,
                    vram_total_mb: mem.total / (1024 * 1024),
                    vram_used_mb: Some(mem.used / (1024 * 1024)),
                    vram_free_mb: Some(mem.free / (1024 * 1024)),
                    utilization_pct: util.map(|u| u.gpu),
                    temperature_c: temp,
                })
            })
            .collect()
    }

    fn memory_used_mb(&self) -> Option<u64> {
        let count = self.nvml.device_count().ok().filter(|&c| c > 0)?;
        let mut total = 0u64;
        for i in 0..count {
            if let Ok(device) = self.nvml.device_by_index(i) {
                if let Ok(mem) = device.memory_info() {
                    total += mem.used / (1024 * 1024);
                }
            }
        }
        Some(total)
    }

    fn memory_used_mb_on(&self, devices: &[u32]) -> Option<u64> {
        let mut total = 0u64;
        for &index in devices {
            let mem = self.nvml.device_by_index(index).ok()?.memory_info().ok()?;
            total += mem.used / (1024 * 1024);
        }
        Some(total)
    }
}

static NVML_LIB_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Initialize NVML, falling back to a filesystem search for the library
/// when the default loader path misses (containers without ldconfig).
fn init_nvml() -> Result<Nvml, NvmlError> {
    Nvml::init().or_else(|first_err| {
        let cached = NVML_LIB_PATH.get_or_init(find_nvml_lib);
        match cached {
            Some(path) => Nvml::builder()
                .lib_path(path.as_os_str())
                .init(),
            None => Err(first_err),
        }
    })
}

fn find_nvml_lib() -> Option<PathBuf> {
    let search_dirs = [
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/local/cuda/lib64",
    ];
    for dir in &search_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("libnvidia-ml.so") {
                    let path = entry.path();
                    tracing::info!(path = %path.display(), "found NVML library via search");
                    return Some(path);
                }
            }
        }
    }
    None
}
