/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Platform abstraction: one detected platform per process, owning its
//! vendor handles for the process lifetime. Three vendor concerns
//! (detect, warm the driver, report devices) plus the host metrics every
//! vendor shares (disk, RAM, process memory), so a new backend (ROCm/HIP,
//! ...) is one file implementing one trait.

mod corby_memory;
mod cpu;
#[cfg(target_os = "linux")]
mod cuda;
mod family;
mod host;
pub(crate) use corby_memory::default_corby_host_memory_bytes;
pub(crate) use family::GpuFamily;
pub(crate) use host::disk_space_bytes;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(test)]
mod null;
mod platform;

#[cfg(test)]
pub(crate) use null::NullPlatform;
pub(crate) use platform::{detect, DeviceMetrics, Platform, WarmReport};
