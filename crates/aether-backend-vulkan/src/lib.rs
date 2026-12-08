//! vulkan backend.
//!
//! This crate exists so the scheduler has a concrete, honest target to probe.
//! No kernels are dispatched here yet: the `probe` function reports the device
//! as unavailable with the reason, and the scheduler therefore never routes
//! work to it. Implementing the backend means filling in the same operation set
//! that `aether-backend-cpu` exposes, plus a capability list.

use aether_core::{DeviceInfo, DeviceKind};

/// Operations a fully implemented backend must provide.
pub const REQUIRED_OPS: &[&str] = &["matvec", "rmsnorm", "rope", "attention", "swiglu"];

/// Probe for this device class. Always unavailable in Milestone 1.
pub fn probe() -> DeviceInfo {
    DeviceInfo::unavailable(
        DeviceKind::Vulkan,
        "vulkan",
        "backend scaffolded but no kernels implemented in this build",
    )
}

/// Runtime entry point used by the scheduler once a backend is implemented.
pub fn is_available() -> bool {
    probe().available
}
