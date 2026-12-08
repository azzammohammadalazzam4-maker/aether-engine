//! HIP (AMD GPU) backend.
//!
//! Scaffolded, not implemented: `probe()` reports the device as unavailable
//! with the reason, and the scheduler therefore never dispatches to it.
//! A real implementation must provide every operation in `REQUIRED_OPS` plus
//! device memory management; until then this crate must not be described as
//! AMD acceleration.

use aether_core::{DeviceInfo, DeviceKind};

/// Operations a completed backend must implement.
pub const REQUIRED_OPS: &[&str] = &["matvec", "rmsnorm", "rope", "attention", "swiglu"];

/// Probe for an AMD HIP device.
pub fn probe() -> DeviceInfo {
    DeviceInfo::unavailable(
        DeviceKind::Hip,
        "HIP",
        "backend scaffolded but no kernels implemented in this build",
    )
}

pub fn is_available() -> bool {
    probe().available
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_is_reported_unavailable_not_silently_used() {
        let d = probe();
        assert!(!d.available);
        assert!(!d.supports("matvec"));
        assert!(!is_available());
    }
}
