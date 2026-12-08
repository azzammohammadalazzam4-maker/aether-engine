//! Adaptive compute scheduler.
//!
//! The scheduler's job in Milestone 1 is honest: probe every device, record
//! what it can actually execute, and route each operation only to a backend
//! that advertises the capability. A device that is not present or not
//! implemented is reported as unavailable with a reason instead of being used
//! as a silent fallback.

use aether_core::{DeviceInfo, DeviceKind};
use aether_memory::SystemMemory;

/// One schedulable device plus its measured/estimated throughput.
#[derive(Clone, Debug)]
pub struct DeviceEntry {
    pub info: DeviceInfo,
    /// Estimated f32 GFLOP/s for a dense matvec of this device, when known.
    pub est_gflops: Option<f64>,
    /// Estimated bytes/s between system RAM and this device.
    pub est_link_bytes_per_s: Option<f64>,
}

/// The scheduler.
#[derive(Clone, Debug)]
pub struct Scheduler {
    pub devices: Vec<DeviceEntry>,
    pub threads: usize,
    pub memory: Option<SystemMemory>,
}

impl Scheduler {
    /// Probe the machine.
    ///
    /// `cpu_caps` are the operations the compiled CPU backend implements;
    /// GPU/NPU entries are probed by their own crates in later milestones.
    pub fn probe(cpu_caps: &[&str], threads: usize) -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);
        let memory = aether_memory::system_memory();
        let cpu = DeviceInfo {
            kind: DeviceKind::Cpu,
            name: cpu_brand(),
            available: true,
            memory_bytes: memory.map(|m| m.total_bytes),
            compute_units: cores,
            capabilities: cpu_caps.iter().map(|s| s.to_string()).collect(),
            notes: "scalar/SIMD kernels; one worker per logical core".to_string(),
        };
        let mut devices = vec![DeviceEntry {
            info: cpu,
            // Conservative: ~2 f32 FLOP per element per cycle per core at 3 GHz
            // is a *model* used only for ordering decisions.
            est_gflops: Some(cores as f64 * 3.0 * 2.0 * 0.25),
            est_link_bytes_per_s: Some(12.0e9),
        }];
        for (kind, name, why) in [
            (DeviceKind::Cuda, "CUDA", "no CUDA backend enabled in this build"),
            (DeviceKind::Vulkan, "Vulkan", "no Vulkan backend enabled in this build"),
            (DeviceKind::Metal, "Metal", "Metal is Apple-only"),
            (DeviceKind::Hip, "HIP", "no HIP backend enabled in this build"),
            (DeviceKind::Npu, "NPU", "no NPU backend enabled in this build"),
        ] {
            devices.push(DeviceEntry {
                info: DeviceInfo::unavailable(kind, name, why),
                est_gflops: None,
                est_link_bytes_per_s: None,
            });
        }
        Scheduler { devices, threads, memory }
    }

    /// All devices that can execute `op`, best first.
    pub fn candidates(&self, op: &str) -> Vec<&DeviceEntry> {
        let mut v: Vec<&DeviceEntry> = self.devices.iter().filter(|d| d.info.supports(op)).collect();
        v.sort_by(|a, b| {
            b.est_gflops
                .unwrap_or(0.0)
                .partial_cmp(&a.est_gflops.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v
    }

    /// Pick the fastest device for `op`, or `None` if nothing supports it.
    pub fn select(&self, op: &str) -> Option<&DeviceEntry> {
        self.candidates(op).into_iter().next()
    }

    /// True when every operation in the list has at least one backend.
    pub fn can_run(&self, ops: &[&str]) -> bool {
        ops.iter().all(|op| self.select(op).is_some())
    }

    /// Report of the machine, used by `aether devices`.
    pub fn report(&self) -> String {
        let mut s = String::new();
        if let Some(m) = self.memory {
            s.push_str(&format!("memory: {}\n", m.summary()));
        }
        for d in &self.devices {
            let status = if d.info.available { "available" } else { "unavailable" };
            s.push_str(&format!(
                "- {:<7} {:<20} {:<12} units={:<3} {}\n",
                d.info.kind.as_str(),
                d.info.name,
                status,
                d.info.compute_units,
                if d.info.available {
                    d.info.capabilities.join(",")
                } else {
                    d.info.notes.clone()
                }
            ));
        }
        s
    }
}

fn cpu_brand() -> String {
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some(v) = rest.split(':').nth(1) {
                    return format!("CPU ({})", v.trim());
                }
            }
        }
    }
    let arch = std::env::consts::ARCH;
    format!("CPU ({arch})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_cpu_as_available_with_capabilities() {
        let s = Scheduler::probe(&["matvec", "attention"], 4);
        let cpu = s.select("matvec").expect("cpu must support matvec");
        assert_eq!(cpu.info.kind, DeviceKind::Cpu);
        assert!(cpu.info.available);
    }

    #[test]
    fn unavailable_backends_are_never_selected() {
        let s = Scheduler::probe(&["matvec"], 2);
        for d in &s.devices {
            if !d.info.available {
                assert!(!d.info.supports("matvec"));
            }
        }
        assert!(s.select("this-op-does-not-exist").is_none());
    }

    #[test]
    fn can_run_checks_every_operation() {
        let s = Scheduler::probe(&["matvec", "attention"], 2);
        assert!(s.can_run(&["matvec", "attention"]));
        assert!(!s.can_run(&["matvec", "tensor-core-gemm"]));
    }

    #[test]
    fn report_lists_devices() {
        let s = Scheduler::probe(&["matvec"], 2);
        let r = s.report();
        assert!(r.contains("cpu"), "{r}");
        assert!(r.contains("cuda"), "{r}");
    }
}
