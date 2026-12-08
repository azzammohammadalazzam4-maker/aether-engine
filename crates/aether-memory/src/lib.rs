//! Memory subsystem: system memory probing, budget planning and accounting.
//!
//! Milestone 1 provides the *measurement and planning* half of the memory
//! engine: it knows how much RAM exists, how much a model plus KV cache will
//! need, and whether that fits. Tiered eviction, predictive prefetch and
//! zero-copy paths arrive with the streaming loader (Milestone 2); this crate
//! deliberately does not pretend they exist.

use aether_core::{AetherError, Result};

/// Physical memory snapshot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl SystemMemory {
    pub fn used_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.available_bytes)
    }

    pub fn summary(&self) -> String {
        format!(
            "{:.2} GiB total, {:.2} GiB available",
            self.total_bytes as f64 / 1073741824.0,
            self.available_bytes as f64 / 1073741824.0
        )
    }
}

/// Query physical memory. Returns `None` when the platform has no query path.
#[cfg(windows)]
pub fn system_memory() -> Option<SystemMemory> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
    status.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        None
    } else {
        Some(SystemMemory {
            total_bytes: status.ull_total_phys,
            available_bytes: status.ull_avail_phys,
        })
    }
}

#[cfg(not(windows))]
pub fn system_memory() -> Option<SystemMemory> {
    // Minimal portable fallback: read /proc/meminfo on Linux.
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("MemTotal:") => total = it.next().and_then(|v| v.parse::<u64>().ok()),
            Some("MemAvailable:") => avail = it.next().and_then(|v| v.parse::<u64>().ok()),
            _ => {}
        }
    }
    match (total, avail) {
        (Some(t), Some(a)) => Some(SystemMemory {
            total_bytes: t * 1024,
            available_bytes: a * 1024,
        }),
        _ => None,
    }
}

/// Peak and current working set for this process, when measurable.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProcessMemory {
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
}

#[cfg(windows)]
pub fn process_memory() -> Option<ProcessMemory> {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut c: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    if ok == 0 {
        None
    } else {
        Some(ProcessMemory {
            working_set_bytes: c.WorkingSetSize as u64,
            peak_working_set_bytes: c.PeakWorkingSetSize as u64,
        })
    }
}

#[cfg(not(windows))]
pub fn process_memory() -> Option<ProcessMemory> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut rss = 0u64;
    let mut peak = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next()?.parse::<u64>().ok()? * 1024;
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            peak = rest.split_whitespace().next()?.parse::<u64>().ok()? * 1024;
        }
    }
    Some(ProcessMemory { working_set_bytes: rss, peak_working_set_bytes: peak })
}

/// Inputs for a memory plan.
#[derive(Copy, Clone, Debug)]
pub struct PlanRequest {
    /// Bytes of tensor payload the model stores (quantized, on disk and in RAM).
    pub weight_bytes: u64,
    pub n_layer: usize,
    pub n_ctx: usize,
    /// `n_head_kv * head_dim`
    pub kv_width: usize,
    /// Bytes per KV element (4 for f32, 2 for f16).
    pub kv_element_bytes: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    /// Optional operator budget; defaults to 75% of available RAM.
    pub budget_bytes: Option<u64>,
}

/// Estimated memory split.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_bytes: u64,
    pub total_bytes: u64,
    pub budget_bytes: u64,
    pub available_bytes: Option<u64>,
    pub fits: bool,
    pub notes: Vec<String>,
}

impl MemoryPlan {
    pub fn summary(&self) -> String {
        format!(
            "weights {:.1} MiB + KV {:.1} MiB + activations {:.1} MiB = {:.1} MiB (budget {:.1} MiB) -> {}",
            self.weight_bytes as f64 / 1048576.0,
            self.kv_cache_bytes as f64 / 1048576.0,
            self.activation_bytes as f64 / 1048576.0,
            self.total_bytes as f64 / 1048576.0,
            self.budget_bytes as f64 / 1048576.0,
            if self.fits { "fits" } else { "does not fit" }
        )
    }
}

/// Build a plan and check it against the machine's budget.
pub fn plan(req: &PlanRequest) -> Result<MemoryPlan> {
    if req.n_layer == 0 || req.kv_width == 0 {
        return Err(AetherError::Numeric("invalid plan request: zero layers or kv width".into()));
    }
    let kv_cache_bytes =
        (2 * req.n_layer * req.kv_width * req.n_ctx * req.kv_element_bytes) as u64;

    // Peak activations of the forward pass (single token, f32):
    // x, h, q, k, v, attn_out, gate, up, down, final logits row are live at
    // different moments; the largest simultaneous set is bounded by this sum.
    let act_f32 = req.n_embd * 3
        + req.n_head * req.head_dim
        + 2 * req.kv_width
        + req.n_ff * 2
        + req.n_ff
        + req.n_vocab.max(req.n_embd);
    let activation_bytes = (act_f32 * 4) as u64;

    let total_bytes = req
        .weight_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(activation_bytes);

    let sys = system_memory();
    let budget_bytes = req
        .budget_bytes
        .or_else(|| sys.map(|m| m.available_bytes * 3 / 4))
        .unwrap_or(u64::MAX);

    let mut notes = Vec::new();
    if let Some(m) = sys {
        notes.push(format!("system memory: {}", m.summary()));
        if req.weight_bytes > m.total_bytes {
            notes.push("model weights alone exceed physical RAM".to_string());
        }
    }
    let fits = total_bytes <= budget_bytes;
    if !fits {
        notes.push(format!(
            "plan needs {:.1} MiB but budget is {:.1} MiB; reduce context or use a smaller quantization",
            total_bytes as f64 / 1048576.0,
            budget_bytes as f64 / 1048576.0
        ));
    }

    Ok(MemoryPlan {
        weight_bytes: req.weight_bytes,
        kv_cache_bytes,
        activation_bytes,
        total_bytes,
        budget_bytes,
        available_bytes: sys.map(|m| m.available_bytes),
        fits,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> PlanRequest {
        PlanRequest {
            weight_bytes: 100 * 1048576,
            n_layer: 30,
            n_ctx: 2048,
            kv_width: 192,
            kv_element_bytes: 4,
            n_embd: 576,
            n_ff: 1536,
            n_vocab: 49152,
            n_head: 9,
            head_dim: 64,
            budget_bytes: Some(2 * 1073741824),
        }
    }

    #[test]
    fn kv_bytes_match_closed_form() {
        let r = req();
        let p = plan(&r).unwrap();
        let expect = (2 * 30 * 192 * 2048 * 4) as u64;
        assert_eq!(p.kv_cache_bytes, expect);
    }

    #[test]
    fn plan_totals_add_up() {
        let p = plan(&req()).unwrap();
        assert_eq!(
            p.total_bytes,
            p.weight_bytes + p.kv_cache_bytes + p.activation_bytes
        );
        assert!(p.fits);
        assert!(p.summary().contains("fits"));
    }

    #[test]
    fn tight_budget_is_reported_as_not_fitting() {
        let mut r = req();
        r.budget_bytes = Some(64 * 1048576);
        let p = plan(&r).unwrap();
        assert!(!p.fits);
        assert!(p.notes.iter().any(|n| n.contains("budget")));
    }

    #[test]
    fn zero_layers_rejected() {
        let mut r = req();
        r.n_layer = 0;
        assert!(plan(&r).is_err());
    }

    #[test]
    fn system_memory_probe_returns_plausible_numbers_if_supported() {
        if let Some(m) = system_memory() {
            assert!(m.total_bytes > 256 * 1048576, "{m:?}");
            assert!(m.available_bytes <= m.total_bytes);
            assert!(m.used_bytes() <= m.total_bytes);
        }
    }
}
