//! Core types for AETHER ENGINE: errors, configuration, devices, metrics.
//!
//! This crate has no dependencies. Every other crate is built on these types so
//! that error reporting and resource accounting are uniform across backends.

use std::fmt;
use std::io;

/// Engine semantic version (from the crate manifest).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Project attribution string used in diagnostics and `--version` output.
pub const ATTRIBUTION: &str = "AETHER ENGINE — Founder & Project Director: Mohammad Hossam Alazzam (محمد حسام العزام)";

/// All errors produced by the engine.
#[derive(Debug)]
pub enum AetherError {
    /// Underlying I/O failure (file, socket, process).
    Io(io::Error),
    /// The file is not a valid GGUF container or violates the spec.
    InvalidFormat(String),
    /// The request is well formed but this build cannot execute it.
    Unsupported(String),
    /// Model architecture / tensor layout is not understood.
    UnsupportedArchitecture(String),
    /// Numerical or shape contract violation.
    Numeric(String),
    /// A required file or tensor is missing.
    NotFound(String),
    /// A configured resource limit would be exceeded.
    LimitExceeded(String),
    /// Work was cancelled by the caller.
    Cancelled,
}

impl fmt::Display for AetherError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AetherError::Io(e) => write!(f, "io error: {e}"),
            AetherError::InvalidFormat(m) => write!(f, "invalid GGUF: {m}"),
            AetherError::Unsupported(m) => write!(f, "unsupported: {m}"),
            AetherError::UnsupportedArchitecture(m) => write!(f, "unsupported architecture: {m}"),
            AetherError::Numeric(m) => write!(f, "numeric error: {m}"),
            AetherError::NotFound(m) => write!(f, "not found: {m}"),
            AetherError::LimitExceeded(m) => write!(f, "limit exceeded: {m}"),
            AetherError::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for AetherError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AetherError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for AetherError {
    fn from(e: io::Error) -> Self {
        AetherError::Io(e)
    }
}

/// Result alias used across the engine.
pub type Result<T> = std::result::Result<T, AetherError>;

/// Convenience constructor for format errors.
pub fn invalid<S: Into<String>>(msg: S) -> AetherError {
    AetherError::InvalidFormat(msg.into())
}

/// Convenience constructor for unsupported-feature errors.
pub fn unsupported<S: Into<String>>(msg: S) -> AetherError {
    AetherError::Unsupported(msg.into())
}

/// Physical device classes the scheduler can address.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Vulkan,
    Metal,
    Hip,
    Npu,
}

impl DeviceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Cuda => "cuda",
            DeviceKind::Vulkan => "vulkan",
            DeviceKind::Metal => "metal",
            DeviceKind::Hip => "hip",
            DeviceKind::Npu => "npu",
        }
    }
}

/// What a device can be trusted to do right now.
///
/// `available == false` means the backend was compiled in but no usable device
/// or driver was found; the scheduler must not dispatch work to it.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    pub name: String,
    pub available: bool,
    /// Bytes of dedicated memory (VRAM). `None` for unified-memory devices.
    pub memory_bytes: Option<u64>,
    /// Approximate parallel throughput units (SM/CU/EU or logical cores).
    pub compute_units: u32,
    /// Operations this backend implements natively in this build.
    pub capabilities: Vec<String>,
    /// Free-form explanation shown by `aether info --devices`.
    pub notes: String,
}

impl DeviceInfo {
    pub fn unavailable(kind: DeviceKind, name: &str, why: &str) -> Self {
        DeviceInfo {
            kind,
            name: name.to_string(),
            available: false,
            memory_bytes: None,
            compute_units: 0,
            capabilities: Vec::new(),
            notes: why.to_string(),
        }
    }

    pub fn supports(&self, op: &str) -> bool {
        self.available && self.capabilities.iter().any(|c| c == op)
    }
}

/// KV-cache storage precision.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    F32,
    F16,
}

/// Numerical policy for activations and weights at execution time.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrecisionPolicy {
    /// Keep weights in their stored blocks, dequantize per row-block on use.
    Stored,
    /// Materialize weights to f32 in memory (more RAM, fewer conversions).
    F32,
}

/// Sampling configuration.
#[derive(Copy, Clone, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0xA37E_2026,
        }
    }
}

impl SamplingConfig {
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

/// Engine-wide configuration.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Worker threads for CPU kernels. `0` = auto (logical cores - 1, min 1).
    pub threads: usize,
    /// Maximum tokens kept in the KV cache.
    pub max_context: usize,
    pub kv_precision: KvPrecision,
    pub precision: PrecisionPolicy,
    /// Hard ceiling for model weights resident in RAM, if set.
    pub memory_budget_bytes: Option<u64>,
    /// Enable predictive prefetch of the next layer while computing the current one.
    pub prefetch: bool,
    /// Prompt tokens processed per prefill chunk. Larger chunks amortise weight
    /// dequantization over more tokens; smaller chunks bound peak memory.
    pub prefill_chunk: usize,
    /// Emit per-stage timings on stderr.
    pub verbose: bool,
    pub sampling: SamplingConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            threads: 0,
            max_context: 2048,
            kv_precision: KvPrecision::F32,
            precision: PrecisionPolicy::Stored,
            memory_budget_bytes: None,
            prefetch: true,
            prefill_chunk: 64,
            verbose: false,
            sampling: SamplingConfig::default(),
        }
    }
}

impl EngineConfig {
    /// Resolve `threads = 0` into a concrete worker count.
    pub fn resolved_threads(&self) -> usize {
        if self.threads > 0 {
            return self.threads;
        }
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        cores.saturating_sub(1).max(1)
    }
}

/// Timing breakdown for one generation run.
#[derive(Clone, Debug, Default)]
pub struct RunMetrics {
    /// Milliseconds from request to the first emitted token.
    pub ttft_ms: f64,
    /// Tokens produced (excluding the prompt).
    pub tokens: usize,
    /// Prompt tokens processed.
    pub prompt_tokens: usize,
    /// Milliseconds spent in prompt evaluation.
    pub prompt_ms: f64,
    /// Milliseconds spent generating.
    pub generation_ms: f64,
    /// Peak resident set size in bytes, if measurable.
    pub peak_rss_bytes: Option<u64>,
    /// Peak bytes held by the model weights.
    pub weight_bytes: u64,
}

impl RunMetrics {
    pub fn tokens_per_second(&self) -> f64 {
        if self.generation_ms <= 0.0 {
            return 0.0;
        }
        self.tokens as f64 * 1000.0 / self.generation_ms
    }

    pub fn prompt_tokens_per_second(&self) -> f64 {
        if self.prompt_ms <= 0.0 {
            return 0.0;
        }
        self.prompt_tokens as f64 * 1000.0 / self.prompt_ms
    }

    /// One-line JSON object with the measured numbers (no fabricated fields).
    pub fn to_json(&self) -> String {
        format!(
            "{{\"ttft_ms\":{:.2},\"tokens\":{},\"prompt_tokens\":{},\"prompt_ms\":{:.2},\"generation_ms\":{:.2},\"tokens_per_second\":{:.2},\"prompt_tokens_per_second\":{:.2},\"weight_bytes\":{},\"peak_rss_bytes\":{}}}",
            self.ttft_ms,
            self.tokens,
            self.prompt_tokens,
            self.prompt_ms,
            self.generation_ms,
            self.tokens_per_second(),
            self.prompt_tokens_per_second(),
            self.weight_bytes,
            self.peak_rss_bytes
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".to_string())
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_resolve_to_at_least_one() {
        let mut c = EngineConfig::default();
        assert_eq!(c.resolved_threads() >= 1, true);
        c.threads = 3;
        assert_eq!(c.resolved_threads(), 3);
    }

    #[test]
    fn metrics_json_has_no_nan() {
        let m = RunMetrics {
            ttft_ms: 12.5,
            tokens: 10,
            prompt_tokens: 5,
            prompt_ms: 20.0,
            generation_ms: 500.0,
            ..Default::default()
        };
        let j = m.to_json();
        assert!(j.contains("\"tokens_per_second\":20.00"), "{j}");
        assert!(j.contains("\"peak_rss_bytes\":null"), "{j}");
    }

    #[test]
    fn unsupported_device_is_not_supporting() {
        let d = DeviceInfo::unavailable(DeviceKind::Cuda, "cuda", "no driver");
        assert!(!d.supports("matmul"));
    }
}
