//! Benchmark harness.
//!
//! Everything reported here is measured on the machine that runs it. The
//! external baseline helper only measures wall-clock time of a command it is
//! given (for example `llama-cli`); it never invents numbers for a runtime that
//! is not installed.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use aether_core::{AetherError, Result};
use aether_memory::process_memory;
use aether_runtime::Engine;

/// One measured run of the engine.
#[derive(Clone, Debug)]
pub struct BenchResult {
    pub model: String,
    pub prompt: String,
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub ttft_ms: f64,
    pub prompt_ms: f64,
    pub generation_ms: f64,
    pub tokens_per_second: f64,
    pub prompt_tokens_per_second: f64,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub peak_rss_bytes: Option<u64>,
    pub output: String,
}

impl BenchResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"engine\":\"aether {}\",\"model\":\"{}\",\"prompt\":\"{}\",\"prompt_tokens\":{},\"tokens\":{},\"ttft_ms\":{:.2},\"prompt_ms\":{:.2},\"generation_ms\":{:.2},\"tokens_per_second\":{:.2},\"prompt_tokens_per_second\":{:.2},\"weight_bytes\":{},\"kv_cache_bytes\":{},\"peak_rss_bytes\":{},\"output\":\"{}\"}}",
            aether_core::VERSION,
            escape(&self.model),
            escape(&self.prompt),
            self.prompt_tokens,
            self.tokens,
            self.ttft_ms,
            self.prompt_ms,
            self.generation_ms,
            self.tokens_per_second,
            self.prompt_tokens_per_second,
            self.weight_bytes,
            self.kv_bytes,
            self.peak_rss_bytes
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".into()),
            escape(&self.output)
        )
    }

    pub fn to_text(&self) -> String {
        format!(
            "model:            {}\nprompt tokens:    {}\ngenerated tokens: {}\nTTFT:             {:.1} ms\nprompt eval:      {:.1} ms ({:.2} tok/s)\ngeneration:       {:.1} ms ({:.2} tok/s)\nweights:          {:.1} MiB\nKV cache:         {:.1} MiB\npeak RSS:         {}\noutput:           {}\n",
            self.model,
            self.prompt_tokens,
            self.tokens,
            self.ttft_ms,
            self.prompt_ms,
            self.prompt_tokens_per_second,
            self.generation_ms,
            self.tokens_per_second,
            self.weight_bytes as f64 / 1048576.0,
            self.kv_bytes as f64 / 1048576.0,
            self.peak_rss_bytes
                .map(|b| format!("{:.1} MiB", b as f64 / 1048576.0))
                .unwrap_or_else(|| "n/a".into()),
            self.output.replace('\n', " ")
        )
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "")
}

/// Run one benchmark pass.
pub fn run(engine: &mut Engine, prompt: &str, max_new: usize) -> Result<BenchResult> {
    let generation = engine.generate(prompt, max_new)?;
    let m = &generation.metrics;
    Ok(BenchResult {
        model: engine.hparams().name.clone(),
        prompt: prompt.to_string(),
        prompt_tokens: m.prompt_tokens,
        tokens: m.tokens,
        ttft_ms: m.ttft_ms,
        prompt_ms: m.prompt_ms,
        generation_ms: m.generation_ms,
        tokens_per_second: m.tokens_per_second(),
        prompt_tokens_per_second: m.prompt_tokens_per_second(),
        weight_bytes: m.weight_bytes,
        kv_bytes: engine.kv_bytes(),
        peak_rss_bytes: m.peak_rss_bytes.or_else(|| process_memory().map(|p| p.peak_working_set_bytes)),
        output: generation.text,
    })
}

/// Result of running an external runtime for comparison.
pub struct ExternalRun {
    pub command: String,
    pub wall_ms: f64,
    pub exit_code: Option<i32>,
    pub stdout_tail: String,
    pub stderr_tail: String,
}

impl ExternalRun {
    pub fn to_text(&self) -> String {
        format!(
            "external: {}\n  wall time: {:.1} ms\n  exit code: {:?}\n  stdout: {}\n  stderr: {}\n",
            self.command,
            self.wall_ms,
            self.exit_code,
            self.stdout_tail,
            self.stderr_tail
        )
    }
}

/// Run an external inference command and measure its wall-clock time.
///
/// The caller supplies the exact command line (for example
/// `llama-cli -m model.gguf -p "..." -n 32`). Only wall time and the process
/// output are reported; tokens/s must be read from the tool's own output.
pub fn run_external(command: &str, args: &[&str]) -> Result<ExternalRun> {
    if command.is_empty() {
        return Err(AetherError::InvalidFormat("empty external command".into()));
    }
    let t0 = Instant::now();
    let output = Command::new(command).args(args).output()?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tail = |bytes: &[u8]| -> String {
        let s = String::from_utf8_lossy(bytes).to_string();
        let lines: Vec<&str> = s.lines().rev().take(5).collect();
        lines.into_iter().rev().collect::<Vec<_>>().join(" | ")
    };
    Ok(ExternalRun {
        command: format!("{} {}", command, args.join(" ")),
        wall_ms,
        exit_code: output.status.code(),
        stdout_tail: tail(&output.stdout),
        stderr_tail: tail(&output.stderr),
    })
}

/// True when `path` looks like a present file (used to skip missing baselines).
pub fn baseline_available(path: &str) -> bool {
    Path::new(path).is_file()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_is_well_formed_and_escapes_strings() {
        let r = BenchResult {
            model: "m\"q".into(),
            prompt: "a\nb".into(),
            prompt_tokens: 3,
            tokens: 4,
            ttft_ms: 1.0,
            prompt_ms: 2.0,
            generation_ms: 3.0,
            tokens_per_second: 1.333,
            prompt_tokens_per_second: 1.5,
            weight_bytes: 10,
            kv_bytes: 20,
            peak_rss_bytes: None,
            output: "ok".into(),
        };
        let j = r.to_json();
        assert!(j.contains("\\\"q"), "{j}");
        assert!(j.contains("\\n"), "{j}");
        assert!(j.contains("\"peak_rss_bytes\":null"), "{j}");
        // Count structural quotes only: an escaped `\"` inside a string is data.
        let bytes = j.as_bytes();
        let mut structural = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            let escaped = i > 0 && bytes[i - 1] == b'\\';
            if b == b'"' && !escaped {
                structural += 1;
            }
        }
        assert_eq!(structural % 2, 0, "unbalanced quotes: {j}");
    }

    #[test]
    fn external_run_reports_wall_time_for_a_real_process() {
        // Use a command that exists on every platform we target: the shell echo.
        #[cfg(windows)]
        let (cmd, args) = ("cmd", vec!["/C", "echo hi"]);
        #[cfg(not(windows))]
        let (cmd, args) = ("sh", vec!["-c", "echo hi"]);
        let r = run_external(cmd, &args).unwrap();
        assert!(r.wall_ms >= 0.0);
        assert!(r.stdout_tail.contains("hi"), "{}", r.stdout_tail);
    }

    #[test]
    fn empty_command_is_rejected() {
        assert!(run_external("", &[]).is_err());
    }

    #[test]
    fn baseline_availability_checks_the_filesystem() {
        assert!(!baseline_available("definitely-not-a-real-binary-xyz"));
    }
}

/// A set of repeated runs, with the statistics that make a single run honest.
///
/// `min`/`max` show the machine's noise floor; `median` is the number to quote.
#[derive(Clone, Debug, Default)]
pub struct BenchSummary {
    pub runs: Vec<BenchResult>,
}

impl BenchSummary {
    pub fn push(&mut self, r: BenchResult) {
        self.runs.push(r);
    }

    fn stat<F: Fn(&BenchResult) -> f64>(&self, f: F) -> Stat {
        let mut v: Vec<f64> = self.runs.iter().map(&f).collect();
        if v.is_empty() {
            return Stat::default();
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        let median = if n % 2 == 0 {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        } else {
            v[n / 2]
        };
        Stat { min: v[0], median, mean, max: v[n - 1] }
    }

    pub fn tokens_per_second(&self) -> Stat {
        self.stat(|r| r.tokens_per_second)
    }

    pub fn prompt_tokens_per_second(&self) -> Stat {
        self.stat(|r| r.prompt_tokens_per_second)
    }

    pub fn ttft_ms(&self) -> Stat {
        self.stat(|r| r.ttft_ms)
    }

    pub fn peak_rss_bytes(&self) -> Stat {
        self.stat(|r| r.peak_rss_bytes.unwrap_or(0) as f64)
    }

    /// One JSON object describing the whole set.
    pub fn to_json(&self) -> String {
        let tps = self.tokens_per_second();
        let ptps = self.prompt_tokens_per_second();
        let ttft = self.ttft_ms();
        let rss = self.peak_rss_bytes();
        let runs: Vec<String> = self.runs.iter().map(|r| r.to_json()).collect();
        format!(
            "{{\"runs\":{},\"tokens_per_second\":{},\"prompt_tokens_per_second\":{},\"ttft_ms\":{},\"peak_rss_bytes\":{},\"samples\":[{}]}}",
            self.runs.len(),
            tps.to_json(),
            ptps.to_json(),
            ttft.to_json(),
            rss.to_json(),
            runs.join(",")
        )
    }

    /// Header + one row per run. Times in ms, throughput in tokens/s, memory in bytes.
    pub fn to_csv(&self) -> String {
        let mut s = String::from(
            "run,prompt_tokens,tokens,ttft_ms,prompt_ms,generation_ms,tokens_per_second,prompt_tokens_per_second,weight_bytes,kv_cache_bytes,peak_rss_bytes
",
        );
        for (i, r) in self.runs.iter().enumerate() {
            s.push_str(&format!(
                "{},{},{},{:.2},{:.2},{:.2},{:.3},{:.3},{},{},{}
",
                i + 1,
                r.prompt_tokens,
                r.tokens,
                r.ttft_ms,
                r.prompt_ms,
                r.generation_ms,
                r.tokens_per_second,
                r.prompt_tokens_per_second,
                r.weight_bytes,
                r.kv_bytes,
                r.peak_rss_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "".into())
            ));
        }
        s
    }

    pub fn to_text(&self) -> String {
        let tps = self.tokens_per_second();
        let ptps = self.prompt_tokens_per_second();
        let ttft = self.ttft_ms();
        let rss = self.peak_rss_bytes();
        let mut s = format!("runs: {}
", self.runs.len());
        s.push_str(&format!(
            "generation:  median {:.2} tok/s  (min {:.2}, max {:.2}, mean {:.2})
",
            tps.median, tps.min, tps.max, tps.mean
        ));
        s.push_str(&format!(
            "prompt eval: median {:.2} tok/s  (min {:.2}, max {:.2})
",
            ptps.median, ptps.min, ptps.max
        ));
        s.push_str(&format!(
            "TTFT:        median {:.1} ms  (min {:.1}, max {:.1})
",
            ttft.median, ttft.min, ttft.max
        ));
        s.push_str(&format!(
            "peak RSS:    median {:.1} MiB  (max {:.1} MiB)
",
            rss.median / 1048576.0,
            rss.max / 1048576.0
        ));
        s
    }
}

/// Distribution of one metric across runs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stat {
    pub min: f64,
    pub median: f64,
    pub mean: f64,
    pub max: f64,
}

impl Stat {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"min\":{:.3},\"median\":{:.3},\"mean\":{:.3},\"max\":{:.3}}}",
            self.min, self.median, self.mean, self.max
        )
    }
}

/// Run the benchmark `runs` times.
pub fn run_repeated(
    engine: &mut Engine,
    prompt: &str,
    max_new: usize,
    runs: usize,
) -> Result<BenchSummary> {
    if runs == 0 {
        return Err(AetherError::InvalidFormat("runs must be >= 1".into()));
    }
    let mut summary = BenchSummary::default();
    for _ in 0..runs {
        summary.push(run(engine, prompt, max_new)?);
    }
    Ok(summary)
}

#[cfg(test)]
mod summary_tests {
    use super::*;

    fn fake(tps: f64, ttft: f64) -> BenchResult {
        BenchResult {
            model: "m".into(),
            prompt: "p".into(),
            prompt_tokens: 4,
            tokens: 16,
            ttft_ms: ttft,
            prompt_ms: ttft,
            generation_ms: 1000.0,
            tokens_per_second: tps,
            prompt_tokens_per_second: 10.0,
            weight_bytes: 1,
            kv_bytes: 2,
            peak_rss_bytes: Some(1024),
            output: "o".into(),
        }
    }

    #[test]
    fn statistics_are_ordered_and_use_the_median() {
        let mut s = BenchSummary::default();
        for v in [2.0, 3.0, 10.0] {
            s.push(fake(v, v));
        }
        let st = s.tokens_per_second();
        assert_eq!(st.min, 2.0);
        assert_eq!(st.median, 3.0);
        assert_eq!(st.max, 10.0);
        assert!((st.mean - 5.0).abs() < 1e-9);
    }

    #[test]
    fn even_sample_count_averages_the_middle() {
        let mut s = BenchSummary::default();
        for v in [1.0, 2.0, 3.0, 4.0] {
            s.push(fake(v, v));
        }
        assert_eq!(s.tokens_per_second().median, 2.5);
    }

    #[test]
    fn csv_has_a_header_and_one_row_per_run() {
        let mut s = BenchSummary::default();
        s.push(fake(1.0, 1.0));
        s.push(fake(2.0, 2.0));
        let csv = s.to_csv();
        let lines: Vec<&str> = csv.trim().lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("run,prompt_tokens,tokens"));
        assert!(lines[1].starts_with("1,4,16,"));
    }

    #[test]
    fn zero_runs_is_an_error_not_an_empty_result() {
        let mut engine = match std::env::var("AETHER_TEST_MODEL") {
            Ok(p) => match Engine::load(&p, aether_core::EngineConfig::default()) {
                Ok(e) => e,
                Err(_) => return,
            },
            Err(_) => return,
        };
        assert!(run_repeated(&mut engine, "x", 1, 0).is_err());
    }
}
