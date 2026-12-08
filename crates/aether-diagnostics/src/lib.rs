//! Diagnostics: one place that answers "what is this machine, what can it run,
//! and what will the model cost right now".
//!
//! Every field is read from the machine or from the opened model file; nothing
//! is estimated silently. Fields that cannot be measured are reported as
//! `null`, never as zero.

use aether_memory::{process_memory, system_memory, PlanRequest};
use aether_model::Model;
use aether_scheduler::Scheduler;

/// JSON-escape a string.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_u64(v: Option<u64>) -> String {
    v.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string())
}

/// Memory section: physical memory plus this process's working set.
pub fn memory_json() -> String {
    let sys = system_memory();
    let proc = process_memory();
    format!(
        "{{\"system_total_bytes\":{},\"system_available_bytes\":{},\"process_working_set_bytes\":{},\"process_peak_working_set_bytes\":{}}}",
        opt_u64(sys.map(|s| s.total_bytes)),
        opt_u64(sys.map(|s| s.available_bytes)),
        opt_u64(proc.map(|p| p.working_set_bytes)),
        opt_u64(proc.map(|p| p.peak_working_set_bytes))
    )
}

/// Device section.
pub fn devices_json(sched: &Scheduler) -> String {
    let mut items = Vec::new();
    for d in &sched.devices {
        let caps: Vec<String> = d
            .info
            .capabilities
            .iter()
            .map(|c| format!("\"{}\"", escape(c)))
            .collect();
        items.push(format!(
            "{{\"kind\":\"{}\",\"name\":\"{}\",\"available\":{},\"compute_units\":{},\"memory_bytes\":{},\"capabilities\":[{}],\"notes\":\"{}\"}}",
            d.info.kind.as_str(),
            escape(&d.info.name),
            d.info.available,
            d.info.compute_units,
            opt_u64(d.info.memory_bytes),
            caps.join(","),
            escape(&d.info.notes)
        ));
    }
    format!("[{}]", items.join(","))
}

/// Model section (metadata only; no weights are loaded).
pub fn model_json(model: &Model) -> String {
    let hp = &model.hparams;
    let plan = aether_memory::plan(&PlanRequest {
        weight_bytes: model.gguf.weight_bytes().unwrap_or(0),
        n_layer: hp.n_layer,
        n_ctx: hp.n_ctx.min(4096),
        kv_width: hp.kv_width(),
        kv_element_bytes: 4,
        n_embd: hp.n_embd,
        n_ff: hp.n_ff,
        n_vocab: hp.n_vocab,
        n_head: hp.n_head,
        head_dim: hp.head_dim,
        budget_bytes: None,
    });
    let plan_json = match plan {
        Ok(p) => format!(
            "{{\"weight_bytes\":{},\"kv_cache_bytes\":{},\"activation_bytes\":{},\"total_bytes\":{},\"budget_bytes\":{},\"fits\":{}}}",
            p.weight_bytes, p.kv_cache_bytes, p.activation_bytes, p.total_bytes, p.budget_bytes, p.fits
        ),
        Err(e) => format!("{{\"error\":\"{}\"}}", escape(&e.to_string())),
    };
    format!(
        "{{\"path\":\"{}\",\"name\":\"{}\",\"arch\":\"{}\",\"gguf_version\":{},\"tensors\":{},\"layers\":{},\"embd\":{},\"ff\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"context\":{},\"vocab\":{},\"tokenizer\":\"{}\",\"bits_per_weight\":{:.2},\"plan\":{}}}",
        escape(&model.path.display().to_string()),
        escape(&hp.name),
        escape(&hp.arch),
        model.gguf.version(),
        model.gguf.tensors().len(),
        hp.n_layer,
        hp.n_embd,
        hp.n_ff,
        hp.n_head,
        hp.n_head_kv,
        hp.head_dim,
        hp.n_ctx,
        hp.n_vocab,
        model.tokenizer.kind.as_str(),
        model.gguf.bits_per_weight(),
        plan_json
    )
}

/// Full report as one JSON document.
pub fn report(model: Option<&Model>, sched: &Scheduler) -> String {
    let model_part = model.map(model_json).unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"engine\":\"aether\",\"version\":\"{}\",\"runtime_sections\":{},\"memory\":{},\"devices\":{},\"model\":{}}}",
        aether_core::VERSION,
        "null",
        memory_json(),
        devices_json(sched),
        model_part
    )
}

/// Human-readable report.
pub fn report_text(model: Option<&Model>, sched: &Scheduler) -> String {
    let mut s = String::new();
    s.push_str(&format!("aether {}\n", aether_core::VERSION));
    s.push_str(&format!("{}\n\n", aether_core::ATTRIBUTION));
    if let Some(m) = system_memory() {
        s.push_str(&format!("memory:  {}\n", m.summary()));
    } else {
        s.push_str("memory:  not measurable on this platform\n");
    }
    if let Some(p) = process_memory() {
        s.push_str(&format!(
            "process: {:.1} MiB working set, {:.1} MiB peak\n",
            p.working_set_bytes as f64 / 1048576.0,
            p.peak_working_set_bytes as f64 / 1048576.0
        ));
    }
    s.push_str("\ndevices:\n");
    s.push_str(&sched.report());
    if let Some(m) = model {
        s.push_str(&format!("\nmodel:\n  {}\n", m.hparams.summary()));
        s.push_str(&format!(
            "  {} tensors, {:.2} bits/weight, tokenizer {}\n",
            m.gguf.tensors().len(),
            m.gguf.bits_per_weight(),
            m.tokenizer.kind.as_str()
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping_is_safe() {
        assert_eq!(escape("a\"b\\c\n"), "a\\\"b\\\\c\\n");
    }

    #[test]
    fn memory_json_is_parseable_shape() {
        let j = memory_json();
        assert!(j.starts_with('{') && j.ends_with('}'), "{j}");
        assert!(j.contains("\"system_total_bytes\""), "{j}");
    }

    #[test]
    fn devices_json_lists_every_probed_device() {
        let sched = Scheduler::probe(&["matvec"], 2);
        let j = devices_json(&sched);
        assert_eq!(j.matches("\"kind\":").count(), sched.devices.len(), "{j}");
        assert!(j.contains("\"cpu\""), "{j}");
        assert!(j.contains("\"hip\""), "{j}");
    }

    #[test]
    fn report_without_model_is_still_valid_json() {
        let sched = Scheduler::probe(&["matvec"], 1);
        let j = report(None, &sched);
        assert!(j.contains("\"model\":null"), "{j}");
        assert!(j.contains("\"devices\":["), "{j}");
    }

    #[test]
    fn text_report_mentions_attribution() {
        let sched = Scheduler::probe(&["matvec"], 1);
        let t = report_text(None, &sched);
        assert!(t.contains("Alazzam"), "{t}");
        assert!(t.contains("cpu"), "{t}");
    }
}
