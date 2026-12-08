//! `aether` command line interface.
//!
//! Commands:
//!   aether info    <model.gguf> [--tensors] [--json]
//!   aether run     -m <model.gguf> -p <prompt> [-n N] [--temp T] ...
//!   aether bench   -m <model.gguf> [-p prompt] [-n N] [--json]
//!   aether serve   -m <model.gguf> [--port 8088] [--host 127.0.0.1]
//!   aether devices
//!   aether diagnostics [-m model.gguf] [--json]
//!
//! Argument parsing is manual: the engine intentionally has no dependency on an
//! argument-parsing crate.

use std::io::Write;
use std::process::ExitCode;

use aether_core::{AetherError, EngineConfig, Result, SamplingConfig, VERSION, ATTRIBUTION};
use aether_model::Model;
use aether_runtime::Engine;
use aether_scheduler::Scheduler;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aether: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.is_empty() { &args[..] } else { &args[1..] };

    match cmd {
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("aether {VERSION}");
            println!("{ATTRIBUTION}");
            Ok(())
        }
        "info" => cmd_info(rest),
        "run" => cmd_run(rest),
        "bench" => cmd_bench(rest),
        "serve" => cmd_serve(rest),
        "devices" => cmd_devices(),
        "diagnostics" => cmd_diagnostics(rest),
        "tokens" => cmd_tokens(rest),
        "dump" => cmd_dump(rest),
        "logits" => cmd_logits(rest),
        other => Err(AetherError::InvalidFormat(format!(
            "unknown command '{other}' (try: info, run, bench, serve, devices, diagnostics, help)"
        ))),
    }
}

fn print_help() {
    println!("aether {VERSION} — hardware-adaptive local inference engine");
    println!("{ATTRIBUTION}");
    println!();
    println!("USAGE:");
    println!("  aether info    <model.gguf> [--tensors] [--json]");
    println!("  aether run     -m <model.gguf> -p <prompt> [options]");
    println!("  aether bench   -m <model.gguf> [--runs N] [--csv out.csv] [--json]");
    println!("  aether serve   -m <model.gguf> [--port 8088] [--host 127.0.0.1]");
    println!("  aether devices");
    println!("  aether diagnostics [-m model.gguf] [--json]");
    println!("  aether tokens   -p <text>            tokenizer round-trip diagnostics");
    println!("  aether logits   -m <model> -p <text> top logits of the last prompt position");
    println!();
    println!("OPTIONS:");
    println!("  -m, --model <path>     GGUF model file (required for run/bench/serve)");
    println!("  -c, --config <path>    configuration file (engine/sampling/server sections)");
    println!("  -p, --prompt <text>    prompt (default for bench: \"The capital of France is\")");
    println!("  -n, --tokens <N>       tokens to generate (default 32)");
    println!("      --temp <T>         sampling temperature, 0 = greedy (default 0)");
    println!("      --top-k <K>        top-k filter (default 0 = off)");
    println!("      --top-p <P>        nucleus sampling (default 1.0)");
    println!("      --rep <R>          repetition penalty (default 1.0)");
    println!("      --seed <S>         RNG seed");
    println!("      --threads <T>      worker threads (default: cores - 1)");
    println!("      --ctx <N>          KV context length (default 2048, capped by model)");
    println!("      --json             machine-readable output");
    println!("      --quiet            suppress per-token streaming on stdout");
}

fn flag(args: &[String], names: &[&str]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if names.contains(&args[i].as_str()) {
            if i + 1 < args.len() {
                return Some(args[i + 1].clone());
            }
            return None;
        }
        i += 1;
    }
    None
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn positional(args: &[String]) -> Option<String> {
    let valued = [
        "-m", "--model", "-p", "--prompt", "-n", "--tokens", "--temp", "--top-k", "--top-p",
        "--rep", "--seed", "--threads", "--ctx", "--port", "--host",
    ];
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        return Some(args[i].clone());
    }
    None
}

fn model_path(args: &[String]) -> Result<String> {
    flag(args, &["-m", "--model"])
        .or_else(|| positional(args))
        .ok_or_else(|| AetherError::InvalidFormat("missing model path (-m <model.gguf>)".into()))
}

fn parse_num<T: std::str::FromStr>(args: &[String], names: &[&str], default: T) -> T {
    flag(args, names)
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

/// Model path, if one was given.
fn model_path_opt(args: &[String]) -> Option<String> {
    flag(args, &["-m", "--model"])
}

fn engine_config(args: &[String]) -> Result<EngineConfig> {
    let mut cfg = EngineConfig::default();
    cfg.threads = parse_num(args, &["--threads"], 0usize);
    cfg.max_context = parse_num(args, &["--ctx"], 2048usize);
    cfg.sampling = SamplingConfig {
        temperature: parse_num(args, &["--temp"], 0.0f32),
        top_k: parse_num(args, &["--top-k"], 0usize),
        top_p: parse_num(args, &["--top-p"], 1.0f32),
        repetition_penalty: parse_num(args, &["--rep"], 1.0f32),
        seed: parse_num(args, &["--seed"], 0xA37E_2026u64),
    };
    cfg.verbose = has(args, "--verbose");
    if let Some(path) = flag(args, &["--config", "-c"]) {
        let file = aether_config::Config::from_file(&path)?;
        file.apply_to_engine(&mut cfg)?;
        // Explicit command-line flags win over the file.
        let t = parse_num(args, &["--threads"], cfg.threads);
        cfg.threads = t;
        let c = parse_num(args, &["--ctx"], cfg.max_context);
        cfg.max_context = c;
        if !has(args, "--temp") && !has(args, "--top-k") && !has(args, "--top-p") && !has(args, "--rep") {
            // keep sampling from the file
        } else {
            let s = &mut cfg.sampling;
            if has(args, "--temp") {
                s.temperature = parse_num(args, &["--temp"], s.temperature);
            }
            if has(args, "--top-k") {
                s.top_k = parse_num(args, &["--top-k"], s.top_k);
            }
            if has(args, "--top-p") {
                s.top_p = parse_num(args, &["--top-p"], s.top_p);
            }
            if has(args, "--rep") {
                s.repetition_penalty = parse_num(args, &["--rep"], s.repetition_penalty);
            }
            if has(args, "--seed") {
                s.seed = parse_num(args, &["--seed"], s.seed);
            }
        }
    }
    Ok(cfg)
}

fn cmd_diagnostics(args: &[String]) -> Result<()> {
    let sched = Scheduler::probe(aether_backend_cpu_caps(), parse_num(args, &["--threads"], 0usize));
    let model = model_path_opt(args)
        .map(|p| Model::open_meta(&p))
        .transpose()?;
    if has(args, "--json") {
        println!("{}", aether_diagnostics::report(model.as_ref(), &sched));
    } else {
        print!("{}", aether_diagnostics::report_text(model.as_ref(), &sched));
    }
    Ok(())
}

fn cmd_devices() -> Result<()> {
    let sched = Scheduler::probe(aether_backend_cpu_caps(), 0);
    print!("{}", sched.report());
    Ok(())
}

fn aether_backend_cpu_caps() -> &'static [&'static str] {
    // Kept as a function so the capability list has exactly one source of truth.
    aether_backend_cpu::CAPABILITIES
}


fn cmd_tokens(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let text = flag(args, &["-p", "--prompt"]).unwrap_or_else(|| "The capital of France is".to_string());
    let model = Model::open_meta(&path)?;
    let ids = model.tokenizer.encode(&text);
    println!("tokenizer: {}", model.tokenizer.kind.as_str());
    println!("text:      {text:?}");
    println!("tokens:    {ids:?}");
    let pieces: Vec<String> = ids
        .iter()
        .map(|&id| format!("{:?}", model.tokenizer.token(id).unwrap_or("<oob>")))
        .collect();
    println!("pieces:    [{}]", pieces.join(", "));
    let back = model.tokenizer.decode(&ids);
    println!("round-trip: {back:?}");
    println!("match:     {}", back == text);
    Ok(())
}

fn cmd_logits(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let prompt = flag(args, &["-p", "--prompt"]).unwrap_or_else(|| "The capital of France is".to_string());
    let top = parse_num(args, &["--top"], 10usize);
    let cfg = engine_config(args)?;
    let mut engine = Engine::load(&path, cfg)?;
    let logits = engine.last_logits(&prompt)?;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    // softmax over the full distribution for reporting
    let max = logits[idx[0]];
    let denom: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    println!("prompt: {prompt:?} ({} tokens)", engine.encode(&prompt).len());
    for &i in idx.iter().take(top) {
        let p = (logits[i] - max).exp() / denom;
        println!(
            "  {:>6} p={:.6} logit={:>9.4}  {:?}",
            i,
            p,
            logits[i],
            engine.decode(&[i as u32])
        );
    }
    Ok(())
}


fn cmd_dump(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let name = flag(args, &["--tensor"]).ok_or_else(|| {
        AetherError::InvalidFormat("missing --tensor <name> (e.g. blk.0.attn_q.weight)".into())
    })?;
    let row = parse_num(args, &["--row"], 0usize);
    let show = parse_num(args, &["--show"], 8usize);
    let gguf = aether_storage::GgufFile::open(&path)?;
    let info = gguf
        .tensor(&name)
        .ok_or_else(|| AetherError::NotFound(format!("tensor {name}")))?;
    let cols = info.row_len();
    let bytes = gguf.tensor_bytes(&name)?;
    let row_bytes = info.ty.row_bytes(cols)?;
    if row >= info.rows() {
        return Err(AetherError::LimitExceeded(format!(
            "row {row} out of range (rows={})",
            info.rows()
        )));
    }
    let start = row * row_bytes;
    let mut vals = vec![0f32; cols];
    aether_quantization::dequantize(
        info.ty,
        &bytes[start..start + row_bytes],
        &mut vals,
    )?;
    let mean = vals.iter().sum::<f32>() / cols as f32;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
    let min = vals.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!(
        "{name} [{}x{}] type={} row={row}",
        info.rows(),
        cols,
        info.ty.name()
    );
    let head: Vec<String> = vals.iter().take(show).map(|v| format!("{v:.6}")).collect();
    println!("first {show}: [{}]", head.join(", "));
    println!(
        "mean={mean:.6} std={:.6} min={min:.6} max={max:.6}",
        var.sqrt()
    );
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let model = Model::open_meta(&path)?;
    let hp = &model.hparams;
    let weight_bytes = model.gguf.weight_bytes()?;

    if has(args, "--json") {
        println!(
            "{{\"path\":\"{}\",\"gguf_version\":{},\"arch\":\"{}\",\"name\":\"{}\",\"layers\":{},\"embd\":{},\"ff\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"ctx\":{},\"vocab\":{},\"rope_theta\":{},\"rms_eps\":{},\"tensors\":{},\"weight_bytes\":{},\"bits_per_weight\":{:.2},\"tokenizer\":\"{}\"}}",
            escape(&path),
            model.gguf.version(),
            hp.arch,
            escape(&hp.name),
            hp.n_layer,
            hp.n_embd,
            hp.n_ff,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.n_ctx,
            hp.n_vocab,
            hp.rope_theta,
            hp.rms_eps,
            model.gguf.tensors().len(),
            weight_bytes,
            model.gguf.bits_per_weight(),
            model.tokenizer.kind.as_str()
        );
        return Ok(());
    }

    println!("file:        {path}");
    println!(
        "container:   GGUF v{} ({} tensors, data at byte {})",
        model.gguf.version(),
        model.gguf.tensors().len(),
        model.gguf.data_offset()
    );
    println!("file size:   {:.2} MiB", model.gguf.file_size() as f64 / 1048576.0);
    println!("weights:     {:.2} MiB stored ({:.2} bits/weight)", weight_bytes as f64 / 1048576.0, model.gguf.bits_per_weight());
    println!("architecture: {}", hp.summary());
    println!(
        "tokenizer:   {} ({} tokens, bos={}, eos={})",
        model.tokenizer.kind.as_str(),
        model.tokenizer.vocab_size(),
        hp.bos_id,
        hp.eos_id
    );
    println!("quantization: {}", model.quantization_report());

    let plan = aether_memory::plan(&aether_memory::PlanRequest {
        weight_bytes,
        n_layer: hp.n_layer,
        n_ctx: hp.n_ctx.min(2048),
        kv_width: hp.kv_width(),
        kv_element_bytes: 4,
        n_embd: hp.n_embd,
        n_ff: hp.n_ff,
        n_vocab: hp.n_vocab,
        n_head: hp.n_head,
        head_dim: hp.head_dim,
        budget_bytes: None,
    })?;
    println!("memory plan: {}", plan.summary());
    for note in &plan.notes {
        println!("  note: {note}");
    }

    if has(args, "--tensors") {
        println!("\ntensors:");
        for t in model.gguf.tensors() {
            println!(
                "  {:<40} dims={:<18} {:<6} {:>10} bytes",
                t.name,
                format!("{:?}", t.dims),
                t.ty.name(),
                t.byte_len()?
            );
        }
    }
    Ok(())
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn cmd_run(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let prompt = flag(args, &["-p", "--prompt"]).unwrap_or_else(|| "The capital of France is".to_string());
    let max_new = parse_num(args, &["-n", "--tokens"], 32usize);
    let json = has(args, "--json");
    let quiet = has(args, "--quiet");

    let cfg = engine_config(args)?;
    let mut engine = Engine::load(&path, cfg)?;
    if !quiet && !json {
        println!("model: {}", engine.hparams().summary());
        println!("memory: {}", engine.memory_plan().summary());
        print!("prompt: {prompt}\noutput: ");
        let _ = std::io::stdout().flush();
    }

    let generation = {
        let quiet2 = quiet || json;
        engine.generate_stream(&prompt, max_new, |piece, _id| {
            if !quiet2 {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
            true
        })?
    };

    if json {
        println!("{}", generation.metrics.to_json());
    } else {
        if !quiet {
            println!();
        }
        eprintln!(
            "--- {} tokens in {:.2}s ({:.2} tok/s), TTFT {:.0} ms, prompt {} tokens in {:.2}s, peak RSS {}",
            generation.metrics.tokens,
            generation.metrics.generation_ms / 1000.0,
            generation.metrics.tokens_per_second(),
            generation.metrics.ttft_ms,
            generation.metrics.prompt_tokens,
            generation.metrics.prompt_ms / 1000.0,
            generation
                .metrics
                .peak_rss_bytes
                .map(|b| format!("{:.1} MiB", b as f64 / 1048576.0))
                .unwrap_or_else(|| "n/a".to_string())
        );
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let prompt = flag(args, &["-p", "--prompt"]).unwrap_or_else(|| "The capital of France is".to_string());
    let max_new = parse_num(args, &["-n", "--tokens"], 32usize);
    let json = has(args, "--json");
    let runs = parse_num(args, &["--runs"], 1usize);
    let csv_path = flag(args, &["--csv"]);
    let cfg = engine_config(args)?;
    let mut engine = Engine::load(&path, cfg)?;
    let summary = aether_bench::run_repeated(&mut engine, &prompt, max_new, runs)?;
    if let Some(p) = csv_path {
        std::fs::write(&p, summary.to_csv())?;
        eprintln!("wrote {p} ({} runs)", summary.runs.len());
    }
    if json {
        println!("{}", summary.to_json());
    } else if runs == 1 {
        print!("{}", summary.runs[0].to_text());
    } else {
        print!("{}", summary.to_text());
        print!("{}", summary.runs[summary.runs.len() - 1].to_text());
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let path = model_path(args)?;
    let mut port = parse_num(args, &["--port"], 8088u16);
    let mut host = flag(args, &["--host"]).unwrap_or_else(|| "127.0.0.1".to_string());
    if let Some(cpath) = flag(args, &["--config", "-c"]) {
        let file = aether_config::Config::from_file(&cpath)?;
        let (fhost, fport) = file.server();
        if !has(args, "--host") {
            if let Some(h) = fhost {
                host = h;
            }
        }
        if !has(args, "--port") {
            if let Some(p) = fport {
                port = p;
            }
        }
    }
    let cfg = engine_config(args)?;
    let engine = Engine::load(&path, cfg)?;
    println!("aether serve: {} on http://{host}:{port}", engine.hparams().summary());
    println!("endpoints: POST /v1/chat/completions, POST /v1/completions, GET /v1/models, GET /health");
    aether_api::serve(engine, aether_api::ServerConfig { host, port })
}
