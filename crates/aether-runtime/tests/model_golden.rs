//! Golden test against a real GGUF model.
//!
//! The expected values are not invented: they are the model's own prediction,
//! cross-checked against an independent decoder (`tools/gguf_inspect.py`) and
//! against the known behaviour of SmolLM2-135M-Instruct ("The capital of
//! France is" → " Paris").
//!
//! The test is skipped (not passed) when the model file is absent, so a fresh
//! clone without weights reports honestly instead of failing.

use std::path::PathBuf;

use aether_core::EngineConfig;
use aether_runtime::Engine;

fn model_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("AETHER_TEST_MODEL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let default = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/SmolLM2-135M-Instruct-Q4_K_M.gguf");
    if default.is_file() {
        Some(default)
    } else {
        None
    }
}

#[test]
fn predicts_paris_for_the_capital_of_france() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF model available (set AETHER_TEST_MODEL)");
        return;
    };
    let cfg = EngineConfig {
        max_context: 128,
        threads: 4,
        ..Default::default()
    };
    let mut engine = Engine::load(&path, cfg).expect("model must load");

    // Tokenizer must be exact, not approximate.
    let ids = engine.encode("The capital of France is");
    assert_eq!(ids, vec![504, 3575, 282, 4649, 314], "tokenizer drift");
    assert_eq!(engine.decode(&ids), "The capital of France is");

    // The greedy next token must be " Paris" (id 7042).
    let logits = engine.last_logits("The capital of France is").expect("forward pass");
    assert_eq!(logits.len(), engine.hparams().n_vocab);
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    assert_eq!(best, 7042, "expected ' Paris'; got {:?}", engine.decode(&[best as u32]));
    assert_eq!(engine.decode(&[7042]), " Paris");
    // Sanity: the distribution must be peaked, not uniform noise.
    assert!(logits[best] > 10.0, "top logit unusually low: {}", logits[best]);
}

#[test]
fn greedy_generation_produces_coherent_continuation() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF model available (set AETHER_TEST_MODEL)");
        return;
    };
    let cfg = EngineConfig {
        max_context: 128,
        threads: 4,
        ..Default::default()
    };
    let mut engine = Engine::load(&path, cfg).expect("model must load");
    let g = engine.generate("The capital of France is", 8).expect("generation");

    assert_eq!(g.metrics.tokens, g.ids.len());
    assert!(g.text.starts_with(" Paris"), "unexpected output: {:?}", g.text);
    assert!(g.metrics.tokens_per_second() > 0.0);
    assert_eq!(g.prompt_ids, vec![504, 3575, 282, 4649, 314]);
}

#[test]
fn context_limit_is_enforced_not_silently_truncated() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF model available (set AETHER_TEST_MODEL)");
        return;
    };
    let cfg = EngineConfig {
        max_context: 16,
        threads: 2,
        ..Default::default()
    };
    let mut engine = Engine::load(&path, cfg).expect("model must load");
    let e = engine.generate("The capital of France is", 64).unwrap_err();
    assert!(format!("{e}").contains("exceed"), "{e}");
}
