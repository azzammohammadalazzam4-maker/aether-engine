//! OpenAI-compatible HTTP server (std only, HTTP/1.1).
//!
//! Endpoints:
//! * `GET  /health`
//! * `GET  /v1/models`
//! * `POST /v1/completions`
//! * `POST /v1/chat/completions` (supports `"stream": true` with SSE)
//!
//! The server is single-model and holds one engine behind a mutex: requests are
//! serialised, which is correct if not yet fast. Concurrency arrives with
//! continuous batching (Milestone 3).

pub mod json;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use aether_core::{AetherError, Result};
use aether_runtime::Engine;
use json::Json;

/// Server bind configuration.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig { host: "127.0.0.1".into(), port: 8088 }
    }
}

/// Serve until the process is killed.
pub fn serve(engine: Engine, cfg: ServerConfig) -> Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let engine = Arc::new(Mutex::new(engine));
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let engine = Arc::clone(&engine);
                std::thread::spawn(move || {
                    if let Err(e) = handle(stream, engine) {
                        eprintln!("aether-api: connection error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("aether-api: accept error: {e}"),
        }
    }
    Ok(())
}

fn handle(stream: TcpStream, engine: Arc<Mutex<Engine>>) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = v.trim().parse::<usize>().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).to_string();

    let route = path.split('?').next().unwrap_or("/").to_string();
    match (method.as_str(), route.as_str()) {
        ("GET", "/health") => respond_json(&stream, 200, &health()),
        ("GET", "/v1/models") => respond_json(&stream, 200, &models()),
        ("POST", "/v1/completions") => completions(&stream, &engine, &body),
        ("POST", "/v1/chat/completions") => chat_completions(&stream, &engine, &body),
        ("OPTIONS", _) => respond_json(&stream, 204, ""),
        _ => respond_json(
            &stream,
            404,
            &format!("{{\"error\":{{\"message\":\"no route for {method} {route}\"}}}}"),
        ),
    }
}

fn health() -> String {
    format!(
        "{{\"status\":\"ok\",\"engine\":\"aether\",\"version\":\"{}\"}}",
        aether_core::VERSION
    )
}

fn models() -> String {
    format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":\"aether\",\"object\":\"model\",\"owned_by\":\"aether-engine\",\"created\":0}}]}}"
    )
}

fn request_sample(body: &str) -> Result<(String, usize, f32, f32, f32, bool)> {
    let j = json::parse(body)?;
    let prompt = j.str_or("prompt", "");
    let max_tokens = j.num_or("max_tokens", 64.0).max(1.0) as usize;
    let temperature = j.num_or("temperature", 0.0) as f32;
    let top_p = j.num_or("top_p", 1.0) as f32;
    let top_k = j.num_or("top_k", 0.0) as usize;
    let stream = j.bool_or("stream", false);
    Ok((prompt, max_tokens, temperature, top_p, top_k as f32, stream))
}

/// Build a prompt from OpenAI chat messages, using the model's ChatML template
/// when the GGUF declares one (the only template family recognised here).
fn chat_prompt(engine: &Engine, body: &str) -> Result<(String, usize, f32, f32, f32, bool)> {
    let j = json::parse(body)?;
    let max_tokens = j.num_or("max_tokens", 64.0).max(1.0) as usize;
    let temperature = j.num_or("temperature", 0.0) as f32;
    let top_p = j.num_or("top_p", 1.0) as f32;
    let top_k = j.num_or("top_k", 0.0) as f32;
    let stream = j.bool_or("stream", false);

    let mut messages: Vec<(String, String)> = Vec::new();
    if let Some(arr) = j.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            messages.push((m.str_or("role", "user"), m.str_or("content", "")));
        }
    }
    if messages.is_empty() {
        let prompt = j.str_or("prompt", "");
        if prompt.is_empty() {
            return Err(AetherError::InvalidFormat("no messages provided".into()));
        }
        return Ok((prompt, max_tokens, temperature, top_p, top_k, stream));
    }

    let template = engine
        .model
        .gguf
        .meta_str("tokenizer.chat_template")
        .unwrap_or("");
    let chatml = template.contains("<|im_start|>");
    let mut prompt = String::new();
    for (role, content) in &messages {
        if chatml {
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
        } else {
            prompt.push_str(&format!("{role}: {content}\n"));
        }
    }
    if chatml {
        prompt.push_str("<|im_start|>assistant\n");
    } else {
        prompt.push_str("assistant:");
    }
    Ok((prompt, max_tokens, temperature, top_p, top_k, stream))
}

fn completions(stream: &TcpStream, engine: &Arc<Mutex<Engine>>, body: &str) -> Result<()> {
    let (prompt, max_tokens, temperature, top_p, top_k, want_stream) = request_sample(body)?;
    run(stream, engine, prompt, max_tokens, temperature, top_p, top_k, want_stream, false)
}

fn chat_completions(stream: &TcpStream, engine: &Arc<Mutex<Engine>>, body: &str) -> Result<()> {
    let (prompt, max_tokens, temperature, top_p, top_k, want_stream) = {
        let guard = engine.lock().map_err(|_| AetherError::Numeric("engine lock poisoned".into()))?;
        chat_prompt(&guard, body)?
    };
    run(stream, engine, prompt, max_tokens, temperature, top_p, top_k, want_stream, true)
}

#[allow(clippy::too_many_arguments)]
fn run(
    stream: &TcpStream,
    engine: &Arc<Mutex<Engine>>,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: f32,
    want_stream: bool,
    chat: bool,
) -> Result<()> {
    let mut guard = engine
        .lock()
        .map_err(|_| AetherError::Numeric("engine lock poisoned".into()))?;
    guard.config_mut().sampling.temperature = temperature;
    guard.config_mut().sampling.top_p = top_p;
    guard.config_mut().sampling.top_k = top_k as usize;

    if want_stream {
        let mut out = stream.try_clone()?;
        write!(
            out,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n"
        )?;
        let mut wrote = 0usize;
        let mut err: Option<AetherError> = None;
        let res = guard.generate_stream(&prompt, max_tokens, |piece, _id| {
            let payload = if chat {
                format!(
                    "{{\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}",
                    escape(piece)
                )
            } else {
                format!(
                    "{{\"object\":\"text_completion\",\"choices\":[{{\"index\":0,\"text\":\"{}\"}}]}}",
                    escape(piece)
                )
            };
            let ok = writeln!(out, "data: {payload}\n")
                .and_then(|_| out.flush())
                .is_ok();
            wrote += 1;
            ok
        });
        if let Err(e) = res {
            err = Some(e);
        }
        let _ = writeln!(out, "data: [DONE]\n");
        let _ = out.flush();
        if let Some(e) = err {
            return Err(e);
        }
        if wrote == 0 {
            return Err(AetherError::Numeric("generation produced no tokens".into()));
        }
        return Ok(());
    }

    let generation = guard.generate(&prompt, max_tokens)?;
    let payload = if chat {
        format!(
            "{{\"object\":\"chat.completion\",\"model\":\"aether\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            escape(&generation.text),
            generation.metrics.prompt_tokens,
            generation.metrics.tokens,
            generation.metrics.prompt_tokens + generation.metrics.tokens
        )
    } else {
        format!(
            "{{\"object\":\"text_completion\",\"model\":\"aether\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            escape(&generation.text),
            generation.metrics.prompt_tokens,
            generation.metrics.tokens,
            generation.metrics.prompt_tokens + generation.metrics.tokens
        )
    };
    respond_json(stream, 200, &payload)
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

fn respond_json(mut stream: &TcpStream, status: u16, body: &str) -> Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        404 => "Not Found",
        _ => "OK",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// Build a small JSON object from key/value pairs (test helper + reuse).
pub fn json_object(pairs: &[(&str, &str)]) -> String {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), Json::Str(v.to_string()));
    }
    Json::Obj(m).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_json_is_parseable() {
        let j = json::parse(&health()).unwrap();
        assert_eq!(j.str_or("status", ""), "ok");
    }

    #[test]
    fn models_list_has_one_entry() {
        let j = json::parse(&models()).unwrap();
        assert_eq!(j.get("data").unwrap().as_arr().unwrap().len(), 1);
    }

    #[test]
    fn sample_request_defaults_are_sane() {
        let (p, n, t, top_p, _k, stream) = request_sample("{\"prompt\":\"hi\"}").unwrap();
        assert_eq!(p, "hi");
        assert_eq!(n, 64);
        assert_eq!(t, 0.0);
        assert_eq!(top_p, 1.0);
        assert!(!stream);
    }

    #[test]
    fn escaping_produces_valid_json_strings() {
        let mut m = BTreeMap::new();
        m.insert("x".to_string(), Json::Str("a\"b\nc".into()));
        let doc = Json::Obj(m).to_string();
        assert!(json::parse(&doc).is_ok(), "{doc}");
    }

    #[test]
    fn json_object_helper_roundtrips() {
        let s = json_object(&[("a", "1")]);
        assert_eq!(json::parse(&s).unwrap().str_or("a", ""), "1");
    }
}
