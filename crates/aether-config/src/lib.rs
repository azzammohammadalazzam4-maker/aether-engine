//! Configuration files.
//!
//! A deliberately small TOML subset — sections, `key = value`, integers,
//! floats, strings and booleans, `#` comments — is enough for engine settings
//! and keeps the dependency list empty. Anything the parser does not understand
//! is an error with a line number, never silently ignored.
//!
//! ```toml
//! [engine]
//! threads = 5
//! max_context = 4096
//! prefill_chunk = 64
//!
//! [sampling]
//! temperature = 0.7
//! top_p = 0.9
//! top_k = 40
//!
//! [server]
//! host = "127.0.0.1"
//! port = 8088
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use aether_core::{AetherError, EngineConfig, Result, SamplingConfig};

/// One configuration value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

impl Value {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Float(v) if v.fract() == 0.0 => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }
}

/// Parsed configuration file: `section -> key -> value`.
#[derive(Clone, Debug, Default)]
pub struct Config {
    sections: BTreeMap<String, BTreeMap<String, Value>>,
}

impl Config {
    /// Parse configuration text.
    pub fn parse(text: &str) -> Result<Self> {
        let mut sections: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
        let mut current = "default".to_string();
        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = strip_comment(raw).trim().to_string();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') {
                if !line.ends_with(']') {
                    return Err(bad(line_no, "unterminated section header"));
                }
                let name = line[1..line.len() - 1].trim();
                if name.is_empty() {
                    return Err(bad(line_no, "empty section name"));
                }
                current = name.to_string();
                sections.entry(current.clone()).or_default();
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(bad(line_no, "expected `key = value`"));
            };
            let key = key.trim();
            if key.is_empty() {
                return Err(bad(line_no, "empty key"));
            }
            let parsed = parse_value(value.trim(), line_no)?;
            sections
                .entry(current.clone())
                .or_default()
                .insert(key.to_string(), parsed);
        }
        Ok(Config { sections })
    }

    /// Read a file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Config::parse(&text)
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&Value> {
        self.sections.get(section).and_then(|s| s.get(key))
    }

    pub fn sections(&self) -> impl Iterator<Item = (&String, &BTreeMap<String, Value>)> {
        self.sections.iter()
    }

    /// Apply this configuration on top of an engine configuration.
    ///
    /// Unknown sections and keys are ignored *only* here, because a config file
    /// may also carry server settings; every known key is type-checked.
    pub fn apply_to_engine(&self, cfg: &mut EngineConfig) -> Result<()> {
        if let Some(v) = self.get("engine", "threads").and_then(|v| v.as_i64()) {
            cfg.threads = v.max(0) as usize;
        }
        if let Some(v) = self.get("engine", "max_context").and_then(|v| v.as_i64()) {
            if v < 16 {
                return Err(AetherError::InvalidFormat(
                    "engine.max_context must be at least 16".into(),
                ));
            }
            cfg.max_context = v as usize;
        }
        if let Some(v) = self.get("engine", "prefill_chunk").and_then(|v| v.as_i64()) {
            if v < 1 {
                return Err(AetherError::InvalidFormat(
                    "engine.prefill_chunk must be at least 1".into(),
                ));
            }
            cfg.prefill_chunk = v as usize;
        }
        if let Some(v) = self.get("engine", "memory_budget_mib").and_then(|v| v.as_i64()) {
            cfg.memory_budget_bytes = Some(v.max(1) as u64 * 1024 * 1024);
        }
        if let Some(v) = self.get("engine", "verbose").and_then(|v| v.as_bool()) {
            cfg.verbose = v;
        }
        let s = &mut cfg.sampling;
        apply_sampling(s, self).map_err(|e| e)?;
        Ok(())
    }

    /// Server settings, if present.
    pub fn server(&self) -> (Option<String>, Option<u16>) {
        let host = self.get("server", "host").and_then(|v| v.as_str()).map(|s| s.to_string());
        let port = self
            .get("server", "port")
            .and_then(|v| v.as_i64())
            .map(|p| p.clamp(1, 65535) as u16);
        (host, port)
    }
}

fn apply_sampling(s: &mut SamplingConfig, cfg: &Config) -> Result<()> {
    if let Some(v) = cfg.get("sampling", "temperature").and_then(|v| v.as_f64()) {
        if v < 0.0 {
            return Err(AetherError::InvalidFormat(
                "sampling.temperature must be >= 0".into(),
            ));
        }
        s.temperature = v as f32;
    }
    if let Some(v) = cfg.get("sampling", "top_p").and_then(|v| v.as_f64()) {
        if !(0.0..=1.0).contains(&v) {
            return Err(AetherError::InvalidFormat(
                "sampling.top_p must be within 0..=1".into(),
            ));
        }
        s.top_p = v as f32;
    }
    if let Some(v) = cfg.get("sampling", "top_k").and_then(|v| v.as_i64()) {
        s.top_k = v.max(0) as usize;
    }
    if let Some(v) = cfg.get("sampling", "repetition_penalty").and_then(|v| v.as_f64()) {
        if v <= 0.0 {
            return Err(AetherError::InvalidFormat(
                "sampling.repetition_penalty must be > 0".into(),
            ));
        }
        s.repetition_penalty = v as f32;
    }
    if let Some(v) = cfg.get("sampling", "seed").and_then(|v| v.as_i64()) {
        s.seed = v.max(0) as u64;
    }
    Ok(())
}

fn bad(line: usize, msg: &str) -> AetherError {
    AetherError::InvalidFormat(format!("config line {line}: {msg}"))
}

fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => in_string = !in_string,
            '#' if !in_string => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_value(raw: &str, line: usize) -> Result<Value> {
    if raw.is_empty() {
        return Err(bad(line, "missing value"));
    }
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    other => {
                        return Err(bad(
                            line,
                            &format!("unsupported escape \\{}", other.unwrap_or(' ')),
                        ))
                    }
                }
            } else {
                out.push(c);
            }
        }
        return Ok(Value::Str(out));
    }
    match raw {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        _ => {}
    }
    if let Ok(v) = raw.parse::<i64>() {
        return Ok(Value::Int(v));
    }
    if let Ok(v) = raw.parse::<f64>() {
        if v.is_finite() {
            return Ok(Value::Float(v));
        }
        return Err(bad(line, "non-finite float"));
    }
    Err(bad(line, &format!("cannot parse value `{raw}`")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
# engine settings
[engine]
threads = 4
max_context = 4096   # tokens
prefill_chunk = 32
verbose = true

[sampling]
temperature = 0.7
top_p = 0.9
top_k = 40
seed = 12345

[server]
host = "127.0.0.1"
port = 9090
"#;

    #[test]
    fn parses_all_value_kinds() {
        let c = Config::parse(SAMPLE).unwrap();
        assert_eq!(c.get("engine", "threads").unwrap().as_i64(), Some(4));
        assert_eq!(c.get("engine", "verbose").unwrap().as_bool(), Some(true));
        assert_eq!(c.get("sampling", "temperature").unwrap().as_f64(), Some(0.7));
        assert_eq!(c.get("server", "host").unwrap().as_str(), Some("127.0.0.1"));
        assert_eq!(c.get("server", "port").unwrap().as_i64(), Some(9090));
    }

    #[test]
    fn applies_engine_and_sampling_overrides() {
        let c = Config::parse(SAMPLE).unwrap();
        let mut cfg = EngineConfig::default();
        c.apply_to_engine(&mut cfg).unwrap();
        assert_eq!(cfg.threads, 4);
        assert_eq!(cfg.max_context, 4096);
        assert_eq!(cfg.prefill_chunk, 32);
        assert!(cfg.verbose);
        assert_eq!(cfg.sampling.temperature, 0.7f32);
        assert_eq!(cfg.sampling.top_p, 0.9f32);
        assert_eq!(cfg.sampling.top_k, 40);
        assert_eq!(cfg.sampling.seed, 12345);
    }

    #[test]
    fn comments_inside_strings_are_preserved() {
        let c = Config::parse("[server]\nhost = \"a#b\" # trailing\n").unwrap();
        assert_eq!(c.get("server", "host").unwrap().as_str(), Some("a#b"));
    }

    #[test]
    fn rejects_malformed_lines_with_line_numbers() {
        let e = Config::parse("[engine]\nthreads 4\n").unwrap_err();
        assert!(format!("{e}").contains("line 2"), "{e}");
        let e = Config::parse("[engine\n").unwrap_err();
        assert!(format!("{e}").contains("unterminated"), "{e}");
        let e = Config::parse("[engine]\nthreads = \n").unwrap_err();
        assert!(format!("{e}").contains("missing value"), "{e}");
    }

    #[test]
    fn rejects_out_of_range_values() {
        let c = Config::parse("[sampling]\ntop_p = 1.5\n").unwrap();
        let mut cfg = EngineConfig::default();
        assert!(c.apply_to_engine(&mut cfg).is_err());

        let c = Config::parse("[engine]\nmax_context = 4\n").unwrap();
        assert!(c.apply_to_engine(&mut cfg).is_err());
    }

    #[test]
    fn server_accessor_reports_both_fields() {
        let c = Config::parse(SAMPLE).unwrap();
        let (host, port) = c.server();
        assert_eq!(host.as_deref(), Some("127.0.0.1"));
        assert_eq!(port, Some(9090));
    }
}
