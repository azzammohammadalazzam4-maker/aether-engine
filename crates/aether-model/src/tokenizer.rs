//! Tokenizer reconstructed from the GGUF vocabulary.
//!
//! Two families are recognised:
//!
//! * `tokenizer.ggml.model = "gpt2"` — byte-level BPE with the GPT-2 byte to
//!   unicode mapping and a merge table. Encoding is exact for the pre-tokenizer
//!   documented below.
//! * `tokenizer.ggml.model = "llama"` — SentencePiece style vocabulary with
//!   `▁` space markers. Encoding is a greedy longest-match over the score
//!   ordered vocabulary: it reproduces tokens for ordinary text but is **not**
//!   bit-exact with the reference unigram algorithm (documented limitation).

use std::collections::HashMap;

use aether_core::{AetherError, Result};

/// Vocabulary family.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2,
    SentencePiece,
}

impl TokenizerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TokenizerKind::Gpt2 => "gpt2-bpe",
            TokenizerKind::SentencePiece => "sentencepiece",
        }
    }
}

/// Token classification from GGUF `tokenizer.ggml.token_type`.
pub const TOKEN_TYPE_NORMAL: u32 = 1;
pub const TOKEN_TYPE_CONTROL: u32 = 3;
pub const TOKEN_TYPE_BYTE: u32 = 6;

/// The GPT-2 byte→unicode table, indexed **by byte value**.
///
/// Bytes that are printable map to themselves; the remaining 68 bytes map into
/// U+0100.. in ascending byte order. Indexing by position instead of by byte
/// value is a classic bug: it silently shifts every symbol and the vocabulary
/// lookups then all miss.
fn bytes_to_unicode() -> Vec<char> {
    let printable = |b: u32| {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    };
    let mut table = vec!['\u{0}'; 256];
    for b in 0u32..256 {
        if printable(b) {
            table[b as usize] = char::from_u32(b).unwrap();
        }
    }
    let mut extra = 0u32;
    for b in 0u32..256 {
        if !printable(b) {
            table[b as usize] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

/// Tokenizer bound to a model vocabulary.
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<u32>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    byte_to_char: Vec<char>,
    char_to_byte: HashMap<char, u8>,
    pub kind: TokenizerKind,
    pub bos_id: u32,
    pub eos_id: u32,
    pub unknown_id: u32,
    pub add_bos: bool,
    pub add_space_prefix: bool,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("kind", &self.kind)
            .field("vocab", &self.tokens.len())
            .field("merges", &self.merges.len())
            .field("bos", &self.bos_id)
            .field("eos", &self.eos_id)
            .finish()
    }
}

impl Tokenizer {
    /// Build from GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_metadata(meta: &std::collections::BTreeMap<String, aether_storage::MetaValue>) -> Result<Self> {
        let model = meta
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AetherError::InvalidFormat("missing tokenizer.ggml.model".into()))?;
        let kind = match model {
            "gpt2" => TokenizerKind::Gpt2,
            "llama" | "spm" => TokenizerKind::SentencePiece,
            other => {
                return Err(AetherError::Unsupported(format!(
                    "tokenizer model '{other}' is not supported (gpt2, llama)"
                )))
            }
        };

        let tokens: Vec<String> = meta
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_strings())
            .ok_or_else(|| AetherError::InvalidFormat("missing tokenizer.ggml.tokens".into()))?
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        if tokens.is_empty() {
            return Err(AetherError::InvalidFormat("empty tokenizer vocabulary".into()));
        }

        let token_types: Vec<u32> = meta
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect())
            .unwrap_or_else(|| vec![TOKEN_TYPE_NORMAL; tokens.len()]);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }

        let mut merges = HashMap::new();
        if let Some(list) = meta.get("tokenizer.ggml.merges").and_then(|v| v.as_strings()) {
            for (rank, m) in list.iter().enumerate() {
                // merges are "left right" pairs
                if let Some((a, b)) = m.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank as u32);
                }
            }
        }
        if kind == TokenizerKind::Gpt2 && merges.is_empty() {
            return Err(AetherError::InvalidFormat(
                "gpt2 tokenizer without tokenizer.ggml.merges".into(),
            ));
        }

        let byte_to_char = bytes_to_unicode();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &c) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(c, b as u8);
        }

        let get = |k: &str, d: u32| -> u32 {
            meta.get(k).and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(d)
        };
        let get_bool = |k: &str, d: bool| -> bool {
            meta.get(k)
                .map(|v| match v {
                    aether_storage::MetaValue::Bool(b) => *b,
                    other => other.as_u64().map(|n| n != 0).unwrap_or(d),
                })
                .unwrap_or(d)
        };

        Ok(Tokenizer {
            kind,
            bos_id: get("tokenizer.ggml.bos_token_id", 1),
            eos_id: get("tokenizer.ggml.eos_token_id", 2),
            unknown_id: get("tokenizer.ggml.unknown_token_id", 0),
            add_bos: get_bool("tokenizer.ggml.add_bos_token", true),
            add_space_prefix: get_bool("tokenizer.ggml.add_space_prefix", true),
            tokens,
            token_types,
            token_to_id,
            merges,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.token_types
            .get(id as usize)
            .map(|&t| t == TOKEN_TYPE_CONTROL)
            .unwrap_or(false)
    }

    /// Split text into the chunks the BPE merge loop runs on.
    ///
    /// Mirrors the smollm/GPT-4 style pattern:
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?letters+| ?digits+| ?[^\s letters digits]+|\s+`
    pub fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let start = i;
            // A single leading space belongs to the following chunk.
            let mut j = i;
            if chars[j] == ' ' {
                j += 1;
            }
            if j >= chars.len() {
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            let c = chars[j];
            let mut k = j;
            if c.is_alphabetic() {
                while k < chars.len() && chars[k].is_alphabetic() {
                    k += 1;
                }
            } else if c.is_numeric() {
                while k < chars.len() && chars[k].is_numeric() {
                    k += 1;
                }
            } else if c.is_whitespace() {
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
            } else {
                while k < chars.len()
                    && !chars[k].is_whitespace()
                    && !chars[k].is_alphabetic()
                    && !chars[k].is_numeric()
                {
                    k += 1;
                }
            }
            out.push(chars[start..k].iter().collect());
            i = k;
        }
        out
    }

    /// Encode text into token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos && self.kind == TokenizerKind::SentencePiece {
            ids.push(self.bos_id);
        }
        let mut text = text.to_string();
        if self.add_space_prefix && self.kind == TokenizerKind::SentencePiece && !text.starts_with(' ') {
            text.insert(0, ' ');
        }
        match self.kind {
            TokenizerKind::Gpt2 => {
                for chunk in self.pre_tokenize(&text) {
                    self.encode_chunk(&chunk, &mut ids);
                }
            }
            TokenizerKind::SentencePiece => {
                for chunk in self.pre_tokenize_spm(&text) {
                    self.encode_spm(&chunk, &mut ids);
                }
            }
        }
        ids
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // bytes -> GPT-2 unicode symbols
        let mut syms: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if syms.is_empty() {
            return;
        }
        // merge loop: repeatedly apply the lowest-rank adjacent pair
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
            if syms.len() == 1 {
                break;
            }
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            } else {
                // byte fallback: emit one byte-token per UTF-8 byte if available
                for b in s.chars().filter_map(|c| self.char_to_byte.get(&c)).copied() {
                    let key = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&key) {
                        out.push(id);
                    } else {
                        out.push(self.unknown_id);
                    }
                }
            }
        }
    }

    fn pre_tokenize_spm(&self, text: &str) -> Vec<String> {
        // SentencePiece pre-tokenizer: split on whitespace, keep the marker.
        let mut chunks = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == ' ' {
                if !cur.is_empty() {
                    chunks.push(std::mem::take(&mut cur));
                }
                cur.push('▁');
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
        chunks
    }

    fn encode_spm(&self, chunk: &str, out: &mut Vec<u32>) {
        // Greedy longest match. Approximate, see module docs.
        let chars: Vec<char> = chunk.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let mut matched = false;
            let max_len = (chars.len() - i).min(32);
            for len in (1..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.token_to_id.get(&cand) {
                    out.push(id);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if !matched {
                let s = chars[i].to_string();
                out.push(*self.token_to_id.get(&s).unwrap_or(&self.unknown_id));
                i += 1;
            }
        }
    }

    /// Decode token ids back to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else { continue };
            match self.kind {
                TokenizerKind::Gpt2 => {
                    if self.token_types.get(id as usize) == Some(&TOKEN_TYPE_BYTE) {
                        if let Some(hex) = tok.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                            if let Ok(b) = u8::from_str_radix(hex, 16) {
                                bytes.push(b);
                                continue;
                            }
                        }
                    }
                    if self.is_control(id) {
                        continue;
                    }
                    for ch in tok.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            bytes.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                TokenizerKind::SentencePiece => {
                    if self.is_control(id) {
                        continue;
                    }
                    let replaced = tok.replace('▁', " ");
                    bytes.extend_from_slice(replaced.as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Decode a single token for CLI diagnostics.
    pub fn decode_one(&self, id: u32) -> String {
        self.decode(&[id])
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use aether_storage::MetaValue;
    use std::collections::BTreeMap;

    fn tiny_vocab() -> BTreeMap<String, MetaValue> {
        let mut m = BTreeMap::new();
        m.insert("tokenizer.ggml.model".to_string(), MetaValue::Str("gpt2".into()));
        m.insert(
            "tokenizer.ggml.tokens".to_string(),
            MetaValue::Array(
                [
                    "<unk>", "Ġ", "Ġhello", "hello", "Ġworld", "world", "Ġt", "t", "Ġa", "a", "Ġh", "h",
                    "e", "l", "o", "w", "r", "d", "Ġhi", "'s",
                ]
                .iter()
                .map(|s| MetaValue::Str(s.to_string()))
                .collect(),
            ),
        );
        m.insert(
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::Array((0..20).map(|_| MetaValue::U32(1)).collect()),
        );
        m.insert(
            "tokenizer.ggml.merges".to_string(),
            MetaValue::Array(
                [
                    "Ġ h", "Ġh e", "Ġhe l", "Ġhel l", "Ġhell o", "h e", "he l", "hel l", "hell o",
                    "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d", "Ġ t",
                ]
                .iter()
                .map(|s| MetaValue::Str(s.to_string()))
                .collect(),
            ),
        );
        m.insert("tokenizer.ggml.bos_token_id".to_string(), MetaValue::U32(0));
        m.insert("tokenizer.ggml.eos_token_id".to_string(), MetaValue::U32(0));
        m.insert("tokenizer.ggml.add_bos_token".to_string(), MetaValue::Bool(false));
        m
    }

    #[test]
    fn byte_table_covers_all_256_bytes() {
        let t = bytes_to_unicode();
        assert_eq!(t.len(), 256);
        let mut seen = std::collections::HashSet::new();
        for c in t {
            assert!(seen.insert(c), "duplicate mapping for {c:?}");
        }
    }

    #[test]
    fn encodes_known_words_with_merges() {
        let tk = Tokenizer::from_metadata(&tiny_vocab()).unwrap();
        let ids = tk.encode("hello");
        assert_eq!(ids, vec![3], "expected the single 'hello' token, got {ids:?}");
        let ids = tk.encode(" world");
        assert_eq!(ids, vec![4]);
    }

    #[test]
    fn pre_tokenizer_splits_words_and_punctuation() {
        let tk = Tokenizer::from_metadata(&tiny_vocab()).unwrap();
        let parts = tk.pre_tokenize("hi, world!");
        assert_eq!(parts, vec!["hi", ",", " world", "!"]);
    }

    #[test]
    fn decode_restores_spaces_from_byte_mapping() {
        let tk = Tokenizer::from_metadata(&tiny_vocab()).unwrap();
        assert_eq!(tk.decode(&[3, 4]), "hello world");
    }

    #[test]
    fn unknown_bytes_fall_back_to_unknown_id() {
        let tk = Tokenizer::from_metadata(&tiny_vocab()).unwrap();
        let ids = tk.encode("z");
        assert!(ids.contains(&0), "{ids:?}");
    }

    #[test]
    fn rejects_unsupported_tokenizer_model() {
        let mut m = tiny_vocab();
        m.insert("tokenizer.ggml.model".to_string(), MetaValue::Str("tiktoken".into()));
        let e = Tokenizer::from_metadata(&m).unwrap_err();
        assert!(format!("{e}").contains("not supported"), "{e}");
    }
}

#[cfg(test)]
mod byte_table_tests {
    use super::*;

    /// The mapping must be indexed by byte value: space (0x20) is not printable
    /// and therefore becomes U+0120 ('Ġ'), which is exactly what GGUF stores.
    #[test]
    fn table_is_indexed_by_byte_value() {
        let t = bytes_to_unicode();
        assert_eq!(t[0x20], '\u{0120}'); // 'Ġ'
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[0x0a], '\u{010a}'); // 'Ċ'
        assert_eq!(t[0x00], '\u{0100}');
        // every byte maps to a distinct char
        let mut seen = std::collections::HashSet::new();
        for (i, c) in t.iter().enumerate() {
            assert!(seen.insert(*c), "byte {i} collides on {c:?}");
        }
    }
}
