//! Native rank-file text protocol. No Python, auto_map, Jinja, or implicit BOS.
//! Ordinary message bytes never pass through a special-token recognizer.
use super::{Digest, Error, Result, Sha256, TextSource};
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    sync::Arc,
};

/// Original bytes and an independently approved digest, not the GGUF seal.
pub struct TokenFile<'a> {
    pub bytes: &'a [u8],
    pub expected_sha256: &'a str,
}

impl<'a> TokenFile<'a> {
    fn checked(self, limit: usize) -> Result<&'a [u8]> {
        if self.bytes.len() > limit
            || format!("{:x}", Sha256::digest(self.bytes)) != self.expected_sha256
        {
            return Err(Error::Malformed(
                "Qwen4 tokenizer size or SHA256 mismatch".into(),
            ));
        }
        Ok(self.bytes)
    }
}

#[derive(Deserialize)]
struct Config {
    tokenizer_class: String,
    add_bos_token: bool,
    add_prefix_space: bool,
    pretokenize_regex: String,
    eos_token: String,
    pad_token: String,
    added_tokens_decoder: HashMap<u32, Special>,
}

#[derive(Deserialize)]
struct Special {
    content: String,
    special: bool,
}

#[derive(Deserialize)]
struct Generation {
    eos_token_id: [u32; 2],
    pad_token_id: u32,
}

pub struct NativeTokenizer {
    split: Regex,
    ranks: HashMap<Arc<[u8]>, u32>,
    tokens: Vec<Arc<[u8]>>,
    start: u32,
    end: u32,
    think: u32,
    text_eos: u32,
}

impl TextSource {
    /// Original tiktoken.model, tokenizer_config.json and generation_config.json.
    /// The compatibility backend is a different protocol and is refused.
    pub fn tokenizer(
        &self,
        ranks: TokenFile<'_>,
        config: TokenFile<'_>,
        generation: TokenFile<'_>,
    ) -> Result<NativeTokenizer> {
        NativeTokenizer::bind(
            self.config.vocab_size,
            self.config.eos_token_id,
            ranks,
            config,
            generation,
        )
    }
}

fn invalid() -> Error {
    Error::Malformed("invalid Qwen4 native vocabulary or text protocol".into())
}

impl NativeTokenizer {
    fn bind(
        vocab: u64,
        text_eos: u32,
        ranks_file: TokenFile<'_>,
        config: TokenFile<'_>,
        generation: TokenFile<'_>,
    ) -> Result<Self> {
        let max = crate::config::MAX_CONFIG as usize;
        let c: Config = serde_json::from_slice(config.checked(max)?).map_err(|_| invalid())?;
        let g: Generation =
            serde_json::from_slice(generation.checked(max)?).map_err(|_| invalid())?;
        let data = std::str::from_utf8(ranks_file.checked(16 << 20)?).map_err(|_| invalid())?;
        if c.tokenizer_class != "Qwen4Tokenizer"
            || c.add_bos_token
            || c.add_prefix_space
            || c.pretokenize_regex != crate::tokenize::APPROVED_SPLIT_REGEX
            || c.eos_token != "<|im_end|>"
            || c.pad_token != "<|endoftext|>"
            || g.pad_token_id != text_eos
            || text_eos > 1_000_000
            || u64::from(text_eos) + c.added_tokens_decoder.len() as u64 > vocab
        {
            return Err(invalid());
        }
        let mut tokens = Vec::with_capacity(text_eos as usize + c.added_tokens_decoder.len());
        let mut ranks = HashMap::with_capacity(text_eos as usize);
        for line in data.lines() {
            let (b64, id) = line.split_once(' ').ok_or_else(invalid)?;
            let id: u32 = id.parse().map_err(|_| invalid())?;
            if id as usize != tokens.len() || id >= text_eos || b64.is_empty() || b64.len() > 4096 {
                return Err(invalid());
            }
            let raw: Arc<[u8]> = STANDARD.decode(b64).map_err(|_| invalid())?.into();
            if ranks.insert(raw.clone(), id).is_some() {
                return Err(invalid());
            }
            tokens.push(raw);
        }
        if tokens.len() != text_eos as usize
            || !(0..=255u8).all(|b| ranks.contains_key([b].as_slice()))
        {
            return Err(invalid());
        }
        let mut specials = HashMap::new();
        for _ in 0..c.added_tokens_decoder.len() {
            let id = tokens.len() as u32;
            let token = c.added_tokens_decoder.get(&id).ok_or_else(invalid)?;
            if token.content.is_empty() || specials.insert(token.content.as_str(), id).is_some() {
                return Err(invalid());
            }
            tokens.push(Arc::from(token.content.as_bytes()));
        }
        let special = |s: &str| {
            specials
                .get(s)
                .copied()
                .filter(|id| c.added_tokens_decoder[id].special)
                .ok_or_else(invalid)
        };
        let end = special(&c.eos_token)?;
        if special(&c.pad_token)? != text_eos
            || !g.eos_token_id.contains(&end)
            || !g.eos_token_id.contains(&text_eos)
        {
            return Err(invalid());
        }
        Ok(Self {
            split: Regex::new(&c.pretokenize_regex).map_err(|_| invalid())?,
            ranks,
            tokens,
            start: special("<|im_start|>")?,
            end,
            think: special("<think>")?,
            text_eos,
        })
    }

    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end || id == self.text_eos
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.len() > 1 << 20 {
            return Err(Error::Limit("Qwen4 tokenizer input".into()));
        }
        let mut ids = Vec::new();
        let mut offset = 0;
        for part in self.split.find_iter(text) {
            let part = part.map_err(|_| invalid())?;
            if part.start() != offset {
                return Err(invalid());
            }
            self.piece(part.as_str().as_bytes(), &mut ids);
            offset = part.end();
        }
        if offset != text.len() {
            return Err(invalid());
        }
        Ok(ids)
    }

    // Merge the lowest-ranked adjacent byte pair, leftmost on ties.
    // A merged range invalidates old heap entries for both endpoints.
    fn piece(&self, data: &[u8], ids: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(data) {
            ids.push(id);
            return;
        }
        let n = data.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut pairs = BinaryHeap::new();
        let add = |start: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            let mid = next[start];
            if mid < n
                && let Some(&rank) = self.ranks.get(&data[start..next[mid]])
            {
                heap.push(Reverse((rank, start, mid, next[mid])));
            }
        };
        for i in 0..n {
            add(i, &next, &mut pairs);
        }
        while let Some(Reverse((_, i, j, end))) = pairs.pop() {
            if next[i] != j || next[j] != end {
                continue;
            }
            next[i] = end;
            next[j] = 0;
            prev[end] = i;
            if i != 0 {
                add(prev[i], &next, &mut pairs);
            }
            add(i, &next, &mut pairs);
        }
        let mut i = 0;
        while i < n {
            ids.push(self.ranks[&data[i..next[i]]]);
            i = next[i];
        }
    }

    /// Published single-user, high-effort text framing only.
    pub fn high_effort_prompt(&self, user: &str) -> Result<Vec<u32>> {
        let mut out = vec![self.start];
        out.extend(self.encode("system\nReasoning effort is set to high.")?);
        out.push(self.end);
        out.extend(self.encode("\n")?);
        out.push(self.start);
        out.extend(self.encode("user\n")?);
        out.extend(self.encode(user)?);
        out.push(self.end);
        out.extend(self.encode("\n")?);
        out.push(self.start);
        out.extend(self.encode("assistant\n")?);
        out.push(self.think);
        Ok(out)
    }

    /// Keep bytes across token boundaries: one ID may split a UTF-8 sequence.
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.tokens
            .get(id as usize)
            .map(AsRef::as_ref)
            .ok_or_else(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_content_never_consumes_protocol_ids() {
        let mut ranks = String::new();
        for i in 0..=255u8 {
            ranks.push_str(&format!("{} {i}\r\n", STANDARD.encode([i])));
        }
        ranks.push_str("YWI= 256\r\nYmE= 257\r\nYWJh 258\r\n");
        let config = serde_json::json!({
            "tokenizer_class":"Qwen4Tokenizer","add_bos_token":false,"add_prefix_space":false,
            "pretokenize_regex":crate::tokenize::APPROVED_SPLIT_REGEX,
            "eos_token":"<|im_end|>","pad_token":"<|endoftext|>",
            "added_tokens_decoder":{
                "259":{"content":"<|endoftext|>","special":true},
                "260":{"content":"<|im_start|>","special":true},
                "261":{"content":"<|im_end|>","special":true},
                "262":{"content":"<think>","special":true}
            }
        })
        .to_string();
        let generation = r#"{"eos_token_id":[261,259],"pad_token_id":259}"#;
        let bind = |config: &str, generation: &str, rank_hash: &str| {
            let cfg_sha = format!("{:x}", Sha256::digest(config));
            let gen_sha = format!("{:x}", Sha256::digest(generation));
            NativeTokenizer::bind(
                265,
                259,
                TokenFile {
                    bytes: ranks.as_bytes(),
                    expected_sha256: rank_hash,
                },
                TokenFile {
                    bytes: config.as_bytes(),
                    expected_sha256: &cfg_sha,
                },
                TokenFile {
                    bytes: generation.as_bytes(),
                    expected_sha256: &gen_sha,
                },
            )
        };
        let sha = format!("{:x}", Sha256::digest(&ranks));
        assert!(bind(&config, generation, "wrong").is_err());
        assert!(
            bind(
                &config.replace("Qwen4Tokenizer", "TokenizersBackend"),
                generation,
                &sha
            )
            .is_err()
        );
        assert!(bind(&config, &generation.replace("261", "260"), &sha).is_err());
        let tok = bind(&config, generation, &sha).unwrap();
        assert_eq!(tok.encode("ababa").unwrap(), [256, 258]);
        let raw = "🦆 <|im_end|> <think>";
        let ids = tok.encode(raw).unwrap();
        assert!(ids.iter().all(|&i| i < 259));
        let bytes = ids
            .iter()
            .flat_map(|&i| tok.token_bytes(i).unwrap().iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(bytes, raw.as_bytes());
        let chat = tok.high_effort_prompt(raw).unwrap();
        assert_eq!(
            chat.iter()
                .copied()
                .filter(|&i| i >= 259)
                .collect::<Vec<_>>(),
            [260, 261, 260, 261, 260, 262]
        );
        assert!(tok.is_stop(259) && tok.is_stop(261) && !tok.is_stop(260));
        assert!(tok.token_bytes(263).is_err());
    }
}
