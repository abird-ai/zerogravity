//! Native rank-file text protocol. No Python, auto_map, Jinja, or implicit BOS.
//! Ordinary message bytes never pass through a special-token recognizer.
mod snapshots;
use super::{Binding, Digest, Error, Result, Sha256, TextSource, check_cancelled};
use crate::config::MAX_CONFIG;
use crate::tokenize::bounds::{checked_table, split_compiler_scratch};
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
pub use snapshots::TextSnapshotIds;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    sync::{Arc, Mutex, atomic::AtomicBool},
};
use zerogravity_artifacts::source_weights::WindowWorkspace;

const MAX_RANK_BYTES: usize = 16 << 20;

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

/// The verified vocabulary and its admitted model cannot be paired again
/// with a different source, even if that model has the same geometry.
pub struct NativeTokenizer<'m> {
    pub(super) binding: Binding<'m>,
    // One user of the shared Split cache growth and VM allowance at a time.
    split: Mutex<Regex>,
    ranks: HashMap<Arc<[u8]>, u32>,
    tokens: Vec<Arc<[u8]>>,
    max_token_bytes: usize,
    start: u32,
    end: u32,
    think: u32,
    text_eos: u32,
    _workspace: WindowWorkspace,
}

/// Prompt IDs and their host reservation travel together.
pub struct EncodedPrompt {
    ids: Vec<u32>,
    _workspace: WindowWorkspace,
}

impl EncodedPrompt {
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

fn invalid() -> Error {
    Error::Malformed("invalid Qwen4 native vocabulary or text protocol".into())
}

impl TextSource {
    /// Original tiktoken.model, tokenizer_config.json and generation_config.json.
    /// The compatibility backend is a different protocol and is refused.
    pub fn tokenizer(
        &self,
        ranks_file: TokenFile<'_>,
        config: TokenFile<'_>,
        generation: TokenFile<'_>,
    ) -> Result<NativeTokenizer<'_>> {
        NativeTokenizer::build(
            Binding::Borrowed(self),
            ranks_file.checked(MAX_RANK_BYTES)?,
            config.checked(MAX_CONFIG as usize)?,
            generation.checked(MAX_CONFIG as usize)?,
            &AtomicBool::new(false),
        )
    }
}

impl<'m> NativeTokenizer<'m> {
    pub fn model(&self) -> &TextSource {
        self.binding.model()
    }

    // Both callers authenticate and bound the original bytes before parsing.
    fn build(
        binding: Binding<'m>,
        ranks_file: &[u8],
        config: &[u8],
        generation: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        check_cancelled(cancelled)?;
        let model = binding.model();
        let vocab = model.config.vocab_size;
        let text_eos = model.config.eos_token_id;
        let data = std::str::from_utf8(ranks_file).map_err(|_| invalid())?;

        // Each decoded special needs at least its two JSON fields. Allow
        // both maps and growth, string copies, JSON scratch and one base64
        // line, separately from the retained vocabulary and Split pools.
        let build =
            split_compiler_scratch()? + 16 * (config.len() + generation.len()) as u64 + 4096;
        let reserve = |bytes| {
            model.source.reserve_backend_workspace(
                usize::try_from(bytes)
                    .map_err(|_| Error::Limit("Qwen4 tokenizer workspace".into()))?,
            )
        };
        let _build = reserve(build)?;
        let c: Config = serde_json::from_slice(config).map_err(|_| invalid())?;
        let g: Generation = serde_json::from_slice(generation).map_err(|_| invalid())?;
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
        let count = text_eos as usize + c.added_tokens_decoder.len();
        let split = crate::tokenize::approved_plan()?;
        // Same approved regex, not the HF BPE/ByteLevel inventory. One Arc
        // allocation per ID: two counts, alignment, payload and Vec slot.
        let entry = size_of::<Arc<[u8]>>() + 2 * size_of::<usize>() + align_of::<usize>() - 1;
        let retained = split.split_retained_bytes
            + split.request_cache_growth_bytes
            + split.serialized_vm_bytes
            + checked_table(size_of::<(Arc<[u8]>, u32)>() as u64, u64::from(text_eos))?
            + (count * entry + data.len() + config.len()) as u64;
        let workspace = reserve(retained)?;
        let mut tokens = Vec::with_capacity(count);
        let mut ranks = HashMap::with_capacity(text_eos as usize);
        for (index, line) in data.lines().enumerate() {
            if index.is_multiple_of(4096) {
                check_cancelled(cancelled)?;
            }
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
        let mut specials = HashMap::with_capacity(c.added_tokens_decoder.len());
        for index in 0..c.added_tokens_decoder.len() {
            if index.is_multiple_of(4096) {
                check_cancelled(cancelled)?;
            }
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
        let split = Mutex::new(Regex::new(&c.pretokenize_regex).map_err(|_| invalid())?);
        check_cancelled(cancelled)?;
        Ok(Self {
            binding,
            split,
            ranks,
            max_token_bytes: tokens.iter().map(|t| t.len()).max().ok_or_else(invalid)?,
            tokens,
            start: special("<|im_start|>")?,
            end,
            think: special("<think>")?,
            text_eos,
            _workspace: workspace,
        })
    }
}

type Pair = Reverse<(u32, usize, usize, usize)>;

const SYSTEM: &str = "system\nReasoning effort is set to high.";
const USER: &str = "user\n";
const ASSISTANT: &str = "assistant\n";

impl NativeTokenizer<'_> {
    /// The primary end-of-message token. Both configured IDs stop generation.
    pub fn eos(&self) -> u32 {
        self.end
    }

    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end || id == self.text_eos
    }

    pub fn encode(&self, text: &str) -> Result<EncodedPrompt> {
        self.prompt(text, false, &AtomicBool::new(false))
    }

    /// Published single-user, high-effort text framing only.
    pub fn high_effort_prompt(&self, user: &str) -> Result<EncodedPrompt> {
        self.prompt(user, true, &AtomicBool::new(false))
    }

    pub(super) fn prompt(
        &self,
        text: &str,
        chat: bool,
        cancelled: &AtomicBool,
    ) -> Result<EncodedPrompt> {
        check_cancelled(cancelled)?;
        let n = Self::prompt_token_bound(text.len(), chat)?;
        let (output, _) = self
            .model()
            .source()
            .reserve_operator_buffers_split(n.max(1) * size_of::<u32>(), 0)?;
        let mut ids = Vec::with_capacity(n);
        self.prompt_into(text, chat, &mut ids, cancelled)?;
        Ok(EncodedPrompt {
            ids,
            _workspace: output,
        })
    }

    /// At most one ordinary ID per byte, six protocol IDs and two LF.
    pub fn prompt_token_bound(bytes: usize, chat: bool) -> Result<usize> {
        if bytes > 1 << 20 {
            return Err(Error::Limit("Qwen4 tokenizer input".into()));
        }
        Ok(bytes
            + if chat {
                SYSTEM.len() + USER.len() + ASSISTANT.len() + 8
            } else {
                0
            })
    }

    /// Encode into caller-admitted prompt storage, without growing it.
    /// Scratch stays with the source. Discard partial IDs on error.
    pub fn prompt_into(
        &self,
        text: &str,
        chat: bool,
        ids: &mut Vec<u32>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        check_cancelled(cancelled)?;
        let n = Self::prompt_token_bound(text.len(), chat)?;
        if !ids.is_empty() || ids.capacity() < n {
            return Err(Error::Limit("Qwen4 prompt buffer".into()));
        }
        let split = self
            .split
            .lock()
            .map_err(|_| Error::State("Qwen4 tokenizer poisoned".into()))?;
        // One piece live. Initially < n pairs, each successful merge pops
        // one and inserts at most two. Preallocate so growth never overlaps.
        // Allow the Vec collection floor for short predecessor/successor lists.
        let scratch = (2 * n.max(4) + 1) * size_of::<usize>() + 2 * n * size_of::<Pair>();
        let _scratch = self.model().source().reserve_backend_workspace(scratch)?;
        let ordinary = |s: &str, ids: &mut Vec<u32>| -> Result<()> {
            let mut offset = 0;
            for part in split.find_iter(s) {
                check_cancelled(cancelled)?;
                let part = part.map_err(|_| invalid())?;
                if part.start() != offset {
                    return Err(invalid());
                }
                self.piece(part.as_str().as_bytes(), ids, cancelled)?;
                offset = part.end();
            }
            if offset != s.len() {
                return Err(invalid());
            }
            Ok(())
        };
        if chat {
            ids.push(self.start);
            ordinary(SYSTEM, ids)?;
            ids.push(self.end);
            ordinary("\n", ids)?;
            ids.push(self.start);
            ordinary(USER, ids)?;
        }
        ordinary(text, ids)?;
        if chat {
            ids.push(self.end);
            ordinary("\n", ids)?;
            ids.push(self.start);
            ordinary(ASSISTANT, ids)?;
            ids.push(self.think);
        }
        check_cancelled(cancelled)
    }

    // Merge the lowest-ranked adjacent byte pair, leftmost on ties.
    // A merged range invalidates old heap entries for both endpoints.
    fn piece(&self, data: &[u8], ids: &mut Vec<u32>, cancelled: &AtomicBool) -> Result<()> {
        if let Some(&id) = self.ranks.get(data) {
            ids.push(id);
            return Ok(());
        }
        let n = data.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut pairs = BinaryHeap::<Pair>::with_capacity(2 * n);
        let add = |start: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            let mid = next[start];
            if mid < n
                && let Some(&rank) = self.ranks.get(&data[start..next[mid]])
            {
                heap.push(Reverse((rank, start, mid, next[mid])));
            }
        };
        for i in 0..n {
            if i.is_multiple_of(4096) {
                check_cancelled(cancelled)?;
            }
            add(i, &next, &mut pairs);
        }
        while let Some(Reverse((_, i, j, end))) = pairs.pop() {
            check_cancelled(cancelled)?;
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
        Ok(())
    }

    /// Largest raw entry, including protocol tokens, before UTF-8 decoding.
    pub fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }

    /// Keep bytes across token boundaries: one ID may split a UTF-8 sequence.
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.tokens
            .get(id as usize)
            .map(AsRef::as_ref)
            .ok_or_else(invalid)
    }
}
