//! Private local GGML continuation. The trailer detects corruption, not
//! forgery. Import only into fresh, admitted CPU state, never a live root.
use super::{Layer, RootBinding, TextSession, TextSource, check_cancelled};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::Path,
    sync::atomic::AtomicBool,
};
use zerogravity_artifacts::checkpoint::{self as io, IO_WORKSPACE_BYTES};

const FORMAT: &[u8; 8] = b"ZQ4GML01";
const HEADER: usize = 8 + 8 + 2 * 4 + 32;
const BLOCK: usize = 16 * 1024;

/// Only complete GGML calls may advance the prefix. Replaying the same IDs
/// with different batch boundaries can change the expert reductions.
pub struct CpuPrefix<'m> {
    session: TextSession<'m>,
    history: Sha256,
}

fn record(history: &mut Sha256, tokens: &[u32]) {
    history.update((tokens.len() as u64).to_le_bytes());
    for token in tokens {
        history.update(token.to_le_bytes());
    }
}

impl<'m> CpuPrefix<'m> {
    pub fn start(model: &'m TextSource, capacity: usize, cancel: &AtomicBool) -> Result<Self> {
        let session = model.ggml_session(capacity, cancel)?;
        let history = Sha256::new()
            .chain_update(FORMAT)
            .chain_update(model.config_sha256())
            .chain_update(model.source().verified_shard_index_sha256())
            .chain_update(model.source().verified_bundle_sha256());
        Ok(Self { session, history })
    }

    pub fn session(&self) -> &TextSession<'m> {
        &self.session
    }

    pub fn into_session(self) -> TextSession<'m> {
        self.session
    }

    pub fn extend(
        &mut self,
        tokens: &[u32],
        readout: bool,
        cancel: &AtomicBool,
        consume: impl FnOnce(Option<&[f32]>) -> Result<()>,
    ) -> Result<RootBinding> {
        let attempt = self.session.advance(tokens, readout, cancel)?;
        consume(attempt.logits())?;
        let binding = attempt.commit()?;
        record(&mut self.history, tokens);
        Ok(binding)
    }

    fn header(&self, end: usize, previous: [u32; 2]) -> [u8; HEADER] {
        let mut bytes = [0; HEADER];
        bytes[..8].copy_from_slice(FORMAT);
        bytes[8..16].copy_from_slice(&(end as u64).to_le_bytes());
        bytes[16..20].copy_from_slice(&previous[0].to_le_bytes());
        bytes[20..24].copy_from_slice(&previous[1].to_le_bytes());
        bytes[24..].copy_from_slice(&self.history.clone().finalize());
        bytes
    }

    // Every extent comes from the bound config and admitted session. No
    // dimensions, buffer sizes or allocation counts are read from the file.
    fn bytes(&self, end: usize) -> Result<u64> {
        let s = &self.session;
        if end == 0 || end > s.state.capacity {
            return Err(Error::Limit("Qwen4 prefix frontier".into()));
        }
        let c = s.binding.model().config();
        let n = end as u128;
        let kv = 2 * n * u128::from(c.num_key_value_heads) * u128::from(c.head_dim);
        let index = (n / u128::from(c.indexer_compress_ratio) + 1) * u128::from(c.indexer_head_dim);
        let full = s.state.attention_layers;
        let words = s.state.ple_words as u128
            + (s.layers.len() - full) as u128 * s.state.gdn_words as u128
            + full as u128 * (kv + index);
        u64::try_from(HEADER as u128 + 4 * words)
            .map_err(|_| Error::Limit("Qwen4 prefix length".into()))
    }

    pub fn save(&self, path: &Path, cancel: &AtomicBool) -> Result<()> {
        check_cancelled(cancel)?;
        let s = &self.session;
        let end = s.binding().frontier() as usize;
        let bytes = self.bytes(end)?;
        let _io = s
            .binding
            .model()
            .source()
            .reserve_workspace(IO_WORKSPACE_BYTES as usize + BLOCK)?;
        io::write_checked(path, bytes, |output| {
            output.write_all(&self.header(end, s.residuals.prefix_previous()))?;
            let mut writer = Writer {
                output,
                cancel,
                block: [0; BLOCK],
            };
            s.residuals.write_prefix(end, &mut writer)?;
            for layer in &s.layers {
                match layer {
                    Layer::Linear(gdn) => gdn.write_prefix(&mut writer)?,
                    Layer::Full(kv, index) => {
                        kv.write_prefix(end, &mut writer)?;
                        index.write_prefix(end, &mut writer)?;
                    }
                }
            }
            check_cancelled(cancel)
        })
    }

    pub fn restore(
        model: &'m TextSource,
        capacity: usize,
        path: &Path,
        expected: &[&[u32]],
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let mut prefix = Self::start(model, capacity, cancel)?;
        let mut history = model.initial_history();
        for &tokens in expected {
            check_cancelled(cancel)?;
            let end = model.lookup_end(history, tokens)?;
            if end > capacity as u64 {
                return Err(Error::Limit("Qwen4 restored prefix capacity".into()));
            }
            history.advance_ids(tokens, end);
            record(&mut prefix.history, tokens);
        }
        let end = history.position() as usize;
        let bytes = prefix.bytes(end)?;
        let header = prefix.header(end, history.previous());
        let _io = model
            .source()
            .reserve_workspace(IO_WORKSPACE_BYTES as usize + BLOCK)?;
        let s = &mut prefix.session;
        io::read_checked(path, bytes, |input, length| {
            let mut found = [0; HEADER];
            input.read_exact(&mut found)?;
            if length != bytes || found != header {
                return Err(Error::Malformed(
                    "Qwen4 GGML prefix source, history or extent".into(),
                ));
            }
            let mut reader = Reader {
                input,
                cancel,
                block: [0; BLOCK],
            };
            s.residuals.read_prefix(history, &mut reader)?;
            for layer in &mut s.layers {
                match layer {
                    Layer::Linear(gdn) => gdn.read_prefix(&mut reader)?,
                    Layer::Full(kv, index) => {
                        kv.read_prefix(end, &mut reader)?;
                        index.read_prefix(end, &mut reader)?;
                    }
                }
            }
            Ok(())
        })?;
        check_cancelled(cancel)?;
        let import = s.authority.begin_import(history.position())?;
        s.authority.prepare_publish(import)?.commit();
        Ok(prefix)
    }
}

pub(in crate::qwen4) struct Writer<'a> {
    output: &'a mut dyn Write,
    cancel: &'a AtomicBool,
    block: [u8; BLOCK],
}
impl Writer<'_> {
    pub(in crate::qwen4) fn words(&mut self, values: &[f32]) -> Result<()> {
        for chunk in values.chunks(BLOCK / 4) {
            check_cancelled(self.cancel)?;
            let bytes = &mut self.block[..size_of_val(chunk)];
            for (dst, word) in bytes.chunks_exact_mut(4).zip(chunk) {
                if !word.is_finite() {
                    return Err(Error::State("nonfinite Qwen4 prefix".into()));
                }
                dst.copy_from_slice(&word.to_le_bytes());
            }
            self.output.write_all(bytes)?;
        }
        Ok(())
    }
}

pub(in crate::qwen4) struct Reader<'a> {
    input: &'a mut dyn Read,
    cancel: &'a AtomicBool,
    block: [u8; BLOCK],
}
impl Reader<'_> {
    pub(in crate::qwen4) fn words(&mut self, values: &mut [f32]) -> Result<()> {
        for chunk in values.chunks_mut(BLOCK / 4) {
            check_cancelled(self.cancel)?;
            let bytes = &mut self.block[..size_of_val(chunk)];
            self.input.read_exact(bytes)?;
            for (dst, word) in chunk.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*word);
                if !dst.is_finite() {
                    return Err(Error::Malformed("nonfinite Qwen4 prefix".into()));
                }
            }
        }
        Ok(())
    }
}
