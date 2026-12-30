//! Private local continuation. The trailer detects corruption, not
//! forgery. Import only into fresh, admitted CPU state, never a live root.
use super::{
    Binding, Layer, ResourceArbiter, RootBinding, Scope, StateReservation, TextConfig, TextSession,
    TextSource, check_cancelled,
};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::Path,
    sync::atomic::AtomicBool,
};
use zerogravity_artifacts::checkpoint::{self as io, IO_WORKSPACE_BYTES};
use zerogravity_artifacts::source_weights::WindowStateImport;

const HEADER: usize = 8 + 8 + 2 * 4 + 32;
const BLOCK: usize = 16 * 1024;

// The format magic also separates the history digests by arithmetic.
fn magic(session: &TextSession<'_>) -> &'static [u8; 8] {
    if session.ggml {
        b"ZQ4GML01"
    } else {
        b"ZQ4VEC01"
    }
}

/// Both profiles bind complete calls. Replaying the same IDs with different
/// batch boundaries can change GGML expert reductions.
pub struct CpuPrefix<'m> {
    session: TextSession<'m>,
    history: Sha256,
}

pub(super) struct Import<'m, 'a> {
    pub projector: &'m dyn WindowStateImport,
    pub config: &'m TextConfig,
    pub capacity: usize,
    pub base: RootBinding,
    pub cancel: &'a AtomicBool,
}

fn record(history: &mut Sha256, tokens: &[u32]) {
    history.update((tokens.len() as u64).to_le_bytes());
    for token in tokens {
        history.update(token.to_le_bytes());
    }
}

impl<'m> CpuPrefix<'m> {
    pub fn start(model: &'m TextSource, capacity: usize, cancel: &AtomicBool) -> Result<Self> {
        Ok(Self::fresh(model.ggml_session(capacity, cancel)?))
    }

    /// Fixed Reference vector reductions in the bound source's head order.
    pub fn start_vector(
        model: &'m TextSource,
        capacity: usize,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Ok(Self::fresh(model.session(capacity, cancel)?))
    }

    /// Start a vector prefix directly in private device banks.
    pub fn start_projected(
        model: &'m TextSource,
        projector: &'m dyn WindowStateImport,
        capacity: usize,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let session = model.projected_session(capacity, projector, cancel)?;
        Ok(Self::fresh(session))
    }

    fn fresh(session: TextSession<'m>) -> Self {
        let model = session.binding.model();
        let history = Sha256::new()
            .chain_update(magic(&session))
            .chain_update(model.config_sha256())
            .chain_update(model.source().verified_shard_index_sha256())
            .chain_update(model.source().verified_bundle_sha256());
        Self { session, history }
    }

    pub fn session(&self) -> &TextSession<'m> {
        &self.session
    }

    pub fn into_session(self) -> TextSession<'m> {
        self.session
    }

    pub fn into_projected(
        self,
        projector: &'m dyn WindowStateImport,
        cancel: &AtomicBool,
    ) -> Result<TextSession<'m>> {
        Ok(self.project_vector(projector, cancel)?.into_session())
    }

    /// Move a freshly restored vector prefix into new, private device banks.
    /// Keep the authority, weights and call digest. Failure drops the entire
    /// candidate, including banks already filled by earlier layers.
    pub fn project_vector(
        mut self,
        projector: &'m dyn WindowStateImport,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        check_cancelled(cancel)?;
        let s = &mut self.session;
        let base = s.binding();
        let Binding::Borrowed(model) = s.binding else {
            return Err(Error::State("expected restored CPU prefix".into()));
        };
        if s.ggml
            || base.root() != 1
            || base.session_epoch() != 1
            || base.frontier() == 0
            || !model.source().same_issuer(projector.source())
        {
            return Err(Error::State(
                "expected fresh vector prefix of this source".into(),
            ));
        }
        let capacity = s.state.capacity;
        let state = StateReservation::admit(model, Scope::Projected(capacity))?;
        let import = Import {
            projector,
            config: model.config(),
            capacity,
            base,
            cancel,
        };
        s.residuals
            .project_import(projector, base, state.clone(), cancel)?;
        for layer in &mut s.layers {
            check_cancelled(cancel)?;
            match layer {
                Layer::Linear(gdn) => gdn.project_import(&import)?,
                Layer::Full(kv, index) => {
                    kv.project_import(&import)?;
                    index.project_import(projector, base, state.clone(), cancel)?;
                }
            }
        }
        s.binding = Binding::Projected(model, projector);
        s.state = state;
        self.with_publication(cancel, || Ok(()))?;
        Ok(self)
    }

    fn with_publication(
        &self,
        cancel: &AtomicBool,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let Some(projector) = self.session.binding.projector() else {
            check_cancelled(cancel)?;
            return publish();
        };
        let key = projector.physical_key()?;
        ResourceArbiter::process_shared().with_unfenced(&key, || {
            projector.check_publication()?;
            check_cancelled(cancel)?;
            publish()
        })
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
        bytes[..8].copy_from_slice(magic(&self.session));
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
        // Device banks have no corresponding host state reservation.
        let (history, matrix) = super::state::gdn_layout(c);
        let ple = u128::from(c.hidden_size)
            * u128::from(c.hc_count)
            * (u128::from(c.ple_conv_kernel_size) - 1)
            * u128::from(c.ngram_size);
        let full = s.state.attention_layers;
        let linear = s.layers.len() - full;
        let words = ple + linear as u128 * (history + matrix) + full as u128 * (kv + index);
        u64::try_from(HEADER as u128 + 4 * words)
            .map_err(|_| Error::Limit("Qwen4 prefix length".into()))
    }

    pub fn save(&self, path: &Path, cancel: &AtomicBool) -> Result<()> {
        check_cancelled(cancel)?;
        let s = &self.session;
        let base = s.binding();
        let end = super::extent(base.frontier().into())?;
        let bytes = self.bytes(end)?;
        let _io = s
            .binding
            .model()
            .source()
            .reserve_workspace(IO_WORKSPACE_BYTES as usize + BLOCK)?;
        let write = |output: &mut dyn Write| {
            output.write_all(&self.header(end, s.residuals.prefix_previous()))?;
            let mut writer = Writer {
                output,
                cancel,
                block: [0; BLOCK],
            };
            s.residuals.write_prefix(base, &mut writer)?;
            let mut recurrent = super::gdn::Readback::new(s)?;
            for layer in &s.layers {
                check_cancelled(cancel)?;
                match layer {
                    Layer::Linear(gdn) => writer.words(recurrent.committed(gdn)?)?,
                    Layer::Full(kv, index) => {
                        kv.write_prefix(base, &mut writer)?;
                        index.write_prefix(base, &mut writer)?;
                    }
                }
            }
            check_cancelled(cancel)
        };
        io::write_checked_guarded(path, bytes, write, |rename| {
            self.with_publication(cancel, || rename.commit())
        })
    }

    pub fn restore(
        model: &'m TextSource,
        capacity: usize,
        path: &Path,
        expected: &[&[u32]],
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Self::start(model, capacity, cancel)?.import(path, expected, cancel)
    }

    /// Restore only a fixed Reference vector prefix, never GGML state.
    pub fn restore_vector(
        model: &'m TextSource,
        capacity: usize,
        path: &Path,
        expected: &[&[u32]],
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Self::start_vector(model, capacity, cancel)?.import(path, expected, cancel)
    }

    fn import(mut self, path: &Path, expected: &[&[u32]], cancel: &AtomicBool) -> Result<Self> {
        let model = self.session.binding.model();
        let mut history = model.initial_history();
        for &tokens in expected {
            check_cancelled(cancel)?;
            let end = model.lookup_end(history, tokens)?;
            if end > self.session.state.capacity as u64 {
                return Err(Error::Limit("Qwen4 restored prefix capacity".into()));
            }
            history.advance_ids(tokens, end);
            record(&mut self.history, tokens);
        }
        let end = history.position() as usize;
        let bytes = self.bytes(end)?;
        let header = self.header(end, history.previous());
        let _io = model
            .source()
            .reserve_workspace(IO_WORKSPACE_BYTES as usize + BLOCK)?;
        let s = &mut self.session;
        io::read_checked(path, bytes, |input, length| {
            let mut found = [0; HEADER];
            input.read_exact(&mut found)?;
            if length != bytes || found != header {
                return Err(Error::Malformed(
                    "Qwen4 prefix arithmetic, source, history or extent".into(),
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
        Ok(self)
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
