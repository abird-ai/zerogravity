//! Greedy feedback over independently admitted original-source state roots.
use super::{PreparedCpuPair, layer::LayerMath, source::CpuSource, state::StateBridge};
use crate::{Error, Result};
use std::sync::atomic::AtomicBool;
use zerogravity_core::{
    numerics::greedy_finite,
    session_root::RootBinding,
    state::{StateRoot, TaskCoordinator},
};

pub struct OriginalCpuSession {
    owner: TaskCoordinator,
    prompt_window: Option<super::state::PromptWindow>,
    selected: Option<u32>,
    stops: [u32; 2],
}

impl OriginalCpuSession {
    /// Use the base model's EOS, not the tokenizer's chat delimiter.
    pub fn new(source: &CpuSource<'_>, epoch: u64, eos: u32) -> Result<Self> {
        Self::start(&LayerMath::dynamic_fp8_diagnostic(source)?, epoch, [eos; 2])
    }

    /// Indexed originals also stop at the tokenizer's turn end. Base W8A8
    /// has only the end-of-text stop, even for verbatim control tokens.
    pub fn for_completion(source: &CpuSource<'_>, epoch: u64, stops: [u32; 2]) -> Result<Self> {
        if source.is_dynamic_fp8() {
            if stops[0] != stops[1] {
                return Err(Error::Unsupported("unexpected Base stop".into()));
            }
            return Self::new(source, epoch, stops[0]);
        }
        let math = LayerMath::bf16_cpu_avx2_diagnostic(source);
        if math.index_sha256().is_none() || math.mtp_enabled() {
            return Err(Error::Unsupported(
                "expected indexed BF16 text source".into(),
            ));
        }
        Self::start(&math, epoch, stops)
    }

    fn start(math: &LayerMath<'_, '_>, epoch: u64, stops: [u32; 2]) -> Result<Self> {
        if stops
            .iter()
            .any(|&id| u64::from(id) >= math.geometry().vocab_size)
        {
            return Err(Error::Malformed("Qwen stop outside vocabulary".into()));
        }
        Ok(Self {
            owner: StateBridge::new(math).coordinator_for_model(epoch)?,
            prompt_window: None,
            selected: None,
            stops,
        })
    }

    /// Share prompt reads within a session. Each turn still publishes one row.
    pub fn with_prompt_window(mut self) -> Self {
        self.prompt_window = Some(Default::default());
        self
    }

    pub fn binding(&self) -> RootBinding {
        self.owner.binding()
    }

    /// Immutable analytical state at the committed binding, never a draft.
    pub fn root(&self) -> &StateRoot {
        self.owner.root()
    }

    /// Last committed readout, including EOS. Not yet consumed by this root.
    pub fn selected(&self) -> Option<u32> {
        self.selected
    }

    fn pending(&self) -> Result<Option<u32>> {
        if self.selected.is_some_and(|id| self.stops.contains(&id)) {
            return Err(Error::State("Qwen session already stopped".into()));
        }
        Ok(self.selected)
    }

    /// Decode one pending ID per root. Keep the source owner alive until
    /// commit or discard. None means cancellation or insufficient joint
    /// credit before computation. Errors never authorize a retry.
    pub fn prepare_decode_pair(
        source: &CpuSource<'_>,
        sessions: [&Self; 2],
        cancelled: [&AtomicBool; 2],
    ) -> Result<Option<PreparedCpuPair>> {
        if !source.supports_decode_pair() {
            return Err(Error::Unsupported(
                "CPU decode pair requires owned indexed BF16".into(),
            ));
        }
        let math = LayerMath::bf16_cpu_avx2_diagnostic(source);
        let [first, second] = sessions.map(|session| {
            session
                .pending()?
                .ok_or_else(|| Error::State("Qwen pair requires completed prompts".into()))
        });
        StateBridge::new(&math).prepare_decode_pair(
            sessions.map(|session| &session.owner),
            [first?, second?],
            cancelled,
        )
    }

    /// Consume one prompt token or the previous readout. Supply the same
    /// prompt throughout prefill; the committed frontier is the only cursor.
    pub fn advance(
        &mut self,
        source: &CpuSource<'_>,
        prompt: &[u32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let math = if source.is_dynamic_fp8() {
            LayerMath::dynamic_fp8_diagnostic(source)?
        } else {
            LayerMath::bf16_cpu_avx2_diagnostic(source)
        };
        let math = math.with_cancellation(cancelled);
        let bridge = StateBridge::new(&math).with_cancellation(cancelled);
        let id = match self.pending()? {
            Some(id) => id,
            None => {
                let remaining = prompt
                    .get(self.binding().frontier() as usize..)
                    .unwrap_or_default();
                let Some((&last, state_only)) = remaining.split_last() else {
                    return Err(Error::State("missing Qwen prompt token".into()));
                };
                if let Some(&id) = state_only.first() {
                    if let Some(window) = &mut self.prompt_window {
                        return bridge.advance_prompt(&mut self.owner, state_only, window);
                    }
                    return bridge.prefill_state_only(&mut self.owner, &[id], 1);
                }
                self.prompt_window = None;
                last
            }
        };
        let draft = bridge.prepare_diagnostic_token_bf16(&self.owner, id)?;
        let next = greedy_finite(draft.logits())?.0;
        draft.publish(&mut self.owner)?;
        self.selected = Some(next);
        Ok(())
    }
}

impl PreparedCpuPair {
    /// Publish both roots and their greedy feedback, or neither on cancellation.
    pub fn commit(
        self,
        [first, second]: [&mut OriginalCpuSession; 2],
        cancelled: [&AtomicBool; 2],
    ) -> Result<bool> {
        let Some([a, b]) = self.publish([&mut first.owner, &mut second.owner], cancelled)? else {
            return Ok(false);
        };
        first.selected = Some(a);
        second.selected = Some(b);
        Ok(true)
    }
}
