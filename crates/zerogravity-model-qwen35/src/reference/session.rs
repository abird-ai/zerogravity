//! Greedy feedback over a single admitted original-source state root.
use super::{layer::LayerMath, source::CpuSource, state::StateBridge};
use crate::{Error, Result};
use std::sync::atomic::AtomicBool;
use zerogravity_core::{
    numerics::greedy_finite, session_root::RootBinding, state::TaskCoordinator,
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

    /// Share source reads within a prompt when no peer needs the worker.
    pub fn with_prompt_window(mut self) -> Self {
        self.prompt_window = Some(Default::default());
        self
    }

    pub fn binding(&self) -> RootBinding {
        self.owner.binding()
    }

    /// Last committed readout, including EOS. Not yet consumed by this root.
    pub fn selected(&self) -> Option<u32> {
        self.selected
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
        let id = match self.selected {
            Some(id) if self.stops.contains(&id) => {
                return Err(Error::State("Qwen session already stopped".into()));
            }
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
