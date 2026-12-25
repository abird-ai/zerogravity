//! Single-request greedy session over the ordered dynamic W8A8 path.
use super::{layer::LayerMath, source::CpuSource, state::StateBridge};
use crate::{Error, Result};
use std::sync::atomic::AtomicBool;
use zerogravity_core::{
    numerics::greedy_finite, session_root::RootBinding, state::TaskCoordinator,
};

pub struct DynamicFp8Session {
    owner: TaskCoordinator,
    prompt_window: Option<super::state::PromptWindow>,
    selected: Option<u32>,
    eos: u32,
}

impl DynamicFp8Session {
    /// Use the base model's EOS, not the tokenizer's chat delimiter.
    pub fn new(source: &CpuSource<'_>, epoch: u64, eos: u32) -> Result<Self> {
        let math = LayerMath::dynamic_fp8_diagnostic(source)?;
        if u64::from(eos) >= math.geometry().vocab_size {
            return Err(Error::Malformed("Qwen FP8 EOS outside vocabulary".into()));
        }
        Ok(Self {
            owner: StateBridge::new(&math).coordinator_for_model(epoch)?,
            prompt_window: None,
            selected: None,
            eos,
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
        let math = LayerMath::dynamic_fp8_diagnostic(source)?;
        let bridge = StateBridge::new(&math).with_cancellation(cancelled);
        let id = match self.selected {
            Some(id) if id == self.eos => {
                return Err(Error::State("Qwen FP8 already stopped".into()));
            }
            Some(id) => id,
            None => {
                let remaining = prompt
                    .get(self.binding().frontier() as usize..)
                    .unwrap_or_default();
                let Some((&last, state_only)) = remaining.split_last() else {
                    return Err(Error::State("missing Qwen FP8 prompt token".into()));
                };
                if let Some(&id) = state_only.first() {
                    if let Some(window) = &mut self.prompt_window {
                        return bridge.advance_dynamic_prompt(&mut self.owner, state_only, window);
                    }
                    return bridge.prefill_dynamic_fp8(&mut self.owner, &[id]);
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
