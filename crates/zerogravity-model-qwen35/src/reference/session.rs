//! Single-request greedy session over the ordered dynamic W8A8 path.
use super::{layer::LayerMath, source::CpuSource, state::StateBridge};
use crate::{Error, Result};
use std::sync::atomic::AtomicBool;
use zerogravity_core::{
    numerics::greedy_finite, session_root::RootBinding, state::TaskCoordinator,
};

pub struct DynamicFp8Session {
    owner: TaskCoordinator,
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
            selected: None,
            eos,
        })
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
                let Some((&id, rest)) = prompt
                    .get(self.binding().frontier() as usize..)
                    .and_then(|ids| ids.split_first())
                else {
                    return Err(Error::State("missing Qwen FP8 prompt token".into()));
                };
                if !rest.is_empty() {
                    return bridge.prefill_dynamic_fp8(&mut self.owner, &[id]);
                }
                id
            }
        };
        let draft = bridge.prepare_diagnostic_token_bf16(&self.owner, id)?;
        let next = greedy_finite(draft.logits())?.0;
        draft.publish(&mut self.owner)?;
        self.selected = Some(next);
        Ok(())
    }
}
