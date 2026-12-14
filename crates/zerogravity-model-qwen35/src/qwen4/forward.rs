//! A single contiguous, unpadded text sequence. All layers advance under
//! one SessionAuthority. Scratch beyond a committed frontier is invisible.
mod attention;
mod gdn;

use super::{
    Error, IndexAttempt, Indexer, LayerType, ResidualAttempt, ResidualStack, Result, TextConfig,
    TextSource, check_cancelled, rows::Rows,
};
use crate::session_root::{RootAttempt, RootBinding, SessionAuthority};
use attention::Attention;
use gdn::Gdn;
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::source_weights::{VerifiedMatrix, WindowWorkspace};

pub struct TextSession<'m> {
    model: &'m TextSource,
    authority: SessionAuthority,
    capacity: usize,
    residuals: ResidualStack<'m>,
    layers: Vec<Layer>,
    output: VerifiedMatrix,
    _workspace: WindowWorkspace,
}

enum Layer {
    Linear(Gdn),
    Full(Attention, Box<Indexer>),
}

enum Pending<'a> {
    Linear(&'a mut Gdn),
    Full(&'a mut Attention, IndexAttempt<'a>),
}

/// Borrows the only publisher. Drop to roll back, including after readout.
#[must_use]
pub struct TextAttempt<'a, 'm> {
    authority: &'a mut SessionAuthority,
    root: RootAttempt,
    residuals: ResidualAttempt<'a, 'm>,
    layers: Vec<Pending<'a>>,
    logits: Option<Vec<f32>>,
    cancelled: &'a AtomicBool,
}

fn bytes(n: u128) -> Result<usize> {
    usize::try_from(n).map_err(|_| Error::Limit("Qwen4 text session size".into()))
}

impl TextSource {
    /// Raw IDs only. A session is not a tokenizer, checkpoint or serving grant.
    pub fn session(&self, capacity: usize, cancelled: &AtomicBool) -> Result<TextSession<'_>> {
        check_cancelled(cancelled)?;
        let c = self.config();
        if capacity == 0
            || capacity as u64 > c.max_position_embeddings
            || capacity - 1 > i32::MAX as usize
        {
            return Err(Error::Limit("Qwen4 session capacity".into()));
        }
        if c.linear_conv_kernel_dim != 4 {
            return Err(Error::Unsupported(
                "Qwen4 GDN requires four convolution taps".into(),
            ));
        }
        let source = self.source();
        let rows = Rows { source, cancelled };
        let count = c.layer_types.len();
        let workspace = source.reserve_operator_buffers(
            bytes(4 * u128::from(c.vocab_size))?,
            count * (size_of::<Layer>() + size_of::<Pending>())
                + c.layer_types
                    .iter()
                    .filter(|&&k| k == LayerType::FullAttention)
                    .count()
                    * size_of::<Indexer>()
                + 4 * c.hidden_size as usize,
        )?;
        let output = rows.matrix("output")?;
        let residuals = self.residuals(cancelled)?;
        let mut layers = Vec::with_capacity(count);
        for (i, kind) in c.layer_types.iter().enumerate() {
            check_cancelled(cancelled)?;
            layers.push(match kind {
                LayerType::LinearAttention => Layer::Linear(Gdn::bind(&rows, c, i)?),
                LayerType::FullAttention => Layer::Full(
                    Attention::bind(&rows, c, i, capacity)?,
                    Box::new(self.indexer(i, capacity, cancelled)?),
                ),
            });
        }
        check_cancelled(cancelled)?;
        Ok(TextSession {
            model: self,
            authority: SessionAuthority::new(source.source_identity())?,
            capacity,
            residuals,
            layers,
            output,
            _workspace: workspace,
        })
    }
}

impl<'m> TextSession<'m> {
    pub fn binding(&self) -> RootBinding {
        self.authority.binding()
    }

    /// Project the last token only, after the entire proposed prefix.
    pub fn prepare<'a>(
        &'a mut self,
        tokens: &[u32],
        cancelled: &'a AtomicBool,
    ) -> Result<TextAttempt<'a, 'm>> {
        self.advance(tokens, true, cancelled)
    }

    /// Intermediate chunks still validate and publish all state domains.
    pub fn prefill_without_logits(
        &mut self,
        tokens: &[u32],
        cancelled: &AtomicBool,
    ) -> Result<RootBinding> {
        self.advance(tokens, false, cancelled)?.commit()
    }

    fn advance<'a>(
        &'a mut self,
        tokens: &[u32],
        readout: bool,
        cancelled: &'a AtomicBool,
    ) -> Result<TextAttempt<'a, 'm>> {
        check_cancelled(cancelled)?;
        let root = self.authority.begin_advance(tokens.len() as u64)?;
        if root.frontier() > self.capacity as u64 {
            return Err(Error::Limit("Qwen4 context exhausted".into()));
        }
        let base = root.base().frontier();
        if self.residuals.position() != base {
            return Err(Error::State("Qwen4 residual frontier".into()));
        }
        let mut residuals = self.residuals.begin(tokens, cancelled)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            check_cancelled(cancelled)?;
            layers.push(match layer {
                Layer::Linear(gdn) => {
                    gdn.begin();
                    Pending::Linear(gdn)
                }
                Layer::Full(attention, index) => {
                    if index.position() as u64 != base {
                        return Err(Error::State("Qwen4 indexer frontier".into()));
                    }
                    attention.begin(index.position())?;
                    Pending::Full(attention, index.begin(cancelled))
                }
            });
        }
        let rows = Rows {
            source: self.model.source(),
            cancelled,
        };
        let c = self.model.config();
        let mut logits = None;
        // Only a successful step has visited every trunk layer exactly once.
        for position in base..root.frontier() {
            let hidden = residuals.step(|i, input, output| {
                let result = match &mut layers[i] {
                    Pending::Linear(gdn) => gdn.step(&rows, c, input)?,
                    Pending::Full(attention, index) => attention.step(&rows, c, index, input)?,
                };
                output.copy_from_slice(&result);
                Ok(())
            })?;
            if readout && position + 1 == root.frontier() {
                logits = Some(rows.project(&self.output, hidden)?);
            }
        }
        check_cancelled(cancelled)?;
        Ok(TextAttempt {
            authority: &mut self.authority,
            root,
            residuals,
            layers,
            logits,
            cancelled,
        })
    }
}

impl TextAttempt<'_, '_> {
    pub fn logits(&self) -> Option<&[f32]> {
        self.logits.as_deref()
    }

    pub fn commit(self) -> Result<RootBinding> {
        let end = self.root.frontier();
        if self.residuals.validate()? != end {
            return Err(Error::State("Qwen4 incomplete residual stack".into()));
        }
        for layer in &self.layers {
            if let Pending::Full(attention, index) = layer
                && (index.validate()? as u64 != end || !attention.complete(end as usize))
            {
                return Err(Error::State("Qwen4 incomplete attention history".into()));
            }
        }
        check_cancelled(self.cancelled)?;
        let transition = self.authority.prepare_publish(self.root)?;
        // No more checks, allocation, cancellation points or failure paths.
        self.residuals.publish();
        for layer in self.layers {
            match layer {
                Pending::Linear(gdn) => gdn.publish(),
                Pending::Full(_, index) => index.publish(),
            }
        }
        Ok(transition.commit())
    }
}
