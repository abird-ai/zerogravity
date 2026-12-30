//! Single-sequence greedy decoding. The frontier covers consumed input,
//! not the last presented token. No prefix reuse or product admission.
mod stream;
pub use stream::{TextStep, TextStream};

use super::{EncodedPrompt, Error, NativeTokenizer, Result, TextSession, check_cancelled};
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_core::{numerics::greedy_finite, session_root::RootBinding, task::TextInput};
use zerogravity_cpu::ops::GgmlBatch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// Selected but neither presented nor fed back.
    Stop(u32),
    Length,
}

/// Logical prefill policy, independent of CPU execution tiles.
#[derive(Clone, Copy, Debug)]
pub enum Prefill {
    /// Whole GGML microbatches, including per-expert routing decisions.
    Ggml,
    /// Fixed vector reductions; publish every requested chunk.
    Vector { chunk: usize },
}

impl From<usize> for Prefill {
    fn from(chunk: usize) -> Self {
        Self::Vector { chunk }
    }
}

enum Input {
    Prompt { prompt: EncodedPrompt, chunk: usize },
    Feedback,
    Finished(FinishReason),
}

/// Borrow the vocabulary so token bytes can outlive the run.
pub type Greedy<'a> = Generation<'a, &'a NativeTokenizer<'a>>;

/// Retain the vocabulary and model across worker yields.
pub type OwnedGreedy = Generation<'static, Arc<NativeTokenizer<'static>>>;

/// One private root and at most one outstanding input.
pub struct Generation<'a, T> {
    state: Decode<'a>,
    tokenizer: T,
}

/// A scheduler supplies the original prompt by reference on each turn.
/// The last published selection is private feedback, never a caller input.
pub struct GreedySession<'a> {
    cursor: Cursor<'a>,
    chunk: usize,
    tokenizer: Arc<NativeTokenizer<'static>>,
}

/// A full forward completed. Publication can still fail, e.g. on a late
/// cancellation, without advancing the root or selecting feedback.
pub struct GreedyStep {
    pub tokens: usize,
    pub readout: bool,
    pub published: Result<()>,
}

struct Cursor<'a> {
    session: TextSession<'a>,
    selected: Option<u32>,
}

struct Decode<'a> {
    cursor: Cursor<'a>,
    prompt_tokens: usize,
    max_tokens: usize,
    completion_tokens: usize,
    input: Input,
}

impl NativeTokenizer<'static> {
    /// Source-native execution over a caller-owned prompt. Capacity counts consumed
    /// inputs, not the final unconsumed prediction.
    pub fn greedy_session(
        self: &Arc<Self>,
        capacity: usize,
        cancelled: &AtomicBool,
    ) -> Result<GreedySession<'static>> {
        Ok(GreedySession {
            chunk: GgmlBatch::MICROBATCH_ROWS,
            cursor: Cursor {
                session: self.binding.bind_session(
                    capacity,
                    self.model().source().gguf_architecture().is_some(),
                    cancelled,
                )?,
                selected: None,
            },
            tokenizer: self.clone(),
        })
    }

    /// Reference reductions on a single source-bound projector. Each
    /// scheduler turn publishes at most `chunk` prompt positions.
    pub fn projected_greedy_session<'a>(
        self: &'a Arc<Self>,
        projector: &'a dyn super::WindowProjector,
        capacity: usize,
        chunk: usize,
        cancelled: &AtomicBool,
    ) -> Result<GreedySession<'a>> {
        if chunk == 0 {
            return Err(Error::Limit("Qwen4 projected prefill span".into()));
        }
        Ok(GreedySession {
            chunk,
            cursor: Cursor {
                session: self
                    .model()
                    .projected_session(capacity, projector, cancelled)?,
                selected: None,
            },
            tokenizer: self.clone(),
        })
    }

    /// Start a resumable generation without borrowing the caller's handle.
    pub fn begin_owned_greedy(
        self: &Arc<Self>,
        input: &TextInput,
        max_tokens: usize,
        prefill: impl Into<Prefill>,
        cancelled: &AtomicBool,
    ) -> Result<OwnedGreedy> {
        Ok(Generation {
            state: self.begin_decode(input, max_tokens, prefill.into(), cancelled)?,
            tokenizer: self.clone(),
        })
    }
}

impl<'m> NativeTokenizer<'m> {
    /// Raw text or native high-effort text chat. Reserve the full requested
    /// context, not just an optimistic early EOS span.
    /// Only the last prompt chunk needs a readout. Use [`Prefill::Ggml`]
    /// for a matched batch comparison; a bare chunk size retains vector math.
    pub fn greedy(
        &self,
        input: &TextInput,
        max_tokens: usize,
        prefill: impl Into<Prefill>,
        cancelled: &AtomicBool,
    ) -> Result<Greedy<'_>> {
        let mut run = self.begin_greedy(input, max_tokens, prefill, cancelled)?;
        run.prefill_all(cancelled)?;
        Ok(run)
    }

    /// Admit and encode without advancing the root. Drive
    /// [`Greedy::prefill_step`] until it returns `None` before reading tokens.
    pub fn begin_greedy(
        &self,
        input: &TextInput,
        max_tokens: usize,
        prefill: impl Into<Prefill>,
        cancelled: &AtomicBool,
    ) -> Result<Greedy<'_>> {
        Ok(Generation {
            state: self.begin_decode(input, max_tokens, prefill.into(), cancelled)?,
            tokenizer: self,
        })
    }

    fn begin_decode(
        &self,
        input: &TextInput,
        max_tokens: usize,
        prefill: Prefill,
        cancelled: &AtomicBool,
    ) -> Result<Decode<'m>> {
        check_cancelled(cancelled)?;
        let prefill_chunk = match prefill {
            Prefill::Ggml => GgmlBatch::MICROBATCH_ROWS,
            Prefill::Vector { chunk } => chunk,
        };
        if max_tokens == 0 || prefill_chunk == 0 {
            return Err(Error::Limit("Qwen4 output or prefill span".into()));
        }
        let prompt = self.request_prompt(input, cancelled)?;
        let prompt_tokens = prompt.ids().len();
        if prompt_tokens == 0 {
            return Err(Error::Malformed("empty Qwen4 prompt".into()));
        }
        let capacity = prompt_tokens
            .checked_add(max_tokens)
            .ok_or_else(|| Error::Limit("Qwen4 generation context".into()))?;
        let session =
            self.binding
                .bind_session(capacity, matches!(prefill, Prefill::Ggml), cancelled)?;
        check_cancelled(cancelled)?;
        Ok(Decode {
            cursor: Cursor {
                session,
                selected: None,
            },
            prompt_tokens,
            max_tokens,
            completion_tokens: 0,
            input: Input::Prompt {
                prompt,
                chunk: prefill_chunk,
            },
        })
    }
}

impl<T> Generation<'_, T> {
    pub fn prompt_tokens(&self) -> usize {
        self.state.prompt_tokens
    }

    /// Presented IDs, including those with no complete text yet. Excludes stops.
    pub fn completion_tokens(&self) -> usize {
        self.state.completion_tokens
    }

    pub fn binding(&self) -> RootBinding {
        self.state.cursor.session.binding()
    }

    pub fn finish_reason(&self) -> Option<FinishReason> {
        match self.state.input {
            Input::Finished(reason) => Some(reason),
            _ => None,
        }
    }

    /// Commit at most one state-only chunk. The published frontier is also
    /// the retry cursor. `None` leaves the final chunk for the first readout.
    pub fn prefill_step(&mut self, cancelled: &AtomicBool) -> Result<Option<RootBinding>> {
        let Input::Prompt { prompt, chunk } = &self.state.input else {
            return Ok(None);
        };
        let pending = &prompt.ids()[self.binding().frontier() as usize..];
        self.state.cursor.prefill(pending, *chunk, cancelled)
    }

    fn prefill_all(&mut self, cancelled: &AtomicBool) -> Result<()> {
        while self.prefill_step(cancelled)?.is_some() {}
        check_cancelled(cancelled)
    }
}

impl OwnedGreedy {
    /// The bytes borrow this handle until the next mutable operation.
    pub fn next_token(&mut self, cancelled: &AtomicBool) -> Result<Option<(u32, &[u8])>> {
        self.state.next_token(&self.tokenizer, cancelled)
    }
}

impl<'a> Greedy<'a> {
    /// Consume the final prompt chunk or previous token. Errors leave the
    /// same input pending. Return raw bytes: a token need not be UTF-8.
    pub fn next_token(&mut self, cancelled: &AtomicBool) -> Result<Option<(u32, &'a [u8])>> {
        self.state.next_token(self.tokenizer, cancelled)
    }
}

impl Decode<'_> {
    fn next_token<'v>(
        &mut self,
        tokenizer: &'v NativeTokenizer<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Option<(u32, &'v [u8])>> {
        let ids = match &self.input {
            Input::Prompt { prompt, chunk } => {
                let pending = &prompt.ids()[self.cursor.session.binding().frontier() as usize..];
                if pending.len() > *chunk {
                    return Err(Error::State("Qwen4 prefill incomplete".into()));
                }
                pending
            }
            Input::Feedback => &[],
            Input::Finished(_) => return Ok(None),
        };
        let publish = self.cursor.prepare_readout(tokenizer, ids, cancelled)?;
        let (id, bytes) = publish()?;
        if tokenizer.is_stop(id) {
            self.input = Input::Finished(FinishReason::Stop(id));
            return Ok(None);
        }
        self.completion_tokens += 1;
        self.input = if self.completion_tokens == self.max_tokens {
            Input::Finished(FinishReason::Length)
        } else {
            Input::Feedback
        };
        Ok(Some((id, bytes)))
    }
}

impl Cursor<'_> {
    fn prefill(
        &mut self,
        pending: &[u32],
        chunk: usize,
        cancelled: &AtomicBool,
    ) -> Result<Option<RootBinding>> {
        if pending.len() <= chunk {
            return Ok(None);
        }
        self.session
            .prefill_without_logits(&pending[..chunk], cancelled)
            .map(Some)
    }

    fn prepare_readout<'a, 'v: 'a>(
        &'a mut self,
        tokenizer: &'v NativeTokenizer<'_>,
        tail: &[u32],
        cancelled: &'a AtomicBool,
    ) -> Result<impl FnOnce() -> Result<(u32, &'v [u8])> + 'a> {
        let ids = match &self.selected {
            Some(id) if tokenizer.is_stop(*id) => {
                return Err(Error::State("Qwen4 generation stopped".into()));
            }
            Some(id) => std::slice::from_ref(id),
            None => tail,
        };
        let attempt = self.session.prepare(ids, cancelled)?;
        let selected = &mut self.selected;
        Ok(move || {
            let logits = attempt
                .logits()
                .ok_or_else(|| Error::State("missing Qwen4 readout".into()))?;
            let (id, _) = greedy_finite(logits)?;
            // Refuse padded rows before changing the root or feedback.
            let bytes = tokenizer.token_bytes(id)?;
            attempt.commit()?;
            *selected = Some(id);
            Ok((id, bytes))
        })
    }
}

impl GreedySession<'_> {
    pub fn binding(&self) -> RootBinding {
        self.cursor.session.binding()
    }

    /// Includes the actual stop ID. Presentation must not count or decode it.
    pub fn selected(&self) -> Option<u32> {
        self.cursor.selected
    }

    /// Consume one scheduled prompt chunk, then one private feedback
    /// token per turn. The caller retains the same prompt until readout.
    pub fn advance(&mut self, prompt: &[u32], cancelled: &AtomicBool) -> Result<()> {
        self.step(prompt, cancelled)?.published
    }

    /// As `advance`, but distinguish completed computation from publication.
    pub fn step(&mut self, prompt: &[u32], cancelled: &AtomicBool) -> Result<GreedyStep> {
        let tail = if self.selected().is_none() {
            let start = self.binding().frontier() as usize;
            let pending = prompt
                .get(start..)
                .filter(|ids| !ids.is_empty())
                .ok_or_else(|| Error::State("Qwen4 prompt exhausted".into()))?;
            if pending.len() > self.chunk {
                let attempt =
                    self.cursor
                        .session
                        .advance(&pending[..self.chunk], false, cancelled)?;
                return Ok(GreedyStep {
                    tokens: self.chunk,
                    readout: false,
                    published: attempt.commit().map(drop),
                });
            }
            pending
        } else {
            &[]
        };
        let publish = self
            .cursor
            .prepare_readout(&self.tokenizer, tail, cancelled)?;
        Ok(GreedyStep {
            tokens: tail.len().max(1),
            readout: true,
            published: publish().map(drop),
        })
    }
}
