//! Single-sequence greedy decoding. The frontier covers consumed input,
//! not the last presented token. No prefix reuse or product admission.
mod stream;
pub use stream::{TextStep, TextStream};

use super::{EncodedPrompt, Error, NativeTokenizer, Result, TextSession, check_cancelled};
use std::sync::atomic::AtomicBool;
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
    Feedback(u32),
    Finished(FinishReason),
}

/// Owns a private root and at most one outstanding input. The vocabulary
/// outlives all borrowed token bytes, independently of the next step.
pub struct Greedy<'a> {
    tokenizer: &'a NativeTokenizer<'a>,
    session: TextSession<'a>,
    prompt_tokens: usize,
    max_tokens: usize,
    completion_tokens: usize,
    input: Input,
}

impl NativeTokenizer<'_> {
    /// Raw text or the published high-effort single-user frame. Reserve
    /// the full requested context, not just an optimistic early EOS span.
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
        check_cancelled(cancelled)?;
        let prefill = prefill.into();
        let prefill_chunk = match prefill {
            Prefill::Ggml => GgmlBatch::MICROBATCH_ROWS,
            Prefill::Vector { chunk } => chunk,
        };
        if max_tokens == 0 || prefill_chunk == 0 {
            return Err(Error::Limit("Qwen4 output or prefill span".into()));
        }
        let (text, chat) = input
            .single_text()
            .ok_or_else(|| Error::Unsupported("Qwen4 conversation framing".into()))?;
        let prompt = self.prompt(text, chat, cancelled)?;
        let prompt_tokens = prompt.ids().len();
        if prompt_tokens == 0 {
            return Err(Error::Malformed("empty Qwen4 prompt".into()));
        }
        let capacity = prompt_tokens
            .checked_add(max_tokens)
            .ok_or_else(|| Error::Limit("Qwen4 generation context".into()))?;
        let session = match prefill {
            Prefill::Ggml => self.model().ggml_session(capacity, cancelled)?,
            Prefill::Vector { .. } => self.model().session(capacity, cancelled)?,
        };
        check_cancelled(cancelled)?;
        Ok(Greedy {
            tokenizer: self,
            session,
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

impl<'a> Greedy<'a> {
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Presented IDs, including those with no complete text yet. Excludes stops.
    pub fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }

    pub fn binding(&self) -> RootBinding {
        self.session.binding()
    }

    pub fn finish_reason(&self) -> Option<FinishReason> {
        match self.input {
            Input::Finished(reason) => Some(reason),
            _ => None,
        }
    }

    /// Commit at most one state-only chunk. The published frontier is also
    /// the retry cursor. `None` leaves the final chunk for the first readout.
    pub fn prefill_step(&mut self, cancelled: &AtomicBool) -> Result<Option<RootBinding>> {
        let Input::Prompt { prompt, chunk } = &self.input else {
            return Ok(None);
        };
        let pending = &prompt.ids()[self.binding().frontier() as usize..];
        if pending.len() <= *chunk {
            return Ok(None);
        }
        self.session
            .prefill_without_logits(&pending[..*chunk], cancelled)
            .map(Some)
    }

    fn prefill_all(&mut self, cancelled: &AtomicBool) -> Result<()> {
        while self.prefill_step(cancelled)?.is_some() {}
        check_cancelled(cancelled)
    }

    /// Consume the final prompt chunk or previous token. Errors leave the
    /// same input pending. Return raw bytes: a token need not be UTF-8.
    pub fn next_token(&mut self, cancelled: &AtomicBool) -> Result<Option<(u32, &'a [u8])>> {
        let ids = match &self.input {
            Input::Prompt { prompt, chunk } => {
                let pending = &prompt.ids()[self.binding().frontier() as usize..];
                if pending.len() > *chunk {
                    return Err(Error::State("Qwen4 prefill incomplete".into()));
                }
                pending
            }
            Input::Feedback(id) => std::slice::from_ref(id),
            Input::Finished(_) => return Ok(None),
        };
        let attempt = self.session.prepare(ids, cancelled)?;
        let logits = attempt
            .logits()
            .ok_or_else(|| Error::State("missing Qwen4 readout".into()))?;
        let (id, _) = greedy_finite(logits)?;
        // A padded vocabulary row is not a decodable token. Refuse before
        // changing the root rather than picking a different maximum.
        let bytes = self.tokenizer.token_bytes(id)?;
        let stop = self.tokenizer.is_stop(id);
        attempt.commit()?;
        if stop {
            self.input = Input::Finished(FinishReason::Stop(id));
            return Ok(None);
        }
        self.completion_tokens += 1;
        self.input = if self.completion_tokens == self.max_tokens {
            Input::Finished(FinishReason::Length)
        } else {
            Input::Feedback(id)
        };
        Ok(Some((id, bytes)))
    }
}
