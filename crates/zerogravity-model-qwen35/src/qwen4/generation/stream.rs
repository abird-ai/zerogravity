//! Incremental presentation of the same committed greedy decisions.
use super::{
    AtomicBool, Error, FinishReason, Greedy, NativeTokenizer, Prefill, Result, TextInput,
    check_cancelled,
};
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{session_root::RootBinding, task::Utf8Carry};

/// One decision. A visible ID can produce no text yet; a stop can flush
/// text without a visible ID. Length closes on the last visible ID.
#[derive(Debug, PartialEq, Eq)]
pub struct TextStep<'step, 'vocab> {
    /// Original ID and bytes, borrowed from the vocabulary, not the scratch.
    pub token: Option<(u32, &'vocab [u8])>,
    /// Append exactly once. Invalid sequences use U+FFFD.
    pub text: &'step str,
    pub finish_reason: Option<FinishReason>,
}

pub struct TextStream<'a> {
    run: Greedy<'a>,
    carry: Utf8Carry,
    text: String,
    _workspace: WindowWorkspace,
}

impl NativeTokenizer<'_> {
    /// Like [`Self::greedy`], with one admitted text buffer. Append each
    /// [`TextStep::text`] until [`TextStream::next_step`] returns `None`.
    /// No prefix re-decode or retained transcript.
    pub fn greedy_text(
        &self,
        input: &TextInput,
        max_tokens: usize,
        prefill: impl Into<Prefill>,
        cancelled: &AtomicBool,
    ) -> Result<TextStream<'_>> {
        let mut stream = self.begin_greedy_text(input, max_tokens, prefill, cancelled)?;
        stream.run.prefill_all(cancelled)?;
        Ok(stream)
    }

    /// Like [`Self::begin_greedy`], including admission for UTF-8 output.
    /// Call [`TextStream::prefill_step`] until `None`, then read text steps.
    pub fn begin_greedy_text(
        &self,
        input: &TextInput,
        max_tokens: usize,
        prefill: impl Into<Prefill>,
        cancelled: &AtomicBool,
    ) -> Result<TextStream<'_>> {
        check_cancelled(cancelled)?;
        let limit = || Error::Limit("Qwen4 text output buffer".into());
        let bound = Utf8Carry::output_bound(self.max_token_bytes()).ok_or_else(limit)?;
        let workspace = self
            .model()
            .source()
            .reserve_operator_buffers(bound, size_of::<Utf8Carry>())?;
        let mut text = String::new();
        text.try_reserve_exact(bound).map_err(|_| limit())?;
        Ok(TextStream {
            run: self.begin_greedy(input, max_tokens, prefill, cancelled)?,
            carry: Utf8Carry::default(),
            text,
            _workspace: workspace,
        })
    }
}

impl<'a> TextStream<'a> {
    /// Inspect the root, token counts and finish reason without skipping bytes.
    pub fn generation(&self) -> &Greedy<'a> {
        &self.run
    }

    /// [`Greedy::prefill_step`] without touching the text decoder.
    pub fn prefill_step(&mut self, cancelled: &AtomicBool) -> Result<Option<RootBinding>> {
        self.run.prefill_step(cancelled)
    }

    /// Return the terminal step once, then `None`. An error advances neither
    /// the original generation nor the decoder.
    pub fn next_step(&mut self, cancelled: &AtomicBool) -> Result<Option<TextStep<'_, 'a>>> {
        if self.run.finish_reason().is_some() {
            return Ok(None);
        }
        let token = self.run.next_token(cancelled)?;
        // Publication succeeded. Only infallible, preallocated work remains.
        let finish_reason = self.run.finish_reason();
        self.text.clear();
        if let Some((_, bytes)) = token {
            self.carry.push(bytes, &mut self.text);
        }
        if finish_reason.is_some() {
            self.carry.finish(&mut self.text);
        }
        Ok(Some(TextStep {
            token,
            text: &self.text,
            finish_reason,
        }))
    }
}
