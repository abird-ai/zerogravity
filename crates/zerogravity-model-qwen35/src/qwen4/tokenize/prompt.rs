//! Native text segments; no template interpreter or special recognition in data.
use super::{
    AtomicBool, EncodedPrompt, Error, NativeTokenizer, Pair, Result, check_cancelled, invalid,
};
use zerogravity_core::task::{ChatMessage, ChatRole, MAX_CHAT_MESSAGES, TextInput};

const MAX_INPUT_BYTES: usize = 1 << 20;
const HIGH: &str = "Reasoning effort is set to high.";

/// Exact rendered bytes and an upper bound on retained ID capacity.
#[derive(Default)]
pub struct PromptSize {
    pub bytes: usize,
    pub tokens: usize,
    piece: usize,
}

#[derive(Clone, Copy)]
enum Segment<'a> {
    Text(&'a str),
    Start,
    End,
    Think,
    ThinkEnd,
}

#[derive(Clone, Copy)]
enum Prompt<'a> {
    Raw(&'a str),
    User(&'a str),
    Conversation(&'a [ChatMessage]),
}

impl<'a> From<&'a TextInput> for Prompt<'a> {
    fn from(input: &'a TextInput) -> Self {
        match input {
            TextInput::Raw(text) => Self::Raw(text),
            TextInput::User(text) => Self::User(text),
            TextInput::Conversation(turns) => Self::Conversation(turns),
        }
    }
}

impl Prompt<'_> {
    fn visit(self, mut emit: impl FnMut(Segment<'_>) -> Result<()>) -> Result<()> {
        use Segment::*;
        if let Self::Raw(text) = self {
            return emit(Text(text));
        }
        let mut turn = |role, text| {
            emit(Start)?;
            emit(Text(match role {
                ChatRole::System | ChatRole::Developer => "system\n",
                ChatRole::User => "user\n",
                ChatRole::Assistant => "assistant\n",
            }))?;
            let text = if role == ChatRole::Assistant {
                // TextInput has no historical reasoning field. Match the native
                // empty think block and Python's outer content whitespace trim.
                emit(Think)?;
                emit(ThinkEnd)?;
                str::trim_matches(text, |c: char| {
                    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
                })
            } else {
                text
            };
            emit(Text(text))?;
            emit(End)?;
            emit(Text("\n"))
        };
        turn(ChatRole::System, HIGH)?;
        match self {
            Self::Raw(_) => unreachable!(),
            Self::User(text) => turn(ChatRole::User, text)?,
            Self::Conversation(turns) => {
                for message in turns {
                    turn(message.role, &message.text)?;
                }
            }
        }
        emit(Start)?;
        emit(Text("assistant\n"))?;
        emit(Think)
    }

    fn size(self) -> Result<PromptSize> {
        let limit = || Error::Limit("Qwen4 tokenizer input".into());
        let input = match self {
            Self::Raw(text) | Self::User(text) => text.len(),
            Self::Conversation(turns) => {
                if turns.len() > MAX_CHAT_MESSAGES {
                    return Err(limit());
                }
                if !turns.last().is_some_and(|m| m.role == ChatRole::User) {
                    return Err(Error::Unsupported(
                        "Qwen4 conversation must end with a user turn".into(),
                    ));
                }
                turns
                    .iter()
                    .try_fold(0usize, |n, m| n.checked_add(m.text.len()))
                    .ok_or_else(limit)?
            }
        };
        if input > MAX_INPUT_BYTES {
            return Err(limit());
        }
        let mut size = PromptSize::default();
        self.visit(|segment| {
            let bytes = match segment {
                Segment::Text(text) => {
                    size.tokens += text.len();
                    size.piece = size.piece.max(text.len());
                    size.bytes += text.len();
                    return Ok(());
                }
                Segment::Start => "<|im_start|>".len(),
                Segment::End => "<|im_end|>".len(),
                Segment::Think => "<think>".len(),
                Segment::ThinkEnd => "</think>".len(),
            };
            size.tokens += 1;
            size.bytes += bytes;
            Ok(())
        })?;
        Ok(size)
    }
}

impl NativeTokenizer<'_> {
    pub fn encode(&self, text: &str) -> Result<EncodedPrompt> {
        self.admitted_prompt(Prompt::Raw(text), &AtomicBool::new(false))
    }

    /// Published single-user, high-effort text framing.
    pub fn high_effort_prompt(&self, user: &str) -> Result<EncodedPrompt> {
        self.admitted_prompt(Prompt::User(user), &AtomicBool::new(false))
    }

    /// Raw text or high-effort, text-only history ending in a user message.
    pub fn request_prompt(
        &self,
        input: &TextInput,
        cancelled: &AtomicBool,
    ) -> Result<EncodedPrompt> {
        self.admitted_prompt(input.into(), cancelled)
    }

    pub fn request_prompt_size(input: &TextInput) -> Result<PromptSize> {
        Prompt::from(input).size()
    }

    pub fn prompt_token_bound(bytes: usize, chat: bool) -> Result<usize> {
        if bytes > MAX_INPUT_BYTES {
            return Err(Error::Limit("Qwen4 tokenizer input".into()));
        }
        Ok(bytes
            + if chat {
                Prompt::User("").size()?.tokens
            } else {
                0
            })
    }

    fn admitted_prompt(&self, prompt: Prompt<'_>, cancelled: &AtomicBool) -> Result<EncodedPrompt> {
        check_cancelled(cancelled)?;
        let size = prompt.size()?;
        let (output, _) = self
            .model()
            .source()
            .reserve_operator_buffers_split(size.tokens.max(1) * size_of::<u32>(), 0)?;
        let mut ids = Vec::with_capacity(size.tokens);
        self.write_prompt(prompt, &size, &mut ids, cancelled)?;
        Ok(EncodedPrompt {
            ids,
            _workspace: output,
        })
    }

    /// Encode into caller-admitted storage without growing it. Discard partial IDs on error.
    pub fn prompt_into(
        &self,
        text: &str,
        chat: bool,
        ids: &mut Vec<u32>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let prompt = if chat {
            Prompt::User(text)
        } else {
            Prompt::Raw(text)
        };
        self.write_prompt(prompt, &prompt.size()?, ids, cancelled)
    }

    /// As `prompt_into`, but accepts structured text intent.
    pub fn request_prompt_into(
        &self,
        input: &TextInput,
        ids: &mut Vec<u32>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let prompt = Prompt::from(input);
        self.write_prompt(prompt, &prompt.size()?, ids, cancelled)
    }

    fn write_prompt(
        &self,
        prompt: Prompt<'_>,
        size: &PromptSize,
        ids: &mut Vec<u32>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        check_cancelled(cancelled)?;
        if !ids.is_empty() || ids.capacity() < size.tokens {
            return Err(Error::Limit("Qwen4 prompt buffer".into()));
        }
        let split = self
            .split
            .lock()
            .map_err(|_| Error::State("Qwen4 tokenizer poisoned".into()))?;
        // One piece live: the adjacent-pair heap can add at most two on a merge.
        let n = size.piece;
        let scratch = (2 * n.max(4) + 1) * size_of::<usize>() + 2 * n * size_of::<Pair>();
        let _scratch = self.model().source().reserve_backend_workspace(scratch)?;
        prompt.visit(|segment| {
            let text = match segment {
                Segment::Text(text) => text,
                Segment::Start => {
                    ids.push(self.start);
                    return Ok(());
                }
                Segment::End => {
                    ids.push(self.end);
                    return Ok(());
                }
                Segment::Think => {
                    ids.push(self.think);
                    return Ok(());
                }
                Segment::ThinkEnd => {
                    ids.push(self.think_end);
                    return Ok(());
                }
            };
            let mut offset = 0;
            for part in split.find_iter(text) {
                check_cancelled(cancelled)?;
                let part = part.map_err(|_| invalid())?;
                if part.start() != offset {
                    return Err(invalid());
                }
                self.piece(part.as_str().as_bytes(), ids, cancelled)?;
                offset = part.end();
            }
            if offset != text.len() {
                return Err(invalid());
            }
            Ok(())
        })?;
        check_cancelled(cancelled)
    }
}
