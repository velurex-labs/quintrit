//! The bodies of the responses, as the OpenAI API defines them.

use quintrit_runtime::{FinishReason, GenerationStats};
use serde::Serialize;

/// Why an answer ended, as the API says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ApiFinishReason {
    /// The end-of-sequence token or a stop sequence.
    Stop,
    /// The token limit or a full context window.
    Length,
}

impl ApiFinishReason {
    /// `None` for a cancelled generation, which has no answer to report on.
    pub(crate) fn from_engine(reason: FinishReason) -> Option<Self> {
        match reason {
            FinishReason::EndOfSequence | FinishReason::StopSequence => Some(Self::Stop),
            FinishReason::MaxTokens | FinishReason::ContextFull => Some(Self::Length),
            FinishReason::Cancelled => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct PromptTokensDetails {
    /// Prompt tokens that were taken from the KV cache of the previous request.
    cached_tokens: usize,
}

impl From<GenerationStats> for Usage {
    fn from(stats: GenerationStats) -> Self {
        Self {
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: stats.generated_tokens,
            total_tokens: stats.prompt_tokens + stats.generated_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: stats.reused_prompt_tokens },
        }
    }
}

/// What every response and every chunk of one request share.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Header {
    pub(crate) id: String,
    pub(crate) object: &'static str,
    pub(crate) created: u64,
    pub(crate) model: String,
}

/// A response or a stream chunk: the header, its choices and, where asked for, the token counts.
#[derive(Debug, Serialize)]
pub(crate) struct Envelope<C> {
    #[serde(flatten)]
    pub(crate) header: Header,
    pub(crate) choices: Vec<C>,
    /// Absent, `null` (a chunk of a stream that reports its usage at the end) or the counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<Option<Usage>>,
}

/// The answer of the assistant. Further kinds of answer, such as tool calls, become further fields.
#[derive(Debug, Serialize)]
pub(crate) struct AssistantMessage {
    pub(crate) role: &'static str,
    pub(crate) content: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChatChoice {
    pub(crate) index: u32,
    pub(crate) message: AssistantMessage,
    pub(crate) logprobs: Option<()>,
    pub(crate) finish_reason: ApiFinishReason,
}

/// What a chunk of a chat stream adds to the answer.
#[derive(Debug, Default, Serialize)]
pub(crate) struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChatChunkChoice {
    pub(crate) index: u32,
    pub(crate) delta: Delta,
    pub(crate) logprobs: Option<()>,
    pub(crate) finish_reason: Option<ApiFinishReason>,
}

/// A choice of a text completion, whole or in a chunk of a stream.
#[derive(Debug, Serialize)]
pub(crate) struct TextChoice {
    pub(crate) index: u32,
    pub(crate) text: String,
    pub(crate) logprobs: Option<()>,
    pub(crate) finish_reason: Option<ApiFinishReason>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelList {
    pub(crate) object: &'static str,
    pub(crate) data: Vec<ModelCard>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelCard {
    pub(crate) id: String,
    pub(crate) object: &'static str,
    pub(crate) created: u64,
    pub(crate) owned_by: &'static str,
}
