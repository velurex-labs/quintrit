//! What the server needs from the thing that generates text.

use quintrit_runtime::{
    EmbeddingOptions, EmbeddingResult, GenerationOutcome, InferenceEngine, ModelArchitecture, SamplingConfig,
};

/// A text generator the server can serve: [`InferenceEngine`], or something that wraps it.
///
/// The server calls every method from the one worker thread that created the backend.
pub trait Backend {
    /// Architecture of the model, which decides the chat format and its stop sequences.
    fn architecture(&self) -> ModelArchitecture;

    /// Number of positions of the context window.
    fn context_length(&self) -> usize;

    /// Number of tokens of `prompt` as [`Backend::generate`] computes it.
    fn prompt_token_count(&self, prompt: &str) -> usize;

    /// Generates after `prompt` with the contract of [`InferenceEngine::generate_cancellable`]: `callback` receives the
    /// text as it appears, is asked often (with an empty string where there is no text), and stops the generation by
    /// returning `false`.
    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        callback: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationOutcome, String>;

    /// Computes a pooled (and optionally L2-normalized) embedding for `text`.
    fn embed(&mut self, _text: &str, _options: EmbeddingOptions) -> Result<EmbeddingResult, String> {
        Err("embedding extraction is not supported by this backend".to_string())
    }
}

impl Backend for InferenceEngine {
    fn architecture(&self) -> ModelArchitecture {
        self.model.config.architecture
    }

    fn context_length(&self) -> usize {
        InferenceEngine::context_length(self)
    }

    fn prompt_token_count(&self, prompt: &str) -> usize {
        InferenceEngine::prompt_token_count(self, prompt)
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        callback: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationOutcome, String> {
        self.generate_cancellable(prompt, max_tokens, sampling, stop_sequences, callback)
    }

    fn embed(&mut self, text: &str, options: EmbeddingOptions) -> Result<EmbeddingResult, String> {
        InferenceEngine::embed(self, text, options)
    }
}
