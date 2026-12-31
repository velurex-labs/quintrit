//! High-level inference engine coordinating model execution, tokenization, and benchmarking.

use crate::attention::AttentionBlock;
use crate::config::ModelArchitecture;
use crate::kv_cache::KVCache;
use crate::layer::{dispatch_ternary_layer, TernaryKernelType};
use crate::model::{TransformerBlock, QuintritModel};
use crate::sampler::{Sampler, SamplingConfig};
use crate::tokenizer::{QuintritTokenizer, StreamDecoder};
use crate::verbosity::progress;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use quintrit_format::GgufFile;

/// Single conversation message for multi-turn chat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
}

/// End-of-sequence token of Falcon3, which its chat template appends to every assistant turn.
pub const FALCON3_EOS_TOKEN: &str = "<|endoftext|>";

/// Fewest prompt tokens (without the last one) for which the batched prompt pass runs instead of feeding the tokens one by one.
const MIN_BATCHED_PREFILL: usize = 2;

/// Formats a sequence of conversation messages into a prompt string based on model architecture.
///
/// The prompt always ends with the header of a new assistant turn. For Falcon3 it follows the chat template stored in
/// the model (`tokenizer.chat_template`, without tools): every assistant turn ends with [`FALCON3_EOS_TOKEN`], followed
/// by a newline unless it is the last message. The tokenizer of [`InferenceEngine`] encodes that text as the single
/// end-of-sequence id.
///
/// For BitNet it follows the chat template of the model publisher (`tokenizer_config.json` of
/// `microsoft/bitnet-b1.58-2B-4T`): every message is `Role: content<|eot_id|>` with the capitalized role and the content
/// without surrounding whitespace, and the prompt ends with `Assistant: `. The beginning-of-sequence token is not part
/// of the text; [`InferenceEngine`] adds it. An unknown role is treated as the user.
pub fn format_chat_prompt(messages: &[ChatMessage], arch: ModelArchitecture) -> String {
    match arch {
        ModelArchitecture::Falcon3 => {
            let mut prompt = String::new();
            for (i, msg) in messages.iter().enumerate() {
                let is_last = i + 1 == messages.len();
                let role = msg.role.trim().to_lowercase();
                match role.as_str() {
                    "system" => {
                        prompt.push_str("<|system|>\n");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                    "user" => {
                        prompt.push_str("<|user|>\n");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                    "assistant" => {
                        prompt.push_str("<|assistant|>\n");
                        prompt.push_str(&msg.content);
                        prompt.push_str(FALCON3_EOS_TOKEN);
                        if !is_last {
                            prompt.push('\n');
                        }
                    }
                    _ => {
                        prompt.push_str("<|user|>\n");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                }
            }
            prompt.push_str("<|assistant|>\n");
            prompt
        }
        ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3Next => {
            // ChatML without thinking block (Qwen2 / Qwen2.5).
            let mut prompt = String::new();
            for msg in messages {
                let role = match msg.role.trim().to_lowercase().as_str() {
                    "system" => "system",
                    "assistant" => "assistant",
                    _ => "user",
                };
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&msg.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
            prompt
        }
        ModelArchitecture::Qwen3
        | ModelArchitecture::Qwen35
        | ModelArchitecture::Qwen35Moe
        | ModelArchitecture::NemotronHMoe
        | ModelArchitecture::Nanbeige => {
            // ChatML, as in the chat template of the Qwen models; thinking is switched off with an empty block.
            let mut prompt = String::new();
            for msg in messages {
                let role = match msg.role.trim().to_lowercase().as_str() {
                    "system" => "system",
                    "assistant" => "assistant",
                    _ => "user",
                };
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&msg.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
            prompt
        }
        ModelArchitecture::BitNet | ModelArchitecture::Gemma3 => {
            let mut prompt = String::new();
            for msg in messages {
                let role = match msg.role.trim().to_lowercase().as_str() {
                    "system" => "System",
                    "assistant" => "Assistant",
                    _ => "User",
                };
                prompt.push_str(role);
                prompt.push_str(": ");
                prompt.push_str(msg.content.trim());
                prompt.push_str("<|eot_id|>");
            }
            prompt.push_str("Assistant: ");
            prompt
        }
        ModelArchitecture::NemoChonk => {
            let mut prompt = String::new();
            let messages = if let Some((system, rest)) = messages.split_first().filter(|(m, _)| m.role == "system") {
                prompt.push_str("[SYSTEM_PROMPT]");
                prompt.push_str(&system.content);
                prompt.push_str("[/SYSTEM_PROMPT]");
                rest
            } else {
                messages
            };
            prompt.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]");
            for message in messages {
                match message.role.as_str() {
                    "user" => prompt.push_str(&format!("[INST]{}[/INST]", message.content)),
                    "assistant" => prompt.push_str(&format!("{}</s>", message.content)),
                    _ => {}
                }
            }
            prompt
        }
        ModelArchitecture::Udream => {
            let non_sys: Vec<_> = messages.iter().filter(|m| m.role != "system").collect();
            if non_sys.len() == 1 && non_sys[0].role == "user" {
                let trimmed = non_sys[0].content.trim_start();
                if trimmed.starts_with("<doc>") || trimmed.starts_with("<dialog>") || trimmed.starts_with("<lang:") {
                    return non_sys[0].content.clone();
                }
            }
            let mut prompt = String::from("<doc><lang:uk>");
            for msg in messages {
                match msg.role.trim().to_lowercase().as_str() {
                    "system" => {
                        prompt.push_str("Інструкція: ");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                    "assistant" => {
                        prompt.push_str("Асистент: ");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                    _ => {
                        prompt.push_str("Користувач: ");
                        prompt.push_str(&msg.content);
                        prompt.push('\n');
                    }
                }
            }
            prompt.push_str("Асистент:");
            prompt
        }
        ModelArchitecture::Llama => {
            let mut prompt = String::new();
            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                match role.as_str() {
                    "system" => {
                        prompt.push_str("### System:\n");
                        prompt.push_str(&msg.content);
                        prompt.push_str("\n\n");
                    }
                    "user" => {
                        prompt.push_str("### User:\n");
                        prompt.push_str(&msg.content);
                        prompt.push_str("\n\n");
                    }
                    "assistant" => {
                        prompt.push_str("### Assistant:\n");
                        prompt.push_str(&msg.content);
                        prompt.push_str("\n\n");
                    }
                    _ => {
                        prompt.push_str("### User:\n");
                        prompt.push_str(&msg.content);
                        prompt.push_str("\n\n");
                    }
                }
            }
            prompt.push_str("### Assistant:\n");
            prompt
        }
    }
}

/// Stop sequences that end an assistant turn of a chat formatted with [`format_chat_prompt`].
///
/// They catch a model that goes on to write the next turn itself. Pass them, together with any sequences of the caller,
/// to a generation method of [`InferenceEngine`]; a plain text completion needs none of them. The end-of-sequence token
/// ends a generation without being listed here.
pub fn default_chat_stop_sequences(arch: ModelArchitecture) -> &'static [&'static str] {
    match arch {
        ModelArchitecture::Qwen2
        | ModelArchitecture::Qwen3
        | ModelArchitecture::Qwen35
        | ModelArchitecture::Qwen35Moe
        | ModelArchitecture::Qwen3Next
        | ModelArchitecture::NemotronHMoe
        | ModelArchitecture::Nanbeige => {
            &["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
        }
        ModelArchitecture::Falcon3 => &[
            "<|user|>",
            "<|endoftext|>",
            "<|im_end|>",
            "<|assistant|>",
            "\n<|user|>",
            "\nUser:",
            "User:",
        ],
        ModelArchitecture::BitNet => &["<|eot_id|>", "<|end_of_text|>"],
        ModelArchitecture::Gemma3 => &["<end_of_turn>", "<eos>"],
        ModelArchitecture::NemoChonk => &["[INST]", "</s>"],
        ModelArchitecture::Udream => &["\nКористувач:", "Користувач:", "</doc>"],
        ModelArchitecture::Llama => &[
            "###",
            "\n###",
            "### User",
            "### User:",
            "### Assistant",
            "### Response",
            "\nUser:",
            "User:",
            "<|end_of_text|>",
            "<|eot_id|>",
            "<|im_end|>",
        ],
    }
}

/// Performance benchmark report for a token generation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Number of prompt tokens ingested.
    pub prompt_tokens: usize,
    /// Number of tokens generated.
    pub generated_tokens: usize,
    /// Time to First Token (TTFT) in milliseconds.
    pub ttft_ms: f64,
    /// Generation time (excluding prompt ingestion) in milliseconds.
    pub generation_ms: f64,
    /// Generation throughput in tokens per second.
    pub tokens_per_sec: f64,
    /// Effective memory bandwidth utilization in GB/s; `None` where the weight traffic per token is not known (see
    /// [`BenchmarkReport::dram_traffic_per_token_mb`]).
    pub memory_bandwidth_gb_s: Option<f64>,
    /// Total DRAM weight traffic per token in MB (ternary projections plus the F16 `lm_head`). `None` for a model on the
    /// GPU and for the hybrid models (Gated DeltaNet, Mamba-2, mixture of experts), whose weights are not all read for
    /// every token or are not kept in the CPU layers this sum covers.
    pub dram_traffic_per_token_mb: Option<f64>,
    /// Active kernel architecture used.
    pub kernel_type: TernaryKernelType,
    /// Text generated during the benchmark pass.
    pub generated_text: String,
    /// Count of layers dispatched by kernel type.
    pub kernel_counts: HashMap<String, usize>,
}

/// Standalone inference engine managing model execution and token generation.
pub struct InferenceEngine {
    pub model: QuintritModel,
    pub tokenizer: QuintritTokenizer,
    pub kv_cache: KVCache,
    pub sampler: Sampler,
    pub num_threads: usize,
    pub active_kernel: TernaryKernelType,
    pub scratchpad: crate::scratchpad::InferenceScratchpad,
    /// Buffers of the batched prompt pass on the CPU (empty until it runs).
    batch_scratch: crate::batch::BatchScratch,
    /// Tokens whose keys and values [`InferenceEngine::generate_streaming_with_stops`] left in `kv_cache`, position by
    /// position.
    cached_tokens: Vec<u32>,
    /// [`KVCache::reset_count`] at the time `cached_tokens` was recorded; a different value means that someone else
    /// has reset the cache since.
    cached_reset_count: u64,
    /// Statistics of the last [`InferenceEngine::generate_streaming_with_stops`] call.
    last_generation: GenerationStats,
    /// 1-layer KV cache for the CPU MTP / NextN draft head (`None` when the model has no MTP head or runs on the GPU).
    mtp_kv_cache: Option<KVCache>,
    /// Number of speculative tokens drafted per MTP round (0 disables MTP speculative decoding; default 3 when present).
    mtp_draft_tokens: usize,
    /// Speculative decoding telemetry of the last generation call.
    last_mtp_stats: MtpStats,
    /// The decoder on the GPU, when the model was loaded with [`InferenceEngine::load_from_gguf_on_gpu`]; `kv_cache` is then only the bookkeeping of the
    /// positions (the keys and values live on the device).
    #[cfg(feature = "cuda")]
    gpu: Option<crate::gpu::GpuDecoder>,
    /// The weights on the GPU (shared by the sessions of a host that manages its own, such as the C API).
    #[cfg(feature = "cuda")]
    gpu_model: Option<std::sync::Arc<crate::gpu::GpuModel>>,
    /// The token embedding of a hybrid model on the GPU, kept on the host (a row per token is dequantized and sent to the device).
    #[cfg(feature = "cuda")]
    gpu_embedding: Option<crate::hybrid::HostEmbedding>,
}

/// Token counts and timings of one [`InferenceEngine::generate_streaming_with_stops`] call.
///
/// The callback of that call receives pieces of text, not tokens: a token that ends inside a multi-byte character
/// yields no piece of its own, so counting callback calls does not count tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenerationStats {
    /// Tokens of the prompt, BOS included.
    pub prompt_tokens: usize,
    /// Prompt tokens taken from the KV cache of the previous call instead of being computed.
    pub reused_prompt_tokens: usize,
    /// Tokens sampled by the model, without the end-of-sequence token; the token that completed a stop sequence counts.
    pub generated_tokens: usize,
    /// Time spent on the prompt tokens that were computed, in milliseconds.
    pub prompt_ms: f64,
    /// Time from the end of the prompt to the end of the call (sampling, forward passes, decoding and the callback),
    /// in milliseconds.
    pub generation_ms: f64,
}

/// Multi-Token Prediction (MTP) speculative decoding statistics of the last generation call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Number of speculative verify rounds executed.
    pub rounds: usize,
    /// Total draft tokens proposed by the MTP head.
    pub drafted_tokens: usize,
    /// Total draft tokens accepted by the trunk model.
    pub accepted_tokens: usize,
}

impl MtpStats {
    /// Acceptance rate (`accepted_tokens / drafted_tokens`), or `0.0` when no draft tokens were proposed.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_tokens as f64
        }
    }
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced its end-of-sequence or end-of-turn token.
    EndOfSequence,
    /// A stop sequence appeared in the text.
    StopSequence,
    /// The requested number of tokens has been generated.
    MaxTokens,
    /// The context window is full.
    ContextFull,
    /// The callback asked to stop.
    Cancelled,
}

/// Result of [`InferenceEngine::generate_cancellable`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationOutcome {
    /// The generated text, exactly as handed to the callback.
    pub text: String,
    /// Why the generation ended.
    pub finish_reason: FinishReason,
    /// Token counts and timings, as [`InferenceEngine::last_generation_stats`] returns them afterwards.
    pub stats: GenerationStats,
}

impl InferenceEngine {
    /// Loads a model from an official GGUF quantized file and dynamically transcodes
    /// ternary weights into 1.60 bpw Velurex format in RAM.
    pub fn load_from_gguf<P: AsRef<Path>>(
        path: P,
        num_threads: usize,
        force_kernel: Option<TernaryKernelType>,
    ) -> Result<Self, String> {
        let path_ref = path.as_ref();
        progress!("==> Loading GGUF model: {}", path_ref.display());
        let gguf = GgufFile::open(path_ref).map_err(|e| e.to_string())?;
        Self::load_from_parsed_gguf(&gguf, num_threads, force_kernel, Some(&path_ref.to_string_lossy()))
    }

    /// Loads a model from an already parsed/memory-mapped GGUF structure.
    pub fn load_from_parsed_gguf(
        gguf: &GgufFile,
        num_threads: usize,
        force_kernel: Option<TernaryKernelType>,
        model_name_hint: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_impl(gguf, num_threads, force_kernel, model_name_hint, None)
    }

    /// Loads a model from a GGUF file onto NVIDIA GPU `ordinal` (feature `cuda`) in [`crate::GpuMode::Fast`] (default).
    /// `context` bounds the context window (default [`crate::gpu::DEFAULT_GPU_CONTEXT`], at most 7936 positions).
    /// Models the GPU decoder does not support return an error that says why.
    #[cfg(feature = "cuda")]
    pub fn load_from_gguf_on_gpu<P: AsRef<Path>>(path: P, ordinal: usize, context: Option<usize>) -> Result<Self, String> {
        Self::load_from_gguf_on_gpu_with_mode(path, ordinal, context, crate::GpuMode::Fast)
    }

    /// [`InferenceEngine::load_from_gguf_on_gpu`] with an explicit [`crate::GpuMode`].
    #[cfg(feature = "cuda")]
    pub fn load_from_gguf_on_gpu_with_mode<P: AsRef<Path>>(
        path: P,
        ordinal: usize,
        context: Option<usize>,
        mode: crate::GpuMode,
    ) -> Result<Self, String> {
        let path_ref = path.as_ref();
        progress!("==> Loading GGUF model for the GPU ({mode:?}): {}", path_ref.display());
        let gguf = GgufFile::open(path_ref).map_err(|e| e.to_string())?;
        Self::load_impl(&gguf, 1, None, Some(&path_ref.to_string_lossy()), Some((ordinal, context, true, mode)))
    }

    /// [`InferenceEngine::load_from_gguf_on_gpu`] for an already parsed GGUF structure in [`crate::GpuMode::Fast`].
    #[cfg(feature = "cuda")]
    pub fn load_from_parsed_gguf_on_gpu(gguf: &GgufFile, ordinal: usize, context: Option<usize>, model_name_hint: Option<&str>) -> Result<Self, String> {
        Self::load_from_parsed_gguf_on_gpu_with_mode(gguf, ordinal, context, model_name_hint, crate::GpuMode::Fast)
    }

    /// [`InferenceEngine::load_from_parsed_gguf_on_gpu`] with an explicit [`crate::GpuMode`].
    #[cfg(feature = "cuda")]
    pub fn load_from_parsed_gguf_on_gpu_with_mode(
        gguf: &GgufFile,
        ordinal: usize,
        context: Option<usize>,
        model_name_hint: Option<&str>,
        mode: crate::GpuMode,
    ) -> Result<Self, String> {
        Self::load_impl(gguf, 1, None, model_name_hint, Some((ordinal, context, true, mode)))
    }

    /// Loads only the weights onto the GPU in [`crate::GpuMode::Fast`]: the engine has the tokenizer and the model description (and the embedding table)
    /// but no session, so [`InferenceEngine::forward_token`] fails; the sessions are made from [`InferenceEngine::gpu_model`] by the host (the C API does).
    #[cfg(feature = "cuda")]
    pub fn load_gpu_model_from_parsed_gguf(gguf: &GgufFile, ordinal: usize, context: Option<usize>, model_name_hint: Option<&str>) -> Result<Self, String> {
        Self::load_gpu_model_from_parsed_gguf_with_mode(gguf, ordinal, context, model_name_hint, crate::GpuMode::Fast)
    }

    /// [`InferenceEngine::load_gpu_model_from_parsed_gguf`] with an explicit [`crate::GpuMode`].
    #[cfg(feature = "cuda")]
    pub fn load_gpu_model_from_parsed_gguf_with_mode(
        gguf: &GgufFile,
        ordinal: usize,
        context: Option<usize>,
        model_name_hint: Option<&str>,
        mode: crate::GpuMode,
    ) -> Result<Self, String> {
        Self::load_impl(gguf, 1, None, model_name_hint, Some((ordinal, context, false, mode)))
    }

    /// GPU execution mode if the model runs on a GPU, or `None` on the CPU.
    pub fn gpu_mode(&self) -> Option<crate::GpuMode> {
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.gpu_model {
            return Some(g.mode());
        }
        None
    }

    /// The weights on the GPU, if the model was loaded there.
    #[cfg(feature = "cuda")]
    pub fn gpu_model(&self) -> Option<&std::sync::Arc<crate::gpu::GpuModel>> {
        self.gpu_model.as_ref()
    }

    /// Times the device work of one decode token on the GPU at a context of `context` tokens (feature `cuda`): the positions before it are filled with a
    /// fixed pseudo-random token sequence, then the token's CUDA graph is replayed `blocks` x `iterations` times. Returns the milliseconds per token of
    /// every block. Weights are far larger than the L2 cache, so every replay streams them from device memory, as in generation.
    #[cfg(feature = "cuda")]
    pub fn time_gpu_decode(&mut self, context: usize, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        if self.gpu.is_none() {
            return Err("the model is not on the GPU".into());
        }
        if context == 0 || context > self.kv_cache.max_seq_len() {
            return Err(format!("context must be 1..={}", self.kv_cache.max_seq_len()));
        }
        let vocab = self.model.config.vocab_size;
        let mut logits = vec![0f32; vocab];
        self.kv_cache.reset();
        for pos in 0..context - 1 {
            let token = ((pos * 7919 + 13) % vocab) as u32;
            self.forward_token(token, pos, &mut logits)?;
        }
        let hidden = self.model.config.hidden_size;
        let token = (((context - 1) * 7919 + 13) % vocab) as usize;
        let gpu = self.gpu.as_mut().expect("checked above");
        if let Some(emb) = &self.gpu_embedding {
            let mut row = vec![0f32; hidden];
            emb.embed(token, &mut row);
            return gpu.time_token_f32(&row, context - 1, blocks, iterations);
        }
        let gemma_scale = (self.model.config.architecture == ModelArchitecture::Gemma3).then(|| (hidden as f32).sqrt());
        if self.model.embedding_layer.is_some() || self.model.emb_hadamard.is_some() || gemma_scale.is_some() {
            let mut row = vec![0f32; hidden];
            self.model.embed_row_f32(token as u32, &mut row);
            if let Some(s) = gemma_scale {
                for v in &mut row {
                    *v *= s;
                }
            }
            return gpu.time_token_f32(&row, context - 1, blocks, iterations);
        }
        let row = self.model.token_embeddings[token * hidden..(token + 1) * hidden].to_vec();
        gpu.time_token(&row, context - 1, blocks, iterations)
    }

    /// Name of the GPU the model runs on, or `None` for a model on the CPU.
    pub fn gpu_device_name(&self) -> Option<String> {
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.gpu_model {
            return Some(g.device_name().to_string());
        }
        None
    }

    /// One forward pass of `token_id` at position `pos` on the CPU or the GPU, writing the logits of the next token. The positions before `pos` must
    /// have been computed (in order) or still be in the cache; the generation methods do this themselves.
    pub fn forward_token(&mut self, token_id: u32, pos: usize, logits: &mut [f32]) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_none() && self.gpu_model.is_some() {
            return Err("the model was loaded onto the GPU without a session; create a session from `gpu_model()`".to_string());
        }
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_mut() {
            let hidden = self.model.config.hidden_size;
            let gemma_scale = (self.model.config.architecture == ModelArchitecture::Gemma3).then(|| (hidden as f32).sqrt());
            if let Some(emb) = &self.gpu_embedding {
                if token_id as usize >= self.model.config.vocab_size {
                    return Err(format!("token {token_id} is outside the vocabulary"));
                }
                emb.embed(token_id as usize, &mut self.scratchpad.x[..hidden]);
                if let Some(s) = gemma_scale {
                    for v in &mut self.scratchpad.x[..hidden] {
                        *v *= s;
                    }
                }
                gpu.forward_f32(&self.scratchpad.x[..hidden], pos, logits)?;
            } else if self.model.embedding_layer.is_some() || self.model.emb_hadamard.is_some() || gemma_scale.is_some() {
                if token_id as usize >= self.model.config.vocab_size {
                    return Err(format!("token {token_id} is outside the vocabulary"));
                }
                self.model.embed_row_f32(token_id, &mut self.scratchpad.x[..hidden]);
                if let Some(s) = gemma_scale {
                    for v in &mut self.scratchpad.x[..hidden] {
                        *v *= s;
                    }
                }
                gpu.forward_f32(&self.scratchpad.x[..hidden], pos, logits)?;
            } else {
                let off = token_id as usize * hidden;
                gpu.forward(&self.model.token_embeddings[off..off + hidden], pos, logits)?;
            }
            self.kv_cache.mark_position(pos);
            return Ok(());
        }
        self.model.forward_token_with_scratchpad(token_id, pos, &mut self.kv_cache, &mut self.scratchpad, logits);
        Ok(())
    }

    /// Advances the cache by one prompt position whose logits nobody reads (every prompt token except the last one).
    ///
    /// The final norm and the vocabulary projection are skipped (on the GPU a second CUDA graph without them runs), which leaves the cache
    /// bit-identical to the one [`InferenceEngine::forward_token`] writes.
    pub fn prefill_token(&mut self, token_id: u32, pos: usize) -> Result<(), String> {
        if token_id as usize >= self.model.config.vocab_size {
            return Err(format!("token {token_id} is outside the vocabulary"));
        }
        #[cfg(feature = "cuda")]
        if self.gpu.is_none() && self.gpu_model.is_some() {
            return Err("the model was loaded onto the GPU without a session; create a session from `gpu_model()`".to_string());
        }
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_mut() {
            let hidden = self.model.config.hidden_size;
            let gemma_scale = (self.model.config.architecture == ModelArchitecture::Gemma3).then(|| (hidden as f32).sqrt());
            if let Some(emb) = &self.gpu_embedding {
                emb.embed(token_id as usize, &mut self.scratchpad.x[..hidden]);
                if let Some(s) = gemma_scale {
                    for v in &mut self.scratchpad.x[..hidden] {
                        *v *= s;
                    }
                }
                gpu.prefill_f32(&self.scratchpad.x[..hidden], pos)?;
            } else if self.model.embedding_layer.is_some() || self.model.emb_hadamard.is_some() || gemma_scale.is_some() {
                self.model.embed_row_f32(token_id, &mut self.scratchpad.x[..hidden]);
                if let Some(s) = gemma_scale {
                    for v in &mut self.scratchpad.x[..hidden] {
                        *v *= s;
                    }
                }
                gpu.prefill_f32(&self.scratchpad.x[..hidden], pos)?;
            } else {
                let off = token_id as usize * hidden;
                gpu.prefill(&self.model.token_embeddings[off..off + hidden], pos)?;
            }
            self.kv_cache.mark_position(pos);
            return Ok(());
        }
        self.model.prefill_token_with_scratchpad(token_id, pos, &mut self.kv_cache, &mut self.scratchpad);
        Ok(())
    }

    /// True when the prompt of this engine is ingested in chunks through all layers together
    /// ([`InferenceEngine::prefill_tokens`]): on the GPU, every model whose projections the batched kernels cover; on the
    /// CPU, a dense model on a CPU with a vectorized batched kernel (AVX-512 VNNI, or NEON with the dot product;
    /// [`QuintritModel::batched_prefill_supported`]). Else the prompt is fed token by token.
    pub fn batched_prefill(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            if let Some(gpu) = self.gpu.as_ref() {
                return gpu.batched_prefill_supported();
            }
            if self.gpu_model.is_some() {
                return false;
            }
        }
        self.model.batched_prefill_supported()
    }

    /// The number of prompt tokens that the batched prompt pass takes through the layers together: a chunk of the GPU or
    /// CPU pass ([`InferenceEngine::batched_prefill`]), else 1. A host that checks for cancellation between the steps of
    /// a prompt hands [`InferenceEngine::prefill_tokens`] slices of this length.
    pub fn prefill_step_len(&self) -> usize {
        if !self.batched_prefill() {
            return 1;
        }
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_ref() {
            return gpu.prefill_chunk_len();
        }
        crate::batch::CPU_PREFILL_CHUNK
    }

    /// The tokens that go through the layers together in the batched prompt pass on the GPU, once it has run
    /// ([`crate::gpu::GpuSession::prefill_piece_tokens`]): fewer than a chunk, or `None`, when the device was short of memory.
    #[cfg(feature = "cuda")]
    pub fn prefill_piece_tokens(&self) -> Option<usize> {
        self.gpu.as_ref().and_then(|gpu| gpu.prefill_piece_tokens())
    }

    /// Advances the cache by the prompt positions `first_pos..first_pos + tokens.len()` whose logits nobody reads. It leaves the cache bit-identical to
    /// the one [`InferenceEngine::prefill_token`] writes for each token in turn, but where the engine has a batched prompt pass
    /// ([`InferenceEngine::batched_prefill`]) the tokens go through all layers in chunks, which is several times faster for a long prompt.
    pub fn prefill_tokens(&mut self, tokens: &[u32], first_pos: usize) -> Result<(), String> {
        #[allow(unused_mut)]
        let mut done = 0;
        #[cfg(feature = "cuda")]
        let batched = self.batched_prefill();
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_mut() {
            if tokens.len() >= MIN_BATCHED_PREFILL && batched {
                let hidden = self.model.config.hidden_size;
                if let Some(&token_id) = tokens.iter().find(|&&t| t as usize >= self.model.config.vocab_size) {
                    return Err(format!("token {token_id} is outside the vocabulary"));
                }
                let gemma_scale = (self.model.config.architecture == ModelArchitecture::Gemma3).then(|| (hidden as f32).sqrt());
                // A hybrid model computes its embedding rows and a quantized/BF16 embedding model (or Gemma3, which scales
                // embeddings by sqrt(hidden_size)) dequantizes them on the host (F32); F16 embeddings pass raw half-precision rows directly.
                let host_f32_emb = self.model.embedding_layer.is_some() || self.model.emb_hadamard.is_some() || gemma_scale.is_some();
                let (mut rows, mut rows_f32): (Vec<u16>, Vec<f32>) = (Vec::new(), Vec::new());
                for chunk in tokens.chunks(gpu.prefill_chunk_len()) {
                    if let Some(emb) = &self.gpu_embedding {
                        rows_f32.resize(chunk.len() * hidden, 0.0);
                        for (row, &token_id) in rows_f32.chunks_exact_mut(hidden).zip(chunk) {
                            emb.embed(token_id as usize, row);
                            if let Some(s) = gemma_scale {
                                for v in row.iter_mut() {
                                    *v *= s;
                                }
                            }
                        }
                        gpu.prefill_chunk_f32(&rows_f32, first_pos + done)?;
                    } else if host_f32_emb {
                        rows_f32.resize(chunk.len() * hidden, 0.0);
                        for (row, &token_id) in rows_f32.chunks_exact_mut(hidden).zip(chunk) {
                            self.model.embed_row_f32(token_id, row);
                            if let Some(s) = gemma_scale {
                                for v in row.iter_mut() {
                                    *v *= s;
                                }
                            }
                        }
                        gpu.prefill_chunk_f32(&rows_f32, first_pos + done)?;
                    } else {
                        rows.clear();
                        for &token_id in chunk {
                            let off = token_id as usize * hidden;
                            rows.extend_from_slice(&self.model.token_embeddings[off..off + hidden]);
                        }
                        gpu.prefill_chunk(&rows, first_pos + done)?;
                    }
                    done += chunk.len();
                    self.kv_cache.mark_position(first_pos + done - 1);
                }
            }
        }
        if done == 0 {
            done = self.prefill_on_cpu_batched(tokens, first_pos)?;
        }
        for (i, &token_id) in tokens.iter().enumerate().skip(done) {
            self.prefill_token(token_id, first_pos + i)?;
        }
        Ok(())
    }

    /// Like [`InferenceEngine::prefill_tokens`], but on the final transformer layer computes only K and V.
    /// Intended for `PoolingType::Last` embedding extraction where only the final token's hidden state is read.
    pub fn prefill_tokens_kv_only_last_layer(&mut self, tokens: &[u32], first_pos: usize) -> Result<(), String> {
        if tokens.len() >= MIN_BATCHED_PREFILL && self.batched_prefill() {
            self.model.prefill_batch_kv_only_last_layer(tokens, first_pos, &mut self.kv_cache, &mut self.batch_scratch);
            return Ok(());
        }
        self.prefill_tokens(tokens, first_pos)
    }

    /// Runs the batched prompt pass of the CPU over the tokens it takes (all of them, or all but a last chunk of one
    /// token) and returns their number; 0 when the engine has no CPU pass for the model or the prompt is too short.
    fn prefill_on_cpu_batched(&mut self, tokens: &[u32], first_pos: usize) -> Result<usize, String> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() || self.gpu_model.is_some() {
            return Ok(0);
        }
        if tokens.len() < MIN_BATCHED_PREFILL || !self.batched_prefill() {
            return Ok(0);
        }
        if let Some(&token_id) = tokens.iter().find(|&&t| t as usize >= self.model.config.vocab_size) {
            return Err(format!("token {token_id} is outside the vocabulary"));
        }
        let context = self.kv_cache.max_seq_len();
        if first_pos + tokens.len() > context {
            return Err(format!("positions {first_pos}..{} are outside the context window of {context} positions", first_pos + tokens.len()));
        }
        let n = crate::batch::batched_len(tokens.len());
        self.model.prefill_batch(&tokens[..n], first_pos, &mut self.kv_cache, &mut self.batch_scratch);
        Ok(n)
    }

    /// Ingests `tokens` at the positions `first_pos..` and leaves the logits of the last one in `logits`. Only the last token pays for the
    /// vocabulary projection. `tokens` must not be empty.
    fn ingest_prompt(&mut self, tokens: &[u32], first_pos: usize, logits: &mut [f32]) -> Result<(), String> {
        let (last, head) = tokens.split_last().ok_or_else(|| "the prompt has no tokens".to_string())?;
        self.prefill_tokens(head, first_pos)?;
        self.forward_token(*last, first_pos + head.len(), logits)
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn load_impl(
        gguf: &GgufFile,
        num_threads: usize,
        force_kernel: Option<TernaryKernelType>,
        model_name_hint: Option<&str>,
        gpu_target: Option<(usize, Option<usize>, bool, crate::GpuMode)>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        #[cfg(feature = "cuda")]
        let mut gpu: Option<crate::gpu::GpuDecoder> = None;
        #[cfg(feature = "cuda")]
        let mut gpu_model: Option<std::sync::Arc<crate::gpu::GpuModel>> = None;
        #[cfg(feature = "cuda")]
        let mut gpu_embedding: Option<crate::hybrid::HostEmbedding> = None;

        // 1. Detect architecture & hyperparameters from GGUF metadata, and reject a damaged or foreign file (absurd
        //    hyper-parameters, missing or wrongly sized tensors) before anything is indexed or allocated.
        let mut config = crate::validate::validate_gguf_model(gguf)?;
        if let Some(hint) = model_name_hint {
            if hint.to_ascii_lowercase().contains("falcon") {
                config.architecture = ModelArchitecture::Falcon3;
            }
        }

        let target_kernel = force_kernel.unwrap_or(TernaryKernelType::QuintritLut);
        progress!("    [{:.2?}] configuration validated", t0.elapsed());

        progress!(
            "    Arch: {:?} | Layers: {} | Hidden: {} | FFN: {} | GQA: {}:{} | Kernel: {:?}",
            config.architecture,
            config.num_hidden_layers,
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            target_kernel
        );

        // 2. Load Tokenizer directly from GGUF metadata (BPE or SentencePiece)
        progress!("==> Initializing tokenizer from model metadata...");
        let tokenizer = QuintritTokenizer::from_gguf(gguf, config.bos_token_id, config.eos_token_id)?;
        progress!("    [{:.2?}] tokenizer ready", t0.elapsed());

        let gpu_branch = gpu_target;
        let (model, kv_cache) = if let Some((ordinal, limit, with_session, mode)) = gpu_branch {
            #[cfg(feature = "cuda")]
            {
                progress!("==> Loading the model onto the GPU ({mode:?})...");
                let weights = std::sync::Arc::new(crate::gpu::GpuModel::load_with_mode(gguf, &config, ordinal, limit, mode)?);
                progress!("    [{:.2?}] weights on {}", t0.elapsed(), weights.device_name());
                // A block-scaled embedding stays on the host and is dequantized row by row, as the CPU path does; an F16 one is kept as it is.
                let hybrid_gpu = matches!(
                    config.architecture,
                    ModelArchitecture::Qwen35
                        | ModelArchitecture::Qwen35Moe
                        | ModelArchitecture::Qwen3Next
                        | ModelArchitecture::NemotronHMoe
                        | ModelArchitecture::NemoChonk
                        | ModelArchitecture::Udream
                );
                let (token_embeddings, embedding_layer) = if hybrid_gpu {
                    gpu_embedding = Some(if let Some(embedding) = weights.nemochonk_embedding() {
                        embedding
                    } else if let Some(embedding) = weights.udream_embedding() {
                        embedding
                    } else if let Some(embedding) = weights.qwen3next_embedding() {
                        embedding
                    } else if config.architecture == ModelArchitecture::Qwen35 {
                        crate::hybrid::load_qwen35_embedding(gguf, &config, num_threads)?
                    } else {
                        crate::hybrid::load_nemotron_embedding(gguf, &config, num_threads)?
                    });
                    (Vec::new(), None)
                } else {
                    match gguf.tensors.get("token_embd.weight").map(|t| t.tensor_type) {
                        Some(quintrit_format::GGML_TYPE_F16) => {
                            let table = gguf
                                .get_tensor_f16("token_embd.weight")
                                .ok_or_else(|| "Missing token_embd.weight tensor".to_string())?
                                .to_vec();
                            (table, None)
                        }
                        Some(
                            quintrit_format::GGML_TYPE_Q2_0
                            | quintrit_format::GGML_TYPE_PTQ1_0
                            | quintrit_format::GGML_TYPE_Q8_0
                            | quintrit_format::GGML_TYPE_Q4_0
                            | quintrit_format::GGML_TYPE_Q4_1
                            | quintrit_format::GGML_TYPE_Q4_K
                            | quintrit_format::GGML_TYPE_Q5_K
                            | quintrit_format::GGML_TYPE_Q6_K
                            | quintrit_format::GGML_TYPE_BF16,
                        ) => {
                            let layer = load_projection(gguf, "token_embd.weight", config.vocab_size, config.hidden_size, target_kernel, num_threads)?;
                            (Vec::new(), Some(layer))
                        }
                        Some(other) => return Err(format!("token_embd.weight has unsupported tensor type {other}")),
                        None => return Err("Missing token_embd.weight tensor".to_string()),
                    }
                };
                let output_norm = gguf
                    .get_tensor_f32_cast("output_norm.weight")
                    .ok_or_else(|| "Missing output_norm.weight tensor".to_string())?;
                // The cache of the engine is a placeholder (the keys and values live on the device); a hybrid model has a recurrent state, which a placeholder entry
                // announces so that a prompt is reused only when it continues the cached sequence.
                let kv = if hybrid_gpu { KVCache::try_new_hybrid(1, weights.max_context(), 1, 2, &[(1, 1)])? } else { KVCache::try_new(1, weights.max_context(), 1, 2)? };
                let hadamard_spec = if hybrid_gpu { None } else { crate::hybrid::HadamardSpec::from_gguf(gguf)? };
                let emb_hadamard = match &hadamard_spec {
                    Some(spec) if spec.inverse.contains_key("token_embd.weight") => Some(spec.transform_for(config.hidden_size)?),
                    _ => None,
                };
                let model = QuintritModel {
                    config: config.clone(),
                    token_embeddings,
                    blocks: Vec::new(),
                    output_norm,
                    lm_head: None,
                    lm_head_f16: None,
                    embedding_layer,
                    emb_hadamard,
                    lm_head_hadamard: None,
                    hybrid: None,
                };
                if with_session {
                    gpu = Some(crate::gpu::GpuDecoder::from_model(&weights)?);
                }
                gpu_model = Some(weights);
                (model, kv)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (ordinal, limit, with_session, mode);
                return Err("this build has no GPU support (feature `cuda`)".to_string());
            }
        } else if matches!(
            config.architecture,
            ModelArchitecture::Qwen35
                | ModelArchitecture::Qwen35Moe
                | ModelArchitecture::Qwen3Next
                | ModelArchitecture::NemotronHMoe
                | ModelArchitecture::NemoChonk
                | ModelArchitecture::Udream
        ) {
            progress!("==> Loading hybrid layers ({:?})...", config.architecture);
            let output_norm = gguf
                .get_tensor_f32_cast("output_norm.weight")
                .ok_or_else(|| "Missing output_norm.weight tensor".to_string())?;
            let (hybrid, kv) = if config.architecture == ModelArchitecture::NemoChonk {
                crate::hybrid::nemochonk::load(gguf, &config, num_threads)?
            } else if config.architecture == ModelArchitecture::Udream {
                crate::hybrid::udream::load(gguf, &config, num_threads)?
            } else if matches!(
                config.architecture,
                ModelArchitecture::Qwen3Next | ModelArchitecture::Qwen35Moe
            ) {
                crate::hybrid::qwen3next::load(gguf, &config, num_threads)?
            } else if config.architecture == ModelArchitecture::Qwen35 {
                crate::hybrid::load_qwen35(gguf, &config, num_threads)?
            } else {
                crate::hybrid::load_nemotron_h_moe(gguf, &config, num_threads)?
            };
            let model = QuintritModel {
                config: config.clone(),
                token_embeddings: Vec::new(),
                blocks: Vec::new(),
                output_norm,
                lm_head: None,
                lm_head_f16: None,
                embedding_layer: None,
                emb_hadamard: None,
                lm_head_hadamard: None,
                hybrid: Some(hybrid),
            };
            (model, kv)
        } else {
            // 3. Load Token Embeddings (F16, or quantized / BF16 layer whose rows are dequantized per token)
            progress!("==> Loading token embeddings...");
            let (token_embeddings, embedding_layer) = match gguf.tensors.get("token_embd.weight").map(|t| t.tensor_type) {
                Some(quintrit_format::GGML_TYPE_F16) => (
                    gguf.get_tensor_f16("token_embd.weight")
                        .ok_or_else(|| "Missing token_embd.weight tensor".to_string())?
                        .to_vec(),
                    None,
                ),
                Some(
                    quintrit_format::GGML_TYPE_Q2_0
                    | quintrit_format::GGML_TYPE_PTQ1_0
                    | quintrit_format::GGML_TYPE_Q8_0
                    | quintrit_format::GGML_TYPE_Q4_0
                    | quintrit_format::GGML_TYPE_Q4_1
                    | quintrit_format::GGML_TYPE_Q4_K
                    | quintrit_format::GGML_TYPE_Q5_K
                    | quintrit_format::GGML_TYPE_Q6_K
                    | quintrit_format::GGML_TYPE_BF16,
                ) => (
                    Vec::new(),
                    Some(load_projection(gguf, "token_embd.weight", config.vocab_size, config.hidden_size, target_kernel, num_threads)?),
                ),
                Some(other) => return Err(format!("token_embd.weight has unsupported tensor type {other}")),
                None => return Err("Missing token_embd.weight tensor".to_string()),
            };

            progress!("    [{:.2?}] token embeddings loaded", t0.elapsed());

            // 4. Load Output RMSNorm
            progress!("==> Loading output RMSNorm...");
            let output_norm = gguf
                .get_tensor_f32_cast("output_norm.weight")
                .ok_or_else(|| "Missing output_norm.weight tensor".to_string())?;

            // 5. Load and Transcode Transformer Blocks into host RAM
            progress!(
                "==> Loading & Transcoding {} decoder layers into RAM (Kernel: {:?}, Threads: {})...",
                config.num_hidden_layers, target_kernel, num_threads
            );
            let mut blocks = Vec::with_capacity(config.num_hidden_layers);
            let q_dim = config.num_attention_heads * config.head_dim;
            let kv_dim = config.num_key_value_heads * config.head_dim;

            let hadamard_spec = crate::hybrid::HadamardSpec::from_gguf(gguf)?;
            let hadamard_for = |name: &str, width: usize| -> Result<Option<crate::hybrid::Hadamard>, String> {
                match &hadamard_spec {
                    Some(spec) if spec.weights.contains_key(name) => Ok(Some(spec.transform_for(width)?)),
                    _ => Ok(None),
                }
            };
            let emb_hadamard = match &hadamard_spec {
                Some(spec) if spec.inverse.contains_key("token_embd.weight") => Some(spec.transform_for(config.hidden_size)?),
                _ => None,
            };

            let per_block_tq = has_per_block_tq(gguf);
            for l in 0..config.num_hidden_layers {
                let norm = |name: &str| -> Result<Vec<f32>, String> {
                    gguf.get_tensor_f32_cast(&format!("blk.{l}.{name}.weight"))
                        .ok_or_else(|| format!("Missing blk.{l}.{name}.weight"))
                };
                let opt_tensor = |suffix: &str, expected_len: usize| -> Result<Option<Vec<f32>>, String> {
                    let tname = format!("blk.{l}.{suffix}");
                    if !gguf.tensors.contains_key(&tname) {
                        return Ok(None);
                    }
                    let v = gguf
                        .get_tensor_f32_cast(&tname)
                        .ok_or_else(|| format!("Unsupported type or invalid data for '{tname}'"))?;
                    if v.len() != expected_len {
                        return Err(format!("tensor '{tname}' has {} elements, expected {expected_len}", v.len()));
                    }
                    Ok(Some(v))
                };
                let attn_norm = norm("attn_norm")?;
                let ffn_norm = norm("ffn_norm")?;
                let attn_sub_norm = opt_tensor("attn_sub_norm.weight", q_dim)?;
                let ffn_sub_norm = opt_tensor("ffn_sub_norm.weight", config.intermediate_size)?;

                let proj = |name: &str, rows: usize, cols: usize| {
                    load_projection_with_tq_mode(
                        gguf,
                        &format!("blk.{l}.{name}.weight"),
                        rows,
                        cols,
                        target_kernel,
                        num_threads,
                        per_block_tq,
                    )
                };
                let q_proj = proj("attn_q", q_dim, config.hidden_size)?;
                let k_proj = proj("attn_k", kv_dim, config.hidden_size)?;
                let v_proj = proj("attn_v", kv_dim, config.hidden_size)?;
                let o_proj = proj("attn_output", config.hidden_size, q_dim)?;
                let gate_proj = proj("ffn_gate", config.intermediate_size, config.hidden_size)?;
                let up_proj = proj("ffn_up", config.intermediate_size, config.hidden_size)?;
                let down_proj = proj("ffn_down", config.hidden_size, config.intermediate_size)?;

                let q_bias = opt_tensor("attn_q.bias", q_dim)?;
                let k_bias = opt_tensor("attn_k.bias", kv_dim)?;
                let v_bias = opt_tensor("attn_v.bias", kv_dim)?;
                let o_bias = opt_tensor("attn_output.bias", config.hidden_size)?;

                let q_norm_in = opt_tensor("attn_q_norm_in.weight", config.hidden_size)?;
                let k_norm_in = opt_tensor("attn_k_norm_in.weight", config.hidden_size)?;
                let v_norm_in = opt_tensor("attn_v_norm_in.weight", config.hidden_size)?;
                let o_norm_in = opt_tensor("attn_output_norm_in.weight", q_dim)?;
                let ffn_gate_norm_in = opt_tensor("ffn_gate_norm_in.weight", config.hidden_size)?;
                let ffn_up_norm_in = opt_tensor("ffn_up_norm_in.weight", config.hidden_size)?;
                let ffn_down_norm_in = opt_tensor("ffn_down_norm_in.weight", config.intermediate_size)?;
                let post_attention_norm = opt_tensor("post_attention_norm.weight", config.hidden_size)?;
                let post_ffw_norm = opt_tensor("post_ffw_norm.weight", config.hidden_size)?;

                let q_had = hadamard_for(&format!("blk.{l}.attn_q.weight"), config.hidden_size)?;
                let k_had = hadamard_for(&format!("blk.{l}.attn_k.weight"), config.hidden_size)?;
                let v_had = hadamard_for(&format!("blk.{l}.attn_v.weight"), config.hidden_size)?;
                if q_had.is_some() != k_had.is_some() || q_had.is_some() != v_had.is_some() {
                    return Err(format!("blk.{l}: attn_q, attn_k, and attn_v have inconsistent Hadamard transforms"));
                }
                let o_had = hadamard_for(&format!("blk.{l}.attn_output.weight"), q_dim)?;
                let gate_had = hadamard_for(&format!("blk.{l}.ffn_gate.weight"), config.hidden_size)?;
                let up_had = hadamard_for(&format!("blk.{l}.ffn_up.weight"), config.hidden_size)?;
                if gate_had.is_some() != up_had.is_some() {
                    return Err(format!("blk.{l}: ffn_gate and ffn_up have inconsistent Hadamard transforms"));
                }
                let down_had = hadamard_for(&format!("blk.{l}.ffn_down.weight"), config.intermediate_size)?;

                let mut attn_block = AttentionBlock::new(q_proj, k_proj, v_proj, o_proj, attn_sub_norm, &config)
                    .with_biases(q_bias, k_bias, v_bias, o_bias)
                    .with_norm_in(q_norm_in, k_norm_in, v_norm_in, o_norm_in)
                    .with_hadamard(q_had, o_had)
                    .with_rope(config.layer_rope(l))
                    .with_sliding_window(config.layer_sliding_window(l));
                if config.qk_norm {
                    attn_block = attn_block.with_qk_norm(norm("attn_q_norm")?, norm("attn_k_norm")?);
                }

                blocks.push(TransformerBlock {
                    attn_norm,
                    attn: attn_block,
                    ffn_norm,
                    gate_proj,
                    up_proj,
                    ffn_sub_norm,
                    ffn_gate_norm_in,
                    ffn_up_norm_in,
                    ffn_down_norm_in,
                    post_attention_norm,
                    post_ffw_norm,
                    ffn_gu_hadamard: gate_had,
                    ffn_down_hadamard: down_had,
                    down_proj,
                    hidden_act: config.hidden_act,
                    rms_norm_eps: config.rms_norm_eps,
                    hidden_size: config.hidden_size,
                    intermediate_size: config.intermediate_size,
                });
            }

            progress!("    [{:.2?}] decoder layers transcoded", t0.elapsed());

            // The output head: an F16 table, a quantized/BF16 matrix, or the token embedding (tied).
            let (lm_head, lm_head_f16) = match gguf.tensors.get("output.weight").map(|t| t.tensor_type) {
                Some(quintrit_format::GGML_TYPE_F16) => (
                    None,
                    Some(
                        gguf.get_tensor_f16("output.weight")
                            .ok_or_else(|| "Missing output.weight tensor".to_string())?
                            .to_vec(),
                    ),
                ),
                Some(
                    quintrit_format::GGML_TYPE_Q2_0
                    | quintrit_format::GGML_TYPE_PTQ1_0
                    | quintrit_format::GGML_TYPE_Q8_0
                    | quintrit_format::GGML_TYPE_Q4_0
                    | quintrit_format::GGML_TYPE_Q4_1
                    | quintrit_format::GGML_TYPE_Q4_K
                    | quintrit_format::GGML_TYPE_Q5_K
                    | quintrit_format::GGML_TYPE_Q6_K
                    | quintrit_format::GGML_TYPE_BF16
                    | quintrit_format::GGML_TYPE_I2_S
                    | quintrit_format::GGML_TYPE_I1_V
                    | quintrit_format::GGML_TYPE_I1_V_2
                    | quintrit_format::GGML_TYPE_I2_V
                    | quintrit_format::GGML_TYPE_I2_V_8
                    | quintrit_format::GGML_TYPE_TQ1_0
                    | quintrit_format::GGML_TYPE_TQ2_0,
                ) => (
                    Some(load_projection(gguf, "output.weight", config.vocab_size, config.hidden_size, target_kernel, num_threads)?),
                    None,
                ),
                Some(other) => return Err(format!("output.weight has unsupported tensor type {other}")),
                None => (embedding_layer.clone(), None),
            };

            let head_name = if gguf.tensors.contains_key("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let lm_head_hadamard = hadamard_for(head_name, config.hidden_size)?;

            let model = QuintritModel {
                config: config.clone(),
                token_embeddings,
                blocks,
                output_norm,
                lm_head,
                lm_head_f16,
                embedding_layer,
                emb_hadamard,
                lm_head_hadamard,
                hybrid: None,
            };

            progress!("    [{:.2?}] output head loaded", t0.elapsed());

            // 6. Preallocate KV-Cache
            let max_ctx = model.max_context();
            progress!("==> Preallocating KV cache for {} tokens...", max_ctx);
            let kv_cache = model.new_kv_cache(max_ctx)?;
            (model, kv_cache)
        };

        progress!("    [{:.2?}] KV cache allocated", t0.elapsed());

        // Every tensor of the file must have been used: a tensor that no loader reads is a feature this runtime does not
        // implement, and running the model without it would give wrong results.
        let mtp_prefix = (config.architecture == ModelArchitecture::Qwen35Moe
            && config.num_nextn_predict_layers > 0)
            .then(|| format!("blk.{}.", config.num_hidden_layers));
        let unread: Vec<String> = gguf
            .unread_tensors()
            .into_iter()
            .filter(|name| mtp_prefix.as_deref().is_none_or(|p| !name.starts_with(p)))
            .collect();
        if !unread.is_empty() {
            let shown: Vec<&str> = unread.iter().take(8).map(String::as_str).collect();
            return Err(format!(
                "the file has {} tensor(s) this runtime does not use: {}{}",
                unread.len(),
                shown.join(", "),
                if unread.len() > shown.len() { ", ..." } else { "" }
            ));
        }

        let sampler = Sampler::new(SamplingConfig::default());
        let scratchpad = crate::scratchpad::InferenceScratchpad::new(&config, if gpu_branch.is_some() { 1 } else { model.max_context() });
        let mtp_kv_cache = match &model.hybrid {
            Some(hy) => hy.new_mtp_kv_cache(&config, kv_cache.max_seq_len())?,
            None => None,
        };
        let has_mtp = mtp_kv_cache.is_some() || config.num_nextn_predict_layers > 0;
        let mtp_draft_tokens = if has_mtp { 3 } else { 0 };
        progress!("    [{:.2?}] scratchpad allocated", t0.elapsed());
        let load_duration = t0.elapsed();
        progress!("==> Model successfully loaded in {:.2?}", load_duration);

        Ok(Self {
            model,
            tokenizer,
            kv_cache,
            sampler,
            num_threads,
            active_kernel: target_kernel,
            scratchpad,
            batch_scratch: crate::batch::BatchScratch::default(),
            cached_tokens: Vec::new(),
            cached_reset_count: 0,
            last_generation: GenerationStats::default(),
            mtp_kv_cache,
            mtp_draft_tokens,
            last_mtp_stats: MtpStats::default(),
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "cuda")]
            gpu_model,
            #[cfg(feature = "cuda")]
            gpu_embedding,
        })
    }

    /// Whether the loaded model carries an MTP / NextN speculative draft head.
    pub fn has_mtp(&self) -> bool {
        self.model.config.num_nextn_predict_layers > 0
    }

    /// Configures how many speculative tokens the MTP head drafts per round (`0` disables speculative decoding and
    /// runs the trunk token by token). Ignored when the model has no MTP head.
    pub fn set_mtp_draft_tokens(&mut self, draft_tokens: usize) {
        self.mtp_draft_tokens = if self.has_mtp() { draft_tokens } else { 0 };
    }

    /// Active number of MTP draft tokens per speculative round (`0` when disabled or unsupported).
    pub fn mtp_draft_tokens(&self) -> usize {
        self.mtp_draft_tokens
    }

    /// MTP speculative decoding statistics of the last generation call.
    pub fn last_mtp_stats(&self) -> MtpStats {
        self.last_mtp_stats
    }

    /// Dynamically updates the thread pool parallelism across all model layers.
    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
        self.model.set_num_threads(threads);
    }

    /// Generates text autoregressively with real-time token streaming and stop sequence detection.
    ///
    /// Returns an error, before anything is computed, if the prompt does not fit into the context window (the KV cache)
    /// or contains a token outside the vocabulary. Generation ends at `max_tokens`, at an end-of-sequence token, at a
    /// stop sequence or when the context window is full. The returned text is exactly the text handed to `callback`;
    /// tokens are decoded with a [`StreamDecoder`], so a multi-byte UTF-8 character is never split.
    ///
    /// The keys and values of the previous call stay in the KV cache: if the new prompt starts with the tokens that call
    /// processed (a chat that re-sends its history, for example), only the tokens after the common prefix are computed.
    /// The result is the same as with an empty cache, because every position depends only on the tokens before it. The
    /// reuse is skipped when `kv_cache` has been reset since the previous call.
    pub fn generate_streaming_with_stops<F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        mut callback: F,
    ) -> Result<String, String> {
        self.run_generation(prompt, max_tokens, sampling, stop_sequences, false, |text| {
            if !text.is_empty() {
                callback(text);
            }
            true
        })
        .map(|outcome| outcome.text)
    }

    /// Like [`InferenceEngine::generate_streaming_with_stops`], but the callback can stop the generation, and the result
    /// says why it ended.
    ///
    /// The callback is the point at which the generation can be interrupted, so it is called all along, also when there
    /// is no text: with an empty string before each step of the prompt that has to be computed, and after each generated
    /// token with the text that token completed, which is often empty (a character that is not complete yet, or text held
    /// back because it may begin a stop sequence). A step of the prompt is a single token, or a chunk of the batched prompt
    /// pass where the engine has one ([`InferenceEngine::prefill_step_len`]; the last prompt token then takes a step of
    /// its own). A last call may hand over text that was held back until the end. Returning `false` stops the
    /// generation, which then returns the text handed over so far with [`FinishReason::Cancelled`]; the value returned
    /// from that last call is ignored. Count tokens with [`GenerationOutcome::stats`], not with the callback.
    ///
    /// A cancelled generation leaves the computed positions in the KV cache, and the next call reuses them like those of
    /// a finished one: its result is the same as with an empty cache. A prompt without tokens (an empty prompt for a
    /// model without a beginning-of-sequence token) generates nothing and ends with [`FinishReason::EndOfSequence`].
    ///
    /// # Errors
    /// The errors of [`InferenceEngine::generate_streaming_with_stops`].
    pub fn generate_cancellable<F: FnMut(&str) -> bool>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        callback: F,
    ) -> Result<GenerationOutcome, String> {
        self.run_generation(prompt, max_tokens, sampling, stop_sequences, true, callback)
    }

    /// Number of positions of the context window (the KV cache): prompt and generated tokens share it.
    pub fn context_length(&self) -> usize {
        self.kv_cache.max_seq_len()
    }

    /// Number of tokens the generation methods see in `prompt`, the beginning-of-sequence token included.
    pub fn prompt_token_count(&self, prompt: &str) -> usize {
        self.encode_prompt(prompt).len()
    }

    /// Computes a pooled (and optionally L2-normalized) embedding vector for `text` by running the
    /// forward pass without the vocabulary projection (`lm_head`).
    ///
    /// Resets the KV cache so that subsequent calls to generation methods do not reuse stale state.
    pub fn embed(
        &mut self,
        text: &str,
        options: crate::embedding::EmbeddingOptions,
    ) -> Result<crate::embedding::EmbeddingResult, String> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_none() && self.gpu_model.is_some() {
            return Err("the model was loaded onto the GPU without a session; create a session from `gpu_model()`".to_string());
        }
        let tokens = self.encode_prompt(text);
        if tokens.is_empty() {
            return Err("the input text produced no tokens".to_string());
        }
        self.check_prompt(&tokens)?;
        let hidden_size = self.model.config.hidden_size;

        self.kv_cache.reset();
        self.cached_tokens.clear();
        self.cached_reset_count = self.kv_cache.reset_count();

        let mut embedding = vec![0.0f32; hidden_size];
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_mut() {
            let gemma_scale = if self.model.config.architecture == ModelArchitecture::Gemma3 {
                Some((hidden_size as f32).sqrt())
            } else {
                None
            };
            let mut emb_row = vec![0.0f32; hidden_size];
            let load_emb = |model: &QuintritModel, tok: u32, dst: &mut [f32]| {
                if let Some(embedding) = &self.gpu_embedding {
                    embedding.embed(tok as usize, dst);
                } else {
                    model.embed_row_f32(tok, dst);
                }
                if let Some(s) = gemma_scale {
                    for v in dst.iter_mut() {
                        *v *= s;
                    }
                }
            };
            match options.pooling {
                crate::embedding::PoolingType::Last => {
                    let (&last, head) = tokens.split_last().expect("tokens is non-empty");
                    if head.len() > 1 && gpu.batched_prefill_supported() {
                        let chunk_len = gpu.prefill_chunk_len();
                        let mut chunk_buf = vec![0.0f32; head.len().min(chunk_len) * hidden_size];
                        for (ci, chunk) in head.chunks(chunk_len).enumerate() {
                            let buf = &mut chunk_buf[..chunk.len() * hidden_size];
                            for (t, &tok) in chunk.iter().enumerate() {
                                load_emb(&self.model, tok, &mut buf[t * hidden_size..(t + 1) * hidden_size]);
                            }
                            gpu.prefill_chunk_f32(buf, ci * chunk_len)?;
                        }
                    } else {
                        for (pos, &tok) in head.iter().enumerate() {
                            load_emb(&self.model, tok, &mut emb_row);
                            gpu.prefill_f32(&emb_row, pos)?;
                        }
                    }
                    load_emb(&self.model, last, &mut emb_row);
                    gpu.forward_hidden_normed(&emb_row, head.len(), &mut embedding)?;
                }
                crate::embedding::PoolingType::Cls => {
                    load_emb(&self.model, tokens[0], &mut emb_row);
                    gpu.forward_hidden_normed(&emb_row, 0, &mut embedding)?;
                }
                crate::embedding::PoolingType::Mean => {
                    let mut acc = vec![0.0f64; hidden_size];
                    let mut row = vec![0.0f32; hidden_size];
                    for (pos, &tok) in tokens.iter().enumerate() {
                        load_emb(&self.model, tok, &mut emb_row);
                        gpu.forward_hidden_normed(&emb_row, pos, &mut row)?;
                        for (a, &v) in acc.iter_mut().zip(&row) {
                            *a += v as f64;
                        }
                    }
                    let inv = 1.0 / (tokens.len() as f64);
                    for (out, a) in embedding.iter_mut().zip(acc) {
                        *out = (a * inv) as f32;
                    }
                }
            }
            if options.normalize {
                crate::embedding::l2_normalize(&mut embedding);
            }
            self.kv_cache.reset();
            self.cached_reset_count = self.kv_cache.reset_count();
            return Ok(crate::embedding::EmbeddingResult {
                embedding,
                prompt_tokens: tokens.len(),
            });
        }
        match options.pooling {
            crate::embedding::PoolingType::Last => {
                let (&last, head) = tokens.split_last().expect("tokens is non-empty");
                if !head.is_empty() {
                    if head.len() >= MIN_BATCHED_PREFILL && self.batched_prefill() {
                        self.model.prefill_batch_kv_only_last_layer(head, 0, &mut self.kv_cache, &mut self.batch_scratch);
                    } else {
                        self.prefill_tokens(head, 0).map_err(|e| self.abandon_cache(e))?;
                    }
                }
                self.model.forward_hidden_normed(
                    last,
                    head.len(),
                    &mut self.kv_cache,
                    &mut self.scratchpad,
                    &mut embedding,
                );
            }
            crate::embedding::PoolingType::Cls => {
                // Under causal attention, position 0 depends only on token 0.
                self.model.forward_hidden_normed(
                    tokens[0],
                    0,
                    &mut self.kv_cache,
                    &mut self.scratchpad,
                    &mut embedding,
                );
            }
            crate::embedding::PoolingType::Mean => {
                if tokens.len() > 1 && self.model.batched_prefill_supported() {
                    let mut rows = vec![0.0f32; tokens.len() * hidden_size];
                    self.model.forward_hidden_normed_batch(
                        &tokens,
                        0,
                        &mut self.kv_cache,
                        &mut self.batch_scratch,
                        &mut rows,
                    );
                    embedding = crate::embedding::pool_hidden_states(
                        &rows,
                        tokens.len(),
                        hidden_size,
                        crate::embedding::PoolingType::Mean,
                    )?;
                } else {
                    let mut acc = vec![0.0f64; hidden_size];
                    let mut row = vec![0.0f32; hidden_size];
                    for (pos, &token) in tokens.iter().enumerate() {
                        self.model.forward_hidden_normed(
                            token,
                            pos,
                            &mut self.kv_cache,
                            &mut self.scratchpad,
                            &mut row,
                        );
                        for (a, &v) in acc.iter_mut().zip(&row) {
                            *a += v as f64;
                        }
                    }
                    let inv = 1.0 / (tokens.len() as f64);
                    for (out, a) in embedding.iter_mut().zip(acc) {
                        *out = (a * inv) as f32;
                    }
                }
            }
        }

        if options.normalize {
            crate::embedding::l2_normalize(&mut embedding);
        }

        // Leave the cache clean so a subsequent generation cannot mistake these states for a prompt prefix.
        self.kv_cache.reset();
        self.cached_reset_count = self.kv_cache.reset_count();

        Ok(crate::embedding::EmbeddingResult {
            embedding,
            prompt_tokens: tokens.len(),
        })
    }

    /// Computes embeddings for a slice of input strings sequentially.
    pub fn embed_batch(
        &mut self,
        texts: &[&str],
        options: crate::embedding::EmbeddingOptions,
    ) -> Result<Vec<crate::embedding::EmbeddingResult>, String> {
        let mut results = Vec::with_capacity(texts.len());
        for &text in texts {
            results.push(self.embed(text, options)?);
        }
        Ok(results)
    }

    /// The tokens of `prompt`, with BOS in front and EOS at the end when the model metadata requests them.
    fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(prompt);
        if let Some(bos) = self.tokenizer.bos_token_id()
            && tokens.first() != Some(&bos)
        {
            tokens.insert(0, bos);
        }
        if self.tokenizer.add_eos_token()
            && let Some(eos) = self.tokenizer.eos_token_id()
            && tokens.last() != Some(&eos)
        {
            tokens.push(eos);
        }
        tokens
    }

    /// Drops the cache after a failed forward pass, which may have left a position half written, and returns `error`.
    fn abandon_cache(&mut self, error: String) -> String {
        self.kv_cache.reset();
        if let Some(mtp_kv) = &mut self.mtp_kv_cache {
            mtp_kv.reset();
        }
        error
    }

    /// Whether GPU MTP speculative decoding is active for this engine.
    #[cfg(feature = "cuda")]
    fn gpu_mtp_active(&self) -> bool {
        self.mtp_draft_tokens > 0 && self.gpu.as_ref().is_some_and(|g| g.has_mtp())
    }

    /// Full MTP speculative decoding generation on an NVIDIA GPU for Qwen3.5 models with `nextn_predict_layers = 1`.
    #[cfg(feature = "cuda")]
    fn run_generation_gpu_mtp<F: FnMut(&str) -> bool>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        interruptible: bool,
        mut callback: F,
    ) -> Result<GenerationOutcome, String> {
        self.sampler = Sampler::new(sampling.clone());
        self.last_generation = GenerationStats::default();
        self.last_mtp_stats = MtpStats::default();

        let prompt_tokens = self.encode_prompt(prompt);
        if prompt_tokens.is_empty() {
            return Ok(GenerationOutcome {
                text: String::new(),
                finish_reason: FinishReason::EndOfSequence,
                stats: self.last_generation,
            });
        }
        self.check_prompt(&prompt_tokens)?;
        let ctx = self.kv_cache.max_seq_len();
        let hidden = self.model.config.hidden_size;
        let vocab = self.model.config.vocab_size;

        let mut full_output = String::new();
        let mut pending = String::new();
        let mut decoder = StreamDecoder::new();
        let mut finish_reason = FinishReason::MaxTokens;
        let active_stops: Vec<&str> = stop_sequences.iter().copied().filter(|s| !s.is_empty()).collect();

        let t_prompt = Instant::now();
        self.kv_cache.reset();
        self.cached_reset_count = self.kv_cache.reset_count();
        self.cached_tokens.clear();

        let mut pending_h = vec![0.0f32; hidden];
        let mut logits = vec![0.0f32; vocab];
        let mut emb_row = vec![0.0f32; hidden];
        let mut h_tmp = vec![0.0f32; hidden];
        let mut cancelled_in_prompt = false;

        // 1. Prompt prefill: compute trunk h_nextn and populate MTP KV cache for positions 0..N.
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            if interruptible && !callback("") {
                finish_reason = FinishReason::Cancelled;
                cancelled_in_prompt = true;
                break;
            }
            if let Some(emb) = &self.gpu_embedding {
                emb.embed(tok as usize, &mut emb_row);
            } else {
                self.model.embed_row_f32(tok, &mut emb_row);
            }
            let is_last = pos + 1 == prompt_tokens.len();
            self.gpu
                .as_mut()
                .expect("checked in gpu_mtp_active")
                .hybrid_forward_with_h(&emb_row, pos, &mut h_tmp, if is_last { Some(&mut logits) } else { None })
                .map_err(|e| self.abandon_cache(e))?;
            // MTP catch-up at `pos` uses `pending_h` (zeros for pos 0, else trunk h at pos - 1).
            let mut unused_h = vec![0.0f32; hidden];
            self.gpu
                .as_mut()
                .expect("checked in gpu_mtp_active")
                .hybrid_mtp_step(&emb_row, &pending_h, pos, &mut unused_h, None)
                .map_err(|e| self.abandon_cache(e))?;
            pending_h.copy_from_slice(&h_tmp);
            self.kv_cache.mark_position(pos);
            self.cached_tokens.push(tok);
        }

        let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;
        let t_generation = Instant::now();
        let mut generated_tokens = 0usize;
        let mut mtp_stats = MtpStats::default();
        let eos_id = self.tokenizer.eos_token_id();

        let mut emit_token = |tok: u32,
                              tokenizer: &QuintritTokenizer,
                              decoder: &mut StreamDecoder,
                              pending: &mut String,
                              full_output: &mut String,
                              generated_tokens: &mut usize,
                              finish_reason: &mut FinishReason|
         -> bool {
            if Some(tok) == eos_id {
                *finish_reason = FinishReason::EndOfSequence;
                return false;
            }
            *generated_tokens += 1;
            let piece = decoder.push(tokenizer, tok);
            let mut asked = false;
            let mut proceed = true;
            let mut hand_over = |text: &str| {
                asked = true;
                proceed = callback(text);
            };
            if filter_stops(&piece, &active_stops, pending, full_output, &mut hand_over) {
                *finish_reason = FinishReason::StopSequence;
                return false;
            }
            if !asked {
                proceed = callback("");
            }
            if !proceed {
                *finish_reason = FinishReason::Cancelled;
                return false;
            }
            if *generated_tokens >= max_tokens {
                *finish_reason = FinishReason::MaxTokens;
                return false;
            }
            true
        };

        // 2. Speculative generation loop on GPU
        if !cancelled_in_prompt && max_tokens > 0 {
            let mut current_tok = self.sampler.sample(&logits);
            let mut current_pos = prompt_tokens.len();
            let mut keep_going = emit_token(
                current_tok,
                &self.tokenizer,
                &mut decoder,
                &mut pending,
                &mut full_output,
                &mut generated_tokens,
                &mut finish_reason,
            );

            let mut draft_logits = vec![0.0f32; vocab];
            let mut h_in = vec![0.0f32; hidden];
            let mut h_next = vec![0.0f32; hidden];

            while keep_going {
                if current_pos >= ctx {
                    if generated_tokens < max_tokens {
                        finish_reason = FinishReason::ContextFull;
                    }
                    break;
                }
                let remaining_tokens = max_tokens - generated_tokens;
                let remaining_ctx = ctx - current_pos;
                let n_draft = self
                    .mtp_draft_tokens
                    .min(remaining_ctx.saturating_sub(1))
                    .min(remaining_tokens.saturating_sub(1));

                if n_draft == 0 {
                    if let Some(emb) = &self.gpu_embedding {
                        emb.embed(current_tok as usize, &mut emb_row);
                    } else {
                        self.model.embed_row_f32(current_tok, &mut emb_row);
                    }
                    let gpu = self.gpu.as_mut().expect("checked");
                    gpu.hybrid_forward_with_h(&emb_row, current_pos, &mut pending_h, Some(&mut logits))
                        .map_err(|e| self.abandon_cache(e))?;
                    self.kv_cache.mark_position(current_pos);
                    self.cached_tokens.push(current_tok);
                    current_pos += 1;

                    current_tok = self.sampler.sample(&logits);
                    keep_going = emit_token(
                        current_tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut pending,
                        &mut full_output,
                        &mut generated_tokens,
                        &mut finish_reason,
                    );
                    continue;
                }

                // 2a. Draft phase on GPU
                let greedy = self.sampler.is_greedy();
                let mut draft_tokens = Vec::with_capacity(n_draft);
                let mut draft_probs: Vec<Vec<f32>> = Vec::new();
                h_in.copy_from_slice(&pending_h);
                let mut d_tok = current_tok;
                for d_idx in 0..n_draft {
                    if let Some(emb) = &self.gpu_embedding {
                        emb.embed(d_tok as usize, &mut emb_row);
                    } else {
                        self.model.embed_row_f32(d_tok, &mut emb_row);
                    }
                    let gpu = self.gpu.as_mut().expect("checked");
                    gpu.hybrid_mtp_step(&emb_row, &h_in, current_pos + d_idx, &mut h_next, Some(&mut draft_logits))
                        .map_err(|e| self.abandon_cache(e))?;
                    let sampled = if greedy {
                        self.sampler.sample(&draft_logits)
                    } else {
                        let q = self.sampler.distribution(&draft_logits);
                        let s = self.sampler.sample_from_probs(&q);
                        draft_probs.push(q);
                        s
                    };
                    draft_tokens.push(sampled);
                    d_tok = sampled;
                    std::mem::swap(&mut h_in, &mut h_next);
                    if Some(sampled) == eos_id {
                        break;
                    }
                }

                // 2b. Verify phase on GPU: snapshot recurrent states, run batched trunk on `[current_tok, draft_tokens...]`.
                let k = draft_tokens.len();
                let verify_len = k + 1;
                let mut verify_emb = vec![0.0f32; verify_len * hidden];
                if let Some(emb) = &self.gpu_embedding {
                    emb.embed(current_tok as usize, &mut verify_emb[..hidden]);
                    for (i, &dt) in draft_tokens.iter().enumerate() {
                        emb.embed(dt as usize, &mut verify_emb[(i + 1) * hidden..(i + 2) * hidden]);
                    }
                } else {
                    self.model.embed_row_f32(current_tok, &mut verify_emb[..hidden]);
                    for (i, &dt) in draft_tokens.iter().enumerate() {
                        self.model.embed_row_f32(dt, &mut verify_emb[(i + 1) * hidden..(i + 2) * hidden]);
                    }
                }
                let mut verify_h = vec![0.0f32; verify_len * hidden];
                let mut verify_logits: Vec<Vec<f32>> = (0..verify_len).map(|_| vec![0.0f32; vocab]).collect();
                self.gpu
                    .as_mut()
                    .expect("checked")
                    .hybrid_save_recurrent_snapshot()
                    .map_err(|e| self.abandon_cache(e))?;
                self.gpu
                    .as_mut()
                    .expect("checked")
                    .hybrid_verify_batch(&verify_emb, current_pos, &mut verify_h, &mut verify_logits)
                    .map_err(|e| self.abandon_cache(e))?;

                let (accepted, bonus_tok) = self.sampler.verify_speculative(&draft_tokens, &draft_probs, &verify_logits);
                let a = accepted.len();
                mtp_stats.rounds += 1;
                mtp_stats.drafted_tokens += k;
                mtp_stats.accepted_tokens += a;

                // 2c. Rollback recurrent states if fewer than `k` drafts were accepted.
                if a < k {
                    self.gpu
                        .as_mut()
                        .expect("checked")
                        .hybrid_restore_recurrent_snapshot()
                        .map_err(|e| self.abandon_cache(e))?;
                    let accepted_len = a + 1;
                    if accepted_len == 1 {
                        self.gpu
                            .as_mut()
                            .expect("checked")
                            .prefill_f32(&verify_emb[..hidden], current_pos)
                            .map_err(|e| self.abandon_cache(e))?;
                    } else {
                        self.gpu
                            .as_mut()
                            .expect("checked")
                            .prefill_chunk_f32(&verify_emb[..accepted_len * hidden], current_pos)
                            .map_err(|e| self.abandon_cache(e))?;
                    }
                }
                self.kv_cache.mark_position(current_pos + a);
                self.cached_tokens.push(current_tok);
                self.cached_tokens.extend_from_slice(&accepted);

                // 2d. Catch up MTP KV cache for accepted draft tokens `accepted[0..a]` with trunk `verify_h[0..a]`.
                if a > 0 {
                    let mut unused_h = vec![0.0f32; hidden];
                    for i in 0..a {
                        self.gpu
                            .as_mut()
                            .expect("checked")
                            .hybrid_mtp_step(
                                &verify_emb[(i + 1) * hidden..(i + 2) * hidden],
                                &verify_h[i * hidden..(i + 1) * hidden],
                                current_pos + 1 + i,
                                &mut unused_h,
                                None,
                            )
                            .map_err(|e| self.abandon_cache(e))?;
                    }
                }
                pending_h.copy_from_slice(&verify_h[a * hidden..(a + 1) * hidden]);

                for &tok in accepted.iter().chain(std::iter::once(&bonus_tok)) {
                    keep_going = emit_token(
                        tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut pending,
                        &mut full_output,
                        &mut generated_tokens,
                        &mut finish_reason,
                    );
                    if !keep_going {
                        break;
                    }
                }

                current_tok = bonus_tok;
                current_pos += a + 1;
            }
        }

        if !matches!(finish_reason, FinishReason::StopSequence | FinishReason::Cancelled) {
            let mut hand_over = |text: &str| {
                callback(text);
            };
            let rest = decoder.finish(&self.tokenizer);
            if filter_stops(&rest, &active_stops, &mut pending, &mut full_output, &mut hand_over) {
                finish_reason = FinishReason::StopSequence;
            } else if !pending.is_empty() {
                full_output.push_str(&pending);
                hand_over(&pending);
            }
        }

        self.last_mtp_stats = mtp_stats;
        self.last_generation = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            reused_prompt_tokens: 0,
            generated_tokens,
            prompt_ms,
            generation_ms: t_generation.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(GenerationOutcome {
            text: full_output,
            finish_reason,
            stats: self.last_generation,
        })
    }

    /// Whether CPU MTP speculative decoding is active for this engine.
    fn cpu_mtp_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() || self.gpu_model.is_some() {
            return false;
        }
        self.mtp_draft_tokens > 0
            && self.mtp_kv_cache.is_some()
            && self.model.hybrid.as_ref().is_some_and(|h| h.has_mtp())
    }

    /// Full MTP speculative decoding generation on the CPU for Qwen3.5 models with `nextn_predict_layers = 1`.
    ///
    /// Greedy decoding (`temperature <= 0.0 || top_k == 1`) is bit-identical to non-speculative decoding; stochastic
    /// decoding uses exact rejection sampling to preserve the target distribution.
    fn run_generation_cpu_mtp<F: FnMut(&str) -> bool>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        interruptible: bool,
        mut callback: F,
    ) -> Result<GenerationOutcome, String> {
        self.sampler = Sampler::new(sampling.clone());
        self.last_generation = GenerationStats::default();
        self.last_mtp_stats = MtpStats::default();

        let prompt_tokens = self.encode_prompt(prompt);
        if prompt_tokens.is_empty() {
            return Ok(GenerationOutcome {
                text: String::new(),
                finish_reason: FinishReason::EndOfSequence,
                stats: self.last_generation,
            });
        }
        self.check_prompt(&prompt_tokens)?;
        let ctx = self.kv_cache.max_seq_len();
        let hidden = self.model.config.hidden_size;
        let vocab = self.model.config.vocab_size;
        let eps = self.model.config.rms_norm_eps;

        let mut full_output = String::new();
        let mut pending = String::new();
        let mut decoder = StreamDecoder::new();
        let mut finish_reason = FinishReason::MaxTokens;
        let active_stops: Vec<&str> = stop_sequences.iter().copied().filter(|s| !s.is_empty()).collect();

        // 1. Prompt prefill (trunk + MTP KV cache catch-up)
        let t_prompt = Instant::now();
        // Reset both caches so MTP KV and pending_h start cleanly aligned.
        self.kv_cache.reset();
        self.cached_reset_count = self.kv_cache.reset_count();
        self.cached_tokens.clear();
        if let Some(mtp_kv) = &mut self.mtp_kv_cache {
            mtp_kv.reset();
        }

        let mut pending_h = vec![0.0f32; hidden];
        let mut logits = vec![0.0f32; vocab];
        let chunk_len = crate::batch::CPU_PREFILL_CHUNK;
        let mut first = 0usize;
        let mut cancelled_in_prompt = false;

        while first < prompt_tokens.len() {
            if interruptible && !callback("") {
                finish_reason = FinishReason::Cancelled;
                cancelled_in_prompt = true;
                break;
            }
            let end = (first + chunk_len).min(prompt_tokens.len());
            let chunk = &prompt_tokens[first..end];
            let n = chunk.len();

            let hy = self.model.hybrid.as_ref().expect("checked in cpu_mtp_active");
            let mtp = hy.mtp.as_ref().expect("checked in cpu_mtp_active");
            let mtp_kv = self.mtp_kv_cache.as_mut().expect("checked in cpu_mtp_active");

            // Embed chunk and run trunk layers in one batched pass.
            let mut x = vec![0.0f32; n * hidden];
            for (dst, &tok) in x.chunks_exact_mut(hidden).zip(chunk) {
                hy.embed(tok as usize, dst);
            }
            hy.forward_layers_batch(&mut x, first, n, &mut self.kv_cache, eps, &mut self.batch_scratch.hybrid);

            // Apply output_norm to every position in the chunk -> h_tgt[0..n].
            let mut h_tgt = vec![0.0f32; n * hidden];
            for (src, dst) in x.chunks_exact(hidden).zip(h_tgt.chunks_exact_mut(hidden)) {
                crate::ops::rms_norm(src, &self.model.output_norm, eps, dst);
            }

            // Build shifted h_prev for MTP KV catch-up: token k gets h_tgt[k - 1] (or pending_h for k = 0).
            let mut h_prev = vec![0.0f32; n * hidden];
            h_prev[..hidden].copy_from_slice(&pending_h);
            if n > 1 {
                h_prev[hidden..].copy_from_slice(&h_tgt[..(n - 1) * hidden]);
            }
            mtp.prefill_batch(hy, chunk, &h_prev, first, mtp_kv, eps, &mut self.batch_scratch.hybrid);

            pending_h.copy_from_slice(&h_tgt[(n - 1) * hidden..]);
            if end == prompt_tokens.len() {
                hy.output.forward(&pending_h, &mut logits, &mut self.scratchpad.hybrid.proj);
            }
            self.cached_tokens.extend_from_slice(chunk);
            first = end;
        }

        let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;
        let t_generation = Instant::now();
        let mut generated_tokens = 0usize;
        let mut mtp_stats = MtpStats::default();

        let eos_id = self.tokenizer.eos_token_id();
        let mut emit_token = |tok: u32,
                              tokenizer: &QuintritTokenizer,
                              decoder: &mut StreamDecoder,
                              pending: &mut String,
                              full_output: &mut String,
                              generated_tokens: &mut usize,
                              finish_reason: &mut FinishReason|
         -> bool {
            if Some(tok) == eos_id {
                *finish_reason = FinishReason::EndOfSequence;
                return false;
            }
            *generated_tokens += 1;
            let piece = decoder.push(tokenizer, tok);
            let mut asked = false;
            let mut proceed = true;
            let mut hand_over = |text: &str| {
                asked = true;
                proceed = callback(text);
            };
            if filter_stops(&piece, &active_stops, pending, full_output, &mut hand_over) {
                *finish_reason = FinishReason::StopSequence;
                return false;
            }
            if !asked {
                proceed = callback("");
            }
            if !proceed {
                *finish_reason = FinishReason::Cancelled;
                return false;
            }
            if *generated_tokens >= max_tokens {
                *finish_reason = FinishReason::MaxTokens;
                return false;
            }
            true
        };

        // 2. Speculative generation loop
        if !cancelled_in_prompt && max_tokens > 0 {
            let mut current_tok = self.sampler.sample(&logits);
            let mut current_pos = prompt_tokens.len();
            let mut keep_going = emit_token(
                current_tok,
                &self.tokenizer,
                &mut decoder,
                &mut pending,
                &mut full_output,
                &mut generated_tokens,
                &mut finish_reason,
            );

            let mut draft_logits = vec![0.0f32; vocab];
            let mut h_in = vec![0.0f32; hidden];
            let mut h_next = vec![0.0f32; hidden];
            let mut rec_snapshots: Vec<Vec<f32>> = Vec::new();

            while keep_going {
                if current_pos >= ctx {
                    if generated_tokens < max_tokens {
                        finish_reason = FinishReason::ContextFull;
                    }
                    break;
                }

                let remaining_tokens = max_tokens - generated_tokens;
                let remaining_ctx = ctx - current_pos;
                // We verify `current_tok` + `n_draft` draft tokens = `n_draft + 1` positions in `current_pos..ctx`.
                let n_draft = self
                    .mtp_draft_tokens
                    .min(remaining_ctx.saturating_sub(1))
                    .min(remaining_tokens.saturating_sub(1));

                if n_draft == 0 {
                    // Only 1 token left to generate (or 1 slot left in context): single trunk step suffices.
                    let hy = self.model.hybrid.as_ref().expect("checked");
                    let mut x = vec![0.0f32; hidden];
                    hy.embed(current_tok as usize, &mut x);
                    hy.forward_layers(&mut x, current_pos, &mut self.kv_cache, eps, &mut self.scratchpad.hybrid);
                    crate::ops::rms_norm(&x, &self.model.output_norm, eps, &mut pending_h);
                    hy.output.forward(&pending_h, &mut logits, &mut self.scratchpad.hybrid.proj);
                    self.cached_tokens.push(current_tok);
                    current_pos += 1;

                    current_tok = self.sampler.sample(&logits);
                    keep_going = emit_token(
                        current_tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut pending,
                        &mut full_output,
                        &mut generated_tokens,
                        &mut finish_reason,
                    );
                    continue;
                }

                // 2a. Draft phase: run MTP head iteratively for `n_draft` steps.
                let greedy = self.sampler.is_greedy();
                let mut draft_tokens = Vec::with_capacity(n_draft);
                let mut draft_probs: Vec<Vec<f32>> = Vec::new();
                h_in.copy_from_slice(&pending_h);
                let mut d_tok = current_tok;
                {
                    let hy = self.model.hybrid.as_ref().expect("checked");
                    let mtp = hy.mtp.as_ref().expect("checked");
                    let mtp_kv = self.mtp_kv_cache.as_mut().expect("checked");
                    for d_idx in 0..n_draft {
                        mtp.forward_token(
                            hy,
                            d_tok as usize,
                            &h_in,
                            current_pos + d_idx,
                            mtp_kv,
                            &self.model.output_norm,
                            eps,
                            &mut self.scratchpad.hybrid,
                            &mut h_next,
                            Some(&mut draft_logits),
                        );
                        let sampled = if greedy {
                            self.sampler.sample(&draft_logits)
                        } else {
                            let q = self.sampler.distribution(&draft_logits);
                            let s = self.sampler.sample_from_probs(&q);
                            draft_probs.push(q);
                            s
                        };
                        draft_tokens.push(sampled);
                        d_tok = sampled;
                        std::mem::swap(&mut h_in, &mut h_next);
                        if Some(sampled) == eos_id {
                            break;
                        }
                    }
                }

                // 2b. Verify phase: run trunk in one batch on `[current_tok, draft_tokens...]`, capturing per-token
                //     recurrent snapshots so we can roll back without re-evaluating trunk weights.
                let k = draft_tokens.len();
                let verify_len = k + 1;
                if rec_snapshots.len() < k {
                    rec_snapshots.resize_with(k, Vec::new);
                }
                let mut verify_x = vec![0.0f32; verify_len * hidden];
                let mut verify_h = vec![0.0f32; verify_len * hidden];
                let mut verify_logits: Vec<Vec<f32>> = (0..verify_len).map(|_| vec![0.0f32; vocab]).collect();
                {
                    let hy = self.model.hybrid.as_ref().expect("checked");
                    hy.embed(current_tok as usize, &mut verify_x[..hidden]);
                    for (i, &dt) in draft_tokens.iter().enumerate() {
                        hy.embed(dt as usize, &mut verify_x[(i + 1) * hidden..(i + 2) * hidden]);
                    }
                    hy.forward_layers_batch_with_snapshots(
                        &mut verify_x,
                        current_pos,
                        verify_len,
                        &mut self.kv_cache,
                        eps,
                        &mut self.batch_scratch.hybrid,
                        Some(&mut rec_snapshots[..k]),
                    );
                    for i in 0..verify_len {
                        let h_dst = &mut verify_h[i * hidden..(i + 1) * hidden];
                        crate::ops::rms_norm(&verify_x[i * hidden..(i + 1) * hidden], &self.model.output_norm, eps, h_dst);
                        hy.output.forward(h_dst, &mut verify_logits[i], &mut self.scratchpad.hybrid.proj);
                    }
                }

                // 2c. Exact speculative acceptance (greedy or rejection sampling).
                let (accepted, bonus_tok) = self.sampler.verify_speculative(&draft_tokens, &draft_probs, &verify_logits);
                let a = accepted.len();
                mtp_stats.rounds += 1;
                mtp_stats.drafted_tokens += k;
                mtp_stats.accepted_tokens += a;

                // 2d. Roll back trunk KV cache + recurrent state when fewer than `k` drafts were accepted.
                if a < k {
                    self.kv_cache.truncate_hybrid(current_pos + a + 1, &rec_snapshots[a]);
                }
                self.cached_tokens.push(current_tok);
                self.cached_tokens.extend_from_slice(&accepted);

                // 2e. Sync MTP KV cache: `current_pos` already used exact `(current_tok, pending_h)`.
                //     Any accepted draft tokens `accepted[0..a]` must be refreshed with the trunk's `verify_h[0..a]`.
                {
                    let hy = self.model.hybrid.as_ref().expect("checked");
                    let mtp = hy.mtp.as_ref().expect("checked");
                    let mtp_kv = self.mtp_kv_cache.as_mut().expect("checked");
                    mtp_kv.truncate(current_pos + 1);
                    if a > 0 {
                        mtp.prefill_batch(
                            hy,
                            &accepted,
                            &verify_h[..a * hidden],
                            current_pos + 1,
                            mtp_kv,
                            eps,
                            &mut self.batch_scratch.hybrid,
                        );
                    }
                }
                pending_h.copy_from_slice(&verify_h[a * hidden..(a + 1) * hidden]);

                // 2f. Emit accepted draft tokens followed by the bonus/correction token.
                for &tok in accepted.iter().chain(std::iter::once(&bonus_tok)) {
                    keep_going = emit_token(
                        tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut pending,
                        &mut full_output,
                        &mut generated_tokens,
                        &mut finish_reason,
                    );
                    if !keep_going {
                        break;
                    }
                }

                current_tok = bonus_tok;
                current_pos += a + 1;
            }
        }

        // 3. Hand over any buffered text
        if !matches!(finish_reason, FinishReason::StopSequence | FinishReason::Cancelled) {
            let mut hand_over = |text: &str| {
                callback(text);
            };
            let rest = decoder.finish(&self.tokenizer);
            if filter_stops(&rest, &active_stops, &mut pending, &mut full_output, &mut hand_over) {
                finish_reason = FinishReason::StopSequence;
            } else if !pending.is_empty() {
                full_output.push_str(&pending);
                hand_over(&pending);
            }
        }

        self.last_mtp_stats = mtp_stats;
        self.last_generation = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            reused_prompt_tokens: 0,
            generated_tokens,
            prompt_ms,
            generation_ms: t_generation.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(GenerationOutcome {
            text: full_output,
            finish_reason,
            stats: self.last_generation,
        })
    }

    /// The generation behind [`InferenceEngine::generate_streaming_with_stops`] and
    /// [`InferenceEngine::generate_cancellable`]. With `interruptible` the prompt is computed in steps and the
    /// callback is asked in between; otherwise the whole uncached prompt is ingested at once.
    fn run_generation<F: FnMut(&str) -> bool>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        interruptible: bool,
        mut callback: F,
    ) -> Result<GenerationOutcome, String> {
        self.sampler = Sampler::new(sampling.clone());
        self.last_generation = GenerationStats::default();
        self.last_mtp_stats = MtpStats::default();
        if self.cpu_mtp_active() {
            return self.run_generation_cpu_mtp(prompt, max_tokens, sampling, stop_sequences, interruptible, callback);
        }
        #[cfg(feature = "cuda")]
        if self.gpu_mtp_active() {
            return self.run_generation_gpu_mtp(prompt, max_tokens, sampling, stop_sequences, interruptible, callback);
        }

        let prompt_tokens = self.encode_prompt(prompt);
        if prompt_tokens.is_empty() {
            return Ok(GenerationOutcome {
                text: String::new(),
                finish_reason: FinishReason::EndOfSequence,
                stats: self.last_generation,
            });
        }
        self.check_prompt(&prompt_tokens)?;
        let ctx = self.kv_cache.max_seq_len();

        let mut logits = vec![0.0f32; self.model.config.vocab_size];
        let mut full_output = String::new();
        let mut pending = String::new();
        let mut decoder = StreamDecoder::new();
        let mut finish_reason = FinishReason::MaxTokens;

        let active_stops: Vec<&str> = stop_sequences
            .iter()
            .copied()
            .filter(|s| !s.is_empty())
            .collect();

        // 1. Ingest the prompt tokens that are not in the KV cache yet
        let t_prompt = Instant::now();
        let reused = self.reusable_prefix(&prompt_tokens);
        let mut first = reused;
        if interruptible {
            // At least the last prompt token is never reused. It is left to the path below, which also computes its logits.
            let step_len = self.prefill_step_len();
            for step in prompt_tokens[reused..prompt_tokens.len() - 1].chunks(step_len) {
                if !callback("") {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                self.prefill_tokens(step, first).map_err(|e| self.abandon_cache(e))?;
                self.cached_tokens.extend_from_slice(step);
                first += step.len();
            }
            // Before the last token, so the callback is asked at least once.
            if finish_reason != FinishReason::Cancelled && !callback("") {
                finish_reason = FinishReason::Cancelled;
            }
        }
        let cancelled_in_prompt = finish_reason == FinishReason::Cancelled;
        if !cancelled_in_prompt {
            self.ingest_prompt(&prompt_tokens[first..], first, &mut logits).map_err(|e| self.abandon_cache(e))?;
            self.cached_tokens.extend_from_slice(&prompt_tokens[first..]);
        }
        let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;
        let t_generation = Instant::now();
        let mut generated_tokens = 0usize;

        // 2. Generate new tokens
        let eos_id = self.tokenizer.eos_token_id();
        let is_llama_or_bitnet = matches!(
            self.model.config.architecture,
            ModelArchitecture::BitNet | ModelArchitecture::Llama
        );

        let steps = if cancelled_in_prompt { 0 } else { max_tokens };
        for (step, current_pos) in (0..steps).zip(prompt_tokens.len()..) {
            let next_token = self.sampler.sample(&logits);

            // Halt immediately on model-designated end-of-sequence or end-of-turn token IDs
            if Some(next_token) == eos_id || (is_llama_or_bitnet && next_token == 128009) {
                finish_reason = FinishReason::EndOfSequence;
                break;
            }

            generated_tokens += 1;
            let piece = decoder.push(&self.tokenizer, next_token);
            let mut asked = false;
            let mut proceed = true;
            let mut hand_over = |text: &str| {
                asked = true;
                proceed = callback(text);
            };
            if filter_stops(&piece, &active_stops, &mut pending, &mut full_output, &mut hand_over) {
                finish_reason = FinishReason::StopSequence;
                break;
            }
            // A token without text of its own still gives the caller the chance to stop.
            if !asked {
                proceed = callback("");
            }
            if !proceed {
                finish_reason = FinishReason::Cancelled;
                break;
            }

            if current_pos >= ctx {
                if step + 1 < max_tokens {
                    finish_reason = FinishReason::ContextFull;
                }
                break;
            }

            self.forward_token(next_token, current_pos, &mut logits).map_err(|e| self.abandon_cache(e))?;
            self.cached_tokens.push(next_token);
        }

        // 3. Hand over the text that is still held back
        if !matches!(finish_reason, FinishReason::StopSequence | FinishReason::Cancelled) {
            let mut hand_over = |text: &str| {
                callback(text);
            };
            let rest = decoder.finish(&self.tokenizer);
            if filter_stops(&rest, &active_stops, &mut pending, &mut full_output, &mut hand_over) {
                finish_reason = FinishReason::StopSequence;
            } else if !pending.is_empty() {
                full_output.push_str(&pending);
                hand_over(&pending);
            }
        }

        self.last_generation = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            reused_prompt_tokens: reused,
            generated_tokens,
            prompt_ms,
            generation_ms: t_generation.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(GenerationOutcome {
            text: full_output,
            finish_reason,
            stats: self.last_generation,
        })
    }

    /// Token counts and timings of the last [`InferenceEngine::generate_streaming_with_stops`],
    /// [`InferenceEngine::generate_streaming`] or [`InferenceEngine::generate_cancellable`] call; all zero before the
    /// first one and after a call that returned an error.
    pub fn last_generation_stats(&self) -> GenerationStats {
        self.last_generation
    }

    /// Prepares the KV cache for `prompt_tokens` and returns how many of them it already holds.
    ///
    /// The cached positions are those of the previous [`InferenceEngine::generate_streaming_with_stops`] call, valid
    /// only while nobody has reset the cache or written further positions into it. At least the last prompt token is
    /// always recomputed, because its logits start the generation.
    fn reusable_prefix(&mut self, prompt_tokens: &[u32]) -> usize {
        let valid = self.kv_cache.reset_count() == self.cached_reset_count
            && self.kv_cache.len() == self.cached_tokens.len();
        // A recurrent state cannot be rolled back: reuse it only when the prompt continues the cached sequence and
        // at least one new token follows.
        let valid = valid
            && (!self.kv_cache.has_recurrent()
                || (prompt_tokens.len() > self.cached_tokens.len()
                    && prompt_tokens[..self.cached_tokens.len()] == self.cached_tokens[..]));
        let common = if valid {
            self.cached_tokens
                .iter()
                .zip(prompt_tokens)
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt_tokens.len().saturating_sub(1))
        } else {
            0
        };
        if common == 0 {
            self.kv_cache.reset();
            self.cached_reset_count = self.kv_cache.reset_count();
        } else {
            self.kv_cache.truncate(common);
        }
        self.cached_tokens.truncate(common);
        common
    }

    /// Checks that `prompt_tokens` fit into the context window and that every id indexes the vocabulary, so that the
    /// forward pass cannot run past the end of the KV cache or the embedding table.
    fn check_prompt(&self, prompt_tokens: &[u32]) -> Result<(), String> {
        let ctx = self.kv_cache.max_seq_len();
        if prompt_tokens.len() > ctx {
            return Err(format!(
                "the prompt has {} tokens but the context window holds {ctx}",
                prompt_tokens.len()
            ));
        }
        let vocab = self.model.config.vocab_size;
        if let Some(bad) = prompt_tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("token {bad} is outside the vocabulary of {vocab} tokens"));
        }
        Ok(())
    }

    /// Generates text autoregressively with real-time token streaming.
    ///
    /// See [`InferenceEngine::generate_streaming_with_stops`] for the errors.
    pub fn generate_streaming<F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        callback: F,
    ) -> Result<String, String> {
        self.generate_streaming_with_stops(prompt, max_tokens, sampling, &[], callback)
    }

    /// Evaluates generation performance and produces an empirical benchmark report.
    ///
    /// Generates `num_tokens` tokens greedily, or fewer if the context window fills up first
    /// ([`BenchmarkReport::generated_tokens`] tells how many). Returns an error if the prompt does not fit into the
    /// context window or contains a token outside the vocabulary.
    pub fn benchmark(
        &mut self,
        prompt: &str,
        num_tokens: usize,
    ) -> Result<BenchmarkReport, String> {
        self.kv_cache.reset();
        self.sampler = Sampler::new(SamplingConfig::greedy());

        let mut prompt_tokens = self.encode_prompt(prompt);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(1);
        }
        self.check_prompt(&prompt_tokens)?;
        let ctx = self.kv_cache.max_seq_len();

        let mut logits = vec![0.0f32; self.model.config.vocab_size];

        // 1. Measure Time to First Token (TTFT)
        let t_prompt_start = Instant::now();
        self.ingest_prompt(&prompt_tokens, 0, &mut logits)?;
        let ttft = t_prompt_start.elapsed();

        // 2. Measure subsequent token generation throughput
        let mut current_pos = prompt_tokens.len();
        let t_gen_start = Instant::now();
        let mut count = 0;
        let mut generated_ids = Vec::with_capacity(num_tokens);

        for _ in 0..num_tokens {
            if current_pos >= ctx {
                break;
            }
            let next_token = self.sampler.sample(&logits);
            generated_ids.push(next_token);
            self.forward_token(next_token, current_pos, &mut logits)?;
            current_pos += 1;
            count += 1;
        }
        let gen_time = t_gen_start.elapsed();

        let ttft_ms = ttft.as_secs_f64() * 1000.0;
        let gen_ms = gen_time.as_secs_f64() * 1000.0;
        let tokens_per_sec = if count > 0 && gen_ms > 0.0 { (count as f64) / (gen_ms / 1000.0) } else { 0.0 };

        // Calculate DRAM footprint per token and kernel counts
        let mut total_weight_bytes = 0;
        let mut kernel_counts = HashMap::new();
        for block in &self.model.blocks {
            total_weight_bytes += block.attn.memory_bytes();
            total_weight_bytes += block.gate_proj.memory_bytes();
            total_weight_bytes += block.up_proj.memory_bytes();
            total_weight_bytes += block.down_proj.memory_bytes();

            for layer in [
                block.attn.q_proj(),
                block.attn.k_proj(),
                block.attn.v_proj(),
                block.attn.o_proj(),
                &block.gate_proj,
                &block.up_proj,
                &block.down_proj,
            ] {
                *kernel_counts.entry(layer.kernel_name().to_string()).or_insert(0) += 1;
            }
        }

        // The vocabulary projection (`lm_head`) is read in full for every token as well.
        total_weight_bytes += if let Some(lm) = &self.model.lm_head {
            lm.memory_bytes()
        } else {
            self.model.lm_head_f16.as_ref().unwrap_or(&self.model.token_embeddings).len() * std::mem::size_of::<u16>()
        };
        let traffic_known = self.gpu_device_name().is_none() && self.model.hybrid.is_none();
        let dram_mb_per_token = traffic_known.then(|| (total_weight_bytes as f64) / (1024.0 * 1024.0));
        let bandwidth_gb_s = dram_mb_per_token.map(|mb| (mb * tokens_per_sec) / 1024.0);
        let generated_text = self.tokenizer.decode(&generated_ids);

        Ok(BenchmarkReport {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: count,
            ttft_ms,
            generation_ms: gen_ms,
            tokens_per_sec,
            memory_bandwidth_gb_s: bandwidth_gb_s,
            dram_traffic_per_token_mb: dram_mb_per_token,
            kernel_type: self.active_kernel,
            generated_text,
            kernel_counts,
        })
    }
}

/// Finds the smallest char index `i` in `pending` such that `&pending[i..]` is a prefix of at least one stop sequence.
#[inline]
pub fn find_safe_flush_index(pending: &str, stop_sequences: &[&str]) -> usize {
    for (idx, _) in pending.char_indices() {
        let suffix = &pending[idx..];
        for stop in stop_sequences {
            if stop.starts_with(suffix) {
                return idx;
            }
        }
    }
    pending.len()
}

/// Passes `piece` through the stop-sequence filter: text that cannot be the beginning of a stop sequence goes to
/// `callback` and to `output`, the rest waits in `pending`. Returns true when a stop sequence has been found; the text
/// before it has then been handed over and `pending` is empty.
fn filter_stops<F: FnMut(&str)>(
    piece: &str,
    stops: &[&str],
    pending: &mut String,
    output: &mut String,
    callback: &mut F,
) -> bool {
    if stops.is_empty() {
        if !piece.is_empty() {
            output.push_str(piece);
            callback(piece);
        }
        return false;
    }
    pending.push_str(piece);
    if let Some(idx) = stops.iter().filter_map(|s| pending.find(s)).min() {
        if idx > 0 {
            output.push_str(&pending[..idx]);
            callback(&pending[..idx]);
        }
        pending.clear();
        return true;
    }
    let safe = find_safe_flush_index(pending, stops);
    if safe > 0 {
        output.push_str(&pending[..safe]);
        callback(&pending[..safe]);
        pending.drain(..safe);
    }
    false
}

/// Returns true if any `TQ1_0` or `TQ2_0` transformer block projection has differing per-block scales.
fn has_per_block_tq(gguf: &GgufFile) -> bool {
    gguf.tensors.iter().any(|(name, t)| {
        name != "token_embd.weight"
            && name != "output.weight"
            && matches!(t.tensor_type, quintrit_format::GGML_TYPE_TQ1_0 | quintrit_format::GGML_TYPE_TQ2_0)
            && gguf.get_tensor_scale(name).is_none()
    })
}

/// Loads the projection `name` (`rows x cols`) for the requested kernel: `Q2_0`/`PTQ1_0` (and per-block-scaled
/// `TQ1_0`/`TQ2_0`) become block-scaled layers (one scale per 64 weights), `Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q5_K`/`Q6_K`/`BF16`/`F16`
/// become dense quantized layers, and uniformly scaled ternary formats (`I2_S`, `TQ1_0`, `TQ2_0`) are transcoded for
/// `target_kernel`.
pub(crate) fn load_projection(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    target_kernel: TernaryKernelType,
    num_threads: usize,
) -> Result<crate::layer::LinearLayer, String> {
    load_projection_with_tq_mode(gguf, name, rows, cols, target_kernel, num_threads, false)
}

fn load_projection_with_tq_mode(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    target_kernel: TernaryKernelType,
    num_threads: usize,
    force_block_scaled_tq: bool,
) -> Result<crate::layer::LinearLayer, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
    if info.shape.len() != 2 || info.shape[0] != cols || info.shape[1] != rows {
        return Err(format!("tensor '{name}' has shape {:?}, expected [{cols}, {rows}]", info.shape));
    }
    let data = gguf.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
    match info.tensor_type {
        quintrit_format::GGML_TYPE_Q2_0 => {
            let block = info.block_size.ok_or_else(|| format!("tensor '{name}': unknown Q2_0 block size"))?;
            let layer = crate::layer::BlockScaledLayer::from_q2_0(data, rows, cols, block, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::BlockScaled(layer));
        }
        quintrit_format::GGML_TYPE_PTQ1_0 => {
            let layer = crate::layer::BlockScaledLayer::from_ptq1_0(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::BlockScaled(layer));
        }
        quintrit_format::GGML_TYPE_Q8_0 => {
            let layer = crate::quant::Q8Layer::from_q8_0(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q8_0(layer));
        }
        quintrit_format::GGML_TYPE_Q4_0 => {
            let layer = crate::quant::Q4_0Layer::from_q4_0(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q4_0(layer));
        }
        quintrit_format::GGML_TYPE_Q4_1 => {
            let layer = crate::quant::Q4_1Layer::from_q4_1(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q4_1(layer));
        }
        quintrit_format::GGML_TYPE_Q4_K => {
            let layer = crate::quant::Q4KLayer::from_q4_k(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q4K(layer));
        }
        quintrit_format::GGML_TYPE_Q5_K => {
            let layer = crate::quant::K45Layer::from_q5_k(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q5K(layer));
        }
        quintrit_format::GGML_TYPE_Q6_K => {
            let layer = crate::quant::Q6KLayer::from_q6_k(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Q6K(layer));
        }
        quintrit_format::GGML_TYPE_BF16 => {
            let layer = crate::quant::Bf16Layer::from_bf16_bytes(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::Bf16(layer));
        }
        quintrit_format::GGML_TYPE_F16 => {
            let layer = crate::quant::F16Layer::from_f16_bytes(data, rows, cols, num_threads)
                .map_err(|e| format!("{name}: {e}"))?;
            return Ok(crate::layer::LinearLayer::F16(layer));
        }
        _ => {}
    }
    if matches!(info.tensor_type, quintrit_format::GGML_TYPE_TQ1_0 | quintrit_format::GGML_TYPE_TQ2_0) {
        let uniform_scale = if force_block_scaled_tq { None } else { gguf.get_tensor_scale(name) };
        if let Some(scale) = uniform_scale {
            return dispatch_ternary_layer(info.tensor_type, data, rows, cols, scale, target_kernel, num_threads);
        }
        let layer = match info.tensor_type {
            quintrit_format::GGML_TYPE_TQ1_0 => {
                crate::layer::BlockScaledLayer::from_tq1_0(data, rows, cols, num_threads)
                    .map_err(|e| format!("{name}: {e}"))?
            }
            quintrit_format::GGML_TYPE_TQ2_0 => {
                crate::layer::BlockScaledLayer::from_tq2_0(data, rows, cols, num_threads)
                    .map_err(|e| format!("{name}: {e}"))?
            }
            _ => unreachable!(),
        };
        return Ok(crate::layer::LinearLayer::BlockScaled(layer));
    }
    let scale = match gguf.get_tensor_scale(name) {
        Some(s) => s,
        None if matches!(
            info.tensor_type,
            quintrit_format::GGML_TYPE_I1_V
                | quintrit_format::GGML_TYPE_I1_V_2
                | quintrit_format::GGML_TYPE_I2_V
                | quintrit_format::GGML_TYPE_I2_V_8
        ) =>
        {
            return Err(format!("VLUT tensor '{name}' is missing its companion F32 '.scale' tensor"));
        }
        None => 1.0,
    };
    dispatch_ternary_layer(info.tensor_type, data, rows, cols, scale, target_kernel, num_threads)
}
