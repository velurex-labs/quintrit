//! # Quintrit Standalone Inference Runtime (`quintrit-runtime`)
//!
//! Ultra-lean, high-performance local inference engine in pure Rust without
//! external C++ or GGML runtime dependencies.
//!
//! ## Submodules
//! - [`config`]: Model hyperparameters and architecture definitions (BitNet, Falcon3, LLaMA).
//! - [`ops`]: Mathematical primitives (RMSNorm, RoPE, Int8 activation quantization, SiLU, Relu2, SwiGLU).
//! - [`layer`]: Multi-paradigm ternary GEMV dispatchers (Quintrit 1.60 bpw).
//! - [`kv_cache`]: Contiguous preallocated Key-Value cache.
//! - [`attention`]: Grouped-Query Attention (GQA) with causal masking.
//! - [`model`]: Complete autoregressive transformer forward execution graph.
//! - [`tokenizer`]: HuggingFace BPE tokenizer integration from GGUF metadata.
//! - [`sampler`]: Autoregressive sampling strategies (greedy, temperature, top-k, top-p).
//! - [`engine`]: High-level inference and benchmark coordination engine.
//! - [`validate`]: Checks of a GGUF model (hyper-parameters, tensor sizes) before it is loaded.
//! - [`verbosity`]: Process-wide switch for load-time progress messages (off by default; see [`set_verbose`]).
//!
//! ## Quiet by default
//! Loading a model prints nothing unless the application calls [`set_verbose`]`(true)`; the `quintrit` CLI does.

pub mod attention;
pub mod batch;
pub mod config;
pub(crate) mod dispatch;
pub mod embedding;
pub mod engine;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod hybrid;
pub mod kv_cache;
pub mod layer;
pub mod model;
pub mod refsort;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod scratchpad;
#[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
pub(crate) mod spacemit_k3;
pub mod tokenizer;
pub mod validate;
pub mod verbosity;

pub use config::{ActivationType, ModelArchitecture, ModelConfig, Numerics, RopeConfig, RopeMode};
pub use embedding::{l2_normalize, pool_hidden_states, EmbeddingOptions, EmbeddingResult, PoolingType};
pub use engine::{
    default_chat_stop_sequences, format_chat_prompt, BenchmarkReport, ChatMessage, FinishReason, GenerationOutcome,
    GenerationStats, InferenceEngine, MtpStats,
};
pub use kv_cache::KVCache;
pub use layer::{
    dispatch_ternary_layer, dispatch_weight_from_i2_s, LinearLayer, QuintritLayer, TernaryGemvLayer,
    TernaryKernelType,
};
pub use model::{TransformerBlock, QuintritModel};
pub use sampler::{Sampler, SamplingConfig};
pub use scratchpad::InferenceScratchpad;
pub use tokenizer::{QuintritTokenizer, StreamDecoder};
pub use validate::validate_gguf_model;
pub use verbosity::{is_verbose, set_verbose, VerboseScope};

/// Execution mode for NVIDIA GPU inference.
///
/// - [`GpuMode::Fast`] (default): uses performance-optimized GPU kernels (Flash-Decoding F32 attention,
///   32-thread-per-row `Q2_0` decode, INT8 Tensor-Core `Q2_0` prefill, F32 norms). Numerically close to
///   the CPU path, without bit-for-bit parity.
/// - [`GpuMode::Exact`]: runs the bit-identical GPU kernels that reproduce the CPU runtime bit for bit
///   on the same operating system.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuMode {
    #[default]
    Fast,
    Exact,
}


/// Compiles the Rust examples of the crate README as doctests, so that they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
