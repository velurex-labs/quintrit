//! # Quintrit Format (`quintrit-format`)
//!
//! GGUF model parser and dynamic in-memory weight transcoder for **velurex encoding** (1.60 bpw).
//!
//! ## Architectural Overview
//!
//! Rather than inventing a bespoke on-disk format prematurely, Quintrit provides
//! native ingest for standard GGUF files (specifically Microsoft BitNet b1.58 models and community
//! ternary GGUFs with `GGML_TYPE_I2_S`, `GGML_TYPE_TQ1_0`, or `GGML_TYPE_TQ2_0` tensors).
//!
//! During model loading, weight tensors are parsed from memory-mapped GGUF files and dynamically
//! transcoded into 1.60 bpw velurex encoding 32-row tiled buffers in RAM:
//! - **Modular Format Decoders**: Each GGUF quantization format (`I2_S`, `TQ1_0`, `TQ2_0`) is isolated in [`decoders`].
//! - **Immediate compatibility**: Users and evaluators can verify benchmarks using familiar GGUF files from Hugging Face without downloading unknown file formats.
//! - **No on-disk format churn**: The final on-disk file specification is postponed until AVX-512 vector permute kernels, GPU/Compute Shader kernels, and candidate radix vectors are comprehensively evaluated.
//! - **Exact 20.0% DRAM reduction**: Transcoded matrices in RAM occupy 1.60 bpw (5 trits/byte) instead of 2.00 bpw (4 trits/byte), saving DRAM bandwidth during matrix-vector multiplication.

pub mod decoders;
pub mod gguf;
pub mod transcoder;

pub use decoders::{
    q5_0_to_q8_0,
    decode_ptq1_0, decode_ptq1_0_packed, decode_q2_0, decode_q2_0_packed, decode_tq1_0_packed,
    decode_tq2_0_packed, get_ternary_decoder, is_supported_ternary_type, supported_ternary_formats,
    uniform_block_scale, I1V2Decoder, I1VDecoder, I2V8Decoder, I2VDecoder, I2sDecoder, TernaryDecoder,
    Tq1_0Decoder, Tq2_0Decoder, I1_V_2_DECODER, I1_V_DECODER, I2_S_DECODER, I2_V_8_DECODER, I2_V_DECODER,
    TQ1_0_DECODER, TQ2_0_DECODER,
};

pub use gguf::{
    GgufFile, GgufMetadataValue, GgufTensorInfo, MappedTensor, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
    GGML_TYPE_I1_V, GGML_TYPE_I1_V_2, GGML_TYPE_I2_S, GGML_TYPE_I2_V, GGML_TYPE_I2_V_8, GGML_TYPE_I8,
    GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};

pub use transcoder::{
    transcode_to_planar, transcode_to_tiled, load_and_transcode_gguf_tensor, transcode_gguf_i2_s_to_velurex_tiled,
    transcode_trits_to_velurex_tiled, verify_transcoded_parity, TranscodedTernaryMatrix,
};

/// Compiles the Rust examples of the crate README as doctests, so that they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
