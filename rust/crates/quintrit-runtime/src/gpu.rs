//! Decoder on an NVIDIA GPU (feature `cuda`).
//!
//! [`GpuDecoder`] runs the forward pass of one token on the GPU with results that are bit-identical to the CPU path: the ternary projections are
//! exact integer kernels, and the norms, the rotary embedding, the attention (including the CPU runtime's split of the key-value axis), the activation
//! functions and the output head follow the CPU arithmetic operation by operation (`quintrit-cuda`, `kernels/layer.cu`).
//!
//! The weights are transcoded into the GPU's planar layout while the model is loaded (a run-time representation, never written to a file); the
//! KV cache lives on the device. The device work of a token is recorded once as a CUDA graph and replayed for every token; the position is read from
//! device memory, so the graph does not change from token to token.
//!
//! Supported: models whose projections are per-tensor-scaled ternary tensors (`I2_S`, uniformly scaled `TQ1_0` / `TQ2_0`), an `F16` token embedding and
//! head (or a tied head), the bitnet.cpp attention numerics, head dimensions 32, 64, 128 and 256 and contexts of up to 7936 positions; and dense
//! block-scaled (`Q2_0`) models (a `Q2_0` embedding and head, one scale per 64 weights, `Q8_0` activations, the llama.cpp attention numerics; see
//! the module `q2`). Mixture-of-experts and hybrid models run on the CPU only.

mod q2;
mod nemotron;
mod prefill;
mod prefill_q2;
mod qwen35;

pub use prefill::PREFILL_CHUNK;

use crate::config::{ActivationType, ModelConfig, Numerics, RopeConfig, RopeMode};
use crate::GpuMode;
use crate::ops::{f16_to_f32_slice, rope_cache};
use quintrit_cuda::pack::{act_entries, interleave_rows, stack_rows};
use std::sync::Arc;
use quintrit_cuda::profile::Role;
use quintrit_cuda::layer::Prefetch;
use quintrit_cuda::{
    Activation, AttentionLayout, AttentionWorkspace, BlockScaledKernels, BlockScaledMatrix, Device, DeviceBuffer, FastAttentionKernels,
    FastAttentionWorkspace, FastBlockScaledKernels, FastHybridKernels, FastPrefillQ2, Gemv, Graph, GraphExec, HybridKernels, LayerKernels,
    NemotronKernels, PinnedBuffer, Q4_0Matrix, Q6KMatrix, Q8Matrix, QuantKernels, RopeKvLayout, RopeLayout, RopeMode as GpuRopeMode, Stream,
};
use quintrit_format::decoders::get_ternary_decoder;
use quintrit_format::transcoder::transcode_to_planar;
use quintrit_format::{
    GgufFile, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_I1_V, GGML_TYPE_I1_V_2, GGML_TYPE_I2_S,
    GGML_TYPE_I2_V, GGML_TYPE_I2_V_8, GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};

/// Context window of the GPU decoder when the caller does not choose one.
pub const DEFAULT_GPU_CONTEXT: usize = 4096;

fn err<T: std::fmt::Display>(e: T) -> String {
    e.to_string()
}

struct Scales {
    q: f32,
    k: f32,
    v: f32,
    o: f32,
    gate: f32,
    up: f32,
    down: f32,
}

struct NormInWeights {
    q: DeviceBuffer<u8>,
    k: DeviceBuffer<u8>,
    v: DeviceBuffer<u8>,
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    q_norm_in: Option<DeviceBuffer<f32>>,
    k_norm_in: Option<DeviceBuffer<f32>>,
    v_norm_in: Option<DeviceBuffer<f32>>,
    ffn_gate_norm_in: Option<DeviceBuffer<f32>>,
    ffn_up_norm_in: Option<DeviceBuffer<f32>>,
}

struct GpuLayer {
    qkv: DeviceBuffer<u8>,
    o: DeviceBuffer<u8>,
    gate_up: DeviceBuffer<u8>,
    down: DeviceBuffer<u8>,
    attn_norm: DeviceBuffer<f32>,
    ffn_norm: DeviceBuffer<f32>,
    attn_sub_norm: Option<DeviceBuffer<f32>>,
    ffn_sub_norm: Option<DeviceBuffer<f32>>,
    q_norm: Option<DeviceBuffer<f32>>,
    k_norm: Option<DeviceBuffer<f32>>,
    qkv_bias: Option<DeviceBuffer<f32>>,
    o_bias: Option<DeviceBuffer<f32>>,
    norm_in: Option<NormInWeights>,
    post_attention_norm: Option<DeviceBuffer<f32>>,
    post_ffw_norm: Option<DeviceBuffer<f32>>,
    ws: Scales,
}

pub(super) enum GpuHead {
    F16(DeviceBuffer<u16>),
    Q12(DeviceBuffer<i8>, DeviceBuffer<u8>, DeviceBuffer<u16>),
    Bf16(DeviceBuffer<u16>),
    Q2(BlockScaledMatrix),
    Q8(Q8Matrix),
    Q4_0(Q4_0Matrix),
    Q6K(Q6KMatrix),
}

struct NormInBuffers {
    gate_raw: DeviceBuffer<i32>,
    up_raw: DeviceBuffer<i32>,
    gate_sum: DeviceBuffer<i32>,
    up_sum: DeviceBuffer<i32>,
    gate_scale: DeviceBuffer<f32>,
    up_scale: DeviceBuffer<f32>,
    tmp: DeviceBuffer<f32>,
}

struct Buffers {
    h: DeviceBuffer<f32>,
    act: DeviceBuffer<i8>,
    act_sum: DeviceBuffer<i32>,
    act_scale: DeviceBuffer<f32>,
    qkv: DeviceBuffer<i32>,
    qkv_f32: Option<DeviceBuffer<f32>>,
    q: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    o_out: DeviceBuffer<i32>,
    v: DeviceBuffer<f32>,
    act_ff: DeviceBuffer<i8>,
    sum_ff: DeviceBuffer<i32>,
    cells: DeviceBuffer<i32>,
    down_out: DeviceBuffer<i32>,
    xn: DeviceBuffer<f32>,
    head_qs: DeviceBuffer<i8>,
    head_d: DeviceBuffer<f32>,
    head_bsums: DeviceBuffer<i16>,
    logits: DeviceBuffer<f32>,
    pos: DeviceBuffer<i32>,
    norm_in: Option<NormInBuffers>,
    attn_ws: Option<AttentionWorkspace>,
    fast_attn_ws: Option<FastAttentionWorkspace>,
}

/// The weights of one model on one GPU: the ternary matrices in the GPU layout, the norms, the output head and the rotary table. Immutable once loaded,
/// shared by the sessions ([`GpuModel::new_session`]) and usable from several threads.
pub struct GpuModel {
    /// The layers of a model with per-tensor scales (empty for a block-scaled model).
    layers: Vec<GpuLayer>,
    /// The weights of a block-scaled model (`layers`, `out_norm` and `head` are placeholders then).
    q2: Option<q2::Q2Weights>,
    /// The weights of a hybrid (Qwen3.5) model (`layers`, `out_norm` and `head` are placeholders then).
    hybrid: Option<qwen35::HybridWeights>,
    /// The weights of a Nemotron-H model (`layers`, `out_norm` and `head` are placeholders then).
    nemotron: Option<nemotron::NemotronWeights>,
    nemochonk: Option<crate::hybrid::nemochonk::cuda::Model>,
    udream: Option<crate::hybrid::udream::cuda::Model>,
    qwen3next: Option<crate::hybrid::qwen3next::cuda::Model>,
    out_norm: DeviceBuffer<f32>,
    head: Option<GpuHead>,
    cos_sin: DeviceBuffer<f32>,
    cos_sin_swa: Option<DeviceBuffer<f32>>,
    gemv: Gemv,
    layer: LayerKernels,
    q2_k: BlockScaledKernels,
    quant_k: QuantKernels,
    hy_k: Option<HybridKernels>,
    nem_k: Option<NemotronKernels>,
    /// The projection and the layer kernels of the batched prompt pass (see `gpu/prefill.rs`).
    prefill: quintrit_cuda::Prefill,
    prefill_layer: quintrit_cuda::PrefillLayer,
    prefill_q2: quintrit_cuda::PrefillQ2,
    prefill_hybrid: quintrit_cuda::PrefillHybrid,
    fast_attn: Option<FastAttentionKernels>,
    fast_q2: Option<FastBlockScaledKernels>,
    fast_prefill_q2: Option<FastPrefillQ2>,
    fast_hybrid: Option<FastHybridKernels>,
    device: Device,
    cfg: ModelConfig,
    rope_dims: usize,
    context: usize,
    attn_scale: f32,
    use_graph: bool,
    mode: GpuMode,
}

/// One sequence on the GPU: a KV cache, the buffers of a token and the CUDA graph that replays it. Used by one thread at a time.
pub struct GpuSession {
    nemochonk: Option<crate::hybrid::nemochonk::cuda::Session>,
    udream: Option<crate::hybrid::udream::cuda::Session>,
    qwen3next: Option<crate::hybrid::qwen3next::cuda::Session>,
    // The graph is declared first so that it is destroyed before the buffers it refers to.
    graph: Option<GraphExec>,
    /// The graph of a token without the head (see [`GpuSession::prefill`]).
    graph_prefill: Option<GraphExec>,
    k_cache: Vec<DeviceBuffer<u16>>,
    v_cache: Vec<DeviceBuffer<u16>>,
    buf: Buffers,
    /// The buffers of a chunk of the batched prompt pass, allocated on first use.
    batch: Option<prefill::BatchBuffers>,
    batch_q2: Option<prefill_q2::Q2BatchBuffers>,
    batch_hy: Option<qwen35::batch::HybridBatchBuffers>,
    batch_nm: Option<nemotron::batch::NemotronBatchBuffers>,
    q2: Option<q2::Q2Buffers>,
    hy: Option<qwen35::HybridBuffers>,
    nm: Option<nemotron::NemotronBuffers>,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
    logits_pin: PinnedBuffer<f32>,
    stream: Stream,
    context: usize,
    model: Arc<GpuModel>,
}

/// A model with a single session: the convenience the engine uses.
pub struct GpuDecoder {
    session: GpuSession,
}

struct Planar {
    data: Vec<u8>,
    scale: f32,
}

/// Validates that an embedding or output-head table has a GPU-supported type and column alignment.
pub(super) fn check_gpu_table_type(gguf: &GgufFile, name: &str, hidden: usize) -> Result<(), String> {
    let Some(t) = gguf.tensors.get(name) else {
        return Ok(());
    };
    match t.tensor_type {
        GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0 => {
            if !hidden.is_multiple_of(32) {
                return Err(format!("the hidden size ({hidden}) must be a multiple of 32 for GPU '{name}'"));
            }
            Ok(())
        }
        GGML_TYPE_Q2_0 => {
            if !hidden.is_multiple_of(64) {
                return Err(format!("the hidden size ({hidden}) must be a multiple of 64 for Q2_0 '{name}'"));
            }
            Ok(())
        }
        GGML_TYPE_PTQ1_0 => {
            if !hidden.is_multiple_of(128) {
                return Err(format!("the hidden size ({hidden}) must be a multiple of 128 for PTQ1_0 '{name}'"));
            }
            Ok(())
        }
        GGML_TYPE_Q4_K if name == "token_embd.weight" && gguf.tensors.contains_key("output.weight") => {
            if !hidden.is_multiple_of(256) {
                return Err(format!("the hidden size ({hidden}) must be a multiple of 256 for Q4_K '{name}'"));
            }
            Ok(())
        }
        GGML_TYPE_Q6_K => {
            if !hidden.is_multiple_of(256) {
                return Err(format!("the hidden size ({hidden}) must be a multiple of 256 for Q6_K '{name}'"));
            }
            Ok(())
        }
        other => Err(format!("{name} has tensor type {other}, which the GPU decoder does not support")),
    }
}

/// Packs F16 weights into 8-bit codes and signed 4-bit residuals with one F16 scale per 32 weights.
fn pack_q12(weights: &[u16]) -> Option<(Vec<i8>, Vec<u8>, Vec<u16>)> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    if !weights.len().is_multiple_of(32) {
        return None;
    }
    const BLOCKS: usize = 4096;
    let unrepresentable = AtomicBool::new(false);
    let mut qs = vec![0i8; weights.len()];
    let mut rs = vec![0u8; weights.len() / 2];
    let mut scales = vec![0u16; weights.len() / 32];
    qs.par_chunks_mut(32 * BLOCKS)
        .zip(rs.par_chunks_mut(16 * BLOCKS))
        .zip(scales.par_chunks_mut(BLOCKS))
        .zip(weights.par_chunks(32 * BLOCKS))
        .for_each(|(((qc, rc), sc), wc)| {
            for (block_index, block) in wc.chunks_exact(32).enumerate() {
                if block.iter().any(|&v| v & 0x7c00 == 0x7c00) {
                    unrepresentable.store(true, Ordering::Relaxed);
                    return;
                }
                let max = block.iter().map(|&v| crate::ops::f16_to_f32(v).abs()).fold(0.0f32, f32::max);
                let bits = crate::ops::f32_to_f16(max / 127.0);
                let d = crate::ops::f16_to_f32(bits);
                if max > 0.0 && d == 0.0 {
                    unrepresentable.store(true, Ordering::Relaxed);
                    return;
                }
                sc[block_index] = bits;
                let mut lo = 0u8;
                for (i, &v) in block.iter().enumerate() {
                    let v = crate::ops::f16_to_f32(v);
                    let u = if d > 0.0 { v / d } else { 0.0 };
                    let q = u.round().clamp(-127.0, 127.0) as i32;
                    let r = ((u - q as f32) * 16.0).round().clamp(-8.0, 7.0) as i32;
                    qc[block_index * 32 + i] = q as i8;
                    let nib = (r + 8) as u8;
                    if i % 2 == 0 { lo = nib; } else { rc[block_index * 16 + i / 2] = lo | (nib << 4); }
                }
            }
        });
    (!unrepresentable.load(Ordering::Relaxed)).then_some((qs, rs, scales))
}

#[cfg(test)]
mod q12_tests {
    use super::pack_q12;
    use crate::ops::{f16_to_f32, f32_to_f16};

    #[test]
    fn packed_values_reconstruct_and_unrepresentable_blocks_fall_back() {
        let weights: Vec<u16> = (0..96).map(|i| f32_to_f16((i as f32 - 40.0) / 37.0)).collect();
        let (qs, rs, scales) = pack_q12(&weights).unwrap();
        for i in 0..weights.len() {
            let nib = if i % 2 == 0 { rs[i / 2] & 15 } else { rs[i / 2] >> 4 };
            let d = f16_to_f32(scales[i / 32]);
            let reconstructed = d * (qs[i] as f32 + (nib as i32 - 8) as f32 / 16.0);
            assert!((reconstructed - f16_to_f32(weights[i])).abs() <= d * 0.07 + 1e-7, "weight {i}");
        }
        assert!(pack_q12(&[0x7c00; 32]).is_none());
        assert!(pack_q12(&[1; 32]).is_none());
        assert!(pack_q12(&[0; 31]).is_none());
    }
}

/// Uploads an output head tensor (`F16`, `BF16`, `Q2_0`, `Q8_0`, `Q4_0`, or `Q6_K`) onto `device`.
pub(super) fn load_gpu_head(device: &Device, gguf: &GgufFile, name: &str, vocab: usize, hidden: usize) -> Result<GpuHead, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
    if info.shape.len() != 2 || info.shape[0] != hidden || info.shape[1] != vocab {
        return Err(format!("tensor '{name}' has shape {:?}, expected [{hidden}, {vocab}]", info.shape));
    }
    let data = gguf.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
    match info.tensor_type {
        GGML_TYPE_F16 => {
            let host = gguf.get_tensor_f16(name).ok_or_else(|| format!("Missing {name}"))?;
            Ok(GpuHead::F16(device.upload(host).map_err(err)?))
        }
        GGML_TYPE_BF16 => {
            let host: Vec<u16> = data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Ok(GpuHead::Bf16(device.upload(&host).map_err(err)?))
        }
        GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 => {
            let (packed, scales) = q2::q2_tensor(gguf, name, vocab, hidden)?;
            Ok(GpuHead::Q2(BlockScaledMatrix::new(device, &packed, &scales, vocab, hidden).map_err(err)?))
        }
        GGML_TYPE_Q8_0 => {
            let mut qs = Vec::with_capacity(vocab * hidden);
            let mut scales = Vec::with_capacity(vocab * (hidden / 32));
            for b in data.chunks_exact(34) {
                scales.push(u16::from_le_bytes([b[0], b[1]]));
                qs.extend(b[2..].iter().map(|&v| v as i8));
            }
            Ok(GpuHead::Q8(Q8Matrix::new(device, &qs, &scales, vocab, hidden).map_err(err)?))
        }
        GGML_TYPE_Q4_0 => {
            let mut qs = Vec::with_capacity(vocab * (hidden / 2));
            let mut scales = Vec::with_capacity(vocab * (hidden / 32));
            for b in data.chunks_exact(18) {
                scales.push(u16::from_le_bytes([b[0], b[1]]));
                qs.extend_from_slice(&b[2..]);
            }
            Ok(GpuHead::Q4_0(Q4_0Matrix::new(device, &qs, &scales, vocab, hidden).map_err(err)?))
        }
        GGML_TYPE_Q6_K => Ok(GpuHead::Q6K(Q6KMatrix::from_gguf(device, data, vocab, hidden).map_err(err)?)),
        other => Err(format!("output head '{name}' has unsupported tensor type {other}")),
    }
}

/// Uploads an optional 1D tensor (`F32`, `F16`, or `BF16`) as `f32` onto `device`.
pub(super) fn upload_opt_f32(device: &Device, gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Option<DeviceBuffer<f32>>, String> {
    if !gguf.tensors.contains_key(name) {
        return Ok(None);
    }
    let v = gguf.get_tensor_f32_cast(name).ok_or_else(|| format!("Unsupported type or invalid data for '{name}'"))?;
    if v.len() != expected_len {
        return Err(format!("tensor '{name}' has {} elements, expected {expected_len}", v.len()));
    }
    Ok(Some(device.upload(&v).map_err(err)?))
}

/// Builds a stacked `[q | k | v]` bias vector if any of Q/K/V biases exist in layer `l`, filling absent parts with zero.
pub(super) fn upload_qkv_bias(device: &Device, gguf: &GgufFile, l: usize, q_dim: usize, kv_dim: usize) -> Result<Option<DeviceBuffer<f32>>, String> {
    let qn = format!("blk.{l}.attn_q.bias");
    let kn = format!("blk.{l}.attn_k.bias");
    let vn = format!("blk.{l}.attn_v.bias");
    let has_any = [&qn, &kn, &vn].iter().any(|n| gguf.tensors.contains_key(n.as_str()));
    if !has_any {
        return Ok(None);
    }
    let mut stacked = vec![0.0f32; q_dim + 2 * kv_dim];
    for (name, offset, len) in [(&qn, 0, q_dim), (&kn, q_dim, kv_dim), (&vn, q_dim + kv_dim, kv_dim)] {
        if gguf.tensors.contains_key(name.as_str()) {
            let v = gguf.get_tensor_f32_cast(name).ok_or_else(|| format!("Unsupported type or invalid data for '{name}'"))?;
            if v.len() != len {
                return Err(format!("tensor '{name}' has {} elements, expected {len}", v.len()));
            }
            stacked[offset..offset + len].copy_from_slice(&v);
        }
    }
    Ok(Some(device.upload(&stacked).map_err(err)?))
}

fn planar(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<Planar, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
    if info.shape.len() != 2 || info.shape[0] != cols || info.shape[1] != rows {
        return Err(format!("tensor '{name}' has shape {:?}, expected [{cols}, {rows}]", info.shape));
    }
    if !matches!(
        info.tensor_type,
        GGML_TYPE_I2_S
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_I1_V
            | GGML_TYPE_I1_V_2
            | GGML_TYPE_I2_V
            | GGML_TYPE_I2_V_8
    ) {
        return Err("mixed-precision transformer block projections run on the CPU only".into());
    }
    let data = gguf.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
    let scale = match gguf.get_tensor_scale(name) {
        Some(s) => s,
        None if matches!(info.tensor_type, GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0) => {
            return Err(format!("Tensor '{name}' has differing per-block scales, which a per-tensor weight scale cannot represent"));
        }
        None if matches!(
            info.tensor_type,
            GGML_TYPE_I1_V | GGML_TYPE_I1_V_2 | GGML_TYPE_I2_V | GGML_TYPE_I2_V_8
        ) =>
        {
            return Err(format!("VLUT tensor '{name}' is missing its companion F32 '.scale' tensor"));
        }
        None => 1.0,
    };
    let decoder = get_ternary_decoder(info.tensor_type)?;
    Ok(Planar { data: transcode_to_planar(decoder, data, rows, cols)?, scale })
}

impl GpuModel {
    /// Context window the decoder uses for a model: the model's maximum, at most 7936 positions and `limit` (if given), rounded down to a multiple of
    /// 256. The multiple of 256 keeps the padded length of the attended axis, which the CPU runtime derives from its own cache length, identical.
    pub fn context_for(config: &ModelConfig, limit: Option<usize>) -> usize {
        let want = config.max_position_embeddings.min(limit.unwrap_or(DEFAULT_GPU_CONTEXT)).min(quintrit_cuda::layer::MAX_CONTEXT);
        if want >= 256 { want / 256 * 256 } else { want }
    }

    /// Checks that the GPU decoder can run the model; the error says why not.
    pub fn check_supported(config: &ModelConfig, gguf: &GgufFile) -> Result<(), String> {
        use crate::config::ModelArchitecture::*;
        if config.architecture == NemoChonk {
            return crate::hybrid::nemochonk::validate(gguf, config);
        }
        if config.architecture == Udream {
            return crate::hybrid::udream::validate(gguf, config);
        }
        if matches!(config.architecture, Qwen3Next | Qwen35Moe) {
            return crate::hybrid::qwen3next::validate(gguf, config);
        }
        if q2::is_block_scaled(gguf) {
            return match config.architecture {
                Qwen35 => qwen35::check_supported(config, gguf),
                NemotronHMoe => nemotron::check_supported(config, gguf),
                _ => q2::check_supported(config, gguf),
            };
        }
        if matches!(config.architecture, Qwen35 | NemotronHMoe) {
            return Err("hybrid and mixture-of-experts models run on the CPU only".into());
        }
        if !(2..=256).contains(&config.head_dim) || !config.head_dim.is_multiple_of(2) {
            return Err(format!("head dimension {} is not supported on the GPU (even 2..=256)", config.head_dim));
        }
        if config.num_attention_heads % config.num_key_value_heads != 0 {
            return Err("the number of query heads must be a multiple of the number of key-value heads".into());
        }
        if !config.hidden_size.is_multiple_of(32) {
            return Err("the hidden size must be a multiple of 32".into());
        }
        for l in 0..config.num_hidden_layers {
            for proj in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                let name = format!("blk.{l}.{proj}.weight");
                if let Some(t) = gguf.tensors.get(&name) {
                    if !matches!(
                        t.tensor_type,
                        GGML_TYPE_I2_S
                            | GGML_TYPE_TQ1_0
                            | GGML_TYPE_TQ2_0
                            | GGML_TYPE_I1_V
                            | GGML_TYPE_I1_V_2
                            | GGML_TYPE_I2_V
                            | GGML_TYPE_I2_V_8
                    ) {
                        return Err("mixed-precision transformer block projections run on the CPU only".into());
                    }
                }
            }
        }
        if !gguf.tensors.contains_key("token_embd.weight") {
            return Err("Missing token_embd.weight".into());
        }
        check_gpu_table_type(gguf, "token_embd.weight", config.hidden_size)?;
        check_gpu_table_type(gguf, "output.weight", config.hidden_size)?;
        Ok(())
    }

    /// Loads the model onto GPU `ordinal` in [`GpuMode::Fast`] (default). `limit` bounds the context window (see [`GpuModel::context_for`]).
    pub fn load(gguf: &GgufFile, config: &ModelConfig, ordinal: usize, limit: Option<usize>) -> Result<GpuModel, String> {
        Self::load_with_mode(gguf, config, ordinal, limit, GpuMode::Fast)
    }

    /// Loads the model onto GPU `ordinal` with the requested [`GpuMode`]. `limit` bounds the context window (see [`GpuModel::context_for`]).
    pub fn load_with_mode(gguf: &GgufFile, config: &ModelConfig, ordinal: usize, limit: Option<usize>, mode: GpuMode) -> Result<GpuModel, String> {
        Self::check_supported(config, gguf)?;
        let device = Device::open(ordinal).map_err(err)?;
        let gemv = Gemv::new(&device).map_err(err)?;
        let layer = LayerKernels::new(&device).map_err(err)?;
        let context = Self::context_for(config, limit);

        let (hidden, inter) = (config.hidden_size, config.intermediate_size);
        let (hd, qh, kvh) = (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let hybrid = config.architecture == crate::config::ModelArchitecture::Qwen35;
        let nemotron_arch = config.architecture == crate::config::ModelArchitecture::NemotronHMoe;
        // A hybrid model rotates with the rope parameters of the file as they are, the other models take the base frequency and the width from the head.
        let rope = if hybrid { config.rope } else { RopeConfig { freq_base: config.rope_theta, n_dims: config.rope.n_dims.min(hd), ..config.rope } };
        let rope_dims = rope.n_dims;

        let upload_f32 = |name: &str| -> Result<DeviceBuffer<f32>, String> {
            let v = gguf.get_tensor_f32_cast(name).ok_or_else(|| format!("Missing {name}"))?;
            device.upload(&v).map_err(err)
        };
        let is_nemochonk = config.architecture == crate::config::ModelArchitecture::NemoChonk;
        let is_udream = config.architecture == crate::config::ModelArchitecture::Udream;
        let is_qwen3next = matches!(
            config.architecture,
            crate::config::ModelArchitecture::Qwen3Next | crate::config::ModelArchitecture::Qwen35Moe
        );
        let nemochonk = if is_nemochonk { Some(crate::hybrid::nemochonk::cuda::Model::load(gguf, config, &device)?) } else { None };
        let udream = if is_udream { Some(crate::hybrid::udream::cuda::Model::load(gguf, config, &device)?) } else { None };
        let qwen3next = if is_qwen3next { Some(crate::hybrid::qwen3next::cuda::Model::load(gguf, config, &device)?) } else { None };
        let block_scaled = is_nemochonk || is_udream || is_qwen3next || q2::is_block_scaled(gguf);
        let hybrid_weights = if block_scaled && hybrid { Some(qwen35::load(gguf, config, &device)?) } else { None };
        let nemotron_weights = if block_scaled && nemotron_arch { Some(nemotron::load(gguf, config, &device)?) } else { None };
        let q2_weights = if block_scaled && !hybrid && !nemotron_arch && !is_nemochonk && !is_udream && !is_qwen3next { Some(q2::load(gguf, config, &device)?) } else { None };
        let per_tensor_layers = if block_scaled { 0 } else { config.num_hidden_layers };
        let mut layers = Vec::with_capacity(per_tensor_layers);
        for l in 0..per_tensor_layers {
            let name = |n: &str| format!("blk.{l}.{n}.weight");
            let (q, k, v) = (
                planar(gguf, &name("attn_q"), q_dim, hidden)?,
                planar(gguf, &name("attn_k"), kv_dim, hidden)?,
                planar(gguf, &name("attn_v"), kv_dim, hidden)?,
            );
            let o = planar(gguf, &name("attn_output"), hidden, q_dim)?;
            let gate = planar(gguf, &name("ffn_gate"), inter, hidden)?;
            let up = planar(gguf, &name("ffn_up"), inter, hidden)?;
            let down = planar(gguf, &name("ffn_down"), hidden, inter)?;
            let row_bytes = quintrit_cuda::pack::row_bytes(hidden);
            let qkv_buf = device.upload(&stack_rows(&[&q.data, &k.data, &v.data])).map_err(err)?;
            let gate_up_buf = device.upload(&interleave_rows(&gate.data, &up.data, row_bytes)).map_err(err)?;
            let attn_sub_norm = upload_opt_f32(&device, gguf, &name("attn_sub_norm"), q_dim)?
                .or(upload_opt_f32(&device, gguf, &name("attn_output_norm_in"), q_dim)?);
            let ffn_sub_norm = upload_opt_f32(&device, gguf, &name("ffn_sub_norm"), inter)?
                .or(upload_opt_f32(&device, gguf, &name("ffn_down_norm_in"), inter)?);
            let q_norm_in = upload_opt_f32(&device, gguf, &name("attn_q_norm_in"), hidden)?;
            let k_norm_in = upload_opt_f32(&device, gguf, &name("attn_k_norm_in"), hidden)?;
            let v_norm_in = upload_opt_f32(&device, gguf, &name("attn_v_norm_in"), hidden)?;
            let ffn_gate_norm_in = upload_opt_f32(&device, gguf, &name("ffn_gate_norm_in"), hidden)?;
            let ffn_up_norm_in = upload_opt_f32(&device, gguf, &name("ffn_up_norm_in"), hidden)?;
            let has_norm_in = q_norm_in.is_some()
                || k_norm_in.is_some()
                || v_norm_in.is_some()
                || ffn_gate_norm_in.is_some()
                || ffn_up_norm_in.is_some();
            let norm_in = if has_norm_in {
                Some(NormInWeights {
                    q: device.upload(&q.data).map_err(err)?,
                    k: device.upload(&k.data).map_err(err)?,
                    v: device.upload(&v.data).map_err(err)?,
                    gate: device.upload(&gate.data).map_err(err)?,
                    up: device.upload(&up.data).map_err(err)?,
                    q_norm_in,
                    k_norm_in,
                    v_norm_in,
                    ffn_gate_norm_in,
                    ffn_up_norm_in,
                })
            } else {
                None
            };
            let post_attention_norm = upload_opt_f32(&device, gguf, &name("post_attention_norm"), hidden)?;
            let post_ffw_norm = upload_opt_f32(&device, gguf, &name("post_ffw_norm"), hidden)?;
            layers.push(GpuLayer {
                qkv: qkv_buf,
                o: device.upload(&o.data).map_err(err)?,
                gate_up: gate_up_buf,
                down: device.upload(&down.data).map_err(err)?,
                attn_norm: upload_f32(&name("attn_norm"))?,
                ffn_norm: upload_f32(&name("ffn_norm"))?,
                attn_sub_norm,
                ffn_sub_norm,
                q_norm: if config.qk_norm { Some(upload_f32(&name("attn_q_norm"))?) } else { None },
                k_norm: if config.qk_norm { Some(upload_f32(&name("attn_k_norm"))?) } else { None },
                qkv_bias: upload_qkv_bias(&device, gguf, l, q_dim, kv_dim)?,
                o_bias: upload_opt_f32(&device, gguf, &format!("blk.{l}.attn_output.bias"), hidden)?,
                norm_in,
                post_attention_norm,
                post_ffw_norm,
                ws: Scales { q: q.scale, k: k.scale, v: v.scale, o: o.scale, gate: gate.scale, up: up.scale, down: down.scale },
            });
        }
        let (out_norm, head) = if block_scaled {
            // The block-scaled weights carry their own norm and head.
            (device.alloc_zeroed::<f32>(1).map_err(err)?, None)
        } else {
            let out_norm = upload_f32("output_norm.weight")?;
            let head_name = if gguf.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
            // These are the geometries for which the compressed head passed the quality and performance gates.
            let supported_shape = (config.architecture == crate::config::ModelArchitecture::BitNet && hidden == 2560 && config.vocab_size == 128256 && config.num_hidden_layers == 30)
                || (config.architecture == crate::config::ModelArchitecture::Falcon3 && hidden == 3072 && config.vocab_size == 131072 && config.num_hidden_layers == 40);
            let can_compress = gguf.tensors.get(head_name).is_some_and(|t| t.tensor_type == GGML_TYPE_F16 && t.shape.as_slice() == [hidden, config.vocab_size]);
            let head = if mode == GpuMode::Fast && supported_shape && can_compress {
                let weights = gguf.get_tensor_f16(head_name).ok_or_else(|| format!("Missing {head_name}"))?;
                if let Some((qs, rs, scales)) = pack_q12(weights) {
                    GpuHead::Q12(device.upload(&qs).map_err(err)?, device.upload(&rs).map_err(err)?, device.upload(&scales).map_err(err)?)
                } else {
                    load_gpu_head(&device, gguf, head_name, config.vocab_size, hidden)?
                }
            } else {
                load_gpu_head(&device, gguf, head_name, config.vocab_size, hidden)?
            };
            (out_norm, Some(head))
        };
        let active_head = q2_weights.as_ref().map(|w| &w.head).or(head.as_ref());
        let q2_has_had = q2_weights.as_ref().is_some_and(|w| w.has_hadamard);
        let hy_k = if matches!(active_head, Some(GpuHead::Bf16(_))) || q2_has_had {
            Some(HybridKernels::new(&device).map_err(err)?)
        } else {
            None
        };
        let nem_k = if matches!(active_head, Some(GpuHead::Q8(_))) || config.num_nextn_predict_layers > 0 { Some(NemotronKernels::new(&device).map_err(err)?) } else { None };
        let q2_k = BlockScaledKernels::new(&device).map_err(err)?;
        let quant_k = QuantKernels::new(&device).map_err(err)?;

        // The cos / sin pairs of every position, built on the host with the CPU runtime's own routine (so with the platform's libm, as the CPU path does).
        // A model without rotary embedding (Nemotron-H) has no table.
        let rope_dims = if nemotron_arch { 0 } else { rope_dims };
        let mut table = Vec::with_capacity(context * rope_dims + 1);
        let mut c = Vec::new();
        if !nemotron_arch {
            for p in 0..context {
                rope_cache(p, &rope, &mut c);
                table.extend_from_slice(&c);
            }
        }
        table.push(0.0);
        let cos_sin = device.upload(&table).map_err(err)?;
        let has_swa = (0..config.num_hidden_layers).any(|l| config.is_sliding_window_layer(l));
        let cos_sin_swa = if !nemotron_arch && has_swa {
            let swa_idx = (0..config.num_hidden_layers).find(|&l| config.is_sliding_window_layer(l)).unwrap();
            let rope_swa = config.layer_rope(swa_idx);
            let mut swa_table = Vec::with_capacity(context * rope_dims + 1);
            for p in 0..context {
                rope_cache(p, &rope_swa, &mut c);
                swa_table.extend_from_slice(&c);
            }
            swa_table.push(0.0);
            Some(device.upload(&swa_table).map_err(err)?)
        } else {
            None
        };

        let (fast_attn, fast_q2, fast_prefill_q2, fast_hybrid) = if mode == GpuMode::Fast {
            let need_fast_hy = hybrid_weights.is_some()
                || nemotron_weights.is_some()
                || q2_has_had
                || matches!(active_head, Some(GpuHead::Bf16(_)) | Some(GpuHead::Q8(_)));
            (
                Some(FastAttentionKernels::new(&device).map_err(err)?),
                Some(FastBlockScaledKernels::new(&device).map_err(err)?),
                if block_scaled { Some(FastPrefillQ2::new(&device).map_err(err)?) } else { None },
                if need_fast_hy { Some(FastHybridKernels::new(&device).map_err(err)?) } else { None },
            )
        } else {
            (None, None, None, None)
        };

        Ok(GpuModel {
            layers,
            q2: q2_weights,
            hybrid: hybrid_weights,
            nemotron: nemotron_weights,
            nemochonk,
            udream,
            qwen3next,
            out_norm,
            head,
            cos_sin,
            cos_sin_swa,
            gemv,
            layer,
            q2_k,
            quant_k,
            hy_k,
            nem_k,
            prefill: quintrit_cuda::Prefill::new(&device).map_err(err)?,
            prefill_layer: quintrit_cuda::PrefillLayer::new(&device).map_err(err)?,
            prefill_q2: quintrit_cuda::PrefillQ2::new(&device).map_err(err)?,
            prefill_hybrid: quintrit_cuda::PrefillHybrid::new(&device).map_err(err)?,
            fast_attn,
            fast_q2,
            fast_prefill_q2,
            fast_hybrid,
            device,
            cfg: config.clone(),
            rope_dims,
            context,
            attn_scale: 1.0 / (hd as f32).sqrt(),
            use_graph: !is_nemochonk && !is_udream && !is_qwen3next && std::env::var("QUINTRIT_CUDA_GRAPH").map(|v| v != "0").unwrap_or(true),
            mode,
        })
    }

    /// Execution mode of this GPU model ([`GpuMode::Fast`] or [`GpuMode::Exact`]).
    pub fn mode(&self) -> GpuMode {
        self.mode
    }

    /// True when this GPU model runs in [`GpuMode::Exact`] (bit-identical to the CPU path).
    pub fn is_exact(&self) -> bool {
        self.mode == GpuMode::Exact
    }

    /// The largest context window a session of this model can have (a multiple of 256, or the model's maximum below 256).
    pub fn max_context(&self) -> usize {
        self.context
    }

    pub(crate) fn nemochonk_embedding(&self) -> Option<crate::hybrid::HostEmbedding> {
        self.nemochonk.as_ref().map(|model| model.embedding())
    }

    pub(crate) fn udream_embedding(&self) -> Option<crate::hybrid::HostEmbedding> {
        self.udream.as_ref().map(|model| model.embedding())
    }

    pub(crate) fn qwen3next_embedding(&self) -> Option<crate::hybrid::HostEmbedding> {
        self.qwen3next.as_ref().map(|model| model.embedding())
    }

    /// The configuration of the model.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Name of the GPU.
    pub fn device_name(&self) -> &str {
        &self.device.info().name
    }

    /// Index of the GPU in the driver's enumeration.
    pub fn device_ordinal(&self) -> usize {
        self.device.info().ordinal
    }

    /// Free and total memory of the GPU in bytes.
    pub fn memory_info(&self) -> Result<(u64, u64), String> {
        self.device.memory_info().map_err(err)
    }

    /// Creates a session with a context window of `context` positions (default and maximum: [`GpuModel::max_context`]; rounded down to a multiple of 256).
    /// A session holds the KV cache (`2 x layers x kv heads x context x head dim x 2` bytes) and the buffers of one token on the device.
    pub fn new_session(self: &Arc<Self>, context: Option<usize>) -> Result<GpuSession, String> {
        let config = &self.cfg;
        let device = &self.device;
        let want = context.unwrap_or(self.context).min(self.context);
        let context = if want >= 256 { want / 256 * 256 } else { want };
        if context == 0 {
            return Err("the context window of a session must hold at least one position".into());
        }
        let stream = device.create_stream().map_err(err)?;
        let (hidden, inter) = (config.hidden_size, config.intermediate_size);
        let (hd, qh, kvh) = (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let cache_elems = kvh * context * hd;
        let (mut k_cache, mut v_cache) = (Vec::new(), Vec::new());
        // A hybrid model has a KV cache in its attention layers only; a looped transformer has one slot per logical layer.
        let cache_layers = match (&self.hybrid, &self.nemotron) {
            (Some(h), _) => h.attn_layers(),
            (_, Some(n)) => n.attn_layers(),
            _ if self.nemochonk.is_some() || self.udream.is_some() || self.qwen3next.is_some() => 0,
            _ => config.logical_layers(),
        };
        for _ in 0..cache_layers {
            k_cache.push(device.alloc_zeroed::<u16>(cache_elems).map_err(err)?);
            v_cache.push(device.alloc_zeroed::<u16>(cache_elems).map_err(err)?);
        }
        let need_qkv_f32 = self.layers.iter().any(|l| l.q_norm.is_some() || l.qkv_bias.is_some() || l.norm_in.is_some());
        let need_norm_in = self.layers.iter().any(|l| l.norm_in.is_some() || l.post_attention_norm.is_some() || l.post_ffw_norm.is_some());
        let act_cols = hidden.max(q_dim);
        let buf = Buffers {
            h: device.alloc_zeroed(hidden).map_err(err)?,
            act: device.alloc_zeroed(act_entries(act_cols) * 8).map_err(err)?,
            act_sum: device.alloc_zeroed(1).map_err(err)?,
            act_scale: device.alloc_zeroed(1).map_err(err)?,
            qkv: device.alloc_zeroed(q_dim + 2 * kv_dim).map_err(err)?,
            qkv_f32: if need_qkv_f32 { Some(device.alloc_zeroed(q_dim + 2 * kv_dim).map_err(err)?) } else { None },
            q: device.alloc_zeroed(q_dim).map_err(err)?,
            attn: device.alloc_zeroed(q_dim).map_err(err)?,
            o_out: device.alloc_zeroed(hidden).map_err(err)?,
            v: device.alloc_zeroed(inter).map_err(err)?,
            act_ff: device.alloc_zeroed(act_entries(inter) * 8).map_err(err)?,
            sum_ff: device.alloc_zeroed(1).map_err(err)?,
            cells: device.alloc_zeroed(2).map_err(err)?,
            down_out: device.alloc_zeroed(hidden).map_err(err)?,
            xn: device.alloc_zeroed(hidden).map_err(err)?,
            head_qs: device.alloc_zeroed(hidden).map_err(err)?,
            head_d: device.alloc_zeroed(hidden / 32).map_err(err)?,
            head_bsums: device.alloc_zeroed((hidden / 256).max(1) * 16).map_err(err)?,
            logits: device.alloc_zeroed(config.vocab_size).map_err(err)?,
            pos: device.alloc_zeroed(1).map_err(err)?,
            norm_in: if need_norm_in {
                Some(NormInBuffers {
                    gate_raw: device.alloc_zeroed(inter).map_err(err)?,
                    up_raw: device.alloc_zeroed(inter).map_err(err)?,
                    gate_sum: device.alloc_zeroed(1).map_err(err)?,
                    up_sum: device.alloc_zeroed(1).map_err(err)?,
                    gate_scale: device.alloc_zeroed(1).map_err(err)?,
                    up_scale: device.alloc_zeroed(1).map_err(err)?,
                    tmp: device.alloc_zeroed(hidden).map_err(err)?,
                })
            } else {
                None
            },
            attn_ws: if self.mode == GpuMode::Exact {
                Some(AttentionWorkspace::new(device, config.num_attention_heads, config.head_dim).map_err(err)?)
            } else {
                None
            },
            fast_attn_ws: if self.mode == GpuMode::Fast {
                Some(FastAttentionWorkspace::new(device, config.num_attention_heads, config.head_dim).map_err(err)?)
            } else {
                None
            },
        };
        let q2 = match &self.q2 {
            Some(w) => {
                let has_attn_sub = w.layers.iter().any(|l| l.attn_sub_norm.is_some());
                let has_ffn_sub = w.layers.iter().any(|l| l.ffn_sub_norm.is_some());
                Some(q2::Q2Buffers::new(device, config, has_attn_sub, has_ffn_sub, w.has_hadamard)?)
            }
            None => None,
        };
        let hy = match &self.hybrid {
            Some(w) => Some(qwen35::HybridBuffers::new(device, config, w, context)?),
            None => None,
        };
        let nm = match &self.nemotron {
            Some(w) => Some(nemotron::NemotronBuffers::new(device, config, w)?),
            None => None,
        };
        let nemochonk = self.nemochonk.as_ref()
            .map(|w| w.new_session(device, config, context)).transpose()?;
        let udream = self.udream.as_ref()
            .map(|w| w.new_session(device, config, context)).transpose()?;
        let qwen3next = self.qwen3next.as_ref()
            .map(|w| w.new_session(device, context)).transpose()?;
        Ok(GpuSession {
            nemochonk,
            udream,
            qwen3next,
            graph: None,
            graph_prefill: None,
            k_cache,
            v_cache,
            buf,
            batch: None,
            batch_q2: None,
            batch_hy: None,
            batch_nm: None,
            q2,
            hy,
            nm,
            emb_pin: device.alloc_pinned(hidden).map_err(err)?,
            pos_pin: device.alloc_pinned(1).map_err(err)?,
            logits_pin: device.alloc_pinned(config.vocab_size).map_err(err)?,
            stream,
            context,
            model: self.clone(),
        })
    }
}

impl GpuSession {
    /// Time of the device work of one token (the CUDA graph, without the host steps) at position `pos`, in milliseconds: `blocks` blocks of `iterations`
    /// replays each, the time of each block divided by `iterations`. The caller has computed the positions before `pos`; this replays the token at `pos`
    /// (it overwrites the cache entry of that position with the same values).
    pub fn time_token(&mut self, embedding: &[u16], pos: usize, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        let mut logits = vec![0f32; self.model.cfg.vocab_size];
        self.forward(embedding, pos, &mut logits)?;
        self.time_graph(blocks, iterations)
    }

    /// [`GpuSession::time_token`] for a block-scaled model, whose embedding row is given as F32 values.
    pub fn time_token_f32(&mut self, embedding: &[f32], pos: usize, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        let mut logits = vec![0f32; self.model.cfg.vocab_size];
        self.forward_f32(embedding, pos, &mut logits)?;
        self.time_graph(blocks, iterations)
    }

    /// Runs single-token attention in the model's [`GpuMode`] (`fast_attn` in `Fast`, bit-exact `layer.attention[_f32]` in `Exact`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_attention(
        &self,
        layout: AttentionLayout,
        f32_values: bool,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> quintrit_cuda::Result<()> {
        if let (Some(fa), Some(ws)) = (&self.model.fast_attn, &self.buf.fast_attn_ws) {
            fa.attention(&self.stream, layout, self.model.attn_scale, k_cache, v_cache, q, out, &self.buf.pos, ws)
        } else {
            let ws = self.buf.attn_ws.as_ref().expect("exact attention workspace");
            if f32_values {
                self.model.layer.attention_f32(&self.stream, layout, self.model.attn_scale, k_cache, v_cache, q, out, &self.buf.pos, ws)
            } else {
                self.model.layer.attention(&self.stream, layout, self.model.attn_scale, k_cache, v_cache, q, out, &self.buf.pos, ws)
            }
        }
    }

    /// Runs single-token Flash-Decoding attention fusing `Q8_0` quantization directly into `(qs, d)` (`GpuMode::Fast` only).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_attention_q8(
        &self,
        layout: AttentionLayout,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        qs: &DeviceBuffer<i8>,
        d: &DeviceBuffer<f32>,
    ) -> quintrit_cuda::Result<()> {
        let fa = self.model.fast_attn.as_ref().expect("fast_attn loaded for Fast mode");
        let ws = self.buf.fast_attn_ws.as_ref().expect("fast_attn_ws allocated for Fast mode");
        fa.attention_q8(&self.stream, layout, self.model.attn_scale, k_cache, v_cache, q, qs, d, &self.buf.pos, ws)
    }

    /// Runs batched prompt attention in the model's [`GpuMode`] (`fast_attn.attention_batch` in `Fast`, `prefill_layer.attention[_f32]` in `Exact`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_attention_batch(
        &self,
        tokens: usize,
        layout: AttentionLayout,
        f32_values: bool,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos: &DeviceBuffer<i32>,
        exact_ws: Option<&quintrit_cuda::AttentionBatchWorkspace>,
    ) -> quintrit_cuda::Result<()> {
        if let Some(fa) = &self.model.fast_attn {
            fa.attention_batch(&self.stream, tokens, layout, self.model.attn_scale, k_cache, v_cache, q, out, pos)
        } else {
            let ws = exact_ws.expect("exact batch attention workspace");
            if f32_values {
                self.model.prefill_layer.attention_f32(&self.stream, tokens, layout, self.model.attn_scale, k_cache, v_cache, q, out, pos, ws)
            } else {
                self.model.prefill_layer.attention(&self.stream, tokens, layout, self.model.attn_scale, k_cache, v_cache, q, out, pos, ws)
            }
        }
    }

    /// Records the device work of one token, whichever kind of model it is.
    fn enqueue_any(&self, head: bool) -> quintrit_cuda::Result<()> {
        if self.model.nemotron.is_some() {
            self.enqueue_nemotron(head)
        } else if self.model.hybrid.is_some() {
            self.enqueue_qwen35(head)
        } else if self.model.q2.is_some() {
            self.enqueue_q2(head)
        } else {
            self.enqueue(head)
        }
    }

    fn time_graph(&mut self, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        if self.model.nemochonk.is_some() || self.model.udream.is_some() || self.model.qwen3next.is_some() {
            return Err("this decoder manages state on the host and has no whole-token CUDA graph to time".into());
        }
        if !self.model.use_graph {
            return Err("timing needs the CUDA graph (QUINTRIT_CUDA_GRAPH is 0)".into());
        }
        let graph = self.graph.as_ref().ok_or("no graph")?;
        let (start, stop) = (self.model.device.create_event().map_err(err)?, self.model.device.create_event().map_err(err)?);
        // Warm-up: clocks and caches.
        for _ in 0..iterations.min(50) {
            graph.launch(&self.stream).map_err(err)?;
        }
        self.stream.synchronize().map_err(err)?;
        let mut out = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            self.stream.record(&start).map_err(err)?;
            for _ in 0..iterations {
                graph.launch(&self.stream).map_err(err)?;
            }
            self.stream.record(&stop).map_err(err)?;
            stop.synchronize().map_err(err)?;
            out.push(stop.elapsed_ms_since(&start).map_err(err)? as f64 / iterations as f64);
        }
        Ok(out)
    }

    /// Positions the KV cache holds.
    pub fn context(&self) -> usize {
        self.context
    }

    /// The model the session belongs to.
    pub fn model(&self) -> &Arc<GpuModel> {
        &self.model
    }

    /// The L2 prefetch of the start of the matrix `w` (`rows` x `cols`) for the quantization kernel that precedes its projection, as the device profile allows.
    fn prefetch(&self, w: &DeviceBuffer<u8>, rows: usize, cols: usize) -> Option<Prefetch> {
        let limit = self.model.gemv.profile().prefetch_rows as usize;
        (limit > 0).then(|| Prefetch { base: w.ptr(), row_bytes: quintrit_cuda::pack::row_bytes(cols), rows: rows.min(limit) })
    }

    /// Records the device work of one token (the position comes from device memory).
    fn enqueue(&self, head: bool) -> quintrit_cuda::Result<()> {
        let c = &self.model.cfg;
        let st = &self.stream;
        let b = &self.buf;
        let (hidden, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let eps = c.rms_norm_eps;
        let activation_id = match c.hidden_act {
            ActivationType::Silu => 0i32,
            ActivationType::Relu2 => 1i32,
            ActivationType::Gelu => 2i32,
        };
        let activation = match c.hidden_act {
            ActivationType::Silu => Activation::Silu,
            ActivationType::Relu2 => Activation::Relu2,
            ActivationType::Gelu => Activation::Gelu,
        };
        let rows = q_dim + 2 * kv_dim;
        let n = self.model.layers.len();
        let rope_cfg = {
            let rope = RopeConfig { freq_base: c.rope_theta, n_dims: c.rope.n_dims.min(hd), ..c.rope };
            rope.mode
        };

        let rq = |x: &DeviceBuffer<f32>, gamma: Option<&DeviceBuffer<f32>>, act: &DeviceBuffer<i8>, sum: &DeviceBuffer<i32>, cols: usize, res: Option<(&DeviceBuffer<i32>, f32)>, pf| -> quintrit_cuda::Result<()> {
            if let Some(fk) = &self.model.fast_q2 {
                fk.rms_quant(st, x, gamma, act, sum, &b.act_scale, cols, eps, res, pf)
            } else {
                self.model.layer.rms_quant(st, x, gamma, act, sum, &b.act_scale, cols, eps, res, pf)
            }
        };
        let pf_qkv = |l: usize| self.prefetch(&self.model.layers[l].qkv, rows, hidden);
        if self.model.layers[0].norm_in.is_none() {
            rq(&b.h, Some(&self.model.layers[0].attn_norm), &b.act, &b.act_sum, hidden, None, pf_qkv(0))?;
        }
        for (l, w) in self.model.layers.iter().enumerate() {
            let layer_cs = if c.is_sliding_window_layer(l) {
                self.model.cos_sin_swa.as_ref().unwrap_or(&self.model.cos_sin)
            } else {
                &self.model.cos_sin
            };
            let attn_layout = AttentionLayout {
                q_heads: qh,
                kv_heads: kvh,
                head_dim: hd,
                cache_len: self.context,
                max_len: self.context,
                sliding_window: c.layer_sliding_window(l).unwrap_or(0),
            };
            if let Some(ni) = &w.norm_in {
                let nb = b.norm_in.as_ref().expect("allocated for norm_in");
                let qkv_f = b.qkv_f32.as_ref().expect("allocated for norm_in");
                // Pre-attention RMSNorm into nb.tmp
                self.model.q2_k.rms_norm_rows(st, &b.h, 0, &w.attn_norm, &nb.tmp, 0, 1, hidden, eps)?;
                // Separate Q, K, V projections with per-projection norm_in
                rq(&nb.tmp, ni.q_norm_in.as_ref(), &b.act, &b.act_sum, hidden, None, None)?;
                self.model.gemv.plain(st, Role::Output, q_dim, hidden, &ni.q, &b.act, &b.act_sum, &b.qkv)?;
                self.model.layer.post_scale_copy(st, &b.qkv, &b.act_sum, &b.act_scale, w.ws.q, qkv_f, 0, q_dim)?;
                rq(&nb.tmp, ni.k_norm_in.as_ref(), &b.act, &b.act_sum, hidden, None, None)?;
                self.model.gemv.plain(st, Role::Output, kv_dim, hidden, &ni.k, &b.act, &b.act_sum, &b.qkv)?;
                self.model.layer.post_scale_copy(st, &b.qkv, &b.act_sum, &b.act_scale, w.ws.k, qkv_f, q_dim, kv_dim)?;
                rq(&nb.tmp, ni.v_norm_in.as_ref(), &b.act, &b.act_sum, hidden, None, None)?;
                self.model.gemv.plain(st, Role::Output, kv_dim, hidden, &ni.v, &b.act, &b.act_sum, &b.qkv)?;
                self.model.layer.post_scale_copy(st, &b.qkv, &b.act_sum, &b.act_scale, w.ws.v, qkv_f, q_dim + kv_dim, kv_dim)?;
                if let (Some(qn), Some(kn)) = (&w.q_norm, &w.k_norm) {
                    self.model.q2_k.rms_norm_rows(st, qkv_f, 0, qn, qkv_f, 0, qh, hd, eps)?;
                    self.model.q2_k.rms_norm_rows(st, qkv_f, q_dim, kn, qkv_f, q_dim, kvh, hd, eps)?;
                }
                let mode = match rope_cfg {
                    RopeMode::Normal => GpuRopeMode::Interleaved,
                    RopeMode::Neox => GpuRopeMode::HalfSplit,
                };
                let layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims: self.model.rope_dims, mode, cache_len: self.context };
                self.model.q2_k.rope_kv(st, layout, qkv_f, layer_cs, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            } else if w.q_norm.is_some() || w.qkv_bias.is_some() {
                let cfg = self.model.gemv.profile().config(Role::QkvRope, rows as u32)?;
                self.model.gemv.plain_with(st, &cfg, rows, hidden, &w.qkv, &b.act, &b.act_sum, &b.qkv)?;
                let qkv_f = b.qkv_f32.as_ref().expect("allocated for qk_norm/qkv_bias");
                self.model.quant_k.post_scale_bias_qkv(st, &b.qkv, &b.act_scale, (w.ws.q, w.ws.k, w.ws.v), w.qkv_bias.as_ref(), qkv_f, q_dim, kv_dim, 1)?;
                if let (Some(qn), Some(kn)) = (&w.q_norm, &w.k_norm) {
                    self.model.q2_k.rms_norm_rows(st, qkv_f, 0, qn, qkv_f, 0, qh, hd, eps)?;
                    self.model.q2_k.rms_norm_rows(st, qkv_f, q_dim, kn, qkv_f, q_dim, kvh, hd, eps)?;
                }
                let mode = match rope_cfg {
                    RopeMode::Normal => GpuRopeMode::Interleaved,
                    RopeMode::Neox => GpuRopeMode::HalfSplit,
                };
                let layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims: self.model.rope_dims, mode, cache_len: self.context };
                self.model.q2_k.rope_kv(st, layout, qkv_f, layer_cs, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            } else {
                match rope_cfg {
                    RopeMode::Normal => {
                        let layout = RopeLayout { q_rows: q_dim, kv_rows: kv_dim, head_dim: hd, rope_dims: self.model.rope_dims, cache_len: self.context };
                        self.model.gemv.qkv_rope(
                            st, layout, hidden, &w.qkv, &b.act, &b.act_sum, &b.act_scale, (w.ws.q, w.ws.k, w.ws.v), layer_cs, &b.pos, &b.q,
                            &self.k_cache[l], &self.v_cache[l],
                        )?;
                    }
                    RopeMode::Neox => {
                        let cfg = self.model.gemv.profile().config(Role::QkvRope, rows as u32)?;
                        self.model.gemv.plain_with(st, &cfg, rows, hidden, &w.qkv, &b.act, &b.act_sum, &b.qkv)?;
                        let layout = RopeKvLayout {
                            q_heads: qh,
                            kv_heads: kvh,
                            head_dim: hd,
                            rope_dims: self.model.rope_dims,
                            mode: GpuRopeMode::HalfSplit,
                            cache_len: self.context,
                        };
                        self.model.layer.rope_kv(st, layout, &b.qkv, &b.act_scale, (w.ws.q, w.ws.k, w.ws.v), layer_cs, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
                    }
                }
            }
            self.enqueue_attention(attn_layout, c.numerics == Numerics::LlamaCpp, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn)?;
            rq(&b.attn, w.attn_sub_norm.as_ref(), &b.act, &b.act_sum, q_dim, None, self.prefetch(&w.o, hidden, q_dim))?;
            self.model.gemv.plain(st, Role::Output, hidden, q_dim, &w.o, &b.act, &b.act_sum, &b.o_out)?;
            if let Some(post_attn) = &w.post_attention_norm {
                let nb = b.norm_in.as_ref().expect("allocated for post_attention_norm");
                self.model.layer.post_scale_copy(st, &b.o_out, &b.act_sum, &b.act_scale, w.ws.o, &nb.tmp, 0, hidden)?;
                self.model.q2_k.rms_norm_rows(st, &nb.tmp, 0, post_attn, &b.xn, 0, 1, hidden, eps)?;
                self.model.layer.add_f32_inplace(st, &b.h, &b.xn, hidden)?;
                if w.norm_in.is_none() {
                    rq(&b.h, Some(&w.ffn_norm), &b.act, &b.act_sum, hidden, None, self.prefetch(&w.gate_up, 2 * inter, hidden))?;
                }
            } else if let Some(ob) = &w.o_bias {
                self.model.quant_k.residual_add_bias(st, &b.h, &b.o_out, &b.act_scale, w.ws.o, ob, hidden, 1)?;
                if w.norm_in.is_none() {
                    rq(&b.h, Some(&w.ffn_norm), &b.act, &b.act_sum, hidden, None, self.prefetch(&w.gate_up, 2 * inter, hidden))?;
                }
            } else if w.norm_in.is_some() {
                self.model.layer.residual_add(st, &b.h, &b.o_out, &b.act_scale, w.ws.o, hidden)?;
            } else {
                rq(&b.h, Some(&w.ffn_norm), &b.act, &b.act_sum, hidden, Some((&b.o_out, w.ws.o)), self.prefetch(&w.gate_up, 2 * inter, hidden))?;
            }
            if let Some(ni) = &w.norm_in {
                let nb = b.norm_in.as_ref().expect("allocated for norm_in");
                self.model.q2_k.rms_norm_rows(st, &b.h, 0, &w.ffn_norm, &nb.tmp, 0, 1, hidden, eps)?;
                if let Some(fk) = &self.model.fast_q2 {
                    fk.rms_quant(st, &nb.tmp, ni.ffn_gate_norm_in.as_ref(), &b.act, &nb.gate_sum, &nb.gate_scale, hidden, eps, None, None)?;
                } else {
                    self.model.layer.rms_quant(st, &nb.tmp, ni.ffn_gate_norm_in.as_ref(), &b.act, &nb.gate_sum, &nb.gate_scale, hidden, eps, None, None)?;
                }
                self.model.gemv.plain(st, Role::Output, inter, hidden, &ni.gate, &b.act, &nb.gate_sum, &nb.gate_raw)?;
                if let Some(fk) = &self.model.fast_q2 {
                    fk.rms_quant(st, &nb.tmp, ni.ffn_up_norm_in.as_ref(), &b.act, &nb.up_sum, &nb.up_scale, hidden, eps, None, None)?;
                } else {
                    self.model.layer.rms_quant(st, &nb.tmp, ni.ffn_up_norm_in.as_ref(), &b.act, &nb.up_sum, &nb.up_scale, hidden, eps, None, None)?;
                }
                self.model.gemv.plain(st, Role::Output, inter, hidden, &ni.up, &b.act, &nb.up_sum, &nb.up_raw)?;
                self.model.layer.post_scale_gated(
                    st,
                    &nb.gate_raw,
                    &nb.gate_sum,
                    &nb.gate_scale,
                    w.ws.gate,
                    &nb.up_raw,
                    &nb.up_sum,
                    &nb.up_scale,
                    w.ws.up,
                    activation_id,
                    &b.v,
                    inter,
                )?;
            } else {
                let par = l & 1;
                self.model.gemv.gated(st, 2 * inter, hidden, &w.gate_up, &b.act, &b.act_sum, &b.act_scale, (w.ws.gate, w.ws.up), activation, &b.v, &b.cells, par, &b.sum_ff)?;
            }
            let par = l & 1;
            match &w.ffn_sub_norm {
                Some(sub) => rq(&b.v, Some(sub), &b.act_ff, &b.sum_ff, inter, None, self.prefetch(&w.down, hidden, inter))?,
                None => self.model.layer.quant_cells(st, &b.v, &b.act_ff, &b.sum_ff, &b.act_scale, &b.cells, par, inter, self.prefetch(&w.down, hidden, inter))?,
            }
            self.model.gemv.plain(st, Role::Down, hidden, inter, &w.down, &b.act_ff, &b.sum_ff, &b.down_out)?;
            if let Some(post_ffw) = &w.post_ffw_norm {
                let nb = b.norm_in.as_ref().expect("allocated for post_ffw_norm");
                self.model.layer.post_scale_copy(st, &b.down_out, &b.sum_ff, &b.act_scale, w.ws.down, &nb.tmp, 0, hidden)?;
                self.model.q2_k.rms_norm_rows(st, &nb.tmp, 0, post_ffw, &b.xn, 0, 1, hidden, eps)?;
                self.model.layer.add_f32_inplace(st, &b.h, &b.xn, hidden)?;
                if l + 1 < n && self.model.layers[l + 1].norm_in.is_none() {
                    rq(&b.h, Some(&self.model.layers[l + 1].attn_norm), &b.act, &b.act_sum, hidden, None, pf_qkv(l + 1))?;
                }
            } else if l + 1 < n && self.model.layers[l + 1].norm_in.is_none() {
                rq(&b.h, Some(&self.model.layers[l + 1].attn_norm), &b.act, &b.act_sum, hidden, Some((&b.down_out, w.ws.down)), pf_qkv(l + 1))?;
            } else {
                self.model.layer.residual_add(st, &b.h, &b.down_out, &b.act_scale, w.ws.down, hidden)?;
            }
        }
        if !head {
            return Ok(());
        }
        let gpu_head = self.model.head.as_ref().expect("per-tensor model has output head");
        self.enqueue_head(gpu_head, &self.model.out_norm)
    }

    /// Evaluates the final RMSNorm and vocabulary projection `gpu_head` into `self.buf.logits`.
    pub(super) fn enqueue_head(&self, gpu_head: &GpuHead, out_norm: &DeviceBuffer<f32>) -> quintrit_cuda::Result<()> {
        let st = &self.stream;
        let b = &self.buf;
        let c = &self.model.cfg;
        let (hidden, vocab, eps) = (c.hidden_size, c.vocab_size, c.rms_norm_eps);
        match gpu_head {
            GpuHead::Q12(qs, rs, scales) => {
                let fk = self.model.fast_q2.as_ref().expect("compressed head requires fast mode");
                fk.final_norm(st, &b.h, out_norm, &b.xn, hidden, eps)?;
                fk.lm_head_q12(st, qs, rs, scales, &b.xn, &b.logits, vocab, hidden)
            }
            GpuHead::F16(w) => {
                if let Some(fk) = &self.model.fast_q2 {
                    fk.final_norm(st, &b.h, out_norm, &b.xn, hidden, eps)?;
                    fk.lm_head(st, w, &b.xn, &b.logits, vocab, hidden)
                } else {
                    self.model.layer.final_norm(st, &b.h, out_norm, &b.xn, hidden, eps)?;
                    self.model.layer.lm_head(st, w, &b.xn, &b.logits, vocab, hidden)
                }
            }
            GpuHead::Bf16(w) => {
                if let Some(fk) = &self.model.fast_q2 {
                    fk.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                } else {
                    self.model.q2_k.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                }
                if let Some(fh) = &self.model.fast_hybrid {
                    fh.gemv_bf16(st, 1, w, &b.xn, &b.logits, 0, vocab, vocab, hidden)
                } else {
                    self.model.hy_k.as_ref().expect("HybridKernels loaded for Bf16 head").gemv_bf16(st, w, &b.xn, &b.logits, 0, vocab, hidden)
                }
            }
            GpuHead::Q2(m) => {
                if let Some(fk) = &self.model.fast_q2 {
                    fk.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                } else {
                    self.model.q2_k.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                }
                self.model.q2_k.quantize(st, &b.xn, &b.head_qs, &b.head_d, hidden)?;
                self.model.q2_k.gemv(st, m, &b.head_qs, &b.head_d, &b.logits)
            }
            GpuHead::Q8(m) => {
                if let Some(fk) = &self.model.fast_q2 {
                    fk.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                } else {
                    self.model.q2_k.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                }
                self.model.q2_k.quantize(st, &b.xn, &b.head_qs, &b.head_d, hidden)?;
                if let Some(fh) = &self.model.fast_hybrid {
                    fh.gemv_q8(st, m, &b.head_qs, &b.head_d, &b.logits)
                } else {
                    self.model.nem_k.as_ref().expect("NemotronKernels loaded for Q8 head").gemv_q8(st, m, &b.head_qs, &b.head_d, &b.logits)
                }
            }
            GpuHead::Q4_0(m) => {
                self.model.q2_k.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                self.model.q2_k.quantize(st, &b.xn, &b.head_qs, &b.head_d, hidden)?;
                self.model.quant_k.gemv_q4_0(st, m, &b.head_qs, &b.head_d, &b.logits)
            }
            GpuHead::Q6K(m) => {
                self.model.q2_k.rms_norm_rows(st, &b.h, 0, out_norm, &b.xn, 0, 1, hidden, eps)?;
                self.model.quant_k.q8_k_quant(st, &b.xn, &b.head_qs, &b.head_bsums, &b.head_d, hidden)?;
                self.model.quant_k.gemv_q6_k(st, m, &b.head_qs, &b.head_bsums, &b.head_d, &b.logits)
            }
        }
    }

    /// Writes the F16 embedding row into `self.emb_pin`.
    fn write_f16_embedding(&mut self, embedding: &[u16]) -> Result<(), String> {
        let hidden = self.model.cfg.hidden_size;
        if embedding.len() != hidden {
            return Err(format!("embedding row has {} values, expected {hidden}", embedding.len()));
        }
        f16_to_f32_slice(embedding, self.emb_pin.as_mut_slice());
        Ok(())
    }

    /// Computes the logits of the token whose F16 embedding row is `embedding` at position `pos` and stores them in `logits`.
    ///
    /// The positions `0..pos` must have been computed before (in order, as the CPU path does); positions are overwritten when a sequence is
    /// restarted or continued from a shorter prefix.
    pub fn forward(&mut self, embedding: &[u16], pos: usize, logits: &mut [f32]) -> Result<(), String> {
        self.write_f16_embedding(embedding)?;
        self.run(pos, Some(logits))
    }

    /// [`GpuSession::forward`] with the embedding row of the token as F32 values (used when the host dequantizes or computes the embedding).
    pub fn forward_f32(&mut self, embedding: &[f32], pos: usize, logits: &mut [f32]) -> Result<(), String> {
        let hidden = self.model.cfg.hidden_size;
        if embedding.len() != hidden {
            return Err(format!("embedding row has {} values, expected {hidden}", embedding.len()));
        }
        self.emb_pin.as_mut_slice().copy_from_slice(embedding);
        self.run(pos, Some(logits))
    }

    /// [`GpuSession::forward`] for a prompt position whose logits nobody reads: the final norm, the vocabulary projection and the copy of the logits
    /// are left out (the cache it writes is the same).
    pub fn prefill(&mut self, embedding: &[u16], pos: usize) -> Result<(), String> {
        self.write_f16_embedding(embedding)?;
        self.run(pos, None)
    }

    /// [`GpuSession::prefill`] with the embedding row as F32 values.
    pub fn prefill_f32(&mut self, embedding: &[f32], pos: usize) -> Result<(), String> {
        let hidden = self.model.cfg.hidden_size;
        if embedding.len() != hidden {
            return Err(format!("embedding row has {} values, expected {hidden}", embedding.len()));
        }
        self.emb_pin.as_mut_slice().copy_from_slice(embedding);
        self.run(pos, None)
    }

    /// Runs `embedding` (F32, `hidden_size` values) at position `pos` through all layers and the final RMSNorm,
    /// skipping the vocabulary projection (`lm_head`), and writes the normalized hidden vector into `out`.
    pub fn forward_hidden_normed(&mut self, embedding: &[f32], pos: usize, out: &mut [f32]) -> Result<(), String> {
        let hidden = self.model.cfg.hidden_size;
        let eps = self.model.cfg.rms_norm_eps;
        if embedding.len() != hidden {
            return Err(format!("embedding row has {} values, expected {hidden}", embedding.len()));
        }
        if out.len() != hidden {
            return Err(format!("hidden output buffer has {} values, expected {hidden}", out.len()));
        }
        if pos >= self.context {
            return Err(format!("position {pos} is outside the GPU context window of {} positions", self.context));
        }
        if let Some((model, session)) = self.model.nemochonk.as_ref().zip(self.nemochonk.as_mut()) {
            return model.forward(session, pos, eps, embedding, None, Some(out));
        }
        if let Some((model, session)) = self.model.udream.as_ref().zip(self.udream.as_mut()) {
            return model.forward(session, pos, eps, embedding, None, Some(out));
        }
        if let Some((model, session)) = self.model.qwen3next.as_ref().zip(self.qwen3next.as_mut()) {
            return model.forward(session, pos, eps, embedding, None, Some(out));
        }
        if self.model.layers.is_empty() && self.model.q2.is_none() {
            return Err("GPU forward_hidden_normed currently supports dense per-tensor and Q2_0 models only".into());
        }
        self.emb_pin.as_mut_slice().copy_from_slice(embedding);
        self.pos_pin.as_mut_slice()[0] = pos as i32;
        self.emb_pin.copy_to_device_async(&self.buf.h, hidden, &self.stream).map_err(err)?;
        self.pos_pin.copy_to_device_async(&self.buf.pos, 1, &self.stream).map_err(err)?;
        if let Some(w) = &self.model.clone().q2 {
            self.enqueue_q2(false).map_err(err)?;
            if let Some(fk) = &self.model.fast_q2 {
                fk.rms_norm_rows(&self.stream, &self.buf.h, 0, &w.out_norm, &self.buf.xn, 0, 1, hidden, eps).map_err(err)?;
            } else {
                self.model.q2_k.rms_norm_rows(&self.stream, &self.buf.h, 0, &w.out_norm, &self.buf.xn, 0, 1, hidden, eps).map_err(err)?;
            }
        } else {
            self.enqueue(false).map_err(err)?;
            if let Some(fk) = &self.model.fast_q2 {
                fk.final_norm(&self.stream, &self.buf.h, &self.model.out_norm, &self.buf.xn, hidden, eps).map_err(err)?;
            } else {
                self.model.layer.final_norm(&self.stream, &self.buf.h, &self.model.out_norm, &self.buf.xn, hidden, eps).map_err(err)?;
            }
        }
        self.logits_pin.copy_from_device_async(&self.buf.xn, hidden, &self.stream).map_err(err)?;
        self.stream.synchronize().map_err(err)?;
        out.copy_from_slice(&self.logits_pin.as_slice()[..hidden]);
        Ok(())
    }

    /// Runs the token whose embedding is in `emb_pin`; with `logits` `None` the token is run without the head and the host does not wait for a result
    /// beyond the end of the work (the pinned input buffers are reused by the next token).
    fn run(&mut self, pos: usize, logits: Option<&mut [f32]>) -> Result<(), String> {
        let hidden = self.model.cfg.hidden_size;
        if pos >= self.context {
            return Err(format!("position {pos} is outside the GPU context window of {} positions", self.context));
        }
        if logits.as_ref().is_some_and(|l| l.len() != self.model.cfg.vocab_size) {
            return Err("the logits buffer must match the vocabulary size".into());
        }
        if let Some((model, session)) = self.model.nemochonk.as_ref().zip(self.nemochonk.as_mut()) {
            return model.forward(session, pos, self.model.cfg.rms_norm_eps, self.emb_pin.as_slice(), logits, None);
        }
        if let Some((model, session)) = self.model.udream.as_ref().zip(self.udream.as_mut()) {
            return model.forward(session, pos, self.model.cfg.rms_norm_eps, self.emb_pin.as_slice(), logits, None);
        }
        if let Some((model, session)) = self.model.qwen3next.as_ref().zip(self.qwen3next.as_mut()) {
            return model.forward(session, pos, self.model.cfg.rms_norm_eps, self.emb_pin.as_slice(), logits, None);
        }
        let head = logits.is_some();
        self.pos_pin.as_mut_slice()[0] = pos as i32;
        self.emb_pin.copy_to_device_async(&self.buf.h, hidden, &self.stream).map_err(err)?;
        self.pos_pin.copy_to_device_async(&self.buf.pos, 1, &self.stream).map_err(err)?;
        if self.model.use_graph {
            self.create_graph(head).map_err(err)?;
            let graph = if head { &self.graph } else { &self.graph_prefill };
            graph.as_ref().expect("graph was just created").launch(&self.stream).map_err(err)?;
        } else {
            self.enqueue_any(head).map_err(err)?;
        }
        if let Some(logits) = logits {
            let vocab = self.model.cfg.vocab_size;
            self.logits_pin.copy_from_device_async(&self.buf.logits, vocab, &self.stream).map_err(err)?;
            self.stream.synchronize().map_err(err)?;
            logits.copy_from_slice(&self.logits_pin.as_slice()[..vocab]);
        } else {
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// Creates the CUDA graph of a token with (`head`) or without the vocabulary projection if it does not exist yet. The launches are recorded, not run.
    fn create_graph(&mut self, head: bool) -> quintrit_cuda::Result<()> {
        if self.graph_slot(head).is_none() {
            self.stream.begin_capture()?;
            let recorded = self.enqueue_any(head);
            let captured: Result<Graph, _> = self.stream.end_capture();
            recorded?;
            let exec = captured?.instantiate()?;
            *self.graph_slot(head) = Some(exec);
        }
        Ok(())
    }

    /// The slot of the CUDA graph with (`head`) or without the vocabulary projection.
    fn graph_slot(&mut self, head: bool) -> &mut Option<GraphExec> {
        if head {
            &mut self.graph
        } else {
            &mut self.graph_prefill
        }
    }
}

impl GpuDecoder {
    /// See [`GpuModel::context_for`].
    pub fn context_for(config: &ModelConfig, limit: Option<usize>) -> usize {
        GpuModel::context_for(config, limit)
    }

    /// See [`GpuModel::check_supported`].
    pub fn check_supported(config: &ModelConfig, gguf: &GgufFile) -> Result<(), String> {
        GpuModel::check_supported(config, gguf)
    }

    /// Loads the model onto GPU `ordinal` with one session. `limit` bounds the context window (see [`GpuModel::context_for`]).
    pub fn load(gguf: &GgufFile, config: &ModelConfig, ordinal: usize, limit: Option<usize>) -> Result<GpuDecoder, String> {
        Self::from_model(&Arc::new(GpuModel::load(gguf, config, ordinal, limit)?))
    }

    /// Whether this GPU decoder has a Qwen3.5 MTP draft head.
    pub fn has_mtp(&self) -> bool {
        self.session.has_mtp()
    }

    /// See [`GpuSession::hybrid_forward_with_h`].
    pub fn hybrid_forward_with_h(
        &mut self,
        embedding: &[f32],
        pos: usize,
        h_out: &mut [f32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.session.hybrid_forward_with_h(embedding, pos, h_out, logits)
    }

    /// See [`GpuSession::hybrid_mtp_step`].
    pub fn hybrid_mtp_step(
        &mut self,
        embedding: &[f32],
        h_prev: &[f32],
        pos: usize,
        h_out: &mut [f32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.session.hybrid_mtp_step(embedding, h_prev, pos, h_out, logits)
    }

    /// See [`GpuSession::hybrid_save_recurrent_snapshot`].
    pub fn hybrid_save_recurrent_snapshot(&mut self) -> Result<(), String> {
        self.session.hybrid_save_recurrent_snapshot()
    }

    /// See [`GpuSession::hybrid_restore_recurrent_snapshot`].
    pub fn hybrid_restore_recurrent_snapshot(&mut self) -> Result<(), String> {
        self.session.hybrid_restore_recurrent_snapshot()
    }

    /// See [`GpuSession::hybrid_verify_batch`].
    pub fn hybrid_verify_batch(
        &mut self,
        embeddings: &[f32],
        pos0: usize,
        h_out: &mut [f32],
        logits_out: &mut [Vec<f32>],
    ) -> Result<(), String> {
        self.session.hybrid_verify_batch(embeddings, pos0, h_out, logits_out)
    }

    /// A decoder with a new session on an already loaded model.
    pub fn from_model(model: &Arc<GpuModel>) -> Result<GpuDecoder, String> {
        Ok(GpuDecoder { session: model.new_session(None)? })
    }

    /// Positions the KV cache holds.
    pub fn context(&self) -> usize {
        self.session.context()
    }

    /// Name of the GPU.
    pub fn device_name(&self) -> &str {
        self.session.model.device_name()
    }

    /// Free and total memory of the GPU in bytes.
    pub fn memory_info(&self) -> Result<(u64, u64), String> {
        self.session.model.memory_info()
    }

    /// See [`GpuSession::forward`].
    pub fn forward(&mut self, embedding: &[u16], pos: usize, logits: &mut [f32]) -> Result<(), String> {
        self.session.forward(embedding, pos, logits)
    }

    /// See [`GpuSession::forward_f32`].
    pub fn forward_f32(&mut self, embedding: &[f32], pos: usize, logits: &mut [f32]) -> Result<(), String> {
        self.session.forward_f32(embedding, pos, logits)
    }

    /// See [`GpuSession::prefill`].
    pub fn prefill(&mut self, embedding: &[u16], pos: usize) -> Result<(), String> {
        self.session.prefill(embedding, pos)
    }

    /// See [`GpuSession::prefill_f32`].
    pub fn prefill_f32(&mut self, embedding: &[f32], pos: usize) -> Result<(), String> {
        self.session.prefill_f32(embedding, pos)
    }

    /// See [`GpuSession::forward_hidden_normed`].
    pub fn forward_hidden_normed(&mut self, embedding: &[f32], pos: usize, out: &mut [f32]) -> Result<(), String> {
        self.session.forward_hidden_normed(embedding, pos, out)
    }

    /// See [`GpuSession::batched_prefill_supported`].
    pub fn batched_prefill_supported(&self) -> bool {
        self.session.batched_prefill_supported()
    }

    /// See [`GpuSession::prefill_chunk_len`].
    pub fn prefill_chunk_len(&self) -> usize {
        self.session.prefill_chunk_len()
    }

    /// See [`GpuSession::prefill_piece_tokens`].
    pub fn prefill_piece_tokens(&self) -> Option<usize> {
        self.session.prefill_piece_tokens()
    }

    /// See [`GpuSession::prefill_chunk`].
    pub fn prefill_chunk(&mut self, embeddings: &[u16], pos0: usize) -> Result<(), String> {
        self.session.prefill_chunk(embeddings, pos0)
    }

    /// See [`GpuSession::prefill_chunk_f32`].
    pub fn prefill_chunk_f32(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        self.session.prefill_chunk_f32(embeddings, pos0)
    }

    /// See [`GpuSession::time_token`].
    pub fn time_token(&mut self, embedding: &[u16], pos: usize, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        self.session.time_token(embedding, pos, blocks, iterations)
    }

    /// See [`GpuSession::time_token_f32`].
    pub fn time_token_f32(&mut self, embedding: &[f32], pos: usize, blocks: usize, iterations: usize) -> Result<Vec<f64>, String> {
        self.session.time_token_f32(embedding, pos, blocks, iterations)
    }
}
