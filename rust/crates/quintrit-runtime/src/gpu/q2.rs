//! Block-scaled (`Q2_0`) dense models on the GPU: the weights of every projection are the planar velurex layout with one F16 scale per 64 weights, the activations
//! of every projection are quantized in blocks of 32 (`Q8_0`) on the device, and the attention follows upstream llama.cpp (F32 query and value accumulator).
//! Every kernel is bit-identical to the CPU runtime (`quintrit-cuda`, `kernels/q2.cu` and the F32 variant of the attention in `kernels/layer.cu`).

use super::{check_gpu_table_type, err, load_gpu_head, upload_opt_f32, upload_qkv_bias, GpuHead, GpuModel, GpuSession};
use crate::config::{ActivationType, ModelArchitecture, ModelConfig, Numerics, RopeMode};
use crate::hybrid::HadamardSpec;
use crate::ops::{f16_to_f32, f32_to_f16};
use quintrit_cuda::{
    AttentionLayout, BlockScaledKernels, BlockScaledMatrix, Device, DeviceBuffer, RopeKvLayout, RopeMode as GpuRopeMode,
    MAX_HADAMARD_BLOCK,
};
use quintrit_format::{
    decode_ptq1_0_packed, decode_q2_0_packed, decode_tq1_0_packed, decode_tq2_0_packed, GgufFile,
    GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Input Walsh-Hadamard transform of a Hadamard-folded block-scaled projection on the device.
#[derive(Clone)]
pub(super) struct Q2Hadamard {
    pub(super) block: usize,
    pub(super) signs: Option<Arc<DeviceBuffer<f32>>>,
}

pub(super) struct Q2Layer {
    pub(super) qkv: BlockScaledMatrix,
    pub(super) o: BlockScaledMatrix,
    pub(super) gate_up: BlockScaledMatrix,
    pub(super) down: BlockScaledMatrix,
    pub(super) qkv_had: Option<Q2Hadamard>,
    pub(super) o_had: Option<Q2Hadamard>,
    pub(super) gu_had: Option<Q2Hadamard>,
    pub(super) down_had: Option<Q2Hadamard>,
    pub(super) attn_norm: DeviceBuffer<f32>,
    pub(super) ffn_norm: DeviceBuffer<f32>,
    pub(super) q_norm: Option<DeviceBuffer<f32>>,
    pub(super) k_norm: Option<DeviceBuffer<f32>>,
    pub(super) attn_sub_norm: Option<DeviceBuffer<f32>>,
    pub(super) ffn_sub_norm: Option<DeviceBuffer<f32>>,
    pub(super) qkv_bias: Option<DeviceBuffer<f32>>,
    pub(super) o_bias: Option<DeviceBuffer<f32>>,
    pub(super) post_attention_norm: Option<DeviceBuffer<f32>>,
    pub(super) post_ffw_norm: Option<DeviceBuffer<f32>>,
}

/// The weights of a block-scaled model on the device.
pub(super) struct Q2Weights {
    pub(super) layers: Vec<Q2Layer>,
    pub(super) out_norm: DeviceBuffer<f32>,
    pub(super) head: GpuHead,
    pub(super) head_had: Option<Q2Hadamard>,
    pub(super) has_hadamard: bool,
    pub(super) kernels: BlockScaledKernels,
}

/// The per-token buffers of a block-scaled model that the common buffers of a session do not have.
pub(super) struct Q2Buffers {
    xn: DeviceBuffer<f32>,
    had: Option<DeviceBuffer<f32>>,
    qs: DeviceBuffer<i8>,
    ad: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    attn_sub: Option<DeviceBuffer<f32>>,
    o_out: DeviceBuffer<f32>,
    gate_up: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    ffn_sub: Option<DeviceBuffer<f32>>,
    down_out: DeviceBuffer<f32>,
}

impl Q2Buffers {
    pub(super) fn new(
        device: &Device,
        config: &ModelConfig,
        has_attn_sub: bool,
        has_ffn_sub: bool,
        has_hadamard: bool,
    ) -> Result<Q2Buffers, String> {
        let (hidden, inter) = (config.hidden_size, config.intermediate_size);
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let widest = hidden.max(q_dim).max(inter);
        Ok(Q2Buffers {
            xn: device.alloc_zeroed(hidden).map_err(err)?,
            had: if has_hadamard { Some(device.alloc_zeroed(widest).map_err(err)?) } else { None },
            qs: device.alloc_zeroed(widest).map_err(err)?,
            ad: device.alloc_zeroed(widest / 32).map_err(err)?,
            qkv: device.alloc_zeroed(q_dim + 2 * kv_dim).map_err(err)?,
            attn_sub: if has_attn_sub { Some(device.alloc_zeroed(q_dim).map_err(err)?) } else { None },
            o_out: device.alloc_zeroed(hidden).map_err(err)?,
            gate_up: device.alloc_zeroed(2 * inter).map_err(err)?,
            v: device.alloc_zeroed(inter).map_err(err)?,
            ffn_sub: if has_ffn_sub { Some(device.alloc_zeroed(inter).map_err(err)?) } else { None },
            down_out: device.alloc_zeroed(hidden).map_err(err)?,
        })
    }
}

/// Whether the file holds block-scaled weights (including `TQ1_0`/`TQ2_0` tensors with differing per-block scales).
pub(super) fn is_block_scaled(gguf: &GgufFile) -> bool {
    gguf.tensors.iter().any(|(name, t)| {
        if name == "token_embd.weight" || name == "output.weight" {
            return false;
        }
        match t.tensor_type {
            GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 => true,
            GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 => gguf.get_tensor_scale(name).is_none(),
            _ => false,
        }
    })
}

/// Checks that the GPU decoder can run this block-scaled model; the error says why not.
pub(super) fn check_supported(config: &ModelConfig, gguf: &GgufFile) -> Result<(), String> {
    if matches!(config.architecture, ModelArchitecture::Qwen35 | ModelArchitecture::NemotronHMoe) {
        return Err("hybrid and mixture-of-experts models run on the CPU only".into());
    }
    if config.numerics != Numerics::LlamaCpp {
        return Err("block-scaled models follow the llama.cpp numerics".into());
    }
    if !(2..=256).contains(&config.head_dim) || !config.head_dim.is_multiple_of(2) {
        return Err(format!("head dimension {} is not supported on the GPU (even 2..=256)", config.head_dim));
    }
    if config.num_attention_heads % config.num_key_value_heads != 0 {
        return Err("the number of query heads must be a multiple of the number of key-value heads".into());
    }
    let q_dim = config.num_attention_heads * config.head_dim;
    for (what, n) in [("hidden size", config.hidden_size), ("attention width", q_dim), ("intermediate size", config.intermediate_size)] {
        if !n.is_multiple_of(64) {
            return Err(format!("the {what} ({n}) must be a multiple of 64 for the block-scaled projections"));
        }
    }
    if !config.intermediate_size.is_multiple_of(8) {
        return Err("the intermediate size must be a multiple of 8".into());
    }
    for l in 0..config.num_hidden_layers {
        for proj in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            let name = format!("blk.{l}.{proj}.weight");
            if let Some(t) = gguf.tensors.get(&name) {
                if !matches!(t.tensor_type, GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0) {
                    return Err("mixed-precision transformer block projections run on the CPU only".into());
                }
            }
        }
    }
    if !gguf.tensors.contains_key("token_embd.weight") {
        return Err("Missing token_embd.weight".into());
    }
    if let Some(spec) = HadamardSpec::from_gguf(gguf)? {
        if spec.block > MAX_HADAMARD_BLOCK {
            return Err(format!(
                "the Hadamard block of {} values is larger than the GPU kernel supports ({MAX_HADAMARD_BLOCK})",
                spec.block
            ));
        }
    }
    check_gpu_table_type(gguf, "token_embd.weight", config.hidden_size)?;
    check_gpu_table_type(gguf, "output.weight", config.hidden_size)?;
    Ok(())
}

/// The packed weights of a `Q2_0` tensor and its scales as F16 bit patterns (llama.cpp stores them as F16, so the conversion is exact).
pub(crate) fn q2_tensor(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u16>), String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
    if info.shape.len() != 2 || info.shape[0] != cols || info.shape[1] != rows {
        return Err(format!("tensor '{name}' has shape {:?}, expected [{cols}, {rows}]", info.shape));
    }
    let data = gguf.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
    let (packed, scales) = match info.tensor_type {
        GGML_TYPE_Q2_0 => {
            let block = info.block_size.ok_or_else(|| format!("tensor '{name}': unknown Q2_0 block size"))?;
            decode_q2_0_packed(data, rows, cols, block).map_err(|e| format!("{name}: {e}"))?
        }
        GGML_TYPE_PTQ1_0 => decode_ptq1_0_packed(data, rows, cols).map_err(|e| format!("{name}: {e}"))?,
        GGML_TYPE_TQ1_0 => decode_tq1_0_packed(data, rows, cols).map_err(|e| format!("{name}: {e}"))?,
        GGML_TYPE_TQ2_0 => decode_tq2_0_packed(data, rows, cols).map_err(|e| format!("{name}: {e}"))?,
        _ => return Err(format!("tensor '{name}' is not Q2_0, PTQ1_0, TQ1_0, or TQ2_0 (a block-scaled model needs block-scaled projections)")),
    };
    let mut f16 = Vec::with_capacity(scales.len());
    for s in scales {
        let h = f32_to_f16(s);
        if f16_to_f32(h).to_bits() != s.to_bits() {
            return Err(format!("tensor '{name}' has a scale that F16 cannot hold exactly"));
        }
        f16.push(h);
    }
    Ok((packed, f16))
}

fn matrix(device: &Device, gguf: &GgufFile, names: &[String], rows: &[usize], cols: usize) -> Result<BlockScaledMatrix, String> {
    let (mut packed, mut scales) = (Vec::new(), Vec::new());
    for (name, &r) in names.iter().zip(rows) {
        let (p, s) = q2_tensor(gguf, name, r, cols)?;
        packed.extend_from_slice(&p);
        scales.extend_from_slice(&s);
    }
    BlockScaledMatrix::new(device, &packed, &scales, rows.iter().sum(), cols).map_err(err)
}

/// Uploads the weights of a block-scaled model.
pub(super) fn load(gguf: &GgufFile, config: &ModelConfig, device: &Device) -> Result<Q2Weights, String> {
    let kernels = BlockScaledKernels::new(device).map_err(err)?;
    let (hidden, inter) = (config.hidden_size, config.intermediate_size);
    let (hd, qh, kvh) = (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
    let (q_dim, kv_dim) = (qh * hd, kvh * hd);
    let upload_f32 = |name: &str| -> Result<DeviceBuffer<f32>, String> {
        let v = gguf.get_tensor_f32_cast(name).ok_or_else(|| format!("Missing {name}"))?;
        device.upload(&v).map_err(err)
    };
    let spec = HadamardSpec::from_gguf(gguf)?;
    let mut dev_signs: HashMap<usize, Arc<DeviceBuffer<f32>>> = HashMap::new();
    let mut hadamard_for = |name: &str, cols: usize| -> Result<Option<Q2Hadamard>, String> {
        let Some(spec) = &spec else { return Ok(None) };
        if !spec.weights.contains_key(name) {
            return Ok(None);
        }
        let t = spec.transform_for(cols)?;
        if t.block > MAX_HADAMARD_BLOCK {
            return Err(format!(
                "the Hadamard block of {} values is larger than the GPU kernel supports ({MAX_HADAMARD_BLOCK})",
                t.block
            ));
        }
        let signs = match &t.signs {
            Some(s) => {
                if let Some(buf) = dev_signs.get(&cols) {
                    Some(Arc::clone(buf))
                } else {
                    let buf = Arc::new(device.upload(s).map_err(err)?);
                    dev_signs.insert(cols, Arc::clone(&buf));
                    Some(buf)
                }
            }
            None => None,
        };
        Ok(Some(Q2Hadamard { block: t.block, signs }))
    };
    let mut has_hadamard = false;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for l in 0..config.num_hidden_layers {
        let name = |n: &str| format!("blk.{l}.{n}.weight");
        let q_had = hadamard_for(&name("attn_q"), hidden)?;
        let k_had = hadamard_for(&name("attn_k"), hidden)?;
        let v_had = hadamard_for(&name("attn_v"), hidden)?;
        if q_had.is_some() != k_had.is_some() || q_had.is_some() != v_had.is_some() {
            return Err(format!("blk.{l}: attn_q, attn_k, and attn_v have inconsistent Hadamard transforms"));
        }
        let o_had = hadamard_for(&name("attn_output"), q_dim)?;
        let g_had = hadamard_for(&name("ffn_gate"), hidden)?;
        let u_had = hadamard_for(&name("ffn_up"), hidden)?;
        if g_had.is_some() != u_had.is_some() {
            return Err(format!("blk.{l}: ffn_gate and ffn_up have inconsistent Hadamard transforms"));
        }
        let d_had = hadamard_for(&name("ffn_down"), inter)?;
        has_hadamard |= q_had.is_some() || o_had.is_some() || g_had.is_some() || d_had.is_some();
        let qkv = matrix(device, gguf, &[name("attn_q"), name("attn_k"), name("attn_v")], &[q_dim, kv_dim, kv_dim], hidden)?;
        let o = matrix(device, gguf, &[name("attn_output")], &[hidden], q_dim)?;
        let gate_up = matrix(device, gguf, &[name("ffn_gate"), name("ffn_up")], &[inter, inter], hidden)?;
        let down = matrix(device, gguf, &[name("ffn_down")], &[hidden], inter)?;
        layers.push(Q2Layer {
            qkv,
            o,
            gate_up,
            down,
            qkv_had: q_had,
            o_had,
            gu_had: g_had,
            down_had: d_had,
            attn_norm: upload_f32(&name("attn_norm"))?,
            ffn_norm: upload_f32(&name("ffn_norm"))?,
            q_norm: if config.qk_norm { Some(upload_f32(&name("attn_q_norm"))?) } else { None },
            k_norm: if config.qk_norm { Some(upload_f32(&name("attn_k_norm"))?) } else { None },
            attn_sub_norm: upload_opt_f32(device, gguf, &name("attn_sub_norm"), q_dim)?,
            ffn_sub_norm: upload_opt_f32(device, gguf, &name("ffn_sub_norm"), inter)?,
            qkv_bias: upload_qkv_bias(device, gguf, l, q_dim, kv_dim)?,
            o_bias: upload_opt_f32(device, gguf, &format!("blk.{l}.attn_output.bias"), hidden)?,
            post_attention_norm: upload_opt_f32(device, gguf, &name("post_attention_norm"), hidden)?,
            post_ffw_norm: upload_opt_f32(device, gguf, &name("post_ffw_norm"), hidden)?,
        });
    }
    let out_norm = upload_f32("output_norm.weight")?;
    let head_name = if gguf.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
    let head_had = hadamard_for(head_name, hidden)?;
    has_hadamard |= head_had.is_some();
    let head = load_gpu_head(device, gguf, head_name, config.vocab_size, hidden)?;
    Ok(Q2Weights { layers, out_norm, head, head_had, has_hadamard, kernels })
}

impl GpuSession {
    /// Records the device work of one token of a block-scaled model (the position comes from device memory).
    pub(super) fn enqueue_q2(&self, head: bool) -> quintrit_cuda::Result<()> {
        let model: &GpuModel = &self.model;
        let w = model.q2.as_ref().expect("a block-scaled model");
        let q = self.q2.as_ref().expect("the buffers of a block-scaled model");
        let k = &w.kernels;
        let c = &model.cfg;
        let st = &self.stream;
        let b = &self.buf;
        let (hidden, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let qkv_rows = q_dim + 2 * kv_dim;
        let eps = c.rms_norm_eps;
        let mode = match c.rope.mode {
            RopeMode::Normal => GpuRopeMode::Interleaved,
            RopeMode::Neox => GpuRopeMode::HalfSplit,
        };
        let rope_layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims: model.rope_dims, mode, cache_len: self.context };

        let rms_norm = |x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, rows: usize, cols: usize, x_off: usize, out_off: usize| -> quintrit_cuda::Result<()> {
            if let Some(fk) = &model.fast_q2 {
                fk.rms_norm_rows(st, x, x_off, w, out, out_off, rows, cols, eps)
            } else {
                k.rms_norm_rows(st, x, x_off, w, out, out_off, rows, cols, eps)
            }
        };

        let quantize_maybe_had = |src: &DeviceBuffer<f32>, cols: usize, had: Option<&Q2Hadamard>, qs: &DeviceBuffer<i8>, ad: &DeviceBuffer<f32>| -> quintrit_cuda::Result<()> {
            if let Some(h) = had {
                if let Some(fh) = &model.fast_hybrid
                    && h.block >= 32
                {
                    fh.hadamard_q8_quant(st, 1, src, qs, ad, cols, cols, h.block, h.signs.as_deref(), None)
                } else {
                    let hy = model.hy_k.as_ref().expect("HybridKernels loaded for Hadamard");
                    let had_buf = q.had.as_ref().expect("had buffer allocated");
                    hy.hadamard(st, src, had_buf, cols, h.block, h.signs.as_deref(), None)?;
                    k.quantize(st, had_buf, qs, ad, cols)
                }
            } else {
                k.quantize(st, src, qs, ad, cols)
            }
        };

        let n_phys = w.layers.len();
        let n_loops = c.num_loops.max(1);
        for loop_idx in 0..n_loops {
            for (phys_idx, layer) in w.layers.iter().enumerate() {
                let l = loop_idx * n_phys + phys_idx;
                let layer_cs = if c.is_sliding_window_layer(phys_idx) {
                    model.cos_sin_swa.as_ref().unwrap_or(&model.cos_sin)
                } else {
                    &model.cos_sin
                };
                let attn_layout = AttentionLayout {
                    q_heads: qh,
                    kv_heads: kvh,
                    head_dim: hd,
                    cache_len: self.context,
                    max_len: self.context,
                    sliding_window: c.layer_sliding_window(phys_idx).unwrap_or(0),
                };
                rms_norm(&b.h, &layer.attn_norm, &q.xn, 1, hidden, 0, 0)?;
                quantize_maybe_had(&q.xn, hidden, layer.qkv_had.as_ref(), &q.qs, &q.ad)?;
                k.gemv(st, &layer.qkv, &q.qs, &q.ad, &q.qkv)?;
                if let Some(qb) = &layer.qkv_bias {
                    model.quant_k.add_bias_f32(st, &q.qkv, qb, qkv_rows, 1)?;
                }
                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    rms_norm(&q.qkv, qn, &q.qkv, qh, hd, 0, 0)?;
                    rms_norm(&q.qkv, kn, &q.qkv, kvh, hd, q_dim, q_dim)?;
                }
                k.rope_kv(st, rope_layout, &q.qkv, layer_cs, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
                if layer.attn_sub_norm.is_none()
                    && layer.o_had.is_none()
                    && matches!(hd, 32 | 64 | 128 | 256)
                    && model.fast_attn.is_some()
                    && b.fast_attn_ws.is_some()
                {
                    self.enqueue_attention_q8(attn_layout, &self.k_cache[l], &self.v_cache[l], &b.q, &q.qs, &q.ad)?;
                } else {
                    self.enqueue_attention(attn_layout, true, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn)?;
                    let o_src = if let Some(sub) = &layer.attn_sub_norm {
                        let dst = q.attn_sub.as_ref().expect("attn_sub allocated");
                        rms_norm(&b.attn, sub, dst, 1, q_dim, 0, 0)?;
                        dst
                    } else {
                        &b.attn
                    };
                    quantize_maybe_had(o_src, q_dim, layer.o_had.as_ref(), &q.qs, &q.ad)?;
                }
                k.gemv(st, &layer.o, &q.qs, &q.ad, &q.o_out)?;
                if let Some(ob) = &layer.o_bias {
                    model.quant_k.add_bias_f32(st, &q.o_out, ob, hidden, 1)?;
                }
                if let Some(post_attn) = &layer.post_attention_norm {
                    rms_norm(&q.o_out, post_attn, &q.xn, 1, hidden, 0, 0)?;
                    k.add(st, &b.h, &q.xn, hidden)?;
                } else {
                    k.add(st, &b.h, &q.o_out, hidden)?;
                }
                rms_norm(&b.h, &layer.ffn_norm, &q.xn, 1, hidden, 0, 0)?;

                quantize_maybe_had(&q.xn, hidden, layer.gu_had.as_ref(), &q.qs, &q.ad)?;
                k.gemv(st, &layer.gate_up, &q.qs, &q.ad, &q.gate_up)?;
                if layer.ffn_sub_norm.is_none() && layer.down_had.is_none() {
                    if let Some(fk) = &model.fast_q2 {
                        let act_mode = match c.hidden_act {
                            ActivationType::Silu => 1,
                            ActivationType::Relu2 => 2,
                            ActivationType::Gelu => 3,
                        };
                        fk.act_q8_quant(st, &q.gate_up, &q.qs, &q.ad, 1, inter, inter, act_mode)?;
                    } else {
                        match c.hidden_act {
                            ActivationType::Silu => k.swiglu(st, &q.gate_up, &q.v, inter)?,
                            ActivationType::Relu2 => model.quant_k.relu2_f32(st, &q.gate_up, &q.v, inter, 1)?,
                            ActivationType::Gelu => model.quant_k.geglu_f32(st, &q.gate_up, &q.v, inter, 1)?,
                        }
                        k.quantize(st, &q.v, &q.qs, &q.ad, inter)?;
                    }
                } else {
                    match c.hidden_act {
                        ActivationType::Silu => k.swiglu(st, &q.gate_up, &q.v, inter)?,
                        ActivationType::Relu2 => model.quant_k.relu2_f32(st, &q.gate_up, &q.v, inter, 1)?,
                        ActivationType::Gelu => model.quant_k.geglu_f32(st, &q.gate_up, &q.v, inter, 1)?,
                    }
                    let down_src = if let Some(sub) = &layer.ffn_sub_norm {
                        let dst = q.ffn_sub.as_ref().expect("ffn_sub allocated");
                        rms_norm(&q.v, sub, dst, 1, inter, 0, 0)?;
                        dst
                    } else {
                        &q.v
                    };
                    quantize_maybe_had(down_src, inter, layer.down_had.as_ref(), &q.qs, &q.ad)?;
                }
                k.gemv(st, &layer.down, &q.qs, &q.ad, &q.down_out)?;
                if let Some(post_ffw) = &layer.post_ffw_norm {
                    rms_norm(&q.down_out, post_ffw, &q.xn, 1, hidden, 0, 0)?;
                    k.add(st, &b.h, &q.xn, hidden)?;
                } else {
                    k.add(st, &b.h, &q.down_out, hidden)?;
                }
            }
            if loop_idx + 1 < n_loops && !c.skip_loop_final_norm {
                rms_norm(&b.h, &w.out_norm, &b.h, 1, hidden, 0, 0)?;
            }
        }
        if !head {
            return Ok(());
        }
        if let Some(h) = &w.head_had {
            rms_norm(&b.h, &w.out_norm, &b.xn, 1, hidden, 0, 0)?;
            if let GpuHead::Q2(m) = &w.head {
                quantize_maybe_had(&b.xn, hidden, Some(h), &b.head_qs, &b.head_d)?;
                return k.gemv(st, m, &b.head_qs, &b.head_d, &b.logits);
            }
            let had_buf = q.had.as_ref().expect("had buffer allocated");
            if let Some(fh) = &model.fast_hybrid
                && h.block >= 32
            {
                fh.hadamard(st, 1, &b.xn, had_buf, hidden, h.block, h.signs.as_deref(), None)?;
            } else {
                let hy = model.hy_k.as_ref().expect("HybridKernels loaded for Hadamard");
                hy.hadamard(st, &b.xn, had_buf, hidden, h.block, h.signs.as_deref(), None)?;
            }
            return match &w.head {
                GpuHead::Q2(_) => unreachable!(),
                GpuHead::F16(mat) => {
                    if let Some(fk) = &model.fast_q2 {
                        fk.lm_head(st, mat, had_buf, &b.logits, c.vocab_size, hidden)
                    } else {
                        model.layer.lm_head(st, mat, had_buf, &b.logits, c.vocab_size, hidden)
                    }
                }
                GpuHead::Bf16(mat) => {
                    if let Some(fh) = &model.fast_hybrid {
                        fh.gemv_bf16(st, 1, mat, had_buf, &b.logits, 0, c.vocab_size, c.vocab_size, hidden)
                    } else {
                        model.hy_k.as_ref().expect("HybridKernels loaded for Bf16 head").gemv_bf16(st, mat, had_buf, &b.logits, 0, c.vocab_size, hidden)
                    }
                }
                GpuHead::Q8(m) => {
                    k.quantize(st, had_buf, &b.head_qs, &b.head_d, hidden)?;
                    if let Some(fh) = &model.fast_hybrid {
                        fh.gemv_q8(st, m, &b.head_qs, &b.head_d, &b.logits)
                    } else {
                        model.nem_k.as_ref().expect("NemotronKernels loaded for Q8 head").gemv_q8(st, m, &b.head_qs, &b.head_d, &b.logits)
                    }
                }
                GpuHead::Q4_0(m) => {
                    k.quantize(st, had_buf, &b.head_qs, &b.head_d, hidden)?;
                    model.quant_k.gemv_q4_0(st, m, &b.head_qs, &b.head_d, &b.logits)
                }
                GpuHead::Q6K(m) => {
                    model.quant_k.q8_k_quant(st, had_buf, &b.head_qs, &b.head_bsums, &b.head_d, hidden)?;
                    model.quant_k.gemv_q6_k(st, m, &b.head_qs, &b.head_bsums, &b.head_d, &b.logits)
                }
                GpuHead::Q12(qs, rs, scales) => {
                    let fk = model.fast_q2.as_ref().expect("compressed head requires fast mode");
                    fk.lm_head_q12(st, qs, rs, scales, had_buf, &b.logits, c.vocab_size, hidden)
                }
            };
        }
        self.enqueue_head(&w.head, &w.out_norm)
    }
}
