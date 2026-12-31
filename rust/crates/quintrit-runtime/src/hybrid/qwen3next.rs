//! Text inference for Qwen3-Next (`qwen3next`) and Qwen3.5 MoE (`qwen35moe`) hybrid Gated DeltaNet + Full
//! Attention + MoE models.
//!
//! Matches `llama.cpp`'s `llama_model_qwen3next` and `llama_model_qwen35moe`:
//! - Recurrent layers: Gated DeltaNet with combined `attn_qkv.weight`, `attn_gate.weight`, either combined
//!   `ssm_ba.weight` (`qwen3next`, split per k-head group into `beta` and `alpha`) or separate `ssm_beta.weight`
//!   and `ssm_alpha.weight` (`qwen35moe`), causal depthwise conv1d + SiLU, L2-normalized Q/K heads repeated
//!   L2-normalized Q/K heads (`qwen3next` repeats Q/K contiguously as `kh = h / (n_v_heads / n_k_heads)`;
//!   `qwen35moe` relies on `ggml_gated_delta_net`'s modulo indexing `kh = h % n_k_heads`), transposed recurrent state
//!   update, gated RMSNorm (`rms_norm(o, ssm_norm) * silu(z)`), and `ssm_out.weight`.
//! - Full attention layers: interleaved `[query | gate]` in `attn_q.weight`, per-head Q/K RMSNorm, partial NEOX RoPE,
//!   FP32-accumulated attention, sigmoid gate, and `attn_output.weight`.
//! - Every layer's FFN is a sparse MoE block with softmax top-k routing, renormalized expert weights, SwiGLU routed
//!   experts (`ffn_{gate,up,down}_exps.weight`), and a sigmoid-gated shared SwiGLU expert
//!   (`ffn_{gate,up,down}_shexp.weight`, gate `ffn_gate_inp_shexp.weight`).

use super::{
    causal_conv_step, rank_one_update, HybridModel, Loader, Proj, ProjScratch,
};
use crate::attention::{attend_heads, HeadsLayout};
use crate::config::{ModelArchitecture, ModelConfig, RopeConfig};
use crate::kv_cache::KVCache;
use crate::ops::{
    add_residual, apply_rope, f32_to_f16_slice, ggml_vec_dot_f32, rms_norm, sigmoid_f32, silu,
    softmax, softplus_f32, swiglu,
};
use quintrit_format::{
    GgufFile, GgufMetadataValue, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_PTQ1_0,
    GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

struct Execution<'a> {
    cpu: &'a mut ProjScratch,
    #[cfg(feature = "cuda")]
    cuda: Option<&'a mut cuda::Work>,
}

impl Execution<'_> {
    fn proj(&mut self, name: &str, p: &Proj, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(work) = self.cuda.as_deref_mut()
            && let Some(res) = work.forward(name, x, out)
        {
            return res;
        }
        let _ = name;
        p.forward(x, out, self.cpu);
        Ok(())
    }

    fn expert(&mut self, name: &str, p: &Proj, id: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(work) = self.cuda.as_deref_mut()
            && let Some(res) = work.expert(name, out.len(), id, x, out)
        {
            return res;
        }
        let _ = (name, id);
        p.forward(x, out, self.cpu);
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct Decoder {
    layers: Vec<Layer>,
    weight_bytes: usize,
}

#[derive(Clone)]
struct Layer {
    attn_norm: Vec<f32>,
    mixer: Mixer,
    post_attn_norm: Vec<f32>,
    moe: MoeFfn,
}

#[derive(Clone)]
enum Mixer {
    DeltaNet(DeltaNet),
    Attention(GatedAttention),
}

#[derive(Clone)]
enum BaProj {
    /// Combined `[2 * rep, n_k_heads]` projection used by `qwen3next`.
    Combined(Proj),
    /// Separate `ssm_beta` and `ssm_alpha` projections used by `qwen35moe`.
    Split { beta: Proj, alpha: Proj },
}

#[derive(Clone)]
struct DeltaNet {
    qkv: Proj,
    z: Proj,
    ba: BaProj,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: Proj,
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    kernel: usize,
    rec_index: usize,
}

#[derive(Clone)]
struct GatedAttention {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    rope: RopeConfig,
    attn_index: usize,
}

#[derive(Clone)]
struct MoeFfn {
    router: Proj,
    used: usize,
    inter: usize,
    gate_exps: Vec<Proj>,
    up_exps: Vec<Proj>,
    down_exps: Vec<Proj>,
    shared_gate_inp: Vec<f32>,
    shared_gate: Proj,
    shared_up: Proj,
    shared_down: Proj,
    shared_inter: usize,
}

struct Hparams {
    split_ba: bool,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    n_ff_shexp: usize,
    conv_kernel: usize,
    state_size: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    ssm_inner: usize,
    is_recr: Vec<bool>,
}

fn read_hparams(g: &GgufFile, config: &ModelConfig) -> Result<Hparams, String> {
    let (prefix, split_ba) = match config.architecture {
        ModelArchitecture::Qwen35Moe => ("qwen35moe", true),
        _ => ("qwen3next", false),
    };
    let key = |k: &str| format!("{prefix}.{k}");
    let num = |k: &str| -> Result<usize, String> {
        g.metadata
            .get(&key(k))
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("missing or zero metadata '{}'", key(k)))
    };

    let n_layer = config.num_hidden_layers;
    let n_embd = config.hidden_size;
    let n_head = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let n_expert = num("expert_count")?;
    let n_expert_used = num("expert_used_count")?;
    let n_ff_exp = num("expert_feed_forward_length")?;
    let n_ff_shexp = num("expert_shared_feed_forward_length")?;
    let conv_kernel = num("ssm.conv_kernel")?;
    let state_size = num("ssm.state_size")?;
    let n_k_heads = num("ssm.group_count")?;
    let n_v_heads = num("ssm.time_step_rank")?;
    let ssm_inner = num("ssm.inner_size")?;
    let full_attn_interval = g
        .metadata
        .get(&key("full_attention_interval"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4);

    if n_expert_used > n_expert {
        return Err(format!(
            "{prefix}.expert_used_count ({n_expert_used}) exceeds expert_count ({n_expert})"
        ));
    }
    if conv_kernel < 2 {
        return Err(format!(
            "{prefix}.ssm.conv_kernel ({conv_kernel}) must be at least 2"
        ));
    }
    if !n_v_heads.is_multiple_of(n_k_heads) {
        return Err(format!(
            "{prefix}.ssm.time_step_rank ({n_v_heads}) must be divisible by group_count ({n_k_heads})"
        ));
    }
    if ssm_inner != n_v_heads * state_size {
        return Err(format!(
            "{prefix}.ssm.inner_size ({ssm_inner}) must equal time_step_rank * state_size ({})",
            n_v_heads * state_size
        ));
    }
    let is_recr = match g.metadata.get(&key("attention.recurrent_layers")) {
        Some(GgufMetadataValue::Array(arr)) => {
            if arr.len() < n_layer {
                return Err(format!(
                    "{prefix}.attention.recurrent_layers has length {}, expected at least {n_layer}",
                    arr.len()
                ));
            }
            arr[..n_layer]
                .iter()
                .map(|v| {
                    v.as_bool()
                        .or_else(|| v.as_u64().map(|u| u != 0))
                        .ok_or_else(|| {
                            format!("{prefix}.attention.recurrent_layers contains a non-boolean entry")
                        })
                })
                .collect::<Result<Vec<bool>, String>>()?
        }
        Some(other) => {
            let flag = other
                .as_bool()
                .or_else(|| other.as_u64().map(|u| u != 0))
                .ok_or_else(|| {
                    format!("{prefix}.attention.recurrent_layers must be a boolean or boolean array")
                })?;
            vec![flag; n_layer]
        }
        None => {
            if full_attn_interval == 0 {
                return Err(format!("{prefix}.full_attention_interval must be positive"));
            }
            (0..n_layer)
                .map(|il| (il + 1) % full_attn_interval != 0)
                .collect()
        }
    };
    Ok(Hparams {
        split_ba,
        n_layer,
        n_embd,
        n_head,
        n_kv,
        head_dim,
        n_expert,
        n_expert_used,
        n_ff_exp,
        n_ff_shexp,
        conv_kernel,
        state_size,
        n_k_heads,
        n_v_heads,
        ssm_inner,
        is_recr,
    })
}

fn is_supported_proj_type(ty: u32) -> bool {
    matches!(
        ty,
        GGML_TYPE_F32
            | GGML_TYPE_F16
            | GGML_TYPE_BF16
            | GGML_TYPE_Q8_0
            | GGML_TYPE_Q4_0
            | GGML_TYPE_Q2_0
            | GGML_TYPE_PTQ1_0
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q6_K
    )
}

fn is_supported_expert_type(ty: u32) -> bool {
    matches!(
        ty,
        GGML_TYPE_Q2_0
            | GGML_TYPE_PTQ1_0
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K
    )
}

/// Validates the metadata and tensors of a `qwen3next` or `qwen35moe` GGUF file without allocating weights.
pub(crate) fn validate(g: &GgufFile, config: &ModelConfig) -> Result<(), String> {
    let hp = read_hparams(g, config)?;
    let vocab = config.vocab_size;

    let check_2d = |name: &str, cols: usize, rows: usize| -> Result<(), String> {
        let info = g
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.shape != [cols, rows] {
            return Err(format!(
                "tensor '{name}' has shape {:?}, expected [{cols}, {rows}]",
                info.shape
            ));
        }
        if !is_supported_proj_type(info.tensor_type) {
            return Err(format!(
                "tensor '{name}' has unsupported type {}",
                info.tensor_type
            ));
        }
        Ok(())
    };
    let check_3d_exp = |name: &str, cols: usize, rows: usize, n: usize| -> Result<(), String> {
        let info = g
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.shape != [cols, rows, n] {
            return Err(format!(
                "tensor '{name}' has shape {:?}, expected [{cols}, {rows}, {n}]",
                info.shape
            ));
        }
        if !is_supported_expert_type(info.tensor_type) {
            return Err(format!(
                "tensor '{name}' has unsupported expert type {}",
                info.tensor_type
            ));
        }
        Ok(())
    };
    let check_1d_f32 = |name: &str, len: usize| -> Result<(), String> {
        let info = g
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.tensor_type != GGML_TYPE_F32 || info.num_elements() != len {
            return Err(format!(
                "tensor '{name}' has type {} and {} elements, expected F32 with {len}",
                info.tensor_type,
                info.num_elements()
            ));
        }
        Ok(())
    };

    check_2d("token_embd.weight", hp.n_embd, vocab)?;
    check_1d_f32("output_norm.weight", hp.n_embd)?;
    if g.tensors.contains_key("output.weight") {
        check_2d("output.weight", hp.n_embd, vocab)?;
    }

    let key_dim = hp.n_k_heads * hp.state_size;
    let conv_dim = 2 * key_dim + hp.ssm_inner;

    for il in 0..hp.n_layer {
        let is_recr = hp.is_recr[il];
        check_1d_f32(&format!("blk.{il}.attn_norm.weight"), hp.n_embd)?;
        check_1d_f32(&format!("blk.{il}.post_attention_norm.weight"), hp.n_embd)?;

        if is_recr {
            check_2d(&format!("blk.{il}.attn_qkv.weight"), hp.n_embd, conv_dim)?;
            check_2d(&format!("blk.{il}.attn_gate.weight"), hp.n_embd, hp.ssm_inner)?;
            if hp.split_ba {
                check_2d(&format!("blk.{il}.ssm_beta.weight"), hp.n_embd, hp.n_v_heads)?;
                check_2d(&format!("blk.{il}.ssm_alpha.weight"), hp.n_embd, hp.n_v_heads)?;
            } else {
                check_2d(&format!("blk.{il}.ssm_ba.weight"), hp.n_embd, 2 * hp.n_v_heads)?;
            }
            check_1d_f32(&format!("blk.{il}.ssm_a"), hp.n_v_heads)?;
            check_1d_f32(&format!("blk.{il}.ssm_dt.bias"), hp.n_v_heads)?;
            check_1d_f32(&format!("blk.{il}.ssm_norm.weight"), hp.state_size)?;
            check_2d(&format!("blk.{il}.ssm_out.weight"), hp.ssm_inner, hp.n_embd)?;
            let conv_info = g
                .tensors
                .get(&format!("blk.{il}.ssm_conv1d.weight"))
                .ok_or_else(|| format!("missing tensor 'blk.{il}.ssm_conv1d.weight'"))?;
            if conv_info.tensor_type != GGML_TYPE_F32 || conv_info.shape != [hp.conv_kernel, conv_dim] {
                return Err(format!(
                    "tensor 'blk.{il}.ssm_conv1d.weight' has type {} and shape {:?}, expected F32 [{}, {conv_dim}]",
                    conv_info.tensor_type, conv_info.shape, hp.conv_kernel
                ));
            }
        } else {
            check_2d(
                &format!("blk.{il}.attn_q.weight"),
                hp.n_embd,
                hp.n_head * hp.head_dim * 2,
            )?;
            check_2d(&format!("blk.{il}.attn_k.weight"), hp.n_embd, hp.n_kv * hp.head_dim)?;
            check_2d(&format!("blk.{il}.attn_v.weight"), hp.n_embd, hp.n_kv * hp.head_dim)?;
            check_2d(
                &format!("blk.{il}.attn_output.weight"),
                hp.n_head * hp.head_dim,
                hp.n_embd,
            )?;
            check_1d_f32(&format!("blk.{il}.attn_q_norm.weight"), hp.head_dim)?;
            check_1d_f32(&format!("blk.{il}.attn_k_norm.weight"), hp.head_dim)?;
        }

        check_2d(&format!("blk.{il}.ffn_gate_inp.weight"), hp.n_embd, hp.n_expert)?;
        check_3d_exp(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            hp.n_embd,
            hp.n_ff_exp,
            hp.n_expert,
        )?;
        check_3d_exp(
            &format!("blk.{il}.ffn_up_exps.weight"),
            hp.n_embd,
            hp.n_ff_exp,
            hp.n_expert,
        )?;
        check_3d_exp(
            &format!("blk.{il}.ffn_down_exps.weight"),
            hp.n_ff_exp,
            hp.n_embd,
            hp.n_expert,
        )?;
        check_1d_f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"), hp.n_embd)?;
        check_2d(&format!("blk.{il}.ffn_gate_shexp.weight"), hp.n_embd, hp.n_ff_shexp)?;
        check_2d(&format!("blk.{il}.ffn_up_shexp.weight"), hp.n_embd, hp.n_ff_shexp)?;
        check_2d(&format!("blk.{il}.ffn_down_shexp.weight"), hp.n_ff_shexp, hp.n_embd)?;
    }

    Ok(())
}

/// Loads a `qwen3next` or `qwen35moe` GGUF model into a [`HybridModel`] and its matching [`KVCache`].
pub(crate) fn load(
    g: &GgufFile,
    config: &ModelConfig,
    threads: usize,
) -> Result<(HybridModel, KVCache), String> {
    let hp = read_hparams(g, config)?;
    let ld = Loader {
        g,
        threads,
        hadamard: None,
        hidden: hp.n_embd,
    };

    let embedding = ld.table("token_embd.weight", config.vocab_size, hp.n_embd)?;
    let output = if g.tensors.contains_key("output.weight") {
        ld.table("output.weight", config.vocab_size, hp.n_embd)?
    } else {
        embedding.clone()
    };

    let key_dim = hp.n_k_heads * hp.state_size;
    let conv_dim = 2 * key_dim + hp.ssm_inner;

    let mut layers = Vec::with_capacity(hp.n_layer);
    let mut recurrent_lens = Vec::new();
    let mut attn_layers = 0usize;
    let mut weight_bytes = 0usize;

    for il in 0..hp.n_layer {
        let is_recr = hp.is_recr[il];
        let attn_norm = ld.f32(&format!("blk.{il}.attn_norm.weight"), hp.n_embd)?;
        let post_attn_norm = ld.f32(&format!("blk.{il}.post_attention_norm.weight"), hp.n_embd)?;
        weight_bytes += (attn_norm.len() + post_attn_norm.len()) * 4;

        let mixer = if is_recr {
            let qkv = ld.proj(&format!("blk.{il}.attn_qkv.weight"), conv_dim, hp.n_embd)?;
            let z = ld.proj(&format!("blk.{il}.attn_gate.weight"), hp.ssm_inner, hp.n_embd)?;
            let (ba, ba_bytes) = if hp.split_ba {
                let beta = ld.proj(&format!("blk.{il}.ssm_beta.weight"), hp.n_v_heads, hp.n_embd)?;
                let alpha = ld.proj(&format!("blk.{il}.ssm_alpha.weight"), hp.n_v_heads, hp.n_embd)?;
                let bytes = beta.memory_bytes() + alpha.memory_bytes();
                (BaProj::Split { beta, alpha }, bytes)
            } else {
                let combined = ld.proj(&format!("blk.{il}.ssm_ba.weight"), 2 * hp.n_v_heads, hp.n_embd)?;
                let bytes = combined.memory_bytes();
                (BaProj::Combined(combined), bytes)
            };
            let conv_w = ld.f32(&format!("blk.{il}.ssm_conv1d.weight"), hp.conv_kernel * conv_dim)?;
            let dt_bias = ld.f32(&format!("blk.{il}.ssm_dt.bias"), hp.n_v_heads)?;
            let a = ld.f32(&format!("blk.{il}.ssm_a"), hp.n_v_heads)?;
            let norm = ld.f32(&format!("blk.{il}.ssm_norm.weight"), hp.state_size)?;
            let out = ld.proj(&format!("blk.{il}.ssm_out.weight"), hp.n_embd, hp.ssm_inner)?;
            weight_bytes += qkv.memory_bytes()
                + z.memory_bytes()
                + ba_bytes
                + out.memory_bytes()
                + (conv_w.len() + dt_bias.len() + a.len() + norm.len()) * 4;
            let rec_index = recurrent_lens.len();
            recurrent_lens.push((
                (hp.conv_kernel - 1) * conv_dim,
                hp.n_v_heads * hp.state_size * hp.state_size,
            ));
            Mixer::DeltaNet(DeltaNet {
                qkv,
                z,
                ba,
                conv_w,
                dt_bias,
                a,
                norm,
                out,
                n_k_heads: hp.n_k_heads,
                n_v_heads: hp.n_v_heads,
                head_dim: hp.state_size,
                kernel: hp.conv_kernel,
                rec_index,
            })
        } else {
            let q = ld.proj(
                &format!("blk.{il}.attn_q.weight"),
                hp.n_head * hp.head_dim * 2,
                hp.n_embd,
            )?;
            let k = ld.proj(
                &format!("blk.{il}.attn_k.weight"),
                hp.n_kv * hp.head_dim,
                hp.n_embd,
            )?;
            let v = ld.proj(
                &format!("blk.{il}.attn_v.weight"),
                hp.n_kv * hp.head_dim,
                hp.n_embd,
            )?;
            let o = ld.proj(
                &format!("blk.{il}.attn_output.weight"),
                hp.n_embd,
                hp.n_head * hp.head_dim,
            )?;
            let q_norm = ld.f32(&format!("blk.{il}.attn_q_norm.weight"), hp.head_dim)?;
            let k_norm = ld.f32(&format!("blk.{il}.attn_k_norm.weight"), hp.head_dim)?;
            weight_bytes += q.memory_bytes()
                + k.memory_bytes()
                + v.memory_bytes()
                + o.memory_bytes()
                + (q_norm.len() + k_norm.len()) * 4;
            let attn_index = attn_layers;
            attn_layers += 1;
            Mixer::Attention(GatedAttention {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                n_head: hp.n_head,
                n_kv: hp.n_kv,
                head_dim: hp.head_dim,
                rope: config.rope,
                attn_index,
            })
        };

        let router = ld.proj(&format!("blk.{il}.ffn_gate_inp.weight"), hp.n_expert, hp.n_embd)?;
        let gate_exps = ld.experts(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            hp.n_expert,
            hp.n_ff_exp,
            hp.n_embd,
        )?;
        let up_exps = ld.experts(
            &format!("blk.{il}.ffn_up_exps.weight"),
            hp.n_expert,
            hp.n_ff_exp,
            hp.n_embd,
        )?;
        let down_exps = ld.experts(
            &format!("blk.{il}.ffn_down_exps.weight"),
            hp.n_expert,
            hp.n_embd,
            hp.n_ff_exp,
        )?;
        let shared_gate_inp = ld.f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"), hp.n_embd)?;
        let shared_gate = ld.proj(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            hp.n_ff_shexp,
            hp.n_embd,
        )?;
        let shared_up = ld.proj(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            hp.n_ff_shexp,
            hp.n_embd,
        )?;
        let shared_down = ld.proj(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            hp.n_embd,
            hp.n_ff_shexp,
        )?;
        weight_bytes += router.memory_bytes()
            + gate_exps.iter().map(Proj::memory_bytes).sum::<usize>()
            + up_exps.iter().map(Proj::memory_bytes).sum::<usize>()
            + down_exps.iter().map(Proj::memory_bytes).sum::<usize>()
            + shared_gate_inp.len() * 4
            + shared_gate.memory_bytes()
            + shared_up.memory_bytes()
            + shared_down.memory_bytes();

        layers.push(Layer {
            attn_norm,
            mixer,
            post_attn_norm,
            moe: MoeFfn {
                router,
                used: hp.n_expert_used,
                inter: hp.n_ff_exp,
                gate_exps,
                up_exps,
                down_exps,
                shared_gate_inp,
                shared_gate,
                shared_up,
                shared_down,
                shared_inter: hp.n_ff_shexp,
            },
        });
    }

    let kv = KVCache::try_new_hybrid(
        attn_layers,
        config.max_position_embeddings,
        hp.n_kv,
        hp.head_dim,
        &recurrent_lens,
    )?;
    let model = HybridModel {
        layers: Vec::new(),
        embedding,
        embedding_inverse: None,
        output,
        attn_layers,
        recurrent_lens,
        mtp: None,
        nemochonk: None,
        udream: None,
        qwen3next: Some(Decoder {
            layers,
            weight_bytes,
        }),
        vortiax: None,
    };
    Ok((model, kv))
}

/// Splits `mixed_ba` (layout `[2 * rep, n_k_heads]` where `rep = n_v_heads / n_k_heads`) into
/// `beta[n_v_heads]` and `alpha[n_v_heads]`.
fn split_ba(mixed_ba: &[f32], n_k_heads: usize, n_v_heads: usize, beta: &mut [f32], alpha: &mut [f32]) {
    let rep = n_v_heads / n_k_heads;
    let stride = 2 * rep;
    for kh in 0..n_k_heads {
        let base = kh * stride;
        for r in 0..rep {
            beta[kh * rep + r] = mixed_ba[base + r];
            alpha[kh * rep + r] = mixed_ba[base + rep + r];
        }
    }
}

/// Softmax + top-`k` selection (ties broken by lower index) + renormalization.
fn select_experts(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut probs = logits.to_vec();
    softmax(&mut probs);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    order.truncate(k);
    let sum: f32 = order.iter().map(|&i| probs[i]).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    order.into_iter().map(|i| (i, probs[i] * inv)).collect()
}

impl Decoder {
    pub(crate) fn set_num_threads(&mut self, threads: usize) {
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::DeltaNet(m) => {
                    m.qkv.set_num_threads(threads);
                    m.z.set_num_threads(threads);
                    match &mut m.ba {
                        BaProj::Combined(p) => p.set_num_threads(threads),
                        BaProj::Split { beta, alpha } => {
                            beta.set_num_threads(threads);
                            alpha.set_num_threads(threads);
                        }
                    }
                    m.out.set_num_threads(threads);
                }
                Mixer::Attention(m) => {
                    m.q.set_num_threads(threads);
                    m.k.set_num_threads(threads);
                    m.v.set_num_threads(threads);
                    m.o.set_num_threads(threads);
                }
            }
            layer.moe.router.set_num_threads(threads);
            for p in layer
                .moe
                .gate_exps
                .iter_mut()
                .chain(&mut layer.moe.up_exps)
                .chain(&mut layer.moe.down_exps)
            {
                p.set_num_threads(threads);
            }
            layer.moe.shared_gate.set_num_threads(threads);
            layer.moe.shared_up.set_num_threads(threads);
            layer.moe.shared_down.set_num_threads(threads);
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub(crate) fn forward(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        proj: &mut ProjScratch,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) {
        let mut exec = Execution {
            cpu: proj,
            #[cfg(feature = "cuda")]
            cuda: None,
        };
        self.execute(x, pos, kv, eps, &mut exec, observer)
            .expect("CPU qwen3next forward must not fail");
    }

    pub(super) fn execute(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        exec: &mut Execution<'_>,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        let h = x.len();
        let mut xn = vec![0.0f32; h];
        let mut mix = vec![0.0f32; h];
        let mut ffn_out = vec![0.0f32; h];

        for (li, layer) in self.layers.iter().enumerate() {
            rms_norm(x, &layer.attn_norm, eps, &mut xn);
            match &layer.mixer {
                Mixer::DeltaNet(m) => m.forward(li, &xn, kv, eps, &mut mix, exec)?,
                Mixer::Attention(m) => m.forward(li, &xn, pos, kv, eps, &mut mix, exec)?,
            }
            add_residual(x, &mix);

            rms_norm(x, &layer.post_attn_norm, eps, &mut xn);
            layer.moe.forward(li, &xn, &mut ffn_out, exec)?;
            add_residual(x, &ffn_out);

            observer(li, x);
        }
        Ok(())
    }
}

impl DeltaNet {
    fn forward(
        &self,
        il: usize,
        x: &[f32],
        kv: &mut KVCache,
        eps: f32,
        out: &mut [f32],
        exec: &mut Execution<'_>,
    ) -> Result<(), String> {
        let hd = self.head_dim;
        let key_dim = self.n_k_heads * hd;
        let value_dim = self.n_v_heads * hd;
        let ch = 2 * key_dim + value_dim;
        let nv = self.n_v_heads;
        let repeat_factor = nv / self.n_k_heads;
        let repeat_qk_contiguous = matches!(self.ba, BaProj::Combined(_));

        let mut qkv = vec![0.0f32; ch];
        let mut z = vec![0.0f32; value_dim];
        let mut mixed_ba = vec![0.0f32; 2 * nv];
        let mut beta = vec![0.0f32; nv];
        let mut alpha = vec![0.0f32; nv];
        let mut conv_out = vec![0.0f32; ch];
        let mut conv_silu = vec![0.0f32; ch];

        exec.proj(&format!("blk.{il}.attn_qkv.weight"), &self.qkv, x, &mut qkv)?;
        exec.proj(&format!("blk.{il}.attn_gate.weight"), &self.z, x, &mut z)?;
        match &self.ba {
            BaProj::Combined(p) => {
                exec.proj(&format!("blk.{il}.ssm_ba.weight"), p, x, &mut mixed_ba)?;
                split_ba(&mixed_ba, self.n_k_heads, nv, &mut beta, &mut alpha);
            }
            BaProj::Split {
                beta: beta_proj,
                alpha: alpha_proj,
            } => {
                exec.proj(&format!("blk.{il}.ssm_beta.weight"), beta_proj, x, &mut beta)?;
                exec.proj(&format!("blk.{il}.ssm_alpha.weight"), alpha_proj, x, &mut alpha)?;
            }
        }
        for b in &mut beta {
            *b = sigmoid_f32(*b);
        }
        for (h, g) in alpha.iter_mut().enumerate() {
            *g = softplus_f32(*g + self.dt_bias[h]) * self.a[h];
        }

        let (conv_state, ssm_state) = kv.recurrent_state_mut(self.rec_index);
        causal_conv_step(conv_state, &self.conv_w, self.kernel, &qkv, None, &mut conv_out);
        silu(&conv_out, &mut conv_silu);

        let n = hd as f32;
        let eps_l2 = eps / n;
        let inv_sqrt = 1.0 / n.sqrt();
        let ones = vec![1.0f32; hd];
        let mut head = vec![0.0f32; hd];
        for h in 0..2 * self.n_k_heads {
            let v = &mut conv_silu[h * hd..(h + 1) * hd];
            head.copy_from_slice(v);
            rms_norm(&head, &ones, eps_l2, v);
            for val in v.iter_mut() {
                *val *= inv_sqrt;
            }
        }

        let scale = 1.0 / n.sqrt();
        let mut delta = vec![0.0f32; hd];
        let mut core_out = vec![0.0f32; value_dim];
        for h in 0..nv {
            let kh = if repeat_qk_contiguous {
                h / repeat_factor
            } else {
                h % self.n_k_heads
            };
            let q = &conv_silu[kh * hd..(kh + 1) * hd];
            let k = &conv_silu[key_dim + kh * hd..key_dim + (kh + 1) * hd];
            let v = &conv_silu[2 * key_dim + h * hd..2 * key_dim + (h + 1) * hd];
            let st = &mut ssm_state[h * hd * hd..(h + 1) * hd * hd];
            let decay = alpha[h].exp();
            for e in st.iter_mut() {
                *e *= decay;
            }
            for j in 0..hd {
                let sum = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], k);
                delta[j] = (v[j] - sum) * beta[h];
            }
            rank_one_update(st, k, &delta, hd);
            for j in 0..hd {
                core_out[h * hd + j] = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], q) * scale;
            }
        }

        let mut z_silu = vec![0.0f32; value_dim];
        silu(&z, &mut z_silu);
        for h in 0..nv {
            head.copy_from_slice(&core_out[h * hd..(h + 1) * hd]);
            let o = &mut core_out[h * hd..(h + 1) * hd];
            rms_norm(&head, &self.norm, eps, o);
            for (val, &g) in o.iter_mut().zip(&z_silu[h * hd..(h + 1) * hd]) {
                *val *= g;
            }
        }
        exec.proj(&format!("blk.{il}.ssm_out.weight"), &self.out, &core_out, out)
    }
}

impl GatedAttention {
    fn forward(
        &self,
        il: usize,
        x: &[f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        out: &mut [f32],
        exec: &mut Execution<'_>,
    ) -> Result<(), String> {
        let hd = self.head_dim;
        let (nq, nkv) = (self.n_head, self.n_kv);
        let mut qg = vec![0.0f32; 2 * nq * hd];
        let mut k = vec![0.0f32; nkv * hd];
        let mut v = vec![0.0f32; nkv * hd];
        let mut q = vec![0.0f32; nq * hd];
        let mut gate = vec![0.0f32; nq * hd];
        let mut head = vec![0.0f32; hd];

        exec.proj(&format!("blk.{il}.attn_q.weight"), &self.q, x, &mut qg)?;
        exec.proj(&format!("blk.{il}.attn_k.weight"), &self.k, x, &mut k)?;
        exec.proj(&format!("blk.{il}.attn_v.weight"), &self.v, x, &mut v)?;

        for h in 0..nq {
            head.copy_from_slice(&qg[2 * h * hd..2 * h * hd + hd]);
            rms_norm(&head, &self.q_norm, eps, &mut q[h * hd..(h + 1) * hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[2 * h * hd + hd..2 * (h + 1) * hd]);
        }
        for h in 0..nkv {
            head.copy_from_slice(&k[h * hd..(h + 1) * hd]);
            rms_norm(&head, &self.k_norm, eps, &mut k[h * hd..(h + 1) * hd]);
        }
        apply_rope(&mut q, &mut k, pos, nq, nkv, hd, &self.rope);

        let mut k16 = vec![0u16; nkv * hd];
        let mut v16 = vec![0u16; nkv * hd];
        f32_to_f16_slice(&k, &mut k16);
        f32_to_f16_slice(&v, &mut v16);
        kv.append(self.attn_index, pos, &k16, &v16);

        let mut q16 = vec![0u16; nq * hd];
        let mut vkq16 = vec![0u16; nq * hd];
        let mut acc = vec![0.0f32; nq * hd];
        let mut att = vec![0.0f32; nq * hd];
        let layout = HeadsLayout {
            head_dim: hd,
            gqa_ratio: nq / nkv,
            f32_values: true,
            layer: self.attn_index,
            seq_len: pos + 1,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        attend_heads(&layout, &q, &mut q16, &mut vkq16, &mut acc, kv, &mut att, self.q.threads());
        for (a, &g) in att.iter_mut().zip(&gate) {
            *a *= sigmoid_f32(g);
        }
        exec.proj(&format!("blk.{il}.attn_output.weight"), &self.o, &att, out)
    }
}

impl MoeFfn {
    fn forward(&self, il: usize, x: &[f32], out: &mut [f32], exec: &mut Execution<'_>) -> Result<(), String> {
        let n_exp = self.gate_exps.len();
        let mut logits = vec![0.0f32; n_exp];
        exec.proj(&format!("blk.{il}.ffn_gate_inp.weight"), &self.router, x, &mut logits)?;
        let selected = select_experts(&logits, self.used);

        out.fill(0.0);
        let mut g_buf = vec![0.0f32; self.inter];
        let mut u_buf = vec![0.0f32; self.inter];
        let mut h_buf = vec![0.0f32; self.inter];
        let mut e_out = vec![0.0f32; x.len()];
        let gate_name = format!("blk.{il}.ffn_gate_exps.weight");
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_name = format!("blk.{il}.ffn_down_exps.weight");
        for (idx, w) in selected {
            exec.expert(&gate_name, &self.gate_exps[idx], idx, x, &mut g_buf)?;
            exec.expert(&up_name, &self.up_exps[idx], idx, x, &mut u_buf)?;
            swiglu(&g_buf, &u_buf, &mut h_buf);
            exec.expert(&down_name, &self.down_exps[idx], idx, &h_buf, &mut e_out)?;
            for (o, &v) in out.iter_mut().zip(&e_out) {
                *o = w.mul_add(v, *o);
            }
        }

        let mut sg_buf = vec![0.0f32; self.shared_inter];
        let mut su_buf = vec![0.0f32; self.shared_inter];
        let mut sh_buf = vec![0.0f32; self.shared_inter];
        let mut s_out = vec![0.0f32; x.len()];
        exec.proj(&format!("blk.{il}.ffn_gate_shexp.weight"), &self.shared_gate, x, &mut sg_buf)?;
        exec.proj(&format!("blk.{il}.ffn_up_shexp.weight"), &self.shared_up, x, &mut su_buf)?;
        swiglu(&sg_buf, &su_buf, &mut sh_buf);
        exec.proj(&format!("blk.{il}.ffn_down_shexp.weight"), &self.shared_down, &sh_buf, &mut s_out)?;
        let gate_val = sigmoid_f32(ggml_vec_dot_f32(&self.shared_gate_inp, x));
        for (o, &v) in out.iter_mut().zip(&s_out) {
            *o = gate_val.mul_add(v, *o);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ba_split_matches_qwen3next_layout() {
        let mixed = [1.0f32, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let mut beta = [0.0f32; 4];
        let mut alpha = [0.0f32; 4];
        split_ba(&mixed, 2, 4, &mut beta, &mut alpha);
        assert_eq!(beta, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(alpha, [10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn moe_router_softmax_topk_renorm() {
        let logits = [0.1f32, 2.0, -1.0, 2.0, 0.5];
        let selected = select_experts(&logits, 2);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].0, 1);
        assert_eq!(selected[1].0, 3);
        let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((selected[0].1 - 0.5).abs() < 1e-6);
        assert!((selected[1].1 - 0.5).abs() < 1e-6);
    }

    fn f32_proj(rows: usize, cols: usize, weights: Vec<f32>) -> Proj {
        assert_eq!(weights.len(), rows * cols);
        Proj {
            weights: super::super::Weights::F32(weights),
            rows,
            cols,
            hadamard: None,
        }
    }

    fn make_seq_vec(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32 + seed) * 1.37).sin()) * 0.25)
            .collect()
    }

    #[test]
    fn split_ba_deltanet_matches_combined_ba_layout() {
        let h = 8;
        let nk = 2;
        let nv = 4;
        let hd = 4;
        let key_dim = nk * hd;
        let value_dim = nv * hd;
        let ch = 2 * key_dim + value_dim;
        let kernel = 3;

        let x = make_seq_vec(h, 0.5);
        let qkv_w = make_seq_vec(ch * h, 1.0);
        let z_w = make_seq_vec(value_dim * h, 2.0);
        let beta_w = make_seq_vec(nv * h, 3.0);
        let alpha_w = make_seq_vec(nv * h, 4.0);
        let conv_w = make_seq_vec(ch * kernel, 5.0);
        let dt_bias = make_seq_vec(nv, 6.0);
        let a = vec![-0.5f32; nv];
        let norm = vec![1.0f32; hd];
        let out_w = make_seq_vec(h * value_dim, 7.0);

        // Build equivalent combined `ssm_ba` weights in `[2 * rep, nk]` layout.
        let rep = nv / nk;
        let mut combined_w = vec![0.0f32; 2 * nv * h];
        for kh in 0..nk {
            for r in 0..rep {
                let b_dst = (kh * 2 * rep + r) * h;
                let a_dst = (kh * 2 * rep + rep + r) * h;
                let src = (kh * rep + r) * h;
                combined_w[b_dst..b_dst + h].copy_from_slice(&beta_w[src..src + h]);
                combined_w[a_dst..a_dst + h].copy_from_slice(&alpha_w[src..src + h]);
            }
        }

        let dn_split = DeltaNet {
            qkv: f32_proj(ch, h, qkv_w.clone()),
            z: f32_proj(value_dim, h, z_w.clone()),
            ba: BaProj::Split {
                beta: f32_proj(nv, h, beta_w),
                alpha: f32_proj(nv, h, alpha_w),
            },
            conv_w: conv_w.clone(),
            dt_bias: dt_bias.clone(),
            a: a.clone(),
            norm: norm.clone(),
            out: f32_proj(h, value_dim, out_w.clone()),
            n_k_heads: nk,
            n_v_heads: nv,
            head_dim: hd,
            kernel,
            rec_index: 0,
        };
        let dn_combined = DeltaNet {
            qkv: f32_proj(ch, h, qkv_w),
            z: f32_proj(value_dim, h, z_w),
            ba: BaProj::Combined(f32_proj(2 * nv, h, combined_w)),
            conv_w,
            dt_bias,
            a,
            norm,
            out: f32_proj(h, value_dim, out_w),
            n_k_heads: nk,
            n_v_heads: nv,
            head_dim: hd,
            kernel,
            rec_index: 0,
        };

        let rec = [((kernel - 1) * ch, nv * hd * hd)];
        let mut kv_split = KVCache::try_new_hybrid(0, 8, 1, hd, &rec).unwrap();
        let mut kv_combined = KVCache::try_new_hybrid(0, 8, 1, hd, &rec).unwrap();
        let mut scratch = ProjScratch::default();
        let mut out_split = vec![0.0f32; h];
        let mut out_combined = vec![0.0f32; h];

        for step in 0..3 {
            let x_step: Vec<f32> = x.iter().map(|&v| v + step as f32 * 0.1).collect();
            let mut exec = Execution {
                cpu: &mut scratch,
                #[cfg(feature = "cuda")]
                cuda: None,
            };
            dn_split.forward(0, &x_step, &mut kv_split, 1e-6, &mut out_split, &mut exec).unwrap();
            dn_combined.forward(0, &x_step, &mut kv_combined, 1e-6, &mut out_combined, &mut exec).unwrap();
            assert!(out_split.iter().all(|v| v.is_finite()));
            assert!(out_combined.iter().all(|v| v.is_finite()));
            // With `nk = 2, nv = 4`, `qwen35moe` (split) indexes Q/K with `h % nk` while
            // `qwen3next` (combined) repeats Q/K contiguously with `h / (nv / nk)`.
            assert_ne!(out_split, out_combined, "step {step}: split and combined Q/K head maps must differ when nv > nk");
        }
    }

    #[test]
    fn qwen35moe_two_layer_decoder_forward_finite_and_deterministic() {
        let h = 8;
        let nk = 2;
        let nv = 2;
        let hd_ssm = 4;
        let key_dim = nk * hd_ssm;
        let val_dim = nv * hd_ssm;
        let ch = 2 * key_dim + val_dim;
        let kernel = 2;
        let n_head = 2;
        let n_kv = 1;
        let hd_attn = 4;
        let n_exp = 3;
        let inter = 4;

        let make_moe = |seed: f32| MoeFfn {
            router: f32_proj(n_exp, h, make_seq_vec(n_exp * h, seed)),
            used: 2,
            inter,
            gate_exps: (0..n_exp)
                .map(|i| f32_proj(inter, h, make_seq_vec(inter * h, seed + i as f32 + 1.0)))
                .collect(),
            up_exps: (0..n_exp)
                .map(|i| f32_proj(inter, h, make_seq_vec(inter * h, seed + i as f32 + 4.0)))
                .collect(),
            down_exps: (0..n_exp)
                .map(|i| f32_proj(h, inter, make_seq_vec(h * inter, seed + i as f32 + 7.0)))
                .collect(),
            shared_gate_inp: make_seq_vec(h, seed + 10.0),
            shared_gate: f32_proj(inter, h, make_seq_vec(inter * h, seed + 11.0)),
            shared_up: f32_proj(inter, h, make_seq_vec(inter * h, seed + 12.0)),
            shared_down: f32_proj(h, inter, make_seq_vec(h * inter, seed + 13.0)),
            shared_inter: inter,
        };

        let rope = RopeConfig::plain(crate::config::RopeMode::Neox, hd_attn, 10000.0, 0);

        let dec = Decoder {
            layers: vec![
                Layer {
                    attn_norm: vec![1.0; h],
                    mixer: Mixer::DeltaNet(DeltaNet {
                        qkv: f32_proj(ch, h, make_seq_vec(ch * h, 1.0)),
                        z: f32_proj(val_dim, h, make_seq_vec(val_dim * h, 2.0)),
                        ba: BaProj::Split {
                            beta: f32_proj(nv, h, make_seq_vec(nv * h, 3.0)),
                            alpha: f32_proj(nv, h, make_seq_vec(nv * h, 4.0)),
                        },
                        conv_w: make_seq_vec(ch * kernel, 5.0),
                        dt_bias: make_seq_vec(nv, 6.0),
                        a: vec![-0.3; nv],
                        norm: vec![1.0; hd_ssm],
                        out: f32_proj(h, val_dim, make_seq_vec(h * val_dim, 7.0)),
                        n_k_heads: nk,
                        n_v_heads: nv,
                        head_dim: hd_ssm,
                        kernel,
                        rec_index: 0,
                    }),
                    post_attn_norm: vec![1.0; h],
                    moe: make_moe(20.0),
                },
                Layer {
                    attn_norm: vec![1.0; h],
                    mixer: Mixer::Attention(GatedAttention {
                        q: f32_proj(2 * n_head * hd_attn, h, make_seq_vec(2 * n_head * hd_attn * h, 8.0)),
                        k: f32_proj(n_kv * hd_attn, h, make_seq_vec(n_kv * hd_attn * h, 9.0)),
                        v: f32_proj(n_kv * hd_attn, h, make_seq_vec(n_kv * hd_attn * h, 10.0)),
                        o: f32_proj(h, n_head * hd_attn, make_seq_vec(h * n_head * hd_attn, 11.0)),
                        q_norm: vec![1.0; hd_attn],
                        k_norm: vec![1.0; hd_attn],
                        n_head,
                        n_kv,
                        head_dim: hd_attn,
                        rope,
                        attn_index: 0,
                    }),
                    post_attn_norm: vec![1.0; h],
                    moe: make_moe(40.0),
                },
            ],
            weight_bytes: 0,
        };

        let rec = [((kernel - 1) * ch, nv * hd_ssm * hd_ssm)];
        let mut kv1 = KVCache::try_new_hybrid(1, 8, n_kv, hd_attn, &rec).unwrap();
        let mut kv2 = KVCache::try_new_hybrid(1, 8, n_kv, hd_attn, &rec).unwrap();
        let mut scratch = ProjScratch::default();
        let mut observed_layers = Vec::new();
        let mut x1 = make_seq_vec(h, 0.25);
        let mut x2 = x1.clone();

        dec.forward(&mut x1, 0, &mut kv1, 1e-6, &mut scratch, &mut |li, _| {
            observed_layers.push(li);
        });
        dec.forward(&mut x2, 0, &mut kv2, 1e-6, &mut scratch, &mut |_, _| {});

        assert_eq!(observed_layers, vec![0, 1]);
        assert!(x1.iter().all(|v| v.is_finite()));
        assert_eq!(x1, x2);
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_bytes(kv: &[(&str, u32, Vec<u8>)], tensors: &[(&str, &[u64], u32)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, vtype, payload) in kv {
            push_str(&mut buf, k);
            buf.extend_from_slice(&vtype.to_le_bytes());
            buf.extend_from_slice(payload);
        }
        let mut offset = 0u64;
        for (name, dims, ty) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            let mut n_elems = 1u64;
            for d in *dims {
                n_elems *= *d;
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_size = match *ty {
                GGML_TYPE_F32 => n_elems * 4,
                GGML_TYPE_TQ1_0 => (n_elems / 256) * 54,
                GGML_TYPE_TQ2_0 => (n_elems / 256) * 66,
                _ => n_elems * 4,
            };
            offset += byte_size.div_ceil(32) * 32;
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.resize(buf.len() + offset as usize, 0);
        buf
    }

    fn kv_u32(val: u32) -> Vec<u8> {
        val.to_le_bytes().to_vec()
    }

    fn kv_string(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        push_str(&mut v, s);
        v
    }

    fn kv_bool_array(vals: &[bool]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            v.push(u8::from(b));
        }
        v
    }

    #[test]
    fn qwen35moe_config_and_validation_recognize_split_ba() {
        let kv: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, kv_string("qwen35moe")),
            ("qwen35moe.vocab_size", 4, kv_u32(16)),
            ("qwen35moe.embedding_length", 4, kv_u32(256)),
            ("qwen35moe.block_count", 4, kv_u32(1)),
            ("qwen35moe.attention.head_count", 4, kv_u32(2)),
            ("qwen35moe.attention.head_count_kv", 4, kv_u32(1)),
            ("qwen35moe.attention.key_length", 4, kv_u32(8)),
            ("qwen35moe.attention.value_length", 4, kv_u32(8)),
            ("qwen35moe.expert_count", 4, kv_u32(2)),
            ("qwen35moe.expert_used_count", 4, kv_u32(1)),
            ("qwen35moe.expert_feed_forward_length", 4, kv_u32(256)),
            ("qwen35moe.expert_shared_feed_forward_length", 4, kv_u32(256)),
            ("qwen35moe.ssm.conv_kernel", 4, kv_u32(4)),
            ("qwen35moe.ssm.state_size", 4, kv_u32(8)),
            ("qwen35moe.ssm.group_count", 4, kv_u32(2)),
            ("qwen35moe.ssm.time_step_rank", 4, kv_u32(4)),
            ("qwen35moe.ssm.inner_size", 4, kv_u32(32)),
            ("qwen35moe.full_attention_interval", 4, kv_u32(4)),
            ("qwen35moe.attention.recurrent_layers", 9, kv_bool_array(&[true])),
        ];

        let mut tensors: Vec<(&str, &[u64], u32)> = vec![
            ("token_embd.weight", &[256, 16], GGML_TYPE_F32),
            ("output_norm.weight", &[256], GGML_TYPE_F32),
            ("blk.0.attn_norm.weight", &[256], GGML_TYPE_F32),
            ("blk.0.post_attention_norm.weight", &[256], GGML_TYPE_F32),
            ("blk.0.attn_qkv.weight", &[256, 64], GGML_TYPE_F32),
            ("blk.0.attn_gate.weight", &[256, 32], GGML_TYPE_F32),
            ("blk.0.ssm_conv1d.weight", &[4, 64], GGML_TYPE_F32),
            ("blk.0.ssm_a", &[4], GGML_TYPE_F32),
            ("blk.0.ssm_dt.bias", &[4], GGML_TYPE_F32),
            ("blk.0.ssm_norm.weight", &[8], GGML_TYPE_F32),
            ("blk.0.ssm_out.weight", &[32, 256], GGML_TYPE_F32),
            ("blk.0.ffn_gate_inp.weight", &[256, 2], GGML_TYPE_F32),
            ("blk.0.ffn_gate_exps.weight", &[256, 256, 2], GGML_TYPE_TQ1_0),
            ("blk.0.ffn_up_exps.weight", &[256, 256, 2], GGML_TYPE_TQ1_0),
            ("blk.0.ffn_down_exps.weight", &[256, 256, 2], GGML_TYPE_TQ1_0),
            ("blk.0.ffn_gate_inp_shexp.weight", &[256], GGML_TYPE_F32),
            ("blk.0.ffn_gate_shexp.weight", &[256, 256], GGML_TYPE_F32),
            ("blk.0.ffn_up_shexp.weight", &[256, 256], GGML_TYPE_F32),
            ("blk.0.ffn_down_shexp.weight", &[256, 256], GGML_TYPE_F32),
        ];

        let tmp_bad = std::env::temp_dir().join("quintrit_test_qwen35moe_bad.gguf");
        std::fs::write(&tmp_bad, build_gguf_bytes(&kv, &tensors)).unwrap();
        let gguf_bad = GgufFile::open(&tmp_bad).expect("parse synthetic bad gguf");
        let cfg = ModelConfig::from_gguf(&gguf_bad).expect("config should recognize qwen35moe");
        assert_eq!(cfg.architecture, ModelArchitecture::Qwen35Moe);
        assert_eq!(cfg.rope.mode, crate::config::RopeMode::Neox);
        assert!(validate(&gguf_bad, &cfg).is_err(), "missing ssm_beta/ssm_alpha must fail");
        let _ = std::fs::remove_file(&tmp_bad);

        tensors.push(("blk.0.ssm_beta.weight", &[256, 4], GGML_TYPE_F32));
        tensors.push(("blk.0.ssm_alpha.weight", &[256, 4], GGML_TYPE_F32));
        let tmp_ok = std::env::temp_dir().join("quintrit_test_qwen35moe_ok.gguf");
        std::fs::write(&tmp_ok, build_gguf_bytes(&kv, &tensors)).unwrap();
        let gguf_ok = GgufFile::open(&tmp_ok).expect("parse synthetic ok gguf");
        validate(&gguf_ok, &cfg).expect("valid qwen35moe header with TQ1_0 experts should pass");
        let _ = std::fs::remove_file(&tmp_ok);
    }
}
