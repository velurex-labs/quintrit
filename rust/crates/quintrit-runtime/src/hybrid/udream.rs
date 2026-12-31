//! Text inference for the UDream 1.0 (`udream`) hybrid SWA/NoPE sparse MoE GGUF layout.
//!
//! UDream-1.0 combines:
//! - 26 transformer layers with GQA (16 query heads, 4 KV heads, `head_dim = 128`) and per-head QK-RMSNorm.
//! - 5:1 hybrid attention: sliding-window local layers (`w = 512`) with Normal RoPE (`theta = 10000`) and global
//!   layers without positional embeddings (NoPE), controlled by `udream.attention.sliding_window_pattern`.
//! - Mixed dense SwiGLU layers (where `feed_forward_length[l] > 0`) and sparse MoE layers (where
//!   `expert_feed_forward_length[l] > 0`), with softmax top-k routing, router bias, renormalized expert weights, and
//!   an always-active shared SwiGLU expert.
//! - Optional folded FiLM conditioning biases (`attn_norm.bias`, `ffn_norm.bias`, `ffn_gate_inp.bias`, `output.bias`).
//! - Blockwise Walsh-Hadamard input transforms (`prism.hadamard.*`) on `Q2_0(b64)` projections and experts.

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

use super::{Hadamard, HadamardSpec, HybridModel, Proj, ProjScratch, Weights};
use crate::attention::attend_heads_window_f32;
use crate::config::{ModelConfig, RopeConfig};
use crate::kv_cache::KVCache;
use crate::layer::{BlockScaledLayer, LinearLayer};
use crate::ops::{add_residual, apply_rope, f32_to_f16_slice, rms_norm, softmax, swiglu};
use crate::quant::F16Layer;
use quintrit_format::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q2_0, GgufFile, GgufMetadataValue,
};
use std::collections::HashSet;

pub(crate) const METADATA_KEYS: &[&str] = &[
    "attention.sliding_window",
    "attention.sliding_window_pattern",
];

#[derive(Clone)]
pub(crate) struct Decoder {
    layers: Vec<Layer>,
    output_bias: Option<Vec<f32>>,
    sliding_window: usize,
    rope: RopeConfig,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    weight_bytes: usize,
}

#[derive(Clone)]
struct Layer {
    attn_norm: Vec<f32>,
    attn_norm_bias: Option<Vec<f32>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    sliding_window: bool,
    ffn_norm: Vec<f32>,
    ffn_norm_bias: Option<Vec<f32>>,
    ffn: FeedForward,
}

#[derive(Clone)]
enum FeedForward {
    Dense(SwiGlu),
    Moe(MoeLayer),
}

#[derive(Clone)]
struct SwiGlu {
    gate: Projection,
    up: Projection,
    down: Projection,
    inter: usize,
}

#[derive(Clone)]
struct MoeLayer {
    router: Projection,
    router_bias: Option<Vec<f32>>,
    used: usize,
    inter: usize,
    gate_exps: ExpertGroup,
    up_exps: ExpertGroup,
    down_exps: ExpertGroup,
    shared: SwiGlu,
}

#[derive(Clone)]
struct ExpertGroup {
    #[cfg(feature = "cuda")]
    name: String,
    #[cfg(feature = "cuda")]
    hadamard: Option<Hadamard>,
    #[cfg(feature = "cuda")]
    rows: usize,
    experts: Vec<Proj>,
}

#[derive(Clone)]
struct Projection {
    #[cfg(feature = "cuda")]
    name: String,
    cpu: Proj,
}

struct Execution<'a> {
    cpu: &'a mut ProjScratch,
    #[cfg(feature = "cuda")]
    cuda: Option<&'a mut cuda::Work>,
}

impl Projection {
    fn forward(
        &self,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = execution.cuda.as_mut()
            && let Some(result) = cuda.forward(&self.name, x, out, self.cpu.hadamard.as_ref())
        {
            return result;
        }
        self.cpu.forward(x, out, execution.cpu);
        Ok(())
    }

    fn set_num_threads(&mut self, threads: usize) {
        self.cpu.set_num_threads(threads);
    }

    fn memory_bytes(&self) -> usize {
        self.cpu.memory_bytes()
    }
}

impl ExpertGroup {
    fn forward(
        &self,
        expert_id: usize,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = execution.cuda.as_mut() {
            return cuda.expert(&self.name, self.hadamard.as_ref(), self.rows, expert_id, x, out);
        }
        self.experts[expert_id].forward(x, out, execution.cpu);
        Ok(())
    }

    fn set_num_threads(&mut self, threads: usize) {
        for p in &mut self.experts {
            p.set_num_threads(threads);
        }
    }

    fn memory_bytes(&self) -> usize {
        self.experts.iter().map(Proj::memory_bytes).sum()
    }
}

impl SwiGlu {
    fn forward(
        &self,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        let mut gate = vec![0.0; self.inter];
        let mut up = vec![0.0; self.inter];
        let mut hidden = vec![0.0; self.inter];
        self.gate.forward(x, &mut gate, execution)?;
        self.up.forward(x, &mut up, execution)?;
        swiglu(&gate, &up, &mut hidden);
        self.down.forward(&hidden, out, execution)
    }

    fn set_num_threads(&mut self, threads: usize) {
        self.gate.set_num_threads(threads);
        self.up.set_num_threads(threads);
        self.down.set_num_threads(threads);
    }

    fn memory_bytes(&self) -> usize {
        self.gate.memory_bytes() + self.up.memory_bytes() + self.down.memory_bytes()
    }
}

/// Softmax top-k routing with optional additive router bias and top-k renormalization:
/// `probs = softmax(logits + bias)`, select `used` experts with largest probabilities (ties broken by lower index),
/// and renormalize `w_i = p_i / sum(p_top_k)`.
pub(crate) fn select_softmax_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    used: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut scores = logits.to_vec();
    if let Some(b) = bias {
        for (s, &bi) in scores.iter_mut().zip(b.iter()) {
            *s += bi;
        }
    }
    softmax(&mut scores);
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(used);
    let mut weights: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
    let sum: f32 = weights.iter().sum();
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    (order, weights)
}

impl MoeLayer {
    fn forward(
        &self,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        let mut logits = vec![0.0; self.router.cpu.rows];
        self.router.forward(x, &mut logits, execution)?;
        let (chosen, weights) = select_softmax_experts(&logits, self.router_bias.as_deref(), self.used);

        out.fill(0.0);
        let mut gate = vec![0.0; self.inter];
        let mut up = vec![0.0; self.inter];
        let mut hidden = vec![0.0; self.inter];
        let mut expert_out = vec![0.0; out.len()];
        for (&expert_id, &weight) in chosen.iter().zip(&weights) {
            self.gate_exps.forward(expert_id, x, &mut gate, execution)?;
            self.up_exps.forward(expert_id, x, &mut up, execution)?;
            swiglu(&gate, &up, &mut hidden);
            self.down_exps.forward(expert_id, &hidden, &mut expert_out, execution)?;
            for (dst, &val) in out.iter_mut().zip(&expert_out) {
                *dst += val * weight;
            }
        }

        let mut shared_out = vec![0.0; out.len()];
        self.shared.forward(x, &mut shared_out, execution)?;
        add_residual(out, &shared_out);
        Ok(())
    }

    fn set_num_threads(&mut self, threads: usize) {
        self.router.set_num_threads(threads);
        self.gate_exps.set_num_threads(threads);
        self.up_exps.set_num_threads(threads);
        self.down_exps.set_num_threads(threads);
        self.shared.set_num_threads(threads);
    }

    fn memory_bytes(&self) -> usize {
        self.router.memory_bytes()
            + self.gate_exps.memory_bytes()
            + self.up_exps.memory_bytes()
            + self.down_exps.memory_bytes()
            + self.shared.memory_bytes()
    }
}

fn rms_norm_with_bias(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    rms_norm(x, weight, eps, out);
    if let Some(b) = bias {
        for (o, &bi) in out.iter_mut().zip(b.iter()) {
            *o += bi;
        }
    }
}

impl Decoder {
    pub(crate) fn output_bias(&self) -> Option<&[f32]> {
        self.output_bias.as_deref()
    }

    pub(crate) fn set_num_threads(&mut self, threads: usize) {
        for layer in &mut self.layers {
            layer.q.set_num_threads(threads);
            layer.k.set_num_threads(threads);
            layer.v.set_num_threads(threads);
            layer.o.set_num_threads(threads);
            match &mut layer.ffn {
                FeedForward::Dense(d) => d.set_num_threads(threads),
                FeedForward::Moe(m) => m.set_num_threads(threads),
            }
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
        scratch: &mut ProjScratch,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) {
        let mut execution = Execution {
            cpu: scratch,
            #[cfg(feature = "cuda")]
            cuda: None,
        };
        self.execute(x, pos, kv, eps, &mut execution, observer)
            .expect("UDream CPU forward");
    }

    fn execute(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        execution: &mut Execution<'_>,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        let hidden = x.len();
        let hd = self.head_dim;
        let q_dim = self.num_q_heads * hd;
        let kv_dim = self.num_kv_heads * hd;
        let gqa_ratio = self.num_q_heads / self.num_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut xn = vec![0.0; hidden];
        let mut q = vec![0.0; q_dim];
        let mut k = vec![0.0; kv_dim];
        let mut v = vec![0.0; kv_dim];
        let mut k16 = vec![0u16; kv_dim];
        let mut v16 = vec![0u16; kv_dim];
        let mut attn_out = vec![0.0; q_dim];
        let mut proj_out = vec![0.0; hidden];
        let mut head_tmp = vec![0.0; hd];

        for (li, layer) in self.layers.iter().enumerate() {
            // 1. Attention pre-norm (+ optional folded FiLM bias)
            rms_norm_with_bias(x, &layer.attn_norm, layer.attn_norm_bias.as_deref(), eps, &mut xn);

            // 2. Q, K, V projections
            layer.q.forward(&xn, &mut q, execution)?;
            layer.k.forward(&xn, &mut k, execution)?;
            layer.v.forward(&xn, &mut v, execution)?;

            // 3. Per-head QK-RMSNorm
            for head in q.chunks_exact_mut(hd) {
                head_tmp.copy_from_slice(head);
                rms_norm(&head_tmp, &layer.q_norm, eps, head);
            }
            for head in k.chunks_exact_mut(hd) {
                head_tmp.copy_from_slice(head);
                rms_norm(&head_tmp, &layer.k_norm, eps, head);
            }

            // 4. RoPE on sliding-window layers; NoPE on global layers
            if layer.sliding_window {
                apply_rope(&mut q, &mut k, pos, self.num_q_heads, self.num_kv_heads, hd, &self.rope);
            }

            // 5. Append K and V to KV cache (F16)
            f32_to_f16_slice(&k, &mut k16);
            f32_to_f16_slice(&v, &mut v16);
            kv.append(li, pos, &k16, &v16);

            // 6. Causal attention (sliding window or global)
            let end = pos + 1;
            let start = if layer.sliding_window {
                end.saturating_sub(self.sliding_window)
            } else {
                0
            };
            attend_heads_window_f32(&q, kv, li, gqa_ratio, hd, start..end, scale, &mut attn_out);

            // 7. Output projection + residual
            layer.o.forward(&attn_out, &mut proj_out, execution)?;
            add_residual(x, &proj_out);

            // 8. FFN pre-norm (+ optional folded FiLM bias)
            rms_norm_with_bias(x, &layer.ffn_norm, layer.ffn_norm_bias.as_deref(), eps, &mut xn);

            // 9. Dense SwiGLU or Sparse MoE + Shared Expert + residual
            match &layer.ffn {
                FeedForward::Dense(dense) => dense.forward(&xn, &mut proj_out, execution)?,
                FeedForward::Moe(moe) => moe.forward(&xn, &mut proj_out, execution)?,
            }
            add_residual(x, &proj_out);

            observer(li, x);
        }
        Ok(())
    }
}

struct Reader<'a> {
    g: &'a GgufFile,
    hadamard: Option<HadamardSpec>,
    threads: Option<usize>,
    seen: HashSet<String>,
}

impl<'a> Reader<'a> {
    fn new(g: &'a GgufFile, threads: Option<usize>) -> Result<Self, String> {
        Ok(Self {
            g,
            hadamard: HadamardSpec::from_gguf(g)?,
            threads,
            seen: HashSet::new(),
        })
    }

    fn tensor(&mut self, name: &str, dims: &[usize], types: &[u32]) -> Result<u32, String> {
        let info = self
            .g
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing UDream tensor '{name}'"))?;
        if info.shape != dims || !types.contains(&info.tensor_type) {
            return Err(format!(
                "invalid UDream tensor '{name}': shape {:?}, type {}; expected {dims:?}, types {types:?}",
                info.shape, info.tensor_type
            ));
        }
        if info.tensor_type == GGML_TYPE_Q2_0 {
            let block = info.block_size.unwrap_or(64);
            if block != 64 || !dims[0].is_multiple_of(64) {
                return Err(format!(
                    "UDream Q2_0 tensor '{name}' requires block size 64 and cols divisible by 64, got block={block}, cols={}",
                    dims[0]
                ));
            }
        }
        if let Some(h) = &self.hadamard
            && h.weights.contains_key(name)
            && !dims[0].is_multiple_of(h.block)
        {
            return Err(format!(
                "UDream tensor '{name}' row width {} must be divisible by Hadamard block {}",
                dims[0], h.block
            ));
        }
        self.seen.insert(name.to_string());
        Ok(info.tensor_type)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        self.tensor(name, &[len], &[GGML_TYPE_F32, GGML_TYPE_F16])?;
        if self.threads.is_none() {
            return Ok(Vec::new());
        }
        self.g
            .get_tensor_f32_cast(name)
            .ok_or_else(|| format!("cannot read UDream vector '{name}'"))
    }

    fn opt_vector(&mut self, name: &str, len: usize) -> Result<Option<Vec<f32>>, String> {
        if !self.g.tensors.contains_key(name) {
            return Ok(None);
        }
        self.vector(name, len).map(Some)
    }

    fn hadamard_for(&self, name: &str, cols: usize) -> Result<Option<Hadamard>, String> {
        match &self.hadamard {
            Some(spec) if spec.weights.contains_key(name) => spec.transform_for(cols).map(Some),
            _ => Ok(None),
        }
    }

    fn proj(&mut self, name: &str, rows: usize, cols: usize, types: &[u32]) -> Result<Proj, String> {
        let ty = self.tensor(name, &[cols, rows], types)?;
        let hadamard = self.hadamard_for(name, cols)?;
        let Some(threads) = self.threads else {
            return Ok(Proj {
                weights: Weights::F32(Vec::new()),
                rows,
                cols,
                hadamard,
            });
        };
        let data = self
            .g
            .get_tensor_data(name)
            .ok_or_else(|| format!("cannot read UDream tensor '{name}'"))?;
        let weights = match ty {
            GGML_TYPE_Q2_0 => {
                let block = self.g.tensors[name].block_size.unwrap_or(64);
                Weights::Ternary(LinearLayer::BlockScaled(BlockScaledLayer::from_q2_0(
                    data, rows, cols, block, threads,
                )?))
            }
            GGML_TYPE_F16 => Weights::F16(F16Layer::from_f16_bytes(data, rows, cols, threads)?),
            GGML_TYPE_F32 => Weights::F32(
                data.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            other => return Err(format!("unsupported UDream projection '{name}' type {other}")),
        };
        Ok(Proj {
            weights,
            rows,
            cols,
            hadamard,
        })
    }

    fn projection(&mut self, name: &str, rows: usize, cols: usize, types: &[u32]) -> Result<Projection, String> {
        let cpu = self.proj(name, rows, cols, types)?;
        Ok(Projection {
            #[cfg(feature = "cuda")]
            name: name.to_string(),
            cpu,
        })
    }

    fn expert_group(
        &mut self,
        name: &str,
        count: usize,
        rows: usize,
        cols: usize,
    ) -> Result<ExpertGroup, String> {
        self.tensor(name, &[cols, rows, count], &[GGML_TYPE_Q2_0])?;
        let hadamard = self.hadamard_for(name, cols)?;
        let experts = if let Some(threads) = self.threads {
            let data = self
                .g
                .get_tensor_data(name)
                .ok_or_else(|| format!("cannot read UDream experts '{name}'"))?;
            let block = self.g.tensors[name].block_size.unwrap_or(64);
            let per = data.len() / count;
            (0..count)
                .map(|e| {
                    let slice = &data[e * per..(e + 1) * per];
                    let layer = BlockScaledLayer::from_q2_0(slice, rows, cols, block, threads)
                        .map_err(|err| format!("{name}[{e}]: {err}"))?;
                    Ok(Proj {
                        weights: Weights::Ternary(LinearLayer::BlockScaled(layer)),
                        rows,
                        cols,
                        hadamard: hadamard.clone(),
                    })
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            Vec::new()
        };
        Ok(ExpertGroup {
            #[cfg(feature = "cuda")]
            name: name.to_string(),
            #[cfg(feature = "cuda")]
            hadamard,
            #[cfg(feature = "cuda")]
            rows,
            experts,
        })
    }

    fn usize_array(&self, key: &str, expected_len: usize) -> Result<Vec<usize>, String> {
        let full = format!("udream.{key}");
        match self.g.metadata.get(&full) {
            Some(GgufMetadataValue::Array(a)) if a.len() == expected_len => a
                .iter()
                .map(|v| {
                    v.as_usize()
                        .ok_or_else(|| format!("invalid integer entry in '{full}'"))
                })
                .collect(),
            _ => Err(format!(
                "missing or invalid '{full}' (expected array of {expected_len} integers)"
            )),
        }
    }

    fn bool_array(&self, key: &str, expected_len: usize) -> Result<Vec<bool>, String> {
        let full = format!("udream.{key}");
        match self.g.metadata.get(&full) {
            Some(GgufMetadataValue::Array(a)) if a.len() == expected_len => a
                .iter()
                .map(|v| {
                    v.as_bool()
                        .ok_or_else(|| format!("invalid bool entry in '{full}'"))
                })
                .collect(),
            _ => Err(format!(
                "missing or invalid '{full}' (expected array of {expected_len} booleans)"
            )),
        }
    }

    fn usize_scalar(&self, key: &str) -> Result<usize, String> {
        let full = format!("udream.{key}");
        self.g
            .metadata
            .get(&full)
            .and_then(|v| v.as_usize())
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("missing or invalid '{full}'"))
    }
}

fn build(
    g: &GgufFile,
    cfg: &ModelConfig,
    threads: Option<usize>,
) -> Result<HybridModel, String> {
    let layers_count = cfg.num_hidden_layers;
    let hidden = cfg.hidden_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;

    let mut r = Reader::new(g, threads)?;
    let sliding_window = r.usize_scalar("attention.sliding_window")?;
    let swa_pattern = r.bool_array("attention.sliding_window_pattern", layers_count)?;
    let dense_lens = r.usize_array("feed_forward_length", layers_count)?;
    let expert_lens = r.usize_array("expert_feed_forward_length", layers_count)?;
    let n_experts = r.usize_scalar("expert_count")?;
    let n_used = r.usize_scalar("expert_used_count")?;
    if n_used > n_experts {
        return Err(format!(
            "udream.expert_used_count ({n_used}) exceeds udream.expert_count ({n_experts})"
        ));
    }
    let shared_inter = r.usize_scalar("expert_shared_feed_forward_length")?;

    let embedding = r.proj("token_embd.weight", cfg.vocab_size, hidden, &[GGML_TYPE_F16])?;
    let output = if g.tensors.contains_key("output.weight") {
        r.proj("output.weight", cfg.vocab_size, hidden, &[GGML_TYPE_F16])?
    } else {
        embedding.clone()
    };
    let _ = r.vector("output_norm.weight", hidden)?;
    let output_bias = r.opt_vector("output.bias", cfg.vocab_size)?;

    let mut layers = Vec::with_capacity(layers_count);
    let mut weight_bytes = 0usize;

    for l in 0..layers_count {
        let name = |s: &str| format!("blk.{l}.{s}");
        let attn_norm = r.vector(&name("attn_norm.weight"), hidden)?;
        let attn_norm_bias = r.opt_vector(&name("attn_norm.bias"), hidden)?;
        let q_norm = r.vector(&name("attn_q_norm.weight"), hd)?;
        let k_norm = r.vector(&name("attn_k_norm.weight"), hd)?;
        let q = r.projection(&name("attn_q.weight"), q_dim, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?;
        let k = r.projection(&name("attn_k.weight"), kv_dim, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?;
        let v = r.projection(&name("attn_v.weight"), kv_dim, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?;
        let o = r.projection(&name("attn_output.weight"), hidden, q_dim, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?;

        let ffn_norm = r.vector(&name("ffn_norm.weight"), hidden)?;
        let ffn_norm_bias = r.opt_vector(&name("ffn_norm.bias"), hidden)?;

        let dense_ff = dense_lens[l];
        let exp_ff = expert_lens[l];
        if (dense_ff == 0) == (exp_ff == 0) {
            return Err(format!(
                "UDream layer {l} must be either dense or MoE, got feed_forward_length={dense_ff}, expert_feed_forward_length={exp_ff}"
            ));
        }

        let ffn = if dense_ff > 0 {
            FeedForward::Dense(SwiGlu {
                gate: r.projection(&name("ffn_gate.weight"), dense_ff, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                up: r.projection(&name("ffn_up.weight"), dense_ff, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                down: r.projection(&name("ffn_down.weight"), hidden, dense_ff, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                inter: dense_ff,
            })
        } else {
            let router = r.projection(&name("ffn_gate_inp.weight"), n_experts, hidden, &[GGML_TYPE_F32])?;
            let router_bias = r.opt_vector(&name("ffn_gate_inp.bias"), n_experts)?;
            let gate_exps = r.expert_group(&name("ffn_gate_exps.weight"), n_experts, exp_ff, hidden)?;
            let up_exps = r.expert_group(&name("ffn_up_exps.weight"), n_experts, exp_ff, hidden)?;
            let down_exps = r.expert_group(&name("ffn_down_exps.weight"), n_experts, hidden, exp_ff)?;
            let shared = SwiGlu {
                gate: r.projection(&name("ffn_gate_shexp.weight"), shared_inter, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                up: r.projection(&name("ffn_up_shexp.weight"), shared_inter, hidden, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                down: r.projection(&name("ffn_down_shexp.weight"), hidden, shared_inter, &[GGML_TYPE_Q2_0, GGML_TYPE_F16])?,
                inter: shared_inter,
            };
            FeedForward::Moe(MoeLayer {
                router,
                router_bias,
                used: n_used,
                inter: exp_ff,
                gate_exps,
                up_exps,
                down_exps,
                shared,
            })
        };

        weight_bytes += q.memory_bytes()
            + k.memory_bytes()
            + v.memory_bytes()
            + o.memory_bytes()
            + match &ffn {
                FeedForward::Dense(d) => d.memory_bytes(),
                FeedForward::Moe(m) => m.memory_bytes(),
            };

        layers.push(Layer {
            attn_norm,
            attn_norm_bias,
            q_norm,
            k_norm,
            q,
            k,
            v,
            o,
            sliding_window: swa_pattern[l],
            ffn_norm,
            ffn_norm_bias,
            ffn,
        });
    }

    for name in g.tensors.keys() {
        if !r.seen.contains(name) {
            return Err(format!("unrecognized UDream tensor '{name}'"));
        }
    }
    if let Some(h) = &r.hadamard {
        for name in h.weights.keys() {
            if !r.seen.contains(name) {
                return Err(format!("unknown UDream Hadamard weight '{name}'"));
            }
        }
    }

    let rope = RopeConfig {
        freq_base: cfg.rope_theta,
        n_dims: cfg.rope.n_dims.min(hd),
        ..cfg.rope
    };

    Ok(HybridModel {
        layers: Vec::new(),
        embedding,
        embedding_inverse: None,
        output,
        attn_layers: layers_count,
        recurrent_lens: Vec::new(),
        mtp: None,
        vortiax: None,
        nemochonk: None,
        qwen3next: None,
        udream: Some(Decoder {
            layers,
            output_bias,
            sliding_window,
            rope,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: hd,
            weight_bytes,
        }),
    })
}

pub(crate) fn validate(g: &GgufFile, cfg: &ModelConfig) -> Result<(), String> {
    build(g, cfg, None).map(|_| ())
}

pub(crate) fn load(
    g: &GgufFile,
    cfg: &ModelConfig,
    threads: usize,
) -> Result<(HybridModel, KVCache), String> {
    let model = build(g, cfg, Some(threads.max(1)))?;
    let kv = model.new_kv_cache(cfg, cfg.max_position_embeddings)?;
    Ok((model, kv))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_router_bias_and_renorm() {
        let logits = [0.0f32, 1.0, 2.0, -1.0];
        let bias = [2.5f32, 0.0, 0.0, 0.0];
        let (chosen, weights) = select_softmax_experts(&logits, Some(&bias), 2);
        assert_eq!(chosen, vec![0, 2]);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights must sum to 1, got {sum}");
        assert!(weights[0] > weights[1]);
    }

    #[test]
    fn rms_norm_bias_adds_offset() {
        let x = [1.0f32, -1.0, 1.0, -1.0];
        let w = [2.0f32; 4];
        let b = [0.5f32, -0.5, 1.0, -1.0];
        let mut out = [0.0f32; 4];
        rms_norm_with_bias(&x, &w, Some(&b), 0.0, &mut out);
        assert!((out[0] - 2.5).abs() < 1e-5);
        assert!((out[1] - (-2.5)).abs() < 1e-5);
        assert!((out[2] - 3.0).abs() < 1e-5);
        assert!((out[3] - (-3.0)).abs() < 1e-5);
    }
}
