//! Hybrid decoders whose layers are not all attention layers: Qwen3.5 (`qwen35`), where most layers are Gated DeltaNet
//! linear-attention layers with a recurrent state and every `full_attention_interval`-th layer is a gated full-attention
//! layer.
//!
//! Every operation reproduces upstream llama.cpp's CPU arithmetic (AVX2 code paths) bit for bit, so that greedy
//! decoding gives the same tokens as llama.cpp: `Q2_0` projections with `Q8_0` inputs, `ggml_vec_dot_f32` for the F32
//! projections and the recurrence, `ggml_vec_dot_bf16` for BF16 projections, the normalized Walsh-Hadamard transform
//! of the PrismML Hadamard-folded weights (`prism.hadamard.*`), and flash attention with FP32 value accumulators.

mod batch;
pub(crate) mod nemochonk;
pub(crate) mod qwen3next;
pub(crate) mod udream;
pub mod vortiax;
pub use batch::HybridBatch;

use crate::attention::{attend_heads, HeadsLayout};
use crate::config::{ModelConfig, RopeConfig};
use crate::dispatch::multiversion;
use crate::kv_cache::KVCache;
use crate::layer::LinearLayer;
use crate::ops::{
    add_residual, apply_rope, f16_to_f32, f32_to_bf16, f32_to_f16_slice, fwht_blocks, ggml_vec_dot_bf16,
    ggml_vec_dot_f32, quantize_q8_0, rms_norm, sigmoid_f32, silu, softplus_f32, swiglu,
};
pub use crate::quant::{dot_q8_0, dot_q8_0_scalar};
use quintrit_format::{
    GgufFile, GgufMetadataValue, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_PTQ1_0,
    GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

// ============================================================================
// Hadamard-folded inputs (PrismML `prism.hadamard.*`)
// ============================================================================

/// The input transform of a Hadamard-folded weight `W_f = W D H`: `W x = W_f (H (D x))`, with `D` a diagonal of
/// signs and `H` the normalized block Walsh-Hadamard transform (llama.cpp `build_hadamard_input`).
#[derive(Debug, Clone)]
pub struct Hadamard {
    /// Block size of the transform (a power of two dividing the input width).
    pub block: usize,
    /// The signs `D` (one per input value), or `None` for the identity.
    pub signs: Option<Arc<Vec<f32>>>,
    /// `(head_dim, k_heads, repeats)` of a Gated DeltaNet output projection whose value heads are grouped
    /// (`prism.hadamard.gdn_v_grouped`): the input is reordered from `[hd, nk, rep]` to `[hd, rep, nk]` first.
    pub v_perm: Option<(usize, usize, usize)>,
}

impl Hadamard {
    /// `out = H (D (P x))`.
    pub fn apply_input(&self, x: &[f32], out: &mut [f32]) {
        if let Some((hd, nk, rep)) = self.v_perm {
            for k in 0..nk {
                for r in 0..rep {
                    out[hd * (r + rep * k)..hd * (r + rep * k + 1)].copy_from_slice(&x[hd * (k + nk * r)..hd * (k + nk * r + 1)]);
                }
            }
        } else {
            out.copy_from_slice(x);
        }
        if let Some(signs) = &self.signs {
            for (v, s) in out.iter_mut().zip(signs.iter()) {
                *v *= s;
            }
        }
        fwht_blocks(out, self.block);
    }

    /// The inverse after a lookup in a Hadamard-latent table: `x = D (H z)`, in place.
    pub fn apply_inverse(&self, x: &mut [f32]) {
        fwht_blocks(x, self.block);
        if let Some(signs) = &self.signs {
            for (v, s) in x.iter_mut().zip(signs.iter()) {
                *v *= s;
            }
        }
    }
}

/// The parsed `prism.hadamard.*` metadata.
pub(crate) struct HadamardSpec {
    pub(crate) block: usize,
    pub(crate) weights: HashMap<String, ()>,
    pub(crate) inverse: HashMap<String, ()>,
    pub(crate) signs: HashMap<usize, Arc<Vec<f32>>>,
    pub(crate) gdn_v_grouped: bool,
}

impl HadamardSpec {
    pub(crate) fn from_gguf(g: &GgufFile) -> Result<Option<Self>, String> {
        let get = |k: &str| g.metadata.get(&format!("prism.hadamard.{k}"));
        let Some(version) = get("version").and_then(|v| v.as_u64()) else {
            return Ok(None);
        };
        if version != 1 && version != 2 {
            return Err(format!("unsupported prism.hadamard.version {version}"));
        }
        let tied_output = get("tied_output").and_then(|v| v.as_bool()).unwrap_or(false);
        if (version == 2) != tied_output {
            return Err("prism.hadamard version 2 requires tied_output, version 1 forbids it".into());
        }
        let block = get("block_size").and_then(|v| v.as_usize()).ok_or("prism.hadamard.block_size missing")?;
        if block == 0 || !block.is_power_of_two() {
            return Err(format!("invalid prism.hadamard.block_size {block}"));
        }
        if get("transform").and_then(|v| v.as_str()) != Some("normalized-sylvester-walsh-hadamard") {
            return Err("unsupported prism.hadamard.transform".into());
        }
        if get("axis").and_then(|v| v.as_str()) != Some("input-last-dimension") {
            return Err("unsupported prism.hadamard.axis".into());
        }
        let names = |k: &str| -> HashMap<String, ()> {
            get(k).and_then(|v| v.as_string_array()).unwrap_or_default().into_iter().map(|n| (n, ())).collect()
        };
        let mut weights = names("weight_names");
        let inverse = names("inverse_weight_names");
        if weights.is_empty() {
            return Err("prism.hadamard.weight_names is empty".into());
        }
        if inverse.keys().any(|n| n != "token_embd.weight") {
            return Err("prism.hadamard: only token_embd.weight is supported as an inverse-after-lookup table".into());
        }
        if tied_output {
            if !inverse.contains_key("token_embd.weight") {
                return Err("prism.hadamard.tied_output requires a latent token embedding".into());
            }
            weights.insert("token_embd.weight".into(), ());
        }
        let ints = |v: Option<&GgufMetadataValue>| -> Vec<i64> {
            match v {
                Some(GgufMetadataValue::Array(a)) => a
                    .iter()
                    .filter_map(|x| match x {
                        GgufMetadataValue::Int32(i) => Some(*i as i64),
                        GgufMetadataValue::Int8(i) => Some(*i as i64),
                        other => other.as_u64().map(|u| u as i64),
                    })
                    .collect(),
                _ => Vec::new(),
            }
        };
        let mut signs = HashMap::new();
        match get("sign_mode").and_then(|v| v.as_str()) {
            Some("identity") => {}
            Some("explicit") => {
                let widths = ints(get("sign_widths"));
                let values = ints(get("sign_values"));
                if widths.is_empty() {
                    return Err("prism.hadamard.sign_mode is explicit but sign_widths is empty".into());
                }
                let mut off = 0usize;
                for w in widths {
                    let w = usize::try_from(w).map_err(|_| "negative prism.hadamard sign width")?;
                    if w == 0 || !w.is_multiple_of(block) || off + w > values.len() {
                        return Err(format!("invalid prism.hadamard sign width {w}"));
                    }
                    let vec: Vec<f32> = values[off..off + w].iter().map(|&s| s as f32).collect();
                    if vec.iter().any(|&s| s != 1.0 && s != -1.0) {
                        return Err("prism.hadamard sign values must be +/-1".into());
                    }
                    signs.insert(w, Arc::new(vec));
                    off += w;
                }
                if off != values.len() {
                    return Err("prism.hadamard.sign_values length mismatch".into());
                }
            }
            other => return Err(format!("unsupported prism.hadamard.sign_mode {other:?}")),
        }
        let gdn_v_grouped = get("gdn_v_grouped").and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(Some(Self { block, weights, inverse, signs, gdn_v_grouped }))
    }

    pub(crate) fn transform_for(&self, width: usize) -> Result<Hadamard, String> {
        if !width.is_multiple_of(self.block) {
            return Err(format!("prism.hadamard block size {} does not divide input width {width}", self.block));
        }
        let signs = if self.signs.is_empty() {
            None
        } else {
            Some(self.signs.get(&width).cloned().ok_or_else(|| format!("prism.hadamard has no sign vector for width {width}"))?)
        };
        Ok(Hadamard { block: self.block, signs, v_perm: None })
    }
}

// ============================================================================
// Projections
// ============================================================================

/// Weights of a projection, in the format of the file.
#[derive(Clone)]
pub enum Weights {
    /// Ternary weights with block scales (`Q2_0`), fed with `Q8_0` inputs.
    Ternary(LinearLayer),
    /// Plain F32 rows, `ggml_vec_dot_f32` with the F32 input.
    F32(Vec<f32>),
    /// BF16 rows, `ggml_vec_dot_bf16` with the input rounded to BF16.
    Bf16(Vec<u16>),
    /// `Q8_0` rows (int8 codes and one scale per 32 values), `ggml_vec_dot_q8_0_q8_0` with `Q8_0` inputs.
    Q8 { qs: Vec<i8>, d: Vec<f32>, threads: usize },
    /// `Q4_0` rows (4-bit nibbles and one scale per 32 values).
    Q4_0(crate::quant::Q4_0Layer),
    /// `Q2_K` rows (256-weight super-blocks).
    Q2K(crate::quant::Q2KLayer),
    /// `Q3_K` rows (256-weight super-blocks).
    Q3K(crate::quant::Q3KLayer),
    /// `Q4_K` rows (256-weight super-blocks).
    Q4K(crate::quant::Q4KLayer),
    /// `Q6_K` rows (256-weight super-blocks).
    Q6K(crate::quant::Q6KLayer),
    /// `F16` rows (`ggml_vec_dot_f16`).
    F16(crate::quant::F16Layer),
}

multiversion! {
    /// One step of the causal depthwise convolution of every channel over `[state (kernel - 1 values), new value]`:
    /// `out[c] = sum_i v_i * w[c][i]` (accumulated with fused multiply-adds, plus the bias if there is one), then the
    /// state of the channel moves on by one value. `state` holds `kernel - 1` values per channel.
    fn causal_conv_step(
        state: &mut [f32],
        weights: &[f32],
        kernel: usize,
        input: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let km1 = kernel - 1;
        for c in 0..input.len() {
            let st = &mut state[c * km1..(c + 1) * km1];
            let w = &weights[c * kernel..(c + 1) * kernel];
            let mut sum = 0.0f32;
            for (i, &wi) in w.iter().enumerate() {
                let v = if i < km1 { st[i] } else { input[c] };
                sum = v.mul_add(wi, sum);
            }
            out[c] = match bias {
                Some(b) => sum + b[c],
                None => sum,
            };
            st.copy_within(1.., 0);
            st[km1 - 1] = input[c];
        }
    }
}

multiversion! {
    /// `state[j][e] = fma(k[e], delta[j], state[j][e])` for the `hd` rows `j` of a transposed recurrent state.
    fn rank_one_update(state: &mut [f32], k: &[f32], delta: &[f32], hd: usize) {
        #[cfg(target_arch = "riscv64")]
        if quintrit_core::simd::rvv::rvv_supported() {
            // SAFETY: RVV 1.0 (`VLEN >= 128`) is available; `state` holds `hd * hd`, `k` and `delta` hold `hd`.
            unsafe { rank_one_update_rvv(state, k, delta, hd) };
            return;
        }
        for j in 0..hd {
            let dj = delta[j];
            for (e, &ki) in state[j * hd..(j + 1) * hd].iter_mut().zip(k) {
                *e = ki.mul_add(dj, *e);
            }
        }
    }
}

/// RVV 1.0 `rank_one_update`: `state[j][e] = fma(k[e], delta[j], state[j][e])`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `state.len() >= hd * hd`, `k.len() >= hd`, `delta.len() >= hd`.
#[cfg(target_arch = "riscv64")]
unsafe fn rank_one_update_rvv(state: &mut [f32], k: &[f32], delta: &[f32], hd: usize) {
    for j in 0..hd {
        let dj = delta[j];
        let mut rem = hd;
        // SAFETY: `j < hd` and `state` has at least `hd * hd` elements.
        let mut sp = unsafe { state.as_mut_ptr().add(j * hd) };
        let mut kp = k.as_ptr();
        let mut vl: usize;
        while rem > 0 {
            // SAFETY: `sp` and `kp` are valid for `rem` `f32` elements; RVV 1.0 is supported.
            unsafe {
                core::arch::asm!(
                    ".option push",
                    ".option arch, +v",
                    "vsetvli {vl}, {rem}, e32, m4, ta, ma",
                    "vle32.v v0, ({kp})",
                    "vle32.v v4, ({sp})",
                    "vfmacc.vf v4, {dj}, v0",
                    "vse32.v v4, ({sp})",
                    ".option pop",
                    vl = out(reg) vl,
                    rem = in(reg) rem,
                    sp = in(reg) sp,
                    kp = in(reg) kp,
                    dj = in(freg) dj,
                    options(nostack)
                );
                rem -= vl;
                sp = sp.add(vl);
                kp = kp.add(vl);
            }
        }
    }
}

/// A projection `rows x cols` with an optional Hadamard input transform.
#[derive(Clone)]
pub struct Proj {
    pub weights: Weights,
    pub rows: usize,
    pub cols: usize,
    pub hadamard: Option<Hadamard>,
}

/// Reusable buffers of [`Proj::forward`].
#[derive(Debug, Clone, Default)]
pub struct ProjScratch {
    t: Vec<f32>,
    qs: Vec<i8>,
    d: Vec<f32>,
    b16: Vec<u16>,
}

impl Proj {
    /// `out = W x` (`out.len() == rows`, `x.len() == cols`).
    pub fn forward(&self, x: &[f32], out: &mut [f32], s: &mut ProjScratch) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let x = if let Some(h) = &self.hadamard {
            s.t.resize(self.cols, 0.0);
            h.apply_input(x, &mut s.t);
            &s.t[..]
        } else {
            x
        };
        match &self.weights {
            Weights::Ternary(layer) => {
                s.qs.resize(self.cols, 0);
                s.d.resize(self.cols / 32, 0.0);
                quantize_q8_0(x, &mut s.qs, &mut s.d);
                layer.forward_q8(&s.qs, &s.d, out);
            }
            Weights::F32(w) => {
                for (r, o) in out.iter_mut().enumerate() {
                    *o = ggml_vec_dot_f32(&w[r * self.cols..(r + 1) * self.cols], x);
                }
            }
            Weights::Bf16(w) => {
                s.b16.clear();
                s.b16.extend(x.iter().map(|&v| f32_to_bf16(v)));
                for (r, o) in out.iter_mut().enumerate() {
                    *o = ggml_vec_dot_bf16(&w[r * self.cols..(r + 1) * self.cols], &s.b16);
                }
            }
            Weights::Q8 { qs, d, threads } => {
                s.qs.resize(self.cols, 0);
                s.d.resize(self.cols / 32, 0.0);
                quantize_q8_0(x, &mut s.qs, &mut s.d);
                let (aq, ad, cols) = (&s.qs[..], &s.d[..], self.cols);
                let row = |r: usize| dot_q8_0(&qs[r * cols..(r + 1) * cols], &d[r * cols / 32..(r + 1) * cols / 32], aq, ad);
                if *threads > 1 && self.rows >= 256 {
                    quintrit_core::threading::get_thread_pool(*threads).install(|| {
                        out.par_chunks_mut(256).enumerate().for_each(|(c, o)| {
                            for (i, v) in o.iter_mut().enumerate() {
                                *v = row(c * 256 + i);
                            }
                        });
                    });
                } else {
                    for (r, o) in out.iter_mut().enumerate() {
                        *o = row(r);
                    }
                }
            }
            Weights::Q4_0(l) => l.forward_f32(x, out),
            Weights::Q2K(l) => l.forward_f32(x, out),
            Weights::Q3K(l) => l.forward_f32(x, out),
            Weights::Q4K(l) => l.forward_f32(x, out),
            Weights::Q6K(l) => l.forward_f32(x, out),
            Weights::F16(l) => l.forward_f32(x, out),
        }
    }

    /// Writes the dequantized row `r` into `out` (`cols` values): ggml's `get_rows` of the table.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match &self.weights {
            Weights::Ternary(LinearLayer::BlockScaled(t)) => t.dequantize_row(r, out),
            Weights::Ternary(_) => panic!("only block-scaled ternary tables can be dequantized"),
            Weights::F32(w) => out.copy_from_slice(&w[r * c..(r + 1) * c]),
            Weights::Bf16(w) => {
                for (o, &v) in out.iter_mut().zip(&w[r * c..(r + 1) * c]) {
                    *o = crate::ops::bf16_to_f32(v);
                }
            }
            Weights::Q8 { qs, d, .. } => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = qs[r * c + i] as f32 * d[(r * c + i) / 32];
                }
            }
            Weights::Q4_0(l) => l.dequantize_row(r, out),
            Weights::Q2K(l) => l.dequantize_row(r, out),
            Weights::Q3K(l) => l.dequantize_row(r, out),
            Weights::Q4K(l) => l.dequantize_row(r, out),
            Weights::Q6K(l) => l.dequantize_row(r, out),
            Weights::F16(l) => l.dequantize_row(r, out),
        }
    }

    /// Worker threads the projection runs on (1 for the kinds that run on the calling thread).
    pub fn threads(&self) -> usize {
        match &self.weights {
            Weights::Ternary(l) => l.num_threads(),
            Weights::Q8 { threads, .. } => *threads,
            Weights::Q4_0(l) => l.num_threads(),
            Weights::Q2K(l) => l.num_threads(),
            Weights::Q3K(l) => l.num_threads(),
            Weights::Q4K(l) => l.num_threads(),
            Weights::Q6K(l) => l.num_threads(),
            Weights::F16(l) => l.num_threads(),
            _ => 1,
        }
    }

    fn set_num_threads(&mut self, threads: usize) {
        match &mut self.weights {
            Weights::Ternary(l) => l.set_num_threads(threads),
            Weights::Q8 { threads: t, .. } => *t = threads.max(1),
            Weights::Q4_0(l) => l.set_num_threads(threads),
            Weights::Q2K(l) => l.set_num_threads(threads),
            Weights::Q3K(l) => l.set_num_threads(threads),
            Weights::Q4K(l) => l.set_num_threads(threads),
            Weights::Q6K(l) => l.set_num_threads(threads),
            Weights::F16(l) => l.set_num_threads(threads),
            _ => {}
        }
    }

    /// Bytes of the weights.
    pub fn memory_bytes(&self) -> usize {
        match &self.weights {
            Weights::Ternary(l) => l.memory_bytes(),
            Weights::F32(w) => w.len() * 4,
            Weights::Bf16(w) => w.len() * 2,
            Weights::Q8 { qs, d, .. } => qs.len() + d.len() * 4,
            Weights::Q4_0(l) => l.memory_bytes(),
            Weights::Q2K(l) => l.memory_bytes(),
            Weights::Q3K(l) => l.memory_bytes(),
            Weights::Q4K(l) => l.memory_bytes(),
            Weights::Q6K(l) => l.memory_bytes(),
            Weights::F16(l) => l.memory_bytes(),
        }
    }
}

// ============================================================================
// Layers
// ============================================================================

/// Gated DeltaNet linear-attention layer (Qwen3.5), with llama.cpp's `ggml_gated_delta_net` recurrence.
#[derive(Clone)]
pub struct GatedDeltaNet {
    qkv: Proj,
    z: Proj,
    beta: Proj,
    alpha: Proj,
    /// Depthwise causal convolution weights, `kernel` taps per channel.
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head.
    a: Vec<f32>,
    norm: Vec<f32>,
    out: Proj,
    n_k_heads: usize,
    n_v_heads: usize,
    /// Head dimension of the keys and values (`ssm.state_size`).
    head_dim: usize,
    kernel: usize,
    eps: f32,
    /// Index of this layer among the recurrent layers (its slot in the recurrent state).
    rec_index: usize,
}

impl GatedDeltaNet {
    fn channels(&self) -> usize {
        2 * self.n_k_heads * self.head_dim + self.n_v_heads * self.head_dim
    }

    /// Length of the convolution state (`kernel - 1` values per channel).
    pub fn conv_state_len(&self) -> usize {
        (self.kernel - 1) * self.channels()
    }

    /// Length of the recurrent state (`head_dim x head_dim` per value head).
    pub fn ssm_state_len(&self) -> usize {
        self.n_v_heads * self.head_dim * self.head_dim
    }

    fn forward(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridScratch) {
        let hd = self.head_dim;
        let ch = self.channels();
        let key_dim = self.n_k_heads * hd;
        let value_dim = self.n_v_heads * hd;
        let nv = self.n_v_heads;
        s.a.resize(ch, 0.0);
        s.b.resize(value_dim, 0.0);
        s.c.resize(ch, 0.0);
        s.small.resize(2 * nv, 0.0);

        self.qkv.forward(x, &mut s.a[..ch], &mut s.proj);
        self.z.forward(x, &mut s.b[..value_dim], &mut s.proj);
        let (beta, alpha) = s.small.split_at_mut(nv);
        self.beta.forward(x, beta, &mut s.proj);
        self.alpha.forward(x, alpha, &mut s.proj);
        for b in beta.iter_mut() {
            *b = sigmoid_f32(*b);
        }
        // gate = softplus(alpha + dt_bias) * A
        for (h, g) in alpha.iter_mut().enumerate() {
            *g = softplus_f32(*g + self.dt_bias[h]) * self.a[h];
        }

        // Causal depthwise convolution over [state (kernel - 1 values), new value] per channel; the state keeps the
        // last kernel - 1 inputs.
        let (conv_state, ssm_state) = kv.recurrent_state_mut(self.rec_index);
        causal_conv_step(conv_state, &self.conv_w, self.kernel, &s.a[..ch], None, &mut s.c[..ch]);
        silu(&s.c[..ch].to_vec(), &mut s.c[..ch]);

        // L2 norm of every query and key head: rms_norm(x, eps / n) * (1 / sqrt(n)).
        let n = hd as f32;
        let eps_l2 = self.eps / n;
        let inv_sqrt = 1.0 / n.sqrt();
        s.ones.resize(hd, 1.0);
        s.head.resize(hd, 0.0);
        for h in 0..2 * self.n_k_heads {
            let v = &mut s.c[h * hd..(h + 1) * hd];
            s.head.copy_from_slice(v);
            rms_norm(&s.head, &s.ones, eps_l2, v);
            for x in v.iter_mut() {
                *x *= inv_sqrt;
            }
        }

        // Recurrence (ggml_gated_delta_net, K = 1): the state of a value head is stored transposed, row j = column j.
        let scale = 1.0 / (hd as f32).sqrt();
        s.delta.resize(hd, 0.0);
        s.d.resize(value_dim, 0.0);
        for h in 0..nv {
            let kh = h % self.n_k_heads;
            let q = &s.c[kh * hd..(kh + 1) * hd];
            let k = &s.c[key_dim + kh * hd..key_dim + (kh + 1) * hd];
            let v = &s.c[2 * key_dim + h * hd..2 * key_dim + (h + 1) * hd];
            let st = &mut ssm_state[h * hd * hd..(h + 1) * hd * hd];
            let decay = alpha[h].exp();
            for e in st.iter_mut() {
                *e *= decay;
            }
            for j in 0..hd {
                let sum = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], k);
                s.delta[j] = (v[j] - sum) * beta[h];
            }
            rank_one_update(st, k, &s.delta[..hd], hd);
            for j in 0..hd {
                s.d[h * hd + j] = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], q) * scale;
            }
        }

        // Gated RMSNorm per value head: rms_norm(o, w) * silu(z).
        silu(&s.b[..value_dim].to_vec(), &mut s.b[..value_dim]);
        for h in 0..nv {
            s.head.copy_from_slice(&s.d[h * hd..(h + 1) * hd]);
            let o = &mut s.d[h * hd..(h + 1) * hd];
            rms_norm(&s.head, &self.norm, self.eps, o);
            for (x, &g) in o.iter_mut().zip(&s.b[h * hd..(h + 1) * hd]) {
                *x *= g;
            }
        }
        self.out.forward(&s.d[..value_dim], out, &mut s.proj);
    }
}

/// Gated full-attention layer (Qwen3.5): the query projection also yields a sigmoid gate per head and value.
#[derive(Clone)]
pub struct GatedAttention {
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
    eps: f32,
    /// Index of this layer among the attention layers (its slot in the KV cache).
    attn_index: usize,
}

impl GatedAttention {
    fn forward(&self, x: &[f32], pos: usize, kv: &mut KVCache, out: &mut [f32], s: &mut HybridScratch) {
        let hd = self.head_dim;
        let (nq, nkv) = (self.n_head, self.n_kv);
        s.a.resize(2 * nq * hd, 0.0);
        s.b.resize(nkv * hd, 0.0);
        s.c.resize(nkv * hd, 0.0);
        s.d.resize(nq * hd, 0.0);
        s.e.resize(nq * hd, 0.0);
        s.head.resize(hd, 0.0);
        self.q.forward(x, &mut s.a[..2 * nq * hd], &mut s.proj);
        self.k.forward(x, &mut s.b[..nkv * hd], &mut s.proj);
        self.v.forward(x, &mut s.c[..nkv * hd], &mut s.proj);

        // Split the joint projection: head h holds [query | gate].
        for h in 0..nq {
            s.head.copy_from_slice(&s.a[2 * h * hd..2 * h * hd + hd]);
            rms_norm(&s.head, &self.q_norm, self.eps, &mut s.d[h * hd..(h + 1) * hd]);
            s.e[h * hd..(h + 1) * hd].copy_from_slice(&s.a[2 * h * hd + hd..2 * (h + 1) * hd]);
        }
        for h in 0..nkv {
            s.head.copy_from_slice(&s.b[h * hd..(h + 1) * hd]);
            rms_norm(&s.head, &self.k_norm, self.eps, &mut s.b[h * hd..(h + 1) * hd]);
        }
        apply_rope(&mut s.d[..nq * hd], &mut s.b[..nkv * hd], pos, nq, nkv, hd, &self.rope);

        s.k16.resize(nkv * hd, 0);
        s.v16.resize(nkv * hd, 0);
        f32_to_f16_slice(&s.b[..nkv * hd], &mut s.k16[..nkv * hd]);
        f32_to_f16_slice(&s.c[..nkv * hd], &mut s.v16[..nkv * hd]);
        kv.append(self.attn_index, pos, &s.k16, &s.v16);

        s.q16.resize(nq * hd, 0);
        s.vkq16.resize(nq * hd, 0);
        s.acc.resize(nq * hd, 0.0);
        s.att.resize(nq * hd, 0.0);
        let layout = HeadsLayout { head_dim: hd, gqa_ratio: nq / nkv, f32_values: true, layer: self.attn_index, seq_len: pos + 1, scale: 1.0 / (hd as f32).sqrt() };
        attend_heads(&layout, &s.d[..nq * hd], &mut s.q16, &mut s.vkq16, &mut s.acc, kv, &mut s.att, self.q.threads());
        for (a, &g) in s.att.iter_mut().zip(&s.e) {
            *a *= sigmoid_f32(g);
        }
        let att = std::mem::take(&mut s.att);
        self.o.forward(&att, out, &mut s.proj);
        s.att = att;
    }
}

/// SwiGLU feed-forward block.
#[derive(Clone)]
pub struct Swiglu {
    gate: Proj,
    up: Proj,
    down: Proj,
}

impl Swiglu {
    fn forward(&self, x: &[f32], out: &mut [f32], s: &mut HybridScratch) {
        let n = self.gate.rows;
        s.a.resize(n, 0.0);
        s.b.resize(n, 0.0);
        s.c.resize(n, 0.0);
        self.gate.forward(x, &mut s.a[..n], &mut s.proj);
        self.up.forward(x, &mut s.b[..n], &mut s.proj);
        swiglu(&s.a[..n], &s.b[..n], &mut s.c[..n]);
        let inter = std::mem::take(&mut s.c);
        self.down.forward(&inter[..n], out, &mut s.proj);
        s.c = inter;
    }
}


/// `ln(1 + e^x)` as ggml's `ggml_compute_softplus_f32` (used by the SSM scan; `logf(1 + expf(x))`, not `log1pf`).
#[inline]
fn softplus_scan(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Mamba-2 mixer (Nemotron-H), with llama.cpp's `ggml_ssm_conv` and `ggml_ssm_scan` arithmetic.
#[derive(Clone)]
pub struct Mamba2 {
    in_proj: Proj,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    norm: Vec<f32>,
    out: Proj,
    d_inner: usize,
    d_state: usize,
    n_group: usize,
    n_head: usize,
    kernel: usize,
    eps: f32,
    rec_index: usize,
}

impl Mamba2 {
    fn conv_channels(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    /// Length of the convolution state (`kernel - 1` values per channel).
    pub fn conv_state_len(&self) -> usize {
        (self.kernel - 1) * self.conv_channels()
    }

    /// Length of the SSM state (`d_state` values per channel of `d_inner`).
    pub fn ssm_state_len(&self) -> usize {
        self.d_state * self.d_inner
    }

    fn forward(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridScratch) {
        let (di, ds, ng, nh) = (self.d_inner, self.d_state, self.n_group, self.n_head);
        let hd = di / nh;
        let ch = self.conv_channels();
        let n_in = self.in_proj.rows;
        s.a.resize(n_in, 0.0);
        s.c.resize(ch, 0.0);
        s.d.resize(di, 0.0);
        self.in_proj.forward(x, &mut s.a[..n_in], &mut s.proj);

        let (conv_state, ssm_state) = kv.recurrent_state_mut(self.rec_index);
        causal_conv_step(conv_state, &self.conv_w, self.kernel, &s.a[di..di + ch], Some(&self.conv_b), &mut s.c[..ch]);
        silu(&s.c[..ch].to_vec(), &mut s.c[..ch]);

        let (xs, rest) = s.c.split_at(di);
        let (bm, cm) = rest.split_at(ng * ds);
        let dt = &s.a[2 * di + 2 * ng * ds..2 * di + 2 * ng * ds + nh];
        for h in 0..nh {
            let sp = softplus_scan(dt[h] + self.dt_bias[h]);
            let da = (sp * self.a[h]).exp();
            let g = h / (nh / ng);
            let b = &bm[g * ds..(g + 1) * ds];
            let c = &cm[g * ds..(g + 1) * ds];
            for i1 in 0..hd {
                let ii = i1 + h * hd;
                let x_dt = xs[ii] * sp;
                let st = &mut ssm_state[ii * ds..(ii + 1) * ds];
                for (e, &bv) in st.iter_mut().zip(b) {
                    *e = *e * da + bv * x_dt;
                }
                s.d[ii] = ggml_vec_dot_f32(st, c);
            }
        }
        // y = y + x * D, then y = silu(z) * y, then the grouped RMSNorm.
        for (ii, y) in s.d[..di].iter_mut().enumerate() {
            *y += xs[ii] * self.d[ii / hd];
        }
        s.b.resize(di, 0.0);
        swiglu(&s.a[..di], &s.d[..di], &mut s.b[..di]);
        let gsz = di / ng;
        for g in 0..ng {
            rms_norm(&s.b[g * gsz..(g + 1) * gsz], &self.norm[g * gsz..(g + 1) * gsz], self.eps, &mut s.d[g * gsz..(g + 1) * gsz]);
        }
        self.out.forward(&s.d[..di], out, &mut s.proj);
    }
}

/// Plain multi-head attention without positional encoding (the attention layers of Nemotron-H).
#[derive(Clone)]
pub struct PlainAttention {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    attn_index: usize,
}

impl PlainAttention {
    fn forward(&self, x: &[f32], pos: usize, kv: &mut KVCache, out: &mut [f32], s: &mut HybridScratch) {
        let hd = self.head_dim;
        let (nq, nkv) = (self.n_head, self.n_kv);
        s.d.resize(nq * hd, 0.0);
        s.b.resize(nkv * hd, 0.0);
        s.c.resize(nkv * hd, 0.0);
        self.q.forward(x, &mut s.d[..nq * hd], &mut s.proj);
        self.k.forward(x, &mut s.b[..nkv * hd], &mut s.proj);
        self.v.forward(x, &mut s.c[..nkv * hd], &mut s.proj);
        s.k16.resize(nkv * hd, 0);
        s.v16.resize(nkv * hd, 0);
        f32_to_f16_slice(&s.b[..nkv * hd], &mut s.k16[..nkv * hd]);
        f32_to_f16_slice(&s.c[..nkv * hd], &mut s.v16[..nkv * hd]);
        kv.append(self.attn_index, pos, &s.k16, &s.v16);
        s.q16.resize(nq * hd, 0);
        s.vkq16.resize(nq * hd, 0);
        s.acc.resize(nq * hd, 0.0);
        s.att.resize(nq * hd, 0.0);
        let layout = HeadsLayout { head_dim: hd, gqa_ratio: nq / nkv, f32_values: true, layer: self.attn_index, seq_len: pos + 1, scale: 1.0 / (hd as f32).sqrt() };
        attend_heads(&layout, &s.d[..nq * hd], &mut s.q16, &mut s.vkq16, &mut s.acc, kv, &mut s.att, self.q.threads());
        let att = std::mem::take(&mut s.att);
        self.o.forward(&att, out, &mut s.proj);
        s.att = att;
    }
}

/// Mixture-of-experts feed-forward layer of Nemotron-H: sigmoid router with a selection bias, top-k experts of
/// squared-ReLU MLPs (no gate) weighted by the normalized and scaled router probabilities, plus a shared expert.
#[derive(Clone)]
pub struct Moe {
    router: Proj,
    probs_bias: Vec<f32>,
    up: Vec<Proj>,
    down: Vec<Proj>,
    shared_up: Proj,
    shared_down: Proj,
    n_used: usize,
    norm_weights: bool,
    weights_scale: f32,
}

fn relu_sqr(v: &mut [f32]) {
    for x in v.iter_mut() {
        let r = if *x > 0.0 { *x } else { 0.0 };
        *x = r * r;
    }
}

fn select_sigmoid_experts(logits: &[f32], bias: &[f32], used: usize, norm: bool, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let sel: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
    // ggml_argsort (descending) runs std::sort; ties are broken exactly like the reference's standard library.
    let mut order: Vec<usize> = (0..logits.len()).collect();
    crate::refsort::reference_sort(&mut order, &|a: usize, b: usize| sel[a] > sel[b]);
    order.truncate(used);
    let chosen = order;
    let mut w: Vec<f32> = chosen.iter().map(|&e| probs[e]).collect();
    if norm {
        let sum = w.iter().map(|&v| v as f64).sum::<f64>() as f32;
        let sum = sum.max(6.103515625e-5);
        for v in w.iter_mut() {
            *v /= sum;
        }
    }
    if scale != 0.0 && scale != 1.0 {
        for v in w.iter_mut() {
            *v *= scale;
        }
    }
    (chosen, w)
}

impl Moe {
    /// The experts that the router logits of one token select, in the reference's order, and their weights.
    fn select(&self, logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        select_sigmoid_experts(logits, &self.probs_bias, self.n_used, self.norm_weights, self.weights_scale)
    }

    fn forward(&self, x: &[f32], out: &mut [f32], s: &mut HybridScratch) {
        let ne = self.up.len();
        let h = out.len();
        s.small.resize(ne, 0.0);
        self.router.forward(x, &mut s.small[..ne], &mut s.proj);
        let (chosen, w) = self.select(&s.small[..ne]);
        s.e.resize(h, 0.0);
        s.head.resize(h, 0.0);
        for (i, &e) in chosen.iter().enumerate() {
            let nf = self.up[e].rows;
            s.a.resize(nf, 0.0);
            self.up[e].forward(x, &mut s.a[..nf], &mut s.proj);
            relu_sqr(&mut s.a[..nf]);
            let inter = s.a[..nf].to_vec();
            self.down[e].forward(&inter, &mut s.head[..h], &mut s.proj);
            for (o, &v) in s.e[..h].iter_mut().zip(&s.head[..h]) {
                let v = v * w[i];
                *o = if i == 0 { v } else { *o + v };
            }
        }
        let nf = self.shared_up.rows;
        s.a.resize(nf, 0.0);
        self.shared_up.forward(x, &mut s.a[..nf], &mut s.proj);
        relu_sqr(&mut s.a[..nf]);
        let inter = s.a[..nf].to_vec();
        self.shared_down.forward(&inter, out, &mut s.proj);
        for (o, &m) in out.iter_mut().zip(&s.e[..h]) {
            *o = m + *o;
        }
    }
}

/// Token mixer of a hybrid layer.
#[derive(Clone)]
pub enum Mixer {
    DeltaNet(GatedDeltaNet),
    Attention(GatedAttention),
    Mamba2(Mamba2),
    PlainAttention(PlainAttention),
    Moe(Moe),
}

/// One hybrid decoder layer: `x += mixer(norm(x))`, then (Qwen3.5) `x += ffn(post_norm(x))`.
#[derive(Clone)]
pub struct HybridLayer {
    attn_norm: Vec<f32>,
    mixer: Mixer,
    ffn: Option<(Vec<f32>, Swiglu)>,
}

/// Reusable buffers of the hybrid forward pass.
#[derive(Debug, Clone, Default)]
pub struct HybridScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    e: Vec<f32>,
    small: Vec<f32>,
    head: Vec<f32>,
    ones: Vec<f32>,
    delta: Vec<f32>,
    acc: Vec<f32>,
    att: Vec<f32>,
    xn: Vec<f32>,
    mix: Vec<f32>,
    q16: Vec<u16>,
    k16: Vec<u16>,
    v16: Vec<u16>,
    vkq16: Vec<u16>,
    pub(crate) proj: ProjScratch,
}

impl HybridScratch {
    /// The buffers of the projections.
    pub fn proj_mut(&mut self) -> &mut ProjScratch {
        &mut self.proj
    }
}

/// A hybrid decoder stack with its embedding table and output head.
#[derive(Clone)]
pub struct HybridModel {
    pub layers: Vec<HybridLayer>,
    /// The token embedding table (rows dequantized per token).
    pub embedding: Proj,
    /// Inverse transform applied to a looked-up embedding row (Hadamard-latent token table).
    pub embedding_inverse: Option<Hadamard>,
    /// The vocabulary projection.
    pub output: Proj,
    /// Number of attention layers (slots of the KV cache).
    pub attn_layers: usize,
    /// `(conv, ssm)` state lengths of every recurrent layer, in order.
    pub recurrent_lens: Vec<(usize, usize)>,
    /// Optional Multi-Token Prediction (MTP / NextN) draft head (`qwen35.nextn_predict_layers = 1`).
    pub mtp: Option<MtpHead>,
    pub(crate) nemochonk: Option<nemochonk::Decoder>,
    pub(crate) qwen3next: Option<qwen3next::Decoder>,
    pub(crate) udream: Option<udream::Decoder>,
    /// Optional Vortiax Flow extensions (`output.kept` pruned head and `VPR1` expert predictors).
    pub vortiax: Option<vortiax::VortiaxExtras>,
}

/// Multi-Token Prediction (MTP / NextN) draft head for Qwen3.5 (`blk.{n_layer}`).
///
/// Matches `llama_model_qwen35::graph_mtp`: normalizes the token embedding (`enorm`) and the previous hidden state
/// (`hnorm`), concatenates `[e_norm, h_norm]`, projects through `eh_proj` (`2 * hidden -> hidden`), runs one full
/// gated-attention + SwiGLU decoder block with its own 1-layer KV cache, and projects through `shared_head_norm` (or
/// `output_norm`) and `shared_head_head` (or the trunk's `output`).
#[derive(Clone)]
pub struct MtpHead {
    pub eh_proj: Proj,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub attn: GatedAttention,
    pub post_norm: Vec<f32>,
    pub ffn: Swiglu,
    pub shared_head_norm: Option<Vec<f32>>,
    pub embed_tokens: Option<Proj>,
    pub shared_head_head: Option<Proj>,
}

impl MtpHead {
    fn projections_mut(&mut self) -> Vec<&mut Proj> {
        let mut v = vec![
            &mut self.eh_proj,
            &mut self.attn.q,
            &mut self.attn.k,
            &mut self.attn.v,
            &mut self.attn.o,
            &mut self.ffn.gate,
            &mut self.ffn.up,
            &mut self.ffn.down,
        ];
        if let Some(p) = &mut self.embed_tokens {
            v.push(p);
        }
        if let Some(p) = &mut self.shared_head_head {
            v.push(p);
        }
        v
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = self.eh_proj.memory_bytes()
            + self.attn.q.memory_bytes()
            + self.attn.k.memory_bytes()
            + self.attn.v.memory_bytes()
            + self.attn.o.memory_bytes()
            + self.ffn.gate.memory_bytes()
            + self.ffn.up.memory_bytes()
            + self.ffn.down.memory_bytes();
        if let Some(p) = &self.embed_tokens {
            total += p.memory_bytes();
        }
        if let Some(p) = &self.shared_head_head {
            total += p.memory_bytes();
        }
        total
    }

    /// Runs one MTP draft step at `pos` for token `tok_id` and previous hidden state `h_prev`.
    ///
    /// Writes the post-`head_norm` MTP hidden state into `h_out`, and when `logits` is `Some`, projects `h_out`
    /// through the LM head.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &self,
        model: &HybridModel,
        tok_id: usize,
        h_prev: &[f32],
        pos: usize,
        mtp_kv: &mut KVCache,
        output_norm: &[f32],
        eps: f32,
        s: &mut HybridScratch,
        h_out: &mut [f32],
        logits: Option<&mut [f32]>,
    ) {
        let h = h_prev.len();
        let mut e_buf = vec![0.0f32; h];
        if let Some(emb) = &self.embed_tokens {
            emb.dequantize_row(tok_id, &mut e_buf);
        } else {
            model.embed(tok_id, &mut e_buf);
        }
        let mut concat = vec![0.0f32; 2 * h];
        rms_norm(&e_buf, &self.enorm, eps, &mut concat[..h]);
        rms_norm(h_prev, &self.hnorm, eps, &mut concat[h..]);

        let mut cur = vec![0.0f32; h];
        self.eh_proj.forward(&concat, &mut cur, &mut s.proj);

        let mut xn = std::mem::take(&mut s.xn);
        let mut mix = std::mem::take(&mut s.mix);
        xn.resize(h, 0.0);
        mix.resize(h, 0.0);

        rms_norm(&cur, &self.attn_norm, eps, &mut xn);
        self.attn.forward(&xn, pos, mtp_kv, &mut mix, s);
        for (a, &m) in cur.iter_mut().zip(&mix) {
            *a = m + *a;
        }
        rms_norm(&cur, &self.post_norm, eps, &mut xn);
        self.ffn.forward(&xn, &mut mix, s);
        add_residual(&mut cur, &mix);

        s.xn = xn;
        s.mix = mix;

        let head_norm = self.shared_head_norm.as_deref().unwrap_or(output_norm);
        rms_norm(&cur, head_norm, eps, h_out);

        if let Some(logits_out) = logits {
            let head = self.shared_head_head.as_ref().unwrap_or(&model.output);
            head.forward(h_out, logits_out, &mut s.proj);
        }
    }
}

impl HybridModel {
    fn projections_mut(&mut self) -> Vec<&mut Proj> {
        let mut v: Vec<&mut Proj> = vec![&mut self.output, &mut self.embedding];
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::DeltaNet(m) => v.extend([&mut m.qkv, &mut m.z, &mut m.beta, &mut m.alpha, &mut m.out]),
                Mixer::Attention(m) => v.extend([&mut m.q, &mut m.k, &mut m.v, &mut m.o]),
                Mixer::Mamba2(m) => v.extend([&mut m.in_proj, &mut m.out]),
                Mixer::PlainAttention(m) => v.extend([&mut m.q, &mut m.k, &mut m.v, &mut m.o]),
                Mixer::Moe(m) => {
                    v.extend([&mut m.router, &mut m.shared_up, &mut m.shared_down]);
                    v.extend(m.up.iter_mut());
                    v.extend(m.down.iter_mut());
                }
            }
            if let Some((_, f)) = &mut l.ffn {
                v.extend([&mut f.gate, &mut f.up, &mut f.down]);
            }
        }
        if let Some(mtp) = &mut self.mtp {
            v.extend(mtp.projections_mut());
        }
        v
    }

    /// Whether this hybrid model carries an MTP / NextN speculative draft head.
    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Allocates the 1-layer attention KV cache for the MTP draft head, or `None` if the model has no MTP head.
    pub fn new_mtp_kv_cache(&self, config: &ModelConfig, positions: usize) -> Result<Option<KVCache>, String> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        KVCache::try_new(1, positions, config.num_key_value_heads, config.head_dim).map(Some)
    }

    /// An empty cache of `positions` positions for this stack: the keys and values of its attention layers and the
    /// recurrent state of the other layers.
    pub fn new_kv_cache(&self, config: &ModelConfig, positions: usize) -> Result<KVCache, String> {
        KVCache::try_new_hybrid(self.attn_layers, positions, config.num_key_value_heads, config.head_dim, &self.recurrent_lens)
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        if let Some(decoder) = &mut self.nemochonk {
            decoder.set_num_threads(threads);
        }
        if let Some(decoder) = &mut self.udream {
            decoder.set_num_threads(threads);
        }
        if let Some(decoder) = &mut self.qwen3next {
            decoder.set_num_threads(threads);
        }
        for p in self.projections_mut() {
            p.set_num_threads(threads);
        }
    }

    /// Bytes of all weights except the embedding table (for MoE layers including the experts that are not used for a
    /// given token).
    pub fn memory_bytes(&self) -> usize {
        let sum = |ps: &[&Proj]| ps.iter().map(|p| p.memory_bytes()).sum::<usize>();
        let mut total = self.output.memory_bytes();
        if let Some(decoder) = &self.nemochonk {
            total += decoder.memory_bytes();
        }
        if let Some(decoder) = &self.udream {
            total += decoder.memory_bytes();
        }
        if let Some(decoder) = &self.qwen3next {
            total += decoder.memory_bytes();
        }
        if let Some(vx) = &self.vortiax {
            total += vx.memory_bytes();
        }
        if let Some(mtp) = &self.mtp {
            total += mtp.memory_bytes();
        }
        for l in &self.layers {
            total += match &l.mixer {
                Mixer::DeltaNet(m) => sum(&[&m.qkv, &m.z, &m.beta, &m.alpha, &m.out]),
                Mixer::Attention(m) => sum(&[&m.q, &m.k, &m.v, &m.o]),
                Mixer::Mamba2(m) => sum(&[&m.in_proj, &m.out]),
                Mixer::PlainAttention(m) => sum(&[&m.q, &m.k, &m.v, &m.o]),
                Mixer::Moe(m) => {
                    sum(&[&m.router, &m.shared_up, &m.shared_down])
                        + m.up.iter().chain(&m.down).map(|p| p.memory_bytes()).sum::<usize>()
                }
            };
            if let Some((_, f)) = &l.ffn {
                total += sum(&[&f.gate, &f.up, &f.down]);
            }
        }
        total
    }

    /// Embedding lookup: the dequantized row, with the inverse Hadamard transform when the table is stored rotated.
    pub fn embed(&self, token: usize, x: &mut [f32]) {
        self.embedding.dequantize_row(token, x);
        if let Some(inv) = &self.embedding_inverse {
            inv.apply_inverse(x);
        }
    }

    /// Evaluates the vocabulary output head, using the Vortiax pruned `output.kept` head when present and not
    /// overridden by `QUINTRIT_VOCAB_FULL_HEAD=1`.
    pub fn forward_output(&self, x: &[f32], logits: &mut [f32], scratch: &mut ProjScratch) {
        if let Some(vx) = &self.vortiax
            && vx.use_kept_output
            && let Some(kept) = &vx.kept_output
        {
            kept.forward(x, logits, scratch);
            return;
        }
        self.output.forward(x, logits, scratch);
    }

    /// Runs the stack on `x` (the embedding of the token at `pos`, replaced by the final hidden state before the
    /// output norm).
    pub fn forward_layers(&self, x: &mut [f32], pos: usize, kv: &mut KVCache, eps: f32, s: &mut HybridScratch) {
        self.forward_layers_observed(x, pos, kv, eps, s, &mut |_, _| {});
    }

    /// [`HybridModel::forward_layers`] that hands the hidden state after every layer to `observer` (layer index, state),
    /// for layer-by-layer comparisons with a reference runtime.
    pub fn forward_layers_observed(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        s: &mut HybridScratch,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) {
        if let Some(decoder) = &self.nemochonk {
            decoder.forward(x, pos, kv, eps, &mut s.proj, observer);
            return;
        }
        if let Some(decoder) = &self.udream {
            decoder.forward(x, pos, kv, eps, &mut s.proj, observer);
            return;
        }
        if let Some(decoder) = &self.qwen3next {
            decoder.forward(x, pos, kv, eps, &mut s.proj, observer);
            return;
        }
        let h = x.len();
        let mut xn = std::mem::take(&mut s.xn);
        let mut mix = std::mem::take(&mut s.mix);
        xn.resize(h, 0.0);
        mix.resize(h, 0.0);
        for (li, layer) in self.layers.iter().enumerate() {
            rms_norm(x, &layer.attn_norm, eps, &mut xn);
            match &layer.mixer {
                Mixer::DeltaNet(m) => m.forward(&xn, kv, &mut mix, s),
                Mixer::Attention(m) => m.forward(&xn, pos, kv, &mut mix, s),
                Mixer::Mamba2(m) => m.forward(&xn, kv, &mut mix, s),
                Mixer::PlainAttention(m) => m.forward(&xn, pos, kv, &mut mix, s),
                Mixer::Moe(m) => m.forward(&xn, &mut mix, s),
            }
            // ggml_add(mixer_out, x): the residual is added to the mixer output.
            for (a, &m) in x.iter_mut().zip(&mix) {
                *a = m + *a;
            }
            if let Some((post_norm, ffn)) = &layer.ffn {
                rms_norm(x, post_norm, eps, &mut xn);
                ffn.forward(&xn, &mut mix, s);
                add_residual(x, &mix);
            }
            observer(li, x);
        }
        s.xn = xn;
        s.mix = mix;
    }
}

// ============================================================================
// Loading
// ============================================================================


struct Loader<'a> {
    g: &'a GgufFile,
    threads: usize,
    hadamard: Option<HadamardSpec>,
    hidden: usize,
}

impl Loader<'_> {
    fn f32(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let v = self.g.get_tensor_f32(name).ok_or_else(|| format!("Missing F32 tensor {name}"))?;
        if v.len() != len {
            return Err(format!("tensor '{name}' has {} values, expected {len}", v.len()));
        }
        Ok(v)
    }

    fn proj(&self, name: &str, rows: usize, cols: usize) -> Result<Proj, String> {
        let info = self.g.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
        if info.shape.len() != 2 || info.shape[0] != cols || info.shape[1] != rows {
            return Err(format!("tensor '{name}' has shape {:?}, expected [{cols}, {rows}]", info.shape));
        }
        // Dense quantized projections (the MTP head of Qwen3.5 files) share the loader of the tables.
        if matches!(info.tensor_type, GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0 | GGML_TYPE_Q5_0 | GGML_TYPE_F16) {
            return self.table(name, rows, cols);
        }
        let data = self.g.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
        let weights = match info.tensor_type {
            GGML_TYPE_Q2_0 => {
                let block = info.block_size.ok_or_else(|| format!("{name}: unknown Q2_0 block size"))?;
                let layer = crate::layer::BlockScaledLayer::from_q2_0(data, rows, cols, block, self.threads).map_err(|e| format!("{name}: {e}"))?;
                Weights::Ternary(LinearLayer::BlockScaled(layer))
            }
            GGML_TYPE_PTQ1_0 => {
                let layer = crate::layer::BlockScaledLayer::from_ptq1_0(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?;
                Weights::Ternary(LinearLayer::BlockScaled(layer))
            }
            GGML_TYPE_TQ1_0 => {
                let layer = crate::layer::BlockScaledLayer::from_tq1_0(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?;
                Weights::Ternary(LinearLayer::BlockScaled(layer))
            }
            GGML_TYPE_TQ2_0 => {
                let layer = crate::layer::BlockScaledLayer::from_tq2_0(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?;
                Weights::Ternary(LinearLayer::BlockScaled(layer))
            }
            GGML_TYPE_Q2_K => {
                let mapped = self.g.map_tensor(name).ok_or_else(|| format!("Failed to map tensor '{name}'"))?;
                Weights::Q2K(crate::quant::Q2KLayer::from_q2_k_mapped(mapped, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?)
            }
            GGML_TYPE_Q3_K => {
                let mapped = self.g.map_tensor(name).ok_or_else(|| format!("Failed to map tensor '{name}'"))?;
                Weights::Q3K(crate::quant::Q3KLayer::from_q3_k_mapped(mapped, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?)
            }
            GGML_TYPE_Q4_K => Weights::Q4K(crate::quant::Q4KLayer::from_q4_k(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?),
            GGML_TYPE_Q5_K => Weights::Q4K(crate::quant::K45Layer::from_q5_k(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?),
            GGML_TYPE_Q6_K => Weights::Q6K(crate::quant::Q6KLayer::from_q6_k(data, rows, cols, self.threads).map_err(|e| format!("{name}: {e}"))?),
            GGML_TYPE_F32 => Weights::F32(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            GGML_TYPE_BF16 => Weights::Bf16(data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
            other => return Err(format!("tensor '{name}' has type {other}, which this architecture does not support")),
        };
        let hadamard = match &self.hadamard {
            Some(spec) if spec.weights.contains_key(name) => Some(spec.transform_for(cols)?),
            _ => None,
        };
        Ok(Proj { weights, rows, cols, hadamard })
    }

    /// An embedding table or output head: `Q2_0`, `Q8_0`, `Q5_0`, `Q4_0`, `Q6_K`, `F16`, `BF16`, or `F32`.
    fn table(&self, name: &str, rows: usize, cols: usize) -> Result<Proj, String> {
        let info = self.g.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
        if info.shape.len() != 2 || info.shape[0] != cols || info.shape[1] != rows {
            return Err(format!("tensor '{name}' has shape {:?}, expected [{cols}, {rows}]", info.shape));
        }
        let data = self.g.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
        let hadamard = match &self.hadamard {
            Some(spec) if spec.weights.contains_key(name) => Some(spec.transform_for(cols)?),
            _ => None,
        };
        let weights = match info.tensor_type {
            GGML_TYPE_Q8_0 | GGML_TYPE_Q5_0 => {
                if !cols.is_multiple_of(32) {
                    return Err(format!("tensor '{name}' has cols = {cols}, expected multiple of 32 for Q8_0 or Q5_0"));
                }
                // `Q5_0` codes (-16..=15) fit `int8` exactly, so the tensor is held as `Q8_0` with the same scales.
                let converted;
                let data = if info.tensor_type == GGML_TYPE_Q5_0 {
                    converted = quintrit_format::q5_0_to_q8_0(data).map_err(|e| format!("{name}: {e}"))?;
                    &converted[..]
                } else {
                    data
                };
                if data.len() != rows * cols / 32 * 34 {
                    return Err(format!("tensor '{name}' has {} bytes, expected {}", data.len(), rows * cols / 32 * 34));
                }
                let mut qs = Vec::with_capacity(rows * cols);
                let mut d = Vec::with_capacity(rows * cols / 32);
                for b in data.chunks_exact(34) {
                    d.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
                    qs.extend(b[2..].iter().map(|&v| v as i8));
                }
                Weights::Q8 { qs, d, threads: self.threads }
            }
            GGML_TYPE_Q4_0 => Weights::Q4_0(crate::quant::Q4_0Layer::from_q4_0(data, rows, cols, self.threads)?),
            GGML_TYPE_Q2_K => {
                let mapped = self.g.map_tensor(name).ok_or_else(|| format!("Failed to map tensor '{name}'"))?;
                Weights::Q2K(crate::quant::Q2KLayer::from_q2_k_mapped(mapped, rows, cols, self.threads)?)
            }
            GGML_TYPE_Q3_K => {
                let mapped = self.g.map_tensor(name).ok_or_else(|| format!("Failed to map tensor '{name}'"))?;
                Weights::Q3K(crate::quant::Q3KLayer::from_q3_k_mapped(mapped, rows, cols, self.threads)?)
            }
            GGML_TYPE_Q5_K => Weights::Q4K(crate::quant::K45Layer::from_q5_k(data, rows, cols, self.threads)?),
            GGML_TYPE_Q4_K => Weights::Q4K(crate::quant::Q4KLayer::from_q4_k(data, rows, cols, self.threads)?),
            GGML_TYPE_Q6_K => Weights::Q6K(crate::quant::Q6KLayer::from_q6_k(data, rows, cols, self.threads)?),
            GGML_TYPE_F16 => Weights::F16(crate::quant::F16Layer::from_f16_bytes(data, rows, cols, self.threads)?),
            _ => return self.proj(name, rows, cols),
        };
        Ok(Proj { weights, rows, cols, hadamard })
    }

    /// The `n` experts of a 3-D expert tensor `[cols, rows, n]`, one projection each.
    fn experts(&self, name: &str, n: usize, rows: usize, cols: usize) -> Result<Vec<Proj>, String> {
        let info = self.g.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
        if info.shape != [cols, rows, n]
            || !matches!(
                info.tensor_type,
                GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 | GGML_TYPE_Q2_K | GGML_TYPE_Q3_K
            )
        {
            return Err(format!("tensor '{name}' has shape {:?} and type {}, expected Q2_0, PTQ1_0, TQ1_0, TQ2_0, Q2_K or Q3_K [{cols}, {rows}, {n}]", info.shape, info.tensor_type));
        }
        if matches!(info.tensor_type, GGML_TYPE_Q2_K | GGML_TYPE_Q3_K) {
            let mapped = self.g.map_tensor(name).ok_or_else(|| format!("Failed to map tensor '{name}'"))?;
            let per = mapped.as_ref().len() / n;
            let ty = info.tensor_type;
            return (0..n)
                .map(|e| {
                    let slice = mapped.slice(e * per..(e + 1) * per).ok_or_else(|| format!("{name}[{e}]: slice out of range"))?;
                    let weights = if ty == GGML_TYPE_Q2_K {
                        Weights::Q2K(
                            crate::quant::Q2KLayer::from_q2_k_mapped(slice, rows, cols, self.threads)
                                .map_err(|err| format!("{name}[{e}]: {err}"))?,
                        )
                    } else {
                        Weights::Q3K(
                            crate::quant::Q3KLayer::from_q3_k_mapped(slice, rows, cols, self.threads)
                                .map_err(|err| format!("{name}[{e}]: {err}"))?,
                        )
                    };
                    Ok(Proj { weights, rows, cols, hadamard: None })
                })
                .collect();
        }
        let data = self.g.get_tensor_data(name).ok_or_else(|| format!("Failed to read tensor '{name}'"))?;
        let per = data.len() / n;
        let ty = info.tensor_type;
        let block = info.block_size;
        (0..n)
            .map(|e| {
                let slice = &data[e * per..(e + 1) * per];
                let weights = match ty {
                    GGML_TYPE_PTQ1_0 => Weights::Ternary(LinearLayer::BlockScaled(
                        crate::layer::BlockScaledLayer::from_ptq1_0(slice, rows, cols, self.threads)
                            .map_err(|err| format!("{name}[{e}]: {err}"))?,
                    )),
                    GGML_TYPE_TQ1_0 => Weights::Ternary(LinearLayer::BlockScaled(
                        crate::layer::BlockScaledLayer::from_tq1_0(slice, rows, cols, self.threads)
                            .map_err(|err| format!("{name}[{e}]: {err}"))?,
                    )),
                    GGML_TYPE_TQ2_0 => Weights::Ternary(LinearLayer::BlockScaled(
                        crate::layer::BlockScaledLayer::from_tq2_0(slice, rows, cols, self.threads)
                            .map_err(|err| format!("{name}[{e}]: {err}"))?,
                    )),
                    GGML_TYPE_Q2_K => Weights::Q2K(
                        crate::quant::Q2KLayer::from_q2_k(slice, rows, cols, self.threads)
                            .map_err(|err| format!("{name}[{e}]: {err}"))?,
                    ),
                    GGML_TYPE_Q3_K => Weights::Q3K(
                        crate::quant::Q3KLayer::from_q3_k(slice, rows, cols, self.threads)
                            .map_err(|err| format!("{name}[{e}]: {err}"))?,
                    ),
                    _ => {
                        let b = block.ok_or_else(|| format!("{name}: unknown Q2_0 block size"))?;
                        Weights::Ternary(LinearLayer::BlockScaled(
                            crate::layer::BlockScaledLayer::from_q2_0(slice, rows, cols, b, self.threads)
                                .map_err(|err| format!("{name}[{e}]: {err}"))?,
                        ))
                    }
                };
                Ok(Proj { weights, rows, cols, hadamard: None })
            })
            .collect()
    }

    fn swiglu(&self, l: usize, n_ff: usize) -> Result<Swiglu, String> {
        let h = self.hidden;
        Ok(Swiglu {
            gate: self.proj(&format!("blk.{l}.ffn_gate.weight"), n_ff, h)?,
            up: self.proj(&format!("blk.{l}.ffn_up.weight"), n_ff, h)?,
            down: self.proj(&format!("blk.{l}.ffn_down.weight"), h, n_ff)?,
        })
    }
}

/// Loads a Qwen3.5 (`qwen35`) model. Returns the stack (with the output head) and the KV cache with its recurrent
/// state.
pub fn load_qwen35(
    g: &GgufFile,
    config: &ModelConfig,
    threads: usize,
) -> Result<(HybridModel, KVCache), String> {
    let key = |k: &str| g.metadata.get(&format!("qwen35.{k}"));
    let num = |k: &str| key(k).and_then(|v| v.as_usize()).ok_or_else(|| format!("metadata 'qwen35.{k}' missing"));
    let d_conv = num("ssm.conv_kernel")?;
    let d_state = num("ssm.state_size")?;
    let n_group = num("ssm.group_count")?;
    let dt_rank = num("ssm.time_step_rank")?;
    let d_inner = num("ssm.inner_size")?;
    let interval = key("full_attention_interval").and_then(|v| v.as_usize()).unwrap_or(4);
    if d_conv < 2 || d_state == 0 || n_group == 0 || dt_rank == 0 || !dt_rank.is_multiple_of(n_group) || d_inner != dt_rank * d_state {
        return Err("inconsistent qwen35.ssm.* hyper-parameters".into());
    }
    if interval == 0 {
        return Err("qwen35.full_attention_interval must be positive".into());
    }
    let h = config.hidden_size;
    let hd = config.head_dim;
    let (nq, nkv) = (config.num_attention_heads, config.num_key_value_heads);
    let eps = config.rms_norm_eps;
    let mut hadamard = HadamardSpec::from_gguf(g)?;
    let gdn_v_grouped = hadamard.as_ref().is_some_and(|s| s.gdn_v_grouped);
    let ld = Loader { g, threads, hadamard: hadamard.take(), hidden: h };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    let mut recurrent_lens = Vec::new();
    let mut attn_layers = 0;
    let key_dim = n_group * d_state;
    let value_dim = dt_rank * d_state;
    for l in 0..config.num_hidden_layers {
        let attn_norm = ld.f32(&format!("blk.{l}.attn_norm.weight"), h)?;
        let post_norm = ld.f32(&format!("blk.{l}.post_attention_norm.weight"), h)?;
        let recurrent = (l + 1) % interval != 0;
        let mixer = if recurrent {
            let mut out = ld.proj(&format!("blk.{l}.ssm_out.weight"), h, value_dim)?;
            if gdn_v_grouped {
                if let Some(t) = &mut out.hadamard {
                    t.v_perm = Some((value_dim / dt_rank, n_group, dt_rank / n_group));
                }
            }
            let m = GatedDeltaNet {
                qkv: ld.proj(&format!("blk.{l}.attn_qkv.weight"), 2 * key_dim + value_dim, h)?,
                z: ld.proj(&format!("blk.{l}.attn_gate.weight"), value_dim, h)?,
                beta: ld.proj(&format!("blk.{l}.ssm_beta.weight"), dt_rank, h)?,
                alpha: ld.proj(&format!("blk.{l}.ssm_alpha.weight"), dt_rank, h)?,
                conv_w: ld.f32(&format!("blk.{l}.ssm_conv1d.weight"), d_conv * (2 * key_dim + value_dim))?,
                dt_bias: ld.f32(&format!("blk.{l}.ssm_dt.bias"), dt_rank)?,
                a: ld.f32(&format!("blk.{l}.ssm_a"), dt_rank)?,
                norm: ld.f32(&format!("blk.{l}.ssm_norm.weight"), d_state)?,
                out,
                n_k_heads: n_group,
                n_v_heads: dt_rank,
                head_dim: d_state,
                kernel: d_conv,
                eps,
                rec_index: recurrent_lens.len(),
            };
            recurrent_lens.push((m.conv_state_len(), m.ssm_state_len()));
            Mixer::DeltaNet(m)
        } else {
            let m = GatedAttention {
                q: ld.proj(&format!("blk.{l}.attn_q.weight"), 2 * nq * hd, h)?,
                k: ld.proj(&format!("blk.{l}.attn_k.weight"), nkv * hd, h)?,
                v: ld.proj(&format!("blk.{l}.attn_v.weight"), nkv * hd, h)?,
                o: ld.proj(&format!("blk.{l}.attn_output.weight"), h, nq * hd)?,
                q_norm: ld.f32(&format!("blk.{l}.attn_q_norm.weight"), hd)?,
                k_norm: ld.f32(&format!("blk.{l}.attn_k_norm.weight"), hd)?,
                n_head: nq,
                n_kv: nkv,
                head_dim: hd,
                rope: config.rope,
                eps,
                attn_index: attn_layers,
            };
            attn_layers += 1;
            Mixer::Attention(m)
        };
        let ffn = ld.swiglu(l, config.intermediate_size)?;
        layers.push(HybridLayer { attn_norm, mixer, ffn: Some((post_norm, ffn)) });
    }

    let output_name = if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
    let output = ld.proj(output_name, config.vocab_size, h)?;
    let embedding_inverse = match &ld.hadamard {
        Some(spec) if spec.inverse.contains_key("token_embd.weight") => Some(spec.transform_for(h)?),
        _ => None,
    };

    let mtp = if config.num_nextn_predict_layers > 0 {
        let l = config.num_hidden_layers;
        let eh_proj = ld.table(&format!("blk.{l}.nextn.eh_proj.weight"), h, 2 * h)?;
        let enorm = ld.f32(&format!("blk.{l}.nextn.enorm.weight"), h)?;
        let hnorm = ld.f32(&format!("blk.{l}.nextn.hnorm.weight"), h)?;
        let attn_norm = ld.f32(&format!("blk.{l}.attn_norm.weight"), h)?;
        let post_norm = ld.f32(&format!("blk.{l}.post_attention_norm.weight"), h)?;
        let attn = GatedAttention {
            q: ld.table(&format!("blk.{l}.attn_q.weight"), 2 * nq * hd, h)?,
            k: ld.table(&format!("blk.{l}.attn_k.weight"), nkv * hd, h)?,
            v: ld.table(&format!("blk.{l}.attn_v.weight"), nkv * hd, h)?,
            o: ld.table(&format!("blk.{l}.attn_output.weight"), h, nq * hd)?,
            q_norm: ld.f32(&format!("blk.{l}.attn_q_norm.weight"), hd)?,
            k_norm: ld.f32(&format!("blk.{l}.attn_k_norm.weight"), hd)?,
            n_head: nq,
            n_kv: nkv,
            head_dim: hd,
            rope: config.rope,
            eps,
            attn_index: 0,
        };
        let ffn = Swiglu {
            gate: ld.table(&format!("blk.{l}.ffn_gate.weight"), config.intermediate_size, h)?,
            up: ld.table(&format!("blk.{l}.ffn_up.weight"), config.intermediate_size, h)?,
            down: ld.table(&format!("blk.{l}.ffn_down.weight"), h, config.intermediate_size)?,
        };
        let shared_head_norm = if g.tensors.contains_key(&format!("blk.{l}.nextn.shared_head_norm.weight")) {
            Some(ld.f32(&format!("blk.{l}.nextn.shared_head_norm.weight"), h)?)
        } else {
            None
        };
        let embed_tokens = if g.tensors.contains_key(&format!("blk.{l}.nextn.embed_tokens.weight")) {
            Some(ld.table(&format!("blk.{l}.nextn.embed_tokens.weight"), config.vocab_size, h)?)
        } else {
            None
        };
        let shared_head_head = if g.tensors.contains_key(&format!("blk.{l}.nextn.shared_head_head.weight")) {
            Some(ld.table(&format!("blk.{l}.nextn.shared_head_head.weight"), config.vocab_size, h)?)
        } else {
            None
        };
        Some(MtpHead {
            eh_proj,
            enorm,
            hnorm,
            attn_norm,
            attn,
            post_norm,
            ffn,
            shared_head_norm,
            embed_tokens,
            shared_head_head,
        })
    } else {
        None
    };

    let embedding = ld.table("token_embd.weight", config.vocab_size, h)?;
    let model = HybridModel { layers, embedding, embedding_inverse, output, attn_layers, recurrent_lens, mtp, nemochonk: None, qwen3next: None, udream: None, vortiax: None };
    let kv = model.new_kv_cache(config, context_len(config))?;
    Ok((model, kv))
}

/// Context window of the KV cache: the model's, at most [`MAX_HYBRID_CONTEXT`] positions.
pub(crate) fn context_len(config: &ModelConfig) -> usize {
    config.max_position_embeddings.min(MAX_HYBRID_CONTEXT)
}

/// Largest context window allocated for the hybrid models, whose nominal windows (256k and 1M positions) would
/// reserve tens of gigabytes of KV cache.
pub const MAX_HYBRID_CONTEXT: usize = 32768;

/// Per-layer integer metadata that is either one value or an array with one value per layer.
pub(crate) fn per_layer(g: &GgufFile, key: &str, layers: usize) -> Result<Vec<usize>, String> {
    match g.metadata.get(key) {
        Some(GgufMetadataValue::Array(a)) if a.len() == layers => {
            a.iter().map(|v| v.as_usize().ok_or_else(|| format!("metadata '{key}' has a non-integer entry"))).collect()
        }
        Some(GgufMetadataValue::Array(a)) => Err(format!("metadata '{key}' has {} entries for {layers} layers", a.len())),
        Some(v) => Ok(vec![v.as_usize().ok_or_else(|| format!("metadata '{key}' is not an integer"))?; layers]),
        None => Err(format!("metadata '{key}' missing")),
    }
}

/// Loads a Nemotron-H mixture-of-experts model (`nemotron_h_moe`): Mamba-2, attention and MoE layers.
pub fn load_nemotron_h_moe(g: &GgufFile, config: &ModelConfig, threads: usize) -> Result<(HybridModel, KVCache), String> {
    let arch = "nemotron_h_moe";
    let num = |k: &str| g.metadata.get(&format!("{arch}.{k}")).and_then(|v| v.as_usize()).ok_or_else(|| format!("metadata '{arch}.{k}' missing"));
    let n_layer = config.num_hidden_layers;
    let d_conv = num("ssm.conv_kernel")?;
    let d_state = num("ssm.state_size")?;
    let n_group = num("ssm.group_count")?;
    let n_head = num("ssm.time_step_rank")?;
    let d_inner = num("ssm.inner_size")?;
    let n_expert = num("expert_count")?;
    let n_used = num("expert_used_count")?;
    let n_ff_exp = num("expert_feed_forward_length")?;
    let n_ff_shexp = num("expert_shared_feed_forward_length")?;
    let norm_weights = g.metadata.get(&format!("{arch}.expert_weights_norm")).and_then(|v| v.as_bool()).unwrap_or(false);
    let weights_scale = g.metadata.get(&format!("{arch}.expert_weights_scale")).and_then(|v| v.as_f32()).unwrap_or(1.0);
    if d_conv < 2 || n_group == 0 || n_head == 0 || !n_head.is_multiple_of(n_group) || !d_inner.is_multiple_of(n_head)
        || !d_inner.is_multiple_of(n_group) || n_used == 0 || n_used > n_expert
    {
        return Err("inconsistent nemotron_h_moe hyper-parameters".into());
    }
    let kv_heads = per_layer(g, &format!("{arch}.attention.head_count_kv"), n_layer)?;
    let n_ff = per_layer(g, &format!("{arch}.feed_forward_length"), n_layer)?;
    let heads = per_layer(g, &format!("{arch}.attention.head_count"), n_layer)?;
    let h = config.hidden_size;
    let hd = config.head_dim;
    let eps = config.rms_norm_eps;
    let ld = Loader { g, threads, hadamard: None, hidden: h };

    let mut layers = Vec::with_capacity(n_layer);
    let mut recurrent_lens = Vec::new();
    let mut attn_layers = 0;
    let mut n_kv_attn = 0;
    for l in 0..n_layer {
        let attn_norm = ld.f32(&format!("blk.{l}.attn_norm.weight"), h)?;
        let mixer = if kv_heads[l] == 0 && n_ff[l] == 0 {
            let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
            let ch = d_inner + 2 * n_group * d_state;
            let m = Mamba2 {
                in_proj: ld.proj(&format!("blk.{l}.ssm_in.weight"), d_in_proj, h)?,
                conv_w: ld.f32(&format!("blk.{l}.ssm_conv1d.weight"), d_conv * ch)?,
                conv_b: ld.f32(&format!("blk.{l}.ssm_conv1d.bias"), ch)?,
                dt_bias: ld.f32(&format!("blk.{l}.ssm_dt.bias"), n_head)?,
                a: ld.f32(&format!("blk.{l}.ssm_a"), n_head)?,
                d: ld.f32(&format!("blk.{l}.ssm_d"), n_head)?,
                norm: ld.f32(&format!("blk.{l}.ssm_norm.weight"), d_inner)?,
                out: ld.proj(&format!("blk.{l}.ssm_out.weight"), h, d_inner)?,
                d_inner,
                d_state,
                n_group,
                n_head,
                kernel: d_conv,
                eps,
                rec_index: recurrent_lens.len(),
            };
            recurrent_lens.push((m.conv_state_len(), m.ssm_state_len()));
            Mixer::Mamba2(m)
        } else if n_ff[l] == 0 {
            let (nq, nkv) = (heads[l], kv_heads[l]);
            if nq == 0 || !nq.is_multiple_of(nkv) || (n_kv_attn != 0 && n_kv_attn != nkv) {
                return Err(format!("layer {l}: unsupported attention head counts {nq}/{nkv}"));
            }
            n_kv_attn = nkv;
            let m = PlainAttention {
                q: ld.proj(&format!("blk.{l}.attn_q.weight"), nq * hd, h)?,
                k: ld.proj(&format!("blk.{l}.attn_k.weight"), nkv * hd, h)?,
                v: ld.proj(&format!("blk.{l}.attn_v.weight"), nkv * hd, h)?,
                o: ld.proj(&format!("blk.{l}.attn_output.weight"), h, nq * hd)?,
                n_head: nq,
                n_kv: nkv,
                head_dim: hd,
                attn_index: attn_layers,
            };
            attn_layers += 1;
            Mixer::PlainAttention(m)
        } else {
            Mixer::Moe(Moe {
                router: ld.proj(&format!("blk.{l}.ffn_gate_inp.weight"), n_expert, h)?,
                probs_bias: ld.f32(&format!("blk.{l}.exp_probs_b.bias"), n_expert)?,
                up: ld.experts(&format!("blk.{l}.ffn_up_exps.weight"), n_expert, n_ff_exp, h)?,
                down: ld.experts(&format!("blk.{l}.ffn_down_exps.weight"), n_expert, h, n_ff_exp)?,
                shared_up: ld.proj(&format!("blk.{l}.ffn_up_shexp.weight"), n_ff_shexp, h)?,
                shared_down: ld.proj(&format!("blk.{l}.ffn_down_shexp.weight"), h, n_ff_shexp)?,
                n_used,
                norm_weights,
                weights_scale,
            })
        };
        layers.push(HybridLayer { attn_norm, mixer, ffn: None });
    }
    let output_name = if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
    let output = ld.table(output_name, config.vocab_size, h)?;
    let embedding = ld.table("token_embd.weight", config.vocab_size, h)?;
    let vortiax = vortiax::VortiaxExtras::load(g, config, threads)?;
    let model = HybridModel { layers, embedding, embedding_inverse: None, output, attn_layers, recurrent_lens, mtp: None, nemochonk: None, qwen3next: None, udream: None, vortiax };
    // All attention layers have the same number of KV heads, which is the largest entry of the per-layer list and so the count of the configuration.
    let kv = model.new_kv_cache(config, context_len(config))?;
    Ok((model, kv))
}

/// The token embedding of a Qwen3.5 model on the host, for the GPU decoder: a row of the (block-scaled) table dequantized, and, when the table is stored in the
/// Hadamard latent space, transformed back. This is [`HybridModel::embed`] without the layers.
pub struct HostEmbedding {
    table: Proj,
    inverse: Option<Hadamard>,
}

impl HostEmbedding {
    /// Writes the embedding of `token` into `x` (`hidden_size` values).
    pub fn embed(&self, token: usize, x: &mut [f32]) {
        self.table.dequantize_row(token, x);
        if let Some(inv) = &self.inverse {
            inv.apply_inverse(x);
        }
    }
}

/// Loads the embedding table of a Qwen3.5 (`qwen35`) model for [`HostEmbedding`].
pub fn load_qwen35_embedding(g: &GgufFile, config: &ModelConfig, threads: usize) -> Result<HostEmbedding, String> {
    let hadamard = HadamardSpec::from_gguf(g)?;
    let h = config.hidden_size;
    let inverse = match &hadamard {
        Some(spec) if spec.inverse.contains_key("token_embd.weight") => Some(spec.transform_for(h)?),
        _ => None,
    };
    let ld = Loader { g, threads, hadamard, hidden: h };
    Ok(HostEmbedding { table: ld.table("token_embd.weight", config.vocab_size, h)?, inverse })
}

/// Loads the embedding table of a Nemotron-H (`nemotron_h_moe`) model for [`HostEmbedding`].
pub fn load_nemotron_embedding(g: &GgufFile, config: &ModelConfig, threads: usize) -> Result<HostEmbedding, String> {
    let h = config.hidden_size;
    let ld = Loader { g, threads, hadamard: None, hidden: h };
    Ok(HostEmbedding { table: ld.table("token_embd.weight", config.vocab_size, h)?, inverse: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed % 2_000_001) as f32 - 1_000_000.0) * 1e-6
    }

    /// `causal_conv_step` and `rank_one_update` against a plain model of their definition (with `mul_add` written out
    /// in test code), in both versions of the `multiversion!` functions.
    fn run_checks() {
        let mut seed = 0x5EED_C0DE_1234_5678u64;
        let (channels, kernel) = (37usize, 4usize);
        let km1 = kernel - 1;
        let weights: Vec<f32> = (0..channels * kernel).map(|_| rnd(&mut seed)).collect();
        let input: Vec<f32> = (0..channels).map(|_| rnd(&mut seed)).collect();
        let bias: Vec<f32> = (0..channels).map(|_| rnd(&mut seed)).collect();
        for with_bias in [false, true] {
            let state0: Vec<f32> = (0..channels * km1).map(|_| rnd(&mut seed)).collect();
            let (mut state, mut out) = (state0.clone(), vec![0.0f32; channels]);
            causal_conv_step(&mut state, &weights, kernel, &input, with_bias.then_some(&bias[..]), &mut out);
            for c in 0..channels {
                let mut sum = 0.0f32;
                for i in 0..kernel {
                    let v = if i < km1 { state0[c * km1 + i] } else { input[c] };
                    sum = v.mul_add(weights[c * kernel + i], sum);
                }
                let want = if with_bias { sum + bias[c] } else { sum };
                assert_eq!(out[c].to_bits(), want.to_bits(), "channel {c}");
                let mut moved: Vec<f32> = state0[c * km1 + 1..(c + 1) * km1].to_vec();
                moved.push(input[c]);
                assert_eq!(&state[c * km1..(c + 1) * km1], &moved[..], "state of channel {c}");
            }
        }

        let hd = 19usize;
        let k: Vec<f32> = (0..hd).map(|_| rnd(&mut seed)).collect();
        let delta: Vec<f32> = (0..hd).map(|_| rnd(&mut seed)).collect();
        let state0: Vec<f32> = (0..hd * hd).map(|_| rnd(&mut seed)).collect();
        let mut state = state0.clone();
        rank_one_update(&mut state, &k, &delta, hd);
        for j in 0..hd {
            for e in 0..hd {
                let want = k[e].mul_add(delta[j], state0[j * hd + e]);
                assert_eq!(state[j * hd + e].to_bits(), want.to_bits(), "row {j} element {e}");
            }
        }

        let w: Vec<i8> = (0..96).map(|_| (rnd(&mut seed) * 120.0) as i8).collect();
        let a: Vec<i8> = (0..96).map(|_| (rnd(&mut seed) * 120.0) as i8).collect();
        let (wd, ad) = ([0.5f32, 0.25, 0.125], [0.75f32, 1.5, 0.3]);
        let mut acc = [0.0f32; 8];
        for b in 0..3 {
            let d = wd[b] * ad[b];
            for j in 0..8 {
                let p: i32 = (4 * j..4 * j + 4).map(|k| w[32 * b + k] as i32 * a[32 * b + k] as i32).sum();
                acc[j] = d.mul_add(p as f32, acc[j]);
            }
        }
        let r = [acc[4] + acc[0], acc[5] + acc[1], acc[6] + acc[2], acc[7] + acc[3]];
        let want = (r[0] + r[2]) + (r[1] + r[3]);
        assert_eq!(dot_q8_0_scalar(&w, &wd, &a, &ad).to_bits(), want.to_bits());
    }

    #[test]
    fn recurrent_layer_helpers_follow_their_definition_in_every_version() {
        run_checks();
        #[cfg(target_arch = "x86_64")]
        crate::dispatch::with_baseline(run_checks);
    }
}
