//! Grouped-Query Attention (GQA) mechanism with causal KV cache support.

use crate::config::{ModelConfig, Numerics, RopeConfig};
use crate::kv_cache::KVCache;
use crate::layer::LinearLayer;
use crate::dispatch::multiversion;
use crate::ops::{
    apply_rope, f32_to_f16_slice, ggml_vec_dot_f16, ggml_vec_dot_f16_f32, ggml_vec_mad_f16, ggml_vec_mad_f16_f32,
    ggml_vec_scale_f16, quantize_activations_int8_with_range, quantize_q8_0, rms_norm,
};

/// Self-attention block implementing Grouped-Query Attention (GQA).
pub struct AttentionBlock {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    attn_sub_norm: Option<Vec<f32>>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gqa_ratio: usize,
    /// Input (model) dimension of the Q, K and V projections.
    hidden_size: usize,
    rope: RopeConfig,
    rms_norm_eps: f32,
    scale_factor: f32,
    /// RMSNorm weights applied to every query head before RoPE (`attn_q_norm`, `head_dim` values).
    q_norm: Option<Vec<f32>>,
    /// RMSNorm weights applied to every key head before RoPE (`attn_k_norm`, `head_dim` values).
    k_norm: Option<Vec<f32>>,
    /// Optional projection biases (`attn_{q,k,v,output}.bias`).
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    o_bias: Option<Vec<f32>>,
    /// Optional BitNet per-projection input RMSNorms (`attn_{q,k,v,output}_norm_in.weight`).
    q_norm_in: Option<Vec<f32>>,
    k_norm_in: Option<Vec<f32>>,
    v_norm_in: Option<Vec<f32>>,
    o_norm_in: Option<Vec<f32>>,
    /// Optional PrismML Walsh-Hadamard input transforms (`prism.hadamard.*`).
    qkv_hadamard: Option<crate::hybrid::Hadamard>,
    o_hadamard: Option<crate::hybrid::Hadamard>,
    /// Accumulate the attention values in FP32 (llama.cpp) instead of FP16 (bitnet.cpp).
    f32_values: bool,
    /// Optional sliding window length (local SWA layers, e.g. Gemma 3).
    sliding_window: Option<usize>,
}

impl AttentionBlock {
    /// Constructs an AttentionBlock from projection layers and configuration.
    pub fn new(
        q_proj: LinearLayer,
        k_proj: LinearLayer,
        v_proj: LinearLayer,
        o_proj: LinearLayer,
        attn_sub_norm: Option<Vec<f32>>,
        config: &ModelConfig,
    ) -> Self {
        let gqa_ratio = config.gqa_ratio();
        let scale_factor = 1.0 / (config.head_dim as f32).sqrt();

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            attn_sub_norm,
            num_q_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            gqa_ratio,
            hidden_size: config.hidden_size,
            // `rope_theta` and `head_dim` stay authoritative for the base frequency and the largest rotation width.
            rope: RopeConfig {
                freq_base: config.rope_theta,
                n_dims: config.rope.n_dims.min(config.head_dim),
                ..config.rope
            },
            rms_norm_eps: config.rms_norm_eps,
            scale_factor,
            q_norm: None,
            k_norm: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            q_norm_in: None,
            k_norm_in: None,
            v_norm_in: None,
            o_norm_in: None,
            qkv_hadamard: None,
            o_hadamard: None,
            f32_values: config.numerics == Numerics::LlamaCpp,
            sliding_window: None,
        }
    }

    /// Overrides the per-layer rotary embedding parameters (e.g. Gemma 3 local SWA layers).
    pub fn with_rope(mut self, rope: RopeConfig) -> Self {
        self.rope = rope;
        self
    }

    /// Sets the optional sliding window length for local attention layers (e.g. Gemma 3).
    pub fn with_sliding_window(mut self, sliding_window: Option<usize>) -> Self {
        self.sliding_window = sliding_window;
        self
    }

    /// Adds the per-head RMSNorm of the queries and keys (Qwen3), applied before RoPE.
    pub fn with_qk_norm(mut self, q_norm: Vec<f32>, k_norm: Vec<f32>) -> Self {
        assert_eq!(q_norm.len(), self.head_dim, "attn_q_norm length");
        assert_eq!(k_norm.len(), self.head_dim, "attn_k_norm length");
        self.q_norm = Some(q_norm);
        self.k_norm = Some(k_norm);
        self
    }

    /// Attaches optional 1D biases added after the Q, K, V, and output projections (e.g., Qwen2 / Qwen2.5).
    pub fn with_biases(
        mut self,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
        o_bias: Option<Vec<f32>>,
    ) -> Self {
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        if let Some(ref b) = q_bias {
            assert_eq!(b.len(), q_dim, "attn_q.bias length");
        }
        if let Some(ref b) = k_bias {
            assert_eq!(b.len(), kv_dim, "attn_k.bias length");
        }
        if let Some(ref b) = v_bias {
            assert_eq!(b.len(), kv_dim, "attn_v.bias length");
        }
        if let Some(ref b) = o_bias {
            assert_eq!(b.len(), self.hidden_size, "attn_output.bias length");
        }
        self.q_bias = q_bias;
        self.k_bias = k_bias;
        self.v_bias = v_bias;
        self.o_bias = o_bias;
        self
    }

    /// Attaches optional BitNet per-projection input RMSNorm weights (`attn_{q,k,v,output}_norm_in.weight`).
    pub fn with_norm_in(
        mut self,
        q_norm_in: Option<Vec<f32>>,
        k_norm_in: Option<Vec<f32>>,
        v_norm_in: Option<Vec<f32>>,
        o_norm_in: Option<Vec<f32>>,
    ) -> Self {
        self.q_norm_in = q_norm_in;
        self.k_norm_in = k_norm_in;
        self.v_norm_in = v_norm_in;
        self.o_norm_in = o_norm_in;
        self
    }

    /// Attaches optional PrismML Walsh-Hadamard input transforms for Q/K/V and O projections.
    pub fn with_hadamard(
        mut self,
        qkv_hadamard: Option<crate::hybrid::Hadamard>,
        o_hadamard: Option<crate::hybrid::Hadamard>,
    ) -> Self {
        self.qkv_hadamard = qkv_hadamard;
        self.o_hadamard = o_hadamard;
        self
    }

    /// Returns true if any per-projection input RMSNorm tensor is attached.
    pub fn has_norm_in(&self) -> bool {
        self.q_norm_in.is_some()
            || self.k_norm_in.is_some()
            || self.v_norm_in.is_some()
            || self.o_norm_in.is_some()
    }

    /// Updates execution thread count for all attention projection layers.
    pub fn set_num_threads(&mut self, threads: usize) {
        self.q_proj.set_num_threads(threads);
        self.k_proj.set_num_threads(threads);
        self.v_proj.set_num_threads(threads);
        self.o_proj.set_num_threads(threads);
    }

    /// Evaluates the complete self-attention forward pass for a single token at position `pos`.
    pub fn forward(
        &self,
        layer_idx: usize,
        x_norm: &[f32],
        pos: usize,
        kv_cache: &mut KVCache,
        out: &mut [f32],
    ) {
        let hidden_size = x_norm.len();
        let mut scratchpad = crate::scratchpad::InferenceScratchpad::from_dims(
            hidden_size,
            hidden_size * 4,
            1,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            pos + 1,
        );
        scratchpad.x_norm[..hidden_size].copy_from_slice(x_norm);
        self.forward_with_scratchpad(layer_idx, pos, kv_cache, &mut scratchpad);
        out.copy_from_slice(&scratchpad.attn_out[..hidden_size]);
    }

    /// Evaluates self-attention forward pass with zero heap allocations using pre-allocated scratchpad.
    pub fn forward_with_scratchpad(
        &self,
        layer_idx: usize,
        pos: usize,
        kv_cache: &mut KVCache,
        scratchpad: &mut crate::scratchpad::InferenceScratchpad,
    ) {
        if self.q_proj.is_block_scaled()
            && self.k_proj.is_block_scaled()
            && self.v_proj.is_block_scaled()
            && self.o_proj.is_block_scaled()
        {
            self.forward_block_scaled(layer_idx, pos, kv_cache, scratchpad);
            return;
        }
        if !self.q_proj.is_per_tensor_ternary()
            || !self.k_proj.is_per_tensor_ternary()
            || !self.v_proj.is_per_tensor_ternary()
            || !self.o_proj.is_per_tensor_ternary()
        {
            self.forward_mixed(layer_idx, pos, kv_cache, scratchpad);
            return;
        }
        let hidden_size = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        let has_qkv_norm_in = self.q_norm_in.is_some() || self.k_norm_in.is_some() || self.v_norm_in.is_some();
        if has_qkv_norm_in {
            let run_one = |proj: &LinearLayer,
                           norm: Option<&Vec<f32>>,
                           x_norm: &[f32],
                           norm_buf: &mut [f32],
                           x_int8: &mut [i8],
                           out: &mut [f32]| {
                let src = if let Some(w) = norm {
                    rms_norm(x_norm, w, self.rms_norm_eps, norm_buf);
                    &*norm_buf
                } else {
                    x_norm
                };
                let scale = quantize_activations_int8_with_range(
                    src,
                    x_int8,
                    proj.kernel_type().activation_quant_levels(),
                );
                proj.forward(x_int8, scale, out);
            };
            run_one(
                &self.q_proj,
                self.q_norm_in.as_ref(),
                &scratchpad.x_norm[..hidden_size],
                &mut scratchpad.x_final[..hidden_size],
                &mut scratchpad.x_int8[..hidden_size],
                &mut scratchpad.q[..q_dim],
            );
            run_one(
                &self.k_proj,
                self.k_norm_in.as_ref(),
                &scratchpad.x_norm[..hidden_size],
                &mut scratchpad.x_final[..hidden_size],
                &mut scratchpad.x_int8[..hidden_size],
                &mut scratchpad.k[..kv_dim],
            );
            run_one(
                &self.v_proj,
                self.v_norm_in.as_ref(),
                &scratchpad.x_norm[..hidden_size],
                &mut scratchpad.x_final[..hidden_size],
                &mut scratchpad.x_int8[..hidden_size],
                &mut scratchpad.v[..kv_dim],
            );
        } else {
            // 1. Quantize activation input to 8-bit for ternary GEMV
            let act_scale = quantize_activations_int8_with_range(
                &scratchpad.x_norm[..hidden_size],
                &mut scratchpad.x_int8[..hidden_size],
                self.q_proj.kernel_type().activation_quant_levels(),
            );

            // 1b. Precompute QLUT once into scratchpad.qlut_buf if using 1.60 bpw velurex encoding
            #[cfg(target_arch = "x86_64")]
            let avx512_table = matches!(self.q_proj.kernel_type(), crate::layer::TernaryKernelType::QuintritLutAVX512);
            #[cfg(not(target_arch = "x86_64"))]
            let avx512_table = false;
            let qlut_len = if avx512_table {
                #[cfg(target_arch = "x86_64")]
                {
                    quintrit_core::lut::build_activation_lut_wide_avx512_into(
                        &scratchpad.x_int8[..hidden_size],
                        hidden_size,
                        &mut scratchpad.qlut_buf,
                    )
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    0
                }
            } else if matches!(self.q_proj.kernel_type(), crate::layer::TernaryKernelType::QuintritLut) {
                quintrit_core::lut::build_activation_lut_wide_into(
                    &scratchpad.x_int8[..hidden_size],
                    hidden_size,
                    &mut scratchpad.act_split,
                    &mut scratchpad.qlut_buf,
                )
            } else {
                0
            };
            let qlut_ref = if qlut_len > 0 {
                Some(&scratchpad.qlut_buf[..qlut_len])
            } else {
                None
            };

            // 2. Project Q, K, V concurrently
            let num_threads = self.q_proj.num_threads();
            crate::layer::forward_linear_triple(
                &self.q_proj,
                &mut scratchpad.q[..q_dim],
                &self.k_proj,
                &mut scratchpad.k[..kv_dim],
                &self.v_proj,
                &mut scratchpad.v[..kv_dim],
                &scratchpad.x_int8[..hidden_size],
                act_scale,
                qlut_ref,
                num_threads,
            );
        }

        // 2b. Optional Q/K/V biases and per-head QK-Norm before RoPE
        apply_bias(&mut scratchpad.q[..q_dim], self.q_bias.as_deref());
        apply_bias(&mut scratchpad.k[..kv_dim], self.k_bias.as_deref());
        apply_bias(&mut scratchpad.v[..kv_dim], self.v_bias.as_deref());
        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            let hd = self.head_dim;
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            let use_k3_norm = crate::spacemit_k3::enabled();
            for h in 0..self.num_q_heads {
                let head = &mut scratchpad.q[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
            }
            for h in 0..self.num_kv_heads {
                let head = &mut scratchpad.k[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
            }
        }

        // 3. Apply RoPE rotary positional embeddings to Q and K
        apply_rope(
            &mut scratchpad.q[..q_dim],
            &mut scratchpad.k[..kv_dim],
            pos,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            &self.rope,
        );

        // 4. Append K and V into contiguous KV cache (FP16 precision)
        f32_to_f16_slice(&scratchpad.k[..kv_dim], &mut scratchpad.k_f16[..kv_dim]);
        f32_to_f16_slice(&scratchpad.v[..kv_dim], &mut scratchpad.v_f16[..kv_dim]);
        kv_cache.append(layer_idx, pos, &scratchpad.k_f16[..kv_dim], &scratchpad.v_f16[..kv_dim]);

        // 5. Compute Grouped-Query Attention (GQA) matching BitNet ggml_flash_attn_ext
        let seq_len = pos + 1;
        let scale_factor = self.scale_factor;

        self.attend_all_heads(layer_idx, seq_len, scale_factor, kv_cache, scratchpad);

        // 6. Sub-layer normalization (Sub-LN) or BitNet per-projection output norm_in
        let o_act_scale = if let Some(sub_norm_weights) = self.attn_sub_norm.as_ref().or(self.o_norm_in.as_ref()) {
            rms_norm(
                &scratchpad.attn_out[..q_dim],
                sub_norm_weights,
                self.rms_norm_eps,
                &mut scratchpad.attn_sub_buf[..q_dim],
            );
            quantize_activations_int8_with_range(
                &scratchpad.attn_sub_buf[..q_dim],
                &mut scratchpad.o_int8[..q_dim],
                self.o_proj.kernel_type().activation_quant_levels(),
            )
        } else {
            quantize_activations_int8_with_range(
                &scratchpad.attn_out[..q_dim],
                &mut scratchpad.o_int8[..q_dim],
                self.o_proj.kernel_type().activation_quant_levels(),
            )
        };

        // 7. Output projection: W_o * attn_normed -> writes into scratchpad.attn_out
        self.o_proj.forward(
            &scratchpad.o_int8[..q_dim],
            o_act_scale,
            &mut scratchpad.attn_out[..hidden_size],
        );
        apply_bias(&mut scratchpad.attn_out[..hidden_size], self.o_bias.as_deref());
    }


    /// Attention of every query head over the first `seq_len` cached positions; writes the heads side by side into `scratchpad.attn_out`
    /// (see [`attend_heads`]).
    fn attend_all_heads(&self, layer_idx: usize, seq_len: usize, scale: f32, kv_cache: &KVCache, scratchpad: &mut crate::scratchpad::InferenceScratchpad) {
        let q_dim = self.num_q_heads * self.head_dim;
        if let Some(window) = self.sliding_window
            && seq_len > window
        {
            let start = seq_len - window;
            attend_heads_window_f32(
                &scratchpad.q[..q_dim],
                kv_cache,
                layer_idx,
                self.gqa_ratio,
                self.head_dim,
                start..seq_len,
                scale,
                &mut scratchpad.attn_out[..q_dim],
            );
            return;
        }
        attend_heads(
            &HeadsLayout { head_dim: self.head_dim, gqa_ratio: self.gqa_ratio, f32_values: self.f32_values, layer: layer_idx, seq_len, scale },
            &scratchpad.q[..q_dim],
            &mut scratchpad.q_slice_f16[..q_dim],
            &mut scratchpad.head_out_f16[..q_dim],
            &mut scratchpad.head_acc[..q_dim],
            kv_cache,
            &mut scratchpad.attn_out[..q_dim],
            self.q_proj.num_threads(),
        );
    }

    /// Forward pass for block-scaled (`Q2_0`) projections: the inputs of the projections are quantized to `Q8_0`, as
    /// llama.cpp does before its `Q2_0 x Q8_0` dot products.
    fn forward_block_scaled(
        &self,
        layer_idx: usize,
        pos: usize,
        kv_cache: &mut KVCache,
        scratchpad: &mut crate::scratchpad::InferenceScratchpad,
    ) {
        let hidden_size = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let nb = hidden_size / 32;

        let qkv_in: &[f32] = if let Some(had) = &self.qkv_hadamard {
            had.apply_input(&scratchpad.x_norm[..hidden_size], &mut scratchpad.hadamard_buf[..hidden_size]);
            &scratchpad.hadamard_buf[..hidden_size]
        } else {
            &scratchpad.x_norm[..hidden_size]
        };

        #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
        let fused_qkv = crate::spacemit_k3::try_forward_f32_group(
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            &mut [&mut scratchpad.q[..q_dim], &mut scratchpad.k[..kv_dim], &mut scratchpad.v[..kv_dim]],
            qkv_in,
            &mut scratchpad.q8_qs[..hidden_size],
            &mut scratchpad.q8_d[..nb],
        );
        #[cfg(not(all(target_arch = "riscv64", feature = "spacemit-k3")))]
        let fused_qkv = false;
        if !fused_qkv {
            quantize_q8_0(qkv_in, &mut scratchpad.q8_qs[..hidden_size], &mut scratchpad.q8_d[..nb]);
            self.q_proj.forward_q8(&scratchpad.q8_qs[..hidden_size], &scratchpad.q8_d[..nb], &mut scratchpad.q[..q_dim]);
            self.k_proj.forward_q8(&scratchpad.q8_qs[..hidden_size], &scratchpad.q8_d[..nb], &mut scratchpad.k[..kv_dim]);
            self.v_proj.forward_q8(&scratchpad.q8_qs[..hidden_size], &scratchpad.q8_d[..nb], &mut scratchpad.v[..kv_dim]);
        }
        apply_bias(&mut scratchpad.q[..q_dim], self.q_bias.as_deref());
        apply_bias(&mut scratchpad.k[..kv_dim], self.k_bias.as_deref());
        apply_bias(&mut scratchpad.v[..kv_dim], self.v_bias.as_deref());

        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            let hd = self.head_dim;
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            let use_k3_norm = crate::spacemit_k3::enabled();
            for h in 0..self.num_q_heads {
                let head = &mut scratchpad.q[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
            }
            for h in 0..self.num_kv_heads {
                let head = &mut scratchpad.k[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
            }
        }

        apply_rope(
            &mut scratchpad.q[..q_dim],
            &mut scratchpad.k[..kv_dim],
            pos,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            &self.rope,
        );

        f32_to_f16_slice(&scratchpad.k[..kv_dim], &mut scratchpad.k_f16[..kv_dim]);
        f32_to_f16_slice(&scratchpad.v[..kv_dim], &mut scratchpad.v_f16[..kv_dim]);
        kv_cache.append(layer_idx, pos, &scratchpad.k_f16[..kv_dim], &scratchpad.v_f16[..kv_dim]);

        let seq_len = pos + 1;
        self.attend_all_heads(layer_idx, seq_len, self.scale_factor, kv_cache, scratchpad);

        let o_src = if let Some(sub_norm) = &self.attn_sub_norm {
            rms_norm(&scratchpad.attn_out[..q_dim], sub_norm, self.rms_norm_eps, &mut scratchpad.attn_sub_buf[..q_dim]);
            &scratchpad.attn_sub_buf[..q_dim]
        } else {
            &scratchpad.attn_out[..q_dim]
        };
        let o_in: &[f32] = if let Some(had) = &self.o_hadamard {
            had.apply_input(o_src, &mut scratchpad.hadamard_buf[..q_dim]);
            &scratchpad.hadamard_buf[..q_dim]
        } else {
            o_src
        };
        let nq = q_dim / 32;
        #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
        {
            if crate::spacemit_k3::enabled() {
                let mut a_sum = [0i16; 512];
                crate::spacemit_k3::quantize_q8_0_and_neg_sum(
                    o_in,
                    &mut scratchpad.q8_qs[..q_dim],
                    &mut a_sum[..nq],
                    &mut scratchpad.q8_d[..nq],
                );
                if crate::spacemit_k3::try_forward_q8_precomputed(
                    &self.o_proj,
                    &scratchpad.q8_qs[..q_dim],
                    &a_sum[..nq],
                    &scratchpad.q8_d[..nq],
                    &mut scratchpad.attn_out[..hidden_size],
                ) {
                    apply_bias(&mut scratchpad.attn_out[..hidden_size], self.o_bias.as_deref());
                    return;
                }
            } else {
                quantize_q8_0(o_in, &mut scratchpad.q8_qs[..q_dim], &mut scratchpad.q8_d[..nq]);
            }
        }
        #[cfg(not(all(target_arch = "riscv64", feature = "spacemit-k3")))]
        quantize_q8_0(o_in, &mut scratchpad.q8_qs[..q_dim], &mut scratchpad.q8_d[..nq]);
        self.o_proj.forward_q8(&scratchpad.q8_qs[..q_dim], &scratchpad.q8_d[..nq], &mut scratchpad.attn_out[..hidden_size]);
        apply_bias(&mut scratchpad.attn_out[..hidden_size], self.o_bias.as_deref());
    }

    /// Forward pass for mixed-precision or dense-quantized projections (`Q8_0`, `Q4_0`, `Q6_K`, `BF16`, `F16`, or
    /// mixed ternary + dense projections in one block).
    fn forward_mixed(
        &self,
        layer_idx: usize,
        pos: usize,
        kv_cache: &mut KVCache,
        scratchpad: &mut crate::scratchpad::InferenceScratchpad,
    ) {
        let hidden_size = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        self.q_proj.forward_f32(&scratchpad.x_norm[..hidden_size], &mut scratchpad.q[..q_dim]);
        self.k_proj.forward_f32(&scratchpad.x_norm[..hidden_size], &mut scratchpad.k[..kv_dim]);
        self.v_proj.forward_f32(&scratchpad.x_norm[..hidden_size], &mut scratchpad.v[..kv_dim]);
        apply_bias(&mut scratchpad.q[..q_dim], self.q_bias.as_deref());
        apply_bias(&mut scratchpad.k[..kv_dim], self.k_bias.as_deref());
        apply_bias(&mut scratchpad.v[..kv_dim], self.v_bias.as_deref());

        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            let hd = self.head_dim;
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            let use_k3_norm = crate::spacemit_k3::enabled();
            for h in 0..self.num_q_heads {
                let head = &mut scratchpad.q[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], qn, self.rms_norm_eps, head);
            }
            for h in 0..self.num_kv_heads {
                let head = &mut scratchpad.k[h * hd..(h + 1) * hd];
                scratchpad.head_acc[..hd].copy_from_slice(head);
                #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
                if use_k3_norm {
                    crate::spacemit_k3::rms_norm_fast(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
                    continue;
                }
                rms_norm(&scratchpad.head_acc[..hd], kn, self.rms_norm_eps, head);
            }
        }

        apply_rope(
            &mut scratchpad.q[..q_dim],
            &mut scratchpad.k[..kv_dim],
            pos,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            &self.rope,
        );

        f32_to_f16_slice(&scratchpad.k[..kv_dim], &mut scratchpad.k_f16[..kv_dim]);
        f32_to_f16_slice(&scratchpad.v[..kv_dim], &mut scratchpad.v_f16[..kv_dim]);
        kv_cache.append(layer_idx, pos, &scratchpad.k_f16[..kv_dim], &scratchpad.v_f16[..kv_dim]);

        let seq_len = pos + 1;
        self.attend_all_heads(layer_idx, seq_len, self.scale_factor, kv_cache, scratchpad);

        if let Some(sub_norm) = &self.attn_sub_norm {
            rms_norm(&scratchpad.attn_out[..q_dim], sub_norm, self.rms_norm_eps, &mut scratchpad.attn_sub_buf[..q_dim]);
        } else {
            scratchpad.attn_sub_buf[..q_dim].copy_from_slice(&scratchpad.attn_out[..q_dim]);
        }
        self.o_proj.forward_f32(&scratchpad.attn_sub_buf[..q_dim], &mut scratchpad.attn_out[..hidden_size]);
        apply_bias(&mut scratchpad.attn_out[..hidden_size], self.o_bias.as_deref());
    }

    /// [`AttentionBlock::forward_with_scratchpad`] for the `tokens` normalized hidden states in `s.x_norm`, which stand
    /// at the positions `pos0..`; writes the attention outputs to `s.attn_out`. The projections run on all tokens at
    /// once, the keys and values of the whole chunk are appended to the cache, and then every head of every token
    /// attends to the positions up to its own, so every result is that of the single-token pass.
    pub(crate) fn forward_batch(
        &self,
        layer_idx: usize,
        pos0: usize,
        tokens: usize,
        kv_cache: &mut KVCache,
        s: &mut crate::batch::BatchScratch,
        threads: usize,
    ) {
        use rayon::prelude::*;
        let h = self.hidden_size;
        let hd = self.head_dim;
        let q_dim = self.num_q_heads * hd;
        let kv_dim = self.num_kv_heads * hd;
        let eps = self.rms_norm_eps;
        let block_scaled = self.q_proj.is_block_scaled();
        let pool = quintrit_core::threading::get_thread_pool(threads);

        // 1. Quantize the inputs and project Q, K and V.
        let has_qkv_norm_in = self.q_norm_in.is_some() || self.k_norm_in.is_some() || self.v_norm_in.is_some();
        if has_qkv_norm_in && !block_scaled {
            let q_levels = self.q_proj.kernel_type().activation_quant_levels();
            let k_levels = self.k_proj.kernel_type().activation_quant_levels();
            let v_levels = self.v_proj.kernel_type().activation_quant_levels();
            let q_norm = self.q_norm_in.as_deref();
            let k_norm = self.k_norm_in.as_deref();
            let v_norm = self.v_norm_in.as_deref();
            let acts_q = &mut s.acts[..tokens * h];
            let (acts_k, acts_v) = s.acts_extra[..tokens * h * 2].split_at_mut(tokens * h);
            let scales_q = &mut s.act_scales[..tokens];
            let (scales_k, scales_v) = s.act_scales_extra[..tokens * 2].split_at_mut(tokens);
            let x_norm = &s.x_norm[..tokens * h];
            // Normalize and quantize Q, K and V inputs in a single parallel region.
            pool.install(|| {
                s.norm_tmp[..tokens * h]
                    .par_chunks_mut(h)
                    .zip(x_norm.par_chunks(h))
                    .zip(acts_q.par_chunks_mut(h))
                    .zip(acts_k.par_chunks_mut(h))
                    .zip(acts_v.par_chunks_mut(h))
                    .zip(scales_q.par_iter_mut())
                    .zip(scales_k.par_iter_mut())
                    .zip(scales_v.par_iter_mut())
                    .for_each(|(((((((tmp, x), qq), qk), qv), sq), sk), sv)| {
                        if let Some(w) = q_norm {
                            rms_norm(x, w, eps, tmp);
                            *sq = quantize_activations_int8_with_range(tmp, qq, q_levels);
                        } else {
                            *sq = quantize_activations_int8_with_range(x, qq, q_levels);
                        }
                        if let Some(w) = k_norm {
                            rms_norm(x, w, eps, tmp);
                            *sk = quantize_activations_int8_with_range(tmp, qk, k_levels);
                        } else {
                            *sk = quantize_activations_int8_with_range(x, qk, k_levels);
                        }
                        if let Some(w) = v_norm {
                            rms_norm(x, w, eps, tmp);
                            *sv = quantize_activations_int8_with_range(tmp, qv, v_levels);
                        } else {
                            *sv = quantize_activations_int8_with_range(x, qv, v_levels);
                        }
                    });
            });
            let outs: &mut [&mut [f32]] =
                &mut [&mut s.q[..tokens * q_dim], &mut s.k[..tokens * kv_dim], &mut s.v[..tokens * kv_dim]];
            let acts_arr: [&[i8]; 3] = [&*acts_q, &*acts_k, &*acts_v];
            let scales_arr: [&[f32]; 3] = [&*scales_q, &*scales_k, &*scales_v];
            crate::layer::forward_batch_int8_multi(
                &[&self.q_proj, &self.k_proj, &self.v_proj],
                outs,
                &acts_arr,
                &scales_arr,
                tokens,
                threads,
            );
        } else {
            let levels = if block_scaled { 0.0 } else { self.q_proj.kernel_type().activation_quant_levels() };
            let qkv_had = self.qkv_hadamard.as_ref();
            pool.install(|| {
                if block_scaled {
                    if let Some(had) = qkv_had {
                        s.x_norm[..tokens * h]
                            .par_chunks(h)
                            .zip(s.had_tmp[..tokens * h].par_chunks_mut(h))
                            .zip(s.acts.par_chunks_mut(h))
                            .zip(s.block_scales.par_chunks_mut(h / 32))
                            .for_each(|(((x, tmp), qs), d)| {
                                had.apply_input(x, tmp);
                                quantize_q8_0(tmp, qs, d);
                            });
                    } else {
                        s.x_norm[..tokens * h]
                            .par_chunks(h)
                            .zip(s.acts.par_chunks_mut(h))
                            .zip(s.block_scales.par_chunks_mut(h / 32))
                            .for_each(|((x, qs), d)| quantize_q8_0(x, qs, d));
                    }
                } else {
                    s.x_norm[..tokens * h]
                        .par_chunks(h)
                        .zip(s.acts.par_chunks_mut(h))
                        .zip(s.act_scales.par_iter_mut())
                        .for_each(|((x, q), scale)| *scale = quantize_activations_int8_with_range(x, q, levels));
                }
            });
            {
                let outs: &mut [&mut [f32]] =
                    &mut [&mut s.q[..tokens * q_dim], &mut s.k[..tokens * kv_dim], &mut s.v[..tokens * kv_dim]];
                let layers = [&self.q_proj, &self.k_proj, &self.v_proj];
                if block_scaled {
                    crate::layer::forward_batch_q8(&layers, outs, &s.acts, &s.block_scales, tokens, threads);
                } else {
                    crate::layer::forward_batch_int8(&layers, outs, &s.acts, &s.act_scales[..tokens], tokens, threads);
                }
            }
        }

        // 2. Optional Q/K/V biases, per-head norms, RoPE and direct parallel write of K/V FP16 into KV cache.
        let norms = self.q_norm.as_ref().zip(self.k_norm.as_ref());
        let (qb, kb, vb) = (self.q_bias.as_deref(), self.k_bias.as_deref(), self.v_bias.as_deref());
        let (k_dst_base, v_dst_base, kv_stride) = kv_cache.raw_layer_kv_mut(layer_idx);
        let k_dst_addr = k_dst_base as usize;
        let v_dst_addr = v_dst_base as usize;
        pool.install(|| {
            s.q[..tokens * q_dim]
                .par_chunks_mut(q_dim)
                .zip(s.k.par_chunks_mut(kv_dim))
                .zip(s.v.par_chunks_mut(kv_dim))
                .zip(s.head_acc.par_chunks_mut(q_dim))
                .zip(s.q_f16.par_chunks_mut(q_dim))
                .enumerate()
                .for_each(|(t, ((((q, k), v), tmp), q16))| {
                    apply_bias(q, qb);
                    apply_bias(k, kb);
                    apply_bias(v, vb);
                    if let Some((qn, kn)) = norms {
                        for (head, weights) in
                            q.chunks_exact_mut(hd).map(|q| (q, qn)).chain(k.chunks_exact_mut(hd).map(|k| (k, kn)))
                        {
                            tmp[..hd].copy_from_slice(head);
                            rms_norm(&tmp[..hd], weights, eps, head);
                        }
                    }
                    apply_rope(q, k, pos0 + t, self.num_q_heads, self.num_kv_heads, hd, &self.rope);
                    // SAFETY: each token `t` owns a disjoint row at `(pos0 + t) * kv_stride` inside `kv_cache`.
                    unsafe {
                        let k_out = std::slice::from_raw_parts_mut((k_dst_addr as *mut u16).add((pos0 + t) * kv_stride), kv_dim);
                        let v_out = std::slice::from_raw_parts_mut((v_dst_addr as *mut u16).add((pos0 + t) * kv_stride), kv_dim);
                        f32_to_f16_slice(k, k_out);
                        f32_to_f16_slice(v, v_out);
                    }
                    if self.f32_values || !fast_cpu_attention() || hd > 256 || hd % 32 != 0 {
                        f32_to_f16_slice(q, q16);
                    }
                });
        });
        if tokens > 0 {
            kv_cache.mark_position(pos0 + tokens - 1);
        }

        // 3. Attention: every head of every token on its own lanes.
        let layout = HeadsLayout {
            head_dim: hd,
            gqa_ratio: self.gqa_ratio,
            f32_values: self.f32_values,
            layer: layer_idx,
            seq_len: 0,
            scale: self.scale_factor,
        };
        let n = tokens * q_dim;
        if let Some(window) = self.sliding_window
            && pos0 + tokens > window
        {
            pool.install(|| {
                s.heads[..n]
                    .par_chunks_mut(q_dim)
                    .zip(s.q[..n].par_chunks(q_dim))
                    .enumerate()
                    .for_each(|(t, (out, q))| {
                        let end = pos0 + t + 1;
                        let start = end.saturating_sub(window);
                        attend_heads_window_f32(q, kv_cache, layer_idx, self.gqa_ratio, hd, start..end, self.scale_factor, out);
                    });
            });
        } else {
            pool.install(|| {
                attend_tokens(
                    &layout,
                    self.num_q_heads,
                    pos0,
                    &s.q[..n],
                    &s.q_f16[..n],
                    &mut s.vkq_f16[..n],
                    &mut s.head_acc[..n],
                    &mut s.heads[..n],
                    kv_cache,
                );
            });
        }

        // 4. Sub-layer norm and the output projection.
        let o_levels = if block_scaled { 0.0 } else { self.o_proj.kernel_type().activation_quant_levels() };
        let o_had = self.o_hadamard.as_ref();
        pool.install(|| {
            let o_in = s.heads[..tokens * q_dim].par_chunks(q_dim).zip(s.attn_sub.par_chunks_mut(q_dim));
            let o_in = o_in.map(|(heads, sub)| -> &[f32] {
                match self.attn_sub_norm.as_ref().or(self.o_norm_in.as_ref()) {
                    Some(weights) => {
                        rms_norm(heads, weights, eps, sub);
                        sub
                    }
                    None => heads,
                }
            });
            if block_scaled {
                if let Some(had) = o_had {
                    o_in.zip(s.had_tmp[..tokens * q_dim].par_chunks_mut(q_dim))
                        .zip(s.acts.par_chunks_mut(q_dim))
                        .zip(s.block_scales.par_chunks_mut(q_dim / 32))
                        .for_each(|(((x, tmp), qs), d)| {
                            had.apply_input(x, tmp);
                            quantize_q8_0(tmp, qs, d);
                        });
                } else {
                    o_in.zip(s.acts.par_chunks_mut(q_dim))
                        .zip(s.block_scales.par_chunks_mut(q_dim / 32))
                        .for_each(|((x, qs), d)| quantize_q8_0(x, qs, d));
                }
            } else {
                o_in.zip(s.acts.par_chunks_mut(q_dim))
                    .zip(s.act_scales.par_iter_mut())
                    .for_each(|((x, q), scale)| *scale = quantize_activations_int8_with_range(x, q, o_levels));
            }
        });
        let outs: &mut [&mut [f32]] = &mut [&mut s.attn_out[..tokens * h]];
        if block_scaled {
            crate::layer::forward_batch_q8(&[&self.o_proj], outs, &s.acts, &s.block_scales, tokens, threads);
        } else {
            crate::layer::forward_batch_int8(&[&self.o_proj], outs, &s.acts, &s.act_scales[..tokens], tokens, threads);
        }
        if let Some(ob) = self.o_bias.as_deref() {
            pool.install(|| {
                s.attn_out[..tokens * h].par_chunks_mut(h).for_each(|row| apply_bias(row, Some(ob)));
            });
        }
    }

    /// Computes and writes only K and V into `kv_cache` (skipping Q, attention, O projection, and FFN).
    /// Used for the final layer of prompt tokens during `PoolingType::Last` embedding extraction.
    pub(crate) fn forward_batch_kv_only(
        &self,
        layer_idx: usize,
        pos0: usize,
        tokens: usize,
        kv_cache: &mut KVCache,
        s: &mut crate::batch::BatchScratch,
        threads: usize,
    ) {
        use rayon::prelude::*;
        let h = self.hidden_size;
        let hd = self.head_dim;
        let kv_dim = self.num_kv_heads * hd;
        let eps = self.rms_norm_eps;
        let block_scaled = self.k_proj.is_block_scaled();
        let pool = quintrit_core::threading::get_thread_pool(threads);

        let has_kv_norm_in = self.k_norm_in.is_some() || self.v_norm_in.is_some();
        if has_kv_norm_in && !block_scaled {
            let k_levels = self.k_proj.kernel_type().activation_quant_levels();
            let v_levels = self.v_proj.kernel_type().activation_quant_levels();
            let k_norm = self.k_norm_in.as_deref();
            let v_norm = self.v_norm_in.as_deref();
            let acts_k = &mut s.acts[..tokens * h];
            let acts_v = &mut s.acts_extra[..tokens * h];
            let scales_k = &mut s.act_scales[..tokens];
            let scales_v = &mut s.act_scales_extra[..tokens];
            let x_norm = &s.x_norm[..tokens * h];
            pool.install(|| {
                s.norm_tmp[..tokens * h]
                    .par_chunks_mut(h)
                    .zip(x_norm.par_chunks(h))
                    .zip(acts_k.par_chunks_mut(h))
                    .zip(acts_v.par_chunks_mut(h))
                    .zip(scales_k.par_iter_mut())
                    .zip(scales_v.par_iter_mut())
                    .for_each(|(((((tmp, x), qk), qv), sk), sv)| {
                        if let Some(w) = k_norm {
                            rms_norm(x, w, eps, tmp);
                            *sk = quantize_activations_int8_with_range(tmp, qk, k_levels);
                        } else {
                            *sk = quantize_activations_int8_with_range(x, qk, k_levels);
                        }
                        if let Some(w) = v_norm {
                            rms_norm(x, w, eps, tmp);
                            *sv = quantize_activations_int8_with_range(tmp, qv, v_levels);
                        } else {
                            *sv = quantize_activations_int8_with_range(x, qv, v_levels);
                        }
                    });
            });
            let outs: &mut [&mut [f32]] = &mut [&mut s.k[..tokens * kv_dim], &mut s.v[..tokens * kv_dim]];
            let acts_arr: [&[i8]; 2] = [&*acts_k, &*acts_v];
            let scales_arr: [&[f32]; 2] = [&*scales_k, &*scales_v];
            crate::layer::forward_batch_int8_multi(
                &[&self.k_proj, &self.v_proj],
                outs,
                &acts_arr,
                &scales_arr,
                tokens,
                threads,
            );
        } else {
            let levels = if block_scaled { 0.0 } else { self.k_proj.kernel_type().activation_quant_levels() };
            pool.install(|| {
                let acts = s.x_norm[..tokens * h].par_chunks(h).zip(s.acts.par_chunks_mut(h));
                if block_scaled {
                    acts.zip(s.block_scales.par_chunks_mut(h / 32)).for_each(|((x, qs), d)| quantize_q8_0(x, qs, d));
                } else {
                    acts.zip(s.act_scales.par_iter_mut())
                        .for_each(|((x, q), scale)| *scale = quantize_activations_int8_with_range(x, q, levels));
                }
            });
            let outs: &mut [&mut [f32]] = &mut [&mut s.k[..tokens * kv_dim], &mut s.v[..tokens * kv_dim]];
            let layers = [&self.k_proj, &self.v_proj];
            if block_scaled {
                crate::layer::forward_batch_q8(&layers, outs, &s.acts, &s.block_scales, tokens, threads);
            } else {
                crate::layer::forward_batch_int8(&layers, outs, &s.acts, &s.act_scales[..tokens], tokens, threads);
            }
        }

        let kn = self.k_norm.as_deref();
        let (kb, vb) = (self.k_bias.as_deref(), self.v_bias.as_deref());
        let (k_dst_base, v_dst_base, kv_stride) = kv_cache.raw_layer_kv_mut(layer_idx);
        let k_dst_addr = k_dst_base as usize;
        let v_dst_addr = v_dst_base as usize;
        pool.install(|| {
            s.k[..tokens * kv_dim]
                .par_chunks_mut(kv_dim)
                .zip(s.v.par_chunks_mut(kv_dim))
                .zip(s.head_acc.par_chunks_mut(kv_dim.max(hd)))
                .enumerate()
                .for_each(|(t, ((k, v), tmp))| {
                    apply_bias(k, kb);
                    apply_bias(v, vb);
                    if let Some(weights) = kn {
                        for head in k.chunks_exact_mut(hd) {
                            tmp[..hd].copy_from_slice(head);
                            rms_norm(&tmp[..hd], weights, eps, head);
                        }
                    }
                    apply_rope(&mut [], k, pos0 + t, 0, self.num_kv_heads, hd, &self.rope);
                    unsafe {
                        let k_out = std::slice::from_raw_parts_mut((k_dst_addr as *mut u16).add((pos0 + t) * kv_stride), kv_dim);
                        let v_out = std::slice::from_raw_parts_mut((v_dst_addr as *mut u16).add((pos0 + t) * kv_stride), kv_dim);
                        f32_to_f16_slice(k, k_out);
                        f32_to_f16_slice(v, v_out);
                    }
                });
        });
        if tokens > 0 {
            kv_cache.mark_position(pos0 + tokens - 1);
        }
    }

    /// Total memory footprint of all attention weight matrices in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
    }

    /// Number of query heads.
    pub fn num_q_heads(&self) -> usize {
        self.num_q_heads
    }

    /// Number of key/value heads.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Per-head dimension.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Accessor for Query projection layer.
    pub fn q_proj(&self) -> &LinearLayer {
        &self.q_proj
    }

    /// Accessor for Key projection layer.
    pub fn k_proj(&self) -> &LinearLayer {
        &self.k_proj
    }

    /// Accessor for Value projection layer.
    pub fn v_proj(&self) -> &LinearLayer {
        &self.v_proj
    }

    /// Accessor for Output projection layer.
    pub fn o_proj(&self) -> &LinearLayer {
        &self.o_proj
    }
}

/// Adds an optional 1D bias vector elementwise to `dst`.
#[inline]
fn apply_bias(dst: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (y, &bi) in dst.iter_mut().zip(b.iter()) {
            *y += bi;
        }
    }
}

/// The attention heads of a token run on the worker pool once `heads x cached positions` reaches this value; below it the fork-join costs more than the
/// serial loop. The serial loop is about eight times slower per position on the Neoverse-N2 than on the Zen 4 EPYC, while the fork costs about the same
/// (15 to 20 us), so the break-even differs: measured with `benches/attention_threshold.rs` (both value numerics, 4 and 8 threads, 8 to 32 heads) it
/// is at 8 to 24 positions of a 20-head layer on the N2 and at 100 to 200 on the EPYC. The values are set a little above the lower end of those ranges.
#[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
pub const PARALLEL_ATTENTION_MIN_WORK: usize = 256;
/// See the AArch64 value.
#[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
pub const PARALLEL_ATTENTION_MIN_WORK: usize = 2048;
/// What [`attend_heads`] needs to know about the heads of one attention layer and the position.
#[derive(Debug, Clone, Copy)]
pub struct HeadsLayout {
    /// Values per head.
    pub head_dim: usize,
    /// Query heads per key/value head.
    pub gqa_ratio: usize,
    /// llama.cpp arithmetic (F32 value accumulator) instead of bitnet.cpp's (F16).
    pub f32_values: bool,
    /// Layer slot in the KV cache.
    pub layer: usize,
    /// Number of cached positions to attend to (the position of the token plus one).
    pub seq_len: usize,
    /// Score scale, `1 / sqrt(head_dim)` unless the model says otherwise.
    pub scale: f32,
}

/// Attention of all query heads of one layer for the newest token: `q` holds the heads side by side (`n_heads * head_dim` values), `out` receives
/// the heads in the same layout. `q16`, `vkq16` and `acc` are scratch lanes of the same length (one `head_dim` lane per head).
///
/// The heads are independent (each reads the shared KV cache and writes only its own lanes), so on a pool of more than one thread they run in
/// parallel once `heads x positions` reaches [`PARALLEL_ATTENTION_MIN_WORK`]; the result does not depend on the thread count.
#[allow(clippy::too_many_arguments)]
pub fn attend_heads(
    layout: &HeadsLayout,
    q: &[f32],
    q16: &mut [u16],
    vkq16: &mut [u16],
    acc: &mut [f32],
    kv_cache: &KVCache,
    out: &mut [f32],
    threads: usize,
) {
    let heads = q.len() / layout.head_dim;
    let parallel = threads > 1 && heads > 1 && heads * layout.seq_len >= PARALLEL_ATTENTION_MIN_WORK;
    attend_heads_with(layout, q, q16, vkq16, acc, kv_cache, out, threads, parallel);
}

/// [`attend_head`] for every head of every token of a chunk of the batched prompt pass, in parallel on the current
/// pool. `q`, `q16` and `out` hold `heads * head_dim` values per token, one token after the other, and `vkq16` and
/// `acc` are scratch lanes of the same length; token `t` stands at position `pos0 + t` and attends to the positions up
/// to its own (`layout.seq_len` is not used).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_tokens(
    layout: &HeadsLayout,
    heads: usize,
    pos0: usize,
    q: &[f32],
    q16: &[u16],
    vkq16: &mut [u16],
    acc: &mut [f32],
    out: &mut [f32],
    kv_cache: &KVCache,
) {
    use rayon::prelude::*;
    let hd = layout.head_dim;
    // Fast path for bitnet.cpp F16 attention when head_dim is a multiple of 32 and fits in the stack buffer.
    // Groups 4 query heads sharing the same KV head (e.g. GQA=4 on Gemma3-270M, or 2x2 token+head tiles on Qwen3-0.6B)
    // so every K[p]/V[p] vector is loaded and converted from FP16 once per 4 queries. Results are bit-identical.
    if !layout.f32_values && hd > 0 && hd <= 256 && hd % 32 == 0 {
        let gqa = layout.gqa_ratio;
        let kv_heads = heads / gqa;
        let tokens = out.len() / (heads * hd);
        #[cfg(target_arch = "x86_64")]
        if fast_cpu_attention()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
            && hd <= 128
            && gqa % 4 == 0
            && tokens >= 2
        {
            let tok_pairs = tokens.div_ceil(2);
            let groups_per_pair = kv_heads * (gqa / 4);
            let total_groups = tok_pairs * groups_per_pair;
            let q16_ptr = q16.as_ptr() as usize;
            let q_ptr = q.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let vkq_ptr = vkq16.as_mut_ptr() as usize;
            let acc_ptr = acc.as_mut_ptr() as usize;
            (0..total_groups).into_par_iter().for_each(|g| {
                let tp = g / groups_per_pair;
                let rem = g % groups_per_pair;
                let kv_h = rem / (gqa / 4);
                let sub = rem % (gqa / 4);
                let h0 = kv_h * gqa + sub * 4;
                let t0 = tp * 2;
                let base0 = (t0 * heads + h0) * hd;
                unsafe {
                    if t0 + 1 < tokens {
                        let base1 = ((t0 + 1) * heads + h0) * hd;
                        let q_a = std::slice::from_raw_parts((q16_ptr as *const u16).add(base0), 4 * hd);
                        let q_b = std::slice::from_raw_parts((q16_ptr as *const u16).add(base1), 4 * hd);
                        let o_a = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base0), 4 * hd);
                        let o_b = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base1), 4 * hd);
                        let mut q_buf = [[0.0f32; 256]; 8];
                        for j in 0..4 {
                            preconvert_q_f16(&q_a[j * hd..(j + 1) * hd], &mut q_buf[j][..hd]);
                            preconvert_q_f16(&q_b[j * hd..(j + 1) * hd], &mut q_buf[j + 4][..hd]);
                        }
                        let q32: [&[f32]; 8] = core::array::from_fn(|j| &q_buf[j][..hd]);
                        let mut acc_f32 = [[0.0f32; 256]; 8];
                        let mut m = [f32::NEG_INFINITY; 8];
                        let mut s = [0.0f32; 8];
                        let len0 = pos0 + t0 + 1;
                        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layout.layer, kv_h);
                        attend_range_f16_8_fast_f32_avx512(
                            q32, k_base, v_base, stride, 0..len0, layout.scale, &mut acc_f32, &mut m, &mut s,
                        );
                        // Single trailing position `len0` applies only to token `t0 + 1` (queries 4..8).
                        let k_ptr = k_base.add(len0 * stride);
                        let v_ptr = v_base.add(len0 * stride);
                        for j in 4..8 {
                            let score = dot_f32_f16_exact_avx2(q32[j].as_ptr(), k_ptr, hd) * layout.scale;
                            let m_old = m[j];
                            let mut ms = 1.0f32;
                            let mut vs = 1.0f32;
                            if score > m[j] {
                                m[j] = score;
                                ms = (m_old - m[j]).exp();
                                for v in acc_f32[j][..hd].iter_mut() {
                                    *v *= ms;
                                }
                            } else {
                                vs = (score - m[j]).exp();
                            }
                            for i in 0..hd {
                                acc_f32[j][i] += crate::ops::f16_to_f32(*v_ptr.add(i)) * vs;
                            }
                            s[j] = s[j].mul_add(ms, vs);
                        }
                        for j in 0..4 {
                            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
                            for (o, &v) in o_a[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                                *o = v * s_inv;
                            }
                            let s_inv_b = if s[j + 4] == 0.0 { 0.0 } else { 1.0 / s[j + 4] };
                            for (o, &v) in o_b[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j + 4][..hd].iter()) {
                                *o = v * s_inv_b;
                            }
                        }
                    } else {
                        let q0 = std::slice::from_raw_parts((q16_ptr as *const u16).add(base0), 4 * hd);
                        let qf = std::slice::from_raw_parts((q_ptr as *const f32).add(base0), 4 * hd);
                        let o0 = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base0), 4 * hd);
                        let v0 = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(base0), 4 * hd);
                        let a0 = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(base0), 4 * hd);
                        attend_heads_f16_4_same_len(q0, qf, kv_cache, layout.layer, kv_h, pos0 + t0 + 1, hd, layout.scale, v0, a0, o0);
                    }
                }
            });
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if fast_cpu_attention()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
            && hd <= 128
            && gqa % 2 == 0
            && tokens >= 4
        {
            let tok_quads = tokens.div_ceil(4);
            let groups_per_quad = kv_heads * (gqa / 2);
            let total_groups = tok_quads * groups_per_quad;
            let q16_ptr = q16.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let vkq_ptr = vkq16.as_mut_ptr() as usize;
            let acc_ptr = acc.as_mut_ptr() as usize;
            (0..total_groups).into_par_iter().for_each(|g| {
                let tq = g / groups_per_quad;
                let rem = g % groups_per_quad;
                let kv_h = rem / (gqa / 2);
                let sub = rem % (gqa / 2);
                let h0 = kv_h * gqa + sub * 2;
                let t0 = tq * 4;
                unsafe {
                    if t0 + 3 < tokens {
                        let mut q_buf = [[0.0f32; 256]; 8];
                        for ti in 0..4 {
                            let b = ((t0 + ti) * heads + h0) * hd;
                            let q_t = std::slice::from_raw_parts((q16_ptr as *const u16).add(b), 2 * hd);
                            preconvert_q_f16(&q_t[0..hd], &mut q_buf[ti * 2][..hd]);
                            preconvert_q_f16(&q_t[hd..2 * hd], &mut q_buf[ti * 2 + 1][..hd]);
                        }
                        let q32: [&[f32]; 8] = core::array::from_fn(|j| &q_buf[j][..hd]);
                        let mut acc_f32 = [[0.0f32; 256]; 8];
                        let mut m = [f32::NEG_INFINITY; 8];
                        let mut s = [0.0f32; 8];
                        let len0 = pos0 + t0 + 1;
                        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layout.layer, kv_h);
                        attend_range_f16_8_fast_f32_avx512(
                            q32, k_base, v_base, stride, 0..len0, layout.scale, &mut acc_f32, &mut m, &mut s,
                        );
                        // Triangular tail of 1..3 positions for tokens `t0+1 .. t0+3`.
                        for ti in 1..4 {
                            for p in len0..len0 + ti {
                                let k_ptr = k_base.add(p * stride);
                                let v_ptr = v_base.add(p * stride);
                                for hh in 0..2 {
                                    let j = ti * 2 + hh;
                                    let score = dot_f32_f16_exact_avx2(q32[j].as_ptr(), k_ptr, hd) * layout.scale;
                                    let m_old = m[j];
                                    let mut ms = 1.0f32;
                                    let mut vs = 1.0f32;
                                    if score > m[j] {
                                        m[j] = score;
                                        ms = (m_old - m[j]).exp();
                                        for v in acc_f32[j][..hd].iter_mut() {
                                            *v *= ms;
                                        }
                                    } else {
                                        vs = (score - m[j]).exp();
                                    }
                                    for i in 0..hd {
                                        acc_f32[j][i] += crate::ops::f16_to_f32(*v_ptr.add(i)) * vs;
                                    }
                                    s[j] = s[j].mul_add(ms, vs);
                                }
                            }
                        }
                        for ti in 0..4 {
                            let b = ((t0 + ti) * heads + h0) * hd;
                            let o_t = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b), 2 * hd);
                            for hh in 0..2 {
                                let j = ti * 2 + hh;
                                let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
                                for (o, &v) in o_t[hh * hd..(hh + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                                    *o = v * s_inv;
                                }
                            }
                        }
                    } else {
                        for ti in 0..(tokens - t0) {
                            let b = ((t0 + ti) * heads + h0) * hd;
                            let q_t = std::slice::from_raw_parts((q16_ptr as *const u16).add(b), 2 * hd);
                            let o_t = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b), 2 * hd);
                            let v_t = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(b), 2 * hd);
                            let a_t = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(b), 2 * hd);
                            for hh in 0..2 {
                                attend_head_f16_fast(
                                    &q_t[hh * hd..(hh + 1) * hd], kv_cache, layout.layer, kv_h, pos0 + t0 + ti + 1,
                                    layout.scale, &mut v_t[hh * hd..(hh + 1) * hd], &mut a_t[hh * hd..(hh + 1) * hd],
                                    &mut o_t[hh * hd..(hh + 1) * hd],
                                );
                            }
                        }
                    }
                }
            });
            return;
        }
        if gqa % 4 == 0 {
            let groups_per_tok = kv_heads * (gqa / 4);
            let total_groups = tokens * groups_per_tok;
            let q16_ptr = q16.as_ptr() as usize;
            let q_ptr = q.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let vkq_ptr = vkq16.as_mut_ptr() as usize;
            let acc_ptr = acc.as_mut_ptr() as usize;
            (0..total_groups).into_par_iter().for_each(|g| {
                let t = g / groups_per_tok;
                let rem = g % groups_per_tok;
                let kv_h = rem / (gqa / 4);
                let sub = rem % (gqa / 4);
                let h0 = kv_h * gqa + sub * 4;
                let base = (t * heads + h0) * hd;
                // SAFETY: each group `g` owns a disjoint contiguous `[4 * hd]` slice of `out`, `vkq16`, and `acc`.
                unsafe {
                    let q0 = std::slice::from_raw_parts((q16_ptr as *const u16).add(base), 4 * hd);
                    let qf = std::slice::from_raw_parts((q_ptr as *const f32).add(base), 4 * hd);
                    let o0 = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base), 4 * hd);
                    let v0 = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(base), 4 * hd);
                    let a0 = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(base), 4 * hd);
                    attend_heads_f16_4_same_len(
                        q0,
                        qf,
                        kv_cache,
                        layout.layer,
                        kv_h,
                        pos0 + t + 1,
                        hd,
                        layout.scale,
                        v0,
                        a0,
                        o0,
                    );
                }
            });
            return;
        }
        if gqa % 2 == 0 {
            let tok_pairs = tokens.div_ceil(2);
            let groups_per_pair = kv_heads * (gqa / 2);
            let total_groups = tok_pairs * groups_per_pair;
            let q16_ptr = q16.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let vkq_ptr = vkq16.as_mut_ptr() as usize;
            let acc_ptr = acc.as_mut_ptr() as usize;
            (0..total_groups).into_par_iter().for_each(|g| {
                let tp = g / groups_per_pair;
                let rem = g % groups_per_pair;
                let kv_h = rem / (gqa / 2);
                let sub = rem % (gqa / 2);
                let h0 = kv_h * gqa + sub * 2;
                let t0 = tp * 2;
                let base0 = (t0 * heads + h0) * hd;
                if t0 + 1 < tokens {
                    let base1 = ((t0 + 1) * heads + h0) * hd;
                    let len0 = pos0 + t0 + 1;
                    let len1 = pos0 + t0 + 2;
                    let n_kv0 = kv_cache.max_seq_len().min(len0.next_multiple_of(KV_PADDING).max(KV_PADDING));
                    let n_kv1 = kv_cache.max_seq_len().min(len1.next_multiple_of(KV_PADDING).max(KV_PADDING));
                    // SAFETY: disjoint `(t0, h0..h0+2)` and `(t0+1, h0..h0+2)` slices.
                    unsafe {
                        let q_a = std::slice::from_raw_parts((q16_ptr as *const u16).add(base0), 2 * hd);
                        let q_b = std::slice::from_raw_parts((q16_ptr as *const u16).add(base1), 2 * hd);
                        let o_a = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base0), 2 * hd);
                        let o_b = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base1), 2 * hd);
                        let v_a = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(base0), 2 * hd);
                        let v_b = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(base1), 2 * hd);
                        let a_a = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(base0), 2 * hd);
                        let a_b = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(base1), 2 * hd);
                        if n_kv0 == n_kv1 {
                            attend_heads_f16_2x2(
                                q_a, q_b, kv_cache, layout.layer, kv_h, len0, n_kv0, hd, layout.scale, v_a, v_b, a_a, a_b, o_a, o_b,
                            );
                        } else {
                            for j in 0..2 {
                                attend_head_f16_fast(
                                    &q_a[j * hd..(j + 1) * hd], kv_cache, layout.layer, kv_h, len0, layout.scale,
                                    &mut v_a[j * hd..(j + 1) * hd], &mut a_a[j * hd..(j + 1) * hd], &mut o_a[j * hd..(j + 1) * hd],
                                );
                                attend_head_f16_fast(
                                    &q_b[j * hd..(j + 1) * hd], kv_cache, layout.layer, kv_h, len1, layout.scale,
                                    &mut v_b[j * hd..(j + 1) * hd], &mut a_b[j * hd..(j + 1) * hd], &mut o_b[j * hd..(j + 1) * hd],
                                );
                            }
                        }
                    }
                } else {
                    unsafe {
                        let q_a = std::slice::from_raw_parts((q16_ptr as *const u16).add(base0), 2 * hd);
                        let o_a = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base0), 2 * hd);
                        let v_a = std::slice::from_raw_parts_mut((vkq_ptr as *mut u16).add(base0), 2 * hd);
                        let a_a = std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(base0), 2 * hd);
                        for j in 0..2 {
                            attend_head_f16_fast(
                                &q_a[j * hd..(j + 1) * hd], kv_cache, layout.layer, kv_h, pos0 + t0 + 1, layout.scale,
                                &mut v_a[j * hd..(j + 1) * hd], &mut a_a[j * hd..(j + 1) * hd], &mut o_a[j * hd..(j + 1) * hd],
                            );
                        }
                    }
                }
            });
            return;
        }
    }
    out.par_chunks_mut(hd)
        .zip(vkq16.par_chunks_mut(hd))
        .zip(acc.par_chunks_mut(hd))
        .zip(q.par_chunks(hd))
        .zip(q16.par_chunks(hd))
        .enumerate()
        .for_each(|(i, ((((out, vkq), acc), q), q16))| {
            let (t, head) = (i / heads, i % heads);
            attend_head(
                q16,
                q,
                kv_cache,
                layout.layer,
                head / layout.gqa_ratio,
                pos0 + t + 1,
                layout.scale,
                vkq,
                acc,
                out,
                layout.f32_values,
            );
        });
}

/// [`attend_heads`] with the serial/parallel choice made by the caller (the benchmark that sets the threshold forces both).
#[allow(clippy::too_many_arguments)]
pub fn attend_heads_with(
    layout: &HeadsLayout,
    q: &[f32],
    q16: &mut [u16],
    vkq16: &mut [u16],
    acc: &mut [f32],
    kv_cache: &KVCache,
    out: &mut [f32],
    threads: usize,
    parallel: bool,
) {
    use rayon::prelude::*;
    let hd = layout.head_dim;
    #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
    if parallel && crate::spacemit_k3::enabled() {
        if !(layout.f32_values && hd == 128 && layout.gqa_ratio == 4) {
            f32_to_f16_slice(q, q16);
        }
        crate::spacemit_k3::attend_heads_on_pool(layout, q16, q, kv_cache, vkq16, acc, out, threads);
        return;
    }
    f32_to_f16_slice(q, q16);
    let q16 = &*q16;
    let one_head = |h: usize, vkq16: &mut [u16], acc: &mut [f32], out: &mut [f32]| {
        attend_head(
            &q16[h * hd..(h + 1) * hd],
            &q[h * hd..(h + 1) * hd],
            kv_cache,
            layout.layer,
            h / layout.gqa_ratio,
            layout.seq_len,
            layout.scale,
            vkq16,
            acc,
            out,
            layout.f32_values,
        );
    };
    let vkq = vkq16.chunks_mut(hd);
    let acc = acc.chunks_mut(hd);
    let out = out.chunks_mut(hd);
    if parallel {
        let (vkq, acc, out): (Vec<_>, Vec<_>, Vec<_>) = (vkq.collect(), acc.collect(), out.collect());
        quintrit_core::threading::get_thread_pool(threads).install(|| {
            vkq.into_par_iter().zip(acc).zip(out).enumerate().for_each(|(h, ((vkq16, acc), out))| one_head(h, vkq16, acc, out));
        });
    } else {
        for (h, ((vkq16, acc), out)) in vkq.zip(acc).zip(out).enumerate() {
            one_head(h, vkq16, acc, out);
        }
    }
}

/// F32-accumulator attention of all query heads over an arbitrary cached position range `range` (e.g., sliding window).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_heads_window_f32(
    q: &[f32],
    kv_cache: &KVCache,
    layer: usize,
    gqa_ratio: usize,
    head_dim: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    out: &mut [f32],
) {
    let heads = q.len() / head_dim;
    for h in 0..heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        let (_m, s_sum) = attend_range_f32(qh, kv_cache, layer, h / gqa_ratio, range.clone(), scale, oh);
        if s_sum > 0.0 {
            let inv = 1.0 / s_sum;
            for v in oh.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Number of worker threads of the reference runtime whose split-KV attention reduction [`attend_head`] reproduces
/// (the parity references are captured with `-t 4`).
pub const REFERENCE_ATTENTION_THREADS: usize = 4;
/// The reference runtime pads the number of KV cells it attends to (`n_kv`) to a multiple of this.
pub const KV_PADDING: usize = 256;
/// From this padded KV length on the reference splits the KV axis between its threads.
pub const SPLIT_KV_MIN_LEN: usize = 512;

/// Online softmax over the cached positions `range` of one head with an FP32 value accumulator, identical to
/// upstream llama.cpp's `ggml_compute_forward_flash_attn_ext_f16_one_chunk`: the scores are
/// `ggml_vec_dot_f16_f32(K, Q)` with the query in F32, the values are accumulated with `ggml_vec_scale_f32` and
/// `ggml_vec_mad_f16_f32`. Returns `(M, S)`; the accumulator is left in `vkq32`. Inlined into both versions of
/// [`attend_head`].
#[inline(always)]
fn attend_range_f32(
    q_f32: &[f32],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq32: &mut [f32],
) -> (f32, f32) {
    let mut s_sum: f32 = 0.0;
    let mut max_score = f32::NEG_INFINITY;
    vkq32.fill(0.0);
    for p in range {
        let k_past = kv_cache.get_key(layer, p, kv_head);
        let score = ggml_vec_dot_f16_f32(k_past, q_f32) * scale;

        let m_old = max_score;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if score > max_score {
            max_score = score;
            ms = (m_old - max_score).exp();
            for v in vkq32.iter_mut() {
                *v *= ms;
            }
        } else {
            vs = (score - max_score).exp();
        }
        ggml_vec_mad_f16_f32(vkq32, kv_cache.get_val(layer, p, kv_head), vs);
        s_sum = s_sum.mul_add(ms, vs);
    }
    (max_score, s_sum)
}

/// Online softmax over the cached positions `range` of one head with an FP16 value accumulator, identical to ggml's
/// `ggml_compute_forward_flash_attn_ext_f16_one_chunk`. Returns `(M, S)`; the accumulator is left in `vkq16`. Inlined
/// into both versions of [`attend_head`].
#[inline(always)]
fn attend_range(
    q_f16: &[u16],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [u16],
) -> (f32, f32) {
    let mut s_sum: f32 = 0.0;
    let mut max_score = f32::NEG_INFINITY;
    vkq16.fill(0);
    for p in range {
        let k_past = kv_cache.get_key(layer, p, kv_head);
        let score = ggml_vec_dot_f16(q_f16, k_past) * scale;

        let m_old = max_score;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if score > max_score {
            max_score = score;
            ms = (m_old - max_score).exp();
            ggml_vec_scale_f16(vkq16, ms);
        } else {
            vs = (score - max_score).exp();
        }
        ggml_vec_mad_f16(vkq16, kv_cache.get_val(layer, p, kv_head), vs);
        // `S = S*ms + vs` is contracted into an FMA in the reference build.
        s_sum = s_sum.mul_add(ms, vs);
    }
    (max_score, s_sum)
}

multiversion! {
    /// Attention of one query head (already converted to FP16) over the first `seq_len` cached positions, written to
    /// `out` (`head_dim` values).
    ///
    /// It reproduces the reference runtime's flash attention bit for bit, including the KV padding: while the padded KV
    /// length is below [`SPLIT_KV_MIN_LEN`] one online softmax runs over all positions; from there on the padded KV axis
    /// is split into [`REFERENCE_ATTENTION_THREADS`] equal chunks with separate FP16 accumulators whose partial results
    /// are combined in chunk order (`ggml_flash_attn_ext_reduce_partials`). The result does not depend on this runtime's
    /// own thread count.
    ///
    /// `q_f16` is the query rounded to FP16 (bitnet.cpp converts it before the dot products), `q_f32` the query itself
    /// (llama.cpp keeps it in FP32); `f32_values` selects the llama.cpp arithmetic.
    ///
    /// The whole function is compiled twice (module `dispatch`): the scalar parts of the online softmax run with
    /// fused multiply-adds on x86-64 CPUs that have them, whatever flags the crate was built with.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_head(
        q_f16: &[u16],
        q_f32: &[f32],
        kv_cache: &KVCache,
        layer: usize,
        kv_head: usize,
        seq_len: usize,
        scale: f32,
        vkq16: &mut [u16],
        acc: &mut [f32],
        out: &mut [f32],
        f32_values: bool,
    ) {
        let n_kv = kv_cache.max_seq_len().min(seq_len.next_multiple_of(KV_PADDING).max(KV_PADDING));
        if f32_values {
            attend_head_f32(q_f32, kv_cache, layer, kv_head, seq_len, scale, n_kv, acc, out);
            return;
        }
        if n_kv < SPLIT_KV_MIN_LEN {
            let (_, s_sum) = attend_range(q_f16, kv_cache, layer, kv_head, 0..seq_len, scale, vkq16);
            let s_inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
            for (o, &v) in out.iter_mut().zip(vkq16.iter()) {
                *o = H::to_f32(v) * s_inv;
            }
            return;
        }

        let chunk = n_kv.div_ceil(REFERENCE_ATTENTION_THREADS);
        let mut m_final = f32::NEG_INFINITY;
        let mut s_final = 0.0f32;
        acc.fill(0.0);
        for c in 0..REFERENCE_ATTENTION_THREADS {
            let start = c * chunk;
            let end = (start + chunk).min(n_kv).min(seq_len);
            if start >= end {
                continue; // a chunk of masked cells only: S = 0, skipped by the reduction
            }
            let (m_chunk, s_chunk) = attend_range(q_f16, kv_cache, layer, kv_head, start..end, scale, vkq16);
            if s_chunk == 0.0 {
                continue;
            }
            let m_new = m_final.max(m_chunk);
            let scale_old = (m_final - m_new).exp();
            let scale_new = (m_chunk - m_new).exp();
            for (a, &v) in acc.iter_mut().zip(vkq16.iter()) {
                // `VKQ_final*scale_old + VKQ_chunk*scale_new`, contracted into one FMA.
                *a = a.mul_add(scale_old, H::to_f32(v) * scale_new);
            }
            s_final = s_final.mul_add(scale_old, s_chunk * scale_new);
            m_final = m_new;
        }
        if s_final != 0.0 {
            let s_inv = 1.0 / s_final;
            for (o, &a) in out.iter_mut().zip(acc.iter()) {
                *o = a * s_inv;
            }
        } else {
            out.copy_from_slice(acc);
        }
    }
}

/// [`attend_head`] with FP32 value accumulators (upstream llama.cpp). `out` doubles as the per-chunk accumulator.
/// Inlined into both versions of [`attend_head`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attend_head_f32(
    q_f32: &[f32],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    seq_len: usize,
    scale: f32,
    n_kv: usize,
    acc: &mut [f32],
    out: &mut [f32],
) {
    if n_kv < SPLIT_KV_MIN_LEN {
        let (_, s_sum) = attend_range_f32(q_f32, kv_cache, layer, kv_head, 0..seq_len, scale, out);
        let s_inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
        for o in out.iter_mut() {
            *o *= s_inv;
        }
        return;
    }
    let chunk = n_kv.div_ceil(REFERENCE_ATTENTION_THREADS);
    let mut m_final = f32::NEG_INFINITY;
    let mut s_final = 0.0f32;
    acc.fill(0.0);
    for c in 0..REFERENCE_ATTENTION_THREADS {
        let start = c * chunk;
        let end = (start + chunk).min(n_kv).min(seq_len);
        if start >= end {
            continue;
        }
        let (m_chunk, s_chunk) = attend_range_f32(q_f32, kv_cache, layer, kv_head, start..end, scale, out);
        if s_chunk == 0.0 {
            continue;
        }
        let m_new = m_final.max(m_chunk);
        let scale_old = (m_final - m_new).exp();
        let scale_new = (m_chunk - m_new).exp();
        for (a, &v) in acc.iter_mut().zip(out.iter()) {
            *a = a.mul_add(scale_old, v * scale_new);
        }
        s_final = s_final.mul_add(scale_old, s_chunk * scale_new);
        m_final = m_new;
    }
    if s_final != 0.0 {
        let s_inv = 1.0 / s_final;
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = a * s_inv;
        }
    } else {
        out.copy_from_slice(acc);
    }
}

/// Converts `q_f16` (length `hd <= 256`, multiple of 32) into `q_buf` once, using exact `f16_to_f32` semantics.
#[inline(always)]
fn preconvert_q_f16(q_f16: &[u16], q_buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
            unsafe {
                let n = q_f16.len();
                let mut i = 0;
                while i < n {
                    let v = std::arch::x86_64::_mm256_cvtph_ps(
                        std::arch::x86_64::_mm_loadu_si128(q_f16.as_ptr().add(i) as *const std::arch::x86_64::__m128i),
                    );
                    std::arch::x86_64::_mm256_storeu_ps(q_buf.as_mut_ptr().add(i), v);
                    i += 8;
                }
            }
            return;
        }
    }
    for (dst, &src) in q_buf.iter_mut().zip(q_f16.iter()) {
        *dst = crate::ops::f16_to_f32(src);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
unsafe fn dot_f32_f16_exact_avx512(q: *const f32, k: *const u16, hd: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        // Lanes 0..8 match AVX2 sum0/sum1, lanes 8..16 match AVX2 sum2/sum3 (exact reduction order).
        let mut s01 = _mm512_setzero_ps();
        let mut s23 = _mm512_setzero_ps();
        let mut i = 0;
        while i < hd {
            let k01 = _mm512_cvtph_ps(_mm256_loadu_si256(k.add(i) as *const __m256i));
            let k23 = _mm512_cvtph_ps(_mm256_loadu_si256(k.add(i + 16) as *const __m256i));
            s01 = _mm512_fmadd_ps(_mm512_loadu_ps(q.add(i)), k01, s01);
            s23 = _mm512_fmadd_ps(_mm512_loadu_ps(q.add(i + 16)), k23, s23);
            i += 32;
        }
        let red0 = _mm256_add_ps(_mm512_castps512_ps256(s01), _mm512_castps512_ps256(s23));
        let red1 = _mm256_add_ps(_mm512_extractf32x8_ps::<1>(s01), _mm512_extractf32x8_ps::<1>(s23));
        let red = _mm256_add_ps(red0, red1);
        let t0 = _mm_add_ps(_mm256_castps256_ps128(red), _mm256_extractf128_ps(red, 1));
        let t1 = _mm_hadd_ps(t0, t0);
        _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
unsafe fn scale_f16_exact_avx512(y: *mut u16, hd: usize, v: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vx = _mm512_set1_ps(v);
        let mut i = 0;
        while i < hd {
            let a = _mm512_cvtph_ps(_mm256_loadu_si256(y.add(i) as *const __m256i));
            _mm256_storeu_si256(y.add(i) as *mut __m256i, _mm512_cvtps_ph::<0>(_mm512_mul_ps(a, vx)));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
unsafe fn mad_f16_exact_avx512(y: *mut u16, x: *const u16, hd: usize, v: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vx = _mm512_set1_ps(v);
        let mut i = 0;
        while i < hd {
            let ax = _mm512_cvtph_ps(_mm256_loadu_si256(x.add(i) as *const __m256i));
            let ay = _mm512_cvtph_ps(_mm256_loadu_si256(y.add(i) as *const __m256i));
            _mm256_storeu_si256(y.add(i) as *mut __m256i, _mm512_cvtps_ph::<0>(_mm512_fmadd_ps(ax, vx, ay)));
            i += 16;
        }
    }
}

/// Fast-mode (`QUINTRIT_FAST_ATTN=1`) vectorized 4-query AVX-512 attention using FP32 accumulators
/// and a branchless block-level `expf` polynomial (`ggml`-style 2^x).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_avx512(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [&mut [u16]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let hd = vkq16[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let yp = [vkq16[0].as_mut_ptr(), vkq16[1].as_mut_ptr(), vkq16[2].as_mut_ptr(), vkq16[3].as_mut_ptr()];
    let mut m_l = *m;
    let mut s_l = *s;
    const BLK: usize = 32;
    let mut scores = [[0.0f32; BLK]; 4];
    let mut p0 = range.start;
    unsafe {
        while p0 < range.end {
            let cnt = (range.end - p0).min(BLK);
            // 1. Branchless Q*K^T over block of `cnt` keys (16 F16 values converted per instruction).
            for bi in 0..cnt {
                let k_ptr = k_base.add((p0 + bi) * stride);
                let mut s01 = [_mm512_setzero_ps(); 4];
                let mut s23 = [_mm512_setzero_ps(); 4];
                let mut i = 0;
                while i < hd {
                    let k01 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
                    let k23 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i + 16) as *const __m256i));
                    for j in 0..4 {
                        s01[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i)), k01, s01[j]);
                        s23[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i + 16)), k23, s23[j]);
                    }
                    i += 32;
                }
                for j in 0..4 {
                    let r0 = _mm256_add_ps(_mm512_castps512_ps256(s01[j]), _mm512_castps512_ps256(s23[j]));
                    let r1 = _mm256_add_ps(_mm512_extractf32x8_ps::<1>(s01[j]), _mm512_extractf32x8_ps::<1>(s23[j]));
                    let red = _mm256_add_ps(r0, r1);
                    let t0 = _mm_add_ps(_mm256_castps256_ps128(red), _mm256_extractf128_ps(red, 1));
                    let t1 = _mm_hadd_ps(t0, t0);
                    scores[j][bi] = _mm_cvtss_f32(_mm_hadd_ps(t1, t1)) * scale;
                }
            }
            // 2. Exact online softmax + 512-bit V accumulation over block.
            for bi in 0..cnt {
                let mut vs = [1.0f32; 4];
                for j in 0..4 {
                    let score = scores[j][bi];
                    let m_old = m_l[j];
                    let mut ms = 1.0f32;
                    if score > m_l[j] {
                        m_l[j] = score;
                        ms = (m_old - m_l[j]).exp();
                        scale_f16_exact_avx512(yp[j], hd, ms);
                    } else {
                        vs[j] = (score - m_l[j]).exp();
                    }
                    s_l[j] = s_l[j].mul_add(ms, vs[j]);
                }
                let v_ptr = v_base.add((p0 + bi) * stride);
                let vx = [_mm512_set1_ps(vs[0]), _mm512_set1_ps(vs[1]), _mm512_set1_ps(vs[2]), _mm512_set1_ps(vs[3])];
                let mut i = 0;
                while i < hd {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
                    for j in 0..4 {
                        let y0 = _mm512_cvtph_ps(_mm256_loadu_si256(yp[j].add(i) as *const __m256i));
                        _mm256_storeu_si256(yp[j].add(i) as *mut __m256i, _mm512_cvtps_ph::<0>(_mm512_fmadd_ps(v0, vx[j], y0)));
                    }
                    i += 16;
                }
            }
            p0 += cnt;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Fast-mode (`QUINTRIT_FAST_ATTN=1`) vectorized 4-query AVX-512 attention using FP32 accumulators
/// and a branchless 16-wide 7th-order `expf` polynomial (`BLK = 64`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_fast_f32_avx512(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    acc_f32: &mut [[f32; 256]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let hd = q_f32[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let mut m_l = *m;
    let mut s_l = *s;
    const BLK: usize = 32;
    let mut scores = [[0.0f32; BLK]; 4];
    let mut p_w = [[0.0f32; BLK]; 4];
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm512_set1_ps(std::f32::consts::LN_2);
    let c0 = _mm512_set1_ps(1.0);
    let c1 = _mm512_set1_ps(1.0);
    let c2 = _mm512_set1_ps(0.5);
    let c3 = _mm512_set1_ps(1.0 / 6.0);
    let c4 = _mm512_set1_ps(1.0 / 24.0);
    let c5 = _mm512_set1_ps(1.0 / 120.0);
    let c6 = _mm512_set1_ps(1.0 / 720.0);
    let c7 = _mm512_set1_ps(1.0 / 5040.0);
    let lo_clamp = _mm512_set1_ps(-88.0);
    let bias = _mm512_set1_epi32(127);

    let mut p0 = range.start;
    unsafe {
        while p0 < range.end {
            let cnt = (range.end - p0).min(BLK);
            for bi in 0..cnt {
                let k_ptr = k_base.add((p0 + bi) * stride);
                let mut s01 = [_mm512_setzero_ps(); 4];
                let mut s23 = [_mm512_setzero_ps(); 4];
                let mut i = 0;
                while i < hd {
                    let k01 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
                    let k23 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i + 16) as *const __m256i));
                    for j in 0..4 {
                        s01[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i)), k01, s01[j]);
                        s23[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i + 16)), k23, s23[j]);
                    }
                    i += 32;
                }
                for j in 0..4 {
                    scores[j][bi] = _mm512_reduce_add_ps(_mm512_add_ps(s01[j], s23[j])) * scale;
                }
            }
            for j in 0..4 {
                let mut bmax = m_l[j];
                for bi in 0..cnt {
                    if scores[j][bi] > bmax {
                        bmax = scores[j][bi];
                    }
                }
                if bmax > m_l[j] {
                    let ms = (m_l[j] - bmax).exp();
                    let vms = _mm512_set1_ps(ms);
                    let yp = acc_f32[j].as_mut_ptr();
                    let mut i = 0;
                    while i < hd {
                        _mm512_storeu_ps(yp.add(i), _mm512_mul_ps(_mm512_loadu_ps(yp.add(i)), vms));
                        i += 16;
                    }
                    s_l[j] *= ms;
                    m_l[j] = bmax;
                }
                let vm = _mm512_set1_ps(m_l[j]);
                let mut bi = 0;
                while bi + 16 <= cnt {
                    let x = _mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(scores[j].as_ptr().add(bi)), vm), lo_clamp);
                    let fx = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, log2e));
                    let r = _mm512_fnmadd_ps(fx, ln2, x);
                    let mut poly = _mm512_fmadd_ps(c7, r, c6);
                    poly = _mm512_fmadd_ps(poly, r, c5);
                    poly = _mm512_fmadd_ps(poly, r, c4);
                    poly = _mm512_fmadd_ps(poly, r, c3);
                    poly = _mm512_fmadd_ps(poly, r, c2);
                    poly = _mm512_fmadd_ps(poly, r, c1);
                    poly = _mm512_fmadd_ps(poly, r, c0);
                    let emm0 = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvtps_epi32(fx), bias));
                    let e = _mm512_mul_ps(poly, _mm512_castsi512_ps(emm0));
                    _mm512_storeu_ps(p_w[j].as_mut_ptr().add(bi), e);
                    bi += 16;
                }
                while bi < cnt {
                    p_w[j][bi] = (scores[j][bi] - m_l[j]).exp();
                    bi += 1;
                }
                let mut bs = 0.0f32;
                for bi in 0..cnt {
                    bs += p_w[j][bi];
                }
                s_l[j] += bs;
            }
            for bi in 0..cnt {
                let v_ptr = v_base.add((p0 + bi) * stride);
                let vx = [
                    _mm512_set1_ps(p_w[0][bi]),
                    _mm512_set1_ps(p_w[1][bi]),
                    _mm512_set1_ps(p_w[2][bi]),
                    _mm512_set1_ps(p_w[3][bi]),
                ];
                let mut i = 0;
                while i < hd {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
                    for j in 0..4 {
                        let yp = acc_f32[j].as_mut_ptr().add(i);
                        _mm512_storeu_ps(yp, _mm512_fmadd_ps(v0, vx[j], _mm512_loadu_ps(yp)));
                    }
                    i += 16;
                }
            }
            p0 += cnt;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Fast-mode (`QUINTRIT_FAST_ATTN=1`) 8-query AVX-512 attention (`Q_TILE = 8`, `BLK = 64`):
/// loads and converts each `K[p]` and `V[p]` vector once for all 8 queries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_8_fast_f32_avx512(
    q_f32: [&[f32]; 8],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    acc_f32: &mut [[f32; 256]; 8],
    m: &mut [f32; 8],
    s: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let hd = q_f32[0].len();
    let qp: [*const f32; 8] = core::array::from_fn(|j| q_f32[j].as_ptr());
    let mut m_l = *m;
    let mut s_l = *s;
    const BLK: usize = 64;
    let mut scores = [[0.0f32; BLK]; 8];
    let mut p_w = [[0.0f32; BLK]; 8];
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm512_set1_ps(std::f32::consts::LN_2);
    let c0 = _mm512_set1_ps(1.0);
    let c1 = _mm512_set1_ps(1.0);
    let c2 = _mm512_set1_ps(0.5);
    let c3 = _mm512_set1_ps(1.0 / 6.0);
    let c4 = _mm512_set1_ps(1.0 / 24.0);
    let c5 = _mm512_set1_ps(1.0 / 120.0);
    let c6 = _mm512_set1_ps(1.0 / 720.0);
    let c7 = _mm512_set1_ps(1.0 / 5040.0);
    let lo_clamp = _mm512_set1_ps(-88.0);
    let bias = _mm512_set1_epi32(127);

    let mut p0 = range.start;
    unsafe {
        while p0 < range.end {
            let cnt = (range.end - p0).min(BLK);
            for bi in 0..cnt {
                let k_ptr = k_base.add((p0 + bi) * stride);
                let mut s01 = [_mm512_setzero_ps(); 8];
                let mut s23 = [_mm512_setzero_ps(); 8];
                let mut i = 0;
                while i < hd {
                    let k01 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i) as *const __m256i));
                    let k23 = _mm512_cvtph_ps(_mm256_loadu_si256(k_ptr.add(i + 16) as *const __m256i));
                    for j in 0..8 {
                        s01[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i)), k01, s01[j]);
                        s23[j] = _mm512_fmadd_ps(_mm512_loadu_ps(qp[j].add(i + 16)), k23, s23[j]);
                    }
                    i += 32;
                }
                for j in 0..8 {
                    scores[j][bi] = _mm512_reduce_add_ps(_mm512_add_ps(s01[j], s23[j])) * scale;
                }
            }
            for j in 0..8 {
                let mut bmax = m_l[j];
                for bi in 0..cnt {
                    if scores[j][bi] > bmax {
                        bmax = scores[j][bi];
                    }
                }
                if bmax > m_l[j] {
                    let ms = (m_l[j] - bmax).exp();
                    let vms = _mm512_set1_ps(ms);
                    let yp = acc_f32[j].as_mut_ptr();
                    let mut i = 0;
                    while i < hd {
                        _mm512_storeu_ps(yp.add(i), _mm512_mul_ps(_mm512_loadu_ps(yp.add(i)), vms));
                        i += 16;
                    }
                    s_l[j] *= ms;
                    m_l[j] = bmax;
                }
                let vm = _mm512_set1_ps(m_l[j]);
                let mut bi = 0;
                while bi + 16 <= cnt {
                    let x = _mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(scores[j].as_ptr().add(bi)), vm), lo_clamp);
                    let fx = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, log2e));
                    let r = _mm512_fnmadd_ps(fx, ln2, x);
                    let mut poly = _mm512_fmadd_ps(c7, r, c6);
                    poly = _mm512_fmadd_ps(poly, r, c5);
                    poly = _mm512_fmadd_ps(poly, r, c4);
                    poly = _mm512_fmadd_ps(poly, r, c3);
                    poly = _mm512_fmadd_ps(poly, r, c2);
                    poly = _mm512_fmadd_ps(poly, r, c1);
                    poly = _mm512_fmadd_ps(poly, r, c0);
                    let emm0 = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvtps_epi32(fx), bias));
                    let e = _mm512_mul_ps(poly, _mm512_castsi512_ps(emm0));
                    _mm512_storeu_ps(p_w[j].as_mut_ptr().add(bi), e);
                    bi += 16;
                }
                while bi < cnt {
                    p_w[j][bi] = (scores[j][bi] - m_l[j]).exp();
                    bi += 1;
                }
                let mut bs = 0.0f32;
                for bi in 0..cnt {
                    bs += p_w[j][bi];
                }
                s_l[j] += bs;
            }
            for bi in 0..cnt {
                let v_ptr = v_base.add((p0 + bi) * stride);
                let vx: [__m512; 8] = core::array::from_fn(|j| _mm512_set1_ps(p_w[j][bi]));
                let mut i = 0;
                while i < hd {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_ptr.add(i) as *const __m256i));
                    for j in 0..8 {
                        let yp = acc_f32[j].as_mut_ptr().add(i);
                        _mm512_storeu_ps(yp, _mm512_fmadd_ps(v0, vx[j], _mm512_loadu_ps(yp)));
                    }
                    i += 16;
                }
            }
            p0 += cnt;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Fast-mode (`QUINTRIT_FAST_ATTN=1`) vectorized 4-query F32-accumulator attention for AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_fast_f32_neon(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    acc_f32: &mut [[f32; 256]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let hd = q_f32[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let mut m_l = *m;
    let mut s_l = *s;
    const BLK: usize = 64;
    let mut scores = [[0.0f32; BLK]; 4];
    let mut p_w = [[0.0f32; BLK]; 4];
    let zero = vdupq_n_f32(0.0);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2 = vdupq_n_f32(std::f32::consts::LN_2);
    let c0 = vdupq_n_f32(1.0);
    let c1 = vdupq_n_f32(1.0);
    let c2 = vdupq_n_f32(0.5);
    let c3 = vdupq_n_f32(1.0 / 6.0);
    let c4 = vdupq_n_f32(1.0 / 24.0);
    let c5 = vdupq_n_f32(1.0 / 120.0);
    let c6 = vdupq_n_f32(1.0 / 720.0);
    let c7 = vdupq_n_f32(1.0 / 5040.0);
    let lo_clamp = vdupq_n_f32(-88.0);
    let bias = vdupq_n_s32(127);

    let mut p0 = range.start;
    unsafe {
        while p0 < range.end {
            let cnt = (range.end - p0).min(BLK);
            for bi in 0..cnt {
                let k_ptr = k_base.add((p0 + bi) * stride);
                let mut sl = [zero; 4];
                let mut sh = [zero; 4];
                let mut i = 0;
                while i < hd {
                    let (kl, kh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(i)));
                    for j in 0..4 {
                        sl[j] = vfmaq_f32(sl[j], vld1q_f32(qp[j].add(i)), kl);
                        sh[j] = vfmaq_f32(sh[j], vld1q_f32(qp[j].add(i + 4)), kh);
                    }
                    i += 8;
                }
                for j in 0..4 {
                    scores[j][bi] = vaddvq_f32(vaddq_f32(sl[j], sh[j])) * scale;
                }
            }
            for j in 0..4 {
                let mut bmax = m_l[j];
                for bi in 0..cnt {
                    if scores[j][bi] > bmax {
                        bmax = scores[j][bi];
                    }
                }
                if bmax > m_l[j] {
                    let ms = (m_l[j] - bmax).exp();
                    let vms = vdupq_n_f32(ms);
                    let yp = acc_f32[j].as_mut_ptr();
                    let mut i = 0;
                    while i < hd {
                        vst1q_f32(yp.add(i), vmulq_f32(vld1q_f32(yp.add(i)), vms));
                        i += 4;
                    }
                    s_l[j] *= ms;
                    m_l[j] = bmax;
                }
                let vm = vdupq_n_f32(m_l[j]);
                let mut bi = 0;
                while bi + 4 <= cnt {
                    let x = vmaxq_f32(vsubq_f32(vld1q_f32(scores[j].as_ptr().add(bi)), vm), lo_clamp);
                    let fx = vrndnq_f32(vmulq_f32(x, log2e));
                    let r = vfmsq_f32(x, fx, ln2);
                    let mut poly = vfmaq_f32(c6, c7, r);
                    poly = vfmaq_f32(c5, poly, r);
                    poly = vfmaq_f32(c4, poly, r);
                    poly = vfmaq_f32(c3, poly, r);
                    poly = vfmaq_f32(c2, poly, r);
                    poly = vfmaq_f32(c1, poly, r);
                    poly = vfmaq_f32(c0, poly, r);
                    let emm0 = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx), bias));
                    let e = vmulq_f32(poly, vreinterpretq_f32_s32(emm0));
                    vst1q_f32(p_w[j].as_mut_ptr().add(bi), e);
                    bi += 4;
                }
                while bi < cnt {
                    p_w[j][bi] = (scores[j][bi] - m_l[j]).exp();
                    bi += 1;
                }
                let mut bs = 0.0f32;
                for bi in 0..cnt {
                    bs += p_w[j][bi];
                }
                s_l[j] += bs;
            }
            for bi in 0..cnt {
                let v_ptr = v_base.add((p0 + bi) * stride);
                let vx = [
                    vdupq_n_f32(p_w[0][bi]),
                    vdupq_n_f32(p_w[1][bi]),
                    vdupq_n_f32(p_w[2][bi]),
                    vdupq_n_f32(p_w[3][bi]),
                ];
                let mut i = 0;
                while i < hd {
                    let (vl, vh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(v_ptr.add(i)));
                    for j in 0..4 {
                        let yp = acc_f32[j].as_mut_ptr().add(i);
                        vst1q_f32(yp, vfmaq_f32(vld1q_f32(yp), vl, vx[j]));
                        vst1q_f32(yp.add(4), vfmaq_f32(vld1q_f32(yp.add(4)), vh, vx[j]));
                    }
                    i += 8;
                }
            }
            p0 += cnt;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Fast-mode (`QUINTRIT_FAST_ATTN=1`) vectorized 4-query F32-accumulator attention using fast `exp`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_fast_f32_avx2(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    acc_f32: &mut [[f32; 256]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let hd = q_f32[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let mut m_l = *m;
    let mut s_l = *s;
    const BLK: usize = 32;
    let mut scores = [[0.0f32; BLK]; 4];
    let mut p_w = [[0.0f32; BLK]; 4];
    // Fast AVX2 expf approximation (range-reduced polynomial, max err < 1e-6).
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let c0 = _mm256_set1_ps(1.0);
    let c1 = _mm256_set1_ps(1.0);
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let lo_clamp = _mm256_set1_ps(-88.0);
    let bias = _mm256_set1_epi32(127);

    let mut p0 = range.start;
    unsafe {
        while p0 < range.end {
            let cnt = (range.end - p0).min(BLK);
            for bi in 0..cnt {
                let k_ptr = k_base.add((p0 + bi) * stride);
                let mut sum0 = [_mm256_setzero_ps(); 4];
                let mut sum1 = [_mm256_setzero_ps(); 4];
                let mut i = 0;
                while i < hd {
                    let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
                    let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 8) as *const __m128i));
                    for j in 0..4 {
                        sum0[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i)), k0, sum0[j]);
                        sum1[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i + 8)), k1, sum1[j]);
                    }
                    i += 16;
                }
                for j in 0..4 {
                    let red = _mm256_add_ps(sum0[j], sum1[j]);
                    let t0 = _mm_add_ps(_mm256_castps256_ps128(red), _mm256_extractf128_ps(red, 1));
                    let t1 = _mm_hadd_ps(t0, t0);
                    scores[j][bi] = _mm_cvtss_f32(_mm_hadd_ps(t1, t1)) * scale;
                }
            }
            for j in 0..4 {
                let mut bmax = m_l[j];
                for bi in 0..cnt {
                    if scores[j][bi] > bmax {
                        bmax = scores[j][bi];
                    }
                }
                if bmax > m_l[j] {
                    let ms = (m_l[j] - bmax).exp();
                    let vms = _mm256_set1_ps(ms);
                    let yp = acc_f32[j].as_mut_ptr();
                    let mut i = 0;
                    while i < hd {
                        _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(_mm256_loadu_ps(yp.add(i)), vms));
                        i += 8;
                    }
                    s_l[j] *= ms;
                    m_l[j] = bmax;
                }
                // Vectorized exp(score - m_l[j]) in groups of 8.
                let vm = _mm256_set1_ps(m_l[j]);
                let mut bi = 0;
                while bi < cnt {
                    let x = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(scores[j].as_ptr().add(bi)), vm), lo_clamp);
                    let fx = _mm256_round_ps::<8>(_mm256_mul_ps(x, log2e)); // round to nearest
                    let r = _mm256_fnmadd_ps(fx, ln2, x);
                    let mut poly = _mm256_fmadd_ps(c5, r, c4);
                    poly = _mm256_fmadd_ps(poly, r, c3);
                    poly = _mm256_fmadd_ps(poly, r, c2);
                    poly = _mm256_fmadd_ps(poly, r, c1);
                    poly = _mm256_fmadd_ps(poly, r, c0);
                    let emm0 = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(fx), bias));
                    let e = _mm256_mul_ps(poly, _mm256_castsi256_ps(emm0));
                    _mm256_storeu_ps(p_w[j].as_mut_ptr().add(bi), e);
                    bi += 8;
                }
                let mut bs = 0.0f32;
                for bi in 0..cnt {
                    bs += p_w[j][bi];
                }
                s_l[j] += bs;
            }
            for bi in 0..cnt {
                let v_ptr = v_base.add((p0 + bi) * stride);
                let vx = [
                    _mm256_set1_ps(p_w[0][bi]),
                    _mm256_set1_ps(p_w[1][bi]),
                    _mm256_set1_ps(p_w[2][bi]),
                    _mm256_set1_ps(p_w[3][bi]),
                ];
                let mut i = 0;
                while i < hd {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_ptr.add(i) as *const __m128i));
                    for j in 0..4 {
                        let yp = acc_f32[j].as_mut_ptr().add(i);
                        _mm256_storeu_ps(yp, _mm256_fmadd_ps(v0, vx[j], _mm256_loadu_ps(yp)));
                    }
                    i += 8;
                }
            }
            p0 += cnt;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Returns whether opt-in fast CPU attention (`QUINTRIT_FAST_ATTN=1`) is enabled.
#[inline]
pub fn fast_cpu_attention() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("QUINTRIT_FAST_ATTN").is_ok_and(|v| v == "1"))
}

/// Hoisted single-head bit-exact F16 online-softmax range kernel.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attend_range_f16_fast(
    q_f16: &[u16],
    q_f32: &[f32],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [u16],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
            let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
            return unsafe { attend_range_f16_1_avx2(q_f32, k_base, v_base, stride, range, scale, vkq16) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        return unsafe { attend_range_f16_1_neon(q_f32, k_base, v_base, stride, range, scale, vkq16) };
    }
    #[allow(unreachable_code)]
    attend_range(q_f16, kv_cache, layer, kv_head, range, scale, vkq16)
}

/// Hoisted 4-query bit-exact F16 online-softmax range kernel sharing `kv_head` and `range`.
/// Processes every `K[p]` and `V[p]` vector once from memory for all 4 queries.
#[allow(clippy::too_many_arguments)]
fn attend_range_f16_4_fast(
    q_f16: [&[u16]; 4],
    q_f32: [&[f32]; 4],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [&mut [u16]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
        {
            let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
            unsafe {
                attend_range_f16_4_avx512(q_f32, k_base, v_base, stride, range, scale, vkq16, m, s);
            }
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
            let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
            unsafe {
                attend_range_f16_4_avx2(q_f32, k_base, v_base, stride, range, scale, vkq16, m, s);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        unsafe {
            attend_range_f16_4_neon(q_f32, k_base, v_base, stride, range, scale, vkq16, m, s);
        }
        return;
    }
    #[allow(unreachable_code)]
    for j in 0..4 {
        let mut s_sum = s[j];
        let mut max_score = m[j];
        for p in range.clone() {
            let k_past = kv_cache.get_key(layer, p, kv_head);
            let score = ggml_vec_dot_f16(q_f16[j], k_past) * scale;
            let m_old = max_score;
            let mut ms = 1.0f32;
            let mut vs = 1.0f32;
            if score > max_score {
                max_score = score;
                ms = (m_old - max_score).exp();
                ggml_vec_scale_f16(vkq16[j], ms);
            } else {
                vs = (score - max_score).exp();
            }
            ggml_vec_mad_f16(vkq16[j], kv_cache.get_val(layer, p, kv_head), vs);
            s_sum = s_sum.mul_add(ms, vs);
        }
        m[j] = max_score;
        s[j] = s_sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_exact_avx2(q: *const f32, k: *const u16, hd: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        let mut i = 0;
        while i < hd {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 8) as *const __m128i));
            let k2 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 16) as *const __m128i));
            let k3 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 24) as *const __m128i));
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 8)), k1, sum1);
            sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 16)), k2, sum2);
            sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 24)), k3, sum3);
            i += 32;
        }
        let red = _mm256_add_ps(_mm256_add_ps(sum0, sum2), _mm256_add_ps(sum1, sum3));
        let t0 = _mm_add_ps(_mm256_castps256_ps128(red), _mm256_extractf128_ps(red, 1));
        let t1 = _mm_hadd_ps(t0, t0);
        _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scale_f16_exact_avx2(y: *mut u16, hd: usize, v: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vx = _mm256_set1_ps(v);
        let mut i = 0;
        while i < hd {
            let a = _mm256_cvtph_ps(_mm_loadu_si128(y.add(i) as *const __m128i));
            _mm_storeu_si128(y.add(i) as *mut __m128i, _mm256_cvtps_ph::<0>(_mm256_mul_ps(a, vx)));
            i += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mad_f16_exact_avx2(y: *mut u16, x: *const u16, hd: usize, v: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vx = _mm256_set1_ps(v);
        let mut i = 0;
        while i < hd {
            let ax = _mm256_cvtph_ps(_mm_loadu_si128(x.add(i) as *const __m128i));
            let ay = _mm256_cvtph_ps(_mm_loadu_si128(y.add(i) as *const __m128i));
            let res = _mm256_fmadd_ps(ax, vx, ay);
            _mm_storeu_si128(y.add(i) as *mut __m128i, _mm256_cvtps_ph::<0>(res));
            i += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_range_f16_1_avx2(
    q_f32: &[f32],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [u16],
) -> (f32, f32) {
    let hd = vkq16.len();
    let mut s_sum: f32 = 0.0;
    let mut max_score = f32::NEG_INFINITY;
    vkq16.fill(0);
    let q_ptr = q_f32.as_ptr();
    let y_ptr = vkq16.as_mut_ptr();
    unsafe {
        for p in range {
            let k_ptr = k_base.add(p * stride);
            let score = dot_f32_f16_exact_avx2(q_ptr, k_ptr, hd) * scale;
            let m_old = max_score;
            let mut ms = 1.0f32;
            let mut vs = 1.0f32;
            if score > max_score {
                max_score = score;
                ms = (m_old - max_score).exp();
                scale_f16_exact_avx2(y_ptr, hd, ms);
            } else {
                vs = (score - max_score).exp();
            }
            mad_f16_exact_avx2(y_ptr, v_base.add(p * stride), hd, vs);
            s_sum = s_sum.mul_add(ms, vs);
        }
    }
    (max_score, s_sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_avx2(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [&mut [u16]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let hd = vkq16[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let yp = [vkq16[0].as_mut_ptr(), vkq16[1].as_mut_ptr(), vkq16[2].as_mut_ptr(), vkq16[3].as_mut_ptr()];
    let mut m_l = *m;
    let mut s_l = *s;
    unsafe {
        for p in range {
            let k_ptr = k_base.add(p * stride);
            let mut sum0 = [_mm256_setzero_ps(); 4];
            let mut sum1 = [_mm256_setzero_ps(); 4];
            let mut sum2 = [_mm256_setzero_ps(); 4];
            let mut sum3 = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i < hd {
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
                let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 8) as *const __m128i));
                let k2 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 16) as *const __m128i));
                let k3 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 24) as *const __m128i));
                for j in 0..4 {
                    sum0[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i)), k0, sum0[j]);
                    sum1[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i + 8)), k1, sum1[j]);
                    sum2[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i + 16)), k2, sum2[j]);
                    sum3[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp[j].add(i + 24)), k3, sum3[j]);
                }
                i += 32;
            }
            let mut vs = [1.0f32; 4];
            for j in 0..4 {
                let red = _mm256_add_ps(_mm256_add_ps(sum0[j], sum2[j]), _mm256_add_ps(sum1[j], sum3[j]));
                let t0 = _mm_add_ps(_mm256_castps256_ps128(red), _mm256_extractf128_ps(red, 1));
                let t1 = _mm_hadd_ps(t0, t0);
                let score = _mm_cvtss_f32(_mm_hadd_ps(t1, t1)) * scale;
                let m_old = m_l[j];
                let mut ms = 1.0f32;
                if score > m_l[j] {
                    m_l[j] = score;
                    ms = (m_old - m_l[j]).exp();
                    scale_f16_exact_avx2(yp[j], hd, ms);
                } else {
                    vs[j] = (score - m_l[j]).exp();
                }
                s_l[j] = s_l[j].mul_add(ms, vs[j]);
            }
            let v_ptr = v_base.add(p * stride);
            let vx = [_mm256_set1_ps(vs[0]), _mm256_set1_ps(vs[1]), _mm256_set1_ps(vs[2]), _mm256_set1_ps(vs[3])];
            let mut i = 0;
            while i < hd {
                let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_ptr.add(i) as *const __m128i));
                for j in 0..4 {
                    let y0 = _mm256_cvtph_ps(_mm_loadu_si128(yp[j].add(i) as *const __m128i));
                    _mm_storeu_si128(yp[j].add(i) as *mut __m128i, _mm256_cvtps_ph::<0>(_mm256_fmadd_ps(v0, vx[j], y0)));
                }
                i += 8;
            }
        }
    }
    *m = m_l;
    *s = s_l;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn attend_range_f16_1_neon(
    q_f32: &[f32],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [u16],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let hd = vkq16.len();
    let mut s_sum: f32 = 0.0;
    let mut max_score = f32::NEG_INFINITY;
    vkq16.fill(0);
    let q_ptr = q_f32.as_ptr();
    let y_ptr = vkq16.as_mut_ptr();
    let zero = vdupq_n_f32(0.0);
    for p in range {
        let k_ptr = k_base.add(p * stride);
        let mut lo = [zero; 4];
        let mut hi = [zero; 4];
        let mut i = 0;
        while i < hd {
            for r in 0..4 {
                let o = i + r * 8;
                let (kl, kh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(o)));
                lo[r] = vfmaq_f32(lo[r], vld1q_f32(q_ptr.add(o)), kl);
                hi[r] = vfmaq_f32(hi[r], vld1q_f32(q_ptr.add(o + 4)), kh);
            }
            i += 32;
        }
        let red_lo = vaddq_f32(vaddq_f32(lo[0], lo[2]), vaddq_f32(lo[1], lo[3]));
        let red_hi = vaddq_f32(vaddq_f32(hi[0], hi[2]), vaddq_f32(hi[1], hi[3]));
        let t0 = vaddq_f32(red_lo, red_hi);
        let t1 = vpaddq_f32(t0, t0);
        let score = (vgetq_lane_f32::<0>(t1) + vgetq_lane_f32::<1>(t1)) * scale;
        let m_old = max_score;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if score > max_score {
            max_score = score;
            ms = (m_old - max_score).exp();
            let vms = vdupq_n_f32(ms);
            let mut i = 0;
            while i < hd {
                let (yl, yh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(y_ptr.add(i)));
                vst1q_u16(y_ptr.add(i), crate::ops::cvt_f32x4x2_to_f16x8(vmulq_f32(yl, vms), vmulq_f32(yh, vms)));
                i += 8;
            }
        } else {
            vs = (score - max_score).exp();
        }
        let v_ptr = v_base.add(p * stride);
        let vvs = vdupq_n_f32(vs);
        let mut i = 0;
        while i < hd {
            let (xl, xh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(v_ptr.add(i)));
            let (yl, yh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(y_ptr.add(i)));
            vst1q_u16(y_ptr.add(i), crate::ops::cvt_f32x4x2_to_f16x8(vfmaq_f32(yl, xl, vvs), vfmaq_f32(yh, xh, vvs)));
            i += 8;
        }
        s_sum = s_sum.mul_add(ms, vs);
    }
    (max_score, s_sum)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_range_f16_4_neon(
    q_f32: [&[f32]; 4],
    k_base: *const u16,
    v_base: *const u16,
    stride: usize,
    range: std::ops::Range<usize>,
    scale: f32,
    vkq16: &mut [&mut [u16]; 4],
    m: &mut [f32; 4],
    s: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let hd = vkq16[0].len();
    let qp = [q_f32[0].as_ptr(), q_f32[1].as_ptr(), q_f32[2].as_ptr(), q_f32[3].as_ptr()];
    let yp = [vkq16[0].as_mut_ptr(), vkq16[1].as_mut_ptr(), vkq16[2].as_mut_ptr(), vkq16[3].as_mut_ptr()];
    let zero = vdupq_n_f32(0.0);
    let mut m_l = *m;
    let mut s_l = *s;
    for p in range {
        let k_ptr = k_base.add(p * stride);
        let mut lo0 = [zero; 4];
        let mut hi0 = [zero; 4];
        let mut lo1 = [zero; 4];
        let mut hi1 = [zero; 4];
        let mut lo2 = [zero; 4];
        let mut hi2 = [zero; 4];
        let mut lo3 = [zero; 4];
        let mut hi3 = [zero; 4];
        let mut i = 0;
        while i < hd {
            let (kl0, kh0) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(i)));
            lo0[0] = vfmaq_f32(lo0[0], vld1q_f32(qp[0].add(i)), kl0); hi0[0] = vfmaq_f32(hi0[0], vld1q_f32(qp[0].add(i + 4)), kh0);
            lo1[0] = vfmaq_f32(lo1[0], vld1q_f32(qp[1].add(i)), kl0); hi1[0] = vfmaq_f32(hi1[0], vld1q_f32(qp[1].add(i + 4)), kh0);
            lo2[0] = vfmaq_f32(lo2[0], vld1q_f32(qp[2].add(i)), kl0); hi2[0] = vfmaq_f32(hi2[0], vld1q_f32(qp[2].add(i + 4)), kh0);
            lo3[0] = vfmaq_f32(lo3[0], vld1q_f32(qp[3].add(i)), kl0); hi3[0] = vfmaq_f32(hi3[0], vld1q_f32(qp[3].add(i + 4)), kh0);

            let (kl1, kh1) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(i + 8)));
            lo0[1] = vfmaq_f32(lo0[1], vld1q_f32(qp[0].add(i + 8)), kl1); hi0[1] = vfmaq_f32(hi0[1], vld1q_f32(qp[0].add(i + 12)), kh1);
            lo1[1] = vfmaq_f32(lo1[1], vld1q_f32(qp[1].add(i + 8)), kl1); hi1[1] = vfmaq_f32(hi1[1], vld1q_f32(qp[1].add(i + 12)), kh1);
            lo2[1] = vfmaq_f32(lo2[1], vld1q_f32(qp[2].add(i + 8)), kl1); hi2[1] = vfmaq_f32(hi2[1], vld1q_f32(qp[2].add(i + 12)), kh1);
            lo3[1] = vfmaq_f32(lo3[1], vld1q_f32(qp[3].add(i + 8)), kl1); hi3[1] = vfmaq_f32(hi3[1], vld1q_f32(qp[3].add(i + 12)), kh1);

            let (kl2, kh2) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(i + 16)));
            lo0[2] = vfmaq_f32(lo0[2], vld1q_f32(qp[0].add(i + 16)), kl2); hi0[2] = vfmaq_f32(hi0[2], vld1q_f32(qp[0].add(i + 20)), kh2);
            lo1[2] = vfmaq_f32(lo1[2], vld1q_f32(qp[1].add(i + 16)), kl2); hi1[2] = vfmaq_f32(hi1[2], vld1q_f32(qp[1].add(i + 20)), kh2);
            lo2[2] = vfmaq_f32(lo2[2], vld1q_f32(qp[2].add(i + 16)), kl2); hi2[2] = vfmaq_f32(hi2[2], vld1q_f32(qp[2].add(i + 20)), kh2);
            lo3[2] = vfmaq_f32(lo3[2], vld1q_f32(qp[3].add(i + 16)), kl2); hi3[2] = vfmaq_f32(hi3[2], vld1q_f32(qp[3].add(i + 20)), kh2);

            let (kl3, kh3) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(k_ptr.add(i + 24)));
            lo0[3] = vfmaq_f32(lo0[3], vld1q_f32(qp[0].add(i + 24)), kl3); hi0[3] = vfmaq_f32(hi0[3], vld1q_f32(qp[0].add(i + 28)), kh3);
            lo1[3] = vfmaq_f32(lo1[3], vld1q_f32(qp[1].add(i + 24)), kl3); hi1[3] = vfmaq_f32(hi1[3], vld1q_f32(qp[1].add(i + 28)), kh3);
            lo2[3] = vfmaq_f32(lo2[3], vld1q_f32(qp[2].add(i + 24)), kl3); hi2[3] = vfmaq_f32(hi2[3], vld1q_f32(qp[2].add(i + 28)), kh3);
            lo3[3] = vfmaq_f32(lo3[3], vld1q_f32(qp[3].add(i + 24)), kl3); hi3[3] = vfmaq_f32(hi3[3], vld1q_f32(qp[3].add(i + 28)), kh3);
            i += 32;
        }
        let reduce = |lo: [float32x4_t; 4], hi: [float32x4_t; 4]| -> f32 {
            let rl = vaddq_f32(vaddq_f32(lo[0], lo[2]), vaddq_f32(lo[1], lo[3]));
            let rh = vaddq_f32(vaddq_f32(hi[0], hi[2]), vaddq_f32(hi[1], hi[3]));
            let t0 = vaddq_f32(rl, rh);
            let t1 = vpaddq_f32(t0, t0);
            (vgetq_lane_f32::<0>(t1) + vgetq_lane_f32::<1>(t1)) * scale
        };
        let scores = [reduce(lo0, hi0), reduce(lo1, hi1), reduce(lo2, hi2), reduce(lo3, hi3)];
        let mut vs = [1.0f32; 4];
        for j in 0..4 {
            let m_old = m_l[j];
            let mut ms = 1.0f32;
            if scores[j] > m_l[j] {
                m_l[j] = scores[j];
                ms = (m_old - m_l[j]).exp();
                let vms = vdupq_n_f32(ms);
                let mut i = 0;
                while i < hd {
                    let (yl, yh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(yp[j].add(i)));
                    vst1q_u16(yp[j].add(i), crate::ops::cvt_f32x4x2_to_f16x8(vmulq_f32(yl, vms), vmulq_f32(yh, vms)));
                    i += 8;
                }
            } else {
                vs[j] = (scores[j] - m_l[j]).exp();
            }
            s_l[j] = s_l[j].mul_add(ms, vs[j]);
        }
        let v_ptr = v_base.add(p * stride);
        let vvs = [vdupq_n_f32(vs[0]), vdupq_n_f32(vs[1]), vdupq_n_f32(vs[2]), vdupq_n_f32(vs[3])];
        let mut i = 0;
        while i < hd {
            let (xl, xh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(v_ptr.add(i)));
            for j in 0..4 {
                let (yl, yh) = crate::ops::cvt_f16x8_to_f32x4x2(vld1q_u16(yp[j].add(i)));
                vst1q_u16(yp[j].add(i), crate::ops::cvt_f32x4x2_to_f16x8(vfmaq_f32(yl, xl, vvs[j]), vfmaq_f32(yh, xh, vvs[j])));
            }
            i += 8;
        }
    }
    *m = m_l;
    *s = s_l;
}

/// Bit-exact single-head F16 attention with hoisted feature checks and preconverted `q_f32`.
#[allow(clippy::too_many_arguments)]
fn attend_head_f16_fast(
    q_f16: &[u16],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    seq_len: usize,
    scale: f32,
    vkq16: &mut [u16],
    acc: &mut [f32],
    out: &mut [f32],
) {
    let hd = vkq16.len();
    let mut q_buf = [0.0f32; 256];
    preconvert_q_f16(q_f16, &mut q_buf[..hd]);
    let n_kv = kv_cache.max_seq_len().min(seq_len.next_multiple_of(KV_PADDING).max(KV_PADDING));
    if n_kv < SPLIT_KV_MIN_LEN {
        let (_, s_sum) = attend_range_f16_fast(q_f16, &q_buf[..hd], kv_cache, layer, kv_head, 0..seq_len, scale, vkq16);
        let s_inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
        for (o, &v) in out.iter_mut().zip(vkq16.iter()) {
            *o = crate::ops::f16_to_f32(v) * s_inv;
        }
        return;
    }
    let chunk = n_kv.div_ceil(REFERENCE_ATTENTION_THREADS);
    let mut m_final = f32::NEG_INFINITY;
    let mut s_final = 0.0f32;
    acc.fill(0.0);
    for c in 0..REFERENCE_ATTENTION_THREADS {
        let start = c * chunk;
        let end = (start + chunk).min(n_kv).min(seq_len);
        if start >= end {
            continue;
        }
        let (m_chunk, s_chunk) = attend_range_f16_fast(q_f16, &q_buf[..hd], kv_cache, layer, kv_head, start..end, scale, vkq16);
        if s_chunk == 0.0 {
            continue;
        }
        let m_new = m_final.max(m_chunk);
        let scale_old = (m_final - m_new).exp();
        let scale_new = (m_chunk - m_new).exp();
        for (a, &v) in acc.iter_mut().zip(vkq16.iter()) {
            *a = a.mul_add(scale_old, crate::ops::f16_to_f32(v) * scale_new);
        }
        s_final = s_final.mul_add(scale_old, s_chunk * scale_new);
        m_final = m_new;
    }
    if s_final != 0.0 {
        let s_inv = 1.0 / s_final;
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = a * s_inv;
        }
    } else {
        out.copy_from_slice(acc);
    }
}

#[inline(always)]
fn finalize_chunk(acc: &mut [f32], vkq16: &[u16], m_final: &mut f32, s_final: &mut f32, m_chunk: f32, s_chunk: f32) {
    if s_chunk == 0.0 {
        return;
    }
    let m_new = (*m_final).max(m_chunk);
    let scale_old = (*m_final - m_new).exp();
    let scale_new = (m_chunk - m_new).exp();
    for (a, &v) in acc.iter_mut().zip(vkq16.iter()) {
        *a = a.mul_add(scale_old, crate::ops::f16_to_f32(v) * scale_new);
    }
    *s_final = s_final.mul_add(scale_old, s_chunk * scale_new);
    *m_final = m_new;
}

/// Bit-exact 4-head F16 attention where all 4 query heads share `(kv_head, seq_len)`.
#[allow(clippy::too_many_arguments)]
fn attend_heads_f16_4_same_len(
    q_f16: &[u16],
    q_f32_direct: &[f32],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    seq_len: usize,
    hd: usize,
    scale: f32,
    vkq16: &mut [u16],
    acc: &mut [f32],
    out: &mut [f32],
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fast_cpu_attention() {
        let q32_direct = [
            &q_f32_direct[0..hd],
            &q_f32_direct[hd..2 * hd],
            &q_f32_direct[2 * hd..3 * hd],
            &q_f32_direct[3 * hd..4 * hd],
        ];
        let mut acc_f32 = [[0.0f32; 256]; 4];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                attend_range_f16_4_fast_f32_avx512(q32_direct, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
            } else {
                attend_range_f16_4_fast_f32_avx2(q32_direct, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            attend_range_f16_4_fast_f32_neon(q32_direct, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
        }
        for j in 0..4 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                *o = v * s_inv;
            }
        }
        return;
    }
    let mut q_buf = [[0.0f32; 256]; 4];
    for j in 0..4 {
        preconvert_q_f16(&q_f16[j * hd..(j + 1) * hd], &mut q_buf[j][..hd]);
    }
    let q16_arr = [
        &q_f16[0..hd],
        &q_f16[hd..2 * hd],
        &q_f16[2 * hd..3 * hd],
        &q_f16[3 * hd..4 * hd],
    ];
    let q32_arr = [&q_buf[0][..hd], &q_buf[1][..hd], &q_buf[2][..hd], &q_buf[3][..hd]];
    let (v0, v_rest) = vkq16.split_at_mut(hd);
    let (v1, v_rest) = v_rest.split_at_mut(hd);
    let (v2, v3) = v_rest.split_at_mut(hd);
    let mut v_arr = [v0, v1, v2, v3];

    let n_kv = kv_cache.max_seq_len().min(seq_len.next_multiple_of(KV_PADDING).max(KV_PADDING));
    #[cfg(target_arch = "x86_64")]
    if fast_cpu_attention()
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
    {
        let mut acc_f32 = [[0.0f32; 256]; 4];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        unsafe {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                attend_range_f16_4_fast_f32_avx512(q32_arr, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
            } else {
                attend_range_f16_4_fast_f32_avx2(q32_arr, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
            }
        }
        for j in 0..4 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                *o = v * s_inv;
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if fast_cpu_attention() {
        let mut acc_f32 = [[0.0f32; 256]; 4];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        unsafe {
            attend_range_f16_4_fast_f32_neon(q32_arr, k_base, v_base, stride, 0..seq_len, scale, &mut acc_f32, &mut m, &mut s);
        }
        for j in 0..4 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                *o = v * s_inv;
            }
        }
        return;
    }
    if n_kv < SPLIT_KV_MIN_LEN {
        for j in 0..4 {
            v_arr[j].fill(0);
        }
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        attend_range_f16_4_fast(q16_arr, q32_arr, kv_cache, layer, kv_head, 0..seq_len, scale, &mut v_arr, &mut m, &mut s);
        for j in 0..4 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out[j * hd..(j + 1) * hd].iter_mut().zip(v_arr[j].iter()) {
                *o = crate::ops::f16_to_f32(v) * s_inv;
            }
        }
        return;
    }

    let chunk = n_kv.div_ceil(REFERENCE_ATTENTION_THREADS);
    let mut m_final = [f32::NEG_INFINITY; 4];
    let mut s_final = [0.0f32; 4];
    acc.fill(0.0);
    for c in 0..REFERENCE_ATTENTION_THREADS {
        let start = c * chunk;
        let end = (start + chunk).min(n_kv).min(seq_len);
        if start >= end {
            continue;
        }
        for j in 0..4 {
            v_arr[j].fill(0);
        }
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        attend_range_f16_4_fast(q16_arr, q32_arr, kv_cache, layer, kv_head, start..end, scale, &mut v_arr, &mut m, &mut s);
        for j in 0..4 {
            finalize_chunk(&mut acc[j * hd..(j + 1) * hd], v_arr[j], &mut m_final[j], &mut s_final[j], m[j], s[j]);
        }
    }
    for j in 0..4 {
        let o_slice = &mut out[j * hd..(j + 1) * hd];
        let a_slice = &acc[j * hd..(j + 1) * hd];
        if s_final[j] != 0.0 {
            let s_inv = 1.0 / s_final[j];
            for (o, &a) in o_slice.iter_mut().zip(a_slice.iter()) {
                *o = a * s_inv;
            }
        } else {
            o_slice.copy_from_slice(a_slice);
        }
    }
}

/// Bit-exact 2x2 F16 attention: 2 adjacent tokens (`len0`, `len0 + 1`) x 2 GQA heads sharing `(kv_head, n_kv)`.
#[allow(clippy::too_many_arguments)]
fn attend_heads_f16_2x2(
    q_a: &[u16],
    q_b: &[u16],
    kv_cache: &KVCache,
    layer: usize,
    kv_head: usize,
    len0: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    vkq_a: &mut [u16],
    vkq_b: &mut [u16],
    acc_a: &mut [f32],
    acc_b: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let mut q_buf = [[0.0f32; 256]; 4];
    preconvert_q_f16(&q_a[0..hd], &mut q_buf[0][..hd]);
    preconvert_q_f16(&q_a[hd..2 * hd], &mut q_buf[1][..hd]);
    preconvert_q_f16(&q_b[0..hd], &mut q_buf[2][..hd]);
    preconvert_q_f16(&q_b[hd..2 * hd], &mut q_buf[3][..hd]);
    let q16_arr = [&q_a[0..hd], &q_a[hd..2 * hd], &q_b[0..hd], &q_b[hd..2 * hd]];
    let q32_arr = [&q_buf[0][..hd], &q_buf[1][..hd], &q_buf[2][..hd], &q_buf[3][..hd]];
    let (va0, va1) = vkq_a.split_at_mut(hd);
    let (vb0, vb1) = vkq_b.split_at_mut(hd);
    let mut v_arr = [va0, va1, vb0, vb1];

    let len1 = len0 + 1;
    #[cfg(target_arch = "x86_64")]
    if fast_cpu_attention()
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
    {
        let mut acc_f32 = [[0.0f32; 256]; 4];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        unsafe {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                attend_range_f16_4_fast_f32_avx512(q32_arr, k_base, v_base, stride, 0..len0, scale, &mut acc_f32, &mut m, &mut s);
            } else {
                attend_range_f16_4_fast_f32_avx2(q32_arr, k_base, v_base, stride, 0..len0, scale, &mut acc_f32, &mut m, &mut s);
            }
            // Single trailing position `len0` applies only to token `b` (heads 2 and 3).
            for j in 2..4 {
                let score = dot_f32_f16_exact_avx2(q32_arr[j].as_ptr(), k_base.add(len0 * stride), hd) * scale;
                let m_old = m[j];
                let mut ms = 1.0f32;
                let mut vs = 1.0f32;
                if score > m[j] {
                    m[j] = score;
                    ms = (m_old - m[j]).exp();
                    for v in acc_f32[j][..hd].iter_mut() {
                        *v *= ms;
                    }
                } else {
                    vs = (score - m[j]).exp();
                }
                let v_ptr = v_base.add(len0 * stride);
                for i in 0..hd {
                    acc_f32[j][i] += crate::ops::f16_to_f32(*v_ptr.add(i)) * vs;
                }
                s[j] = s[j].mul_add(ms, vs);
            }
        }
        for j in 0..2 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out_a[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                *o = v * s_inv;
            }
            let s_inv_b = if s[j + 2] == 0.0 { 0.0 } else { 1.0 / s[j + 2] };
            for (o, &v) in out_b[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j + 2][..hd].iter()) {
                *o = v * s_inv_b;
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if fast_cpu_attention() {
        let mut acc_f32 = [[0.0f32; 256]; 4];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let (k_base, v_base, stride) = kv_cache.raw_layer_kv_any(layer, kv_head);
        unsafe {
            attend_range_f16_4_fast_f32_neon(q32_arr, k_base, v_base, stride, 0..len0, scale, &mut acc_f32, &mut m, &mut s);
            for j in 2..4 {
                let mut score = 0.0f32;
                let k_ptr = k_base.add(len0 * stride);
                for i in 0..hd {
                    score += q32_arr[j][i] * crate::ops::f16_to_f32(*k_ptr.add(i));
                }
                score *= scale;
                let m_old = m[j];
                let mut ms = 1.0f32;
                let mut vs = 1.0f32;
                if score > m[j] {
                    m[j] = score;
                    ms = (m_old - m[j]).exp();
                    for v in acc_f32[j][..hd].iter_mut() {
                        *v *= ms;
                    }
                } else {
                    vs = (score - m[j]).exp();
                }
                let v_ptr = v_base.add(len0 * stride);
                for i in 0..hd {
                    acc_f32[j][i] += crate::ops::f16_to_f32(*v_ptr.add(i)) * vs;
                }
                s[j] = s[j].mul_add(ms, vs);
            }
        }
        for j in 0..2 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out_a[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j][..hd].iter()) {
                *o = v * s_inv;
            }
            let s_inv_b = if s[j + 2] == 0.0 { 0.0 } else { 1.0 / s[j + 2] };
            for (o, &v) in out_b[j * hd..(j + 1) * hd].iter_mut().zip(acc_f32[j + 2][..hd].iter()) {
                *o = v * s_inv_b;
            }
        }
        return;
    }
    let run_range = |start: usize, end0: usize, end1: usize, v_arr: &mut [&mut [u16]; 4]| -> ([f32; 4], [f32; 4]) {
        for j in 0..4 {
            v_arr[j].fill(0);
        }
        let mut m = [f32::NEG_INFINITY; 4];
        let mut s = [0.0f32; 4];
        let common_end = end0.min(end1);
        if start < common_end {
            attend_range_f16_4_fast(q16_arr, q32_arr, kv_cache, layer, kv_head, start..common_end, scale, v_arr, &mut m, &mut s);
        }
        if end1 > common_end {
            // Single trailing position `common_end` only applies to token `b` (heads 2 and 3).
            for j in 2..4 {
                for p in common_end..end1 {
                    let k_past = kv_cache.get_key(layer, p, kv_head);
                    let score = ggml_vec_dot_f16(q16_arr[j], k_past) * scale;
                    let m_old = m[j];
                    let mut ms = 1.0f32;
                    let mut vs = 1.0f32;
                    if score > m[j] {
                        m[j] = score;
                        ms = (m_old - m[j]).exp();
                        ggml_vec_scale_f16(v_arr[j], ms);
                    } else {
                        vs = (score - m[j]).exp();
                    }
                    ggml_vec_mad_f16(v_arr[j], kv_cache.get_val(layer, p, kv_head), vs);
                    s[j] = s[j].mul_add(ms, vs);
                }
            }
        }
        (m, s)
    };

    if n_kv < SPLIT_KV_MIN_LEN {
        let (_, s) = run_range(0, len0, len1, &mut v_arr);
        for j in 0..2 {
            let s_inv = if s[j] == 0.0 { 0.0 } else { 1.0 / s[j] };
            for (o, &v) in out_a[j * hd..(j + 1) * hd].iter_mut().zip(v_arr[j].iter()) {
                *o = crate::ops::f16_to_f32(v) * s_inv;
            }
            let s_inv_b = if s[j + 2] == 0.0 { 0.0 } else { 1.0 / s[j + 2] };
            for (o, &v) in out_b[j * hd..(j + 1) * hd].iter_mut().zip(v_arr[j + 2].iter()) {
                *o = crate::ops::f16_to_f32(v) * s_inv_b;
            }
        }
        return;
    }

    let chunk = n_kv.div_ceil(REFERENCE_ATTENTION_THREADS);
    let mut m_final = [f32::NEG_INFINITY; 4];
    let mut s_final = [0.0f32; 4];
    acc_a.fill(0.0);
    acc_b.fill(0.0);
    for c in 0..REFERENCE_ATTENTION_THREADS {
        let start = c * chunk;
        let end0 = (start + chunk).min(n_kv).min(len0);
        let end1 = (start + chunk).min(n_kv).min(len1);
        if start >= end0 && start >= end1 {
            continue;
        }
        let (m, s) = run_range(start, end0, end1, &mut v_arr);
        for j in 0..2 {
            if start < end0 {
                finalize_chunk(&mut acc_a[j * hd..(j + 1) * hd], v_arr[j], &mut m_final[j], &mut s_final[j], m[j], s[j]);
            }
            if start < end1 {
                finalize_chunk(&mut acc_b[j * hd..(j + 1) * hd], v_arr[j + 2], &mut m_final[j + 2], &mut s_final[j + 2], m[j + 2], s[j + 2]);
            }
        }
    }
    for j in 0..2 {
        let (oa, aa) = (&mut out_a[j * hd..(j + 1) * hd], &acc_a[j * hd..(j + 1) * hd]);
        if s_final[j] != 0.0 {
            let s_inv = 1.0 / s_final[j];
            for (o, &a) in oa.iter_mut().zip(aa.iter()) {
                *o = a * s_inv;
            }
        } else {
            oa.copy_from_slice(aa);
        }
        let (ob, ab) = (&mut out_b[j * hd..(j + 1) * hd], &acc_b[j * hd..(j + 1) * hd]);
        if s_final[j + 2] != 0.0 {
            let s_inv = 1.0 / s_final[j + 2];
            for (o, &a) in ob.iter_mut().zip(ab.iter()) {
                *o = a * s_inv;
            }
        } else {
            ob.copy_from_slice(ab);
        }
    }
}
