//! Batched prompt pass on the CPU: a chunk of prompt tokens goes through the layers together.
//!
//! The pass is layer-major: all tokens of a chunk go through layer `l` before any of them enters layer `l + 1`. A token
//! at layer `l` depends only on its own output of layer `l - 1` and on the keys and values of the positions before it,
//! so this order gives every token the inputs of the token-by-token loop, provided the keys and values of the chunk are
//! written before the attention of the chunk is evaluated and every token attends only to the positions up to its own.
//! Everything that depends on the floating-point order (normalization, activation quantization, the sums of the
//! block-scaled kernel, the attention) runs per token exactly as in the single-token pass; the projections share the
//! reading and decoding of their weights between the tokens ([`quintrit_core::batch`],
//! [`quintrit_core::block_scaled::gemv_block_scaled_batch`]). The result is bit-identical.

use crate::config::{ActivationType, ModelConfig};
use crate::kv_cache::KVCache;
use crate::layer::{forward_batch_int8, forward_batch_q8, LinearLayer};
use crate::model::{QuintritModel, TransformerBlock};
use crate::ops::{
    add_residual, elementwise_mul, f16_to_f32_slice, quantize_activations_int8_with_range, quantize_q8_0, relu2,
    rms_norm, swiglu,
};
use rayon::prelude::*;

/// Most tokens that go through the layers together.
pub const CPU_PREFILL_CHUNK: usize = 64;

/// How many of `tokens` prompt tokens a host should hand to [`QuintritModel::prefill_batch`]: all of them, except a
/// token left over after the last full chunk (or a prompt of one token), which is faster on its own.
pub fn batched_len(tokens: usize) -> usize {
    if tokens % CPU_PREFILL_CHUNK == 1 { tokens - 1 } else { tokens }
}

/// Buffers of the batched pass: every buffer holds the values of the tokens of a chunk one after the other.
#[derive(Default)]
pub struct BatchScratch {
    /// Hidden states and their normalized copies.
    pub(crate) x: Vec<f32>,
    pub(crate) x_norm: Vec<f32>,
    /// Quantized activations of the projections (`int8` or `Q8_0` codes), their block scales and token scales.
    pub(crate) acts: Vec<i8>,
    pub(crate) block_scales: Vec<f32>,
    pub(crate) act_scales: Vec<f32>,
    /// Projections of the attention.
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) k_f16: Vec<u16>,
    pub(crate) v_f16: Vec<u16>,
    pub(crate) q_f16: Vec<u16>,
    /// Lanes of the attention heads.
    pub(crate) vkq_f16: Vec<u16>,
    pub(crate) head_acc: Vec<f32>,
    pub(crate) heads: Vec<f32>,
    /// Sub-layer normalization inputs of the output projection.
    pub(crate) attn_sub: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    /// Feed-forward network.
    gate: Vec<f32>,
    up: Vec<f32>,
    inter: Vec<f32>,
    act_gate: Vec<f32>,
    ffn_sub: Vec<f32>,
    ffn_out: Vec<f32>,
    /// The buffers of a hybrid model.
    hybrid: crate::hybrid::HybridBatch,
}

impl BatchScratch {
    /// Grows the buffers to a chunk of `tokens` tokens of a model of `config`.
    fn reserve(&mut self, config: &ModelConfig, tokens: usize) {
        let (h, n) = (config.hidden_size, config.intermediate_size);
        let qd = config.num_attention_heads * config.head_dim;
        let kd = config.num_key_value_heads * config.head_dim;
        let widest = h.max(n).max(qd);
        fn grow<T: Clone + Default>(v: &mut Vec<T>, len: usize) {
            if v.len() < len {
                v.resize(len, T::default());
            }
        }
        grow(&mut self.x, tokens * h);
        grow(&mut self.x_norm, tokens * h);
        grow(&mut self.acts, tokens * widest);
        grow(&mut self.block_scales, tokens * widest.div_ceil(32));
        grow(&mut self.act_scales, tokens);
        grow(&mut self.q, tokens * qd);
        grow(&mut self.k, tokens * kd);
        grow(&mut self.v, tokens * kd);
        grow(&mut self.k_f16, tokens * kd);
        grow(&mut self.v_f16, tokens * kd);
        grow(&mut self.q_f16, tokens * qd);
        grow(&mut self.vkq_f16, tokens * qd);
        grow(&mut self.head_acc, tokens * qd);
        grow(&mut self.heads, tokens * qd);
        grow(&mut self.attn_sub, tokens * qd);
        grow(&mut self.attn_out, tokens * h);
        grow(&mut self.gate, tokens * n);
        grow(&mut self.up, tokens * n);
        grow(&mut self.inter, tokens * n);
        grow(&mut self.act_gate, tokens * n);
        grow(&mut self.ffn_sub, tokens * n);
        grow(&mut self.ffn_out, tokens * h);
    }
}

impl QuintritModel {
    /// Whether [`QuintritModel::prefill_batch`] runs this model faster than the token-by-token pass on this CPU: a
    /// dense transformer whose projections have a vectorized batched kernel (AVX-512 VNNI or NEON with the dot
    /// product), or a hybrid model on a CPU with the batched block-scaled kernel.
    /// `QUINTRIT_CPU_BATCH_PREFILL=0` in the environment turns the batched pass off.
    pub fn batched_prefill_supported(&self) -> bool {
        if std::env::var("QUINTRIT_CPU_BATCH_PREFILL").is_ok_and(|v| v == "0") {
            return false;
        }
        if self.hybrid.is_some() {
            return quintrit_core::block_scaled::batch_is_vectorized();
        }
        if self.blocks.is_empty() {
            return false;
        }
        let layers = self.blocks.iter().flat_map(|b| b.projections());
        let mut int8 = false;
        let mut q8 = false;
        for layer in layers {
            if !layer.supports_batch() {
                return false;
            }
            int8 |= !layer.is_block_scaled();
            q8 |= layer.is_block_scaled();
        }
        (!int8 || quintrit_core::batch::BatchKernel::best().is_some())
            && (!q8 || quintrit_core::block_scaled::batch_is_vectorized())
    }

    /// Runs `tokens` at the positions `pos0..` through the embedding and every layer, `CPU_PREFILL_CHUNK` of them at a
    /// time, without the final norm and the vocabulary projection. It leaves the KV cache bit-identical to the one
    /// [`QuintritModel::prefill_token_with_scratchpad`] writes for each token in turn (and the recurrent state of a
    /// hybrid model). Every model runs it; it is faster only where [`QuintritModel::batched_prefill_supported`] says so.
    ///
    /// # Panics
    /// For a token outside the vocabulary, a position beyond the cache or a layer without a batched kernel (the BitNet
    /// baseline layers).
    pub fn prefill_batch(&self, tokens: &[u32], pos0: usize, kv_cache: &mut KVCache, scratch: &mut BatchScratch) {
        assert!(tokens.iter().all(|&t| (t as usize) < self.config.vocab_size), "Token ID exceeds vocabulary size");
        assert!(pos0 + tokens.len() <= kv_cache.max_seq_len(), "positions beyond the KV cache");
        let h = self.config.hidden_size;
        let threads = match &self.hybrid {
            Some(hybrid) => hybrid.threads(),
            None => self.blocks.first().map(|b| b.gate_proj.num_threads()).unwrap_or(1),
        };
        let pool = quintrit_core::threading::get_thread_pool(threads);
        for (c, chunk) in tokens.chunks(CPU_PREFILL_CHUNK).enumerate() {
            let n = chunk.len();
            let first = pos0 + c * CPU_PREFILL_CHUNK;
            if let Some(hybrid) = &self.hybrid {
                if scratch.x.len() < n * h {
                    scratch.x.resize(n * h, 0.0);
                }
                let x = &mut scratch.x[..n * h];
                pool.install(|| {
                    x.par_chunks_mut(h).zip(chunk).for_each(|(x, &token)| hybrid.embed(token as usize, x));
                });
                hybrid.forward_layers_batch(x, first, n, kv_cache, self.config.rms_norm_eps, &mut scratch.hybrid);
                continue;
            }
            scratch.reserve(&self.config, n);
            pool.install(|| {
                scratch.x[..n * h].par_chunks_mut(h).zip(chunk).for_each(|(x, &token)| self.embed_into(token, x));
            });
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                block.forward_batch(layer_idx, first, n, kv_cache, scratch, threads);
            }
        }
    }

    /// The embedding of `token` (F16 row, or a dequantized `Q2_0` row).
    fn embed_into(&self, token: u32, x: &mut [f32]) {
        if let Some(LinearLayer::BlockScaled(emb)) = &self.embedding_layer {
            emb.dequantize_row(token as usize, x);
        } else {
            let offset = token as usize * x.len();
            f16_to_f32_slice(&self.token_embeddings[offset..offset + x.len()], x);
        }
    }
}

impl TransformerBlock {
    /// The projections of the block.
    pub(crate) fn projections(&self) -> [&LinearLayer; 7] {
        [
            self.attn.q_proj(),
            self.attn.k_proj(),
            self.attn.v_proj(),
            self.attn.o_proj(),
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
    }

    /// [`TransformerBlock::forward_with_scratchpad`] for the `tokens` hidden states in `s.x` at the positions `pos0..`.
    fn forward_batch(
        &self,
        layer_idx: usize,
        pos0: usize,
        tokens: usize,
        kv_cache: &mut KVCache,
        s: &mut BatchScratch,
        threads: usize,
    ) {
        let (h, n) = (self.hidden_size, self.intermediate_size);
        let eps = self.rms_norm_eps;
        let pool = quintrit_core::threading::get_thread_pool(threads);
        pool.install(|| {
            s.x_norm[..tokens * h]
                .par_chunks_mut(h)
                .zip(s.x.par_chunks(h))
                .for_each(|(out, x)| rms_norm(x, &self.attn_norm, eps, out));
        });
        self.attn.forward_batch(layer_idx, pos0, tokens, kv_cache, s, threads);
        let block_scaled = self.gate_proj.is_block_scaled();
        let levels = if block_scaled { 0.0 } else { self.gate_proj.kernel_type().activation_quant_levels() };
        pool.install(|| {
            // The attention residual, then the input of the feed-forward network.
            s.x[..tokens * h].par_chunks_mut(h).zip(s.attn_out.par_chunks(h)).for_each(|(x, a)| add_residual(x, a));
            let norm = s.x_norm[..tokens * h].par_chunks_mut(h).zip(s.x.par_chunks(h));
            if block_scaled {
                norm.zip(s.acts.par_chunks_mut(h)).zip(s.block_scales.par_chunks_mut(h / 32)).for_each(
                    |(((out, x), qs), d)| {
                        rms_norm(x, &self.ffn_norm, eps, out);
                        quantize_q8_0(out, qs, d);
                    },
                );
            } else {
                norm.zip(s.acts.par_chunks_mut(h)).zip(s.act_scales.par_iter_mut()).for_each(
                    |(((out, x), q), scale)| {
                        rms_norm(x, &self.ffn_norm, eps, out);
                        *scale = quantize_activations_int8_with_range(out, q, levels);
                    },
                );
            }
        });
        {
            let outs: &mut [&mut [f32]] = &mut [&mut s.gate[..tokens * n], &mut s.up[..tokens * n]];
            let layers = [&self.gate_proj, &self.up_proj];
            if block_scaled {
                forward_batch_q8(&layers, outs, &s.acts, &s.block_scales, tokens, threads);
            } else {
                forward_batch_int8(&layers, outs, &s.acts, &s.act_scales[..tokens], tokens, threads);
            }
        }
        // The activation function, the sub-layer norm and the input of the down projection.
        let down_levels = if block_scaled { 0.0 } else { self.down_proj.kernel_type().activation_quant_levels() };
        pool.install(|| {
            let ffn = s.inter[..tokens * n]
                .par_chunks_mut(n)
                .zip(s.act_gate.par_chunks_mut(n))
                .zip(s.gate.par_chunks(n))
                .zip(s.up.par_chunks(n))
                .zip(s.ffn_sub.par_chunks_mut(n));
            let activation = |inter: &mut [f32], act_gate: &mut [f32], gate: &[f32], up: &[f32]| match self.hidden_act {
                ActivationType::Relu2 => {
                    relu2(gate, act_gate);
                    elementwise_mul(act_gate, up, inter);
                }
                ActivationType::Silu => swiglu(gate, up, inter),
            };
            if block_scaled {
                ffn.zip(s.acts.par_chunks_mut(n)).zip(s.block_scales.par_chunks_mut(n / 32)).for_each(
                    |((((((inter, act_gate), gate), up), sub), qs), d)| {
                        activation(inter, act_gate, gate, up);
                        let down_in: &[f32] = match &self.ffn_sub_norm {
                            Some(weights) => {
                                rms_norm(inter, weights, eps, sub);
                                sub
                            }
                            None => inter,
                        };
                        quantize_q8_0(down_in, qs, d);
                    },
                );
            } else {
                ffn.zip(s.acts.par_chunks_mut(n)).zip(s.act_scales.par_iter_mut()).for_each(
                    |((((((inter, act_gate), gate), up), sub), q), scale)| {
                        activation(inter, act_gate, gate, up);
                        let down_in: &[f32] = match &self.ffn_sub_norm {
                            Some(weights) => {
                                rms_norm(inter, weights, eps, sub);
                                sub
                            }
                            None => inter,
                        };
                        *scale = quantize_activations_int8_with_range(down_in, q, down_levels);
                    },
                );
            }
        });
        {
            let outs: &mut [&mut [f32]] = &mut [&mut s.ffn_out[..tokens * h]];
            let layers = [&self.down_proj];
            if block_scaled {
                forward_batch_q8(&layers, outs, &s.acts, &s.block_scales, tokens, threads);
            } else {
                forward_batch_int8(&layers, outs, &s.acts, &s.act_scales[..tokens], tokens, threads);
            }
        }
        pool.install(|| {
            s.x[..tokens * h].par_chunks_mut(h).zip(s.ffn_out.par_chunks(h)).for_each(|(x, f)| add_residual(x, f));
        });
    }
}
