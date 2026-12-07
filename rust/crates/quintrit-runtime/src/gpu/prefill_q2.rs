//! Batched prompt pass of a dense block-scaled (`Q2_0`) model on the GPU: a chunk of prompt tokens goes through the layers together, so that every weight
//! matrix is read and decoded once per tile of tokens instead of once per token (`quintrit-cuda`, `kernels/prefill_q2.cu`).
//!
//! The result is bit-identical to feeding the tokens one by one: the projections run the float arithmetic of the single-token kernel per token (the integer
//! lane sums and the order of the fused multiply-adds), every other kernel runs the arithmetic of the decode path per token, and token `t` of a chunk attends
//! only to the positions up to its own, whose keys and values the chunk has written before the attention runs. The head is not computed.
//!
//! Hybrid models take the pass of `gpu/qwen35/batch.rs`, mixture-of-experts models the one of `gpu/nemotron/batch.rs`.

use super::*;
use quintrit_cuda::{activation_pair_words, AttentionBatchWorkspace, BlockScaledKernels, PrefillQ2};

/// The buffers of a piece of a chunk (allocated on the first use of the batched pass).
pub(super) struct Q2BatchBuffers {
    /// Tokens that go through the layers together.
    pub(super) tokens: usize,
    h: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    acts: DeviceBuffer<u32>,
    qkv: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    attn_sub: Option<DeviceBuffer<f32>>,
    o_out: DeviceBuffer<f32>,
    gate_up: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    ffn_sub: Option<DeviceBuffer<f32>>,
    down_out: DeviceBuffer<f32>,
    pos: DeviceBuffer<i32>,
    ws: AttentionBatchWorkspace,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
}

impl Q2BatchBuffers {
    fn new(device: &Device, c: &ModelConfig, has_attn_sub: bool, has_ffn_sub: bool, n: usize) -> quintrit_cuda::Result<Q2BatchBuffers> {
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (hd, qh, kvh) = (c.head_dim, c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let widest = hidden.max(q_dim).max(inter);
        Ok(Q2BatchBuffers {
            tokens: n,
            h: device.alloc_zeroed(n * hidden)?,
            xn: device.alloc_zeroed(n * hidden)?,
            acts: device.alloc_zeroed(activation_pair_words(n, widest))?,
            qkv: device.alloc_zeroed(n * (q_dim + 2 * kv_dim))?,
            q: device.alloc_zeroed(n * q_dim)?,
            attn: device.alloc_zeroed(n * q_dim)?,
            attn_sub: if has_attn_sub { Some(device.alloc_zeroed(n * q_dim)?) } else { None },
            o_out: device.alloc_zeroed(n * hidden)?,
            gate_up: device.alloc_zeroed(n * 2 * inter)?,
            v: device.alloc_zeroed(n * inter)?,
            ffn_sub: if has_ffn_sub { Some(device.alloc_zeroed(n * inter)?) } else { None },
            down_out: device.alloc_zeroed(n * hidden)?,
            pos: device.alloc_zeroed(n)?,
            ws: AttentionBatchWorkspace::new(device, n, qh, hd)?,
            emb_pin: device.alloc_pinned(n * hidden)?,
            pos_pin: device.alloc_pinned(n)?,
        })
    }
}

impl GpuSession {
    /// [`GpuSession::prefill_chunk_f32`] for a dense block-scaled model.
    pub(super) fn prefill_chunk_q2(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        let model = self.model.clone();
        let c = &model.cfg;
        let hidden = c.hidden_size;
        self.check_chunk(embeddings.len(), pos0)?;
        let w = model.q2.as_ref().expect("a block-scaled model");
        let has_attn_sub = w.layers.iter().any(|l| l.attn_sub_norm.is_some());
        let has_ffn_sub = w.layers.iter().any(|l| l.ffn_sub_norm.is_some());
        if self.batch_q2.is_none() {
            self.batch_q2 = self.allocate_piece(|device, tokens| Q2BatchBuffers::new(device, c, has_attn_sub, has_ffn_sub, tokens))?;
        }
        let Some(piece) = self.batch_q2.as_ref().map(|b| b.tokens) else {
            for (t, row) in embeddings.chunks_exact(hidden).enumerate() {
                self.prefill_f32(row, pos0 + t)?;
            }
            return Ok(());
        };
        for (i, rows) in embeddings.chunks(piece * hidden).enumerate() {
            let (tokens, first) = (rows.len() / hidden, pos0 + i * piece);
            let b = self.batch_q2.as_mut().expect("allocated above");
            b.emb_pin.as_mut_slice()[..rows.len()].copy_from_slice(rows);
            for (t, p) in b.pos_pin.as_mut_slice()[..tokens].iter_mut().enumerate() {
                *p = (first + t) as i32;
            }
            b.emb_pin.copy_to_device_async(&b.h, rows.len(), &self.stream).map_err(err)?;
            b.pos_pin.copy_to_device_async(&b.pos, tokens, &self.stream).map_err(err)?;
            self.enqueue_chunk_q2(&model, tokens, first).map_err(err)?;
            // The pinned buffers are reused by the next piece.
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// Records the device work of a chunk, in the order of `enqueue_q2`.
    fn enqueue_chunk_q2(&self, model: &GpuModel, tokens: usize, pos0: usize) -> quintrit_cuda::Result<()> {
        let c = &model.cfg;
        let st = &self.stream;
        let w = model.q2.as_ref().expect("a block-scaled model");
        let b = self.batch_q2.as_ref().expect("allocated by prefill_chunk_f32");
        let k: &BlockScaledKernels = &w.kernels;
        let pq: &PrefillQ2 = &model.prefill_q2;
        let (hidden, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let rows = q_dim + 2 * kv_dim;
        let eps = c.rms_norm_eps;
        let attn_layout = AttentionLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, cache_len: self.context, max_len: pos0 + tokens };
        let mode = match c.rope.mode {
            RopeMode::Normal => GpuRopeMode::Interleaved,
            RopeMode::Neox => GpuRopeMode::HalfSplit,
        };
        let rope_layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims: model.rope_dims, mode, cache_len: self.context };
        let n = tokens * hidden;

        for (l, layer) in w.layers.iter().enumerate() {
            k.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            pq.quantize(st, &b.xn, &b.acts, tokens, hidden)?;
            pq.gemm(st, &layer.qkv, tokens, &b.acts, &b.qkv)?;
            if let Some(qb) = &layer.qkv_bias {
                model.quant_k.add_bias_f32(st, &b.qkv, qb, rows, tokens)?;
            }
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                pq.rms_norm_heads(st, tokens, &b.qkv, 0, rows, qn, qh, hd, eps)?;
                pq.rms_norm_heads(st, tokens, &b.qkv, q_dim, rows, kn, kvh, hd, eps)?;
            }
            pq.rope_kv(st, tokens, rope_layout, &b.qkv, &model.cos_sin, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            model.prefill_layer.attention_f32(st, tokens, attn_layout, model.attn_scale, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn, &b.pos, &b.ws)?;
            let o_src = if let Some(sub) = &layer.attn_sub_norm {
                let dst = b.attn_sub.as_ref().expect("attn_sub allocated");
                k.rms_norm_rows(st, &b.attn, 0, sub, dst, 0, tokens, q_dim, eps)?;
                dst
            } else {
                &b.attn
            };
            pq.quantize(st, o_src, &b.acts, tokens, q_dim)?;
            pq.gemm(st, &layer.o, tokens, &b.acts, &b.o_out)?;
            if let Some(ob) = &layer.o_bias {
                model.quant_k.add_bias_f32(st, &b.o_out, ob, hidden, tokens)?;
            }
            k.add(st, &b.h, &b.o_out, n)?;

            k.rms_norm_rows(st, &b.h, 0, &layer.ffn_norm, &b.xn, 0, tokens, hidden, eps)?;
            pq.quantize(st, &b.xn, &b.acts, tokens, hidden)?;
            pq.gemm(st, &layer.gate_up, tokens, &b.acts, &b.gate_up)?;
            match c.hidden_act {
                ActivationType::Silu => pq.swiglu(st, tokens, &b.gate_up, &b.v, inter)?,
                ActivationType::Relu2 => model.quant_k.relu2_f32(st, &b.gate_up, &b.v, inter, tokens)?,
            }
            let down_src = if let Some(sub) = &layer.ffn_sub_norm {
                let dst = b.ffn_sub.as_ref().expect("ffn_sub allocated");
                k.rms_norm_rows(st, &b.v, 0, sub, dst, 0, tokens, inter, eps)?;
                dst
            } else {
                &b.v
            };
            pq.quantize(st, down_src, &b.acts, tokens, inter)?;
            pq.gemm(st, &layer.down, tokens, &b.acts, &b.down_out)?;
            k.add(st, &b.h, &b.down_out, n)?;
        }
        // The hidden state after the last layer is not needed: the chunk has no head.
        Ok(())
    }
}
