//! Batched prompt pass of a dense block-scaled (`Q2_0`) model on the GPU: a chunk of prompt tokens goes through the layers together, so that every weight
//! matrix is read and decoded once per tile of tokens instead of once per token (`quintrit-cuda`, `kernels/prefill_q2.cu`).
//!
//! The result is bit-identical to feeding the tokens one by one: the projections run the float arithmetic of the single-token kernel per token (the integer
//! lane sums and the order of the fused multiply-adds), every other kernel runs the arithmetic of the decode path per token, and token `t` of a chunk attends
//! only to the positions up to its own, whose keys and values the chunk has written before the attention runs. The head is not computed.
//!
//! Hybrid models take the pass of `gpu/qwen35/batch.rs`, mixture-of-experts models the one of `gpu/nemotron/batch.rs`.

use super::*;
use quintrit_cuda::pack::act_stride;
use quintrit_cuda::{activation_pair_words, AttentionBatchWorkspace, BlockScaledKernels, PrefillQ2};

/// The buffers of a piece of a chunk (allocated on the first use of the batched pass).
pub(super) struct Q2BatchBuffers {
    /// Tokens that go through the layers together.
    pub(super) tokens: usize,
    h: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    acts: Option<DeviceBuffer<u32>>,
    fast_qs: Option<DeviceBuffer<i8>>,
    fast_ad: Option<DeviceBuffer<f32>>,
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
    ws: Option<AttentionBatchWorkspace>,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
}

impl Q2BatchBuffers {
    fn new(device: &Device, c: &ModelConfig, has_attn_sub: bool, has_ffn_sub: bool, exact: bool, n: usize) -> quintrit_cuda::Result<Q2BatchBuffers> {
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (hd, qh, kvh) = (c.head_dim, c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let widest = hidden.max(q_dim).max(inter);
        Ok(Q2BatchBuffers {
            tokens: n,
            h: device.alloc_zeroed(n * hidden)?,
            xn: device.alloc_zeroed(n * hidden)?,
            acts: if exact { Some(device.alloc_zeroed(activation_pair_words(n, widest))?) } else { None },
            fast_qs: if !exact { Some(device.alloc_zeroed(n * act_stride(widest))?) } else { None },
            fast_ad: if !exact { Some(device.alloc_zeroed(n * (widest / 32))?) } else { None },
            qkv: device.alloc_zeroed(n * (q_dim + 2 * kv_dim))?,
            q: device.alloc_zeroed(n * q_dim)?,
            attn: device.alloc_zeroed(n * q_dim)?,
            attn_sub: if exact && has_attn_sub { Some(device.alloc_zeroed(n * q_dim)?) } else { None },
            o_out: device.alloc_zeroed(n * hidden)?,
            gate_up: device.alloc_zeroed(n * 2 * inter)?,
            v: device.alloc_zeroed(n * inter)?,
            ffn_sub: if exact && has_ffn_sub { Some(device.alloc_zeroed(n * inter)?) } else { None },
            down_out: device.alloc_zeroed(n * hidden)?,
            pos: device.alloc_zeroed(n)?,
            ws: if exact { Some(AttentionBatchWorkspace::new(device, n, qh, hd)?) } else { None },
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
            let exact = model.is_exact();
            self.batch_q2 = self.allocate_piece(&super::prefill::PIECE_SIZES, |device, tokens| Q2BatchBuffers::new(device, c, has_attn_sub, has_ffn_sub, exact, tokens))?;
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

        if let (Some(fk), Some(fpq)) = (&model.fast_q2, &model.fast_prefill_q2) {
            let fqs = b.fast_qs.as_ref().expect("fast_qs allocated");
            let fad = b.fast_ad.as_ref().expect("fast_ad allocated");
            for (l, layer) in w.layers.iter().enumerate() {
                let prev_delta = if l == 0 { None } else { Some(&b.down_out) };
                fk.rms_norm_q8_quant(st, &b.h, Some(&layer.attn_norm), prev_delta, fqs, fad, tokens, hidden, act_stride(hidden), eps)?;
                fpq.gemm(st, &layer.qkv, tokens, fqs, fad, &b.qkv)?;
                if let Some(qb) = &layer.qkv_bias {
                    model.quant_k.add_bias_f32(st, &b.qkv, qb, rows, tokens)?;
                }
                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    if hidden == 2560 && qh == 32 && kvh == 8 && hd == 128 {
                        pq.rms_norm_heads_fast(st, tokens, &b.qkv, 0, rows, qn, qh, hd, eps)?;
                        pq.rms_norm_heads_fast(st, tokens, &b.qkv, q_dim, rows, kn, kvh, hd, eps)?;
                    } else {
                        pq.rms_norm_heads(st, tokens, &b.qkv, 0, rows, qn, qh, hd, eps)?;
                        pq.rms_norm_heads(st, tokens, &b.qkv, q_dim, rows, kn, kvh, hd, eps)?;
                    }
                }
                pq.rope_kv(st, tokens, rope_layout, &b.qkv, &model.cos_sin, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
                self.enqueue_attention_batch(tokens, attn_layout, true, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn, &b.pos, b.ws.as_ref())?;
                fk.rms_norm_q8_quant(st, &b.attn, layer.attn_sub_norm.as_ref(), None, fqs, fad, tokens, q_dim, act_stride(q_dim), eps)?;
                fpq.gemm(st, &layer.o, tokens, fqs, fad, &b.o_out)?;
                if let Some(ob) = &layer.o_bias {
                    model.quant_k.add_bias_f32(st, &b.o_out, ob, hidden, tokens)?;
                }
                fk.rms_norm_q8_quant(st, &b.h, Some(&layer.ffn_norm), Some(&b.o_out), fqs, fad, tokens, hidden, act_stride(hidden), eps)?;
                fpq.gemm(st, &layer.gate_up, tokens, fqs, fad, &b.gate_up)?;
                if layer.ffn_sub_norm.is_none() {
                    let act_mode = match c.hidden_act {
                        ActivationType::Silu => 1,
                        ActivationType::Relu2 => 2,
                    };
                    fk.act_q8_quant(st, &b.gate_up, fqs, fad, tokens, inter, act_stride(inter), act_mode)?;
                } else {
                    match c.hidden_act {
                        ActivationType::Silu => pq.swiglu(st, tokens, &b.gate_up, &b.v, inter)?,
                        ActivationType::Relu2 => model.quant_k.relu2_f32(st, &b.gate_up, &b.v, inter, tokens)?,
                    }
                    fk.rms_norm_q8_quant(st, &b.v, layer.ffn_sub_norm.as_ref(), None, fqs, fad, tokens, inter, act_stride(inter), eps)?;
                }
                fpq.gemm(st, &layer.down, tokens, fqs, fad, &b.down_out)?;
            }
            return Ok(());
        }

        let acts = b.acts.as_ref().expect("exact acts allocated");
        for (l, layer) in w.layers.iter().enumerate() {
            k.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            pq.quantize(st, &b.xn, acts, tokens, hidden)?;
            pq.gemm(st, &layer.qkv, tokens, acts, &b.qkv)?;
            if let Some(qb) = &layer.qkv_bias {
                model.quant_k.add_bias_f32(st, &b.qkv, qb, rows, tokens)?;
            }
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                pq.rms_norm_heads(st, tokens, &b.qkv, 0, rows, qn, qh, hd, eps)?;
                pq.rms_norm_heads(st, tokens, &b.qkv, q_dim, rows, kn, kvh, hd, eps)?;
            }
            pq.rope_kv(st, tokens, rope_layout, &b.qkv, &model.cos_sin, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            self.enqueue_attention_batch(tokens, attn_layout, true, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn, &b.pos, b.ws.as_ref())?;
            let o_src = if let Some(sub) = &layer.attn_sub_norm {
                let dst = b.attn_sub.as_ref().expect("attn_sub allocated");
                k.rms_norm_rows(st, &b.attn, 0, sub, dst, 0, tokens, q_dim, eps)?;
                dst
            } else {
                &b.attn
            };
            pq.quantize(st, o_src, acts, tokens, q_dim)?;
            pq.gemm(st, &layer.o, tokens, acts, &b.o_out)?;
            if let Some(ob) = &layer.o_bias {
                model.quant_k.add_bias_f32(st, &b.o_out, ob, hidden, tokens)?;
            }
            k.add(st, &b.h, &b.o_out, n)?;

            k.rms_norm_rows(st, &b.h, 0, &layer.ffn_norm, &b.xn, 0, tokens, hidden, eps)?;
            pq.quantize(st, &b.xn, acts, tokens, hidden)?;
            pq.gemm(st, &layer.gate_up, tokens, acts, &b.gate_up)?;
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
            pq.quantize(st, down_src, acts, tokens, inter)?;
            pq.gemm(st, &layer.down, tokens, acts, &b.down_out)?;
            k.add(st, &b.h, &b.down_out, n)?;
        }
        // The hidden state after the last layer is not needed: the chunk has no head.
        Ok(())
    }
}
