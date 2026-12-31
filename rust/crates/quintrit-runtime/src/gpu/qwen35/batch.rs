//! Batched prompt pass of a hybrid (Qwen3.5) model on the GPU: a chunk of prompt tokens goes through the layers together. The result is bit-identical to feeding
//! the tokens one by one: the per-token operations run their single-token arithmetic per token, the two operations of a Gated DeltaNet layer that carry a state
//! from token to token (the convolution and the recurrence) run the tokens of the chunk in order, and token `t` of a chunk attends only to the positions up to
//! its own. The head is not computed. The states and the KV cache are those of the decode path, which continues from them.

use super::*;
use quintrit_cuda::pack::act_stride;
use quintrit_cuda::{activation_pair_words, AttentionBatchWorkspace, FastPrefillQ2, PinnedBuffer, PrefillHybrid, PrefillQ2};

/// The buffers of a piece of a chunk (allocated on the first use of the batched pass).
pub(in crate::gpu) struct HybridBatchBuffers {
    /// Tokens that go through the layers together.
    pub(in crate::gpu) tokens: usize,
    pub(super) h: DeviceBuffer<f32>,
    pub(super) xn: DeviceBuffer<f32>,
    mix: DeviceBuffer<f32>,
    t: DeviceBuffer<f32>,
    acts: Option<DeviceBuffer<u32>>,
    fast_qs: Option<DeviceBuffer<i8>>,
    fast_ad: Option<DeviceBuffer<f32>>,
    pa: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    beta_raw: DeviceBuffer<f32>,
    alpha_raw: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    conv_out: DeviceBuffer<f32>,
    recur: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    gu: DeviceBuffer<f32>,
    inter: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    pos: DeviceBuffer<i32>,
    ws: Option<AttentionBatchWorkspace>,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
}

impl HybridBatchBuffers {
    fn new(device: &Device, config: &ModelConfig, w: &HybridWeights, exact: bool, n: usize) -> quintrit_cuda::Result<HybridBatchBuffers> {
        let (hidden, inter, hd) = (config.hidden_size, config.intermediate_size, config.head_dim);
        let (nq, nkv) = (config.num_attention_heads, config.num_key_value_heads);
        let (nv, ch, value_dim) = w
            .recurrent
            .iter()
            .fold((1, 1, 1), |(a, b, c), l| (a.max(l.v_heads), b.max(l.channels()), c.max(l.v_heads * l.head_dim)));
        let widest = w.widest;
        let alloc = |len: usize| device.alloc_zeroed::<f32>(n * len);
        Ok(HybridBatchBuffers {
            tokens: n,
            h: alloc(hidden)?,
            xn: alloc(hidden)?,
            mix: alloc(hidden)?,
            t: alloc(widest)?,
            acts: if exact { Some(device.alloc_zeroed(activation_pair_words(n, widest))?) } else { None },
            fast_qs: if !exact { Some(device.alloc_zeroed(n * act_stride(widest))?) } else { None },
            fast_ad: if !exact { Some(device.alloc_zeroed(n * (widest / 32))?) } else { None },
            pa: alloc(ch.max(2 * nq * hd))?,
            z: alloc(value_dim)?,
            beta_raw: alloc(nv)?,
            alpha_raw: alloc(nv)?,
            beta: alloc(nv)?,
            gate: alloc(nv)?,
            conv_out: alloc(ch)?,
            recur: alloc(value_dim)?,
            gated: alloc(value_dim)?,
            qkv: alloc((nq + 2 * nkv) * hd)?,
            gu: alloc(2 * inter)?,
            inter: alloc(inter)?,
            q: alloc(nq * hd)?,
            attn: alloc(nq * hd)?,
            pos: device.alloc_zeroed(n)?,
            ws: if exact { Some(AttentionBatchWorkspace::new(device, n, nq, hd)?) } else { None },
            emb_pin: device.alloc_pinned(n * hidden)?,
            pos_pin: device.alloc_pinned(n)?,
        })
    }
}

impl GpuSession {
    /// [`GpuSession::prefill_chunk_f32`] for a hybrid model (the embedding rows as F32 values).
    pub(in crate::gpu) fn prefill_chunk_hybrid(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        let model = self.model.clone();
        let w = model.hybrid.as_ref().ok_or("not a hybrid model")?;
        let c = &model.cfg;
        let hidden = c.hidden_size;
        self.check_chunk(embeddings.len(), pos0)?;
        if self.batch_hy.is_none() {
            let exact = model.is_exact();
            self.batch_hy = self.allocate_piece(&super::super::prefill::PIECE_SIZES, |device, tokens| HybridBatchBuffers::new(device, c, w, exact, tokens))?;
        }
        let Some(piece) = self.batch_hy.as_ref().map(|b| b.tokens) else {
            for (t, row) in embeddings.chunks_exact(hidden).enumerate() {
                self.prefill_f32(row, pos0 + t)?;
            }
            return Ok(());
        };
        for (i, rows) in embeddings.chunks(piece * hidden).enumerate() {
            let (tokens, first) = (rows.len() / hidden, pos0 + i * piece);
            let b = self.batch_hy.as_mut().expect("allocated above");
            b.emb_pin.as_mut_slice()[..rows.len()].copy_from_slice(rows);
            for (t, p) in b.pos_pin.as_mut_slice()[..tokens].iter_mut().enumerate() {
                *p = (first + t) as i32;
            }
            b.emb_pin.copy_to_device_async(&b.h, rows.len(), &self.stream).map_err(err)?;
            b.pos_pin.copy_to_device_async(&b.pos, tokens, &self.stream).map_err(err)?;
            self.enqueue_chunk_hybrid(&model, tokens, first).map_err(err)?;
            // The pinned buffers are reused by the next piece.
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// [`GpuSession::q35_proj`] for the tokens of a chunk: row `r` of token `t` to `out[out_off + t * out_stride + r]`.
    #[allow(clippy::too_many_arguments)]
    fn q35_proj_batch(
        &self,
        p: &GProj,
        prev: Option<&GProj>,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
    ) -> quintrit_cuda::Result<()> {
        let b = self.batch_hy.as_ref().expect("the buffers of a chunk");
        let pq: &PrefillQ2 = &self.model.prefill_q2;
        let ph: &PrefillHybrid = &self.model.prefill_hybrid;
        let st = &self.stream;
        let shared = prev.filter(|q| same_input(q, p));
        if let (Some(fh), Some(fpq), Some(h), GWeights::Ternary(m)) = (&self.model.fast_hybrid, &self.model.fast_prefill_q2, &p.had, &p.w) {
            if FastPrefillQ2::supports_rows(m.rows()) && h.block >= 32 {
                let fqs = b.fast_qs.as_ref().expect("fast_qs allocated");
                let fad = b.fast_ad.as_ref().expect("fast_ad allocated");
                if !shared.is_some_and(|q| matches!(q.w, GWeights::Ternary(_))) {
                    fh.hadamard_q8_quant(st, tokens, x, fqs, fad, p.cols, act_stride(p.cols), h.block, h.signs.as_deref(), h.perm)?;
                }
                return fpq.gemm_into(st, m, tokens, fqs, fad, out, out_off, out_stride);
            }
        }
        let src = match &p.had {
            Some(h) => {
                if shared.is_none() {
                    if let (Some(fh), true) = (&self.model.fast_hybrid, h.block >= 32) {
                        fh.hadamard(st, tokens, x, &b.t, p.cols, h.block, h.signs.as_deref(), h.perm)?;
                    } else {
                        ph.hadamard(st, tokens, x, &b.t, p.cols, h.block, h.signs.as_deref(), h.perm)?;
                    }
                }
                &b.t
            }
            None => x,
        };
        match &p.w {
            GWeights::Ternary(m) => {
                if let Some(fpq) = &self.model.fast_prefill_q2 {
                    if FastPrefillQ2::supports_rows(m.rows()) {
                        let fqs = b.fast_qs.as_ref().expect("fast_qs allocated");
                        let fad = b.fast_ad.as_ref().expect("fast_ad allocated");
                        if !shared.is_some_and(|q| matches!(q.w, GWeights::Ternary(_))) {
                            fpq.quantize(st, src, fqs, fad, tokens, p.cols)?;
                        }
                        return fpq.gemm_into(st, m, tokens, fqs, fad, out, out_off, out_stride);
                    }
                }
                let acts = b.acts.as_ref().expect("exact acts allocated");
                if !shared.is_some_and(|q| matches!(q.w, GWeights::Ternary(_))) {
                    pq.quantize(st, src, acts, tokens, p.cols)?;
                }
                pq.gemm_into(st, m, tokens, acts, out, out_off, out_stride)
            }
            GWeights::F32(m) => match &self.model.fast_hybrid {
                Some(fh) => fh.gemv_f32(st, tokens, m, src, out, out_off, out_stride, p.rows, p.cols),
                None => ph.gemv_f32(st, tokens, m, src, out, out_off, out_stride, p.rows, p.cols),
            },
            GWeights::Bf16(m) => match &self.model.fast_hybrid {
                Some(fh) => fh.gemv_bf16(st, tokens, m, src, out, out_off, out_stride, p.rows, p.cols),
                None => ph.gemv_bf16(st, tokens, m, src, out, out_off, out_stride, p.rows, p.cols),
            },
            GWeights::Q8(_) => Err(quintrit_cuda::Error::Unsupported("Q8_0 projections are only used in the single-token MTP path".into())),
            GWeights::Q4_0(_) => Err(quintrit_cuda::Error::Unsupported("Q4_0 projections are only used in the single-token MTP path".into())),
        }
    }

    /// Records the device work of a chunk, in the order of `enqueue_qwen35`.
    fn enqueue_chunk_hybrid(&self, model: &GpuModel, tokens: usize, pos0: usize) -> quintrit_cuda::Result<()> {
        let w = model.hybrid.as_ref().expect("a hybrid model");
        let b = self.batch_hy.as_ref().expect("the buffers of a chunk");
        let states = self.hy.as_ref().expect("the buffers of a hybrid model");
        let k = &w.kernels;
        let pq: &PrefillQ2 = &model.prefill_q2;
        let ph: &PrefillHybrid = &model.prefill_hybrid;
        let c = &model.cfg;
        let st = &self.stream;
        let (hidden, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (nq, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (nq * hd, nkv * hd);
        let qkv_rows = q_dim + 2 * kv_dim;
        let eps = c.rms_norm_eps;
        let mode = match c.rope.mode {
            RopeMode::Normal => GpuRopeMode::Interleaved,
            RopeMode::Neox => GpuRopeMode::HalfSplit,
        };
        let attn_layout = AttentionLayout { q_heads: nq, kv_heads: nkv, head_dim: hd, cache_len: self.context, max_len: pos0 + tokens, sliding_window: 0 };
        let rope_layout = RopeKvLayout { q_heads: nq, kv_heads: nkv, head_dim: hd, rope_dims: model.rope_dims, mode, cache_len: self.context };
        let start = pos0 == 0;
        let n = tokens * hidden;

        for layer in &w.layers {
            if let Some(fk) = &model.fast_q2 {
                fk.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            } else {
                k.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            }
            match &layer.mixer {
                GMixer::DeltaNet(m) => {
                    let l = m.layout;
                    let value_dim = l.v_heads * l.head_dim;
                    self.q35_proj_batch(&m.qkv, None, tokens, &b.xn, &b.pa, 0, l.channels())?;
                    self.q35_proj_batch(&m.z, Some(&m.qkv), tokens, &b.xn, &b.z, 0, value_dim)?;
                    self.q35_proj_batch(&m.beta, Some(&m.z), tokens, &b.xn, &b.beta_raw, 0, l.v_heads)?;
                    self.q35_proj_batch(&m.alpha, Some(&m.beta), tokens, &b.xn, &b.alpha_raw, 0, l.v_heads)?;
                    if let Some(fh) = &model.fast_hybrid {
                        fh.gdn_gates(st, tokens, &b.beta_raw, &b.alpha_raw, &m.dt_bias, &m.a, &b.beta, &b.gate, l.v_heads)?;
                        fh.gdn_conv_batch(st, tokens, l, &b.pa, &states.conv_states[m.rec_index], &m.conv_w, &b.conv_out, start)?;
                        fh.gdn_l2_norm(st, tokens, l, &b.conv_out, eps)?;
                        fh.gdn_recur_batch(st, tokens, l, &states.ssm_states[m.rec_index], &b.conv_out, &b.beta, &b.gate, &b.recur, start)?;
                        fh.gdn_gated_norm(st, tokens, l, &b.recur, &m.norm, &b.z, &b.gated, eps)?;
                    } else {
                        ph.gates(st, tokens, &b.beta_raw, &b.alpha_raw, &m.dt_bias, &m.a, &b.beta, &b.gate, l.v_heads)?;
                        ph.conv(st, tokens, l, &b.pa, &states.conv_states[m.rec_index], &m.conv_w, &b.conv_out, start)?;
                        ph.l2_norm(st, tokens, l, &b.conv_out, eps)?;
                        ph.recurrence(st, tokens, l, &states.ssm_states[m.rec_index], &b.conv_out, &b.beta, &b.gate, &b.recur, start)?;
                        ph.gated_norm(st, tokens, l, &b.recur, &m.norm, &b.z, &b.gated, eps)?;
                    }
                    self.q35_proj_batch(&m.out, None, tokens, &b.gated, &b.mix, 0, hidden)?;
                }
                GMixer::Attention(m) => {
                    let cache = m.attn_index;
                    self.q35_proj_batch(&m.q, None, tokens, &b.xn, &b.pa, 0, 2 * q_dim)?;
                    self.q35_proj_batch(&m.k, Some(&m.q), tokens, &b.xn, &b.qkv, q_dim, qkv_rows)?;
                    self.q35_proj_batch(&m.v, Some(&m.k), tokens, &b.xn, &b.qkv, q_dim + kv_dim, qkv_rows)?;
                    if let Some(fh) = &model.fast_hybrid {
                        fh.norm_joint(st, tokens, &b.pa, &m.q_norm, &b.qkv, nq, hd, eps, 2 * q_dim, qkv_rows)?;
                    } else {
                        ph.norm_joint(st, tokens, &b.pa, &m.q_norm, &b.qkv, nq, hd, eps, 2 * q_dim, qkv_rows)?;
                    }
                    pq.rms_norm_heads(st, tokens, &b.qkv, q_dim, qkv_rows, &m.k_norm, nkv, hd, eps)?;
                    pq.rope_kv(st, tokens, rope_layout, &b.qkv, &model.cos_sin, &b.pos, &b.q, &self.k_cache[cache], &self.v_cache[cache])?;
                    self.enqueue_attention_batch(tokens, attn_layout, true, &self.k_cache[cache], &self.v_cache[cache], &b.q, &b.attn, &b.pos, b.ws.as_ref())?;
                    if let Some(fh) = &model.fast_hybrid {
                        fh.attn_gate(st, tokens, &b.attn, &b.pa, nq, hd)?;
                    } else {
                        ph.attention_gate(st, tokens, &b.attn, &b.pa, nq, hd)?;
                    }
                    self.q35_proj_batch(&m.o, None, tokens, &b.attn, &b.mix, 0, hidden)?;
                }
            }
            k.add(st, &b.h, &b.mix, n)?;
            if let Some(fk) = &model.fast_q2 {
                fk.rms_norm_rows(st, &b.h, 0, &layer.post_norm, &b.xn, 0, tokens, hidden, eps)?;
            } else {
                k.rms_norm_rows(st, &b.h, 0, &layer.post_norm, &b.xn, 0, tokens, hidden, eps)?;
            }
            self.q35_proj_batch(&layer.gate_up, None, tokens, &b.xn, &b.gu, 0, 2 * inter)?;
            if let (Some(fk), Some(fpq), None, GWeights::Ternary(m)) = (&model.fast_q2, &model.fast_prefill_q2, &layer.down.had, &layer.down.w) {
                if FastPrefillQ2::supports_rows(m.rows()) {
                    let fqs = b.fast_qs.as_ref().expect("fast_qs allocated");
                    let fad = b.fast_ad.as_ref().expect("fast_ad allocated");
                    fk.act_q8_quant(st, &b.gu, fqs, fad, tokens, inter, act_stride(inter), 1)?;
                    fpq.gemm_into(st, m, tokens, fqs, fad, &b.mix, 0, hidden)?;
                } else {
                    pq.swiglu(st, tokens, &b.gu, &b.inter, inter)?;
                    self.q35_proj_batch(&layer.down, None, tokens, &b.inter, &b.mix, 0, hidden)?;
                }
            } else {
                pq.swiglu(st, tokens, &b.gu, &b.inter, inter)?;
                self.q35_proj_batch(&layer.down, None, tokens, &b.inter, &b.mix, 0, hidden)?;
            }
            k.add(st, &b.h, &b.mix, n)?;
        }
        // The hidden state after the last layer is not needed: the chunk has no head.
        Ok(())
    }
}
