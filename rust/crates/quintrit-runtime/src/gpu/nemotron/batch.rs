//! Batched prompt pass of a Nemotron-H model on the GPU: a chunk of prompt tokens goes through the layers together. The result is bit-identical to feeding the
//! tokens one by one: the per-token operations run their single-token arithmetic per token, the two operations of a Mamba-2 layer that carry a state from token
//! to token (the convolution and the state update) run the tokens of a chunk in order, token `t` of a chunk attends only to the positions up to its own, and a
//! mixture-of-experts layer routes every token on its own and then computes the (token, expert) pairs grouped by expert, so that the weights of an expert are
//! read once for a tile of the tokens that chose it. The head is not computed. The states and the KV cache are those of the decode path, which continues from
//! them.
//!
//! A model of this family leaves little device memory free; like the other decoders it then works in smaller pieces of a chunk, or token by token
//! (`gpu/prefill.rs`).

use super::*;
use quintrit_cuda::pack::act_stride;
use quintrit_cuda::{activation_pair_words, expert_tile_words, AttentionBatchWorkspace, FastPrefillQ2, PinnedBuffer, PrefillHybrid, PrefillNemotron, PrefillQ2, EXPERT_TILE_ENTRIES};

/// Candidate piece sizes for the Fast Nemotron-H prompt pass, largest first.
pub(in crate::gpu) const FAST_PIECE_SIZES: [usize; 11] = [768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16];

/// The element counts of the buffers of a chunk of `tokens` tokens. The four work buffers are shared by the three kinds of layers, whose intermediate values
/// are never needed at the same time: `a` holds the input projection of a Mamba-2 layer, the q, k, v projection of an attention layer and the up projections
/// of the chosen experts; `b` the convolved channels and the down projections of the experts; `c` the output of the state update, the queries and the up
/// projection of the shared expert; `d` the gated values, the attention output and the down projection of the shared expert.
struct Sizes {
    hidden: usize,
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    acts: usize,
    acts2: usize,
    experts: usize,
    used: usize,
    /// Heads of a Mamba-2 layer (one step width and decay each).
    ssm_heads: usize,
    q_heads: usize,
    head_dim: usize,
}

impl Sizes {
    fn new(config: &ModelConfig, w: &NemotronWeights, tokens: usize) -> Sizes {
        let (t, hidden, hd) = (tokens, config.hidden_size, config.head_dim);
        let m = w.mamba;
        let (q_dim, kv_dim) = (w.n_head * hd, w.n_kv * hd);
        let (used, nf, shared) = (w.n_used, w.n_ff_exp, w.n_ff_shexp);
        let a = m.in_proj_rows().max(q_dim + 2 * kv_dim).max(used * nf);
        let b = m.channels().max(used * hidden);
        let c = m.d_inner.max(q_dim).max(shared);
        let d = m.d_inner.max(q_dim).max(hidden);
        let acts = activation_pair_words(t, hidden).max(activation_pair_words(t, m.d_inner)).max(activation_pair_words(t, q_dim));
        let acts2 = activation_pair_words(t * used, nf).max(activation_pair_words(t, shared));
        Sizes { hidden, a: t * a, b: t * b, c: t * c, d: t * d, acts, acts2, experts: w.n_experts, used, ssm_heads: w.mamba.n_head, q_heads: w.n_head, head_dim: hd }
    }
}

/// The buffers of a piece of a chunk (allocated on the first use of the batched pass).
pub(in crate::gpu) struct NemotronBatchBuffers {
    /// Tokens that go through the layers together.
    pub(in crate::gpu) tokens: usize,
    h: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    mix: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
    c: DeviceBuffer<f32>,
    d: DeviceBuffer<f32>,
    acts: Option<DeviceBuffer<u32>>,
    acts2: Option<DeviceBuffer<u32>>,
    fast_qs: Option<DeviceBuffer<i8>>,
    fast_ad: Option<DeviceBuffer<f32>>,
    logits: DeviceBuffer<f32>,
    chosen: DeviceBuffer<i32>,
    weights: DeviceBuffer<f32>,
    sp: DeviceBuffer<f32>,
    da: DeviceBuffer<f32>,
    entries: DeviceBuffer<i32>,
    tiles: DeviceBuffer<i32>,
    pos: DeviceBuffer<i32>,
    ws: Option<AttentionBatchWorkspace>,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
}

impl NemotronBatchBuffers {
    fn new(device: &Device, config: &ModelConfig, w: &NemotronWeights, exact: bool, t: usize) -> quintrit_cuda::Result<NemotronBatchBuffers> {
        let s = Sizes::new(config, w, t);
        let entries = t * s.used;
        let f = |len: usize| device.alloc_zeroed::<f32>(len);
        let i = |len: usize| device.alloc_zeroed::<i32>(len);
        let widest = s.hidden.max(w.mamba.d_inner).max(s.q_heads * s.head_dim).max(w.n_ff_shexp);
        let tc_moe = !exact && FastPrefillQ2::supports_rows(w.n_ff_exp) && FastPrefillQ2::supports_rows(s.hidden);
        let need_exact_acts = exact || !tc_moe || !FastPrefillQ2::supports_rows(w.mamba.in_proj_rows());
        let fast_qs_len = (t * act_stride(widest)).max(entries * act_stride(w.n_ff_exp));
        let fast_ad_len = (t * (widest / 32)).max(entries * (w.n_ff_exp / 32));
        Ok(NemotronBatchBuffers {
            tokens: t,
            h: f(t * s.hidden)?,
            xn: f(t * s.hidden)?,
            mix: f(t * s.hidden)?,
            a: f(s.a)?,
            b: f(s.b)?,
            c: f(s.c)?,
            d: f(s.d)?,
            acts: if need_exact_acts { Some(device.alloc_zeroed(s.acts)?) } else { None },
            acts2: if exact || !tc_moe { Some(device.alloc_zeroed(s.acts2)?) } else { None },
            fast_qs: if !exact { Some(device.alloc_zeroed(fast_qs_len)?) } else { None },
            fast_ad: if !exact { Some(device.alloc_zeroed(fast_ad_len)?) } else { None },
            logits: f(t * s.experts)?,
            chosen: i(entries)?,
            weights: f(entries)?,
            sp: f(t * s.ssm_heads)?,
            da: f(t * s.ssm_heads)?,
            entries: i(entries)?,
            tiles: i(expert_tile_words(entries, s.experts, EXPERT_TILE_ENTRIES))?,
            pos: i(t)?,
            ws: if exact { Some(AttentionBatchWorkspace::new(device, t, s.q_heads, s.head_dim)?) } else { None },
            emb_pin: device.alloc_pinned(t * s.hidden)?,
            pos_pin: device.alloc_pinned(t)?,
        })
    }
}

impl GpuSession {
    /// [`GpuSession::prefill_chunk_f32`] for a Nemotron-H model (the embedding rows as F32 values).
    pub(in crate::gpu) fn prefill_chunk_nemotron(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        let model = self.model.clone();
        let w = model.nemotron.as_ref().ok_or("not a Nemotron-H model")?;
        let c = &model.cfg;
        let hidden = c.hidden_size;
        self.check_chunk(embeddings.len(), pos0)?;
        if self.batch_nm.is_none() {
            let exact = model.is_exact();
            self.batch_nm = self.allocate_piece(if exact { &super::super::prefill::PIECE_SIZES } else { &FAST_PIECE_SIZES }, |device, tokens| NemotronBatchBuffers::new(device, c, w, exact, tokens))?;
        }
        let Some(piece) = self.batch_nm.as_ref().map(|b| b.tokens) else {
            for (t, row) in embeddings.chunks_exact(hidden).enumerate() {
                self.prefill_f32(row, pos0 + t)?;
            }
            return Ok(());
        };
        for (i, rows) in embeddings.chunks(piece * hidden).enumerate() {
            let (tokens, first) = (rows.len() / hidden, pos0 + i * piece);
            let b = self.batch_nm.as_mut().expect("allocated above");
            b.emb_pin.as_mut_slice()[..rows.len()].copy_from_slice(rows);
            for (t, p) in b.pos_pin.as_mut_slice()[..tokens].iter_mut().enumerate() {
                *p = (first + t) as i32;
            }
            b.emb_pin.copy_to_device_async(&b.h, rows.len(), &self.stream).map_err(err)?;
            b.pos_pin.copy_to_device_async(&b.pos, tokens, &self.stream).map_err(err)?;
            self.enqueue_chunk_nemotron(&model, tokens, first).map_err(err)?;
            // The pinned buffers are reused by the next piece.
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// Records the device work of `tokens` tokens from the position `pos0` on, in the order of `enqueue_nemotron`.
    fn enqueue_chunk_nemotron(&self, model: &GpuModel, tokens: usize, pos0: usize) -> quintrit_cuda::Result<()> {
        let w = model.nemotron.as_ref().expect("a Nemotron-H model");
        let b = self.batch_nm.as_ref().expect("the buffers of a chunk");
        let states = self.nm.as_ref().expect("the buffers of a Nemotron-H model");
        let (k, nem) = (&w.kernels, &w.nem);
        let pn: &PrefillNemotron = &w.batch;
        let pq: &PrefillQ2 = &model.prefill_q2;
        let ph: &PrefillHybrid = &model.prefill_hybrid;
        let c = &model.cfg;
        let st = &self.stream;
        let hidden = c.hidden_size;
        let hd = c.head_dim;
        let (nq, nkv) = (w.n_head, w.n_kv);
        let q_dim = nq * hd;
        let eps = c.rms_norm_eps;
        let ml = w.mamba;
        let di = ml.d_inner;
        let gsz = di / ml.n_group;
        let (ne, nf, used, shared) = (w.n_experts, w.n_ff_exp, w.n_used, w.n_ff_shexp);
        let entries = tokens * used;
        let attn_layout = AttentionLayout { q_heads: nq, kv_heads: nkv, head_dim: hd, cache_len: self.context, max_len: pos0 + tokens, sliding_window: 0 };
        let start = pos0 == 0;

        let run_q2 = |m: &BlockScaledMatrix, src: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, cols: usize| -> quintrit_cuda::Result<()> {
            if let (Some(fpq), Some(fqs), Some(fad)) = (&model.fast_prefill_q2, &b.fast_qs, &b.fast_ad) {
                if FastPrefillQ2::supports_rows(m.rows()) {
                    fpq.quantize(st, src, fqs, fad, tokens, cols)?;
                    return fpq.gemm(st, m, tokens, fqs, fad, out);
                }
            }
            let acts = b.acts.as_ref().expect("exact acts allocated");
            pq.quantize(st, src, acts, tokens, cols)?;
            pq.gemm(st, m, tokens, acts, out)
        };

        for layer in &w.layers {
            if let Some(fk) = &model.fast_q2 {
                fk.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            } else {
                k.rms_norm_rows(st, &b.h, 0, &layer.attn_norm, &b.xn, 0, tokens, hidden, eps)?;
            }
            match &layer.mixer {
                NMixer::Mamba(m) => {
                    run_q2(&m.in_proj, &b.xn, &b.a, hidden)?;
                    if let Some(fh) = &model.fast_hybrid {
                        fh.mamba_conv_batch(st, tokens, ml, &b.a, &states.conv_states[m.rec_index], &m.conv_w, &m.conv_b, &b.b, start)?;
                        fh.mamba_dt_batch(st, tokens, ml, &b.a, &m.dt_bias, &m.a, &b.sp, &b.da)?;
                        fh.mamba_scan_batch(st, tokens, ml, &states.ssm_states[m.rec_index], &b.b, &b.sp, &b.da, &m.d, &b.c, start)?;
                        pn.swiglu(st, tokens, &b.a, ml.in_proj_rows(), &b.c, &b.d, di)?;
                        fh.rms_norm_groups_batch(st, tokens, &b.d, &m.norm, ml.n_group, gsz, eps)?;
                    } else {
                        pn.conv(st, tokens, ml, &b.a, &states.conv_states[m.rec_index], &m.conv_w, &m.conv_b, &b.b, start)?;
                        pn.step_widths(st, tokens, ml, &b.a, &m.dt_bias, &m.a, &b.sp, &b.da)?;
                        pn.scan(st, tokens, ml, &states.ssm_states[m.rec_index], &b.b, &b.sp, &b.da, &m.d, &b.c, start)?;
                        pn.swiglu(st, tokens, &b.a, ml.in_proj_rows(), &b.c, &b.d, di)?;
                        pn.rms_norm_groups(st, tokens, &b.d, &m.norm, ml.n_group, gsz, eps)?;
                    }
                    run_q2(&m.out, &b.d, &b.mix, di)?;
                }
                NMixer::Attention(m) => {
                    let cache = m.attn_index;
                    run_q2(&m.qkv, &b.xn, &b.a, hidden)?;
                    pn.kv_append(st, tokens, &b.a, &b.pos, &b.c, &self.k_cache[cache], &self.v_cache[cache], nkv, hd, self.context, q_dim)?;
                    self.enqueue_attention_batch(tokens, attn_layout, true, &self.k_cache[cache], &self.v_cache[cache], &b.c, &b.d, &b.pos, b.ws.as_ref())?;
                    run_q2(&m.o, &b.d, &b.mix, q_dim)?;
                }
                NMixer::Moe(m) => {
                    if let Some(fh) = &model.fast_hybrid {
                        fh.gemv_f32(st, tokens, &m.router, &b.xn, &b.logits, 0, ne, ne, hidden)?;
                    } else {
                        ph.gemv_f32(st, tokens, &m.router, &b.xn, &b.logits, 0, ne, ne, hidden)?;
                    }
                    pn.route(st, tokens, &b.logits, &m.probs_bias, &b.chosen, &b.weights, ne, used, w.norm_weights, w.weights_scale)?;
                    pn.group(st, &b.chosen, &b.entries, &b.tiles, entries, ne, EXPERT_TILE_ENTRIES)?;
                    if let (Some(fpq), Some(fqs), Some(fad)) = (&model.fast_prefill_q2, &b.fast_qs, &b.fast_ad) {
                        if FastPrefillQ2::supports_rows(nf) && FastPrefillQ2::supports_rows(hidden) {
                            fpq.quantize(st, &b.xn, fqs, fad, tokens, hidden)?;
                            fpq.gemm_experts(st, &m.up, entries, &b.tiles, &b.entries, fqs, fad, used, &b.a, nf)?;
                            if FastPrefillQ2::supports_rows(shared) {
                                fpq.gemm(st, &m.shared_up, tokens, fqs, fad, &b.c)?;
                            } else {
                                let acts = b.acts.as_ref().expect("acts allocated");
                                pq.quantize(st, &b.xn, acts, tokens, hidden)?;
                                pq.gemm(st, &m.shared_up, tokens, acts, &b.c)?;
                            }
                            if let Some(fk) = &model.fast_q2 {
                                fk.act_q8_quant(st, &b.a, fqs, fad, entries, nf, act_stride(nf), 0)?;
                                fpq.gemm_experts(st, &m.down, entries, &b.tiles, &b.entries, fqs, fad, 1, &b.b, hidden)?;
                                fk.act_q8_quant(st, &b.c, fqs, fad, tokens, shared, act_stride(shared), 0)?;
                                fpq.gemm(st, &m.shared_down, tokens, fqs, fad, &b.d)?;
                            } else {
                                nem.relu_sqr(st, &b.a, entries * nf)?;
                                fpq.quantize(st, &b.a, fqs, fad, entries, nf)?;
                                fpq.gemm_experts(st, &m.down, entries, &b.tiles, &b.entries, fqs, fad, 1, &b.b, hidden)?;
                                nem.relu_sqr(st, &b.c, tokens * shared)?;
                                run_q2(&m.shared_down, &b.c, &b.d, shared)?;
                            }
                            pn.combine(st, tokens, &b.b, &b.weights, &b.d, &b.mix, hidden, used)?;
                        } else {
                            let acts = b.acts.as_ref().expect("exact acts allocated");
                            let acts2 = b.acts2.as_ref().expect("exact acts2 allocated");
                            pq.quantize(st, &b.xn, acts, tokens, hidden)?;
                            pq.gemm_experts(st, &m.up, entries, &b.tiles, &b.entries, acts, used, &b.a, nf)?;
                            nem.relu_sqr(st, &b.a, entries * nf)?;
                            pq.quantize(st, &b.a, acts2, entries, nf)?;
                            pq.gemm_experts(st, &m.down, entries, &b.tiles, &b.entries, acts2, 1, &b.b, hidden)?;
                            pq.gemm(st, &m.shared_up, tokens, acts, &b.c)?;
                            nem.relu_sqr(st, &b.c, tokens * shared)?;
                            pq.quantize(st, &b.c, acts2, tokens, shared)?;
                            pq.gemm(st, &m.shared_down, tokens, acts2, &b.d)?;
                            pn.combine(st, tokens, &b.b, &b.weights, &b.d, &b.mix, hidden, used)?;
                        }
                    } else {
                        let acts = b.acts.as_ref().expect("exact acts allocated");
                        let acts2 = b.acts2.as_ref().expect("exact acts2 allocated");
                        pq.quantize(st, &b.xn, acts, tokens, hidden)?;
                        pq.gemm_experts(st, &m.up, entries, &b.tiles, &b.entries, acts, used, &b.a, nf)?;
                        nem.relu_sqr(st, &b.a, entries * nf)?;
                        pq.quantize(st, &b.a, acts2, entries, nf)?;
                        pq.gemm_experts(st, &m.down, entries, &b.tiles, &b.entries, acts2, 1, &b.b, hidden)?;
                        pq.gemm(st, &m.shared_up, tokens, acts, &b.c)?;
                        nem.relu_sqr(st, &b.c, tokens * shared)?;
                        pq.quantize(st, &b.c, acts2, tokens, shared)?;
                        pq.gemm(st, &m.shared_down, tokens, acts2, &b.d)?;
                        pn.combine(st, tokens, &b.b, &b.weights, &b.d, &b.mix, hidden, used)?;
                    }
                }
            }
            k.add(st, &b.h, &b.mix, tokens * hidden)?;
        }
        // The hidden state after the last layer is not needed: the chunk has no head.
        Ok(())
    }
}
