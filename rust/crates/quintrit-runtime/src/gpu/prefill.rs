//! Batched prompt pass of the GPU decoder: a chunk of prompt tokens goes through the layers together (layer by layer), so that every weight matrix is read and
//! decoded once per chunk instead of once per token and the projections run on the integer tensor cores (`quintrit-cuda`, `kernels/prefill.cu`).
//!
//! The result is bit-identical to feeding the tokens one by one: the projections are exact integer arithmetic, every other kernel runs the arithmetic of the
//! decode path per token (`kernels/prefill_layer.cu` shares the kernel bodies), and token `t` of a chunk attends only to the positions up to its own, whose
//! keys and values the chunk has written before the attention runs (token `t` depends on the layer's input of earlier tokens only through the cache).
//!
//! The buffers of a chunk are allocated on the first use of the pass. When the free device memory does not hold them, the pass of every kind of model works in
//! smaller pieces of a chunk, or token by token ([`PIECE_SIZES`]).
//!
//! Only models with per-tensor weight scales (`I2_S`, uniformly scaled `TQ1_0` / `TQ2_0`) take this path; block-scaled, hybrid and mixture-of-experts models
//! have their own (`gpu/prefill_q2.rs`, `gpu/qwen35/batch.rs`, `gpu/nemotron/batch.rs`). The head is not computed (the logits of a prompt position are never read; the last token of a prompt goes through
//! [`GpuSession::forward`]).

use super::*;
use quintrit_cuda::pack::act_stride;
use quintrit_cuda::{AttentionBatchWorkspace, PrefillLayer};

/// Tokens of a chunk of the batched prompt pass.
pub const PREFILL_CHUNK: usize = 256;

/// Tokens that go through the layers together, largest first: the first whose buffers fit into the free device memory is used.
const PIECE_SIZES: [usize; 8] = [PREFILL_CHUNK, 192, 128, 96, 64, 48, 32, 16];
/// Device memory left free next to the buffers of a piece, in bytes.
const MARGIN: u64 = 8 << 20;

/// What `new` makes for the largest piece size whose allocations succeed and leave [`MARGIN`] bytes of the device free; `None` when not even the smallest
/// one does. An error other than running out of memory is returned.
fn largest_piece<B>(device: &Device, new: impl Fn(usize) -> quintrit_cuda::Result<B>) -> Result<Option<B>, String> {
    for tokens in PIECE_SIZES {
        match new(tokens) {
            Ok(buffers) => {
                if device.memory_info().map_err(err)?.0 >= MARGIN {
                    return Ok(Some(buffers));
                }
            }
            // Free memory is not necessarily allocatable, and other users of the device may take it at any time.
            Err(e) if e.is_out_of_memory() => {}
            Err(e) => return Err(err(e)),
        }
    }
    Ok(None)
}

/// Rows a batched projection needs to be a multiple of (see [`quintrit_cuda::prefill::GEMM_ROW_TILE`]).
const ROW_TILE: usize = quintrit_cuda::prefill::GEMM_ROW_TILE;

/// The buffers of a piece of a chunk (allocated on the first use of the batched pass).
pub(super) struct BatchBuffers {
    /// Tokens that go through the layers together.
    tokens: usize,
    h: DeviceBuffer<f32>,
    act: DeviceBuffer<i8>,
    act_sum: DeviceBuffer<i32>,
    act_scale: DeviceBuffer<f32>,
    qkv: DeviceBuffer<i32>,
    qkv_f32: Option<DeviceBuffer<f32>>,
    q: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    o_out: DeviceBuffer<i32>,
    gu: DeviceBuffer<i32>,
    v: DeviceBuffer<f32>,
    act_ff: DeviceBuffer<i8>,
    sum_ff: DeviceBuffer<i32>,
    down_out: DeviceBuffer<i32>,
    pos: DeviceBuffer<i32>,
    ws: AttentionBatchWorkspace,
    emb_pin: PinnedBuffer<f32>,
    pos_pin: PinnedBuffer<i32>,
}

impl BatchBuffers {
    fn new(device: &Device, c: &ModelConfig, need_qkv_f32: bool, n: usize) -> quintrit_cuda::Result<BatchBuffers> {
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (hd, qh, kvh) = (c.head_dim, c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let act_cols = act_stride(hidden).max(act_stride(q_dim));
        Ok(BatchBuffers {
            tokens: n,
            h: device.alloc_zeroed(n * hidden)?,
            act: device.alloc_zeroed(n * act_cols)?,
            act_sum: device.alloc_zeroed(n)?,
            act_scale: device.alloc_zeroed(n)?,
            qkv: device.alloc_zeroed(n * (q_dim + 2 * kv_dim))?,
            qkv_f32: if need_qkv_f32 { Some(device.alloc_zeroed(n * (q_dim + 2 * kv_dim))?) } else { None },
            q: device.alloc_zeroed(n * q_dim)?,
            attn: device.alloc_zeroed(n * q_dim)?,
            o_out: device.alloc_zeroed(n * hidden)?,
            gu: device.alloc_zeroed(n * 2 * inter)?,
            v: device.alloc_zeroed(n * inter)?,
            act_ff: device.alloc_zeroed(n * act_stride(inter))?,
            sum_ff: device.alloc_zeroed(n)?,
            down_out: device.alloc_zeroed(n * hidden)?,
            pos: device.alloc_zeroed(n)?,
            ws: AttentionBatchWorkspace::new(device, n, qh, hd)?,
            emb_pin: device.alloc_pinned(n * hidden)?,
            pos_pin: device.alloc_pinned(n)?,
        })
    }
}

impl GpuModel {
    /// True when the batched prompt pass runs this model: per-tensor weight scales and projections whose row counts tile the kernel
    /// ([`GpuSession::prefill_chunk`]), or a dense block-scaled, hybrid or mixture-of-experts model ([`GpuSession::prefill_chunk_f32`]).
    /// `QUINTRIT_CUDA_BATCH_PREFILL=0` turns it off.
    pub fn batched_prefill_supported(&self) -> bool {
        let c = &self.cfg;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (q_dim, kv_dim) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
        if std::env::var("QUINTRIT_CUDA_BATCH_PREFILL").is_ok_and(|v| v == "0") {
            return false;
        }
        // A dense block-scaled model takes the pass of gpu/prefill_q2.rs, a hybrid model the one of gpu/qwen35/batch.rs, a Nemotron-H model the one of
        // gpu/nemotron/batch.rs, a model with per-tensor scales the one of this module.
        let own_pass = self.q2.is_some() || self.hybrid.is_some() || self.nemotron.is_some();
        own_pass || (!self.layers.is_empty() && [q_dim + 2 * kv_dim, hidden, 2 * inter].iter().all(|r| r % ROW_TILE == 0))
    }
}

impl GpuSession {
    /// True when [`GpuSession::prefill_chunk`] can be used.
    pub fn batched_prefill_supported(&self) -> bool {
        self.model.batched_prefill_supported()
    }

    /// Runs `embeddings.len() / hidden` prompt tokens (their F16 embedding rows, at most [`PREFILL_CHUNK`]) at the positions `pos0..` through all layers
    /// together, without the head. The cache it writes is the one the same tokens fed one by one write; the positions before `pos0` must be in the cache.
    /// When the free device memory does not hold the buffers of the whole chunk, the rows are taken in smaller pieces, or one by one
    /// ([`GpuSession::prefill_piece_tokens`]).
    pub fn prefill_chunk(&mut self, embeddings: &[u16], pos0: usize) -> Result<(), String> {
        let model = self.model.clone();
        if !model.batched_prefill_supported() || model.q2.is_some() || model.hybrid.is_some() || model.nemotron.is_some() {
            return Err("the batched prompt pass of a model with per-tensor scales does not support this model".into());
        }
        let c = &model.cfg;
        let hidden = c.hidden_size;
        self.check_chunk(embeddings.len(), pos0)?;
        let need_qkv_f32 = model.layers.iter().any(|l| l.q_norm.is_some() || l.qkv_bias.is_some());
        if self.batch.is_none() {
            self.batch = self.allocate_piece(|device, tokens| BatchBuffers::new(device, c, need_qkv_f32, tokens))?;
        }
        let Some(piece) = self.batch.as_ref().map(|b| b.tokens) else {
            for (t, row) in embeddings.chunks_exact(hidden).enumerate() {
                self.prefill(row, pos0 + t)?;
            }
            return Ok(());
        };
        for (i, rows) in embeddings.chunks(piece * hidden).enumerate() {
            let (tokens, first) = (rows.len() / hidden, pos0 + i * piece);
            let b = self.batch.as_mut().expect("allocated above");
            for (o, &e) in b.emb_pin.as_mut_slice().iter_mut().zip(rows) {
                *o = f16_to_f32(e);
            }
            for (t, p) in b.pos_pin.as_mut_slice()[..tokens].iter_mut().enumerate() {
                *p = (first + t) as i32;
            }
            b.emb_pin.copy_to_device_async(&b.h, rows.len(), &self.stream).map_err(err)?;
            b.pos_pin.copy_to_device_async(&b.pos, tokens, &self.stream).map_err(err)?;
            self.enqueue_chunk(&model, tokens, first).map_err(err)?;
            // The pinned buffers are reused by the next piece.
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// The tokens that go through the layers together in this session: the size of the buffers the batched pass has allocated, [`PREFILL_CHUNK`] unless the
    /// device was short of memory. `None` before the first chunk and while the free memory holds no buffers at all (the tokens are then fed one by one).
    pub fn prefill_piece_tokens(&self) -> Option<usize> {
        let dense = self.batch.as_ref().map(|b| b.tokens).or_else(|| self.batch_q2.as_ref().map(|b| b.tokens));
        dense.or_else(|| self.batch_hy.as_ref().map(|b| b.tokens)).or_else(|| self.batch_nm.as_ref().map(|b| b.tokens))
    }

    /// The buffers of the batched pass for the largest piece of a chunk that fits into the free device memory, made by `new`; `None` when not even the
    /// smallest one does.
    pub(super) fn allocate_piece<B>(&mut self, new: impl Fn(&Device, usize) -> quintrit_cuda::Result<B>) -> Result<Option<B>, String> {
        // The graphs of a decoded token are created first, so that the buffers only take memory that decoding does not need: the graphs of a large model
        // take more than the margin. Without room for them the tokens are fed one by one, which creates the graph it needs or reports that it cannot.
        if self.model.use_graph {
            for head in [true, false] {
                match self.create_graph(head) {
                    Ok(()) => {}
                    Err(e) if e.is_out_of_memory() => return Ok(None),
                    Err(e) => return Err(err(e)),
                }
            }
        }
        let device = &self.model.device;
        largest_piece(device, |tokens| new(device, tokens))
    }

    /// The batched pass of a dense block-scaled, hybrid or mixture-of-experts model, whose embedding rows are F32 values (dequantized or computed on the
    /// host): at most [`PREFILL_CHUNK`] rows at the positions `pos0..` through all layers together, without the head. The cache (and the recurrent states of a
    /// hybrid or mixture-of-experts model) it writes are those the same tokens fed one by one write; the positions before `pos0` must be in the cache.
    /// When the free device memory does not hold the buffers of the whole chunk, the rows are taken in smaller pieces, or one by one
    /// ([`GpuSession::prefill_piece_tokens`]).
    pub fn prefill_chunk_f32(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        if !self.model.batched_prefill_supported() {
            return Err("the batched prompt pass does not support this model".into());
        }
        if self.model.nemotron.is_some() {
            self.prefill_chunk_nemotron(embeddings, pos0)
        } else if self.model.hybrid.is_some() {
            self.prefill_chunk_hybrid(embeddings, pos0)
        } else if self.model.q2.is_some() {
            self.prefill_chunk_q2(embeddings, pos0)
        } else {
            self.prefill_chunk_per_tensor_f32(embeddings, pos0)
        }
    }

    /// Batched prompt pass for a per-tensor-scale model whose embedding rows are supplied as F32 values (host-dequantized
    /// `Q2_0`/`Q8_0`/`Q4_0`/`Q6_K`/`BF16`).
    fn prefill_chunk_per_tensor_f32(&mut self, embeddings: &[f32], pos0: usize) -> Result<(), String> {
        let model = self.model.clone();
        let c = &model.cfg;
        let hidden = c.hidden_size;
        self.check_chunk(embeddings.len(), pos0)?;
        let need_qkv_f32 = model.layers.iter().any(|l| l.q_norm.is_some() || l.qkv_bias.is_some());
        if self.batch.is_none() {
            self.batch = self.allocate_piece(|device, tokens| BatchBuffers::new(device, c, need_qkv_f32, tokens))?;
        }
        let Some(piece) = self.batch.as_ref().map(|b| b.tokens) else {
            for (t, row) in embeddings.chunks_exact(hidden).enumerate() {
                self.prefill_f32(row, pos0 + t)?;
            }
            return Ok(());
        };
        for (i, rows) in embeddings.chunks(piece * hidden).enumerate() {
            let (tokens, first) = (rows.len() / hidden, pos0 + i * piece);
            let b = self.batch.as_mut().expect("allocated above");
            b.emb_pin.as_mut_slice()[..rows.len()].copy_from_slice(rows);
            for (t, p) in b.pos_pin.as_mut_slice()[..tokens].iter_mut().enumerate() {
                *p = (first + t) as i32;
            }
            b.emb_pin.copy_to_device_async(&b.h, rows.len(), &self.stream).map_err(err)?;
            b.pos_pin.copy_to_device_async(&b.pos, tokens, &self.stream).map_err(err)?;
            self.enqueue_chunk(&model, tokens, first).map_err(err)?;
            self.stream.synchronize().map_err(err)?;
        }
        Ok(())
    }

    /// The token count of a chunk of `len` embedding values at the position `pos0`, checked against the chunk size and the context window.
    pub(super) fn check_chunk(&self, len: usize, pos0: usize) -> Result<usize, String> {
        let hidden = self.model.cfg.hidden_size;
        if len == 0 || len % hidden != 0 {
            return Err(format!("the embeddings of a chunk are whole rows of {hidden} values"));
        }
        let tokens = len / hidden;
        if tokens > PREFILL_CHUNK {
            return Err(format!("a chunk holds at most {PREFILL_CHUNK} tokens"));
        }
        if pos0 + tokens > self.context {
            return Err(format!("positions {pos0}..{} are outside the GPU context window of {} positions", pos0 + tokens, self.context));
        }
        Ok(tokens)
    }

    /// Records the device work of a chunk.
    fn enqueue_chunk(&self, model: &GpuModel, tokens: usize, pos0: usize) -> quintrit_cuda::Result<()> {
        let c = &model.cfg;
        let st = &self.stream;
        let b = self.batch.as_ref().expect("allocated by prefill_chunk");
        let pl: &PrefillLayer = &model.prefill_layer;
        let pf = &model.prefill;
        let (hidden, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let (q_dim, kv_dim) = (qh * hd, kvh * hd);
        let eps = c.rms_norm_eps;
        let activation = match c.hidden_act {
            ActivationType::Silu => Activation::Silu,
            ActivationType::Relu2 => Activation::Relu2,
        };
        let rows = q_dim + 2 * kv_dim;
        let n = model.layers.len();
        let attn_layout = AttentionLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, cache_len: self.context, max_len: pos0 + tokens };
        let rope_mode = {
            let rope = RopeConfig { freq_base: c.rope_theta, n_dims: c.rope.n_dims.min(hd), ..c.rope };
            match rope.mode {
                RopeMode::Normal => GpuRopeMode::Interleaved,
                RopeMode::Neox => GpuRopeMode::HalfSplit,
            }
        };
        let rope_layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims: model.rope_dims, mode: rope_mode, cache_len: self.context };

        pl.rms_quant(st, tokens, &b.h, Some(&model.layers[0].attn_norm), &b.act, &b.act_sum, &b.act_scale, hidden, eps, None)?;
        for (l, w) in model.layers.iter().enumerate() {
            pf.gemm(st, rows, hidden, tokens, &w.qkv, &b.act, &b.act_sum, &b.qkv)?;
            if w.q_norm.is_some() || w.qkv_bias.is_some() {
                let qkv_f = b.qkv_f32.as_ref().expect("allocated for qk_norm/qkv_bias");
                model.quant_k.post_scale_bias_qkv(st, &b.qkv, &b.act_scale, (w.ws.q, w.ws.k, w.ws.v), w.qkv_bias.as_ref(), qkv_f, q_dim, kv_dim, tokens)?;
                if let (Some(qn), Some(kn)) = (&w.q_norm, &w.k_norm) {
                    model.prefill_q2.rms_norm_heads(st, tokens, qkv_f, 0, rows, qn, qh, hd, eps)?;
                    model.prefill_q2.rms_norm_heads(st, tokens, qkv_f, q_dim, rows, kn, kvh, hd, eps)?;
                }
                model.prefill_q2.rope_kv(st, tokens, rope_layout, qkv_f, &model.cos_sin, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            } else {
                pl.rope_kv(st, tokens, rope_layout, &b.qkv, &b.act_scale, (w.ws.q, w.ws.k, w.ws.v), &model.cos_sin, &b.pos, &b.q, &self.k_cache[l], &self.v_cache[l])?;
            }
            if c.numerics == Numerics::LlamaCpp {
                pl.attention_f32(st, tokens, attn_layout, model.attn_scale, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn, &b.pos, &b.ws)?;
            } else {
                pl.attention(st, tokens, attn_layout, model.attn_scale, &self.k_cache[l], &self.v_cache[l], &b.q, &b.attn, &b.pos, &b.ws)?;
            }
            pl.rms_quant(st, tokens, &b.attn, w.attn_sub_norm.as_ref(), &b.act, &b.act_sum, &b.act_scale, q_dim, eps, None)?;
            pf.gemm(st, hidden, q_dim, tokens, &w.o, &b.act, &b.act_sum, &b.o_out)?;
            if let Some(ob) = &w.o_bias {
                model.quant_k.residual_add_bias(st, &b.h, &b.o_out, &b.act_scale, w.ws.o, ob, hidden, tokens)?;
                pl.rms_quant(st, tokens, &b.h, Some(&w.ffn_norm), &b.act, &b.act_sum, &b.act_scale, hidden, eps, None)?;
            } else {
                pl.rms_quant(st, tokens, &b.h, Some(&w.ffn_norm), &b.act, &b.act_sum, &b.act_scale, hidden, eps, Some((&b.o_out, w.ws.o)))?;
            }
            pf.gemm(st, 2 * inter, hidden, tokens, &w.gate_up, &b.act, &b.act_sum, &b.gu)?;
            pl.gated(st, tokens, inter, &b.gu, &b.act_scale, &b.v, (w.ws.gate, w.ws.up), activation)?;
            pl.rms_quant(st, tokens, &b.v, w.ffn_sub_norm.as_ref(), &b.act_ff, &b.sum_ff, &b.act_scale, inter, eps, None)?;
            pf.gemm(st, hidden, inter, tokens, &w.down, &b.act_ff, &b.sum_ff, &b.down_out)?;
            if l + 1 < n {
                pl.rms_quant(st, tokens, &b.h, Some(&model.layers[l + 1].attn_norm), &b.act, &b.act_sum, &b.act_scale, hidden, eps, Some((&b.down_out, w.ws.down)))?;
            }
        }
        // The hidden state after the last layer is not needed: the chunk has no head.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quintrit_cuda::Error;

    fn failing(code: i32) -> Error {
        Error::Driver { call: "cuMemAlloc", code, message: String::new() }
    }

    #[test]
    fn the_largest_piece_that_can_be_allocated_is_chosen() {
        let Ok(device) = Device::open(0) else {
            eprintln!("skipped: no supported GPU");
            return;
        };
        let up_to = |limit: usize| move |tokens: usize| if tokens > limit { Err(failing(2)) } else { Ok(tokens) };
        assert_eq!(largest_piece(&device, up_to(PREFILL_CHUNK)), Ok(Some(PREFILL_CHUNK)));
        assert_eq!(largest_piece(&device, up_to(100)), Ok(Some(96)));
        assert_eq!(largest_piece(&device, up_to(16)), Ok(Some(16)));
        assert_eq!(largest_piece(&device, up_to(15)), Ok(None));
        // Any other error of the driver is not a shortage of memory.
        assert!(largest_piece(&device, |_| Err::<usize, _>(failing(1))).is_err());
    }
}
