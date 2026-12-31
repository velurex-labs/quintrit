//! Launchers of the layer kernels of the batched prompt pass (`kernels/prefill_layer.cu`): the kernels of [`crate::LayerKernels`] with a token dimension.
//! Each one does for every token of the batch what its counterpart does for one token, with the same arithmetic (the kernel bodies are shared), so the
//! results are bit-identical to the token-by-token path.
//!
//! A batch of `T` tokens is stored row-major, one row per token: the hidden state `[T][cols]` as `f32`, the quantized activations
//! `[T][act_stride(cols)]` as `i8` in the natural layout of [`crate::prefill`] with the code sums `[T]` and the scales `[T]`, the projection results `[T][rows]`
//! as `i32`, and the positions `[T]` as `i32` (read on the device).

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::gemv::Activation;
use crate::layer::{attention_chunk_positions, attention_shared_bytes, AttentionLayout, RopeKvLayout, RopeMode, ATTENTION_CHUNKS, ATTENTION_THREADS, MAX_CONTEXT, SHARED_LIMIT};
use crate::pack::act_stride;

/// Threads per block of the batched norm and quantization (with a norm) and the largest column count of each of its four instantiations.
const RMS_QUANT_THREADS: u32 = 256;
const RMS_QUANT_MAX_COLS: [usize; 4] = [12 * 256, 16 * 256, 28 * 256, 36 * 256];

/// Threads per block of the batched attention, with both accumulators, for the head dimensions 32, 64, 128 and 256 (see `ATTENTION_BATCH_ENTRY` in
/// `kernels/prefill_layer.cu`).
const BATCH_ATTENTION_THREADS: [u32; 4] = [ATTENTION_THREADS, ATTENTION_THREADS, 192, ATTENTION_THREADS];

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// Device memory of the batched attention next to its inputs: the workspace of the attention of one token ([`crate::AttentionWorkspace`]) once per token of
/// the batch.
pub struct AttentionBatchWorkspace {
    part: DeviceBuffer<f32>,
    arrivals: DeviceBuffer<u32>,
    tokens: usize,
    q_heads: usize,
    head_dim: usize,
}

impl AttentionBatchWorkspace {
    /// Allocates the workspace for batches of up to `tokens` tokens with `q_heads` heads of dimension `head_dim`.
    pub fn new(device: &Device, tokens: usize, q_heads: usize, head_dim: usize) -> Result<AttentionBatchWorkspace> {
        Ok(AttentionBatchWorkspace {
            part: device.alloc_zeroed(tokens * q_heads * ATTENTION_CHUNKS * (head_dim + 2))?,
            arrivals: device.alloc_zeroed(tokens * q_heads)?,
            tokens,
            q_heads,
            head_dim,
        })
    }
}

/// The loaded layer kernels of the batched pass of one device.
pub struct PrefillLayer {
    rms_quant: [Function; 4],
    rope_kv: Function,
    attention: [Function; 4],
    attention_f32: [Function; 4],
    attention_any: Function,
    attention_any_f32: Function,
    gated: Function,
    post_scale_copy_batch: Function,
    post_scale_gated_batch: Function,
    shared_limit: usize,
}

impl PrefillLayer {
    /// Loads the kernels.
    pub fn new(device: &Device) -> Result<PrefillLayer> {
        let module = device.module("prefill_layer")?;
        let shared_limit = SHARED_LIMIT.min(device.info().max_shared_memory_optin as usize);
        let with_shared = |name: &str| -> Result<Function> {
            let f = module.function(name)?;
            f.set_max_dynamic_shared(shared_limit as u32)?;
            Ok(f)
        };
        Ok(PrefillLayer {
            rms_quant: [
                with_shared("rms_quant_nat_p12")?,
                with_shared("rms_quant_nat_p16")?,
                with_shared("rms_quant_nat_p28")?,
                with_shared("rms_quant_nat_p36")?,
            ],
            rope_kv: module.function("rope_kv_batch")?,
            attention: [with_shared("attention_batch_h32")?, with_shared("attention_batch_h64")?, with_shared("attention_batch_h128")?, with_shared("attention_batch_h256")?],
            attention_f32: [
                with_shared("attention_batch_h32_f32")?,
                with_shared("attention_batch_h64_f32")?,
                with_shared("attention_batch_h128_f32")?,
                with_shared("attention_batch_h256_f32")?,
            ],
            attention_any: with_shared("attention_batch_any")?,
            attention_any_f32: with_shared("attention_batch_any_f32")?,
            gated: module.function("gated_batch")?,
            post_scale_copy_batch: module.function("post_scale_copy_batch")?,
            post_scale_gated_batch: module.function("post_scale_gated_batch")?,
            shared_limit,
        })
    }

    /// Normalization and quantization of `tokens` rows of `cols` floats (see [`crate::LayerKernels::rms_quant`]); the quantized rows go to `act`
    /// ([`act_stride`]`(cols)` values per token) together with the code sums and the scales of the tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_quant(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        gamma: Option<&DeviceBuffer<f32>>,
        act: &DeviceBuffer<i8>,
        act_sum: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        cols: usize,
        eps: f32,
        residual: Option<(&DeviceBuffer<i32>, f32)>,
    ) -> Result<()> {
        check_len(x, tokens * cols, "rms_quant input")?;
        check_len(act, tokens * act_stride(cols), "rms_quant output")?;
        check_len(act_sum, tokens, "act_sum")?;
        check_len(act_scale, tokens, "act_scale")?;
        if let Some(g) = gamma {
            check_len(g, cols, "norm weights")?;
        }
        if residual.is_some() && gamma.is_none() {
            return Err(Error::InvalidArgument("the residual add is fused with a norm only".into()));
        }
        if cols * 4 > self.shared_limit {
            return Err(Error::InvalidArgument(format!("{cols} columns exceed the shared memory of the normalization kernel")));
        }
        let (idx, threads) = if gamma.is_some() {
            let i = RMS_QUANT_MAX_COLS
                .iter()
                .position(|&m| cols <= m)
                .ok_or_else(|| Error::InvalidArgument(format!("a norm over {cols} columns is not supported (at most {})", RMS_QUANT_MAX_COLS[2])))?;
            (i, RMS_QUANT_THREADS)
        } else {
            (0, 1024)
        };
        let mut a = Args::new();
        a.buf(x);
        match gamma {
            Some(g) => a.buf(g),
            None => a.null(),
        };
        a.buf(act).buf(act_sum).buf(act_scale).push(cols as i32).push(eps).push(gamma.is_some() as i32);
        match residual {
            Some((d, ws)) => {
                check_len(d, tokens * cols, "residual delta")?;
                a.buf(d).push(ws)
            }
            None => a.null().push(0f32),
        };
        // SAFETY: the arguments match `rms_quant_nat_p<N>` and the buffers were checked above.
        unsafe { self.rms_quant[idx].launch(stream, (tokens as u32, 1, 1), (threads, 1, 1), (cols * 4) as u32, &a) }
    }

    /// Rotary embedding and KV append of `tokens` tokens whose positions are `pos_dev[0..tokens]` (see [`crate::LayerKernels::rope_kv`]); `qkv` holds the int32
    /// projection result of every token (`q | k | v`) and `q_out` receives the rotated queries.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: RopeKvLayout,
        qkv: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        scales: (f32, f32, f32),
        cos_sin: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
        q_out: &DeviceBuffer<f32>,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
    ) -> Result<()> {
        let hd = layout.head_dim;
        if hd == 0 || layout.rope_dims % 2 != 0 || layout.rope_dims > hd || layout.rope_dims == 0 {
            return Err(Error::InvalidArgument("rope: inconsistent head geometry".into()));
        }
        let cache_elems = layout.kv_heads * layout.cache_len * hd;
        check_len(qkv, tokens * (layout.q_heads + 2 * layout.kv_heads) * hd, "qkv")?;
        check_len(q_out, tokens * layout.q_heads * hd, "q output")?;
        check_len(k_cache, cache_elems, "key cache")?;
        check_len(v_cache, cache_elems, "value cache")?;
        check_len(cos_sin, layout.cache_len * layout.rope_dims, "cos/sin table")?;
        check_len(act_scale, tokens, "act_scale")?;
        check_len(pos_dev, tokens, "positions")?;
        let mut a = Args::new();
        a.buf(qkv).buf(act_scale).push(scales.0).push(scales.1).push(scales.2).buf(cos_sin).buf(pos_dev).buf(q_out).buf(k_cache).buf(v_cache);
        a.push(layout.q_heads as i32).push(layout.kv_heads as i32).push(hd as i32).push(layout.rope_dims as i32);
        a.push((layout.mode == RopeMode::HalfSplit) as i32).push(layout.cache_len as i32);
        // SAFETY: the arguments match `rope_kv_batch`; the positions must be below `cache_len` (the caller's contract, as for the cache).
        unsafe { self.rope_kv.launch(stream, (tokens as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Attention of `tokens` tokens at the positions `pos_dev[0..tokens]` over the cached positions up to their own, with the bitnet.cpp numerics (F16
    /// accumulator); `layout.max_len` is the largest context of the batch (the highest position plus one). The keys and values of the batch must be in the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
        workspace: &AttentionBatchWorkspace,
    ) -> Result<()> {
        self.attention_with(&self.attention, BATCH_ATTENTION_THREADS, stream, tokens, layout, scale, k_cache, v_cache, q, out, pos_dev, workspace)
    }

    /// [`PrefillLayer::attention`] with the arithmetic of upstream llama.cpp (F32 query and accumulator).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
        workspace: &AttentionBatchWorkspace,
    ) -> Result<()> {
        self.attention_with(&self.attention_f32, BATCH_ATTENTION_THREADS, stream, tokens, layout, scale, k_cache, v_cache, q, out, pos_dev, workspace)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_with(
        &self,
        functions: &[Function; 4],
        threads: [u32; 4],
        stream: &Stream,
        tokens: usize,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
        workspace: &AttentionBatchWorkspace,
    ) -> Result<()> {
        let f32_acc = std::ptr::eq(functions, &self.attention_f32);
        let idx = match layout.head_dim {
            32 => Some(0),
            64 => Some(1),
            128 => Some(2),
            256 => Some(3),
            hd if (2..=256).contains(&hd) && hd.is_multiple_of(2) => None,
            other => return Err(Error::InvalidArgument(format!("head dimension {other} is not supported (even 2..=256)"))),
        };
        if layout.kv_heads == 0 || layout.q_heads % layout.kv_heads != 0 {
            return Err(Error::InvalidArgument("the number of query heads must be a multiple of the number of key-value heads".into()));
        }
        if layout.max_len == 0 || layout.max_len > MAX_CONTEXT || layout.max_len > layout.cache_len {
            return Err(Error::InvalidArgument(format!("the attended context must be 1..={} and within the cache", MAX_CONTEXT.min(layout.cache_len))));
        }
        if workspace.q_heads < layout.q_heads || workspace.head_dim != layout.head_dim || workspace.tokens < tokens {
            return Err(Error::InvalidArgument("the attention workspace was made for another head geometry or a smaller batch".into()));
        }
        let cache_elems = layout.kv_heads * layout.cache_len * layout.head_dim;
        check_len(k_cache, cache_elems, "key cache")?;
        check_len(v_cache, cache_elems, "value cache")?;
        check_len(q, tokens * layout.q_heads * layout.head_dim, "query")?;
        check_len(out, tokens * layout.q_heads * layout.head_dim, "attention output")?;
        check_len(pos_dev, tokens, "positions")?;
        let Some(idx) = idx else {
            let chunk_positions = layout.max_len.min(if layout.sliding_window > 0 { layout.sliding_window } else { layout.max_len });
            let shared = ((2 * chunk_positions + 3) & !3) * 4;
            if shared > self.shared_limit {
                return Err(Error::InvalidArgument(format!("the attention needs {shared} bytes of shared memory, the limit is {}", self.shared_limit)));
            }
            let mut a = Args::new();
            a.buf(k_cache).buf(v_cache).buf(q).buf(out);
            a.push((layout.q_heads / layout.kv_heads) as i32).push(layout.head_dim as i32).push(layout.cache_len as i32).push(scale).buf(pos_dev);
            a.push(chunk_positions as i32).push(layout.q_heads as i32).push(layout.sliding_window as i32);
            let func = if f32_acc { &self.attention_any_f32 } else { &self.attention_any };
            // SAFETY: the arguments match `attention_batch_any*`.
            return unsafe { func.launch(stream, (layout.q_heads as u32, 1, tokens as u32), (ATTENTION_THREADS, 1, 1), shared as u32, &a) };
        };
        let chunk_positions = attention_chunk_positions(layout.cache_len, layout.max_len, layout.sliding_window);
        let shared = attention_shared_bytes(layout.head_dim, chunk_positions);
        if shared > self.shared_limit {
            return Err(Error::InvalidArgument(format!("the attention needs {shared} bytes of shared memory, the limit is {}", self.shared_limit)));
        }
        let mut a = Args::new();
        a.buf(k_cache).buf(v_cache).buf(q).buf(out).buf(&workspace.part).buf(&workspace.arrivals);
        a.push((layout.q_heads / layout.kv_heads) as i32).push(layout.cache_len as i32).push(scale).buf(pos_dev);
        a.push(chunk_positions as i32).push(layout.q_heads as i32).push(layout.sliding_window as i32);
        // SAFETY: the arguments match `attention_batch_h<HD>`; the positions read from `pos_dev` must be below `layout.max_len` (the caller's contract).
        unsafe {
            functions[idx].launch(stream, (layout.q_heads as u32, ATTENTION_CHUNKS as u32, tokens as u32), (threads[idx], 1, 1), shared as u32, &a)
        }
    }

    /// Gated activation of `tokens` tokens: `v = act(gate) * up` from the interleaved int32 projection result `gu` (`[token][2 * inter]`, activation sum
    /// already subtracted) with the weight scales of the gate and up matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn gated(
        &self,
        stream: &Stream,
        tokens: usize,
        inter: usize,
        gu: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        scales: (f32, f32),
        activation: Activation,
    ) -> Result<()> {
        check_len(gu, tokens * 2 * inter, "gate/up result")?;
        check_len(act_scale, tokens, "act_scale")?;
        check_len(v, tokens * inter, "gated output")?;
        let mut a = Args::new();
        let act_id = match activation {
            Activation::Silu => 0i32,
            Activation::Relu2 => 1i32,
            Activation::Gelu => 2i32,
        };
        a.buf(gu).buf(act_scale).buf(v).push(inter as i32).push(scales.0).push(scales.1).push(act_id);
        // SAFETY: the arguments match `gated_batch`.
        unsafe { self.gated.launch(stream, (inter.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Batched gated activation supporting SiLU (0), ReLU² (1), and `GGML_GELU_FP16` (2).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_act(
        &self,
        stream: &Stream,
        tokens: usize,
        inter: usize,
        gu: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        scales: (f32, f32),
        activation_id: i32,
    ) -> Result<()> {
        check_len(gu, tokens * 2 * inter, "gate/up result")?;
        check_len(act_scale, tokens, "act_scale")?;
        check_len(v, tokens * inter, "gated output")?;
        let mut a = Args::new();
        a.buf(gu).buf(act_scale).buf(v).push(inter as i32).push(scales.0).push(scales.1).push(activation_id);
        // SAFETY: the arguments match `gated_batch`.
        unsafe { self.gated.launch(stream, (inter.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Batched dequantization of `raw[t * cols + i]` by `post_scale(weight_scale, act_scale[t])` into `dst[t * dst_stride + dst_off + i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_scale_copy_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        raw: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        weight_scale: f32,
        dst: &DeviceBuffer<f32>,
        dst_stride: usize,
        dst_off: usize,
        cols: usize,
    ) -> Result<()> {
        check_len(raw, tokens * cols, "post_scale_copy_batch raw")?;
        check_len(act_scale, tokens, "post_scale_copy_batch act_scale")?;
        check_len(dst, tokens * dst_stride, "post_scale_copy_batch dst")?;
        let mut a = Args::new();
        a.buf(raw).buf(act_scale).push(weight_scale).buf(dst).push(dst_stride as i32).push(dst_off as i32).push(cols as i32);
        // SAFETY: the arguments match `post_scale_copy_batch`.
        unsafe { self.post_scale_copy_batch.launch(stream, (cols.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Batched gated activation of separately projected gate/up `pf.gemm` outputs with independent per-token scales.
    #[allow(clippy::too_many_arguments)]
    pub fn post_scale_gated_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        inter: usize,
        raw_gate: &DeviceBuffer<i32>,
        scale_gate: &DeviceBuffer<f32>,
        ws_gate: f32,
        raw_up: &DeviceBuffer<i32>,
        scale_up: &DeviceBuffer<f32>,
        ws_up: f32,
        activation_id: i32,
        dst: &DeviceBuffer<f32>,
    ) -> Result<()> {
        check_len(raw_gate, tokens * inter, "post_scale_gated_batch gate")?;
        check_len(scale_gate, tokens, "post_scale_gated_batch scale_gate")?;
        check_len(raw_up, tokens * inter, "post_scale_gated_batch up")?;
        check_len(scale_up, tokens, "post_scale_gated_batch scale_up")?;
        check_len(dst, tokens * inter, "post_scale_gated_batch dst")?;
        let mut a = Args::new();
        a.buf(raw_gate).buf(scale_gate).push(ws_gate).buf(raw_up).buf(scale_up).push(ws_up).push(activation_id).buf(dst).push(inter as i32);
        // SAFETY: the arguments match `post_scale_gated_batch`.
        unsafe { self.post_scale_gated_batch.launch(stream, (inter.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
