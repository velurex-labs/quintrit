//! Launchers of the kernels of the batched prompt pass of block-scaled (`Q2_0`) models (`kernels/prefill_q2.cu`): the kernels of [`crate::q2`] with a token
//! dimension. The result of every token equals the one of the corresponding kernel of [`crate::BlockScaledKernels`] for that token.
//!
//! A batch of `T` tokens is stored row-major, one row per token: the projection results `[T][rows]` as `f32`, the quantized activations in the pair layout of
//! [`PrefillQ2::quantize`] ([`activation_pair_words`] words).

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::layer::{RopeKvLayout, RopeMode};
use crate::nemotron::BlockScaledExperts;
use crate::prefill_nemotron::expert_tile_bound;
use crate::q2::{BlockScaledMatrix, ACT_BLOCK};

/// The (rows, tokens) per thread the projection is instantiated for.
const SHAPES: [(usize, usize); 3] = [(2, 16), (4, 8), (4, 4)];
/// The (rows, tokens) per thread of the projection of the experts.
const EXPERT_SHAPE: (usize, usize) = (2, 16);
/// Entries of one expert a tile of [`PrefillQ2::gemm_experts`] holds: the tile size for [`crate::PrefillNemotron::group`].
pub const EXPERT_TILE_ENTRIES: usize = EXPERT_SHAPE.1;
/// Activation blocks of a group of four weight blocks and the words of the activation pairs of one token and group (`kernels/prefill_q2.cu`).
const GROUP_BLOCKS: usize = 20;
const GROUP_WORDS: usize = 8 * GROUP_BLOCKS * 2;
/// Shared memory of one token and group (the lanes spaced 176 bytes apart).
const STAGE_BYTES: usize = 8 * (GROUP_BLOCKS * 8 + 16);

/// Shared memory of a block of the projection: the digit table and two stages of `tt` tokens.
const fn shared_bytes(tt: usize) -> usize {
    1024 + 2 * tt * STAGE_BYTES
}

/// Words (`u32`) of the quantized activations of `tokens` rows of `cols` values in the pair layout of the batched projection.
pub fn activation_pair_words(tokens: usize, cols: usize) -> usize {
    tokens * (cols / ACT_BLOCK).div_ceil(GROUP_BLOCKS) * GROUP_WORDS
}

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// The loaded kernels of the batched pass of block-scaled models on one device.
pub struct PrefillQ2 {
    /// (rows per thread, tokens per thread, kernel)
    gemm: Vec<(usize, usize, Function)>,
    /// The projection of the experts of a mixture-of-experts layer ([`EXPERT_SHAPE`]).
    gemm_experts: Function,
    quant: Function,
    rms_norm_heads: Function,
    rms_norm_heads_fast: Function,
    rope_kv: Function,
    swiglu: Function,
}

impl PrefillQ2 {
    /// Loads the kernels.
    pub fn new(device: &Device) -> Result<PrefillQ2> {
        let module = device.module("prefill_q2")?;
        let load = |prefix: &str, (r, tt): (usize, usize)| -> Result<Function> {
            let f = module.function(&format!("{prefix}_r{r}_t{tt}"))?;
            f.set_max_dynamic_shared(shared_bytes(tt) as u32)?;
            Ok(f)
        };
        let mut gemm = Vec::new();
        for (r, tt) in SHAPES {
            gemm.push((r, tt, load("gemm_q2", (r, tt))?));
        }
        Ok(PrefillQ2 {
            gemm,
            gemm_experts: load("gemm_q2_experts", EXPERT_SHAPE)?,
            quant: module.function("q8_quant_pairs")?,
            rms_norm_heads: module.function("rms_norm_heads_batch")?,
            rms_norm_heads_fast: module.function("rms_norm_heads_fast_batch")?,
            rope_kv: module.function("rope_kv_f32_batch")?,
            swiglu: module.function("swiglu_f32_batch")?,
        })
    }

    /// The (rows, tokens) per thread used for a batch of `tokens` tokens.
    pub fn tile(tokens: usize) -> (usize, usize) {
        match tokens {
            0..=4 => (4, 4),
            5..=8 => (4, 8),
            _ => (2, 16),
        }
    }

    /// `Q8_0` quantization of `tokens` rows of `cols` values (a multiple of 32) of `x` into the pair layout the batched projection reads: the codes and the
    /// scale of every block of 32 as [`crate::BlockScaledKernels::quantize`] computes them, stored as described in `kernels/prefill_q2.cu`.
    pub fn quantize(&self, stream: &Stream, x: &DeviceBuffer<f32>, acts: &DeviceBuffer<u32>, tokens: usize, cols: usize) -> Result<()> {
        if tokens == 0 || cols == 0 || cols % ACT_BLOCK != 0 {
            return Err(Error::InvalidArgument("Q8_0 quantization needs tokens and a multiple of 32 values".into()));
        }
        check_len(x, tokens * cols, "quantization input")?;
        check_len(acts, activation_pair_words(tokens, cols), "quantized pairs")?;
        let blocks = tokens * cols / ACT_BLOCK;
        let mut a = Args::new();
        a.buf(x).buf(acts).push(blocks as i32).push((cols / ACT_BLOCK) as i32);
        // SAFETY: the arguments match `q8_quant_pairs` and the buffers were checked above.
        unsafe { self.quant.launch(stream, (blocks.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// `out[t * rows + r] = dot(row r of m, activations of token t)` for `tokens` tokens, with the activations of [`PrefillQ2::quantize`] (`m.cols()` values
    /// per token).
    pub fn gemm(&self, stream: &Stream, m: &BlockScaledMatrix, tokens: usize, acts: &DeviceBuffer<u32>, out: &DeviceBuffer<f32>) -> Result<()> {
        self.gemm_with(stream, Self::tile(tokens), m, tokens, acts, out)
    }

    /// [`PrefillQ2::gemm`] with an explicit number of rows and tokens per thread (tests and measurements).
    pub fn gemm_with(&self, stream: &Stream, tile: (usize, usize), m: &BlockScaledMatrix, tokens: usize, acts: &DeviceBuffer<u32>, out: &DeviceBuffer<f32>) -> Result<()> {
        self.launch_gemm(stream, tile, m, tokens, acts, out, 0, m.rows)
    }

    /// [`PrefillQ2::gemm`] writing row `r` of token `t` to `out[out_off + t * out_stride + r]` (`out_stride >= m.rows()`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_into(
        &self,
        stream: &Stream,
        m: &BlockScaledMatrix,
        tokens: usize,
        acts: &DeviceBuffer<u32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
    ) -> Result<()> {
        self.launch_gemm(stream, Self::tile(tokens), m, tokens, acts, out, out_off, out_stride)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm(
        &self,
        stream: &Stream,
        tile: (usize, usize),
        m: &BlockScaledMatrix,
        tokens: usize,
        acts: &DeviceBuffer<u32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
    ) -> Result<()> {
        let (rows, cols) = (m.rows, m.cols);
        if tokens == 0 {
            return Err(Error::InvalidArgument("a batched projection needs at least one token".into()));
        }
        check_len(acts, activation_pair_words(tokens, cols), "quantized activations")?;
        if out_stride < rows {
            return Err(Error::InvalidArgument("the output rows of the tokens overlap".into()));
        }
        check_len(out, out_off + (tokens - 1) * out_stride + rows, "projection output")?;
        let (r, tt) = tile;
        let f = &self.gemm.iter().find(|(a, b, _)| (*a, *b) == tile).ok_or_else(|| Error::InvalidArgument(format!("no kernel for {r} rows and {tt} tokens per thread")))?.2;
        let mut a = Args::new();
        a.buf(&m.packed).buf(&m.scales).buf(acts).ptr(out.ptr().offset_bytes(out_off * 4)).push(rows as i32).push(cols as i32).push(tokens as i32).push(out_stride as i32);
        let grid = (rows.div_ceil(32 * r) as u32, tokens.div_ceil(tt) as u32, 1);
        // SAFETY: the arguments match `gemm_q2_r<R>_t<TT>`; the matrix was validated when it was built and the batch buffers above.
        unsafe { f.launch(stream, grid, (256, 1, 1), shared_bytes(tt) as u32, &a) }
    }

    /// The projections of the experts of a mixture-of-experts layer for the entries of a batch, grouped by [`crate::PrefillNemotron::group`] into `tiles` and
    /// `entries` with tiles of [`EXPERT_TILE_ENTRIES`] entries: entry `e` (`token * n_used + slot`) multiplies the matrix of its expert with the activations of row `e / act_div`
    /// of [`PrefillQ2::quantize`] (`experts.cols()` values per row) and writes `experts.rows()` values to `out[e * out_stride..]`. `n` is the number of entries.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_experts(
        &self,
        stream: &Stream,
        experts: &BlockScaledExperts,
        n: usize,
        tiles: &DeviceBuffer<i32>,
        entries: &DeviceBuffer<i32>,
        acts: &DeviceBuffer<u32>,
        act_div: usize,
        out: &DeviceBuffer<f32>,
        out_stride: usize,
    ) -> Result<()> {
        let (rows, cols) = (experts.rows, experts.cols);
        if n == 0 || act_div == 0 {
            return Err(Error::InvalidArgument("a batched projection of experts needs entries and a positive activation divisor".into()));
        }
        if out_stride < rows {
            return Err(Error::InvalidArgument("the output rows of the entries overlap".into()));
        }
        let (r, tt) = EXPERT_SHAPE;
        let bound = expert_tile_bound(n, experts.experts(), tt);
        check_len(tiles, 4 + 4 * bound, "expert tiles")?;
        check_len(entries, n, "entries")?;
        check_len(acts, activation_pair_words(n.div_ceil(act_div), cols), "quantized activations")?;
        check_len(out, (n - 1) * out_stride + rows, "expert output")?;
        let mut a = Args::new();
        a.buf(&experts.packed).buf(&experts.scales).buf(acts).buf(out).buf(tiles).buf(entries);
        a.push(rows as i32).push(cols as i32).push(act_div as i32).push(out_stride as i32);
        let grid = (rows.div_ceil(32 * r) as u32, bound as u32, 1);
        // SAFETY: the arguments match `gemm_q2_experts_r<R>_t<TT>`; the tile list and the entries come from `moe_group` with the same tile size, whose expert
        // indices are below `experts.experts()` (the caller's contract), and the buffers were checked above.
        unsafe { self.gemm_experts.launch(stream, grid, (256, 1, 1), shared_bytes(tt) as u32, &a) }
    }

    /// RMSNorm in place of `heads` rows of `cols` values of each of `tokens` tokens: row `(h, t)` starts at `x_off + t * token_stride + h * cols` of `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_heads(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        x_off: usize,
        token_stride: usize,
        w: &DeviceBuffer<f32>,
        heads: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        if tokens == 0 || heads == 0 || cols == 0 {
            return Ok(());
        }
        if token_stride < heads * cols {
            return Err(Error::InvalidArgument("norm rows overlap".into()));
        }
        check_len(x, x_off + (tokens - 1) * token_stride + heads * cols, "norm values")?;
        check_len(w, cols, "norm weights")?;
        let mut a = Args::new();
        a.buf(x).buf(w).buf(x).push(cols as i32).push(eps).push(x_off as i32).push(cols as i32).push(token_stride as i32);
        // SAFETY: the arguments match `rms_norm_heads_batch` and the ranges were checked above.
        unsafe { self.rms_norm_heads.launch(stream, (heads as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast-mode RMSNorm of the heads in a batch, in place.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_heads_fast(
        &self, stream: &Stream, tokens: usize, x: &DeviceBuffer<f32>, x_off: usize, token_stride: usize, w: &DeviceBuffer<f32>, heads: usize,
        cols: usize, eps: f32,
    ) -> Result<()> {
        if tokens == 0 || heads == 0 || cols == 0 {
            return Ok(());
        }
        if token_stride < heads * cols {
            return Err(Error::InvalidArgument("norm rows overlap".into()));
        }
        check_len(x, x_off + (tokens - 1) * token_stride + heads * cols, "norm values")?;
        check_len(w, cols, "norm weights")?;
        let mut a = Args::new();
        a.buf(x).buf(w).buf(x).push(cols as i32).push(eps).push(x_off as i32).push(cols as i32).push(token_stride as i32);
        // SAFETY: the arguments match `rms_norm_heads_fast_batch` and the ranges were checked above.
        unsafe { self.rms_norm_heads_fast.launch(stream, (heads as u32, tokens as u32, 1), (128, 1, 1), 0, &a) }
    }

    /// Rotary embedding and KV append of `tokens` tokens at the positions `pos_dev[0..tokens]` (see [`crate::BlockScaledKernels::rope_kv`]).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: RopeKvLayout,
        qkv: &DeviceBuffer<f32>,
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
        check_len(pos_dev, tokens, "positions")?;
        let mut a = Args::new();
        a.buf(qkv).buf(cos_sin).buf(pos_dev).buf(q_out).buf(k_cache).buf(v_cache);
        a.push(layout.q_heads as i32).push(layout.kv_heads as i32).push(hd as i32).push(layout.rope_dims as i32);
        a.push((layout.mode == RopeMode::HalfSplit) as i32).push(layout.cache_len as i32);
        // SAFETY: the arguments match `rope_kv_f32_batch`; the positions must be below `cache_len` (the caller's contract).
        unsafe { self.rope_kv.launch(stream, (tokens as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// `out[t * n + i] = silu(gate_up[t * 2n + i]) * gate_up[t * 2n + n + i]` for `tokens` tokens (`n` a multiple of 8).
    pub fn swiglu(&self, stream: &Stream, tokens: usize, gate_up: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize) -> Result<()> {
        if n % 8 != 0 {
            return Err(Error::InvalidArgument("swiglu works on a multiple of 8 values".into()));
        }
        check_len(gate_up, tokens * 2 * n, "gate and up")?;
        check_len(out, tokens * n, "swiglu output")?;
        let mut a = Args::new();
        a.buf(gate_up).buf(out).push(n as i32);
        // SAFETY: the arguments match `swiglu_f32_batch`.
        unsafe { self.swiglu.launch(stream, (n.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
