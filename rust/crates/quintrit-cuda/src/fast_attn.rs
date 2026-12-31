//! Launchers of the fast Flash-Decoding attention kernels (`kernels/fast_attn.cu`) for `GpuMode::Fast`.
//!
//! Uses online softmax in F32 with hardware `__expf` and splits KV positions across `FAST_ATTN_SPLITS` blocks per query head for decode,
//! and one block per `(query_head, token)` for batched prefill.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::layer::{AttentionLayout, MAX_CONTEXT};

/// Number of KV splits per query head for [`FastAttentionKernels::attention`].
pub const FAST_ATTN_SPLITS: usize = 16;

const FAST_ATTN_THREADS: u32 = 256;
const FAST_ATTN_WARPS: usize = 8;

fn hd_index(head_dim: usize) -> Result<usize> {
    match head_dim {
        32 => Ok(0),
        64 => Ok(1),
        128 => Ok(2),
        256 => Ok(3),
        other => Err(Error::InvalidArgument(format!("attention head dimension {other} is not supported (32, 64, 128 or 256)"))),
    }
}

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// Scratch workspace for [`FastAttentionKernels::attention`] (`q_heads * FAST_ATTN_SPLITS * (head_dim + 2)` floats).
pub struct FastAttentionWorkspace {
    part: DeviceBuffer<f32>,
    q_heads: usize,
    head_dim: usize,
}

impl FastAttentionWorkspace {
    /// Allocates the workspace for `q_heads` query heads of dimension `head_dim`.
    pub fn new(device: &Device, q_heads: usize, head_dim: usize) -> Result<FastAttentionWorkspace> {
        Ok(FastAttentionWorkspace {
            part: device.alloc_zeroed(q_heads * FAST_ATTN_SPLITS * (head_dim + 2))?,
            q_heads,
            head_dim,
        })
    }
}

/// Loaded fast attention kernels (`kernels/fast_attn.cu`).
pub struct FastAttentionKernels {
    partial: [[Function; 4]; 4],
    combine: [Function; 4],
    combine_q8: [Function; 4],
    batch: [Function; 4],
    batch_tile: [Function; 4],
    partial_any: Function,
    combine_any: Function,
    batch_any: Function,
}

impl FastAttentionKernels {
    /// Loads the fast attention kernels.
    pub fn new(device: &Device) -> Result<FastAttentionKernels> {
        let module = device.module("fast_attn")?;
        let mut partial = Vec::with_capacity(4);
        for hd in [32usize, 64, 128, 256] {
            let mut row = Vec::with_capacity(4);
            for g in 1usize..=4 {
                row.push(module.function(&format!("fast_attn_partial_h{hd}_g{g}"))?);
            }
            partial.push(row.try_into().ok().expect("4 GQA group sizes"));
        }
        Ok(FastAttentionKernels {
            partial: partial.try_into().ok().expect("4 head dimensions"),
            combine: [
                module.function("fast_attn_combine_h32")?,
                module.function("fast_attn_combine_h64")?,
                module.function("fast_attn_combine_h128")?,
                module.function("fast_attn_combine_h256")?,
            ],
            combine_q8: [
                module.function("fast_attn_combine_q8_h32")?,
                module.function("fast_attn_combine_q8_h64")?,
                module.function("fast_attn_combine_q8_h128")?,
                module.function("fast_attn_combine_q8_h256")?,
            ],
            batch: [
                module.function("fast_attn_batch_h32")?,
                module.function("fast_attn_batch_h64")?,
                module.function("fast_attn_batch_h128")?,
                module.function("fast_attn_batch_h256")?,
            ],
            batch_tile: [
                module.function("fast_attn_batch_tile_h32")?,
                module.function("fast_attn_batch_tile_h64")?,
                module.function("fast_attn_batch_tile_h128")?,
                module.function("fast_attn_batch_tile_h256")?,
            ],
            partial_any: module.function("fast_attn_partial_any")?,
            combine_any: module.function("fast_attn_combine_any")?,
            batch_any: module.function("fast_attn_batch_any")?,
        })
    }

    /// Single-token Flash-Decoding attention (`pos` on the device; position-independent CUDA graph safe).
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &Stream,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos: &DeviceBuffer<i32>,
        ws: &FastAttentionWorkspace,
    ) -> Result<()> {
        if layout.kv_heads == 0 || layout.q_heads == 0 || !layout.q_heads.is_multiple_of(layout.kv_heads) {
            return Err(Error::InvalidArgument("q_heads must be a positive multiple of kv_heads".into()));
        }
        if layout.max_len == 0 || layout.max_len > MAX_CONTEXT || layout.max_len > layout.cache_len {
            return Err(Error::InvalidArgument(format!("attention max_len {} out of range 1..={}", layout.max_len, layout.cache_len.min(MAX_CONTEXT))));
        }
        if ws.head_dim != layout.head_dim || ws.q_heads < layout.q_heads {
            return Err(Error::InvalidArgument("fast attention workspace does not match the head geometry".into()));
        }
        let gqa = layout.q_heads / layout.kv_heads;
        let idx = match layout.head_dim {
            32 => Some(0),
            64 => Some(1),
            128 => Some(2),
            256 => Some(3),
            hd if (2..=256).contains(&hd) && hd.is_multiple_of(2) => None,
            other => return Err(Error::InvalidArgument(format!("attention head dimension {other} is not supported (even 2..=256)"))),
        };
        let kv_elems = layout.kv_heads * layout.cache_len * layout.head_dim;
        check_len(k_cache, kv_elems, "k_cache")?;
        check_len(v_cache, kv_elems, "v_cache")?;
        check_len(q, layout.q_heads * layout.head_dim, "q")?;
        check_len(out, layout.q_heads * layout.head_dim, "attn out")?;
        check_len(pos, 1, "pos")?;
        let Some(idx) = idx else {
            let mut a = Args::new();
            a.buf(k_cache)
                .buf(v_cache)
                .buf(q)
                .buf(&ws.part)
                .push(gqa as i32)
                .push(layout.head_dim as i32)
                .push(layout.cache_len as i32)
                .push(scale)
                .buf(pos)
                .push(FAST_ATTN_SPLITS as i32)
                .push(layout.sliding_window as i32);
            // SAFETY: arguments match `fast_attn_partial_any`.
            unsafe { self.partial_any.launch(stream, (FAST_ATTN_SPLITS as u32, layout.q_heads as u32, 1), (FAST_ATTN_THREADS, 1, 1), 0, &a)? };
            let mut b = Args::new();
            b.buf(&ws.part).buf(out).push(layout.head_dim as i32).push(FAST_ATTN_SPLITS as i32);
            // SAFETY: arguments match `fast_attn_combine_any`.
            return unsafe { self.combine_any.launch(stream, (layout.q_heads as u32, 1, 1), (256, 1, 1), 0, &b) };
        };
        // Share K/V loads across GQA query heads for head_dim <= 128; head_dim = 256 keeps G = 1 to avoid high register pressure and low SM occupancy.
        let g = if layout.head_dim <= 128 {
            [4usize, 3, 2, 1].into_iter().find(|&c| gqa.is_multiple_of(c)).unwrap_or(1)
        } else {
            1
        };
        let (grid, smem) = if g == 1 {
            ((FAST_ATTN_SPLITS as u32, layout.q_heads as u32, 1), 0usize)
        } else {
            ((FAST_ATTN_SPLITS as u32, layout.kv_heads as u32, (gqa / g) as u32), g * FAST_ATTN_WARPS * (2 + layout.head_dim) * 4)
        };
        let mut a = Args::new();
        a.buf(k_cache)
            .buf(v_cache)
            .buf(q)
            .buf(&ws.part)
            .push(gqa as i32)
            .push(layout.cache_len as i32)
            .push(scale)
            .buf(pos)
            .push(FAST_ATTN_SPLITS as i32)
            .push(layout.sliding_window as i32);
        // SAFETY: arguments match `fast_attn_partial_h*_g*` and buffers were checked above.
        unsafe { self.partial[idx][g - 1].launch(stream, grid, (FAST_ATTN_THREADS, 1, 1), smem as u32, &a)? };

        let mut b = Args::new();
        b.buf(&ws.part).buf(out).push(FAST_ATTN_SPLITS as i32);
        // SAFETY: arguments match `fast_attn_combine_h*` (`head_dim` >= 32 threads).
        unsafe { self.combine[idx].launch(stream, (layout.q_heads as u32, 1, 1), (layout.head_dim as u32, 1, 1), 0, &b) }
    }

    /// Single-token Flash-Decoding attention fusing `Q8_0` quantization directly into `(qs, d)` instead of writing an intermediate F32 output.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_q8(
        &self,
        stream: &Stream,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        qs: &DeviceBuffer<i8>,
        d: &DeviceBuffer<f32>,
        pos: &DeviceBuffer<i32>,
        ws: &FastAttentionWorkspace,
    ) -> Result<()> {
        if layout.kv_heads == 0 || layout.q_heads == 0 || !layout.q_heads.is_multiple_of(layout.kv_heads) {
            return Err(Error::InvalidArgument("q_heads must be a positive multiple of kv_heads".into()));
        }
        if layout.max_len == 0 || layout.max_len > MAX_CONTEXT || layout.max_len > layout.cache_len {
            return Err(Error::InvalidArgument(format!("attention max_len {} out of range 1..={}", layout.max_len, layout.cache_len.min(MAX_CONTEXT))));
        }
        if ws.head_dim != layout.head_dim || ws.q_heads < layout.q_heads {
            return Err(Error::InvalidArgument("fast attention workspace does not match the head geometry".into()));
        }
        let idx = hd_index(layout.head_dim)?;
        let kv_elems = layout.kv_heads * layout.cache_len * layout.head_dim;
        let q_dim = layout.q_heads * layout.head_dim;
        check_len(k_cache, kv_elems, "k_cache")?;
        check_len(v_cache, kv_elems, "v_cache")?;
        check_len(q, q_dim, "q")?;
        check_len(qs, q_dim, "attn qs")?;
        check_len(d, q_dim / 32, "attn d")?;
        check_len(pos, 1, "pos")?;

        let gqa = layout.q_heads / layout.kv_heads;
        let g = if layout.head_dim <= 128 {
            [4usize, 3, 2, 1].into_iter().find(|&c| gqa.is_multiple_of(c)).unwrap_or(1)
        } else {
            1
        };
        let (grid, smem) = if g == 1 {
            ((FAST_ATTN_SPLITS as u32, layout.q_heads as u32, 1), 0usize)
        } else {
            ((FAST_ATTN_SPLITS as u32, layout.kv_heads as u32, (gqa / g) as u32), g * FAST_ATTN_WARPS * (2 + layout.head_dim) * 4)
        };
        let mut a = Args::new();
        a.buf(k_cache)
            .buf(v_cache)
            .buf(q)
            .buf(&ws.part)
            .push(gqa as i32)
            .push(layout.cache_len as i32)
            .push(scale)
            .buf(pos)
            .push(FAST_ATTN_SPLITS as i32)
            .push(layout.sliding_window as i32);
        // SAFETY: arguments match `fast_attn_partial_h*_g*` and buffers were checked above.
        unsafe { self.partial[idx][g - 1].launch(stream, grid, (FAST_ATTN_THREADS, 1, 1), smem as u32, &a)? };

        let mut b = Args::new();
        b.buf(&ws.part).buf(qs).buf(d).push(FAST_ATTN_SPLITS as i32);
        // SAFETY: arguments match `fast_attn_combine_q8_h*` (`head_dim` >= 32 threads).
        unsafe { self.combine_q8[idx].launch(stream, (layout.q_heads as u32, 1, 1), (layout.head_dim as u32, 1, 1), 0, &b) }
    }

    /// Batched Flash-Decoding attention for `tokens` tokens (`q [tokens][q_heads * head_dim]`, `pos [tokens]`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: AttentionLayout,
        scale: f32,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        q: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos: &DeviceBuffer<i32>,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("attention batch must hold at least one token".into()));
        }
        if layout.kv_heads == 0 || layout.q_heads == 0 || !layout.q_heads.is_multiple_of(layout.kv_heads) {
            return Err(Error::InvalidArgument("q_heads must be a positive multiple of kv_heads".into()));
        }
        if layout.max_len == 0 || layout.max_len > MAX_CONTEXT || layout.max_len > layout.cache_len {
            return Err(Error::InvalidArgument(format!("attention max_len {} out of range 1..={}", layout.max_len, layout.cache_len.min(MAX_CONTEXT))));
        }
        let gqa = layout.q_heads / layout.kv_heads;
        let idx = match layout.head_dim {
            32 => Some(0),
            64 => Some(1),
            128 => Some(2),
            256 => Some(3),
            hd if (2..=256).contains(&hd) && hd.is_multiple_of(2) => None,
            other => return Err(Error::InvalidArgument(format!("attention head dimension {other} is not supported (even 2..=256)"))),
        };
        let kv_elems = layout.kv_heads * layout.cache_len * layout.head_dim;
        check_len(k_cache, kv_elems, "k_cache")?;
        check_len(v_cache, kv_elems, "v_cache")?;
        check_len(q, tokens * layout.q_heads * layout.head_dim, "q batch")?;
        check_len(out, tokens * layout.q_heads * layout.head_dim, "attn batch out")?;
        check_len(pos, tokens, "pos batch")?;
        let Some(idx) = idx else {
            let mut a = Args::new();
            a.buf(k_cache)
                .buf(v_cache)
                .buf(q)
                .buf(out)
                .push(gqa as i32)
                .push(layout.head_dim as i32)
                .push(layout.cache_len as i32)
                .push(scale)
                .buf(pos)
                .push(layout.q_heads as i32)
                .push(layout.sliding_window as i32);
            // SAFETY: arguments match `fast_attn_batch_any`.
            return unsafe { self.batch_any.launch(stream, (layout.q_heads as u32, tokens as u32, 1), (FAST_ATTN_THREADS, 1, 1), 0, &a) };
        };
        let min_tile_tokens = if layout.head_dim >= 256 { 256 } else { 4 };
        if tokens >= min_tile_tokens {
            let mut a = Args::new();
            a.buf(k_cache)
                .buf(v_cache)
                .buf(q)
                .buf(out)
                .push(gqa as i32)
                .push(layout.cache_len as i32)
                .push(scale)
                .buf(pos)
                .push(layout.q_heads as i32)
                .push(tokens as i32)
                .push(layout.sliding_window as i32);
            let grid = (tokens.div_ceil(FAST_ATTN_WARPS) as u32, layout.q_heads as u32, 1);
            // SAFETY: arguments match `fast_attn_batch_tile_h*` and buffers were checked above.
            return unsafe { self.batch_tile[idx].launch(stream, grid, (FAST_ATTN_THREADS, 1, 1), 0, &a) };
        }
        let mut a = Args::new();
        a.buf(k_cache)
            .buf(v_cache)
            .buf(q)
            .buf(out)
            .push(gqa as i32)
            .push(layout.cache_len as i32)
            .push(scale)
            .buf(pos)
            .push(layout.q_heads as i32)
            .push(layout.sliding_window as i32);
        // SAFETY: arguments match `fast_attn_batch_h*` and buffers were checked above.
        unsafe { self.batch[idx].launch(stream, (layout.q_heads as u32, tokens as u32, 1), (FAST_ATTN_THREADS, 1, 1), 0, &a) }
    }
}
