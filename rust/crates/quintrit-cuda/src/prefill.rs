//! Launchers of the batched prompt pass (`kernels/prefill.cu`): several tokens go through a projection together, on the integer tensor cores.
//!
//! The result of every token equals the one of the projection kernel of [`crate::gemv`] for that token (exact integer arithmetic), so a prompt that is
//! processed in chunks produces the same cache and the same logits as one that is processed token by token.
//!
//! The activations of the batch are plain rows of `act_stride(cols)` int8 values per token (no permutation, padding columns zero); the result is
//! `out[token * rows + row] = sum_k trit[row, k] * act[token, k]` as `i32`.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::pack::{act_stride, row_bytes};

/// Rows per warp (the tile of the instruction).
const WARP_ROWS: usize = 16;
/// Warps per block of the projection kernel: the wide blocks for matrices whose row count allows them, the narrow ones otherwise.
const WIDE_WARPS: usize = 8;
const NARROW_WARPS: usize = 4;
/// Rows a block of the narrowest kernel computes: a matrix needs a multiple of this many rows.
pub const GEMM_ROW_TILE: usize = WARP_ROWS * NARROW_WARPS;
/// The token tiles (in groups of 8 tokens) the kernels are instantiated for.
const TILES: [usize; 3] = [2, 4, 8];
/// Bytes of one staged token row (`ACT_STRIDE` of the kernel) and of the decode table.
const ACT_STRIDE: usize = 2 * 160 + 16;
const TABLE_BYTES: usize = 256 * 4;

/// Shared memory of a block: the decode table and the double-buffered activation stages of `8 * nt` tokens.
const fn shared_bytes(nt: usize) -> usize {
    TABLE_BYTES + 2 * 8 * nt * ACT_STRIDE
}

/// The loaded kernels of the batched pass of one device.
pub struct Prefill {
    /// (warps per block, token tiles, kernel).
    gemm: Vec<(usize, usize, Function)>,
}

impl Prefill {
    /// Loads the kernels.
    pub fn new(device: &Device) -> Result<Prefill> {
        let module = device.module("prefill")?;
        let mut gemm = Vec::new();
        for warps in [NARROW_WARPS, WIDE_WARPS] {
            for nt in TILES {
                let f = module.function(&format!("gemm_w{warps}_n{nt}"))?;
                f.set_max_dynamic_shared(shared_bytes(TILES[TILES.len() - 1]) as u32)?;
                gemm.push((warps, nt, f));
            }
        }
        Ok(Prefill { gemm })
    }

    /// The token tile (a multiple of 8) used for a batch of `tokens` tokens.
    pub fn token_tile(tokens: usize) -> usize {
        8 * match tokens {
            0..=16 => 2,
            17..=32 => 4,
            _ => 8,
        }
    }

    /// `out[token * rows + row] = sum_k digit[row, k] * act[token, k] - act_sum[token]` for `tokens` tokens. `rows` must be a multiple of
    /// [`GEMM_ROW_TILE`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        stream: &Stream,
        rows: usize,
        cols: usize,
        tokens: usize,
        weights: &DeviceBuffer<u8>,
        act: &DeviceBuffer<i8>,
        act_sum: &DeviceBuffer<i32>,
        out: &DeviceBuffer<i32>,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || tokens == 0 || rows % GEMM_ROW_TILE != 0 {
            return Err(Error::InvalidArgument(format!("a batched projection needs tokens > 0 and a row count that is a multiple of {GEMM_ROW_TILE} (rows {rows}, cols {cols}, tokens {tokens})")));
        }
        if weights.len() < rows * row_bytes(cols) {
            return Err(Error::InvalidArgument("weight buffer too small".into()));
        }
        if act.len() < tokens * act_stride(cols) || act_sum.len() < tokens || out.len() < tokens * rows {
            return Err(Error::InvalidArgument("activation, sum or output buffer too small for the batch".into()));
        }
        let nt = Self::token_tile(tokens) / 8;
        let warps = if rows % (WARP_ROWS * WIDE_WARPS) == 0 { WIDE_WARPS } else { NARROW_WARPS };
        let f = &self.gemm.iter().find(|(w, n, _)| *w == warps && *n == nt).expect("instantiated tile").2;
        let shared = shared_bytes(nt);
        let blocks_per_row = act_stride(cols) / 160;
        let mut args = Args::new();
        args.buf(weights).buf(act).buf(act_sum).buf(out).push(rows as i32).push(blocks_per_row as i32).push(tokens as i32);
        let grid = ((rows / (WARP_ROWS * warps)) as u32, tokens.div_ceil(8 * nt) as u32, 1);
        // SAFETY: the argument list matches `gemm_w<W>_n<NT>(w, act, act_sum, out, rows, blocks_per_row, tokens)`; the buffer sizes were checked above and
        // `rows` is a multiple of the rows of a block.
        unsafe { f.launch(stream, grid, ((32 * warps) as u32, 1, 1), shared as u32, &args) }
    }
}
