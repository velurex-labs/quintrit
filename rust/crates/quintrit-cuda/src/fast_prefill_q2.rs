//! Launchers of the fast INT8 Tensor-Core `Q2_0` batched projection kernels (`kernels/fast_prefill_q2.cu`) for `GpuMode::Fast`.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::layer::SHARED_LIMIT;
use crate::nemotron::BlockScaledExperts;
use crate::pack::{act_stride, blocks_per_row};
use crate::prefill_nemotron::expert_tile_bound;
use crate::prefill_q2::EXPERT_TILE_ENTRIES;
use crate::q2::{BlockScaledMatrix, ACT_BLOCK};

const STAGE_BLOCKS: usize = 2;
const ACT_STRIDE_SMEM: usize = STAGE_BLOCKS * 160 + 16;
const TABLE_BYTES: usize = 256 * 4;

fn shared_bytes(nt: usize) -> usize {
    TABLE_BYTES + 2 * (8 * nt) * ACT_STRIDE_SMEM
}

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// Loaded fast Tensor-Core `Q2_0` prefill kernels (`kernels/fast_prefill_q2.cu`).
pub struct FastPrefillQ2 {
    quant: Function,
    tc_w1_n2: Function,
    tc_w1_n4: Function,
    tc_w4_n2: Function,
    tc_w4_n4: Function,
    tc_w4_n8: Function,
    tc_w8_n2: Function,
    tc_w8_n4: Function,
    tc_w8_n8: Function,
    tc_exp_w1: Function,
    tc_exp_w4: Function,
    tc_exp_w8: Function,
}

impl FastPrefillQ2 {
    /// Loads the fast `Q2_0` prefill kernels.
    pub fn new(device: &Device) -> Result<FastPrefillQ2> {
        let module = device.module("fast_prefill_q2")?;
        let shared_limit = SHARED_LIMIT.min(device.info().max_shared_memory_optin as usize);
        let load = |name: &str, nt: usize| -> Result<Function> {
            let f = module.function(name)?;
            let need = shared_bytes(nt);
            if need > shared_limit {
                return Err(Error::Unsupported(format!("device shared memory ({shared_limit} B) is below {need} B")));
            }
            f.set_max_dynamic_shared(need as u32)?;
            Ok(f)
        };
        Ok(FastPrefillQ2 {
            quant: module.function("q8_quant_nat_batch")?,
            tc_w1_n2: load("gemm_q2_tc_w1_n2", 2)?,
            tc_w1_n4: load("gemm_q2_tc_w1_n4", 4)?,
            tc_w4_n2: load("gemm_q2_tc_w4_n2", 2)?,
            tc_w4_n4: load("gemm_q2_tc_w4_n4", 4)?,
            tc_w4_n8: load("gemm_q2_tc_w4_n8", 8)?,
            tc_w8_n2: load("gemm_q2_tc_w8_n2", 2)?,
            tc_w8_n4: load("gemm_q2_tc_w8_n4", 4)?,
            tc_w8_n8: load("gemm_q2_tc_w8_n8", 8)?,
            tc_exp_w1: load("gemm_q2_tc_experts_w1", 2)?,
            tc_exp_w4: load("gemm_q2_tc_experts_w4", 2)?,
            tc_exp_w8: load("gemm_q2_tc_experts_w8", 2)?,
        })
    }

    /// True when `gemm` can run this matrix on the INT8 Tensor Cores (`rows % 16 == 0`).
    pub fn supports_rows(rows: usize) -> bool {
        rows > 0 && rows.is_multiple_of(16)
    }

    /// Quantizes `tokens` rows of `cols` floats into natural row-major `qs` (`tokens * act_stride(cols)`) and `ad` (`tokens * (cols / 32)`).
    pub fn quantize(&self, stream: &Stream, x: &DeviceBuffer<f32>, qs: &DeviceBuffer<i8>, ad: &DeviceBuffer<f32>, tokens: usize, cols: usize) -> Result<()> {
        if tokens == 0 || cols == 0 || !cols.is_multiple_of(ACT_BLOCK) {
            return Err(Error::InvalidArgument("q8_quant_nat_batch needs positive tokens and cols multiple of 32".into()));
        }
        let nb32 = cols / ACT_BLOCK;
        check_len(x, tokens * cols, "q8_quant_nat_batch x")?;
        check_len(qs, tokens * act_stride(cols), "q8_quant_nat_batch qs")?;
        check_len(ad, tokens * nb32, "q8_quant_nat_batch ad")?;
        let total_blocks = tokens * nb32;
        let mut a = Args::new();
        a.buf(x).buf(qs).buf(ad).push(tokens as i32).push(cols as i32);
        // SAFETY: arguments match `q8_quant_nat_batch`.
        unsafe { self.quant.launch(stream, (total_blocks.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Tensor-Core `Q2_0` batched GEMM writing to `out[t * rows + r]`.
    pub fn gemm(&self, stream: &Stream, m: &BlockScaledMatrix, tokens: usize, qs: &DeviceBuffer<i8>, ad: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
        self.gemm_into(stream, m, tokens, qs, ad, out, 0, m.rows)
    }

    /// Tensor-Core `Q2_0` batched GEMM writing row `r` of token `t` to `out[out_off + t * out_stride + r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_into(
        &self,
        stream: &Stream,
        m: &BlockScaledMatrix,
        tokens: usize,
        qs: &DeviceBuffer<i8>,
        ad: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
    ) -> Result<()> {
        if tokens == 0 || !Self::supports_rows(m.rows) {
            return Err(Error::InvalidArgument(format!("gemm_q2_tc needs tokens > 0 and rows multiple of 16, got {}x{} tokens={tokens}", m.rows, m.cols)));
        }
        if out_stride < m.rows {
            return Err(Error::InvalidArgument(format!("out_stride {out_stride} < rows {}", m.rows)));
        }
        let nb32 = m.cols / ACT_BLOCK;
        check_len(qs, tokens * act_stride(m.cols), "gemm_q2_tc qs")?;
        check_len(ad, tokens * nb32, "gemm_q2_tc ad")?;
        check_len(out, out_off + (tokens - 1) * out_stride + m.rows, "gemm_q2_tc out")?;

        let (warps, nt, func) = if m.rows.is_multiple_of(128) {
            match tokens {
                1..=16 => (8, 2, &self.tc_w8_n2),
                17..=32 => (8, 4, &self.tc_w8_n4),
                _ => (8, 8, &self.tc_w8_n8),
            }
        } else if m.rows.is_multiple_of(64) {
            match tokens {
                1..=16 => (4, 2, &self.tc_w4_n2),
                17..=32 => (4, 4, &self.tc_w4_n4),
                _ => (4, 8, &self.tc_w4_n8),
            }
        } else {
            match tokens {
                1..=16 => (1, 2, &self.tc_w1_n2),
                _ => (1, 4, &self.tc_w1_n4),
            }
        };

        let _ = blocks_per_row(m.cols);
        let bn = 8 * nt;
        let row_tile = warps * 16;
        let gx = (m.rows / row_tile) as u32;
        let gy = tokens.div_ceil(bn) as u32;
        let mut a = Args::new();
        a.buf(&m.packed)
            .buf(&m.scales)
            .buf(qs)
            .buf(ad)
            .buf(out)
            .push(m.rows as i32)
            .push(m.cols as i32)
            .push(tokens as i32)
            .push(out_off as i32)
            .push(out_stride as i32);
        // SAFETY: arguments match `gemm_q2_tc_w*_n*` and buffers were checked above.
        unsafe { func.launch(stream, (gx, gy, 1), ((warps * 32) as u32, 1, 1), shared_bytes(nt) as u32, &a) }
    }

    /// Tensor-Core `Q2_0` batched projection of `n` grouped MoE entries (`tiles` and `entries` from [`crate::PrefillNemotron::group`] with tile size 16).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_experts(
        &self,
        stream: &Stream,
        experts: &BlockScaledExperts,
        n: usize,
        tiles: &DeviceBuffer<i32>,
        entries: &DeviceBuffer<i32>,
        qs: &DeviceBuffer<i8>,
        ad: &DeviceBuffer<f32>,
        act_div: usize,
        out: &DeviceBuffer<f32>,
        out_stride: usize,
    ) -> Result<()> {
        let (rows, cols) = (experts.rows(), experts.cols());
        if n == 0 || act_div == 0 || !Self::supports_rows(rows) {
            return Err(Error::InvalidArgument("gemm_q2_tc_experts needs entries > 0, act_div > 0, and rows multiple of 16".into()));
        }
        if out_stride < rows {
            return Err(Error::InvalidArgument("the output rows of the entries overlap".into()));
        }
        let bound = expert_tile_bound(n, experts.experts(), EXPERT_TILE_ENTRIES);
        let n_acts = n.div_ceil(act_div);
        check_len(tiles, 4 + 4 * bound, "expert tiles")?;
        check_len(entries, n, "entries")?;
        check_len(qs, n_acts * act_stride(cols), "gemm_q2_tc_experts qs")?;
        check_len(ad, n_acts * (cols / ACT_BLOCK), "gemm_q2_tc_experts ad")?;
        check_len(out, (n - 1) * out_stride + rows, "gemm_q2_tc_experts out")?;

        let (warps, func) = if rows.is_multiple_of(128) {
            (8, &self.tc_exp_w8)
        } else if rows.is_multiple_of(64) {
            (4, &self.tc_exp_w4)
        } else {
            (1, &self.tc_exp_w1)
        };
        let gx = (rows / (warps * 16)) as u32;
        let mut a = Args::new();
        a.buf(&experts.packed)
            .buf(&experts.scales)
            .buf(qs)
            .buf(ad)
            .buf(out)
            .buf(tiles)
            .buf(entries)
            .push(rows as i32)
            .push(cols as i32)
            .push(act_div as i32)
            .push(out_stride as i32);
        // SAFETY: arguments match `gemm_q2_tc_experts_w*`; tile indices come from `moe_group` with tile size 16.
        unsafe { func.launch(stream, (gx, bound as u32, 1), ((warps * 32) as u32, 1, 1), shared_bytes(2) as u32, &a) }
    }
}
