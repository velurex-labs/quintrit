//! Launchers of the fast block-scaled (`Q2_0`) decode and normalization kernels (`kernels/fast_q2.cu`) for `GpuMode::Fast`.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::layer::{Prefetch, SHARED_LIMIT};
use crate::nemotron::BlockScaledExperts;
use crate::pack::{act_entries, act_stride};
use crate::q2::{BlockScaledMatrix, ACT_BLOCK};

const PREFETCH_LINES: i32 = 3;
const RMS_QUANT_PREFETCH_BLOCKS: u32 = 24;
const RMS_QUANT_MAX_COLS: [usize; 4] = [6 * 512, 8 * 512, 14 * 512, 18 * 512];
const RMS_QUANT_NAT_MAX_COLS: [usize; 4] = [12 * 256, 16 * 256, 28 * 256, 36 * 256];

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// Blocks of 256 threads per multiprocessor below which `gemv_q2_fast_split` is used.
const SPLIT_BLOCKS_PER_SM: usize = 6;

/// Loaded fast block-scaled decode and normalization kernels (`kernels/fast_q2.cu`).
pub struct FastBlockScaledKernels {
    gemv: Function,
    gemv_split: Function,
    sm_count: u32,
    gemv_moe: Function,
    rms_norm_rows: Function,
    rms_norm_q8_quant: Function,
    q8_quant: Function,
    act_q8_quant: Function,
    final_norm: Function,
    lm_head: Function,
    lm_head_q12: Function,
    rms_quant: [Function; 4],
    rms_quant_nat: [Function; 4],
    shared_limit: usize,
}

impl FastBlockScaledKernels {
    /// Loads the fast `Q2_0` and `I2_S` layer kernels.
    pub fn new(device: &Device) -> Result<FastBlockScaledKernels> {
        let module = device.module("fast_q2")?;
        let shared_limit = SHARED_LIMIT.min(device.info().max_shared_memory_optin as usize);
        let with_shared = |name: &str| -> Result<Function> {
            let f = module.function(name)?;
            f.set_max_dynamic_shared(shared_limit as u32)?;
            Ok(f)
        };
        Ok(FastBlockScaledKernels {
            gemv: module.function("gemv_q2_fast")?,
            gemv_split: module.function("gemv_q2_fast_split")?,
            sm_count: device.info().sm_count,
            gemv_moe: module.function("gemv_q2_moe_fast")?,
            rms_norm_rows: module.function("rms_norm_rows_fast")?,
            rms_norm_q8_quant: with_shared("rms_norm_q8_quant_fast")?,
            q8_quant: module.function("q8_quant_fast")?,
            act_q8_quant: module.function("act_q8_quant_fast")?,
            final_norm: module.function("final_norm_fast")?,
            lm_head: with_shared("lm_head_fast")?,
            lm_head_q12: with_shared("lm_head_q12")?,
            rms_quant: [
                with_shared("rms_quant_i2s_fast_p6")?,
                with_shared("rms_quant_i2s_fast_p8")?,
                with_shared("rms_quant_i2s_fast_p14")?,
                with_shared("rms_quant_i2s_fast_p18")?,
            ],
            rms_quant_nat: [
                with_shared("rms_quant_nat_i2s_fast_p12")?,
                with_shared("rms_quant_nat_i2s_fast_p16")?,
                with_shared("rms_quant_nat_i2s_fast_p28")?,
                with_shared("rms_quant_nat_i2s_fast_p36")?,
            ],
            shared_limit,
        })
    }

    /// Fast 4-rows-per-warp block-scaled GEMV (`out = m * (qs, ad)`).
    pub fn gemv(&self, stream: &Stream, m: &BlockScaledMatrix, qs: &DeviceBuffer<i8>, ad: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
        self.gemv_into(stream, m, qs, ad, out, 0)
    }

    /// [`FastBlockScaledKernels::gemv`] writing rows to `out[out_off..out_off + m.rows()]`.
    pub fn gemv_into(
        &self,
        stream: &Stream,
        m: &BlockScaledMatrix,
        qs: &DeviceBuffer<i8>,
        ad: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
    ) -> Result<()> {
        check_len(qs, m.cols, "Q8_0 codes")?;
        check_len(ad, m.cols / ACT_BLOCK, "Q8_0 scales")?;
        check_len(out, out_off + m.rows, "gemv_q2_fast out")?;
        let mut a = Args::new();
        a.buf(&m.packed)
            .buf(&m.scales)
            .buf(qs)
            .buf(ad)
            .ptr(out.ptr().offset_bytes(out_off * 4))
            .push(m.rows as i32)
            .push(m.cols as i32);
        let blocks = m.rows.div_ceil(32);
        // SAFETY: arguments match `gemv_q2_fast` / `gemv_q2_fast_split`.
        unsafe {
            if blocks < SPLIT_BLOCKS_PER_SM * self.sm_count as usize {
                self.gemv_split.launch(stream, (m.rows.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &a)
            } else {
                self.gemv.launch(stream, (blocks as u32, 1, 1), (256, 1, 1), 0, &a)
            }
        }
    }

    /// Fast 4-rows-per-warp MoE expert GEMV for `slots` chosen experts.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_moe(
        &self,
        stream: &Stream,
        experts: &BlockScaledExperts,
        chosen: &DeviceBuffer<i32>,
        slots: usize,
        qs: &DeviceBuffer<i8>,
        qs_stride: usize,
        ad: &DeviceBuffer<f32>,
        ad_stride: usize,
        out: &DeviceBuffer<f32>,
        out_stride: usize,
    ) -> Result<()> {
        if slots == 0 {
            return Err(Error::InvalidArgument("expert GEMV needs at least one slot".into()));
        }
        check_len(chosen, slots, "chosen experts")?;
        check_len(qs, if qs_stride == 0 { experts.cols } else { slots * qs_stride }, "expert Q8_0 codes")?;
        check_len(ad, if ad_stride == 0 { experts.cols / ACT_BLOCK } else { slots * ad_stride }, "expert Q8_0 scales")?;
        check_len(out, (slots - 1) * out_stride + experts.rows, "expert GEMV out")?;
        let mut a = Args::new();
        a.buf(&experts.packed)
            .buf(&experts.scales)
            .buf(qs)
            .buf(ad)
            .buf(out)
            .buf(chosen)
            .push(experts.rows as i32)
            .push(experts.cols as i32)
            .push(qs_stride as i32)
            .push(ad_stride as i32)
            .push(out_stride as i32);
        // SAFETY: arguments match `gemv_q2_moe_fast` (8 warps * 4 rows/warp = 32 rows per block).
        unsafe { self.gemv_moe.launch(stream, (experts.rows.div_ceil(32) as u32, slots as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Single-precision RMSNorm of `rows` vectors of `cols` values (`rsqrtf`, `f32` sum of squares).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_rows(&self, stream: &Stream, x: &DeviceBuffer<f32>, x_off: usize, w: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, out_off: usize, rows: usize, cols: usize, eps: f32) -> Result<()> {
        self.rms_norm_strided(stream, x, x_off, w, out, out_off, rows, cols, cols, cols, 0, eps)
    }

    /// Single-precision RMSNorm with explicit input, output and weight strides.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_strided(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        x_off: usize,
        w: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        rows: usize,
        cols: usize,
        in_stride: usize,
        out_stride: usize,
        w_stride: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Err(Error::InvalidArgument("RMSNorm needs positive rows and cols".into()));
        }
        check_len(x, x_off + (rows - 1) * in_stride + cols, "rms_norm_fast x")?;
        check_len(out, out_off + (rows - 1) * out_stride + cols, "rms_norm_fast out")?;
        check_len(w, (rows - 1) * w_stride + cols, "rms_norm_fast w")?;
        let mut a = Args::new();
        a.buf(x)
            .buf(w)
            .buf(out)
            .push(cols as i32)
            .push(eps)
            .push(x_off as i32)
            .push(out_off as i32)
            .push(in_stride as i32)
            .push(out_stride as i32)
            .push(w_stride as i32);
        // SAFETY: arguments match `rms_norm_rows_fast`.
        unsafe { self.rms_norm_rows.launch(stream, (rows as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Single-precision RMSNorm (with optional in-place residual add `x += delta`) fused with `Q8_0` quantization for `tokens` rows of `cols` values.
    /// `q_stride` is the row stride of `qs` in bytes (at least `cols`; pass `crate::pack::act_stride(cols)` for Tensor-Core prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_q8_quant(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        gamma: Option<&DeviceBuffer<f32>>,
        delta: Option<&DeviceBuffer<f32>>,
        qs: &DeviceBuffer<i8>,
        d: &DeviceBuffer<f32>,
        tokens: usize,
        cols: usize,
        q_stride: usize,
        eps: f32,
    ) -> Result<()> {
        if tokens == 0 || cols == 0 || !cols.is_multiple_of(ACT_BLOCK) || q_stride < cols {
            return Err(Error::InvalidArgument("rms_norm_q8_quant needs positive tokens, cols multiple of 32, and q_stride >= cols".into()));
        }
        check_len(x, tokens * cols, "rms_norm_q8_quant x")?;
        if let Some(g) = gamma {
            check_len(g, cols, "rms_norm_q8_quant gamma")?;
        }
        if let Some(dl) = delta {
            check_len(dl, tokens * cols, "rms_norm_q8_quant delta")?;
        }
        check_len(qs, (tokens - 1) * q_stride + cols, "rms_norm_q8_quant qs")?;
        check_len(d, tokens * (cols / ACT_BLOCK), "rms_norm_q8_quant d")?;
        if gamma.is_none() && delta.is_none() {
            let nb32 = cols / ACT_BLOCK;
            let mut a = Args::new();
            a.buf(x).buf(qs).buf(d).push(cols as i32).push(q_stride as i32);
            // SAFETY: arguments match `q8_quant_fast` (8 warps per block, 1 warp per Q8_0 block).
            return unsafe { self.q8_quant.launch(stream, (nb32.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) };
        }
        let shared = if gamma.is_some() { cols * 4 } else { 0 };
        if shared > self.shared_limit {
            return Err(Error::InvalidArgument(format!("rms_norm_q8_quant cols {cols} exceeds shared memory limit")));
        }
        let mut a = Args::new();
        a.buf(x);
        if let Some(g) = gamma { a.buf(g); } else { a.null(); }
        if let Some(dl) = delta { a.buf(dl); } else { a.null(); }
        a.buf(qs).buf(d).push(cols as i32).push(q_stride as i32).push(eps);
        // SAFETY: arguments match `rms_norm_q8_quant_fast`.
        unsafe { self.rms_norm_q8_quant.launch(stream, (tokens as u32, 1, 1), (256, 1, 1), shared as u32, &a) }
    }

    /// Multi-block fused activation + `Q8_0` quantization (`mode`: `0 = unary relu2`, `1 = paired swiglu`, `2 = paired relu2*up`, `3 = paired geglu`).
    #[allow(clippy::too_many_arguments)]
    pub fn act_q8_quant(
        &self,
        stream: &Stream,
        src: &DeviceBuffer<f32>,
        qs: &DeviceBuffer<i8>,
        d: &DeviceBuffer<f32>,
        tokens: usize,
        cols: usize,
        q_stride: usize,
        mode: i32,
    ) -> Result<()> {
        if tokens == 0 || cols == 0 || !cols.is_multiple_of(ACT_BLOCK) || q_stride < cols || !(0..=3).contains(&mode) {
            return Err(Error::InvalidArgument("invalid act_q8_quant arguments".into()));
        }
        let src_cols = if mode == 0 { cols } else { 2 * cols };
        check_len(src, tokens * src_cols, "act_q8_quant src")?;
        check_len(qs, (tokens - 1) * q_stride + cols, "act_q8_quant qs")?;
        check_len(d, tokens * (cols / ACT_BLOCK), "act_q8_quant d")?;
        let nb32 = cols / ACT_BLOCK;
        let mut a = Args::new();
        a.buf(src).buf(qs).buf(d).push(cols as i32).push(q_stride as i32).push(mode);
        // SAFETY: arguments match `act_q8_quant_fast`.
        unsafe { self.act_q8_quant.launch(stream, (nb32.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Single-precision final RMSNorm for `F16` output heads (`I2_S`), without FP64 or F16 rounding.
    pub fn final_norm(&self, stream: &Stream, h: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, cols: usize, eps: f32) -> Result<()> {
        if cols == 0 {
            return Err(Error::InvalidArgument("final_norm needs positive cols".into()));
        }
        check_len(h, cols, "final_norm_fast h")?;
        check_len(w, cols, "final_norm_fast w")?;
        check_len(out, cols, "final_norm_fast out")?;
        let mut a = Args::new();
        a.buf(h).buf(w).buf(out).push(cols as i32).push(eps);
        // SAFETY: arguments match `final_norm_fast`.
        unsafe { self.final_norm.launch(stream, (1, 1, 1), (1024, 1, 1), 0, &a) }
    }

    /// Vectorized `F16` output head (`I2_S`) caching `x[cols]` in shared memory and loading `W` as `uint4`.
    pub fn lm_head(&self, stream: &Stream, w: &DeviceBuffer<u16>, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, vocab: usize, cols: usize) -> Result<()> {
        if vocab == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(Error::InvalidArgument("lm_head_fast needs cols multiple of 32".into()));
        }
        let smem = cols * 4;
        if smem > self.shared_limit {
            return Err(Error::InvalidArgument(format!("lm_head_fast cols {cols} exceeds shared memory limit")));
        }
        check_len(w, vocab * cols, "lm_head_fast W")?;
        check_len(x, cols, "lm_head_fast x")?;
        check_len(out, vocab, "lm_head_fast out")?;
        let mut a = Args::new();
        a.buf(w).buf(x).buf(out).push(vocab as i32).push(cols as i32);
        // SAFETY: arguments match `lm_head_fast`.
        unsafe { self.lm_head.launch(stream, (vocab.div_ceil(8) as u32, 1, 1), (256, 1, 1), smem as u32, &a) }
    }

    /// Fast F16-derived output head with 8-bit codes and 4-bit residuals.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q12(&self, stream: &Stream, qs: &DeviceBuffer<i8>, rs: &DeviceBuffer<u8>, scales: &DeviceBuffer<u16>, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, vocab: usize, cols: usize) -> Result<()> {
        if vocab == 0 || cols == 0 || !cols.is_multiple_of(32) || cols * 4 > self.shared_limit {
            return Err(Error::InvalidArgument("invalid compressed head dimensions".into()));
        }
        check_len(qs, vocab * cols, "head codes")?;
        check_len(rs, vocab * cols / 2, "head residuals")?;
        check_len(scales, vocab * cols / 32, "head scales")?;
        check_len(x, cols, "head input")?;
        check_len(out, vocab, "head output")?;
        let mut a = Args::new();
        a.buf(qs).buf(rs).buf(scales).buf(x).buf(out).push(vocab as i32).push(cols as i32);
        // SAFETY: arguments match `lm_head_q12` and all buffers were checked above.
        unsafe { self.lm_head_q12.launch(stream, (vocab.div_ceil(8) as u32, 1, 1), (256, 1, 1), (cols * 4) as u32, &a) }
    }

    /// Single-precision per-tensor RMSNorm + INT8 quantization for `I2_S` single-token decode (eliminates FP64 reduction).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_quant(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        gamma: Option<&DeviceBuffer<f32>>,
        act: &DeviceBuffer<i8>,
        act_sum: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        cols: usize,
        eps: f32,
        residual: Option<(&DeviceBuffer<i32>, f32)>,
        prefetch: Option<Prefetch>,
    ) -> Result<()> {
        check_len(x, cols, "rms_quant_fast input")?;
        check_len(act, act_entries(cols) * 8, "rms_quant_fast output")?;
        check_len(act_sum, 1, "act_sum")?;
        check_len(act_scale, 1, "act_scale")?;
        if let Some(g) = gamma {
            check_len(g, cols, "norm weights")?;
        }
        if residual.is_some() && gamma.is_none() {
            return Err(Error::InvalidArgument("residual add requires gamma".into()));
        }
        if cols * 4 > self.shared_limit {
            return Err(Error::InvalidArgument(format!("{cols} columns exceed shared memory")));
        }
        let (idx, threads) = if gamma.is_some() {
            let i = RMS_QUANT_MAX_COLS
                .iter()
                .position(|&m| cols <= m)
                .ok_or_else(|| Error::InvalidArgument(format!("norm over {cols} cols exceeds {}", RMS_QUANT_MAX_COLS[3])))?;
            (i, 512)
        } else {
            (0, 1024)
        };
        let mut a = Args::new();
        a.buf(x);
        if let Some(g) = gamma { a.buf(g); } else { a.null(); }
        a.buf(act).buf(act_sum).buf(act_scale).push(cols as i32).push(eps).push(gamma.is_some() as i32);
        match residual {
            Some((d, ws)) => {
                check_len(d, cols, "residual delta")?;
                a.buf(d).push(ws)
            }
            None => a.null().push(0f32),
        };
        match prefetch {
            Some(p) => a.ptr(p.base).push(p.row_bytes).push(p.rows as i32).push(PREFETCH_LINES),
            None => a.null().push(0usize).push(0i32).push(0i32),
        };
        let blocks = if prefetch.is_some() { RMS_QUANT_PREFETCH_BLOCKS } else { 1 };
        // SAFETY: arguments match `rms_quant_i2s_fast_p*`.
        unsafe { self.rms_quant[idx].launch(stream, (blocks, 1, 1), (threads, 1, 1), (cols * 4) as u32, &a) }
    }

    /// Single-precision per-tensor RMSNorm + INT8 quantization for `I2_S` batched prefill (`nat` row layout).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_quant_nat(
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
        if tokens == 0 {
            return Err(Error::InvalidArgument("rms_quant_nat needs at least one token".into()));
        }
        check_len(x, tokens * cols, "rms_quant_nat_fast x")?;
        check_len(act, tokens * act_stride(cols), "rms_quant_nat_fast act")?;
        check_len(act_sum, tokens, "act_sum")?;
        check_len(act_scale, tokens, "act_scale")?;
        if let Some(g) = gamma {
            check_len(g, cols, "norm weights")?;
        }
        if residual.is_some() && gamma.is_none() {
            return Err(Error::InvalidArgument("residual add requires gamma".into()));
        }
        if cols * 4 > self.shared_limit {
            return Err(Error::InvalidArgument(format!("{cols} columns exceed shared memory")));
        }
        let (idx, threads) = if gamma.is_some() {
            let i = RMS_QUANT_NAT_MAX_COLS
                .iter()
                .position(|&m| cols <= m)
                .ok_or_else(|| Error::InvalidArgument(format!("norm over {cols} cols exceeds {}", RMS_QUANT_NAT_MAX_COLS[3])))?;
            (i, 256)
        } else {
            (0, 1024)
        };
        let mut a = Args::new();
        a.buf(x);
        if let Some(g) = gamma { a.buf(g); } else { a.null(); }
        a.buf(act).buf(act_sum).buf(act_scale).push(cols as i32).push(eps).push(gamma.is_some() as i32);
        match residual {
            Some((d, ws)) => {
                check_len(d, tokens * cols, "residual delta")?;
                a.buf(d).push(ws)
            }
            None => a.null().push(0f32),
        };
        // SAFETY: arguments match `rms_quant_nat_i2s_fast_p*`.
        unsafe { self.rms_quant_nat[idx].launch(stream, (tokens as u32, 1, 1), (threads, 1, 1), (cols * 4) as u32, &a) }
    }
}
