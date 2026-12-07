//! Launchers for quantized heads (`Q4_0`, `Q6_K`, `Q8_K`) and dense-model unification helpers (`kernels/quant.cu`).

use crate::device::{Args, Device, DeviceBuffer, Function, Stream, Upload};
use crate::error::{Error, Result};

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

/// A `Q4_0` matrix on the device: nibble pairs `[rows][cols / 2]` and one F16 scale per 32 weights.
pub struct Q4_0Matrix {
    qs: DeviceBuffer<u8>,
    scales: DeviceBuffer<u16>,
    rows: usize,
    cols: usize,
}

impl Q4_0Matrix {
    /// Uploads a `Q4_0` matrix (`cols % 32 == 0`).
    pub fn new(device: &impl Upload, qs: &[u8], scales_f16: &[u16], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || qs.len() != rows * (cols / 2) || scales_f16.len() != rows * (cols / 32) {
            return Err(Error::InvalidArgument(format!("a {rows} x {cols} Q4_0 matrix needs {} nibble bytes and {} scales", rows * (cols / 2), rows * (cols / 32))));
        }
        Ok(Self { qs: device.upload(qs)?, scales: device.upload(scales_f16)?, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn device_bytes(&self) -> usize {
        self.qs.byte_len() + self.scales.byte_len()
    }
}

/// A `Q6_K` matrix on the device: `nb = rows * (cols / 256)` super-blocks.
pub struct Q6KMatrix {
    ql: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    scales: DeviceBuffer<i8>,
    d: DeviceBuffer<u16>,
    rows: usize,
    cols: usize,
}

impl Q6KMatrix {
    /// Uploads a `Q6_K` matrix (`cols % 256 == 0`).
    pub fn new(
        device: &impl Upload,
        ql: &[u8],
        qh: &[u8],
        scales: &[i8],
        d_f16: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::InvalidArgument(format!("Q6_K matrix ({rows} x {cols}) needs cols a multiple of 256")));
        }
        let nb = rows * (cols / 256);
        if ql.len() != nb * 128 || qh.len() != nb * 64 || scales.len() != nb * 16 || d_f16.len() != nb {
            return Err(Error::InvalidArgument(format!("Q6_K matrix ({rows} x {cols}) slice lengths do not match")));
        }
        Ok(Self {
            ql: device.upload(ql)?,
            qh: device.upload(qh)?,
            scales: device.upload(scales)?,
            d: device.upload(d_f16)?,
            rows,
            cols,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn device_bytes(&self) -> usize {
        self.ql.byte_len() + self.qh.byte_len() + self.scales.byte_len() + self.d.byte_len()
    }
}

/// Loaded kernels from `kernels/quant.cu`.
pub struct QuantKernels {
    gemv_q4_0: Function,
    q8_k_quant: Function,
    gemv_q6_k: Function,
    add_bias_f32_batch: Function,
    post_scale_bias_qkv_batch: Function,
    residual_add_bias_batch: Function,
    relu2_f32_batch: Function,
}

impl QuantKernels {
    pub fn new(device: &Device) -> Result<Self> {
        let module = device.module("quant")?;
        Ok(Self {
            gemv_q4_0: module.function("gemv_q4_0")?,
            q8_k_quant: module.function("q8_k_quant")?,
            gemv_q6_k: module.function("gemv_q6_k")?,
            add_bias_f32_batch: module.function("add_bias_f32_batch")?,
            post_scale_bias_qkv_batch: module.function("post_scale_bias_qkv_batch")?,
            residual_add_bias_batch: module.function("residual_add_bias_batch")?,
            relu2_f32_batch: module.function("relu2_f32_batch")?,
        })
    }

    /// `out[r] = dot_q4_0_q8_0(row r of m, qs/ad)`.
    pub fn gemv_q4_0(&self, stream: &Stream, m: &Q4_0Matrix, qs: &DeviceBuffer<i8>, ad: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
        check_len(qs, m.cols, "Q8_0 activations")?;
        check_len(ad, m.cols / 32, "Q8_0 activation scales")?;
        check_len(out, m.rows, "Q4_0 output")?;
        let mut a = Args::new();
        a.buf(&m.qs).buf(&m.scales).buf(qs).buf(ad).buf(out).push(m.rows as i32).push(m.cols as i32);
        // SAFETY: arguments match `gemv_q4_0`.
        unsafe { self.gemv_q4_0.launch(stream, (m.rows.div_ceil(32) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Quantizes `cols` (`% 256 == 0`) floats into `Q8_K` (`qs`, `bsums`, `d`).
    pub fn q8_k_quant(&self, stream: &Stream, x: &DeviceBuffer<f32>, qs: &DeviceBuffer<i8>, bsums: &DeviceBuffer<i16>, d: &DeviceBuffer<f32>, cols: usize) -> Result<()> {
        if cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::InvalidArgument("q8_k_quant needs a non-zero multiple of 256".into()));
        }
        let blocks = cols / 256;
        check_len(x, cols, "q8_k_quant input")?;
        check_len(qs, cols, "q8_k_quant qs")?;
        check_len(bsums, blocks * 16, "q8_k_quant bsums")?;
        check_len(d, blocks, "q8_k_quant d")?;
        let mut a = Args::new();
        a.buf(x).buf(qs).buf(bsums).buf(d).push(blocks as i32);
        // SAFETY: arguments match `q8_k_quant`.
        unsafe { self.q8_k_quant.launch(stream, (blocks.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// `out[r] = dot_q6_k_q8_k(row r of m, qs/bsums/d)`.
    pub fn gemv_q6_k(
        &self,
        stream: &Stream,
        m: &Q6KMatrix,
        qs: &DeviceBuffer<i8>,
        bsums: &DeviceBuffer<i16>,
        d: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        let nb = m.cols / 256;
        check_len(qs, m.cols, "Q8_K activations")?;
        check_len(bsums, nb * 16, "Q8_K bsums")?;
        check_len(d, nb, "Q8_K scales")?;
        check_len(out, m.rows, "Q6_K output")?;
        let mut a = Args::new();
        a.buf(&m.ql).buf(&m.qh).buf(&m.scales).buf(&m.d).buf(qs).buf(bsums).buf(d).buf(out).push(m.rows as i32).push(m.cols as i32);
        // SAFETY: arguments match `gemv_q6_k`.
        unsafe { self.gemv_q6_k.launch(stream, (m.rows.div_ceil(32) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Adds a 1D bias `[rows]` to `tokens` rows of `x` (`[tokens][rows]`).
    pub fn add_bias_f32(&self, stream: &Stream, x: &DeviceBuffer<f32>, bias: &DeviceBuffer<f32>, rows: usize, tokens: usize) -> Result<()> {
        check_len(x, tokens * rows, "add_bias_f32 x")?;
        check_len(bias, rows, "add_bias_f32 bias")?;
        let mut a = Args::new();
        a.buf(x).buf(bias).push(rows as i32).push(tokens as i32);
        // SAFETY: arguments match `add_bias_f32_batch`.
        unsafe { self.add_bias_f32_batch.launch(stream, (rows.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Post-scales stacked `int32` QKV (`[tokens][q_dim + 2 * kv_dim]`) into F32 `out`, adding optional stacked `bias`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_scale_bias_qkv(
        &self,
        stream: &Stream,
        qkv: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        ws: (f32, f32, f32),
        bias: Option<&DeviceBuffer<f32>>,
        out: &DeviceBuffer<f32>,
        q_dim: usize,
        kv_dim: usize,
        tokens: usize,
    ) -> Result<()> {
        let total = q_dim + 2 * kv_dim;
        check_len(qkv, tokens * total, "post_scale_bias_qkv in")?;
        check_len(act_scale, tokens, "post_scale_bias_qkv scale")?;
        check_len(out, tokens * total, "post_scale_bias_qkv out")?;
        if let Some(b) = bias {
            check_len(b, total, "post_scale_bias_qkv bias")?;
        }
        let mut a = Args::new();
        a.buf(qkv).buf(act_scale).push(ws.0).push(ws.1).push(ws.2);
        match bias {
            Some(b) => a.buf(b),
            None => a.null(),
        };
        a.buf(out).push(q_dim as i32).push(kv_dim as i32).push(tokens as i32);
        // SAFETY: arguments match `post_scale_bias_qkv_batch`.
        unsafe { self.post_scale_bias_qkv_batch.launch(stream, (total.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// `h[t][i] += float(delta[t][i]) * (ws / act_scale[t]) + bias[i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_bias(
        &self,
        stream: &Stream,
        h: &DeviceBuffer<f32>,
        delta: &DeviceBuffer<i32>,
        act_scale: &DeviceBuffer<f32>,
        ws: f32,
        bias: &DeviceBuffer<f32>,
        n: usize,
        tokens: usize,
    ) -> Result<()> {
        check_len(h, tokens * n, "residual_add_bias h")?;
        check_len(delta, tokens * n, "residual_add_bias delta")?;
        check_len(act_scale, tokens, "residual_add_bias scale")?;
        check_len(bias, n, "residual_add_bias bias")?;
        let mut a = Args::new();
        a.buf(h).buf(delta).buf(act_scale).push(ws).buf(bias).push(n as i32).push(tokens as i32);
        // SAFETY: arguments match `residual_add_bias_batch`.
        unsafe { self.residual_add_bias_batch.launch(stream, (n.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// `out[t][i] = max(0, gate[t][i])^2 * up[t][i]` for `[tokens][2 * inter]`.
    pub fn relu2_f32(&self, stream: &Stream, gate_up: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, inter: usize, tokens: usize) -> Result<()> {
        check_len(gate_up, tokens * 2 * inter, "relu2_f32 gate_up")?;
        check_len(out, tokens * inter, "relu2_f32 out")?;
        let mut a = Args::new();
        a.buf(gate_up).buf(out).push(inter as i32).push(tokens as i32);
        // SAFETY: arguments match `relu2_f32_batch`.
        unsafe { self.relu2_f32_batch.launch(stream, (inter.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
