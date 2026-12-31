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
    /// Uploads a matrix in the original GGUF `Q6_K` block layout.
    pub fn from_gguf(device: &impl Upload, data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        let count = rows.checked_mul(cols / 256)
            .ok_or_else(|| Error::InvalidArgument("Q6_K matrix dimensions overflow".into()))?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) || count.checked_mul(210) != Some(data.len()) {
            return Err(Error::InvalidArgument("invalid GGUF Q6_K tensor dimensions or payload".into()));
        }
        let mut ql = Vec::with_capacity(count * 128);
        let mut qh = Vec::with_capacity(count * 64);
        let mut scales = Vec::with_capacity(count * 16);
        let mut d = Vec::with_capacity(count);
        for b in data.chunks_exact(210) {
            ql.extend_from_slice(&b[0..128]);
            qh.extend_from_slice(&b[128..192]);
            scales.extend(b[192..208].iter().map(|&v| v as i8));
            d.push(u16::from_le_bytes([b[208], b[209]]));
        }
        Self::new(device, &ql, &qh, &scales, &d, rows, cols)
    }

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
    gemv_q5_k: Function,
    gemv_q2_k: Function,
    gemv_q3_k: Function,
    gemv_q4_k: Function,
    gemv_q6_k_raw: Function,
    fill_neg_inf: Function,
    scatter_kept_logits: Function,
    add_bias_f32_batch: Function,
    post_scale_bias_qkv_batch: Function,
    residual_add_bias_batch: Function,
    relu2_f32_batch: Function,
    geglu_f32_batch: Function,
}

impl QuantKernels {
    pub fn new(device: &Device) -> Result<Self> {
        let module = device.module("quant")?;
        Ok(Self {
            gemv_q4_0: module.function("gemv_q4_0")?,
            q8_k_quant: module.function("q8_k_quant")?,
            gemv_q6_k: module.function("gemv_q6_k")?,
            gemv_q5_k: module.function("gemv_q5_k")?,
            gemv_q2_k: module.function("gemv_q2_k")?,
            gemv_q3_k: module.function("gemv_q3_k")?,
            gemv_q4_k: module.function("gemv_q4_k")?,
            gemv_q6_k_raw: module.function("gemv_q6_k_raw")?,
            fill_neg_inf: module.function("fill_neg_inf")?,
            scatter_kept_logits: module.function("scatter_kept_logits")?,
            add_bias_f32_batch: module.function("add_bias_f32_batch")?,
            post_scale_bias_qkv_batch: module.function("post_scale_bias_qkv_batch")?,
            residual_add_bias_batch: module.function("residual_add_bias_batch")?,
            relu2_f32_batch: module.function("relu2_f32_batch")?,
            geglu_f32_batch: module.function("geglu_f32_batch")?,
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

    /// Multiplies raw GGUF `Q5_K` rows by one `Q8_K` activation row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q5_k(
        &self, stream: &Stream, weights: &DeviceBuffer<u8>, rows: usize, cols: usize,
        qs: &DeviceBuffer<i8>, bsums: &DeviceBuffer<i16>, scales: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::InvalidArgument("Q5_K requires rows and a nonzero multiple of 256 columns".into()));
        }
        let nb = cols / 256;
        let bytes = rows.checked_mul(nb).and_then(|n| n.checked_mul(176))
            .ok_or_else(|| Error::InvalidArgument("Q5_K matrix size overflows".into()))?;
        check_len(weights, bytes, "Q5_K weights")?;
        check_len(qs, cols, "Q8_K activations")?;
        check_len(bsums, nb * 16, "Q8_K bsums")?;
        check_len(scales, nb, "Q8_K scales")?;
        check_len(out, rows, "Q5_K output")?;
        let mut a = Args::new();
        a.buf(weights).buf(qs).buf(bsums).buf(scales).buf(out).push(rows as i32).push(cols as i32);
        // SAFETY: the geometry and buffers were checked above, and arguments match the kernel signature.
        unsafe { self.gemv_q5_k.launch(stream, (rows.div_ceil(32) as u32, 1, 1), (256, 1, 1), 0, &a) }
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

    /// `out[t][i] = gelu_fp16(gate[t][i]) * up[t][i]` for `[tokens][2 * inter]`.
    pub fn geglu_f32(&self, stream: &Stream, gate_up: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, inter: usize, tokens: usize) -> Result<()> {
        check_len(gate_up, tokens * 2 * inter, "geglu_f32 gate_up")?;
        check_len(out, tokens * inter, "geglu_f32 out")?;
        let mut a = Args::new();
        a.buf(gate_up).buf(out).push(inter as i32).push(tokens as i32);
        // SAFETY: arguments match `geglu_f32_batch`.
        unsafe { self.geglu_f32_batch.launch(stream, (inter.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Multiplies raw GGUF `Q2_K` rows (`row_offset..row_offset + rows`) by one `Q8_K` activation row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q2_k(
        &self,
        stream: &Stream,
        weights: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
        qs: &DeviceBuffer<i8>,
        bsums: &DeviceBuffer<i16>,
        scales: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        self.gemv_k_raw(&self.gemv_q2_k, 84, true, stream, weights, rows, cols, row_offset, qs, Some(bsums), scales, out)
    }

    /// Multiplies raw GGUF `Q3_K` rows (`row_offset..row_offset + rows`) by one `Q8_K` activation row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q3_k(
        &self,
        stream: &Stream,
        weights: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
        qs: &DeviceBuffer<i8>,
        scales: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        self.gemv_k_raw(&self.gemv_q3_k, 110, false, stream, weights, rows, cols, row_offset, qs, None, scales, out)
    }

    /// Multiplies raw GGUF `Q4_K` rows (`row_offset..row_offset + rows`) by one `Q8_K` activation row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_k(
        &self,
        stream: &Stream,
        weights: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
        qs: &DeviceBuffer<i8>,
        bsums: &DeviceBuffer<i16>,
        scales: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        self.gemv_k_raw(&self.gemv_q4_k, 144, true, stream, weights, rows, cols, row_offset, qs, Some(bsums), scales, out)
    }

    /// Multiplies raw GGUF `Q6_K` rows (`row_offset..row_offset + rows`) by one `Q8_K` activation row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q6_k_raw(
        &self,
        stream: &Stream,
        weights: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
        qs: &DeviceBuffer<i8>,
        bsums: &DeviceBuffer<i16>,
        scales: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        self.gemv_k_raw(&self.gemv_q6_k_raw, 210, true, stream, weights, rows, cols, row_offset, qs, Some(bsums), scales, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_k_raw(
        &self,
        func: &Function,
        block_bytes: usize,
        needs_bsums: bool,
        stream: &Stream,
        weights: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
        qs: &DeviceBuffer<i8>,
        bsums: Option<&DeviceBuffer<i16>>,
        scales: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::InvalidArgument("K-quant GEMV requires rows and a nonzero multiple of 256 columns".into()));
        }
        let nb = cols / 256;
        let bytes = row_offset
            .checked_add(rows)
            .and_then(|r| r.checked_mul(nb))
            .and_then(|n| n.checked_mul(block_bytes))
            .ok_or_else(|| Error::InvalidArgument("K-quant matrix size overflows".into()))?;
        check_len(weights, bytes, "K-quant weights")?;
        check_len(qs, cols, "Q8_K activations")?;
        check_len(scales, nb, "Q8_K scales")?;
        check_len(out, rows, "K-quant output")?;
        let mut a = Args::new();
        a.buf(weights).buf(qs);
        if needs_bsums {
            let b = bsums.ok_or_else(|| Error::InvalidArgument("missing Q8_K bsums".into()))?;
            check_len(b, nb * 16, "Q8_K bsums")?;
            a.buf(b);
        }
        a.buf(scales).buf(out).push(rows as i32).push(cols as i32).push(row_offset as i32);
        // SAFETY: geometry and buffers verified above; matches `gemv_q{2,3,4,6}_k*`.
        unsafe { func.launch(stream, (rows.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Fills `logits[0..vocab]` with `-inf` and scatters `kept_logits[0..n_kept]` into `logits[kept_ids[i]]`.
    pub fn scatter_kept_logits(
        &self,
        stream: &Stream,
        logits: &DeviceBuffer<f32>,
        vocab: usize,
        kept_logits: &DeviceBuffer<f32>,
        kept_ids: &DeviceBuffer<i32>,
        n_kept: usize,
    ) -> Result<()> {
        check_len(logits, vocab, "logits")?;
        check_len(kept_logits, n_kept, "kept_logits")?;
        check_len(kept_ids, n_kept, "kept_ids")?;
        let mut a = Args::new();
        a.buf(logits).push(vocab as i32);
        // SAFETY: arguments match `fill_neg_inf`.
        unsafe { self.fill_neg_inf.launch(stream, (vocab.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &a)? };
        let mut b = Args::new();
        b.buf(logits).buf(kept_logits).buf(kept_ids).push(n_kept as i32);
        // SAFETY: arguments match `scatter_kept_logits`.
        unsafe { self.scatter_kept_logits.launch(stream, (n_kept.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &b) }
    }
}
