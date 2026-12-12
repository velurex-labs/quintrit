//! Launchers of the fast hybrid Qwen3.5 (`Bonsai-2`) and Nemotron-H MoE CUDA kernels (`kernels/fast_hybrid.cu`) for `GpuMode::Fast`.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::hybrid::{DeltaNetLayout, ValueHeadPermutation, MAX_HADAMARD_BLOCK};
use crate::nemotron::{MambaLayout, Q8Matrix};

const SCAN_CHANNELS: [usize; 3] = [4, 2, 1];
const SCAN_CHUNKS: [usize; 2] = [4, 8];

fn check_len<T: Copy>(b: &DeviceBuffer<T>, need: usize, what: &str) -> Result<()> {
    if b.len() < need {
        return Err(Error::InvalidArgument(format!("{what}: buffer holds {} elements, {need} are needed", b.len())));
    }
    Ok(())
}

fn check_tokens(tokens: usize) -> Result<()> {
    if tokens == 0 {
        return Err(Error::InvalidArgument("a batch needs at least one token".into()));
    }
    Ok(())
}

/// Loaded fast Qwen3.5 / Nemotron-H decode and prefill kernels (`kernels/fast_hybrid.cu`).
pub struct FastHybridKernels {
    hadamard: Function,
    hadamard_q8: Function,
    gemv_f32_blk: Function,
    gemv_f32_batch: Function,
    gemv_bf16_blk: Function,
    gemv_bf16_batch: Function,
    gemv_q8: Function,
    gdn_gates: Function,
    gdn_conv: Function,
    gdn_conv_batch: Function,
    gdn_l2: Function,
    gdn_recur: Function,
    gdn_recur_batch: Function,
    gdn_out_norm: Function,
    attn_gate: Function,
    norm_joint: Function,
    mamba_conv: Function,
    mamba_conv_batch: Function,
    mamba_dt_batch: Function,
    mamba_scan: Function,
    mamba_scan_batch: Vec<(usize, usize, Function)>,
    mamba_norm_groups: Function,
}

impl FastHybridKernels {
    /// Loads the fast hybrid and Nemotron kernels.
    pub fn new(device: &Device) -> Result<FastHybridKernels> {
        let module = device.module("fast_hybrid")?;
        let hadamard = module.function("fast_hadamard_blocks")?;
        let hadamard_q8 = module.function("fast_hadamard_q8_quant")?;
        let gemv_q8 = module.function("fast_gemv_q8")?;
        let had_smem = MAX_HADAMARD_BLOCK as u32 * 4;
        hadamard.set_max_dynamic_shared(had_smem)?;
        hadamard_q8.set_max_dynamic_shared(had_smem)?;
        gemv_q8.set_max_dynamic_shared(48 * 1024)?;
        let mut mamba_scan_batch = Vec::with_capacity(SCAN_CHUNKS.len() * SCAN_CHANNELS.len());
        for c in SCAN_CHUNKS {
            for k in SCAN_CHANNELS {
                mamba_scan_batch.push((k, c, module.function(&format!("fast_mamba_scan_batch_k{k}_c{c}"))?));
            }
        }
        Ok(FastHybridKernels {
            hadamard,
            hadamard_q8,
            gemv_f32_blk: module.function("fast_gemv_f32_blk")?,
            gemv_f32_batch: module.function("fast_gemv_f32_batch")?,
            gemv_bf16_blk: module.function("fast_gemv_bf16_blk")?,
            gemv_bf16_batch: module.function("fast_gemv_bf16_batch")?,
            gemv_q8,
            gdn_gates: module.function("fast_gdn_gates_batch")?,
            gdn_conv: module.function("fast_gdn_conv")?,
            gdn_conv_batch: module.function("fast_gdn_conv_batch")?,
            gdn_l2: module.function("fast_gdn_l2_batch")?,
            gdn_recur: module.function("fast_gdn_recur")?,
            gdn_recur_batch: module.function("fast_gdn_recur_batch")?,
            gdn_out_norm: module.function("fast_gdn_out_norm_batch")?,
            attn_gate: module.function("fast_attn_gate_batch")?,
            norm_joint: module.function("fast_rms_norm_joint_batch")?,
            mamba_conv: module.function("fast_mamba_conv")?,
            mamba_conv_batch: module.function("fast_mamba_conv_batch")?,
            mamba_dt_batch: module.function("fast_mamba_dt_batch")?,
            mamba_scan: module.function("fast_mamba_scan")?,
            mamba_scan_batch,
            mamba_norm_groups: module.function("fast_rms_norm_groups_batch")?,
        })
    }

    /// Warp-shuffle-accelerated Walsh-Hadamard transform (`block` power of two in `32..=MAX_HADAMARD_BLOCK`).
    #[allow(clippy::too_many_arguments)]
    pub fn hadamard(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        n: usize,
        block: usize,
        signs: Option<&DeviceBuffer<f32>>,
        perm: Option<ValueHeadPermutation>,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if block < 32 || !block.is_power_of_two() || block > MAX_HADAMARD_BLOCK || n % block != 0 {
            return Err(Error::InvalidArgument(format!("fast Hadamard needs power-of-two block 32..={MAX_HADAMARD_BLOCK} dividing {n}")));
        }
        check_len(x, tokens * n, "Hadamard input")?;
        check_len(out, tokens * n, "Hadamard output")?;
        if let Some(s) = signs {
            check_len(s, n, "Hadamard signs")?;
        }
        let (phd, pnk, prep) = match perm {
            Some(p) => {
                if p.head_dim * p.k_heads * p.repeats != n {
                    return Err(Error::InvalidArgument("the value-head permutation does not cover the input".into()));
                }
                (p.head_dim, p.k_heads, p.repeats)
            }
            None => (0, 0, 0),
        };
        let scale = 1.0f32 / (block as f32).sqrt();
        let mut a = Args::new();
        a.buf(x).buf(out);
        match signs {
            Some(s) => a.buf(s),
            None => a.null(),
        };
        a.push(block as i32).push(scale).push(phd as i32).push(pnk as i32).push(prep as i32).push(n as i32);
        let threads = block.min(1024) as u32;
        let smem = if block > 32 { (block * 4) as u32 } else { 0 };
        // SAFETY: arguments match `fast_hadamard_blocks`.
        unsafe { self.hadamard.launch(stream, ((n / block) as u32, tokens as u32, 1), (threads, 1, 1), smem, &a) }
    }

    /// Fused Walsh-Hadamard transform and `Q8_0` quantization directly into `(qs, ad)` (`tokens >= 1`, `block >= 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn hadamard_q8_quant(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        qs: &DeviceBuffer<i8>,
        ad: &DeviceBuffer<f32>,
        n: usize,
        qs_stride: usize,
        block: usize,
        signs: Option<&DeviceBuffer<f32>>,
        perm: Option<ValueHeadPermutation>,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if block < 32 || !block.is_power_of_two() || block > MAX_HADAMARD_BLOCK || n % block != 0 || qs_stride < n {
            return Err(Error::InvalidArgument(format!("fused Hadamard-Q8 needs power-of-two block 32..={MAX_HADAMARD_BLOCK} dividing {n}")));
        }
        check_len(x, tokens * n, "Hadamard input")?;
        check_len(qs, tokens * qs_stride, "Q8_0 codes")?;
        check_len(ad, tokens * (n / 32), "Q8_0 scales")?;
        if let Some(s) = signs {
            check_len(s, n, "Hadamard signs")?;
        }
        let (phd, pnk, prep) = match perm {
            Some(p) => {
                if p.head_dim * p.k_heads * p.repeats != n {
                    return Err(Error::InvalidArgument("the value-head permutation does not cover the input".into()));
                }
                (p.head_dim, p.k_heads, p.repeats)
            }
            None => (0, 0, 0),
        };
        let scale = 1.0f32 / (block as f32).sqrt();
        let mut a = Args::new();
        a.buf(x).buf(qs).buf(ad);
        match signs {
            Some(s) => a.buf(s),
            None => a.null(),
        };
        a.push(block as i32)
            .push(scale)
            .push(phd as i32)
            .push(pnk as i32)
            .push(prep as i32)
            .push(n as i32)
            .push(qs_stride as i32);
        let threads = block.min(1024) as u32;
        let smem = if block > 32 { (block * 4) as u32 } else { 0 };
        // SAFETY: arguments match `fast_hadamard_q8_quant`.
        unsafe { self.hadamard_q8.launch(stream, ((n / block) as u32, tokens as u32, 1), (threads, 1, 1), smem, &a) }
    }

    /// Vectorized `F32` matrix-vector/matrix-matrix product (`cols` a multiple of 32).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f32(
        &self,
        stream: &Stream,
        tokens: usize,
        w: &DeviceBuffer<f32>,
        x: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if cols == 0 || cols % 32 != 0 {
            return Err(Error::InvalidArgument("gemv_f32 needs cols a positive multiple of 32".into()));
        }
        check_len(w, rows * cols, "F32 weights")?;
        check_len(x, tokens * cols, "F32 input")?;
        check_len(out, out_off + (tokens - 1) * out_stride + rows, "F32 out")?;
        if tokens == 1 && rows <= 256 {
            let mut a = Args::new();
            a.buf(w).buf(x).ptr(out.ptr().offset_bytes(out_off * 4)).push(rows as i32).push(cols as i32);
            // SAFETY: arguments match `fast_gemv_f32_blk`.
            return unsafe { self.gemv_f32_blk.launch(stream, (rows as u32, 1, 1), (256, 1, 1), 0, &a) };
        }
        let mut a = Args::new();
        a.buf(w)
            .buf(x)
            .ptr(out.ptr().offset_bytes(out_off * 4))
            .push(rows as i32)
            .push(cols as i32)
            .push(out_stride as i32);
        // SAFETY: arguments match `fast_gemv_f32_batch`.
        unsafe { self.gemv_f32_batch.launch(stream, (rows.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Vectorized `BF16` matrix-vector/matrix-matrix product (`cols` a multiple of 32).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16(
        &self,
        stream: &Stream,
        tokens: usize,
        w: &DeviceBuffer<u16>,
        x: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        out_off: usize,
        out_stride: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if cols == 0 || cols % 32 != 0 {
            return Err(Error::InvalidArgument("gemv_bf16 needs cols a positive multiple of 32".into()));
        }
        check_len(w, rows * cols, "BF16 weights")?;
        check_len(x, tokens * cols, "BF16 input")?;
        check_len(out, out_off + (tokens - 1) * out_stride + rows, "BF16 out")?;
        if tokens == 1 && rows <= 256 {
            let mut a = Args::new();
            a.buf(w).buf(x).ptr(out.ptr().offset_bytes(out_off * 4)).push(rows as i32).push(cols as i32);
            // SAFETY: arguments match `fast_gemv_bf16_blk`.
            return unsafe { self.gemv_bf16_blk.launch(stream, (rows as u32, 1, 1), (256, 1, 1), 0, &a) };
        }
        let mut a = Args::new();
        a.buf(w)
            .buf(x)
            .ptr(out.ptr().offset_bytes(out_off * 4))
            .push(rows as i32)
            .push(cols as i32)
            .push(out_stride as i32);
        // SAFETY: arguments match `fast_gemv_bf16_batch`.
        unsafe { self.gemv_bf16_batch.launch(stream, (rows.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast shared-memory-cached `Q8_0` GEMV (`cols <= 32768`).
    pub fn gemv_q8(&self, stream: &Stream, m: &Q8Matrix, qs: &DeviceBuffer<i8>, d: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
        check_len(qs, m.cols(), "Q8_0 codes")?;
        check_len(d, m.cols() / 32, "Q8_0 scales")?;
        check_len(out, m.rows(), "Q8_0 out")?;
        let smem = (m.cols() + (m.cols() / 32) * 4) as u32;
        let mut a = Args::new();
        a.buf(&m.qs).buf(&m.scales).buf(qs).buf(d).buf(out).push(m.rows() as i32).push(m.cols() as i32);
        // SAFETY: arguments match `fast_gemv_q8`.
        unsafe { self.gemv_q8.launch(stream, (m.rows().div_ceil(16) as u32, 1, 1), (256, 1, 1), smem, &a) }
    }

    /// Fast Gated DeltaNet `gates` (`tokens >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gates(
        &self,
        stream: &Stream,
        tokens: usize,
        beta_raw: &DeviceBuffer<f32>,
        alpha_raw: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        a_param: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        gate: &DeviceBuffer<f32>,
        v_heads: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let n = tokens * v_heads;
        check_len(beta_raw, n, "beta_raw")?;
        check_len(alpha_raw, n, "alpha_raw")?;
        check_len(dt_bias, v_heads, "dt_bias")?;
        check_len(a_param, v_heads, "A")?;
        check_len(beta, n, "beta")?;
        check_len(gate, n, "gate")?;
        let mut a = Args::new();
        a.buf(beta_raw).buf(alpha_raw).buf(dt_bias).buf(a_param).buf(beta).buf(gate).push(v_heads as i32).push(n as i32);
        // SAFETY: arguments match `fast_gdn_gates_batch`.
        unsafe { self.gdn_gates.launch(stream, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast Gated DeltaNet decode convolution (`tokens == 1`).
    pub fn gdn_conv(
        &self,
        stream: &Stream,
        layout: DeltaNetLayout,
        a: &DeviceBuffer<f32>,
        conv_state: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
    ) -> Result<()> {
        let ch = layout.channels();
        if layout.kernel < 2 || layout.kernel > 8 {
            return Err(Error::InvalidArgument("convolution kernel must have 2 to 8 taps".into()));
        }
        check_len(a, ch, "conv input")?;
        check_len(conv_state, layout.conv_state_len(), "conv state")?;
        check_len(weights, ch * layout.kernel, "conv weights")?;
        check_len(out, ch, "conv out")?;
        check_len(pos_dev, 1, "pos")?;
        let mut args = Args::new();
        args.buf(a).buf(conv_state).buf(weights).buf(out).buf(pos_dev).push(ch as i32).push(layout.kernel as i32);
        // SAFETY: arguments match `fast_gdn_conv`.
        unsafe { self.gdn_conv.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Gated DeltaNet batched convolution.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: DeltaNetLayout,
        a: &DeviceBuffer<f32>,
        conv_state: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        start: bool,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let ch = layout.channels();
        if layout.kernel < 2 || layout.kernel > 8 {
            return Err(Error::InvalidArgument("convolution kernel must have 2 to 8 taps".into()));
        }
        check_len(a, tokens * ch, "conv input")?;
        check_len(conv_state, layout.conv_state_len(), "conv state")?;
        check_len(weights, ch * layout.kernel, "conv weights")?;
        check_len(out, tokens * ch, "conv out")?;
        let mut args = Args::new();
        args.buf(a).buf(conv_state).buf(weights).buf(out).push(ch as i32).push(layout.kernel as i32).push(tokens as i32).push(start as i32);
        // SAFETY: arguments match `fast_gdn_conv_batch`.
        unsafe { self.gdn_conv_batch.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Gated DeltaNet L2 normalization (`tokens >= 1`).
    pub fn gdn_l2_norm(&self, stream: &Stream, tokens: usize, layout: DeltaNetLayout, qkv: &DeviceBuffer<f32>, eps: f32) -> Result<()> {
        check_tokens(tokens)?;
        let ch = layout.channels();
        let n = layout.head_dim as f32;
        check_len(qkv, tokens * ch, "query and key heads")?;
        let mut a = Args::new();
        a.buf(qkv).push(layout.head_dim as i32).push(eps / n).push(1.0f32 / n.sqrt()).push(ch as i32);
        // SAFETY: arguments match `fast_gdn_l2_batch`.
        unsafe { self.gdn_l2.launch(stream, ((2 * layout.k_heads) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast Gated DeltaNet decode recurrence (`tokens == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recur(
        &self,
        stream: &Stream,
        layout: DeltaNetLayout,
        ssm_state: &DeviceBuffer<f32>,
        conv: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        gate: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
    ) -> Result<()> {
        let hd = layout.head_dim;
        if hd % 32 != 0 || hd > 256 || layout.k_heads == 0 || !layout.v_heads.is_multiple_of(layout.k_heads) {
            return Err(Error::InvalidArgument("invalid DeltaNet head geometry".into()));
        }
        check_len(ssm_state, layout.ssm_state_len(), "ssm_state")?;
        check_len(conv, layout.channels(), "conv")?;
        check_len(beta, layout.v_heads, "beta")?;
        check_len(gate, layout.v_heads, "gate")?;
        check_len(out, layout.v_heads * hd, "recurrence out")?;
        check_len(pos_dev, 1, "pos")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut a = Args::new();
        a.buf(ssm_state).buf(conv).buf(beta).buf(gate).buf(out).buf(pos_dev);
        a.push(layout.k_heads as i32).push(layout.v_heads as i32).push(hd as i32).push(scale);
        let warps = layout.v_heads * hd;
        // SAFETY: arguments match `fast_gdn_recur`.
        unsafe { self.gdn_recur.launch(stream, (warps.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast Gated DeltaNet batched recurrence.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recur_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: DeltaNetLayout,
        ssm_state: &DeviceBuffer<f32>,
        conv: &DeviceBuffer<f32>,
        beta: &DeviceBuffer<f32>,
        gate: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        start: bool,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let hd = layout.head_dim;
        let ch = layout.channels();
        if hd % 32 != 0 || hd > 256 || layout.k_heads == 0 || !layout.v_heads.is_multiple_of(layout.k_heads) {
            return Err(Error::InvalidArgument("invalid DeltaNet head geometry".into()));
        }
        check_len(ssm_state, layout.ssm_state_len(), "ssm_state")?;
        check_len(conv, tokens * ch, "conv")?;
        check_len(beta, tokens * layout.v_heads, "beta")?;
        check_len(gate, tokens * layout.v_heads, "gate")?;
        check_len(out, tokens * layout.v_heads * hd, "recurrence out")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut a = Args::new();
        a.buf(ssm_state).buf(conv).buf(beta).buf(gate).buf(out);
        a.push(layout.k_heads as i32)
            .push(layout.v_heads as i32)
            .push(hd as i32)
            .push(scale)
            .push(ch as i32)
            .push(tokens as i32)
            .push(start as i32);
        let warps = layout.v_heads * hd;
        // SAFETY: arguments match `fast_gdn_recur_batch`.
        unsafe { self.gdn_recur_batch.launch(stream, (warps.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast Gated DeltaNet gated output norm (`tokens >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gated_norm(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: DeltaNetLayout,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        z: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        eps: f32,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let n = layout.v_heads * layout.head_dim;
        check_len(x, tokens * n, "gated norm input")?;
        check_len(z, tokens * n, "gate")?;
        check_len(out, tokens * n, "gated norm output")?;
        check_len(w, layout.head_dim, "norm weights")?;
        let mut a = Args::new();
        a.buf(x).buf(w).buf(z).buf(out).push(layout.head_dim as i32).push(eps).push(n as i32);
        // SAFETY: arguments match `fast_gdn_out_norm_batch`.
        unsafe { self.gdn_out_norm.launch(stream, (layout.v_heads as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast gated attention sigmoid multiply (`tokens >= 1`).
    pub fn attn_gate(
        &self,
        stream: &Stream,
        tokens: usize,
        att: &DeviceBuffer<f32>,
        joint: &DeviceBuffer<f32>,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let n = heads * head_dim;
        check_len(att, tokens * n, "attention output")?;
        check_len(joint, tokens * 2 * n, "joint projection")?;
        let total = tokens * n;
        let mut a = Args::new();
        a.buf(att).buf(joint).push(head_dim as i32).push(n as i32).push(tokens as i32);
        // SAFETY: arguments match `fast_attn_gate_batch`.
        unsafe { self.attn_gate.launch(stream, (total.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast RMSNorm over strided joint Q heads (`tokens >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_joint(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        heads: usize,
        head_dim: usize,
        eps: f32,
        x_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        check_len(x, (tokens - 1) * x_stride + 2 * heads * head_dim, "joint q")?;
        check_len(out, (tokens - 1) * out_stride + heads * head_dim, "normalized q")?;
        check_len(w, head_dim, "norm weights")?;
        let mut a = Args::new();
        a.buf(x).buf(w).buf(out).push(head_dim as i32).push(eps).push(x_stride as i32).push(out_stride as i32);
        // SAFETY: arguments match `fast_rms_norm_joint_batch`.
        unsafe { self.norm_joint.launch(stream, (heads as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// Fast Mamba-2 decode convolution (`tokens == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_conv(
        &self,
        stream: &Stream,
        layout: MambaLayout,
        a: &DeviceBuffer<f32>,
        conv_state: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        bias: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
    ) -> Result<()> {
        let ch = layout.channels();
        check_len(a, layout.d_inner + ch, "mamba conv input")?;
        check_len(conv_state, layout.conv_state_len(), "conv state")?;
        check_len(weights, ch * layout.kernel, "conv weights")?;
        check_len(bias, ch, "conv bias")?;
        check_len(out, ch, "conv out")?;
        check_len(pos_dev, 1, "pos")?;
        let mut args = Args::new();
        args.buf(a).push(layout.d_inner as i32).buf(conv_state).buf(weights).buf(bias).buf(out).buf(pos_dev).push(ch as i32).push(layout.kernel as i32);
        // SAFETY: arguments match `fast_mamba_conv`.
        unsafe { self.mamba_conv.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Mamba-2 batched convolution.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_conv_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: MambaLayout,
        a: &DeviceBuffer<f32>,
        conv_state: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        bias: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        start: bool,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let (ch, stride) = (layout.channels(), layout.in_proj_rows());
        check_len(a, tokens * stride, "mamba conv input")?;
        check_len(conv_state, layout.conv_state_len(), "conv state")?;
        check_len(weights, ch * layout.kernel, "conv weights")?;
        check_len(bias, ch, "conv bias")?;
        check_len(out, tokens * ch, "conv out")?;
        let mut args = Args::new();
        args.buf(a).push(layout.d_inner as i32).push(stride as i32).buf(conv_state).buf(weights).buf(bias).buf(out);
        args.push(ch as i32).push(layout.kernel as i32).push(tokens as i32).push(start as i32);
        // SAFETY: arguments match `fast_mamba_conv_batch`.
        unsafe { self.mamba_conv_batch.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Mamba-2 batched step widths and decays.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_dt_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: MambaLayout,
        a: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        a_param: &DeviceBuffer<f32>,
        sp: &DeviceBuffer<f32>,
        da: &DeviceBuffer<f32>,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let (nh, stride) = (layout.n_head, layout.in_proj_rows());
        let dt_off = 2 * layout.d_inner + 2 * layout.n_group * layout.d_state;
        check_len(a, tokens * stride, "mamba in_proj")?;
        check_len(dt_bias, nh, "dt_bias")?;
        check_len(a_param, nh, "A")?;
        check_len(sp, tokens * nh, "sp")?;
        check_len(da, tokens * nh, "da")?;
        let n = tokens * nh;
        let mut args = Args::new();
        args.buf(a).push(dt_off as i32).push(stride as i32).buf(dt_bias).buf(a_param).buf(sp).buf(da).push(nh as i32).push(n as i32);
        // SAFETY: arguments match `fast_mamba_dt_batch`.
        unsafe { self.mamba_dt_batch.launch(stream, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Mamba-2 decode scan (`tokens == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_scan(
        &self,
        stream: &Stream,
        layout: MambaLayout,
        state: &DeviceBuffer<f32>,
        conv: &DeviceBuffer<f32>,
        a: &DeviceBuffer<f32>,
        dt_bias: &DeviceBuffer<f32>,
        a_param: &DeviceBuffer<f32>,
        d_param: &DeviceBuffer<f32>,
        y: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
    ) -> Result<()> {
        if layout.d_state % 32 != 0 || layout.d_state > 256 || layout.n_group == 0 || !layout.n_head.is_multiple_of(layout.n_group) || !layout.d_inner.is_multiple_of(layout.n_head) {
            return Err(Error::InvalidArgument("inconsistent Mamba-2 geometry".into()));
        }
        check_len(state, layout.ssm_state_len(), "state")?;
        check_len(conv, layout.channels(), "conv")?;
        check_len(a, layout.in_proj_rows(), "in_proj")?;
        check_len(dt_bias, layout.n_head, "dt_bias")?;
        check_len(a_param, layout.n_head, "A")?;
        check_len(d_param, layout.n_head, "D")?;
        check_len(y, layout.d_inner, "y")?;
        check_len(pos_dev, 1, "pos")?;
        let dt_off = 2 * layout.d_inner + 2 * layout.n_group * layout.d_state;
        let mut args = Args::new();
        args.buf(state).buf(conv).ptr(a.ptr().offset_bytes(dt_off * 4)).buf(dt_bias).buf(a_param).buf(d_param).buf(y).buf(pos_dev);
        args.push(layout.d_inner as i32).push(layout.d_state as i32).push(layout.n_group as i32).push(layout.n_head as i32);
        // SAFETY: arguments match `fast_mamba_scan`.
        unsafe { self.mamba_scan.launch(stream, (layout.d_inner.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast Mamba-2 batched scan.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_scan_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        layout: MambaLayout,
        state: &DeviceBuffer<f32>,
        conv: &DeviceBuffer<f32>,
        sp: &DeviceBuffer<f32>,
        da: &DeviceBuffer<f32>,
        d_param: &DeviceBuffer<f32>,
        y: &DeviceBuffer<f32>,
        start: bool,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if layout.d_state % 32 != 0 || layout.d_state > 256 || layout.n_group == 0 || !layout.n_head.is_multiple_of(layout.n_group) || !layout.d_inner.is_multiple_of(layout.n_head) {
            return Err(Error::InvalidArgument("inconsistent Mamba-2 geometry".into()));
        }
        check_len(state, layout.ssm_state_len(), "state")?;
        check_len(conv, tokens * layout.channels(), "conv")?;
        check_len(sp, tokens * layout.n_head, "sp")?;
        check_len(da, tokens * layout.n_head, "da")?;
        check_len(d_param, layout.n_head, "D")?;
        check_len(y, tokens * layout.d_inner, "y")?;
        let per_head = layout.d_inner / layout.n_head.max(1);
        let k = SCAN_CHANNELS.into_iter().find(|&c| per_head.is_multiple_of(c)).unwrap_or(1);
        let chunks = if layout.d_state <= 128 { 4 } else { 8 };
        let f = &self.mamba_scan_batch.iter().find(|&&(kk, cc, _)| kk == k && cc == chunks).expect("scan instance").2;
        let mut args = Args::new();
        args.buf(state).buf(conv).buf(sp).buf(da).buf(d_param).buf(y);
        args.push(layout.d_inner as i32)
            .push(layout.d_state as i32)
            .push(layout.n_group as i32)
            .push(layout.n_head as i32)
            .push(tokens as i32)
            .push(start as i32);
        // SAFETY: arguments match `fast_mamba_scan_batch_k*_c*`.
        unsafe { f.launch(stream, ((layout.d_inner / k).div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// Fast grouped RMSNorm in place (`tokens >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups_batch(
        &self,
        stream: &Stream,
        tokens: usize,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        groups: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let n = groups * cols;
        check_len(x, tokens * n, "grouped norm x")?;
        check_len(w, n, "grouped norm w")?;
        let mut a = Args::new();
        a.buf(x).buf(w).push(cols as i32).push(eps).push(n as i32);
        // SAFETY: arguments match `fast_rms_norm_groups_batch`.
        unsafe { self.mamba_norm_groups.launch(stream, (groups as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
