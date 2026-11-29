//! Launchers of the kernels of the batched prompt pass of the hybrid decoders (`kernels/prefill_hybrid.cu`): the kernels of [`crate::HybridKernels`] with a
//! token dimension. Every token gets the result of the corresponding single-token kernel; the convolution and the recurrence of the Gated DeltaNet layer carry
//! their state through the tokens of a chunk in order and leave the state the single-token kernels would leave after the last of them.
//!
//! A batch of `T` tokens is stored row-major, one row per token, with the per-token layout of the single-token kernels.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::hybrid::{DeltaNetLayout, ValueHeadPermutation, MAX_HADAMARD_BLOCK};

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

/// The loaded kernels of the batched pass of the hybrid decoders on one device.
pub struct PrefillHybrid {
    hadamard: Function,
    gemv_f32: Function,
    gemv_bf16: Function,
    gates: Function,
    conv: Function,
    l2: Function,
    recur: Function,
    out_norm: Function,
    attn_gate: Function,
    norm_joint: Function,
}

impl PrefillHybrid {
    /// Loads the kernels.
    pub fn new(device: &Device) -> Result<PrefillHybrid> {
        let module = device.module("prefill_hybrid")?;
        let hadamard = module.function("hadamard_blocks_batch")?;
        hadamard.set_max_dynamic_shared(MAX_HADAMARD_BLOCK as u32 * 4)?;
        Ok(PrefillHybrid {
            hadamard,
            gemv_f32: module.function("gemv_f32_dot_batch")?,
            gemv_bf16: module.function("gemv_bf16_dot_batch")?,
            gates: module.function("gdn_gates_batch")?,
            conv: module.function("gdn_conv_batch")?,
            l2: module.function("gdn_l2_batch")?,
            recur: module.function("gdn_recur_batch")?,
            out_norm: module.function("gdn_out_norm_batch")?,
            attn_gate: module.function("attn_gate_batch")?,
            norm_joint: module.function("rms_norm_joint_batch")?,
        })
    }

    /// [`crate::HybridKernels::hadamard`] of `tokens` rows of `n` values.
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
        if block == 0 || !block.is_power_of_two() || block > MAX_HADAMARD_BLOCK || n % block != 0 {
            return Err(Error::InvalidArgument(format!("a Hadamard block of {block} values does not divide {n} values (a power of two of at most {MAX_HADAMARD_BLOCK})")));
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
        let threads = (block / 2).clamp(32, 1024) as u32;
        // SAFETY: the arguments match `hadamard_blocks_batch`; the buffers were checked above and the dynamic shared memory holds one block.
        unsafe { self.hadamard.launch(stream, ((n / block) as u32, tokens as u32, 1), (threads, 1, 1), (block * 4) as u32, &a) }
    }

    /// F32 projection of `tokens` rows: row `r` of token `t` to `out[out_off + t * out_stride + r]` (see [`crate::HybridKernels::gemv_f32`]).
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
        if rows == 0 || cols == 0 || cols % 32 != 0 || out_stride < rows {
            return Err(Error::InvalidArgument("an F32 projection needs a column count that is a multiple of 32 and disjoint output rows".into()));
        }
        check_len(w, rows * cols, "F32 weights")?;
        check_len(x, tokens * cols, "F32 projection input")?;
        check_len(out, out_off + (tokens - 1) * out_stride + rows, "F32 projection output")?;
        let mut a = Args::new();
        a.buf(w).buf(x).ptr(out.ptr().offset_bytes(out_off * 4)).push(rows as i32).push(cols as i32).push(out_stride as i32);
        // SAFETY: the arguments match `gemv_f32_dot_batch`.
        unsafe { self.gemv_f32.launch(stream, (rows.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// BF16 projection of `tokens` rows (see [`PrefillHybrid::gemv_f32`]).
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
        if rows == 0 || cols == 0 || cols % 32 != 0 || out_stride < rows {
            return Err(Error::InvalidArgument("a BF16 projection needs a column count that is a multiple of 32 and disjoint output rows".into()));
        }
        check_len(w, rows * cols, "BF16 weights")?;
        check_len(x, tokens * cols, "BF16 projection input")?;
        check_len(out, out_off + (tokens - 1) * out_stride + rows, "BF16 projection output")?;
        let mut a = Args::new();
        a.buf(w).buf(x).ptr(out.ptr().offset_bytes(out_off * 4)).push(rows as i32).push(cols as i32).push(out_stride as i32);
        // SAFETY: the arguments match `gemv_bf16_dot_batch`.
        unsafe { self.gemv_bf16.launch(stream, (rows.div_ceil(8) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::HybridKernels::gates`] of `tokens` tokens (`beta_raw`, `alpha_raw`, `beta`, `gate` `[T][v_heads]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gates(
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
        for (b, len, what) in [(beta_raw, n, "beta projection"), (alpha_raw, n, "alpha projection"), (dt_bias, v_heads, "dt_bias"), (a_param, v_heads, "A"), (beta, n, "beta"), (gate, n, "gate")] {
            check_len(b, len, what)?;
        }
        let mut a = Args::new();
        a.buf(beta_raw).buf(alpha_raw).buf(dt_bias).buf(a_param).buf(beta).buf(gate).push(v_heads as i32).push(n as i32);
        // SAFETY: the arguments match `gdn_gates_batch`.
        unsafe { self.gates.launch(stream, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// The convolution of `tokens` tokens in order (see [`crate::HybridKernels::conv`]): `a` and `out` `[T][channels]`; with `start` the chunk begins the
    /// sequence and the state before it is zero. The state receives the last inputs of the chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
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
            return Err(Error::InvalidArgument("the convolution kernel must have 2 to 8 taps".into()));
        }
        check_len(a, tokens * ch, "convolution input")?;
        check_len(conv_state, layout.conv_state_len(), "convolution state")?;
        check_len(weights, ch * layout.kernel, "convolution weights")?;
        check_len(out, tokens * ch, "convolution output")?;
        let mut args = Args::new();
        args.buf(a).buf(conv_state).buf(weights).buf(out).push(ch as i32).push(layout.kernel as i32).push(tokens as i32).push(start as i32);
        // SAFETY: the arguments match `gdn_conv_batch`.
        unsafe { self.conv.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// [`crate::HybridKernels::l2_norm`] of the query and key heads of `tokens` tokens (`qkv` `[T][channels]`).
    pub fn l2_norm(&self, stream: &Stream, tokens: usize, layout: DeltaNetLayout, qkv: &DeviceBuffer<f32>, eps: f32) -> Result<()> {
        check_tokens(tokens)?;
        let n = layout.head_dim as f32;
        check_len(qkv, tokens * layout.channels(), "query and key heads")?;
        let mut a = Args::new();
        a.buf(qkv).push(layout.head_dim as i32).push(eps / n).push(1.0f32 / n.sqrt()).push(layout.channels() as i32);
        // SAFETY: the arguments match `gdn_l2_batch`.
        unsafe { self.l2.launch(stream, ((2 * layout.k_heads) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// The recurrence of `tokens` tokens in order (see [`crate::HybridKernels::recurrence`]): `conv` `[T][channels]`, `beta`, `gate` `[T][v_heads]`, `out`
    /// `[T][v_heads * head_dim]`; with `start` the chunk begins the sequence and the state before it is zero. The state receives the state after the last token.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrence(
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
        if hd % 32 != 0 || hd > 256 || layout.k_heads == 0 || layout.v_heads % layout.k_heads != 0 {
            return Err(Error::InvalidArgument("the Gated DeltaNet head dimension must be a multiple of 32 up to 256 and the value heads a multiple of the key heads".into()));
        }
        check_len(ssm_state, layout.ssm_state_len(), "recurrent state")?;
        check_len(conv, tokens * layout.channels(), "convolved values")?;
        check_len(beta, tokens * layout.v_heads, "beta")?;
        check_len(gate, tokens * layout.v_heads, "gate")?;
        check_len(out, tokens * layout.v_heads * hd, "recurrence output")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut a = Args::new();
        a.buf(ssm_state).buf(conv).buf(beta).buf(gate).buf(out);
        a.push(layout.k_heads as i32).push(layout.v_heads as i32).push(hd as i32).push(scale).push(layout.channels() as i32).push(tokens as i32).push(start as i32);
        let warps = layout.v_heads * hd;
        // SAFETY: the arguments match `gdn_recur_batch`.
        unsafe { self.recur.launch(stream, (warps.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::HybridKernels::gated_norm`] of `tokens` tokens (`x`, `z`, `out` `[T][v_heads * head_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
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
        // SAFETY: the arguments match `gdn_out_norm_batch`.
        unsafe { self.out_norm.launch(stream, (layout.v_heads as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::HybridKernels::attention_gate`] of `tokens` tokens (`att` `[T][heads * head_dim]`, `joint` `[T][2 * heads * head_dim]`).
    pub fn attention_gate(&self, stream: &Stream, tokens: usize, att: &DeviceBuffer<f32>, joint: &DeviceBuffer<f32>, heads: usize, head_dim: usize) -> Result<()> {
        check_tokens(tokens)?;
        let n = heads * head_dim;
        check_len(att, tokens * n, "attention output")?;
        check_len(joint, tokens * 2 * n, "joint projection")?;
        let mut a = Args::new();
        a.buf(att).buf(joint).push(head_dim as i32).push(n as i32);
        // SAFETY: the arguments match `attn_gate_batch`.
        unsafe { self.attn_gate.launch(stream, (n.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// RMSNorm of the query heads of the joint q and gate projections of `tokens` tokens into the stacked q, k, v rows: head `h` of token `t` is read at
    /// `joint[t * joint_stride + 2 h cols]` and written to `out[t * out_stride + h cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_joint(
        &self,
        stream: &Stream,
        tokens: usize,
        joint: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        heads: usize,
        cols: usize,
        eps: f32,
        joint_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if heads == 0 || cols == 0 || joint_stride < 2 * heads * cols || out_stride < heads * cols {
            return Err(Error::InvalidArgument("norm rows overlap".into()));
        }
        check_len(joint, (tokens - 1) * joint_stride + 2 * heads * cols, "joint projection")?;
        check_len(w, cols, "norm weights")?;
        check_len(out, (tokens - 1) * out_stride + heads * cols, "normalized queries")?;
        let mut a = Args::new();
        a.buf(joint).buf(w).buf(out).push(cols as i32).push(eps).push(joint_stride as i32).push(out_stride as i32);
        // SAFETY: the arguments match `rms_norm_joint_batch`.
        unsafe { self.norm_joint.launch(stream, (heads as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
