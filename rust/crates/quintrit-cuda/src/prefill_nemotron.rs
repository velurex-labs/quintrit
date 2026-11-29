//! Launchers of the kernels of the batched prompt pass of the Nemotron-H decoder (`kernels/prefill_nemotron.cu`): the kernels of [`crate::NemotronKernels`] with a
//! token dimension. Every token gets the result of the corresponding single-token kernel; the convolution and the state update of a Mamba-2 layer carry their state
//! through the tokens of a chunk in order and leave the state the single-token kernels would leave after the last of them. The projections of the experts are
//! [`crate::PrefillQ2::gemm_experts`].
//!
//! A batch of `T` tokens is stored row-major, one row per token, with the per-token layout of the single-token kernels. An entry of a mixture-of-experts layer is the
//! pair (token, slot) with the index `token * n_used + slot`.

use crate::device::{Args, Device, DeviceBuffer, Function, Stream};
use crate::error::{Error, Result};
use crate::nemotron::MambaLayout;

/// The numbers of consecutive channels of a head a warp of the state update can own, largest first (see `mamba_scan_batch` in the kernel file).
const SCAN_CHANNELS: [usize; 3] = [4, 2, 1];
/// Chunks of 32 values of a state row the two families of the state update hold.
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

/// The largest number of tiles [`PrefillNemotron::group`] can make of `entries` entries with `experts` experts and tiles of `tile` entries.
pub fn expert_tile_bound(entries: usize, experts: usize, tile: usize) -> usize {
    entries.min(entries / tile.max(1) + experts.min(entries))
}

/// Words (`i32`) of the tile list of [`PrefillNemotron::group`].
pub fn expert_tile_words(entries: usize, experts: usize, tile: usize) -> usize {
    4 + 4 * expert_tile_bound(entries, experts, tile)
}

/// The loaded kernels of the batched pass of the Nemotron-H decoder on one device.
pub struct PrefillNemotron {
    conv: Function,
    dt: Function,
    /// (channels per warp, chunks, kernel)
    scan: Vec<(usize, usize, Function)>,
    swiglu: Function,
    norm_groups: Function,
    kv_append: Function,
    route: Function,
    group: Function,
    combine: Function,
}

impl PrefillNemotron {
    /// Loads the kernels.
    pub fn new(device: &Device) -> Result<PrefillNemotron> {
        let module = device.module("prefill_nemotron")?;
        let mut scan = Vec::new();
        for chunks in SCAN_CHUNKS {
            for k in SCAN_CHANNELS {
                scan.push((k, chunks, module.function(&format!("mamba_scan_batch_k{k}_c{chunks}"))?));
            }
        }
        Ok(PrefillNemotron {
            conv: module.function("mamba_conv_batch")?,
            dt: module.function("mamba_dt_batch")?,
            scan,
            swiglu: module.function("swiglu2_batch")?,
            norm_groups: module.function("rms_norm_groups_batch")?,
            kv_append: module.function("kv_append_f32_batch")?,
            route: module.function("moe_route_batch")?,
            group: module.function("moe_group")?,
            combine: module.function("moe_combine_batch")?,
        })
    }

    /// [`crate::NemotronKernels::conv`] for the tokens of a chunk in order: `a` is the output of the input projection `[T][in_proj_rows]`, `out` receives
    /// `[T][channels]`. `start`: the chunk begins the sequence (position 0), the state before it is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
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
        if layout.kernel < 2 || layout.kernel > 8 {
            return Err(Error::InvalidArgument("the convolution kernel must have 2 to 8 taps".into()));
        }
        check_len(a, tokens * stride, "convolution input")?;
        check_len(conv_state, layout.conv_state_len(), "convolution state")?;
        check_len(weights, ch * layout.kernel, "convolution weights")?;
        check_len(bias, ch, "convolution bias")?;
        check_len(out, tokens * ch, "convolution output")?;
        let mut args = Args::new();
        args.buf(a).push(layout.d_inner as i32).push(stride as i32).buf(conv_state).buf(weights).buf(bias).buf(out);
        args.push(ch as i32).push(layout.kernel as i32).push(tokens as i32).push(start as i32);
        // SAFETY: the arguments match `mamba_conv_batch` and the buffers were checked above.
        unsafe { self.conv.launch(stream, (ch.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// The step width `sp` and the decay `da` of every head of every token (`[T][n_head]` each) from the time steps of the input projection.
    #[allow(clippy::too_many_arguments)]
    pub fn step_widths(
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
        check_len(a, tokens * stride, "input projection")?;
        check_len(dt_bias, nh, "dt_bias")?;
        check_len(a_param, nh, "A")?;
        check_len(sp, tokens * nh, "step widths")?;
        check_len(da, tokens * nh, "decays")?;
        let n = tokens * nh;
        let mut args = Args::new();
        args.buf(a).push(dt_off as i32).push(stride as i32).buf(dt_bias).buf(a_param).buf(sp).buf(da).push(nh as i32).push(n as i32);
        // SAFETY: the arguments match `mamba_dt_batch` and the buffers were checked above.
        unsafe { self.dt.launch(stream, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// The channels per warp [`PrefillNemotron::scan`] uses for a layout: the largest number the kernels know that divides the channels of a head.
    pub fn scan_channels(layout: MambaLayout) -> usize {
        let per_head = layout.d_inner / layout.n_head.max(1);
        SCAN_CHANNELS.into_iter().find(|&k| per_head % k == 0).unwrap_or(1)
    }

    /// [`crate::NemotronKernels::scan`] for the tokens of a chunk in order: `conv` is the output of [`PrefillNemotron::conv`], `sp` and `da` those of
    /// [`PrefillNemotron::step_widths`]; `y` receives `[T][d_inner]`.
    #[allow(clippy::too_many_arguments)]
    pub fn scan(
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
        self.scan_with(stream, Self::scan_channels(layout), tokens, layout, state, conv, sp, da, d_param, y, start)
    }

    /// [`PrefillNemotron::scan`] with an explicit number of channels per warp (tests and measurements).
    #[allow(clippy::too_many_arguments)]
    pub fn scan_with(
        &self,
        stream: &Stream,
        channels: usize,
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
        if layout.d_state % 32 != 0 || layout.d_state > 256 || layout.n_group == 0 || layout.n_head % layout.n_group != 0 || layout.d_inner % layout.n_head != 0 {
            return Err(Error::InvalidArgument("inconsistent Mamba-2 geometry".into()));
        }
        if channels == 0 || (layout.d_inner / layout.n_head) % channels != 0 {
            return Err(Error::InvalidArgument("the channels of a warp must divide the channels of a head".into()));
        }
        check_len(state, layout.ssm_state_len(), "state")?;
        check_len(conv, tokens * layout.channels(), "convolved values")?;
        check_len(sp, tokens * layout.n_head, "step widths")?;
        check_len(da, tokens * layout.n_head, "decays")?;
        check_len(d_param, layout.n_head, "D")?;
        check_len(y, tokens * layout.d_inner, "scan output")?;
        let chunks = if layout.d_state / 32 <= SCAN_CHUNKS[0] { SCAN_CHUNKS[0] } else { SCAN_CHUNKS[1] };
        let f = &self
            .scan
            .iter()
            .find(|(k, c, _)| (*k, *c) == (channels, chunks))
            .ok_or_else(|| Error::InvalidArgument(format!("no state update for {channels} channels per warp")))?
            .2;
        let mut args = Args::new();
        args.buf(state).buf(conv).buf(sp).buf(da).buf(d_param).buf(y);
        args.push(layout.d_inner as i32).push(layout.d_state as i32).push(layout.n_group as i32).push(layout.n_head as i32).push(tokens as i32).push(start as i32);
        let warps = layout.d_inner / channels;
        // SAFETY: the arguments match `mamba_scan_batch_k<K>_c<C>` and the buffers were checked above.
        unsafe { f.launch(stream, (warps.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &args) }
    }

    /// `out[t * n + i] = silu(gate[t * gate_stride + i]) * up[t * n + i]` for `tokens` tokens (`n` a multiple of 8).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(&self, stream: &Stream, tokens: usize, gate: &DeviceBuffer<f32>, gate_stride: usize, up: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize) -> Result<()> {
        check_tokens(tokens)?;
        if n % 8 != 0 || gate_stride < n {
            return Err(Error::InvalidArgument("swiglu works on a multiple of 8 values in rows at least as long".into()));
        }
        check_len(gate, (tokens - 1) * gate_stride + n, "gate")?;
        check_len(up, tokens * n, "up")?;
        check_len(out, tokens * n, "swiglu output")?;
        let mut a = Args::new();
        a.buf(gate).push(gate_stride as i32).buf(up).buf(out).push(n as i32);
        // SAFETY: the arguments match `swiglu2_batch`.
        unsafe { self.swiglu.launch(stream, (n.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// RMSNorm in place of `groups` groups of `cols` values of each of `tokens` tokens: group `g` of token `t` starts at `t * groups * cols + g * cols` of `x` and
    /// uses the weights at `w[g * cols..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups(&self, stream: &Stream, tokens: usize, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, groups: usize, cols: usize, eps: f32) -> Result<()> {
        check_tokens(tokens)?;
        if groups == 0 || cols == 0 {
            return Err(Error::InvalidArgument("the norm needs groups of values".into()));
        }
        check_len(x, tokens * groups * cols, "norm values")?;
        check_len(w, groups * cols, "norm weights")?;
        let mut a = Args::new();
        a.buf(x).buf(w).push(cols as i32).push(eps).push((groups * cols) as i32);
        // SAFETY: the arguments match `rms_norm_groups_batch` and the ranges were checked above.
        unsafe { self.norm_groups.launch(stream, (groups as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::NemotronKernels::kv_append`] of `tokens` tokens at the positions `pos_dev[0..tokens]`: the rows of `qkv` are `rows` values apart, and the queries
    /// are copied to `q_out` (`[T][q_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append(
        &self,
        stream: &Stream,
        tokens: usize,
        qkv: &DeviceBuffer<f32>,
        pos_dev: &DeviceBuffer<i32>,
        q_out: &DeviceBuffer<f32>,
        k_cache: &DeviceBuffer<u16>,
        v_cache: &DeviceBuffer<u16>,
        kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
        q_dim: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        let kv_dim = kv_heads * head_dim;
        let rows = q_dim + 2 * kv_dim;
        check_len(qkv, tokens * rows, "qkv")?;
        check_len(q_out, tokens * q_dim, "queries")?;
        check_len(k_cache, kv_heads * cache_len * head_dim, "key cache")?;
        check_len(v_cache, kv_heads * cache_len * head_dim, "value cache")?;
        check_len(pos_dev, tokens, "positions")?;
        let mut a = Args::new();
        a.buf(qkv).buf(pos_dev).buf(q_out).buf(k_cache).buf(v_cache);
        a.push(kv_heads as i32).push(head_dim as i32).push(cache_len as i32).push(q_dim as i32).push(rows as i32);
        // SAFETY: the arguments match `kv_append_f32_batch`; the positions must be below `cache_len` (the caller's contract).
        unsafe { self.kv_append.launch(stream, (tokens as u32, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::NemotronKernels::route`] of `tokens` tokens: `logits` is `[T][n_experts]`, `chosen` and `weights` receive `[T][n_used]`.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Stream,
        tokens: usize,
        logits: &DeviceBuffer<f32>,
        bias: &DeviceBuffer<f32>,
        chosen: &DeviceBuffer<i32>,
        weights: &DeviceBuffer<f32>,
        n_experts: usize,
        n_used: usize,
        norm_weights: bool,
        weights_scale: f32,
    ) -> Result<()> {
        check_tokens(tokens)?;
        if n_experts == 0 || n_experts > 256 || n_used == 0 || n_used > 16 || n_used > n_experts {
            return Err(Error::InvalidArgument("the router supports up to 256 experts and 16 used experts".into()));
        }
        check_len(logits, tokens * n_experts, "router logits")?;
        check_len(bias, n_experts, "selection bias")?;
        check_len(chosen, tokens * n_used, "chosen experts")?;
        check_len(weights, tokens * n_used, "expert weights")?;
        let mut a = Args::new();
        a.buf(logits).buf(bias).buf(chosen).buf(weights).push(n_experts as i32).push(n_used as i32).push(norm_weights as i32).push(weights_scale);
        // SAFETY: the arguments match `moe_route_batch`.
        unsafe { self.route.launch(stream, (tokens as u32, 1, 1), (32, 1, 1), 0, &a) }
    }

    /// Groups the `n` entries of a mixture-of-experts layer by their expert `chosen[entry]` (all below `n_experts`): `entries` receives their indices, those of one
    /// expert together, `tiles` (at least [`expert_tile_words`] words) the tiles of at most `tile` entries of one expert for
    /// [`crate::PrefillQ2::gemm_experts`].
    #[allow(clippy::too_many_arguments)]
    pub fn group(&self, stream: &Stream, chosen: &DeviceBuffer<i32>, entries: &DeviceBuffer<i32>, tiles: &DeviceBuffer<i32>, n: usize, n_experts: usize, tile: usize) -> Result<()> {
        if n == 0 || n_experts == 0 || n_experts > 256 || tile == 0 {
            return Err(Error::InvalidArgument("the grouping needs entries and at most 256 experts".into()));
        }
        check_len(chosen, n, "chosen experts")?;
        check_len(entries, n, "entries")?;
        check_len(tiles, expert_tile_words(n, n_experts, tile), "expert tiles")?;
        let mut a = Args::new();
        a.buf(chosen).buf(entries).buf(tiles).push(n as i32).push(n_experts as i32).push(tile as i32);
        // SAFETY: the arguments match `moe_group`; the expert indices come from the router and are below `n_experts` (the caller's contract).
        unsafe { self.group.launch(stream, (1, 1, 1), (256, 1, 1), 0, &a) }
    }

    /// [`crate::NemotronKernels::combine`] of `tokens` tokens: `heads` is `[T][n_used][n]`, `weights` `[T][n_used]`, `shared` and `out` `[T][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &self,
        stream: &Stream,
        tokens: usize,
        heads: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        shared: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        n: usize,
        n_used: usize,
    ) -> Result<()> {
        check_tokens(tokens)?;
        check_len(heads, tokens * n_used * n, "expert outputs")?;
        check_len(weights, tokens * n_used, "expert weights")?;
        check_len(shared, tokens * n, "shared expert output")?;
        check_len(out, tokens * n, "combined output")?;
        let mut a = Args::new();
        a.buf(heads).buf(weights).buf(shared).buf(out).push(n as i32).push(n_used as i32);
        // SAFETY: the arguments match `moe_combine_batch`.
        unsafe { self.combine.launch(stream, (n.div_ceil(256) as u32, tokens as u32, 1), (256, 1, 1), 0, &a) }
    }
}
