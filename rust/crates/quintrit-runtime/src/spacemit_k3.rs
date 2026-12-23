//! SpacemiT K3 A100 IME2 2-bit `Q2_0` backend (`feature = "spacemit-k3"`, `riscv64` only).
//!
//! Keeps all K3-specific packing, huge-page allocation, FFI bindings, worker-pool dispatch,
//! A100 `vlenb=128` RVV helpers, and runtime guards in a single module so shared runtime files
//! (`layer.rs`, `attention.rs`, `model.rs`, `kv_cache.rs`) stay clean.
//!
//! Note on numerical contract:
//! The N32xK64 / N32xK128 IME2 kernels accumulate all 32 products of a K32 block in `i32` before
//! scaling by `d_w * d_a`, matching integer dot products exactly with `max_rel ~ 8e-7` relative
//! to `ggml_vec_dot_q2_0_q8_0`'s 8-lane `f32` reduction order. It is therefore opt-in behind both
//! the `spacemit-k3` Cargo feature and the `QUINTRIT_IME2_2BIT=1` environment variable.

use crate::attention::{attend_head, HeadsLayout};
use crate::kv_cache::KVCache;
use crate::layer::LinearLayer;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Tile byte size for 32 output rows x 64 input columns (K64 scale layout: 2.25 bpw).
const TILE_BYTES_N32_K64: usize = 576;

/// Tile byte size for 32 output rows x 128 input columns (K128 scale layout: 2.125 bpw).
const TILE_BYTES_N32_K128: usize = 1088;

/// `marchid` reported by SpacemiT A100 cores (CPUs 8-15 on K3).
const A100_MARCHID: &str = "0x8000000041000002";

#[repr(C)]
struct K3GemvTask {
    b_data: *const u8,
    out: *mut f32,
    rows: usize,
    n_tiles: usize,
    k64: usize,
    is_k128: u32,
    _pad: u32,
}

unsafe extern "C" {
    fn quintrit_k3_ensure_a100_pinned();
    fn quintrit_k3_alloc_huge(bytes: usize) -> *mut u8;
    fn quintrit_k3_free_huge(ptr: *mut u8);
    fn quintrit_k3_gemv_q2_2bit_group(
        tasks: *const K3GemvTask,
        n_tasks: usize,
        a_q: *const i8,
        a_sum: *const i16,
        a_scale: *const f32,
        num_threads: usize,
    );
    fn quintrit_k3_pool_for_each(
        count: usize,
        cb: extern "C" fn(usize, *mut c_void),
        ctx: *mut c_void,
        num_threads: usize,
    );
    fn quintrit_k3_quantize_q8_0_and_neg_sum_parallel(
        x: *const f32,
        qs: *mut i8,
        a_sum: *mut i16,
        d: *mut f32,
        n: usize,
        num_threads: usize,
    );
    fn quintrit_k3_rms_norm(
        x: *const f32,
        w: *const f32,
        eps: f32,
        out: *mut f32,
        n: usize,
    );
    fn quintrit_k3_swiglu_parallel(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: usize,
        num_threads: usize,
    );
    fn quintrit_k3_argmax(logits: *const f32, n: usize) -> u32;
    fn quintrit_k3_attend_kv_group_f32_hd128(
        q_group: *const f32,
        k_base: *const u16,
        v_base: *const u16,
        kv_stride: usize,
        seq_len: usize,
        gqa_ratio: usize,
        scale: f32,
        out_group: *mut f32,
        head_dim: usize,
    ) -> i32;
}

/// Returns `true` when `QUINTRIT_IME2_2BIT=1` is set and the host exposes SpacemiT A100 cores.
pub(crate) fn enabled() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    let active = *ACTIVE.get_or_init(|| {
        if std::env::var("QUINTRIT_IME2_2BIT").as_deref() != Ok("1") {
            return false;
        }
        std::fs::read_to_string("/proc/cpuinfo")
            .map(|info| info.contains(A100_MARCHID))
            .unwrap_or(false)
    });
    if active {
        // Pin the calling thread (thread_local fast-path) to A100 (CPU 8, vlenb=128) so even
        // multi-threaded callers (e.g. `cargo test`) never run RVV/IME2 instructions on X100.
        unsafe { quintrit_k3_ensure_a100_pinned() };
    }
    active
}

/// 2 MiB huge-page-backed byte buffer for K3 weight tiles.
struct HugeBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: HugeBuf uniquely owns an immutable-after-init heap buffer allocated via aligned_alloc.
unsafe impl Send for HugeBuf {}
unsafe impl Sync for HugeBuf {}

impl HugeBuf {
    fn new_zeroed(len: usize) -> Self {
        let ptr = unsafe { quintrit_k3_alloc_huge(len) };
        assert!(!ptr.is_null(), "failed to allocate {len} bytes of huge-page memory for K3 weights");
        unsafe {
            core::ptr::write_bytes(ptr, 0, len);
        }
        Self { ptr, len }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Clone for HugeBuf {
    fn clone(&self) -> Self {
        let copy = Self::new_zeroed(self.len);
        unsafe {
            core::ptr::copy_nonoverlapping(self.ptr, copy.ptr, self.len);
        }
        copy
    }
}

impl Drop for HugeBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { quintrit_k3_free_huge(self.ptr) };
        }
    }
}

/// 2-bit packed N32xK64 / N32xK128 `Q2_0` weight tiles consumed by `spacemit_k3.cpp`.
#[derive(Clone)]
pub(crate) struct K3Q2Weights {
    data: HugeBuf,
    is_k128: bool,
}

impl K3Q2Weights {
    /// Repacks raw GGUF `Q2_0` tensor bytes (`block_size` 64 or 128) into huge-page-backed IME2 tiles.
    /// When `block_size == 128` and `cols % 128 == 0`, uses the compact 1088-byte K128 layout
    /// (2.125 bpw) to avoid duplicating `f16` scales.
    pub(crate) fn from_q2_0(data: &[u8], rows: usize, cols: usize, block_size: usize) -> Self {
        let n_tiles = rows.div_ceil(32);
        let k64 = cols / 64;
        let is_k128 = block_size == 128 && cols.is_multiple_of(128);
        let total_bytes = if is_k128 {
            n_tiles * (k64 / 2) * TILE_BYTES_N32_K128
        } else {
            n_tiles * k64 * TILE_BYTES_N32_K64
        };
        let mut buf = HugeBuf::new_zeroed(total_bytes);
        let dst = buf.as_mut_slice();
        let block_bytes = 2 + block_size / 4;
        let row_bytes = (cols / block_size) * block_bytes;

        if is_k128 {
            let k128 = k64 / 2;
            for nt in 0..n_tiles {
                let r_base = nt * 32;
                let nr = (rows - r_base).min(32);
                for k128b in 0..k128 {
                    let tile = &mut dst[(nt * k128 + k128b) * TILE_BYTES_N32_K128
                        ..(nt * k128 + k128b + 1) * TILE_BYTES_N32_K128];
                    // First K64: [0..256) K0..31, [256..512) K32..63, [512..576) 32 f16 scales.
                    // Second K64: [576..832) K64..95, [832..1088) K96..127.
                    for q in 0..4 {
                        let out_off = if q < 2 { q * 256 } else { 576 + (q - 2) * 256 };
                        let mut tmp = [0u8; 512];
                        for r in 0..nr {
                            let g_col = k128b * 128 + q * 32;
                            let blk_idx = g_col / 128;
                            let blk_off = g_col % 128;
                            let blk = &data[(r_base + r) * row_bytes + blk_idx * block_bytes..];
                            if q == 0 {
                                tile[512 + r * 2] = blk[0];
                                tile[512 + r * 2 + 1] = blk[1];
                            }
                            let qbase = &blk[2 + blk_off / 4..2 + blk_off / 4 + 8];
                            for jb in 0..8 {
                                let byte = qbase[jb];
                                let c0 = byte & 0x03;
                                let c1 = (byte >> 2) & 0x03;
                                let c2 = (byte >> 4) & 0x03;
                                let c3 = (byte >> 6) & 0x03;
                                tmp[r * 16 + jb * 2] = c0 | (c1 << 4);
                                tmp[r * 16 + jb * 2 + 1] = c2 | (c3 << 4);
                            }
                        }
                        let out = &mut tile[out_off..out_off + 256];
                        for i in 0..128 {
                            out[i] = tmp[i] | (tmp[128 + i] << 2);
                            out[128 + i] = tmp[256 + i] | (tmp[384 + i] << 2);
                        }
                    }
                }
            }
        } else {
            for nt in 0..n_tiles {
                let r_base = nt * 32;
                let nr = (rows - r_base).min(32);
                for kb in 0..k64 {
                    let tile = &mut dst[(nt * k64 + kb) * TILE_BYTES_N32_K64
                        ..(nt * k64 + kb + 1) * TILE_BYTES_N32_K64];
                    for half in 0..2 {
                        let mut tmp = [0u8; 512];
                        for r in 0..nr {
                            let g_col = kb * 64 + half * 32;
                            let blk_idx = g_col / block_size;
                            let blk_off = g_col % block_size;
                            let blk = &data[(r_base + r) * row_bytes + blk_idx * block_bytes..];
                            if half == 0 {
                                tile[512 + r * 2] = blk[0];
                                tile[512 + r * 2 + 1] = blk[1];
                            }
                            let qbase = &blk[2 + blk_off / 4..2 + blk_off / 4 + 8];
                            for jb in 0..8 {
                                let byte = qbase[jb];
                                let c0 = byte & 0x03;
                                let c1 = (byte >> 2) & 0x03;
                                let c2 = (byte >> 4) & 0x03;
                                let c3 = (byte >> 6) & 0x03;
                                tmp[r * 16 + jb * 2] = c0 | (c1 << 4);
                                tmp[r * 16 + jb * 2 + 1] = c2 | (c3 << 4);
                            }
                        }
                        let out = &mut tile[half * 256..(half + 1) * 256];
                        for i in 0..128 {
                            out[i] = tmp[i] | (tmp[128 + i] << 2);
                            out[128 + i] = tmp[256 + i] | (tmp[384 + i] << 2);
                        }
                    }
                }
            }
        }
        Self { data: buf, is_k128 }
    }

    /// Evaluates a single `Q2_0` projection on the K3 IME2 worker pool.
    pub(crate) fn forward_q8(
        &self,
        qs: &[i8],
        d: &[f32],
        rows: usize,
        cols: usize,
        num_threads: usize,
        out: &mut [f32],
    ) {
        let mut stack_sum = [0i16; 512];
        let mut heap_sum = Vec::new();
        let nb = cols / 32;
        let a_sum: &mut [i16] = if nb <= stack_sum.len() {
            &mut stack_sum[..nb]
        } else {
            heap_sum.resize(nb, 0i16);
            &mut heap_sum[..]
        };
        compute_neg_activation_sums(qs, a_sum);
        let task = K3GemvTask {
            b_data: self.data.as_ptr(),
            out: out.as_mut_ptr(),
            rows,
            n_tiles: rows.div_ceil(32),
            k64: cols / 64,
            is_k128: self.is_k128 as u32,
            _pad: 0,
        };
        // SAFETY: `task` slices and activation slices are valid for the duration of the synchronous call.
        unsafe {
            quintrit_k3_gemv_q2_2bit_group(&task, 1, qs.as_ptr(), a_sum.as_ptr(), d.as_ptr(), num_threads);
        }
    }
}

#[inline]
fn compute_neg_activation_sums(qs: &[i8], out: &mut [i16]) {
    for (dst, blk) in out.iter_mut().zip(qs.chunks_exact(32)) {
        let mut s: i32 = 0;
        for &v in blk {
            s += v as i32;
        }
        *dst = (-s) as i16;
    }
}

/// Fast single-pass `Q8_0` quantization + negative block sum using A100 RVV (`e32, m1` = 32 lanes).
#[inline]
pub(crate) fn quantize_q8_0_and_neg_sum(x: &[f32], qs: &mut [i8], a_sum: &mut [i16], d: &mut [f32]) {
    quantize_q8_0_and_neg_sum_threads(x, qs, a_sum, d, 8);
}

#[inline]
pub(crate) fn quantize_q8_0_and_neg_sum_threads(
    x: &[f32],
    qs: &mut [i8],
    a_sum: &mut [i16],
    d: &mut [f32],
    num_threads: usize,
) {
    debug_assert_eq!(x.len(), qs.len());
    debug_assert_eq!(x.len() / 32, a_sum.len());
    debug_assert_eq!(x.len() / 32, d.len());
    unsafe {
        quintrit_k3_quantize_q8_0_and_neg_sum_parallel(
            x.as_ptr(),
            qs.as_mut_ptr(),
            a_sum.as_mut_ptr(),
            d.as_mut_ptr(),
            x.len(),
            num_threads,
        );
    }
}

/// Fast A100 RVV RMSNorm.
#[inline]
pub(crate) fn rms_norm_fast(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    unsafe {
        quintrit_k3_rms_norm(x.as_ptr(), w.as_ptr(), eps, out.as_mut_ptr(), x.len());
    }
}

/// Fast A100 RVV SwiGLU (parallelized across `Ime2Pool` for `n >= 4096`).
#[inline]
pub(crate) fn swiglu_fast(gate: &[f32], up: &[f32], out: &mut [f32], num_threads: usize) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    unsafe {
        quintrit_k3_swiglu_parallel(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), gate.len(), num_threads);
    }
}

/// Fast A100 RVV greedy argmax over `logits`.
#[inline]
pub(crate) fn argmax_fast(logits: &[f32]) -> u32 {
    unsafe { quintrit_k3_argmax(logits.as_ptr(), logits.len()) }
}

/// Evaluates a single `BlockScaled` projection using precomputed `Q8_0` codes and negative block sums.
pub(crate) fn try_forward_q8_precomputed(
    layer: &LinearLayer,
    qs: &[i8],
    a_sum: &[i16],
    d: &[f32],
    out: &mut [f32],
) -> bool {
    let LinearLayer::BlockScaled(l) = layer else {
        return false;
    };
    let Some(weights) = l.k3_ime2_weights() else {
        return false;
    };
    let (rows, cols) = l.shape();
    let task = K3GemvTask {
        b_data: weights.data.as_ptr(),
        out: out.as_mut_ptr(),
        rows,
        n_tiles: rows.div_ceil(32),
        k64: cols / 64,
        is_k128: weights.is_k128 as u32,
        _pad: 0,
    };
    unsafe {
        quintrit_k3_gemv_q2_2bit_group(&task, 1, qs.as_ptr(), a_sum.as_ptr(), d.as_ptr(), l.num_threads);
    }
    true
}

/// Quantizes `x` to `Q8_0` + computes negative activation sums in one RVV pass, then runs up to 4
/// `BlockScaled` projections in a single barrier. Returns `false` if any layer lacks K3 weights.
pub(crate) fn try_forward_f32_group(
    layers: &[&LinearLayer],
    outs: &mut [&mut [f32]],
    x: &[f32],
    qs: &mut [i8],
    d: &mut [f32],
) -> bool {
    if layers.is_empty() || layers.len() > 4 {
        return false;
    }
    let null_task = K3GemvTask {
        b_data: core::ptr::null(),
        out: core::ptr::null_mut(),
        rows: 0,
        n_tiles: 0,
        k64: 0,
        is_k128: 0,
        _pad: 0,
    };
    let mut tasks = [
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
    ];
    let mut threads = 1usize;
    let cols = x.len();
    for (i, layer) in layers.iter().enumerate() {
        let LinearLayer::BlockScaled(l) = layer else {
            return false;
        };
        let Some(weights) = l.k3_ime2_weights() else {
            return false;
        };
        let (rows, l_cols) = l.shape();
        if l_cols != cols {
            return false;
        }
        threads = l.num_threads;
        tasks[i] = K3GemvTask {
            b_data: weights.data.as_ptr(),
            out: outs[i].as_mut_ptr(),
            rows,
            n_tiles: rows.div_ceil(32),
            k64: l_cols / 64,
            is_k128: weights.is_k128 as u32,
            _pad: 0,
        };
    }

    let nb = cols / 32;
    let mut stack_sum = [0i16; 512];
    let mut heap_sum = Vec::new();
    let a_sum: &mut [i16] = if nb <= stack_sum.len() {
        &mut stack_sum[..nb]
    } else {
        heap_sum.resize(nb, 0i16);
        &mut heap_sum[..]
    };
    quantize_q8_0_and_neg_sum(x, qs, a_sum, d);
    // SAFETY: all task pointers and activation buffers remain valid until the synchronous call returns.
    unsafe {
        quintrit_k3_gemv_q2_2bit_group(tasks.as_ptr(), layers.len(), qs.as_ptr(), a_sum.as_ptr(), d.as_ptr(), threads);
    }
    true
}

/// Evaluates up to 4 `BlockScaled` projections sharing the same `Q8_0` input in a single barrier.
/// Returns `false` if any layer does not hold [`K3Q2Weights`].
#[allow(dead_code)]
pub(crate) fn try_forward_q8_group(
    layers: &[&LinearLayer],
    outs: &mut [&mut [f32]],
    qs: &[i8],
    d: &[f32],
) -> bool {
    if layers.is_empty() || layers.len() > 4 {
        return false;
    }
    let null_task = K3GemvTask {
        b_data: core::ptr::null(),
        out: core::ptr::null_mut(),
        rows: 0,
        n_tiles: 0,
        k64: 0,
        is_k128: 0,
        _pad: 0,
    };
    let mut tasks = [
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
        K3GemvTask { ..null_task },
    ];
    let mut threads = 1usize;
    let cols = qs.len();
    for (i, layer) in layers.iter().enumerate() {
        let LinearLayer::BlockScaled(l) = layer else {
            return false;
        };
        let Some(weights) = l.k3_ime2_weights() else {
            return false;
        };
        let (rows, l_cols) = l.shape();
        if l_cols != cols {
            return false;
        }
        threads = l.num_threads;
        tasks[i] = K3GemvTask {
            b_data: weights.data.as_ptr(),
            out: outs[i].as_mut_ptr(),
            rows,
            n_tiles: rows.div_ceil(32),
            k64: l_cols / 64,
            is_k128: weights.is_k128 as u32,
            _pad: 0,
        };
    }

    let nb = cols / 32;
    let mut stack_sum = [0i16; 512];
    let mut heap_sum = Vec::new();
    let a_sum: &mut [i16] = if nb <= stack_sum.len() {
        &mut stack_sum[..nb]
    } else {
        heap_sum.resize(nb, 0i16);
        &mut heap_sum[..]
    };
    compute_neg_activation_sums(qs, a_sum);
    // SAFETY: all task pointers and activation buffers remain valid until the synchronous call returns.
    unsafe {
        quintrit_k3_gemv_q2_2bit_group(tasks.as_ptr(), layers.len(), qs.as_ptr(), a_sum.as_ptr(), d.as_ptr(), threads);
    }
    true
}

/// Dispatches attention heads directly on the K3 worker pool so Rayon never contends on A100 cores.
/// Uses the register-resident `head_dim == 128` RVV kernel for F32-value attention.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_heads_on_pool(
    layout: &HeadsLayout,
    q16: &[u16],
    q: &[f32],
    kv_cache: &KVCache,
    vkq16: &mut [u16],
    acc: &mut [f32],
    out: &mut [f32],
    threads: usize,
) {
    struct Ctx<'a> {
        layout: &'a HeadsLayout,
        q16: &'a [u16],
        q: &'a [f32],
        kv: &'a KVCache,
        vkq_ptr: *mut u16,
        acc_ptr: *mut f32,
        out_ptr: *mut f32,
        hd: usize,
    }
    extern "C" fn run_kv_group(kv_head: usize, raw: *mut c_void) {
        // SAFETY: each worker owns a disjoint contiguous range of `gqa_ratio` query heads.
        unsafe {
            let c = &*(raw as *const Ctx<'_>);
            let hd = c.hd;
            let gqa = c.layout.gqa_ratio;
            let off = kv_head * gqa * hd;
            let (k_base, v_base, kv_stride) = c.kv.raw_layer_kv(c.layout.layer, kv_head);
            let handled = quintrit_k3_attend_kv_group_f32_hd128(
                c.q.as_ptr().add(off),
                k_base,
                v_base,
                kv_stride,
                c.layout.seq_len,
                gqa,
                c.layout.scale,
                c.out_ptr.add(off),
                hd,
            );
            if handled != 0 {
                return;
            }
            for j in 0..gqa {
                let h = kv_head * gqa + j;
                let hoff = h * hd;
                attend_head(
                    &c.q16[hoff..hoff + hd],
                    &c.q[hoff..hoff + hd],
                    c.kv,
                    c.layout.layer,
                    kv_head,
                    c.layout.seq_len,
                    c.layout.scale,
                    core::slice::from_raw_parts_mut(c.vkq_ptr.add(hoff), hd),
                    core::slice::from_raw_parts_mut(c.acc_ptr.add(hoff), hd),
                    core::slice::from_raw_parts_mut(c.out_ptr.add(hoff), hd),
                    c.layout.f32_values,
                );
            }
        }
    }
    let hd = layout.head_dim;
    let heads = q.len() / hd;
    let mut ctx = Ctx {
        layout,
        q16,
        q,
        kv: kv_cache,
        vkq_ptr: vkq16.as_mut_ptr(),
        acc_ptr: acc.as_mut_ptr(),
        out_ptr: out.as_mut_ptr(),
        hd,
    };
    if layout.f32_values && hd == 128 && layout.gqa_ratio == 4 && heads.is_multiple_of(4) {
        let kv_heads = heads / 4;
        unsafe {
            quintrit_k3_pool_for_each(kv_heads, run_kv_group, (&mut ctx as *mut Ctx<'_>).cast(), threads);
        }
        return;
    }
    extern "C" fn run_head(h: usize, raw: *mut c_void) {
        // SAFETY: each worker receives distinct head indices `h`, so output slices do not alias.
        unsafe {
            let c = &*(raw as *const Ctx<'_>);
            let hd = c.hd;
            let off = h * hd;
            attend_head(
                &c.q16[off..off + hd],
                &c.q[off..off + hd],
                c.kv,
                c.layout.layer,
                h / c.layout.gqa_ratio,
                c.layout.seq_len,
                c.layout.scale,
                core::slice::from_raw_parts_mut(c.vkq_ptr.add(off), hd),
                core::slice::from_raw_parts_mut(c.acc_ptr.add(off), hd),
                core::slice::from_raw_parts_mut(c.out_ptr.add(off), hd),
                c.layout.f32_values,
            );
        }
    }
    // SAFETY: `ctx` lives on the caller's stack for the entire synchronous pool call.
    unsafe {
        quintrit_k3_pool_for_each(heads, run_head, (&mut ctx as *mut Ctx<'_>).cast(), threads);
    }
}
