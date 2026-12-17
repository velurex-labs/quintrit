//! Block-scaled ternary GEMV: ternary weights with one scale per 64 weights of a row, multiplied with activations
//! quantized in blocks of 32 (one int8 code per value and one scale per block).
//!
//! This is the arithmetic of llama.cpp's `Q2_0` weights against `Q8_0` activations. The weights are stored in the
//! velurex encoding (5 trits per byte, the 5-planar layout of [`crate::pack`]), so plane `p` of a 160-trit block is
//! exactly the 32-value activation block `5 * block + p`, and the scales are kept as `f32`.
//!
//! The result reproduces the reference CPU kernel (`ggml_vec_dot_q2_0_q8_0`, AVX2 code path) bit for bit, on every
//! instruction set:
//!
//! - every 32-value activation block `s` gives eight integer lane sums, lane `j` covering the values `4j..4j+4`;
//! - each lane sum is converted to `f32` and accumulated with one fused multiply-add,
//!   `acc[j] = fma(w_scale[s / 2] * a_scale[s], lane[j], acc[j])`, into one of two accumulators: the 64-weight blocks
//!   with an even index go to the first, the odd ones to the second;
//! - the two accumulators are added lane by lane and the eight lanes are reduced as `((l0+l4) + (l2+l6)) +
//!   ((l1+l5) + (l3+l7))`.
//!
//! The integer lane sums are exact, so the decoding of the weights (table, arithmetic or SIMD) does not matter; only
//! the floating-point order above does, and it is the same in the scalar and the SIMD implementations.

use crate::pack::{BLOCK_BYTES_5, BYTE_TO_TRITS, QK_5};
use rayon::prelude::*;

/// Values per activation block (llama.cpp `QK8_0`).
pub const ACT_BLOCK: usize = 32;
/// Weights per scale block (llama.cpp `QK2_0`).
pub const SCALE_BLOCK: usize = 64;

/// Bytes of one packed row of `cols` weights (whole 160-trit blocks).
#[inline]
pub fn row_bytes(cols: usize) -> usize {
    cols.div_ceil(QK_5) * BLOCK_BYTES_5
}

/// Number of `f32` lane sums [`activation_lane_sums`] produces for `cols` activations.
#[inline]
pub fn lane_sums_len(cols: usize) -> usize {
    cols / 4
}

/// Sums of every four consecutive activation codes (`out[i] = a[4i] + ... + a[4i+3]`), which the SIMD kernels use to
/// turn the weight codes `{0, 1, 2}` back into trits. Computed once per activation vector.
pub fn activation_lane_sums(acts: &[i8], out: &mut [i32]) {
    for (o, c) in out.iter_mut().zip(acts.chunks_exact(4)) {
        *o = c.iter().map(|&v| v as i32).sum();
    }
}

/// The implementation the entry points run on this CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Path {
    /// AVX-512 F/BW/VL/VBMI/VNNI (decode with `vpermb`, products with `vpdpbusd`).
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// AVX2 + FMA.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// NEON with the dot-product extension.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// RISC-V Vector extension (RVV 1.0).
    #[cfg(target_arch = "riscv64")]
    Rvv,
    /// The definition.
    Portable,
}

fn path() -> Path {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            return Path::Avx512;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Path::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Path::Neon;
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::simd::rvv::rvv_supported() {
            return Path::Rvv;
        }
    }
    Path::Portable
}

/// Per-call data of the SIMD kernels, computed once per activation vector.
struct Lanes {
    /// One value per four activations: the activation lane sums (AVX2), minus them (AVX-512), the start value of the
    /// dot products (NEON); empty for the portable code and RVV.
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
    ints: Vec<i32>,
    /// AVX-512: every activation scale repeated eight times; empty otherwise.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    scales: Vec<f32>,
    /// AVX-512: the activations, `ints` and `scales` in the pair order of the 512-bit loop; empty otherwise.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pair_acts: Vec<i8>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pair_ints: Vec<i32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pair_scales: Vec<f32>,
}

fn lane_data(acts: &[i8], a_scales: &[f32], path: Path) -> Lanes {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = a_scales;
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_variables))]
    let n = lane_sums_len(acts.len());
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_mut))]
    let mut lanes = Lanes {
        ints: Vec::new(),
        scales: Vec::new(),
        pair_acts: Vec::new(),
        pair_ints: Vec::new(),
        pair_scales: Vec::new(),
    };
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => {
            lanes.ints = vec![0; n];
            activation_lane_sums(acts, &mut lanes.ints);
            lanes.ints.iter_mut().for_each(|v| *v = -*v);
            lanes.scales = a_scales.iter().flat_map(|&x| [x; 8]).collect();
            avx512::pair_layout(acts, &mut lanes);
        }
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => {
            lanes.ints = vec![0; n];
            activation_lane_sums(acts, &mut lanes.ints);
        }
        #[cfg(target_arch = "aarch64")]
        Path::Neon => lanes.ints = vec![neon::MAGIC; n],
        #[cfg(target_arch = "riscv64")]
        Path::Rvv => {}
        Path::Portable => {}
    }
    lanes
}

/// `((l0+l4) + (l2+l6)) + ((l1+l5) + (l3+l7))`: the horizontal sum of ggml's `hsum_float_8`.
#[inline(always)]
fn hsum8(l: &[f32; 8]) -> f32 {
    let r = [l[4] + l[0], l[5] + l[1], l[6] + l[2], l[7] + l[3]];
    (r[0] + r[2]) + (r[1] + r[3])
}

/// Checks the shapes shared by all entry points.
fn check(
    packed: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    a_scales: &[f32],
    rows: usize,
    cols: usize,
    out: &[f32],
) {
    assert!(
        cols.is_multiple_of(SCALE_BLOCK),
        "the column count must be a multiple of {SCALE_BLOCK}"
    );
    assert!(
        packed.len() >= rows * row_bytes(cols),
        "packed weights too short"
    );
    assert!(
        w_scales.len() >= rows * (cols / SCALE_BLOCK),
        "weight scales too short"
    );
    assert_eq!(acts.len(), cols, "activation length");
    assert_eq!(a_scales.len(), cols / ACT_BLOCK, "activation scale count");
    assert_eq!(out.len(), rows, "output length");
}

/// Dot product of one packed row with the activations, portable implementation (the definition).
pub fn dot_row_scalar(
    row: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    a_scales: &[f32],
    cols: usize,
) -> f32 {
    let mut acc = [[0.0f32; 8]; 2];
    for s in 0..cols / ACT_BLOCK {
        let block = &row[(s / 5) * BLOCK_BYTES_5..(s / 5 + 1) * BLOCK_BYTES_5];
        let plane = s % 5;
        let a = &acts[s * ACT_BLOCK..(s + 1) * ACT_BLOCK];
        let d = w_scales[s / 2] * a_scales[s];
        let chain = &mut acc[(s / 2) & 1];
        for (j, lane) in chain.iter_mut().enumerate() {
            let mut p = 0i32;
            for k in 4 * j..4 * j + 4 {
                p += BYTE_TO_TRITS[block[k] as usize][plane] as i32 * a[k] as i32;
            }
            *lane = d.mul_add(p as f32, *lane);
        }
    }
    let mut l = [0.0f32; 8];
    for j in 0..8 {
        l[j] = acc[0][j] + acc[1][j];
    }
    hsum8(&l)
}

/// Row-by-row GEMV `out[r] = dot(row r, acts)` on one thread. `w_scales` holds `cols / 64` scales per row,
/// `a_scales` one scale per 32 activations.
pub fn gemv_block_scaled_1xn(
    packed: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    a_scales: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    check(packed, w_scales, acts, a_scales, rows, cols, out);
    let p = path();
    let lanes = lane_data(acts, a_scales, p);
    gemv_rows(p, packed, w_scales, acts, &lanes, a_scales, 0, cols, out);
}

/// Multi-threaded [`gemv_block_scaled_1xn`]: the rows are split between `threads` workers of the persistent pool.
/// Every row is computed by one worker, so the result does not depend on the thread count.
#[allow(clippy::too_many_arguments)]
pub fn gemv_block_scaled_parallel(
    packed: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    a_scales: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    threads: usize,
) {
    check(packed, w_scales, acts, a_scales, rows, cols, out);
    let p = path();
    let lanes = lane_data(acts, a_scales, p);
    if threads <= 1 || rows < 64 {
        gemv_rows(p, packed, w_scales, acts, &lanes, a_scales, 0, cols, out);
        return;
    }
    let chunk = rows.div_ceil(threads * 4).max(16);
    crate::threading::get_thread_pool(threads).install(|| {
        out.par_chunks_mut(chunk).enumerate().for_each(|(i, o)| {
            gemv_rows(p, packed, w_scales, acts, &lanes, a_scales, i * chunk, cols, o);
        });
    });
}

/// One block-scaled projection of a batch (see [`gemv_block_scaled_batch`]): the arguments of
/// [`gemv_block_scaled_parallel`] for `tokens` activation vectors, one after the other.
pub struct BlockScaledJob<'a> {
    /// The packed weights, `rows * row_bytes(cols)` bytes.
    pub packed: &'a [u8],
    /// One scale per 64 weights, `rows * cols / 64` values.
    pub w_scales: &'a [f32],
    /// Activation vectors of the job.
    pub tokens: usize,
    /// The activation codes, `tokens * cols` values.
    pub acts: &'a [i8],
    /// The activation block scales, `tokens * cols / 32` values.
    pub a_scales: &'a [f32],
    /// Rows of the matrix.
    pub rows: usize,
    /// Columns of the matrix.
    pub cols: usize,
    /// The results, `tokens * rows` values, one token after the other.
    pub out: &'a mut [f32],
}

/// Fewest tokens of a batch for which the vectorized batched kernel of `path` is faster than running the single-vector
/// kernel for every token with the weights of a few rows in the cache (measured with `benches/batch_ladder.rs --q2`).
fn min_decode_tokens(path: Path) -> usize {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => 16,
        #[cfg(target_arch = "aarch64")]
        Path::Neon => 3,
        _ => usize::MAX,
    }
}

/// Rows that the single-vector kernel computes for every token before it moves on, in a batch below
/// [`min_decode_tokens`].
const SHARED_ROWS: usize = 8;

/// Whether [`gemv_block_scaled_batch`] has a kernel on this CPU that shares the decoding of the weights between the
/// tokens (AVX-512 VNNI or NEON with the dot product); otherwise it runs the single-vector kernel for every token.
pub fn batch_is_vectorized() -> bool {
    match path() {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => true,
        #[cfg(target_arch = "aarch64")]
        Path::Neon => true,
        #[cfg(target_arch = "riscv64")]
        Path::Rvv => true,
        _ => false,
    }
}

/// Rows of a batched job that one task computes: a few chunks of the rows that a kernel decodes at a time.
const BATCH_ROWS: usize = 32;

/// [`gemv_block_scaled_parallel`] for several activation vectors at once: `out[t * rows + r]` is bit for bit the result
/// of row `r` for the activations of token `t`. Every job has its own number of activation vectors. On AVX-512 and NEON every row of weights is decoded once and the lane
/// sums, conversions and fused multiply-adds of the definition run over it for every token, each token with its own
/// accumulators in the same order. The rows of all jobs form one parallel region of up to `threads` threads.
///
/// # Panics
/// If a buffer of a job is too short for its shape (the conditions of the single-vector entry points, per token).
pub fn gemv_block_scaled_batch(jobs: Vec<BlockScaledJob<'_>>, threads: usize) {
    let p = path();
    // A task is a run of rows of one job, with the part of the output of every token for those rows.
    let mut tasks: Vec<(usize, usize, Vec<&mut [f32]>)> = Vec::new();
    let mut prepared = Vec::with_capacity(jobs.len());
    // The distinct inputs: layers that share their activations (Q, K and V; gate and up) share the prepared data.
    let mut inputs: Vec<(&[i8], &[f32], usize)> = Vec::new();
    for job in jobs {
        let BlockScaledJob { packed, w_scales, tokens, acts, a_scales, rows, cols, out } = job;
        if tokens == 0 {
            continue;
        }
        let n_sub = cols / ACT_BLOCK;
        assert!(acts.len() >= tokens * cols && a_scales.len() >= tokens * n_sub, "activations too short");
        assert!(out.len() >= tokens * rows, "output buffer too small");
        for t in 0..tokens {
            let (a, s) = (&acts[t * cols..(t + 1) * cols], &a_scales[t * n_sub..(t + 1) * n_sub]);
            check(packed, w_scales, a, s, rows, cols, &out[t * rows..(t + 1) * rows]);
        }
        let (acts, a_scales) = (&acts[..tokens * cols], &a_scales[..tokens * n_sub]);
        let same = |&(a, s, c): &(&[i8], &[f32], usize)| core::ptr::eq(a, acts) && core::ptr::eq(s, a_scales) && c == cols;
        let input = match inputs.iter().position(same) {
            Some(i) => i,
            None => {
                inputs.push((acts, a_scales, cols));
                inputs.len() - 1
            }
        };
        let j = prepared.len();
        // The tasks of a job are consecutive; task `i` takes the rows from `i * BATCH_ROWS` of every token.
        let first_task = tasks.len();
        tasks.extend((0..rows.div_ceil(BATCH_ROWS)).map(|i| (j, i * BATCH_ROWS, Vec::with_capacity(tokens))));
        if rows > 0 {
            for o in out[..tokens * rows].chunks_mut(rows) {
                for (task, chunk) in tasks[first_task..].iter_mut().zip(o.chunks_mut(BATCH_ROWS)) {
                    task.2.push(chunk);
                }
            }
        }
        prepared.push((packed, w_scales, cols, input));
    }
    let pool = crate::threading::get_thread_pool(threads.max(1));
    let data: Vec<InputData> =
        pool.install(|| inputs.par_iter().map(|&(a, s, cols)| InputData::new(p, a, s, cols)).collect());
    let run = |(j, first, outs): (usize, usize, Vec<&mut [f32]>)| {
        let (packed, w_scales, cols, input) = prepared[j];
        let (acts, a_scales, _) = inputs[input];
        batch_rows(p, packed, w_scales, acts, a_scales, &data[input], cols, first, outs);
    };
    if threads <= 1 || tasks.len() <= 1 {
        tasks.into_iter().for_each(run);
    } else {
        pool.install(|| tasks.into_par_iter().for_each(run));
    }
}

/// What the batched kernels derive from one input of `tokens` activation vectors, computed once per input.
struct InputData {
    /// The lane data of every token.
    lanes: Vec<Lanes>,
    /// The token groups of the AVX-512 batched kernel, when the input has enough tokens for it.
    #[cfg(target_arch = "x86_64")]
    groups: Option<avx512::BatchActs>,
}

impl InputData {
    /// For the activations `acts` (`cols` per token) with the block scales `a_scales`; uses the current thread pool.
    fn new(path: Path, acts: &[i8], a_scales: &[f32], cols: usize) -> Self {
        let n_sub = cols / ACT_BLOCK;
        let lanes: Vec<Lanes> = acts
            .par_chunks(cols)
            .zip(a_scales.par_chunks(n_sub))
            .map(|(a, s)| lane_data(a, s, path))
            .collect();
        #[cfg(target_arch = "x86_64")]
        let groups = (path == Path::Avx512 && lanes.len() >= min_decode_tokens(path))
            .then(|| avx512::batch_acts(acts, &lanes, cols));
        Self {
            lanes,
            #[cfg(target_arch = "x86_64")]
            groups,
        }
    }
}

/// The rows from `first` of one job: `outs[t]` receives them for token `t`.
#[allow(clippy::too_many_arguments)]
fn batch_rows(
    path: Path,
    packed: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    a_scales: &[f32],
    input: &InputData,
    cols: usize,
    first: usize,
    mut outs: Vec<&mut [f32]>,
) {
    let lanes = &input.lanes[..];
    let n_sub = cols / ACT_BLOCK;
    let n_rows = outs[0].len();
    let shared = if outs.len() < min_decode_tokens(path) { Path::Portable } else { path };
    match shared {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the AVX-512 extensions are available (`path`); every slice has the length checked by `check`, and
        // `lanes` was built for this path.
        Path::Avx512 => {
            let tokens = input.groups.as_ref().expect("prepared for this path");
            unsafe { avx512::batch_rows(packed, w_scales, tokens, lanes, cols, first, &mut outs) }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the dot-product extension is available (`path`); every slice has the length checked by `check`.
        Path::Neon => unsafe { neon::batch_rows(packed, w_scales, acts, a_scales, cols, first, &mut outs) },
        #[cfg(target_arch = "riscv64")]
        // SAFETY: RVV 1.0 (`VLEN >= 128`) is available (`path`); every slice has the length checked by `check`.
        Path::Rvv => unsafe { rvv::batch_rows(packed, w_scales, acts, a_scales, cols, first, &mut outs) },
        _ => {
            // The single-vector kernel: the weights of a few rows stay in the cache for the next token.
            for r in (0..n_rows).step_by(SHARED_ROWS) {
                let n = SHARED_ROWS.min(n_rows - r);
                for (t, o) in outs.iter_mut().enumerate() {
                    gemv_rows(
                        path,
                        packed,
                        w_scales,
                        &acts[t * cols..(t + 1) * cols],
                        &lanes[t],
                        &a_scales[t * n_sub..(t + 1) * n_sub],
                        first + r,
                        cols,
                        &mut o[r..r + n],
                    );
                }
            }
        }
    }
}

/// Computes `out.len()` rows starting at row `first` on `path`. `lanes` is [`lane_data`] of `acts` for `path`.
#[allow(clippy::too_many_arguments)]
fn gemv_rows(
    path: Path,
    packed: &[u8],
    w_scales: &[f32],
    acts: &[i8],
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_variables))]
    lanes: &Lanes,
    a_scales: &[f32],
    first: usize,
    cols: usize,
    out: &mut [f32],
) {
    let rb = row_bytes(cols);
    let sb = cols / SCALE_BLOCK;
    let row = |r: usize| &packed[r * rb..(r + 1) * rb];
    let scales = |r: usize| &w_scales[r * sb..(r + 1) * sb];
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => {
            const R: usize = avx512::ROWS;
            let mut i = 0;
            while i + R <= out.len() {
                let r = first + i;
                // SAFETY: the AVX-512 extensions are available (`path`); the slices have the lengths checked by
                // `check`, and `lanes` was built for this path.
                unsafe {
                    avx512::dot_rows::<R>(
                        core::array::from_fn(|k| row(r + k)),
                        core::array::from_fn(|k| scales(r + k)),
                        acts,
                        lanes,
                        cols,
                        &mut out[i..i + R],
                    )
                };
                i += R;
            }
            while i < out.len() {
                let r = first + i;
                // SAFETY: as above.
                unsafe {
                    avx512::dot_rows::<1>([row(r)], [scales(r)], acts, lanes, cols, &mut out[i..i + 1])
                };
                i += 1;
            }
        }
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = first + i;
                // SAFETY: AVX2 and FMA are available (`path`); the slices have the lengths checked by `check`.
                *o = unsafe { avx2::dot_row(row(r), scales(r), acts, &lanes.ints, a_scales, cols) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        Path::Neon => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = first + i;
                // SAFETY: the dot-product extension is available (`path`); the slices have the lengths checked by
                // `check`.
                *o = unsafe { neon::dot_row(row(r), scales(r), acts, &lanes.ints, a_scales, cols) };
            }
        }
        #[cfg(target_arch = "riscv64")]
        Path::Rvv => {
            let mut i = 0;
            if crate::simd::rvv::vlenb() >= 32 {
                while i + 2 <= out.len() {
                    let r0 = first + i;
                    let r1 = r0 + 1;
                    // SAFETY: RVV 1.0 (`vlenb >= 32`) is available (`path`); slices have lengths checked by `check`.
                    let (s0, s1) = unsafe {
                        rvv::dot_2rows(row(r0), scales(r0), row(r1), scales(r1), acts, a_scales, cols)
                    };
                    out[i] = s0;
                    out[i + 1] = s1;
                    i += 2;
                }
            }
            while i < out.len() {
                let r = first + i;
                // SAFETY: RVV 1.0 is available (`path`); the slices have the lengths checked by `check`.
                out[i] = unsafe { rvv::dot_row(row(r), scales(r), acts, a_scales, cols) };
                i += 1;
            }
        }
        Path::Portable => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = first + i;
                *o = dot_row_scalar(row(r), scales(r), acts, a_scales, cols);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{ACT_BLOCK, BLOCK_BYTES_5, Lanes, hsum8};
    use std::arch::x86_64::*;

    /// Rows per pass: several weight streams keep the memory system busier at the same compute cost per row.
    pub(super) const ROWS: usize = 2;
    /// Software prefetch distance in bytes ahead of each weight stream.
    const PREFETCH: usize = 4096;

    /// `floor(w / 28) = floor((w >> 2) / 7)` because 28 is a multiple of 4, so everything that depends on the high
    /// part `U = d3 + 3 d4` is a 64-entry table indexed by `w >> 2` (the lookups ignore the two foreign bits of the
    /// 16-bit shift): `what` 0 gives `28 U`, 1 the code `U % 3`, 2 the code `U / 3`.
    const fn high_table(what: u32) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut q = 0;
        while q < 64 {
            let u = q / 7;
            t[q as usize] = match what {
                0 => 28 * u,
                1 => u % 3,
                _ => u / 3,
            } as u8;
            q += 1;
        }
        t
    }
    /// The code of the digit `(L / div) % 3` of the low part `L = w - 28 U` (`0..=26`), 32 entries.
    const fn low_table(div: u32) -> [u8; 32] {
        let mut t = [0u8; 32];
        let mut l = 0;
        while l < 32 {
            t[l as usize] = ((l / div) % 3) as u8;
            l += 1;
        }
        t
    }
    static T28: [u8; 64] = high_table(0);
    static TD3: [u8; 64] = high_table(1);
    static TD4: [u8; 64] = high_table(2);
    static TD0: [u8; 32] = low_table(1);
    static TD1: [u8; 32] = low_table(3);
    static TD2: [u8; 32] = low_table(9);

    /// Lookup tables of the 256-bit decode (`vpermt2b` for the 64-entry tables).
    struct Tables {
        t28: [__m256i; 2],
        d3: [__m256i; 2],
        d4: [__m256i; 2],
        d0: __m256i,
        d1: __m256i,
        d2: __m256i,
    }

    /// Lookup tables of the 512-bit decode: `vpermb` on a 512-bit register uses the low six bits of the index, so
    /// each 64-entry table fits one register and the 32-entry tables are repeated.
    struct Tables512 {
        t28: __m512i,
        d3: __m512i,
        d4: __m512i,
        d0: __m512i,
        d1: __m512i,
        d2: __m512i,
    }

    #[inline(always)]
    unsafe fn load2(t: &[u8; 64]) -> [__m256i; 2] {
        unsafe {
            [
                _mm256_loadu_si256(t.as_ptr() as *const __m256i),
                _mm256_loadu_si256(t.as_ptr().add(32) as *const __m256i),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load32(t: &[u8; 32]) -> __m256i {
        unsafe { _mm256_loadu_si256(t.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn tables() -> Tables {
        unsafe {
            Tables {
                t28: load2(&T28),
                d3: load2(&TD3),
                d4: load2(&TD4),
                d0: load32(&TD0),
                d1: load32(&TD1),
                d2: load32(&TD2),
            }
        }
    }

    #[inline(always)]
    unsafe fn tables512() -> Tables512 {
        unsafe {
            Tables512 {
                t28: _mm512_loadu_si512(T28.as_ptr() as *const _),
                d3: _mm512_loadu_si512(TD3.as_ptr() as *const _),
                d4: _mm512_loadu_si512(TD4.as_ptr() as *const _),
                d0: _mm512_broadcast_i64x4(load32(&TD0)),
                d1: _mm512_broadcast_i64x4(load32(&TD1)),
                d2: _mm512_broadcast_i64x4(load32(&TD2)),
            }
        }
    }

    /// The five planes of weight codes `{0, 1, 2}` (trit + 1) of one 160-trit block: eight instructions.
    #[inline(always)]
    unsafe fn decode(w: __m256i, t: &Tables) -> [__m256i; 5] {
        unsafe {
            let q = _mm256_srli_epi16::<2>(w);
            let l = _mm256_sub_epi8(w, _mm256_permutex2var_epi8(t.t28[0], q, t.t28[1]));
            [
                _mm256_permutexvar_epi8(l, t.d0),
                _mm256_permutexvar_epi8(l, t.d1),
                _mm256_permutexvar_epi8(l, t.d2),
                _mm256_permutex2var_epi8(t.d3[0], q, t.d3[1]),
                _mm256_permutex2var_epi8(t.d4[0], q, t.d4[1]),
            ]
        }
    }

    /// The same for two consecutive 160-trit blocks (64 bytes): block `b` in the lower, `b + 1` in the upper half
    /// of every plane.
    #[inline(always)]
    unsafe fn decode512(w: __m512i, t: &Tables512) -> [__m512i; 5] {
        unsafe {
            let q = _mm512_srli_epi16::<2>(w);
            let l = _mm512_sub_epi8(w, _mm512_permutexvar_epi8(q, t.t28));
            [
                _mm512_permutexvar_epi8(l, t.d0),
                _mm512_permutexvar_epi8(l, t.d1),
                _mm512_permutexvar_epi8(l, t.d2),
                _mm512_permutexvar_epi8(q, t.d3),
                _mm512_permutexvar_epi8(q, t.d4),
            ]
        }
    }

    /// The activation data of the 512-bit loop in pair order: pair `k` holds the activation blocks
    /// `s = 4 (k / 2) + k % 2` (lower half) and `s + 2` (upper half), for every complete group of four blocks.
    pub(super) fn pair_layout(acts: &[i8], lanes: &mut Lanes) {
        let pairs = 2 * (acts.len() / (4 * ACT_BLOCK));
        lanes.pair_acts.reserve(pairs * 2 * ACT_BLOCK);
        lanes.pair_ints.reserve(pairs * 16);
        lanes.pair_scales.reserve(pairs * 16);
        for k in 0..pairs {
            let lo = 4 * (k / 2) + k % 2;
            for s in [lo, lo + 2] {
                lanes.pair_acts.extend_from_slice(&acts[s * ACT_BLOCK..(s + 1) * ACT_BLOCK]);
                lanes.pair_ints.extend_from_slice(&lanes.ints[s * 8..s * 8 + 8]);
                lanes.pair_scales.extend_from_slice(&lanes.scales[s * 8..s * 8 + 8]);
            }
        }
    }

    /// `R` rows of [`super::dot_row_scalar`] with the same floating-point order. `vpdpbusd` (VNNI) forms the eight
    /// lane sums of four products of the codes with the activations, starting from minus the activation lane sums
    /// (`lanes.ints`), which turns the codes back into trits; each lane then takes one fused multiply-add with
    /// `w_scale * a_scale` (a broadcast `w_scale` times the precomputed broadcast `a_scale`).
    ///
    /// The main loop takes 20 activation blocks (four 160-trit blocks) per step on 512-bit registers. The
    /// accumulator register of a row holds both chains of the definition, `[acc0 | acc1]`: block `s` belongs to
    /// chain `(s / 2) & 1`, so the step pairs the blocks `s` (lower half, chain 0) and `s + 2` (upper half, chain 1)
    /// for `s % 4 in {0, 1}` and every chain takes its blocks in the definition's order. Two 160-trit blocks are
    /// decoded per 512-bit register and `vshufi64x2` gathers the two planes of a pair; the activations are stored
    /// in pair order once per vector ([`pair_layout`]). The weight-scale vector of a pair is built from two
    /// broadcasts: a single load of the ten scales of a step makes every pair wait for it, which costs a quarter of
    /// the rate when the scales come from memory. The remaining (at most 19) blocks run on 256-bit registers.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[allow(clippy::needless_range_loop)]
    pub(super) unsafe fn dot_rows<const R: usize>(
        rows: [&[u8]; R],
        w_scales: [&[f32]; R],
        acts: &[i8],
        lanes: &Lanes,
        cols: usize,
        out: &mut [f32],
    ) {
        unsafe {
            if crate::simd::avx512::is_intel_cpu() {
                dot_rows_inner::<R, 1280>(rows, w_scales, acts, lanes, cols, out);
            } else {
                dot_rows_inner::<R, 0>(rows, w_scales, acts, lanes, cols, out);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn dot_rows_inner<const R: usize, const SCALE_PF: usize>(
        rows: [&[u8]; R],
        w_scales: [&[f32]; R],
        acts: &[i8],
        lanes: &Lanes,
        cols: usize,
        out: &mut [f32],
    ) {
        unsafe {
            let t = tables();
            let tz = tables512();
            let n_sub = cols / ACT_BLOCK;
            let rp: [*const u8; R] = core::array::from_fn(|r| rows[r].as_ptr());
            let wp: [*const f32; R] = core::array::from_fn(|r| w_scales[r].as_ptr());
            let ap = acts.as_ptr();
            let ip = lanes.ints.as_ptr();
            let bp = lanes.scales.as_ptr();
            let (zap, zip, zbp) = (lanes.pair_acts.as_ptr(), lanes.pair_ints.as_ptr(), lanes.pair_scales.as_ptr());
            let mut accz = [_mm512_setzero_ps(); R];
            let mut s = 0usize;
            while s + 20 <= n_sub {
                let block = s / 5;
                for r in 0..R {
                    let p = rp[r].wrapping_add(block * BLOCK_BYTES_5 + PREFETCH);
                    _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64) as *const i8);
                    if SCALE_PF != 0 {
                        _mm_prefetch::<_MM_HINT_T0>(wp[r].add(s / 2).cast::<i8>().wrapping_add(SCALE_PF));
                    }
                }
                let wsp: [*const f32; R] = core::array::from_fn(|r| wp[r].add(s / 2));
                let src: [*const u8; R] = core::array::from_fn(|r| rp[r].add(block * BLOCK_BYTES_5));
                // Pair `$k` of this step from the decoded planes `$dl` (lower block) and `$dh` (upper block).
                macro_rules! pair {
                    ($k:literal, $dl:ident, $dh:ident) => {{
                        const LO: usize = 4 * ($k / 2) + $k % 2;
                        const HI: usize = LO + 2;
                        const LP: usize = LO % 5;
                        const HP: usize = HI % 5;
                        // Lower 256 bits from the half of `$dl` that holds block `LO / 5`, upper from `$dh`.
                        const IMM: i32 =
                            (if (LO / 5) % 2 == 1 { 0x0e } else { 0x04 }) | (if (HI / 5) % 2 == 1 { 0xe0 } else { 0x40 });
                        let kp = s / 2 + $k;
                        let av = _mm512_loadu_si512(zap.add(kp * 2 * ACT_BLOCK) as *const _);
                        let start = _mm512_loadu_si512(zip.add(kp * 16) as *const _);
                        let ab = _mm512_loadu_ps(zbp.add(kp * 16));
                        for r in 0..R {
                            let w = _mm512_shuffle_i64x2::<IMM>($dl[r][LP], $dh[r][HP]);
                            let p = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(start, w, av));
                            let wsv = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                                _mm512_castps_pd(_mm512_set1_ps(*wsp[r].add(2 * ($k / 2)))),
                                _mm256_castps_pd(_mm256_set1_ps(*wsp[r].add(2 * ($k / 2) + 1))),
                            ));
                            accz[r] = _mm512_fmadd_ps(_mm512_mul_ps(wsv, ab), p, accz[r]);
                        }
                    }};
                }
                let dx: [[__m512i; 5]; R] =
                    core::array::from_fn(|r| decode512(_mm512_loadu_si512(src[r] as *const _), &tz));
                pair!(0, dx, dx);
                pair!(1, dx, dx);
                pair!(2, dx, dx);
                pair!(3, dx, dx);
                let dy: [[__m512i; 5]; R] =
                    core::array::from_fn(|r| decode512(_mm512_loadu_si512(src[r].add(64) as *const _), &tz));
                pair!(4, dx, dy);
                pair!(5, dx, dy);
                pair!(6, dy, dy);
                pair!(7, dy, dy);
                pair!(8, dy, dy);
                pair!(9, dy, dy);
                s += 20;
            }
            // The remaining blocks on the two 256-bit chains, with the chain chosen at run time.
            let mut acc: [[__m256; 2]; R] = core::array::from_fn(|r| {
                [
                    _mm512_castps512_ps256(accz[r]),
                    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(accz[r]))),
                ]
            });
            let mut block = s / 5;
            while s < n_sub {
                let dec: [[__m256i; 5]; R] = core::array::from_fn(|r| {
                    decode(_mm256_loadu_si256(rp[r].add(block * BLOCK_BYTES_5) as *const __m256i), &t)
                });
                for p in 0..(n_sub - s).min(5) {
                    let av = _mm256_loadu_si256(ap.add(s * ACT_BLOCK) as *const __m256i);
                    let start = _mm256_loadu_si256(ip.add(s * 8) as *const __m256i);
                    let ab = _mm256_loadu_ps(bp.add(s * 8));
                    for r in 0..R {
                        let pr = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(start, dec[r][p], av));
                        let d = _mm256_mul_ps(_mm256_set1_ps(*wp[r].add(s / 2)), ab);
                        let c = (s / 2) & 1;
                        acc[r][c] = _mm256_fmadd_ps(d, pr, acc[r][c]);
                    }
                    s += 1;
                }
                block += 1;
            }
            for r in 0..R {
                let mut l = [0.0f32; 8];
                _mm256_storeu_ps(l.as_mut_ptr(), _mm256_add_ps(acc[r][0], acc[r][1]));
                out[r] = hsum8(&l);
            }
        }
    }

    /// Rows that are decoded together and multiplied with every group of tokens.
    const CHUNK_ROWS: usize = 8;
    /// Pairs of activation blocks (64 columns each) per pass, so that the activations of a group of tokens stay in the
    /// L1 cache for all rows of a chunk.
    const CHUNK_PAIRS: usize = 8;
    /// Tokens per pass: one accumulator register each.
    const TOKENS: usize = 8;

    /// A pair of activation blocks of one decoded row: the trits, the start of the dot products and the weight scales
    /// `[w(lo / 2) x 8 | w(hi / 2) x 8]`.
    #[derive(Clone, Copy)]
    struct DecodedPair {
        trits: __m512i,
        /// `-128 * sum(trits)` per lane: the dot products take the activations plus 128 as unsigned bytes.
        start: __m512i,
        scales: __m512,
    }

    /// A remaining activation block of a decoded row.
    #[derive(Clone, Copy)]
    struct DecodedBlock {
        trits: __m256i,
        start: __m256i,
    }

    /// One pair of activation blocks of one token in the batched loop: the activations plus 128 as unsigned bytes in
    /// the order of [`pair_layout`] and their scales.
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct PairActs {
        acts: [u8; 64],
        scales: [f32; 16],
    }

    /// The tokens of one pass over the decoded rows: `pairs[k * n + j]` is pair `k` of token `first + j`.
    struct TokenGroup {
        first: usize,
        n: usize,
        pairs: Vec<PairActs>,
    }

    /// The activations of a batch in the layout of the batched loop: the token groups, and the activations of every
    /// token plus 128 in their own order (for the blocks outside the pairs).
    pub(super) struct BatchActs {
        groups: Vec<TokenGroup>,
        all: Vec<Vec<u8>>,
    }

    /// See [`BatchActs`]; `lanes[t]` is the lane data of token `t`, whose activations are `acts[t * cols ..]`.
    pub(super) fn batch_acts(acts: &[i8], lanes: &[Lanes], cols: usize) -> BatchActs {
        let biased = |a: &[i8]| a.iter().map(|&v| (v as u8) ^ 0x80).collect::<Vec<u8>>();
        let mut groups = Vec::new();
        let mut first = 0;
        while first < lanes.len() {
            let n = match lanes.len() - first {
                n if n >= TOKENS => TOKENS,
                4.. => 4,
                2.. => 2,
                _ => 1,
            };
            let count = lanes[first].pair_acts.len() / 64;
            let mut pairs = vec![PairActs { acts: [0; 64], scales: [0.0; 16] }; count * n];
            for (i, dst) in pairs.iter_mut().enumerate() {
                let (k, l) = (i / n, &lanes[first + i % n]);
                for (d, &s) in dst.acts.iter_mut().zip(&l.pair_acts[k * 64..(k + 1) * 64]) {
                    *d = (s as u8) ^ 0x80;
                }
                dst.scales.copy_from_slice(&l.pair_scales[k * 16..(k + 1) * 16]);
            }
            groups.push(TokenGroup { first, n, pairs });
            first += n;
        }
        BatchActs { groups, all: (0..lanes.len()).map(|t| biased(&acts[t * cols..(t + 1) * cols])).collect() }
    }

    /// The rows from `first` of a batched job: `outs[t]` receives them for token `t`, whose activations are `tokens[t]`
    /// and whose lane data is `lanes[t]`.
    ///
    /// # Safety
    /// As [`dot_rows`]; every `outs[t]` has the same length and the rows exist.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    pub(super) unsafe fn batch_rows(
        packed: &[u8],
        w_scales: &[f32],
        tokens: &BatchActs,
        lanes: &[Lanes],
        cols: usize,
        first: usize,
        outs: &mut [&mut [f32]],
    ) {
        unsafe {
            let rb = super::row_bytes(cols);
            let sb = cols / super::SCALE_BLOCK;
            let n_sub = cols / ACT_BLOCK;
            let grouped = n_sub / 4 * 4;
            let pairs = grouped / 2;
            let tables = tables();
            let tz = tables512();
            let zero = _mm512_setzero_si512();
            let ones512 = _mm512_set1_epi8(1);
            let offset512 = _mm512_set1_epi8(-128);
            let empty = DecodedPair { trits: zero, start: zero, scales: _mm512_setzero_ps() };
            let mut dec = vec![empty; CHUNK_ROWS * pairs];
            let empty = DecodedBlock { trits: _mm256_setzero_si256(), start: _mm256_setzero_si256() };
            let rest_len = n_sub - grouped;
            let mut rest = vec![empty; CHUNK_ROWS * rest_len];
            // The accumulators of the rows of a chunk for every token.
            let n_tokens = lanes.len();
            let mut acc = vec![_mm512_setzero_ps(); CHUNK_ROWS * n_tokens];
            let n_rows = outs[0].len();
            let mut done = 0;
            while done < n_rows {
                let chunk = CHUNK_ROWS.min(n_rows - done);
                for i in 0..chunk {
                    let r = first + done + i;
                    let row = &packed[r * rb..(r + 1) * rb];
                    let ws = &w_scales[r * sb..(r + 1) * sb];
                    let dst = &mut dec[i * pairs..(i + 1) * pairs];
                    let halves = dst.as_mut_ptr();
                    let mut s = 0usize;
                    while s + 20 <= n_sub {
                        let block = s / 5;
                        let src = row.as_ptr().add(block * BLOCK_BYTES_5);
                        _mm_prefetch::<_MM_HINT_T0>(src.wrapping_add(PREFETCH) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(src.wrapping_add(PREFETCH + 64) as *const i8);
                        let mut dx = decode512(_mm512_loadu_si512(src as *const _), &tz);
                        let mut dy = decode512(_mm512_loadu_si512(src.add(64) as *const _), &tz);
                        for p in 0..5 {
                            dx[p] = _mm512_sub_epi8(dx[p], ones512);
                            dy[p] = _mm512_sub_epi8(dy[p], ones512);
                        }
                        macro_rules! dec_pair {
                            ($k:literal, $dl:ident, $dh:ident) => {{
                                const LO: usize = 4 * ($k / 2) + $k % 2;
                                const HI: usize = LO + 2;
                                const LP: usize = LO % 5;
                                const HP: usize = HI % 5;
                                const IMM: i32 = (if (LO / 5) % 2 == 1 { 0x0e } else { 0x04 })
                                    | (if (HI / 5) % 2 == 1 { 0xe0 } else { 0x40 });
                                let kp = s / 2 + $k;
                                let trits = _mm512_shuffle_i64x2::<IMM>($dl[LP], $dh[HP]);
                                let start = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, offset512, trits));
                                let ws_idx = s / 2 + 2 * ($k / 2);
                                let scales = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                                    _mm512_castps_pd(_mm512_set1_ps(ws[ws_idx])),
                                    _mm256_castps_pd(_mm256_set1_ps(ws[ws_idx + 1])),
                                ));
                                dst[kp] = DecodedPair { trits, start, scales };
                            }};
                        }
                        dec_pair!(0, dx, dx);
                        dec_pair!(1, dx, dx);
                        dec_pair!(2, dx, dx);
                        dec_pair!(3, dx, dx);
                        dec_pair!(4, dx, dy);
                        dec_pair!(5, dx, dy);
                        dec_pair!(6, dy, dy);
                        dec_pair!(7, dy, dy);
                        dec_pair!(8, dy, dy);
                        dec_pair!(9, dy, dy);
                        s += 20;
                    }
                    let tail_pair = s / 2;
                    for block in (s / 5)..n_sub.div_ceil(5) {
                        let src = row.as_ptr().add(block * BLOCK_BYTES_5);
                        _mm_prefetch::<_MM_HINT_T0>(src.wrapping_add(PREFETCH) as *const i8);
                        let planes = decode(_mm256_loadu_si256(src as *const __m256i), &tables);
                        for (p, &codes) in planes.iter().enumerate() {
                            let cur_s = block * 5 + p;
                            if cur_s >= n_sub {
                                break;
                            }
                            let trits = _mm256_sub_epi8(codes, _mm256_set1_epi8(1));
                            if cur_s < grouped {
                                // Blocks 0, 1 of a group are the lower halves of its two pairs, blocks 2, 3 the upper.
                                let k = cur_s / 4 * 2 + cur_s % 2;
                                let half = core::ptr::addr_of_mut!((*halves.add(k)).trits) as *mut __m256i;
                                half.add((cur_s % 4) / 2).write_unaligned(trits);
                            } else {
                                rest[i * rest_len + cur_s - grouped].trits = trits;
                            }
                        }
                    }
                    for (idx, d) in dst[tail_pair..].iter_mut().enumerate() {
                        let k = tail_pair + idx;
                        let lo = 4 * (k / 2) + k % 2;
                        d.start = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, offset512, d.trits));
                        d.scales = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                            _mm512_castps_pd(_mm512_set1_ps(ws[lo / 2])),
                            _mm256_castps_pd(_mm256_set1_ps(ws[(lo + 2) / 2])),
                        ));
                    }
                    for d in &mut rest[i * rest_len..(i + 1) * rest_len] {
                        let offset = _mm256_set1_epi8(-128);
                        let z = _mm256_setzero_si256();
                        d.start = _mm256_sub_epi32(z, _mm256_dpbusd_epi32(z, offset, d.trits));
                    }
                }
                acc.fill(_mm512_setzero_ps());
                let mut k0 = 0;
                while k0 < pairs {
                    let k1 = pairs.min(k0 + CHUNK_PAIRS);
                    for group in &tokens.groups {
                        macro_rules! pass {
                            ($n:literal) => {{
                                for i in 0..chunk {
                                    let a = acc.as_mut_ptr().add(i * n_tokens + group.first);
                                    let row = dec.as_ptr().add(i * pairs);
                                    dot_pairs::<$n>(row, k0, k1, group.pairs.as_ptr(), a);
                                }
                            }};
                        }
                        match group.n {
                            8 => pass!(8),
                            4 => pass!(4),
                            2 => pass!(2),
                            _ => pass!(1),
                        }
                    }
                    k0 = k1;
                }
                for i in 0..chunk {
                    let r = first + done + i;
                    let ws = &w_scales[r * sb..(r + 1) * sb];
                    let rows_rest = &rest[i * rest_len..(i + 1) * rest_len];
                    for (t, out) in outs.iter_mut().enumerate() {
                        let a = acc[i * n_tokens + t];
                        out[done + i] = finish(a, rows_rest, ws, &tokens.all[t], &lanes[t], grouped);
                    }
                }
                done += chunk;
            }
        }
    }

    /// The pairs `k0..k1` of a decoded row against the `N` tokens of a group, added to the accumulators `acc[0..N]`,
    /// each with the order of [`dot_rows`].
    ///
    /// # Safety
    /// As [`dot_rows`]; `row` holds the pairs below `k1`, `tokens` their `N` token entries each, `acc` `N`
    /// accumulators.
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    unsafe fn dot_pairs<const N: usize>(
        row: *const DecodedPair,
        k0: usize,
        k1: usize,
        tokens: *const PairActs,
        acc: *mut __m512,
    ) {
        unsafe {
            let mut a: [__m512; N] = core::ptr::read(acc as *const [__m512; N]);
            let mut token = tokens.add(k0 * N);
            for k in k0..k1 {
                let d = &*row.add(k);
                let (trits, start, scales) = (d.trits, d.start, d.scales);
                for (n, acc) in a.iter_mut().enumerate() {
                    let x = &*token.add(n);
                    let av = _mm512_load_si512(x.acts.as_ptr() as *const _);
                    let p = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(start, av, trits));
                    *acc = _mm512_fmadd_ps(_mm512_mul_ps(scales, _mm512_load_ps(x.scales.as_ptr())), p, *acc);
                }
                token = token.add(N);
            }
            core::ptr::write(acc as *mut [__m512; N], a);
        }
    }

    /// The remaining activation blocks of a row for one token and the reduction of the two chains.
    ///
    /// # Safety
    /// As [`dot_rows`].
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    unsafe fn finish(
        acc: __m512,
        rest: &[DecodedBlock],
        w_scales: &[f32],
        token: &[u8],
        lanes: &Lanes,
        grouped: usize,
    ) -> f32 {
        unsafe {
            let mut chain =
                [_mm512_castps512_ps256(acc), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(acc)))];
            for (i, d) in rest.iter().enumerate() {
                let s = grouped + i;
                let av = _mm256_loadu_si256(token.as_ptr().add(s * ACT_BLOCK) as *const __m256i);
                let ab = _mm256_loadu_ps(lanes.scales.as_ptr().add(s * 8));
                let p = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(d.start, av, d.trits));
                let c = (s / 2) & 1;
                chain[c] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(w_scales[s / 2]), ab), p, chain[c]);
            }
            let mut l = [0.0f32; 8];
            _mm256_storeu_ps(l.as_mut_ptr(), _mm256_add_ps(chain[0], chain[1]));
            hsum8(&l)
        }
    }

    #[cfg(test)]
    pub(super) unsafe fn decode_for_test(bytes: &[u8; 64]) -> [[[u8; 32]; 5]; 2] {
        unsafe {
            let mut out = [[[0u8; 32]; 5]; 2];
            let narrow = decode(_mm256_loadu_si256(bytes.as_ptr() as *const __m256i), &tables());
            for (o, p) in out[0].iter_mut().zip(narrow) {
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, p);
            }
            // The wide decode of the 64 bytes; its lower half must equal the narrow decode of the first 32.
            let wide = decode512(_mm512_loadu_si512(bytes.as_ptr() as *const _), &tables512());
            for (p, w) in wide.into_iter().enumerate() {
                let mut b = [0u8; 64];
                _mm512_storeu_si512(b.as_mut_ptr() as *mut _, w);
                assert_eq!(b[..32], out[0][p], "plane {p}: 512-bit and 256-bit decode differ");
                out[1][p].copy_from_slice(&b[32..]);
            }
            out
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{ACT_BLOCK, BLOCK_BYTES_5, hsum8};
    use std::arch::x86_64::*;

    /// Decodes the 32 bytes of a 160-trit block into its five planes of weight codes `{0, 1, 2}` (trit + 1).
    ///
    /// `byte = L + 28 U` with `L = d0 + 3 d1 + 9 d2` and `U = d3 + 3 d4`; the divisions by 28, 3 and 9 are exact
    /// multiply-high operations for the byte range `0..=250` (checked exhaustively by the tests).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_planes(bytes: __m256i) -> [__m256i; 5] {
        let digits = |x: __m256i| -> [__m256i; 5] {
            let u = _mm256_mulhi_epu16(x, _mm256_set1_epi16(2341));
            let l = _mm256_sub_epi16(x, _mm256_mullo_epi16(u, _mm256_set1_epi16(28)));
            let l3 = _mm256_mulhi_epu16(l, _mm256_set1_epi16(21846));
            let d0 = _mm256_sub_epi16(l, _mm256_mullo_epi16(l3, _mm256_set1_epi16(3)));
            let d2 = _mm256_mulhi_epu16(l, _mm256_set1_epi16(7282));
            let d1 = _mm256_sub_epi16(l3, _mm256_mullo_epi16(d2, _mm256_set1_epi16(3)));
            let d4 = _mm256_mulhi_epu16(u, _mm256_set1_epi16(21846));
            let d3 = _mm256_sub_epi16(u, _mm256_mullo_epi16(d4, _mm256_set1_epi16(3)));
            [d0, d1, d2, d3, d4]
        };
        let lo = digits(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(bytes)));
        let hi = digits(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(bytes)));
        let pack = |a: __m256i, b: __m256i| {
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b))
        };
        [
            pack(lo[0], hi[0]),
            pack(lo[1], hi[1]),
            pack(lo[2], hi[2]),
            pack(lo[3], hi[3]),
            pack(lo[4], hi[4]),
        ]
    }

    /// AVX2 + FMA implementation of [`super::dot_row_scalar`] (same floating-point order).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_row(
        row: &[u8],
        w_scales: &[f32],
        acts: &[i8],
        sums: &[i32],
        a_scales: &[f32],
        cols: usize,
    ) -> f32 {
        unsafe {
            let n_sub = cols / ACT_BLOCK;
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_ps(); 2];
            let mut s = 0usize;
            let mut block = 0usize;
            while s < n_sub {
                let bytes =
                    _mm256_loadu_si256(row.as_ptr().add(block * BLOCK_BYTES_5) as *const __m256i);
                let planes = decode_planes(bytes);
                for plane in planes.iter().take((n_sub - s).min(5)) {
                    let a = _mm256_loadu_si256(acts.as_ptr().add(s * ACT_BLOCK) as *const __m256i);
                    let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(*plane, a), ones);
                    let asum = _mm256_loadu_si256(sums.as_ptr().add(s * 8) as *const __m256i);
                    let p = _mm256_cvtepi32_ps(_mm256_sub_epi32(prod, asum));
                    let d = _mm256_set1_ps(w_scales[s / 2] * a_scales[s]);
                    let chain = (s / 2) & 1;
                    acc[chain] = _mm256_fmadd_ps(d, p, acc[chain]);
                    s += 1;
                }
                block += 1;
            }
            let mut l = [0.0f32; 8];
            _mm256_storeu_ps(l.as_mut_ptr(), _mm256_add_ps(acc[0], acc[1]));
            hsum8(&l)
        }
    }

    #[cfg(test)]
    pub(super) unsafe fn decode_for_test(bytes: &[u8; 32]) -> [[u8; 32]; 5] {
        unsafe {
            let planes = decode_planes(_mm256_loadu_si256(bytes.as_ptr() as *const __m256i));
            let mut out = [[0u8; 32]; 5];
            for (o, p) in out.iter_mut().zip(planes) {
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, p);
            }
            out
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{ACT_BLOCK, BLOCK_BYTES_5, hsum8};
    use core::arch::aarch64::*;

    /// Start value of every dot product: the bits of `1.5 * 2^23`. A lane sum `p` (at most `4 * 128` in magnitude)
    /// added to it in the integer domain gives the bits of the `f32` value `1.5 * 2^23 + p`, so subtracting
    /// `1.5 * 2^23` yields `p` exactly. This replaces the integer-to-float conversion, which issues at half the rate
    /// of an addition, and lets the start value come from memory instead of a vector register.
    pub(super) const MAGIC: i32 = 0x4B40_0000;
    const MAGIC_F: f32 = 12_582_912.0;

    /// Trit (`digit - 1`) of the digits `L % 3`, `(L / 3) % 3` and `L / 9` of the low part `L = d0 + 3 d1 + 9 d2`
    /// (`0..=26`, padded to 32 entries for `tbl` with two registers).
    const fn low_table(digit: u32) -> [i8; 32] {
        let mut t = [0i8; 32];
        let mut l = 0;
        while l < 27 {
            t[l as usize] = ((l / [1, 3, 9][digit as usize]) % 3) as i8 - 1;
            l += 1;
        }
        t
    }
    /// Trit of the digits `U % 3` and `U / 3` of the high part `U = d3 + 3 d4` (`0..=8`).
    const fn high_table(digit: u32) -> [i8; 16] {
        let mut t = [0i8; 16];
        let mut u = 0;
        while u < 9 {
            t[u as usize] = ((u / [1, 3][digit as usize]) % 3) as i8 - 1;
            u += 1;
        }
        t
    }
    static T0: [i8; 32] = low_table(0);
    static T1: [i8; 32] = low_table(1);
    static T2: [i8; 32] = low_table(2);
    static T3: [i8; 16] = high_table(0);
    static T4: [i8; 16] = high_table(1);
    /// `28 U`, so that `L = byte - 28 U` needs no multiply.
    static T28: [u8; 16] = [0, 28, 56, 84, 112, 140, 168, 196, 224, 0, 0, 0, 0, 0, 0, 0];

    /// Lookup tables of the decode, loaded once per row.
    struct Tables {
        t0: int8x16x2_t,
        t1: int8x16x2_t,
        t2: int8x16x2_t,
        t3: int8x16_t,
        t4: int8x16_t,
        t28: uint8x16_t,
    }

    #[inline(always)]
    unsafe fn tables() -> Tables {
        unsafe {
            Tables {
                t0: vld1q_s8_x2(T0.as_ptr()),
                t1: vld1q_s8_x2(T1.as_ptr()),
                t2: vld1q_s8_x2(T2.as_ptr()),
                t3: vld1q_s8(T3.as_ptr()),
                t4: vld1q_s8(T4.as_ptr()),
                t28: vld1q_u8(T28.as_ptr()),
            }
        }
    }

    /// The parts `(L, U)` of 16 bytes, `byte = L + 28 U`. `U = (byte * 147) >> 12` is exact for every valid byte
    /// (low part at most 26, checked exhaustively by the tests): the high bytes of the 16-bit products are taken
    /// with `uzp2`, and `28 U` comes from a table.
    #[inline(always)]
    unsafe fn parts(b: uint8x16_t, t: &Tables) -> [uint8x16_t; 2] {
        unsafe {
            let lo = vmull_u8(vget_low_u8(b), vdup_n_u8(147));
            let hi = vmull_high_u8(b, vdupq_n_u8(147));
            let u = vshrq_n_u8::<4>(vuzp2q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi)));
            [vsubq_u8(b, vqtbl1q_u8(t.t28, u)), u]
        }
    }

    /// The trits `{-1, 0, 1}` of plane `P`.
    #[inline(always)]
    unsafe fn plane<const P: usize>(x: &[uint8x16_t; 2], t: &Tables) -> int8x16_t {
        unsafe {
            match P {
                0 => vqtbl2q_s8(t.t0, x[0]),
                1 => vqtbl2q_s8(t.t1, x[0]),
                2 => vqtbl2q_s8(t.t2, x[0]),
                3 => vqtbl1q_s8(t.t3, x[1]),
                _ => vqtbl1q_s8(t.t4, x[1]),
            }
        }
    }

    /// Decodes 16 bytes into the trits of the five planes.
    #[inline(always)]
    unsafe fn decode16(b: uint8x16_t, t: &Tables) -> [int8x16_t; 5] {
        unsafe {
            let x = parts(b, t);
            [
                plane::<0>(&x, t),
                plane::<1>(&x, t),
                plane::<2>(&x, t),
                plane::<3>(&x, t),
                plane::<4>(&x, t),
            ]
        }
    }

    /// NEON implementation of [`super::dot_row_scalar`] with the same floating-point order: `vdotq_s32` gives the
    /// eight lane sums of four products directly (lanes 0..3 from the first 16 values of a block, 4..7 from the
    /// second), and each lane takes one fused multiply-add into its chain. `starts` holds [`MAGIC`] once per four
    /// activations.
    ///
    /// The main loop takes 20 activation blocks (four 160-trit blocks) per step, so that the chain of every block
    /// and the lane of its scale product are known at compile time, computes the 20 products
    /// `w_scale[s / 2] * a_scale[s]` four per vector multiply, and decodes the next half block while the current
    /// one is multiplied (the kernel is limited by the latency of the decode, not by memory).
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_row(
        row: &[u8],
        w_scales: &[f32],
        acts: &[i8],
        starts: &[i32],
        a_scales: &[f32],
        cols: usize,
    ) -> f32 {
        unsafe {
            let t = tables();
            let n_sub = cols / ACT_BLOCK;
            let ap = acts.as_ptr();
            let ip = starts.as_ptr();
            let asc = a_scales.as_ptr();
            let wsp = w_scales.as_ptr();
            let magic = vdupq_n_f32(MAGIC_F);
            // acc[chain][half]: lanes 0..3 and 4..7 of each of the two chains.
            let mut acc = [[vdupq_n_f32(0.0); 2]; 2];
            let mut s = 0usize;
            while s + 20 <= n_sub {
                let base = row.as_ptr().add(s / 5 * BLOCK_BYTES_5);
                let w0 = vld1q_f32(wsp.add(s / 2));
                let w1 = vld1q_f32(wsp.add(s / 2 + 4));
                let w2 = vld1_f32(wsp.add(s / 2 + 8));
                let w2 = vcombine_f32(w2, w2);
                // d[k] lane j = w_scale[(s + 4k + j) / 2] * a_scale[s + 4k + j].
                let d = [
                    vmulq_f32(vzip1q_f32(w0, w0), vld1q_f32(asc.add(s))),
                    vmulq_f32(vzip2q_f32(w0, w0), vld1q_f32(asc.add(s + 4))),
                    vmulq_f32(vzip1q_f32(w1, w1), vld1q_f32(asc.add(s + 8))),
                    vmulq_f32(vzip2q_f32(w1, w1), vld1q_f32(asc.add(s + 12))),
                    vmulq_f32(vzip1q_f32(w2, w2), vld1q_f32(asc.add(s + 16))),
                ];
                let x = |b: usize, h: usize| parts(vld1q_u8(base.add(b * BLOCK_BYTES_5 + 16 * h)), &t);
                // Activation block `s + $i` (plane `$p` of its 160-trit block), half `$h`.
                macro_rules! sub {
                    ($i:expr, $p:literal, $h:literal, $x:ident) => {{
                        const I: usize = $i;
                        let raw = vdotq_s32(
                            vld1q_s32(ip.add((s + I) * 8 + 4 * $h)),
                            plane::<$p>(&$x, &t),
                            vld1q_s8(ap.add((s + I) * ACT_BLOCK + 16 * $h)),
                        );
                        let prod = vsubq_f32(vreinterpretq_f32_s32(raw), magic);
                        let c = &mut acc[(I / 2) & 1][$h];
                        *c = vfmaq_laneq_f32::<{ (I % 4) as i32 }>(*c, prod, d[I / 4]);
                    }};
                }
                macro_rules! half {
                    ($b:literal, $h:literal, $x:ident) => {{
                        sub!(5 * $b, 0, $h, $x);
                        sub!(5 * $b + 1, 1, $h, $x);
                        sub!(5 * $b + 2, 2, $h, $x);
                        sub!(5 * $b + 3, 3, $h, $x);
                        sub!(5 * $b + 4, 4, $h, $x);
                    }};
                }
                let x0 = x(0, 0);
                let x1 = x(0, 1);
                half!(0, 0, x0);
                let x2 = x(1, 0);
                half!(0, 1, x1);
                let x3 = x(1, 1);
                half!(1, 0, x2);
                let x4 = x(2, 0);
                half!(1, 1, x3);
                let x5 = x(2, 1);
                half!(2, 0, x4);
                let x6 = x(3, 0);
                half!(2, 1, x5);
                let x7 = x(3, 1);
                half!(3, 0, x6);
                half!(3, 1, x7);
                s += 20;
            }
            // The remaining (at most 19) activation blocks, with the chain chosen at run time.
            let zero = vdupq_n_s32(0);
            let mut block = s / 5;
            while s < n_sub {
                let base = row.as_ptr().add(block * BLOCK_BYTES_5);
                let lo = decode16(vld1q_u8(base), &t);
                let hi = decode16(vld1q_u8(base.add(16)), &t);
                for p in 0..(n_sub - s).min(5) {
                    let a = ap.add(s * ACT_BLOCK);
                    let p_lo = vcvtq_f32_s32(vdotq_s32(zero, lo[p], vld1q_s8(a)));
                    let p_hi = vcvtq_f32_s32(vdotq_s32(zero, hi[p], vld1q_s8(a.add(16))));
                    let d = vdupq_n_f32(*w_scales.get_unchecked(s / 2) * *a_scales.get_unchecked(s));
                    let c = &mut acc[(s / 2) & 1];
                    c[0] = vfmaq_f32(c[0], p_lo, d);
                    c[1] = vfmaq_f32(c[1], p_hi, d);
                    s += 1;
                }
                block += 1;
            }
            let mut l = [0.0f32; 8];
            vst1q_f32(l.as_mut_ptr(), vaddq_f32(acc[0][0], acc[1][0]));
            vst1q_f32(l.as_mut_ptr().add(4), vaddq_f32(acc[0][1], acc[1][1]));
            hsum8(&l)
        }
    }

    /// Rows that are decoded together and multiplied with every group of tokens.
    const CHUNK_ROWS: usize = 8;
    /// Tokens per pass: four accumulator registers each (more of them spill).
    const TOKENS: usize = 2;

    /// The rows from `first` of a batched job: `outs[t]` receives them for token `t`. A chunk of rows is decoded once
    /// into its trits, in activation-block order, and then multiplied with every group of tokens, whose activations stay
    /// in the cache while they run over the rows of the chunk.
    ///
    /// # Safety
    /// As [`dot_row`]; every `outs[t]` has the same length and the rows exist.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn batch_rows(
        packed: &[u8],
        w_scales: &[f32],
        acts: &[i8],
        a_scales: &[f32],
        cols: usize,
        first: usize,
        outs: &mut [&mut [f32]],
    ) {
        unsafe {
            let rb = super::row_bytes(cols);
            let sb = cols / super::SCALE_BLOCK;
            let n_sub = cols / ACT_BLOCK;
            let t = tables();
            // Whole 160-trit blocks: the planes beyond the last activation block are decoded but not read.
            let stride = n_sub.div_ceil(5) * 5 * ACT_BLOCK;
            let mut trits = vec![0i8; CHUNK_ROWS * stride];
            let n_rows = outs[0].len();
            let mut done = 0;
            while done < n_rows {
                let chunk = CHUNK_ROWS.min(n_rows - done);
                for i in 0..chunk {
                    let r = first + done + i;
                    let row = &packed[r * rb..(r + 1) * rb];
                    let dst = trits.as_mut_ptr().add(i * stride);
                    for block in 0..n_sub.div_ceil(5) {
                        let src = row.as_ptr().add(block * BLOCK_BYTES_5);
                        for h in 0..2 {
                            let planes = decode16(vld1q_u8(src.add(16 * h)), &t);
                            for (p, plane) in planes.into_iter().enumerate() {
                                vst1q_s8(dst.add((block * 5 + p) * ACT_BLOCK + 16 * h), plane);
                            }
                        }
                    }
                }
                let mut k = 0;
                while k < outs.len() {
                    macro_rules! pass {
                        ($n:literal) => {{
                            for i in 0..chunk {
                                let r = first + done + i;
                                let ws = &w_scales[r * sb..(r + 1) * sb];
                                let row = &trits[i * stride..(i + 1) * stride];
                                let sums = dot_decoded::<$n>(row, ws, acts, a_scales, k, cols);
                                for (j, v) in sums.into_iter().enumerate() {
                                    outs[k + j][done + i] = v;
                                }
                            }
                            k += $n;
                        }};
                    }
                    match outs.len() - k {
                        n if n >= TOKENS => pass!(2),
                        _ => pass!(1),
                    }
                }
                done += chunk;
            }
        }
    }

    /// The decoded row against the `N` tokens from `first_token`, with the lane sums, chains and reduction of
    /// [`dot_row`].
    ///
    /// # Safety
    /// As [`dot_row`]; `trits` holds the `cols` decoded weights of a row in activation-block order.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_decoded<const N: usize>(
        trits: &[i8],
        w_scales: &[f32],
        acts: &[i8],
        a_scales: &[f32],
        first_token: usize,
        cols: usize,
    ) -> [f32; N] {
        unsafe {
            let n_sub = cols / ACT_BLOCK;
            let magic_i = vdupq_n_s32(MAGIC);
            let magic = vdupq_n_f32(MAGIC_F);
            let ap: [*const i8; N] = core::array::from_fn(|n| acts.as_ptr().add((first_token + n) * cols));
            let sp: [*const f32; N] = core::array::from_fn(|n| a_scales.as_ptr().add((first_token + n) * n_sub));
            // acc[token][chain][half]
            let mut acc = [[[vdupq_n_f32(0.0); 2]; 2]; N];
            let mut s = 0usize;
            // Four activation blocks per step (two scale blocks): the first two go to chain 0, the others to chain 1.
            while s + 4 <= n_sub {
                let w2 = vld1_f32(w_scales.as_ptr().add(s / 2));
                let w4 = vcombine_f32(vdup_lane_f32::<0>(w2), vdup_lane_f32::<1>(w2));
                // d[n] lane i = w_scale[(s + i) / 2] * a_scale[s + i] of token n.
                let d: [float32x4_t; N] = core::array::from_fn(|n| vmulq_f32(w4, vld1q_f32(sp[n].add(s))));
                macro_rules! block {
                    ($i:literal) => {{
                        for h in 0..2 {
                            let at = (s + $i) * ACT_BLOCK + 16 * h;
                            let w = vld1q_s8(trits.as_ptr().add(at));
                            for n in 0..N {
                                let raw = vdotq_s32(magic_i, w, vld1q_s8(ap[n].add(at)));
                                let prod = vsubq_f32(vreinterpretq_f32_s32(raw), magic);
                                let c = &mut acc[n][$i / 2][h];
                                *c = vfmaq_laneq_f32::<$i>(*c, prod, d[n]);
                            }
                        }
                    }};
                }
                block!(0);
                block!(1);
                block!(2);
                block!(3);
                s += 4;
            }
            while s < n_sub {
                let c = (s / 2) & 1;
                for h in 0..2 {
                    let at = s * ACT_BLOCK + 16 * h;
                    let w = vld1q_s8(trits.as_ptr().add(at));
                    for n in 0..N {
                        let raw = vdotq_s32(magic_i, w, vld1q_s8(ap[n].add(at)));
                        let prod = vsubq_f32(vreinterpretq_f32_s32(raw), magic);
                        let d = vdupq_n_f32(*w_scales.get_unchecked(s / 2) * *sp[n].add(s));
                        acc[n][c][h] = vfmaq_f32(acc[n][c][h], prod, d);
                    }
                }
                s += 1;
            }
            core::array::from_fn(|n| {
                let mut l = [0.0f32; 8];
                vst1q_f32(l.as_mut_ptr(), vaddq_f32(acc[n][0][0], acc[n][1][0]));
                vst1q_f32(l.as_mut_ptr().add(4), vaddq_f32(acc[n][0][1], acc[n][1][1]));
                hsum8(&l)
            })
        }
    }

    #[cfg(test)]
    pub(super) unsafe fn decode_for_test(bytes: &[u8; 32]) -> [[i8; 32]; 5] {
        unsafe {
            let t = tables();
            let lo = decode16(vld1q_u8(bytes.as_ptr()), &t);
            let hi = decode16(vld1q_u8(bytes.as_ptr().add(16)), &t);
            let mut out = [[0i8; 32]; 5];
            for p in 0..5 {
                vst1q_s8(out[p].as_mut_ptr(), lo[p]);
                vst1q_s8(out[p].as_mut_ptr().add(16), hi[p]);
            }
            out
        }
    }
}

#[cfg(target_arch = "riscv64")]
mod rvv {
    use super::{ACT_BLOCK, BLOCK_BYTES_5, hsum8};
    use crate::lut::{MAP_012, MAP_34};

    const fn make_012_lut(plane: usize) -> [i8; 32] {
        let mut t = [0i8; 32];
        let mut s = 0;
        while s < 32 {
            t[s] = match plane {
                0 => MAP_012[s].0,
                1 => MAP_012[s].1,
                _ => MAP_012[s].2,
            };
            s += 1;
        }
        t
    }

    const fn make_34_lut(plane: usize) -> [i8; 32] {
        let mut t = [0i8; 32];
        let mut s = 0;
        while s < 16 {
            t[s] = if plane == 3 { MAP_34[s].0 } else { MAP_34[s].1 };
            s += 1;
        }
        t
    }

    static T0_LUT: [i8; 32] = make_012_lut(0);
    static T1_LUT: [i8; 32] = make_012_lut(1);
    static T2_LUT: [i8; 32] = make_012_lut(2);
    static T3_LUT: [i8; 32] = make_34_lut(3);
    static T4_LUT: [i8; 32] = make_34_lut(4);

    /// Decodes a 32-byte velurex block into 5 planes of 32 trits using RVV 1.0 (`VLEN >= 128`).
    ///
    /// # Safety
    /// - The CPU must support RVV 1.0 (`VLEN >= 128`).
    /// - `src` must be valid for 32 bytes; `dst` must be valid for 5 `[i8; 32]` planes.
    #[inline(never)]
    unsafe fn decode_block_5planes_rvv(src: *const u8, dst: *mut [i8; 32]) {
        let avl32: usize = 32;
        let c28: usize = 28;
        let m8 = if crate::simd::rvv::vlenb() >= 32 { "m1" } else { "m2" };

        unsafe {
            let d0 = dst;
            let d1 = dst.add(1);
            let d2 = dst.add(2);
            let d3 = dst.add(3);
            let d4 = dst.add(4);
            macro_rules! run_decode {
                ($lmul:literal) => {
                    core::arch::asm!(
                        ".option push",
                        ".option arch, +v",
                        concat!("vsetvli zero, {avl32}, e8, ", $lmul, ", ta, ma"),
                        "vle8.v v0, ({src})",
                        "vsrl.vi v2, v0, 2",
                        "vsrl.vi v6, v0, 5",
                        "vadd.vv v2, v2, v6",
                        "vadd.vi v2, v2, 1",
                        "vsrl.vi v2, v2, 3",
                        "vmv.v.v v4, v0",
                        "vnmsac.vx v4, {c28}, v2",
                        "vle8.v v8, ({t0})",
                        "vrgather.vv v10, v8, v4",
                        "vse8.v v10, ({d0})",
                        "vle8.v v8, ({t1})",
                        "vrgather.vv v10, v8, v4",
                        "vse8.v v10, ({d1})",
                        "vle8.v v8, ({t2})",
                        "vrgather.vv v10, v8, v4",
                        "vse8.v v10, ({d2})",
                        "vle8.v v8, ({t3})",
                        "vrgather.vv v10, v8, v2",
                        "vse8.v v10, ({d3})",
                        "vle8.v v8, ({t4})",
                        "vrgather.vv v10, v8, v2",
                        "vse8.v v10, ({d4})",
                        ".option pop",
                        avl32 = in(reg) avl32,
                        c28 = in(reg) c28,
                        src = in(reg) src,
                        t0 = in(reg) T0_LUT.as_ptr(),
                        t1 = in(reg) T1_LUT.as_ptr(),
                        t2 = in(reg) T2_LUT.as_ptr(),
                        t3 = in(reg) T3_LUT.as_ptr(),
                        t4 = in(reg) T4_LUT.as_ptr(),
                        d0 = in(reg) d0,
                        d1 = in(reg) d1,
                        d2 = in(reg) d2,
                        d3 = in(reg) d3,
                        d4 = in(reg) d4,
                        options(nostack)
                    )
                };
            }
            if m8 == "m1" {
                run_decode!("m1");
            } else {
                run_decode!("m2");
            }
        }
    }

    /// Multiplies 32 `i8` trits with 32 `i8` activations, reduces in groups of 4 to 8 `i32`s,
    /// and accumulates `acc[j] = fma(d, sum[j] as f32, acc[j])` in RVV 1.0.
    ///
    /// # Safety
    /// The CPU must support RVV 1.0 (`VLEN >= 128`). `plane` and `act` must be valid for 32 bytes.
    #[inline(always)]
    unsafe fn dot_plane_into_acc(plane: *const i8, act: *const i8, d: f32, acc: &mut [f32; 8]) {
        let avl32: usize = 32;
        let avl16: usize = 16;
        let avl8: usize = 8;
        let c32: usize = 32;
        unsafe {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "vle8.v v0, ({pp})",
                "vle8.v v2, ({ap})",
                "vwmul.vv v4, v0, v2",
                "vsetvli zero, {avl16}, e32, m4, ta, ma",
                "vsll.vi v8, v4, 16",
                "vsra.vi v8, v8, 16",
                "vsra.vi v12, v4, 16",
                "vadd.vv v8, v8, v12",
                "vsetvli zero, {avl8}, e64, m4, ta, ma",
                "vsrl.vx v12, v8, {c32}",
                "vadd.vv v8, v8, v12",
                "vsetvli zero, {avl8}, e32, m2, ta, ma",
                "vnsra.wi v12, v8, 0",
                "vfcvt.f.x.v v12, v12",
                "vle32.v v16, ({accp})",
                "vfmacc.vf v16, {d}, v12",
                "vse32.v v16, ({accp})",
                ".option pop",
                avl32 = in(reg) avl32,
                avl16 = in(reg) avl16,
                avl8 = in(reg) avl8,
                c32 = in(reg) c32,
                pp = in(reg) plane,
                ap = in(reg) act,
                accp = in(reg) acc.as_mut_ptr(),
                d = in(freg) d,
                options(nostack)
            );
        }
    }

    pub unsafe fn dot_row(
        row: &[u8],
        w_scales: &[f32],
        acts: &[i8],
        a_scales: &[f32],
        cols: usize,
    ) -> f32 {
        let mut acc = [[0.0f32; 8]; 2];
        let n_blocks = cols / ACT_BLOCK;
        let iters = n_blocks / 10;
        let mut s = iters * 10;
        let mut b = iters * 2;

        if iters > 0 {
            let avl32: usize = 32;
            let avl16: usize = 16;
            let avl8: usize = 8;
            let c28: usize = 28;
            let c32: usize = 32;
            let acc_a = iters & 1;
            let acc_b = acc_a ^ 1;
            macro_rules! run_dot_row {
                ($m8:literal, $m32_16:literal, $m64_8:literal, $m32_8:literal) => {{
                    macro_rules! decode_block_asm {
                        () => {
                            concat!(
                                "vsetvli zero, {avl32}, e8, ", $m8, ", ta, ma\n",
                                "vle8.v v0, ({wp})\n",
                                "addi {wp}, {wp}, 32\n",
                                "vsrl.vi v28, v0, 2\n",
                                "vsrl.vi v4, v0, 5\n",
                                "vadd.vv v28, v28, v4\n",
                                "vadd.vi v28, v28, 1\n",
                                "vsrl.vi v28, v28, 3\n",
                                "vmv.v.v v30, v0\n",
                                "vnmsac.vx v30, {c28}, v28\n",
                            )
                        };
                    }
                    macro_rules! dot_plane_asm {
                        ($lut:tt, $idx_reg:tt, $acc:tt, $as_off:literal) => {
                            concat!(
                                "flw {da}, ", $as_off, "({asp})\n",
                                "fmul.s {d}, {dw}, {da}\n",
                                "vsetvli zero, {avl32}, e8, ", $m8, ", ta, ma\n",
                                "vle8.v v0, ({", $lut, "})\n",
                                "vle8.v v2, ({ap})\n",
                                "addi {ap}, {ap}, 32\n",
                                "vrgather.vv v4, v0, ", $idx_reg, "\n",
                                "vwmul.vv v8, v4, v2\n",
                                "vsetvli zero, {avl16}, e32, ", $m32_16, ", ta, ma\n",
                                "vsll.vi v12, v8, 16\n",
                                "vsra.vi v12, v12, 16\n",
                                "vsra.vi v16, v8, 16\n",
                                "vadd.vv v12, v12, v16\n",
                                "vsetvli zero, {avl8}, e64, ", $m64_8, ", ta, ma\n",
                                "vsrl.vx v16, v12, {c32}\n",
                                "vadd.vv v12, v12, v16\n",
                                "vsetvli zero, {avl8}, e32, ", $m32_8, ", ta, ma\n",
                                "vnsra.wi v16, v12, 0\n",
                                "vfcvt.f.x.v v16, v16\n",
                                "vfmacc.vf ", $acc, ", {d}, v16\n",
                            )
                        };
                    }
                    unsafe {
                        core::arch::asm!(
                            ".option push",
                            ".option arch, +v",
                            concat!("vsetvli zero, {avl8}, e32, ", $m32_8, ", ta, ma"),
                            "vmv.v.i v24, 0",
                            "vmv.v.i v26, 0",
                            "1:",
                            decode_block_asm!(),
                            "flw {dw}, 0({wsp})",
                            dot_plane_asm!("t0", "v30", "v24", "0"),
                            dot_plane_asm!("t1", "v30", "v24", "4"),
                            "flw {dw}, 4({wsp})",
                            dot_plane_asm!("t2", "v30", "v26", "8"),
                            dot_plane_asm!("t3", "v28", "v26", "12"),
                            "flw {dw}, 8({wsp})",
                            dot_plane_asm!("t4", "v28", "v24", "16"),
                            decode_block_asm!(),
                            dot_plane_asm!("t0", "v30", "v24", "20"),
                            "flw {dw}, 12({wsp})",
                            dot_plane_asm!("t1", "v30", "v26", "24"),
                            dot_plane_asm!("t2", "v30", "v26", "28"),
                            "flw {dw}, 16({wsp})",
                            dot_plane_asm!("t3", "v28", "v24", "32"),
                            dot_plane_asm!("t4", "v28", "v24", "36"),
                            "vmv.v.v v2, v24",
                            "vmv.v.v v24, v26",
                            "vmv.v.v v26, v2",
                            "addi {wsp}, {wsp}, 20",
                            "addi {asp}, {asp}, 40",
                            "addi {iters}, {iters}, -1",
                            "bnez {iters}, 1b",
                            "vse32.v v24, ({acc0_p})",
                            "vse32.v v26, ({acc1_p})",
                            ".option pop",
                            avl32 = in(reg) avl32,
                            avl16 = in(reg) avl16,
                            avl8 = in(reg) avl8,
                            c28 = in(reg) c28,
                            c32 = in(reg) c32,
                            wp = inout(reg) row.as_ptr() => _,
                            ap = inout(reg) acts.as_ptr() => _,
                            wsp = inout(reg) w_scales.as_ptr() => _,
                            asp = inout(reg) a_scales.as_ptr() => _,
                            iters = inout(reg) iters => _,
                            t0 = in(reg) T0_LUT.as_ptr(),
                            t1 = in(reg) T1_LUT.as_ptr(),
                            t2 = in(reg) T2_LUT.as_ptr(),
                            t3 = in(reg) T3_LUT.as_ptr(),
                            t4 = in(reg) T4_LUT.as_ptr(),
                            acc0_p = in(reg) acc[acc_a].as_mut_ptr(),
                            acc1_p = in(reg) acc[acc_b].as_mut_ptr(),
                            dw = out(freg) _,
                            da = out(freg) _,
                            d = out(freg) _,
                            options(nostack)
                        );
                    }
                }};
            }
            if crate::simd::rvv::vlenb() >= 32 {
                macro_rules! decode_block_m1 {
                    () => {
                        concat!(
                            "vsetvli zero, {avl32}, e8, m1, ta, ma\n",
                            "vle8.v v0, ({wp})\n",
                            "addi {wp}, {wp}, 32\n",
                            "vsrl.vi v28, v0, 2\n",
                            "vsrl.vi v4, v0, 5\n",
                            "vadd.vv v28, v28, v4\n",
                            "vadd.vi v28, v28, 1\n",
                            "vsrl.vi v28, v28, 3\n",
                            "vmv.v.v v30, v0\n",
                            "vnmsac.vx v30, {c28}, v28\n",
                        )
                    };
                }
                macro_rules! dot_plane_m1 {
                    ($lut_reg:tt, $idx_reg:tt, $acc:tt, $as_off:literal) => {
                        concat!(
                            "flw {da}, ", $as_off, "({asp})\n",
                            "fmul.s {d}, {dw}, {da}\n",
                            "vsetvli zero, {avl32}, e8, m1, ta, ma\n",
                            "vle8.v v2, ({ap})\n",
                            "addi {ap}, {ap}, 32\n",
                            "vrgather.vv v4, ", $lut_reg, ", ", $idx_reg, "\n",
                            "vwmul.vv v8, v4, v2\n",
                            "vsetvli zero, {avl16}, e32, m2, ta, ma\n",
                            "vsll.vi v12, v8, 16\n",
                            "vsra.vi v12, v12, 16\n",
                            "vsra.vi v16, v8, 16\n",
                            "vadd.vv v12, v12, v16\n",
                            "vsetvli zero, {avl8}, e64, m2, ta, ma\n",
                            "vsrl.vx v16, v12, {c32}\n",
                            "vadd.vv v12, v12, v16\n",
                            "vsetvli zero, {avl8}, e32, m1, ta, ma\n",
                            "vnsra.wi v16, v12, 0\n",
                            "vfcvt.f.x.v v16, v16\n",
                            "vfmacc.vf ", $acc, ", {d}, v16\n",
                        )
                    };
                }
                unsafe {
                    core::arch::asm!(
                        ".option push",
                        ".option arch, +v",
                        "vsetvli zero, {avl32}, e8, m1, ta, ma",
                        "vle8.v v18, ({t0})",
                        "vle8.v v19, ({t1})",
                        "vle8.v v20, ({t2})",
                        "vle8.v v21, ({t3})",
                        "vle8.v v22, ({t4})",
                        "vsetvli zero, {avl8}, e32, m1, ta, ma",
                        "vmv.v.i v24, 0",
                        "vmv.v.i v26, 0",
                        "1:",
                        decode_block_m1!(),
                        "flw {dw}, 0({wsp})",
                        dot_plane_m1!("v18", "v30", "v24", "0"),
                        dot_plane_m1!("v19", "v30", "v24", "4"),
                        "flw {dw}, 4({wsp})",
                        dot_plane_m1!("v20", "v30", "v26", "8"),
                        dot_plane_m1!("v21", "v28", "v26", "12"),
                        "flw {dw}, 8({wsp})",
                        dot_plane_m1!("v22", "v28", "v24", "16"),
                        decode_block_m1!(),
                        dot_plane_m1!("v18", "v30", "v24", "20"),
                        "flw {dw}, 12({wsp})",
                        dot_plane_m1!("v19", "v30", "v26", "24"),
                        dot_plane_m1!("v20", "v30", "v26", "28"),
                        "flw {dw}, 16({wsp})",
                        dot_plane_m1!("v21", "v28", "v24", "32"),
                        dot_plane_m1!("v22", "v28", "v24", "36"),
                        "vmv.v.v v2, v24",
                        "vmv.v.v v24, v26",
                        "vmv.v.v v26, v2",
                        "addi {wsp}, {wsp}, 20",
                        "addi {asp}, {asp}, 40",
                        "addi {iters}, {iters}, -1",
                        "bnez {iters}, 1b",
                        "vse32.v v24, ({acc0_p})",
                        "vse32.v v26, ({acc1_p})",
                        ".option pop",
                        avl32 = in(reg) avl32,
                        avl16 = in(reg) avl16,
                        avl8 = in(reg) avl8,
                        c28 = in(reg) c28,
                        c32 = in(reg) c32,
                        wp = inout(reg) row.as_ptr() => _,
                        ap = inout(reg) acts.as_ptr() => _,
                        wsp = inout(reg) w_scales.as_ptr() => _,
                        asp = inout(reg) a_scales.as_ptr() => _,
                        iters = inout(reg) iters => _,
                        t0 = in(reg) T0_LUT.as_ptr(),
                        t1 = in(reg) T1_LUT.as_ptr(),
                        t2 = in(reg) T2_LUT.as_ptr(),
                        t3 = in(reg) T3_LUT.as_ptr(),
                        t4 = in(reg) T4_LUT.as_ptr(),
                        acc0_p = in(reg) acc[acc_a].as_mut_ptr(),
                        acc1_p = in(reg) acc[acc_b].as_mut_ptr(),
                        dw = out(freg) _,
                        da = out(freg) _,
                        d = out(freg) _,
                        options(nostack)
                    );
                }
            } else {
                run_dot_row!("m2", "m4", "m4", "m2");
            }
        }

        let mut planes = [[0i8; 32]; 5];
        while s < n_blocks {
            unsafe {
                decode_block_5planes_rvv(
                    row.as_ptr().add(b * BLOCK_BYTES_5),
                    planes.as_mut_ptr(),
                );
            }
            let end_s = (s + 5).min(n_blocks);
            for (p, t) in planes.iter().take(end_s - s).enumerate() {
                let idx = s + p;
                let d = unsafe { *w_scales.get_unchecked(idx / 2) * *a_scales.get_unchecked(idx) };
                unsafe {
                    dot_plane_into_acc(
                        t.as_ptr(),
                        acts.as_ptr().add(idx * ACT_BLOCK),
                        d,
                        &mut acc[(idx / 2) & 1],
                    );
                }
            }
            s += 5;
            b += 1;
        }
        let mut l = [0.0f32; 8];
        for j in 0..8 {
            l[j] = acc[0][j] + acc[1][j];
        }
        hsum8(&l)
    }

    /// Evaluates two rows simultaneously for `VLEN >= 256`, sharing `acts` and `a_scales` loads
    /// and interleaving independent `vrgather`/`vwmul`/`vfmacc` instructions.
    ///
    /// # Safety
    /// The CPU must support RVV 1.0 with `vlenb() >= 32` (`VLEN >= 256`).
    pub unsafe fn dot_2rows(
        row0: &[u8],
        w_scales0: &[f32],
        row1: &[u8],
        w_scales1: &[f32],
        acts: &[i8],
        a_scales: &[f32],
        cols: usize,
    ) -> (f32, f32) {
        let mut acc = [[0.0f32; 8]; 4]; // [r0_a0, r0_a1, r1_a0, r1_a1]
        let n_blocks = cols / ACT_BLOCK;
        let iters = n_blocks / 10;
        let mut s = iters * 10;
        let mut b = iters * 2;

        if iters > 0 {
            let avl32: usize = 32;
            let avl16: usize = 16;
            let avl8: usize = 8;
            let c28: usize = 28;
            let c32: usize = 32;
            let acc_a = iters & 1;
            let acc_b = acc_a ^ 1;
            let mut acc_tmp = [[0.0f32; 8]; 4];

            macro_rules! decode_2blocks_m1 {
                () => {
                    concat!(
                        "vsetvli zero, {avl32}, e8, m1, ta, ma\n",
                        "vle8.v v0, ({wp0})\n",
                        "addi {wp0}, {wp0}, 32\n",
                        "vsrl.vi v28, v0, 2\n",
                        "vsrl.vi v4, v0, 5\n",
                        "vadd.vv v28, v28, v4\n",
                        "vadd.vi v28, v28, 1\n",
                        "vsrl.vi v28, v28, 3\n",
                        "vmv.v.v v30, v0\n",
                        "vnmsac.vx v30, {c28}, v28\n",
                        "vle8.v v0, ({wp1})\n",
                        "addi {wp1}, {wp1}, 32\n",
                        "vsrl.vi v29, v0, 2\n",
                        "vsrl.vi v4, v0, 5\n",
                        "vadd.vv v29, v29, v4\n",
                        "vadd.vi v29, v29, 1\n",
                        "vsrl.vi v29, v29, 3\n",
                        "vmv.v.v v31, v0\n",
                        "vnmsac.vx v31, {c28}, v29\n",
                    )
                };
            }
            macro_rules! dot_plane_2rows_m1 {
                ($lut_reg:tt, $idx0:tt, $idx1:tt, $acc0:tt, $acc1:tt, $as_off:literal) => {
                    concat!(
                        "flw {da}, ", $as_off, "({asp})\n",
                        "fmul.s {d0}, {dw0}, {da}\n",
                        "fmul.s {d1}, {dw1}, {da}\n",
                        "vsetvli zero, {avl32}, e8, m1, ta, ma\n",
                        "vle8.v v2, ({ap})\n",
                        "addi {ap}, {ap}, 32\n",
                        "vrgather.vv v4, ", $lut_reg, ", ", $idx0, "\n",
                        "vrgather.vv v5, ", $lut_reg, ", ", $idx1, "\n",
                        "vwmul.vv v8, v4, v2\n",
                        "vwmul.vv v6, v5, v2\n",
                        "vsetvli zero, {avl16}, e32, m2, ta, ma\n",
                        "vsll.vi v12, v8, 16\n",
                        "vsll.vi v10, v6, 16\n",
                        "vsra.vi v12, v12, 16\n",
                        "vsra.vi v10, v10, 16\n",
                        "vsra.vi v16, v8, 16\n",
                        "vsra.vi v14, v6, 16\n",
                        "vadd.vv v12, v12, v16\n",
                        "vadd.vv v10, v10, v14\n",
                        "vsetvli zero, {avl8}, e64, m2, ta, ma\n",
                        "vsrl.vx v16, v12, {c32}\n",
                        "vsrl.vx v14, v10, {c32}\n",
                        "vadd.vv v12, v12, v16\n",
                        "vadd.vv v10, v10, v14\n",
                        "vsetvli zero, {avl8}, e32, m1, ta, ma\n",
                        "vnsra.wi v16, v12, 0\n",
                        "vnsra.wi v14, v10, 0\n",
                        "vfcvt.f.x.v v16, v16\n",
                        "vfcvt.f.x.v v14, v14\n",
                        "vfmacc.vf ", $acc0, ", {d0}, v16\n",
                        "vfmacc.vf ", $acc1, ", {d1}, v14\n",
                    )
                };
            }
            unsafe {
                core::arch::asm!(
                    ".option push",
                    ".option arch, +v",
                    "vsetvli zero, {avl32}, e8, m1, ta, ma",
                    "vle8.v v18, ({t0})",
                    "vle8.v v19, ({t1})",
                    "vle8.v v20, ({t2})",
                    "vle8.v v21, ({t3})",
                    "vle8.v v22, ({t4})",
                    "vsetvli zero, {avl8}, e32, m1, ta, ma",
                    "vmv.v.i v24, 0",
                    "vmv.v.i v25, 0",
                    "vmv.v.i v26, 0",
                    "vmv.v.i v27, 0",
                    "1:",
                    decode_2blocks_m1!(),
                    "flw {dw0}, 0({wsp0})",
                    "flw {dw1}, 0({wsp1})",
                    dot_plane_2rows_m1!("v18", "v30", "v31", "v24", "v25", "0"),
                    dot_plane_2rows_m1!("v19", "v30", "v31", "v24", "v25", "4"),
                    "flw {dw0}, 4({wsp0})",
                    "flw {dw1}, 4({wsp1})",
                    dot_plane_2rows_m1!("v20", "v30", "v31", "v26", "v27", "8"),
                    dot_plane_2rows_m1!("v21", "v28", "v29", "v26", "v27", "12"),
                    "flw {dw0}, 8({wsp0})",
                    "flw {dw1}, 8({wsp1})",
                    dot_plane_2rows_m1!("v22", "v28", "v29", "v24", "v25", "16"),
                    decode_2blocks_m1!(),
                    dot_plane_2rows_m1!("v18", "v30", "v31", "v24", "v25", "20"),
                    "flw {dw0}, 12({wsp0})",
                    "flw {dw1}, 12({wsp1})",
                    dot_plane_2rows_m1!("v19", "v30", "v31", "v26", "v27", "24"),
                    dot_plane_2rows_m1!("v20", "v30", "v31", "v26", "v27", "28"),
                    "flw {dw0}, 16({wsp0})",
                    "flw {dw1}, 16({wsp1})",
                    dot_plane_2rows_m1!("v21", "v28", "v29", "v24", "v25", "32"),
                    dot_plane_2rows_m1!("v22", "v28", "v29", "v24", "v25", "36"),
                    "vmv.v.v v23, v24",
                    "vmv.v.v v24, v26",
                    "vmv.v.v v26, v23",
                    "vmv.v.v v23, v25",
                    "vmv.v.v v25, v27",
                    "vmv.v.v v27, v23",
                    "addi {wsp0}, {wsp0}, 20",
                    "addi {wsp1}, {wsp1}, 20",
                    "addi {asp}, {asp}, 40",
                    "addi {iters}, {iters}, -1",
                    "bnez {iters}, 1b",
                    "vse32.v v24, ({acc_p})",
                    "addi {acc_p}, {acc_p}, 32",
                    "vse32.v v26, ({acc_p})",
                    "addi {acc_p}, {acc_p}, 32",
                    "vse32.v v25, ({acc_p})",
                    "addi {acc_p}, {acc_p}, 32",
                    "vse32.v v27, ({acc_p})",
                    ".option pop",
                    avl32 = in(reg) avl32,
                    avl16 = in(reg) avl16,
                    avl8 = in(reg) avl8,
                    c28 = in(reg) c28,
                    c32 = in(reg) c32,
                    wp0 = inout(reg) row0.as_ptr() => _,
                    wp1 = inout(reg) row1.as_ptr() => _,
                    ap = inout(reg) acts.as_ptr() => _,
                    wsp0 = inout(reg) w_scales0.as_ptr() => _,
                    wsp1 = inout(reg) w_scales1.as_ptr() => _,
                    asp = inout(reg) a_scales.as_ptr() => _,
                    iters = inout(reg) iters => _,
                    t0 = in(reg) T0_LUT.as_ptr(),
                    t1 = in(reg) T1_LUT.as_ptr(),
                    t2 = in(reg) T2_LUT.as_ptr(),
                    t3 = in(reg) T3_LUT.as_ptr(),
                    t4 = in(reg) T4_LUT.as_ptr(),
                    acc_p = inout(reg) acc_tmp.as_mut_ptr() => _,
                    dw0 = out(freg) _,
                    dw1 = out(freg) _,
                    da = out(freg) _,
                    d0 = out(freg) _,
                    d1 = out(freg) _,
                    options(nostack)
                );
            }
            acc[acc_a] = acc_tmp[0];
            acc[acc_b] = acc_tmp[1];
            acc[2 + acc_a] = acc_tmp[2];
            acc[2 + acc_b] = acc_tmp[3];
        }

        let mut planes0 = [[0i8; 32]; 5];
        let mut planes1 = [[0i8; 32]; 5];
        while s < n_blocks {
            unsafe {
                decode_block_5planes_rvv(row0.as_ptr().add(b * BLOCK_BYTES_5), planes0.as_mut_ptr());
                decode_block_5planes_rvv(row1.as_ptr().add(b * BLOCK_BYTES_5), planes1.as_mut_ptr());
            }
            let end_s = (s + 5).min(n_blocks);
            for p in 0..(end_s - s) {
                let idx = s + p;
                let a_sc = unsafe { *a_scales.get_unchecked(idx) };
                let d0 = unsafe { *w_scales0.get_unchecked(idx / 2) * a_sc };
                let d1 = unsafe { *w_scales1.get_unchecked(idx / 2) * a_sc };
                let ap = unsafe { acts.as_ptr().add(idx * ACT_BLOCK) };
                let slot = (idx / 2) & 1;
                unsafe {
                    dot_plane_into_acc(planes0[p].as_ptr(), ap, d0, &mut acc[slot]);
                    dot_plane_into_acc(planes1[p].as_ptr(), ap, d1, &mut acc[2 + slot]);
                }
            }
            s += 5;
            b += 1;
        }

        let mut l0 = [0.0f32; 8];
        let mut l1 = [0.0f32; 8];
        for j in 0..8 {
            l0[j] = acc[0][j] + acc[1][j];
            l1[j] = acc[2][j] + acc[3][j];
        }
        (hsum8(&l0), hsum8(&l1))
    }

    /// Evaluates `outs[t][r]` for `r = 0..outs[0].len()` starting at row `first`, decoding each row once for all tokens.
    ///
    /// # Safety
    /// The CPU must support RVV 1.0 (`VLEN >= 128`). All slices must match the invariants checked by `gemv_block_scaled_batch`.
    pub(super) unsafe fn batch_rows(
        packed: &[u8],
        w_scales: &[f32],
        acts: &[i8],
        a_scales: &[f32],
        cols: usize,
        first: usize,
        outs: &mut [&mut [f32]],
    ) {
        use std::cell::RefCell;
        thread_local! {
            static TRITS: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
        }
        let rb = super::row_bytes(cols);
        let n_sub = cols / ACT_BLOCK;
        let n_scale = cols / super::SCALE_BLOCK;
        let n_rows = outs[0].len();
        TRITS.with_borrow_mut(|trits| {
            let need = n_sub.next_multiple_of(5) * ACT_BLOCK;
            if trits.len() < need {
                trits.resize(need, 0);
            }
            for r in 0..n_rows {
                let row = &packed[(first + r) * rb..(first + r + 1) * rb];
                let ws = &w_scales[(first + r) * n_scale..(first + r + 1) * n_scale];
                let mut b = 0usize;
                let mut s = 0usize;
                while s < n_sub {
                    unsafe {
                        decode_block_5planes_rvv(
                            row.as_ptr().add(b * BLOCK_BYTES_5),
                            trits.as_mut_ptr().add(s * ACT_BLOCK) as *mut [i8; 32],
                        );
                    }
                    s += 5;
                    b += 1;
                }
                for (t, out) in outs.iter_mut().enumerate() {
                    let a_tok = &acts[t * cols..(t + 1) * cols];
                    let as_tok = &a_scales[t * n_sub..(t + 1) * n_sub];
                    let mut acc = [[0.0f32; 8]; 2];
                    let iters4 = n_sub / 4;
                    if iters4 > 0 {
                        let avl32: usize = 32;
                        let avl16: usize = 16;
                        let avl8: usize = 8;
                        let c32: usize = 32;
                        macro_rules! run_decoded4 {
                            ($m8:literal, $m32_16:literal, $m64_8:literal, $m32_8:literal) => {{
                                macro_rules! dot_dec_plane {
                                    ($acc:tt, $as_off:literal) => {
                                        concat!(
                                            "flw {da}, ", $as_off, "({asp})\n",
                                            "fmul.s {d}, {dw}, {da}\n",
                                            "vsetvli zero, {avl32}, e8, ", $m8, ", ta, ma\n",
                                            "vle8.v v0, ({tp})\n",
                                            "vle8.v v2, ({ap})\n",
                                            "addi {tp}, {tp}, 32\n",
                                            "addi {ap}, {ap}, 32\n",
                                            "vwmul.vv v4, v0, v2\n",
                                            "vsetvli zero, {avl16}, e32, ", $m32_16, ", ta, ma\n",
                                            "vsll.vi v8, v4, 16\n",
                                            "vsra.vi v8, v8, 16\n",
                                            "vsra.vi v12, v4, 16\n",
                                            "vadd.vv v8, v8, v12\n",
                                            "vsetvli zero, {avl8}, e64, ", $m64_8, ", ta, ma\n",
                                            "vsrl.vx v12, v8, {c32}\n",
                                            "vadd.vv v8, v8, v12\n",
                                            "vsetvli zero, {avl8}, e32, ", $m32_8, ", ta, ma\n",
                                            "vnsra.wi v12, v8, 0\n",
                                            "vfcvt.f.x.v v12, v12\n",
                                            "vfmacc.vf ", $acc, ", {d}, v12\n",
                                        )
                                    };
                                }
                                unsafe {
                                    core::arch::asm!(
                                        ".option push",
                                        ".option arch, +v",
                                        concat!("vsetvli zero, {avl8}, e32, ", $m32_8, ", ta, ma"),
                                        "vmv.v.i v24, 0",
                                        "vmv.v.i v26, 0",
                                        "1:",
                                        "flw {dw}, 0({wsp})",
                                        dot_dec_plane!("v24", "0"),
                                        dot_dec_plane!("v24", "4"),
                                        "flw {dw}, 4({wsp})",
                                        dot_dec_plane!("v26", "8"),
                                        dot_dec_plane!("v26", "12"),
                                        "addi {wsp}, {wsp}, 8",
                                        "addi {asp}, {asp}, 16",
                                        "addi {iters}, {iters}, -1",
                                        "bnez {iters}, 1b",
                                        "vse32.v v24, ({acc0_p})",
                                        "vse32.v v26, ({acc1_p})",
                                        ".option pop",
                                        avl32 = in(reg) avl32,
                                        avl16 = in(reg) avl16,
                                        avl8 = in(reg) avl8,
                                        c32 = in(reg) c32,
                                        tp = inout(reg) trits.as_ptr() => _,
                                        ap = inout(reg) a_tok.as_ptr() => _,
                                        wsp = inout(reg) ws.as_ptr() => _,
                                        asp = inout(reg) as_tok.as_ptr() => _,
                                        iters = inout(reg) iters4 => _,
                                        acc0_p = in(reg) acc[0].as_mut_ptr(),
                                        acc1_p = in(reg) acc[1].as_mut_ptr(),
                                        dw = out(freg) _,
                                        da = out(freg) _,
                                        d = out(freg) _,
                                        options(nostack)
                                    );
                                }
                            }};
                        }
                        if crate::simd::rvv::vlenb() >= 32 {
                            run_decoded4!("m1", "m2", "m2", "m1");
                        } else {
                            run_decoded4!("m2", "m4", "m4", "m2");
                        }
                    }
                    for idx in (iters4 * 4)..n_sub {
                        let d = unsafe { *ws.get_unchecked(idx / 2) * *as_tok.get_unchecked(idx) };
                        unsafe {
                            dot_plane_into_acc(
                                trits.as_ptr().add(idx * ACT_BLOCK),
                                a_tok.as_ptr().add(idx * ACT_BLOCK),
                                d,
                                &mut acc[(idx / 2) & 1],
                            );
                        }
                    }
                    let mut l = [0.0f32; 8];
                    for j in 0..8 {
                        l[j] = acc[0][j] + acc[1][j];
                    }
                    out[r] = hsum8(&l);
                }
            }
        });
    }

    #[cfg(test)]
    pub(super) unsafe fn decode_for_test(bytes: &[u8; 32]) -> [[i8; 32]; 5] {
        let mut out = [[0i8; 32]; 5];
        unsafe { decode_block_5planes_rvv(bytes.as_ptr(), out.as_mut_ptr()) };
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::pack_matrix;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_decode_is_exact_for_every_byte() {
        let valid: Vec<u8> = (0..243u32)
            .map(|s| {
                crate::pack::pack_5trits([0, 1, 2, 3, 4].map(|k| ((s / 3u32.pow(k)) % 3) as i8 - 1))
            })
            .collect();
        for start in (0..valid.len()).step_by(32) {
            let mut bytes = [0u8; 32];
            for (j, b) in bytes.iter_mut().enumerate() {
                *b = valid[(start + j) % valid.len()];
            }
            let planes = unsafe { neon::decode_for_test(&bytes) };
            for (j, &b) in bytes.iter().enumerate() {
                for (p, plane) in planes.iter().enumerate() {
                    assert_eq!(plane[j], BYTE_TO_TRITS[b as usize][p], "byte {b} plane {p}");
                }
            }
        }
    }

    #[cfg(target_arch = "riscv64")]
    #[test]
    fn rvv_decode_is_exact_for_every_byte() {
        if !crate::simd::rvv::rvv_supported() {
            eprintln!("skipping rvv_decode_is_exact_for_every_byte: CPU lacks RVV");
            return;
        }
        let valid: Vec<u8> = (0..243u32)
            .map(|s| {
                crate::pack::pack_5trits([0, 1, 2, 3, 4].map(|k| ((s / 3u32.pow(k)) % 3) as i8 - 1))
            })
            .collect();
        for start in (0..valid.len()).step_by(32) {
            let mut bytes = [0u8; 32];
            for (j, b) in bytes.iter_mut().enumerate() {
                *b = valid[(start + j) % valid.len()];
            }
            let planes = unsafe { rvv::decode_for_test(&bytes) };
            for (j, &b) in bytes.iter().enumerate() {
                for (p, plane) in planes.iter().enumerate() {
                    assert_eq!(plane[j], BYTE_TO_TRITS[b as usize][p], "byte {b} plane {p}");
                }
            }
        }
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_decode_is_exact_for_every_byte() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // All 243 valid bytes (the radix-28 gap leaves 27, 55, ... unused).
        let valid: Vec<u8> = (0..243u32)
            .map(|s| {
                crate::pack::pack_5trits([0, 1, 2, 3, 4].map(|k| ((s / 3u32.pow(k)) % 3) as i8 - 1))
            })
            .collect();
        for start in (0..valid.len()).step_by(32) {
            let mut bytes = [0u8; 32];
            for (j, b) in bytes.iter_mut().enumerate() {
                *b = valid[(start + j) % valid.len()];
            }
            let planes = unsafe { avx2::decode_for_test(&bytes) };
            for (j, &b) in bytes.iter().enumerate() {
                for (p, plane) in planes.iter().enumerate() {
                    assert_eq!(
                        plane[j] as i8 - 1,
                        BYTE_TO_TRITS[b as usize][p],
                        "byte {b} plane {p}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_decode_is_exact_for_every_byte() {
        if path() != Path::Avx512 {
            return;
        }
        let valid: Vec<u8> = (0..243u32)
            .map(|s| {
                crate::pack::pack_5trits([0, 1, 2, 3, 4].map(|k| ((s / 3u32.pow(k)) % 3) as i8 - 1))
            })
            .collect();
        for start in (0..valid.len()).step_by(32) {
            let mut bytes = [0u8; 64];
            for (j, b) in bytes.iter_mut().enumerate() {
                *b = valid[(start + j) % valid.len()];
            }
            // The 256-bit decode of the first 32 bytes and the 512-bit decode of all 64 (the helper also checks
            // that both decodes agree on the first 32).
            let planes = unsafe { avx512::decode_for_test(&bytes) };
            for (j, &b) in bytes.iter().enumerate() {
                for p in 0..5 {
                    let code = planes[j / 32][p][j % 32];
                    assert_eq!(code as i8 - 1, BYTE_TO_TRITS[b as usize][p], "byte {b} plane {p}");
                }
            }
        }
    }

    /// The definition, written out with f64-free plain loops over dequantized values, for the integer part, and the
    /// documented accumulation order for the floating-point part.
    fn reference(trits: &[i8], ws: &[f32], acts: &[i8], as_: &[f32], cols: usize) -> f32 {
        let mut acc = [[0.0f32; 8]; 2];
        for s in 0..cols / 32 {
            let d = ws[s / 2] * as_[s];
            for j in 0..8 {
                let p: i32 = (0..4)
                    .map(|k| trits[s * 32 + 4 * j + k] as i32 * acts[s * 32 + 4 * j + k] as i32)
                    .sum();
                acc[(s / 2) & 1][j] = d.mul_add(p as f32, acc[(s / 2) & 1][j]);
            }
        }
        let l: Vec<f32> = (0..8).map(|j| acc[0][j] + acc[1][j]).collect();
        ((l[4] + l[0]) + (l[6] + l[2])) + ((l[5] + l[1]) + (l[7] + l[3]))
    }

    #[test]
    fn batch_equals_the_definition_for_every_token() {
        let mut seed = 31u64;
        // Column counts (multiples of 64) with every remainder of activation blocks modulo 4 and 5.
        for (rows, cols) in [(1, 64), (17, 128), (33, 192), (40, 320), (16, 640), (7, 704), (48, 1280), (19, 2560), (5, 9728)] {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (lcg(&mut seed) % 3) as i8 - 1).collect();
            let packed = crate::pack::pack_matrix(&trits, rows, cols);
            let scale = |s: &mut u64| (lcg(s) % 2000) as f32 / 977.0 - 0.9;
            let ws: Vec<f32> = (0..rows * cols / SCALE_BLOCK).map(|_| scale(&mut seed)).collect();
            for tokens in [1usize, 2, 3, 5, 8, 11, 17] {
                let acts: Vec<i8> = (0..tokens * cols).map(|_| lcg(&mut seed) as i8).collect();
                let a_scales: Vec<f32> = (0..tokens * cols / ACT_BLOCK).map(|_| scale(&mut seed)).collect();
                let n_sub = cols / ACT_BLOCK;
                let mut want = vec![0f32; tokens * rows];
                for t in 0..tokens {
                    let (a, s) = (&acts[t * cols..(t + 1) * cols], &a_scales[t * n_sub..(t + 1) * n_sub]);
                    for r in 0..rows {
                        let (rb, sb) = (row_bytes(cols), cols / SCALE_BLOCK);
                        let row = &packed[r * rb..(r + 1) * rb];
                        want[t * rows + r] = dot_row_scalar(row, &ws[r * sb..(r + 1) * sb], a, s, cols);
                    }
                }
                for threads in [1, 4] {
                    let mut out = vec![f32::NAN; tokens * rows];
                    let (acts, a_scales) = (&acts[..], &a_scales[..]);
                    let job = BlockScaledJob { packed: &packed, w_scales: &ws, tokens, acts, a_scales, rows, cols, out: &mut out };
                    gemv_block_scaled_batch(vec![job], threads);
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&out), bits(&want), "{rows} x {cols}, {tokens} tokens, {threads} threads");
                }
            }
        }
    }

    #[test]
    fn gemv_matches_definition_for_all_paths() {
        let mut seed = 7u64;
        for &(rows, cols) in &[
            (1usize, 64usize),
            (3, 128),
            (70, 192),
            (65, 320),
            (33, 2048),
            (130, 2560),
            (17, 640),
            (9, 704),
            (66, 1280),
            (5, 9728),
        ] {
            let trits: Vec<i8> = (0..rows * cols)
                .map(|_| (lcg(&mut seed) % 3) as i8 - 1)
                .collect();
            let packed = pack_matrix(&trits, rows, cols);
            let ws: Vec<f32> = (0..rows * cols / 64)
                .map(|_| (lcg(&mut seed) % 1000) as f32 * 1e-4 + 1e-3)
                .collect();
            let acts: Vec<i8> = (0..cols).map(|_| (lcg(&mut seed) % 255) as i8).collect();
            let as_: Vec<f32> = (0..cols / 32)
                .map(|_| (lcg(&mut seed) % 977) as f32 * 3e-3 + 1e-2)
                .collect();
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    reference(
                        &trits[r * cols..(r + 1) * cols],
                        &ws[r * cols / 64..(r + 1) * cols / 64],
                        &acts,
                        &as_,
                        cols,
                    )
                })
                .collect();
            let rb = row_bytes(cols);
            for r in 0..rows {
                let got = dot_row_scalar(
                    &packed[r * rb..(r + 1) * rb],
                    &ws[r * cols / 64..],
                    &acts,
                    &as_,
                    cols,
                );
                assert_eq!(
                    got.to_bits(),
                    want[r].to_bits(),
                    "scalar row {r} of {rows}x{cols}"
                );
            }
            let mut out = vec![0.0f32; rows];
            gemv_block_scaled_1xn(&packed, &ws, &acts, &as_, rows, cols, &mut out);
            for r in 0..rows {
                assert_eq!(
                    out[r].to_bits(),
                    want[r].to_bits(),
                    "1xn row {r} of {rows}x{cols}"
                );
            }
            for threads in [2, 4] {
                let mut out = vec![0.0f32; rows];
                gemv_block_scaled_parallel(
                    &packed, &ws, &acts, &as_, rows, cols, &mut out, threads,
                );
                for r in 0..rows {
                    assert_eq!(
                        out[r].to_bits(),
                        want[r].to_bits(),
                        "parallel({threads}) row {r} of {rows}x{cols}"
                    );
                }
            }
        }
    }
}
