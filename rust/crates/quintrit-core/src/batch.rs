//! Batched ternary GEMV: one matrix, several int8 activation vectors, exact integer results.
//!
//! This is the kernel of batched prompt processing. The single-vector LUT kernels tabulate the activations and look the
//! tables up while they decode the weights, so every token of a prompt pays for the decoding and for reading the weights
//! again. Here every block of weights is decoded **once** into a small buffer that stays in the L1 cache, and an integer
//! dot-product micro-kernel runs over that buffer for all tokens of the batch (AVX-512 VNNI `vpdpbusd`, NEON `sdot`).
//! Nothing is rounded: the output is the exact integer `sum_c w[r][c] * a[t][c]` as `f32`, the same value
//! the LUT kernels produce.
//!
//! The weights are the tiles of the LUT kernels (32 or 64 rows, [`crate::pack::tile_row_bytes`] bytes per row). A byte
//! column holds five trits of one row. The micro-kernels take four consecutive byte columns (a unit) together, so that
//! one plane of a unit is four weights of a row that multiply four activations; the activations of a token are brought
//! into that order once.

use crate::pack::{column_activation_index, tile_row_bytes};

/// Byte columns that the kernels multiply together.
const UNIT: usize = 4;

/// A byte of five zero trits, used for the byte columns that pad a row to whole units.
const ZERO_TRITS: u8 = 125;

/// One projection of a batch: `out[t * rows + r] = sum_c w[r][c] * acts[t * cols + c]` for every token `t`.
pub struct BatchJob<'a> {
    /// The tiled weights, `rows * tile_row_bytes(cols)` bytes.
    pub weights: &'a [u8],
    /// Rows per tile of `weights`: 32 or 64.
    pub tile_rows: usize,
    /// Rows of the matrix, a multiple of `tile_rows`.
    pub rows: usize,
    /// Columns of the matrix.
    pub cols: usize,
    /// The activations, `tokens * cols` values, one token after the other.
    pub acts: &'a [i8],
    /// The raw integer results, `tokens * rows` values, one token after the other.
    pub out: &'a mut [f32],
}

/// The implementations of the batched product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchKernel {
    /// AVX-512 F/BW/VBMI/VNNI, 64 rows per pass.
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// AVX2 (`vpshufb` + `vpmaddubsw`), 32 rows per pass.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// NEON with the dot-product extension, 32 rows per pass.
    #[cfg(target_arch = "aarch64")]
    NeonDot,
    /// RISC-V Vector extension (RVV 1.0), 32 rows per pass.
    #[cfg(target_arch = "riscv64")]
    Rvv,
    /// The definition, for tests and for CPUs without one of the kernels above (slow).
    Portable,
}

impl BatchKernel {
    /// Whether this CPU runs the kernel.
    pub fn available(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vbmi")
                    && is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "riscv64")]
            Self::Rvv => crate::simd::rvv::rvv_supported(),
            Self::Portable => true,
        }
    }

    /// The fastest kernel of this CPU, or `None` when it has no vectorized one.
    pub fn best() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if Self::Avx512Vnni.available() {
                return Some(Self::Avx512Vnni);
            }
            if Self::Avx2.available() {
                return Some(Self::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if Self::NeonDot.available() {
                return Some(Self::NeonDot);
            }
        }
        #[cfg(target_arch = "riscv64")]
        {
            if Self::Rvv.available() {
                return Some(Self::Rvv);
            }
        }
        None
    }

    /// Rows that one pass of the kernel computes.
    fn group_rows(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => 64,
            _ => 32,
        }
    }

    /// Units per row: a multiple of the number of units the kernel loops over at a time.
    fn units(self, cols: usize) -> usize {
        let units = tile_row_bytes(cols).div_ceil(UNIT);
        match self {
            // The dot-product kernel reads the activations of four `(unit, plane)` pairs per register.
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => units.next_multiple_of(4),
            _ => units,
        }
    }
}

/// Bytes of the packed activations of one token for `kernel` and `cols` columns.
fn packed_len(kernel: BatchKernel, cols: usize) -> usize {
    kernel.units(cols) * 5 * UNIT
}

/// Brings the activations of one token into the order of the kernel: `dst[(u * 5 + p) * 4 + k]` is the activation that
/// byte column `u * 4 + k` multiplies with plane `p` of its five trits (zero for the padding columns).
fn pack_activations(kernel: BatchKernel, acts: &[i8], cols: usize, dst: &mut [i8]) {
    let row_bytes = tile_row_bytes(cols);
    // In the full 160-trit blocks the `U` activations of a unit are consecutive.
    let full = (cols / crate::pack::QK_5) * crate::pack::BLOCK_BYTES_5;
    debug_assert_eq!(dst.len(), packed_len(kernel, cols));
    for (u, unit) in dst.chunks_exact_mut(5 * UNIT).enumerate() {
        let c0 = u * UNIT;
        for (p, out) in unit.chunks_exact_mut(UNIT).enumerate() {
            if c0 + UNIT <= full {
                let a = column_activation_index(cols, c0, p);
                out.copy_from_slice(&acts[a..a + UNIT]);
            } else {
                for (k, v) in out.iter_mut().enumerate() {
                    let c = c0 + k;
                    let a = if c < row_bytes { column_activation_index(cols, c, p) } else { cols };
                    *v = if a < cols { acts[a] } else { 0 };
                }
            }
        }
    }
}

fn check(job: &BatchJob<'_>, tokens: usize) {
    assert!(job.tile_rows == 32 || job.tile_rows == 64, "tiles of 32 or 64 rows");
    assert_eq!(job.rows % job.tile_rows, 0, "rows must be a multiple of {}", job.tile_rows);
    let weight_bytes = job.rows.checked_mul(tile_row_bytes(job.cols)).expect("rows * bytes per row overflows usize");
    assert!(job.weights.len() >= weight_bytes, "weight buffer too small: {} of {weight_bytes} bytes", job.weights.len());
    assert!(job.acts.len() >= tokens.checked_mul(job.cols).expect("tokens * cols"), "activations too short");
    assert!(job.out.len() >= tokens.checked_mul(job.rows).expect("tokens * rows"), "output buffer too small");
}

/// The activations of one input in the order of a kernel, shared by the jobs that multiply it.
struct Input {
    /// Packed activations of all tokens (see [`pack_activations`]); the plain activations for the portable kernel.
    packed: Vec<i8>,
    /// Sum of the activations of every token.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    sums: Vec<i32>,
}

/// A job prepared for a kernel: its weights, its input and the raw output pointer.
struct Prepared<'a> {
    weights: &'a [u8],
    tile_rows: usize,
    rows: usize,
    cols: usize,
    /// Index of the input of the job.
    input: usize,
    out: OutPtr,
}

/// Pointer to the output of a job. The passes of a job write disjoint rows, so they may run on several threads.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: every pass writes only the rows of its own row group (see `run_group`).
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// Reusable pool of packed activation buffers so batched projections avoid allocating per call.
static PACKED_POOL: std::sync::Mutex<Vec<Vec<i8>>> = std::sync::Mutex::new(Vec::new());

fn take_packed_buf(len: usize) -> Vec<i8> {
    let mut buf = PACKED_POOL.lock().ok().and_then(|mut p| p.pop()).unwrap_or_default();
    if buf.len() < len {
        buf.resize(len, 0);
    } else {
        buf.truncate(len);
    }
    buf
}

fn return_packed_buf(buf: Vec<i8>) {
    if let Ok(mut p) = PACKED_POOL.lock() {
        if p.len() < 8 {
            p.push(buf);
        }
    }
}

/// Packs the `tokens` activation vectors of `cols` values in `acts`, on the threads of the current pool.
fn prepare_input(kernel: BatchKernel, acts: &[i8], tokens: usize, cols: usize) -> Input {
    use rayon::prelude::*;
    let sum = |t: usize| acts[t * cols..(t + 1) * cols].iter().map(|&v| v as i32).sum::<i32>();
    if kernel == BatchKernel::Portable {
        let mut packed = take_packed_buf(tokens * cols);
        packed.copy_from_slice(&acts[..tokens * cols]);
        return Input { packed, sums: (0..tokens).map(sum).collect() };
    }
    let n = packed_len(kernel, cols);
    let mut packed = take_packed_buf(tokens * n);
    let sums = packed
        .par_chunks_mut(n.max(1))
        .enumerate()
        .map(|(t, dst)| {
            pack_activations(kernel, &acts[t * cols..(t + 1) * cols], cols, dst);
            sum(t)
        })
        .collect();
    Input { packed, sums }
}

/// Computes the rows `group * G ..` (`G` rows of the kernel, fewer at the end) of one job for all tokens.
///
/// # Safety
/// `job` must have passed [`check`], `input` must be its input prepared for the same `kernel` and `tokens`, and the CPU
/// must run `kernel`.
unsafe fn run_group(kernel: BatchKernel, job: &Prepared<'_>, input: &Input, tokens: usize, group: usize) {
    let g = kernel.group_rows();
    let first = group * g;
    let n_rows = g.min(job.rows - first);
    match kernel {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: guaranteed by the caller.
        BatchKernel::Avx512Vnni => unsafe { avx512::run_group(job, input, tokens, first, n_rows) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: guaranteed by the caller.
        BatchKernel::Avx2 => unsafe { avx2::run_group(job, input, tokens, first, n_rows) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: guaranteed by the caller.
        BatchKernel::NeonDot => unsafe { neon::run_group_dot(job, input, tokens, first, n_rows) },
        #[cfg(target_arch = "riscv64")]
        // SAFETY: guaranteed by the caller.
        BatchKernel::Rvv => unsafe { rvv::run_group(job, input, tokens, first, n_rows) },
        BatchKernel::Portable => {
            let row_bytes = tile_row_bytes(job.cols);
            for r in first..first + n_rows {
                let base = (r / job.tile_rows) * job.tile_rows * row_bytes + r % job.tile_rows;
                for t in 0..tokens {
                    let a = &input.packed[t * job.cols..(t + 1) * job.cols];
                    let mut sum = 0i32;
                    for c in 0..row_bytes {
                        let trits = crate::pack::BYTE_TO_TRITS[job.weights[base + c * job.tile_rows] as usize];
                        for (p, &w) in trits.iter().enumerate() {
                            let i = column_activation_index(job.cols, c, p);
                            if i < job.cols {
                                sum += w as i32 * a[i] as i32;
                            }
                        }
                    }
                    // SAFETY: `check` made sure that the output holds `tokens * rows` values.
                    unsafe { *job.out.0.add(t * job.rows + r) = sum as f32 };
                }
            }
        }
    }
}

/// Computes every job for `tokens` activation vectors on `kernel`, on up to `threads` threads of the shared pool. The
/// row groups of all jobs form one parallel region.
///
/// # Panics
/// If the CPU does not run `kernel` or a buffer of a job is too short for its shape.
pub fn gemv_batch_with(kernel: BatchKernel, jobs: Vec<BatchJob<'_>>, tokens: usize, threads: usize) {
    assert!(kernel.available(), "this CPU does not run the batched kernel {kernel:?}");
    if tokens == 0 {
        return;
    }
    jobs.iter().for_each(|j| check(j, tokens));
    // The jobs and their distinct inputs: layers that share their activations (Q, K and V; gate and up) share them
    // packed as well.
    let mut inputs: Vec<(&[i8], usize)> = Vec::new();
    let prepared: Vec<Prepared<'_>> = jobs
        .into_iter()
        .map(|BatchJob { weights, tile_rows, rows, cols, acts, out }| {
            let acts = &acts[..tokens * cols];
            let input = match inputs.iter().position(|&(a, c)| core::ptr::eq(a, acts) && c == cols) {
                Some(i) => i,
                None => {
                    inputs.push((acts, cols));
                    inputs.len() - 1
                }
            };
            Prepared { weights, tile_rows, rows, cols, input, out: OutPtr(out.as_mut_ptr()) }
        })
        .collect();
    let pool = crate::threading::get_thread_pool(threads.max(1));
    let packed: Vec<Input> = pool.install(|| {
        use rayon::prelude::*;
        inputs.par_iter().map(|&(acts, cols)| prepare_input(kernel, acts, tokens, cols)).collect()
    });
    let groups: Vec<(usize, usize)> = prepared
        .iter()
        .enumerate()
        .flat_map(|(j, p)| (0..p.rows.div_ceil(kernel.group_rows())).map(move |g| (j, g)))
        .collect();
    let run = |&(j, g): &(usize, usize)| {
        let job = &prepared[j];
        // SAFETY: the job was checked, its input prepared for this kernel, and the CPU runs it.
        unsafe { run_group(kernel, job, &packed[job.input], tokens, g) }
    };
    if threads <= 1 || groups.len() <= 1 {
        groups.iter().for_each(run);
    } else {
        use rayon::prelude::*;
        pool.install(|| groups.par_iter().for_each(run));
    }
    for input in packed {
        return_packed_buf(input.packed);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Input, Prepared, ZERO_TRITS};
    use crate::pack::tile_row_bytes;
    use std::arch::x86_64::*;
    use std::cell::RefCell;

    /// Units (of four byte columns) that are decoded into the buffer at a time: 1280 bytes each.
    const SEGMENT: usize = 12;
    /// Tokens per pass of the micro-kernel: 4 accumulators each, 24 of the 32 registers.
    const TOKENS: usize = 6;

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Line([u8; 64]);

    /// `28 U` and the codes `{0, 1, 2}` of the five digits, see the block-scaled kernel: `U = floor((w >> 2) / 7)`.
    const fn high_table(what: u32) -> Line {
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
        Line(t)
    }
    const fn low_table(div: u32) -> Line {
        let mut t = [0u8; 64];
        let mut l = 0;
        while l < 64 {
            t[l as usize] = (((l % 32) / div) % 3) as u8;
            l += 1;
        }
        Line(t)
    }
    static T28: Line = high_table(0);
    static TD3: Line = high_table(1);
    static TD4: Line = high_table(2);
    static TD0: Line = low_table(1);
    static TD1: Line = low_table(3);
    static TD2: Line = low_table(9);

    thread_local! {
        /// The decoded weights of a segment and the accumulators of a row group, reused across calls.
        static SCRATCH: RefCell<(Vec<Line>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    /// Decodes the units `seg .. seg + n` of the 64 rows from `first` into `buf` (20 lines per unit, in the order
    /// `[plane][quarter]`). Line `(p, j)` holds the codes (trit + 1) of plane `p` for the 16 rows
    /// `16 l + 4 j + i` (lane `l`, `i` in `0..4`) and the four columns of the unit.
    ///
    /// # Safety
    /// AVX-512 F/BW/VBMI; `lo` and `hi` point at the first byte of the 32-row halves of the row group in a tile with
    /// `stride` bytes between byte columns (`hi` may be null: the group has only 32 rows).
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn decode_segment(
        lo: *const u8,
        hi: *const u8,
        stride: usize,
        row_bytes: usize,
        seg: usize,
        n: usize,
        buf: &mut [Line],
    ) {
        unsafe {
            let t28 = _mm512_load_si512(T28.0.as_ptr() as *const _);
            let d: [__m512i; 5] = [
                _mm512_load_si512(TD0.0.as_ptr() as *const _),
                _mm512_load_si512(TD1.0.as_ptr() as *const _),
                _mm512_load_si512(TD2.0.as_ptr() as *const _),
                _mm512_load_si512(TD3.0.as_ptr() as *const _),
                _mm512_load_si512(TD4.0.as_ptr() as *const _),
            ];
            let zero_trits = _mm512_set1_epi8(ZERO_TRITS as i8);
            let out = buf.as_mut_ptr() as *mut __m512i;
            for q in 0..n {
                let c0 = (seg + q) * 4;
                let col = |k: usize| {
                    let c = c0 + k;
                    if c >= row_bytes {
                        return zero_trits;
                    }
                    let low = _mm512_castsi256_si512(_mm256_loadu_si256(lo.add(c * stride) as *const __m256i));
                    let high = if hi.is_null() {
                        _mm256_set1_epi8(ZERO_TRITS as i8)
                    } else {
                        _mm256_loadu_si256(hi.add(c * stride) as *const __m256i)
                    };
                    _mm512_inserti64x4::<1>(low, high)
                };
                // Prefetch the byte columns of a later unit in both halves.
                _mm_prefetch::<_MM_HINT_T0>(lo.wrapping_add((c0 + 32) * stride) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(hi.wrapping_add((c0 + 32) * stride) as *const i8);
                let (c0v, c1v, c2v, c3v) = (col(0), col(1), col(2), col(3));
                let ab_lo = _mm512_unpacklo_epi8(c0v, c1v);
                let ab_hi = _mm512_unpackhi_epi8(c0v, c1v);
                let cd_lo = _mm512_unpacklo_epi8(c2v, c3v);
                let cd_hi = _mm512_unpackhi_epi8(c2v, c3v);
                let quarters = [
                    _mm512_unpacklo_epi16(ab_lo, cd_lo),
                    _mm512_unpackhi_epi16(ab_lo, cd_lo),
                    _mm512_unpacklo_epi16(ab_hi, cd_hi),
                    _mm512_unpackhi_epi16(ab_hi, cd_hi),
                ];
                for (j, &w) in quarters.iter().enumerate() {
                    // `vpermb` uses the low six bits of an index: the two foreign bits of the 16-bit shift are ignored.
                    let h = _mm512_srli_epi16::<2>(w);
                    let l = _mm512_sub_epi8(w, _mm512_permutexvar_epi8(h, t28));
                    _mm512_store_si512(out.add(q * 20 + j) as *mut _, _mm512_permutexvar_epi8(l, d[0]));
                    _mm512_store_si512(out.add(q * 20 + 4 + j) as *mut _, _mm512_permutexvar_epi8(l, d[1]));
                    _mm512_store_si512(out.add(q * 20 + 8 + j) as *mut _, _mm512_permutexvar_epi8(l, d[2]));
                    _mm512_store_si512(out.add(q * 20 + 12 + j) as *mut _, _mm512_permutexvar_epi8(h, d[3]));
                    _mm512_store_si512(out.add(q * 20 + 16 + j) as *mut _, _mm512_permutexvar_epi8(h, d[4]));
                }
            }
        }
    }

    /// Adds the products of the decoded segment with `R` tokens to their accumulators (`64 R` values at `acc`).
    /// `acts[t]` points at the packed activations of the first unit of the segment of token `t`.
    ///
    /// # Safety
    /// AVX-512 F/VNNI; `buf` holds `20 n` decoded lines, every `acts[t]` holds `20 n` bytes, `acc` holds `64 R` values.
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn accumulate<const R: usize>(buf: &[Line], n: usize, acts: [*const i8; R], acc: *mut i32) {
        unsafe {
            let mut a = [[_mm512_setzero_si512(); 4]; R];
            for t in 0..R {
                for j in 0..4 {
                    a[t][j] = _mm512_loadu_si512(acc.add(t * 64 + j * 16) as *const _);
                }
            }
            let w = buf.as_ptr() as *const __m512i;
            for i in 0..5 * n {
                let x: [__m512i; R] =
                    core::array::from_fn(|t| _mm512_set1_epi32(core::ptr::read_unaligned(acts[t].add(i * 4) as *const i32)));
                for j in 0..4 {
                    let wv = _mm512_load_si512(w.add(i * 4 + j) as *const _);
                    for t in 0..R {
                        a[t][j] = _mm512_dpbusd_epi32(a[t][j], wv, x[t]);
                    }
                }
            }
            for t in 0..R {
                for j in 0..4 {
                    _mm512_storeu_si512(acc.add(t * 64 + j * 16) as *mut _, a[t][j]);
                }
            }
        }
    }

    /// All tokens over one decoded segment, in passes of [`TOKENS`].
    ///
    /// # Safety
    /// As [`accumulate`]; `packed` holds `tokens` packed activation vectors of `stride` bytes.
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn accumulate_all(
        buf: &[Line],
        n: usize,
        packed: *const i8,
        stride: usize,
        offset: usize,
        tokens: usize,
        acc: *mut i32,
    ) {
        macro_rules! pass {
            ($r:literal, $t:ident) => {{
                let acts: [*const i8; $r] = core::array::from_fn(|k| packed.add(($t + k) * stride + offset));
                accumulate::<$r>(buf, n, acts, acc.add($t * 64));
            }};
        }
        unsafe {
            let mut t = 0;
            while t + TOKENS <= tokens {
                pass!(6, t);
                t += TOKENS;
            }
            match tokens - t {
                5 => pass!(5, t),
                4 => pass!(4, t),
                3 => pass!(3, t),
                2 => pass!(2, t),
                1 => pass!(1, t),
                _ => {}
            }
        }
    }

    /// The rows `first .. first + n_rows` (at most 64) of `job` for all tokens.
    ///
    /// # Safety
    /// AVX-512 F/BW/VBMI/VNNI; `job` checked, `input` prepared for this kernel, `first` a multiple of 64.
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
    pub(super) unsafe fn run_group(job: &Prepared<'_>, input: &Input, tokens: usize, first: usize, n_rows: usize) {
        let row_bytes = tile_row_bytes(job.cols);
        let units = row_bytes.div_ceil(4);
        let stride = job.tile_rows;
        // The first byte of the 32 rows from `r` in the tile that holds them.
        let half = |r: usize| (r / stride) * stride * row_bytes + r % stride;
        SCRATCH.with_borrow_mut(|(buf, acc)| unsafe {
            if buf.len() < SEGMENT * 20 {
                buf.resize(SEGMENT * 20, Line([0; 64]));
            }
            acc.clear();
            acc.resize(tokens * 64, 0);
            let lo = job.weights.as_ptr().add(half(first));
            let hi = if n_rows > 32 { job.weights.as_ptr().add(half(first + 32)) } else { core::ptr::null() };
            let mut seg = 0;
            while seg < units {
                let n = SEGMENT.min(units - seg);
                decode_segment(lo, hi, stride, row_bytes, seg, n, buf);
                accumulate_all(buf, n, input.packed.as_ptr(), units * 20, seg * 20, tokens, acc.as_mut_ptr());
                seg += n;
            }
            // The weights were codes `trit + 1`: subtract the activation sum of the token.
            for t in 0..tokens {
                let out = job.out.0.add(t * job.rows + first);
                for j in 0..4 {
                    for l in 0..16 {
                        let r = (l / 4) * 16 + j * 4 + l % 4;
                        if r < n_rows {
                            *out.add(r) = (acc[t * 64 + j * 16 + l] - input.sums[t]) as f32;
                        }
                    }
                }
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Input, Prepared, ZERO_TRITS};
    use crate::pack::tile_row_bytes;
    use std::arch::x86_64::*;
    use std::cell::RefCell;

    /// Units (of four byte columns) decoded into the scratch buffer at a time.
    const SEGMENT: usize = 16;
    /// Tokens per pass of the micro-kernel: 4 accumulators each, 12 of the 16 YMM registers.
    const TOKENS: usize = 3;

    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    struct Line([u8; 32]);

    /// Repeated 16-byte lookup table (identical in both 128-bit lanes for `_mm256_shuffle_epi8`).
    const fn rep16(t: [u8; 16]) -> Line {
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 16 {
            out[i] = t[i];
            out[i + 16] = t[i];
            i += 1;
        }
        Line(out)
    }

    const fn high_tbl(what: u32) -> Line {
        let mut t = [0u8; 16];
        let mut q = 0u32;
        while q < 9 {
            t[q as usize] = match what {
                0 => 28 * q,
                1 => q % 3,
                _ => q / 3,
            } as u8;
            q += 1;
        }
        rep16(t)
    }

    const fn low_tbl(div: u32, offset: u32) -> Line {
        let mut t = [0u8; 16];
        let mut i = 0u32;
        while i < 16 {
            let l = offset + i;
            if l < 27 {
                t[i as usize] = ((l / div) % 3) as u8;
            }
            i += 1;
        }
        rep16(t)
    }

    static T28: Line = high_tbl(0);
    static TD3: Line = high_tbl(1);
    static TD4: Line = high_tbl(2);
    static TD0_LO: Line = low_tbl(1, 0);
    static TD0_HI: Line = low_tbl(1, 16);
    static TD1_LO: Line = low_tbl(3, 0);
    static TD1_HI: Line = low_tbl(3, 16);
    static TD2_LO: Line = low_tbl(9, 0);
    static TD2_HI: Line = low_tbl(9, 16);

    thread_local! {
        /// Decoded weights of a segment and accumulators of a row group, reused across calls.
        static SCRATCH: RefCell<(Vec<Line>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    /// Decodes `w` (32 bytes, each `0..243`) into 5 vectors of unsigned trit codes `{0, 1, 2}`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn decode_bytes(w: __m256i) -> [__m256i; 5] {
        unsafe {
            let mask_even = _mm256_set1_epi16(0x00FF);
            let mult37 = _mm256_set1_epi16(37);
            let h_u16_even = _mm256_srli_epi16::<2>(_mm256_and_si256(w, mask_even));
            let h_u16_odd = _mm256_srli_epi16::<2>(_mm256_srli_epi16::<8>(w));
            // Exact `u / 7` for all `0 <= u <= 60` via `(u * 37) >> 8`.
            let q_even = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(h_u16_even, mult37));
            let q_odd = _mm256_andnot_si256(mask_even, _mm256_mullo_epi16(h_u16_odd, mult37));
            let q = _mm256_or_si256(q_even, q_odd);

            let t28 = _mm256_shuffle_epi8(_mm256_load_si256(T28.0.as_ptr() as *const _), q);
            let d3 = _mm256_shuffle_epi8(_mm256_load_si256(TD3.0.as_ptr() as *const _), q);
            let d4 = _mm256_shuffle_epi8(_mm256_load_si256(TD4.0.as_ptr() as *const _), q);

            let l = _mm256_sub_epi8(w, t28);
            let l_m16 = _mm256_sub_epi8(l, _mm256_set1_epi8(16));
            let ge16 = _mm256_cmpgt_epi8(l, _mm256_set1_epi8(15));

            let d0 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(_mm256_load_si256(TD0_LO.0.as_ptr() as *const _), l),
                _mm256_shuffle_epi8(_mm256_load_si256(TD0_HI.0.as_ptr() as *const _), l_m16),
                ge16,
            );
            let d1 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(_mm256_load_si256(TD1_LO.0.as_ptr() as *const _), l),
                _mm256_shuffle_epi8(_mm256_load_si256(TD1_HI.0.as_ptr() as *const _), l_m16),
                ge16,
            );
            let d2 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(_mm256_load_si256(TD2_LO.0.as_ptr() as *const _), l),
                _mm256_shuffle_epi8(_mm256_load_si256(TD2_HI.0.as_ptr() as *const _), l_m16),
                ge16,
            );
            [d0, d1, d2, d3, d4]
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn decode_segment(base: *const u8, stride: usize, row_bytes: usize, seg: usize, n: usize, buf: &mut [Line]) {
        unsafe {
            let zero_trits = _mm256_set1_epi8(ZERO_TRITS as i8);
            let out = buf.as_mut_ptr() as *mut __m256i;
            for q in 0..n {
                let c0 = (seg + q) * 4;
                let col = |k: usize| {
                    let c = c0 + k;
                    if c >= row_bytes {
                        zero_trits
                    } else {
                        _mm256_loadu_si256(base.add(c * stride) as *const __m256i)
                    }
                };
                _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add((c0 + 32) * stride) as *const i8);
                let (c0v, c1v, c2v, c3v) = (col(0), col(1), col(2), col(3));
                let ab_lo = _mm256_unpacklo_epi8(c0v, c1v);
                let ab_hi = _mm256_unpackhi_epi8(c0v, c1v);
                let cd_lo = _mm256_unpacklo_epi8(c2v, c3v);
                let cd_hi = _mm256_unpackhi_epi8(c2v, c3v);
                let quarters = [
                    _mm256_unpacklo_epi16(ab_lo, cd_lo),
                    _mm256_unpackhi_epi16(ab_lo, cd_lo),
                    _mm256_unpacklo_epi16(ab_hi, cd_hi),
                    _mm256_unpackhi_epi16(ab_hi, cd_hi),
                ];
                for (j, &w) in quarters.iter().enumerate() {
                    let d = decode_bytes(w);
                    for p in 0..5 {
                        _mm256_store_si256(out.add(q * 20 + p * 4 + j), d[p]);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn accumulate<const R: usize>(buf: &[Line], n: usize, acts: [*const i8; R], acc: *mut i32) {
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut a = [[_mm256_setzero_si256(); 4]; R];
            for t in 0..R {
                for j in 0..4 {
                    a[t][j] = _mm256_loadu_si256(acc.add(t * 32 + j * 8) as *const _);
                }
            }
            let w = buf.as_ptr() as *const __m256i;
            for i in 0..5 * n {
                let x: [__m256i; R] =
                    core::array::from_fn(|t| _mm256_set1_epi32(core::ptr::read_unaligned(acts[t].add(i * 4) as *const i32)));
                for j in 0..4 {
                    let wv = _mm256_load_si256(w.add(i * 4 + j));
                    for t in 0..R {
                        let p16 = _mm256_maddubs_epi16(wv, x[t]);
                        a[t][j] = _mm256_add_epi32(a[t][j], _mm256_madd_epi16(p16, ones));
                    }
                }
            }
            for t in 0..R {
                for j in 0..4 {
                    _mm256_storeu_si256(acc.add(t * 32 + j * 8) as *mut _, a[t][j]);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn accumulate_all(
        buf: &[Line],
        n: usize,
        packed: *const i8,
        stride: usize,
        offset: usize,
        tokens: usize,
        acc: *mut i32,
    ) {
        macro_rules! pass {
            ($r:literal, $t:ident) => {{
                let acts: [*const i8; $r] = core::array::from_fn(|k| packed.add(($t + k) * stride + offset));
                accumulate::<$r>(buf, n, acts, acc.add($t * 32));
            }};
        }
        unsafe {
            let mut t = 0;
            while t + TOKENS <= tokens {
                pass!(3, t);
                t += TOKENS;
            }
            match tokens - t {
                2 => pass!(2, t),
                1 => pass!(1, t),
                _ => {}
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run_group(job: &Prepared<'_>, input: &Input, tokens: usize, first: usize, n_rows: usize) {
        let row_bytes = tile_row_bytes(job.cols);
        let units = row_bytes.div_ceil(4);
        let stride = job.tile_rows;
        let base_off = (first / stride) * stride * row_bytes + first % stride;
        SCRATCH.with_borrow_mut(|(buf, acc)| unsafe {
            if buf.len() < SEGMENT * 20 {
                buf.resize(SEGMENT * 20, Line([0; 32]));
            }
            acc.clear();
            acc.resize(tokens * 32, 0);
            let base = job.weights.as_ptr().add(base_off);
            let mut seg = 0;
            while seg < units {
                let n = SEGMENT.min(units - seg);
                decode_segment(base, stride, row_bytes, seg, n, buf);
                accumulate_all(buf, n, input.packed.as_ptr(), units * 20, seg * 20, tokens, acc.as_mut_ptr());
                seg += n;
            }
            // The weights were codes `trit + 1`: subtract the activation sum of the token.
            for t in 0..tokens {
                let out = job.out.0.add(t * job.rows + first);
                for j in 0..4 {
                    for l in 0..8 {
                        let r = (l / 4) * 16 + j * 4 + l % 4;
                        if r < n_rows {
                            *out.add(r) = (acc[t * 32 + j * 8 + l] - input.sums[t]) as f32;
                        }
                    }
                }
            }
        });
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Input, Prepared, ZERO_TRITS};
    use crate::pack::tile_row_bytes;
    use crate::simd::neon::umulh_u8_sve2;
    use core::arch::aarch64::*;
    use std::cell::RefCell;

    /// Units (of four byte columns) that are decoded into the buffer at a time: 640 bytes each.
    const SEGMENT_DOT: usize = 24;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Vector([i8; 16]);

    thread_local! {
        /// The decoded weights of a segment and the accumulators of a row group, reused across calls.
        static SCRATCH: RefCell<(Vec<Vector>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    /// Trit (`digit - 1`) of the digits of the low part `L = d0 + 3 d1 + 9 d2` (32 entries for a two-register `tbl`).
    const fn low_table(div: u32) -> [i8; 32] {
        let mut t = [0i8; 32];
        let mut l = 0;
        while l < 27 {
            t[l as usize] = ((l / div) % 3) as i8 - 1;
            l += 1;
        }
        t
    }
    /// Trit of the digits of the high part `U = d3 + 3 d4`.
    const fn high_table(div: u32) -> [i8; 16] {
        let mut t = [0i8; 16];
        let mut u = 0;
        while u < 9 {
            t[u as usize] = ((u / div) % 3) as i8 - 1;
            u += 1;
        }
        t
    }
    static T0: [i8; 32] = low_table(1);
    static T1: [i8; 32] = low_table(3);
    static T2: [i8; 32] = low_table(9);
    static T3: [i8; 16] = high_table(1);
    static T4: [i8; 16] = high_table(3);
    static T28: [u8; 16] = [0, 28, 56, 84, 112, 140, 168, 196, 224, 0, 0, 0, 0, 0, 0, 0];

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

    /// Decodes 16 bytes into the trits of the five planes and stores plane `p` at `out + p * step`.
    /// `U = (byte * 147) >> 12` is exact for every valid byte (see the block-scaled kernel). With `SVE2` the high
    /// bytes of the products come from the SVE2 byte multiply high (the CPU must have SVE2).
    #[inline(always)]
    unsafe fn decode_store<const SVE2: bool>(b: uint8x16_t, t: &Tables, out: *mut Vector, step: usize) {
        unsafe {
            let high = if SVE2 {
                umulh_u8_sve2(b, vdupq_n_u8(147))
            } else {
                let lo = vmull_u8(vget_low_u8(b), vdup_n_u8(147));
                let hi = vmull_high_u8(b, vdupq_n_u8(147));
                vuzp2q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi))
            };
            let u = vshrq_n_u8::<4>(high);
            let l = vsubq_u8(b, vqtbl1q_u8(t.t28, u));
            vst1q_s8(out as *mut i8, vqtbl2q_s8(t.t0, l));
            vst1q_s8(out.add(step) as *mut i8, vqtbl2q_s8(t.t1, l));
            vst1q_s8(out.add(2 * step) as *mut i8, vqtbl2q_s8(t.t2, l));
            vst1q_s8(out.add(3 * step) as *mut i8, vqtbl1q_s8(t.t3, u));
            vst1q_s8(out.add(4 * step) as *mut i8, vqtbl1q_s8(t.t4, u));
        }
    }

    /// The 16 rows at `rows` of byte column `c` (a column of zero trits beyond the row).
    #[inline(always)]
    unsafe fn column(rows: *const u8, c: usize, row_bytes: usize) -> uint8x16_t {
        unsafe { if c < row_bytes { vld1q_u8(rows.add(c * 32)) } else { vdupq_n_u8(ZERO_TRITS) } }
    }

    /// Decodes the units `seg .. seg + n` (four byte columns each) of a 32-row tile into `buf`: 40 vectors per unit in
    /// the order `[plane][v]`; vector `(p, v)` holds plane `p` of the rows `4 v .. 4 v + 4` and the four columns.
    ///
    /// # Safety
    /// NEON, and SVE2 if `SVE2`; `tile` points at a 32-row tile of rows of `row_bytes` bytes, `buf` holds `40 n`
    /// vectors.
    #[target_feature(enable = "neon")]
    unsafe fn decode_dot<const SVE2: bool>(tile: *const u8, row_bytes: usize, seg: usize, n: usize, buf: &mut [Vector]) {
        unsafe {
            let t = tables();
            for q in 0..n {
                let c0 = (seg + q) * 4;
                let out = buf.as_mut_ptr().add(q * 40);
                for h in 0..2 {
                    let rows = tile.add(16 * h);
                    core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rows.wrapping_add((c0 + 32) * 32), options(nostack, readonly, preserves_flags));
                    let c = |k: usize| column(rows, c0 + k, row_bytes);
                    let (c0v, c1v, c2v, c3v) = (c(0), c(1), c(2), c(3));
                    let ab_lo = vreinterpretq_u16_u8(vzip1q_u8(c0v, c1v));
                    let ab_hi = vreinterpretq_u16_u8(vzip2q_u8(c0v, c1v));
                    let cd_lo = vreinterpretq_u16_u8(vzip1q_u8(c2v, c3v));
                    let cd_hi = vreinterpretq_u16_u8(vzip2q_u8(c2v, c3v));
                    decode_store::<SVE2>(vreinterpretq_u8_u16(vzip1q_u16(ab_lo, cd_lo)), &t, out.add(4 * h), 8);
                    decode_store::<SVE2>(vreinterpretq_u8_u16(vzip2q_u16(ab_lo, cd_lo)), &t, out.add(4 * h + 1), 8);
                    decode_store::<SVE2>(vreinterpretq_u8_u16(vzip1q_u16(ab_hi, cd_hi)), &t, out.add(4 * h + 2), 8);
                    decode_store::<SVE2>(vreinterpretq_u8_u16(vzip2q_u16(ab_hi, cd_hi)), &t, out.add(4 * h + 3), 8);
                }
            }
        }
    }

    /// `acc += w . x[LANE]`: four rows, the four weights of each with the four activations of lane `LANE` of `x`.
    #[inline(always)]
    unsafe fn sdot_lane<const LANE: i32>(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
        unsafe { vdotq_laneq_s32::<LANE>(acc, w, x) }
    }

    /// Adds the products of a decoded segment with `R` tokens to their accumulators (`32 R` values at `acc`).
    ///
    /// # Safety
    /// NEON with dot product; `buf` holds `40 n` vectors with `n` a multiple of 4, every `acts[t]` holds `20 n` bytes.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn accumulate_dot<const R: usize>(buf: &[Vector], n: usize, acts: [*const i8; R], acc: *mut i32) {
        unsafe {
            let mut a = [[vdupq_n_s32(0); 8]; R];
            for t in 0..R {
                for v in 0..8 {
                    a[t][v] = vld1q_s32(acc.add(t * 32 + v * 4));
                }
            }
            let mut w = buf.as_ptr() as *const i8;
            let mut i = 0;
            while i < 5 * n {
                let x: [int8x16_t; R] = core::array::from_fn(|t| vld1q_s8(acts[t].add(i * 4)));
                macro_rules! lane {
                    ($k:literal) => {
                        for v in 0..8 {
                            let wv = vld1q_s8(w.add(($k * 8 + v) * 16));
                            for t in 0..R {
                                a[t][v] = sdot_lane::<$k>(a[t][v], wv, x[t]);
                            }
                        }
                    };
                }
                lane!(0);
                lane!(1);
                lane!(2);
                lane!(3);
                w = w.add(4 * 8 * 16);
                i += 4;
            }
            for t in 0..R {
                for v in 0..8 {
                    vst1q_s32(acc.add(t * 32 + v * 4), a[t][v]);
                }
            }
        }
    }

    /// The rows `first .. first + 32` of `job` for all tokens with the dot-product kernel.
    ///
    /// The weights are decoded with the SVE2 byte multiply high on CPUs that have SVE2.
    ///
    /// # Safety
    /// NEON with dot product; `job` checked, `input` prepared for this kernel, `first` a multiple of 32.
    pub(super) unsafe fn run_group_dot(job: &Prepared<'_>, input: &Input, tokens: usize, first: usize, n_rows: usize) {
        // SAFETY: guaranteed by the caller; the SVE2 path only on a CPU with SVE2.
        unsafe {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                group_dot::<true>(job, input, tokens, first, n_rows)
            } else {
                group_dot::<false>(job, input, tokens, first, n_rows)
            }
        }
    }

    /// [`run_group_dot`] with the decode selected.
    ///
    /// # Safety
    /// As [`run_group_dot`], and SVE2 if `SVE2`.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn group_dot<const SVE2: bool>(job: &Prepared<'_>, input: &Input, tokens: usize, first: usize, n_rows: usize) {
        const TOKENS: usize = 3;
        debug_assert_eq!(n_rows, 32);
        let row_bytes = tile_row_bytes(job.cols);
        let units = row_bytes.div_ceil(4).next_multiple_of(4);
        // A 32-row group starts at row 0 or 32 of its tile.
        let offset = (first / job.tile_rows) * job.tile_rows * row_bytes + first % job.tile_rows;
        SCRATCH.with_borrow_mut(|(buf, acc)| unsafe {
            if buf.len() < SEGMENT_DOT * 40 {
                buf.resize(SEGMENT_DOT * 40, Vector([0; 16]));
            }
            acc.clear();
            acc.resize(tokens * 32, 0);
            let tile = job.weights.as_ptr().add(offset);
            let mut seg = 0;
            while seg < units {
                let n = SEGMENT_DOT.min(units - seg);
                if job.tile_rows == 32 {
                    decode_dot::<SVE2>(tile, row_bytes, seg, n, buf);
                } else {
                    decode_dot_wide::<SVE2>(tile, job.tile_rows, row_bytes, seg, n, buf);
                }
                let acts = |t: usize| input.packed.as_ptr().add(t * units * 20 + seg * 20);
                let mut t = 0;
                while t + TOKENS <= tokens {
                    accumulate_dot::<3>(buf, n, [acts(t), acts(t + 1), acts(t + 2)], acc.as_mut_ptr().add(t * 32));
                    t += TOKENS;
                }
                match tokens - t {
                    2 => accumulate_dot::<2>(buf, n, [acts(t), acts(t + 1)], acc.as_mut_ptr().add(t * 32)),
                    1 => accumulate_dot::<1>(buf, n, [acts(t)], acc.as_mut_ptr().add(t * 32)),
                    _ => {}
                }
                seg += n;
            }
            for t in 0..tokens {
                let out = job.out.0.add(t * job.rows + first);
                for v in 0..8 {
                    vst1q_f32(out.add(v * 4), vcvtq_f32_s32(vld1q_s32(acc.as_ptr().add(t * 32 + v * 4))));
                }
            }
        });
    }

    /// [`decode_dot`] for the rows of a tile with a larger stride between the byte columns (64-row tiles).
    ///
    /// # Safety
    /// As [`decode_dot`]; `tile` points at the first of 32 rows whose byte columns are `stride` bytes apart.
    #[target_feature(enable = "neon")]
    unsafe fn decode_dot_wide<const SVE2: bool>(tile: *const u8, stride: usize, row_bytes: usize, seg: usize, n: usize, buf: &mut [Vector]) {
        unsafe {
            // Gather the 32-row group into the 32-row layout, then decode it.
            let mut narrow = vec![ZERO_TRITS; n * 4 * 32];
            for c in 0..n * 4 {
                if (seg * 4 + c) < row_bytes {
                    core::ptr::copy_nonoverlapping(tile.add((seg * 4 + c) * stride), narrow.as_mut_ptr().add(c * 32), 32);
                }
            }
            decode_dot::<SVE2>(narrow.as_ptr(), n * 4, 0, n, buf);
        }
    }
}

#[cfg(target_arch = "riscv64")]
mod rvv {
    use super::{Input, Prepared, UNIT, ZERO_TRITS, packed_len};
    use crate::lut::{MAP_012, MAP_34};
    use crate::pack::tile_row_bytes;
    use std::cell::RefCell;

    /// Units of 4 byte columns decoded per segment: `8 * 5 * 4 * 32 = 5120` bytes in L1,
    /// `8 * 5 * 4 = 160` planes (`160 * 128 = 20480 < 32767`, safe in `i16`).
    const SEGMENT_UNITS: usize = 8;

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

    thread_local! {
        static SCRATCH: RefCell<(Vec<i8>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    /// Decodes `n_units` units (`4 * n_units` byte columns) of a 32-row tile into `buf` in
    /// `[u_local][plane][k][row]` order (`32` `i8` trits per `(u_local, plane, k)`).
    ///
    /// # Safety
    /// RVV 1.0 (`VLEN >= 128`); `tile` points at the start of the 32-row group; `buf` holds `n_units * 20 * 32` bytes.
    unsafe fn decode_units(
        tile: *const u8,
        tile_rows: usize,
        row_bytes: usize,
        seg_unit: usize,
        n_units: usize,
        buf: *mut i8,
    ) {
        let avl32: usize = 32;
        let c28: usize = 28;
        let zero_trits: usize = ZERO_TRITS as usize;
        for u in 0..n_units {
            let c0 = (seg_unit + u) * UNIT;
            let u_buf = unsafe { buf.add(u * 20 * 32) };
            for k in 0..UNIT {
                let c = c0 + k;
                let col_ptr = if c < row_bytes {
                    unsafe { tile.add(c * tile_rows) }
                } else {
                    core::ptr::null()
                };
                let dst0 = unsafe { u_buf.add(k * 32) };
                let dst1 = unsafe { u_buf.add(128 + k * 32) };
                let dst2 = unsafe { u_buf.add(256 + k * 32) };
                let dst3 = unsafe { u_buf.add(384 + k * 32) };
                let dst4 = unsafe { u_buf.add(512 + k * 32) };
                unsafe {
                    core::arch::asm!(
                        ".option push",
                        ".option arch, +v",
                        "vsetvli zero, {avl32}, e8, m2, ta, ma",
                        "beqz {col_ptr}, 1f",
                        "vle8.v v0, ({col_ptr})",
                        "j 2f",
                        "1:",
                        "vmv.v.x v0, {zero_trits}",
                        "2:",
                        // h34 in v2, r3 in v4
                        "vsrl.vi v2, v0, 2",
                        "vsrl.vi v6, v0, 5",
                        "vadd.vv v2, v2, v6",
                        "vadd.vi v2, v2, 1",
                        "vsrl.vi v2, v2, 3",
                        "vmv.v.v v4, v0",
                        "vnmsac.vx v4, {c28}, v2",
                        "vle8.v v6, ({t0})",
                        "vrgather.vv v8, v6, v4",
                        "vse8.v v8, ({dst0})",
                        "vle8.v v6, ({t1})",
                        "vrgather.vv v8, v6, v4",
                        "vse8.v v8, ({dst1})",
                        "vle8.v v6, ({t2})",
                        "vrgather.vv v8, v6, v4",
                        "vse8.v v8, ({dst2})",
                        "vle8.v v6, ({t3})",
                        "vrgather.vv v8, v6, v2",
                        "vse8.v v8, ({dst3})",
                        "vle8.v v6, ({t4})",
                        "vrgather.vv v8, v6, v2",
                        "vse8.v v8, ({dst4})",
                        ".option pop",
                        avl32 = in(reg) avl32,
                        c28 = in(reg) c28,
                        zero_trits = in(reg) zero_trits,
                        col_ptr = in(reg) col_ptr,
                        t0 = in(reg) T0_LUT.as_ptr(),
                        t1 = in(reg) T1_LUT.as_ptr(),
                        t2 = in(reg) T2_LUT.as_ptr(),
                        t3 = in(reg) T3_LUT.as_ptr(),
                        t4 = in(reg) T4_LUT.as_ptr(),
                        dst0 = in(reg) dst0,
                        dst1 = in(reg) dst1,
                        dst2 = in(reg) dst2,
                        dst3 = in(reg) dst3,
                        dst4 = in(reg) dst4,
                        options(nostack)
                    );
                }
            }
        }
    }

    /// Accumulates `n_planes` (`<= 160`) decoded 32-row planes against `act_ptr[0..n_planes]` into `acc_ptr[0..32]`.
    ///
    /// # Safety
    /// RVV 1.0 (`VLEN >= 128`); `n_planes <= 160`; `buf` has `n_planes * 32` `i8`s; `act_ptr` has `n_planes` `i8`s;
    /// `acc_ptr` has `32` `i32`s.
    unsafe fn accumulate_token(buf: *const i8, n_planes: usize, act_ptr: *const i8, acc_ptr: *mut i32) {
        let avl32: usize = 32;
        unsafe {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli zero, {avl32}, e32, m8, ta, ma",
                "vle32.v v24, ({acc_ptr})",
                "vsetvli zero, {avl32}, e16, m4, ta, ma",
                "vmv.v.i v16, 0",
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "beqz {rem}, 2f",
                "1:",
                "vle8.v v0, ({buf})",
                "lb {a}, 0({act})",
                "vwmacc.vx v16, {a}, v0",
                "addi {buf}, {buf}, 32",
                "addi {act}, {act}, 1",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 1b",
                "2:",
                "vsetvli zero, {avl32}, e16, m4, ta, ma",
                "vwadd.wv v24, v24, v16",
                "vsetvli zero, {avl32}, e32, m8, ta, ma",
                "vse32.v v24, ({acc_ptr})",
                ".option pop",
                avl32 = in(reg) avl32,
                buf = inout(reg) buf => _,
                act = inout(reg) act_ptr => _,
                rem = inout(reg) n_planes => _,
                acc_ptr = in(reg) acc_ptr,
                a = out(reg) _,
                options(nostack)
            );
        }
    }

    /// Computes rows `first .. first + n_rows` (`32` rows) of `job` for all tokens using RVV 1.0.
    ///
    /// # Safety
    /// RVV 1.0 (`VLEN >= 128`); `job` checked, `input` prepared for `BatchKernel::Rvv`, `first` a multiple of 32.
    pub(super) unsafe fn run_group(job: &Prepared<'_>, input: &Input, tokens: usize, first: usize, n_rows: usize) {
        debug_assert_eq!(n_rows, 32);
        let row_bytes = tile_row_bytes(job.cols);
        let units = row_bytes.div_ceil(UNIT);
        let token_stride = packed_len(super::BatchKernel::Rvv, job.cols);
        let offset = (first / job.tile_rows) * job.tile_rows * row_bytes + first % job.tile_rows;
        let tile = unsafe { job.weights.as_ptr().add(offset) };

        SCRATCH.with_borrow_mut(|(buf, acc)| {
            let need_buf = SEGMENT_UNITS * 20 * 32;
            if buf.len() < need_buf {
                buf.resize(need_buf, 0);
            }
            acc.clear();
            acc.resize(tokens * 32, 0);

            let mut seg = 0usize;
            while seg < units {
                let n = SEGMENT_UNITS.min(units - seg);
                unsafe { decode_units(tile, job.tile_rows, row_bytes, seg, n, buf.as_mut_ptr()) };
                let n_planes = n * 20;
                for t in 0..tokens {
                    let act_ptr = unsafe { input.packed.as_ptr().add(t * token_stride + seg * 20) };
                    let acc_ptr = unsafe { acc.as_mut_ptr().add(t * 32) };
                    unsafe { accumulate_token(buf.as_ptr(), n_planes, act_ptr, acc_ptr) };
                }
                seg += n;
            }

            for t in 0..tokens {
                for r in 0..n_rows {
                    // SAFETY: `check` guaranteed `tokens * rows` elements in `job.out`.
                    unsafe { *job.out.0.add(t * job.rows + first + r) = acc[t * 32 + r] as f32 };
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{pack_matrix, tile_rows_into, QK_5, BLOCK_BYTES_5};

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *seed >> 33
    }

    /// A random matrix in tiles of `tile_rows` rows and its trits.
    fn matrix(rows: usize, cols: usize, tile_rows: usize, seed: &mut u64) -> (Vec<i8>, Vec<u8>) {
        let trits: Vec<i8> = (0..rows * cols).map(|_| (lcg(seed) % 3) as i8 - 1).collect();
        let planar = pack_matrix(&trits, rows, cols);
        let src_row = cols.div_ceil(QK_5) * BLOCK_BYTES_5;
        let rb = tile_row_bytes(cols);
        let mut tiled = vec![0u8; rows * rb];
        for b in 0..rows / tile_rows {
            let src = &planar[b * tile_rows * src_row..(b + 1) * tile_rows * src_row];
            let dst = &mut tiled[b * tile_rows * rb..(b + 1) * tile_rows * rb];
            if tile_rows == 32 {
                tile_rows_into::<32>(src, src_row, cols, dst);
            } else {
                tile_rows_into::<64>(src, src_row, cols, dst);
            }
        }
        (trits, tiled)
    }

    fn kernels() -> Vec<BatchKernel> {
        let mut k = vec![BatchKernel::Portable];
        #[cfg(target_arch = "x86_64")]
        k.push(BatchKernel::Avx512Vnni);
        #[cfg(target_arch = "x86_64")]
        k.push(BatchKernel::Avx2);
        #[cfg(target_arch = "aarch64")]
        k.push(BatchKernel::NeonDot);
        #[cfg(target_arch = "riscv64")]
        k.push(BatchKernel::Rvv);
        k.retain(|k| k.available());
        k
    }

    #[test]
    fn every_kernel_equals_the_definition() {
        let mut seed = 7u64;
        // Column counts around every border: whole blocks, tails of every length modulo the unit sizes, long rows.
        let cols_list = [1, 5, 31, 32, 159, 160, 161, 165, 320, 640, 645, 700, 1280, 2560, 3072, 4096, 6880, 11520];
        for (shape, &cols) in cols_list.iter().enumerate() {
            for tile_rows in [32, 64] {
                let rows = if shape % 2 == 0 { 64 } else { 192 };
                let rows = if tile_rows == 32 && shape % 3 == 0 { rows + 32 } else { rows };
                let (trits, tiled) = matrix(rows, cols, tile_rows, &mut seed);
                for tokens in [1usize, 2, 3, 5, 6, 7, 13] {
                    let mut acts: Vec<i8> = (0..tokens * cols).map(|_| lcg(&mut seed) as i8).collect();
                    // One token at the limits of the activation range: the largest sums the kernel can meet.
                    for (c, a) in acts[..cols].iter_mut().enumerate() {
                        *a = if trits[c] >= 0 { 127 } else { -128 };
                    }
                    let mut want = vec![0f32; tokens * rows];
                    for t in 0..tokens {
                        for r in 0..rows {
                            let sum: i32 = (0..cols).map(|c| trits[r * cols + c] as i32 * acts[t * cols + c] as i32).sum();
                            want[t * rows + r] = sum as f32;
                        }
                    }
                    for kernel in kernels() {
                        for threads in [1, 3] {
                            let mut out = vec![f32::NAN; tokens * rows];
                            let job = BatchJob { weights: &tiled, tile_rows, rows, cols, acts: &acts, out: &mut out };
                            gemv_batch_with(kernel, vec![job], tokens, threads);
                            assert_eq!(out, want, "{kernel:?}: {rows} x {cols}, tiles of {tile_rows}, {tokens} tokens, {threads} threads");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn several_jobs_share_one_region() {
        let mut seed = 11u64;
        let shapes = [(640, 160), (128, 160), (64, 4000)];
        let tokens = 9;
        let inputs: Vec<_> = shapes
            .iter()
            .map(|&(rows, cols)| {
                let (_, tiled) = matrix(rows, cols, 64, &mut seed);
                let acts: Vec<i8> = (0..tokens * cols).map(|_| lcg(&mut seed) as i8).collect();
                (tiled, acts)
            })
            .collect();
        for kernel in kernels() {
            let run = |outs: &mut [Vec<f32>], k: BatchKernel, threads: usize| {
                let jobs = shapes
                    .iter()
                    .zip(&inputs)
                    .zip(outs.iter_mut())
                    .map(|((&(rows, cols), (w, a)), out)| BatchJob { weights: w, tile_rows: 64, rows, cols, acts: a, out })
                    .collect();
                gemv_batch_with(k, jobs, tokens, threads);
            };
            let fresh = || shapes.iter().map(|&(rows, _)| vec![0f32; tokens * rows]).collect::<Vec<_>>();
            let (mut want, mut got) = (fresh(), fresh());
            run(&mut want, BatchKernel::Portable, 1);
            run(&mut got, kernel, 4);
            assert_eq!(got, want, "{kernel:?}");
        }
    }
}
