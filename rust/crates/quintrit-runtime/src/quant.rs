//! Non-ternary quantized projection and embedding layers (`Q8_0`, `Q4_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16`, `F16`).
//!
//! These formats are used for token embeddings, `lm_head` projections, and optional mixed-precision
//! transformer projections. Every dot product and quantization routine reproduces upstream
//! `llama.cpp` (AVX2 path) bit for bit on every CPU architecture.

use crate::dispatch::multiversion;
use crate::ops::{
    bf16_to_f32, f16_to_f32, f16_to_f32_slice, f32_to_bf16, f32_to_f16_slice, ggml_vec_dot_bf16,
    ggml_vec_dot_f16, quantize_q8_0,
};
use rayon::prelude::*;
use std::sync::Arc;

#[cfg(target_arch = "riscv64")]
#[path = "quant_rvv.rs"]
mod rvv;

/// Weights per `Q8_0` and `Q4_0` block (`ggml` `QK8_0` / `QK4_0`).
pub const QK_8_0: usize = 32;
/// Weights per `Q6_K` and `Q8_K` super-block (`ggml` `QK_K`).
pub const QK_K: usize = 256;

/// `((acc[4]+acc[0]) + (acc[6]+acc[2])) + ((acc[5]+acc[1]) + (acc[7]+acc[3]))`:
/// matches `llama.cpp`'s `hsum_float_8` (`_mm256_extractf128_ps` + `_mm_add_ps` + `_mm_movehl_ps` + `_mm_movehdup_ps`).
#[inline(always)]
fn hsum_float_8(acc: &[f32; 8]) -> f32 {
    let r = [acc[4] + acc[0], acc[5] + acc[1], acc[6] + acc[2], acc[7] + acc[3]];
    (r[0] + r[2]) + (r[1] + r[3])
}

/// Parallel row evaluation helper using the runtime's persistent worker pool.
fn parallel_rows(threads: usize, rows: usize, out: &mut [f32], eval_row: impl Fn(usize) -> f32 + Sync) {
    if threads > 1 && rows >= 256 {
        quintrit_core::threading::get_thread_pool(threads).install(|| {
            out.par_chunks_mut(256).enumerate().for_each(|(c, chunk)| {
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v = eval_row(c * 256 + i);
                }
            });
        });
    } else {
        for (r, v) in out.iter_mut().enumerate() {
            *v = eval_row(r);
        }
    }
}

// ============================================================================
// Q8_0 (32 weights/block: 2-byte f16 d + 32 i8 qs = 34 bytes)
// ============================================================================

/// Dot product of a `Q8_0` weight row (codes `w`, block scales `wd`) with `Q8_0` activations (`a`, `ad`), bit-identical
/// to ggml's `ggml_vec_dot_q8_0_q8_0` (AVX2 code path): eight integer lane sums of four products per block of 32, one
/// accumulator `acc = fma(wd * ad, lane, acc)`, and the horizontal sum of `hsum_float_8`.
pub fn dot_q8_0(w: &[i8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    assert!(w.len() == a.len() && w.len().is_multiple_of(32) && wd.len() >= w.len() / 32 && ad.len() >= a.len() / 32);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q8_0_avx512(w, wd, a, ad) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the dot-product extension is available; the lengths are checked above.
            return unsafe { dot_q8_0_neon(w, wd, a, ad) };
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if quintrit_core::simd::rvv::rvv_supported() {
            return unsafe { rvv::dot_q8_0_rvv(w, wd, a, ad) };
        }
    }
    dot_q8_0_scalar(w, wd, a, ad)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_neon(w: &[i8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_s32(0);
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for b in 0..w.len() / 32 {
            let (pw, pa) = (w.as_ptr().add(32 * b), a.as_ptr().add(32 * b));
            let d = vdupq_n_f32(*wd.get_unchecked(b) * *ad.get_unchecked(b));
            let p_lo = vcvtq_f32_s32(vdotq_s32(zero, vld1q_s8(pw), vld1q_s8(pa)));
            let p_hi = vcvtq_f32_s32(vdotq_s32(zero, vld1q_s8(pw.add(16)), vld1q_s8(pa.add(16))));
            lo = vfmaq_f32(lo, p_lo, d);
            hi = vfmaq_f32(hi, p_hi, d);
        }
        let mut acc = [0.0f32; 8];
        vst1q_f32(acc.as_mut_ptr(), lo);
        vst1q_f32(acc.as_mut_ptr().add(4), hi);
        hsum_float_8(&acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_q8_0_avx512(w: &[i8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for b in 0..w.len() / 32 {
            let wv = _mm256_loadu_si256(w.as_ptr().add(32 * b) as *const __m256i);
            let av = _mm256_loadu_si256(a.as_ptr().add(32 * b) as *const __m256i);
            let zero = _mm256_setzero_si256();
            let biased = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(wv, _mm256_set1_epi8(-128)), av);
            let lane = _mm256_sub_epi32(biased, _mm256_dpbusd_epi32(zero, _mm256_set1_epi8(-128), av));
            let d = _mm256_set1_ps(*wd.get_unchecked(b) * *ad.get_unchecked(b));
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(lane), acc);
        }
        let mut l = [0.0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), acc);
        hsum_float_8(&l)
    }
}

multiversion! {
    /// The definition of [`dot_q8_0`] (portable code). On x86-64 it runs with fused multiply-adds when the CPU has
    /// them (same bits, module `dispatch`).
    pub fn dot_q8_0_scalar(w: &[i8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        for (b, (wb, ab)) in w.chunks_exact(32).zip(a.chunks_exact(32)).enumerate() {
            let d = wd[b] * ad[b];
            for (j, lane) in acc.iter_mut().enumerate() {
                let p: i32 = (4 * j..4 * j + 4).map(|k| wb[k] as i32 * ab[k] as i32).sum();
                *lane = d.mul_add(p as f32, *lane);
            }
        }
        hsum_float_8(&acc)
    }
}

/// A `Q8_0` matrix (`rows x cols`), stored as int8 codes and one `f32` scale per 32 weights.
#[derive(Clone)]
pub struct Q8Layer {
    qs: Arc<Vec<i8>>,
    d: Arc<Vec<f32>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q8Layer {
    /// Parses a raw GGUF `Q8_0` tensor payload of `rows x cols` weights (`cols % 32 == 0`).
    pub fn from_q8_0(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_8_0) {
            return Err(format!("Q8_0 tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_8_0}"));
        }
        let expected_bytes = (rows * cols / QK_8_0) * 34;
        if data.len() != expected_bytes {
            return Err(format!("Q8_0 tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {}", data.len()));
        }
        let mut qs = Vec::with_capacity(rows * cols);
        let mut d = Vec::with_capacity(rows * cols / QK_8_0);
        for b in data.chunks_exact(34) {
            d.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            qs.extend(b[2..].iter().map(|&v| v as i8));
        }
        Ok(Self {
            qs: Arc::new(qs),
            d: Arc::new(d),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.qs.len() + self.d.len() * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Raw codes `[rows * cols]` and F16-rounded scales `[rows * cols / 32]` (for GPU upload).
    pub fn raw_parts(&self) -> (&[i8], &[f32]) {
        (&self.qs, &self.d)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values).
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let c = self.cols;
        let row_q = &self.qs[r * c..(r + 1) * c];
        let row_d = &self.d[r * (c / QK_8_0)..(r + 1) * (c / QK_8_0)];
        for (i, o) in out.iter_mut().enumerate() {
            *o = row_q[i] as f32 * row_d[i / QK_8_0];
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_0` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let mut aq = vec![0i8; self.cols];
        let mut ad = vec![0.0f32; self.cols / QK_8_0];
        quantize_q8_0(x, &mut aq, &mut ad);
        let (qs, d, cols) = (&self.qs[..], &self.d[..], self.cols);
        let nb = cols / QK_8_0;
        parallel_rows(self.num_threads, self.rows, out, |r| {
            dot_q8_0(&qs[r * cols..(r + 1) * cols], &d[r * nb..(r + 1) * nb], &aq, &ad)
        });
    }
}

// ============================================================================
// Q4_0 (32 weights/block: 2-byte f16 d + 16 nibble bytes = 18 bytes)
// ============================================================================

/// Dot product of a `Q4_0` weight row (packed nibble bytes `w`, block scales `wd`) with `Q8_0` activations (`a`, `ad`),
/// bit-identical to `llama.cpp`'s `ggml_vec_dot_q4_0_q8_0` (AVX2 code path).
pub fn dot_q4_0_q8_0(w: &[u8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    assert!(
        a.len().is_multiple_of(QK_8_0)
            && w.len() == a.len() / 2
            && wd.len() >= a.len() / QK_8_0
            && ad.len() >= a.len() / QK_8_0
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q4_0_q8_0_avx512(w, wd, a, ad) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the dot-product extension is available; the lengths are checked above.
            return unsafe { dot_q4_0_q8_0_neon(w, wd, a, ad) };
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if quintrit_core::simd::rvv::rvv_supported() {
            return unsafe { rvv::dot_q4_0_q8_0_rvv(w, wd, a, ad) };
        }
    }
    dot_q4_0_q8_0_scalar(w, wd, a, ad)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_0_q8_0_neon(w: &[u8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_s32(0);
        let mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for b in 0..a.len() / QK_8_0 {
            let qw = vld1q_u8(w.as_ptr().add(16 * b));
            let pa = a.as_ptr().add(32 * b);
            let lo_s = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qw, mask)), eight);
            let hi_s = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qw)), eight);
            let p_lo = vcvtq_f32_s32(vdotq_s32(zero, lo_s, vld1q_s8(pa)));
            let p_hi = vcvtq_f32_s32(vdotq_s32(zero, hi_s, vld1q_s8(pa.add(16))));
            let d = vdupq_n_f32(*wd.get_unchecked(b) * *ad.get_unchecked(b));
            lo = vfmaq_f32(lo, p_lo, d);
            hi = vfmaq_f32(hi, p_hi, d);
        }
        let mut acc = [0.0f32; 8];
        vst1q_f32(acc.as_mut_ptr(), lo);
        vst1q_f32(acc.as_mut_ptr().add(4), hi);
        hsum_float_8(&acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_q4_0_q8_0_avx512(w: &[u8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let low_mask = _mm256_set1_epi8(0x0F);
        let eights = _mm256_set1_epi8(8);
        let zero = _mm256_setzero_si256();
        for b in 0..a.len() / QK_8_0 {
            let tmp = _mm_loadu_si128(w.as_ptr().add(16 * b) as *const __m128i);
            let bytes = _mm256_inserti128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
            let qx_u = _mm256_and_si256(bytes, low_mask);
            let qy = _mm256_loadu_si256(a.as_ptr().add(32 * b) as *const __m256i);
            let biased = _mm256_dpbusd_epi32(zero, qx_u, qy);
            let lane = _mm256_sub_epi32(biased, _mm256_dpbusd_epi32(zero, eights, qy));
            let d = _mm256_set1_ps(*wd.get_unchecked(b) * *ad.get_unchecked(b));
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(lane), acc);
        }
        let mut l = [0.0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), acc);
        hsum_float_8(&l)
    }
}

multiversion! {
    /// The definition of [`dot_q4_0_q8_0`] (portable code). On x86-64 it runs with fused multiply-adds when the CPU
    /// has them (same bits, module `dispatch`).
    pub fn dot_q4_0_q8_0_scalar(w: &[u8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        for (b, (wb, ab)) in w.chunks_exact(16).zip(a.chunks_exact(32)).enumerate() {
            let d = wd[b] * ad[b];
            for j in 0..4 {
                let p: i32 = (4 * j..4 * j + 4)
                    .map(|k| (((wb[k] & 0x0F) as i32) - 8) * (ab[k] as i32))
                    .sum();
                acc[j] = d.mul_add(p as f32, acc[j]);
            }
            for j in 0..4 {
                let p: i32 = (4 * j..4 * j + 4)
                    .map(|k| (((wb[k] >> 4) as i32) - 8) * (ab[16 + k] as i32))
                    .sum();
                acc[4 + j] = d.mul_add(p as f32, acc[4 + j]);
            }
        }
        hsum_float_8(&acc)
    }
}

/// A `Q4_0` matrix (`rows x cols`), stored as 4-bit nibble pairs and one `f32` scale per 32 weights.
#[derive(Clone)]
pub struct Q4_0Layer {
    qs: Arc<Vec<u8>>,
    d: Arc<Vec<f32>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q4_0Layer {
    /// Parses a raw GGUF `Q4_0` tensor payload of `rows x cols` weights (`cols % 32 == 0`).
    pub fn from_q4_0(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_8_0) {
            return Err(format!("Q4_0 tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_8_0}"));
        }
        let expected_bytes = (rows * cols / QK_8_0) * 18;
        if data.len() != expected_bytes {
            return Err(format!("Q4_0 tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {}", data.len()));
        }
        let mut qs = Vec::with_capacity(rows * cols / 2);
        let mut d = Vec::with_capacity(rows * cols / QK_8_0);
        for b in data.chunks_exact(18) {
            d.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            qs.extend_from_slice(&b[2..]);
        }
        Ok(Self {
            qs: Arc::new(qs),
            d: Arc::new(d),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.qs.len() + self.d.len() * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Raw nibble bytes `[rows * cols / 2]` and F16-rounded scales `[rows * cols / 32]` (for GPU upload).
    pub fn raw_parts(&self) -> (&[u8], &[f32]) {
        (&self.qs, &self.d)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values), matching `ggml` `dequantize_row_q4_0`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_8_0;
        let row_q = &self.qs[r * (self.cols / 2)..(r + 1) * (self.cols / 2)];
        let row_d = &self.d[r * nb..(r + 1) * nb];
        for b in 0..nb {
            let d = row_d[b];
            let q = &row_q[b * 16..(b + 1) * 16];
            let y = &mut out[b * QK_8_0..(b + 1) * QK_8_0];
            for j in 0..16 {
                y[j] = ((q[j] & 0x0F) as i32 - 8) as f32 * d;
                y[16 + j] = ((q[j] >> 4) as i32 - 8) as f32 * d;
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_0` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let mut aq = vec![0i8; self.cols];
        let mut ad = vec![0.0f32; self.cols / QK_8_0];
        quantize_q8_0(x, &mut aq, &mut ad);
        let (qs, d, cols) = (&self.qs[..], &self.d[..], self.cols);
        let nb = cols / QK_8_0;
        let half_cols = cols / 2;
        parallel_rows(self.num_threads, self.rows, out, |r| {
            dot_q4_0_q8_0(&qs[r * half_cols..(r + 1) * half_cols], &d[r * nb..(r + 1) * nb], &aq, &ad)
        });
    }
}

// ============================================================================
// Q4_1 (32 weights/block: 2-byte f16 d + 2-byte f16 m + 16 nibble bytes = 20 bytes)
// ============================================================================

/// Scalar dot product of a `Q4_1` weight row (packed unsigned nibbles `w`, block scales `wd`, block mins `wm`)
/// with `Q8_0` activations (`a`, `ad`, per-block activation sums `a_sum`).
///
/// For each 32-element block `b`:
/// `sum_b = (wd[b] * ad[b]) * sum_k(q[k] * a[k]) + (wm[b] * ad[b]) * sum_k(a[k])`.
/// Matches the 8-lane `hsum_float_8` reduction order of [`dot_q4_0_q8_0_scalar`].
pub fn dot_q4_1_q8_0_scalar(w: &[u8], wd: &[f32], wm: &[f32], a: &[i8], ad: &[f32], a_sum: &[i32]) -> f32 {
    assert!(
        a.len().is_multiple_of(QK_8_0)
            && w.len() == a.len() / 2
            && wd.len() >= a.len() / QK_8_0
            && wm.len() >= a.len() / QK_8_0
            && ad.len() >= a.len() / QK_8_0
            && a_sum.len() >= a.len() / QK_8_0
    );
    let mut acc = [0.0f32; 8];
    let mut min_sum = 0.0f32;
    for (b, (wb, ab)) in w.chunks_exact(16).zip(a.chunks_exact(32)).enumerate() {
        let d = wd[b] * ad[b];
        min_sum = (wm[b] * ad[b]).mul_add(a_sum[b] as f32, min_sum);
        for j in 0..4 {
            let p: i32 = (4 * j..4 * j + 4)
                .map(|k| ((wb[k] & 0x0F) as i32) * (ab[k] as i32))
                .sum();
            acc[j] = d.mul_add(p as f32, acc[j]);
        }
        for j in 0..4 {
            let p: i32 = (4 * j..4 * j + 4)
                .map(|k| ((wb[k] >> 4) as i32) * (ab[16 + k] as i32))
                .sum();
            acc[4 + j] = d.mul_add(p as f32, acc[4 + j]);
        }
    }
    hsum_float_8(&acc) + min_sum
}

/// A `Q4_1` matrix (`rows x cols`), stored as 4-bit unsigned nibble pairs with one `f32` scale and one `f32` min
/// per 32 weights.
#[derive(Clone)]
pub struct Q4_1Layer {
    qs: Arc<Vec<u8>>,
    d: Arc<Vec<f32>>,
    m: Arc<Vec<f32>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q4_1Layer {
    /// Parses a raw GGUF `Q4_1` tensor payload of `rows x cols` weights (`cols % 32 == 0`).
    pub fn from_q4_1(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_8_0) {
            return Err(format!("Q4_1 tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_8_0}"));
        }
        let expected_bytes = (rows * cols / QK_8_0) * 20;
        if data.len() != expected_bytes {
            return Err(format!("Q4_1 tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {}", data.len()));
        }
        let mut qs = Vec::with_capacity(rows * cols / 2);
        let mut d = Vec::with_capacity(rows * cols / QK_8_0);
        let mut m = Vec::with_capacity(rows * cols / QK_8_0);
        for b in data.chunks_exact(20) {
            d.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            m.push(f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
            qs.extend_from_slice(&b[4..]);
        }
        Ok(Self {
            qs: Arc::new(qs),
            d: Arc::new(d),
            m: Arc::new(m),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.qs.len() + (self.d.len() + self.m.len()) * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values), matching `ggml` `dequantize_row_q4_1`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_8_0;
        let row_q = &self.qs[r * (self.cols / 2)..(r + 1) * (self.cols / 2)];
        let row_d = &self.d[r * nb..(r + 1) * nb];
        let row_m = &self.m[r * nb..(r + 1) * nb];
        for b in 0..nb {
            let d = row_d[b];
            let m = row_m[b];
            let q = &row_q[b * 16..(b + 1) * 16];
            let y = &mut out[b * QK_8_0..(b + 1) * QK_8_0];
            for j in 0..16 {
                y[j] = ((q[j] & 0x0F) as f32) * d + m;
                y[16 + j] = ((q[j] >> 4) as f32) * d + m;
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_0` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let nb = self.cols / QK_8_0;
        let mut aq = vec![0i8; self.cols];
        let mut ad = vec![0.0f32; nb];
        quantize_q8_0(x, &mut aq, &mut ad);
        let mut a_sum = vec![0i32; nb];
        for (b, ab) in aq.chunks_exact(QK_8_0).enumerate() {
            a_sum[b] = ab.iter().map(|&v| v as i32).sum();
        }
        let (qs, d, m, cols) = (&self.qs[..], &self.d[..], &self.m[..], self.cols);
        let half_cols = cols / 2;
        parallel_rows(self.num_threads, self.rows, out, |r| {
            dot_q4_1_q8_0_scalar(
                &qs[r * half_cols..(r + 1) * half_cols],
                &d[r * nb..(r + 1) * nb],
                &m[r * nb..(r + 1) * nb],
                &aq,
                &ad,
                &a_sum,
            )
        });
    }
}

// ============================================================================
// Q6_K (256 weights/super-block: ql[128] + qh[64] + scales[16] + f16 d = 210 bytes)
// ============================================================================

/// Quantizes `x` (length a multiple of 256) into `Q8_K` (`qs`, `bsums`, `d`),
/// bit-identical to `llama.cpp`'s `quantize_row_q8_K_ref`.
pub fn quantize_q8_k(x: &[f32], qs: &mut [i8], bsums: &mut [i16], d: &mut [f32]) {
    assert!(x.len().is_multiple_of(QK_K));
    let nb = x.len() / QK_K;
    assert!(qs.len() >= x.len() && bsums.len() >= nb * 16 && d.len() >= nb);

    for i in 0..nb {
        let xb = &x[i * QK_K..(i + 1) * QK_K];
        let qb = &mut qs[i * QK_K..(i + 1) * QK_K];
        let bb = &mut bsums[i * 16..(i + 1) * 16];

        let mut max_val = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max_val = v;
            }
        }
        if amax == 0.0 {
            d[i] = 0.0;
            qb.fill(0);
            bb.fill(0);
            continue;
        }
        let iscale = -127.0f32 / max_val;
        for (o, &v) in qb.iter_mut().zip(xb.iter()) {
            let val = iscale * v + 12_582_912.0f32;
            let q = ((val.to_bits() as i32) & 0x007f_ffff) - 0x0040_0000;
            *o = q.clamp(-128, 127) as i8;
        }
        for (j, bs) in bb.iter_mut().enumerate() {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += qb[j * 16 + ii] as i32;
            }
            *bs = sum as i16;
        }
        d[i] = 1.0f32 / iscale;
    }
}

/// Dot product of a `Q6_K` weight row with `Q8_K` activations, bit-identical to
/// `llama.cpp`'s `ggml_vec_dot_q6_K_q8_K` (AVX2 code path).
#[allow(clippy::too_many_arguments)]
pub fn dot_q6_k_q8_k(
    w_ql: &[u8],
    w_qh: &[u8],
    w_scales: &[i8],
    w_d: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = w_d.len();
    assert!(
        w_ql.len() == nb * 128
            && w_qh.len() == nb * 64
            && w_scales.len() == nb * 16
            && a_qs.len() >= nb * QK_K
            && a_bsums.len() >= nb * 16
            && a_d.len() >= nb
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q6_k_q8_k_avx2(w_ql, w_qh, w_scales, w_d, a_qs, a_bsums, a_d) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the dot-product extension is available; the lengths are checked above.
            return unsafe { dot_q6_k_q8_k_neon(w_ql, w_qh, w_scales, w_d, a_qs, a_bsums, a_d) };
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if quintrit_core::simd::rvv::rvv_supported() {
            return unsafe { rvv::dot_q6_k_q8_k_rvv(w_ql, w_qh, w_scales, w_d, a_qs, a_bsums, a_d) };
        }
    }
    dot_q6_k_q8_k_scalar(w_ql, w_qh, w_scales, w_d, a_qs, a_bsums, a_d)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q6_k_q8_k_neon(
    w_ql: &[u8],
    w_qh: &[u8],
    w_scales: &[i8],
    w_d: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let m3 = vdupq_n_u8(3);
        let m12 = vdupq_n_u8(12);
        let m48 = vdupq_n_u8(48);
        let m15 = vdupq_n_u8(15);
        let zero = vdupq_n_s32(0);
        let (mut acc_lo, mut acc_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));

        for i in 0..w_d.len() {
            let d = vdupq_n_f32(*a_d.get_unchecked(i) * *w_d.get_unchecked(i));
            let mut ql = w_ql.as_ptr().add(i * 128);
            let mut qh = w_qh.as_ptr().add(i * 64);
            let mut q8 = a_qs.as_ptr().add(i * QK_K);
            let sc_ptr = w_scales.as_ptr().add(i * 16);
            let bs_ptr = a_bsums.as_ptr().add(i * 16);

            let mut sumi_lo = vdupq_n_s32(0);
            let mut sumi_hi = vdupq_n_s32(0);
            let mut is = 0usize;

            for _ in 0..2 {
                for g in 0..2 {
                    let ql0 = vld1q_u8(ql.add(16 * g));
                    let ql1 = vld1q_u8(ql.add(32 + 16 * g));
                    let qhl = vld1q_u8(qh.add(16 * g));

                    let q4_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m15), vshlq_n_u8::<4>(vandq_u8(qhl, m3))));
                    let q4_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m15), vshlq_n_u8::<2>(vandq_u8(qhl, m12))));
                    let q4_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vandq_u8(qhl, m48)));
                    let q4_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), vshrq_n_u8::<2>(vandq_u8(qhl, vdupq_n_u8(0xC0)))));

                    let a0 = vld1q_s8(q8.add(16 * g));
                    let a1 = vld1q_s8(q8.add(32 + 16 * g));
                    let a2 = vld1q_s8(q8.add(64 + 16 * g));
                    let a3 = vld1q_s8(q8.add(96 + 16 * g));

                    let p0 = vdotq_s32(zero, q4_0, a0);
                    let p1 = vdotq_s32(zero, q4_1, a1);
                    let p2 = vdotq_s32(zero, q4_2, a2);
                    let p3 = vdotq_s32(zero, q4_3, a3);

                    let s0 = vdupq_n_s32(*sc_ptr.add(is + g) as i32);
                    let s1 = vdupq_n_s32(*sc_ptr.add(is + 2 + g) as i32);
                    let s2 = vdupq_n_s32(*sc_ptr.add(is + 4 + g) as i32);
                    let s3 = vdupq_n_s32(*sc_ptr.add(is + 6 + g) as i32);

                    let sum = vaddq_s32(vaddq_s32(vmulq_s32(p0, s0), vmulq_s32(p1, s1)), vaddq_s32(vmulq_s32(p2, s2), vmulq_s32(p3, s3)));
                    if g == 0 {
                        sumi_lo = vaddq_s32(sumi_lo, sum);
                    } else {
                        sumi_hi = vaddq_s32(sumi_hi, sum);
                    }
                }
                ql = ql.add(64);
                qh = qh.add(32);
                q8 = q8.add(128);
                is += 8;
            }

            let mut sub_lo = [0i32; 4];
            let mut sub_hi = [0i32; 4];
            for l in 0..4 {
                sub_lo[l] = ((*bs_ptr.add(2 * l) as i32 * *sc_ptr.add(2 * l) as i32)
                    + (*bs_ptr.add(2 * l + 1) as i32 * *sc_ptr.add(2 * l + 1) as i32))
                    << 5;
                let h = 4 + l;
                sub_hi[l] = ((*bs_ptr.add(2 * h) as i32 * *sc_ptr.add(2 * h) as i32)
                    + (*bs_ptr.add(2 * h + 1) as i32 * *sc_ptr.add(2 * h + 1) as i32))
                    << 5;
            }
            sumi_lo = vsubq_s32(sumi_lo, vld1q_s32(sub_lo.as_ptr()));
            sumi_hi = vsubq_s32(sumi_hi, vld1q_s32(sub_hi.as_ptr()));
            acc_lo = vfmaq_f32(acc_lo, d, vcvtq_f32_s32(sumi_lo));
            acc_hi = vfmaq_f32(acc_hi, d, vcvtq_f32_s32(sumi_hi));
        }

        let mut acc = [0.0f32; 8];
        vst1q_f32(acc.as_mut_ptr(), acc_lo);
        vst1q_f32(acc.as_mut_ptr().add(4), acc_hi);
        hsum_float_8(&acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_q8_k_avx2(
    w_ql: &[u8],
    w_qh: &[u8],
    w_scales: &[i8],
    w_d: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    use core::arch::x86_64::*;
    #[rustfmt::skip]
    const SCALE_SHUF: [u8; 128] = [
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
    ];
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m48 = _mm256_set1_epi8(48);
        let m_c0 = _mm256_set1_epi8(-64);
        let m15 = _mm256_set1_epi8(15);
        let mut acc = _mm256_setzero_ps();

        for i in 0..w_d.len() {
            let d = *a_d.get_unchecked(i) * *w_d.get_unchecked(i);
            let mut q4 = w_ql.as_ptr().add(i * 128);
            let mut qh = w_qh.as_ptr().add(i * 64);
            let mut q8 = a_qs.as_ptr().add(i * QK_K);

            let q8sums = _mm256_loadu_si256(a_bsums.as_ptr().add(i * 16) as *const __m256i);
            let scales = _mm_loadu_si128(w_scales.as_ptr().add(i * 16) as *const __m128i);
            let scales_16 = _mm256_cvtepi8_epi16(scales);
            let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

            let mut sumi = _mm256_setzero_si256();
            let mut is = 0usize;

            for _ in 0..2 {
                let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
                let q4bits2 = _mm256_loadu_si256(q4.add(32) as *const __m256i);
                let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
                q4 = q4.add(64);
                qh = qh.add(32);

                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2);
                let q4h_2 = _mm256_and_si256(q4bits_h, m48);
                let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, m_c0), 2);

                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
                q8 = q8.add(128);

                let mut p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                let mut p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                let mut p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                let mut p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                let shuf = SCALE_SHUF.as_ptr() as *const __m128i;
                let s0 = _mm_shuffle_epi8(scales, _mm_loadu_si128(shuf.add(is)));
                let s1 = _mm_shuffle_epi8(scales, _mm_loadu_si128(shuf.add(is + 1)));
                let s2 = _mm_shuffle_epi8(scales, _mm_loadu_si128(shuf.add(is + 2)));
                let s3 = _mm_shuffle_epi8(scales, _mm_loadu_si128(shuf.add(is + 3)));
                is += 4;

                p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s0), p16_0);
                p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s1), p16_1);
                p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s2), p16_2);
                p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s3), p16_3);

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
            }

            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }

        let mut l = [0.0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), acc);
        hsum_float_8(&l)
    }
}

multiversion! {
    /// The definition of [`dot_q6_k_q8_k`] (portable code). On x86-64 it runs with fused multiply-adds when the CPU
    /// has them (same bits, module `dispatch`).
    #[allow(clippy::too_many_arguments)]
    pub fn dot_q6_k_q8_k_scalar(
        w_ql: &[u8],
        w_qh: &[u8],
        w_scales: &[i8],
        w_d: &[f32],
        a_qs: &[i8],
        a_bsums: &[i16],
        a_d: &[f32],
    ) -> f32 {
        let mut acc = [0.0f32; 8];
        for i in 0..w_d.len() {
            let d = a_d[i] * w_d[i];
            let ql_b = &w_ql[i * 128..(i + 1) * 128];
            let qh_b = &w_qh[i * 64..(i + 1) * 64];
            let sc_b = &w_scales[i * 16..(i + 1) * 16];
            let q8_b = &a_qs[i * QK_K..(i + 1) * QK_K];
            let bs_b = &a_bsums[i * 16..(i + 1) * 16];

            let mut sumi = [0i32; 8];
            for j in 0..2 {
                let ql = &ql_b[j * 64..(j + 1) * 64];
                let qh = &qh_b[j * 32..(j + 1) * 32];
                let q8 = &q8_b[j * 128..(j + 1) * 128];
                let is_base = j * 8;

                for l in 0..8 {
                    let s0 = sc_b[is_base + (l / 4)] as i32;
                    let s1 = sc_b[is_base + 2 + (l / 4)] as i32;
                    let s2 = sc_b[is_base + 4 + (l / 4)] as i32;
                    let s3 = sc_b[is_base + 6 + (l / 4)] as i32;
                    let mut p0 = 0i32;
                    let mut p1 = 0i32;
                    let mut p2 = 0i32;
                    let mut p3 = 0i32;
                    for k in 0..4 {
                        let idx = 4 * l + k;
                        let u0 = ((ql[idx] & 0x0F) | ((qh[idx] & 3) << 4)) as i32;
                        let u1 = ((ql[32 + idx] & 0x0F) | (((qh[idx] >> 2) & 3) << 4)) as i32;
                        let u2 = ((ql[idx] >> 4) | (((qh[idx] >> 4) & 3) << 4)) as i32;
                        let u3 = ((ql[32 + idx] >> 4) | (((qh[idx] >> 6) & 3) << 4)) as i32;
                        p0 += u0 * (q8[idx] as i32);
                        p1 += u1 * (q8[32 + idx] as i32);
                        p2 += u2 * (q8[64 + idx] as i32);
                        p3 += u3 * (q8[96 + idx] as i32);
                    }
                    sumi[l] += p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3;
                }
            }

            for l in 0..8 {
                let sub = ((bs_b[2 * l] as i32 * sc_b[2 * l] as i32)
                    + (bs_b[2 * l + 1] as i32 * sc_b[2 * l + 1] as i32))
                    << 5;
                sumi[l] -= sub;
                acc[l] = d.mul_add(sumi[l] as f32, acc[l]);
            }
        }
        hsum_float_8(&acc)
    }
}

/// A `Q6_K` matrix (`rows x cols`), stored as 256-weight super-blocks.
#[derive(Clone)]
pub struct Q6KLayer {
    ql: Arc<Vec<u8>>,
    qh: Arc<Vec<u8>>,
    scales: Arc<Vec<i8>>,
    d: Arc<Vec<f32>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q6KLayer {
    /// Parses a raw GGUF `Q6_K` tensor payload of `rows x cols` weights (`cols % 256 == 0`).
    pub fn from_q6_k(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(format!("Q6_K tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_K}"));
        }
        let nb_total = rows * (cols / QK_K);
        let expected_bytes = nb_total * 210;
        if data.len() != expected_bytes {
            return Err(format!("Q6_K tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {}", data.len()));
        }
        let mut ql = Vec::with_capacity(nb_total * 128);
        let mut qh = Vec::with_capacity(nb_total * 64);
        let mut scales = Vec::with_capacity(nb_total * 16);
        let mut d = Vec::with_capacity(nb_total);
        for b in data.chunks_exact(210) {
            ql.extend_from_slice(&b[0..128]);
            qh.extend_from_slice(&b[128..192]);
            scales.extend(b[192..208].iter().map(|&v| v as i8));
            d.push(f16_to_f32(u16::from_le_bytes([b[208], b[209]])));
        }
        Ok(Self {
            ql: Arc::new(ql),
            qh: Arc::new(qh),
            scales: Arc::new(scales),
            d: Arc::new(d),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.ql.len() + self.qh.len() + self.scales.len() + self.d.len() * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Raw arrays `(ql, qh, scales, d)` (for GPU upload).
    pub fn raw_parts(&self) -> (&[u8], &[u8], &[i8], &[f32]) {
        (&self.ql, &self.qh, &self.scales, &self.d)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values), matching `ggml` `dequantize_row_q6_K`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_K;
        let row_b = r * nb;
        for i in 0..nb {
            let d = self.d[row_b + i];
            let mut ql = &self.ql[(row_b + i) * 128..(row_b + i + 1) * 128];
            let mut qh = &self.qh[(row_b + i) * 64..(row_b + i + 1) * 64];
            let mut sc = &self.scales[(row_b + i) * 16..(row_b + i + 1) * 16];
            let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
            for _ in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8) - 32;
                    let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                    let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                    let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                    y[l] = d * sc[is] as f32 * q1 as f32;
                    y[l + 32] = d * sc[is + 2] as f32 * q2 as f32;
                    y[l + 64] = d * sc[is + 4] as f32 * q3 as f32;
                    y[l + 96] = d * sc[is + 6] as f32 * q4 as f32;
                }
                y = &mut y[128..];
                ql = &ql[64..];
                qh = &qh[32..];
                sc = &sc[8..];
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_K` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let nb = self.cols / QK_K;
        let mut a_qs = vec![0i8; self.cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(x, &mut a_qs, &mut a_bsums, &mut a_d);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            let b0 = r * nb;
            dot_q6_k_q8_k(
                &self.ql[b0 * 128..(b0 + nb) * 128],
                &self.qh[b0 * 64..(b0 + nb) * 64],
                &self.scales[b0 * 16..(b0 + nb) * 16],
                &self.d[b0..b0 + nb],
                &a_qs,
                &a_bsums,
                &a_d,
            )
        });
    }
}

// ============================================================================
// Q2_K (256 weights/super-block: scales[16] + qs[64] + f16 d + f16 dmin = 84 bytes)
// ============================================================================

/// Scalar dot product of one `Q2_K` weight row with a `Q8_K` activation row,
/// matching `llama.cpp`'s `ggml_vec_dot_q2_K_q8_K_generic`.
pub fn dot_q2_k_q8_k_scalar(
    scales: &[u8],
    qs: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = wd.len();
    debug_assert_eq!(scales.len(), nb * 16);
    debug_assert_eq!(qs.len(), nb * 64);
    debug_assert_eq!(wdmin.len(), nb);
    debug_assert_eq!(a_qs.len(), nb * QK_K);
    debug_assert_eq!(a_bsums.len(), nb * 16);
    debug_assert_eq!(a_d.len(), nb);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let sc = &scales[i * 16..(i + 1) * 16];
        let mut q2 = &qs[i * 64..(i + 1) * 64];
        let mut q8 = &a_qs[i * QK_K..(i + 1) * QK_K];
        let bsums = &a_bsums[i * 16..(i + 1) * 16];

        let mut summs = 0i32;
        for j in 0..16 {
            summs += bsums[j] as i32 * (sc[j] >> 4) as i32;
        }

        let dall = a_d[i] * wd[i];
        let dmin = a_d[i] * wdmin[i];

        let mut isum = 0i32;
        let mut is = 0usize;
        for _k in 0..QK_K / 128 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let d0 = (sc[is] & 0x0F) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += q8[l] as i32 * ((q2[l] >> shift) & 3) as i32;
                }
                isum += d0 * isuml;

                let d1 = (sc[is] & 0x0F) as i32;
                is += 1;
                isuml = 0;
                for l in 16..32 {
                    isuml += q8[l] as i32 * ((q2[l] >> shift) & 3) as i32;
                }
                isum += d1 * isuml;

                shift += 2;
                q8 = &q8[32..];
            }
            q2 = &q2[32..];
        }
        sumf += dall * (isum as f32) - dmin * (summs as f32);
    }
    sumf
}

/// Backing storage for contiguous GGUF super-blocks: either an owned buffer or a zero-copy mmap slice.
#[derive(Clone)]
enum BlockBytes {
    Owned(Arc<Vec<u8>>),
    Mapped(quintrit_format::MappedTensor),
}

impl BlockBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(m) => m.as_ref(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Dispatched dot product of contiguous 84-byte `Q2_K` super-blocks with a `Q8_K` activation row,
/// bit-identical to [`dot_q2_k_blocks_q8_k_scalar`].
pub fn dot_q2_k_blocks_q8_k(blocks: &[u8], a_qs: &[i8], a_bsums: &[i16], a_d: &[f32]) -> f32 {
    let nb = a_d.len();
    assert!(blocks.len() == nb * 84 && a_qs.len() >= nb * QK_K && a_bsums.len() >= nb * 16);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q2_k_blocks_q8_k_avx512(blocks, a_qs, a_bsums, a_d) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the dot-product extension is available; the lengths are checked above.
            return unsafe { dot_q2_k_blocks_q8_k_neon(blocks, a_qs, a_bsums, a_d) };
        }
    }
    dot_q2_k_blocks_q8_k_scalar(blocks, a_qs, a_bsums, a_d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_q2_k_blocks_q8_k_avx512(blocks: &[u8], a_qs: &[i8], a_bsums: &[i16], a_d: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let zero = _mm256_setzero_si256();
        let mut sumf = 0.0f32;
        for i in 0..a_d.len() {
            let blk = blocks.as_ptr().add(i * 84);
            let sc = blk;
            let mut q2_ptr = blk.add(16);
            let wd = f16_to_f32(u16::from_le_bytes([*blk.add(80), *blk.add(81)]));
            let wdmin = f16_to_f32(u16::from_le_bytes([*blk.add(82), *blk.add(83)]));
            let mut q8_ptr = a_qs.as_ptr().add(i * QK_K);
            let bs_ptr = a_bsums.as_ptr().add(i * 16);

            let mut summs = 0i32;
            for j in 0..16 {
                summs += (*bs_ptr.add(j) as i32) * ((*sc.add(j) >> 4) as i32);
            }

            let ad = *a_d.get_unchecked(i);
            let dall = ad * wd;
            let dmin = ad * wdmin;

            let mut isum_v = zero;
            let mut is = 0usize;
            for _k in 0..QK_K / 128 {
                let q2_v = _mm256_loadu_si256(q2_ptr as *const __m256i);
                macro_rules! step_shift {
                    ($sh:expr) => {{
                        let w = _mm256_and_si256(_mm256_srli_epi16(q2_v, $sh), m3);
                        let a = _mm256_loadu_si256(q8_ptr as *const __m256i);
                        let p = _mm256_dpbusd_epi32(zero, w, a);
                        let d0 = (*sc.add(is) & 0x0F) as i32;
                        let d1 = (*sc.add(is + 1) & 0x0F) as i32;
                        is += 2;
                        let dv = _mm256_set_epi32(d1, d1, d1, d1, d0, d0, d0, d0);
                        isum_v = _mm256_add_epi32(isum_v, _mm256_mullo_epi32(p, dv));
                        q8_ptr = q8_ptr.add(32);
                    }};
                }
                step_shift!(0);
                step_shift!(2);
                step_shift!(4);
                step_shift!(6);
                q2_ptr = q2_ptr.add(32);
            }
            let hi = _mm256_extracti128_si256(isum_v, 1);
            let lo = _mm256_castsi256_si128(isum_v);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
            let isum = _mm_cvtsi128_si32(s1);
            sumf += dall * (isum as f32) - dmin * (summs as f32);
        }
        sumf
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q2_k_blocks_q8_k_neon(blocks: &[u8], a_qs: &[i8], a_bsums: &[i16], a_d: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let m3 = vdupq_n_u8(3);
        let zero = vdupq_n_s32(0);
        let mut sumf = 0.0f32;
        for i in 0..a_d.len() {
            let blk = blocks.as_ptr().add(i * 84);
            let sc = blk;
            let mut q2_ptr = blk.add(16);
            let wd = f16_to_f32(u16::from_le_bytes([*blk.add(80), *blk.add(81)]));
            let wdmin = f16_to_f32(u16::from_le_bytes([*blk.add(82), *blk.add(83)]));
            let mut q8_ptr = a_qs.as_ptr().add(i * QK_K);
            let bs_ptr = a_bsums.as_ptr().add(i * 16);

            let mut summs = 0i32;
            for j in 0..16 {
                summs += (*bs_ptr.add(j) as i32) * ((*sc.add(j) >> 4) as i32);
            }

            let ad = *a_d.get_unchecked(i);
            let dall = ad * wd;
            let dmin = ad * wdmin;

            let mut isum_v = zero;
            let mut is = 0usize;
            for _k in 0..QK_K / 128 {
                let q2_lo = vld1q_u8(q2_ptr);
                let q2_hi = vld1q_u8(q2_ptr.add(16));
                macro_rules! step_vec {
                    ($w_lo:expr, $w_hi:expr) => {{
                        let p_lo = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8($w_lo, m3)), vld1q_s8(q8_ptr));
                        let p_hi = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8($w_hi, m3)), vld1q_s8(q8_ptr.add(16)));
                        let d0 = (*sc.add(is) & 0x0F) as i32;
                        let d1 = (*sc.add(is + 1) & 0x0F) as i32;
                        is += 2;
                        isum_v = vaddq_s32(isum_v, vaddq_s32(vmulq_n_s32(p_lo, d0), vmulq_n_s32(p_hi, d1)));
                        q8_ptr = q8_ptr.add(32);
                    }};
                }
                step_vec!(q2_lo, q2_hi);
                step_vec!(vshrq_n_u8::<2>(q2_lo), vshrq_n_u8::<2>(q2_hi));
                step_vec!(vshrq_n_u8::<4>(q2_lo), vshrq_n_u8::<4>(q2_hi));
                step_vec!(vshrq_n_u8::<6>(q2_lo), vshrq_n_u8::<6>(q2_hi));
                q2_ptr = q2_ptr.add(32);
            }
            let isum = vaddvq_s32(isum_v);
            sumf += dall * (isum as f32) - dmin * (summs as f32);
        }
        sumf
    }
}

/// Scalar dot product of contiguous 84-byte `Q2_K` super-blocks with a `Q8_K` activation row,
/// matching `llama.cpp`'s `ggml_vec_dot_q2_K_q8_K_generic`.
pub fn dot_q2_k_blocks_q8_k_scalar(
    blocks: &[u8],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = a_d.len();
    debug_assert_eq!(blocks.len(), nb * 84);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &blocks[i * 84..(i + 1) * 84];
        let sc = &blk[0..16];
        let mut q2 = &blk[16..80];
        let wd = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let wdmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let mut q8 = &a_qs[i * QK_K..(i + 1) * QK_K];
        let bsums = &a_bsums[i * 16..(i + 1) * 16];

        let mut summs = 0i32;
        for j in 0..16 {
            summs += bsums[j] as i32 * (sc[j] >> 4) as i32;
        }

        let dall = a_d[i] * wd;
        let dmin = a_d[i] * wdmin;

        let mut isum = 0i32;
        let mut is = 0usize;
        for _k in 0..QK_K / 128 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let d0 = (sc[is] & 0x0F) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += q8[l] as i32 * ((q2[l] >> shift) & 3) as i32;
                }
                isum += d0 * isuml;

                let d1 = (sc[is] & 0x0F) as i32;
                is += 1;
                isuml = 0;
                for l in 16..32 {
                    isuml += q8[l] as i32 * ((q2[l] >> shift) & 3) as i32;
                }
                isum += d1 * isuml;

                shift += 2;
                q8 = &q8[32..];
            }
            q2 = &q2[32..];
        }
        sumf += dall * (isum as f32) - dmin * (summs as f32);
    }
    sumf
}

/// A `Q2_K` matrix (`rows x cols`), stored as contiguous 84-byte super-blocks (256 weights each).
#[derive(Clone)]
pub struct Q2KLayer {
    blocks: BlockBytes,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q2KLayer {
    /// Parses a raw GGUF `Q2_K` tensor payload of `rows x cols` weights (`cols % 256 == 0`).
    pub fn from_q2_k(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        let expected_bytes = Self::validate_shape(data.len(), rows, cols)?;
        debug_assert_eq!(data.len(), expected_bytes);
        Ok(Self {
            blocks: BlockBytes::Owned(Arc::new(data.to_vec())),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    /// Creates a zero-copy `Q2_K` layer directly over a memory-mapped tensor slice.
    pub fn from_q2_k_mapped(
        mapped: quintrit_format::MappedTensor,
        rows: usize,
        cols: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        Self::validate_shape(mapped.as_ref().len(), rows, cols)?;
        Ok(Self {
            blocks: BlockBytes::Mapped(mapped),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    fn validate_shape(len: usize, rows: usize, cols: usize) -> Result<usize, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(format!("Q2_K tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_K}"));
        }
        let nb_total = rows.checked_mul(cols / QK_K).ok_or("Q2_K dimensions overflow")?;
        let expected_bytes = nb_total.checked_mul(84).ok_or("Q2_K size overflows")?;
        if len != expected_bytes {
            return Err(format!("Q2_K tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {len}"));
        }
        Ok(expected_bytes)
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values), matching `ggml` `dequantize_row_q2_K`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_K;
        let data = self.blocks.as_slice();
        let row_bytes = nb * 84;
        let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
        for i in 0..nb {
            let blk = &row_slice[i * 84..(i + 1) * 84];
            let sc = &blk[0..16];
            let mut q = &blk[16..80];
            let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
            let min = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
            let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
            let mut is = 0usize;
            for _n in 0..QK_K / 128 {
                let mut shift = 0u32;
                for _j in 0..4 {
                    let s0 = sc[is];
                    is += 1;
                    let dl0 = d * (s0 & 0x0F) as f32;
                    let ml0 = min * (s0 >> 4) as f32;
                    for l in 0..16 {
                        y[l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                    }
                    y = &mut y[16..];

                    let s1 = sc[is];
                    is += 1;
                    let dl1 = d * (s1 & 0x0F) as f32;
                    let ml1 = min * (s1 >> 4) as f32;
                    for l in 0..16 {
                        y[l] = dl1 * ((q[l + 16] >> shift) & 3) as f32 - ml1;
                    }
                    y = &mut y[16..];

                    shift += 2;
                }
                q = &q[32..];
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_K` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let nb = self.cols / QK_K;
        let row_bytes = nb * 84;
        let data = self.blocks.as_slice();
        let mut a_qs = vec![0i8; self.cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(x, &mut a_qs, &mut a_bsums, &mut a_d);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dot_q2_k_blocks_q8_k(row_slice, &a_qs, &a_bsums, &a_d)
        });
    }
}

// ============================================================================
// Q3_K (256 weights/super-block: hmask[32] + qs[64] + scales[12] + f16 d = 110 bytes)
// ============================================================================

/// Unpacks the 16 6-bit biased scales (`0..63`, bias `-32`) from a `Q3_K` 12-byte scale field,
/// matching `llama.cpp`.
#[inline]
fn unpack_q3_k_scales(raw: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let a0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let a1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let tmp = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let u0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let u1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let u2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let u3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    let mut out = [0i8; 16];
    for (k, word) in [u0, u1, u2, u3].into_iter().enumerate() {
        for (j, b) in word.to_le_bytes().into_iter().enumerate() {
            out[k * 4 + j] = b as i8;
        }
    }
    out
}

/// Scalar dot product of one `Q3_K` weight row with a `Q8_K` activation row,
/// matching `llama.cpp`'s `ggml_vec_dot_q3_K_q8_K_generic`.
pub fn dot_q3_k_q8_k_scalar(
    hmask: &[u8],
    qs: &[u8],
    scales: &[u8],
    wd: &[f32],
    a_qs: &[i8],
    a_d: &[f32],
) -> f32 {
    let nb = wd.len();
    debug_assert_eq!(hmask.len(), nb * 32);
    debug_assert_eq!(qs.len(), nb * 64);
    debug_assert_eq!(scales.len(), nb * 12);
    debug_assert_eq!(a_qs.len(), nb * QK_K);
    debug_assert_eq!(a_d.len(), nb);

    let mut sums = [0.0f32; 8];
    let mut aux8 = [0i8; QK_K];
    for i in 0..nb {
        let mut q3 = &qs[i * 64..(i + 1) * 64];
        let hm = &hmask[i * 32..(i + 1) * 32];
        let mut q8 = &a_qs[i * QK_K..(i + 1) * QK_K];

        let mut aux32 = [0i32; 8];
        let mut a_off = 0usize;
        let mut m = 1u8;
        for _j in (0..QK_K).step_by(128) {
            for shift in [0u32, 2, 4, 6] {
                for l in 0..32 {
                    let v = ((q3[l] >> shift) & 3) as i8;
                    aux8[a_off + l] = v - if (hm[l] & m) != 0 { 0 } else { 4 };
                }
                a_off += 32;
                m <<= 1;
            }
            q3 = &q3[32..];
        }

        let sc = unpack_q3_k_scales(&scales[i * 12..(i + 1) * 12]);
        let mut a = &aux8[..];
        for &sc_j in &sc {
            let s = sc_j as i32 - 32;
            for l in 0..8 {
                let prod = (q8[l] as i16) * (a[l] as i16);
                aux32[l] += s * (prod as i32);
            }
            q8 = &q8[8..];
            a = &a[8..];
            for l in 0..8 {
                let prod = (q8[l] as i16) * (a[l] as i16);
                aux32[l] += s * (prod as i32);
            }
            q8 = &q8[8..];
            a = &a[8..];
        }

        let d = wd[i] * a_d[i];
        for l in 0..8 {
            sums[l] += d * (aux32[l] as f32);
        }
    }
    let mut sumf = 0.0f32;
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

/// Dispatched dot product of contiguous 110-byte `Q3_K` super-blocks with a `Q8_K` activation row,
/// bit-identical to [`dot_q3_k_blocks_q8_k_scalar`].
pub fn dot_q3_k_blocks_q8_k(blocks: &[u8], a_qs: &[i8], a_d: &[f32]) -> f32 {
    let nb = a_d.len();
    assert!(blocks.len() == nb * 110 && a_qs.len() >= nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q3_k_blocks_q8_k_avx512(blocks, a_qs, a_d) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON is available; the lengths are checked above.
            return unsafe { dot_q3_k_blocks_q8_k_neon(blocks, a_qs, a_d) };
        }
    }
    dot_q3_k_blocks_q8_k_scalar(blocks, a_qs, a_d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512bw")]
unsafe fn dot_q3_k_blocks_q8_k_avx512(blocks: &[u8], a_qs: &[i8], a_d: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut sums = _mm256_setzero_ps();
        let mut aux8 = [0i8; QK_K];
        for i in 0..a_d.len() {
            let blk = blocks.as_ptr().add(i * 110);
            let hm = core::slice::from_raw_parts(blk, 32);
            let mut q3 = core::slice::from_raw_parts(blk.add(32), 64);
            let sc = unpack_q3_k_scales(core::slice::from_raw_parts(blk.add(96), 12));
            let wd = f16_to_f32(u16::from_le_bytes([*blk.add(108), *blk.add(109)]));

            let mut a_off = 0usize;
            let mut m = 1u8;
            for _j in (0..QK_K).step_by(128) {
                for shift in [0u32, 2, 4, 6] {
                    for l in 0..32 {
                        let v = ((q3[l] >> shift) & 3) as i8;
                        aux8[a_off + l] = v - if (hm[l] & m) != 0 { 0 } else { 4 };
                    }
                    a_off += 32;
                    m <<= 1;
                }
                q3 = &q3[32..];
            }

            let mut aux32 = _mm256_setzero_si256();
            let mut q8_ptr = a_qs.as_ptr().add(i * QK_K);
            let mut a_ptr = aux8.as_ptr();
            for &sc_j in &sc {
                let s_v = _mm256_set1_epi32(sc_j as i32 - 32);
                let q0 = _mm256_cvtepi8_epi16(_mm_loadl_epi64(q8_ptr as *const __m128i));
                let a0 = _mm256_cvtepi8_epi16(_mm_loadl_epi64(a_ptr as *const __m128i));
                let p0 = _mm256_cvtepi16_epi32(_mm_mullo_epi16(_mm256_castsi256_si128(q0), _mm256_castsi256_si128(a0)));
                aux32 = _mm256_add_epi32(aux32, _mm256_mullo_epi32(p0, s_v));

                let q1 = _mm256_cvtepi8_epi16(_mm_loadl_epi64(q8_ptr.add(8) as *const __m128i));
                let a1 = _mm256_cvtepi8_epi16(_mm_loadl_epi64(a_ptr.add(8) as *const __m128i));
                let p1 = _mm256_cvtepi16_epi32(_mm_mullo_epi16(_mm256_castsi256_si128(q1), _mm256_castsi256_si128(a1)));
                aux32 = _mm256_add_epi32(aux32, _mm256_mullo_epi32(p1, s_v));

                q8_ptr = q8_ptr.add(16);
                a_ptr = a_ptr.add(16);
            }

            let d_v = _mm256_set1_ps(wd * *a_d.get_unchecked(i));
            sums = _mm256_add_ps(sums, _mm256_mul_ps(d_v, _mm256_cvtepi32_ps(aux32)));
        }
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), sums);
        let mut sumf = 0.0f32;
        for v in out {
            sumf += v;
        }
        sumf
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q3_k_blocks_q8_k_neon(blocks: &[u8], a_qs: &[i8], a_d: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let mut sums_lo = vdupq_n_f32(0.0);
        let mut sums_hi = vdupq_n_f32(0.0);
        let mut aux8 = [0i8; QK_K];
        for i in 0..a_d.len() {
            let blk = blocks.as_ptr().add(i * 110);
            let hm = core::slice::from_raw_parts(blk, 32);
            let mut q3 = core::slice::from_raw_parts(blk.add(32), 64);
            let sc = unpack_q3_k_scales(core::slice::from_raw_parts(blk.add(96), 12));
            let wd = f16_to_f32(u16::from_le_bytes([*blk.add(108), *blk.add(109)]));

            let mut a_off = 0usize;
            let mut m = 1u8;
            for _j in (0..QK_K).step_by(128) {
                for shift in [0u32, 2, 4, 6] {
                    for l in 0..32 {
                        let v = ((q3[l] >> shift) & 3) as i8;
                        aux8[a_off + l] = v - if (hm[l] & m) != 0 { 0 } else { 4 };
                    }
                    a_off += 32;
                    m <<= 1;
                }
                q3 = &q3[32..];
            }

            let mut aux32_lo = vdupq_n_s32(0);
            let mut aux32_hi = vdupq_n_s32(0);
            let mut q8_ptr = a_qs.as_ptr().add(i * QK_K);
            let mut a_ptr = aux8.as_ptr();
            for &sc_j in &sc {
                let s = (sc_j as i32 - 32) as i16;
                let s_v = vdup_n_s16(s);

                let p0 = vmull_s8(vld1_s8(q8_ptr), vld1_s8(a_ptr));
                aux32_lo = vmlal_s16(aux32_lo, vget_low_s16(p0), s_v);
                aux32_hi = vmlal_s16(aux32_hi, vget_high_s16(p0), s_v);

                let p1 = vmull_s8(vld1_s8(q8_ptr.add(8)), vld1_s8(a_ptr.add(8)));
                aux32_lo = vmlal_s16(aux32_lo, vget_low_s16(p1), s_v);
                aux32_hi = vmlal_s16(aux32_hi, vget_high_s16(p1), s_v);

                q8_ptr = q8_ptr.add(16);
                a_ptr = a_ptr.add(16);
            }

            let d_v = vdupq_n_f32(wd * *a_d.get_unchecked(i));
            sums_lo = vaddq_f32(sums_lo, vmulq_f32(d_v, vcvtq_f32_s32(aux32_lo)));
            sums_hi = vaddq_f32(sums_hi, vmulq_f32(d_v, vcvtq_f32_s32(aux32_hi)));
        }
        let mut out = [0.0f32; 8];
        vst1q_f32(out.as_mut_ptr(), sums_lo);
        vst1q_f32(out.as_mut_ptr().add(4), sums_hi);
        let mut sumf = 0.0f32;
        for v in out {
            sumf += v;
        }
        sumf
    }
}

/// Scalar dot product of contiguous 110-byte `Q3_K` super-blocks with a `Q8_K` activation row,
/// matching `llama.cpp`'s `ggml_vec_dot_q3_K_q8_K_generic`.
pub fn dot_q3_k_blocks_q8_k_scalar(blocks: &[u8], a_qs: &[i8], a_d: &[f32]) -> f32 {
    let nb = a_d.len();
    debug_assert_eq!(blocks.len(), nb * 110);
    let mut sums = [0.0f32; 8];
    let mut aux8 = [0i8; QK_K];
    for i in 0..nb {
        let blk = &blocks[i * 110..(i + 1) * 110];
        let hm = &blk[0..32];
        let mut q3 = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let wd = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut q8 = &a_qs[i * QK_K..(i + 1) * QK_K];

        let mut aux32 = [0i32; 8];
        let mut a_off = 0usize;
        let mut m = 1u8;
        for _j in (0..QK_K).step_by(128) {
            for shift in [0u32, 2, 4, 6] {
                for l in 0..32 {
                    let v = ((q3[l] >> shift) & 3) as i8;
                    aux8[a_off + l] = v - if (hm[l] & m) != 0 { 0 } else { 4 };
                }
                a_off += 32;
                m <<= 1;
            }
            q3 = &q3[32..];
        }

        let mut a = &aux8[..];
        for &sc_j in &sc {
            let s = sc_j as i32 - 32;
            for l in 0..8 {
                let prod = (q8[l] as i16) * (a[l] as i16);
                aux32[l] += s * (prod as i32);
            }
            q8 = &q8[8..];
            a = &a[8..];
            for l in 0..8 {
                let prod = (q8[l] as i16) * (a[l] as i16);
                aux32[l] += s * (prod as i32);
            }
            q8 = &q8[8..];
            a = &a[8..];
        }

        let d = wd * a_d[i];
        for l in 0..8 {
            sums[l] += d * (aux32[l] as f32);
        }
    }
    let mut sumf = 0.0f32;
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

/// A `Q3_K` matrix (`rows x cols`), stored as contiguous 110-byte super-blocks (256 weights each).
#[derive(Clone)]
pub struct Q3KLayer {
    blocks: BlockBytes,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Q3KLayer {
    /// Parses a raw GGUF `Q3_K` tensor payload of `rows x cols` weights (`cols % 256 == 0`).
    pub fn from_q3_k(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        Self::validate_shape(data.len(), rows, cols)?;
        Ok(Self {
            blocks: BlockBytes::Owned(Arc::new(data.to_vec())),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    /// Creates a zero-copy `Q3_K` layer directly over a memory-mapped tensor slice.
    pub fn from_q3_k_mapped(
        mapped: quintrit_format::MappedTensor,
        rows: usize,
        cols: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        Self::validate_shape(mapped.as_ref().len(), rows, cols)?;
        Ok(Self {
            blocks: BlockBytes::Mapped(mapped),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    fn validate_shape(len: usize, rows: usize, cols: usize) -> Result<usize, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(format!("Q3_K tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_K}"));
        }
        let nb_total = rows.checked_mul(cols / QK_K).ok_or("Q3_K dimensions overflow")?;
        let expected_bytes = nb_total.checked_mul(110).ok_or("Q3_K size overflows")?;
        if len != expected_bytes {
            return Err(format!("Q3_K tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {len}"));
        }
        Ok(expected_bytes)
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values), matching `ggml` `dequantize_row_q3_K`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_K;
        let data = self.blocks.as_slice();
        let row_bytes = nb * 110;
        let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
        for i in 0..nb {
            let blk = &row_slice[i * 110..(i + 1) * 110];
            let hm = &blk[0..32];
            let mut q = &blk[32..96];
            let sc = unpack_q3_k_scales(&blk[96..108]);
            let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
            let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
            let mut is = 0usize;
            let mut m = 1u8;
            for _n in 0..QK_K / 128 {
                let mut shift = 0u32;
                for _j in 0..4 {
                    let dl0 = d_all * (sc[is] as f32 - 32.0);
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l] >> shift) & 3) as i8 - if (hm[l] & m) != 0 { 0 } else { 4 };
                        y[l] = dl0 * (v as f32);
                    }
                    y = &mut y[16..];

                    let dl1 = d_all * (sc[is] as f32 - 32.0);
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l + 16] >> shift) & 3) as i8 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                        y[l] = dl1 * (v as f32);
                    }
                    y = &mut y[16..];

                    shift += 2;
                    m <<= 1;
                }
                q = &q[32..];
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_K` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let nb = self.cols / QK_K;
        let row_bytes = nb * 110;
        let data = self.blocks.as_slice();
        let mut a_qs = vec![0i8; self.cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(x, &mut a_qs, &mut a_bsums, &mut a_d);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dot_q3_k_blocks_q8_k(row_slice, &a_qs, &a_d)
        });
    }
}

// ============================================================================
// Q4_K (256 weights/super-block: f16 d + f16 dmin + scales[12] + qs[128] = 144 bytes)
// ============================================================================

/// Extracts the 6-bit scale and 6-bit min for sub-block `j` (`0..8`) of a `Q4_K` super-block,
/// matching `llama.cpp`'s `get_scale_min_k4`.
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Dispatched dot product of one `Q4_K` weight row with a `Q8_K` activation row,
/// bit-identical to [`dot_q4_k_q8_k_scalar`].
pub fn dot_q4_k_q8_k(
    qs: &[u8],
    scales: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = wd.len();
    assert!(
        qs.len() == nb * 128
            && scales.len() == nb * 12
            && wdmin.len() == nb
            && a_qs.len() >= nb * QK_K
            && a_bsums.len() >= nb * 16
            && a_d.len() >= nb
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: the features are available; the lengths are checked above.
            return unsafe { dot_q4_k_q8_k_avx512(qs, scales, wd, wdmin, a_qs, a_bsums, a_d) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the dot-product extension is available; the lengths are checked above.
            return unsafe { dot_q4_k_q8_k_neon(qs, scales, wd, wdmin, a_qs, a_bsums, a_d) };
        }
    }
    dot_q4_k_q8_k_scalar(qs, scales, wd, wdmin, a_qs, a_bsums, a_d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_q4_k_q8_k_avx512(
    qs: &[u8],
    scales: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let m15 = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();
        let mut sumf = 0.0f32;
        for i in 0..wd.len() {
            let ad = *a_d.get_unchecked(i);
            let d = ad * *wd.get_unchecked(i);
            let dmin = ad * *wdmin.get_unchecked(i);
            let sc_bytes = &scales[i * 12..(i + 1) * 12];
            let mut sc = [0u8; 8];
            let mut mins = [0u8; 8];
            for j in 0..8 {
                let (s, m) = get_scale_min_k4(j, sc_bytes);
                sc[j] = s;
                mins[j] = m;
            }
            let mut sum_m = 0i32;
            for j in 0..8 {
                let bsum32 = a_bsums[i * 16 + 2 * j] as i32 + a_bsums[i * 16 + 2 * j + 1] as i32;
                sum_m += mins[j] as i32 * bsum32;
            }
            let mut sum_q_v = zero;
            for g in 0..4 {
                let q4_v = _mm256_loadu_si256(qs.as_ptr().add(i * 128 + g * 32) as *const __m256i);
                let lo = _mm256_and_si256(q4_v, m15);
                let hi = _mm256_and_si256(_mm256_srli_epi16(q4_v, 4), m15);
                let a0 = _mm256_loadu_si256(a_qs.as_ptr().add(i * QK_K + g * 64) as *const __m256i);
                let a1 = _mm256_loadu_si256(a_qs.as_ptr().add(i * QK_K + g * 64 + 32) as *const __m256i);
                let p0 = _mm256_dpbusd_epi32(zero, lo, a0);
                let p1 = _mm256_dpbusd_epi32(zero, hi, a1);
                sum_q_v = _mm256_add_epi32(sum_q_v, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[2 * g] as i32)));
                sum_q_v = _mm256_add_epi32(sum_q_v, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[2 * g + 1] as i32)));
            }
            let hi = _mm256_extracti128_si256(sum_q_v, 1);
            let lo = _mm256_castsi256_si128(sum_q_v);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
            let sum_q = _mm_cvtsi128_si32(s1);
            sumf += d * (sum_q as f32) - dmin * (sum_m as f32);
        }
        sumf
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_q8_k_neon(
    qs: &[u8],
    scales: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let m15 = vdupq_n_u8(0x0F);
        let zero = vdupq_n_s32(0);
        let mut sumf = 0.0f32;
        for i in 0..wd.len() {
            let ad = *a_d.get_unchecked(i);
            let d = ad * *wd.get_unchecked(i);
            let dmin = ad * *wdmin.get_unchecked(i);
            let sc_bytes = &scales[i * 12..(i + 1) * 12];
            let mut sc = [0u8; 8];
            let mut mins = [0u8; 8];
            for j in 0..8 {
                let (s, m) = get_scale_min_k4(j, sc_bytes);
                sc[j] = s;
                mins[j] = m;
            }
            let mut sum_m = 0i32;
            for j in 0..8 {
                let bsum32 = a_bsums[i * 16 + 2 * j] as i32 + a_bsums[i * 16 + 2 * j + 1] as i32;
                sum_m += mins[j] as i32 * bsum32;
            }
            let mut sum_q_v = zero;
            for g in 0..4 {
                let q4_ptr = qs.as_ptr().add(i * 128 + g * 32);
                let q8_ptr = a_qs.as_ptr().add(i * QK_K + g * 64);
                let q0 = vld1q_u8(q4_ptr);
                let q1 = vld1q_u8(q4_ptr.add(16));
                let p_lo = vaddq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q0, m15)), vld1q_s8(q8_ptr)),
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q1, m15)), vld1q_s8(q8_ptr.add(16))),
                );
                let p_hi = vaddq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), vld1q_s8(q8_ptr.add(32))),
                    vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)), vld1q_s8(q8_ptr.add(48))),
                );
                sum_q_v = vaddq_s32(sum_q_v, vmulq_n_s32(p_lo, sc[2 * g] as i32));
                sum_q_v = vaddq_s32(sum_q_v, vmulq_n_s32(p_hi, sc[2 * g + 1] as i32));
            }
            let sum_q = vaddvq_s32(sum_q_v);
            sumf += d * (sum_q as f32) - dmin * (sum_m as f32);
        }
        sumf
    }
}

/// Scalar dot product of one `Q4_K` weight row with a `Q8_K` activation row.
pub fn dot_q4_k_q8_k_scalar(
    qs: &[u8],
    scales: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    dot_qk_q8_k_scalar::<false>(qs, &[], scales, wd, wdmin, a_qs, a_bsums, a_d)
}

fn dot_qk_q8_k_scalar<const Q5: bool>(
    qs: &[u8],
    high_bits: &[u8],
    scales: &[u8],
    wd: &[f32],
    wdmin: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = wd.len();
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = a_d[i] * wd[i];
        let dmin = a_d[i] * wdmin[i];
        let sc_bytes = &scales[i * 12..(i + 1) * 12];
        let mut sc = [0u8; 8];
        let mut mins = [0u8; 8];
        for j in 0..8 {
            let (s, m) = get_scale_min_k4(j, sc_bytes);
            sc[j] = s;
            mins[j] = m;
        }
        let mut sum_m = 0i32;
        for j in 0..8 {
            let bsum32 = a_bsums[i * 16 + 2 * j] as i32 + a_bsums[i * 16 + 2 * j + 1] as i32;
            sum_m += mins[j] as i32 * bsum32;
        }
        let mut sum_q = 0i32;
        for g in 0..4 {
            let q4 = &qs[i * 128 + g * 32..i * 128 + (g + 1) * 32];
            let q8 = &a_qs[i * QK_K + g * 64..i * QK_K + (g + 1) * 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let high = if Q5 { high_bits[i * 32 + l] >> (2 * g) } else { 0 };
                s1 += ((q4[l] & 0x0F) | ((high & 1) << 4)) as i32 * q8[l] as i32;
                s2 += ((q4[l] >> 4) | ((high & 2) << 3)) as i32 * q8[32 + l] as i32;
            }
            sum_q += sc[2 * g] as i32 * s1 + sc[2 * g + 1] as i32 * s2;
        }
        sumf += d * (sum_q as f32) - dmin * (sum_m as f32);
    }
    sumf
}

/// A `Q4_K` or `Q5_K` matrix stored as 256-weight super-blocks.
#[derive(Clone)]
pub struct K45Layer {
    qs: Arc<Vec<u8>>,
    high_bits: Arc<Vec<u8>>,
    scales: Arc<Vec<u8>>,
    d: Arc<Vec<f32>>,
    dmin: Arc<Vec<f32>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

/// Compatibility name for the existing Q4_K matrix API.
pub type Q4KLayer = K45Layer;

impl K45Layer {
    /// Parses a raw GGUF `Q4_K` tensor payload of `rows x cols` weights (`cols % 256 == 0`).
    pub fn from_q4_k(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        Self::from_bytes(data, rows, cols, num_threads, 0)
    }

    /// Parses GGUF `Q5_K` blocks with a 32-byte fifth-bit plane.
    pub fn from_q5_k(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        Self::from_bytes(data, rows, cols, num_threads, 32)
    }

    fn from_bytes(data: &[u8], rows: usize, cols: usize, num_threads: usize, high_bytes: usize) -> Result<Self, String> {
        let kind = if high_bytes == 0 { "Q4_K" } else { "Q5_K" };
        if rows == 0 || cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(format!("{kind} tensor ({rows} x {cols}) needs non-zero dimensions with cols a multiple of {QK_K}"));
        }
        let block_bytes = 144 + high_bytes;
        let nb_total = rows.checked_mul(cols / QK_K).ok_or("K-quant dimensions overflow")?;
        let expected_bytes = nb_total.checked_mul(block_bytes).ok_or("K-quant size overflows")?;
        if data.len() != expected_bytes {
            return Err(format!("{kind} tensor ({rows} x {cols}) needs {expected_bytes} bytes, got {}", data.len()));
        }
        let mut d = Vec::with_capacity(nb_total);
        let mut dmin = Vec::with_capacity(nb_total);
        let mut scales = Vec::with_capacity(nb_total * 12);
        let mut qs = Vec::with_capacity(nb_total * 128);
        let mut high_bits = Vec::with_capacity(nb_total * high_bytes);
        for b in data.chunks_exact(block_bytes) {
            d.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            dmin.push(f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
            scales.extend_from_slice(&b[4..16]);
            high_bits.extend_from_slice(&b[16..16 + high_bytes]);
            qs.extend_from_slice(&b[16 + high_bytes..]);
        }
        Ok(Self {
            qs: Arc::new(qs),
            high_bits: Arc::new(high_bits),
            scales: Arc::new(scales),
            d: Arc::new(d),
            dmin: Arc::new(dmin),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.qs.len() + self.high_bits.len() + self.scales.len() + (self.d.len() + self.dmin.len()) * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Writes the dequantized row `r` into `out` (`cols` values).
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let nb = self.cols / QK_K;
        let row_b = r * nb;
        for i in 0..nb {
            let d = self.d[row_b + i];
            let min = self.dmin[row_b + i];
            let sc_bytes = &self.scales[(row_b + i) * 12..(row_b + i + 1) * 12];
            let qs = &self.qs[(row_b + i) * 128..(row_b + i + 1) * 128];
            let y = &mut out[i * QK_K..(i + 1) * QK_K];
            for g in 0..4 {
                let (sc1, m1) = get_scale_min_k4(2 * g, sc_bytes);
                let (sc2, m2) = get_scale_min_k4(2 * g + 1, sc_bytes);
                let d1 = d * (sc1 as f32);
                let min1 = min * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = min * (m2 as f32);
                let q = &qs[g * 32..(g + 1) * 32];
                let dst = &mut y[g * 64..(g + 1) * 64];
                for l in 0..32 {
                    let high = if self.high_bits.is_empty() { 0 } else { self.high_bits[(row_b + i) * 32 + l] >> (2 * g) };
                    dst[l] = d1 * (((q[l] & 0x0F) | ((high & 1) << 4)) as f32) - min1;
                    dst[32 + l] = d2 * (((q[l] >> 4) | ((high & 2) << 3)) as f32) - min2;
                }
            }
        }
    }

    /// Computes `out = W * x`, quantizing `x` to `Q8_K` on the fly.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let nb = self.cols / QK_K;
        let mut a_qs = vec![0i8; self.cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(x, &mut a_qs, &mut a_bsums, &mut a_d);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            let b0 = r * nb;
            let qs = &self.qs[b0 * 128..(b0 + nb) * 128];
            let sc = &self.scales[b0 * 12..(b0 + nb) * 12];
            let d = &self.d[b0..b0 + nb];
            let dmin = &self.dmin[b0..b0 + nb];
            if self.high_bits.is_empty() {
                dot_q4_k_q8_k(qs, sc, d, dmin, &a_qs, &a_bsums, &a_d)
            } else {
                let high = &self.high_bits[b0 * 32..(b0 + nb) * 32];
                dot_qk_q8_k_scalar::<true>(qs, high, sc, d, dmin, &a_qs, &a_bsums, &a_d)
            }
        });
    }
}

// ============================================================================
// BF16 / F16 dense matrices
// ============================================================================

/// A `BF16` matrix (`rows x cols`), stored as raw 16-bit bfloat16 bit patterns.
#[derive(Clone)]
pub struct Bf16Layer {
    weights: Arc<Vec<u16>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl Bf16Layer {
    pub fn from_bf16_bytes(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err(format!("BF16 tensor ({rows} x {cols}) has empty dimension"));
        }
        let expected = rows * cols * 2;
        if data.len() != expected {
            return Err(format!("BF16 tensor ({rows} x {cols}) needs {expected} bytes, got {}", data.len()));
        }
        let weights: Vec<u16> = data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Self {
            weights: Arc::new(weights),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights.len() * std::mem::size_of::<u16>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Raw BF16 bit patterns `[rows * cols]` (for GPU upload).
    pub fn raw_bits(&self) -> &[u16] {
        &self.weights
    }

    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        for (o, &w) in out.iter_mut().zip(&self.weights[r * self.cols..(r + 1) * self.cols]) {
            *o = bf16_to_f32(w);
        }
    }

    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let xb: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
        let (w, cols) = (&self.weights[..], self.cols);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            ggml_vec_dot_bf16(&w[r * cols..(r + 1) * cols], &xb)
        });
    }
}

/// An `F16` matrix (`rows x cols`), stored as raw 16-bit IEEE 754 half-precision bit patterns.
#[derive(Clone)]
pub struct F16Layer {
    weights: Arc<Vec<u16>>,
    rows: usize,
    cols: usize,
    num_threads: usize,
}

impl F16Layer {
    pub fn from_f16_bytes(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err(format!("F16 tensor ({rows} x {cols}) has empty dimension"));
        }
        let expected = rows * cols * 2;
        if data.len() != expected {
            return Err(format!("F16 tensor ({rows} x {cols}) needs {expected} bytes, got {}", data.len()));
        }
        let weights: Vec<u16> = data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Self {
            weights: Arc::new(weights),
            rows,
            cols,
            num_threads: num_threads.max(1),
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights.len() * std::mem::size_of::<u16>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bits(&self) -> &[u16] {
        &self.weights
    }

    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        f16_to_f32_slice(&self.weights[r * self.cols..(r + 1) * self.cols], out);
    }

    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let mut x16 = vec![0u16; self.cols];
        f32_to_f16_slice(x, &mut x16);
        let (w, cols) = (&self.weights[..], self.cols);
        parallel_rows(self.num_threads, self.rows, out, |r| {
            ggml_vec_dot_f16(&x16, &w[r * cols..(r + 1) * cols])
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiversion_quant_dots_match_baseline() {
        let nb = 3usize;
        let n = nb * QK_K;
        let w8: Vec<i8> = (0..n).map(|i| ((i as i32 * 17 % 200) - 100) as i8).collect();
        let a8: Vec<i8> = (0..n).map(|i| ((i as i32 * 29 % 200) - 100) as i8).collect();
        let wd8: Vec<f32> = (0..n / 32).map(|b| 0.01 * ((b + 1) as f32)).collect();
        let ad8: Vec<f32> = (0..n / 32).map(|b| -0.02 * ((b % 5 + 1) as f32)).collect();
        let r8 = dot_q8_0(&w8, &wd8, &a8, &ad8).to_bits();

        let w4: Vec<u8> = (0..n / 2).map(|i| ((i * 37) & 0xFF) as u8).collect();
        let r4 = dot_q4_0_q8_0(&w4, &wd8, &a8, &ad8).to_bits();

        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin() * 3.0).collect();
        let mut aq = vec![0i8; n];
        let mut bsums = vec![0i16; nb * 16];
        let mut adk = vec![0.0f32; nb];
        quantize_q8_k(&x, &mut aq, &mut bsums, &mut adk);
        let w_ql: Vec<u8> = (0..nb * 128).map(|i| (i * 19) as u8).collect();
        let w_qh: Vec<u8> = (0..nb * 64).map(|i| (i * 23) as u8).collect();
        let w_sc: Vec<i8> = (0..nb * 16).map(|i| ((i as i32 * 11 % 60) - 30) as i8).collect();
        let w_dk: Vec<f32> = (0..nb).map(|b| 0.015 * ((b + 1) as f32)).collect();
        let r6 = dot_q6_k_q8_k(&w_ql, &w_qh, &w_sc, &w_dk, &aq, &bsums, &adk).to_bits();

        assert_eq!(r8, dot_q8_0_scalar(&w8, &wd8, &a8, &ad8).to_bits());
        assert_eq!(r4, dot_q4_0_q8_0_scalar(&w4, &wd8, &a8, &ad8).to_bits());
        assert_eq!(r6, dot_q6_k_q8_k_scalar(&w_ql, &w_qh, &w_sc, &w_dk, &aq, &bsums, &adk).to_bits());
        #[cfg(target_arch = "x86_64")]
        crate::dispatch::with_baseline(|| {
            assert_eq!(r8, dot_q8_0_scalar(&w8, &wd8, &a8, &ad8).to_bits());
            assert_eq!(r4, dot_q4_0_q8_0_scalar(&w4, &wd8, &a8, &ad8).to_bits());
            assert_eq!(r6, dot_q6_k_q8_k_scalar(&w_ql, &w_qh, &w_sc, &w_dk, &aq, &bsums, &adk).to_bits());
        });
    }

    #[test]
    fn q4_1_matches_dequantized_oracle() {
        let rows = 3usize;
        let cols = 64usize;
        let nb = cols / QK_8_0;
        let mut raw = Vec::with_capacity(rows * nb * 20);
        for r in 0..rows {
            for b in 0..nb {
                let d_bits = crate::ops::f32_to_f16(0.05 * ((r * nb + b + 1) as f32));
                let m_bits = crate::ops::f32_to_f16(-0.3 + 0.1 * ((r + b) as f32));
                raw.extend_from_slice(&d_bits.to_le_bytes());
                raw.extend_from_slice(&m_bits.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 7 + b * 3 + j) & 0x0F) as u8;
                    let hi = ((r * 5 + b * 11 + j * 2) & 0x0F) as u8;
                    raw.push(lo | (hi << 4));
                }
            }
        }
        let layer = Q4_1Layer::from_q4_1(&raw, rows, cols, 1).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).cos() * 2.0).collect();
        let mut out = vec![0.0f32; rows];
        layer.forward_f32(&x, &mut out);

        let mut aq = vec![0i8; cols];
        let mut ad = vec![0.0f32; nb];
        quantize_q8_0(&x, &mut aq, &mut ad);
        let mut deq_x = vec![0.0f32; cols];
        for b in 0..nb {
            for k in 0..QK_8_0 {
                deq_x[b * QK_8_0 + k] = (aq[b * QK_8_0 + k] as f32) * ad[b];
            }
        }

        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            layer.dequantize_row(r, &mut w_row);
            let oracle: f64 = w_row.iter().zip(deq_x.iter()).map(|(&w, &a)| (w as f64) * (a as f64)).sum();
            let err = (out[r] as f64 - oracle).abs();
            assert!(err < 1e-4, "row {r}: got {}, oracle {oracle}, err {err}", out[r]);
        }
    }

    #[test]
    fn q5_k_uses_all_fifth_bit_planes() {
        let mut block = [0u8; 176];
        block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&crate::ops::f32_to_f16(0.5).to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(2);
        block[12..16].fill(0x21);
        for (i, high) in block[16..48].iter_mut().enumerate() {
            *high = 1 << (i % 8);
        }
        block[48..].fill(0x73);
        let layer = K45Layer::from_q5_k(&block, 1, 256, 1).unwrap();
        let mut row = [0.0; 256];
        layer.dequantize_row(0, &mut row);
        for group in 0..8 {
            for i in 0..32 {
                let low = if group % 2 == 0 { 3.0 } else { 7.0 };
                let high = if group == i % 8 { 16.0 } else { 0.0 };
                assert_eq!(row[group * 32 + i], low + high - 1.0);
            }
        }
        let mut out = [0.0];
        layer.forward_f32(&[1.0; 256], &mut out);
        assert!((out[0] - row.iter().sum::<f32>()).abs() < 0.0002);
        assert!(K45Layer::from_q5_k(&block[..175], 1, 256, 1).is_err());
    }

    #[test]
    fn q4_k_matches_dequantized_oracle() {
        let rows = 3usize;
        let cols = 512usize;
        let nb = cols / QK_K;
        let mut raw = Vec::with_capacity(rows * nb * 144);
        for r in 0..rows {
            for b in 0..nb {
                let d_bits = crate::ops::f32_to_f16(0.015 * ((r * nb + b + 1) as f32));
                let dmin_bits = crate::ops::f32_to_f16(0.01 * ((r + b + 1) as f32));
                raw.extend_from_slice(&d_bits.to_le_bytes());
                raw.extend_from_slice(&dmin_bits.to_le_bytes());
                for j in 0..12 {
                    raw.push(((r * 37 + b * 19 + j * 13 + 7) & 0xFF) as u8);
                }
                for j in 0..128 {
                    let lo = ((r * 7 + b * 3 + j) & 0x0F) as u8;
                    let hi = ((r * 5 + b * 11 + j * 3) & 0x0F) as u8;
                    raw.push(lo | (hi << 4));
                }
            }
        }
        let layer = Q4KLayer::from_q4_k(&raw, rows, cols, 1).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let mut out = vec![0.0f32; rows];
        layer.forward_f32(&x, &mut out);

        let mut a_qs = vec![0i8; cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(&x, &mut a_qs, &mut a_bsums, &mut a_d);
        let mut deq_x = vec![0.0f32; cols];
        for b in 0..nb {
            for k in 0..QK_K {
                deq_x[b * QK_K + k] = (a_qs[b * QK_K + k] as f32) * a_d[b];
            }
        }

        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            layer.dequantize_row(r, &mut w_row);
            let oracle: f64 = w_row.iter().zip(deq_x.iter()).map(|(&w, &a)| (w as f64) * (a as f64)).sum();
            let err = (out[r] as f64 - oracle).abs();
            assert!(err < 1e-3, "row {r}: got {}, oracle {oracle}, err {err}", out[r]);

            let b0 = r * nb;
            let got = dot_q4_k_q8_k(
                &layer.qs[b0 * 128..(b0 + nb) * 128],
                &layer.scales[b0 * 12..(b0 + nb) * 12],
                &layer.d[b0..b0 + nb],
                &layer.dmin[b0..b0 + nb],
                &a_qs,
                &a_bsums,
                &a_d,
            );
            let expected = dot_q4_k_q8_k_scalar(
                &layer.qs[b0 * 128..(b0 + nb) * 128],
                &layer.scales[b0 * 12..(b0 + nb) * 12],
                &layer.d[b0..b0 + nb],
                &layer.dmin[b0..b0 + nb],
                &a_qs,
                &a_bsums,
                &a_d,
            );
            assert_eq!(got.to_bits(), expected.to_bits(), "Q4_K row {r} SIMD vs scalar mismatch");
        }
    }

    #[test]
    fn q2_k_matches_dequantized_oracle() {
        let rows = 3usize;
        let cols = 512usize;
        let nb = cols / QK_K;
        let mut raw = Vec::with_capacity(rows * nb * 84);
        for r in 0..rows {
            for b in 0..nb {
                for j in 0..16 {
                    raw.push(((r * 29 + b * 17 + j * 13 + 5) & 0xFF) as u8);
                }
                for j in 0..64 {
                    raw.push(((r * 7 + b * 11 + j * 37 + 3) & 0xFF) as u8);
                }
                let d_bits = crate::ops::f32_to_f16(0.012 * ((r * nb + b + 1) as f32));
                let dmin_bits = crate::ops::f32_to_f16(0.008 * ((r + b + 1) as f32));
                raw.extend_from_slice(&d_bits.to_le_bytes());
                raw.extend_from_slice(&dmin_bits.to_le_bytes());
            }
        }
        let layer = Q2KLayer::from_q2_k(&raw, rows, cols, 1).unwrap();
        assert_eq!(layer.shape(), (rows, cols));
        assert!(Q2KLayer::from_q2_k(&raw[..raw.len() - 1], rows, cols, 1).is_err());

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
        let mut out = vec![0.0f32; rows];
        layer.forward_f32(&x, &mut out);

        let mut a_qs = vec![0i8; cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(&x, &mut a_qs, &mut a_bsums, &mut a_d);
        let mut deq_x = vec![0.0f32; cols];
        for b in 0..nb {
            for k in 0..QK_K {
                deq_x[b * QK_K + k] = (a_qs[b * QK_K + k] as f32) * a_d[b];
            }
        }

        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            layer.dequantize_row(r, &mut w_row);
            let oracle: f64 = w_row.iter().zip(deq_x.iter()).map(|(&w, &a)| (w as f64) * (a as f64)).sum();
            let err = (out[r] as f64 - oracle).abs();
            assert!(err < 1e-3, "row {r}: got {}, oracle {oracle}, err {err}", out[r]);

            let row_slice = &raw[r * nb * 84..(r + 1) * nb * 84];
            let got = dot_q2_k_blocks_q8_k(row_slice, &a_qs, &a_bsums, &a_d);
            let expected = dot_q2_k_blocks_q8_k_scalar(row_slice, &a_qs, &a_bsums, &a_d);
            assert_eq!(got.to_bits(), expected.to_bits(), "Q2_K row {r} SIMD vs scalar mismatch");
        }
    }

    #[test]
    fn q3_k_matches_dequantized_oracle() {
        let rows = 3usize;
        let cols = 512usize;
        let nb = cols / QK_K;
        let mut raw = Vec::with_capacity(rows * nb * 110);
        for r in 0..rows {
            for b in 0..nb {
                for j in 0..32 {
                    raw.push(((r * 41 + b * 23 + j * 19 + 11) & 0xFF) as u8);
                }
                for j in 0..64 {
                    raw.push(((r * 13 + b * 7 + j * 31 + 3) & 0xFF) as u8);
                }
                for j in 0..12 {
                    raw.push(((r * 53 + b * 29 + j * 17 + 9) & 0xFF) as u8);
                }
                let d_bits = crate::ops::f32_to_f16(0.004 * ((r * nb + b + 1) as f32));
                raw.extend_from_slice(&d_bits.to_le_bytes());
            }
        }
        let layer = Q3KLayer::from_q3_k(&raw, rows, cols, 1).unwrap();
        assert_eq!(layer.shape(), (rows, cols));
        assert!(Q3KLayer::from_q3_k(&raw[..raw.len() - 1], rows, cols, 1).is_err());

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos() * 2.5).collect();
        let mut out = vec![0.0f32; rows];
        layer.forward_f32(&x, &mut out);

        let mut a_qs = vec![0i8; cols];
        let mut a_bsums = vec![0i16; nb * 16];
        let mut a_d = vec![0.0f32; nb];
        quantize_q8_k(&x, &mut a_qs, &mut a_bsums, &mut a_d);
        let mut deq_x = vec![0.0f32; cols];
        for b in 0..nb {
            for k in 0..QK_K {
                deq_x[b * QK_K + k] = (a_qs[b * QK_K + k] as f32) * a_d[b];
            }
        }

        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            layer.dequantize_row(r, &mut w_row);
            let oracle: f64 = w_row.iter().zip(deq_x.iter()).map(|(&w, &a)| (w as f64) * (a as f64)).sum();
            let err = (out[r] as f64 - oracle).abs();
            assert!(err < 1e-3, "row {r}: got {}, oracle {oracle}, err {err}", out[r]);

            let row_slice = &raw[r * nb * 110..(r + 1) * nb * 110];
            let got = dot_q3_k_blocks_q8_k(row_slice, &a_qs, &a_d);
            let expected = dot_q3_k_blocks_q8_k_scalar(row_slice, &a_qs, &a_d);
            assert_eq!(got.to_bits(), expected.to_bits(), "Q3_K row {r} SIMD vs scalar mismatch");
        }
    }
}
