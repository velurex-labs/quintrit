//! Non-ternary quantized projection and embedding layers (`Q8_0`, `Q4_0`, `Q6_K`, `BF16`, `F16`).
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
}
