//! Unified layer abstractions and multi-paradigm ternary GEMV dispatchers.
//!
//! Wraps the Quintrit velurex encoding kernels (1.60 bpw / 5 trits per byte) behind a standardized
//! interface and transcodes GGUF ternary weights (for example `I2_S`) into their in-memory layout.

use serde::{Deserialize, Serialize};

/// Supported ternary GEMV kernel implementations.
///
/// Both kernels use the velurex encoding (5 trits per byte, 1.60 bpw) and differ in the instruction
/// set and the tile height of the weight layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TernaryKernelType {
    /// Quintrit activation lookup-table kernel: 5 trits per byte (1.60 bpw, velurex encoding),
    /// 32-row tiles, AVX2 / NEON.
    QuintritLut,
    /// Quintrit 64-row tiled activation lookup-table kernel with AVX-512 VNNI / VBMI: 5 trits per
    /// byte (1.60 bpw, velurex encoding).
    QuintritLutAVX512,
    /// Microsoft BitNet planar multiply-add kernel: 4 trits per byte (2.00 bpw), AVX2 / NEON. A comparison
    /// baseline from the crate `quintrit-bitnet`; available with the cargo feature `bitnet-baseline`.
    #[cfg(feature = "bitnet-baseline")]
    BitnetMad,
    /// The BitNet multiply-add kernel widened to AVX-512 (Microsoft ships no AVX-512 kernel): 4 trits per byte
    /// (2.00 bpw). Available with the cargo feature `bitnet-baseline`.
    #[cfg(feature = "bitnet-baseline")]
    BitnetMad512,
    /// Quintrit block-scaled kernel for weights with one scale per 64 weights (llama.cpp `Q2_0`): 5 trits per byte
    /// (velurex encoding) plus the scales, activations quantized in blocks of 32 (`Q8_0`). Chosen by the loader for
    /// such tensors whatever kernel was requested; it reproduces llama.cpp's `Q2_0 x Q8_0` dot product bit for bit.
    QuintritBlockScaled,
}

impl TernaryKernelType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::QuintritLut => "QuintritLut",
            Self::QuintritLutAVX512 => "QuintritLutAVX512",
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad => "BitnetMad",
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad512 => "BitnetMad512",
            Self::QuintritBlockScaled => "QuintritBlockScaled",
        }
    }

    /// Largest positive code the activation quantizer may emit for this kernel.
    ///
    /// The Quintrit LUT kernels run on a hi/lo split of the activations, so they are exact for the
    /// full int8 range and use 127 levels.
    pub fn activation_quant_levels(&self) -> f32 {
        match self {
            Self::QuintritLut | Self::QuintritLutAVX512 | Self::QuintritBlockScaled => 127.0,
            // BitNet's reference runtime quantizes the activations of its multiply-add kernel to 127 levels.
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad | Self::BitnetMad512 => 127.0,
        }
    }

    pub fn bpw(&self) -> f32 {
        match self {
            Self::QuintritLut | Self::QuintritLutAVX512 => 1.6,
            // 1.6 bits of trits plus one f32 scale per 64 weights.
            Self::QuintritBlockScaled => 2.1,
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad | Self::BitnetMad512 => 2.0,
        }
    }
}

/// Common trait for all ternary Matrix-Vector (GEMV) projection layers.
pub trait TernaryGemvLayer: Send + Sync {
    /// Computes $y = \alpha \beta \cdot (W \cdot x)$, where $x$ is 8-bit quantized activation.
    fn forward(&self, activations: &[i8], act_scale: f32, out: &mut [f32]);

    /// Returns the kernel architecture used by this layer.
    fn kernel_type(&self) -> TernaryKernelType;

    /// Memory footprint of packed weights in bytes.
    fn memory_bytes(&self) -> usize;

    /// Returns matrix dimensions: `(rows, cols)` = `(N, K)`.
    fn shape(&self) -> (usize, usize);

    /// Floating-point weight scale factor $\alpha$.
    fn weight_scale(&self) -> f32;
}

// ============================================================================
// Quintrit Activation-LUT Layer (1.60 bpw, 32-row tiled velurex encoding)
// ============================================================================

/// Projection layer using Quintrit's high-performance 1.60 bpw GEMV kernel.
#[derive(Clone)]
pub struct QuintritLayer {
    transformed_weights: Vec<u8>,
    rows: usize,
    cols: usize,
    weight_scale: f32,
    num_threads: usize,
}

impl QuintritLayer {
    pub fn new(transformed_weights: Vec<u8>, rows: usize, cols: usize, weight_scale: f32, num_threads: usize) -> Self {
        Self {
            transformed_weights,
            rows,
            cols,
            weight_scale,
            num_threads: num_threads.max(1),
        }
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    /// Computes the scaled GEMV from a wide activation table (`[lo | hi]`, see
    /// [`quintrit_core::lut::build_activation_lut_wide_into`]).
    ///
    /// The kernel runs once per half; every table entry then stays tiny, so the result is exact for
    /// the full int8 activation range: `W x = W lo + 16 * (W hi)`.
    pub fn forward_with_lut(&self, wide_qlut: &[i8], act_scale: f32, out: &mut [f32]) {
        assert_eq!(out.len(), self.rows);
        assert_eq!(
            wide_qlut.len(),
            quintrit_core::lut::wide_activation_lut_len(self.cols),
            "expected a wide (lo|hi) activation table"
        );
        if self.num_threads > 1 && self.rows >= 32 {
            quintrit_core::lut::gemv_lut_wide_parallel(
                &self.transformed_weights,
                wide_qlut,
                self.rows,
                self.cols,
                out,
                self.num_threads,
            );
        } else {
            quintrit_core::lut::gemv_lut_wide_1xn(&self.transformed_weights, wide_qlut, self.rows, self.cols, out);
        }

        if act_scale > 0.0 {
            let post_scale = self.weight_scale / act_scale;
            for v in out.iter_mut() {
                *v *= post_scale;
            }
        } else {
            out.fill(0.0);
        }
    }
}

impl TernaryGemvLayer for QuintritLayer {
    fn forward(&self, activations: &[i8], act_scale: f32, out: &mut [f32]) {
        assert_eq!(activations.len(), self.cols);
        let qlut = quintrit_core::lut::build_activation_lut_wide(activations, self.cols);
        self.forward_with_lut(&qlut, act_scale, out);
    }


    fn kernel_type(&self) -> TernaryKernelType {
        TernaryKernelType::QuintritLut
    }

    fn memory_bytes(&self) -> usize {
        self.transformed_weights.len()
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn weight_scale(&self) -> f32 {
        self.weight_scale
    }
}

// ============================================================================
// Quintrit 64-Row Tiled AVX-512 Activation-LUT Layer (1.60 bpw, velurex encoding)
// ============================================================================

/// Projection layer using Quintrit's 64-row tiled AVX-512 Activation-LUT kernel with VNNI / VBMI.
#[derive(Clone)]
pub struct QuintritLutAVX512Layer {
    transformed_weights: Vec<u8>,
    rows: usize,
    cols: usize,
    weight_scale: f32,
    num_threads: usize,
}

impl QuintritLutAVX512Layer {
    pub fn new(transformed_weights: Vec<u8>, rows: usize, cols: usize, weight_scale: f32, num_threads: usize) -> Self {
        Self {
            transformed_weights,
            rows,
            cols,
            weight_scale,
            num_threads: num_threads.max(1),
        }
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    /// Computes the scaled GEMV from a wide activation table (`[lo | hi]`): built by
    /// `build_activation_lut_wide_avx512` on x86-64 and by `build_activation_lut_wide` elsewhere.
    pub fn forward_with_lut(&self, wide_qlut: &[i8], act_scale: f32, out: &mut [f32]) {
        assert_eq!(out.len(), self.rows);

        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(wide_qlut.len(), quintrit_core::lut::wide_activation_lut_len_avx512(self.cols));
            if self.num_threads > 1 && self.rows >= 64 {
                quintrit_core::lut::gemv_lut_64_wide_parallel_avx512(
                    &self.transformed_weights,
                    wide_qlut,
                    self.rows,
                    self.cols,
                    out,
                    self.num_threads,
                );
            } else {
                quintrit_core::lut::gemv_lut_64_wide_1xn_avx512(&self.transformed_weights, wide_qlut, self.rows, self.cols, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(wide_qlut.len(), quintrit_core::lut::wide_activation_lut_len(self.cols));
            if self.num_threads > 1 && self.rows >= 32 {
                quintrit_core::lut::gemv_lut_wide_parallel(
                    &self.transformed_weights,
                    wide_qlut,
                    self.rows,
                    self.cols,
                    out,
                    self.num_threads,
                );
            } else {
                quintrit_core::lut::gemv_lut_wide_1xn(&self.transformed_weights, wide_qlut, self.rows, self.cols, out);
            }
        }

        if act_scale > 0.0 {
            let post_scale = self.weight_scale / act_scale;
            for v in out.iter_mut() {
                *v *= post_scale;
            }
        } else {
            out.fill(0.0);
        }
    }
}

impl TernaryGemvLayer for QuintritLutAVX512Layer {
    fn forward(&self, activations: &[i8], act_scale: f32, out: &mut [f32]) {
        assert_eq!(activations.len(), self.cols);

        #[cfg(target_arch = "x86_64")]
        {
            thread_local! {
                // Reused across calls so that building the table needs no allocation (and no page faults).
                static QLUT_SCRATCH: std::cell::RefCell<Vec<i8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            QLUT_SCRATCH.with(|cell| {
                // A rayon worker that waits inside `forward_with_lut` may steal another `forward` call and re-enter
                // this closure on the same thread: the scratch buffer is then busy and a private table is used.
                match cell.try_borrow_mut() {
                    Ok(mut buf) => {
                        let need = quintrit_core::lut::wide_activation_lut_len_avx512(self.cols);
                        if buf.len() < need {
                            buf.resize(need, 0);
                        }
                        let len = quintrit_core::lut::build_activation_lut_wide_avx512_into(activations, self.cols, &mut buf);
                        self.forward_with_lut(&buf[..len], act_scale, out);
                    }
                    Err(_) => {
                        let qlut = quintrit_core::lut::build_activation_lut_wide_avx512(activations, self.cols);
                        self.forward_with_lut(&qlut, act_scale, out);
                    }
                }
            });
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let qlut = quintrit_core::lut::build_activation_lut_wide(activations, self.cols);
            self.forward_with_lut(&qlut, act_scale, out);
        }
    }


    fn kernel_type(&self) -> TernaryKernelType {
        TernaryKernelType::QuintritLutAVX512
    }

    fn memory_bytes(&self) -> usize {
        self.transformed_weights.len()
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn weight_scale(&self) -> f32 {
        self.weight_scale
    }
}

// ============================================================================
// BitNet multiply-add layer (2.00 bpw, comparison baseline)
// ============================================================================

/// Projection layer using the planar multiply-add kernel of Microsoft BitNet (4 trits per byte, 2.00 bpw).
///
/// It exists to compare the 4-trit encoding with the 5-trit encoding on a whole model. `avx512` selects the
/// AVX-512 widening of the kernel; otherwise the AVX2 or NEON kernel of BitNet runs.
#[cfg(feature = "bitnet-baseline")]
#[derive(Clone)]
pub struct BitnetMadLayer {
    packed_weights: Vec<u8>,
    rows: usize,
    cols: usize,
    weight_scale: f32,
    num_threads: usize,
    avx512: bool,
}

#[cfg(feature = "bitnet-baseline")]
impl BitnetMadLayer {
    pub fn new(
        packed_weights: Vec<u8>,
        rows: usize,
        cols: usize,
        weight_scale: f32,
        num_threads: usize,
        avx512: bool,
    ) -> Self {
        assert_eq!(packed_weights.len(), rows * cols / 4);
        Self { packed_weights, rows, cols, weight_scale, num_threads: num_threads.max(1), avx512 }
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }
}

#[cfg(feature = "bitnet-baseline")]
impl TernaryGemvLayer for BitnetMadLayer {
    fn forward(&self, activations: &[i8], act_scale: f32, out: &mut [f32]) {
        assert_eq!(activations.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        if act_scale <= 0.0 {
            out.fill(0.0);
            return;
        }

        // The kernel returns sum((trit + 1) * x); the reference runtime removes the offset with the sum of the
        // activations and applies one post scale per projection: (acc - sum_x) * (weight_scale / act_scale).
        #[cfg(target_arch = "x86_64")]
        if self.avx512 {
            if self.num_threads > 1 {
                quintrit_bitnet::gemv_bitnet_mad_avx512_parallel(
                    &self.packed_weights, activations, self.rows, self.cols, out, self.num_threads,
                );
            } else {
                quintrit_bitnet::gemv_bitnet_mad_avx512_1xn(&self.packed_weights, activations, self.rows, self.cols, out);
            }
        } else if self.num_threads > 1 {
            quintrit_bitnet::gemv_bitnet_mad_parallel(
                &self.packed_weights, activations, self.rows, self.cols, out, self.num_threads,
            );
        } else {
            quintrit_bitnet::gemv_bitnet_mad_1xn(&self.packed_weights, activations, self.rows, self.cols, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        if self.num_threads > 1 {
            quintrit_bitnet::gemv_bitnet_mad_parallel(
                &self.packed_weights, activations, self.rows, self.cols, out, self.num_threads,
            );
        } else {
            quintrit_bitnet::gemv_bitnet_mad_1xn(&self.packed_weights, activations, self.rows, self.cols, out);
        }

        let post_scale = self.weight_scale / act_scale;
        let sum_x: f32 = activations.iter().map(|&x| x as f32).sum();
        for v in out.iter_mut() {
            *v = (*v - sum_x) * post_scale;
        }
    }

    fn kernel_type(&self) -> TernaryKernelType {
        if self.avx512 { TernaryKernelType::BitnetMad512 } else { TernaryKernelType::BitnetMad }
    }

    fn memory_bytes(&self) -> usize {
        self.packed_weights.len()
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn weight_scale(&self) -> f32 {
        self.weight_scale
    }
}

// ============================================================================
// Block-scaled layer (Q2_0 weights x Q8_0 activations)
// ============================================================================

/// Ternary projection with one scale per 64 weights of a row (llama.cpp `Q2_0`), stored in the velurex encoding.
///
/// Its input is quantized with [`crate::ops::quantize_q8_0`] (one scale per 32 values) instead of the per-tensor int8
/// quantization of the other layers; [`BlockScaledLayer::forward_q8`] then reproduces llama.cpp's `Q2_0 x Q8_0` dot
/// product bit for bit (see `quintrit_core::block_scaled`).
#[derive(Clone)]
pub struct BlockScaledLayer {
    packed: Vec<u8>,
    scales: Vec<f32>,
    rows: usize,
    cols: usize,
    pub(crate) num_threads: usize,
    #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
    k3_ime2: Option<crate::spacemit_k3::K3Q2Weights>,
}

impl BlockScaledLayer {
    /// Packs `rows x cols` trits (row-major) with `rows * cols / 64` scales (row-major, one per 64 weights).
    pub fn new(trits: &[i8], scales: Vec<f32>, rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        use quintrit_core::block_scaled::SCALE_BLOCK;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(SCALE_BLOCK) {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection needs a column count that is a multiple of {SCALE_BLOCK}"
            ));
        }
        if trits.len() != rows * cols || scales.len() != rows * cols / SCALE_BLOCK {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection got {} trits and {} scales",
                trits.len(),
                scales.len()
            ));
        }
        Ok(Self {
            packed: quintrit_core::pack::pack_matrix(trits, rows, cols),
            scales,
            rows,
            cols,
            num_threads: num_threads.max(1),
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            k3_ime2: None,
        })
    }

    /// Builds the layer straight from a `Q2_0` payload of `rows x cols` weights in blocks of `block_size` (64 or 128):
    /// the weights are decoded and packed in groups of rows on all threads, without the intermediate array of trits that
    /// [`Self::new`] needs. The result is the layer `new` builds from `quintrit_format::decode_q2_0`.
    pub fn from_q2_0(data: &[u8], rows: usize, cols: usize, block_size: usize, num_threads: usize) -> Result<Self, String> {
        use quintrit_core::block_scaled::SCALE_BLOCK;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(SCALE_BLOCK) {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection needs a column count that is a multiple of {SCALE_BLOCK}"
            ));
        }
        let (packed, scales) = quintrit_format::decode_q2_0_packed(data, rows, cols, block_size)?;
        #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
        let k3_ime2 = crate::spacemit_k3::enabled()
            .then(|| crate::spacemit_k3::K3Q2Weights::from_q2_0(data, rows, cols, block_size));
        Ok(Self {
            packed,
            scales,
            rows,
            cols,
            num_threads: num_threads.max(1),
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            k3_ime2,
        })
    }

    /// Builds a block-scaled layer from PrismML `PTQ1_0` bytes (128 weights in 28 bytes, 1.75 bpw).
    pub fn from_ptq1_0(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        use quintrit_core::block_scaled::SCALE_BLOCK;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(SCALE_BLOCK) {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection needs a column count that is a multiple of {SCALE_BLOCK}"
            ));
        }
        let (packed, scales) = quintrit_format::decode_ptq1_0_packed(data, rows, cols)?;
        Ok(Self {
            packed,
            scales,
            rows,
            cols,
            num_threads: num_threads.max(1),
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            k3_ime2: None,
        })
    }

    /// Builds a block-scaled layer from llama.cpp `TQ1_0` bytes (256 weights in 54 bytes, per-block `f16` scale).
    pub fn from_tq1_0(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        use quintrit_core::block_scaled::SCALE_BLOCK;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(SCALE_BLOCK) {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection needs a column count that is a multiple of {SCALE_BLOCK}"
            ));
        }
        let (packed, scales) = quintrit_format::decode_tq1_0_packed(data, rows, cols)?;
        Ok(Self {
            packed,
            scales,
            rows,
            cols,
            num_threads: num_threads.max(1),
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            k3_ime2: None,
        })
    }

    /// Builds a block-scaled layer from llama.cpp `TQ2_0` bytes (256 weights in 66 bytes, per-block `f16` scale).
    pub fn from_tq2_0(data: &[u8], rows: usize, cols: usize, num_threads: usize) -> Result<Self, String> {
        use quintrit_core::block_scaled::SCALE_BLOCK;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(SCALE_BLOCK) {
            return Err(format!(
                "a {rows} x {cols} block-scaled projection needs a column count that is a multiple of {SCALE_BLOCK}"
            ));
        }
        let (packed, scales) = quintrit_format::decode_tq2_0_packed(data, rows, cols)?;
        Ok(Self {
            packed,
            scales,
            rows,
            cols,
            num_threads: num_threads.max(1),
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            k3_ime2: None,
        })
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        self.num_threads = threads.max(1);
    }

    #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
    pub(crate) fn k3_ime2_weights(&self) -> Option<&crate::spacemit_k3::K3Q2Weights> {
        self.k3_ime2.as_ref()
    }

    /// `out = W x` for an input quantized by [`crate::ops::quantize_q8_0`] into `qs` (codes) and `d` (block scales).
    pub fn forward_q8(&self, qs: &[i8], d: &[f32], out: &mut [f32]) {
        #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
        if let Some(ref w) = self.k3_ime2 {
            w.forward_q8(qs, d, self.rows, self.cols, self.num_threads, out);
            return;
        }
        quintrit_core::block_scaled::gemv_block_scaled_parallel(
            &self.packed,
            &self.scales,
            qs,
            d,
            self.rows,
            self.cols,
            out,
            self.num_threads,
        );
    }

    /// The job of a batched projection of `tokens` inputs (`Q8_0` codes `qs`, block scales `d`) into `out`.
    pub(crate) fn batch_job<'a>(
        &'a self,
        qs: &'a [i8],
        d: &'a [f32],
        tokens: usize,
        out: &'a mut [f32],
    ) -> quintrit_core::block_scaled::BlockScaledJob<'a> {
        let (rows, cols) = (self.rows, self.cols);
        quintrit_core::block_scaled::BlockScaledJob {
            packed: &self.packed,
            w_scales: &self.scales,
            tokens,
            acts: &qs[..tokens * cols],
            a_scales: &d[..tokens * cols / 32],
            rows,
            cols,
            out: &mut out[..tokens * rows],
        }
    }

    /// Writes the dequantized row `r` (`trit * scale`, as ggml's `dequantize_row_q2_0`) into `out` (`cols` values).
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        use quintrit_core::pack::{BLOCK_BYTES_5, BYTE_TO_TRITS, QK_5};
        let rb = quintrit_core::block_scaled::row_bytes(self.cols);
        let row = &self.packed[r * rb..(r + 1) * rb];
        let sb = self.cols / quintrit_core::block_scaled::SCALE_BLOCK;
        let scales = &self.scales[r * sb..(r + 1) * sb];
        for (i, o) in out.iter_mut().enumerate().take(self.cols) {
            let byte = row[(i / QK_5) * BLOCK_BYTES_5 + i % BLOCK_BYTES_5];
            let t = BYTE_TO_TRITS[byte as usize][(i % QK_5) / BLOCK_BYTES_5];
            *o = t as f32 * scales[i / quintrit_core::block_scaled::SCALE_BLOCK];
        }
    }

    /// Bytes of the packed trits and the scales.
    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
}

// ============================================================================
// Unified Linear Layer Container
// ============================================================================

/// Polymorphic container representing any ternary linear GEMV projection layer.
#[derive(Clone)]
pub enum LinearLayer {
    /// Quintrit 32-row tiled velurex encoding (1.60 bpw).
    Quintrit(QuintritLayer),
    /// Quintrit 64-Row Tiled Dual-Hash Activation-LUT with AVX-512 VNNI/VBMI (1.60 bpw).
    QuintritAVX512(QuintritLutAVX512Layer),
    /// BitNet multiply-add kernel (4 trits per byte, 2.00 bpw), comparison baseline.
    #[cfg(feature = "bitnet-baseline")]
    BitnetMad(BitnetMadLayer),
    /// Ternary weights with one scale per 64 weights (`Q2_0`), fed with `Q8_0` activations.
    BlockScaled(BlockScaledLayer),
    /// Dense `Q8_0` weights (one F16 scale per 32 weights, fed with `Q8_0` activations).
    Q8_0(crate::quant::Q8Layer),
    /// Dense `Q4_0` weights (4-bit nibbles, one F16 scale per 32 weights, fed with `Q8_0` activations).
    Q4_0(crate::quant::Q4_0Layer),
    /// Dense `Q4_1` weights (4-bit unsigned nibbles, one F16 scale and min per 32 weights, fed with `Q8_0` activations).
    Q4_1(crate::quant::Q4_1Layer),
    /// Dense `Q4_K` weights (4-bit K-quant super-blocks of 256 weights, fed with `Q8_K` activations).
    Q4K(crate::quant::Q4KLayer),
    /// Dense `Q5_K` weights, fed with `Q8_K` activations.
    Q5K(crate::quant::K45Layer),
    /// Dense `Q6_K` weights (6-bit super-blocks of 256 weights, fed with `Q8_K` activations).
    Q6K(crate::quant::Q6KLayer),
    /// Dense `BF16` weights (`ggml_vec_dot_bf16`).
    Bf16(crate::quant::Bf16Layer),
    /// Dense `F16` weights (`ggml_vec_dot_f16`).
    F16(crate::quant::F16Layer),
}

impl LinearLayer {
    /// Whether the layer takes `Q8_0` activations ([`LinearLayer::forward_q8`]) instead of per-tensor int8 ones.
    #[inline]
    pub fn is_block_scaled(&self) -> bool {
        matches!(self, Self::BlockScaled(_))
    }

    /// Whether the layer is a per-tensor-scaled ternary layer (`Quintrit`, `QuintritAVX512`, or `BitnetMad`).
    #[inline]
    pub fn is_per_tensor_ternary(&self) -> bool {
        match self {
            Self::Quintrit(_) | Self::QuintritAVX512(_) => true,
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(_) => true,
            _ => false,
        }
    }

    /// Whether the layer is a non-ternary dense/quantized layer (`Q8_0`, `Q4_0`, `Q6_K`, `Bf16`, `F16`).
    #[inline]
    pub fn is_dense_quant(&self) -> bool {
        matches!(
            self,
            Self::Q8_0(_) | Self::Q4_0(_) | Self::Q4_1(_) | Self::Q4K(_) | Self::Q5K(_) | Self::Q6K(_) | Self::Bf16(_) | Self::F16(_)
        )
    }

    /// Human-readable kernel/format name for benchmark reporting.
    pub fn kernel_name(&self) -> &'static str {
        match self {
            Self::Quintrit(_) => "QuintritLut",
            Self::QuintritAVX512(_) => "QuintritLutAVX512",
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(l) => l.kernel_type().as_str(),
            Self::BlockScaled(_) => "QuintritBlockScaled",
            Self::Q8_0(_) => "Q8_0",
            Self::Q4_0(_) => "Q4_0",
            Self::Q4_1(_) => "Q4_1",
            Self::Q4K(_) => "Q4_K",
            Self::Q5K(_) => "Q5_K",
            Self::Q6K(_) => "Q6_K",
            Self::Bf16(_) => "BF16",
            Self::F16(_) => "F16",
        }
    }

    /// Dequantizes row `row` of this layer into `out` (`cols` floats). Supported for `BlockScaled`, `Q8_0`, `Q4_0`,
    /// `Q6_K`, `Bf16`, and `F16`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::BlockScaled(l) => l.dequantize_row(row, out),
            Self::Q8_0(l) => l.dequantize_row(row, out),
            Self::Q4_0(l) => l.dequantize_row(row, out),
            Self::Q4_1(l) => l.dequantize_row(row, out),
            Self::Q4K(l) | Self::Q5K(l) => l.dequantize_row(row, out),
            Self::Q6K(l) => l.dequantize_row(row, out),
            Self::Bf16(l) => l.dequantize_row(row, out),
            Self::F16(l) => l.dequantize_row(row, out),
            _ => panic!("dequantize_row is not supported for per-tensor tiled ternary layers"),
        }
    }

    /// Computes `out = W * x` from `f32` activations for any layer variant.
    pub fn forward_f32(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Q8_0(l) => l.forward_f32(x, out),
            Self::Q4_0(l) => l.forward_f32(x, out),
            Self::Q4_1(l) => l.forward_f32(x, out),
            Self::Q4K(l) | Self::Q5K(l) => l.forward_f32(x, out),
            Self::Q6K(l) => l.forward_f32(x, out),
            Self::Bf16(l) => l.forward_f32(x, out),
            Self::F16(l) => l.forward_f32(x, out),
            Self::BlockScaled(l) => {
                let cols = l.shape().1;
                let mut qs = vec![0i8; cols];
                let mut d = vec![0.0f32; cols / 32];
                crate::ops::quantize_q8_0(x, &mut qs, &mut d);
                l.forward_q8(&qs, &d, out);
            }
            _ => {
                let cols = self.shape().1;
                let mut acts = vec![0i8; cols];
                let scale = crate::ops::quantize_activations_int8_with_range(
                    x,
                    &mut acts,
                    self.kernel_type().activation_quant_levels(),
                );
                self.forward(&acts, scale, out);
            }
        }
    }

    /// `out = W x` for an input quantized by [`crate::ops::quantize_q8_0`]. Only for block-scaled layers.
    #[inline]
    pub fn forward_q8(&self, qs: &[i8], d: &[f32], out: &mut [f32]) {
        match self {
            Self::BlockScaled(l) => l.forward_q8(qs, d, out),
            _ => panic!("forward_q8 needs a block-scaled layer"),
        }
    }

    /// Computes $y = \alpha \beta \cdot (W \cdot x)$.
    #[inline]
    pub fn forward(&self, activations: &[i8], act_scale: f32, out: &mut [f32]) {
        match self {
            Self::Quintrit(layer) => layer.forward(activations, act_scale, out),
            Self::QuintritAVX512(layer) => layer.forward(activations, act_scale, out),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(layer) => layer.forward(activations, act_scale, out),
            Self::BlockScaled(_) => panic!("a block-scaled layer takes Q8_0 activations (forward_q8)"),
            _ => panic!("dense quantized layers take f32 activations (forward_f32)"),
        }
    }

    /// Returns the kernel architecture used by this layer.
    #[inline]
    pub fn kernel_type(&self) -> TernaryKernelType {
        match self {
            Self::Quintrit(layer) => layer.kernel_type(),
            Self::QuintritAVX512(layer) => layer.kernel_type(),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(layer) => layer.kernel_type(),
            Self::BlockScaled(_) | Self::Q8_0(_) | Self::Q4_0(_) | Self::Q4_1(_) | Self::Q4K(_) | Self::Q5K(_) | Self::Q6K(_) | Self::Bf16(_) | Self::F16(_) => {
                TernaryKernelType::QuintritBlockScaled
            }
        }
    }

    /// Memory footprint of packed weights in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Quintrit(layer) => layer.memory_bytes(),
            Self::QuintritAVX512(layer) => layer.memory_bytes(),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(layer) => layer.memory_bytes(),
            Self::BlockScaled(layer) => layer.memory_bytes(),
            Self::Q8_0(layer) => layer.memory_bytes(),
            Self::Q4_0(layer) => layer.memory_bytes(),
            Self::Q4_1(layer) => layer.memory_bytes(),
            Self::Q4K(layer) | Self::Q5K(layer) => layer.memory_bytes(),
            Self::Q6K(layer) => layer.memory_bytes(),
            Self::Bf16(layer) => layer.memory_bytes(),
            Self::F16(layer) => layer.memory_bytes(),
        }
    }

    /// Matrix dimensions: `(rows, cols)` = `(N, K)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::Quintrit(layer) => layer.shape(),
            Self::QuintritAVX512(layer) => layer.shape(),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(layer) => layer.shape(),
            Self::BlockScaled(layer) => layer.shape(),
            Self::Q8_0(layer) => layer.shape(),
            Self::Q4_0(layer) => layer.shape(),
            Self::Q4_1(layer) => layer.shape(),
            Self::Q4K(layer) | Self::Q5K(layer) => layer.shape(),
            Self::Q6K(layer) => layer.shape(),
            Self::Bf16(layer) => layer.shape(),
            Self::F16(layer) => layer.shape(),
        }
    }

    /// Floating-point weight scale factor $\alpha$.
    #[inline]
    pub fn weight_scale(&self) -> f32 {
        match self {
            Self::Quintrit(layer) => layer.weight_scale(),
            Self::QuintritAVX512(layer) => layer.weight_scale(),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(layer) => layer.weight_scale(),
            Self::BlockScaled(_) | Self::Q8_0(_) | Self::Q4_0(_) | Self::Q4_1(_) | Self::Q4K(_) | Self::Q5K(_) | Self::Q6K(_) | Self::Bf16(_) | Self::F16(_) => 1.0,
        }
    }

    /// Returns the configured thread parallelism for this layer.
    #[inline]
    pub fn num_threads(&self) -> usize {
        match self {
            Self::Quintrit(l) => l.num_threads,
            Self::QuintritAVX512(l) => l.num_threads,
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(l) => l.num_threads,
            Self::BlockScaled(l) => l.num_threads,
            Self::Q8_0(l) => l.num_threads(),
            Self::Q4_0(l) => l.num_threads(),
            Self::Q4_1(l) => l.num_threads(),
            Self::Q4K(l) | Self::Q5K(l) => l.num_threads(),
            Self::Q6K(l) => l.num_threads(),
            Self::Bf16(l) => l.num_threads(),
            Self::F16(l) => l.num_threads(),
        }
    }

    /// Computes $y = \alpha \beta \cdot (W \cdot x)$, optionally reusing a precomputed QLUT.
    #[inline]
    pub fn forward_with_lut(&self, activations: &[i8], act_scale: f32, qlut: Option<&[i8]>, out: &mut [f32]) {
        match self {
            Self::Quintrit(l) => {
                if let Some(qlut_slice) = qlut {
                    l.forward_with_lut(qlut_slice, act_scale, out);
                } else {
                    l.forward(activations, act_scale, out);
                }
            }
            Self::QuintritAVX512(l) => {
                if let Some(qlut_slice) = qlut {
                    l.forward_with_lut(qlut_slice, act_scale, out);
                } else {
                    l.forward(activations, act_scale, out);
                }
            }
            // The BitNet kernel builds no activation table.
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(l) => l.forward(activations, act_scale, out),
            Self::BlockScaled(_) => panic!("a block-scaled layer takes Q8_0 activations (forward_q8)"),
            _ => panic!("dense quantized layers take f32 activations (forward_f32)"),
        }
    }

    /// Updates execution thread parallelism for the underlying GEMV kernel.
    #[inline]
    pub fn set_num_threads(&mut self, threads: usize) {
        let t = threads.max(1);
        match self {
            Self::Quintrit(l) => l.set_num_threads(t),
            Self::QuintritAVX512(l) => l.set_num_threads(t),
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(l) => l.set_num_threads(t),
            Self::BlockScaled(l) => l.set_num_threads(t),
            Self::Q8_0(l) => l.set_num_threads(t),
            Self::Q4_0(l) => l.set_num_threads(t),
            Self::Q4_1(l) => l.set_num_threads(t),
            Self::Q4K(l) | Self::Q5K(l) => l.set_num_threads(t),
            Self::Q6K(l) => l.set_num_threads(t),
            Self::Bf16(l) => l.set_num_threads(t),
            Self::F16(l) => l.set_num_threads(t),
        }
    }
}

// ============================================================================
// Batched projections (prompt processing)
// ============================================================================

impl LinearLayer {
    /// Whether the batched projections of the prompt pass run this layer.
    pub(crate) fn supports_batch(&self) -> bool {
        match self {
            Self::Quintrit(_) | Self::QuintritAVX512(_) | Self::BlockScaled(_) => true,
            #[cfg(feature = "bitnet-baseline")]
            Self::BitnetMad(_) => false,
            Self::Q8_0(_) | Self::Q4_0(_) | Self::Q4_1(_) | Self::Q4K(_) | Self::Q5K(_) | Self::Q6K(_) | Self::Bf16(_) | Self::F16(_) => false,
        }
    }

    /// The tiled weights of a `I2_S` layer and its rows per tile, columns, rows and weight scale.
    fn tiles(&self) -> (&[u8], usize, usize, usize, f32) {
        match self {
            Self::Quintrit(l) => (&l.transformed_weights, 32, l.rows, l.cols, l.weight_scale),
            Self::QuintritAVX512(l) => {
                let tile_rows = if cfg!(target_arch = "x86_64") { 64 } else { 32 };
                (&l.transformed_weights, tile_rows, l.rows, l.cols, l.weight_scale)
            }
            _ => panic!("a projection with int8 activations needs the weights of a LUT layer"),
        }
    }
}

/// [`LinearLayer::forward`] of several layers that share their input, for `tokens` activation vectors at once:
/// `outs[i][t * rows ..]` receives layer `i` applied to `acts[t * cols ..]` with the activation scale `act_scales[t]`,
/// bit for bit the value of the single-vector kernels. The products of all layers form one parallel region.
/// Like [`forward_batch_int8`], but each layer takes its own quantized activations and scales so layers with
/// distinct per-projection input norms (`*_norm_in`) still share one parallel region and one post-scaling pass.
pub(crate) fn forward_batch_int8_multi(
    layers: &[&LinearLayer],
    outs: &mut [&mut [f32]],
    acts: &[&[i8]],
    act_scales: &[&[f32]],
    tokens: usize,
    threads: usize,
) {
    use quintrit_core::batch::{gemv_batch_with, BatchJob, BatchKernel};
    use rayon::prelude::*;
    assert_eq!(layers.len(), outs.len(), "one output per layer");
    assert_eq!(layers.len(), acts.len(), "one activation slice per layer");
    assert_eq!(layers.len(), act_scales.len(), "one scale slice per layer");
    let kernel = BatchKernel::best().unwrap_or(BatchKernel::Portable);
    let jobs = layers
        .iter()
        .zip(outs.iter_mut())
        .zip(acts.iter())
        .map(|((layer, out), act)| {
            let (weights, tile_rows, rows, cols, _) = layer.tiles();
            BatchJob { weights, tile_rows, rows, cols, acts: &act[..tokens * cols], out: &mut out[..tokens * rows] }
        })
        .collect();
    gemv_batch_with(kernel, jobs, tokens, threads);
    // One parallel region for post-scaling all layers (`weight_scale / act_scale` computed once per `(layer, token)`).
    quintrit_core::threading::get_thread_pool(threads).install(|| {
        layers.par_iter().zip(outs.par_iter_mut()).zip(act_scales.par_iter()).for_each(|((layer, out), scales)| {
            let (_, _, rows, _, weight_scale) = layer.tiles();
            out[..tokens * rows].par_chunks_mut(rows).zip(&scales[..tokens]).for_each(|(out, &act_scale)| {
                if act_scale > 0.0 {
                    let post_scale = weight_scale / act_scale;
                    for v in out.iter_mut() {
                        *v *= post_scale;
                    }
                } else {
                    out.fill(0.0);
                }
            });
        });
    });
}

pub(crate) fn forward_batch_int8(
    layers: &[&LinearLayer],
    outs: &mut [&mut [f32]],
    acts: &[i8],
    act_scales: &[f32],
    tokens: usize,
    threads: usize,
) {
    use quintrit_core::batch::{gemv_batch_with, BatchJob, BatchKernel};
    use rayon::prelude::*;
    assert_eq!(layers.len(), outs.len(), "one output per layer");
    assert_eq!(act_scales.len(), tokens, "one activation scale per token");
    let kernel = BatchKernel::best().unwrap_or(BatchKernel::Portable);
    let jobs = layers
        .iter()
        .zip(outs.iter_mut())
        .map(|(layer, out)| {
            let (weights, tile_rows, rows, cols, _) = layer.tiles();
            BatchJob { weights, tile_rows, rows, cols, acts: &acts[..tokens * cols], out: &mut out[..tokens * rows] }
        })
        .collect();
    gemv_batch_with(kernel, jobs, tokens, threads);
    // The post-scaling of `forward_with_lut`, one factor per token and layer.
    quintrit_core::threading::get_thread_pool(threads).install(|| {
        for (layer, out) in layers.iter().zip(outs.iter_mut()) {
            let (_, _, rows, _, weight_scale) = layer.tiles();
            out[..tokens * rows].par_chunks_mut(rows).zip(act_scales).for_each(|(out, &act_scale)| {
                if act_scale > 0.0 {
                    let post_scale = weight_scale / act_scale;
                    for v in out.iter_mut() {
                        *v *= post_scale;
                    }
                } else {
                    out.fill(0.0);
                }
            });
        }
    });
}

/// [`LinearLayer::forward_q8`] of several block-scaled layers that share their input, for `tokens` inputs at once:
/// `qs[t * cols ..]` and `d[t * cols / 32 ..]` hold the `Q8_0` codes and block scales of token `t`, and
/// `outs[i][t * rows ..]` receives layer `i`. The products of all layers form one parallel region.
pub(crate) fn forward_batch_q8(
    layers: &[&LinearLayer],
    outs: &mut [&mut [f32]],
    qs: &[i8],
    d: &[f32],
    tokens: usize,
    threads: usize,
) {
    assert_eq!(layers.len(), outs.len(), "one output per layer");
    let jobs = layers
        .iter()
        .zip(outs.iter_mut())
        .map(|(layer, out)| {
            let LinearLayer::BlockScaled(l) = layer else { panic!("forward_batch_q8 needs block-scaled layers") };
            l.batch_job(qs, d, tokens, out)
        })
        .collect();
    quintrit_core::block_scaled::gemv_block_scaled_batch(jobs, threads);
}

/// Concurrently evaluates two linear layers sharing the exact same input activations.
///
/// Reduces synchronization overhead and halves barrier count in FFN blocks (Gate and Up projections).
pub fn forward_linear_pair(
    layer1: &LinearLayer,
    out1: &mut [f32],
    layer2: &LinearLayer,
    out2: &mut [f32],
    activations: &[i8],
    act_scale: f32,
    qlut: Option<&[i8]>,
    num_threads: usize,
) {
    if num_threads <= 1 {
        layer1.forward_with_lut(activations, act_scale, qlut, out1);
        layer2.forward_with_lut(activations, act_scale, qlut, out2);
        return;
    }

    let pool = quintrit_core::threading::get_thread_pool(num_threads);
    pool.install(|| {
        rayon::join(
            || layer1.forward_with_lut(activations, act_scale, qlut, out1),
            || layer2.forward_with_lut(activations, act_scale, qlut, out2),
        );
    });
}

/// Concurrently evaluates three linear layers sharing the exact same input activations.
///
/// Reduces synchronization overhead and prevents thread starvation on small KV heads in Attention (Q, K, V projections).
pub fn forward_linear_triple(
    layer_q: &LinearLayer,
    out_q: &mut [f32],
    layer_k: &LinearLayer,
    out_k: &mut [f32],
    layer_v: &LinearLayer,
    out_v: &mut [f32],
    activations: &[i8],
    act_scale: f32,
    qlut: Option<&[i8]>,
    num_threads: usize,
) {
    if num_threads <= 1 {
        layer_q.forward_with_lut(activations, act_scale, qlut, out_q);
        layer_k.forward_with_lut(activations, act_scale, qlut, out_k);
        layer_v.forward_with_lut(activations, act_scale, qlut, out_v);
        return;
    }

    let pool = quintrit_core::threading::get_thread_pool(num_threads);
    pool.install(|| {
        rayon::join(
            || layer_q.forward_with_lut(activations, act_scale, qlut, out_q),
            || {
                rayon::join(
                    || layer_k.forward_with_lut(activations, act_scale, qlut, out_k),
                    || layer_v.forward_with_lut(activations, act_scale, qlut, out_v),
                );
            },
        );
    });
}


/// Polymorphic layer dispatcher converting any supported GGUF ternary format
/// (`GGML_TYPE_I2_S`, `GGML_TYPE_TQ1_0`, `GGML_TYPE_TQ2_0`, etc.) into the target execution kernel.
pub fn dispatch_ternary_layer(
    tensor_type: u32,
    raw_data: &[u8],
    rows: usize,
    cols: usize,
    weight_scale: f32,
    target_kernel: TernaryKernelType,
    num_threads: usize,
) -> Result<LinearLayer, String> {
    let decoder = quintrit_format::decoders::get_ternary_decoder(tensor_type)?;

    // The layers run whole tiles (32 rows, 64 for the AVX-512 layout); a projection of another height would be
    // transcoded and then fail an assertion in the first forward pass, so it is rejected here.
    let tile_rows = match target_kernel {
        TernaryKernelType::QuintritLut => 32,
        TernaryKernelType::QuintritLutAVX512 if cfg!(target_arch = "x86_64") => 64,
        TernaryKernelType::QuintritLutAVX512 => 32,
        #[cfg(feature = "bitnet-baseline")]
        TernaryKernelType::BitnetMad | TernaryKernelType::BitnetMad512 => 4,
        TernaryKernelType::QuintritBlockScaled => {
            return Err("the block-scaled kernel is selected per tensor for Q2_0 weights, not requested".to_string());
        }
    };
    if rows == 0 || cols == 0 || !rows.is_multiple_of(tile_rows) {
        return Err(format!(
            "a {rows} x {cols} projection is not supported by the {} kernel: the row count must be a positive multiple of {tile_rows}",
            target_kernel.as_str()
        ));
    }
    if rows.checked_mul(cols).is_none() {
        return Err(format!("a {rows} x {cols} projection is too large"));
    }

    match target_kernel {
        TernaryKernelType::QuintritLut => {
            // Dynamic in-memory transcoding directly into 1.60 bpw Velurex 32-row tiled format in RAM
            let transformed = decoder.transcode_to_velurex_tiled(raw_data, rows, cols)?;
            Ok(LinearLayer::Quintrit(QuintritLayer::new(
                transformed,
                rows,
                cols,
                weight_scale,
                num_threads,
            )))
        }
        TernaryKernelType::QuintritLutAVX512 => {
            #[cfg(target_arch = "x86_64")]
            let transformed = quintrit_format::transcode_to_tiled(decoder, raw_data, rows, cols, 64)?;
            #[cfg(not(target_arch = "x86_64"))]
            let transformed = quintrit_format::transcode_to_tiled(decoder, raw_data, rows, cols, 32)?;
            Ok(LinearLayer::QuintritAVX512(QuintritLutAVX512Layer::new(
                transformed,
                rows,
                cols,
                weight_scale,
                num_threads,
            )))
        }
        #[cfg(feature = "bitnet-baseline")]
        TernaryKernelType::BitnetMad | TernaryKernelType::BitnetMad512 => {
            let avx512 = target_kernel == TernaryKernelType::BitnetMad512;
            if avx512 {
                #[cfg(target_arch = "x86_64")]
                let supported = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
                #[cfg(not(target_arch = "x86_64"))]
                let supported = false;
                if !supported {
                    return Err("the BitnetMad512 kernel needs a CPU with AVX-512 (F and BW)".to_string());
                }
            }
            if !cols.is_multiple_of(quintrit_bitnet::mad::QK_I2_S) {
                return Err(format!(
                    "a {rows} x {cols} projection is not supported by the {} kernel: the column count must be a multiple of {}",
                    target_kernel.as_str(),
                    quintrit_bitnet::mad::QK_I2_S
                ));
            }
            let trits = decoder.unpack_trits(raw_data, rows, cols)?;
            let packed = quintrit_bitnet::pack_trits_planar(&trits, rows, cols);
            Ok(LinearLayer::BitnetMad(BitnetMadLayer::new(packed, rows, cols, weight_scale, num_threads, avx512)))
        }
        TernaryKernelType::QuintritBlockScaled => unreachable!("rejected above"),
    }
}

/// Dispatches raw GGUF `GGML_TYPE_I2_S` weights into the selected target kernel representation.
#[inline]
pub fn dispatch_weight_from_i2_s(
    i2_s_weights: &[u8],
    rows: usize,
    cols: usize,
    weight_scale: f32,
    target_kernel: TernaryKernelType,
    num_threads: usize,
) -> LinearLayer {
    dispatch_ternary_layer(
        quintrit_format::GGML_TYPE_I2_S,
        i2_s_weights,
        rows,
        cols,
        weight_scale,
        target_kernel,
        num_threads,
    )
    .expect("Failed to dispatch I2_S layer")
}

