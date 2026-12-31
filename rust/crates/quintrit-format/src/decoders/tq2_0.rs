//! llama.cpp TQ2_0 format decoder (`GGML_TYPE_TQ2_0` = 35, 2.0625 bpw).
//!
//! # Storage Architecture (`block_tq2_0`)
//! - Block size: 256 weights in 66 bytes.
//! - `qs[64]`: 64 bytes encoding 256 weights (4 weights per byte at 2 bits each).
//! - `d`: 2-byte FP16 per-block scale factor.

use super::{half_to_f32, TernaryDecoder};
use crate::gguf::GGML_TYPE_TQ2_0;
use quintrit_core::pack::PARALLEL_MIN_WEIGHTS;
use quintrit_core::unpack::{decode_2bit_planes, PlaneOrder};
use rayon::prelude::*;

/// Block size in number of weights.
pub const QK_TQ2_0: usize = 256;
/// Block size in bytes.
pub const BLOCK_BYTES_TQ2_0: usize = 66;

/// Decoder for llama.cpp 2.0625 bpw format (`GGML_TYPE_TQ2_0`).
pub struct Tq2_0Decoder;

impl TernaryDecoder for Tq2_0Decoder {
    #[inline]
    fn tensor_type(&self) -> u32 {
        GGML_TYPE_TQ2_0
    }

    #[inline]
    fn format_name(&self) -> &'static str {
        "GGML_TYPE_TQ2_0"
    }

    #[inline]
    fn nominal_bpw(&self) -> f32 {
        2.0625
    }

    fn row_bytes(&self, cols: usize) -> Option<usize> {
        cols.is_multiple_of(QK_TQ2_0).then_some(cols / QK_TQ2_0 * BLOCK_BYTES_TQ2_0)
    }

    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String> {
        let mut trits = vec![0i8; rows * cols];
        self.unpack_trits_into(data, rows, cols, &mut trits)?;
        Ok(trits)
    }

    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out_trits: &mut [i8]) -> Result<(), String> {
        let total_weights = rows * cols;
        if total_weights % QK_TQ2_0 != 0 {
            return Err(format!(
                "Total weights ({} x {} = {}) must be a multiple of {}",
                rows, cols, total_weights, QK_TQ2_0
            ));
        }

        let num_blocks = total_weights / QK_TQ2_0;
        let expected_bytes = num_blocks * BLOCK_BYTES_TQ2_0;
        if data.len() < expected_bytes {
            return Err(format!(
                "TQ2_0 data buffer too short: expected {} bytes, got {}",
                expected_bytes, data.len()
            ));
        }

        if out_trits.len() != total_weights {
            return Err(format!("output buffer holds {} trits, expected {}", out_trits.len(), total_weights));
        }

        // Element order of ggml `dequantize_row_tq2_0`: for each group of 32 bytes, the four 2-bit
        // planes are emitted one after another, i.e. element `l * 32 + m` of a group comes from bits
        // `2l..2l+1` of byte `m`.
        // Two groups of 32 bytes with plane 0 in the low bits; 1 is zero and the unused code 3 decodes to zero.
        let decode_block = |block: &[u8], out_block: &mut [i8]| decode_2bit_planes(&block[..64], out_block, PlaneOrder::LowFirst);

        if total_weights >= PARALLEL_MIN_WEIGHTS {
            out_trits
                .par_chunks_exact_mut(QK_TQ2_0)
                .zip(data[..expected_bytes].par_chunks_exact(BLOCK_BYTES_TQ2_0))
                .for_each(|(out_block, block)| decode_block(block, out_block));
        } else {
            for (out_block, block) in out_trits.chunks_exact_mut(QK_TQ2_0).zip(data[..expected_bytes].chunks_exact(BLOCK_BYTES_TQ2_0)) {
                decode_block(block, out_block);
            }
        }

        Ok(())
    }

    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        crate::transcoder::transcode_to_tiled(self, data, rows, cols, 32)
    }
}

/// Weights per output scale block (`quintrit_core::block_scaled::SCALE_BLOCK`).
const SCALE_BLOCK: usize = 64;
/// Rows decoded and packed together by [`decode_tq2_0_packed`].
const PACKED_GROUP_ROWS: usize = 8;

/// Decodes a `TQ2_0` tensor directly into the 5-planar layout of [`quintrit_core::pack::pack_matrix`]
/// (`rows * cols.div_ceil(160) * 32` bytes) and one `f32` scale per 64 weights (each 256-weight
/// `TQ2_0` block contributes its `f16` scale four times).
pub fn decode_tq2_0_packed(data: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    use quintrit_core::pack::{pack_matrix_into, BLOCK_BYTES_5, QK_5};
    if cols == 0 || !cols.is_multiple_of(QK_TQ2_0) {
        return Err(format!("a TQ2_0 row of {cols} weights is not a multiple of the block size {QK_TQ2_0}"));
    }
    let n = rows.checked_mul(cols).ok_or("TQ2_0 tensor too large")?;
    let expected = n / QK_TQ2_0 * BLOCK_BYTES_TQ2_0;
    if data.len() != expected {
        return Err(format!("TQ2_0 data of {} bytes does not hold {rows} x {cols} weights (expected {expected})", data.len()));
    }
    let row_bytes = cols / QK_TQ2_0 * BLOCK_BYTES_TQ2_0;
    let packed_row_bytes = cols.div_ceil(QK_5) * BLOCK_BYTES_5;
    let mut packed = vec![0u8; rows * packed_row_bytes];
    let mut scales = vec![0f32; n / SCALE_BLOCK];
    if rows == 0 {
        return Ok((packed, scales));
    }
    let scales_per_row = cols / SCALE_BLOCK;
    let per_block = QK_TQ2_0 / SCALE_BLOCK;

    let convert = |trits: &mut Vec<i8>, data: &[u8], packed: &mut [u8], scales: &mut [f32]| {
        let group_rows = data.len() / row_bytes;
        trits.resize(group_rows * cols, 0);
        for ((dst, block_scales), block) in trits
            .chunks_exact_mut(QK_TQ2_0)
            .zip(scales.chunks_exact_mut(per_block))
            .zip(data.chunks_exact(BLOCK_BYTES_TQ2_0))
        {
            decode_2bit_planes(&block[..64], dst, PlaneOrder::LowFirst);
            block_scales.fill(half_to_f32(u16::from_le_bytes([block[64], block[65]])));
        }
        pack_matrix_into(trits, group_rows, cols, packed);
    };

    if n >= PARALLEL_MIN_WEIGHTS {
        packed
            .par_chunks_mut(PACKED_GROUP_ROWS * packed_row_bytes)
            .zip(scales.par_chunks_mut(PACKED_GROUP_ROWS * scales_per_row))
            .zip(data.par_chunks(PACKED_GROUP_ROWS * row_bytes))
            .for_each_init(Vec::new, |trits, ((p, s), d)| convert(trits, d, p, s));
    } else {
        let mut trits = Vec::new();
        convert(&mut trits, data, &mut packed, &mut scales);
    }
    Ok((packed, scales))
}
