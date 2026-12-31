//! PrismML `PTQ1_0` (GGML type 143, 1.75 bpw): blocks of 128 ternary weights in 28 bytes.
//!
//! # Storage layout (`block_ptq1_0`)
//! - `qs[24]`: 24 bytes encoding 120 weights, five per byte, as the same base-3 fixed-point fraction
//!   used by `TQ1_0`: $q = \lceil 256 v / 243 \rceil$ with $d_n = \lfloor 3 (3^n q \bmod 256) / 256 \rfloor$
//!   and $t = d_n - 1 \in \{-1, 0, +1\}$.
//! - `qh[2]`: 2 bytes encoding the remaining 8 weights, four per byte, in the same way.
//! - `d`: 2-byte IEEE 754 FP16 per-block scale factor at offset `26..28`.
//!
//! Within a block, the element order is strided like `TQ1_0`: the first 16 bytes of `qs` yield five
//! planes of 16 trits (weights `0..80`), the next 8 bytes yield five planes of 8 trits (weights
//! `80..120`), and the 2 bytes of `qh` yield four planes of 2 trits (weights `120..128`).
//!
//! Because [`quintrit_core::block_scaled`] stores one `f32` scale per 64 weights, each 128-weight
//! `PTQ1_0` block contributes its scale twice.

use super::half_to_f32;
use quintrit_core::pack::PARALLEL_MIN_WEIGHTS;
use rayon::prelude::*;

/// Weights per `PTQ1_0` block.
pub const QK_PTQ1_0: usize = 128;
/// Bytes per `PTQ1_0` block (`qs[24] + qh[2] + f16 d`).
pub const BLOCK_BYTES_PTQ1_0: usize = 28;
/// Weights per output scale block (`quintrit_core::block_scaled::SCALE_BLOCK`).
const SCALE_BLOCK: usize = 64;

fn check_ptq1_0(data: &[u8], rows: usize, cols: usize) -> Result<usize, String> {
    if cols == 0 || !cols.is_multiple_of(QK_PTQ1_0) {
        return Err(format!("a PTQ1_0 row of {cols} weights is not a multiple of the block size {QK_PTQ1_0}"));
    }
    let n = rows.checked_mul(cols).ok_or("PTQ1_0 tensor too large")?;
    let expected = n / QK_PTQ1_0 * BLOCK_BYTES_PTQ1_0;
    if data.len() != expected {
        return Err(format!("PTQ1_0 data of {} bytes does not hold {rows} x {cols} weights (expected {expected})", data.len()));
    }
    Ok(n)
}

#[inline]
fn decode_digit(byte: u8, pow3: u32) -> i8 {
    let q = (byte as u32 * pow3) as u8 as u32;
    (((q * 3) >> 8) as i16 - 1) as i8
}

/// Decodes one 28-byte `PTQ1_0` block into 128 trits (`dst`) and writes its scale twice (`block_scales`).
fn decode_block(block: &[u8], dst: &mut [i8], block_scales: &mut [f32]) {
    const POW3: [u32; 5] = [1, 3, 9, 27, 81];
    block_scales.fill(half_to_f32(u16::from_le_bytes([block[26], block[27]])));
    let qs = &block[0..24];
    let qh = &block[24..26];
    let (out_16, rest) = dst.split_at_mut(80);
    let (out_8, out_2) = rest.split_at_mut(40);

    for (n, plane) in out_16.chunks_exact_mut(16).enumerate() {
        let p = POW3[n];
        for m in 0..16 {
            plane[m] = decode_digit(qs[m], p);
        }
    }
    for (n, plane) in out_8.chunks_exact_mut(8).enumerate() {
        let p = POW3[n];
        for m in 0..8 {
            plane[m] = decode_digit(qs[16 + m], p);
        }
    }
    for (n, plane) in out_2.chunks_exact_mut(2).enumerate() {
        let p = POW3[n];
        for m in 0..2 {
            plane[m] = decode_digit(qh[m], p);
        }
    }
}

/// Decodes a `PTQ1_0` tensor of `rows x cols` weights into row-major trits in `{-1, 0, +1}` and
/// one `f32` scale per 64 weights (each 128-weight block contributes its scale twice).
pub fn decode_ptq1_0(data: &[u8], rows: usize, cols: usize) -> Result<(Vec<i8>, Vec<f32>), String> {
    let n = check_ptq1_0(data, rows, cols)?;
    let mut trits = vec![0i8; n];
    let mut scales = vec![0f32; n / SCALE_BLOCK];
    if n >= PARALLEL_MIN_WEIGHTS {
        trits
            .par_chunks_exact_mut(QK_PTQ1_0)
            .zip(scales.par_chunks_exact_mut(QK_PTQ1_0 / SCALE_BLOCK))
            .zip(data.par_chunks_exact(BLOCK_BYTES_PTQ1_0))
            .for_each(|((dst, block_scales), block)| decode_block(block, dst, block_scales));
    } else {
        for ((dst, block_scales), block) in trits
            .chunks_exact_mut(QK_PTQ1_0)
            .zip(scales.chunks_exact_mut(QK_PTQ1_0 / SCALE_BLOCK))
            .zip(data.chunks_exact(BLOCK_BYTES_PTQ1_0))
        {
            decode_block(block, dst, block_scales);
        }
    }
    Ok((trits, scales))
}

/// Rows decoded and packed together by [`decode_ptq1_0_packed`].
const PACKED_GROUP_ROWS: usize = 8;

/// Decodes a `PTQ1_0` tensor directly into the 5-planar layout of [`quintrit_core::pack::pack_matrix`]
/// (`rows * cols.div_ceil(160) * 32` bytes) and one `f32` scale per 64 weights.
pub fn decode_ptq1_0_packed(data: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    use quintrit_core::pack::{pack_matrix_into, BLOCK_BYTES_5, QK_5};
    let n = check_ptq1_0(data, rows, cols)?;
    let row_bytes = cols / QK_PTQ1_0 * BLOCK_BYTES_PTQ1_0;
    let packed_row_bytes = cols.div_ceil(QK_5) * BLOCK_BYTES_5;
    let mut packed = vec![0u8; rows * packed_row_bytes];
    let mut scales = vec![0f32; n / SCALE_BLOCK];
    if rows == 0 {
        return Ok((packed, scales));
    }
    let scales_per_row = cols / SCALE_BLOCK;
    let per_block = QK_PTQ1_0 / SCALE_BLOCK;

    let convert = |trits: &mut Vec<i8>, data: &[u8], packed: &mut [u8], scales: &mut [f32]| {
        let group_rows = data.len() / row_bytes;
        trits.resize(group_rows * cols, 0);
        for ((dst, block_scales), block) in trits
            .chunks_exact_mut(QK_PTQ1_0)
            .zip(scales.chunks_exact_mut(per_block))
            .zip(data.chunks_exact(BLOCK_BYTES_PTQ1_0))
        {
            decode_block(block, dst, block_scales);
        }
        pack_matrix_into(trits, group_rows, cols, packed);
    };

    if n >= PARALLEL_MIN_WEIGHTS {
        data.par_chunks(PACKED_GROUP_ROWS * row_bytes)
            .zip(packed.par_chunks_mut(PACKED_GROUP_ROWS * packed_row_bytes))
            .zip(scales.par_chunks_mut(PACKED_GROUP_ROWS * scales_per_row))
            .for_each_init(Vec::new, |trits, ((data, packed), scales)| convert(trits, data, packed, scales));
    } else {
        let mut trits = Vec::new();
        for ((data, packed), scales) in data
            .chunks(PACKED_GROUP_ROWS * row_bytes)
            .zip(packed.chunks_mut(PACKED_GROUP_ROWS * packed_row_bytes))
            .zip(scales.chunks_mut(PACKED_GROUP_ROWS * scales_per_row))
        {
            convert(&mut trits, data, packed, scales);
        }
    }
    Ok((packed, scales))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quintrit_core::pack::pack_matrix;

    fn pack_5(d: [u8; 5]) -> u8 {
        let v = d[0] as u32 * 81 + d[1] as u32 * 27 + d[2] as u32 * 9 + d[3] as u32 * 3 + d[4] as u32;
        ((v * 256 + 242) / 243) as u8
    }

    fn pack_4(d: [u8; 4]) -> u8 {
        let v = d[0] as u32 * 27 + d[1] as u32 * 9 + d[2] as u32 * 3 + d[3] as u32;
        ((v * 256 + 80) / 81) as u8
    }

    #[test]
    fn round_trips_strided_block_and_packed_layout() {
        let expected: Vec<i8> = (0..128).map(|i| (i % 3) as i8 - 1).collect();
        let mut block = [0u8; BLOCK_BYTES_PTQ1_0];
        for m in 0..16 {
            block[m] = pack_5(std::array::from_fn(|n| (expected[n * 16 + m] + 1) as u8));
        }
        for m in 0..8 {
            block[16 + m] = pack_5(std::array::from_fn(|n| (expected[80 + n * 8 + m] + 1) as u8));
        }
        for m in 0..2 {
            block[24 + m] = pack_4(std::array::from_fn(|n| (expected[120 + n * 2 + m] + 1) as u8));
        }
        // f16(1.5) = 0x3E00
        block[26..28].copy_from_slice(&0x3E00u16.to_le_bytes());

        let (trits, scales) = decode_ptq1_0(&block, 1, 128).unwrap();
        assert_eq!(trits, expected);
        assert_eq!(scales, vec![1.5, 1.5]);

        let (packed, packed_scales) = decode_ptq1_0_packed(&block, 1, 128).unwrap();
        assert_eq!(packed_scales, scales);
        assert_eq!(packed, pack_matrix(&trits, 1, 128));
    }

    #[test]
    fn rejects_bad_shapes_and_lengths() {
        let block = [0u8; BLOCK_BYTES_PTQ1_0];
        assert!(decode_ptq1_0(&block, 1, 64).is_err());
        assert!(decode_ptq1_0(&block, 2, 128).is_err());
        assert!(decode_ptq1_0(&block[..27], 1, 128).is_err());
    }
}
