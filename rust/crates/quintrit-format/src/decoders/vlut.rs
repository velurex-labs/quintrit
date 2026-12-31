//! Vec-LUT (`vlut.cpp`) ternary weight format decoders.
//!
//! Supports the lossless column-major / K-tiled base-3 ternary formats emitted by `OpenBitSys/vlut.cpp`:
//! - `GGML_TYPE_I1_V` (45): 5 trits per byte (base-3, 0..=242) for `(cols / 20) * 4` column groups, plus
//!   `(cols % 20) / 4` trailing 4-trit bytes (base-3, 0..=80), column-major.
//! - `GGML_TYPE_I1_V_2` (46): same base-3 encoding as `I1_V`, with K-tiling of 2 consecutive 5-trit column groups
//!   across all rows (`dst[(i / 2) * rows * 2 + j * 2 + (i % 2)]`), followed by column-major trailing 4-trit groups.
//! - `GGML_TYPE_I2_V` (40): 4 trits per byte (base-3, 0..=80), column-major (`dst[i * rows + j]`).
//! - `GGML_TYPE_I2_V_8` (43): 4 trits per byte (base-3, 0..=80), K-tiled by 8 column groups across all rows
//!   (`dst[(i / 8) * rows * 8 + j * 8 + (i % 8)]`).
//!
//! Per-tensor floating-point weight scales are stored in companion 1-element `F32` tensors named `<prefix>.scale`.

use super::TernaryDecoder;
use crate::gguf::{GGML_TYPE_I1_V, GGML_TYPE_I1_V_2, GGML_TYPE_I2_V, GGML_TYPE_I2_V_8};
use quintrit_core::lut::transform_weights_lut;
use quintrit_core::pack::pack_matrix;

/// Returns the bytes per row for `I1_V` and `I1_V_2`, or `None` if `cols` is not a multiple of 4.
#[inline]
pub fn i1_v_row_bytes(cols: usize) -> Option<usize> {
    cols.is_multiple_of(4).then_some((cols / 20) * 4 + (cols % 20) / 4)
}

#[inline]
fn decode_5_trits(byte: u8) -> Result<[i8; 5], String> {
    if byte > 242 {
        return Err(format!("invalid 5-trit VLUT byte {byte} (expected 0..=242)"));
    }
    let mut v = byte;
    let mut out = [0i8; 5];
    for slot in &mut out {
        *slot = (v % 3) as i8 - 1;
        v /= 3;
    }
    Ok(out)
}

#[inline]
fn decode_4_trits(byte: u8) -> Result<[i8; 4], String> {
    if byte > 80 {
        return Err(format!("invalid 4-trit VLUT byte {byte} (expected 0..=80)"));
    }
    let mut v = byte;
    let mut out = [0i8; 4];
    for slot in &mut out {
        *slot = (v % 3) as i8 - 1;
        v /= 3;
    }
    Ok(out)
}

fn unpack_i1_v_common(data: &[u8], rows: usize, cols: usize, k_tile: usize, out: &mut [i8]) -> Result<(), String> {
    if !cols.is_multiple_of(4) {
        return Err(format!("VLUT I1_V cols ({cols}) must be a multiple of 4"));
    }
    let blck_num = (cols / 20) * 4;
    let blck_remain = (cols % 20) / 4;
    let row_bytes = blck_num + blck_remain;
    let expected = rows.checked_mul(row_bytes).ok_or_else(|| "VLUT tensor size overflow".to_string())?;
    if data.len() < expected {
        return Err(format!("VLUT I1_V buffer too short: expected {expected} bytes, got {}", data.len()));
    }
    if out.len() != rows * cols {
        return Err(format!("output buffer holds {} trits, expected {}", out.len(), rows * cols));
    }

    if k_tile == 1 {
        for i in 0..blck_num {
            let col_base = i * 5;
            let src_base = i * rows;
            for j in 0..rows {
                let trits = decode_5_trits(data[src_base + j])?;
                out[j * cols + col_base..j * cols + col_base + 5].copy_from_slice(&trits);
            }
        }
    } else {
        debug_assert_eq!(k_tile, 2);
        debug_assert!(blck_num.is_multiple_of(2));
        for g in 0..blck_num / 2 {
            let col_base0 = (g * 2) * 5;
            let col_base1 = col_base0 + 5;
            let src_base = g * rows * 2;
            for j in 0..rows {
                let t0 = decode_5_trits(data[src_base + j * 2])?;
                let t1 = decode_5_trits(data[src_base + j * 2 + 1])?;
                let row_off = j * cols;
                out[row_off + col_base0..row_off + col_base0 + 5].copy_from_slice(&t0);
                out[row_off + col_base1..row_off + col_base1 + 5].copy_from_slice(&t1);
            }
        }
    }

    let tail_col_start = blck_num * 5;
    for i in 0..blck_remain {
        let col_base = tail_col_start + i * 4;
        let src_base = (blck_num + i) * rows;
        for j in 0..rows {
            let trits = decode_4_trits(data[src_base + j])?;
            out[j * cols + col_base..j * cols + col_base + 4].copy_from_slice(&trits);
        }
    }
    Ok(())
}

fn unpack_i2_v_common(data: &[u8], rows: usize, cols: usize, k_tile: usize, out: &mut [i8]) -> Result<(), String> {
    if !cols.is_multiple_of(4 * k_tile) {
        return Err(format!("VLUT I2_V cols ({cols}) must be a multiple of {}", 4 * k_tile));
    }
    let n_groups = cols / 4;
    let expected = rows.checked_mul(n_groups).ok_or_else(|| "VLUT tensor size overflow".to_string())?;
    if data.len() < expected {
        return Err(format!("VLUT I2_V buffer too short: expected {expected} bytes, got {}", data.len()));
    }
    if out.len() != rows * cols {
        return Err(format!("output buffer holds {} trits, expected {}", out.len(), rows * cols));
    }

    if k_tile == 1 {
        for i in 0..n_groups {
            let col_base = i * 4;
            let src_base = i * rows;
            for j in 0..rows {
                let trits = decode_4_trits(data[src_base + j])?;
                out[j * cols + col_base..j * cols + col_base + 4].copy_from_slice(&trits);
            }
        }
    } else {
        for g in 0..n_groups / k_tile {
            let src_base = g * rows * k_tile;
            let group_col_base = g * k_tile * 4;
            for j in 0..rows {
                let row_off = j * cols + group_col_base;
                let src_row = src_base + j * k_tile;
                for t in 0..k_tile {
                    let trits = decode_4_trits(data[src_row + t])?;
                    out[row_off + t * 4..row_off + t * 4 + 4].copy_from_slice(&trits);
                }
            }
        }
    }
    Ok(())
}

/// Decoder for `vlut.cpp` `GGML_TYPE_I1_V` (45, ~1.60 bpw, column-major).
pub struct I1VDecoder;

impl TernaryDecoder for I1VDecoder {
    #[inline]
    fn tensor_type(&self) -> u32 {
        GGML_TYPE_I1_V
    }

    #[inline]
    fn format_name(&self) -> &'static str {
        "GGML_TYPE_I1_V"
    }

    #[inline]
    fn nominal_bpw(&self) -> f32 {
        1.6
    }

    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String> {
        let mut out = vec![0i8; rows * cols];
        unpack_i1_v_common(data, rows, cols, 1, &mut out)?;
        Ok(out)
    }

    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out: &mut [i8]) -> Result<(), String> {
        unpack_i1_v_common(data, rows, cols, 1, out)
    }

    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let trits = self.unpack_trits(data, rows, cols)?;
        let packed = pack_matrix(&trits, rows, cols);
        Ok(transform_weights_lut(&packed, rows, cols))
    }
}

/// Decoder for `vlut.cpp` `GGML_TYPE_I1_V_2` (46, ~1.60 bpw, K-tile 2).
pub struct I1V2Decoder;

impl TernaryDecoder for I1V2Decoder {
    #[inline]
    fn tensor_type(&self) -> u32 {
        GGML_TYPE_I1_V_2
    }

    #[inline]
    fn format_name(&self) -> &'static str {
        "GGML_TYPE_I1_V_2"
    }

    #[inline]
    fn nominal_bpw(&self) -> f32 {
        1.6
    }

    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String> {
        let mut out = vec![0i8; rows * cols];
        unpack_i1_v_common(data, rows, cols, 2, &mut out)?;
        Ok(out)
    }

    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out: &mut [i8]) -> Result<(), String> {
        unpack_i1_v_common(data, rows, cols, 2, out)
    }

    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let trits = self.unpack_trits(data, rows, cols)?;
        let packed = pack_matrix(&trits, rows, cols);
        Ok(transform_weights_lut(&packed, rows, cols))
    }
}

/// Decoder for `vlut.cpp` `GGML_TYPE_I2_V` (40, 2.00 bpw, column-major base-3).
pub struct I2VDecoder;

impl TernaryDecoder for I2VDecoder {
    #[inline]
    fn tensor_type(&self) -> u32 {
        GGML_TYPE_I2_V
    }

    #[inline]
    fn format_name(&self) -> &'static str {
        "GGML_TYPE_I2_V"
    }

    #[inline]
    fn nominal_bpw(&self) -> f32 {
        2.0
    }

    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String> {
        let mut out = vec![0i8; rows * cols];
        unpack_i2_v_common(data, rows, cols, 1, &mut out)?;
        Ok(out)
    }

    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out: &mut [i8]) -> Result<(), String> {
        unpack_i2_v_common(data, rows, cols, 1, out)
    }

    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let trits = self.unpack_trits(data, rows, cols)?;
        let packed = pack_matrix(&trits, rows, cols);
        Ok(transform_weights_lut(&packed, rows, cols))
    }
}

/// Decoder for `vlut.cpp` `GGML_TYPE_I2_V_8` (43, 2.00 bpw, K-tile 8 base-3).
pub struct I2V8Decoder;

impl TernaryDecoder for I2V8Decoder {
    #[inline]
    fn tensor_type(&self) -> u32 {
        GGML_TYPE_I2_V_8
    }

    #[inline]
    fn format_name(&self) -> &'static str {
        "GGML_TYPE_I2_V_8"
    }

    #[inline]
    fn nominal_bpw(&self) -> f32 {
        2.0
    }

    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String> {
        let mut out = vec![0i8; rows * cols];
        unpack_i2_v_common(data, rows, cols, 8, &mut out)?;
        Ok(out)
    }

    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out: &mut [i8]) -> Result<(), String> {
        unpack_i2_v_common(data, rows, cols, 8, out)
    }

    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
        let trits = self.unpack_trits(data, rows, cols)?;
        let packed = pack_matrix(&trits, rows, cols);
        Ok(transform_weights_lut(&packed, rows, cols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_i1_v_ref(trits: &[i8], rows: usize, cols: usize, k_tile: usize) -> Vec<u8> {
        let blck_num = (cols / 20) * 4;
        let blck_remain = (cols % 20) / 4;
        let mut dst = vec![0u8; rows * (blck_num + blck_remain)];
        for i in 0..blck_num {
            for j in 0..rows {
                let mut w = 0u8;
                for k in (0..5).rev() {
                    let t = (trits[j * cols + i * 5 + k] + 1) as u8;
                    w = w * 3 + t;
                }
                let idx = if k_tile == 1 {
                    i * rows + j
                } else {
                    (i / k_tile) * rows * k_tile + j * k_tile + (i % k_tile)
                };
                dst[idx] = w;
            }
        }
        for i in 0..blck_remain {
            for j in 0..rows {
                let mut w = 0u8;
                for k in (0..4).rev() {
                    let t = (trits[j * cols + blck_num * 5 + i * 4 + k] + 1) as u8;
                    w = w * 3 + t;
                }
                dst[(blck_num + i) * rows + j] = w;
            }
        }
        dst
    }

    fn pack_i2_v_ref(trits: &[i8], rows: usize, cols: usize, k_tile: usize) -> Vec<u8> {
        let n_groups = cols / 4;
        let mut dst = vec![0u8; rows * n_groups];
        for i in 0..n_groups {
            for j in 0..rows {
                let mut w = 0u8;
                for k in (0..4).rev() {
                    let t = (trits[j * cols + i * 4 + k] + 1) as u8;
                    w = w * 3 + t;
                }
                let idx = if k_tile == 1 {
                    i * rows + j
                } else {
                    (i / k_tile) * rows * k_tile + j * k_tile + (i % k_tile)
                };
                dst[idx] = w;
            }
        }
        dst
    }

    fn sample_trits(rows: usize, cols: usize) -> Vec<i8> {
        (0..rows * cols).map(|i| ((i * 7 + i / 13) % 3) as i8 - 1).collect()
    }

    #[test]
    fn i1_v_and_i1_v_2_roundtrip_with_tail() {
        // 36 = 1*20 + 4*4 -> exercises both 5-trit blocks and 4-trit tail.
        for (rows, cols) in [(32, 36), (64, 128), (32, 16), (32, 20)] {
            let trits = sample_trits(rows, cols);
            let p1 = pack_i1_v_ref(&trits, rows, cols, 1);
            assert_eq!(I1VDecoder.unpack_trits(&p1, rows, cols).unwrap(), trits);

            let p2 = pack_i1_v_ref(&trits, rows, cols, 2);
            assert_eq!(I1V2Decoder.unpack_trits(&p2, rows, cols).unwrap(), trits);
        }
    }

    #[test]
    fn i2_v_and_i2_v_8_roundtrip() {
        let (rows, cols) = (32, 64);
        let trits = sample_trits(rows, cols);
        let p1 = pack_i2_v_ref(&trits, rows, cols, 1);
        assert_eq!(I2VDecoder.unpack_trits(&p1, rows, cols).unwrap(), trits);

        let p8 = pack_i2_v_ref(&trits, rows, cols, 8);
        assert_eq!(I2V8Decoder.unpack_trits(&p8, rows, cols).unwrap(), trits);
    }

    #[test]
    fn rejects_invalid_base3_bytes() {
        let mut bad = vec![0u8; 32 * 4];
        bad[5] = 243;
        assert!(I1V2Decoder.unpack_trits(&bad, 32, 20).is_err());

        let mut bad_tail = vec![0u8; 32 * 5];
        bad_tail[32 * 4 + 3] = 81;
        assert!(I1V2Decoder.unpack_trits(&bad_tail, 32, 24).is_err());
    }
}
