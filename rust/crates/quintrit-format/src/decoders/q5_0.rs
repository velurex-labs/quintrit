//! llama.cpp `Q5_0` (GGML type 6, 5.5 bpw): blocks of 32 weights in 22 bytes.
//!
//! # Storage layout (`block_q5_0`)
//! - `d`: 2-byte IEEE 754 FP16 scale at offset `0..2`.
//! - `qh[4]`: 32 high bits (little endian), bit `j` belongs to weight `j`.
//! - `qs[16]`: 16 bytes of low nibbles; byte `j` holds weight `j` (low nibble) and weight `j + 16` (high nibble).
//!
//! A weight is `d * (((high bit << 4) | nibble) - 16)`, an integer in `-16..=15` times the block scale. Such a
//! value fits an `int8` code exactly, so a `Q5_0` tensor converts losslessly to `Q8_0` (same scale, 34-byte blocks).

/// Weights per `Q5_0` block.
const QK5_0: usize = 32;
/// Bytes per `Q5_0` block.
const BLOCK_BYTES_Q5_0: usize = 22;
/// Bytes per `Q8_0` block (`f16 d` and 32 `int8` codes).
const BLOCK_BYTES_Q8_0: usize = 34;

/// Converts the raw payload of a `Q5_0` tensor into the payload of the equivalent `Q8_0` tensor.
///
/// The scales are copied unchanged and the codes `(high bit << 4 | nibble) - 16` are stored as `int8`, so the
/// dequantized values are bit-identical to those of the `Q5_0` tensor.
pub fn q5_0_to_q8_0(data: &[u8]) -> Result<Vec<u8>, String> {
    if !data.len().is_multiple_of(BLOCK_BYTES_Q5_0) {
        return Err(format!("Q5_0 data of {} bytes is not a multiple of the block size {BLOCK_BYTES_Q5_0}", data.len()));
    }
    let mut out = Vec::with_capacity(data.len() / BLOCK_BYTES_Q5_0 * BLOCK_BYTES_Q8_0);
    for b in data.chunks_exact(BLOCK_BYTES_Q5_0) {
        out.extend_from_slice(&b[0..2]);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        let mut codes = [0i8; QK5_0];
        for j in 0..QK5_0 / 2 {
            let hi0 = ((qh >> j) & 1) << 4;
            let hi1 = ((qh >> (j + 16)) & 1) << 4;
            codes[j] = ((qs[j] as u32 & 0x0F) | hi0) as i32 as i8 - 16;
            codes[j + 16] = ((qs[j] as u32 >> 4) | hi1) as i32 as i8 - 16;
        }
        out.extend(codes.iter().map(|&c| c as u8));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_ggml_dequantization() {
        // Two blocks with a pseudo-random payload.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let mut raw = Vec::new();
        for _ in 0..2 {
            raw.extend_from_slice(&[0x00, 0x3C]); // f16 1.0
            for _ in 0..20 {
                raw.push(next());
            }
        }
        let q8 = q5_0_to_q8_0(&raw).unwrap();
        assert_eq!(q8.len(), 2 * BLOCK_BYTES_Q8_0);
        for (b, o) in raw.chunks_exact(BLOCK_BYTES_Q5_0).zip(q8.chunks_exact(BLOCK_BYTES_Q8_0)) {
            assert_eq!(&o[0..2], &b[0..2]);
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            for j in 0..16 {
                // Reference: ggml `dequantize_row_q5_0`.
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = ((b[6 + j] as u32 & 0x0F) | xh0) as i32 - 16;
                let x1 = ((b[6 + j] as u32 >> 4) | xh1) as i32 - 16;
                assert_eq!(o[2 + j] as i8 as i32, x0);
                assert_eq!(o[2 + j + 16] as i8 as i32, x1);
            }
        }
    }

    #[test]
    fn rejects_partial_block() {
        assert!(q5_0_to_q8_0(&[0u8; 21]).is_err());
    }
}
