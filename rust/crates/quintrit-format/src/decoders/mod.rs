//! Modular GGUF tensor format decoding and transcoding subsystem.
//!
//! Rather than accumulating format conversions in a monolithic module, this subsystem
//! decomposes each GGML quantization format into an isolated, self-contained implementation
//! conforming to the [`TernaryDecoder`] trait.

pub mod i2_s;
pub mod ptq1_0;
pub mod q2_0;
pub mod q5_0;
pub mod tq1_0;
pub mod tq2_0;
pub mod vlut;

pub use i2_s::I2sDecoder;
pub use ptq1_0::{decode_ptq1_0, decode_ptq1_0_packed};
pub use q2_0::{decode_q2_0, decode_q2_0_packed};
pub use q5_0::q5_0_to_q8_0;
pub use tq1_0::{decode_tq1_0_packed, Tq1_0Decoder};
pub use tq2_0::{decode_tq2_0_packed, Tq2_0Decoder};
pub use vlut::{I1V2Decoder, I1VDecoder, I2V8Decoder, I2VDecoder};

use crate::gguf::{
    GGML_TYPE_I1_V, GGML_TYPE_I1_V_2, GGML_TYPE_I2_S, GGML_TYPE_I2_V, GGML_TYPE_I2_V_8, GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0,
};

/// Common contract for all ternary quantization formats in GGUF.
pub trait TernaryDecoder: Send + Sync {
    /// Returns the unique GGML integer type constant (e.g., `36` for `I2_S`, `34` for `TQ1_0`).
    fn tensor_type(&self) -> u32;

    /// Canonical human-readable format identifier.
    fn format_name(&self) -> &'static str;

    /// Nominal storage density in bits per weight.
    fn nominal_bpw(&self) -> f32;

    /// Unpacks raw tensor bytes into a contiguous slice of trits in `{-1, 0, +1}`.
    fn unpack_trits(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, String>;

    /// Bytes of one row of `cols` weights, if the rows of a tensor are stored independently one after another (so that a
    /// block of rows can be decoded from its own slice of the payload); `None` if they are not. The fused transcoder
    /// ([`crate::transcoder::transcode_to_tiled`]) needs it to convert block by block on several threads.
    fn row_bytes(&self, _cols: usize) -> Option<usize> {
        None
    }

    /// Like [`Self::unpack_trits`], but writes into `out` (`rows * cols` trits) so that the caller can reuse the buffer.
    fn unpack_trits_into(&self, data: &[u8], rows: usize, cols: usize, out: &mut [i8]) -> Result<(), String> {
        let trits = self.unpack_trits(data, rows, cols)?;
        if out.len() != trits.len() {
            return Err(format!("output buffer holds {} trits, expected {}", out.len(), trits.len()));
        }
        out.copy_from_slice(&trits);
        Ok(())
    }

    /// Transcodes raw tensor bytes directly into 1.60 bpw velurex encoding 32-row tiled format in RAM.
    fn transcode_to_velurex_tiled(&self, data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String>;
}

/// Static decoder instance for Microsoft BitNet planar (`GGML_TYPE_I2_S` = 36).
pub static I2_S_DECODER: I2sDecoder = I2sDecoder;

/// Static decoder instance for llama.cpp TQ1_0 (`GGML_TYPE_TQ1_0` = 34).
pub static TQ1_0_DECODER: Tq1_0Decoder = Tq1_0Decoder;

/// Static decoder instance for llama.cpp TQ2_0 (`GGML_TYPE_TQ2_0` = 35).
pub static TQ2_0_DECODER: Tq2_0Decoder = Tq2_0Decoder;

/// Static decoder instance for `vlut.cpp` `I1_V` (`GGML_TYPE_I1_V` = 45).
pub static I1_V_DECODER: I1VDecoder = I1VDecoder;

/// Static decoder instance for `vlut.cpp` `I1_V_2` (`GGML_TYPE_I1_V_2` = 46).
pub static I1_V_2_DECODER: I1V2Decoder = I1V2Decoder;

/// Static decoder instance for `vlut.cpp` `I2_V` (`GGML_TYPE_I2_V` = 40).
pub static I2_V_DECODER: I2VDecoder = I2VDecoder;

/// Static decoder instance for `vlut.cpp` `I2_V_8` (`GGML_TYPE_I2_V_8` = 43).
pub static I2_V_8_DECODER: I2V8Decoder = I2V8Decoder;

/// Resolves a [`TernaryDecoder`] implementation based on the GGUF `tensor_type` ID.
pub fn get_ternary_decoder(tensor_type: u32) -> Result<&'static dyn TernaryDecoder, String> {
    match tensor_type {
        GGML_TYPE_I2_S => Ok(&I2_S_DECODER),
        GGML_TYPE_TQ1_0 => Ok(&TQ1_0_DECODER),
        GGML_TYPE_TQ2_0 => Ok(&TQ2_0_DECODER),
        GGML_TYPE_I1_V => Ok(&I1_V_DECODER),
        GGML_TYPE_I1_V_2 => Ok(&I1_V_2_DECODER),
        GGML_TYPE_I2_V => Ok(&I2_V_DECODER),
        GGML_TYPE_I2_V_8 => Ok(&I2_V_8_DECODER),
        other => Err(format!(
            "Unsupported GGML tensor type code {} (supported ternary formats: I2_S=36, TQ1_0=34, TQ2_0=35, I1_V=45, I1_V_2=46, I2_V=40, I2_V_8=43)",
            other
        )),
    }
}

/// Checks whether a given GGML `tensor_type` is a supported ternary format.
pub fn is_supported_ternary_type(tensor_type: u32) -> bool {
    matches!(
        tensor_type,
        GGML_TYPE_I2_S
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_I1_V
            | GGML_TYPE_I1_V_2
            | GGML_TYPE_I2_V
            | GGML_TYPE_I2_V_8
    )
}

/// Returns a list of all currently supported ternary formats: `(format_name, tensor_type, bpw)`.
pub fn supported_ternary_formats() -> Vec<(&'static str, u32, f32)> {
    vec![
        (I2_S_DECODER.format_name(), I2_S_DECODER.tensor_type(), I2_S_DECODER.nominal_bpw()),
        (TQ1_0_DECODER.format_name(), TQ1_0_DECODER.tensor_type(), TQ1_0_DECODER.nominal_bpw()),
        (TQ2_0_DECODER.format_name(), TQ2_0_DECODER.tensor_type(), TQ2_0_DECODER.nominal_bpw()),
        (I1_V_DECODER.format_name(), I1_V_DECODER.tensor_type(), I1_V_DECODER.nominal_bpw()),
        (I1_V_2_DECODER.format_name(), I1_V_2_DECODER.tensor_type(), I1_V_2_DECODER.nominal_bpw()),
        (I2_V_DECODER.format_name(), I2_V_DECODER.tensor_type(), I2_V_DECODER.nominal_bpw()),
        (I2_V_8_DECODER.format_name(), I2_V_8_DECODER.tensor_type(), I2_V_8_DECODER.nominal_bpw()),
    ]
}

/// Converts an IEEE 754 half-precision value to f32 (used for the per-block scales of TQ formats).
pub(crate) fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // Subnormal half: normalise.
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Per-block scale `d` of a TQ1_0 / TQ2_0 tensor if all blocks share the same value.
///
/// The GEMV layers take a single weight scale per tensor. Ternary-trained models store the same
/// `d` in every block, so the scale is representable; tensors whose blocks differ return `None`
/// (they cannot be executed correctly with a per-tensor scale). Other formats return `None` too.
pub fn uniform_block_scale(tensor_type: u32, data: &[u8]) -> Option<f32> {
    let (block_bytes, scale_offset) = match tensor_type {
        GGML_TYPE_TQ1_0 => (tq1_0::BLOCK_BYTES_TQ1_0, 52usize),
        GGML_TYPE_TQ2_0 => (tq2_0::BLOCK_BYTES_TQ2_0, 64usize),
        _ => return None,
    };
    if data.is_empty() || data.len() % block_bytes != 0 {
        return None;
    }
    let read = |block: &[u8]| u16::from_le_bytes([block[scale_offset], block[scale_offset + 1]]);
    let mut blocks = data.chunks_exact(block_bytes);
    let first = read(blocks.next()?);
    if blocks.all(|b| read(b) == first) {
        Some(half_to_f32(first))
    } else {
        None
    }
}
