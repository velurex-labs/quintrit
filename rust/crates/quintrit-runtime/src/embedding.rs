//! Text embedding extraction: pooling strategies and L2 normalization.
//!
//! Decoder-only models (such as BitNet-embedding-0.6B, Qwen3, Falcon3, and LLaMA) produce one
//! RMS-normalized hidden vector per token position. This module pools those hidden states into a
//! single vector of length `hidden_size` and optionally normalizes it to unit L2 length.

use serde::{Deserialize, Serialize};

/// Strategy for collapsing per-token hidden states into a single embedding vector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PoolingType {
    /// Use the hidden state of the last token (default for causal decoder-only embedding models).
    #[default]
    Last,
    /// Arithmetic mean of the hidden states across all token positions.
    Mean,
    /// Use the hidden state of the first token (position 0).
    Cls,
}

impl PoolingType {
    /// Parses a pooling strategy name (`"last"`, `"last_token"`, `"mean"`, or `"cls"`), case-insensitively.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "last" | "last_token" | "eos" => Ok(Self::Last),
            "mean" | "avg" | "average" => Ok(Self::Mean),
            "cls" | "first" => Ok(Self::Cls),
            other => Err(format!("unsupported pooling strategy '{other}' (expected 'last', 'mean', or 'cls')")),
        }
    }

    /// Lowercase canonical name of the pooling strategy.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Mean => "mean",
            Self::Cls => "cls",
        }
    }
}

/// Options controlling embedding extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingOptions {
    /// Pooling strategy applied across token positions.
    pub pooling: PoolingType,
    /// Whether to L2-normalize the resulting embedding vector to unit length.
    pub normalize: bool,
}

impl Default for EmbeddingOptions {
    fn default() -> Self {
        Self { pooling: PoolingType::Last, normalize: true }
    }
}

/// Output of a single embedding call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// Pooled (and optionally L2-normalized) hidden vector of length `hidden_size`.
    pub embedding: Vec<f32>,
    /// Number of input tokens processed (including BOS/EOS tokens added by the tokenizer).
    pub prompt_tokens: usize,
}

crate::dispatch::multiversion! {
    /// Accumulates row-major `[seq_len, hidden_size]` values column-wise in `f64` and writes the mean as `f32`.
    fn mean_pool_rows(states: &[f32], seq_len: usize, hidden_size: usize, acc: &mut [f64], out: &mut [f32]) {
        for row in states.chunks_exact(hidden_size) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += v as f64;
            }
        }
        let inv = 1.0 / (seq_len as f64);
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = (a * inv) as f32;
        }
    }
}

/// Pools a row-major buffer of token hidden states `[seq_len, hidden_size]` into a vector of length `hidden_size`.
///
/// For [`PoolingType::Mean`], accumulation uses `f64` to avoid precision loss across long sequences.
pub fn pool_hidden_states(
    states: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: PoolingType,
) -> Result<Vec<f32>, String> {
    if seq_len == 0 {
        return Err("cannot pool an empty sequence (seq_len == 0)".to_string());
    }
    if hidden_size == 0 {
        return Err("cannot pool zero-width hidden states (hidden_size == 0)".to_string());
    }
    let expected = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| "hidden state buffer size overflow".to_string())?;
    if states.len() != expected {
        return Err(format!("expected {expected} floats ({seq_len} x {hidden_size}), got {}", states.len()));
    }
    match pooling {
        PoolingType::Cls => Ok(states[..hidden_size].to_vec()),
        PoolingType::Last => {
            let start = (seq_len - 1) * hidden_size;
            Ok(states[start..start + hidden_size].to_vec())
        }
        PoolingType::Mean => {
            let mut acc = vec![0.0f64; hidden_size];
            let mut out = vec![0.0f32; hidden_size];
            mean_pool_rows(states, seq_len, hidden_size, &mut acc, &mut out);
            Ok(out)
        }
    }
}

/// Normalizes `vec` in place to unit L2 length using an `f64` norm accumulator.
///
/// A zero vector (or a vector whose norm is non-finite) is left unchanged to avoid producing `NaN`.
pub fn l2_normalize(vec: &mut [f32]) {
    let sum_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = sum_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v = ((*v as f64) * inv) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_strategies_produce_expected_vectors() {
        // 3 tokens, hidden_size = 4
        let states = [
            1.0f32, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
        ];
        assert_eq!(pool_hidden_states(&states, 3, 4, PoolingType::Cls).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(pool_hidden_states(&states, 3, 4, PoolingType::Last).unwrap(), vec![9.0, 10.0, 11.0, 12.0]);
        assert_eq!(pool_hidden_states(&states, 3, 4, PoolingType::Mean).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn pooling_rejects_invalid_shapes() {
        assert!(pool_hidden_states(&[], 0, 4, PoolingType::Mean).is_err());
        assert!(pool_hidden_states(&[1.0, 2.0], 1, 0, PoolingType::Cls).is_err());
        assert!(pool_hidden_states(&[1.0, 2.0, 3.0], 2, 2, PoolingType::Last).is_err());
    }

    #[test]
    fn l2_normalize_produces_unit_vector_and_preserves_zero() {
        let mut v = vec![3.0f32, 4.0f32];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        let mut zero = vec![0.0f32, 0.0f32, 0.0f32];
        l2_normalize(&mut zero);
        assert_eq!(zero, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn parse_pooling_accepts_expected_aliases() {
        assert_eq!(PoolingType::parse("last").unwrap(), PoolingType::Last);
        assert_eq!(PoolingType::parse("LAST_TOKEN").unwrap(), PoolingType::Last);
        assert_eq!(PoolingType::parse("eos").unwrap(), PoolingType::Last);
        assert_eq!(PoolingType::parse("mean").unwrap(), PoolingType::Mean);
        assert_eq!(PoolingType::parse("average").unwrap(), PoolingType::Mean);
        assert_eq!(PoolingType::parse("cls").unwrap(), PoolingType::Cls);
        assert!(PoolingType::parse("max").is_err());
    }
}
