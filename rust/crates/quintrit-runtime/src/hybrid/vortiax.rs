//! Support for Vortiax Flow GGUF extensions: pruned output head (`output.kept` with
//! `vortiax.out_kept_ids`) and learned MoE expert predictors (`vx.pred.n1`, `vx.pred.n2`,
//! stored as `GGML_TYPE_I8` byte blobs in the `VPR1` binary format).
//!
//! ## `VPR1` binary layout (little-endian)
//!
//! - Header (16 bytes):
//!   - `magic`: `[u8; 4]` = `b"VPR1"`
//!   - `n_layers`: `u32` (total number of decoder layers)
//!   - `n_in`: `u32` (input hidden dimension, `embedding_length`)
//!   - `n_out`: `u32` (number of routed experts, `expert_count`)
//! - Followed by `n_layers` sequential records:
//!   - `present`: `u32` (`0` = absent, `1` = present)
//!   - When `present == 1`: `n_in * n_out` IEEE 754 binary16 (`f16`) weights
//!     stored row-major (`[n_out, n_in]` or `[expert, hidden]`).

use crate::config::ModelConfig;
use crate::hybrid::{Loader, Proj, ProjScratch};
use crate::ops::f16_to_f32;
use quintrit_format::{GgufFile, GgufMetadataValue, GGML_TYPE_I8};

/// Vortiax metadata keys recognized by this runtime.
pub const METADATA_KEYS: [&str; 1] = ["vortiax.out_kept_ids"];

/// Magic bytes at the start of every `VPR1` expert predictor tensor.
pub const VPR1_MAGIC: &[u8; 4] = b"VPR1";

/// Parses and validates `vortiax.out_kept_ids` from GGUF metadata.
///
/// The array must be non-empty, strictly increasing, and every ID must be `< vocab_size`.
pub fn parse_kept_ids(g: &GgufFile, vocab_size: usize) -> Result<Option<Vec<usize>>, String> {
    let Some(val) = g.metadata.get("vortiax.out_kept_ids") else {
        return Ok(None);
    };
    let arr = match val {
        GgufMetadataValue::Array(a) => a,
        _ => return Err("metadata 'vortiax.out_kept_ids' must be an array of integers".into()),
    };
    if arr.is_empty() {
        return Err("metadata 'vortiax.out_kept_ids' must not be empty".into());
    }
    if arr.len() > vocab_size {
        return Err(format!(
            "metadata 'vortiax.out_kept_ids' has {} entries, exceeding vocab_size {vocab_size}",
            arr.len()
        ));
    }
    let mut ids = Vec::with_capacity(arr.len());
    let mut prev: Option<usize> = None;
    for (i, item) in arr.iter().enumerate() {
        let id = item
            .as_usize()
            .ok_or_else(|| format!("metadata 'vortiax.out_kept_ids[{i}]' must be a non-negative integer"))?;
        if id >= vocab_size {
            return Err(format!(
                "metadata 'vortiax.out_kept_ids[{i}]' = {id} is out of bounds for vocab_size {vocab_size}"
            ));
        }
        if let Some(p) = prev
            && id <= p
        {
            return Err(format!(
                "metadata 'vortiax.out_kept_ids' must be strictly increasing (index {i}: {id} <= {p})"
            ));
        }
        prev = Some(id);
        ids.push(id);
    }
    Ok(Some(ids))
}

/// Validates Vortiax metadata and tensor descriptors (`output.kept`, `vx.pred.n1`, `vx.pred.n2`)
/// without loading full weight matrices into RAM.
pub fn validate_vortiax(g: &GgufFile, config: &ModelConfig) -> Result<(), String> {
    let kept_ids = parse_kept_ids(g, config.vocab_size)?;
    let has_kept_tensor = g.tensors.contains_key("output.kept");
    match (kept_ids.as_ref(), has_kept_tensor) {
        (Some(ids), true) => {
            let t = &g.tensors["output.kept"];
            let expected = [config.hidden_size, ids.len()];
            if t.shape.as_slice() != expected {
                return Err(format!(
                    "tensor 'output.kept' has shape {:?}, expected {expected:?}",
                    t.shape
                ));
            }
        }
        (Some(_), false) => {
            return Err("metadata 'vortiax.out_kept_ids' is present without tensor 'output.kept'".into());
        }
        (None, true) => {
            return Err("tensor 'output.kept' is present without metadata 'vortiax.out_kept_ids'".into());
        }
        (None, false) => {}
    }

    for name in ["vx.pred.n1", "vx.pred.n2"] {
        if let Some(t) = g.tensors.get(name) {
            if t.tensor_type != GGML_TYPE_I8 {
                return Err(format!(
                    "tensor '{name}' must have type I8 ({GGML_TYPE_I8}), got {}",
                    t.tensor_type
                ));
            }
            let bytes = g
                .get_tensor_data(name)
                .ok_or_else(|| format!("tensor '{name}' bytes are out of range"))?;
            let pred = ExpertPredictor::parse_header_and_validate(bytes)
                .map_err(|e| format!("tensor '{name}': {e}"))?;
            if pred.n_layers != config.num_hidden_layers {
                return Err(format!(
                    "tensor '{name}': VPR1 n_layers={} does not match block_count={}",
                    pred.n_layers, config.num_hidden_layers
                ));
            }
            if pred.n_in != config.hidden_size {
                return Err(format!(
                    "tensor '{name}': VPR1 n_in={} does not match hidden_size={}",
                    pred.n_in, config.hidden_size
                ));
            }
        }
    }
    Ok(())
}

/// Returns `true` when the user explicitly requests the full vocabulary output head via
/// `QUINTRIT_VOCAB_FULL_HEAD=1` (matching Vortiax Flow's `LLAMA_VOCAB_FULL_HEAD=1`).
pub fn full_head_requested() -> bool {
    std::env::var("QUINTRIT_VOCAB_FULL_HEAD")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Pruned vocabulary output head (`output.kept` + `vortiax.out_kept_ids`).
///
/// Computes logits only for the kept token rows and writes `f32::NEG_INFINITY` into
/// all pruned positions of the full `vocab_size` output vector.
#[derive(Clone)]
pub struct KeptOutputHead {
    pub kept_ids: Vec<usize>,
    pub head: Proj,
}

impl KeptOutputHead {
    /// Projects `x` through the pruned output matrix and scatters results into `logits`
    /// (length `vocab_size`), filling pruned entries with `-inf`.
    pub fn forward(&self, x: &[f32], logits: &mut [f32], scratch: &mut ProjScratch) {
        let mut kept_logits = vec![0.0f32; self.kept_ids.len()];
        self.head.forward(x, &mut kept_logits, scratch);
        logits.fill(f32::NEG_INFINITY);
        for (&id, &val) in self.kept_ids.iter().zip(&kept_logits) {
            if id < logits.len() {
                logits[id] = val;
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.head.memory_bytes() + self.kept_ids.len() * size_of::<usize>()
    }
}

/// Metadata summary produced by validating a `VPR1` blob without copying the weight matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vpr1Summary {
    pub n_layers: usize,
    pub n_in: usize,
    pub n_out: usize,
    pub present_layers: Vec<usize>,
}

/// Learned linear expert predictor loaded from a `VPR1` binary tensor (`vx.pred.n1` / `vx.pred.n2`).
#[derive(Clone)]
pub struct ExpertPredictor {
    pub n_layers: usize,
    pub n_in: usize,
    pub n_out: usize,
    /// Per-layer matrix of `n_out * n_in` IEEE 754 `f16` bits (or `None` when absent for that layer).
    layers: Vec<Option<Vec<u16>>>,
}

impl ExpertPredictor {
    fn parse_inner(bytes: &[u8], load_weights: bool) -> Result<(Vpr1Summary, Vec<Option<Vec<u16>>>), String> {
        if bytes.len() < 16 {
            return Err(format!("VPR1 blob too short ({} bytes, need at least 16)", bytes.len()));
        }
        if &bytes[0..4] != VPR1_MAGIC {
            return Err(format!("invalid VPR1 magic {:?}, expected {:?}", &bytes[0..4], VPR1_MAGIC));
        }
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let n_layers = u32_at(4) as usize;
        let n_in = u32_at(8) as usize;
        let n_out = u32_at(12) as usize;
        if n_layers == 0 || n_in == 0 || n_out == 0 {
            return Err(format!("invalid VPR1 dimensions: layers={n_layers}, in={n_in}, out={n_out}"));
        }
        let mat_elems = n_in
            .checked_mul(n_out)
            .ok_or_else(|| "VPR1 matrix element count overflow".to_string())?;
        let mat_bytes = mat_elems
            .checked_mul(2)
            .ok_or_else(|| "VPR1 matrix byte size overflow".to_string())?;

        let mut pos = 16usize;
        let mut present_layers = Vec::new();
        let mut layers = Vec::with_capacity(if load_weights { n_layers } else { 0 });

        for layer in 0..n_layers {
            if pos.checked_add(4).is_none_or(|end| end > bytes.len()) {
                return Err(format!("truncated VPR1 stream at layer {layer} flag (offset {pos})"));
            }
            let flag = u32_at(pos);
            pos += 4;
            match flag {
                0 => {
                    if load_weights {
                        layers.push(None);
                    }
                }
                1 => {
                    let end = pos
                        .checked_add(mat_bytes)
                        .ok_or_else(|| "VPR1 offset overflow".to_string())?;
                    if end > bytes.len() {
                        return Err(format!(
                            "truncated VPR1 matrix at layer {layer}: need {mat_bytes} bytes at {pos}, have {}",
                            bytes.len() - pos
                        ));
                    }
                    present_layers.push(layer);
                    if load_weights {
                        let mut data = Vec::with_capacity(mat_elems);
                        for chunk in bytes[pos..end].chunks_exact(2) {
                            data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                        }
                        layers.push(Some(data));
                    }
                    pos = end;
                }
                other => {
                    return Err(format!("invalid VPR1 presence flag {other} at layer {layer} (expected 0 or 1)"));
                }
            }
        }
        if pos != bytes.len() {
            return Err(format!(
                "VPR1 blob has {} trailing byte(s) after layer table (parsed {pos}, total {})",
                bytes.len() - pos,
                bytes.len()
            ));
        }
        Ok((Vpr1Summary { n_layers, n_in, n_out, present_layers }, layers))
    }

    /// Validates the `VPR1` header, layer flags, and exact byte length without allocating weights.
    pub fn parse_header_and_validate(bytes: &[u8]) -> Result<Vpr1Summary, String> {
        Self::parse_inner(bytes, false).map(|(summary, _)| summary)
    }

    /// Parses a complete `VPR1` predictor blob into memory.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let (summary, layers) = Self::parse_inner(bytes, true)?;
        Ok(Self {
            n_layers: summary.n_layers,
            n_in: summary.n_in,
            n_out: summary.n_out,
            layers,
        })
    }

    /// Returns `true` when this predictor contains weights for `layer`.
    pub fn has_layer(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    /// Indices of all layers that have predictor weights.
    pub fn present_layers(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.as_ref().map(|_| i))
            .collect()
    }

    /// Evaluates linear predictor scores for `layer` given a hidden state vector `hidden`
    /// of length `n_in`, writing `n_out` scores into `out`.
    pub fn predict_scores(&self, layer: usize, hidden: &[f32], out: &mut [f32]) -> Result<(), String> {
        if hidden.len() != self.n_in {
            return Err(format!("predict_scores: hidden len {} != n_in {}", hidden.len(), self.n_in));
        }
        if out.len() != self.n_out {
            return Err(format!("predict_scores: out len {} != n_out {}", out.len(), self.n_out));
        }
        let weights = self
            .layers
            .get(layer)
            .and_then(Option::as_deref)
            .ok_or_else(|| format!("VPR1 predictor has no weights for layer {layer}"))?;
        for (e, dst) in out.iter_mut().enumerate() {
            let row = &weights[e * self.n_in..(e + 1) * self.n_in];
            let mut acc = 0.0f32;
            for (&h, &w_bits) in hidden.iter().zip(row) {
                acc = h.mul_add(f16_to_f32(w_bits), acc);
            }
            *dst = acc;
        }
        Ok(())
    }

    /// Returns the top-`k` predicted `(expert_index, score)` pairs for `layer`, sorted descending.
    pub fn predict_top_k(&self, layer: usize, hidden: &[f32], k: usize) -> Result<Vec<(usize, f32)>, String> {
        let mut scores = vec![0.0f32; self.n_out];
        self.predict_scores(layer, hidden, &mut scores)?;
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(k.min(self.n_out));
        Ok(ranked)
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(Option::as_deref)
            .map(|w| w.len() * size_of::<u16>())
            .sum()
    }
}

/// Optional Vortiax Flow extensions attached to a loaded [`crate::hybrid::HybridModel`].
#[derive(Clone)]
pub struct VortiaxExtras {
    pub kept_output: Option<KeptOutputHead>,
    pub use_kept_output: bool,
    pub pred_n1: Option<ExpertPredictor>,
    pub pred_n2: Option<ExpertPredictor>,
}

impl VortiaxExtras {
    /// Loads any Vortiax Flow extensions present in `g`, returning `Ok(None)` for standard GGUFs.
    pub fn load(g: &GgufFile, config: &ModelConfig, threads: usize) -> Result<Option<Self>, String> {
        let has_any = g.metadata.contains_key("vortiax.out_kept_ids")
            || g.tensors.contains_key("output.kept")
            || g.tensors.contains_key("vx.pred.n1")
            || g.tensors.contains_key("vx.pred.n2");
        if !has_any {
            return Ok(None);
        }
        validate_vortiax(g, config)?;

        let kept_output = if let Some(kept_ids) = parse_kept_ids(g, config.vocab_size)? {
            let ld = Loader { g, threads, hadamard: None, hidden: config.hidden_size };
            let head = ld.table("output.kept", kept_ids.len(), config.hidden_size)?;
            Some(KeptOutputHead { kept_ids, head })
        } else {
            None
        };

        let load_pred = |name: &str| -> Result<Option<ExpertPredictor>, String> {
            let Some(raw) = g.get_tensor_data(name) else {
                return Ok(None);
            };
            let pred = ExpertPredictor::parse(raw)
                .map_err(|e| format!("tensor '{name}': {e}"))?;
            Ok(Some(pred))
        };

        let pred_n1 = load_pred("vx.pred.n1")?;
        let pred_n2 = load_pred("vx.pred.n2")?;
        let use_kept_output = kept_output.is_some() && !full_head_requested();

        Ok(Some(Self {
            kept_output,
            use_kept_output,
            pred_n1,
            pred_n2,
        }))
    }

    pub fn memory_bytes(&self) -> usize {
        self.kept_output.as_ref().map_or(0, KeptOutputHead::memory_bytes)
            + self.pred_n1.as_ref().map_or(0, ExpertPredictor::memory_bytes)
            + self.pred_n2.as_ref().map_or(0, ExpertPredictor::memory_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::f32_to_f16;

    fn make_vpr1(n_layers: u32, n_in: u32, n_out: u32, layer_mats: &[(u32, Vec<f32>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(VPR1_MAGIC);
        buf.extend_from_slice(&n_layers.to_le_bytes());
        buf.extend_from_slice(&n_in.to_le_bytes());
        buf.extend_from_slice(&n_out.to_le_bytes());
        for l in 0..n_layers {
            if let Some((_, mat)) = layer_mats.iter().find(|(idx, _)| *idx == l) {
                assert_eq!(mat.len(), (n_in * n_out) as usize);
                buf.extend_from_slice(&1u32.to_le_bytes());
                for &v in mat {
                    buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            } else {
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn vpr1_roundtrip_and_predict_top_k() {
        // Layer 1 has weights for 3 experts with hidden dim 2:
        // expert 0: [1, 0], expert 1: [0, 2], expert 2: [-1, 1]
        let blob = make_vpr1(3, 2, 3, &[(1, vec![1.0, 0.0, 0.0, 2.0, -1.0, 1.0])]);
        let summary = ExpertPredictor::parse_header_and_validate(&blob).unwrap();
        assert_eq!(summary.n_layers, 3);
        assert_eq!(summary.n_in, 2);
        assert_eq!(summary.n_out, 3);
        assert_eq!(summary.present_layers, vec![1]);

        let pred = ExpertPredictor::parse(&blob).unwrap();
        assert!(!pred.has_layer(0));
        assert!(pred.has_layer(1));
        assert!(!pred.has_layer(2));
        assert_eq!(pred.present_layers(), vec![1]);

        let mut scores = [0.0f32; 3];
        pred.predict_scores(1, &[2.0, 1.5], &mut scores).unwrap();
        assert!((scores[0] - 2.0).abs() < 1e-3);
        assert!((scores[1] - 3.0).abs() < 1e-3);
        assert!((scores[2] - (-0.5)).abs() < 1e-3);

        let top2 = pred.predict_top_k(1, &[2.0, 1.5], 2).unwrap();
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].0, 1);
        assert_eq!(top2[1].0, 0);
    }

    #[test]
    fn vpr1_rejects_bad_magic_truncation_flag_and_trailing_bytes() {
        let mut bad_magic = make_vpr1(1, 2, 2, &[]);
        bad_magic[0] = b'X';
        assert!(ExpertPredictor::parse_header_and_validate(&bad_magic).is_err());

        let valid = make_vpr1(2, 2, 2, &[(1, vec![0.0; 4])]);
        assert!(ExpertPredictor::parse_header_and_validate(&valid[..valid.len() - 1]).is_err());

        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(ExpertPredictor::parse_header_and_validate(&trailing).is_err());

        let mut bad_flag = make_vpr1(1, 2, 2, &[]);
        bad_flag[16] = 2;
        assert!(ExpertPredictor::parse_header_and_validate(&bad_flag).is_err());
    }

    #[test]
    fn parse_kept_ids_validates_bounds_order_and_uniqueness() {
        use std::collections::HashMap;
        let mmap = {
            // Build minimal in-memory GgufFile via temp file is not needed; test directly via helper check.
            let _ = HashMap::<String, GgufMetadataValue>::new();
        };
        let _ = mmap;
        // Write a tiny valid GGUF header with vortiax.out_kept_ids to test parse_kept_ids end-to-end.
        let make_gguf = |ids: &[i32]| -> GgufFile {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes()); // version
            b.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
            b.extend_from_slice(&1u64.to_le_bytes()); // n_kv
            let key = b"vortiax.out_kept_ids";
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key);
            b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            b.extend_from_slice(&5u32.to_le_bytes()); // INT32
            b.extend_from_slice(&(ids.len() as u64).to_le_bytes());
            for &id in ids {
                b.extend_from_slice(&id.to_le_bytes());
            }
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            let tmp = std::env::temp_dir().join(format!("quintrit_vx_test_{}_{}.gguf", std::process::id(), ids.len()));
            std::fs::write(&tmp, &b).unwrap();
            let g = GgufFile::open(&tmp).unwrap();
            let _ = std::fs::remove_file(&tmp);
            g
        };

        assert_eq!(parse_kept_ids(&make_gguf(&[0, 2, 5]), 6).unwrap(), Some(vec![0, 2, 5]));
        assert!(parse_kept_ids(&make_gguf(&[]), 6).is_err());
        assert!(parse_kept_ids(&make_gguf(&[0, 2, 2]), 6).is_err()); // duplicate
        assert!(parse_kept_ids(&make_gguf(&[0, 5, 2]), 6).is_err()); // unsorted
        assert!(parse_kept_ids(&make_gguf(&[0, 6]), 6).is_err()); // out of bounds
        assert!(parse_kept_ids(&make_gguf(&[-1, 2]), 6).is_err()); // negative
    }
}
