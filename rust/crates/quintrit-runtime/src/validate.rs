//! Validation of a GGUF model before it is loaded.
//!
//! The forward pass indexes the embedding table, the norms and the KV cache without bounds checks of its own, and the
//! hyper-parameters drive divisions and allocation sizes. A damaged or foreign file must therefore be rejected while it
//! is loaded, with an error and never with a panic, an abort on a failed allocation or a division by zero. Every
//! front end (the Rust engine, the C library and the Python package) loads models through [`validate_gguf_model`].

use crate::config::{ModelArchitecture, ModelConfig};
use crate::tokenizer::PreTokenizerKind;
use quintrit_format::{
    GgufFile, GgufMetadataValue, GgufTensorInfo, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I1_V,
    GGML_TYPE_I1_V_2, GGML_TYPE_I2_S, GGML_TYPE_I2_V, GGML_TYPE_I2_V_8, GGML_TYPE_I8, GGML_TYPE_PTQ1_0,
    GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};
use std::collections::BTreeMap;

fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q2_0 => "Q2_0",
        GGML_TYPE_PTQ1_0 => "PTQ1_0",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_I8 => "I8",
        GGML_TYPE_TQ1_0 => "TQ1_0",
        GGML_TYPE_TQ2_0 => "TQ2_0",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_I2_S => "I2_S",
        GGML_TYPE_I2_V => "I2_V",
        GGML_TYPE_I2_V_8 => "I2_V_8",
        GGML_TYPE_I1_V => "I1_V",
        GGML_TYPE_I1_V_2 => "I1_V_2",
        _ => "UNKNOWN",
    }
}

fn tensor_type_name(t: &GgufTensorInfo) -> &'static str {
    if t.is_sasori_tq3p {
        "TQ3P"
    } else {
        ggml_type_name(t.tensor_type)
    }
}

/// Largest accepted size of the KV cache (keys and values, F16) for the full context of a model: 4 TiB. The cache is
/// allocated lazily (zeroed pages), so only the part that is used occupies memory; the bound rejects hyper-parameters
/// whose size computation would be absurd or overflow.
pub const MAX_KV_CACHE_BYTES: usize = 1 << 42;

/// Bytes of a KV cache for `layers` layers, `ctx` positions, `kv_heads` heads of `head_dim` values, keys and values in
/// F16; `None` if the product overflows `usize`.
pub fn kv_cache_bytes(layers: usize, ctx: usize, kv_heads: usize, head_dim: usize) -> Option<usize> {
    [layers, ctx, kv_heads, head_dim, 2 * size_of::<u16>()]
        .iter()
        .try_fold(1usize, |acc, &x| acc.checked_mul(x))
}

/// Upper bounds (inclusive) of the hyper-parameters; all of them must also be at least 1.
const LIMITS: [(&str, usize); 7] = [
    ("vocab_size", 1 << 24),
    ("embedding_length", 1 << 20),
    ("feed_forward_length", 1 << 22),
    ("block_count", 4096),
    ("attention.head_count", 4096),
    ("attention.head_count_kv", 4096),
    ("context_length", 1 << 24),
];

/// Hyper-parameter keys (after the `<architecture>.` prefix) that the loaders read and implement.
const ARCH_KEYS: [&str; 37] = [
    "vocab_size",
    "context_length",
    "embedding_length",
    "block_count",
    "nextn_predict_layers",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    // Only the final layernorm of Nemotron-H's multi-token-prediction head uses it; that head is not run.
    "attention.layer_norm_epsilon",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scaling.original_context_length",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.inner_size",
    "ssm.time_step_rank",
    "full_attention_interval",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "expert_shared_count",
    "expert_weights_norm",
    "expert_weights_scale",
    "expert_group_count",
    "expert_group_used_count",
    // Looped transformer parameters (Nanbeige).
    "num_loops",
    "skip_loop_final_norm",
    // Informational in llama.cpp as well.
    "rope.scaling.finetuned",
    // Pooling strategy hint stored in embedding GGUFs (handled by the caller's EmbeddingOptions).
    "pooling_type",
];

/// Tokenizer keys the loader reads (or that carry no meaning for byte-level BPE, such as the SentencePiece scores).
const TOKENIZER_KEYS: [&str; 17] = [
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_sep_token",
    "tokenizer.ggml.add_space_prefix",
    "tokenizer.ggml.clean_spaces",
    "tokenizer.ggml.metaspace.prepend_scheme",
    // The chat template is applied by the caller (`format_chat_prompt`); the runtime does not evaluate Jinja.
    "tokenizer.chat_template",
];

/// The PrismML Hadamard keys that `hybrid` implements.
const PRISM_KEYS: [&str; 11] = [
    "prism.hadamard.version",
    "prism.hadamard.tied_output",
    "prism.hadamard.block_size",
    "prism.hadamard.transform",
    "prism.hadamard.axis",
    "prism.hadamard.sign_mode",
    "prism.hadamard.sign_widths",
    "prism.hadamard.sign_values",
    "prism.hadamard.weight_names",
    "prism.hadamard.inverse_weight_names",
    "prism.hadamard.gdn_v_grouped",
];

/// Rejects a file with metadata the runtime would silently ignore: every key under the architecture prefix, `tokenizer.`
/// and `prism.` must be one the loaders implement (informational `quantize.*`, `tokenizer.chat_template.*`, `general.*`
/// and single-file `split.*` keys are allowed), and multi-shard GGUF files (`split.count > 1`) or grouped expert routing
/// are rejected.
pub fn check_metadata_keys(g: &GgufFile) -> Result<(), String> {
    let arch = g.metadata.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("bitnet-b1.58");
    let arch_prefix = format!("{arch}.");
    let mut unknown = Vec::new();
    for key in g.metadata.keys() {
        let known = if key.starts_with("general.")
            || key.starts_with("quantize.")
            || key.starts_with("tokenizer.chat_template.")
            || key.starts_with("split.")
        {
            true
        } else if let Some(rest) = key.strip_prefix(&arch_prefix) {
            ARCH_KEYS.contains(&rest)
                || (arch == "gemma3" && rest == "attention.sliding_window")
                || (arch == "nemochonk" && crate::hybrid::nemochonk::METADATA_KEYS.contains(&rest))
                || (arch == "udream" && crate::hybrid::udream::METADATA_KEYS.contains(&rest))
        } else if key.starts_with("tokenizer.") {
            TOKENIZER_KEYS.contains(&key.as_str())
        } else if key.starts_with("prism.") {
            PRISM_KEYS.contains(&key.as_str())
        } else if key.starts_with("vortiax.") {
            crate::hybrid::vortiax::METADATA_KEYS.contains(&key.as_str())
        } else {
            false
        };
        if !known {
            unknown.push(key.clone());
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(format!("the file has metadata this runtime does not implement: {}", unknown.join(", ")));
    }
    let get = |k: &str| g.metadata.get(k);
    if let Some(count) = get("split.count").and_then(|v| v.as_u64())
        && count > 1
    {
        return Err(format!(
            "multi-shard GGUF files (split.count = {count} > 1) are not supported; merge shards with llama-gguf-split first"
        ));
    }
    let tok_model = get("tokenizer.ggml.model").and_then(|v| v.as_str()).unwrap_or("gpt2");
    if tok_model != "gpt2" && tok_model != "llama" {
        return Err(format!(
            "tokenizer model '{tok_model}' is not supported (expected 'gpt2' or 'llama')"
        ));
    }
    if tok_model == "gpt2"
        && let Some(pre) = get("tokenizer.ggml.pre").and_then(|v| v.as_str())
    {
        PreTokenizerKind::from_gguf(Some(pre))?;
    }
    for k in ["expert_group_count", "expert_group_used_count"] {
        if get(&format!("{arch_prefix}{k}")).and_then(|v| v.as_u64()).is_some_and(|n| n > 1) {
            return Err(format!("grouped expert routing ('{arch_prefix}{k}' > 1) is not supported"));
        }
    }
    if let Some(n) = get(&format!("{arch_prefix}expert_shared_count")).and_then(|v| v.as_u64()) {
        if n > 1 {
            return Err(format!("{n} shared experts are not supported (at most one)"));
        }
    }
    let key_len = get(&format!("{arch_prefix}attention.key_length")).and_then(|v| v.as_u64());
    let value_len = get(&format!("{arch_prefix}attention.value_length")).and_then(|v| v.as_u64());
    if value_len.is_some() && value_len != key_len {
        return Err(format!("attention value length {value_len:?} differs from the key length {key_len:?}"));
    }
    if get("prism.hadamard.version").is_some() {
        crate::hybrid::HadamardSpec::from_gguf(g)?;
    }
    Ok(())
}

/// Checks the hyper-parameters read from the metadata of a model whose architecture key prefix is `arch`.
///
/// `values` are, in the order of the limits: vocabulary size, embedding length, feed-forward length, block count, head
/// count, KV head count and context length. `head_dim` is the explicit head dimension (`attention.key_length`) when the
/// file gives one; otherwise the embedding length must split evenly into the heads.
pub(crate) fn check_hyperparameters(arch: &str, values: [usize; 7], head_dim: Option<usize>) -> Result<(), String> {
    for ((name, max), v) in LIMITS.iter().zip(values) {
        if v == 0 || v > *max {
            return Err(format!("metadata '{arch}.{name}' = {v} is outside 1..={max}"));
        }
    }
    let [_, hidden, _, layers, heads, kv_heads, ctx] = values;
    if head_dim.is_none() && (!hidden.is_multiple_of(heads) || !(hidden / heads).is_multiple_of(2)) {
        return Err(format!(
            "embedding_length {hidden} must be divisible by head_count {heads} with an even head dimension"
        ));
    }
    if !heads.is_multiple_of(kv_heads) {
        return Err(format!("head_count {heads} must be a multiple of head_count_kv {kv_heads}"));
    }
    match kv_cache_bytes(layers, ctx, kv_heads, head_dim.unwrap_or(hidden / heads)) {
        Some(bytes) if bytes <= MAX_KV_CACHE_BYTES => Ok(()),
        _ => Err(format!(
            "a context of {ctx} tokens with {layers} layers and {kv_heads} KV heads needs an unreasonably large KV cache"
        )),
    }
}

/// Reads and checks the configuration of a model and the tensors the loader and the forward pass index directly.
///
/// Checked: the hyper-parameters (see [`ModelConfig::from_gguf`]), the tokenizer vocabulary (present, not larger than
/// the vocabulary size, so every token id the tokenizer can produce indexes the embedding table), the type and the exact
/// element count of the embedding table, the output head and every norm, and the shape of every `I2_S` tensor.
/// The ternary projections themselves are checked by their decoders while they are transcoded.
pub fn validate_gguf_model(g: &GgufFile) -> Result<ModelConfig, String> {
    let config = ModelConfig::from_gguf(g)?;
    check_metadata_keys(g)?;
    let vocab = config.vocab_size;
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let q_dim = config.num_attention_heads * config.head_dim;

    match g.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufMetadataValue::Array(a)) if !a.is_empty() && a.len() <= vocab => {}
        Some(GgufMetadataValue::Array(a)) => {
            return Err(format!("tokenizer has {} tokens but vocab_size is {vocab}", a.len()));
        }
        _ => return Err("metadata 'tokenizer.ggml.tokens' is missing or not an array".to_string()),
    }

    if config.architecture == ModelArchitecture::NemoChonk {
        crate::hybrid::nemochonk::validate(g, &config)?;
        return Ok(config);
    }
    if config.architecture == ModelArchitecture::Udream {
        crate::hybrid::udream::validate(g, &config)?;
        return Ok(config);
    }
    if matches!(
        config.architecture,
        ModelArchitecture::Qwen3Next | ModelArchitecture::Qwen35Moe
    ) {
        crate::hybrid::qwen3next::validate(g, &config)?;
        return Ok(config);
    }

    let expect_1d = |name: &str, elements: usize, at_least: bool, required: bool| -> Result<(), String> {
        let Some(t) = g.tensors.get(name) else {
            if required {
                return Err(format!("tensor '{name}' is missing"));
            }
            return Ok(());
        };
        if !matches!(t.tensor_type, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16) {
            return Err(format!(
                "tensor '{name}' has type {} ({}), expected F32, F16, or BF16",
                ggml_type_name(t.tensor_type),
                t.tensor_type
            ));
        }
        let n = t.num_elements();
        if if at_least { n < elements } else { n != elements } {
            return Err(format!(
                "tensor '{name}' has {n} elements, expected {}{elements}",
                if at_least { "at least " } else { "" }
            ));
        }
        Ok(())
    };
    let check_table = |name: &str, allow_ternary: bool| -> Result<(), String> {
        let t = g
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' is missing"))?;
        let supported = if t.is_sasori_tq3p {
            false
        } else {
            match t.tensor_type {
                GGML_TYPE_F16 | GGML_TYPE_BF16 | GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q5_0 | GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K => true,
                GGML_TYPE_I2_S | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 | GGML_TYPE_I1_V | GGML_TYPE_I1_V_2 | GGML_TYPE_I2_V | GGML_TYPE_I2_V_8 => allow_ternary,
                _ => false,
            }
        };
        if !supported {
            return Err(format!(
                "tensor '{name}' has unsupported type {} ({})",
                tensor_type_name(t),
                t.tensor_type
            ));
        }
        let need = vocab * hidden;
        if t.num_elements() != need {
            return Err(format!("tensor '{name}' has {} elements, expected {need}", t.num_elements()));
        }
        match t.tensor_type {
            GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q5_0 if !hidden.is_multiple_of(32) => {
                return Err(format!(
                    "{} tensor '{name}' needs hidden_size ({hidden}) divisible by 32",
                    ggml_type_name(t.tensor_type)
                ));
            }
            GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K if !hidden.is_multiple_of(256) => {
                return Err(format!("{} tensor '{name}' needs hidden_size ({hidden}) divisible by 256", ggml_type_name(t.tensor_type)));
            }
            GGML_TYPE_Q2_0 if !hidden.is_multiple_of(t.block_size.unwrap_or(64)) => {
                return Err(format!(
                    "Q2_0 tensor '{name}' needs hidden_size ({hidden}) divisible by {}",
                    t.block_size.unwrap_or(64)
                ));
            }
            GGML_TYPE_PTQ1_0 if !hidden.is_multiple_of(128) => {
                return Err(format!("PTQ1_0 tensor '{name}' needs hidden_size ({hidden}) divisible by 128"));
            }
            _ => {}
        }
        Ok(())
    };

    check_table("token_embd.weight", false)?;
    expect_1d("output_norm.weight", hidden, false, true)?;
    if g.tensors.contains_key("output.weight") {
        check_table("output.weight", true)?;
    }

    // The hybrid architectures check their own layers while they are loaded.
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let dense = !matches!(config.architecture, ModelArchitecture::Qwen35 | ModelArchitecture::NemotronHMoe);
    for l in (0..config.num_hidden_layers).filter(|_| dense) {
        expect_1d(&format!("blk.{l}.attn_norm.weight"), hidden, false, true)?;
        expect_1d(&format!("blk.{l}.ffn_norm.weight"), hidden, false, true)?;
        if config.qk_norm {
            expect_1d(&format!("blk.{l}.attn_q_norm.weight"), config.head_dim, false, true)?;
            expect_1d(&format!("blk.{l}.attn_k_norm.weight"), config.head_dim, false, true)?;
        }
        expect_1d(&format!("blk.{l}.attn_sub_norm.weight"), q_dim, true, false)?;
        expect_1d(&format!("blk.{l}.ffn_sub_norm.weight"), inter, true, false)?;
        // Optional BitNet per-projection input RMSNorms (e.g. BitNet-embedding-0.6B / 270M).
        expect_1d(&format!("blk.{l}.attn_q_norm_in.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.attn_k_norm_in.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.attn_v_norm_in.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.attn_output_norm_in.weight"), q_dim, false, false)?;
        expect_1d(&format!("blk.{l}.ffn_gate_norm_in.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.ffn_up_norm_in.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.ffn_down_norm_in.weight"), inter, false, false)?;
        // Optional Gemma3 post-layer RMSNorms.
        expect_1d(&format!("blk.{l}.post_attention_norm.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.post_ffw_norm.weight"), hidden, false, false)?;
        expect_1d(&format!("blk.{l}.attn_q.bias"), q_dim, false, false)?;
        expect_1d(&format!("blk.{l}.attn_k.bias"), kv_dim, false, false)?;
        expect_1d(&format!("blk.{l}.attn_v.bias"), kv_dim, false, false)?;
        expect_1d(&format!("blk.{l}.attn_output.bias"), hidden, false, false)?;
    }

    // Check 2D block alignment on quantized matrix tensors.
    for t in g.tensors.values() {
        match t.tensor_type {
            GGML_TYPE_I2_S if t.shape.len() != 2 || !t.shape[0].is_multiple_of(128) => {
                return Err(format!("I2_S tensor '{}' needs two dimensions with the first a multiple of 128", t.name));
            }
            GGML_TYPE_I1_V | GGML_TYPE_I1_V_2 | GGML_TYPE_I2_V => {
                if t.shape.len() != 2 || !t.shape[0].is_multiple_of(4) {
                    return Err(format!(
                        "{} tensor '{}' needs two dimensions with the first a multiple of 4",
                        ggml_type_name(t.tensor_type),
                        t.name
                    ));
                }
                let scale_name = t
                    .name
                    .strip_suffix(".weight")
                    .map(|p| format!("{p}.scale"))
                    .ok_or_else(|| format!("VLUT tensor '{}' does not end with '.weight'", t.name))?;
                let st = g
                    .tensors
                    .get(&scale_name)
                    .ok_or_else(|| format!("VLUT tensor '{}' is missing companion scale tensor '{scale_name}'", t.name))?;
                if st.tensor_type != GGML_TYPE_F32 || st.num_elements() != 1 {
                    return Err(format!(
                        "VLUT scale tensor '{scale_name}' must be a 1-element F32 tensor, got {} with {} elements",
                        ggml_type_name(st.tensor_type),
                        st.num_elements()
                    ));
                }
            }
            GGML_TYPE_I2_V_8 if t.is_sasori_tq3p => {
                return Err(format!(
                    "tensor '{}' uses unsupported Sasori TQ3P format (GGML type 43, 198 bytes per 256 weights)",
                    t.name
                ));
            }
            GGML_TYPE_I2_V_8 => {
                if t.shape.len() != 2 || !t.shape[0].is_multiple_of(32) {
                    return Err(format!(
                        "I2_V_8 tensor '{}' needs two dimensions with the first a multiple of 32",
                        t.name
                    ));
                }
                let scale_name = t
                    .name
                    .strip_suffix(".weight")
                    .map(|p| format!("{p}.scale"))
                    .ok_or_else(|| format!("VLUT tensor '{}' does not end with '.weight'", t.name))?;
                let st = g
                    .tensors
                    .get(&scale_name)
                    .ok_or_else(|| format!("VLUT tensor '{}' is missing companion scale tensor '{scale_name}'", t.name))?;
                if st.tensor_type != GGML_TYPE_F32 || st.num_elements() != 1 {
                    return Err(format!(
                        "VLUT scale tensor '{scale_name}' must be a 1-element F32 tensor, got {} with {} elements",
                        ggml_type_name(st.tensor_type),
                        st.num_elements()
                    ));
                }
            }
            GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q5_0 | GGML_TYPE_Q8_0 if t.shape.len() < 2 || !t.shape[0].is_multiple_of(32) => {
                return Err(format!(
                    "{} tensor '{}' needs at least two dimensions with cols a multiple of 32",
                    ggml_type_name(t.tensor_type),
                    t.name
                ));
            }
            GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K if t.shape.len() < 2 || !t.shape[0].is_multiple_of(256) => {
                return Err(format!(
                    "{} tensor '{}' needs at least two dimensions with cols a multiple of 256",
                    ggml_type_name(t.tensor_type),
                    t.name
                ));
            }
            GGML_TYPE_Q2_0 if t.shape.len() < 2 || !t.shape[0].is_multiple_of(t.block_size.unwrap_or(64)) => {
                return Err(format!(
                    "Q2_0 tensor '{}' needs at least two dimensions with cols a multiple of {}",
                    t.name,
                    t.block_size.unwrap_or(64)
                ));
            }
            GGML_TYPE_PTQ1_0 if t.shape.len() < 2 || !t.shape[0].is_multiple_of(128) => {
                return Err(format!(
                    "PTQ1_0 tensor '{}' needs at least two dimensions with cols a multiple of 128",
                    t.name
                ));
            }
            _ => {}
        }
    }
    crate::hybrid::vortiax::validate_vortiax(g, &config)?;
    Ok(config)
}

/// Result of inspecting a GGUF file before allocating weights or transcoding.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PreflightReport {
    pub architecture: String,
    pub layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub tokenizer_model: String,
    pub tokenizer_pre: Option<String>,
    pub qk_norm: bool,
    pub attn_sub_norm: bool,
    pub ffn_sub_norm: bool,
    pub attn_biases: bool,
    pub tensor_types: BTreeMap<String, usize>,
    pub cpu_supported: bool,
    pub cpu_errors: Vec<String>,
    pub gpu_supported: bool,
    pub gpu_errors: Vec<String>,
    pub warnings: Vec<String>,
}

const DENSE_BLOCK_PROJECTIONS: [&str; 7] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

fn is_dense_quant_type(ty: u32) -> bool {
    matches!(ty, GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q5_0 | GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_BF16 | GGML_TYPE_F16)
}

fn is_ternary_block_type(ty: u32) -> bool {
    matches!(
        ty,
        GGML_TYPE_I2_S
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_I1_V
            | GGML_TYPE_I1_V_2
            | GGML_TYPE_I2_V
            | GGML_TYPE_I2_V_8
    )
}

/// Validates a GGUF file without allocating or transcoding weight buffers and reports CPU and GPU compatibility.
pub fn preflight_check(g: &GgufFile) -> PreflightReport {
    let arch_str = g
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("bitnet-b1.58")
        .to_string();
    let tokenizer_model = g
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt2")
        .to_string();
    let tokenizer_pre = g
        .metadata
        .get("tokenizer.ggml.pre")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let mut tensor_types: BTreeMap<String, usize> = BTreeMap::new();
    for t in g.tensors.values() {
        let key = if t.tensor_type == GGML_TYPE_Q2_0 {
            format!("Q2_0(b{})", t.block_size.unwrap_or(64))
        } else {
            tensor_type_name(t).to_string()
        };
        *tensor_types.entry(key).or_insert(0) += 1;
    }

    let attn_sub_norm = g.tensors.contains_key("blk.0.attn_sub_norm.weight");
    let ffn_sub_norm = g.tensors.contains_key("blk.0.ffn_sub_norm.weight");
    let attn_biases = ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"]
        .iter()
        .any(|s| g.tensors.contains_key(&format!("blk.0.{s}")));

    let mut cpu_errors = Vec::new();
    let mut gpu_errors = Vec::new();
    let mut warnings = Vec::new();

    let cfg = match validate_gguf_model(g) {
        Ok(c) => Some(c),
        Err(e) => {
            cpu_errors.push(e.clone());
            gpu_errors.push(e);
            ModelConfig::from_gguf(g).ok()
        }
    };

    if let Err(e) = crate::tokenizer::QuintritTokenizer::from_gguf(
        g,
        cfg.as_ref().and_then(|c| c.bos_token_id),
        cfg.as_ref().and_then(|c| c.eos_token_id),
    ) {
        cpu_errors.push(format!("tokenizer: {e}"));
        gpu_errors.push(format!("tokenizer: {e}"));
    }

    if let Some(c) = cfg.as_ref() {
        if !matches!(c.architecture, ModelArchitecture::NemoChonk | ModelArchitecture::Udream)
            && (!(2..=256).contains(&c.head_dim) || !c.head_dim.is_multiple_of(2))
        {
            gpu_errors.push(format!(
                "head dimension {} is not supported on the GPU (even 2..=256)",
                c.head_dim
            ));
        }
        let dense = !matches!(
            c.architecture,
            ModelArchitecture::Qwen35
                | ModelArchitecture::Qwen35Moe
                | ModelArchitecture::Qwen3Next
                | ModelArchitecture::NemotronHMoe
                | ModelArchitecture::NemoChonk
                | ModelArchitecture::Udream
        );
        if dense {
            let mut saw_q2 = false;
            let mut saw_ternary = false;
            let mut saw_dense_quant = false;
            let mut block_sizes = std::collections::BTreeSet::new();

            for l in 0..c.num_hidden_layers {
                for proj in DENSE_BLOCK_PROJECTIONS {
                    let name = format!("blk.{l}.{proj}");
                    let Some(t) = g.tensors.get(&name) else {
                        let msg = format!("missing tensor '{name}'");
                        cpu_errors.push(msg.clone());
                        gpu_errors.push(msg);
                        continue;
                    };
                    if t.tensor_type == GGML_TYPE_Q2_0 {
                        saw_q2 = true;
                        block_sizes.insert(t.block_size.unwrap_or(64));
                    } else if t.tensor_type == GGML_TYPE_PTQ1_0 {
                        saw_q2 = true;
                        block_sizes.insert(128);
                    } else if is_ternary_block_type(t.tensor_type) && !t.is_sasori_tq3p {
                        saw_ternary = true;
                    } else if is_dense_quant_type(t.tensor_type) {
                        saw_dense_quant = true;
                    } else {
                        let msg = format!(
                            "projection '{name}' has unsupported tensor type {} ({})",
                            tensor_type_name(t),
                            t.tensor_type
                        );
                        cpu_errors.push(msg.clone());
                        gpu_errors.push(msg);
                    }
                }
            }

            if block_sizes.len() > 1 {
                warnings.push(format!(
                    "mixed Q2_0 block sizes in the same file ({block_sizes:?}); handled per tensor"
                ));
            }
            if saw_dense_quant {
                gpu_errors.push(
                    "GPU dense decoders require ternary (I2_S/TQ1_0/TQ2_0) or uniform Q2_0 transformer block projections; non-ternary block projections run on CPU only".to_string(),
                );
                warnings.push("mixed-precision dense projections detected; CPU batched prefill is disabled and GPU is unsupported".to_string());
            } else if saw_q2 && saw_ternary {
                gpu_errors.push(
                    "mixing Q2_0 and I2_S/TQ1_0/TQ2_0 across transformer block projections runs on CPU only".to_string(),
                );
                warnings.push("mixed Q2_0 + I2_S blocks detected; runs token-by-token on CPU".to_string());
            }

            for name in g.tensors.keys() {
                if name == "token_embd.weight"
                    || name == "output_norm.weight"
                    || name == "output.weight"
                    || name == "output.kept"
                    || name == "vx.pred.n1"
                    || name == "vx.pred.n2"
                {
                    continue;
                }
                let known_blk = name
                    .strip_prefix("blk.")
                    .and_then(|rest| rest.split_once('.'))
                    .is_some_and(|(idx, suffix)| {
                        idx.parse::<usize>().ok().is_some_and(|l| l < c.num_hidden_layers)
                            && matches!(
                                suffix,
                                "attn_norm.weight"
                                    | "ffn_norm.weight"
                                    | "attn_q_norm.weight"
                                    | "attn_k_norm.weight"
                                    | "attn_sub_norm.weight"
                                    | "ffn_sub_norm.weight"
                                    | "post_attention_norm.weight"
                                    | "post_ffw_norm.weight"
                                    | "attn_q.bias"
                                    | "attn_k.bias"
                                    | "attn_v.bias"
                                    | "attn_output.bias"
                                    | "attn_q.weight"
                                    | "attn_k.weight"
                                    | "attn_v.weight"
                                    | "attn_output.weight"
                                    | "ffn_gate.weight"
                                    | "ffn_up.weight"
                                    | "ffn_down.weight"
                                    | "attn_q.scale"
                                    | "attn_k.scale"
                                    | "attn_v.scale"
                                    | "attn_output.scale"
                                    | "ffn_gate.scale"
                                    | "ffn_up.scale"
                                    | "ffn_down.scale"
                            )
                    });
                if !known_blk {
                    let msg = format!("unrecognized or unsupported tensor '{name}'");
                    cpu_errors.push(msg.clone());
                    gpu_errors.push(msg);
                }
            }
        } else if c.architecture == ModelArchitecture::Qwen35 && c.num_nextn_predict_layers > 0 {
            let l = c.num_hidden_layers;
            for suffix in ["nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight"] {
                let name = format!("blk.{l}.{suffix}");
                if !g.tensors.contains_key(&name) {
                    let msg = format!("MTP block missing tensor '{name}'");
                    cpu_errors.push(msg.clone());
                    gpu_errors.push(msg);
                }
            }
        } else if c.architecture == ModelArchitecture::NemotronHMoe {
            for role in ["token_embd.weight", "output.weight"] {
                if let Some(t) = g.tensors.get(role)
                    && !matches!(t.tensor_type, GGML_TYPE_Q8_0 | GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0)
                {
                    gpu_errors.push(format!(
                        "Nemotron-H GPU decoder supports only Q8_0, Q2_0, or PTQ1_0 for '{role}', got {}",
                        ggml_type_name(t.tensor_type)
                    ));
                }
            }
        }
    }

    let (layers, hidden_size, intermediate_size, vocab_size, context_length, qk_norm) = cfg
        .map(|c| {
            (
                c.num_hidden_layers,
                c.hidden_size,
                c.intermediate_size,
                c.vocab_size,
                c.max_position_embeddings,
                c.qk_norm,
            )
        })
        .unwrap_or((0, 0, 0, 0, 0, false));

    PreflightReport {
        architecture: arch_str,
        layers,
        hidden_size,
        intermediate_size,
        vocab_size,
        context_length,
        tokenizer_model,
        tokenizer_pre,
        qk_norm,
        attn_sub_norm,
        ffn_sub_norm,
        attn_biases,
        tensor_types,
        cpu_supported: cpu_errors.is_empty(),
        cpu_errors,
        gpu_supported: gpu_errors.is_empty(),
        gpu_errors,
        warnings,
    }
}
