//! Integration tests for the Quintrit standalone transformer runtime.

use quintrit_format::decoders::i2_s::unpack_gguf_i2_s;
use quintrit_runtime::kv_cache::KVCache;
use quintrit_runtime::layer::{dispatch_weight_from_i2_s, TernaryKernelType};
use quintrit_runtime::ops::{f16_to_f32, f32_to_f16, relu2, rms_norm, silu, swiglu};
use quintrit_runtime::sampler::{Sampler, SamplingConfig};
use quintrit_runtime::tokenizer::{QuintritTokenizer, StreamDecoder, GGUF_TOKEN_TYPE_CONTROL};

#[test]
fn test_ops_rmsnorm_and_activations() {
    let x = vec![1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0];
    let weight = vec![1.0f32; 8];
    let mut out = vec![0.0f32; 8];
    rms_norm(&x, &weight, 1e-5, &mut out);

    // Sum of squares of normed output should equal length (8) since weight is 1.0
    let sum_sq: f32 = out.iter().map(|&v| v * v).sum();
    assert!((sum_sq - 8.0).abs() < 1e-3);

    // Squared ReLU
    let mut out_relu2 = vec![0.0f32; 8];
    relu2(&x, &mut out_relu2);
    assert_eq!(out_relu2[0], 1.0);
    assert_eq!(out_relu2[1], 0.0);
    assert_eq!(out_relu2[2], 9.0);
    assert_eq!(out_relu2[3], 0.0);

    // SiLU
    let mut out_silu = vec![0.0f32; 8];
    silu(&x, &mut out_silu);
    assert!(out_silu[0] > 0.0);
    assert!(out_silu[1] < 0.0);

    // SwiGLU
    let mut out_swiglu = vec![0.0f32; 8];
    let up = vec![2.0f32; 8];
    swiglu(&x, &up, &mut out_swiglu);
    for i in 0..8 {
        assert!((out_swiglu[i] - out_silu[i] * 2.0).abs() < 1e-4);
    }
}

#[test]
fn test_fp16_conversions() {
    let test_values = [-10.5f32, -1.0, -0.0, 0.0, 1.0, 2.5, 65504.0];
    for &val in &test_values {
        let f16_bits = f32_to_f16(val);
        let back = f16_to_f32(f16_bits);
        assert!((back - val).abs() < 1e-3 || (back - val).abs() / val.abs() < 1e-3);
    }
}

#[test]
fn test_kv_cache_append_and_retrieve() {
    let mut cache = KVCache::new(2, 16, 2, 64);
    assert!(cache.is_empty());

    let k0 = vec![1234u16; 128];
    let v0 = vec![5678u16; 128];
    cache.append(0, 0, &k0, &v0);
    assert_eq!(cache.len(), 1);

    let retrieved_k = cache.get_key(0, 0, 0);
    assert_eq!(retrieved_k.len(), 64);
    assert_eq!(retrieved_k[0], 1234);

    let retrieved_v = cache.get_val(0, 0, 1);
    assert_eq!(retrieved_v.len(), 64);
    assert_eq!(retrieved_v[0], 5678);

    cache.reset();
    assert!(cache.is_empty());
}

#[test]
fn test_sampler_greedy_and_stochastic() {
    let logits = vec![1.0f32, 5.0, 2.0, 0.5];
    let mut greedy_sampler = Sampler::new(SamplingConfig::greedy());
    let token = greedy_sampler.sample(&logits);
    assert_eq!(token, 1, "Greedy sampling must choose highest logit (index 1)");

    let mut temp_sampler = Sampler::new(SamplingConfig {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.95,
        seed: 42,
    });
    // Token 1 carries most of the probability mass; with the same seed the draw is reproducible.
    let draws: Vec<u32> = (0..200).map(|_| temp_sampler.sample(&logits)).collect();
    assert!(draws.iter().all(|&t| t < 4));
    let ones = draws.iter().filter(|&&t| t == 1).count();
    assert!(ones > 150, "the most likely token was drawn only {ones} times out of 200");
    let mut again = Sampler::new(SamplingConfig { temperature: 0.8, top_k: 4, top_p: 0.95, seed: 42 });
    let replay: Vec<u32> = (0..200).map(|_| again.sample(&logits)).collect();
    assert_eq!(draws, replay, "the same seed must give the same tokens");
}

/// The nucleus filter must rank the candidates by probability also when top-k is disabled (0) or not truncating.
/// It used to accumulate the probabilities in token-id order, so a dominant last token was never drawn.
#[test]
fn test_sampler_top_p_ranks_by_probability_without_top_k() {
    let mut logits = vec![0.0f32; 10];
    logits[9] = 10.0; // about 99.9 % of the mass
    for top_k in [0usize, 10, 1000] {
        for seed in 1..=300u64 {
            let mut s = Sampler::new(SamplingConfig { temperature: 1.0, top_k, top_p: 0.5, seed });
            assert_eq!(s.sample(&logits), 9, "top_k={top_k}, seed={seed}");
        }
    }

    // Two dominant tokens at the end of the vocabulary: top-p 0.9 keeps exactly these two.
    let mut logits = vec![0.0f32; 64];
    logits[62] = 10.0;
    logits[63] = 10.0;
    let mut seen = [false; 64];
    let mut s = Sampler::new(SamplingConfig { temperature: 1.0, top_k: 0, top_p: 0.9, seed: 7 });
    for _ in 0..400 {
        seen[s.sample(&logits) as usize] = true;
    }
    assert!(seen[62] && seen[63], "both dominant tokens must be drawn");
    assert!(seen[..62].iter().all(|&s| !s), "tokens outside the nucleus must never be drawn");
}

#[test]
fn test_tokenizer_from_metadata() {
    let tokens = vec![
        "<|endoftext|>".to_string(),
        "Hello".to_string(),
        "world".to_string(),
        "!".to_string(),
    ];
    let tokenizer = QuintritTokenizer::from_gguf_metadata(&tokens, None, None, Some(0)).unwrap();
    assert_eq!(tokenizer.eos_token_id(), Some(0));
}

/// Byte-level vocabulary in which `ü` (UTF-8 `0xC3 0xBC`) is two tokens, as in the Falcon3 vocabulary: `Ã` and `¼` are
/// the byte-level characters of the bytes `0xC3` and `0xBC`.
fn byte_split_vocabulary() -> Vec<String> {
    ["<|endoftext|>", "T", "\u{C3}", "\u{BC}", "l", "u"].iter().map(|s| s.to_string()).collect()
}

#[test]
fn stream_decoder_keeps_multi_byte_characters_whole() {
    let tokenizer = QuintritTokenizer::from_gguf_metadata(&byte_split_vocabulary(), None, None, Some(0)).unwrap();
    let ids = [1u32, 2, 3, 4, 5]; // T 0xC3 0xBC l u

    // Decoding token by token splits the character: this is what produced "T\u{FFFD}\u{FFFD}lu" in the chat.
    let naive: String = ids.iter().map(|&id| tokenizer.decode_token(id)).collect();
    assert_eq!(naive, "T\u{FFFD}\u{FFFD}lu");

    let mut decoder = StreamDecoder::new();
    let pieces: Vec<String> = ids.iter().map(|&id| decoder.push(&tokenizer, id)).collect();
    assert_eq!(pieces, ["T", "", "\u{FC}", "l", "u"], "the first byte of \u{FC} must be held back");
    assert_eq!(decoder.finish(&tokenizer), "");
    assert_eq!(pieces.concat(), "T\u{FC}lu");
    assert_eq!(pieces.concat(), tokenizer.decode(&ids), "streamed text must equal decoding all ids at once");
    assert_eq!(decoder.ids(), ids);

    // A character still incomplete at the end of the sequence is flushed (lossily) by finish().
    let mut decoder = StreamDecoder::new();
    assert_eq!(decoder.push(&tokenizer, 1), "T");
    assert_eq!(decoder.push(&tokenizer, 2), "");
    assert_eq!(decoder.finish(&tokenizer), "\u{FFFD}");

    // Re-encoding the decoded text gives the original ids back, so a chat history built from it is not corrupted.
    assert_eq!(tokenizer.encode("T\u{FC}lu"), ids);
}

#[test]
fn control_tokens_from_gguf_types_are_encoded_as_single_ids() {
    let tokens = byte_split_vocabulary();
    let mut types = vec![1i32; tokens.len()];
    types[0] = GGUF_TOKEN_TYPE_CONTROL;
    let tokenizer = QuintritTokenizer::from_gguf_metadata_with_types(&tokens, None, Some(&types), None, Some(0)).unwrap();

    assert_eq!(tokenizer.encode("lu<|endoftext|>T"), [4, 5, 0, 1]);
    assert_eq!(tokenizer.decode(&[4, 5, 0, 1]), "luT", "decoding skips control tokens");
    assert_eq!(tokenizer.vocab_size(), tokens.len(), "a control token keeps its id from the vocabulary");

    // Without the token types the text is not recognised as the control token.
    let plain = QuintritTokenizer::from_gguf_metadata(&tokens, None, None, Some(0)).unwrap();
    assert!(!plain.encode("lu<|endoftext|>T").contains(&0));
}

#[test]
fn test_synthetic_transformer_layer_execution() {
    // 32 rows, 128 cols
    let rows = 32;
    let cols = 128;
    let planar_bytes = (rows * cols) / 4;
    // Fill with synthetic planar I2_S bytes (e.g. 0xAA)
    let synthetic_planar = vec![0xAAu8; planar_bytes];

    // Dispatch as 1.60 bpw Velurex tiled
    let layer_quintrit = dispatch_weight_from_i2_s(
        &synthetic_planar,
        rows,
        cols,
        1.0,
        TernaryKernelType::QuintritLut,
        1,
    );
    assert_eq!(layer_quintrit.kernel_type(), TernaryKernelType::QuintritLut);
    assert_eq!(layer_quintrit.shape(), (rows, cols));

    let activations = vec![1i8; cols];
    let mut out_quintrit = vec![0.0f32; rows];
    layer_quintrit.forward(&activations, 1.0, &mut out_quintrit);

    // Ground truth: exact integer dot product over the trits decoded from the I2_S bytes.
    let trits = unpack_gguf_i2_s(&synthetic_planar, rows, cols);
    for r in 0..rows {
        let expected: i64 = (0..cols).map(|c| trits[r * cols + c] as i64 * activations[c] as i64).sum();
        assert_eq!(
            out_quintrit[r], expected as f32,
            "Quintrit output must equal the exact integer dot product at row {}",
            r
        );
    }
}

#[test]
fn sentencepiece_tokenizer_scores_byte_fallback_and_stream_decoder() {
    use quintrit_runtime::tokenizer::{
        GGUF_TOKEN_TYPE_BYTE, GGUF_TOKEN_TYPE_NORMAL, GGUF_TOKEN_TYPE_UNKNOWN,
    };

    let tokens = vec![
        "<unk>".to_string(),         // 0
        "<s>".to_string(),           // 1 (CONTROL)
        "</s>".to_string(),          // 2 (CONTROL)
        "<0xC3>".to_string(),        // 3 (BYTE)
        "<0xBC>".to_string(),        // 4 (BYTE)
        "\u{2581}".to_string(),      // 5
        "H".to_string(),             // 6
        "e".to_string(),             // 7
        "l".to_string(),             // 8
        "o".to_string(),             // 9
        "\u{2581}H".to_string(),     // 10 (score 1.0)
        "ll".to_string(),            // 11 (score 5.0)
        "el".to_string(),            // 12 (score 1.0)
        "\u{2581}He".to_string(),    // 13 (score 3.0)
        "llo".to_string(),           // 14 (score 4.0)
    ];
    let scores = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 1.0, 3.0, 4.0,
    ];
    let types = vec![
        GGUF_TOKEN_TYPE_UNKNOWN,
        GGUF_TOKEN_TYPE_CONTROL,
        GGUF_TOKEN_TYPE_CONTROL,
        GGUF_TOKEN_TYPE_BYTE,
        GGUF_TOKEN_TYPE_BYTE,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
        GGUF_TOKEN_TYPE_NORMAL,
    ];

    let tok_space = QuintritTokenizer::from_spm_metadata(
        &tokens,
        Some(&scores),
        Some(&types),
        true,
        true,
        Some(1),
        Some(2),
        Some(0),
    )
    .unwrap();
    assert!(tok_space.add_eos_token());
    // "Hello" with add_space_prefix=true escapes to "▁Hello". Highest scores merge ll(5.0) -> llo(4.0) -> ▁H(1.0) -> ▁He(3.0) -> wait: ▁H (1.0) vs el (1.0) merges left-first!
    let ids = tok_space.encode("Hello\u{FC}");
    assert_eq!(ids, vec![13, 14, 3, 4], "scores and <0xXX> byte fallback");
    assert_eq!(tok_space.decode(&ids), "Hello\u{FC}");
    assert_eq!(tok_space.id_to_token(13).as_deref(), Some("\u{2581}He"));

    let mut dec = StreamDecoder::new();
    let streamed: Vec<String> = ids.iter().map(|&id| dec.push(&tok_space, id)).collect();
    assert_eq!(streamed[2], "", "first UTF-8 byte held back");
    assert_eq!(streamed[3], "\u{FC}", "second UTF-8 byte completes u-umlaut");
    assert_eq!(streamed.concat(), "Hello\u{FC}");

    let tok_no_space = QuintritTokenizer::from_spm_metadata(
        &tokens,
        Some(&scores),
        Some(&types),
        false,
        false,
        Some(1),
        Some(2),
        Some(0),
    )
    .unwrap();
    assert!(!tok_no_space.add_eos_token());
    assert_eq!(tok_no_space.encode("Hello"), vec![6, 7, 14]);
    assert_eq!(tok_no_space.decode(&[6, 7, 14]), "Hello");
}

#[test]
fn all_pretokenizer_variants_compile_and_tokenize() {
    let tokens = vec![
        "<|endoftext|>".to_string(),
        "H".to_string(),
        "e".to_string(),
        "l".to_string(),
        "o".to_string(),
        "Ġ".to_string(),
    ];
    for pre in [
        "smollm",
        "starcoder",
        "refact",
        "command-r",
        "codeshell",
        "exaone",
        "minerva-7b",
        "mellum2",
        "deepseek-llm",
        "deepseek-coder",
        "deepseek-v3",
        "gpt-4o",
        "falcon",
        "tekken",
        "gemma",
        "gemma4",
    ] {
        let tok = QuintritTokenizer::from_gguf_metadata_with_pre(&tokens, None, None, Some(pre), None, Some(0))
            .unwrap_or_else(|e| panic!("pre '{pre}' failed: {e}"));
        let ids = tok.encode("Hello");
        assert!(!ids.is_empty(), "pre '{pre}' encoded empty");
    }
    assert!(QuintritTokenizer::from_gguf_metadata_with_pre(&tokens, None, None, Some("definitely-unknown"), None, Some(0)).is_err());
}

enum SynMeta<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(&'a [&'a str]),
    F32Arr(&'a [f32]),
    I32Arr(&'a [i32]),
}

struct SynTensor {
    name: String,
    shape: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

fn write_synthetic_gguf(name_tag: &str, metas: &[(&str, SynMeta<'_>)], tensors: &[SynTensor]) -> std::path::PathBuf {
    use std::io::Write;
    let dir = std::env::temp_dir().join("quintrit_syn_tests");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{name_tag}_{}.gguf", std::process::id()));
    let mut f = std::fs::File::create(&path).unwrap();

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(metas.len() as u64).to_le_bytes());

    for (k, v) in metas {
        write_str(&mut hdr, k);
        match v {
            SynMeta::Str(s) => {
                hdr.extend_from_slice(&8u32.to_le_bytes());
                write_str(&mut hdr, s);
            }
            SynMeta::U32(x) => {
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            SynMeta::F32(x) => {
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            SynMeta::Bool(b) => {
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.push(u8::from(*b));
            }
            SynMeta::StrArr(arr) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&8u32.to_le_bytes());
                hdr.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in *arr {
                    write_str(&mut hdr, s);
                }
            }
            SynMeta::F32Arr(arr) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for x in *arr {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            SynMeta::I32Arr(arr) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&5u32.to_le_bytes());
                hdr.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for x in *arr {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }

    let mut offset = 0u64;
    for t in tensors {
        write_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in &t.shape {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ty.to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        let aligned = t.data.len().div_ceil(32) * 32;
        offset += aligned as u64;
    }

    let pad = (32 - (hdr.len() % 32)) % 32;
    hdr.resize(hdr.len() + pad, 0);
    f.write_all(&hdr).unwrap();
    for t in tensors {
        f.write_all(&t.data).unwrap();
        let p = (32 - (t.data.len() % 32)) % 32;
        if p > 0 {
            f.write_all(&vec![0u8; p]).unwrap();
        }
    }
    path
}

fn make_f32_bytes(n: usize, seed: f32) -> Vec<u8> {
    (0..n).flat_map(|i| (seed + (i % 7) as f32 * 0.05).to_le_bytes()).collect()
}

fn make_f16_bytes(n: usize, seed: f32) -> Vec<u8> {
    (0..n).flat_map(|i| f32_to_f16(seed + ((i as i32 % 11) - 5) as f32 * 0.03).to_le_bytes()).collect()
}

fn make_bf16_bytes(n: usize, seed: f32) -> Vec<u8> {
    use quintrit_runtime::ops::f32_to_bf16;
    (0..n).flat_map(|i| f32_to_bf16(seed + ((i as i32 % 11) - 5) as f32 * 0.03).to_le_bytes()).collect()
}

fn make_i2_s_bytes(rows: usize, cols: usize, pat: u8) -> Vec<u8> {
    let mut out = vec![pat; rows * cols / 4];
    out.extend_from_slice(&0.5f32.to_le_bytes());
    out
}

fn make_q2_0_bytes(rows: usize, cols: usize, block_size: usize) -> Vec<u8> {
    const TERNARY_BYTES: [u8; 7] = [0x00, 0x55, 0xAA, 0x12, 0x48, 0x84, 0x21];
    let blk_bytes = block_size / 4 + 2;
    let nb = (rows * cols) / block_size;
    let mut out = Vec::with_capacity(nb * blk_bytes);
    for b in 0..nb {
        out.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
        out.resize(out.len() + block_size / 4, TERNARY_BYTES[b % TERNARY_BYTES.len()]);
    }
    out
}

fn make_q8_0_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let nb = rows * cols / 32;
    let mut out = Vec::with_capacity(nb * 34);
    for b in 0..nb {
        out.extend_from_slice(&f32_to_f16(0.05).to_le_bytes());
        for j in 0..32 {
            out.push((((b + j * 3) % 40) as i32 - 20) as i8 as u8);
        }
    }
    out
}

fn make_q4_0_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let nb = rows * cols / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        out.extend_from_slice(&f32_to_f16(0.1).to_le_bytes());
        out.resize(out.len() + 16, ((b % 15) as u8) | (((b + 3) % 15) as u8) << 4);
    }
    out
}

fn make_q6_k_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let nb = rows * cols / 256;
    let mut out = Vec::with_capacity(nb * 210);
    for b in 0..nb {
        let mut blk = vec![0x23u8; 210];
        blk[192..208].fill(7u8);
        blk[208..210].copy_from_slice(&f32_to_f16(0.02 + (b % 3) as f32 * 0.01).to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

#[test]
fn dense_gguf_new_formats_qknorm_biases_mixed_precision_and_preflight() {
    use quintrit_format::{
        GgufFile, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I2_S, GGML_TYPE_Q2_0,
        GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    };
    use quintrit_runtime::config::ModelArchitecture;
    use quintrit_runtime::engine::{format_chat_prompt, ChatMessage, InferenceEngine};
    use quintrit_runtime::validate::preflight_check;

    let (vocab, hidden, inter, heads, kv_heads, head_dim) = (16usize, 256usize, 256usize, 4usize, 2usize, 64usize);
    let (q_dim, kv_dim) = (heads * head_dim, kv_heads * head_dim);
    let tok_arr = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"];
    let scores_arr = [0.0f32; 16];
    let types_arr = [2i32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

    // 1. Qwen2 + SPM + Q4_0 embed + Q6_K head + BF16/F16 1D norms/biases + QK-Norm + I2_S blocks (single vs batch).
    let metas_qwen2 = vec![
        ("general.architecture", SynMeta::Str("qwen2")),
        ("quantize.imatrix.dataset", SynMeta::Str("dummy")),
        ("tokenizer.chat_template.default", SynMeta::Str("{% for m in messages %}{% endfor %}")),
        ("split.count", SynMeta::U32(1)),
        ("qwen2.vocab_size", SynMeta::U32(vocab as u32)),
        ("qwen2.embedding_length", SynMeta::U32(hidden as u32)),
        ("qwen2.feed_forward_length", SynMeta::U32(inter as u32)),
        ("qwen2.block_count", SynMeta::U32(1)),
        ("qwen2.attention.head_count", SynMeta::U32(heads as u32)),
        ("qwen2.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
        ("qwen2.context_length", SynMeta::U32(64)),
        ("qwen2.rope.freq_base", SynMeta::F32(1000000.0)),
        ("tokenizer.ggml.model", SynMeta::Str("llama")),
        ("tokenizer.ggml.tokens", SynMeta::StrArr(&tok_arr)),
        ("tokenizer.ggml.scores", SynMeta::F32Arr(&scores_arr)),
        ("tokenizer.ggml.token_type", SynMeta::I32Arr(&types_arr)),
        ("tokenizer.ggml.bos_token_id", SynMeta::U32(1)),
        ("tokenizer.ggml.eos_token_id", SynMeta::U32(2)),
        ("tokenizer.ggml.add_eos_token", SynMeta::Bool(true)),
    ];
    let tensors_qwen2 = vec![
        SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q4_0, data: make_q4_0_bytes(vocab, hidden) },
        SynTensor { name: "output.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q6_K, data: make_q6_k_bytes(vocab, hidden) },
        SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.attn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F16, data: make_f16_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.attn_q_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(head_dim, 0.9) },
        SynTensor { name: "blk.0.attn_k_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_F16, data: make_f16_bytes(head_dim, 1.1) },
        SynTensor { name: "blk.0.attn_q.bias".into(), shape: vec![q_dim as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(q_dim, 0.02) },
        SynTensor { name: "blk.0.attn_k.bias".into(), shape: vec![kv_dim as u64], ty: GGML_TYPE_F16, data: make_f16_bytes(kv_dim, -0.02) },
        SynTensor { name: "blk.0.attn_v.bias".into(), shape: vec![kv_dim as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(kv_dim, 0.03) },
        SynTensor { name: "blk.0.attn_output.bias".into(), shape: vec![hidden as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(hidden, 0.01) },
        SynTensor { name: "blk.0.attn_q.weight".into(), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(q_dim, hidden, 0xAA) },
        SynTensor { name: "blk.0.attn_k.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(kv_dim, hidden, 0x55) },
        SynTensor { name: "blk.0.attn_v.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(kv_dim, hidden, 0xAA) },
        SynTensor { name: "blk.0.attn_output.weight".into(), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(hidden, q_dim, 0xAA) },
        SynTensor { name: "blk.0.ffn_gate.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(inter, hidden, 0xAA) },
        SynTensor { name: "blk.0.ffn_up.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(inter, hidden, 0x55) },
        SynTensor { name: "blk.0.ffn_down.weight".into(), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(hidden, inter, 0xAA) },
    ];
    let p1 = write_synthetic_gguf("qwen2_i2s_qknorm_bias", &metas_qwen2, &tensors_qwen2);
    let gguf1 = GgufFile::open(&p1).unwrap();
    let rep1 = preflight_check(&gguf1);
    assert!(rep1.cpu_supported, "cpu errors: {:?}", rep1.cpu_errors);
    assert!(rep1.gpu_supported, "gpu errors: {:?}", rep1.gpu_errors);
    assert!(rep1.qk_norm && rep1.attn_biases && !rep1.attn_sub_norm);

    let mut eng1 = InferenceEngine::load_from_gguf(&p1, 2, None).unwrap();
    assert_eq!(eng1.model.config.architecture, ModelArchitecture::Qwen2);
    assert!(eng1.model.config.qk_norm);
    let chat = format_chat_prompt(&[ChatMessage { role: "user".into(), content: "hi".into(), name: None }], ModelArchitecture::Qwen2);
    assert!(!chat.contains("<think>"));
    let prompt_toks = [1u32, 3, 4, 5];
    let mut logits_seq = vec![0.0f32; vocab];
    for (pos, &tok) in prompt_toks.iter().enumerate() {
        if pos + 1 == prompt_toks.len() {
            eng1.forward_token(tok, pos, &mut logits_seq).unwrap();
        } else {
            eng1.prefill_token(tok, pos).unwrap();
        }
    }
    eng1.kv_cache.reset();
    let mut logits_batch = vec![0.0f32; vocab];
    if eng1.batched_prefill() {
        eng1.prefill_tokens(&prompt_toks[..3], 0).unwrap();
    } else {
        // On AVX2 hosts `batched_prefill()` stays off for per-tensor models; call `prefill_batch`
        // directly so the batch attention path (QK-Norm + attention biases) is still verified bit-for-bit.
        let mut batch = quintrit_runtime::batch::BatchScratch::default();
        eng1.model.prefill_batch(&prompt_toks[..3], 0, &mut eng1.kv_cache, &mut batch);
    }
    eng1.forward_token(prompt_toks[3], 3, &mut logits_batch).unwrap();
    for (i, (&a, &b)) in logits_seq.iter().zip(&logits_batch).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "I2_S QK-Norm+bias batch mismatch at {i}: {a} vs {b}");
    }

    // Exercise `quintrit inspect --json` against the synthetic GGUF file.
    let cli_out = std::process::Command::new(env!("CARGO_BIN_EXE_quintrit"))
        .args(["inspect", "--json", p1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cli_out.status.success(), "inspect stderr: {}", String::from_utf8_lossy(&cli_out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert_eq!(json["architecture"], "qwen2");
    assert_eq!(json["cpu_supported"], true);
    assert_eq!(json["gpu_supported"], true);
    assert_eq!(json["qk_norm"], true);
    assert_eq!(json["attn_biases"], true);
    let _ = std::fs::remove_file(&p1);

    // 2. Mixed Q2_0(b64) + Q2_0(b128) + BF16 + Q8_0 block projections + BF16 embed + Q2_0 head -> CPU ok, GPU rejected.
    let metas_mixed = vec![
        ("general.architecture", SynMeta::Str("llama")),
        ("llama.vocab_size", SynMeta::U32(vocab as u32)),
        ("llama.embedding_length", SynMeta::U32(hidden as u32)),
        ("llama.feed_forward_length", SynMeta::U32(inter as u32)),
        ("llama.block_count", SynMeta::U32(1)),
        ("llama.attention.head_count", SynMeta::U32(heads as u32)),
        ("llama.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
        ("llama.context_length", SynMeta::U32(64)),
        ("tokenizer.ggml.model", SynMeta::Str("gpt2")),
        ("tokenizer.ggml.tokens", SynMeta::StrArr(&tok_arr)),
    ];
    let tensors_mixed = vec![
        SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(vocab * hidden, 0.2) },
        SynTensor { name: "output.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q2_0, data: make_q2_0_bytes(vocab, hidden, 64) },
        SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.attn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(hidden, 1.0) },
        SynTensor { name: "blk.0.attn_q.bias".into(), shape: vec![q_dim as u64], ty: GGML_TYPE_F32, data: make_f32_bytes(q_dim, 0.04) },
        SynTensor { name: "blk.0.attn_q.weight".into(), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2_0_bytes(q_dim, hidden, 64) },
        SynTensor { name: "blk.0.attn_k.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2_0_bytes(kv_dim, hidden, 128) },
        SynTensor { name: "blk.0.attn_v.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q8_0, data: make_q8_0_bytes(kv_dim, hidden) },
        SynTensor { name: "blk.0.attn_output.weight".into(), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_BF16, data: make_bf16_bytes(hidden * q_dim, 0.05) },
        SynTensor { name: "blk.0.ffn_gate.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q4_0, data: make_q4_0_bytes(inter, hidden) },
        SynTensor { name: "blk.0.ffn_up.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q6_K, data: make_q6_k_bytes(inter, hidden) },
        SynTensor { name: "blk.0.ffn_down.weight".into(), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_I2_S, data: make_i2_s_bytes(hidden, inter, 0xAA) },
    ];
    let p2 = write_synthetic_gguf("mixed_cpu_only", &metas_mixed, &tensors_mixed);
    let gguf2 = GgufFile::open(&p2).unwrap();
    let rep2 = preflight_check(&gguf2);
    assert!(rep2.cpu_supported, "mixed cpu errors: {:?}", rep2.cpu_errors);
    assert!(!rep2.gpu_supported, "mixed dense projections must report gpu_supported=false");
    let mut eng2 = InferenceEngine::load_from_gguf(&p2, 2, None).unwrap();
    assert!(!eng2.batched_prefill());
    let mut logits_mixed = vec![0.0f32; vocab];
    eng2.forward_token(3, 0, &mut logits_mixed).unwrap();
    assert!(logits_mixed.iter().all(|v| v.is_finite()));

    let cli_gpu = std::process::Command::new(env!("CARGO_BIN_EXE_quintrit"))
        .args(["--check", "--device", "cuda", "--model", p2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!cli_gpu.status.success(), "--check --device cuda must fail on CPU-only mixed model");
    let _ = std::fs::remove_file(&p2);
}
