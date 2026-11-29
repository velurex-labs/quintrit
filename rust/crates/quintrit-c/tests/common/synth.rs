//! Writes tiny synthetic GGUF files (random ternary weights, a byte-level vocabulary) so that the format and runtime
//! level of the C API can be tested end to end without any model download: a dense `I2_S` model and the hybrid
//! architectures with block-scaled weights.
#![allow(dead_code)]

use super::Rng;
use quintrit_format::decoders::i2_s::pack_gguf_i2_s;
use quintrit_format::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I2_S, GGML_TYPE_Q2_0, GGML_TYPE_Q8_0, GGML_TYPE_TQ2_0};
use quintrit_runtime::ops::f32_to_f16;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const HIDDEN: usize = 128;
pub const INTER: usize = 256;
pub const LAYERS: usize = 2;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = HIDDEN / HEADS;
pub const VOCAB: usize = 264;
pub const CONTEXT: usize = 48;
pub const BOS: u32 = 256;
pub const EOS: u32 = 257;
pub const I2S_SCALE: f32 = 0.05;

/// Knobs to damage the model in a controlled way.
#[derive(Clone, Default)]
pub struct Flaws {
    pub zero_heads: bool,
    pub drop_tokens: bool,
    pub short_norm: bool,
    pub vocab_mismatch: bool,
    pub odd_i2s_cols: bool,
    /// Adds a `TQ2_0` tensor that the model does not use (for the GGUF-level API tests; the engine rejects it).
    pub extra_tensor: bool,
    /// Zeroes the embedding row of this token (a legal model; some tokenizers carry such tokens): its activations quantize to the scale 0.
    pub zero_embedding_row: Option<usize>,
}

/// Original trits of every ternary tensor, by name: `(rows, cols, trits)`.
pub type TritMap = HashMap<String, (usize, usize, Vec<i8>)>;

struct Tensor {
    name: String,
    shape: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

#[derive(Default)]
struct Gguf {
    meta: Vec<u8>,
    kv_count: u64,
    tensors: Vec<Tensor>,
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

impl Gguf {
    fn key(&mut self, key: &str, vtype: u32) {
        put_str(&mut self.meta, key);
        self.meta.extend_from_slice(&vtype.to_le_bytes());
        self.kv_count += 1;
    }
    fn string(&mut self, key: &str, v: &str) {
        self.key(key, 8);
        put_str(&mut self.meta, v);
    }
    fn u32(&mut self, key: &str, v: u32) {
        self.key(key, 4);
        self.meta.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, key: &str, v: f32) {
        self.key(key, 6);
        self.meta.extend_from_slice(&v.to_le_bytes());
    }
    fn boolean(&mut self, key: &str, v: bool) {
        self.key(key, 7);
        self.meta.push(v as u8);
    }
    fn u32_array(&mut self, key: &str, items: &[u32]) {
        self.key(key, 9);
        self.meta.extend_from_slice(&4u32.to_le_bytes());
        self.meta.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for v in items {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn string_array(&mut self, key: &str, items: &[String]) {
        self.key(key, 9);
        self.meta.extend_from_slice(&8u32.to_le_bytes());
        self.meta.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            put_str(&mut self.meta, s);
        }
    }
    fn tensor(&mut self, name: &str, shape: &[u64], ggml_type: u32, data: Vec<u8>) {
        self.tensors.push(Tensor { name: name.into(), shape: shape.to_vec(), ggml_type, data });
    }

    fn finish(&self) -> Vec<u8> {
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_count.to_le_bytes());
        out.extend_from_slice(&self.meta);
        let mut offset = 0usize;
        for t in &self.tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for d in &t.shape {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + t.data.len()).next_multiple_of(align);
        }
        out.resize(out.len().next_multiple_of(align), 0);
        for t in &self.tensors {
            out.extend_from_slice(&t.data);
            out.resize(out.len().next_multiple_of(align), 0);
        }
        out
    }
}

/// GPT-2 byte-to-unicode table: the vocabulary of a byte-level BPE tokenizer.
fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(&cs) {
        table[*b as usize] = char::from_u32(*c).unwrap();
    }
    table
}

fn f16_bytes(rng: &mut Rng, n: usize, amplitude: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let v = ((rng.next() % 2001) as f32 / 1000.0 - 1.0) * amplitude;
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|v| v.to_le_bytes()).collect()
}

fn i2s_tensor(g: &mut Gguf, trits: &mut TritMap, rng: &mut Rng, name: &str, rows: usize, cols: usize) {
    i2s_tensor_declared(g, trits, rng, name, rows, cols, cols);
}

/// Like [`i2s_tensor`], but the shape in the tensor table claims `declared_cols` columns (to build damaged files).
fn i2s_tensor_declared(g: &mut Gguf, trits: &mut TritMap, rng: &mut Rng, name: &str, rows: usize, cols: usize, declared_cols: usize) {
    let t = rng.trits(rows * cols);
    let mut data = pack_gguf_i2_s(&t, rows, cols);
    data.extend_from_slice(&I2S_SCALE.to_le_bytes());
    g.tensor(name, &[declared_cols as u64, rows as u64], GGML_TYPE_I2_S, data);
    trits.insert(name.to_string(), (rows, cols, t));
}

/// `TQ2_0` payload (66-byte blocks of 256 weights, scale 0.5 as half precision) for the given trits.
fn tq2_0_bytes(trits: &[i8]) -> Vec<u8> {
    assert_eq!(trits.len() % 256, 0);
    let mut out = Vec::new();
    for block in trits.chunks(256) {
        let mut qs = [0u8; 64];
        for j in 0..2 {
            for l in 0..4 {
                for m in 0..32 {
                    let w = block[j * 128 + l * 32 + m];
                    let code = match w {
                        -1 => 0u8,
                        1 => 2u8,
                        _ => 1u8,
                    };
                    qs[j * 32 + m] |= code << (2 * l);
                }
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    }
    out
}

/// The byte-level tokenizer of the synthetic models: the 256 bytes, BOS, EOS and fillers up to [`VOCAB`] tokens.
/// Without `with_tokens` the token list is left out (a damaged file).
fn tokenizer_metadata(g: &mut Gguf, with_tokens: bool) {
    let mut tokens: Vec<String> = byte_chars().iter().map(|c| c.to_string()).collect();
    tokens.push("<s>".into());
    tokens.push("</s>".into());
    for i in 0..(VOCAB - 258) {
        tokens.push(format!("<f{i}>"));
    }
    g.string("tokenizer.ggml.model", "gpt2");
    g.u32("tokenizer.ggml.bos_token_id", BOS);
    g.u32("tokenizer.ggml.eos_token_id", EOS);
    g.boolean("tokenizer.ggml.add_bos_token", true);
    if with_tokens {
        g.string_array("tokenizer.ggml.tokens", &tokens);
    }
    g.string_array("tokenizer.ggml.merges", &[]);
}

/// Builds a model file at `path` (context window [`CONTEXT`]) and returns the original ternary weights.
pub fn write_model(path: &Path, seed: u64, flaws: &Flaws) -> TritMap {
    write_model_with_context(path, seed, flaws, CONTEXT)
}

/// Like [`write_model`], but the model declares a context window of `context` positions (the weights do not depend on it).
pub fn write_model_with_context(path: &Path, seed: u64, flaws: &Flaws, context: usize) -> TritMap {
    let mut rng = Rng::new(seed);
    let mut g = Gguf::default();
    let mut trits = TritMap::new();

    g.string("general.architecture", "llama");
    g.string("general.name", "synthetic");
    g.u32("llama.vocab_size", if flaws.vocab_mismatch { VOCAB as u32 - 8 } else { VOCAB as u32 });
    g.u32("llama.embedding_length", HIDDEN as u32);
    g.u32("llama.feed_forward_length", INTER as u32);
    g.u32("llama.block_count", LAYERS as u32);
    g.u32("llama.attention.head_count", if flaws.zero_heads { 0 } else { HEADS as u32 });
    g.u32("llama.attention.head_count_kv", KV_HEADS as u32);
    g.f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    g.f32("llama.rope.freq_base", 10000.0);
    g.u32("llama.context_length", context as u32);
    tokenizer_metadata(&mut g, !flaws.drop_tokens);

    let mut embedding = f16_bytes(&mut rng, HIDDEN * VOCAB, 0.5);
    if let Some(token) = flaws.zero_embedding_row {
        embedding[token * HIDDEN * 2..(token + 1) * HIDDEN * 2].fill(0);
    }
    g.tensor("token_embd.weight", &[HIDDEN as u64, VOCAB as u64], GGML_TYPE_F16, embedding);
    g.tensor("output_norm.weight", &[HIDDEN as u64], GGML_TYPE_F32, f32_bytes((0..HIDDEN).map(|_| 1.0)));
    g.tensor("output.weight", &[HIDDEN as u64, VOCAB as u64], GGML_TYPE_F16, f16_bytes(&mut rng, HIDDEN * VOCAB, 0.5));
    for l in 0..LAYERS {
        let norm_len = if flaws.short_norm && l == 1 { HIDDEN - 1 } else { HIDDEN };
        g.tensor(&format!("blk.{l}.attn_norm.weight"), &[norm_len as u64], GGML_TYPE_F32, f32_bytes((0..norm_len).map(|_| 1.0)));
        g.tensor(&format!("blk.{l}.ffn_norm.weight"), &[HIDDEN as u64], GGML_TYPE_F32, f32_bytes((0..HIDDEN).map(|_| 1.0)));
        let declared = if flaws.odd_i2s_cols { HIDDEN - 32 } else { HIDDEN };
        i2s_tensor_declared(&mut g, &mut trits, &mut rng, &format!("blk.{l}.attn_q.weight"), HEADS * HEAD_DIM, HIDDEN, declared);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.attn_k.weight"), KV_HEADS * HEAD_DIM, HIDDEN);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.attn_v.weight"), KV_HEADS * HEAD_DIM, HIDDEN);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.attn_output.weight"), HIDDEN, HEADS * HEAD_DIM);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.ffn_gate.weight"), INTER, HIDDEN);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.ffn_up.weight"), INTER, HIDDEN);
        i2s_tensor(&mut g, &mut trits, &mut rng, &format!("blk.{l}.ffn_down.weight"), HIDDEN, INTER);
    }
    // A tensor of another ternary format, not used by the model: 5 rows of 256 columns.
    if flaws.extra_tensor {
        let tq = rng.trits(5 * 256);
        g.tensor("extra.tq2.weight", &[256, 5], GGML_TYPE_TQ2_0, tq2_0_bytes(&tq));
        trits.insert("extra.tq2.weight".into(), (5, 256, tq));
    }

    std::fs::write(path, g.finish()).unwrap();
    trits
}

/// The hybrid architectures of the runtime: their sessions hold a recurrent state next to the KV cache.
#[derive(Clone, Copy, Debug)]
pub enum Hybrid {
    /// Qwen3.5: a Gated DeltaNet layer, then a gated full-attention layer; SwiGLU after each.
    Qwen35,
    /// Nemotron-H: a Mamba-2 layer, an attention layer and a mixture-of-experts layer.
    NemotronHMoe,
}

/// `Q2_0` tensor of random ternary weights in blocks of 64: an f16 scale, then four 2-bit codes (`weight + 1`, lowest
/// bits first) per byte. `shape` lists the dimensions from the innermost one (the columns, a multiple of 64).
fn q2_0_tensor(g: &mut Gguf, rng: &mut Rng, name: &str, shape: &[usize]) {
    assert!(shape[0].is_multiple_of(64));
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n / 64 * 18);
    for block in rng.trits(n).chunks(64) {
        let scale = 0.04 + (rng.next() % 64) as f32 / 1024.0;
        data.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        data.extend(block.chunks(4).map(|four| four.iter().enumerate().fold(0u8, |byte, (i, &w)| byte | (((w + 1) as u8) << (2 * i)))));
    }
    let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    g.tensor(name, &shape, GGML_TYPE_Q2_0, data);
}

/// `Q8_0` table of `rows x cols` random values: blocks of 32 int8 codes, each behind an f16 scale.
fn q8_0_table(g: &mut Gguf, rng: &mut Rng, name: &str, rows: usize, cols: usize) {
    let mut data = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        data.extend_from_slice(&f32_to_f16(1.0 / 256.0).to_le_bytes());
        data.extend((0..32).map(|_| ((rng.next() % 255) as i32 - 127) as i8 as u8));
    }
    g.tensor(name, &[cols as u64, rows as u64], GGML_TYPE_Q8_0, data);
}

/// `F32` vector of random values in `-amplitude..=amplitude`.
fn f32_tensor(g: &mut Gguf, rng: &mut Rng, name: &str, len: usize, amplitude: f32) {
    let values: Vec<f32> = (0..len).map(|_| ((rng.next() % 2001) as f32 / 1000.0 - 1.0) * amplitude).collect();
    g.tensor(name, &[len as u64], GGML_TYPE_F32, f32_bytes(values.into_iter()));
}

/// `F32` vector of ones (the weights of a normalization).
fn ones(g: &mut Gguf, name: &str, len: usize) {
    g.tensor(name, &[len as u64], GGML_TYPE_F32, f32_bytes((0..len).map(|_| 1.0)));
}

/// Builds a hybrid model file at `path` that declares a context window of `context` positions. The tokenizer and the
/// sizes are those of the dense model ([`HIDDEN`], [`INTER`], [`VOCAB`], [`HEADS`], [`KV_HEADS`], [`HEAD_DIM`]).
pub fn write_hybrid_model(path: &Path, seed: u64, kind: Hybrid, context: usize) {
    const CONV: usize = 4;
    const STATE: usize = 16;
    const GROUPS: usize = 2;
    const INNER: usize = 128;
    let mut rng = Rng::new(seed);
    let mut g = Gguf::default();
    let arch = match kind {
        Hybrid::Qwen35 => "qwen35",
        Hybrid::NemotronHMoe => "nemotron_h_moe",
    };
    let key = |k: &str| format!("{arch}.{k}");
    g.string("general.architecture", arch);
    g.string("general.name", "synthetic hybrid");
    g.u32(&key("vocab_size"), VOCAB as u32);
    g.u32(&key("embedding_length"), HIDDEN as u32);
    g.u32(&key("context_length"), context as u32);
    g.u32(&key("attention.key_length"), HEAD_DIM as u32);
    g.f32(&key("attention.layer_norm_rms_epsilon"), 1e-5);
    g.f32(&key("rope.freq_base"), 10000.0);
    g.u32(&key("ssm.conv_kernel"), CONV as u32);
    g.u32(&key("ssm.state_size"), STATE as u32);
    g.u32(&key("ssm.group_count"), GROUPS as u32);
    g.u32(&key("ssm.inner_size"), INNER as u32);
    tokenizer_metadata(&mut g, true);

    q8_0_table(&mut g, &mut rng, "token_embd.weight", VOCAB, HIDDEN);
    ones(&mut g, "output_norm.weight", HIDDEN);
    match kind {
        Hybrid::Qwen35 => {
            const RANK: usize = INNER / STATE;
            g.u32(&key("block_count"), 2);
            g.u32(&key("feed_forward_length"), INTER as u32);
            g.u32(&key("attention.head_count"), HEADS as u32);
            g.u32(&key("attention.head_count_kv"), KV_HEADS as u32);
            g.u32(&key("ssm.time_step_rank"), RANK as u32);
            // Every second layer is a full-attention layer, the other one recurrent.
            g.u32(&key("full_attention_interval"), 2);
            q2_0_tensor(&mut g, &mut rng, "output.weight", &[HIDDEN, VOCAB]);
            for l in 0..2 {
                ones(&mut g, &format!("blk.{l}.attn_norm.weight"), HIDDEN);
                ones(&mut g, &format!("blk.{l}.post_attention_norm.weight"), HIDDEN);
                q2_0_tensor(&mut g, &mut rng, &format!("blk.{l}.ffn_gate.weight"), &[HIDDEN, INTER]);
                q2_0_tensor(&mut g, &mut rng, &format!("blk.{l}.ffn_up.weight"), &[HIDDEN, INTER]);
                q2_0_tensor(&mut g, &mut rng, &format!("blk.{l}.ffn_down.weight"), &[INTER, HIDDEN]);
            }
            let channels = 2 * GROUPS * STATE + INNER;
            q2_0_tensor(&mut g, &mut rng, "blk.0.attn_qkv.weight", &[HIDDEN, channels]);
            q2_0_tensor(&mut g, &mut rng, "blk.0.attn_gate.weight", &[HIDDEN, INNER]);
            q2_0_tensor(&mut g, &mut rng, "blk.0.ssm_beta.weight", &[HIDDEN, RANK]);
            q2_0_tensor(&mut g, &mut rng, "blk.0.ssm_alpha.weight", &[HIDDEN, RANK]);
            q2_0_tensor(&mut g, &mut rng, "blk.0.ssm_out.weight", &[INNER, HIDDEN]);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_conv1d.weight", CONV * channels, 0.5);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_dt.bias", RANK, 0.5);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_a", RANK, 0.5);
            ones(&mut g, "blk.0.ssm_norm.weight", STATE);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_q.weight", &[HIDDEN, 2 * HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_k.weight", &[HIDDEN, KV_HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_v.weight", &[HIDDEN, KV_HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_output.weight", &[HEADS * HEAD_DIM, HIDDEN]);
            ones(&mut g, "blk.1.attn_q_norm.weight", HEAD_DIM);
            ones(&mut g, "blk.1.attn_k_norm.weight", HEAD_DIM);
        }
        Hybrid::NemotronHMoe => {
            const SSM_HEADS: usize = 4;
            const EXPERTS: usize = 4;
            const EXPERT_FF: usize = 64;
            // Layer 0 is recurrent (no KV heads, no feed-forward), layer 1 attends, layer 2 is the mixture of experts.
            g.u32(&key("block_count"), 3);
            g.u32_array(&key("feed_forward_length"), &[0, 0, INTER as u32]);
            g.u32_array(&key("attention.head_count"), &[HEADS as u32; 3]);
            g.u32_array(&key("attention.head_count_kv"), &[0, KV_HEADS as u32, 0]);
            g.u32(&key("ssm.time_step_rank"), SSM_HEADS as u32);
            g.u32(&key("expert_count"), EXPERTS as u32);
            g.u32(&key("expert_used_count"), 2);
            g.u32(&key("expert_feed_forward_length"), EXPERT_FF as u32);
            g.u32(&key("expert_shared_feed_forward_length"), EXPERT_FF as u32);
            g.boolean(&key("expert_weights_norm"), true);
            g.f32(&key("expert_weights_scale"), 1.0);
            // An output head of its own: with the embedding table tied to it a random model only repeats its input.
            q8_0_table(&mut g, &mut rng, "output.weight", VOCAB, HIDDEN);
            for l in 0..3 {
                ones(&mut g, &format!("blk.{l}.attn_norm.weight"), HIDDEN);
            }
            let channels = INNER + 2 * GROUPS * STATE;
            q2_0_tensor(&mut g, &mut rng, "blk.0.ssm_in.weight", &[HIDDEN, 2 * INNER + 2 * GROUPS * STATE + SSM_HEADS]);
            q2_0_tensor(&mut g, &mut rng, "blk.0.ssm_out.weight", &[INNER, HIDDEN]);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_conv1d.weight", CONV * channels, 0.5);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_conv1d.bias", channels, 0.1);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_dt.bias", SSM_HEADS, 0.5);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_a", SSM_HEADS, 0.5);
            f32_tensor(&mut g, &mut rng, "blk.0.ssm_d", SSM_HEADS, 0.5);
            ones(&mut g, "blk.0.ssm_norm.weight", INNER);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_q.weight", &[HIDDEN, HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_k.weight", &[HIDDEN, KV_HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_v.weight", &[HIDDEN, KV_HEADS * HEAD_DIM]);
            q2_0_tensor(&mut g, &mut rng, "blk.1.attn_output.weight", &[HEADS * HEAD_DIM, HIDDEN]);
            q2_0_tensor(&mut g, &mut rng, "blk.2.ffn_gate_inp.weight", &[HIDDEN, EXPERTS]);
            f32_tensor(&mut g, &mut rng, "blk.2.exp_probs_b.bias", EXPERTS, 0.1);
            q2_0_tensor(&mut g, &mut rng, "blk.2.ffn_up_exps.weight", &[HIDDEN, EXPERT_FF, EXPERTS]);
            q2_0_tensor(&mut g, &mut rng, "blk.2.ffn_down_exps.weight", &[EXPERT_FF, HIDDEN, EXPERTS]);
            q2_0_tensor(&mut g, &mut rng, "blk.2.ffn_up_shexp.weight", &[HIDDEN, EXPERT_FF]);
            q2_0_tensor(&mut g, &mut rng, "blk.2.ffn_down_shexp.weight", &[EXPERT_FF, HIDDEN]);
        }
    }
    std::fs::write(path, g.finish()).unwrap();
}

/// A scratch directory below the target directory, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("quintrit-c-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
