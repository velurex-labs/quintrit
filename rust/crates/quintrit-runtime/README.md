# Quintrit Runtime (`quintrit-runtime`)

Ultra-lean, high-performance local transformer inference engine and CLI in pure Rust without external C++ or GGML runtime dependencies.

---

## Architectural Principles

### 1. Pure Rust Inference
- **Zero C++ / Python Dependencies**: Compiles with standard `cargo build --release` on Linux, macOS, and Windows.
- **Hardware SIMD Acceleration**: Dispatches matrix-vector multiplication directly to [`quintrit-core`](../quintrit-core) (AVX2 and AVX-512 on x86_64, NEON with DotProd/SVE2 on AArch64, RVV 1.0 on RISC-V 64 verified in QEMU, with portable scalar fallback).
- **Grouped-Query Attention (GQA)**: Full multi-head and grouped-query attention forward pass with rotary embeddings (RoPE), preallocated contiguous Key-Value cache, and sub-layer normalization.

### 2. Standard GGUF Ingress & In-Memory Transcoding
- **No Proprietary On-Disk Format**: Support for bespoke on-disk model archive formats is intentionally suspended to avoid format churn.
- **Frictionless Community Verification**: Ingests standard, community-verified GGUF models directly (e.g., Microsoft BitNet b1.58 from Hugging Face).
- **Dynamic In-Memory Transcoding**: Weight matrices in GGUF (`GGML_TYPE_I2_S`, 2.00 bpw planar) are transcoded on-the-fly during startup into 1.60 bpw **velurex encoding** 32-row tiled layouts in RAM via [`quintrit-format`](../quintrit-format).
- **20.0% Exact DRAM Bandwidth Reduction**: Once resident in RAM, weights occupy canonical 1.60 bpw (5 trits per byte), saving memory bandwidth on memory-bound autoregressive decoding passes.

---

## Library use (quiet by default)

The crate is a library first: loading a model and generating text print nothing. The progress lines of the loader
(`==> Loading GGUF model: ...`) appear only after `quintrit_runtime::set_verbose(true)`, which the `quintrit` CLI and
the benchmarks call at start-up. `VerboseScope` switches the flag for one scope and restores the previous value. The
flag is process-wide; set it once if you load several models from different threads.

```rust,no_run
use quintrit_runtime::{
    default_chat_stop_sequences, format_chat_prompt, ChatMessage, InferenceEngine, SamplingConfig, TernaryKernelType,
};

fn main() -> Result<(), String> {
    // quintrit_runtime::set_verbose(true); // uncomment to see the loading progress
    let mut engine = InferenceEngine::load_from_gguf(
        "models/BitNet-b1.58-2B-4T.gguf",
        /* threads */ 4,
        Some(TernaryKernelType::QuintritLut),
    )?;
    // The question in the chat format of the model, and the sequences that end an answer in that format.
    let architecture = engine.model.config.architecture;
    let message = ChatMessage { role: "user".to_string(), content: "What is ternary computing?".to_string(), name: None };
    let prompt = format_chat_prompt(&[message], architecture);
    let stops = default_chat_stop_sequences(architecture);
    let text = engine.generate_streaming_with_stops(&prompt, 64, &SamplingConfig::greedy(), stops, |piece| print!("{piece}"))?;
    // An error is returned if the prompt does not fit into the context window.
    println!("\n{} characters generated", text.len());
    Ok(())
}
```

---

## Generation that can be stopped

`InferenceEngine::generate_cancellable` is `generate_streaming_with_stops` with a callback that returns whether to go
on. The callback is called after every generated token and between the steps of the prompt (then with an empty string;
a step is one token, or a chunk of the batched prompt pass, see below), and the result says why the generation ended
(`FinishReason`) and how many tokens it took. A cancelled generation leaves a
usable KV cache. `context_length` and `prompt_token_count` tell in advance whether a prompt fits.
`format_chat_prompt` formats a conversation for the family of the model, and `default_chat_stop_sequences` lists the
sequences that end an answer in that format. The HTTP server
[`quintrit-server`](../quintrit-server/README.md) is built on these.

---

## Prompt processing

Only the logits of the last prompt token are used, so every other token skips the output head. Where the machine has a
batched path, those tokens also go through the layers in chunks (`InferenceEngine::prefill_tokens`): the weights are
read and decoded once for all tokens of a chunk, and everything that depends on the order of floating-point operations
runs per token as before, so the KV cache, the recurrent states and the generated text are bit-identical to feeding
the tokens one by one.

| Where | Chunk | Models |
|---|---|---|
| CPU with AVX-512 VNNI, or AArch64 with the NEON dot product | up to 64 tokens | Models with batched CPU kernels |
| NVIDIA GPU (feature `cuda`) | up to 256 tokens | Models with batched CUDA kernels |
| other CPUs (for example x86-64 with AVX2 only) | one token | – |

`InferenceEngine::batched_prefill` says whether an engine takes the batched path, `prefill_step_len` the chunk length;
the environment variable `QUINTRIT_CPU_BATCH_PREFILL=0` turns the CPU path off. The pass needs buffers for the hidden
states of a chunk, a few tens of megabytes for the larger models.

---

## Kernels

`--kernel` selects the GEMV kernel: `quintrit` (default; AVX2 and NEON, 32-row tiles) or `quintrit_512` (AVX-512,
64-row tiles). Both use velurex encoding (5 trits per byte). See the workspace README, section
[Kernels](../../../docs/kernels.md).

## NVIDIA GPU (cargo feature `cuda`)

With the feature `cuda` (off by default; it needs the CUDA Toolkit 13.x to build and an NVIDIA GPU of compute capability 8.0 or
newer to run) the runtime can run a model on a GPU through the crate `quintrit-cuda`:

```bash
cargo run --release -p quintrit-runtime --features cuda --bin quintrit -- --model model.gguf --device cuda --prompt "What is ternary computing?"
```

```rust,ignore
use quintrit_runtime::{InferenceEngine, SamplingConfig};

# fn main() -> Result<(), String> {
let mut engine = InferenceEngine::load_from_gguf_on_gpu("model.gguf", 0, None)?;   // GPU 0, default context window
let text = engine.generate_streaming("What is ternary computing?", 64, &SamplingConfig::greedy(), |piece| print!("{piece}"))?;
# Ok(())
# }
```

The weights are transcoded into the GPU layout while the file is read, the KV cache lives on the device, and every token is one
replayed CUDA graph. Execution defaults to `GpuMode::Fast` (Flash-Decoding F32 attention and INT8 Tensor-Core `Q2_0`
batched prefill); `InferenceEngine::load_from_gguf_on_gpu_with_mode(..., GpuMode::Exact)` (or `--exact` in the CLI) selects
bit-identical CPU parity. `I2_S` models and block-scaled `Q2_0` models (dense, hybrid Qwen3.5 and the mixture-of-experts model Nemotron-H) are supported (head dimensions 32, 64, 128 and 256, contexts up to 7936 tokens); a model the GPU path cannot run is refused with an error that says why.

The NemoChonk Nano text decoder runs mixed-precision GGUF models with `PTQ1_0` routed experts, including
Ternary Bonsai 3.2. It processes prompts one token at a time. CUDA keeps the quantized projection and expert
weights on the device while the host maintains attention and recurrent state. The 95B Bonsai 3.2 variant needs
about 21.9 GiB of device memory for weights, plus execution buffers.
`quintrit_runtime::gpu::GpuModel` holds the weights and makes independent sessions (`GpuModel::new_session`), each with its own KV
cache. The example `examples/gpu_decode_bench.rs` measures the device time of a token. See
[the GPU guide](../../../docs/guides/gpu.md).

The cargo feature `bitnet-baseline` (off by default) adds two comparison kernels from the crate `quintrit-bitnet`,
`bitnet_mad` (BitNet's planar multiply-add kernel, AVX2 and NEON) and `bitnet_mad_512` (its widening to AVX-512), both
with 4 trits per byte. They exist so that the end-to-end benchmarks can compare the 4-trit encoding with the 5-trit
encoding; the C library and the Python package do not include them. Build with
`cargo build --release -p quintrit-runtime --features bitnet-baseline`.

---

## Modules

- **`config`**: Architecture and hyperparameter detection from GGUF metadata (BitNet b1.58, Falcon3, LLaMA, Qwen2, Qwen3,
  Qwen3.5, Nemotron-H MoE, NemoChonk Nano), including RoPE pairing, partial rotation and YaRN scaling.
- **`hybrid`**: The layers that are not plain attention blocks: Qwen3.5 (Gated DeltaNet linear attention, gated
  attention, Hadamard-folded weights), Nemotron-H (Mamba-2, attention without RoPE, mixture of experts), and
  NemoChonk Nano (Gated DeltaProduct, sparse attention and latent experts). Recurrent state lives in the `KVCache`.
- **`ops`**: High-performance mathematical primitives (RMSNorm, RoPE, Int8 activation quantization, SiLU, Squared ReLU, SwiGLU, FP16 conversions).
- **`kv_cache`**: Contiguous preallocated Key-Value cache storing FP16 projections.
- **`attention`**: Grouped-Query Attention with causal masking and sub-layer normalization.
- **`layer`**: Unified ternary linear layer container dispatching to the 1.60 bpw Velurex tiled GEMV kernels.
- **`model`**: Full transformer forward execution graph.
- **`quant`**: Quantized embedding, output head, and mixed-precision CPU block support (`Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`) and 1D norm/bias promotion to `F32`.
- **`validate`**: Fast preflight compatibility checks (`preflight_check`) validating GGUF architectures, tensor types, tokenizers, and metadata before loading weights.
- **`sampler`**: Autoregressive sampling strategies (greedy argmax, temperature, top-k, nucleus top-p).
- **`tokenizer`**: Byte-level BPE (`gpt2`) and SentencePiece (`llama`) tokenizers loaded directly from GGUF embedded metadata (control tokens such as `<|endoftext|>` keep their ids) or external `tokenizer.json`, and `StreamDecoder`, which decodes generated tokens one at a time without splitting multi-byte UTF-8 characters.
- **`engine`**: High-level engine coordinating model loading, prompt ingestion, autoregressive token streaming, and empirical benchmarking. A generation call reuses the KV cache of the previous call for the tokens the two prompts share, so a chat that re-sends its history computes only the new turn. A generation can be cancelled from its callback.
- **`verbosity`**: The process-wide switch for load-time progress output (`set_verbose`, `is_verbose`, `VerboseScope`); off by default.

---

## CLI Quickstart (`quintrit`)

The command-line tool prints loading progress and the generated text to the console. Run text generation from the command line:

```bash
# Inspect GGUF compatibility without loading weights
cargo run --release -p quintrit-runtime --bin quintrit -- \
  inspect models/BitNet-b1.58-2B-4T.gguf

# Autoregressive text generation
cargo run --release -p quintrit-runtime --bin quintrit -- \
  --model models/BitNet-b1.58-2B-4T.gguf \
  --prompt "What is ternary computing?" \
  --max-tokens 64

# Interactive multi-turn chat session
cargo run --release -p quintrit-runtime --bin quintrit -- \
  --model models/BitNet-b1.58-2B-4T.gguf \
  --chat

# Throughput and latency benchmark pass
cargo run --release -p quintrit-runtime --bin quintrit -- \
  --model models/BitNet-b1.58-2B-4T.gguf \
  --bench \
  --max-tokens 128
```
