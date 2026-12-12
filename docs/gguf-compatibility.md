# GGUF Compatibility Matrix

Quintrit validates every GGUF model file before allocating KV caches or decoding weights so unsupported architectures, tensor types, or metadata flags fail explicitly rather than producing silent numeric drift.

You can check any GGUF file in milliseconds (without loading or transcoding weights) with:

```bash
quintrit --check --model path/to/model.gguf
quintrit inspect path/to/model.gguf --json
quintrit inspect --device cuda path/to/model.gguf
```

See the [CLI guide](guides/cli.md) for flag details and the [GPU guide](guides/gpu.md) for CUDA builds.

## Supported Architectures

| `general.architecture` | Decoder Family | Prompt Format | Notes |
|---|---|---|---|
| `bitnet-b1.58`, `bitnet` | Dense Transformer | Falcon/BitNet `<\|begin_of_text\|>` or BitNet chat | ReLU^2 FFN; optional `attn_sub_norm` / `ffn_sub_norm` |
| `llama`, `llama3` | Dense Transformer | LLaMA 3 headers (or `<\|user\|>\n...` when named Falcon3) | SiLU gated FFN; supports optional QK-Norm, sub-norms, and attention biases |
| `falcon3` | Dense Transformer | `<\|user\|>\n...\n<\|assistant\|>\n` | SiLU gated FFN; `rope.freq_base` overrides |
| `qwen2` | Dense Transformer | ChatML (`<\|im_start\|>...<\|im_end\|>`) without `<think>` | SiLU gated FFN; optional `attn_{q,k,v,output}.bias` and QK-Norm |
| `qwen3`, `qwen3_moe` | Dense Transformer | ChatML with `<think>` stop/reasoning support | QK-Norm and per-head normalization |
| `qwen35`, `qwen3_5` | Hybrid Gated DeltaNet + Attention | ChatML (`qwen35`) | Mixed recurrent DeltaNet and full-attention layers; optional PrismML Hadamard transform |
| `nemotron_h_moe`, `nemotron_h` | Hybrid Mamba-2 + Attention + MoE | Nemotron Chat | Mamba-2 blocks, attention blocks, and routed/shared MoE FFN layers |

Feature flags such as **QK-Norm** (`blk.{l}.attn_q_norm.weight`, `blk.{l}.attn_k_norm.weight`), **Sub-LN** (`blk.{l}.attn_sub_norm.weight`, `blk.{l}.ffn_sub_norm.weight`), and **attention biases** (`blk.{l}.attn_{q,k,v,output}.bias`) are detected automatically from the presence of the corresponding tensors rather than assumed from `general.architecture`.

## Supported Tensor Types by Role

### Embeddings and Output Head (`token_embd.weight`, `output.weight`)

| GGML Type | CPU Support | CUDA Support (`--features cuda`) | Alignment Requirement |
|---|---|---|---|
| `F16` | Yes | Yes | Any `hidden_size` (matching attention head rules) |
| `BF16` | Yes | Yes | Any `hidden_size` |
| `Q8_0` | Yes | Yes | `hidden_size % 32 == 0` |
| `Q4_0` | Yes | Yes | `hidden_size % 32 == 0` |
| `Q6_K` | Yes | Yes | `hidden_size % 256 == 0` |
| `Q2_0` | Yes | Yes | `hidden_size % block_size == 0` (`64` or `128`) |
| `I2_S` / `TQ1_0` / `TQ2_0` | `output.weight` only | `output.weight` only (`I2_S`) | 2D matrix; `I2_S` requires `cols % 128 == 0` |

On the CPU, tied output weights (`output.weight` absent) reuse `token_embd.weight`. On the GPU in `Exact` mode (`--exact`), `F16` output heads apply F16-rounded `final_norm`, while `BF16`, `Q2_0`, `Q8_0`, `Q4_0`, and `Q6_K` heads keep F32 `rms_norm` to remain bit-identical to the CPU path (default `Fast` mode evaluates RMSNorm in F32 with `rsqrtf`).

### Dense Transformer Block Projections (`blk.{l}.attn_{q,k,v,output}.weight`, `ffn_{gate,up,down}.weight`)

| GGML Type | CPU Support | CUDA Support | Notes |
|---|---|---|---|
| `I2_S`, `TQ1_0`, `TQ2_0` | Yes (single + batch) | Yes (uniform ternary per-tensor path) | Transcoded in RAM to 1.60 bpw velurex layout |
| `Q2_0` | Yes (single + batch, block size `64` or `128`) | Yes (uniform `Q2_0` block-scaled path) | Block size detected per tensor |
| `Q8_0`, `Q4_0`, `Q6_K`, `BF16`, `F16` | Yes (token-by-token CPU; mixed precision allowed) | Hybrid (`qwen35`/`nemotron_h_moe`) only | Dense quantized projections in standard dense blocks run on CPU only |

### 1D Normalization and Bias Tensors

All 1D norms (`output_norm.weight`, `blk.{l}.attn_norm.weight`, `ffn_norm.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`, `attn_sub_norm.weight`, `ffn_sub_norm.weight`) and optional 1D attention biases (`blk.{l}.attn_{q,k,v,output}.bias`) accept `F32`, `F16`, or `BF16` and are promoted to `F32` on load.

## Tokenizers (`tokenizer.ggml.*`)

- **`tokenizer.ggml.model = "gpt2"`** (Byte-level BPE with `tokenizer.ggml.tokens` and `tokenizer.ggml.merges`):
  Supported `tokenizer.ggml.pre` values:
  `default` (or omitted), `gpt-2`/`gpt2`/`phi-2`/`mpt`/`olmo`/`jais`/`trillion`/`granite-docling`/`modern-bert`, `llama3`/`llama-v3`/`llama-bpe`/`falcon3`/`falcon-h1`/`midm-2.0`/`jina-v5-nano`/`lfm2`, `qwen2`/`deepseek-r1-qwen`/`kormo`/`f2llmv2`/`stablelm2`/`hunyuan`/`solar-open`, `qwen35`, `tekken`/`pixtral`, `gpt-4o`/`gpt4o`, `smollm`/`starcoder`/`refact`/`command-r`/`codeshell`/`exaone`/`minerva-7b`/`mellum2`, `deepseek-llm`, `deepseek-coder`, `deepseek-v3`/`hunyuan-dense`/`joyai-llm`, `falcon`, `falcon_e`, `gemma`/`gemma4`/`granite-embed-multi-311m`.
- **`tokenizer.ggml.model = "llama"`** (SentencePiece):
  Reads `tokenizer.ggml.tokens`, optional `tokenizer.ggml.scores`, optional `tokenizer.ggml.token_type` (`6` = `<0xXX>` byte fallback), `tokenizer.ggml.add_space_prefix` (defaults to `true` for SPM), `tokenizer.ggml.add_bos_token` (defaults to `true`), and `tokenizer.ggml.add_eos_token`.

## Metadata Validation & Multi-Shard Files

- Descriptive keys under `general.*`, `quantize.*`, `tokenizer.chat_template.*`, and single-file `split.*` metadata are accepted without failing validation.
- Multi-shard GGUF files (`split.count > 1`) are explicitly rejected (`llama-gguf-split --merge` into one file first).
- Unknown `<architecture>.*`, `prism.*`, or `tokenizer.*` keys and unimplemented features (grouped expert routing, unequal attention key/value head widths) are rejected to prevent silent misconfiguration.
