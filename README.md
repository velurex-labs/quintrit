# Quintrit

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%7C%20AVX--512%20%7C%20NEON-brightgreen.svg)](docs/kernels.md)
[![Encoding](https://img.shields.io/badge/weights-1.60%20bits-blueviolet.svg)](docs/how-it-works.md)

**Run ternary (1.58-bit) language models fast on ordinary CPUs.** One small program for the command line, and libraries
for Python, C, C++ and Rust. From a Raspberry Pi and RISC-V boards to a server, no GPU needed.

> **RISC-V highlight (SpacemiT K3):** On the same SpacemiT K3 Pico-ITX (8 A100 cores, RVV 1.0 + IME2), Quintrit decodes the **ternary (1.58-bit) Qwen3-4B model (`Ternary-Bonsai-4B-Q2_0.gguf`) at 21.96 tok/s**, compared to **10.38 tok/s** for **4-bit `Qwen3-4B-Q4_0.gguf` in SpacemiT `llama.cpp` v0.2.4** (or 5.29–5.45 tok/s when `llama.cpp` is restricted to the A100 cores only). This compares different weight precisions (1.58-bit vs. 4-bit) on the same hardware; details and measurement conditions are in [`model_benchmarks/ternary-bonsai-4b.md`](model_benchmarks/ternary-bonsai-4b.md#decode-speed-on-risc-v-spacemit-k3).

`LLM Inference` &bull; `Ternary Computing` &bull; `1.58-bit Weights` &bull; `SIMD Kernels` &bull; `GGUF` &bull; `Rust / C++ / Python / CUDA`

## Try it

No Rust, no compiler, no Python: download the program and a small model, and ask a question.

```bash
# Linux x86-64 (ARM64 and Windows: see examples/cli)
curl -L https://github.com/velurex-labs/quintrit/releases/latest/download/quintrit-linux-x86_64.tar.gz | tar xz
curl -L -o model.gguf https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/resolve/main/Ternary-Bonsai-1.7B-Q2_0.gguf

./quintrit-linux-x86_64/quintrit --model model.gguf --prompt "What is ternary computing?" --chat-template --max-tokens 100
```

The same program also chats (`--chat`), measures the speed of your machine (`--bench`), and checks whether a GGUF file is
supported before loading its weights (`inspect` / `--check`). The step-by-step walkthrough
for Linux, ARM and Windows is in [`examples/cli/`](examples/cli/README.md). From release 0.3.0 on the same archive
holds `quintrit-server`, an [HTTP server with an OpenAI-compatible API](docs/guides/server.md).

## Why Quintrit

- **Built for ordinary CPUs.** Quintrit targets conventional desktop, server and edge CPUs, where generating a token is
  limited by how fast memory delivers the weights, not by arithmetic: the cores keep up with the data. So the layout
  matters. Weights take 1.60 bits each instead of 2.00, which means up to 20 % less memory traffic per token. (On a
  single slow core the arithmetic can become the limit; the [benchmarks](docs/benchmarks.md) show where.) Kernels for
  AVX2, AVX-512 and ARM NEON are chosen when the program starts. [How it works](docs/how-it-works.md)
- **Reads the models you already have.** Standard GGUF files (`I2_S`, `TQ1_0`, `TQ2_0`, `Q2_0`) are loaded directly:
  BitNet b1.58, Falcon3 and Falcon-E, Llama 3 1.58, Qwen2, Qwen3-based Ternary Bonsai and Nemotron-H
  ([compatibility matrix](docs/gguf-compatibility.md)).
- **Exact on CPU, dual-mode on GPU.** On the CPU, results across AVX2, AVX-512, NEON and the portable kernel are
  bit-identical on the same operating system and match the reference implementations token for token. On an NVIDIA GPU,
  execution defaults to fast mode (`Fast`: Flash-Decoding F32 attention and INT8 Tensor-Core `Q2_0` prefill) for maximum
  throughput while preserving model quality, and offers opt-in `--exact` (`Exact`) mode for bit-identical CPU parity
  ([details](docs/kernels.md#reproducible-text)).
- **Easy to embed.** One engine with a command-line tool, a Python package, a C library with a C++ wrapper, and Rust
  crates. An optional NVIDIA GPU backend shares the same API with `--exact` parity verification.

## Use it in your code

Python (`pip install quintrit`):

```python
import quintrit

model = quintrit.Model.load("model.gguf")
print(model.chat([{"role": "user", "content": "What is ternary computing?"}], max_tokens=64))
```

C++ (header `quintrit.hpp` and the library from the `quintrit-c-<platform>` archive of a release; how to compile and
link it, also from C, with CMake, pkg-config or make: [C and C++ guide](docs/guides/c-cpp.md)):

```cpp
#include <iostream>
#include "quintrit.hpp"

int main() {
    quintrit::Model model("model.gguf");
    quintrit::Session session = model.create_session();
    quintrit::GenerateOptions options;
    options.max_tokens = 64;
    session.generate(model.format_chat({{"user", "What is ternary computing?"}}), options,
                     [](const char* text, std::size_t len) { std::cout.write(text, len); return true; });
}
```

Rust (crate `quintrit-runtime`):

```rust
use quintrit_runtime::{InferenceEngine, SamplingConfig, TernaryKernelType};

let mut engine = InferenceEngine::load_from_gguf("model.gguf", 4, Some(TernaryKernelType::QuintritLut))?;
engine.generate_streaming("Ternary computing is", 64, &SamplingConfig::greedy(), |piece| print!("{piece}"))?;
```

Guides: [Python](docs/guides/python.md), [C and C++](docs/guides/c-cpp.md), [Rust](docs/guides/rust.md),
[command line](docs/guides/cli.md), [HTTP server with an OpenAI-compatible API](docs/guides/server.md). Runnable
programs are in [`examples/`](examples/README.md).

## What runs, and how fast

Generated tokens per second on the CPU (median of 5 runs, 256 greedy tokens, all hardware threads), measured with the
`--bench` command above:

| Model | Core i7-7700<br>AVX2 | EPYC 9V45<br>AVX-512 | Raspberry Pi 5<br>NEON |
|---|---:|---:|---:|
| [Falcon-E 1B](model_benchmarks/falcon-e-1b-instruct.md) | 46.5 | 81.5 | 20.4 |
| [BitNet b1.58 2B4T](model_benchmarks/bitnet-b1.58-2b-4t.md) | 22.5 | 37.9 | 9.5 |
| [Falcon3 1.58bit 10B](model_benchmarks/falcon3-10b-instruct-1.58bit.md) | 9.0 | 15.1 | 3.6 |

Seventeen models on four CPUs and two NVIDIA GPUs, with the thread scaling and the measurement conditions of each
number, are in [`model_benchmarks/`](model_benchmarks/README.md).

| Platform | Program and C library | Python package |
|---|---|---|
| Linux x86-64 (AVX2, AVX-512) | yes | yes |
| Linux ARM64 (NEON; tested on Raspberry Pi 5 and Neoverse-N2) | yes | yes |
| Linux RISC-V 64 (RVV 1.0) | build from source; tested on SpacemiT K3 hardware (RVV 1.0 + IME2) and verified in QEMU | build from source; not tested yet |
| Windows x86-64 | yes | yes |
| macOS (Apple silicon, Intel) | build from source; not tested yet | not tested yet |
| NVIDIA GPU (compute capability 8.0 or newer) | build from source with the CUDA toolkit ([guide](docs/guides/gpu.md)) | build from source |

Good to know:

- Quintrit runs ternary models. It does not run ordinary 4-bit or 8-bit models.
- A prompt goes through the model in chunks on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the ARM NEON dot
  product. On other CPUs (for example x86-64 with AVX2 only) it is processed one token at a time, so a very long prompt
  takes a while there before the first word appears.
- Models are not part of this repository; take them from their publishers and read their terms.

## Documentation

| Document | Content |
|---|---|
| [`docs/how-it-works.md`](docs/how-it-works.md) | Why ternary models are limited by memory, and how five weights fit into one byte |
| [`docs/guides/`](docs/guides/) | Guides for the command-line tool, the HTTP server, Python, C and C++, Rust, and the GPU |
| [`examples/`](examples/README.md) | Runnable programs, starting with the one that needs no installation |
| [`model_benchmarks/`](model_benchmarks/README.md) | Decode speed of 17 models on four CPUs and two GPUs |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Kernel comparisons, memory ceilings and how to reproduce the measurements |
| [`docs/velurex-encoding.md`](docs/velurex-encoding.md) | The exact definition of the encoding |
| [`docs/architecture.md`](docs/architecture.md), [`docs/kernels.md`](docs/kernels.md), [`docs/simd-decode.md`](docs/simd-decode.md) | Crates, kernels and the instruction sequences |
| [`docs/gguf-compatibility.md`](docs/gguf-compatibility.md) | Supported GGUF architectures, tensor types, tokenizers and preflight checks |

To build from source (Rust 1.98 or newer): `cd rust && cargo test --workspace` runs the tests, which need no model and no
network, and `cargo build --release -p quintrit-runtime --bin quintrit` builds the program.

## Roadmap

Planned, in no particular order:

- macOS and Apple silicon: tests, wheels, program archives and benchmarks.
- A pre-tiled weight format with direct memory mapping, so that a model loads without conversion.
- RISC-V (RVV 1.0): expand benchmarks beyond the sample 4B model measured on SpacemiT K3 hardware (`Ternary Bonsai 4B`), plus prebuilt archives and Python wheels.
- Further GPU backends (Vulkan, Metal, AMD ROCm).
- Energy per generated token on edge devices.
- Hardware-level implementations (FPGA prototypes, ASIC designs) that use the division-free decoding.

## Contributing, Citation & License

- **Contributing:** Guidelines for reporting issues, contributing code, and running tests are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **Conduct and security:** Participation follows the [`Code of Conduct`](CODE_OF_CONDUCT.md); report a vulnerability as described in [`SECURITY.md`](SECURITY.md), not in a public issue.
- **License:** Quintrit is licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for details.
- **Citation:** If you use Quintrit or the velurex encoding in your research or project, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).
- **Maintainer and contact:** Quintrit is developed by Lukáš Velecký under the name Velurex Labs. Contact: <quintrit@velurex-labs.com>.
