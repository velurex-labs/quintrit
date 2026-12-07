# Documentation

| Document | Content |
|---|---|
| [`velurex-encoding.md`](velurex-encoding.md) | The encoding: definition, why the radix 28 allows a division-free decoder, comparison with other ternary formats, citation |
| [`simd-decode.md`](simd-decode.md) | How AVX2, AVX-512 and NEON decode a weight byte into table indices: instruction sequences, data-flow diagrams and the bit tricks behind them |
| [`architecture.md`](architecture.md) | The crates, the path from a GGUF file to the first token, the tile layout |
| [`gguf-compatibility.md`](gguf-compatibility.md) | Supported GGUF architectures, tensor types, tokenizers, metadata rules and preflight checks |
| [`kernels.md`](kernels.md) | The kernels, their exactness and the instruction sets, and the GPU kernels |
| [`benchmarks.md`](benchmarks.md) | Kernel comparison with BitNet on four machines, the memory ceilings, decoding on two NVIDIA GPUs, how to run the benchmarks |

## Guides

| Guide | For |
|---|---|
| [`guides/rust.md`](guides/rust.md) | Rust programs: kernels, GGUF files, the engine |
| [`guides/c-cpp.md`](guides/c-cpp.md) | C and C++ programs: the C ABI and the C++ wrapper; the prebuilt library with make, CMake or pkg-config, or a build from source |
| [`guides/python.md`](guides/python.md) | Python programs: the `quintrit` package |
| [`guides/cli.md`](guides/cli.md) | The `quintrit` command-line tool |
| [`guides/server.md`](guides/server.md) | The HTTP server `quintrit-server`, its OpenAI-compatible API and how to connect clients |
| [`guides/gpu.md`](guides/gpu.md) | Running on an NVIDIA GPU: requirements, build, and use from Rust, C, C++ and Python |

Runnable programs for each language are in [`../examples/`](../examples/README.md). The reference of each package is the
README of its crate in [`../rust/crates/`](../rust/crates/).
