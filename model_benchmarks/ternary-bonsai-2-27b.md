# Ternary Bonsai 2 27B

Decode speed of the model `Ternary Bonsai 2 27B` (27B parameters, ternary weights) in the `quintrit` runtime on three CPUs and two NVIDIA GPUs (the model does not fit into the memory of the Raspberry Pi 5).

## The model

| | |
|---|---|
| Source | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) (file `Ternary-Bonsai-2-27B-Q2_0.gguf`) |
| Weight format | `Q2_0` (block of 64 weights) |
| File size | 7,626,008,928 bytes |
| SHA-256 | `4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e` |
| Resident memory of the process | 13.9 GiB (CPU) |

A hybrid architecture with Gated DeltaNet layers; the token embedding and the output head are ternary as well.

## Decode speed on CPUs

Generated tokens per second for the standard prompt (`What is ternary computing?` in the chat template of the model, 18 prompt tokens), 256 greedy tokens. The column "Spread" gives the slowest and the fastest of the measured runs. Only the highest thread count of each machine was measured, so there is no scaling figure.

| Machine | Instruction set and kernel | Threads | Tokens/s (median) | Spread | Runs |
|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 1 | 3.50 | 3.36 to 3.54 | 100 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 2 | 5.76 | 5.75 to 5.79 | 82 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 4 | 5.83 | 5.81 to 5.83 | 42 % | 5 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 1 | 1.74 | 1.73 to 1.74 | 100 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 2 | 3.59 | 3.59 to 3.59 | 103 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 4 | 6.59 | 6.59 to 6.60 | 95 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 8 | 8.19 | 8.14 to 8.19 | 59 % | 5 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 8 | 3.01 | 3.00 to 3.01 | 5 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 8 | 1.36 | 1.36 to 1.36 | 5 |

## Decode speed on GPUs

The GPU results on this page, including the long-prompt figures, were measured in the default `Fast` mode.

Generated tokens per second for the same prompt (greedy sampling and the copy of the logits to the host included, the prompt pass not included), 256 greedy tokens, context of 4096 tokens. The RTX 4060 Ti is a rented card in a container on a shared host; the RTX 3070 is in the desktop machine that also holds the i7-7700.

| GPU | Tokens/s (median) | Spread | Runs | Device memory at peak |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GiB) | 24.95 | 24.85 to 25.48 | 5 | 6.68 GiB |
| NVIDIA GeForce RTX 4060 Ti (16 GiB) | 31.24 | 31.18 to 31.33 | 5 | 6.64 GiB |

## Long prompt

The long prompt has 526 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product (here the EPYC 9V45 and the Neoverse-N2), and one token at a time on other CPUs (here the i7-7700, AVX2). It computes the output head only for the last prompt token. The time to first token is measured from the start of the prompt pass to the logits of the last prompt token; tokenization is not part of it.

| Machine | Threads | Tokens/s, standard prompt | Tokens/s, long prompt | Time to first token, long prompt |
|---|---|---|---|---|
| EPYC 9V45 | 4 | 5.83 | 5.58 | 61.19 s |
| Xeon Dunlow | 8 | 8.19 | 8.02 | 23.28 s |
| Neoverse-N2 | 8 | 3.01 | 2.97 | 80.2 s |
| i7-7700 | 8 | 1.36 | 1.35 | 371.6 s |
| RTX 3070 | GPU | 24.95 | 24.79 | 1.15 s |
| RTX 4060 Ti | GPU | 31.24 | 31.02 | 1.09 s |

## Measurement conditions

- Greedy decoding (`--bench` is greedy and does not stop at the end-of-sequence token), exactly 256 generated tokens, one warm-up run and 5 measured runs (on a CPU 3 for the thread counts below the maximum and for the long prompt) inside one process; the tables show the median.
- Tokens per second count the generated tokens only. The prompt pass is reported as the time to first token.
- Every configuration (model, thread count, prompt) runs in its own freshly started process, and the configurations run one after another, not interleaved. All machines run Linux. The EPYC and Neoverse-N2 machines are virtual machines and the RTX 4060 Ti is a rented container, all on shared hosts; the RTX 3070 and the i7-7700 belong to one desktop machine. The decode speed of the EPYC virtual machine differed by up to about 10 % between sessions.

| Machine | CPU | Kernel | libc | Rust compiler | `RUSTFLAGS` |
|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AMD EPYC 9V45 96-Core Processor | Linux 7.0.0-1020-azure | 2.39 | rustc 1.99.1 | `-C target-cpu=znver4` |
| Intel Xeon Dunlow (8 cores) | Intel Xeon Dunlow | Linux 7.0.0-43-generic | 2.43 | rustc 1.100.1 | `-C target-cpu=native` |
| Azure Neoverse-N2 (8 cores) | Neoverse-N2 | Linux 7.0.0-1020-azure | 2.39 | rustc 1.99.1 | `-C target-cpu=neoverse-n2` |
| Intel Core i7-7700 (4 cores, 8 threads) | Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz | Linux 6.12.115+deb13.1-amd64 | 2.41 | rustc 1.99.1 | `-C target-cpu=x86-64-v3` |

The CPU results were measured with an earlier version; both GPU results were measured with the same later version in `Fast` mode. The RTX 4060 Ti was measured on a Ryzen 7 3700X host (Linux 5.15.0-204, glibc 2.39, CUDA 13.4, driver 595.99.02); the RTX 3070 used CUDA 13.4 and driver 620.70.06. The CPU binaries were built with the `RUSTFLAGS` of the table above; in an earlier comparison a build without them reached 90 % to 104 % of the decode speed on the machines where both were measured.

The prompts are in [`prompts/`](./prompts/standard.txt) next to this page.

## Reproduce

Build the command-line tool in the `rust` directory of this repository. The CPU figures above were measured with the `RUSTFLAGS` shown for each machine in the table of the measurement conditions (for example `-C target-cpu=znver4` on the EPYC 9V45); use the value for your CPU or `-C target-cpu=native`. A GPU needs the feature `cuda` and the CUDA Toolkit.

```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo build --release -p quintrit-runtime --bin quintrit   # add --features cuda for a GPU

# standard prompt (1 warm-up run, then 5 measured runs in one process); use the thread count of the table for your machine
./target/release/quintrit --model path/to/Ternary-Bonsai-2-27B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 5 --threads 4

# long prompt (3 measured runs on a CPU, 5 on a GPU)
./target/release/quintrit --model path/to/Ternary-Bonsai-2-27B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/long.txt --max-tokens 256 --warmup 1 --repeat 3 --threads 4
```

The block-scaled kernel of the machine is chosen automatically; for a GPU replace `--threads N` with `--device cuda`. The last line of the output starts with `QUINTRIT_BENCH_JSON` and holds every run, the median, minimum and maximum, the kernel and the thread count.
