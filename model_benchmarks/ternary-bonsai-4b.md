# Ternary Bonsai 4B

Decode speed of the model `Ternary Bonsai 4B` (4B parameters, ternary weights) in the `quintrit` runtime on four CPUs and two NVIDIA GPUs.

## The model

| | |
|---|---|
| Source | [prism-ml/Ternary-Bonsai-4B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-4B-gguf) (file `Ternary-Bonsai-4B-Q2_0.gguf`) |
| Weight format | `Q2_0` (block of 128 weights) |
| File size | 1,074,969,344 bytes |
| SHA-256 | `4e0bf8b737b0431552f8c2c97695ab7c0cb214c94bcdeb4f5f267e67ddf28b8b` |
| Resident memory of the process | 2.2 GiB (CPU) |

## Decode speed on CPUs

Generated tokens per second for the standard prompt (`What is ternary computing?` in the chat template of the model, 18 prompt tokens), 256 greedy tokens. The column "Spread" gives the slowest and the fastest of the measured runs. Only the highest thread count of each machine was measured, so there is no scaling figure.

| Machine | Instruction set and kernel | Threads | Tokens/s (median) | Spread | Runs |
|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 1 | 19.26 | 19.15 to 19.65 | 100 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 2 | 31.37 | 31.35 to 31.50 | 81 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 4 | 35.53 | 35.42 to 35.58 | 46 % | 5 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 1 | 10.72 | 10.36 to 10.75 | 100 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 2 | 22.01 | 21.70 to 22.43 | 103 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 4 | 41.68 | 41.65 to 41.75 | 97 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 8 | 52.43 | 52.29 to 52.50 | 61 % | 5 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 8 | 18.64 | 18.56 to 18.64 | 5 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 8 | 9.23 | 9.21 to 9.25 | 5 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, block-scaled kernel | 4 | 6.64 | 6.63 to 6.67 | 5 |

## Decode speed on GPUs

The GPU results on this page, including the long-prompt figures, were measured in the default `Fast` mode.

Generated tokens per second for the same prompt (greedy sampling and the copy of the logits to the host included, the prompt pass not included), 256 greedy tokens, context of 4096 tokens. The RTX 4060 Ti is a rented card in a container on a shared host; the RTX 3070 is in the desktop machine that also holds the i7-7700.

| GPU | Tokens/s (median) | Spread | Runs | Device memory at peak |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GiB) | 165.68 | 164.76 to 166.70 | 5 | 1.85 GiB |
| NVIDIA GeForce RTX 4060 Ti (16 GiB) | 174.70 | 174.38 to 174.79 | 5 | 1.81 GiB |

## Decode speed on RISC-V (SpacemiT K3)

Measured on real RISC-V hardware: a **SpacemiT K3 Pico-ITX** (Linux `6.18.3-generic`, 32 GiB RAM, Bianbu 4.0.3) using its 8 A100 cores (CPUs 8–15, RVV 1.0 with `vlen=128` and IME2). BitNet is not included on this platform because it does not run on RISC-V.

| Runtime & model | Format & size | Execution placement | Tokens/s (median) | Runs |
|---|---|---|---|---|
| Quintrit (`QUINTRIT_IME2_2BIT=1`, compact `K128` IME2) — `Ternary-Bonsai-4B-Q2_0.gguf` | Ternary 1.58-bit `Q2_0` (1.07 GB) | 8 A100 cores (zero X100) | **21.96** | 21.96, 21.99, 21.96 (128 greedy tokens) |
| SpacemiT `llama.cpp` v0.2.4 (`build_commit` `8cecd3d24`) — `Qwen3-4B-Q4_0.gguf` | 4-bit `Q4_0` (2.38 GB) | Main thread on X100 + 8 A100 workers (`release-all.json`) | 10.38 | 10.37, 10.38, 10.40 (TG128) |
| SpacemiT `llama.cpp` v0.2.4 (`build_commit` `8cecd3d24`) — `Qwen3-4B-Q4_0.gguf` | 4-bit `Q4_0` (2.38 GB) | A100-only (`AllowedCPUs=8-15`, 8 workers) | 5.29–5.45 | barrier contention on A100 |

- **What is compared:** this compares the **ternary (1.58-bit) Qwen3-based 4B model (`Ternary-Bonsai-4B-Q2_0.gguf`) in Quintrit** against the **4-bit `Qwen3-4B-Q4_0.gguf` in SpacemiT `llama.cpp` v0.2.4** on the same K3 hardware. It is not an apples-to-apples comparison of the same weight precision.
- **Additional K3 metrics (Quintrit):** TTFT `265.49 ms` (prompt pass), `21.62 GB/s` effective bandwidth; quality verified against the exact CPU path over 110 teacher-forcing steps (`mean_KL=1.698e-4`, `min_cos=0.999938`, `top1=100.00%`, `top5=4.95/5`, `dPPL=0.2730%`).
- **Additional K3 metrics (`llama.cpp` v0.2.4):** PP128 `216.21 tok/s` (`220.78, 206.72, 221.12`). `Qwen3-4B-Q4_0.gguf` SHA-256: `92f4a83cdfe691b216a949f915e47f35f0ed85b833aa03490c719160ac5cdf7a`.

## Long prompt

The long prompt has 523 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product (here the EPYC 9V45, the Neoverse-N2 and the Raspberry Pi 5), and one token at a time on other CPUs (here the i7-7700, AVX2). It computes the output head only for the last prompt token. The time to first token is measured from the start of the prompt pass to the logits of the last prompt token; tokenization is not part of it.

| Machine | Threads | Tokens/s, standard prompt | Tokens/s, long prompt | Time to first token, long prompt |
|---|---|---|---|---|
| EPYC 9V45 | 4 | 35.53 | 29.63 | 9.91 s |
| Xeon Dunlow | 8 | 52.43 | 45.00 | 3.18 s |
| Neoverse-N2 | 8 | 18.64 | 16.18 | 12.8 s |
| i7-7700 | 8 | 9.23 | 7.73 | 54.2 s |
| Raspberry Pi 5 | 4 | 6.64 | 4.97 | 39.9 s |
| RTX 3070 | GPU | 165.68 | 158.61 | 179 ms |
| RTX 4060 Ti | GPU | 174.70 | 166.30 | 173 ms |

## Measurement conditions

- Greedy decoding (`--bench` is greedy and does not stop at the end-of-sequence token), exactly 256 generated tokens, one warm-up run and 5 measured runs (on a CPU 3 for the thread counts below the maximum and for the long prompt) inside one process; the tables show the median.
- Tokens per second count the generated tokens only. The prompt pass is reported as the time to first token.
- Every configuration (model, thread count, prompt) runs in its own freshly started process, and the configurations run one after another, not interleaved. All machines run Linux. The EPYC and Neoverse-N2 machines are virtual machines and the RTX 4060 Ti is a rented container, all on shared hosts; the RTX 3070 and the i7-7700 belong to one desktop machine. The decode speed of the EPYC virtual machine differed by up to about 10 % between sessions. On the Raspberry Pi 5 the throttling flags of the firmware were clear before and after every run.

| Machine | CPU | Kernel | libc | Rust compiler | `RUSTFLAGS` |
|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AMD EPYC 9V45 96-Core Processor | Linux 7.0.0-1020-azure | 2.39 | rustc 1.99.1 | `-C target-cpu=znver4` |
| Intel Xeon Dunlow (8 cores) | Intel Xeon Dunlow | Linux 7.0.0-43-generic | 2.43 | rustc 1.100.1 | `-C target-cpu=native` |
| Azure Neoverse-N2 (8 cores) | Neoverse-N2 | Linux 7.0.0-1020-azure | 2.39 | rustc 1.99.1 | `-C target-cpu=neoverse-n2` |
| Intel Core i7-7700 (4 cores, 8 threads) | Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz | Linux 6.12.115+deb13.1-amd64 | 2.41 | rustc 1.99.1 | `-C target-cpu=x86-64-v3` |
| Raspberry Pi 5 (4 Cortex-A76 cores) | Cortex-A76 | Linux 6.18.50+rpt-rpi-2712 | 2.41 | rustc 1.99.1 | `-C target-cpu=cortex-a76` |

The CPU results were measured with an earlier version; both GPU results were measured with the same later version in `Fast` mode. The RTX 4060 Ti was measured on a Ryzen 7 3700X host (Linux 5.15.0-204, glibc 2.39, CUDA 13.4, driver 595.99.02); the RTX 3070 used CUDA 13.4 and driver 620.70.06. The CPU binaries were built with the `RUSTFLAGS` of the table above; in an earlier comparison a build without them reached 90 % to 104 % of the decode speed on the machines where both were measured.

The prompts are in [`prompts/`](./prompts/standard.txt) next to this page.

## Reproduce

Build the command-line tool in the `rust` directory of this repository. The CPU figures above were measured with the `RUSTFLAGS` shown for each machine in the table of the measurement conditions (for example `-C target-cpu=znver4` on the EPYC 9V45); use the value for your CPU or `-C target-cpu=native`. A GPU needs the feature `cuda` and the CUDA Toolkit.

```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo build --release -p quintrit-runtime --bin quintrit   # add --features cuda for a GPU

# standard prompt (1 warm-up run, then 5 measured runs in one process); use the thread count of the table for your machine
./target/release/quintrit --model path/to/Ternary-Bonsai-4B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 5 --threads 4

# long prompt (3 measured runs on a CPU, 5 on a GPU)
./target/release/quintrit --model path/to/Ternary-Bonsai-4B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/long.txt --max-tokens 256 --warmup 1 --repeat 3 --threads 4
```

The block-scaled kernel of the machine is chosen automatically; for a GPU replace `--threads N` with `--device cuda`. The last line of the output starts with `QUINTRIT_BENCH_JSON` and holds every run, the median, minimum and maximum, the kernel and the thread count.
