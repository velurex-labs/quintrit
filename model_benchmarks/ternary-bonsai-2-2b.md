# Ternary Bonsai 2 2B

Decode speed of the model `Ternary Bonsai 2 2B` (2B parameters, ternary weights) in the `quintrit` runtime on four CPUs and two NVIDIA GPUs.

![Tokens per second against the number of threads](./scaling_Ternary-Bonsai-2-2B.svg)

## The model

| | |
|---|---|
| Source | [prism-ml/Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) (file `Ternary-Bonsai-2-2B-Q2_0.gguf`) |
| Weight format | `Q2_0` (block of 64 weights) |
| File size | 546,689,504 bytes |
| SHA-256 | `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650` |
| Resident memory of the process | 1.2 GiB (CPU) |

A hybrid architecture with Gated DeltaNet layers; the token embedding and the output head are ternary as well.

## Decode speed on CPUs

Generated tokens per second for the standard prompt (`What is ternary computing?` in the chat template of the model, 18 prompt tokens), 256 greedy tokens. The column "Spread" gives the slowest and the fastest of the measured runs, "Scaling" the speed divided by the thread count times the speed with one thread.

| Machine | Instruction set and kernel | Threads | Tokens/s (median) | Spread | Scaling | Runs |
|---|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 1 | 40.34 | 34.72 to 40.76 | 100 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 2 | 61.59 | 61.54 to 61.60 | 76 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 4 | 60.41 | 60.18 to 60.54 | 37 % | 5 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 1 | 21.17 | 21.11 to 22.59 | 100 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 2 | 44.09 | 44.06 to 44.42 | 104 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 4 | 72.58 | 72.31 to 72.72 | 86 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 8 | 83.05 | 82.87 to 83.55 | 49 % | 5 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 1 | 6.76 | 6.76 to 6.76 | 100 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 2 | 12.17 | 12.17 to 12.17 | 90 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 4 | 20.72 | 20.71 to 20.73 | 77 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 8 | 28.41 | 28.35 to 28.47 | 53 % | 5 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 1 | 5.07 | 5.06 to 5.07 | 100 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 2 | 8.49 | 8.48 to 8.64 | 84 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 4 | 13.72 | 13.67 to 13.84 | 68 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 8 | 15.02 | 14.99 to 15.03 | 37 % | 5 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, block-scaled kernel | 1 | 4.37 | 4.36 to 4.37 | 100 % | 3 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, block-scaled kernel | 2 | 8.07 | 8.06 to 8.08 | 92 % | 3 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, block-scaled kernel | 4 | 12.10 | 12.02 to 12.13 | 69 % | 5 |

## Decode speed on GPUs

The GPU results on this page, including the long-prompt figures, were measured in the default `Fast` mode.

Generated tokens per second for the same prompt (greedy sampling and the copy of the logits to the host included, the prompt pass not included), 256 greedy tokens, context of 4096 tokens. The RTX 4060 Ti is a rented card in a container on a shared host; the RTX 3070 is in the desktop machine that also holds the i7-7700.

| GPU | Tokens/s (median) | Spread | Runs | Device memory at peak |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GiB) | 276.81 | 276.65 to 278.33 | 5 | 0.84 GiB |
| NVIDIA GeForce RTX 4060 Ti (16 GiB) | 283.21 | 283.04 to 283.36 | 5 | 0.81 GiB |

## Long prompt

The long prompt has 526 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product (here the EPYC 9V45, the Neoverse-N2 and the Raspberry Pi 5), and one token at a time on other CPUs (here the i7-7700, AVX2). It computes the output head only for the last prompt token. The time to first token is measured from the start of the prompt pass to the logits of the last prompt token; tokenization is not part of it.

| Machine | Threads | Tokens/s, standard prompt | Tokens/s, long prompt | Time to first token, long prompt |
|---|---|---|---|---|
| EPYC 9V45 | 4 | 60.41 | 58.10 | 3.99 s |
| Xeon Dunlow | 8 | 83.05 | 82.78 | 1.38 s |
| Neoverse-N2 | 8 | 28.41 | 27.91 | 5.11 s |
| i7-7700 | 8 | 15.02 | 14.86 | 28.6 s |
| Raspberry Pi 5 | 4 | 12.10 | 11.92 | 14.3 s |
| RTX 3070 | GPU | 276.81 | 275.05 | 99 ms |
| RTX 4060 Ti | GPU | 283.21 | 281.66 | 84 ms |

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
./target/release/quintrit --model path/to/Ternary-Bonsai-2-2B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 5 --threads 4

# long prompt (3 measured runs on a CPU, 5 on a GPU)
./target/release/quintrit --model path/to/Ternary-Bonsai-2-2B-Q2_0.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/long.txt --max-tokens 256 --warmup 1 --repeat 3 --threads 4

# thread scaling: standard prompt, 3 measured runs per thread count (up to the number of hardware threads of the machine)
for t in 1 2 4 8; do
  ./target/release/quintrit --model path/to/Ternary-Bonsai-2-2B-Q2_0.gguf --bench --json --chat-template \
      --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 3 --threads $t
done
```

The block-scaled kernel of the machine is chosen automatically; for a GPU replace `--threads N` with `--device cuda`. The last line of the output starts with `QUINTRIT_BENCH_JSON` and holds every run, the median, minimum and maximum, the kernel and the thread count.
