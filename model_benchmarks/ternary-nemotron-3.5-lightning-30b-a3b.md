# Ternary Nemotron 3.5 Lightning

Decode speed of the model `Ternary Nemotron 3.5 Lightning` (30B, 3B active parameters, ternary weights) in the `quintrit` runtime on three CPUs and two NVIDIA GPUs (the model does not fit into the memory of the Raspberry Pi 5).

![Tokens per second against the number of threads](./scaling_Ternary-Nemotron-3.5-Lightning-30B-A3B.svg)

## The model

| | |
|---|---|
| Source | [boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF) (file `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf`) |
| Weight format | `Q2_0` (block of 64 weights) |
| File size | 9,472,656,320 bytes |
| SHA-256 | `38854de649212dc2761006b75afbc41412e7531f763c3ff965bd31f969bb14f3` |
| Resident memory of the process | 14.7 GiB (CPU) |

The file is a community repack of a release that was published only for MLX. The model combines Mamba-2 layers, attention layers and a mixture of experts.

## Decode speed on CPUs

Generated tokens per second for the standard prompt (`What is ternary computing?` in the chat template of the model, 20 prompt tokens), 256 greedy tokens. The column "Spread" gives the slowest and the fastest of the measured runs, "Scaling" the speed divided by the thread count times the speed with one thread.

| Machine | Instruction set and kernel | Threads | Tokens/s (median) | Spread | Scaling | Runs |
|---|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 1 | 20.04 | 20.04 to 20.06 | 100 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 2 | 27.58 | 27.39 to 27.95 | 69 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, block-scaled kernel | 4 | 28.59 | 28.52 to 28.62 | 36 % | 5 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 1 | 11.72 | 11.26 to 11.83 | 100 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 2 | 21.05 | 20.61 to 21.66 | 90 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 4 | 33.10 | 33.10 to 33.11 | 71 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, block-scaled kernel | 8 | 38.40 | 38.36 to 38.41 | 41 % | 5 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 1 | 4.07 | 4.07 to 4.07 | 100 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 2 | 7.42 | 7.41 to 7.42 | 91 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 4 | 12.57 | 12.56 to 12.66 | 77 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, block-scaled kernel | 8 | 19.48 | 19.44 to 19.49 | 60 % | 5 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 1 | 2.52 | 2.52 to 2.52 | 100 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 2 | 4.40 | 4.40 to 4.42 | 87 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 4 | 7.30 | 7.29 to 7.30 | 72 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, block-scaled kernel | 8 | 8.25 | 8.25 to 8.26 | 41 % | 5 |

## Decode speed on GPUs

The GPU results on this page, including the long-prompt figures, were measured in the default `Fast` mode.

Generated tokens per second for the same prompt (greedy sampling and the copy of the logits to the host included, the prompt pass not included), 256 greedy tokens, context of 4096 tokens. The RTX 4060 Ti is a rented card in a container on a shared host; the RTX 3070 is in the desktop machine that also holds the i7-7700.

| GPU | Tokens/s (median) | Spread | Runs | Device memory at peak |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GiB) | 159.06 | 158.72 to 159.60 | 5 | 7.58 GiB |
| NVIDIA GeForce RTX 4060 Ti (16 GiB) | 155.89 | 155.85 to 155.90 | 5 | 7.55 GiB |

## Long prompt

The long prompt has 525 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product (here the EPYC 9V45 and the Neoverse-N2), and one token at a time on other CPUs (here the i7-7700, AVX2). It computes the output head only for the last prompt token. The time to first token is measured from the start of the prompt pass to the logits of the last prompt token; tokenization is not part of it.

| Machine | Threads | Tokens/s, standard prompt | Tokens/s, long prompt | Time to first token, long prompt |
|---|---|---|---|---|
| EPYC 9V45 | 4 | 28.59 | 27.89 | 9.19 s |
| Xeon Dunlow | 8 | 38.40 | 37.88 | 4.07 s |
| Neoverse-N2 | 8 | 19.48 | 18.92 | 12.0 s |
| i7-7700 | 8 | 8.25 | 7.98 | 51.8 s |
| RTX 3070 | GPU | 159.06 | 158.98 | 192 ms |
| RTX 4060 Ti | GPU | 155.89 | 155.29 | 192 ms |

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
./target/release/quintrit --model path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 5 --threads 4

# long prompt (3 measured runs on a CPU, 5 on a GPU)
./target/release/quintrit --model path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/long.txt --max-tokens 256 --warmup 1 --repeat 3 --threads 4

# thread scaling: standard prompt, 3 measured runs per thread count (up to the number of hardware threads of the machine)
for t in 1 2 4 8; do
  ./target/release/quintrit --model path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf --bench --json --chat-template \
      --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 3 --threads $t
done
```

The block-scaled kernel of the machine is chosen automatically; for a GPU replace `--threads N` with `--device cuda`. The last line of the output starts with `QUINTRIT_BENCH_JSON` and holds every run, the median, minimum and maximum, the kernel and the thread count.
