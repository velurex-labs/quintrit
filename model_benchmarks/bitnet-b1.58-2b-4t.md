# BitNet b1.58 2B4T

Decode speed of the model `BitNet b1.58 2B4T` (2B parameters, ternary weights) in the `quintrit` runtime on four CPUs and two NVIDIA GPUs.

![Tokens per second against the number of threads](./scaling_bitnet-b1.58-2B-4T.svg)

## The model

| | |
|---|---|
| Source | [microsoft/bitnet-b1.58-2B-4T-gguf](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf) (file `ggml-model-i2_s.gguf`) |
| Weight format | `I2_S` |
| File size | 1,187,801,280 bytes |
| SHA-256 | `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162` |
| Resident memory of the process | 2.2 GiB (CPU) |

## Decode speed on CPUs

Generated tokens per second for the standard prompt (`What is ternary computing?` in the chat template of the model, 13 prompt tokens), 256 greedy tokens. The column "Spread" gives the slowest and the fastest of the measured runs, "Scaling" the speed divided by the thread count times the speed with one thread.

| Machine | Instruction set and kernel | Threads | Tokens/s (median) | Spread | Scaling | Runs |
|---|---|---|---|---|---|---|
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, `quintrit_512` | 1 | 31.18 | 31.17 to 31.24 | 100 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, `quintrit_512` | 2 | 37.23 | 37.10 to 37.28 | 60 % | 3 |
| AMD EPYC 9V45 (2 cores, 4 threads) | AVX-512, `quintrit_512` | 4 | 38.54 | 38.48 to 38.59 | 31 % | 5 |
| Intel Xeon Dunlow (8 cores) | AVX-512, `quintrit_512` | 1 | 21.19 | 20.05 to 21.20 | 100 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, `quintrit_512` | 2 | 30.59 | 30.53 to 31.48 | 72 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, `quintrit_512` | 4 | 43.81 | 43.69 to 43.83 | 52 % | 3 |
| Intel Xeon Dunlow (8 cores) | AVX-512, `quintrit_512` | 8 | 51.90 | 51.84 to 51.99 | 31 % | 5 |
| Azure Neoverse-N2 (8 cores) | NEON, `quintrit` | 1 | 5.55 | 5.55 to 5.55 | 100 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, `quintrit` | 2 | 10.11 | 10.10 to 10.12 | 91 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, `quintrit` | 4 | 18.20 | 18.19 to 18.23 | 82 % | 3 |
| Azure Neoverse-N2 (8 cores) | NEON, `quintrit` | 8 | 27.73 | 27.63 to 27.76 | 62 % | 5 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, `quintrit` | 1 | 11.47 | 11.41 to 11.48 | 100 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, `quintrit` | 2 | 16.95 | 16.87 to 17.06 | 74 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, `quintrit` | 4 | 22.50 | 22.44 to 22.54 | 49 % | 3 |
| Intel Core i7-7700 (4 cores, 8 threads) | AVX2, `quintrit` | 8 | 22.55 | 22.52 to 22.57 | 25 % | 5 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, `quintrit` | 1 | 3.56 | 3.56 to 3.56 | 100 % | 3 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, `quintrit` | 2 | 6.74 | 6.74 to 6.74 | 95 % | 3 |
| Raspberry Pi 5 (4 Cortex-A76 cores) | NEON, `quintrit` | 4 | 9.53 | 9.49 to 9.53 | 67 % | 5 |

## Decode speed on GPUs

The GPU results on this page, including the long-prompt figures, were measured in the default `Fast` mode.

Generated tokens per second for the same prompt (greedy sampling and the copy of the logits to the host included, the prompt pass not included), 256 greedy tokens, context of 4096 tokens. The RTX 4060 Ti is a rented card in a container on a shared host; the RTX 3070 is in the desktop machine that also holds the i7-7700.

| GPU | Tokens/s (median) | Spread | Runs | Device memory at peak |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GiB) | 282.07 | 281.92 to 282.61 | 5 | 1.53 GiB |
| NVIDIA GeForce RTX 4060 Ti (16 GiB) | 219.52 | 219.04 to 219.59 | 5 | 1.49 GiB |

## Long prompt

The long prompt has 526 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product (here the EPYC 9V45, the Neoverse-N2 and the Raspberry Pi 5), and one token at a time on other CPUs (here the i7-7700, AVX2). It computes the output head only for the last prompt token. The time to first token is measured from the start of the prompt pass to the logits of the last prompt token; tokenization is not part of it.

| Machine | Threads | Tokens/s, standard prompt | Tokens/s, long prompt | Time to first token, long prompt |
|---|---|---|---|---|
| EPYC 9V45 | 4 | 38.54 | 34.50 | 2.07 s |
| Xeon Dunlow | 8 | 51.90 | 45.93 | 723 ms |
| Neoverse-N2 | 8 | 27.73 | 23.66 | 2.85 s |
| i7-7700 | 8 | 22.55 | 20.35 | 12.8 s |
| Raspberry Pi 5 | 4 | 9.53 | 8.20 | 8.76 s |
| RTX 3070 | GPU | 282.07 | 272.06 | 63 ms |
| RTX 4060 Ti | GPU | 219.52 | 212.54 | 56 ms |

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
./target/release/quintrit --model path/to/ggml-model-i2_s.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 5 --threads 4

# long prompt (3 measured runs on a CPU, 5 on a GPU)
./target/release/quintrit --model path/to/ggml-model-i2_s.gguf --bench --json --chat-template \
    --prompt-file ../model_benchmarks/prompts/long.txt --max-tokens 256 --warmup 1 --repeat 3 --threads 4

# thread scaling: standard prompt, 3 measured runs per thread count (up to the number of hardware threads of the machine)
for t in 1 2 4 8; do
  ./target/release/quintrit --model path/to/ggml-model-i2_s.gguf --bench --json --chat-template \
      --prompt-file ../model_benchmarks/prompts/standard.txt --max-tokens 256 --warmup 1 --repeat 3 --threads $t
done
```

For the AVX-512 figures add `--kernel quintrit_512`; for a GPU replace `--threads N` with `--device cuda`. The last line of the output starts with `QUINTRIT_BENCH_JSON` and holds every run, the median, minimum and maximum, the kernel and the thread count.
