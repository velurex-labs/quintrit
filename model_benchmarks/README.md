# Model benchmarks

How fast the `quintrit` runtime decodes ternary language models on four CPUs and two NVIDIA GPUs. Every model has its own page with the thread scaling, the long-prompt figures, the measurement conditions and the command to reproduce it.

## Decode speed

Generated tokens per second (median), standard prompt (`What is ternary computing?` in the chat template of each model), 256 greedy tokens. The time of the prompt pass is not part of this figure. CPU columns: all hardware threads of the machine (8 on the i7-7700 and the Neoverse-N2 machine, 4 on the EPYC machine and the Raspberry Pi 5), kernel `quintrit` (AVX2 and NEON), `quintrit_512` (AVX-512) or, for the block-scaled `Q2_0` weights, the block-scaled kernel of the instruction set. GPU columns: default `Fast` mode (`quintrit --bench --device cuda`). The CPU and GPU figures were measured with different versions. A dash means that the model does not fit into the memory of the machine.

| Model | Size | AVX2<br>i7-7700 | AVX-512<br>EPYC 9V45 | AVX-512<br>Xeon Dunlow | NEON<br>Raspberry Pi 5 | NEON<br>Neoverse-N2 | GPU<br>RTX 3070 | GPU<br>RTX 4060 Ti 16 GB |
|---|---|---|---|---|---|---|---|---|
| [BitNet b1.58 2B4T](./bitnet-b1.58-2b-4t.md) | 2B | 22.55 | 38.54 | 51.90 | 9.53 | 27.73 | 282.07 | 219.52 |
| [Falcon3 1.58bit 1B](./falcon3-1b-instruct-1.58bit.md) | 1B | 31.79 | 53.86 | 73.60 | 13.91 | 43.86 | 384.18 | 285.96 |
| [Falcon3 1.58bit 3B](./falcon3-3b-instruct-1.58bit.md) | 3B | 19.77 | 33.97 | 43.95 | 7.80 | 26.36 | 246.77 | 182.37 |
| [Falcon3 1.58bit 7B](./falcon3-7b-instruct-1.58bit.md) | 7B | 11.57 | 20.08 | 25.64 | 4.56 | 16.03 | 158.13 | 112.71 |
| [Falcon3 1.58bit 10B](./falcon3-10b-instruct-1.58bit.md) | 10B | 8.99 | 15.51 | 19.61 | 3.56 | 12.17 | 128.57 | 92.80 |
| [Falcon-E 1B](./falcon-e-1b-instruct.md) | 1B | 46.48 | 82.46 | 113.78 | 20.37 | 51.47 | 524.58 | 428.53 |
| [Falcon-E 3B](./falcon-e-3b-instruct.md) | 3B | 29.39 | 51.81 | 67.40 | 12.80 | 34.17 | 351.92 | 285.34 |
| [Llama3 8B 1.58](./llama3-8b-1.58-100b-tokens.md) | 8B | 10.45 | 18.04 | 24.36 | 4.19 | 14.01 | 136.85 | 98.03 |
| [Ternary Nemotron 3.5 Lightning](./ternary-nemotron-3.5-lightning-30b-a3b.md) | 30B, 3B active | 8.25 | 28.59 | 38.40 | - | 19.48 | 159.06 | 155.89 |
| [Ternary Bonsai 2 2B](./ternary-bonsai-2-2b.md) | 2B | 15.02 | 60.41 | 83.05 | 12.10 | 28.41 | 276.81 | 283.21 |
| [Ternary Bonsai 2 4B](./ternary-bonsai-2-4b.md) | 4B | 6.95 | 30.74 | 39.29 | 5.43 | 14.13 | 152.28 | 152.45 |
| [Ternary Bonsai 2 9B](./ternary-bonsai-2-9b.md) | 9B | 4.26 | 17.06 | 22.97 | 2.95 | 9.01 | 82.84 | 82.95 |
| [Ternary Bonsai 2 27B](./ternary-bonsai-2-27b.md) | 27B | 1.36 | 5.83 | 8.19 | - | 3.01 | 24.95 | 31.24 |
| [Ternary Bonsai 1.7B](./ternary-bonsai-1.7b.md) | 1.7B | 19.73 | 66.10 | 105.16 | 15.12 | 38.42 | 312.65 | 320.86 |
| [Ternary Bonsai 4B](./ternary-bonsai-4b.md) | 4B | 9.23 | 35.53 | 52.43 | 6.64 | 18.64 | 165.68 | 174.70 |
| [Ternary Bonsai 8B](./ternary-bonsai-8b.md) | 8B | 5.29 | 18.73 | 28.09 | 3.41 | 11.24 | 94.71 | 94.86 |
| [Ternary Bonsai 27B](./ternary-bonsai-27b.md) | 27B | 1.48 | 5.87 | 8.48 | - | 3.18 | 24.71 | 30.69 |

### RISC-V (SpacemiT K3)

The 4B Qwen3-based model [`Ternary Bonsai 4B`](./ternary-bonsai-4b.md#decode-speed-on-risc-v-spacemit-k3) has also been measured on real RISC-V hardware (SpacemiT K3 Pico-ITX, 8 A100 cores, RVV 1.0 + IME2): **21.96 tok/s** median (128 greedy tokens) compared to **10.38 tok/s** for 4-bit `Qwen3-4B-Q4_0.gguf` in SpacemiT `llama.cpp` v0.2.4 on the same board (other models have not yet been measured on K3; BitNet does not run on RISC-V).

## Method in short

- One warm-up run and 5 measured runs of 256 tokens per configuration (on a CPU 3 for the long prompt and for the thread sweeps), inside one process; the table shows the median.
- Models are added one at a time. A new model is measured on every machine it fits on, and the configurations run one after another, not interleaved.
- The long prompt has about 500 tokens. The runtime takes a prompt through the layers in chunks of tokens on an NVIDIA GPU and on a CPU with AVX-512 VNNI or the Arm NEON dot product, and one token at a time on other CPUs (here the i7-7700); the model pages give the time to first token for this prompt.
- The CPU binaries are built with the compiler flags of each machine (shown on every model page).

The prompts are in [`prompts/`](./prompts/standard.txt).
