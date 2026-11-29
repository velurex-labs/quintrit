//! # Batched projections against one token at a time
//!
//! Runs the projections of the layers of a BitNet b1.58 2B-sized transformer (hidden 2560, intermediate 6912, 640 key/value
//! rows, 30 layers: about 2.1 G weights, far more than the caches hold) once per token with the production LUT kernel
//! (activation tables built per input, as the runtime does) and as a batch with every batched kernel of this CPU. The
//! figures are weights per second **per token**, so they can be compared directly; `x` is the speed-up over the
//! token-by-token path. Every batched result of the first layer is compared with the LUT kernel.
//!
//! With `--q2` the block-scaled kernel (one scale per 64 weights) is measured instead, on the shapes of a 4B-class model
//! (hidden 2560, intermediate 9728), against its single-vector form.
//!
//! ```bash
//! cargo bench -p quintrit-core --bench batch_ladder -- --threads 8 --layers 30 --reps 3 --tokens 1,4,16,32
//! cargo bench -p quintrit-core --bench batch_ladder -- --q2 --threads 8 --layers 20
//! ```

use quintrit_core::batch::{gemv_batch_with, BatchJob, BatchKernel};
use quintrit_core::block_scaled::{gemv_block_scaled_batch, gemv_block_scaled_parallel, BlockScaledJob};
use quintrit_core::lut::*;
use quintrit_core::pack::pack_matrix;
use std::time::Instant;

const HIDDEN: usize = 2560;
const INTER: usize = 6912;
const KV: usize = 640;

/// The shapes `(rows, cols, input)` of one layer; equal inputs share an activation vector.
const SHAPES: [(usize, usize, usize); 7] =
    [(HIDDEN, HIDDEN, 0), (KV, HIDDEN, 0), (KV, HIDDEN, 0), (HIDDEN, HIDDEN, 1), (INTER, HIDDEN, 2), (INTER, HIDDEN, 2), (HIDDEN, INTER, 3)];
/// The matrices of one parallel region of the runtime: q, k, v; o; gate, up; down.
const GROUPS: [std::ops::Range<usize>; 4] = [0..3, 3..4, 4..6, 6..7];

fn arg(name: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned()).unwrap_or_else(|| default.to_string())
}

/// The block-scaled kernel: token by token against the batch, 4B-class shapes.
fn block_scaled(threads: usize, layers: usize, reps: usize, tokens: &[usize]) {
    const H: usize = 2560;
    const I: usize = 9728;
    /// `(rows, cols, input)`, grouped like [`GROUPS`].
    const Q2: [(usize, usize, usize); 7] = [(H, H, 0), (640, H, 0), (640, H, 0), (H, H, 1), (I, H, 2), (I, H, 2), (H, I, 3)];
    let max = *tokens.iter().max().unwrap();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let one: Vec<(Vec<u8>, Vec<f32>)> = Q2
        .iter()
        .map(|&(rows, cols, _)| {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 3) as i8 - 1).collect();
            let scales = (0..rows * cols / 64).map(|_| (rnd() % 1000) as f32 / 977.0).collect();
            (pack_matrix(&trits, rows, cols), scales)
        })
        .collect();
    let weights: Vec<_> = (0..layers).map(|_| one.clone()).collect();
    let acts: Vec<Vec<i8>> = [H, H, H, I].iter().map(|&c| (0..max * c).map(|_| rnd() as i8).collect()).collect();
    let a_scales: Vec<Vec<f32>> = [H, H, H, I].iter().map(|&c| (0..max * c / 32).map(|_| (rnd() % 1000) as f32 / 977.0).collect()).collect();
    let n_weights = (layers * Q2.iter().map(|&(r, c, _)| r * c).sum::<usize>()) as f64;
    let mut outs: Vec<Vec<f32>> = Q2.iter().map(|s| vec![0.0; max * s.0]).collect();
    let single = |layer: usize, t: usize, outs: &mut [Vec<f32>]| {
        for (i, &(rows, cols, x)) in Q2.iter().enumerate() {
            let (w, s) = &weights[layer][i];
            let a = &acts[x][t * cols..(t + 1) * cols];
            let d = &a_scales[x][t * cols / 32..(t + 1) * cols / 32];
            gemv_block_scaled_parallel(w, s, a, d, rows, cols, &mut outs[i][t * rows..(t + 1) * rows], threads);
        }
    };
    let batch = |layer: usize, n: usize, outs: &mut [Vec<f32>]| {
        for group in GROUPS {
            let jobs = outs[group.clone()]
                .iter_mut()
                .enumerate()
                .map(|(k, out)| {
                    let i = group.start + k;
                    let (rows, cols, x) = Q2[i];
                    let (w, s) = &weights[layer][i];
                    let (acts, a_scales) = (&acts[x][..n * cols], &a_scales[x][..n * cols / 32]);
                    BlockScaledJob { packed: w, w_scales: s, tokens: n, acts, a_scales, rows, cols, out: &mut out[..n * rows] }
                })
                .collect();
            gemv_block_scaled_batch(jobs, threads);
        }
    };
    let mut check = outs.clone();
    batch(0, max.min(5), &mut check);
    for t in 0..max.min(5) {
        single(0, t, &mut outs);
        for (i, &(rows, _, _)) in Q2.iter().enumerate() {
            assert_eq!(outs[i][t * rows..(t + 1) * rows], check[i][t * rows..(t + 1) * rows], "token {t} matrix {i}");
        }
    }
    println!("block-scaled: threads {threads}, layers {layers} ({:.2} G weights), best of {reps}; batch checked", n_weights / 1e9);
    let mut best = vec![f64::MAX; 1 + tokens.len()];
    for _ in 0..reps {
        let t0 = Instant::now();
        for layer in 0..layers {
            single(layer, 0, &mut outs);
        }
        best[0] = best[0].min(t0.elapsed().as_secs_f64());
        for (j, &n) in tokens.iter().enumerate() {
            let t0 = Instant::now();
            for layer in 0..layers {
                batch(layer, n, &mut outs);
            }
            best[1 + j] = best[1 + j].min(t0.elapsed().as_secs_f64() / n as f64);
        }
    }
    println!("{:<22} {:>6} {:>12.1} {:>8.2} {:>6.2}", "Q2 (one token)", 1, n_weights / best[0] / 1e9, best[0] * 1e3, 1.0);
    for (j, &n) in tokens.iter().enumerate() {
        let s = best[1 + j];
        println!("{:<22} {:>6} {:>12.1} {:>8.2} {:>6.2}", "Q2 batch", n, n_weights / s / 1e9, s * 1e3, best[0] / s);
    }
}

fn main() {
    let threads: usize = arg("--threads", "4").parse().unwrap();
    let layers: usize = arg("--layers", "30").parse().unwrap();
    let reps: usize = arg("--reps", "3").parse().unwrap();
    let tokens: Vec<usize> = arg("--tokens", "1,4,8,16,32").split(',').map(|t| t.parse().unwrap()).collect();
    let max_tokens = *tokens.iter().max().unwrap();
    if std::env::args().any(|a| a == "--q2") {
        block_scaled(threads, layers, reps, &tokens);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let avx512 = avx512_supported();
    #[cfg(not(target_arch = "x86_64"))]
    let avx512 = false;
    let tile_rows = if avx512 { 64 } else { 32 };

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let one_layer: Vec<Vec<u8>> = SHAPES
        .iter()
        .map(|&(rows, cols, _)| {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 3) as i8 - 1).collect();
            let planar = pack_matrix(&trits, rows, cols);
            #[cfg(target_arch = "x86_64")]
            if tile_rows == 64 {
                return transform_weights_lut_64(&planar, rows, cols);
            }
            transform_weights_lut(&planar, rows, cols)
        })
        .collect();
    let weights: Vec<Vec<Vec<u8>>> = (0..layers).map(|_| one_layer.clone()).collect();
    let n_weights: f64 = (layers * SHAPES.iter().map(|&(r, c, _)| r * c).sum::<usize>()) as f64;
    // Four inputs per token.
    let acts: Vec<Vec<i8>> = [HIDDEN, HIDDEN, HIDDEN, INTER].iter().map(|&c| (0..max_tokens * c).map(|_| rnd() as i8).collect()).collect();

    // Token by token with the production kernel.
    let single = |layer: usize, t: usize, outs: &mut [Vec<f32>], tables: &mut Vec<Vec<i8>>, split: &mut Vec<i8>| {
        for (i, &(rows, cols, input)) in SHAPES.iter().enumerate() {
            let first_of_input = SHAPES.iter().position(|s| s.2 == input).unwrap() == i;
            let x = &acts[input][t * cols..(t + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if avx512 {
                if first_of_input {
                    tables[input].resize(wide_activation_lut_len_avx512(cols), 0);
                    build_activation_lut_wide_avx512_into(x, cols, &mut tables[input]);
                }
                gemv_lut_64_wide_parallel_avx512(&weights[layer][i], &tables[input], rows, cols, &mut outs[i], threads);
                continue;
            }
            if first_of_input {
                tables[input].resize(wide_activation_lut_len(cols), 0);
                split.resize(2 * cols, 0);
                build_activation_lut_wide_into(x, cols, split, &mut tables[input]);
            }
            gemv_lut_wide_parallel(&weights[layer][i], &tables[input], rows, cols, &mut outs[i], threads);
        }
    };
    let batch = |kernel: BatchKernel, layer: usize, n: usize, outs: &mut [Vec<f32>]| {
        for group in GROUPS {
            let jobs = outs[group.clone()]
                .iter_mut()
                .enumerate()
                .map(|(k, out)| {
                    let i = group.start + k;
                    let (rows, cols, input) = SHAPES[i];
                    BatchJob { weights: &weights[layer][i], tile_rows, rows, cols, acts: &acts[input][..n * cols], out: &mut out[..n * rows] }
                })
                .collect();
            gemv_batch_with(kernel, jobs, n, threads);
        }
    };

    let mut tables = vec![Vec::new(); 4];
    let mut split = Vec::new();
    let mut outs: Vec<Vec<f32>> = SHAPES.iter().map(|s| vec![0.0; s.0]).collect();
    let mut batch_outs: Vec<Vec<f32>> = SHAPES.iter().map(|s| vec![0.0; max_tokens * s.0]).collect();

    println!("threads {threads}, layers {layers} ({:.2} G weights), tiles of {tile_rows} rows, best of {reps}", n_weights / 1e9);
    let kernels: Vec<BatchKernel> = {
        #[allow(unused_mut)]
        let mut k: Vec<BatchKernel> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        k.push(BatchKernel::Avx512Vnni);
        #[cfg(target_arch = "aarch64")]
        k.push(BatchKernel::NeonDot);
        k.retain(|k| k.available());
        k
    };
    // Check of the first layer.
    for &kernel in &kernels {
        let n = max_tokens.min(7);
        batch(kernel, 0, n, &mut batch_outs);
        for t in 0..n {
            single(0, t, &mut outs, &mut tables, &mut split);
            for (i, &(rows, _, _)) in SHAPES.iter().enumerate() {
                assert_eq!(outs[i], batch_outs[i][t * rows..(t + 1) * rows], "{kernel:?} token {t} matrix {i}");
            }
        }
    }
    println!("checked: every batched kernel equals the LUT kernel");

    let mut base = 0.0f64;
    let mut best = vec![f64::MAX; 1 + kernels.len() * tokens.len()];
    // The variants are interleaved within every repetition.
    for _ in 0..reps {
        let t0 = Instant::now();
        for layer in 0..layers {
            single(layer, 0, &mut outs, &mut tables, &mut split);
        }
        best[0] = best[0].min(t0.elapsed().as_secs_f64());
        for (k, &kernel) in kernels.iter().enumerate() {
            for (j, &n) in tokens.iter().enumerate() {
                let t0 = Instant::now();
                for layer in 0..layers {
                    batch(kernel, layer, n, &mut batch_outs);
                }
                let slot = 1 + k * tokens.len() + j;
                best[slot] = best[slot].min(t0.elapsed().as_secs_f64() / n as f64);
            }
        }
        base = n_weights / best[0] / 1e9;
    }
    println!("{:<22} {:>6} {:>12} {:>8} {:>6}", "kernel", "tokens", "G weights/s", "ms/token", "x");
    println!("{:<22} {:>6} {:>12.1} {:>8.2} {:>6.2}", "LUT (one token)", 1, base, best[0] * 1e3, 1.0);
    for (k, &kernel) in kernels.iter().enumerate() {
        for (j, &n) in tokens.iter().enumerate() {
            let s = best[1 + k * tokens.len() + j];
            println!("{:<22} {:>6} {:>12.1} {:>8.2} {:>6.2}", format!("{kernel:?}"), n, n_weights / s / 1e9, s * 1e3, best[0] / s);
        }
    }
}
