//! Ground-truth tests of the batched projection (`kernels/prefill.cu`) against brute-force integer arithmetic. They skip themselves (and print why)
//! when the machine has no supported GPU or the crate was built without kernels.

use quintrit_cuda::pack::{activation_sum, natural_activations, pack_planar, reference_gemv};
use quintrit_cuda::{
    kernels, AttentionBatchWorkspace, AttentionLayout, AttentionWorkspace, BlockScaledKernels, BlockScaledMatrix, Device, Error, LayerKernels, Prefill,
    PrefillLayer, PrefillQ2, Stream,
};
use quintrit_cuda::activation_pair_words;

struct Gpu {
    device: Device,
    stream: Stream,
    prefill: Prefill,
}

fn gpu() -> Option<Gpu> {
    let device = match Device::open(0) {
        Ok(d) => d,
        Err(e @ (Error::NoDriver(_) | Error::Unsupported(_))) => {
            eprintln!("skipped: {e}");
            return None;
        }
        Err(e) => panic!("unexpected error opening device 0: {e}"),
    };
    if !kernels::available() {
        eprintln!("skipped: built without CUDA kernels");
        return None;
    }
    let stream = device.create_stream().unwrap();
    let prefill = Prefill::new(&device).unwrap();
    Some(Gpu { device, stream, prefill })
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn trits(kind: &str, n: usize, rng: &mut Rng) -> Vec<i8> {
    match kind {
        "random" => (0..n).map(|_| (rng.next() % 3) as i8 - 1).collect(),
        "plus" => vec![1; n],
        "minus" => vec![-1; n],
        _ => unreachable!(),
    }
}

fn acts(kind: &str, n: usize, rng: &mut Rng) -> Vec<i8> {
    match kind {
        "random" => (0..n).map(|_| (rng.next() % 256) as u8 as i8).collect(),
        "max" => vec![127; n],
        "min" => vec![-128; n],
        _ => unreachable!(),
    }
}

fn check(g: &Gpu, rows: usize, cols: usize, tokens: usize, wk: &str, ak: &str, rng: &mut Rng) {
    let w = trits(wk, rows * cols, rng);
    let a = acts(ak, tokens * cols, rng);
    let packed = g.device.upload(&pack_planar(&w, rows, cols)).unwrap();
    let act = g.device.upload(&natural_activations(&a, tokens, cols)).unwrap();
    let sums: Vec<i32> = (0..tokens).map(|t| activation_sum(&a[t * cols..(t + 1) * cols])).collect();
    let sum = g.device.upload(&sums).unwrap();
    let out = g.device.alloc_zeroed::<i32>(tokens * rows).unwrap();
    g.prefill.gemm(&g.stream, rows, cols, tokens, &packed, &act, &sum, &out).unwrap();
    g.stream.synchronize().unwrap();
    let got = out.to_vec().unwrap();
    for t in 0..tokens {
        let want = reference_gemv(&w, rows, cols, &a[t * cols..(t + 1) * cols]);
        for r in 0..rows {
            assert_eq!(got[t * rows + r] as i64, want[r], "rows={rows} cols={cols} tokens={tokens} weights={wk} acts={ak} token {t} row {r}");
        }
    }
}

#[test]
fn batched_projection_is_exact_for_every_shape_and_pattern() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(5);
    // Token counts around every tile (16, 32, 64 tokens) and several tiles, columns around the block of 160 (and an odd number of column blocks).
    // 64 rows take the narrow kernel (4 warps), 128 rows and the shapes of the model below the wide one (8 warps).
    for &tokens in &[1usize, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 200, 256] {
        for &cols in &[1usize, 160, 161, 320, 480, 2560] {
            check(&g, 64, cols, tokens, "random", "random", &mut rng);
            check(&g, 128, cols, tokens, "random", "random", &mut rng);
        }
    }
    for wk in ["plus", "minus"] {
        for ak in ["max", "min"] {
            check(&g, 128, 3072, 70, wk, ak, &mut rng);
        }
    }
    // Shapes of the 2B model: stacked qkv, output, gate and up (interleaved), down.
    for &(rows, cols) in &[(3840usize, 2560usize), (2560, 2560), (13824, 2560), (2560, 6912)] {
        check(&g, rows, cols, 128, "random", "random", &mut rng);
    }
}

/// Throughput of the batched projection on the shapes of the 2B model (run with `-- --ignored --nocapture`).
#[test]
#[ignore]
fn batched_projection_throughput() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(9);
    eprintln!("{}", g.device.info().name);
    for &(name, rows, cols) in &[("qkv", 3840usize, 2560usize), ("o", 2560, 2560), ("gate_up", 13824, 2560), ("down", 2560, 6912)] {
        for &tokens in &[32usize, 128, 256] {
            let w = trits("random", rows * cols, &mut rng);
            let a = acts("random", tokens * cols, &mut rng);
            let packed = g.device.upload(&pack_planar(&w, rows, cols)).unwrap();
            let act = g.device.upload(&natural_activations(&a, tokens, cols)).unwrap();
            let sum = g.device.upload(&vec![0i32; tokens]).unwrap();
            let out = g.device.alloc_zeroed::<i32>(tokens * rows).unwrap();
            let (start, stop) = (g.device.create_event().unwrap(), g.device.create_event().unwrap());
            for _ in 0..5 {
                g.prefill.gemm(&g.stream, rows, cols, tokens, &packed, &act, &sum, &out).unwrap();
            }
            g.stream.synchronize().unwrap();
            let iters = 50;
            g.stream.record(&start).unwrap();
            for _ in 0..iters {
                g.prefill.gemm(&g.stream, rows, cols, tokens, &packed, &act, &sum, &out).unwrap();
            }
            g.stream.record(&stop).unwrap();
            stop.synchronize().unwrap();
            let ms = stop.elapsed_ms_since(&start).unwrap() as f64 / iters as f64;
            let ops = 2.0 * rows as f64 * cols as f64 * tokens as f64;
            eprintln!("{name:8} {rows:6}x{cols:5} tokens {tokens:4}: {ms:7.3} ms, {:6.1} TOPS, {:6.2} us per token", ops / ms / 1e9, ms * 1000.0 / tokens as f64);
        }
    }
}

/// A finite F16 bit pattern with a random sign, mantissa and a magnitude between about 2^-6 and 2^1.
fn half(rng: &mut Rng) -> u16 {
    let r = rng.next();
    (((r & 1) << 15) | ((9 + (r >> 1) % 7) << 10) | ((r >> 8) & 0x3ff)) as u16
}

/// The attention of the batched pass against the attention of the decode path (which `gpu_layers` of the runtime checks against the CPU): one launch for many
/// tokens at positions around every border (the first position, the padding of the axis, the split into four chunks, the tiles of the chain) must give the bits
/// of one decode launch per token, for every head dimension and both accumulators.
#[test]
fn batched_attention_equals_the_decode_attention_at_every_border() {
    let Some(g) = gpu() else { return };
    let single = LayerKernels::new(&g.device).unwrap();
    let batched = PrefillLayer::new(&g.device).unwrap();
    let mut rng = Rng(23);
    let (q_heads, kv_heads, cache_len) = (4usize, 2usize, 4096usize);
    let positions: [i32; 22] = [0, 1, 31, 32, 33, 254, 255, 256, 257, 383, 384, 510, 511, 512, 767, 768, 1023, 1024, 2047, 2048, 3000, 3839];
    let tokens = positions.len();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for hd in [32usize, 64, 128, 256] {
        let cache = kv_heads * cache_len * hd;
        let k: Vec<u16> = (0..cache).map(|_| half(&mut rng)).collect();
        let v: Vec<u16> = (0..cache).map(|_| half(&mut rng)).collect();
        // Queries whose magnitude differs from token to token, so that the running maximum of the scores grows in some tiles and not in others.
        let q: Vec<f32> = (0..tokens * q_heads * hd).map(|i| ((rng.next() % 4001) as f32 / 1000.0 - 2.0) * (1.0 + (i / (q_heads * hd)) as f32 / 16.0)).collect();
        let (kb, vb) = (g.device.upload(&k).unwrap(), g.device.upload(&v).unwrap());
        let qb = g.device.upload(&q).unwrap();
        let pos = g.device.upload(&positions).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        for f32_values in [false, true] {
            let out = g.device.alloc_zeroed::<f32>(tokens * q_heads * hd).unwrap();
            let ws = AttentionBatchWorkspace::new(&g.device, tokens, q_heads, hd).unwrap();
            let max_len = *positions.iter().max().unwrap() as usize + 1;
            let layout = AttentionLayout { q_heads, kv_heads, head_dim: hd, cache_len, max_len, sliding_window: 0 };
            if f32_values {
                batched.attention_f32(&g.stream, tokens, layout, scale, &kb, &vb, &qb, &out, &pos, &ws).unwrap();
            } else {
                batched.attention(&g.stream, tokens, layout, scale, &kb, &vb, &qb, &out, &pos, &ws).unwrap();
            }
            g.stream.synchronize().unwrap();
            let got = out.to_vec().unwrap();
            let single_ws = AttentionWorkspace::new(&g.device, q_heads, hd).unwrap();
            for (t, &p) in positions.iter().enumerate() {
                let one_q = g.device.upload(&q[t * q_heads * hd..(t + 1) * q_heads * hd]).unwrap();
                let one_pos = g.device.upload(&[p]).unwrap();
                let one_out = g.device.alloc_zeroed::<f32>(q_heads * hd).unwrap();
                let layout = AttentionLayout { q_heads, kv_heads, head_dim: hd, cache_len, max_len: p as usize + 1, sliding_window: 0 };
                if f32_values {
                    single.attention_f32(&g.stream, layout, scale, &kb, &vb, &one_q, &one_out, &one_pos, &single_ws).unwrap();
                } else {
                    single.attention(&g.stream, layout, scale, &kb, &vb, &one_q, &one_out, &one_pos, &single_ws).unwrap();
                }
                g.stream.synchronize().unwrap();
                let want = one_out.to_vec().unwrap();
                assert!(want.iter().all(|x| x.is_finite()), "head dimension {hd}, position {p}: the reference is finite");
                assert_eq!(bits(&got[t * q_heads * hd..(t + 1) * q_heads * hd]), bits(&want), "head dimension {hd}, f32 {f32_values}, position {p}");
            }
        }
    }
}

/// Time per token of the batched block-scaled projection against the single-token kernel on the shapes of the Ternary Bonsai 4B model (run with
/// `-- --ignored --nocapture`).
#[test]
#[ignore]
fn batched_block_scaled_throughput() {
    let Some(g) = gpu() else { return };
    let single = BlockScaledKernels::new(&g.device).unwrap();
    let batched = PrefillQ2::new(&g.device).unwrap();
    let mut rng = Rng(51);
    eprintln!("{}", g.device.info().name);
    for &(name, rows, cols) in &[("qkv", 6144usize, 2560usize), ("o", 2560, 4096), ("gate_up", 19456, 2560), ("down", 2560, 9728)] {
        let w = trits("random", rows * cols, &mut rng);
        let packed = pack_planar(&w, rows, cols);
        let scales: Vec<u16> = (0..rows * (cols / 64)).map(|_| half(&mut rng)).collect();
        let m = BlockScaledMatrix::new(&g.device, &packed, &scales, rows, cols).unwrap();
        let tokens = 128usize;
        let qs = g.device.upload(&acts("random", tokens * cols, &mut rng)).unwrap();
        let d = g.device.upload(&vec![0.01f32; tokens * (cols / 32)]).unwrap();
        // Random activations in the pair layout of the batched projection, with the same scale everywhere.
        let pairs: Vec<u32> = (0..activation_pair_words(tokens, cols)).map(|i| if i % 2 == 0 { rng.next() as u32 } else { 0.01f32.to_bits() }).collect();
        let pairs = g.device.upload(&pairs).unwrap();
        let out = g.device.alloc_zeroed::<f32>(tokens * rows).unwrap();
        let time = |f: &dyn Fn()| -> f64 {
            let (start, stop) = (g.device.create_event().unwrap(), g.device.create_event().unwrap());
            for _ in 0..3 {
                f();
            }
            g.stream.synchronize().unwrap();
            let iters = 20;
            g.stream.record(&start).unwrap();
            for _ in 0..iters {
                f();
            }
            g.stream.record(&stop).unwrap();
            stop.synchronize().unwrap();
            stop.elapsed_ms_since(&start).unwrap() as f64 / iters as f64
        };
        let one = time(&|| single.gemv(&g.stream, &m, &qs, &d, &out).unwrap());
        let mut line = format!("{name:8} {rows:6}x{cols:5} single {:7.2} us/token |", one * 1000.0);
        for tile in [(2usize, 16usize), (4, 8), (4, 4)] {
            let ms = time(&|| batched.gemm_with(&g.stream, tile, &m, tokens, &pairs, &out).unwrap());
            line += &format!(" {}x{}: {:6.2} ({:4.1}x)", tile.0, tile.1, ms * 1000.0 / tokens as f64, one * tokens as f64 / ms);
        }
        eprintln!("{line}");
    }
}
