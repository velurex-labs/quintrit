//! The GPU kernels of block-scaled (`Q2_0`) models against the CPU runtime: every result must be bit-identical. No model is needed; the inputs are random. The
//! tests skip themselves (and print why) when the machine has no supported NVIDIA GPU or the kernels were not built.
#![cfg(feature = "cuda")]

use quintrit_core::block_scaled::gemv_block_scaled_1xn;
use quintrit_core::pack::pack_matrix;
use quintrit_cuda::{
    activation_pair_words, kernels, AttentionLayout, AttentionWorkspace, BlockScaledKernels, BlockScaledMatrix, Device, Error, LayerKernels, PrefillQ2, RopeKvLayout,
    RopeMode as GpuRopeMode, Stream,
};
use quintrit_runtime::attention::attend_head;
use quintrit_runtime::config::{RopeConfig, RopeMode};
use quintrit_runtime::ops::{apply_rope_cached, f16_to_f32, f32_to_f16, quantize_q8_0_scalar, rms_norm, rope_cache, swiglu};
use quintrit_runtime::KVCache;

struct Gpu {
    device: Device,
    stream: Stream,
    q2: BlockScaledKernels,
    layer: LayerKernels,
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
    let q2 = BlockScaledKernels::new(&device).unwrap();
    let layer = LayerKernels::new(&device).unwrap();
    Some(Gpu { device, stream, q2, layer })
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() % 2_000_000) as f32 / 1_000_000.0 - 1.0
    }
    fn trit(&mut self) -> i8 {
        (self.next() % 3) as i8 - 1
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A vector with a few large outliers, as activations of a transformer have.
fn activations_f32(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|i| rng.unit() * if i % 97 == 3 { 40.0 } else { 2.0 }).collect()
}

fn run_quantize(g: &Gpu, x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let n = x.len();
    let xb = g.device.upload(x).unwrap();
    let qs = g.device.alloc_zeroed::<i8>(n).unwrap();
    let d = g.device.alloc_zeroed::<f32>(n / 32).unwrap();
    g.q2.quantize(&g.stream, &xb, &qs, &d, n).unwrap();
    g.stream.synchronize().unwrap();
    (qs.to_vec().unwrap(), d.to_vec().unwrap())
}

#[test]
fn q8_0_quantization_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(3);
    for &n in &[32usize, 64, 2048, 3072, 4096, 9728] {
        for _ in 0..3 {
            let x = activations_f32(n, &mut rng);
            let (qs, d) = run_quantize(&g, &x);
            let (mut wq, mut wd) = (vec![0i8; n], vec![0f32; n / 32]);
            quantize_q8_0_scalar(&x, &mut wq, &mut wd);
            assert_eq!(qs, wq, "codes, n = {n}");
            assert_eq!(bits(&d), bits(&wd), "scales, n = {n}");
        }
    }
    // Edge cases in one vector of 32 blocks: ties at .5 after scaling, zeros, negative zero, subnormals, tiny and huge blocks, a NaN, an infinity.
    let mut x = vec![0f32; 32 * 32];
    for (b, block) in x.chunks_mut(32).enumerate() {
        for (i, v) in block.iter_mut().enumerate() {
            *v = match b {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1 + i as u32),           // subnormals
                3 => (i as f32 - 15.5) * 1e-30,               // tiny
                4 => (i as f32 - 15.5) * 1e30,                // huge
                5 => if i == 7 { f32::NAN } else { i as f32 * 0.25 },
                6 => if i == 7 { f32::INFINITY } else { 1.0 },
                7 => if i == 3 { f32::NEG_INFINITY } else { -2.0 },
                8 => 127.0 * (i as f32 - 15.5) / 15.5,        // exact multiples of the scale
                9 => (i as f32) * 0.5 + 0.25,                 // halves
                10 => 63.5 + (i % 2) as f32,                  // ties (x.5) against amax 64.5
                _ => (rng.unit() * 50.0).powi(3),
            };
        }
    }
    let (qs, d) = run_quantize(&g, &x);
    let (mut wq, mut wd) = (vec![0i8; x.len()], vec![0f32; 32]);
    quantize_q8_0_scalar(&x, &mut wq, &mut wd);
    assert_eq!(qs, wq, "edge-case codes");
    assert_eq!(bits(&d), bits(&wd), "edge-case scales");
}

/// A scale that an F16 file can hold: random magnitude, sometimes zero, subnormal or large.
fn weight_scale(rng: &mut Rng, i: usize) -> f32 {
    let v = match i % 17 {
        0 => 0.0,
        1 => f32::from_bits(0x3380_0000), // 2^-24, the smallest F16 subnormal
        2 => 60000.0,
        _ => rng.unit() * 0.1,
    };
    f16_to_f32(f32_to_f16(v))
}

#[test]
fn block_scaled_projection_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(11);
    // (rows, cols): a column count that is not a multiple of 160 (the partial last block), one that is, odd row counts, and shapes of real models (Bonsai 1.7B and 8B).
    let shapes = [(5usize, 64usize), (33, 192), (64, 320), (37, 2048), (96, 3072), (130, 5120), (2048, 2048), (4096, 6144), (1000, 12288), (151936 / 8, 2048)];
    for &(rows, cols) in &shapes {
        let trits: Vec<i8> = (0..rows * cols).map(|_| rng.trit()).collect();
        let packed = pack_matrix(&trits, rows, cols);
        let sb = cols / 64;
        let w_scales: Vec<f32> = (0..rows * sb).map(|i| weight_scale(&mut rng, i)).collect();
        let w_f16: Vec<u16> = w_scales.iter().map(|&s| f32_to_f16(s)).collect();
        let x = activations_f32(cols, &mut rng);
        let (mut acts, mut a_scales) = (vec![0i8; cols], vec![0f32; cols / 32]);
        quantize_q8_0_scalar(&x, &mut acts, &mut a_scales);
        let mut want = vec![0f32; rows];
        gemv_block_scaled_1xn(&packed, &w_scales, &acts, &a_scales, rows, cols, &mut want);

        let m = BlockScaledMatrix::new(&g.device, &packed, &w_f16, rows, cols).unwrap();
        let (xb, qs, d) = (g.device.upload(&x).unwrap(), g.device.alloc_zeroed::<i8>(cols).unwrap(), g.device.alloc_zeroed::<f32>(cols / 32).unwrap());
        let out = g.device.alloc_zeroed::<f32>(rows).unwrap();
        g.q2.quantize(&g.stream, &xb, &qs, &d, cols).unwrap();
        g.q2.gemv(&g.stream, &m, &qs, &d, &out).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(qs.to_vec().unwrap(), acts, "codes, {rows}x{cols}");
        assert_eq!(bits(&out.to_vec().unwrap()), bits(&want), "projection, {rows}x{cols}");
    }
}

#[test]
fn block_scaled_projection_with_extreme_activations_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(29);
    let (rows, cols) = (64usize, 640usize);
    let trits: Vec<i8> = (0..rows * cols).map(|_| rng.trit()).collect();
    let packed = pack_matrix(&trits, rows, cols);
    let w_scales: Vec<f32> = (0..rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
    let w_f16: Vec<u16> = w_scales.iter().map(|&s| f32_to_f16(s)).collect();
    // Every code at its extreme, and scales that make the lane sums and products overflow the F16 range of the weights' scales times 127 * 4.
    for pattern in 0..4 {
        let acts: Vec<i8> = (0..cols)
            .map(|i| match pattern {
                0 => -128,
                1 => 127,
                2 => if i % 2 == 0 { -128 } else { 127 },
                _ => (rng.next() % 256) as u8 as i8,
            })
            .collect();
        let a_scales: Vec<f32> = (0..cols / 32).map(|i| f16_to_f32(f32_to_f16(if i % 3 == 0 { 1e-3 } else { 40.0 * rng.unit().abs() }))).collect();
        let mut want = vec![0f32; rows];
        gemv_block_scaled_1xn(&packed, &w_scales, &acts, &a_scales, rows, cols, &mut want);
        let m = BlockScaledMatrix::new(&g.device, &packed, &w_f16, rows, cols).unwrap();
        let (qs, d) = (g.device.upload(&acts).unwrap(), g.device.upload(&a_scales).unwrap());
        let out = g.device.alloc_zeroed::<f32>(rows).unwrap();
        g.q2.gemv(&g.stream, &m, &qs, &d, &out).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&out.to_vec().unwrap()), bits(&want), "pattern {pattern}");
    }
}

#[test]
fn rms_norm_rows_match_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(31);
    // (rows, cols, offset): the whole-vector norm of the hidden state, and the per-head norms of the query and the key inside the stacked projection result.
    for &(rows, cols, off) in &[(1usize, 2048usize, 0usize), (1, 4096, 0), (1, 5120, 0), (16, 128, 0), (8, 128, 16 * 128), (40, 128, 0), (3, 256, 40)] {
        let total = off + rows * cols + 64;
        let x = activations_f32(total, &mut rng);
        let w: Vec<f32> = (0..cols).map(|_| 0.5 + rng.unit().abs()).collect();
        let eps = 1e-6f32;
        let mut want = x.clone();
        for r in 0..rows {
            let span = off + r * cols..off + (r + 1) * cols;
            let mut y = vec![0f32; cols];
            rms_norm(&x[span.clone()], &w, eps, &mut y);
            want[span].copy_from_slice(&y);
        }
        let (xb, wb) = (g.device.upload(&x).unwrap(), g.device.upload(&w).unwrap());
        // Separate output buffer.
        let out = g.device.upload(&x).unwrap();
        g.q2.rms_norm_rows(&g.stream, &xb, off, &wb, &out, off, rows, cols, eps).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&out.to_vec().unwrap()), bits(&want), "norm {rows} x {cols} at {off}");
        // In place.
        g.q2.rms_norm_rows(&g.stream, &xb, off, &wb, &xb, off, rows, cols, eps).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&xb.to_vec().unwrap()), bits(&want), "in-place norm {rows} x {cols} at {off}");
    }
}

#[test]
fn swiglu_and_residual_add_match_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(37);
    for &n in &[8usize, 2048, 6144, 9728, 12288] {
        let gate_up: Vec<f32> = (0..2 * n).map(|i| rng.unit() * if i % 31 == 0 { 30.0 } else { 4.0 }).collect();
        let mut want = vec![0f32; n];
        swiglu(&gate_up[..n], &gate_up[n..], &mut want);
        let (gb, out) = (g.device.upload(&gate_up).unwrap(), g.device.alloc_zeroed::<f32>(n).unwrap());
        g.q2.swiglu(&g.stream, &gb, &out, n).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&out.to_vec().unwrap()), bits(&want), "swiglu, n = {n}");

        let h: Vec<f32> = (0..n).map(|_| rng.unit() * 8.0).collect();
        let r: Vec<f32> = (0..n).map(|_| rng.unit() * 3.0).collect();
        let want: Vec<f32> = h.iter().zip(&r).map(|(a, b)| a + b).collect();
        let (hb, rb) = (g.device.upload(&h).unwrap(), g.device.upload(&r).unwrap());
        g.q2.add(&g.stream, &hb, &rb, n).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&hb.to_vec().unwrap()), bits(&want), "add, n = {n}");
    }
}

struct RopeCase {
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    rope_dims: usize,
    mode: RopeMode,
}

#[test]
fn rope_and_cache_append_of_f32_input_match_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(41);
    let cache_len = 64usize;
    let cases = [
        RopeCase { q_heads: 16, kv_heads: 8, hd: 128, rope_dims: 128, mode: RopeMode::Neox },
        RopeCase { q_heads: 32, kv_heads: 8, hd: 128, rope_dims: 128, mode: RopeMode::Neox },
        RopeCase { q_heads: 12, kv_heads: 4, hd: 256, rope_dims: 64, mode: RopeMode::Neox },
        RopeCase { q_heads: 8, kv_heads: 2, hd: 128, rope_dims: 128, mode: RopeMode::Normal },
    ];
    for case in &cases {
        let RopeCase { q_heads, kv_heads, hd, rope_dims, mode } = *case;
        let rope = RopeConfig::plain(mode, rope_dims, 1_000_000.0, 4096);
        let (q_rows, kv_rows) = (q_heads * hd, kv_heads * hd);
        let qkv: Vec<f32> = (0..q_rows + 2 * kv_rows).map(|_| rng.unit() * 5.0).collect();
        let pos = 37usize;
        let (mut q, mut k) = (qkv[..q_rows].to_vec(), qkv[q_rows..q_rows + kv_rows].to_vec());
        let v = &qkv[q_rows + kv_rows..];
        let mut cache = Vec::new();
        rope_cache(pos, &rope, &mut cache);
        apply_rope_cached(&mut q, q_heads, hd, mode, &cache);
        apply_rope_cached(&mut k, kv_heads, hd, mode, &cache);
        let mut table = Vec::new();
        let mut c = Vec::new();
        for p in 0..cache_len {
            rope_cache(p, &rope, &mut c);
            table.extend_from_slice(&c);
        }
        let (qb, tb) = (g.device.upload(&qkv).unwrap(), g.device.upload(&table).unwrap());
        let pos_dev = g.device.upload(&[pos as i32]).unwrap();
        let q_out = g.device.alloc_zeroed::<f32>(q_rows).unwrap();
        let k_cache = g.device.alloc_zeroed::<u16>(kv_heads * cache_len * hd).unwrap();
        let v_cache = g.device.alloc_zeroed::<u16>(kv_heads * cache_len * hd).unwrap();
        let layout = RopeKvLayout {
            q_heads,
            kv_heads,
            head_dim: hd,
            rope_dims,
            mode: if mode == RopeMode::Neox { GpuRopeMode::HalfSplit } else { GpuRopeMode::Interleaved },
            cache_len,
        };
        g.q2.rope_kv(&g.stream, layout, &qb, &tb, &pos_dev, &q_out, &k_cache, &v_cache).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&q_out.to_vec().unwrap()), bits(&q), "q, {q_heads}x{hd} {mode:?} dims {rope_dims}");
        let (gk, gv) = (k_cache.to_vec().unwrap(), v_cache.to_vec().unwrap());
        for h in 0..kv_heads {
            let at = (h * cache_len + pos) * hd;
            let wk: Vec<u16> = k[h * hd..(h + 1) * hd].iter().map(|&x| f32_to_f16(x)).collect();
            let wv: Vec<u16> = v[h * hd..(h + 1) * hd].iter().map(|&x| f32_to_f16(x)).collect();
            assert_eq!(&gk[at..at + hd], &wk[..], "k head {h}, {mode:?}");
            assert_eq!(&gv[at..at + hd], &wv[..], "v head {h}, {mode:?}");
        }
    }
}

struct AttnCase {
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    cache_len: usize,
}

#[test]
fn attention_with_f32_accumulator_matches_the_cpu_including_the_split_kv_axis() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(23);
    let cases = [
        AttnCase { q_heads: 16, kv_heads: 8, hd: 128, cache_len: 4096 },
        AttnCase { q_heads: 12, kv_heads: 4, hd: 256, cache_len: 7936 },
        AttnCase { q_heads: 8, kv_heads: 2, hd: 64, cache_len: 1000 },
        AttnCase { q_heads: 8, kv_heads: 4, hd: 32, cache_len: 1000 },
        AttnCase { q_heads: 10, kv_heads: 2, hd: 128, cache_len: 800 },
        AttnCase { q_heads: 4, kv_heads: 1, hd: 256, cache_len: 511 },
    ];
    let contexts = [
        1usize, 2, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 300, 384, 511, 512, 513, 576, 700, 768, 769, 1000, 1023, 1024, 1025, 1537, 2047, 4000, 4097, 7000,
        7936,
    ];
    for case in &cases {
        let AttnCase { q_heads, kv_heads, hd, cache_len } = *case;
        let fill = cache_len;
        let mut cpu = KVCache::new(1, cache_len, kv_heads, hd);
        let mut kg = vec![0u16; kv_heads * cache_len * hd];
        let mut vg = vec![0u16; kv_heads * cache_len * hd];
        for p in 0..fill {
            let kscale = if p % 61 == 7 { 3.0 } else { 0.6 };
            let k: Vec<u16> = (0..kv_heads * hd).map(|_| f32_to_f16(rng.unit() * kscale)).collect();
            let v: Vec<u16> = (0..kv_heads * hd).map(|_| f32_to_f16(rng.unit() * 2.0)).collect();
            cpu.append(0, p, &k, &v);
            for h in 0..kv_heads {
                let at = (h * cache_len + p) * hd;
                kg[at..at + hd].copy_from_slice(&k[h * hd..(h + 1) * hd]);
                vg[at..at + hd].copy_from_slice(&v[h * hd..(h + 1) * hd]);
            }
        }
        let (kb, vb) = (g.device.upload(&kg).unwrap(), g.device.upload(&vg).unwrap());
        let q: Vec<f32> = (0..q_heads * hd).map(|_| rng.unit() * 3.0).collect();
        let qb = g.device.upload(&q).unwrap();
        let out = g.device.alloc_zeroed::<f32>(q_heads * hd).unwrap();
        let pos_dev = g.device.alloc_zeroed::<i32>(1).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let layout = AttentionLayout { q_heads, kv_heads, head_dim: hd, cache_len, max_len: cache_len, sliding_window: 0 };
        let ws = AttentionWorkspace::new(&g.device, q_heads, hd).unwrap();
        for &len in contexts.iter().filter(|&&l| l <= fill) {
            pos_dev.copy_from_host(&[(len - 1) as i32]).unwrap();
            g.layer.attention_f32(&g.stream, layout, scale, &kb, &vb, &qb, &out, &pos_dev, &ws).unwrap();
            g.stream.synchronize().unwrap();
            let got = out.to_vec().unwrap();
            let mut want = vec![0f32; q_heads * hd];
            let (mut vkq, mut acc) = (vec![0u16; hd], vec![0f32; hd]);
            for h in 0..q_heads {
                let qs = &q[h * hd..(h + 1) * hd];
                let q16: Vec<u16> = qs.iter().map(|&v| f32_to_f16(v)).collect();
                attend_head(&q16, qs, &cpu, 0, h / (q_heads / kv_heads), len, scale, &mut vkq, &mut acc, &mut want[h * hd..(h + 1) * hd], true);
            }
            assert_eq!(bits(&got), bits(&want), "F32 attention, {q_heads}/{kv_heads} heads of {hd}, cache {cache_len}, context {len}");
        }
    }
}

/// The pair layout of the batched projection (`kernels/prefill_q2.cu`) written out independently: [token][group of 20 blocks][lane][block in group], each pair
/// the four codes of the lane and the scale of the block.
fn activation_pairs(codes: &[i8], scales: &[f32], tokens: usize, cols: usize) -> Vec<u32> {
    let nb32 = cols / 32;
    let groups = nb32.div_ceil(20);
    let mut out = vec![0u32; activation_pair_words(tokens, cols)];
    for t in 0..tokens {
        for s in 0..nb32 {
            for j in 0..8 {
                let at = (((t * groups + s / 20) * 8 + j) * 20 + s % 20) * 2;
                let c = &codes[t * cols + s * 32 + 4 * j..t * cols + s * 32 + 4 * j + 4];
                out[at] = u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]);
                out[at + 1] = scales[t * nb32 + s].to_bits();
            }
        }
    }
    out
}

/// The batched quantization writes the CPU's codes and scales in the pair layout.
#[test]
fn batched_q8_0_quantization_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let batched = PrefillQ2::new(&g.device).unwrap();
    let mut rng = Rng(47);
    for &(tokens, cols) in &[(1usize, 32usize), (3, 640), (5, 672), (7, 2048), (2, 9728)] {
        let mut x = activations_f32(tokens * cols, &mut rng);
        // A zero block, a negative zero block, ties and a NaN.
        x[..32].fill(0.0);
        if x.len() > 96 {
            x[32..64].fill(-0.0);
            for (i, v) in x[64..96].iter_mut().enumerate() {
                *v = if i == 3 { f32::NAN } else { i as f32 * 0.5 + 0.25 };
            }
        }
        let (mut codes, mut scales) = (vec![0i8; tokens * cols], vec![0f32; tokens * cols / 32]);
        quantize_q8_0_scalar(&x, &mut codes, &mut scales);
        let xb = g.device.upload(&x).unwrap();
        let out = g.device.alloc_zeroed::<u32>(activation_pair_words(tokens, cols)).unwrap();
        batched.quantize(&g.stream, &xb, &out, tokens, cols).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(out.to_vec().unwrap(), activation_pairs(&codes, &scales, tokens, cols), "{tokens} x {cols}");
    }
}

/// The batched projection against the CPU kernel, token by token: token counts around every tile (rows x tokens per thread), shapes whose columns end in a
/// partial group of blocks (and in a partial block of 160 trits), extreme activations and scales, and the shapes of a real model.
#[test]
fn batched_block_scaled_projection_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let batched = PrefillQ2::new(&g.device).unwrap();
    let mut rng = Rng(41);
    let shapes = [(1usize, 64usize), (32, 128), (5, 192), (33, 640), (96, 704), (64, 2048), (300, 3072), (4096, 2048), (2048, 6144)];
    for &(rows, cols) in &shapes {
        let trits: Vec<i8> = (0..rows * cols).map(|_| rng.trit()).collect();
        let packed = pack_matrix(&trits, rows, cols);
        let w_scales: Vec<f32> = (0..rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
        let w_f16: Vec<u16> = w_scales.iter().map(|&s| f32_to_f16(s)).collect();
        let m = BlockScaledMatrix::new(&g.device, &packed, &w_f16, rows, cols).unwrap();
        let token_counts: &[usize] = if rows >= 2048 { &[37] } else { &[1, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 70] };
        for &tokens in token_counts {
            // Token 0 holds extreme codes and large scales, the others random activations.
            let (mut acts, mut scales) = (vec![0i8; tokens * cols], vec![0f32; tokens * (cols / 32)]);
            for t in 0..tokens {
                let x = activations_f32(cols, &mut rng);
                quantize_q8_0_scalar(&x, &mut acts[t * cols..(t + 1) * cols], &mut scales[t * (cols / 32)..(t + 1) * (cols / 32)]);
            }
            for (i, a) in acts[..cols].iter_mut().enumerate() {
                *a = if i % 2 == 0 { -128 } else { 127 };
            }
            let pairs = g.device.upload(&activation_pairs(&acts, &scales, tokens, cols)).unwrap();
            let mut want = vec![0f32; tokens * rows];
            for t in 0..tokens {
                gemv_block_scaled_1xn(&packed, &w_scales, &acts[t * cols..(t + 1) * cols], &scales[t * (cols / 32)..(t + 1) * (cols / 32)], rows, cols,
                    &mut want[t * rows..(t + 1) * rows]);
            }
            for tt in [(2usize, 16usize), (4, 8), (4, 4)] {
                let out = g.device.alloc_zeroed::<f32>(tokens * rows).unwrap();
                batched.gemm_with(&g.stream, tt, &m, tokens, &pairs, &out).unwrap();
                g.stream.synchronize().unwrap();
                let got = out.to_vec().unwrap();
                for t in 0..tokens {
                    assert_eq!(bits(&got[t * rows..(t + 1) * rows]), bits(&want[t * rows..(t + 1) * rows]), "{rows}x{cols}, {tokens} tokens, tile {tt:?}, token {t}");
                }
            }
        }
    }
}

#[test]
fn fast_batched_head_norm_matches_exact_within_tolerance() {
    let Some(g) = gpu() else { return };
    let batched = PrefillQ2::new(&g.device).unwrap();
    let mut rng = Rng(419);
    let (tokens, heads, cols, offset) = (7usize, 8usize, 128usize, 128usize);
    let stride = offset + heads * cols + cols;
    let values = activations_f32(tokens * stride, &mut rng);
    let weights: Vec<f32> = (0..cols).map(|_| 1.0 + rng.unit() * 0.5).collect();
    let wb = g.device.upload(&weights).unwrap();
    let exact = g.device.upload(&values).unwrap();
    let fast = g.device.upload(&values).unwrap();
    batched.rms_norm_heads(&g.stream, tokens, &exact, offset, stride, &wb, heads, cols, 1e-6).unwrap();
    batched.rms_norm_heads_fast(&g.stream, tokens, &fast, offset, stride, &wb, heads, cols, 1e-6).unwrap();
    g.stream.synchronize().unwrap();
    let (exact, fast) = (exact.to_vec().unwrap(), fast.to_vec().unwrap());
    for t in 0..tokens {
        for i in 0..stride {
            let at = t * stride + i;
            if (offset..offset + heads * cols).contains(&i) {
                assert!((exact[at] - fast[at]).abs() <= 2e-5 * exact[at].abs().max(1.0), "token {t}, index {i}");
            } else {
                assert_eq!(fast[at].to_bits(), values[at].to_bits(), "untouched value at {at}");
            }
        }
    }
}

/// The batched layer kernels (head norms, rotary embedding with the cache append, SwiGLU) against the single-token kernels, which the tests above check
/// against the CPU.
#[test]
fn batched_block_scaled_layer_kernels_equal_the_single_token_kernels() {
    let Some(g) = gpu() else { return };
    let batched = PrefillQ2::new(&g.device).unwrap();
    let mut rng = Rng(43);
    let (tokens, qh, kvh, hd) = (9usize, 4usize, 2usize, 64usize);
    let (rows, cache_len, rope_dims) = ((qh + 2 * kvh) * hd, 64usize, 32usize);
    let qkv: Vec<f32> = activations_f32(tokens * rows, &mut rng);
    let weights: Vec<f32> = (0..hd).map(|_| 1.0 + rng.unit() * 0.5).collect();
    let wb = g.device.upload(&weights).unwrap();

    // Head norms of the q heads and of the k heads of every token.
    let x = g.device.upload(&qkv).unwrap();
    batched.rms_norm_heads(&g.stream, tokens, &x, 0, rows, &wb, qh, hd, 1e-6).unwrap();
    batched.rms_norm_heads(&g.stream, tokens, &x, qh * hd, rows, &wb, kvh, hd, 1e-6).unwrap();
    g.stream.synchronize().unwrap();
    let normed = x.to_vec().unwrap();
    for t in 0..tokens {
        let one = g.device.upload(&qkv[t * rows..(t + 1) * rows]).unwrap();
        g.q2.rms_norm_rows(&g.stream, &one, 0, &wb, &one, 0, qh, hd, 1e-6).unwrap();
        g.q2.rms_norm_rows(&g.stream, &one, qh * hd, &wb, &one, qh * hd, kvh, hd, 1e-6).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&normed[t * rows..(t + 1) * rows]), bits(&one.to_vec().unwrap()), "norm of token {t}");
    }

    // Rotary embedding and cache append at distinct positions.
    let table: Vec<f32> = (0..cache_len * rope_dims).map(|_| rng.unit()).collect();
    let cs = g.device.upload(&table).unwrap();
    for mode in [GpuRopeMode::Interleaved, GpuRopeMode::HalfSplit] {
        let layout = RopeKvLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, rope_dims, mode, cache_len };
        let positions: Vec<i32> = (0..tokens as i32).map(|t| 3 + 5 * t).collect();
        let pos = g.device.upload(&positions).unwrap();
        let q_out = g.device.alloc_zeroed::<f32>(tokens * qh * hd).unwrap();
        let (kb, vb) = (g.device.alloc_zeroed::<u16>(kvh * cache_len * hd).unwrap(), g.device.alloc_zeroed::<u16>(kvh * cache_len * hd).unwrap());
        batched.rope_kv(&g.stream, tokens, layout, &x, &cs, &pos, &q_out, &kb, &vb).unwrap();
        let (kc, vc) = (g.device.alloc_zeroed::<u16>(kvh * cache_len * hd).unwrap(), g.device.alloc_zeroed::<u16>(kvh * cache_len * hd).unwrap());
        let mut q_want = Vec::new();
        for (t, &p) in positions.iter().enumerate() {
            let one = g.device.upload(&normed[t * rows..(t + 1) * rows]).unwrap();
            let one_pos = g.device.upload(&[p]).unwrap();
            let one_q = g.device.alloc_zeroed::<f32>(qh * hd).unwrap();
            g.q2.rope_kv(&g.stream, layout, &one, &cs, &one_pos, &one_q, &kc, &vc).unwrap();
            g.stream.synchronize().unwrap();
            q_want.extend(one_q.to_vec().unwrap());
        }
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&q_out.to_vec().unwrap()), bits(&q_want), "rotated queries, {mode:?}");
        assert_eq!(kb.to_vec().unwrap(), kc.to_vec().unwrap(), "key cache, {mode:?}");
        assert_eq!(vb.to_vec().unwrap(), vc.to_vec().unwrap(), "value cache, {mode:?}");
    }

    // SwiGLU.
    let n = 520usize;
    let gate_up = activations_f32(tokens * 2 * n, &mut rng);
    let gu = g.device.upload(&gate_up).unwrap();
    let out = g.device.alloc_zeroed::<f32>(tokens * n).unwrap();
    batched.swiglu(&g.stream, tokens, &gu, &out, n).unwrap();
    g.stream.synchronize().unwrap();
    let got = out.to_vec().unwrap();
    for t in 0..tokens {
        let one = g.device.upload(&gate_up[t * 2 * n..(t + 1) * 2 * n]).unwrap();
        let one_out = g.device.alloc_zeroed::<f32>(n).unwrap();
        g.q2.swiglu(&g.stream, &one, &one_out, n).unwrap();
        g.stream.synchronize().unwrap();
        assert_eq!(bits(&got[t * n..(t + 1) * n]), bits(&one_out.to_vec().unwrap()), "swiglu of token {t}");
    }
}

#[test]
fn q4_0_q6_k_and_q8_k_quant_match_the_cpu() {
    use quintrit_cuda::{Q4_0Matrix, Q6KMatrix, QuantKernels};
    use quintrit_runtime::quant::{dot_q4_0_q8_0, dot_q6_k_q8_k, quantize_q8_k};

    let Some(g) = gpu() else { return };
    let qk = QuantKernels::new(&g.device).unwrap();
    let mut rng = Rng(41);

    let rows = 67usize;
    let cols = 768usize; // divisible by 32 and 256
    let x: Vec<f32> = activations_f32(cols, &mut rng);

    // 1. Q4_0 GEMV bit-identical to CPU dot_q4_0_q8_0
    let nb32 = cols / 32;
    let mut w4_qs = Vec::with_capacity(rows * (cols / 2));
    let mut w4_sc_f16 = Vec::with_capacity(rows * nb32);
    let mut w4_sc_f32 = Vec::with_capacity(rows * nb32);
    for r in 0..rows {
        for b in 0..nb32 {
            let s = f32_to_f16(0.01 * ((b % 7 + r % 3 + 1) as f32) * if r % 2 == 0 { 1.0 } else { -1.0 });
            w4_sc_f16.push(s);
            w4_sc_f32.push(f16_to_f32(s));
            for k in 0..16 {
                w4_qs.push((((rng.next() + k as u64) & 0xFF) as u8));
            }
        }
    }
    let mat4 = Q4_0Matrix::new(&g.device, &w4_qs, &w4_sc_f16, rows, cols).unwrap();
    let xb = g.device.upload(&x).unwrap();
    let d_qs = g.device.alloc_zeroed::<i8>(cols).unwrap();
    let d_ad = g.device.alloc_zeroed::<f32>(nb32).unwrap();
    let d_out4 = g.device.alloc_zeroed::<f32>(rows).unwrap();
    g.q2.quantize(&g.stream, &xb, &d_qs, &d_ad, cols).unwrap();
    qk.gemv_q4_0(&g.stream, &mat4, &d_qs, &d_ad, &d_out4).unwrap();
    g.stream.synchronize().unwrap();
    let got4 = d_out4.to_vec().unwrap();

    let (mut cq8, mut cad) = (vec![0i8; cols], vec![0.0f32; nb32]);
    quantize_q8_0_scalar(&x, &mut cq8, &mut cad);
    let want4: Vec<f32> = (0..rows)
        .map(|r| dot_q4_0_q8_0(&w4_qs[r * (cols / 2)..(r + 1) * (cols / 2)], &w4_sc_f32[r * nb32..(r + 1) * nb32], &cq8, &cad))
        .collect();
    assert_eq!(bits(&got4), bits(&want4), "GPU gemv_q4_0 vs CPU dot_q4_0_q8_0");

    // 2. Q8_K quantization + Q6_K GEMV bit-identical to CPU quantize_q8_k + dot_q6_k_q8_k
    let nbk = cols / 256;
    let d_qk_qs = g.device.alloc_zeroed::<i8>(cols).unwrap();
    let d_qk_bs = g.device.alloc_zeroed::<i16>(nbk * 16).unwrap();
    let d_qk_d = g.device.alloc_zeroed::<f32>(nbk).unwrap();
    qk.q8_k_quant(&g.stream, &xb, &d_qk_qs, &d_qk_bs, &d_qk_d, cols).unwrap();

    let mut w6_ql = Vec::with_capacity(rows * nbk * 128);
    let mut w6_qh = Vec::with_capacity(rows * nbk * 64);
    let mut w6_sc = Vec::with_capacity(rows * nbk * 16);
    let mut w6_d_f16 = Vec::with_capacity(rows * nbk);
    let mut w6_d_f32 = Vec::with_capacity(rows * nbk);
    for r in 0..rows {
        for b in 0..nbk {
            for k in 0..128 {
                w6_ql.push(((rng.next() + k as u64) & 0xFF) as u8);
            }
            for k in 0..64 {
                w6_qh.push(((rng.next() + k as u64) & 0xFF) as u8);
            }
            for k in 0..16 {
                w6_sc.push((((r + k * 7 + b * 3) as i32 % 60) - 30) as i8);
            }
            let h = f32_to_f16(0.015 * ((b + 1) as f32));
            w6_d_f16.push(h);
            w6_d_f32.push(f16_to_f32(h));
        }
    }
    let mat6 = Q6KMatrix::new(&g.device, &w6_ql, &w6_qh, &w6_sc, &w6_d_f16, rows, cols).unwrap();
    let d_out6 = g.device.alloc_zeroed::<f32>(rows).unwrap();
    qk.gemv_q6_k(&g.stream, &mat6, &d_qk_qs, &d_qk_bs, &d_qk_d, &d_out6).unwrap();
    g.stream.synchronize().unwrap();

    let mut c_qk_qs = vec![0i8; cols];
    let mut c_qk_bs = vec![0i16; nbk * 16];
    let mut c_qk_d = vec![0.0f32; nbk];
    quantize_q8_k(&x, &mut c_qk_qs, &mut c_qk_bs, &mut c_qk_d);
    assert_eq!(d_qk_qs.to_vec().unwrap(), c_qk_qs, "Q8_K codes");
    assert_eq!(d_qk_bs.to_vec().unwrap(), c_qk_bs, "Q8_K bsums");
    assert_eq!(bits(&d_qk_d.to_vec().unwrap()), bits(&c_qk_d), "Q8_K d");

    let got6 = d_out6.to_vec().unwrap();
    let want6: Vec<f32> = (0..rows)
        .map(|r| {
            let b0 = r * nbk;
            dot_q6_k_q8_k(
                &w6_ql[b0 * 128..(b0 + nbk) * 128],
                &w6_qh[b0 * 64..(b0 + nbk) * 64],
                &w6_sc[b0 * 16..(b0 + nbk) * 16],
                &w6_d_f32[b0..b0 + nbk],
                &c_qk_qs,
                &c_qk_bs,
                &c_qk_d,
            )
        })
        .collect();
    assert_eq!(bits(&got6), bits(&want6), "GPU gemv_q6_k vs CPU dot_q6_k_q8_k");
}

#[test]
fn quant_bias_and_relu2_helpers_match_the_cpu() {
    use quintrit_cuda::QuantKernels;
    let Some(g) = gpu() else { return };
    let qk = QuantKernels::new(&g.device).unwrap();
    let mut rng = Rng(55);

    let (tokens, q_dim, kv_dim) = (4usize, 64usize, 32usize);
    let total = q_dim + 2 * kv_dim;
    let qkv_i32: Vec<i32> = (0..tokens * total).map(|_| (rng.next() % 5000) as i32 - 2500).collect();
    let act_scales: Vec<f32> = (0..tokens).map(|i| 1.5 + i as f32 * 0.25).collect();
    let bias: Vec<f32> = (0..total).map(|_| rng.unit() * 0.5).collect();
    let (ws_q, ws_k, ws_v) = (0.25f32, 0.5f32, 0.125f32);

    let d_qkv = g.device.upload(&qkv_i32).unwrap();
    let d_sc = g.device.upload(&act_scales).unwrap();
    let d_bias = g.device.upload(&bias).unwrap();
    let d_out = g.device.alloc_zeroed::<f32>(tokens * total).unwrap();
    qk.post_scale_bias_qkv(&g.stream, &d_qkv, &d_sc, (ws_q, ws_k, ws_v), Some(&d_bias), &d_out, q_dim, kv_dim, tokens).unwrap();
    g.stream.synchronize().unwrap();
    let got_qkv = d_out.to_vec().unwrap();
    let mut want_qkv = vec![0.0f32; tokens * total];
    for t in 0..tokens {
        let s = act_scales[t];
        for i in 0..total {
            let ws = if i < q_dim { ws_q } else if i < q_dim + kv_dim { ws_k } else { ws_v };
            want_qkv[t * total + i] = qkv_i32[t * total + i] as f32 * (ws / s) + bias[i];
        }
    }
    assert_eq!(bits(&got_qkv), bits(&want_qkv), "post_scale_bias_qkv");

    // ReLU^2 batched helper
    let inter = 128usize;
    let gu: Vec<f32> = activations_f32(tokens * 2 * inter, &mut rng);
    let d_gu = g.device.upload(&gu).unwrap();
    let d_relu_out = g.device.alloc_zeroed::<f32>(tokens * inter).unwrap();
    qk.relu2_f32(&g.stream, &d_gu, &d_relu_out, inter, tokens).unwrap();
    g.stream.synchronize().unwrap();
    let got_r = d_relu_out.to_vec().unwrap();
    let mut want_r = vec![0.0f32; tokens * inter];
    for t in 0..tokens {
        for i in 0..inter {
            let g_val = gu[t * 2 * inter + i].max(0.0);
            want_r[t * inter + i] = (g_val * g_val) * gu[t * 2 * inter + inter + i];
        }
    }
    assert_eq!(bits(&got_r), bits(&want_r), "relu2_f32");
}

#[test]
fn gpu_new_dense_features_match_cpu_bit_for_bit() {
    use quintrit_format::{
        GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I2_S, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
    use quintrit_runtime::engine::InferenceEngine;
    use quintrit_runtime::ops::f32_to_bf16;
    use std::io::Write;

    let Some(_) = gpu() else { return };

    enum SynMeta<'a> {
        Str(&'a str),
        U32(u32),
        F32(f32),
        StrArr(&'a [&'a str]),
    }
    struct SynTensor {
        name: String,
        shape: Vec<u64>,
        ty: u32,
        data: Vec<u8>,
    }
    let write_gguf = |tag: &str, metas: &[(&str, SynMeta<'_>)], tensors: &[SynTensor]| -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("quintrit_gpu_syn");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("{tag}_{}.gguf", std::process::id()));
        let mut f = std::fs::File::create(&path).unwrap();
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(metas.len() as u64).to_le_bytes());
        for (k, v) in metas {
            write_str(&mut hdr, k);
            match v {
                SynMeta::Str(s) => {
                    hdr.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut hdr, s);
                }
                SynMeta::U32(x) => {
                    hdr.extend_from_slice(&4u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                SynMeta::F32(x) => {
                    hdr.extend_from_slice(&6u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                SynMeta::StrArr(arr) => {
                    hdr.extend_from_slice(&9u32.to_le_bytes());
                    hdr.extend_from_slice(&8u32.to_le_bytes());
                    hdr.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in *arr {
                        write_str(&mut hdr, s);
                    }
                }
            }
        }
        let mut off = 0u64;
        for t in tensors {
            write_str(&mut hdr, &t.name);
            hdr.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for &d in &t.shape {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&t.ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off += (t.data.len().div_ceil(32) * 32) as u64;
        }
        let pad = (32 - (hdr.len() % 32)) % 32;
        hdr.resize(hdr.len() + pad, 0);
        f.write_all(&hdr).unwrap();
        for t in tensors {
            f.write_all(&t.data).unwrap();
            let p = (32 - (t.data.len() % 32)) % 32;
            if p > 0 {
                f.write_all(&vec![0u8; p]).unwrap();
            }
        }
        path
    };

    let make_f32 = |n: usize, seed: f32| -> Vec<u8> {
        (0..n).flat_map(|i| (seed + ((i as i32 % 11) - 5) as f32 * 0.03).to_le_bytes()).collect()
    };
    let make_f16 = |n: usize, seed: f32| -> Vec<u8> {
        (0..n).flat_map(|i| f32_to_f16(seed + ((i as i32 % 11) - 5) as f32 * 0.02).to_le_bytes()).collect()
    };
    let make_bf16 = |n: usize, seed: f32| -> Vec<u8> {
        (0..n).flat_map(|i| f32_to_bf16(seed + ((i as i32 % 11) - 5) as f32 * 0.02).to_le_bytes()).collect()
    };
    let make_i2s = |rows: usize, cols: usize, pat: u8| -> Vec<u8> {
        let mut out = vec![pat; rows * cols / 4];
        out.extend_from_slice(&0.5f32.to_le_bytes());
        out
    };
    let make_q2 = |rows: usize, cols: usize| -> Vec<u8> {
        const TERNARY_BYTES: [u8; 7] = [0x00, 0x55, 0xAA, 0x12, 0x48, 0x84, 0x21];
        let nb = rows * cols / 64;
        let mut out = Vec::with_capacity(nb * 18);
        for b in 0..nb {
            out.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
            out.resize(out.len() + 16, TERNARY_BYTES[b % TERNARY_BYTES.len()]);
        }
        out
    };
    let make_q8 = |rows: usize, cols: usize| -> Vec<u8> {
        let nb = rows * cols / 32;
        let mut out = Vec::with_capacity(nb * 34);
        for b in 0..nb {
            out.extend_from_slice(&f32_to_f16(0.05).to_le_bytes());
            for j in 0..32 {
                out.push((((b + j * 3) % 40) as i32 - 20) as i8 as u8);
            }
        }
        out
    };
    let make_q4 = |rows: usize, cols: usize| -> Vec<u8> {
        let nb = rows * cols / 32;
        let mut out = Vec::with_capacity(nb * 18);
        for b in 0..nb {
            out.extend_from_slice(&f32_to_f16(0.1).to_le_bytes());
            out.resize(out.len() + 16, ((b % 15) as u8) | (((b + 3) % 15) as u8) << 4);
        }
        out
    };
    let make_q6k = |rows: usize, cols: usize| -> Vec<u8> {
        let nb = rows * cols / 256;
        let mut out = Vec::with_capacity(nb * 210);
        for b in 0..nb {
            let mut blk = vec![0x23u8; 210];
            blk[192..208].fill(7u8);
            blk[208..210].copy_from_slice(&f32_to_f16(0.02 + (b % 3) as f32 * 0.01).to_le_bytes());
            out.extend_from_slice(&blk);
        }
        out
    };

    let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32usize, 256usize, 256usize, 4usize, 2usize, 64usize);
    let (q_dim, kv_dim) = (heads * head_dim, kv_heads * head_dim);
    let toks = [
        "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12", "t13", "t14", "t15",
        "t16", "t17", "t18", "t19", "t20", "t21", "t22", "t23", "t24", "t25", "t26", "t27", "t28", "t29", "t30", "t31",
    ];
    let prompt = [1u32, 3, 5, 7];

    let verify_cpu_vs_gpu = |path: &std::path::Path, label: &str| {
        let mut cpu = InferenceEngine::load_from_gguf(path, 2, None).unwrap();
        let mut gpu_eng = InferenceEngine::load_from_gguf_on_gpu_with_mode(path, 0, Some(64), quintrit_runtime::GpuMode::Exact).unwrap();

        let mut want = vec![0.0f32; vocab];
        for (p, &t) in prompt.iter().enumerate() {
            if p + 1 == prompt.len() {
                cpu.forward_token(t, p, &mut want).unwrap();
            } else {
                cpu.prefill_token(t, p).unwrap();
            }
        }

        // Token-by-token on GPU
        let mut got_seq = vec![0.0f32; vocab];
        for (p, &t) in prompt.iter().enumerate() {
            if p + 1 == prompt.len() {
                gpu_eng.forward_token(t, p, &mut got_seq).unwrap();
            } else {
                gpu_eng.prefill_token(t, p).unwrap();
            }
        }
        assert_eq!(bits(&got_seq), bits(&want), "{label}: GPU seq vs CPU");

        // Batched prefill on GPU
        gpu_eng.kv_cache.reset();
        let mut got_batch = vec![0.0f32; vocab];
        gpu_eng.prefill_tokens(&prompt[..3], 0).unwrap();
        gpu_eng.forward_token(prompt[3], 3, &mut got_batch).unwrap();
        assert_eq!(bits(&got_batch), bits(&want), "{label}: GPU batch vs CPU");
    };

    // Case 1: I2_S + Qwen2 + QK-Norm + attention biases + Q4_0 embed + Q6_K head + BF16/F16 1D norms/biases
    let p1 = write_gguf(
        "gpu_i2s_qwen2",
        &[
            ("general.architecture", SynMeta::Str("qwen2")),
            ("qwen2.vocab_size", SynMeta::U32(vocab as u32)),
            ("qwen2.embedding_length", SynMeta::U32(hidden as u32)),
            ("qwen2.feed_forward_length", SynMeta::U32(inter as u32)),
            ("qwen2.block_count", SynMeta::U32(1)),
            ("qwen2.attention.head_count", SynMeta::U32(heads as u32)),
            ("qwen2.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
            ("qwen2.context_length", SynMeta::U32(64)),
            ("qwen2.rope.freq_base", SynMeta::F32(1000000.0)),
            ("tokenizer.ggml.model", SynMeta::Str("gpt2")),
            ("tokenizer.ggml.tokens", SynMeta::StrArr(&toks)),
        ],
        &[
            SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q4_0, data: make_q4(vocab, hidden) },
            SynTensor { name: "output.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q6_K, data: make_q6k(vocab, hidden) },
            SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_BF16, data: make_bf16(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F16, data: make_f16(hidden, 1.0) },
            SynTensor { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_q_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_BF16, data: make_bf16(head_dim, 0.9) },
            SynTensor { name: "blk.0.attn_k_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_F16, data: make_f16(head_dim, 1.1) },
            SynTensor { name: "blk.0.attn_q.bias".into(), shape: vec![q_dim as u64], ty: GGML_TYPE_BF16, data: make_bf16(q_dim, 0.02) },
            SynTensor { name: "blk.0.attn_k.bias".into(), shape: vec![kv_dim as u64], ty: GGML_TYPE_F16, data: make_f16(kv_dim, -0.02) },
            SynTensor { name: "blk.0.attn_v.bias".into(), shape: vec![kv_dim as u64], ty: GGML_TYPE_F32, data: make_f32(kv_dim, 0.03) },
            SynTensor { name: "blk.0.attn_output.bias".into(), shape: vec![hidden as u64], ty: GGML_TYPE_BF16, data: make_bf16(hidden, 0.01) },
            SynTensor { name: "blk.0.attn_q.weight".into(), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2s(q_dim, hidden, 0xAA) },
            SynTensor { name: "blk.0.attn_k.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2s(kv_dim, hidden, 0x55) },
            SynTensor { name: "blk.0.attn_v.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_I2_S, data: make_i2s(kv_dim, hidden, 0xAA) },
            SynTensor { name: "blk.0.attn_output.weight".into(), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_I2_S, data: make_i2s(hidden, q_dim, 0xAA) },
            SynTensor { name: "blk.0.ffn_gate.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_I2_S, data: make_i2s(inter, hidden, 0xAA) },
            SynTensor { name: "blk.0.ffn_up.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_I2_S, data: make_i2s(inter, hidden, 0x55) },
            SynTensor { name: "blk.0.ffn_down.weight".into(), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_I2_S, data: make_i2s(hidden, inter, 0xAA) },
        ],
    );
    verify_cpu_vs_gpu(&p1, "I2_S_Qwen2_QKNorm_Bias_Q4_Q6K");
    let _ = std::fs::remove_file(&p1);

    // Case 2: Q2_0 + BitNetB158 (Relu2 + Sub-LN) + attn biases + Q8_0 embed + BF16 head
    let p2 = write_gguf(
        "gpu_q2_bitnet_subln",
        &[
            ("general.architecture", SynMeta::Str("bitnet-b1.58")),
            ("bitnet-b1.58.vocab_size", SynMeta::U32(vocab as u32)),
            ("bitnet-b1.58.embedding_length", SynMeta::U32(hidden as u32)),
            ("bitnet-b1.58.feed_forward_length", SynMeta::U32(inter as u32)),
            ("bitnet-b1.58.block_count", SynMeta::U32(1)),
            ("bitnet-b1.58.attention.head_count", SynMeta::U32(heads as u32)),
            ("bitnet-b1.58.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
            ("bitnet-b1.58.context_length", SynMeta::U32(64)),
            ("tokenizer.ggml.model", SynMeta::Str("gpt2")),
            ("tokenizer.ggml.tokens", SynMeta::StrArr(&toks)),
        ],
        &[
            SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_Q8_0, data: make_q8(vocab, hidden) },
            SynTensor { name: "output.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_BF16, data: make_bf16(vocab * hidden, 0.2) },
            SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_sub_norm.weight".into(), shape: vec![q_dim as u64], ty: GGML_TYPE_F32, data: make_f32(q_dim, 0.9) },
            SynTensor { name: "blk.0.ffn_sub_norm.weight".into(), shape: vec![inter as u64], ty: GGML_TYPE_F32, data: make_f32(inter, 1.1) },
            SynTensor { name: "blk.0.attn_q.bias".into(), shape: vec![q_dim as u64], ty: GGML_TYPE_F32, data: make_f32(q_dim, 0.02) },
            SynTensor { name: "blk.0.attn_q.weight".into(), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(q_dim, hidden) },
            SynTensor { name: "blk.0.attn_k.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) },
            SynTensor { name: "blk.0.attn_v.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) },
            SynTensor { name: "blk.0.attn_output.weight".into(), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, q_dim) },
            SynTensor { name: "blk.0.ffn_gate.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) },
            SynTensor { name: "blk.0.ffn_up.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) },
            SynTensor { name: "blk.0.ffn_down.weight".into(), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, inter) },
        ],
    );
    verify_cpu_vs_gpu(&p2, "Q2_0_BitNet_SubLN_Relu2_Bias_Q8_BF16");
    let _ = std::fs::remove_file(&p2);

    // Case 3: Q2_0 + Qwen3 + QK-Norm + tied F16 token_embd.weight (F16 embeddings and F16 output head)
    let p3 = write_gguf(
        "gpu_q2_qwen3_f16emb",
        &[
            ("general.architecture", SynMeta::Str("qwen3")),
            ("qwen3.vocab_size", SynMeta::U32(vocab as u32)),
            ("qwen3.embedding_length", SynMeta::U32(hidden as u32)),
            ("qwen3.feed_forward_length", SynMeta::U32(inter as u32)),
            ("qwen3.block_count", SynMeta::U32(1)),
            ("qwen3.attention.head_count", SynMeta::U32(heads as u32)),
            ("qwen3.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
            ("qwen3.context_length", SynMeta::U32(64)),
            ("qwen3.rope.freq_base", SynMeta::F32(1000000.0)),
            ("tokenizer.ggml.model", SynMeta::Str("gpt2")),
            ("tokenizer.ggml.tokens", SynMeta::StrArr(&toks)),
        ],
        &[
            SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_F16, data: make_f16(vocab * hidden, 0.2) },
            SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
            SynTensor { name: "blk.0.attn_q_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_F32, data: make_f32(head_dim, 0.9) },
            SynTensor { name: "blk.0.attn_k_norm.weight".into(), shape: vec![head_dim as u64], ty: GGML_TYPE_F32, data: make_f32(head_dim, 1.1) },
            SynTensor { name: "blk.0.attn_q.weight".into(), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(q_dim, hidden) },
            SynTensor { name: "blk.0.attn_k.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) },
            SynTensor { name: "blk.0.attn_v.weight".into(), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) },
            SynTensor { name: "blk.0.attn_output.weight".into(), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, q_dim) },
            SynTensor { name: "blk.0.ffn_gate.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) },
            SynTensor { name: "blk.0.ffn_up.weight".into(), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) },
            SynTensor { name: "blk.0.ffn_down.weight".into(), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, inter) },
        ],
    );
    verify_cpu_vs_gpu(&p3, "Q2_0_Qwen3_TiedF16");
    let _ = std::fs::remove_file(&p3);

    // Case 4: Q2_0 + Gemma3 (embedding sqrt(hidden) scaling, GeGLU, QK-Norm, post_attention_norm, post_ffw_norm,
    // sliding_window=2, dual RoPE: 10000.0 on SWA layers and rope_theta on layer 5) + tied F16 token_embd.weight
    let mut g3_tensors = vec![
        SynTensor { name: "token_embd.weight".into(), shape: vec![hidden as u64, vocab as u64], ty: GGML_TYPE_F16, data: make_f16(vocab * hidden, 0.2) },
        SynTensor { name: "output_norm.weight".into(), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) },
    ];
    for l in 0..6usize {
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_norm.weight"), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.ffn_norm.weight"), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.0) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.post_attention_norm.weight"), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 0.95) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.post_ffw_norm.weight"), shape: vec![hidden as u64], ty: GGML_TYPE_F32, data: make_f32(hidden, 1.05) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_q_norm.weight"), shape: vec![head_dim as u64], ty: GGML_TYPE_F32, data: make_f32(head_dim, 0.9) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_k_norm.weight"), shape: vec![head_dim as u64], ty: GGML_TYPE_F32, data: make_f32(head_dim, 1.1) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_q.weight"), shape: vec![hidden as u64, q_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(q_dim, hidden) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_k.weight"), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_v.weight"), shape: vec![hidden as u64, kv_dim as u64], ty: GGML_TYPE_Q2_0, data: make_q2(kv_dim, hidden) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.attn_output.weight"), shape: vec![q_dim as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, q_dim) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.ffn_gate.weight"), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.ffn_up.weight"), shape: vec![hidden as u64, inter as u64], ty: GGML_TYPE_Q2_0, data: make_q2(inter, hidden) });
        g3_tensors.push(SynTensor { name: format!("blk.{l}.ffn_down.weight"), shape: vec![inter as u64, hidden as u64], ty: GGML_TYPE_Q2_0, data: make_q2(hidden, inter) });
    }
    let p4 = write_gguf(
        "gpu_q2_gemma3_tiedf16",
        &[
            ("general.architecture", SynMeta::Str("gemma3")),
            ("gemma3.vocab_size", SynMeta::U32(vocab as u32)),
            ("gemma3.embedding_length", SynMeta::U32(hidden as u32)),
            ("gemma3.feed_forward_length", SynMeta::U32(inter as u32)),
            ("gemma3.block_count", SynMeta::U32(6)),
            ("gemma3.attention.head_count", SynMeta::U32(heads as u32)),
            ("gemma3.attention.head_count_kv", SynMeta::U32(kv_heads as u32)),
            ("gemma3.attention.sliding_window", SynMeta::U32(2)),
            ("gemma3.context_length", SynMeta::U32(64)),
            ("gemma3.rope.freq_base", SynMeta::F32(1000000.0)),
            ("tokenizer.ggml.model", SynMeta::Str("gpt2")),
            ("tokenizer.ggml.tokens", SynMeta::StrArr(&toks)),
        ],
        &g3_tensors,
    );
    verify_cpu_vs_gpu(&p4, "Q2_0_Gemma3_SWA_PostNorm_GeGLU_TiedF16");
    // Also exercise Gemma3 batched GPU prefill in Fast mode (act_mode = 3 + post norms + SWA + dual RoPE).
    let mut g3_fast = InferenceEngine::load_from_gguf_on_gpu_with_mode(&p4, 0, Some(64), quintrit_runtime::GpuMode::Fast).unwrap();
    assert!(g3_fast.batched_prefill(), "Gemma3 Q2 batched GPU prefill should be enabled");
    let mut got_fast_seq = vec![0.0f32; vocab];
    for (p, &t) in prompt.iter().enumerate() {
        if p + 1 == prompt.len() {
            g3_fast.forward_token(t, p, &mut got_fast_seq).unwrap();
        } else {
            g3_fast.prefill_token(t, p).unwrap();
        }
    }
    g3_fast.kv_cache.reset();
    let mut got_fast_batch = vec![0.0f32; vocab];
    g3_fast.prefill_tokens(&prompt[..3], 0).unwrap();
    g3_fast.forward_token(prompt[3], 3, &mut got_fast_batch).unwrap();
    for (i, (&a, &b)) in got_fast_batch.iter().zip(&got_fast_seq).enumerate() {
        assert!((a - b).abs() < 1e-2, "Gemma3 Fast batch vs seq mismatch at {i}: {a} vs {b}");
    }
    let _ = std::fs::remove_file(&p4);
}

#[test]
fn kquant_raw_and_scatter_kept_logits_match_cpu_bit_for_bit() {
    use quintrit_cuda::{Device, QuantKernels};
    use quintrit_runtime::ops::f32_to_f16;
    use quintrit_runtime::quant::{
        dot_q2_k_blocks_q8_k_scalar, dot_q3_k_blocks_q8_k_scalar, dot_q4_k_q8_k_scalar,
        quantize_q8_k, Q6KLayer,
    };

    let Ok(device) = Device::open(0) else {
        eprintln!("skipping kquant_raw_and_scatter_kept_logits_match_cpu_bit_for_bit: no supported CUDA GPU");
        return;
    };
    let stream = device.create_stream().unwrap();
    let quant = QuantKernels::new(&device).unwrap();

    let (rows, cols) = (5usize, 512usize);
    let nb = cols / 256;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u8 = || -> u8 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.17).sin()) * 1.5).collect();
    let mut a_qs = vec![0i8; cols];
    let mut a_bsums = vec![0i16; nb * 16];
    let mut a_d = vec![0.0f32; nb];
    quantize_q8_k(&x, &mut a_qs, &mut a_bsums, &mut a_d);

    let dx = device.upload(&x).unwrap();
    let dqs = device.alloc_zeroed::<i8>(cols).unwrap();
    let dbs = device.alloc_zeroed::<i16>(nb * 16).unwrap();
    let dd = device.alloc_zeroed::<f32>(nb).unwrap();
    let dout = device.alloc_zeroed::<f32>(2).unwrap();
    quant.q8_k_quant(&stream, &dx, &dqs, &dbs, &dd, cols).unwrap();

    let row_off = 2usize;
    let sub_rows = 2usize;

    // Q2_K (84 bytes/block)
    let mut w_q2 = vec![0u8; rows * nb * 84];
    for b in 0..rows * nb {
        let blk = &mut w_q2[b * 84..(b + 1) * 84];
        for v in &mut blk[..80] { *v = next_u8(); }
        blk[80..82].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
        blk[82..84].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
    }
    let dw = device.upload(&w_q2).unwrap();
    quant.gemv_q2_k(&stream, &dw, sub_rows, cols, row_off, &dqs, &dbs, &dd, &dout).unwrap();
    stream.synchronize().unwrap();
    let got = dout.to_vec().unwrap();
    for r in 0..sub_rows {
        let want = dot_q2_k_blocks_q8_k_scalar(&w_q2[(row_off + r) * nb * 84..(row_off + r + 1) * nb * 84], &a_qs, &a_bsums, &a_d);
        assert_eq!(got[r].to_bits(), want.to_bits(), "Q2_K row {r} mismatch: got {} vs want {want}", got[r]);
    }

    // Q3_K (110 bytes/block)
    let mut w_q3 = vec![0u8; rows * nb * 110];
    for b in 0..rows * nb {
        let blk = &mut w_q3[b * 110..(b + 1) * 110];
        for v in &mut blk[..108] { *v = next_u8(); }
        blk[108..110].copy_from_slice(&f32_to_f16(0.03).to_le_bytes());
    }
    let dw = device.upload(&w_q3).unwrap();
    quant.gemv_q3_k(&stream, &dw, sub_rows, cols, row_off, &dqs, &dd, &dout).unwrap();
    stream.synchronize().unwrap();
    let got = dout.to_vec().unwrap();
    for r in 0..sub_rows {
        let want = dot_q3_k_blocks_q8_k_scalar(&w_q3[(row_off + r) * nb * 110..(row_off + r + 1) * nb * 110], &a_qs, &a_d);
        assert_eq!(got[r].to_bits(), want.to_bits(), "Q3_K row {r} mismatch: got {} vs want {want}", got[r]);
    }

    // Q4_K (144 bytes/block)
    let mut w_q4 = vec![0u8; rows * nb * 144];
    for b in 0..rows * nb {
        let blk = &mut w_q4[b * 144..(b + 1) * 144];
        blk[0..2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
        for v in &mut blk[4..144] { *v = next_u8(); }
    }
    let dw = device.upload(&w_q4).unwrap();
    quant.gemv_q4_k(&stream, &dw, sub_rows, cols, row_off, &dqs, &dbs, &dd, &dout).unwrap();
    stream.synchronize().unwrap();
    let got = dout.to_vec().unwrap();
    for r in 0..sub_rows {
        let mut qs = Vec::with_capacity(nb * 128);
        let mut sc = Vec::with_capacity(nb * 12);
        let mut wd = Vec::with_capacity(nb);
        let mut wdmin = Vec::with_capacity(nb);
        for i in 0..nb {
            let blk = &w_q4[((row_off + r) * nb + i) * 144..((row_off + r) * nb + i + 1) * 144];
            wd.push(quintrit_runtime::ops::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            wdmin.push(quintrit_runtime::ops::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
            sc.extend_from_slice(&blk[4..16]);
            qs.extend_from_slice(&blk[16..144]);
        }
        let want = dot_q4_k_q8_k_scalar(&qs, &sc, &wd, &wdmin, &a_qs, &a_bsums, &a_d);
        assert_eq!(got[r].to_bits(), want.to_bits(), "Q4_K row {r} mismatch: got {} vs want {want}", got[r]);
    }

    // Q6_K raw (210 bytes/block)
    let mut w_q6 = vec![0u8; rows * nb * 210];
    for b in 0..rows * nb {
        let blk = &mut w_q6[b * 210..(b + 1) * 210];
        for v in &mut blk[..208] { *v = next_u8(); }
        blk[208..210].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
    }
    let dw = device.upload(&w_q6).unwrap();
    quant.gemv_q6_k_raw(&stream, &dw, sub_rows, cols, row_off, &dqs, &dbs, &dd, &dout).unwrap();
    stream.synchronize().unwrap();
    let got = dout.to_vec().unwrap();
    let q6_cpu = Q6KLayer::from_q6_k(&w_q6, rows, cols, 1).unwrap();
    let mut want_all = vec![0.0f32; rows];
    q6_cpu.forward_f32(&x, &mut want_all);
    for r in 0..sub_rows {
        let want = want_all[row_off + r];
        assert!((got[r] - want).abs() <= 1e-4 * want.abs().max(1.0), "Q6_K_raw row {r} mismatch: got {} vs want {want}", got[r]);
    }

    // Vortiax scatter_kept_logits
    let logits = device.alloc_zeroed::<f32>(10).unwrap();
    let kept_vals = device.upload(&[1.25f32, -0.5, 3.0]).unwrap();
    let kept_ids = device.upload(&[1i32, 4, 8]).unwrap();
    quant.scatter_kept_logits(&stream, &logits, 10, &kept_vals, &kept_ids, 3).unwrap();
    stream.synchronize().unwrap();
    let out = logits.to_vec().unwrap();
    assert_eq!(out[1], 1.25);
    assert_eq!(out[4], -0.5);
    assert_eq!(out[8], 3.0);
    for i in [0, 2, 3, 5, 6, 7, 9] {
        assert_eq!(out[i], f32::NEG_INFINITY, "pruned index {i} should be -inf");
    }
}
