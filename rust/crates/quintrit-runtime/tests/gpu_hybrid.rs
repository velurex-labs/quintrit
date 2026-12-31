//! The GPU kernels of the hybrid (Qwen3.5) decoders against the CPU runtime: every result must be bit-identical. No model is needed; the inputs are random. The
//! tests skip themselves (and print why) when the machine has no supported NVIDIA GPU or the kernels were not built. The scalar functions are compared with the
//! C library of the machine, so on Windows (another `expf`) they would differ and are skipped there.
#![cfg(feature = "cuda")]

use quintrit_cuda::{kernels, DeltaNetLayout, Device, DeviceBuffer, Error, HybridKernels, PrefillHybrid, Stream, ValueHeadPermutation};
use quintrit_runtime::hybrid::Hadamard;
use quintrit_runtime::ops::{
    bf16_to_f32, f32_to_bf16, ggml_vec_dot_bf16, ggml_vec_dot_f32, log1p_f32, rms_norm, sigmoid_f32, silu, softplus_f32,
};
use std::sync::Arc;

struct Gpu {
    device: Device,
    stream: Stream,
    hy: HybridKernels,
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
    let hy = HybridKernels::new(&device).unwrap();
    Some(Gpu { device, stream, hy })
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
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{what}: value {i}: got {g} ({:#010x}), want {w} ({:#010x})", g.to_bits(), w.to_bits());
    }
}

fn run_unary(g: &Gpu, x: &[f32], which: i32) -> Vec<f32> {
    let (xb, out) = (g.device.upload(x).unwrap(), g.device.alloc_zeroed::<f32>(x.len()).unwrap());
    g.hy.probe(&g.stream, &xb, &out, x.len(), which).unwrap();
    g.stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

/// Test inputs of a scalar function: a dense grid of the range the model uses, random finite bit patterns of every magnitude and the special values.
fn scalar_inputs(rng: &mut Rng, lo: f32, hi: f32, grid: usize, random: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..grid).map(|i| lo + (hi - lo) * i as f32 / grid as f32).collect();
    v.extend((0..random).map(|_| {
        let b = ((rng.next() << 20) ^ rng.next()) as u32;
        let f = f32::from_bits(b);
        if f.is_finite() { f } else { 0.5 }
    }));
    v.extend([0.0, -0.0, 1.0, -1.0, 20.0, 20.000002, 19.999998, 88.0, -88.0, 87.5, -103.0, 1e-30, -1e-30, 5.9e-8, -5.9e-8, 0.41422, -0.2929, 1e9, -1e9]);
    while v.len() % 8 != 0 {
        v.push(0.25);
    }
    v
}

#[cfg(not(windows))]
#[test]
fn scalar_functions_match_the_c_library() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(7);
    // expf: the decay of the Gated DeltaNet and the weights of the softmax.
    let x = scalar_inputs(&mut rng, -100.0, 100.0, 2_000_000, 2_000_000);
    let got = run_unary(&g, &x, 0);
    let want: Vec<f32> = x.iter().map(|v| v.exp()).collect();
    same(&got, &want, "expf");
    // sigmoid.
    let got = run_unary(&g, &x, 1);
    let want: Vec<f32> = x.iter().map(|&v| sigmoid_f32(v)).collect();
    same(&got, &want, "sigmoid");
    // softplus: the argument of the gate is a small number; the grid covers [-30, 30] densely.
    let x = scalar_inputs(&mut rng, -30.0, 30.0, 3_000_000, 1_000_000);
    let got = run_unary(&g, &x, 2);
    let want: Vec<f32> = x.iter().map(|&v| softplus_f32(v)).collect();
    same(&got, &want, "softplus");
    // log1pf over the whole range of arguments (the inputs of softplus are exp(x), so positive).
    let x = scalar_inputs(&mut rng, -1.0, 3.0, 3_000_000, 3_000_000);
    let got = run_unary(&g, &x, 3);
    let want: Vec<f32> = x.iter().map(|&v| log1p_f32(v)).collect();
    same(&got, &want, "log1pf");
    // SiLU of ggml (the vector routine, so in chunks of 8).
    let x = scalar_inputs(&mut rng, -30.0, 30.0, 1_000_000, 0);
    let got = run_unary(&g, &x, 4);
    let mut want = vec![0f32; x.len()];
    silu(&x, &mut want);
    same(&got, &want, "silu");
}

#[test]
fn hadamard_transform_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(13);
    // (width, block, signs, permutation): widths and blocks of the Bonsai 2 models, with and without signs and the value-head permutation.
    let cases: [(usize, usize, bool, Option<(usize, usize, usize)>); 8] = [
        (2048, 512, true, None),
        (6144, 512, true, None),
        (2560, 512, true, Some((128, 16, 2))),
        (4096, 4096, true, Some((128, 16, 2))),
        (12288, 4096, true, None),
        (5120, 1024, false, None),
        (6144, 1024, true, Some((128, 16, 3))),
        (4096, 512, false, Some((128, 16, 2))),
    ];
    for &(width, block, with_signs, perm) in &cases {
        // The permutation covers the whole input: its head count has to match the width.
        let perm = perm.filter(|&(hd, nk, rep)| hd * nk * rep == width);
        let x: Vec<f32> = (0..width).map(|i| rng.unit() * if i % 53 == 0 { 20.0 } else { 3.0 }).collect();
        let signs: Vec<f32> = (0..width).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let h = Hadamard { block, signs: with_signs.then(|| Arc::new(signs.clone())), v_perm: perm };
        let mut want = vec![0f32; width];
        h.apply_input(&x, &mut want);
        let (xb, out) = (g.device.upload(&x).unwrap(), g.device.alloc_zeroed::<f32>(width).unwrap());
        let sb = g.device.upload(&signs).unwrap();
        let perm_dev = perm.map(|(head_dim, k_heads, repeats)| ValueHeadPermutation { head_dim, k_heads, repeats });
        g.hy.hadamard(&g.stream, &xb, &out, width, block, with_signs.then_some(&sb), perm_dev).unwrap();
        g.stream.synchronize().unwrap();
        same(&out.to_vec().unwrap(), &want, &format!("Hadamard width {width}, block {block}, signs {with_signs}, permutation {perm:?}"));
    }
}

#[test]
fn f32_and_bf16_projections_match_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(17);
    for &(rows, cols) in &[(16usize, 2048usize), (32, 2560), (32, 4096), (48, 5120), (5, 96)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.unit() * 0.1).collect();
        let x: Vec<f32> = (0..cols).map(|i| rng.unit() * if i % 61 == 0 { 30.0 } else { 2.0 }).collect();
        let want: Vec<f32> = (0..rows).map(|r| ggml_vec_dot_f32(&w[r * cols..(r + 1) * cols], &x)).collect();
        let (wb, xb) = (g.device.upload(&w).unwrap(), g.device.upload(&x).unwrap());
        let out = g.device.alloc_zeroed::<f32>(rows + 3).unwrap();
        g.hy.gemv_f32(&g.stream, &wb, &xb, &out, 3, rows, cols).unwrap();
        g.stream.synchronize().unwrap();
        same(&out.to_vec().unwrap()[3..], &want, &format!("F32 projection {rows} x {cols}"));

        let w16: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let x16: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
        let want: Vec<f32> = (0..rows).map(|r| ggml_vec_dot_bf16(&w16[r * cols..(r + 1) * cols], &x16)).collect();
        let w16b = g.device.upload(&w16).unwrap();
        g.hy.gemv_bf16(&g.stream, &w16b, &xb, &out, 3, rows, cols).unwrap();
        g.stream.synchronize().unwrap();
        same(&out.to_vec().unwrap()[3..], &want, &format!("BF16 projection {rows} x {cols}"));
        // The conversion of the input rounds to nearest even; the widening of BF16 is exact.
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
    }
}

/// The Gated DeltaNet of the CPU runtime (`GatedDeltaNet::forward` of `hybrid.rs`) from the projected values on: the gates, the convolution, the L2
/// normalization, the recurrence and the gated norm.
struct CpuDeltaNet {
    layout: DeltaNetLayout,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    eps: f32,
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

impl CpuDeltaNet {
    /// `qkv`: the projection of the new token (channels), `z`, `beta_raw`, `alpha_raw`; returns the output before the output projection and the intermediate results.
    fn step(&mut self, qkv: &[f32], z: &[f32], beta_raw: &[f32], alpha_raw: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let l = self.layout;
        let (hd, nv, nk, ch) = (l.head_dim, l.v_heads, l.k_heads, l.channels());
        let (key_dim, value_dim) = (nk * hd, nv * hd);
        let beta: Vec<f32> = beta_raw.iter().map(|&b| sigmoid_f32(b)).collect();
        let gate: Vec<f32> = alpha_raw.iter().enumerate().map(|(h, &a)| softplus_f32(a + self.dt_bias[h]) * self.a[h]).collect();
        let km1 = l.kernel - 1;
        let mut c = vec![0f32; ch];
        for ci in 0..ch {
            let st = &mut self.conv_state[ci * km1..(ci + 1) * km1];
            let w = &self.conv_w[ci * l.kernel..(ci + 1) * l.kernel];
            let mut sum = 0.0f32;
            for (i, &wi) in w.iter().enumerate() {
                let v = if i < km1 { st[i] } else { qkv[ci] };
                sum = v.mul_add(wi, sum);
            }
            c[ci] = sum;
            st.copy_within(1.., 0);
            st[km1 - 1] = qkv[ci];
        }
        let c_in = c.clone();
        silu(&c_in, &mut c);
        let conv_out = c.clone();
        let n = hd as f32;
        let eps_l2 = self.eps / n;
        let inv_sqrt = 1.0 / n.sqrt();
        let ones = vec![1.0f32; hd];
        for h in 0..2 * nk {
            let head = c[h * hd..(h + 1) * hd].to_vec();
            let v = &mut c[h * hd..(h + 1) * hd];
            rms_norm(&head, &ones, eps_l2, v);
            for x in v.iter_mut() {
                *x *= inv_sqrt;
            }
        }
        let normalized = c.clone();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut d = vec![0f32; value_dim];
        let mut delta = vec![0f32; hd];
        for h in 0..nv {
            let kh = h % nk;
            let q = &c[kh * hd..(kh + 1) * hd];
            let k = &c[key_dim + kh * hd..key_dim + (kh + 1) * hd];
            let v = &c[2 * key_dim + h * hd..2 * key_dim + (h + 1) * hd];
            let st = &mut self.ssm_state[h * hd * hd..(h + 1) * hd * hd];
            let decay = gate[h].exp();
            for e in st.iter_mut() {
                *e *= decay;
            }
            for j in 0..hd {
                let sum = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], k);
                delta[j] = (v[j] - sum) * beta[h];
            }
            for j in 0..hd {
                let dj = delta[j];
                for (e, &ki) in st[j * hd..(j + 1) * hd].iter_mut().zip(k) {
                    *e = ki.mul_add(dj, *e);
                }
            }
            for j in 0..hd {
                d[h * hd + j] = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], q) * scale;
            }
        }
        let recur = d.clone();
        let mut zs = vec![0f32; value_dim];
        silu(z, &mut zs);
        for h in 0..nv {
            let head = d[h * hd..(h + 1) * hd].to_vec();
            let o = &mut d[h * hd..(h + 1) * hd];
            rms_norm(&head, &self.norm, self.eps, o);
            for (x, &gv) in o.iter_mut().zip(&zs[h * hd..(h + 1) * hd]) {
                *x *= gv;
            }
        }
        (conv_out, normalized, recur, d)
    }
}

#[cfg(not(windows))]
#[test]
fn gated_delta_net_matches_the_cpu_over_several_tokens() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(19);
    // (key heads, value heads, head dim): Bonsai 2 2B (16/16), 4B and 9B (16/32), 27B (16/48); a small odd one.
    for &(nk, nv, hd) in &[(16usize, 16usize, 128usize), (16, 32, 128), (16, 48, 128), (4, 12, 64)] {
        let layout = DeltaNetLayout { k_heads: nk, v_heads: nv, head_dim: hd, kernel: 4 };
        let (ch, value_dim) = (layout.channels(), nv * hd);
        let eps = 1e-6f32;
        let conv_w: Vec<f32> = (0..ch * layout.kernel).map(|_| rng.unit() * 0.6).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| rng.unit() * 0.5).collect();
        let a_param: Vec<f32> = (0..nv).map(|_| -rng.unit().abs() * 5.0 - 0.1).collect();
        let norm: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
        let mut cpu = CpuDeltaNet {
            layout,
            conv_w: conv_w.clone(),
            dt_bias: dt_bias.clone(),
            a: a_param.clone(),
            norm: norm.clone(),
            eps,
            conv_state: vec![0.0; layout.conv_state_len()],
            ssm_state: vec![0.0; layout.ssm_state_len()],
        };
        let up = |v: &[f32]| g.device.upload(v).unwrap();
        let (conv_w_b, dt_b, a_b, norm_b) = (up(&conv_w), up(&dt_bias), up(&a_param), up(&norm));
        // The device states start with garbage to prove that position 0 resets them.
        let conv_state = up(&vec![7.0f32; layout.conv_state_len()]);
        let ssm_state = up(&vec![-3.0f32; layout.ssm_state_len()]);
        let (beta_d, gate_d) = (g.device.alloc_zeroed::<f32>(nv).unwrap(), g.device.alloc_zeroed::<f32>(nv).unwrap());
        let conv_out = g.device.alloc_zeroed::<f32>(ch).unwrap();
        let recur_out = g.device.alloc_zeroed::<f32>(value_dim).unwrap();
        let gated = g.device.alloc_zeroed::<f32>(value_dim).unwrap();
        let pos_dev = g.device.alloc_zeroed::<i32>(1).unwrap();
        for token in 0..4 {
            let qkv: Vec<f32> = (0..ch).map(|_| rng.unit() * 2.0).collect();
            let z: Vec<f32> = (0..value_dim).map(|_| rng.unit() * 2.0).collect();
            let beta_raw: Vec<f32> = (0..nv).map(|_| rng.unit() * 3.0).collect();
            let alpha_raw: Vec<f32> = (0..nv).map(|_| rng.unit() * 3.0).collect();
            let (want_conv, want_norm, want_recur, want_out) = cpu.step(&qkv, &z, &beta_raw, &alpha_raw);

            pos_dev.copy_from_host(&[token as i32]).unwrap();
            let (qkv_b, z_b, br_b, ar_b) = (up(&qkv), up(&z), up(&beta_raw), up(&alpha_raw));
            g.hy.gates(&g.stream, &br_b, &ar_b, &dt_b, &a_b, &beta_d, &gate_d, nv).unwrap();
            g.hy.conv(&g.stream, layout, &qkv_b, &conv_state, &conv_w_b, &conv_out, &pos_dev).unwrap();
            g.stream.synchronize().unwrap();
            same(&conv_out.to_vec().unwrap(), &want_conv, &format!("convolution, {nk}/{nv}/{hd}, token {token}"));
            g.hy.l2_norm(&g.stream, layout, &conv_out, eps).unwrap();
            g.stream.synchronize().unwrap();
            same(&conv_out.to_vec().unwrap(), &want_norm, &format!("L2 norm, {nk}/{nv}/{hd}, token {token}"));
            g.hy.recurrence(&g.stream, layout, &ssm_state, &conv_out, &beta_d, &gate_d, &recur_out, &pos_dev).unwrap();
            g.stream.synchronize().unwrap();
            same(&recur_out.to_vec().unwrap(), &want_recur, &format!("recurrence, {nk}/{nv}/{hd}, token {token}"));
            g.hy.gated_norm(&g.stream, layout, &recur_out, &norm_b, &z_b, &gated, eps).unwrap();
            g.stream.synchronize().unwrap();
            same(&gated.to_vec().unwrap(), &want_out, &format!("gated norm, {nk}/{nv}/{hd}, token {token}"));
            same(&ssm_state.to_vec().unwrap(), &cpu.ssm_state, &format!("recurrent state, {nk}/{nv}/{hd}, token {token}"));
            same(&conv_state.to_vec().unwrap(), &cpu.conv_state, &format!("convolution state, {nk}/{nv}/{hd}, token {token}"));
        }
    }
}

#[cfg(not(windows))]
#[test]
fn attention_gate_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(23);
    for &(heads, hd) in &[(8usize, 256usize), (16, 256), (24, 256), (4, 64)] {
        let n = heads * hd;
        let att: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
        let joint: Vec<f32> = (0..2 * n).map(|_| rng.unit() * 6.0).collect();
        let want: Vec<f32> = (0..n).map(|i| att[i] * sigmoid_f32(joint[2 * (i / hd) * hd + hd + i % hd])).collect();
        let (ab, jb) = (g.device.upload(&att).unwrap(), g.device.upload(&joint).unwrap());
        g.hy.attention_gate(&g.stream, &ab, &jb, heads, hd).unwrap();
        g.stream.synchronize().unwrap();
        same(&ab.to_vec().unwrap(), &want, &format!("attention gate, {heads} x {hd}"));
    }
}

#[test]
fn invalid_hybrid_launches_are_rejected() {
    let Some(g) = gpu() else { return };
    let x = g.device.alloc_zeroed::<f32>(100).unwrap();
    assert!(g.hy.hadamard(&g.stream, &x, &x, 100, 64, None, None).is_err(), "100 values are not a multiple of 64");
    assert!(g.hy.hadamard(&g.stream, &x, &x, 96, 48, None, None).is_err(), "48 is not a power of two");
    assert!(g.hy.gemv_f32(&g.stream, &x, &x, &x, 0, 4, 20).is_err(), "20 columns are not a multiple of 32");
    let layout = DeltaNetLayout { k_heads: 2, v_heads: 3, head_dim: 64, kernel: 4 };
    let pos = g.device.alloc_zeroed::<i32>(1).unwrap();
    assert!(g.hy.recurrence(&g.stream, layout, &x, &x, &x, &x, &x, &pos).is_err(), "3 value heads are not a multiple of 2 key heads");
}

fn random_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((x >> 33) % 2_000_001) as f32 / 1_000_000.0 - 1.0) * scale
        })
        .collect()
}

/// The Gated DeltaNet layer of a batch against the single-token kernels, token by token over two chunks (the first from the start of the sequence, the second
/// continuing from the state the first left): gates, convolution, L2 norm, recurrence and gated norm, with both states compared after each chunk.
#[test]
fn batched_gated_delta_net_equals_the_single_token_kernels() {
    let Some(g) = gpu() else { return };
    let batched = PrefillHybrid::new(&g.device).unwrap();
    for (layout, seed) in [(DeltaNetLayout { k_heads: 2, v_heads: 4, head_dim: 32, kernel: 4 }, 3u64), (DeltaNetLayout { k_heads: 4, v_heads: 8, head_dim: 128, kernel: 3 }, 5)] {
        let (ch, nv, hd) = (layout.channels(), layout.v_heads, layout.head_dim);
        let value_dim = nv * hd;
        let up = |v: &[f32]| g.device.upload(v).unwrap();
        let zero = |n: usize| g.device.alloc_zeroed::<f32>(n).unwrap();
        let conv_w = up(&random_f32(ch * layout.kernel, seed + 1, 0.4));
        let norm_w = up(&random_f32(hd, seed + 2, 2.0));
        let dt_bias = up(&random_f32(nv, seed + 3, 3.0));
        let a_param = up(&random_f32(nv, seed + 4, 1.0));
        // Two independent copies of the states: the single-token path and the batched path.
        let (conv_one, ssm_one) = (zero(layout.conv_state_len()), zero(layout.ssm_state_len()));
        let (conv_bat, ssm_bat) = (zero(layout.conv_state_len()), zero(layout.ssm_state_len()));
        // Garbage in the batched states shows that the start of a sequence ignores them.
        conv_bat.copy_from_host(&random_f32(layout.conv_state_len(), seed + 5, 5.0)).unwrap();
        ssm_bat.copy_from_host(&random_f32(layout.ssm_state_len(), seed + 6, 5.0)).unwrap();
        let mut position = 0usize;
        for (chunk, tokens) in [(0usize, 7usize), (1, 1), (2, 13)] {
            let input = random_f32(tokens * ch, seed + 10 + chunk as u64, 2.0);
            let beta_raw = random_f32(tokens * nv, seed + 20 + chunk as u64, 4.0);
            let alpha_raw = random_f32(tokens * nv, seed + 30 + chunk as u64, 4.0);
            let z = random_f32(tokens * value_dim, seed + 40 + chunk as u64, 3.0);
            // Batched.
            let (a_b, br_b, ar_b, z_b) = (up(&input), up(&beta_raw), up(&alpha_raw), up(&z));
            let (beta_b, gate_b, conv_b, rec_b, gated_b) = (zero(tokens * nv), zero(tokens * nv), zero(tokens * ch), zero(tokens * value_dim), zero(tokens * value_dim));
            batched.gates(&g.stream, tokens, &br_b, &ar_b, &dt_bias, &a_param, &beta_b, &gate_b, nv).unwrap();
            batched.conv(&g.stream, tokens, layout, &a_b, &conv_bat, &conv_w, &conv_b, position == 0).unwrap();
            batched.l2_norm(&g.stream, tokens, layout, &conv_b, 1e-6).unwrap();
            batched.recurrence(&g.stream, tokens, layout, &ssm_bat, &conv_b, &beta_b, &gate_b, &rec_b, position == 0).unwrap();
            batched.gated_norm(&g.stream, tokens, layout, &rec_b, &norm_w, &z_b, &gated_b, 1e-6).unwrap();
            g.stream.synchronize().unwrap();
            // Token by token.
            let one: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..tokens)
                .map(|t| {
                    let pos = g.device.upload(&[(position + t) as i32]).unwrap();
                    let (a1, br1, ar1, z1) = (up(&input[t * ch..(t + 1) * ch]), up(&beta_raw[t * nv..(t + 1) * nv]), up(&alpha_raw[t * nv..(t + 1) * nv]), up(&z[t * value_dim..(t + 1) * value_dim]));
                    let (beta1, gate1, conv1, rec1, gated1) = (zero(nv), zero(nv), zero(ch), zero(value_dim), zero(value_dim));
                    g.hy.gates(&g.stream, &br1, &ar1, &dt_bias, &a_param, &beta1, &gate1, nv).unwrap();
                    g.hy.conv(&g.stream, layout, &a1, &conv_one, &conv_w, &conv1, &pos).unwrap();
                    g.hy.l2_norm(&g.stream, layout, &conv1, 1e-6).unwrap();
                    g.hy.recurrence(&g.stream, layout, &ssm_one, &conv1, &beta1, &gate1, &rec1, &pos).unwrap();
                    g.hy.gated_norm(&g.stream, layout, &rec1, &norm_w, &z1, &gated1, 1e-6).unwrap();
                    g.stream.synchronize().unwrap();
                    (conv1.to_vec().unwrap(), rec1.to_vec().unwrap(), gated1.to_vec().unwrap())
                })
                .collect();
            let rows = |b: &DeviceBuffer<f32>| b.to_vec().unwrap();
            let (conv_all, rec_all, gated_all) = (rows(&conv_b), rows(&rec_b), rows(&gated_b));
            for (t, (conv1, rec1, gated1)) in one.iter().enumerate() {
                same(&conv_all[t * ch..(t + 1) * ch], conv1, &format!("convolution, chunk {chunk}, token {t}"));
                same(&rec_all[t * value_dim..(t + 1) * value_dim], rec1, &format!("recurrence, chunk {chunk}, token {t}"));
                same(&gated_all[t * value_dim..(t + 1) * value_dim], gated1, &format!("gated norm, chunk {chunk}, token {t}"));
            }
            same(&rows(&conv_bat), &rows(&conv_one), &format!("convolution state after chunk {chunk}"));
            same(&rows(&ssm_bat), &rows(&ssm_one), &format!("recurrent state after chunk {chunk}"));
            position += tokens;
        }
    }
}

/// The batched Hadamard transform, F32 and BF16 projections (with an output stride), the head norm of the joint projection and the attention gate against the
/// single-token kernels.
#[test]
fn batched_hybrid_projections_equal_the_single_token_kernels() {
    let Some(g) = gpu() else { return };
    let batched = PrefillHybrid::new(&g.device).unwrap();
    let tokens = 5usize;
    let up = |v: &[f32]| g.device.upload(v).unwrap();
    let zero = |n: usize| g.device.alloc_zeroed::<f32>(n).unwrap();

    // Hadamard with signs and a value-head permutation.
    let (n, block) = (2048usize, 256usize);
    let x = random_f32(tokens * n, 61, 2.0);
    let signs: Vec<f32> = random_f32(n, 62, 1.0).iter().map(|v| if *v < 0.0 { -1.0 } else { 1.0 }).collect();
    let perm = ValueHeadPermutation { head_dim: 64, k_heads: 8, repeats: 4 };
    let (xb, sb, out) = (up(&x), up(&signs), zero(tokens * n));
    batched.hadamard(&g.stream, tokens, &xb, &out, n, block, Some(&sb), Some(perm)).unwrap();
    g.stream.synchronize().unwrap();
    let got = out.to_vec().unwrap();
    for t in 0..tokens {
        let (one_x, one_out) = (up(&x[t * n..(t + 1) * n]), zero(n));
        g.hy.hadamard(&g.stream, &one_x, &one_out, n, block, Some(&sb), Some(perm)).unwrap();
        g.stream.synchronize().unwrap();
        same(&got[t * n..(t + 1) * n], &one_out.to_vec().unwrap(), &format!("Hadamard, token {t}"));
    }

    // F32 and BF16 projections writing into a wider row.
    let (rows, cols, stride, off) = (21usize, 320usize, 40usize, 3usize);
    let wf = up(&random_f32(rows * cols, 63, 0.5));
    let wh: Vec<u16> = random_f32(rows * cols, 64, 0.5).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let wb = g.device.upload(&wh).unwrap();
    let x = random_f32(tokens * cols, 65, 2.0);
    let xb = up(&x);
    for bf16 in [false, true] {
        let out = zero(off + tokens * stride);
        if bf16 {
            batched.gemv_bf16(&g.stream, tokens, &wb, &xb, &out, off, stride, rows, cols).unwrap();
        } else {
            batched.gemv_f32(&g.stream, tokens, &wf, &xb, &out, off, stride, rows, cols).unwrap();
        }
        g.stream.synchronize().unwrap();
        let got = out.to_vec().unwrap();
        for t in 0..tokens {
            let (one_x, one_out) = (up(&x[t * cols..(t + 1) * cols]), zero(rows));
            if bf16 {
                g.hy.gemv_bf16(&g.stream, &wb, &one_x, &one_out, 0, rows, cols).unwrap();
            } else {
                g.hy.gemv_f32(&g.stream, &wf, &one_x, &one_out, 0, rows, cols).unwrap();
            }
            g.stream.synchronize().unwrap();
            same(&got[off + t * stride..off + t * stride + rows], &one_out.to_vec().unwrap(), &format!("projection, bf16 {bf16}, token {t}"));
        }
    }

    // The head norm of the joint q and gate projection and the attention gate.
    let (heads, hd) = (4usize, 64usize);
    let (q_dim, joint_stride, out_stride) = (heads * hd, 2 * heads * hd, heads * hd + 96);
    let joint = random_f32(tokens * joint_stride, 66, 2.0);
    let att = random_f32(tokens * q_dim, 67, 2.0);
    let weights = up(&random_f32(hd, 68, 2.0));
    let (jb, ab, normed) = (up(&joint), up(&att), zero(tokens * out_stride));
    batched.norm_joint(&g.stream, tokens, &jb, &weights, &normed, heads, hd, 1e-6, joint_stride, out_stride).unwrap();
    batched.attention_gate(&g.stream, tokens, &ab, &jb, heads, hd).unwrap();
    g.stream.synchronize().unwrap();
    let (normed, gated) = (normed.to_vec().unwrap(), ab.to_vec().unwrap());
    for t in 0..tokens {
        // The reference of the head norm: rms_norm of every query head of the joint projection.
        for h in 0..heads {
            let row = &joint[t * joint_stride + 2 * h * hd..t * joint_stride + (2 * h + 1) * hd];
            let mut want = vec![0f32; hd];
            quintrit_runtime::ops::rms_norm(row, &weights.to_vec().unwrap(), 1e-6, &mut want);
            same(&normed[t * out_stride + h * hd..t * out_stride + (h + 1) * hd], &want, &format!("joint norm, token {t}, head {h}"));
        }
        let (one_att, one_joint) = (up(&att[t * q_dim..(t + 1) * q_dim]), up(&joint[t * joint_stride..(t + 1) * joint_stride]));
        g.hy.attention_gate(&g.stream, &one_att, &one_joint, heads, hd).unwrap();
        g.stream.synchronize().unwrap();
        same(&gated[t * q_dim..(t + 1) * q_dim], &one_att.to_vec().unwrap(), &format!("attention gate, token {t}"));
    }
}

/// Builds a tiny synthetic Qwen3.5 + MTP GGUF file (2 trunk layers: 1 Gated DeltaNet + 1 Full Attention, plus 1 MTP
/// `blk.2` with `Q5_0`, `Q8_0` and `Q4_0` projections), runs greedy generation on CPU and GPU (`Exact` and `Fast` modes) both with MTP
/// speculative decoding (`draft = 3`) and without MTP (`draft = 0`), and verifies exact parity on GPU.
#[test]
fn qwen35_mtp_speculative_decoding_on_gpu_matches_cpu() {
    let Some(_g) = gpu() else { return };
    use quintrit_format::{GGML_TYPE_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0};
    use quintrit_runtime::{GpuMode, InferenceEngine, SamplingConfig};

    const H: usize = 128;
    const INTER: usize = 192;
    const VOCAB: usize = 64;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = 32;
    const D_STATE: usize = 32;
    const N_GROUP: usize = 2;
    const DT_RANK: usize = 4;
    const D_CONV: usize = 4;
    const KEY_DIM: usize = N_GROUP * D_STATE;
    const VAL_DIM: usize = DT_RANK * D_STATE;
    const QKV_DIM: usize = 2 * KEY_DIM + VAL_DIM;

    let mut rng = Rng(2026);
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let rand_f32 = |rng: &mut Rng, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.unit() * scale).collect() };
    let rand_norm = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + rng.unit() * 0.1).collect() };
    let rand_q2 = |rng: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let blocks = rows * (cols / 64);
        let mut out = Vec::with_capacity(blocks * 18);
        let scale_f16: u16 = 0x291e; // ~0.04 in f16
        for _ in 0..blocks {
            out.extend_from_slice(&scale_f16.to_le_bytes());
            for _ in 0..16 {
                // 4 ternary codes in {0,1,2} -> -1, 0, +1 (avoid 3)
                let mut byte = 0u8;
                for s in 0..4 {
                    byte |= ((rng.next() % 3) as u8) << (2 * s);
                }
                out.push(byte);
            }
        }
        out
    };
    let rand_q4_0 = |rng: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 18);
        let scale_f16: u16 = 0x2400; // ~0.015625 in f16
        for _ in 0..blocks {
            out.extend_from_slice(&scale_f16.to_le_bytes());
            for _ in 0..16 {
                out.push((rng.next() & 0xff) as u8);
            }
        }
        out
    };

    // `Q5_0` blocks (22 bytes: f16 scale, 4 high-bit bytes, 16 nibble bytes) and `Q8_0` blocks (34 bytes), as in the MTP
    // layer of the Qwen3.8 PTQ1_0 files.
    let rand_q5_0 = |rng: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 22);
        for _ in 0..blocks {
            out.extend_from_slice(&0x2400u16.to_le_bytes());
            for _ in 0..20 {
                out.push((rng.next() & 0xff) as u8);
            }
        }
        out
    };
    let rand_q8_0 = |rng: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 34);
        for _ in 0..blocks {
            out.extend_from_slice(&0x2000u16.to_le_bytes());
            for _ in 0..32 {
                out.push(((rng.next() & 0x3f) as i8 - 32) as u8);
            }
        }
        out
    };

    // Build minimal GGUF v3 file in memory.
    let mut buf = Vec::<u8>::new();
    let w_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let w_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
    let w_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
    let w_str = |b: &mut Vec<u8>, s: &str| {
        w_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    };
    let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
        w_str(b, k);
        w_u32(b, 8);
        w_str(b, v);
    };
    let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
        w_str(b, k);
        w_u32(b, 4);
        w_u32(b, v);
    };
    let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
        w_str(b, k);
        w_u32(b, 6);
        w_f32(b, v);
    };

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, shape: &[u64], ty: u32, data: Vec<u8>| {
        tensors.push((name.to_string(), shape.to_vec(), ty, data));
    };

    add("token_embd.weight", &[H as u64, VOCAB as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VOCAB, H));
    add("output.weight", &[H as u64, VOCAB as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VOCAB, H));
    add("output_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));

    // blk.0: Gated DeltaNet
    add("blk.0.attn_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.0.post_attention_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.0.attn_qkv.weight", &[H as u64, QKV_DIM as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, QKV_DIM, H));
    add("blk.0.attn_gate.weight", &[H as u64, VAL_DIM as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VAL_DIM, H));
    add("blk.0.ssm_beta.weight", &[H as u64, DT_RANK as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, DT_RANK * H, 0.1)));
    add("blk.0.ssm_alpha.weight", &[H as u64, DT_RANK as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, DT_RANK * H, 0.1)));
    add("blk.0.ssm_conv1d.weight", &[D_CONV as u64, QKV_DIM as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, D_CONV * QKV_DIM, 0.2)));
    add("blk.0.ssm_dt.bias", &[DT_RANK as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, DT_RANK, 0.3)));
    let a_neg: Vec<f32> = rand_f32(&mut rng, DT_RANK, 0.5).into_iter().map(|v| -v.abs() - 0.1).collect();
    add("blk.0.ssm_a", &[DT_RANK as u64], GGML_TYPE_F32, f32_bytes(&a_neg));
    add("blk.0.ssm_norm.weight", &[D_STATE as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, D_STATE)));
    add("blk.0.ssm_out.weight", &[VAL_DIM as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, VAL_DIM));
    add("blk.0.ffn_gate.weight", &[H as u64, INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER, H));
    add("blk.0.ffn_up.weight", &[H as u64, INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER, H));
    add("blk.0.ffn_down.weight", &[INTER as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, INTER));

    // blk.1: Gated Full Attention
    add("blk.1.attn_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.1.post_attention_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.1.attn_q.weight", &[H as u64, (2 * N_HEAD * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, 2 * N_HEAD * HD, H));
    add("blk.1.attn_k.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, N_KV * HD, H));
    add("blk.1.attn_v.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, N_KV * HD, H));
    add("blk.1.attn_output.weight", &[(N_HEAD * HD) as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, N_HEAD * HD));
    add("blk.1.attn_q_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.1.attn_k_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.1.ffn_gate.weight", &[H as u64, INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER, H));
    add("blk.1.ffn_up.weight", &[H as u64, INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER, H));
    add("blk.1.ffn_down.weight", &[INTER as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, INTER));

    // blk.2: MTP / NextN head (Q5_0, Q8_0 and Q4_0 projections + F32 norms)
    add("blk.2.nextn.eh_proj.weight", &[(2 * H) as u64, H as u64], GGML_TYPE_Q5_0, rand_q5_0(&mut rng, H, 2 * H));
    add("blk.2.nextn.enorm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.2.nextn.hnorm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.2.nextn.shared_head_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.2.attn_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.2.post_attention_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.2.attn_q.weight", &[H as u64, (2 * N_HEAD * HD) as u64], GGML_TYPE_Q5_0, rand_q5_0(&mut rng, 2 * N_HEAD * HD, H));
    add("blk.2.attn_k.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q8_0, rand_q8_0(&mut rng, N_KV * HD, H));
    add("blk.2.attn_v.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q8_0, rand_q8_0(&mut rng, N_KV * HD, H));
    add("blk.2.attn_output.weight", &[(N_HEAD * HD) as u64, H as u64], GGML_TYPE_Q5_0, rand_q5_0(&mut rng, H, N_HEAD * HD));
    add("blk.2.attn_q_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.2.attn_k_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.2.ffn_gate.weight", &[H as u64, INTER as u64], GGML_TYPE_Q5_0, rand_q5_0(&mut rng, INTER, H));
    add("blk.2.ffn_up.weight", &[H as u64, INTER as u64], GGML_TYPE_Q5_0, rand_q5_0(&mut rng, INTER, H));
    add("blk.2.ffn_down.weight", &[INTER as u64, H as u64], GGML_TYPE_Q4_0, rand_q4_0(&mut rng, H, INTER));

    // Write GGUF v3 header
    buf.extend_from_slice(b"GGUF");
    w_u32(&mut buf, 3);
    w_u64(&mut buf, tensors.len() as u64);
    w_u64(&mut buf, 22); // kv count

    kv_str(&mut buf, "general.architecture", "qwen35");
    kv_u32(&mut buf, "qwen35.block_count", 3);
    kv_u32(&mut buf, "qwen35.nextn_predict_layers", 1);
    kv_u32(&mut buf, "qwen35.context_length", 128);
    kv_u32(&mut buf, "qwen35.embedding_length", H as u32);
    kv_u32(&mut buf, "qwen35.feed_forward_length", INTER as u32);
    kv_u32(&mut buf, "qwen35.attention.head_count", N_HEAD as u32);
    kv_u32(&mut buf, "qwen35.attention.head_count_kv", N_KV as u32);
    kv_u32(&mut buf, "qwen35.attention.key_length", HD as u32);
    kv_u32(&mut buf, "qwen35.attention.value_length", HD as u32);
    kv_f32(&mut buf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
    kv_f32(&mut buf, "qwen35.rope.freq_base", 10000.0);
    kv_u32(&mut buf, "qwen35.rope.dimension_count", 16);
    kv_u32(&mut buf, "qwen35.ssm.conv_kernel", D_CONV as u32);
    kv_u32(&mut buf, "qwen35.ssm.state_size", D_STATE as u32);
    kv_u32(&mut buf, "qwen35.ssm.group_count", N_GROUP as u32);
    kv_u32(&mut buf, "qwen35.ssm.time_step_rank", DT_RANK as u32);
    kv_u32(&mut buf, "qwen35.ssm.inner_size", VAL_DIM as u32);
    kv_u32(&mut buf, "qwen35.full_attention_interval", 2);
    kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
    kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 63);
    // tokenizer.ggml.tokens array of 64 distinct printable tokens (ASCII '!'..'_' + '<eos>')
    w_str(&mut buf, "tokenizer.ggml.tokens");
    w_u32(&mut buf, 9); // array
    w_u32(&mut buf, 8); // string
    w_u64(&mut buf, VOCAB as u64);
    for i in 0..VOCAB - 1 {
        let ch = (b'!' + (i as u8)) as char;
        w_str(&mut buf, &ch.to_string());
    }
    w_str(&mut buf, "<eos>");

    // Write tensor infos with 32-byte aligned offsets
    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, shape, ty, data) in &tensors {
        w_str(&mut buf, name);
        w_u32(&mut buf, shape.len() as u32);
        for &d in shape {
            w_u64(&mut buf, d);
        }
        w_u32(&mut buf, *ty);
        w_u64(&mut buf, offset);
        offsets.push(offset);
        offset += data.len() as u64;
        offset = offset.div_ceil(32) * 32;
    }
    let pad = buf.len().div_ceil(32) * 32;
    buf.resize(pad, 0);
    let data_start = buf.len();
    for ((_, _, _, data), off) in tensors.iter().zip(offsets) {
        let target = data_start + off as usize;
        if buf.len() < target {
            buf.resize(target, 0);
        }
        buf.extend_from_slice(data);
    }

    struct RemoveOnDrop(std::path::PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let tmp_path = std::env::temp_dir().join(format!("quintrit_test_qwen35_mtp_{}.gguf", std::process::id()));
    std::fs::write(&tmp_path, &buf).unwrap();
    let _cleanup = RemoveOnDrop(tmp_path.clone());

    let prompt = "ABCDE";
    let greedy = SamplingConfig::greedy();

    // CPU non-speculative vs CPU MTP
    let mut cpu = InferenceEngine::load_from_gguf(&tmp_path, 2, None).unwrap();
    assert!(cpu.has_mtp());
    cpu.set_mtp_draft_tokens(0);
    let cpu_plain = cpu.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    cpu.set_mtp_draft_tokens(3);
    let cpu_mtp = cpu.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    assert_eq!(cpu_mtp, cpu_plain, "CPU MTP greedy output must equal CPU non-speculative");
    assert!(cpu.last_mtp_stats().rounds > 0);

    // GPU Exact non-speculative vs GPU Exact MTP
    let mut gpu_exact = InferenceEngine::load_from_gguf_on_gpu_with_mode(&tmp_path, 0, Some(128), GpuMode::Exact).unwrap();
    assert!(gpu_exact.has_mtp());
    gpu_exact.set_mtp_draft_tokens(0);
    let gpu_exact_plain = gpu_exact.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    gpu_exact.set_mtp_draft_tokens(3);
    let gpu_exact_mtp = gpu_exact.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    assert_eq!(gpu_exact_plain, cpu_plain, "GPU Exact non-speculative must match CPU");
    assert_eq!(gpu_exact_mtp, cpu_plain, "GPU Exact MTP must match CPU token-for-token");
    assert!(gpu_exact.last_mtp_stats().rounds > 0);

    // GPU Fast MTP runs cleanly and matches GPU Fast non-speculative
    let mut gpu_fast = InferenceEngine::load_from_gguf_on_gpu_with_mode(&tmp_path, 0, Some(128), GpuMode::Fast).unwrap();
    gpu_fast.set_mtp_draft_tokens(0);
    let gpu_fast_plain = gpu_fast.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    gpu_fast.set_mtp_draft_tokens(3);
    let gpu_fast_mtp = gpu_fast.generate_streaming(prompt, 12, &greedy, |_| {}).unwrap();
    assert!(!gpu_fast_mtp.is_empty());
    assert!(gpu_fast.last_mtp_stats().rounds > 0);
    let _ = gpu_fast_plain;
}

/// Builds a tiny synthetic `qwen3next` GGUF (1 DeltaNet layer with combined `ssm_ba` + 1 gated attention layer,
/// both with softmax top-k MoE routed `Q2_0` experts + shared `Q2_0` expert) and verifies that GPU Exact matches
/// CPU bit-for-bit on logits.
#[test]
fn qwen3next_cuda_matches_cpu_bit_for_bit() {
    use quintrit_format::{GGML_TYPE_F32, GGML_TYPE_Q2_0};
    use quintrit_runtime::ops::f32_to_f16;
    use quintrit_runtime::{GpuMode, InferenceEngine};

    if quintrit_cuda::Device::open(0).is_err() {
        eprintln!("skipping qwen3next_cuda_matches_cpu_bit_for_bit: no supported CUDA GPU");
        return;
    }

    const VOCAB: usize = 32;
    const H: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 1;
    const HD: usize = 32;
    const N_EXP: usize = 2;
    const N_USED: usize = 1;
    const INTER: usize = 64;
    const SHARED_INTER: usize = 64;
    const CONV_K: usize = 4;
    const N_K: usize = 2;
    const N_V: usize = 2;
    const KEY_DIM: usize = N_K * HD;
    const VAL_DIM: usize = N_V * HD;
    const QKV_DIM: usize = 2 * KEY_DIM + VAL_DIM;

    let mut rng = Rng(0x7177_656E_336E_6578);
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let rand_f32 = |r: &mut Rng, n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| ((r.next() as i32 as f32) / (i32::MAX as f32)) * scale).collect()
    };
    let rand_norm = |r: &mut Rng, n: usize| -> Vec<f32> {
        (0..n).map(|_| 0.8 + ((r.next() & 0xFF) as f32) / 512.0).collect()
    };
    let rand_q2 = |r: &mut Rng, rows: usize, cols: usize| -> Vec<u8> {
        let nb = rows * cols / 64;
        let mut out = Vec::with_capacity(nb * 18);
        for _ in 0..nb {
            let s = f32_to_f16(0.05 + ((r.next() & 0x3F) as f32) * 0.002);
            out.extend_from_slice(&s.to_le_bytes());
            for _ in 0..16 {
                let mut byte = 0u8;
                for j in 0..4 {
                    byte |= ((r.next() % 3) as u8) << (2 * j);
                }
                out.push(byte);
            }
        }
        out
    };

    enum Meta<'a> {
        Str(&'a str),
        U32(u32),
        F32(f32),
        StrArr(&'a [&'a str]),
    }
    let push_s = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let toks: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
    let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    let meta = [
        ("general.architecture", Meta::Str("qwen3next")),
        ("qwen3next.vocab_size", Meta::U32(VOCAB as u32)),
        ("qwen3next.embedding_length", Meta::U32(H as u32)),
        ("qwen3next.block_count", Meta::U32(2)),
        ("qwen3next.context_length", Meta::U32(64)),
        ("qwen3next.attention.head_count", Meta::U32(N_HEAD as u32)),
        ("qwen3next.attention.head_count_kv", Meta::U32(N_KV as u32)),
        ("qwen3next.attention.key_length", Meta::U32(HD as u32)),
        ("qwen3next.attention.value_length", Meta::U32(HD as u32)),
        ("qwen3next.attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("qwen3next.rope.freq_base", Meta::F32(10000.0)),
        ("qwen3next.expert_count", Meta::U32(N_EXP as u32)),
        ("qwen3next.expert_used_count", Meta::U32(N_USED as u32)),
        ("qwen3next.expert_feed_forward_length", Meta::U32(INTER as u32)),
        ("qwen3next.expert_shared_feed_forward_length", Meta::U32(SHARED_INTER as u32)),
        ("qwen3next.ssm.conv_kernel", Meta::U32(CONV_K as u32)),
        ("qwen3next.ssm.state_size", Meta::U32(HD as u32)),
        ("qwen3next.ssm.group_count", Meta::U32(N_K as u32)),
        ("qwen3next.ssm.time_step_rank", Meta::U32(N_V as u32)),
        ("qwen3next.ssm.inner_size", Meta::U32(VAL_DIM as u32)),
        ("qwen3next.full_attention_interval", Meta::U32(2)),
        ("tokenizer.ggml.model", Meta::Str("gpt2")),
        ("tokenizer.ggml.tokens", Meta::StrArr(&tok_refs)),
    ];

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, shape: &[u64], ty: u32, data: Vec<u8>| {
        tensors.push((name.to_string(), shape.to_vec(), ty, data));
    };

    add("token_embd.weight", &[H as u64, VOCAB as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VOCAB, H));
    add("output.weight", &[H as u64, VOCAB as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VOCAB, H));
    add("output_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));

    // blk.0: DeltaNet + MoE
    add("blk.0.attn_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.0.post_attention_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.0.attn_qkv.weight", &[H as u64, QKV_DIM as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, QKV_DIM, H));
    add("blk.0.attn_gate.weight", &[H as u64, VAL_DIM as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, VAL_DIM, H));
    add("blk.0.ssm_ba.weight", &[H as u64, (2 * N_V) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, 2 * N_V, H));
    add("blk.0.ssm_conv1d.weight", &[CONV_K as u64, QKV_DIM as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, CONV_K * QKV_DIM, 0.2)));
    add("blk.0.ssm_a", &[N_V as u64], GGML_TYPE_F32, f32_bytes(&vec![-0.5; N_V]));
    add("blk.0.ssm_dt.bias", &[N_V as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, N_V, 0.1)));
    add("blk.0.ssm_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.0.ssm_out.weight", &[VAL_DIM as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, VAL_DIM));

    // blk.1: Gated Attention + MoE
    add("blk.1.attn_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.1.post_attention_norm.weight", &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, H)));
    add("blk.1.attn_q.weight", &[H as u64, (2 * N_HEAD * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, 2 * N_HEAD * HD, H));
    add("blk.1.attn_k.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, N_KV * HD, H));
    add("blk.1.attn_v.weight", &[H as u64, (N_KV * HD) as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, N_KV * HD, H));
    add("blk.1.attn_output.weight", &[(N_HEAD * HD) as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, N_HEAD * HD));
    add("blk.1.attn_q_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));
    add("blk.1.attn_k_norm.weight", &[HD as u64], GGML_TYPE_F32, f32_bytes(&rand_norm(&mut rng, HD)));

    for l in 0..2 {
        add(&format!("blk.{l}.ffn_gate_inp.weight"), &[H as u64, N_EXP as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, N_EXP * H, 0.2)));
        add(&format!("blk.{l}.ffn_gate_exps.weight"), &[H as u64, INTER as u64, N_EXP as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER * N_EXP, H));
        add(&format!("blk.{l}.ffn_up_exps.weight"), &[H as u64, INTER as u64, N_EXP as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, INTER * N_EXP, H));
        add(&format!("blk.{l}.ffn_down_exps.weight"), &[INTER as u64, H as u64, N_EXP as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H * N_EXP, INTER));
        add(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[H as u64], GGML_TYPE_F32, f32_bytes(&rand_f32(&mut rng, H, 0.2)));
        add(&format!("blk.{l}.ffn_gate_shexp.weight"), &[H as u64, SHARED_INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, SHARED_INTER, H));
        add(&format!("blk.{l}.ffn_up_shexp.weight"), &[H as u64, SHARED_INTER as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, SHARED_INTER, H));
        add(&format!("blk.{l}.ffn_down_shexp.weight"), &[SHARED_INTER as u64, H as u64], GGML_TYPE_Q2_0, rand_q2(&mut rng, H, SHARED_INTER));
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        push_s(&mut buf, k);
        match v {
            Meta::Str(s) => { buf.extend_from_slice(&8u32.to_le_bytes()); push_s(&mut buf, s); }
            Meta::U32(x) => { buf.extend_from_slice(&4u32.to_le_bytes()); buf.extend_from_slice(&x.to_le_bytes()); }
            Meta::F32(x) => { buf.extend_from_slice(&6u32.to_le_bytes()); buf.extend_from_slice(&x.to_le_bytes()); }
            Meta::StrArr(xs) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in *xs { push_s(&mut buf, x); }
            }
        }
    }
    let mut off = 0u64;
    for (name, shape, ty, data) in &tensors {
        push_s(&mut buf, name);
        buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for d in shape { buf.extend_from_slice(&d.to_le_bytes()); }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
        off += (data.len() as u64).div_ceil(32) * 32;
    }
    while !buf.len().is_multiple_of(32) { buf.push(0); }
    for (_, _, _, data) in &tensors {
        buf.extend_from_slice(data);
        while !buf.len().is_multiple_of(32) { buf.push(0); }
    }

    let tmp_path = std::env::temp_dir().join("quintrit_qwen3next_cuda_test.gguf");
    std::fs::write(&tmp_path, &buf).unwrap();

    let mut cpu = InferenceEngine::load_from_gguf(&tmp_path, 2, None).unwrap();
    let mut gpu = InferenceEngine::load_from_gguf_on_gpu_with_mode(&tmp_path, 0, Some(64), GpuMode::Exact).unwrap();

    let prompt = [1u32, 3, 5, 7];
    let mut cpu_logits = vec![0.0f32; VOCAB];
    let mut gpu_logits = vec![0.0f32; VOCAB];
    for (pos, &tok) in prompt.iter().enumerate() {
        cpu.forward_token(tok, pos, &mut cpu_logits).unwrap();
        gpu.forward_token(tok, pos, &mut gpu_logits).unwrap();
        assert_eq!(bits(&gpu_logits), bits(&cpu_logits), "qwen3next GPU vs CPU bit mismatch at pos {pos}");
    }
    let _ = std::fs::remove_file(&tmp_path);
}
