//! Model-free tolerance tests for the `GpuMode::Fast` CUDA kernels (`fast_attn`, `fast_q2`, `fast_prefill_q2`).
//!
//! Skips cleanly (with a printed reason) when the machine has no supported NVIDIA GPU or when the crate was built without CUDA kernels.
#![cfg(feature = "cuda")]

use quintrit_core::block_scaled::gemv_block_scaled_1xn;
use quintrit_core::pack::pack_matrix;
use quintrit_cuda::pack::{act_entries, act_stride, row_bytes};
use quintrit_cuda::{
    expert_tile_words, kernels, AttentionLayout, BlockScaledExperts, BlockScaledMatrix, DeltaNetLayout, Device, Error, FastAttentionKernels,
    FastAttentionWorkspace, FastBlockScaledKernels, FastHybridKernels, FastPrefillQ2, HybridKernels, LayerKernels, MambaLayout, NemotronKernels,
    PrefillHybrid, PrefillLayer, PrefillNemotron, Q8Matrix, Stream, ValueHeadPermutation, EXPERT_TILE_ENTRIES,
};
use quintrit_runtime::attention::attend_head;
use quintrit_runtime::ops::{f16_to_f32, f32_to_f16, quantize_q8_0_scalar, rms_norm};
use quintrit_runtime::KVCache;

struct Gpu {
    device: Device,
    stream: Stream,
    attn: FastAttentionKernels,
    q2: FastBlockScaledKernels,
    prefill_q2: FastPrefillQ2,
    fast_hybrid: FastHybridKernels,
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
    let attn = FastAttentionKernels::new(&device).unwrap();
    let q2 = FastBlockScaledKernels::new(&device).unwrap();
    let prefill_q2 = FastPrefillQ2::new(&device).unwrap();
    let fast_hybrid = FastHybridKernels::new(&device).unwrap();
    Some(Gpu { device, stream, attn, q2, prefill_q2, fast_hybrid })
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 2_000_000) as f32 / 1_000_000.0 - 1.0
    }
    fn trit(&mut self) -> i8 {
        (self.next() % 3) as i8 - 1
    }
}

fn activations_f32(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|i| rng.unit() * if i % 97 == 3 { 40.0 } else { 2.0 }).collect()
}

fn assert_close(got: &[f32], want: &[f32], max_rel_rms: f64, max_abs_tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut sq_diff = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut worst_abs = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{what}: non-finite at {i}: got {g}, want {w}");
        let d = (g - w).abs();
        if d > worst_abs {
            worst_abs = d;
            worst_idx = i;
        }
        sq_diff += (d as f64) * (d as f64);
        sq_ref += (w as f64) * (w as f64);
    }
    let rel_rms = if sq_ref > 0.0 { (sq_diff / sq_ref).sqrt() } else { sq_diff.sqrt() };
    assert!(
        rel_rms <= max_rel_rms && worst_abs <= max_abs_tol,
        "{what}: rel_rms={rel_rms:.3e} (limit {max_rel_rms:.1e}), max_abs={worst_abs:.3e} at {worst_idx} (got {}, want {}, limit {max_abs_tol:.1e})",
        got[worst_idx],
        want[worst_idx]
    );
}

fn weight_scale(rng: &mut Rng, i: usize) -> f32 {
    let v = match i % 17 {
        0 => 0.0,
        1 => f32::from_bits(0x3380_0000),
        _ => rng.unit() * 0.1,
    };
    f16_to_f32(f32_to_f16(v))
}

#[test]
fn compressed_head_matches_reconstructed_weights() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(809);
    for (rows, cols) in [(1usize, 32usize), (13, 96), (17, 256)] {
        let qs: Vec<i8> = (0..rows * cols).map(|_| ((rng.next() % 255) as i16 - 127) as i8).collect();
        let rs: Vec<u8> = (0..rows * cols / 2).map(|_| (rng.next() & 255) as u8).collect();
        let ds: Vec<u16> = (0..rows * cols / 32).map(|_| f32_to_f16(rng.unit().abs() * 0.02)).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let mut want = vec![0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                let nib = if c % 2 == 0 { rs[i / 2] & 15 } else { rs[i / 2] >> 4 };
                let w = f16_to_f32(ds[i / 32]) * (qs[i] as f32 + (nib as i32 - 8) as f32 / 16.0);
                want[r] = w.mul_add(x[c], want[r]);
            }
        }
        let (qb, rb, db, xb) = (g.device.upload(&qs).unwrap(), g.device.upload(&rs).unwrap(), g.device.upload(&ds).unwrap(), g.device.upload(&x).unwrap());
        let out = g.device.alloc_zeroed::<f32>(rows).unwrap();
        g.q2.lm_head_q12(&g.stream, &qb, &rb, &db, &xb, &out, rows, cols).unwrap();
        g.stream.synchronize().unwrap();
        assert_close(&out.to_vec().unwrap(), &want, 2e-6, 2e-5, "compressed output head");
    }
}

#[test]
fn fast_attention_decode_and_batch_match_cpu_within_tolerance() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(101);
    let cases: &[(usize, usize, usize, usize, &[usize])] = &[
        (6, 2, 32, 64, &[1, 17, 64]),
        (5, 1, 64, 128, &[1, 64]),
        (8, 2, 64, 512, &[1, 16, 256, 257, 512]),
        (16, 4, 128, 1024, &[1, 17, 256, 257, 512, 1000]),
        (16, 2, 128, 512, &[1, 257, 512]),
        (12, 4, 256, 2048, &[1, 32, 256, 257, 1000, 2048]),
    ];

    for &(qh, kvh, hd, cache_len, lengths) in cases {
        let gqa = qh / kvh;
        let mut k_host = vec![0u16; kvh * cache_len * hd];
        let mut v_host = vec![0u16; kvh * cache_len * hd];
        let mut cpu_kv = KVCache::new(1, cache_len, kvh, hd);
        for pos in 0..cache_len {
            let k: Vec<u16> = (0..kvh * hd).map(|_| f32_to_f16(rng.unit() * 1.5)).collect();
            let v: Vec<u16> = (0..kvh * hd).map(|_| f32_to_f16(rng.unit() * 1.5)).collect();
            cpu_kv.append(0, pos, &k, &v);
            for h in 0..kvh {
                let at = (h * cache_len + pos) * hd;
                k_host[at..at + hd].copy_from_slice(&k[h * hd..(h + 1) * hd]);
                v_host[at..at + hd].copy_from_slice(&v[h * hd..(h + 1) * hd]);
            }
        }
        let k_dev = g.device.upload(&k_host).unwrap();
        let v_dev = g.device.upload(&v_host).unwrap();
        let ws = FastAttentionWorkspace::new(&g.device, qh, hd).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut vkq, mut acc) = (vec![0u16; hd], vec![0f32; hd]);

        for &len in lengths {
            let q_host: Vec<f32> = (0..qh * hd).map(|_| rng.unit() * 1.2).collect();
            let q_dev = g.device.upload(&q_host).unwrap();
            let out_dev = g.device.alloc_zeroed::<f32>(qh * hd).unwrap();
            let pos_dev = g.device.upload(&[(len - 1) as i32]).unwrap();
            let layout = AttentionLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, cache_len, max_len: len, sliding_window: 0 };
            g.attn.attention(&g.stream, layout, scale, &k_dev, &v_dev, &q_dev, &out_dev, &pos_dev, &ws).unwrap();
            g.stream.synchronize().unwrap();
            let got = out_dev.to_vec().unwrap();

            let mut want = vec![0.0f32; qh * hd];
            for h in 0..qh {
                let qs = &q_host[h * hd..(h + 1) * hd];
                let q16: Vec<u16> = qs.iter().map(|&x| f32_to_f16(x)).collect();
                attend_head(&q16, qs, &cpu_kv, 0, h / gqa, len, scale, &mut vkq, &mut acc, &mut want[h * hd..(h + 1) * hd], true);
            }
            assert_close(&got, &want, 2e-4, 5e-4, &format!("fast_attn decode qh={qh} hd={hd} len={len}"));
        }

        // Batched prefill check across multiple positions simultaneously (including multi-tile and tail tokens).
        for &batch_tokens in &[3usize, 12usize, 33usize] {
            if batch_tokens > lengths[lengths.len() - 1] {
                continue;
            }
            let batch_pos: Vec<i32> = (0..batch_tokens).map(|t| (lengths[lengths.len() - 1] - batch_tokens + t) as i32).collect();
            let q_batch: Vec<f32> = (0..batch_tokens * qh * hd).map(|_| rng.unit() * 1.2).collect();
            let q_dev = g.device.upload(&q_batch).unwrap();
            let pos_dev = g.device.upload(&batch_pos).unwrap();
            let out_dev = g.device.alloc_zeroed::<f32>(batch_tokens * qh * hd).unwrap();
            let layout = AttentionLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, cache_len, max_len: cache_len, sliding_window: 0 };
            g.attn.attention_batch(&g.stream, batch_tokens, layout, scale, &k_dev, &v_dev, &q_dev, &out_dev, &pos_dev).unwrap();
            g.stream.synchronize().unwrap();
            let got_batch = out_dev.to_vec().unwrap();

            let mut want_batch = vec![0.0f32; batch_tokens * qh * hd];
            for (t, &p) in batch_pos.iter().enumerate() {
                let len = (p + 1) as usize;
                for h in 0..qh {
                    let qs = &q_batch[(t * qh + h) * hd..(t * qh + h + 1) * hd];
                    let q16: Vec<u16> = qs.iter().map(|&x| f32_to_f16(x)).collect();
                    attend_head(&q16, qs, &cpu_kv, 0, h / gqa, len, scale, &mut vkq, &mut acc, &mut want_batch[(t * qh + h) * hd..(t * qh + h + 1) * hd], true);
                }
            }
            assert_close(&got_batch, &want_batch, 2e-4, 5e-4, &format!("fast_attn batch qh={qh} hd={hd} bt={batch_tokens}"));
        }
    }
}

#[test]
fn fast_q2_gemv_and_moe_match_cpu_within_tolerance() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(202);
    for &(rows, cols) in &[(16usize, 64usize), (33, 192), (128, 640), (1536, 2048), (4096, 3072), (1024, 12288)] {
        let trits: Vec<i8> = (0..rows * cols).map(|_| rng.trit()).collect();
        let packed = pack_matrix(&trits, rows, cols);
        let scales_f32: Vec<f32> = (0..rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
        let scales_f16: Vec<u16> = scales_f32.iter().map(|&s| f32_to_f16(s)).collect();
        let mat = BlockScaledMatrix::new(&g.device, &packed, &scales_f16, rows, cols).unwrap();

        let x = activations_f32(cols, &mut rng);
        let mut qs_host = vec![0i8; cols];
        let mut ad_host = vec![0.0f32; cols / 32];
        quantize_q8_0_scalar(&x, &mut qs_host, &mut ad_host);

        let mut want = vec![0.0f32; rows];
        gemv_block_scaled_1xn(&packed, &scales_f32, &qs_host, &ad_host, rows, cols, &mut want);

        let qs_dev = g.device.upload(&qs_host).unwrap();
        let ad_dev = g.device.upload(&ad_host).unwrap();
        let out_dev = g.device.alloc_zeroed::<f32>(rows + 16).unwrap();
        g.q2.gemv_into(&g.stream, &mat, &qs_dev, &ad_dev, &out_dev, 7).unwrap();
        g.stream.synchronize().unwrap();
        let got = out_dev.to_vec().unwrap();
        assert_close(&got[7..7 + rows], &want, 1e-5, 5e-4, &format!("gemv_q2_fast {rows}x{cols}"));
    }

    // MoE expert GEMV check.
    let (n_experts, rows, cols, slots) = (16usize, 256usize, 640usize, 6usize);
    let trits: Vec<i8> = (0..n_experts * rows * cols).map(|_| rng.trit()).collect();
    let packed = pack_matrix(&trits, n_experts * rows, cols);
    let scales_f32: Vec<f32> = (0..n_experts * rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
    let scales_f16: Vec<u16> = scales_f32.iter().map(|&s| f32_to_f16(s)).collect();
    let experts = BlockScaledExperts::new(&g.device, &packed, &scales_f16, n_experts, rows, cols).unwrap();

    let chosen_host: Vec<i32> = vec![3, 0, 15, 7, 2, 11];
    let mut qs_all = vec![0i8; slots * cols];
    let mut ad_all = vec![0.0f32; slots * (cols / 32)];
    let mut want_all = vec![0.0f32; slots * rows];
    let rb = row_bytes(cols);
    let sb = cols / 64;
    for slot in 0..slots {
        let x = activations_f32(cols, &mut rng);
        quantize_q8_0_scalar(&x, &mut qs_all[slot * cols..(slot + 1) * cols], &mut ad_all[slot * (cols / 32)..(slot + 1) * (cols / 32)]);
        let e = chosen_host[slot] as usize;
        gemv_block_scaled_1xn(
            &packed[e * rows * rb..(e + 1) * rows * rb],
            &scales_f32[e * rows * sb..(e + 1) * rows * sb],
            &qs_all[slot * cols..(slot + 1) * cols],
            &ad_all[slot * (cols / 32)..(slot + 1) * (cols / 32)],
            rows,
            cols,
            &mut want_all[slot * rows..(slot + 1) * rows],
        );
    }
    let chosen_dev = g.device.upload(&chosen_host).unwrap();
    let qs_dev = g.device.upload(&qs_all).unwrap();
    let ad_dev = g.device.upload(&ad_all).unwrap();
    let out_dev = g.device.alloc_zeroed::<f32>(slots * rows).unwrap();
    g.q2.gemv_moe(&g.stream, &experts, &chosen_dev, slots, &qs_dev, cols, &ad_dev, cols / 32, &out_dev, rows).unwrap();
    g.stream.synchronize().unwrap();
    let got = out_dev.to_vec().unwrap();
    assert_close(&got, &want_all, 1e-5, 5e-4, "gemv_q2_moe_fast");
}

#[test]
fn fast_q2_tensor_core_prefill_matches_cpu_within_tolerance() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(303);
    for &(rows, cols) in &[(16usize, 64usize), (32, 192), (64, 640), (128, 2048), (256, 3072)] {
        let trits: Vec<i8> = (0..rows * cols).map(|_| rng.trit()).collect();
        let packed = pack_matrix(&trits, rows, cols);
        let scales_f32: Vec<f32> = (0..rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
        let scales_f16: Vec<u16> = scales_f32.iter().map(|&s| f32_to_f16(s)).collect();
        let mat = BlockScaledMatrix::new(&g.device, &packed, &scales_f16, rows, cols).unwrap();

        for &tokens in &[1usize, 7, 8, 16, 17, 33, 64] {
            let x = activations_f32(tokens * cols, &mut rng);
            let mut want = vec![0.0f32; tokens * rows];
            for t in 0..tokens {
                let mut qs = vec![0i8; cols];
                let mut ad = vec![0.0f32; cols / 32];
                quantize_q8_0_scalar(&x[t * cols..(t + 1) * cols], &mut qs, &mut ad);
                gemv_block_scaled_1xn(&packed, &scales_f32, &qs, &ad, rows, cols, &mut want[t * rows..(t + 1) * rows]);
            }

            let out_off = 5usize;
            let out_stride = rows + 11;
            let x_dev = g.device.upload(&x).unwrap();
            let qs_dev = g.device.alloc_zeroed::<i8>(tokens * act_stride(cols)).unwrap();
            let ad_dev = g.device.alloc_zeroed::<f32>(tokens * (cols / 32)).unwrap();
            let out_dev = g.device.alloc_zeroed::<f32>(out_off + tokens * out_stride).unwrap();
            g.prefill_q2.quantize(&g.stream, &x_dev, &qs_dev, &ad_dev, tokens, cols).unwrap();
            g.prefill_q2.gemm_into(&g.stream, &mat, tokens, &qs_dev, &ad_dev, &out_dev, out_off, out_stride).unwrap();
            g.stream.synchronize().unwrap();
            let raw = out_dev.to_vec().unwrap();
            let mut got = Vec::with_capacity(tokens * rows);
            for t in 0..tokens {
                got.extend_from_slice(&raw[out_off + t * out_stride..out_off + t * out_stride + rows]);
            }
            assert_close(&got, &want, 1e-5, 5e-4, &format!("gemm_q2_tc {rows}x{cols} tokens={tokens}"));
        }
    }
}

#[test]
fn fast_q2_tc_experts_match_cpu_within_tolerance() {
    let Some(g) = gpu() else { return };
    let pn = PrefillNemotron::new(&g.device).unwrap();
    let mut rng = Rng(355);
    for &(n_experts, rows, cols, tokens, used, act_div) in &[
        (8usize, 64usize, 192usize, 19usize, 3usize, 3usize),
        (16, 128, 320, 35, 4, 1),
        (12, 16, 640, 21, 2, 2),
        (1, 64, 192, 1, 1, 1),
        (1, 64, 192, 8, 1, 1),
        (1, 64, 192, 9, 1, 1),
        (1, 128, 320, 16, 1, 1),
        (1, 128, 320, 17, 1, 1),
    ] {
        let trits: Vec<i8> = (0..n_experts * rows * cols).map(|_| rng.trit()).collect();
        let mut packed = Vec::with_capacity(n_experts * rows * row_bytes(cols));
        for e in 0..n_experts {
            let s = e * rows * cols;
            packed.extend_from_slice(&pack_matrix(&trits[s..s + rows * cols], rows, cols));
        }
        let scales_f32: Vec<f32> = (0..n_experts * rows * (cols / 64)).map(|i| weight_scale(&mut rng, i)).collect();
        let scales_f16: Vec<u16> = scales_f32.iter().map(|&s| f32_to_f16(s)).collect();
        let experts = BlockScaledExperts::new(&g.device, &packed, &scales_f16, n_experts, rows, cols).unwrap();

        let entries = tokens * used;
        let n_acts = entries.div_ceil(act_div);
        let x = activations_f32(n_acts * cols, &mut rng);
        let chosen: Vec<i32> = (0..entries).map(|_| (rng.next() % n_experts as u64) as i32).collect();

        let mut want = vec![0.0f32; entries * rows];
        let p_stride = row_bytes(cols) * rows;
        let s_stride = rows * (cols / 64);
        for e in 0..entries {
            let ex = chosen[e] as usize;
            let ar = e / act_div;
            let mut qs = vec![0i8; cols];
            let mut ad = vec![0.0f32; cols / 32];
            quantize_q8_0_scalar(&x[ar * cols..(ar + 1) * cols], &mut qs, &mut ad);
            gemv_block_scaled_1xn(
                &packed[ex * p_stride..(ex + 1) * p_stride],
                &scales_f32[ex * s_stride..(ex + 1) * s_stride],
                &qs,
                &ad,
                rows,
                cols,
                &mut want[e * rows..(e + 1) * rows],
            );
        }

        let x_dev = g.device.upload(&x).unwrap();
        let qs_dev = g.device.alloc_zeroed::<i8>(n_acts * act_stride(cols)).unwrap();
        let ad_dev = g.device.alloc_zeroed::<f32>(n_acts * (cols / 32)).unwrap();
        let chosen_dev = g.device.upload(&chosen).unwrap();
        let entries_dev = g.device.alloc_zeroed::<i32>(entries).unwrap();
        let tiles_dev = g.device.alloc_zeroed::<i32>(expert_tile_words(entries, n_experts, EXPERT_TILE_ENTRIES)).unwrap();
        let out_stride = rows + 5;
        let out_dev = g.device.alloc_zeroed::<f32>(entries * out_stride).unwrap();

        pn.group(&g.stream, &chosen_dev, &entries_dev, &tiles_dev, entries, n_experts, EXPERT_TILE_ENTRIES).unwrap();
        g.prefill_q2.quantize(&g.stream, &x_dev, &qs_dev, &ad_dev, n_acts, cols).unwrap();
        g.prefill_q2
            .gemm_experts(&g.stream, &experts, entries, &tiles_dev, &entries_dev, &qs_dev, &ad_dev, act_div, &out_dev, out_stride)
            .unwrap();
        g.stream.synchronize().unwrap();
        let raw = out_dev.to_vec().unwrap();
        let mut got = Vec::with_capacity(entries * rows);
        for e in 0..entries {
            got.extend_from_slice(&raw[e * out_stride..e * out_stride + rows]);
        }
        assert_close(&got, &want, 1e-5, 5e-4, &format!("gemm_q2_tc_experts {n_experts}x{rows}x{cols} act_div={act_div}"));
    }
}

#[test]
fn fast_rms_norm_and_fused_quant_match_cpu_within_tolerance() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(404);
    let eps = 1e-5f32;
    for &cols in &[64usize, 640, 2048, 3072, 4096] {
        for &tokens in &[1usize, 17] {
            let x_init = activations_f32(tokens * cols, &mut rng);
            let delta_host = activations_f32(tokens * cols, &mut rng);
            let gamma_host: Vec<f32> = (0..cols).map(|_| 0.5 + rng.unit().abs()).collect();
            let stride = act_stride(cols);

            // 1. Standalone fast RMSNorm rows.
            let x_dev = g.device.upload(&x_init).unwrap();
            let gamma_dev = g.device.upload(&gamma_host).unwrap();
            let out_dev = g.device.alloc_zeroed::<f32>(tokens * cols).unwrap();
            g.q2.rms_norm_rows(&g.stream, &x_dev, 0, &gamma_dev, &out_dev, 0, tokens, cols, eps).unwrap();
            g.stream.synchronize().unwrap();
            let got_norm = out_dev.to_vec().unwrap();
            let mut want_norm = vec![0.0f32; tokens * cols];
            for t in 0..tokens {
                rms_norm(&x_init[t * cols..(t + 1) * cols], &gamma_host, eps, &mut want_norm[t * cols..(t + 1) * cols]);
            }
            assert_close(&got_norm, &want_norm, 1e-5, 5e-4, &format!("rms_norm_rows_fast t={tokens} cols={cols}"));

            // 2. Fused residual add + RMSNorm + Q8_0 quantization (with q_stride = act_stride(cols)).
            let x_fused = g.device.upload(&x_init).unwrap();
            let delta_dev = g.device.upload(&delta_host).unwrap();
            let qs_dev = g.device.alloc_zeroed::<i8>(tokens * stride).unwrap();
            let ad_dev = g.device.alloc_zeroed::<f32>(tokens * (cols / 32)).unwrap();
            g.q2.rms_norm_q8_quant(&g.stream, &x_fused, Some(&gamma_dev), Some(&delta_dev), &qs_dev, &ad_dev, tokens, cols, stride, eps).unwrap();
            g.stream.synchronize().unwrap();
            let got_x = x_fused.to_vec().unwrap();
            let got_qs = qs_dev.to_vec().unwrap();
            let got_ad = ad_dev.to_vec().unwrap();

            for t in 0..tokens {
                let mut added = vec![0.0f32; cols];
                for i in 0..cols {
                    added[i] = x_init[t * cols + i] + delta_host[t * cols + i];
                }
                assert_close(&got_x[t * cols..(t + 1) * cols], &added, 1e-6, 1e-5, "fused residual x update");
                let mut normed = vec![0.0f32; cols];
                rms_norm(&added, &gamma_host, eps, &mut normed);
                let mut want_qs = vec![0i8; cols];
                let mut want_ad = vec![0.0f32; cols / 32];
                quantize_q8_0_scalar(&normed, &mut want_qs, &mut want_ad);
                assert_close(&got_ad[t * (cols / 32)..(t + 1) * (cols / 32)], &want_ad, 1e-5, 5e-4, "fused q8 scales");
                for i in 0..cols {
                    let diff = (got_qs[t * stride + i] as i32 - want_qs[i] as i32).abs();
                    assert!(diff <= 1, "fused q8 code diff {diff} at t={t} i={i} (got {}, want {})", got_qs[t * stride + i], want_qs[i]);
                }
            }

            // 3. Quantize-only mode (gamma = None, delta = None).
            let qs_only = g.device.alloc_zeroed::<i8>(tokens * cols).unwrap();
            let ad_only = g.device.alloc_zeroed::<f32>(tokens * (cols / 32)).unwrap();
            g.q2.rms_norm_q8_quant(&g.stream, &x_dev, None, None, &qs_only, &ad_only, tokens, cols, cols, eps).unwrap();
            g.stream.synchronize().unwrap();
            let got_ad_only = ad_only.to_vec().unwrap();
            for t in 0..tokens {
                let mut want_qs = vec![0i8; cols];
                let mut want_ad = vec![0.0f32; cols / 32];
                quantize_q8_0_scalar(&x_init[t * cols..(t + 1) * cols], &mut want_qs, &mut want_ad);
                assert_close(&got_ad_only[t * (cols / 32)..(t + 1) * (cols / 32)], &want_ad, 1e-5, 5e-4, "quant-only scales");
            }
        }
    }
}

#[test]
fn fast_hybrid_hadamard_gemv_gdn_and_mamba_match_exact_within_tolerance() {
    let Some(g) = gpu() else { return };
    let hy_exact = HybridKernels::new(&g.device).unwrap();
    let ph_exact = PrefillHybrid::new(&g.device).unwrap();
    let nem_exact = NemotronKernels::new(&g.device).unwrap();
    let pn_exact = PrefillNemotron::new(&g.device).unwrap();
    let mut rng = Rng(606);

    // 1. Warp-shuffle Hadamard & fused Hadamard+Q8 across small (32), medium (128, 256), and multi-wave (2048) blocks, with perm & signs.
    for &(tokens, n, block, with_perm) in &[(1usize, 128usize, 32usize, false), (4, 512, 128, true), (2, 2048, 2048, false)] {
        let x: Vec<f32> = (0..tokens * n).map(|_| rng.unit() * 1.5).collect();
        let signs: Vec<f32> = (0..n).map(|_| if rng.unit() >= 0.0 { 1.0 } else { -1.0 }).collect();
        let perm = if with_perm { Some(ValueHeadPermutation { head_dim: 64, k_heads: 2, repeats: n / 128 }) } else { None };
        let x_dev = g.device.upload(&x).unwrap();
        let s_dev = g.device.upload(&signs).unwrap();

        let want_out = g.device.alloc_zeroed::<f32>(tokens * n).unwrap();
        let got_out = g.device.alloc_zeroed::<f32>(tokens * n).unwrap();
        ph_exact.hadamard(&g.stream, tokens, &x_dev, &want_out, n, block, Some(&s_dev), perm).unwrap();
        g.fast_hybrid.hadamard(&g.stream, tokens, &x_dev, &got_out, n, block, Some(&s_dev), perm).unwrap();

        let stride = act_stride(n);
        let qs_dev = g.device.alloc_zeroed::<i8>(tokens * stride).unwrap();
        let ad_dev = g.device.alloc_zeroed::<f32>(tokens * (n / 32)).unwrap();
        g.fast_hybrid
            .hadamard_q8_quant(&g.stream, tokens, &x_dev, &qs_dev, &ad_dev, n, stride, block, Some(&s_dev), perm)
            .unwrap();
        g.stream.synchronize().unwrap();

        let want_v = want_out.to_vec().unwrap();
        let got_v = got_out.to_vec().unwrap();
        assert_close(&got_v, &want_v, 1e-5, 1e-5, &format!("fast_hadamard block={block}"));

        let got_qs = qs_dev.to_vec().unwrap();
        let got_ad = ad_dev.to_vec().unwrap();
        for t in 0..tokens {
            let mut want_qs = vec![0i8; n];
            let mut want_ad = vec![0.0f32; n / 32];
            quantize_q8_0_scalar(&want_v[t * n..(t + 1) * n], &mut want_qs, &mut want_ad);
            assert_close(&got_ad[t * (n / 32)..(t + 1) * (n / 32)], &want_ad, 1e-5, 5e-4, &format!("fast_hadamard_q8 ad block={block}"));
            for i in 0..n {
                let diff = (got_qs[t * stride + i] as i32 - want_qs[i] as i32).abs();
                assert!(diff <= 1, "fast_hadamard_q8 qs diff {diff} at t={t} i={i} (got {}, want {})", got_qs[t * stride + i], want_qs[i]);
            }
        }
    }

    // 2. Vectorized F32, BF16, and shared-memory Q8_0 GEMV/GEMM.
    for &(tokens, rows, cols) in &[(1usize, 32usize, 256usize), (1, 128, 320), (5, 64, 256)] {
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| rng.unit() * 0.5).collect();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.unit() * 1.2).collect();
        let w_dev = g.device.upload(&w_f32).unwrap();
        let x_dev = g.device.upload(&x).unwrap();
        let want_f32 = g.device.alloc_zeroed::<f32>(tokens * rows).unwrap();
        let got_f32 = g.device.alloc_zeroed::<f32>(tokens * rows).unwrap();
        ph_exact.gemv_f32(&g.stream, tokens, &w_dev, &x_dev, &want_f32, 0, rows, rows, cols).unwrap();
        g.fast_hybrid.gemv_f32(&g.stream, tokens, &w_dev, &x_dev, &got_f32, 0, rows, rows, cols).unwrap();

        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let wb_dev = g.device.upload(&w_bf16).unwrap();
        let got_bf16 = g.device.alloc_zeroed::<f32>(tokens * rows).unwrap();
        g.fast_hybrid.gemv_bf16(&g.stream, tokens, &wb_dev, &x_dev, &got_bf16, 0, rows, rows, cols).unwrap();
        g.stream.synchronize().unwrap();
        assert_close(&got_f32.to_vec().unwrap(), &want_f32.to_vec().unwrap(), 1e-5, 5e-5, "fast_gemv_f32");
        let mut want_bf16 = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                let mut sum = 0.0f64;
                for c in 0..cols {
                    let wf = f32::from_bits((w_bf16[r * cols + c] as u32) << 16) as f64;
                    sum += wf * x[t * cols + c] as f64;
                }
                want_bf16[t * rows + r] = sum as f32;
            }
        }
        assert_close(&got_bf16.to_vec().unwrap(), &want_bf16, 1e-5, 5e-5, "fast_gemv_bf16");
    }

    {
        let (rows, cols) = (129usize, 256usize);
        let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 1.3).collect();
        let mut qs_x = vec![0i8; cols];
        let mut ad_x = vec![0.0f32; cols / 32];
        quantize_q8_0_scalar(&x, &mut qs_x, &mut ad_x);
        let w_qs: Vec<i8> = (0..rows * cols).map(|_| ((rng.next() % 200) as i32 - 100) as i8).collect();
        let w_sc: Vec<u16> = (0..rows * (cols / 32)).map(|i| f32_to_f16(weight_scale(&mut rng, i))).collect();
        let q8 = Q8Matrix::new(&g.device, &w_qs, &w_sc, rows, cols).unwrap();
        let qs_dev = g.device.upload(&qs_x).unwrap();
        let ad_dev = g.device.upload(&ad_x).unwrap();
        let want_out = g.device.alloc_zeroed::<f32>(rows).unwrap();
        let got_out = g.device.alloc_zeroed::<f32>(rows).unwrap();
        nem_exact.gemv_q8(&g.stream, &q8, &qs_dev, &ad_dev, &want_out).unwrap();
        g.fast_hybrid.gemv_q8(&g.stream, &q8, &qs_dev, &ad_dev, &got_out).unwrap();
        g.stream.synchronize().unwrap();
        assert_close(&got_out.to_vec().unwrap(), &want_out.to_vec().unwrap(), 1e-5, 5e-5, "fast_gemv_q8");
    }

    // 3. Fast GDN & Mamba-2 math kernels against Exact.
    let gdn = DeltaNetLayout { k_heads: 4, v_heads: 8, head_dim: 64, kernel: 4 };
    let tokens = 6usize;
    let ch = gdn.channels();
    let beta_raw = g.device.upload(&(0..tokens * gdn.v_heads).map(|_| rng.unit() * 2.0).collect::<Vec<_>>()).unwrap();
    let alpha_raw = g.device.upload(&(0..tokens * gdn.v_heads).map(|_| rng.unit() * 2.0).collect::<Vec<_>>()).unwrap();
    let dt_bias = g.device.upload(&(0..gdn.v_heads).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let a_param = g.device.upload(&(0..gdn.v_heads).map(|_| -rng.unit().abs() - 0.1).collect::<Vec<_>>()).unwrap();
    let (beta_e, gate_e) = (g.device.alloc_zeroed(tokens * gdn.v_heads).unwrap(), g.device.alloc_zeroed(tokens * gdn.v_heads).unwrap());
    let (beta_f, gate_f) = (g.device.alloc_zeroed(tokens * gdn.v_heads).unwrap(), g.device.alloc_zeroed(tokens * gdn.v_heads).unwrap());
    ph_exact.gates(&g.stream, tokens, &beta_raw, &alpha_raw, &dt_bias, &a_param, &beta_e, &gate_e, gdn.v_heads).unwrap();
    g.fast_hybrid.gdn_gates(&g.stream, tokens, &beta_raw, &alpha_raw, &dt_bias, &a_param, &beta_f, &gate_f, gdn.v_heads).unwrap();

    let conv_in = g.device.upload(&(0..tokens * ch).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let conv_w = g.device.upload(&(0..ch * gdn.kernel).map(|_| rng.unit() * 0.5).collect::<Vec<_>>()).unwrap();
    let (cst_e, cst_f) = (g.device.alloc_zeroed(gdn.conv_state_len()).unwrap(), g.device.alloc_zeroed(gdn.conv_state_len()).unwrap());
    let (cout_e, cout_f) = (g.device.alloc_zeroed(tokens * ch).unwrap(), g.device.alloc_zeroed(tokens * ch).unwrap());
    ph_exact.conv(&g.stream, tokens, gdn, &conv_in, &cst_e, &conv_w, &cout_e, true).unwrap();
    g.fast_hybrid.gdn_conv_batch(&g.stream, tokens, gdn, &conv_in, &cst_f, &conv_w, &cout_f, true).unwrap();
    ph_exact.l2_norm(&g.stream, tokens, gdn, &cout_e, 1e-5).unwrap();
    g.fast_hybrid.gdn_l2_norm(&g.stream, tokens, gdn, &cout_f, 1e-5).unwrap();

    let (sst_e, sst_f) = (g.device.alloc_zeroed(gdn.ssm_state_len()).unwrap(), g.device.alloc_zeroed(gdn.ssm_state_len()).unwrap());
    let (rec_e, rec_f) = (g.device.alloc_zeroed(tokens * gdn.v_heads * gdn.head_dim).unwrap(), g.device.alloc_zeroed(tokens * gdn.v_heads * gdn.head_dim).unwrap());
    ph_exact.recurrence(&g.stream, tokens, gdn, &sst_e, &cout_e, &beta_e, &gate_e, &rec_e, true).unwrap();
    g.fast_hybrid.gdn_recur_batch(&g.stream, tokens, gdn, &sst_f, &cout_f, &beta_f, &gate_f, &rec_f, true).unwrap();
    let norm_w = g.device.upload(&(0..gdn.head_dim).map(|_| 1.0 + rng.unit() * 0.2).collect::<Vec<_>>()).unwrap();
    let z = g.device.upload(&(0..tokens * gdn.v_heads * gdn.head_dim).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let (gn_e, gn_f) = (g.device.alloc_zeroed(tokens * gdn.v_heads * gdn.head_dim).unwrap(), g.device.alloc_zeroed(tokens * gdn.v_heads * gdn.head_dim).unwrap());
    ph_exact.gated_norm(&g.stream, tokens, gdn, &rec_e, &norm_w, &z, &gn_e, 1e-5).unwrap();
    g.fast_hybrid.gdn_gated_norm(&g.stream, tokens, gdn, &rec_f, &norm_w, &z, &gn_f, 1e-5).unwrap();
    let _ = &hy_exact;

    let ml = MambaLayout { d_inner: 256, d_state: 128, n_group: 2, n_head: 8, kernel: 4 };
    let ma_in = g.device.upload(&(0..tokens * ml.in_proj_rows()).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let mcw = g.device.upload(&(0..ml.channels() * ml.kernel).map(|_| rng.unit() * 0.4).collect::<Vec<_>>()).unwrap();
    let mcb = g.device.upload(&(0..ml.channels()).map(|_| rng.unit() * 0.1).collect::<Vec<_>>()).unwrap();
    let (mcst_e, mcst_f) = (g.device.alloc_zeroed(ml.conv_state_len()).unwrap(), g.device.alloc_zeroed(ml.conv_state_len()).unwrap());
    let (mco_e, mco_f) = (g.device.alloc_zeroed(tokens * ml.channels()).unwrap(), g.device.alloc_zeroed(tokens * ml.channels()).unwrap());
    pn_exact.conv(&g.stream, tokens, ml, &ma_in, &mcst_e, &mcw, &mcb, &mco_e, true).unwrap();
    g.fast_hybrid.mamba_conv_batch(&g.stream, tokens, ml, &ma_in, &mcst_f, &mcw, &mcb, &mco_f, true).unwrap();
    let mdt = g.device.upload(&(0..ml.n_head).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let ma = g.device.upload(&(0..ml.n_head).map(|_| -rng.unit().abs() - 0.1).collect::<Vec<_>>()).unwrap();
    let md = g.device.upload(&(0..ml.n_head).map(|_| rng.unit()).collect::<Vec<_>>()).unwrap();
    let (msp_e, mda_e) = (g.device.alloc_zeroed(tokens * ml.n_head).unwrap(), g.device.alloc_zeroed(tokens * ml.n_head).unwrap());
    let (msp_f, mda_f) = (g.device.alloc_zeroed(tokens * ml.n_head).unwrap(), g.device.alloc_zeroed(tokens * ml.n_head).unwrap());
    pn_exact.step_widths(&g.stream, tokens, ml, &ma_in, &mdt, &ma, &msp_e, &mda_e).unwrap();
    g.fast_hybrid.mamba_dt_batch(&g.stream, tokens, ml, &ma_in, &mdt, &ma, &msp_f, &mda_f).unwrap();
    let (msst_e, msst_f) = (g.device.alloc_zeroed(ml.ssm_state_len()).unwrap(), g.device.alloc_zeroed(ml.ssm_state_len()).unwrap());
    let (my_e, my_f) = (g.device.alloc_zeroed(tokens * ml.d_inner).unwrap(), g.device.alloc_zeroed(tokens * ml.d_inner).unwrap());
    pn_exact.scan(&g.stream, tokens, ml, &msst_e, &mco_e, &msp_e, &mda_e, &md, &my_e, true).unwrap();
    g.fast_hybrid.mamba_scan_batch(&g.stream, tokens, ml, &msst_f, &mco_f, &msp_f, &mda_f, &md, &my_f, true).unwrap();
    g.stream.synchronize().unwrap();

    assert_close(&gn_f.to_vec().unwrap(), &gn_e.to_vec().unwrap(), 1e-4, 5e-4, "fast_gdn chain");
    assert_close(&my_f.to_vec().unwrap(), &my_e.to_vec().unwrap(), 1e-4, 5e-4, "fast_mamba chain");
}

#[test]
fn fast_exp7_fusions_and_i2s_paths_match_exact_within_tolerance() {
    let Some(g) = gpu() else { return };
    let layer_exact = LayerKernels::new(&g.device).unwrap();
    let pl_exact = PrefillLayer::new(&g.device).unwrap();
    let mut rng = Rng(707);

    // 1. Fused attention_q8 vs attention + quantize_q8_0_scalar.
    let (qh, kvh, hd, cache_len, len) = (16usize, 4usize, 128usize, 512usize, 320usize);
    let q_dim = qh * hd;
    let k_host: Vec<u16> = (0..kvh * cache_len * hd).map(|_| f32_to_f16(rng.unit() * 1.4)).collect();
    let v_host: Vec<u16> = (0..kvh * cache_len * hd).map(|_| f32_to_f16(rng.unit() * 1.4)).collect();
    let q_host: Vec<f32> = (0..q_dim).map(|_| rng.unit() * 1.2).collect();
    let (k_dev, v_dev, q_dev) = (g.device.upload(&k_host).unwrap(), g.device.upload(&v_host).unwrap(), g.device.upload(&q_host).unwrap());
    let pos_dev = g.device.upload(&[(len - 1) as i32]).unwrap();
    let ws = FastAttentionWorkspace::new(&g.device, qh, hd).unwrap();
    let layout = AttentionLayout { q_heads: qh, kv_heads: kvh, head_dim: hd, cache_len, max_len: len, sliding_window: 0 };
    let scale = 1.0 / (hd as f32).sqrt();
    let attn_out_dev = g.device.alloc_zeroed::<f32>(q_dim).unwrap();
    let qs_dev = g.device.alloc_zeroed::<i8>(q_dim).unwrap();
    let ad_dev = g.device.alloc_zeroed::<f32>(q_dim / 32).unwrap();
    g.attn.attention(&g.stream, layout, scale, &k_dev, &v_dev, &q_dev, &attn_out_dev, &pos_dev, &ws).unwrap();
    g.attn.attention_q8(&g.stream, layout, scale, &k_dev, &v_dev, &q_dev, &qs_dev, &ad_dev, &pos_dev, &ws).unwrap();
    g.stream.synchronize().unwrap();
    let attn_out = attn_out_dev.to_vec().unwrap();
    let mut want_qs = vec![0i8; q_dim];
    let mut want_ad = vec![0.0f32; q_dim / 32];
    quantize_q8_0_scalar(&attn_out, &mut want_qs, &mut want_ad);
    assert_close(&ad_dev.to_vec().unwrap(), &want_ad, 1e-5, 5e-4, "attention_q8 ad");
    let got_qs = qs_dev.to_vec().unwrap();
    for i in 0..q_dim {
        assert!((got_qs[i] as i32 - want_qs[i] as i32).abs() <= 1, "attention_q8 qs mismatch at {i}");
    }

    // 2. act_q8_quant_fast (modes 0, 1, 2).
    let tokens = 3usize;

    for &mode in &[0i32, 1, 2] {
        let inter = 256usize;
        let stride = act_stride(inter);
        let src_cols = if mode == 0 { inter } else { 2 * inter };
        let src: Vec<f32> = (0..tokens * src_cols).map(|_| rng.unit() * 1.5).collect();
        let src_dev = g.device.upload(&src).unwrap();
        let qs_d = g.device.alloc_zeroed::<i8>(tokens * stride).unwrap();
        let ad_d = g.device.alloc_zeroed::<f32>(tokens * (inter / 32)).unwrap();
        g.q2.act_q8_quant(&g.stream, &src_dev, &qs_d, &ad_d, tokens, inter, stride, mode).unwrap();
        g.stream.synchronize().unwrap();
        let got_ad = ad_d.to_vec().unwrap();
        let got_qs = qs_d.to_vec().unwrap();
        for t in 0..tokens {
            let mut act = vec![0.0f32; inter];
            for i in 0..inter {
                match mode {
                    0 => {
                        let p = src[t * inter + i].max(0.0);
                        act[i] = p * p;
                    }
                    1 => {
                        let g = src[t * 2 * inter + i];
                        let u = src[t * 2 * inter + inter + i];
                        act[i] = (g / (1.0 + (-g).exp())) * u;
                    }
                    _ => {
                        let p = src[t * 2 * inter + i].max(0.0);
                        let u = src[t * 2 * inter + inter + i];
                        act[i] = (p * p) * u;
                    }
                }
            }
            let mut w_qs = vec![0i8; inter];
            let mut w_ad = vec![0.0f32; inter / 32];
            quantize_q8_0_scalar(&act, &mut w_qs, &mut w_ad);
            assert_close(&got_ad[t * (inter / 32)..(t + 1) * (inter / 32)], &w_ad, 1e-4, 5e-4, &format!("act_q8 ad mode={mode}"));
            for i in 0..inter {
                assert!((got_qs[t * stride + i] as i32 - w_qs[i] as i32).abs() <= 1, "act_q8 qs mode={mode} at {i}");
            }
        }
    }

    // 3. final_norm_fast + lm_head_fast + rms_quant_i2s_fast + rms_quant_nat_i2s_fast against Exact.
    let (vocab, hidden) = (129usize, 512usize);
    let h_in: Vec<f32> = (0..hidden).map(|_| rng.unit() * 1.2).collect();
    let nw_in: Vec<f32> = (0..hidden).map(|_| 0.9 + rng.unit() * 0.2).collect();
    let head_w: Vec<u16> = (0..vocab * hidden).map(|_| f32_to_f16(rng.unit() * 0.3)).collect();
    let (h_dev, nw_dev, hw_dev) = (g.device.upload(&h_in).unwrap(), g.device.upload(&nw_in).unwrap(), g.device.upload(&head_w).unwrap());
    let (xn_e, xn_f) = (g.device.alloc_zeroed::<f32>(hidden).unwrap(), g.device.alloc_zeroed::<f32>(hidden).unwrap());
    let (lo_e, lo_f) = (g.device.alloc_zeroed::<f32>(vocab).unwrap(), g.device.alloc_zeroed::<f32>(vocab).unwrap());
    layer_exact.final_norm(&g.stream, &h_dev, &nw_dev, &xn_e, hidden, 1e-5).unwrap();
    layer_exact.lm_head(&g.stream, &hw_dev, &xn_e, &lo_e, vocab, hidden).unwrap();
    g.q2.final_norm(&g.stream, &h_dev, &nw_dev, &xn_f, hidden, 1e-5).unwrap();
    g.q2.lm_head(&g.stream, &hw_dev, &xn_f, &lo_f, vocab, hidden).unwrap();
    g.stream.synchronize().unwrap();
    assert_close(&lo_f.to_vec().unwrap(), &lo_e.to_vec().unwrap(), 2e-3, 2e-2, "fast_lm_head");

    let (act_e, act_f) = (g.device.alloc_zeroed::<i8>(act_entries(hidden) * 8).unwrap(), g.device.alloc_zeroed::<i8>(act_entries(hidden) * 8).unwrap());
    let (sum_e, sum_f) = (g.device.alloc_zeroed::<i32>(1).unwrap(), g.device.alloc_zeroed::<i32>(1).unwrap());
    let (sc_e, sc_f) = (g.device.alloc_zeroed::<f32>(1).unwrap(), g.device.alloc_zeroed::<f32>(1).unwrap());
    let (hx_e, hx_f) = (g.device.upload(&h_in).unwrap(), g.device.upload(&h_in).unwrap());
    layer_exact.rms_quant(&g.stream, &hx_e, Some(&nw_dev), &act_e, &sum_e, &sc_e, hidden, 1e-5, None, None).unwrap();
    g.q2.rms_quant(&g.stream, &hx_f, Some(&nw_dev), &act_f, &sum_f, &sc_f, hidden, 1e-5, None, None).unwrap();
    g.stream.synchronize().unwrap();
    assert_close(&sc_f.to_vec().unwrap(), &sc_e.to_vec().unwrap(), 1e-5, 1e-4, "fast_i2s rms_quant scale");
    assert!((sum_f.to_vec().unwrap()[0] - sum_e.to_vec().unwrap()[0]).abs() <= 4);

    let x_nat: Vec<f32> = (0..tokens * hidden).map(|_| rng.unit()).collect();
    let (hx_ne, hx_nf) = (g.device.upload(&x_nat).unwrap(), g.device.upload(&x_nat).unwrap());
    let (nat_e, nat_f) = (g.device.alloc_zeroed::<i8>(tokens * act_stride(hidden)).unwrap(), g.device.alloc_zeroed::<i8>(tokens * act_stride(hidden)).unwrap());
    let (nsum_e, nsum_f) = (g.device.alloc_zeroed::<i32>(tokens).unwrap(), g.device.alloc_zeroed::<i32>(tokens).unwrap());
    let (nsc_e, nsc_f) = (g.device.alloc_zeroed::<f32>(tokens).unwrap(), g.device.alloc_zeroed::<f32>(tokens).unwrap());
    pl_exact.rms_quant(&g.stream, tokens, &hx_ne, Some(&nw_dev), &nat_e, &nsum_e, &nsc_e, hidden, 1e-5, None).unwrap();
    g.q2.rms_quant_nat(&g.stream, tokens, &hx_nf, Some(&nw_dev), &nat_f, &nsum_f, &nsc_f, hidden, 1e-5, None).unwrap();
    g.stream.synchronize().unwrap();
    assert_close(&nsc_f.to_vec().unwrap(), &nsc_e.to_vec().unwrap(), 1e-5, 1e-4, "fast_i2s rms_quant_nat scale");
}
