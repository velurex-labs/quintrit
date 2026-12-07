//! Batched prompt pass of the hybrid decoders (Gated DeltaNet and Mamba-2 recurrences, attention, mixture of experts).
//!
//! Like the dense pass ([`crate::batch`]) it is layer-major: a chunk of tokens goes through a layer before any of them
//! enters the next one. The projections run on all tokens at once; the recurrences stay sequential in the tokens, and
//! every channel or head of a recurrence, whose state is its own, runs over all tokens of the chunk on its own thread.
//! Every floating-point operation of a token keeps the order of the single-token pass, so the recurrent states, the KV
//! cache and the hidden states are bit-identical.

use super::{
    causal_conv_step, rank_one_update, softplus_scan, GatedAttention, GatedDeltaNet, HybridModel, Mamba2, Mixer, Moe,
    PlainAttention, Proj, Swiglu, Weights,
};
use crate::attention::{attend_tokens, HeadsLayout};
use crate::kv_cache::KVCache;
use crate::layer::LinearLayer;
use crate::ops::{
    add_residual, apply_rope, f32_to_bf16, f32_to_f16_slice, ggml_vec_dot_bf16, ggml_vec_dot_f32, quantize_q8_0,
    rms_norm, sigmoid_f32, silu, softplus_f32, swiglu,
};
use rayon::prelude::*;

/// Channels of a recurrence that one task computes.
const CHANNELS: usize = 64;

/// A buffer of `n` values, grown when needed. Its content is whatever the last use left.
fn sized<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    if v.len() < n {
        v.resize(n, T::default());
    }
    &mut v[..n]
}

/// A run of `width` consecutive columns of every row of a `tokens x stride` array.
struct Columns<'a> {
    first: usize,
    /// The run of every token.
    rows: Vec<&'a mut [f32]>,
}

/// Splits the `stride` values of every token of `data` into runs of at most `width` values, so that tasks can write
/// different runs of all tokens at the same time.
fn columns(data: &mut [f32], stride: usize, width: usize) -> Vec<Columns<'_>> {
    let mut runs: Vec<Columns<'_>> =
        (0..stride.div_ceil(width)).map(|i| Columns { first: i * width, rows: Vec::new() }).collect();
    for token in data.chunks_mut(stride) {
        for (run, part) in runs.iter_mut().zip(token.chunks_mut(width)) {
            run.rows.push(part);
        }
    }
    runs
}

/// Buffers of [`Proj::forward_batch`].
#[derive(Default)]
struct ProjBatch {
    t: Vec<f32>,
    qs: Vec<i8>,
    d: Vec<f32>,
    b16: Vec<u16>,
}

/// Buffers of the batched pass of a hybrid model.
#[derive(Default)]
pub struct HybridBatch {
    proj: ProjBatch,
    xn: Vec<f32>,
    mix: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    e: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    att: Vec<f32>,
    acc: Vec<f32>,
    q16: Vec<u16>,
    k16: Vec<u16>,
    v16: Vec<u16>,
    vkq16: Vec<u16>,
}

impl Proj {
    /// [`Proj::forward`] for `tokens` inputs at once: `x` holds `cols` values per token and `out` receives `rows`
    /// values per token, one token after the other, bit for bit the single-token values.
    fn forward_batch(&self, x: &[f32], out: &mut [f32], tokens: usize, s: &mut ProjBatch, threads: usize) {
        let (rows, cols) = (self.rows, self.cols);
        let (x, out) = (&x[..tokens * cols], &mut out[..tokens * rows]);
        let ProjBatch { t, qs, d, b16 } = s;
        let pool = quintrit_core::threading::get_thread_pool(threads);
        let x: &[f32] = match &self.hadamard {
            Some(h) => {
                let t = sized(t, tokens * cols);
                pool.install(|| t.par_chunks_mut(cols).zip(x.par_chunks(cols)).for_each(|(t, x)| h.apply_input(x, t)));
                t
            }
            None => x,
        };
        // The `Q8_0` codes and block scales of every input.
        let quantize = |qs: &mut Vec<i8>, d: &mut Vec<f32>| {
            let (qs, d) = (sized(qs, tokens * cols), sized(d, tokens * cols / 32));
            pool.install(|| {
                qs.par_chunks_mut(cols)
                    .zip(d.par_chunks_mut(cols / 32))
                    .zip(x.par_chunks(cols))
                    .for_each(|((qs, d), x)| quantize_q8_0(x, qs, d));
            });
        };
        // Row by row for all tokens, so that the weights of a row are read once.
        let rows_of = |out: &mut [f32], value: &(dyn Fn(usize, usize) -> f32 + Sync)| {
            let width = rows.div_ceil(threads * 4).max(1);
            let run = |mut run: Columns<'_>| {
                for i in 0..run.rows[0].len() {
                    for (token, o) in run.rows.iter_mut().enumerate() {
                        o[i] = value(run.first + i, token);
                    }
                }
            };
            // Below this many products the hand-over to the threads costs more than it saves.
            if threads > 1 && rows * cols * tokens >= 1 << 16 {
                pool.install(|| columns(out, rows, width).into_par_iter().for_each(run));
            } else {
                columns(out, rows, width).into_iter().for_each(run);
            }
        };
        match &self.weights {
            Weights::Ternary(layer) => {
                quantize(qs, d);
                crate::layer::forward_batch_q8(&[layer], &mut [out], qs, d, tokens, threads);
            }
            Weights::F32(w) => {
                rows_of(out, &|r, t| ggml_vec_dot_f32(&w[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]));
            }
            Weights::Bf16(w) => {
                let b16 = sized(b16, tokens * cols);
                for (o, &v) in b16.iter_mut().zip(x) {
                    *o = f32_to_bf16(v);
                }
                let b16 = &*b16;
                rows_of(out, &|r, t| ggml_vec_dot_bf16(&w[r * cols..(r + 1) * cols], &b16[t * cols..(t + 1) * cols]));
            }
            Weights::Q8 { qs: wq, d: wd, .. } => {
                quantize(qs, d);
                let (qs, d) = (&*qs, &*d);
                rows_of(out, &|r, t| {
                    super::dot_q8_0(
                        &wq[r * cols..(r + 1) * cols],
                        &wd[r * cols / 32..(r + 1) * cols / 32],
                        &qs[t * cols..(t + 1) * cols],
                        &d[t * cols / 32..(t + 1) * cols / 32],
                    )
                });
            }
            Weights::Q4_0(l) => {
                for t in 0..tokens {
                    l.forward_f32(&x[t * cols..(t + 1) * cols], &mut out[t * rows..(t + 1) * rows]);
                }
            }
            Weights::Q6K(l) => {
                for t in 0..tokens {
                    l.forward_f32(&x[t * cols..(t + 1) * cols], &mut out[t * rows..(t + 1) * rows]);
                }
            }
            Weights::F16(l) => {
                for t in 0..tokens {
                    l.forward_f32(&x[t * cols..(t + 1) * cols], &mut out[t * rows..(t + 1) * rows]);
                }
            }
        }
    }
}

/// What every layer of a chunk needs.
#[derive(Clone, Copy)]
struct Chunk {
    pos0: usize,
    tokens: usize,
    threads: usize,
}

impl GatedDeltaNet {
    fn forward_batch(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { tokens: n, threads, .. } = c;
        let hd = self.head_dim;
        let ch = self.channels();
        let key_dim = self.n_k_heads * hd;
        let value_dim = self.n_v_heads * hd;
        let nv = self.n_v_heads;
        let pool = quintrit_core::threading::get_thread_pool(threads);
        let a = sized(&mut s.a, n * ch);
        self.qkv.forward_batch(x, a, n, &mut s.proj, threads);
        let b = sized(&mut s.b, n * value_dim);
        self.z.forward_batch(x, b, n, &mut s.proj, threads);
        let beta = sized(&mut s.beta, n * nv);
        self.beta.forward_batch(x, beta, n, &mut s.proj, threads);
        let alpha = sized(&mut s.alpha, n * nv);
        self.alpha.forward_batch(x, alpha, n, &mut s.proj, threads);
        for v in beta.iter_mut() {
            *v = sigmoid_f32(*v);
        }
        for token in alpha.chunks_mut(nv) {
            for (h, g) in token.iter_mut().enumerate() {
                *g = softplus_f32(*g + self.dt_bias[h]) * self.a[h];
            }
        }

        // The causal convolution, channel by channel over the tokens.
        let (conv_state, ssm_state) = kv.recurrent_state_mut(self.rec_index);
        let km1 = self.kernel - 1;
        let conv = sized(&mut s.c, n * ch);
        let (a, kernel) = (&*a, self.kernel);
        pool.install(|| {
            columns(conv, ch, CHANNELS).into_par_iter().zip(conv_state.par_chunks_mut(km1 * CHANNELS)).for_each(
                |(mut run, state)| {
                    let (first, width) = (run.first, run.rows[0].len());
                    let weights = &self.conv_w[first * kernel..(first + width) * kernel];
                    for (t, o) in run.rows.iter_mut().enumerate() {
                        let input = &a[t * ch + first..t * ch + first + width];
                        causal_conv_step(state, weights, kernel, input, None, o);
                    }
                },
            );
            // SiLU, then the L2 norm of every query and key head: rms_norm(x, eps / n) * (1 / sqrt(n)).
            let norm = hd as f32;
            let eps_l2 = self.eps / norm;
            let inv_sqrt = 1.0 / norm.sqrt();
            conv.par_chunks_mut(ch).for_each(|token| {
                let input = token.to_vec();
                silu(&input, token);
                let ones = vec![1.0f32; hd];
                let mut head = vec![0.0f32; hd];
                for v in token[..2 * key_dim].chunks_exact_mut(hd) {
                    head.copy_from_slice(v);
                    rms_norm(&head, &ones, eps_l2, v);
                    for x in v.iter_mut() {
                        *x *= inv_sqrt;
                    }
                }
            });
        });

        // The recurrence: every value head over the tokens of the chunk, with its own state.
        let o = sized(&mut s.d, n * value_dim);
        let (conv, beta, alpha) = (&*conv, &*beta, &*alpha);
        let scale = 1.0 / (hd as f32).sqrt();
        pool.install(|| {
            columns(o, value_dim, hd).into_par_iter().zip(ssm_state.par_chunks_mut(hd * hd)).enumerate().for_each(
                |(h, (mut run, st))| {
                    let kh = h % self.n_k_heads;
                    let mut delta = vec![0.0f32; hd];
                    for (t, out) in run.rows.iter_mut().enumerate() {
                        let token = &conv[t * ch..(t + 1) * ch];
                        let q = &token[kh * hd..(kh + 1) * hd];
                        let k = &token[key_dim + kh * hd..key_dim + (kh + 1) * hd];
                        let v = &token[2 * key_dim + h * hd..2 * key_dim + (h + 1) * hd];
                        let decay = alpha[t * nv + h].exp();
                        for e in st.iter_mut() {
                            *e *= decay;
                        }
                        for j in 0..hd {
                            let sum = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], k);
                            delta[j] = (v[j] - sum) * beta[t * nv + h];
                        }
                        rank_one_update(st, k, &delta, hd);
                        for j in 0..hd {
                            out[j] = ggml_vec_dot_f32(&st[j * hd..(j + 1) * hd], q) * scale;
                        }
                    }
                },
            );
            // Gated RMSNorm per value head: rms_norm(o, w) * silu(z).
            o.par_chunks_mut(value_dim).zip(b.par_chunks_mut(value_dim)).for_each(|(o, z)| {
                let input = z.to_vec();
                silu(&input, z);
                let mut head = vec![0.0f32; hd];
                for (o, gate) in o.chunks_exact_mut(hd).zip(z.chunks_exact(hd)) {
                    head.copy_from_slice(o);
                    rms_norm(&head, &self.norm, self.eps, o);
                    for (x, &g) in o.iter_mut().zip(gate) {
                        *x *= g;
                    }
                }
            });
        });
        self.out.forward_batch(o, out, n, &mut s.proj, threads);
    }
}

/// Appends the keys and values of the chunk to the cache and runs the attention of every token over the positions up to
/// its own, with the queries `q` into `s.att`.
#[allow(clippy::too_many_arguments)]
fn attend_chunk(
    attn_index: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv: &mut KVCache,
    att: &mut Vec<f32>,
    acc: &mut Vec<f32>,
    q16: &mut Vec<u16>,
    vkq16: &mut Vec<u16>,
    k16: &mut Vec<u16>,
    v16: &mut Vec<u16>,
    c: Chunk,
) {
    let Chunk { pos0, tokens: n, threads } = c;
    let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
    let pool = quintrit_core::threading::get_thread_pool(threads);
    let (k16, v16) = (sized(k16, n * kv_dim), sized(v16, n * kv_dim));
    let q16 = sized(q16, n * q_dim);
    pool.install(|| {
        k16.par_chunks_mut(kv_dim).zip(k.par_chunks(kv_dim)).for_each(|(o, k)| f32_to_f16_slice(k, o));
        v16.par_chunks_mut(kv_dim).zip(v.par_chunks(kv_dim)).for_each(|(o, v)| f32_to_f16_slice(v, o));
        q16.par_chunks_mut(q_dim).zip(q.par_chunks(q_dim)).for_each(|(o, q)| f32_to_f16_slice(q, o));
    });
    for t in 0..n {
        let at = t * kv_dim..(t + 1) * kv_dim;
        kv.append(attn_index, pos0 + t, &k16[at.clone()], &v16[at]);
    }
    let layout = HeadsLayout {
        head_dim: hd,
        gqa_ratio: heads / kv_heads,
        f32_values: true,
        layer: attn_index,
        seq_len: 0,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    let (att, acc) = (sized(att, n * q_dim), sized(acc, n * q_dim));
    let vkq16 = sized(vkq16, n * q_dim);
    pool.install(|| attend_tokens(&layout, heads, pos0, &q[..n * q_dim], q16, vkq16, acc, att, kv));
}

impl GatedAttention {
    fn forward_batch(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { pos0, tokens: n, threads } = c;
        let hd = self.head_dim;
        let (nq, nkv) = (self.n_head, self.n_kv);
        let pool = quintrit_core::threading::get_thread_pool(threads);
        let a = sized(&mut s.a, n * 2 * nq * hd);
        self.q.forward_batch(x, a, n, &mut s.proj, threads);
        let k = sized(&mut s.b, n * nkv * hd);
        self.k.forward_batch(x, k, n, &mut s.proj, threads);
        let v = sized(&mut s.c, n * nkv * hd);
        self.v.forward_batch(x, v, n, &mut s.proj, threads);
        // Split the joint projection (head h holds [query | gate]), normalize and rotate.
        let q = sized(&mut s.d, n * nq * hd);
        let gate = sized(&mut s.e, n * nq * hd);
        pool.install(|| {
            q.par_chunks_mut(nq * hd)
                .zip(gate.par_chunks_mut(nq * hd))
                .zip(k.par_chunks_mut(nkv * hd))
                .zip(a.par_chunks(2 * nq * hd))
                .enumerate()
                .for_each(|(t, (((q, gate), k), a))| {
                    let mut head = vec![0.0f32; hd];
                    for h in 0..nq {
                        head.copy_from_slice(&a[2 * h * hd..2 * h * hd + hd]);
                        rms_norm(&head, &self.q_norm, self.eps, &mut q[h * hd..(h + 1) * hd]);
                        gate[h * hd..(h + 1) * hd].copy_from_slice(&a[2 * h * hd + hd..2 * (h + 1) * hd]);
                    }
                    for key in k.chunks_exact_mut(hd) {
                        head.copy_from_slice(key);
                        rms_norm(&head, &self.k_norm, self.eps, key);
                    }
                    apply_rope(q, k, pos0 + t, nq, nkv, hd, &self.rope);
                });
        });
        attend_chunk(
            self.attn_index, nq, nkv, hd, q, k, v, kv, &mut s.att, &mut s.acc, &mut s.q16, &mut s.vkq16, &mut s.k16,
            &mut s.v16, c,
        );
        let att = &mut s.att[..n * nq * hd];
        pool.install(|| {
            att.par_chunks_mut(nq * hd).zip(gate.par_chunks(nq * hd)).for_each(|(att, gate)| {
                for (a, &g) in att.iter_mut().zip(gate) {
                    *a *= sigmoid_f32(g);
                }
            });
        });
        self.o.forward_batch(att, out, n, &mut s.proj, threads);
    }
}

impl PlainAttention {
    fn forward_batch(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { tokens: n, threads, .. } = c;
        let hd = self.head_dim;
        let (nq, nkv) = (self.n_head, self.n_kv);
        let q = sized(&mut s.d, n * nq * hd);
        self.q.forward_batch(x, q, n, &mut s.proj, threads);
        let k = sized(&mut s.b, n * nkv * hd);
        self.k.forward_batch(x, k, n, &mut s.proj, threads);
        let v = sized(&mut s.c, n * nkv * hd);
        self.v.forward_batch(x, v, n, &mut s.proj, threads);
        attend_chunk(
            self.attn_index, nq, nkv, hd, q, k, v, kv, &mut s.att, &mut s.acc, &mut s.q16, &mut s.vkq16, &mut s.k16,
            &mut s.v16, c,
        );
        self.o.forward_batch(&s.att[..n * nq * hd], out, n, &mut s.proj, threads);
    }
}

impl Swiglu {
    fn forward_batch(&self, x: &[f32], out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { tokens: n, threads, .. } = c;
        let width = self.gate.rows;
        let gate = sized(&mut s.a, n * width);
        self.gate.forward_batch(x, gate, n, &mut s.proj, threads);
        let up = sized(&mut s.b, n * width);
        self.up.forward_batch(x, up, n, &mut s.proj, threads);
        let inter = sized(&mut s.c, n * width);
        quintrit_core::threading::get_thread_pool(threads).install(|| {
            inter
                .par_chunks_mut(width)
                .zip(gate.par_chunks(width))
                .zip(up.par_chunks(width))
                .for_each(|((o, gate), up)| swiglu(gate, up, o));
        });
        self.down.forward_batch(inter, out, n, &mut s.proj, threads);
    }
}

impl Mamba2 {
    fn forward_batch(&self, x: &[f32], kv: &mut KVCache, out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { tokens: n, threads, .. } = c;
        let (di, ds, ng, nh) = (self.d_inner, self.d_state, self.n_group, self.n_head);
        let hd = di / nh;
        let ch = self.conv_channels();
        let n_in = self.in_proj.rows;
        let pool = quintrit_core::threading::get_thread_pool(threads);
        let a = sized(&mut s.a, n * n_in);
        self.in_proj.forward_batch(x, a, n, &mut s.proj, threads);
        let a = &*a;

        let (conv_state, ssm_state) = kv.recurrent_state_mut(self.rec_index);
        let (km1, kernel) = (self.kernel - 1, self.kernel);
        let conv = sized(&mut s.c, n * ch);
        pool.install(|| {
            columns(conv, ch, CHANNELS).into_par_iter().zip(conv_state.par_chunks_mut(km1 * CHANNELS)).for_each(
                |(mut run, state)| {
                    let (first, width) = (run.first, run.rows[0].len());
                    let weights = &self.conv_w[first * kernel..(first + width) * kernel];
                    let bias = &self.conv_b[first..first + width];
                    for (t, o) in run.rows.iter_mut().enumerate() {
                        let input = &a[t * n_in + di + first..t * n_in + di + first + width];
                        causal_conv_step(state, weights, kernel, input, Some(bias), o);
                    }
                },
            );
            conv.par_chunks_mut(ch).for_each(|token| {
                let input = token.to_vec();
                silu(&input, token);
            });
        });
        let conv = &*conv;

        // The step size and the decay of every head of every token.
        let sp = sized(&mut s.beta, n * nh);
        let da = sized(&mut s.alpha, n * nh);
        for t in 0..n {
            let dt = &a[t * n_in + 2 * di + 2 * ng * ds..t * n_in + 2 * di + 2 * ng * ds + nh];
            for h in 0..nh {
                sp[t * nh + h] = softplus_scan(dt[h] + self.dt_bias[h]);
                da[t * nh + h] = (sp[t * nh + h] * self.a[h]).exp();
            }
        }
        // The state-space scan: every channel over the tokens, with its own state.
        let y = sized(&mut s.d, n * di);
        let (sp, da) = (&*sp, &*da);
        pool.install(|| {
            columns(y, di, CHANNELS).into_par_iter().zip(ssm_state.par_chunks_mut(CHANNELS * ds)).for_each(
                |(mut run, states)| {
                    let first = run.first;
                    for (t, o) in run.rows.iter_mut().enumerate() {
                        let token = &conv[t * ch..(t + 1) * ch];
                        let (xs, rest) = token.split_at(di);
                        let (bm, cm) = rest.split_at(ng * ds);
                        for (i, (y, st)) in o.iter_mut().zip(states.chunks_exact_mut(ds)).enumerate() {
                            let ii = first + i;
                            let h = ii / hd;
                            let g = h / (nh / ng);
                            let b = &bm[g * ds..(g + 1) * ds];
                            let c = &cm[g * ds..(g + 1) * ds];
                            let x_dt = xs[ii] * sp[t * nh + h];
                            let decay = da[t * nh + h];
                            for (e, &bv) in st.iter_mut().zip(b) {
                                *e = *e * decay + bv * x_dt;
                            }
                            *y = ggml_vec_dot_f32(st, c);
                        }
                    }
                },
            );
        });
        // y = y + x * D, then y = silu(z) * y, then the grouped RMSNorm.
        let gated = sized(&mut s.b, n * di);
        let gsz = di / ng;
        pool.install(|| {
            y.par_chunks_mut(di).zip(gated.par_chunks_mut(di)).enumerate().for_each(|(t, (y, gated))| {
                let xs = &conv[t * ch..t * ch + di];
                for (ii, v) in y.iter_mut().enumerate() {
                    *v += xs[ii] * self.d[ii / hd];
                }
                swiglu(&a[t * n_in..t * n_in + di], y, gated);
                for g in 0..ng {
                    let at = g * gsz..(g + 1) * gsz;
                    rms_norm(&gated[at.clone()], &self.norm[at.clone()], self.eps, &mut y[at]);
                }
            });
        });
        self.out.forward_batch(y, out, n, &mut s.proj, threads);
    }
}

/// The expert projections of a chunk: expert `e` runs on the inputs `inputs[e]` (one after the other).
fn expert_projections(
    experts: &[Proj],
    inputs: &[Vec<f32>],
    s: &mut ProjBatch,
    threads: usize,
) -> Vec<Vec<f32>> {
    let mut outputs: Vec<Vec<f32>> =
        experts.iter().zip(inputs).map(|(p, x)| vec![0.0f32; x.len() / p.cols * p.rows]).collect();
    let all_ternary = experts.iter().all(|p| matches!(p.weights, Weights::Ternary(LinearLayer::BlockScaled(_))));
    if !all_ternary {
        for ((p, x), out) in experts.iter().zip(inputs).zip(&mut outputs) {
            if !x.is_empty() {
                p.forward_batch(x, out, x.len() / p.cols, s, threads);
            }
        }
        return outputs;
    }
    // The transform and the quantization of every input of every expert, then all products in one parallel region.
    let pool = quintrit_core::threading::get_thread_pool(threads);
    let quantized: Vec<(Vec<i8>, Vec<f32>)> = pool.install(|| {
        experts
            .par_iter()
            .zip(inputs)
            .map(|(p, x)| {
                let cols = p.cols;
                let (mut qs, mut d) = (vec![0i8; x.len()], vec![0.0f32; x.len() / 32]);
                let mut t = vec![0.0f32; cols];
                for ((x, qs), d) in x.chunks(cols).zip(qs.chunks_mut(cols)).zip(d.chunks_mut(cols / 32)) {
                    match &p.hadamard {
                        Some(h) => {
                            h.apply_input(x, &mut t);
                            quantize_q8_0(&t, qs, d);
                        }
                        None => quantize_q8_0(x, qs, d),
                    }
                }
                (qs, d)
            })
            .collect()
    });
    let jobs = experts
        .iter()
        .zip(&quantized)
        .zip(&mut outputs)
        .filter_map(|((p, (qs, d)), out)| {
            let Weights::Ternary(LinearLayer::BlockScaled(layer)) = &p.weights else { unreachable!("checked above") };
            let tokens = qs.len() / p.cols;
            (tokens > 0).then(|| layer.batch_job(qs, d, tokens, out))
        })
        .collect();
    quintrit_core::block_scaled::gemv_block_scaled_batch(jobs, threads);
    outputs
}

impl Moe {
    fn forward_batch(&self, x: &[f32], out: &mut [f32], s: &mut HybridBatch, c: Chunk) {
        let Chunk { tokens: n, threads, .. } = c;
        let ne = self.up.len();
        let width = out.len() / n;
        let logits = sized(&mut s.a, n * ne);
        self.router.forward_batch(x, logits, n, &mut s.proj, threads);
        // The experts and the weights of every token, selected as for a single token.
        let selection: Vec<(Vec<usize>, Vec<f32>)> = logits
            .chunks(ne)
            .map(|logits| self.select(logits))
            .collect();
        // The inputs of every expert: the tokens that chose it, in order. `slot[t][i]` is the place of token `t` in the
        // inputs of its `i`-th expert.
        let mut inputs: Vec<Vec<f32>> = vec![Vec::new(); ne];
        let slots: Vec<Vec<usize>> = selection
            .iter()
            .enumerate()
            .map(|(t, (chosen, _))| {
                chosen
                    .iter()
                    .map(|&e| {
                        let at = inputs[e].len() / width;
                        inputs[e].extend_from_slice(&x[t * width..(t + 1) * width]);
                        at
                    })
                    .collect()
            })
            .collect();
        let mut inter = expert_projections(&self.up, &inputs, &mut s.proj, threads);
        for v in &mut inter {
            relu_sqr_slice(v);
        }
        let results = expert_projections(&self.down, &inter, &mut s.proj, threads);

        let width_up = self.shared_up.rows;
        let shared = sized(&mut s.b, n * width_up);
        self.shared_up.forward_batch(x, shared, n, &mut s.proj, threads);
        relu_sqr_slice(shared);
        self.shared_down.forward_batch(shared, out, n, &mut s.proj, threads);
        quintrit_core::threading::get_thread_pool(threads).install(|| {
            out.par_chunks_mut(width).enumerate().for_each(|(t, out)| {
                let (chosen, w) = &selection[t];
                let mut mix = vec![0.0f32; width];
                for (i, &e) in chosen.iter().enumerate() {
                    let at = slots[t][i] * width;
                    for (o, &v) in mix.iter_mut().zip(&results[e][at..at + width]) {
                        let v = v * w[i];
                        *o = if i == 0 { v } else { *o + v };
                    }
                }
                for (o, &m) in out.iter_mut().zip(&mix) {
                    *o = m + *o;
                }
            });
        });
    }
}

fn relu_sqr_slice(v: &mut [f32]) {
    super::relu_sqr(v);
}

impl HybridModel {
    /// The worker threads of the model.
    pub(crate) fn threads(&self) -> usize {
        let projections = self.layers.iter().flat_map(|l| match &l.mixer {
            Mixer::DeltaNet(m) => vec![&m.qkv, &m.out],
            Mixer::Attention(m) => vec![&m.q, &m.o],
            Mixer::Mamba2(m) => vec![&m.in_proj, &m.out],
            Mixer::PlainAttention(m) => vec![&m.q, &m.o],
            Mixer::Moe(m) => vec![&m.shared_up, &m.shared_down],
        });
        projections.map(|p| p.threads()).max().unwrap_or(1)
    }

    /// [`HybridModel::forward_layers`] for the embeddings `x` of `tokens` consecutive tokens at the positions `pos0..`
    /// (`x` receives their final hidden states): the recurrent states and the KV cache advance as in the single-token
    /// pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layers_batch(
        &self,
        x: &mut [f32],
        pos0: usize,
        tokens: usize,
        kv: &mut KVCache,
        eps: f32,
        s: &mut HybridBatch,
    ) {
        let h = x.len() / tokens;
        let threads = self.threads();
        let c = Chunk { pos0, tokens, threads };
        let pool = quintrit_core::threading::get_thread_pool(threads);
        let mut xn = std::mem::take(&mut s.xn);
        let mut mix = std::mem::take(&mut s.mix);
        let (xn_s, mix_s) = (sized(&mut xn, tokens * h), sized(&mut mix, tokens * h));
        let norm = |x: &[f32], weights: &[f32], out: &mut [f32]| {
            pool.install(|| {
                out.par_chunks_mut(h).zip(x.par_chunks(h)).for_each(|(o, x)| rms_norm(x, weights, eps, o));
            });
        };
        for layer in &self.layers {
            norm(x, &layer.attn_norm, xn_s);
            match &layer.mixer {
                Mixer::DeltaNet(m) => m.forward_batch(xn_s, kv, mix_s, s, c),
                Mixer::Attention(m) => m.forward_batch(xn_s, kv, mix_s, s, c),
                Mixer::Mamba2(m) => m.forward_batch(xn_s, kv, mix_s, s, c),
                Mixer::PlainAttention(m) => m.forward_batch(xn_s, kv, mix_s, s, c),
                Mixer::Moe(m) => m.forward_batch(xn_s, mix_s, s, c),
            }
            // ggml_add(mixer_out, x): the residual is added to the mixer output.
            pool.install(|| {
                x.par_chunks_mut(h).zip(mix_s.par_chunks(h)).for_each(|(x, m)| {
                    for (a, &m) in x.iter_mut().zip(m) {
                        *a = m + *a;
                    }
                });
            });
            if let Some((post_norm, ffn)) = &layer.ffn {
                norm(x, post_norm, xn_s);
                ffn.forward_batch(xn_s, mix_s, s, c);
                pool.install(|| x.par_chunks_mut(h).zip(mix_s.par_chunks(h)).for_each(|(x, m)| add_residual(x, m)));
            }
        }
        s.xn = xn;
        s.mix = mix;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{RopeConfig, RopeMode};
    use crate::hybrid::{Hadamard, HybridLayer, HybridScratch};
    use crate::layer::BlockScaledLayer;
    use std::sync::Arc;

    const H: usize = 128;
    const VOCAB: usize = 64;
    const KV_HEADS: usize = 2;
    const HEAD: usize = 32;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
        fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| ((self.next() % 20_001) as f32 / 10_000.0 - 1.0) * scale).collect()
        }
        fn proj(&mut self, rows: usize, cols: usize, weights: Weights) -> Proj {
            Proj { weights, rows, cols, hadamard: None }
        }
        fn ternary(&mut self, rows: usize, cols: usize) -> Proj {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (self.next() % 3) as i8 - 1).collect();
            let scales = self.floats(rows * cols / 64, 0.02).iter().map(|v| v.abs() + 0.005).collect();
            let layer = BlockScaledLayer::new(&trits, scales, rows, cols, 3).unwrap();
            self.proj(rows, cols, Weights::Ternary(LinearLayer::BlockScaled(layer)))
        }
        fn f32(&mut self, rows: usize, cols: usize) -> Proj {
            let w = self.floats(rows * cols, 0.1);
            self.proj(rows, cols, Weights::F32(w))
        }
        fn bf16(&mut self, rows: usize, cols: usize) -> Proj {
            let w = self.floats(rows * cols, 0.1).iter().map(|&v| f32_to_bf16(v)).collect();
            self.proj(rows, cols, Weights::Bf16(w))
        }
        fn q8(&mut self, rows: usize, cols: usize) -> Proj {
            let qs = (0..rows * cols).map(|_| self.next() as i8).collect();
            let d = self.floats(rows * cols / 32, 0.001).iter().map(|v| v.abs() + 0.0001).collect();
            self.proj(rows, cols, Weights::Q8 { qs, d, threads: 3 })
        }
        /// `p` with a Hadamard-folded input.
        fn folded(&mut self, mut p: Proj, v_perm: Option<(usize, usize, usize)>) -> Proj {
            let signs = (0..p.cols).map(|_| if self.next() % 2 == 0 { 1.0 } else { -1.0 }).collect();
            p.hadamard = Some(Hadamard { block: 64, signs: Some(Arc::new(signs)), v_perm });
            p
        }
        fn norm(&mut self, n: usize) -> Vec<f32> {
            self.floats(n, 0.2).iter().map(|v| v + 1.0).collect()
        }
        fn negative(&mut self, n: usize) -> Vec<f32> {
            self.floats(n, 0.5).iter().map(|v| -v.abs() - 0.1).collect()
        }
        fn swiglu(&mut self) -> Swiglu {
            Swiglu { gate: self.ternary(192, H), up: self.ternary(192, H), down: self.ternary(H, 192) }
        }
    }

    /// A stack with every kind of layer, every kind of projection weights and folded inputs.
    fn model(seed: u64) -> HybridModel {
        let mut r = Rng(seed);
        let (nk, nv, dhd) = (2, 4, 64);
        let channels = 2 * nk * dhd + nv * dhd;
        let folded_out = r.ternary(H, nv * dhd);
        let delta = GatedDeltaNet {
            qkv: r.ternary(channels, H),
            z: r.ternary(nv * dhd, H),
            beta: r.f32(nv, H),
            alpha: r.bf16(nv, H),
            conv_w: r.floats(channels * 4, 0.4),
            dt_bias: r.floats(nv, 0.5),
            a: r.negative(nv),
            norm: r.norm(dhd),
            out: r.folded(folded_out, Some((dhd, nk, nv / nk))),
            n_k_heads: nk,
            n_v_heads: nv,
            head_dim: dhd,
            kernel: 4,
            eps: 1e-6,
            rec_index: 0,
        };
        let folded_o = r.ternary(H, 4 * HEAD);
        let attention = GatedAttention {
            q: r.ternary(2 * 4 * HEAD, H),
            k: r.q8(KV_HEADS * HEAD, H),
            v: r.ternary(KV_HEADS * HEAD, H),
            o: r.folded(folded_o, None),
            q_norm: r.norm(HEAD),
            k_norm: r.norm(HEAD),
            n_head: 4,
            n_kv: KV_HEADS,
            head_dim: HEAD,
            rope: RopeConfig::plain(RopeMode::Neox, 16, 10_000.0, 4096),
            eps: 1e-6,
            attn_index: 0,
        };
        let (di, ds, ng, nh) = (128, 16, 2, 4);
        let mamba = Mamba2 {
            in_proj: r.ternary(2 * di + 2 * ng * ds + nh, H),
            conv_w: r.floats((di + 2 * ng * ds) * 4, 0.4),
            conv_b: r.floats(di + 2 * ng * ds, 0.1),
            dt_bias: r.floats(nh, 0.5),
            a: r.negative(nh),
            d: r.floats(nh, 0.5),
            norm: r.norm(di),
            out: r.q8(H, di),
            d_inner: di,
            d_state: ds,
            n_group: ng,
            n_head: nh,
            kernel: 4,
            eps: 1e-5,
            rec_index: 1,
        };
        let plain = PlainAttention {
            q: r.ternary(4 * HEAD, H),
            k: r.ternary(KV_HEADS * HEAD, H),
            v: r.bf16(KV_HEADS * HEAD, H),
            o: r.f32(H, 4 * HEAD),
            n_head: 4,
            n_kv: KV_HEADS,
            head_dim: HEAD,
            attn_index: 1,
        };
        let experts = 8;
        let moe = Moe {
            router: r.f32(experts, H),
            probs_bias: r.floats(experts, 0.3),
            up: (0..experts).map(|_| r.ternary(192, H)).collect(),
            down: (0..experts).map(|_| r.ternary(H, 192)).collect(),
            shared_up: r.ternary(128, H),
            shared_down: r.ternary(H, 128),
            n_used: 3,
            norm_weights: true,
            weights_scale: 2.0,
        };
        let mixers = [
            Mixer::DeltaNet(delta),
            Mixer::Attention(attention),
            Mixer::Mamba2(mamba),
            Mixer::PlainAttention(plain),
            Mixer::Moe(moe),
        ];
        let layers = mixers
            .into_iter()
            .map(|mixer| {
                let ffn = matches!(mixer, Mixer::DeltaNet(_) | Mixer::Attention(_)).then(|| (r.norm(H), r.swiglu()));
                HybridLayer { attn_norm: r.norm(H), mixer, ffn }
            })
            .collect();
        let recurrent_lens = vec![(3 * channels, nv * dhd * dhd), (3 * (di + 2 * ng * ds), ds * di)];
        HybridModel {
            layers,
            embedding: r.f32(VOCAB, H),
            embedding_inverse: None,
            output: r.f32(VOCAB, H),
            attn_layers: 2,
            recurrent_lens,
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn batched_pass_leaves_the_states_of_the_token_pass() {
        const TOKENS: usize = 75;
        let model = model(7);
        let cache = || KVCache::try_new_hybrid(2, TOKENS, KV_HEADS, HEAD, &model.recurrent_lens).unwrap();
        let embed = |t: usize, x: &mut [f32]| model.embed((t * 13 + 5) % VOCAB, x);
        let mut want_cache = cache();
        let mut scratch = HybridScratch::default();
        let mut want = Vec::new();
        for t in 0..TOKENS {
            let mut x = vec![0.0f32; H];
            embed(t, &mut x);
            model.forward_layers(&mut x, t, &mut want_cache, 1e-6, &mut scratch);
            assert!(x.iter().all(|v| v.is_finite()), "token {t}");
            want.push(x);
        }
        // Calls of different lengths, among them a single token, with buffers carried from one to the next.
        let mut got_cache = cache();
        let mut batch = HybridBatch::default();
        let mut first = 0;
        for n in [5, 32, 1, 3, TOKENS - 41] {
            let mut x = vec![0.0f32; n * H];
            for (i, x) in x.chunks_mut(H).enumerate() {
                embed(first + i, x);
            }
            model.forward_layers_batch(&mut x, first, n, &mut got_cache, 1e-6, &mut batch);
            for (i, x) in x.chunks(H).enumerate() {
                assert_eq!(bits(x), bits(&want[first + i]), "hidden state of token {}", first + i);
            }
            first += n;
        }
        assert_eq!(first, TOKENS);
        assert_eq!(got_cache.len(), want_cache.len());
        for layer in 0..2 {
            for pos in 0..TOKENS {
                for head in 0..KV_HEADS {
                    assert_eq!(got_cache.get_key(layer, pos, head), want_cache.get_key(layer, pos, head));
                    assert_eq!(got_cache.get_val(layer, pos, head), want_cache.get_val(layer, pos, head));
                }
            }
        }
        for index in 0..2 {
            let (gc, gs) = got_cache.recurrent_state_mut(index);
            let (wc, ws) = want_cache.recurrent_state_mut(index);
            assert_eq!(bits(gc), bits(wc), "convolution state {index}");
            assert_eq!(bits(gs), bits(ws), "recurrent state {index}");
        }
    }
}
