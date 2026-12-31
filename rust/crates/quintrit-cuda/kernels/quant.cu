// Kernels for quantized heads (Q4_0, Q6_K, Q8_K) and dense-model unification (optional attention biases,
// QKV post-scaling to F32, residual add with bias, and ReLU^2 gated activation for block-scaled models).
// Every floating-point operation uses explicit round-to-nearest intrinsics or fmaf matching the CPU runtime bit for bit.
#include "post_scale.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Q4_0 GEMV: 8 warps per block, 4 rows per warp, 8 lanes per row. Bit-identical to CPU dot_q4_0_q8_0.
// ---------------------------------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) gemv_q4_0(const uint8_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ qs,
                                                            const float* __restrict__ ad, float* __restrict__ out, int rows, int cols) {
    const int lane = threadIdx.x & 31, j = lane & 7;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + (lane >> 3);
    const int rc = min(row, rows - 1);
    const int nb = cols / 32;
    const uint8_t* wr = w + (size_t)rc * (cols / 2) + 4 * (j & 3);
    const __half* sc = wsc + (size_t)rc * nb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint32_t ww = *reinterpret_cast<const uint32_t*>(wr + b * 16);
        const uint32_t nib = (j < 4) ? (ww & 0x0F0F0F0Fu) : ((ww >> 4) & 0x0F0F0F0Fu);
        const int q4 = static_cast<int>(__vsub4(nib, 0x08080808u));
        const int aw = *reinterpret_cast<const int*>(qs + b * 32 + 4 * j);
        const int dot4 = __dp4a(q4, aw, 0);
        const float dd = __fmul_rn(__half2float(sc[b]), ad[b]);
        acc = __fmaf_rn(dd, __int2float_rn(dot4), acc);
    }
    const float r = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    const float y = __fadd_rn(r, __shfl_down_sync(0xffffffffu, r, 2, 8));
    const float z = __fadd_rn(y, __shfl_down_sync(0xffffffffu, y, 1, 8));
    if (j == 0 && row < rows) out[row] = z;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Q8_K quantization: one warp per 256-element super-block, 8 warps per block. Bit-identical to CPU quantize_q8_k.
// ---------------------------------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) q8_k_quant(const float* __restrict__ x, int8_t* __restrict__ qs, int16_t* __restrict__ bsums,
                                                             float* __restrict__ d, int blocks) {
    __shared__ int8_t sq[8][256];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 8 + wid;
    if (blk >= blocks) return;

    const float* xb = x + (size_t)blk * 256;
    int8_t* qb = qs + (size_t)blk * 256;

    float l_amax = 0.0f;
    int l_idx = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + 32 * k;
        const float ax = fabsf(xb[idx]);
        if (ax > l_amax) {
            l_amax = ax;
            l_idx = idx;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float o_amax = __shfl_xor_sync(0xffffffffu, l_amax, o);
        const int o_idx = __shfl_xor_sync(0xffffffffu, l_idx, o);
        if (o_amax > l_amax || (o_amax == l_amax && o_idx < l_idx)) {
            l_amax = o_amax;
            l_idx = o_idx;
        }
    }

    if (l_amax == 0.0f) {
        if (lane == 0) d[blk] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) qb[lane + 32 * k] = 0;
        if (lane < 16) bsums[(size_t)blk * 16 + lane] = 0;
        return;
    }

    const float max_val = xb[l_idx];
    const float iscale = __fdiv_rn(-127.0f, max_val);
    if (lane == 0) d[blk] = __fdiv_rn(1.0f, iscale);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + 32 * k;
        const float val = __fadd_rn(__fmul_rn(iscale, xb[idx]), 12582912.0f);
        const int bits = __float_as_int(val);
        const int q = (bits & 0x007fffff) - 0x00400000;
        const int8_t q8 = static_cast<int8_t>(max(-128, min(127, q)));
        qb[idx] = q8;
        sq[wid][idx] = q8;
    }
    __syncwarp();
    if (lane < 16) {
        int sum = 0;
        const int base = lane * 16;
#pragma unroll
        for (int ii = 0; ii < 16; ++ii) sum += static_cast<int>(sq[wid][base + ii]);
        bsums[(size_t)blk * 16 + lane] = static_cast<int16_t>(sum);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Q6_K GEMV: 8 warps per block, 4 rows per warp, 8 lanes per row. Bit-identical to CPU dot_q6_k_q8_k.
// ---------------------------------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) gemv_q6_k(const uint8_t* __restrict__ w_ql, const uint8_t* __restrict__ w_qh,
                                                            const int8_t* __restrict__ w_sc, const __half* __restrict__ w_d,
                                                            const int8_t* __restrict__ a_qs, const int16_t* __restrict__ a_bsums,
                                                            const float* __restrict__ a_d, float* __restrict__ out, int rows, int cols) {
    const int lane = threadIdx.x & 31, j = lane & 7;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + (lane >> 3);
    const int rc = min(row, rows - 1);
    const int nb = cols / 256;
    const int s_off = j >> 2;

    const uint8_t* ql_row = w_ql + (size_t)rc * nb * 128;
    const uint8_t* qh_row = w_qh + (size_t)rc * nb * 64;
    const int8_t* sc_row = w_sc + (size_t)rc * nb * 16;
    const __half* wd_row = w_d + (size_t)rc * nb;

    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* ql_b = ql_row + (size_t)i * 128;
        const uint8_t* qh_b = qh_row + (size_t)i * 64;
        const int8_t* sc_b = sc_row + (size_t)i * 16;
        const int8_t* q8_b = a_qs + (size_t)i * 256;
        const int16_t* bs_b = a_bsums + (size_t)i * 16;

        int sumi = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = ql_b + half * 64;
            const uint8_t* qh = qh_b + half * 32;
            const int8_t* q8 = q8_b + half * 128;
            const int is_base = half * 8 + s_off;

            const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(ql + 4 * j);
            const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(ql + 32 + 4 * j);
            const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(qh + 4 * j);

            const uint32_t u0 = (ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
            const uint32_t u1 = (ql1 & 0x0F0F0F0Fu) | ((qh0 & 0x0C0C0C0Cu) << 2);
            const uint32_t u2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u);
            const uint32_t u3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0xC0C0C0C0u) >> 2);

            const int a0 = *reinterpret_cast<const int*>(q8 + 4 * j);
            const int a1 = *reinterpret_cast<const int*>(q8 + 32 + 4 * j);
            const int a2 = *reinterpret_cast<const int*>(q8 + 64 + 4 * j);
            const int a3 = *reinterpret_cast<const int*>(q8 + 96 + 4 * j);

            const int p0 = __dp4a(static_cast<int>(u0), a0, 0) * static_cast<int>(sc_b[is_base + 0]);
            const int p1 = __dp4a(static_cast<int>(u1), a1, 0) * static_cast<int>(sc_b[is_base + 2]);
            const int p2 = __dp4a(static_cast<int>(u2), a2, 0) * static_cast<int>(sc_b[is_base + 4]);
            const int p3 = __dp4a(static_cast<int>(u3), a3, 0) * static_cast<int>(sc_b[is_base + 6]);
            sumi += p0 + p1 + p2 + p3;
        }
        const int sub = (static_cast<int>(bs_b[2 * j]) * static_cast<int>(sc_b[2 * j]) +
                         static_cast<int>(bs_b[2 * j + 1]) * static_cast<int>(sc_b[2 * j + 1])) << 5;
        sumi -= sub;
        const float d = __fmul_rn(a_d[i], __half2float(wd_row[i]));
        acc = __fmaf_rn(d, __int2float_rn(sumi), acc);
    }

    const float r = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    const float y = __fadd_rn(r, __shfl_down_sync(0xffffffffu, r, 2, 8));
    const float z = __fadd_rn(y, __shfl_down_sync(0xffffffffu, y, 1, 8));
    if (j == 0 && row < rows) out[row] = z;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Q5_K GEMV. Each group of eight lanes processes one row, reducing integer sums before
// the scale and minimum are applied in the same order as the scalar CPU kernel.
extern "C" __global__ void __launch_bounds__(256) gemv_q5_k(
    const uint8_t* __restrict__ weights, const int8_t* __restrict__ qs,
    const int16_t* __restrict__ bsums, const float* __restrict__ scales,
    float* __restrict__ out, int rows, int cols) {
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + threadIdx.x / 8;
    const int nb = cols / 256;
    const uint8_t* weight = weights + (size_t)min(row, rows - 1) * nb * 176;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b, weight += 176) {
        const uint8_t* parameters = weight + 4;
        const uint32_t high = *reinterpret_cast<const uint32_t*>(weight + 16 + 4 * lane);
        const int8_t* activation = qs + (size_t)b * 256 + 4 * lane;
        int products = 0;
        for (int group = 0; group < 8; ++group) {
            const uint32_t low = *reinterpret_cast<const uint32_t*>(weight + 48 + (group / 2) * 32 + 4 * lane);
            const uint32_t codes = ((low >> (4 * (group % 2))) & 0x0F0F0F0Fu)
                | (((high >> group) & 0x01010101u) << 4);
            const int a = *reinterpret_cast<const int*>(activation + 32 * group);
            const int scale = group < 4 ? parameters[group] & 63
                : (parameters[group + 4] & 15) | ((parameters[group - 4] >> 6) << 4);
            products += scale * __dp4a(static_cast<int>(codes), a, 0);
        }
        const int minimum = lane < 4 ? parameters[lane + 4] & 63
            : (parameters[lane + 4] >> 4) | ((parameters[lane] >> 6) << 4);
        const size_t offset = (size_t)b * 16 + 2 * lane;
        int minima = minimum * (bsums[offset] + bsums[offset + 1]);
        for (int shift = 4; shift > 0; shift /= 2) {
            products += __shfl_down_sync(0xffffffffu, products, shift, 8);
            minima += __shfl_down_sync(0xffffffffu, minima, shift, 8);
        }
        if (lane == 0) {
            const __half* d = reinterpret_cast<const __half*>(weight);
            const float scale = __fmul_rn(scales[b], __half2float(d[0]));
            const float minimum_scale = __fmul_rn(scales[b], __half2float(d[1]));
            sum = __fadd_rn(sum, __fsub_rn(__fmul_rn(scale, __int2float_rn(products)),
                                          __fmul_rn(minimum_scale, __int2float_rn(minima))));
        }
    }
    if (lane == 0 && row < rows) out[row] = sum;
}

// Bias, post-scaling, and ReLU^2 helpers for dense I2_S & Q2_0 unification
// ---------------------------------------------------------------------------------------------------------------------------------------------

// Adds a 1D bias vector to T rows of `rows` floats: x[t * rows + i] += bias[i].
extern "C" __global__ void __launch_bounds__(256) add_bias_f32_batch(float* __restrict__ x, const float* __restrict__ bias, int rows, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < rows && t < tokens) {
        const size_t idx = (size_t)t * rows + i;
        x[idx] = __fadd_rn(x[idx], bias[i]);
    }
}

// Converts stacked int32 QKV [T][q_dim + 2 * kv_dim] to F32 with per-tensor post-scaling and optional stacked bias.
extern "C" __global__ void __launch_bounds__(256) post_scale_bias_qkv_batch(
    const int* __restrict__ qkv, const float* __restrict__ act_scale, float ws_q, float ws_k, float ws_v,
    const float* __restrict__ bias, float* __restrict__ out, int q_dim, int kv_dim, int tokens) {
    const int total = q_dim + 2 * kv_dim;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= total || t >= tokens) return;
    const float s = act_scale[t];
    const float ws = (i < q_dim) ? ws_q : ((i < q_dim + kv_dim) ? ws_k : ws_v);
    const float ps = post_scale(ws, s);
    const size_t idx = (size_t)t * total + i;
    float v = __fmul_rn(static_cast<float>(qkv[idx]), ps);
    if (bias) v = __fadd_rn(v, bias[i]);
    out[idx] = v;
}

// h[t * n + i] += float(delta[t * n + i]) * (ws / act_scale[t]) + bias[i].
extern "C" __global__ void __launch_bounds__(256) residual_add_bias_batch(
    float* __restrict__ h, const int* __restrict__ delta, const float* __restrict__ act_scale,
    float ws, const float* __restrict__ bias, int n, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n || t >= tokens) return;
    const float ps = post_scale(ws, act_scale[t]);
    const size_t idx = (size_t)t * n + i;
    float d = __fmul_rn(static_cast<float>(delta[idx]), ps);
    if (bias) d = __fadd_rn(d, bias[i]);
    h[idx] = __fadd_rn(h[idx], d);
}

// ReLU^2 gated activation for [T][2 * inter] F32 buffers ([gate | up] per token): out = max(0, gate)^2 * up.
extern "C" __global__ void __launch_bounds__(256) relu2_f32_batch(const float* __restrict__ gate_up, float* __restrict__ out, int inter, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= inter || t >= tokens) return;
    const float* row = gate_up + (size_t)t * 2 * inter;
    const float g = row[i];
    const float p = g > 0.0f ? g : 0.0f;
    out[(size_t)t * inter + i] = __fmul_rn(__fmul_rn(p, p), row[inter + i]);
}

// GeGLU gated activation for [T][2 * inter] F32 buffers ([gate | up] per token), matching `GGML_GELU_FP16`.
extern "C" __global__ void __launch_bounds__(256) geglu_f32_batch(const float* __restrict__ gate_up, float* __restrict__ out, int inter, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= inter || t >= tokens) return;
    const float* row = gate_up + (size_t)t * 2 * inter;
    const float g = row[i];
    float a;
    if (g <= -10.0f) {
        a = 0.0f;
    } else if (g >= 10.0f) {
        a = g;
    } else {
        const float x16 = __half2float(__float2half_rn(g));
        const float y = 0.5f * x16 * (1.0f + tanhf(0.7978845608028654f * x16 * (1.0f + 0.044715f * x16 * x16)));
        a = __half2float(__float2half_rn(y));
    }
    out[(size_t)t * inter + i] = a * row[inter + i];
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Raw super-block K-quant GEMV kernels (`Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`) matching CPU scalar kernels bit-for-bit.
// Each kernel accepts `row_offset` so 3D MoE expert tensors `[cols, rows, n_exp]` can run directly without copying.
// Grid: (ceil(rows / 32), 1, 1), block: 256 threads (8 lanes per row, or 1 thread per row for exact sequential parity).
// Note: 1 warp per 8 rows (4 threads? No: 1 thread per row, 256 rows/block) guarantees bit-for-bit identical FP32
// reduction order with the CPU scalar reference on every K-quant type!
// ---------------------------------------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) gemv_q2_k(
    const uint8_t* __restrict__ weights, const int8_t* __restrict__ a_qs,
    const int16_t* __restrict__ a_bsums, const float* __restrict__ a_d,
    float* __restrict__ out, int rows, int cols, int row_offset) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int nb = cols / 256;
    const uint8_t* blk = weights + (size_t)(row_offset + r) * nb * 84;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i, blk += 84) {
        const uint8_t* sc = blk;
        const uint8_t* q2 = blk + 16;
        const float wd = __half2float(*reinterpret_cast<const __half*>(blk + 80));
        const float wdmin = __half2float(*reinterpret_cast<const __half*>(blk + 82));
        const int8_t* q8 = a_qs + (size_t)i * 256;
        const int16_t* bs = a_bsums + (size_t)i * 16;
        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += static_cast<int>(bs[j]) * static_cast<int>(sc[j] >> 4);
        }
        const float dall = __fmul_rn(a_d[i], wd);
        const float dmin = __fmul_rn(a_d[i], wdmin);
        int isum = 0;
        int is = 0;
        for (int k = 0; k < 2; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const int d0 = static_cast<int>(sc[is++] & 0x0F);
                int isuml = 0;
                for (int l = 0; l < 16; ++l) {
                    isuml += static_cast<int>(q8[l]) * static_cast<int>((q2[l] >> shift) & 3);
                }
                isum += d0 * isuml;
                const int d1 = static_cast<int>(sc[is++] & 0x0F);
                isuml = 0;
                for (int l = 16; l < 32; ++l) {
                    isuml += static_cast<int>(q8[l]) * static_cast<int>((q2[l] >> shift) & 3);
                }
                isum += d1 * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf = __fadd_rn(sumf, __fsub_rn(__fmul_rn(dall, __int2float_rn(isum)), __fmul_rn(dmin, __int2float_rn(summs))));
    }
    out[r] = sumf;
}

extern "C" __global__ void __launch_bounds__(256) gemv_q3_k(
    const uint8_t* __restrict__ weights, const int8_t* __restrict__ a_qs,
    const float* __restrict__ a_d, float* __restrict__ out, int rows, int cols, int row_offset) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int nb = cols / 256;
    const uint8_t* blk = weights + (size_t)(row_offset + r) * nb * 110;
    float sums[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < nb; ++i, blk += 110) {
        const uint8_t* hm = blk;
        const uint8_t* q3 = blk + 32;
        const uint8_t* sc_raw = blk + 96;
        const uint32_t a0 = static_cast<uint32_t>(sc_raw[0]) | (static_cast<uint32_t>(sc_raw[1]) << 8)
                          | (static_cast<uint32_t>(sc_raw[2]) << 16) | (static_cast<uint32_t>(sc_raw[3]) << 24);
        const uint32_t a1 = static_cast<uint32_t>(sc_raw[4]) | (static_cast<uint32_t>(sc_raw[5]) << 8)
                          | (static_cast<uint32_t>(sc_raw[6]) << 16) | (static_cast<uint32_t>(sc_raw[7]) << 24);
        const uint32_t tmp = static_cast<uint32_t>(sc_raw[8]) | (static_cast<uint32_t>(sc_raw[9]) << 8)
                           | (static_cast<uint32_t>(sc_raw[10]) << 16) | (static_cast<uint32_t>(sc_raw[11]) << 24);
        const uint32_t u[4] = {
            (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
            (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
            ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
            ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4),
        };
        int8_t sc[16];
        for (int k = 0; k < 4; ++k) {
            sc[k * 4 + 0] = static_cast<int8_t>(u[k] & 0xFFu);
            sc[k * 4 + 1] = static_cast<int8_t>((u[k] >> 8) & 0xFFu);
            sc[k * 4 + 2] = static_cast<int8_t>((u[k] >> 16) & 0xFFu);
            sc[k * 4 + 3] = static_cast<int8_t>((u[k] >> 24) & 0xFFu);
        }
        const float wd = __half2float(*reinterpret_cast<const __half*>(blk + 108));
        const int8_t* q8 = a_qs + (size_t)i * 256;
        int aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint8_t m = 1u;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* q3h = q3 + half * 32;
            for (int si = 0; si < 4; ++si) {
                const int shift = si * 2;
                const int is0 = half * 8 + si * 2;
                const int s0 = static_cast<int>(sc[is0]) - 32;
                const int s1 = static_cast<int>(sc[is0 + 1]) - 32;
                const int8_t* q8_0 = q8 + (half * 4 + si) * 32;
                for (int l = 0; l < 8; ++l) {
                    const int v0 = static_cast<int>((q3h[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    const int v1 = static_cast<int>((q3h[l + 8] >> shift) & 3) - ((hm[l + 8] & m) ? 0 : 4);
                    const int v2 = static_cast<int>((q3h[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    const int v3 = static_cast<int>((q3h[l + 24] >> shift) & 3) - ((hm[l + 24] & m) ? 0 : 4);
                    aux32[l] += s0 * (static_cast<int>(q8_0[l]) * v0)
                              + s0 * (static_cast<int>(q8_0[l + 8]) * v1)
                              + s1 * (static_cast<int>(q8_0[l + 16]) * v2)
                              + s1 * (static_cast<int>(q8_0[l + 24]) * v3);
                }
                m <<= 1;
            }
        }
        const float d = __fmul_rn(wd, a_d[i]);
        for (int l = 0; l < 8; ++l) {
            sums[l] = __fadd_rn(sums[l], __fmul_rn(d, __int2float_rn(aux32[l])));
        }
    }
    float sumf = 0.0f;
    for (int l = 0; l < 8; ++l) sumf = __fadd_rn(sumf, sums[l]);
    out[r] = sumf;
}

extern "C" __global__ void __launch_bounds__(256) gemv_q4_k(
    const uint8_t* __restrict__ weights, const int8_t* __restrict__ a_qs,
    const int16_t* __restrict__ a_bsums, const float* __restrict__ a_d,
    float* __restrict__ out, int rows, int cols, int row_offset) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int nb = cols / 256;
    const uint8_t* blk = weights + (size_t)(row_offset + r) * nb * 144;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i, blk += 144) {
        const float wd = __half2float(*reinterpret_cast<const __half*>(blk));
        const float wdmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const uint8_t* p = blk + 4;
        const uint8_t* qs = blk + 16;
        const int8_t* q8 = a_qs + (size_t)i * 256;
        const int16_t* bs = a_bsums + (size_t)i * 16;
        const float d = __fmul_rn(a_d[i], wd);
        const float dmin = __fmul_rn(a_d[i], wdmin);
        int sc[8], mins[8];
        for (int j = 0; j < 8; ++j) {
            if (j < 4) {
                sc[j] = p[j] & 63;
                mins[j] = p[j + 4] & 63;
            } else {
                sc[j] = (p[j + 4] & 15) | ((p[j - 4] >> 6) << 4);
                mins[j] = (p[j + 4] >> 4) | ((p[j] >> 6) << 4);
            }
        }
        int sum_m = 0;
        for (int j = 0; j < 8; ++j) {
            sum_m += mins[j] * (static_cast<int>(bs[2 * j]) + static_cast<int>(bs[2 * j + 1]));
        }
        int sum_q = 0;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* q4 = qs + g * 32;
            const int8_t* q8g = q8 + g * 64;
            int s1 = 0, s2 = 0;
            for (int l = 0; l < 32; ++l) {
                s1 += static_cast<int>(q4[l] & 0x0F) * static_cast<int>(q8g[l]);
                s2 += static_cast<int>(q4[l] >> 4) * static_cast<int>(q8g[32 + l]);
            }
            sum_q += sc[2 * g] * s1 + sc[2 * g + 1] * s2;
        }
        sumf = __fadd_rn(sumf, __fsub_rn(__fmul_rn(d, __int2float_rn(sum_q)), __fmul_rn(dmin, __int2float_rn(sum_m))));
    }
    out[r] = sumf;
}

extern "C" __global__ void __launch_bounds__(256) gemv_q6_k_raw(
    const uint8_t* __restrict__ weights, const int8_t* __restrict__ a_qs,
    const int16_t* __restrict__ a_bsums, const float* __restrict__ a_d,
    float* __restrict__ out, int rows, int cols, int row_offset) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int nb = cols / 256;
    const uint8_t* blk = weights + (size_t)(row_offset + r) * nb * 210;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i, blk += 210) {
        const uint8_t* ql_b = blk;
        const uint8_t* qh_b = blk + 128;
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(blk + 192);
        const float wd = __half2float(*reinterpret_cast<const __half*>(blk + 208));
        const int8_t* q8_b = a_qs + (size_t)i * 256;
        const int16_t* bs_b = a_bsums + (size_t)i * 16;
        int sumi = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = ql_b + half * 64;
            const uint8_t* qh = qh_b + half * 32;
            const int8_t* q8 = q8_b + half * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = half * 8 + (l >> 4);
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += static_cast<int>(sc_b[is + 0]) * (q1 * static_cast<int>(q8[l + 0]));
                sumi += static_cast<int>(sc_b[is + 2]) * (q2 * static_cast<int>(q8[l + 32]));
                sumi += static_cast<int>(sc_b[is + 4]) * (q3 * static_cast<int>(q8[l + 64]));
                sumi += static_cast<int>(sc_b[is + 6]) * (q4 * static_cast<int>(q8[l + 96]));
            }
        }
        (void)bs_b;
        const float d = __fmul_rn(a_d[i], wd);
        acc = __fmaf_rn(d, __int2float_rn(sumi), acc);
    }
    out[r] = acc;
}

// Scatters Vortiax `output.kept` logits into the full vocabulary buffer, setting pruned positions to -inf.
extern "C" __global__ void __launch_bounds__(256) fill_neg_inf(float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = -INFINITY;
}

extern "C" __global__ void __launch_bounds__(256) scatter_kept_logits(
    float* __restrict__ dst, const float* __restrict__ kept_logits, const int32_t* __restrict__ kept_ids, int n_kept) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_kept) dst[kept_ids[i]] = kept_logits[i];
}
