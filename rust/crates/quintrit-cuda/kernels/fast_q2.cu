// Fast NVIDIA GPU kernels for block-scaled (`Q2_0`) models in `GpuMode::Fast`.
//
// Unlike `q2.cu` (which locks 8 threads per row into two sequential FMA chains to match CPU bit-for-bit):
// - `gemv_q2_fast` / `gemv_q2_fast_split`: 4 rows per warp (8 lanes per row, 8 warps = 32 rows per block, matching `q2.cu`'s
//   coalesced 128-byte group loads and 4x activation reuse in L1), single hardware-FMA accumulator per lane (no dual-chain branch or `-fmad=false`).
//   For small matrices (`blocks < 6 * sm_count`), `gemv_q2_fast_split` assigns 2 warps per 4 rows (`g = half; g < groups; g += 2`), halving weight loads per warp.
// - `gemv_q2_moe_fast`: the same 4-rows-per-warp kernel for `BlockScaledExperts` (unpadded rows).
// - `rms_norm_rows_fast`: single-precision (`float`) RMSNorm using `rsqrtf`.
// - `rms_norm_q8_quant_fast`: single-precision (`float`) RMSNorm (with optional residual add in place) fused directly with `Q8_0` quantization,
//   handling both single-token decode (`tokens = 1`) and batched prompt passes (`tokens = T`).
#include "post_scale.cuh"
#include "q2_words.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float q2_lane_dot(const uint32_t* __restrict__ tab, const uint32_t* __restrict__ wr, const __half* __restrict__ sc,
                                             const int8_t* __restrict__ qs, const float* __restrict__ ad, int g0, int g1, int full_groups, int tail, int nb32,
                                             int j) {
    float acc = 0.f;
    for (int g = g0; g < g1; ++g) {
        uint32_t words[4];
        load_group(wr, g, full_groups, tail, j, words);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t word = words[u];
            const int b = 4 * g + u;
            const uint32_t t0 = tab[word & 0xffu], t1 = tab[(word >> 8) & 0xffu], t2 = tab[(word >> 16) & 0xffu], t3 = tab[word >> 24];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                const int s = 5 * b + p;
                if (s < nb32) {
                    uint32_t dig;
                    if (p < 4) {
                        const uint32_t u01 = __byte_perm(t0, t1, p | ((p + 4) << 4));
                        const uint32_t u23 = __byte_perm(t2, t3, p | ((p + 4) << 4));
                        dig = __byte_perm(u01, u23, 0x5410);
                    } else {
                        dig = __vsub4((((word & 0xffu) * 781u) >> 16) | ((((word >> 8) & 0xffu) * 781u >> 16) << 8) |
                                      ((((word >> 16) & 0xffu) * 781u >> 16) << 16) | (((word >> 24) * 781u >> 16) << 24),
                                      0x01010101u);
                    }
                    const int aw = *reinterpret_cast<const int*>(qs + s * 32 + 4 * j);
                    const int lane_sum = __dp4a(static_cast<int>(dig), aw, 0);
                    const float dd = __half2float(sc[s >> 1]) * ad[s];
                    acc = fmaf(dd, static_cast<float>(lane_sum), acc);
                }
            }
        }
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
    return acc;
}

extern "C" __global__ void __launch_bounds__(256) gemv_q2_fast(
    const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ qs,
    const float* __restrict__ ad, float* __restrict__ out, int rows, int cols) {
    __shared__ uint32_t tab[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word_q2(i);
    __syncthreads();

    const int lane = threadIdx.x & 31, j = lane & 7;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + (lane >> 3);
    const int rc = min(row, rows - 1);

    const int blocks_per_row = (cols + 159) / 160, nb32 = cols / 32, sb = cols / 64;
    const int groups = (blocks_per_row + 3) >> 2, full_groups = blocks_per_row >> 2, tail = blocks_per_row & 3;
    const uint32_t* wr = w + (size_t)rc * groups * 32;
    const __half* sc = wsc + (size_t)rc * sb;
    const float acc = q2_lane_dot(tab, wr, sc, qs, ad, 0, groups, full_groups, tail, nb32, j);
    if (j == 0 && row < rows) out[row] = acc;
}

extern "C" __global__ void __launch_bounds__(256) gemv_q2_fast_split(
    const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ qs,
    const float* __restrict__ ad, float* __restrict__ out, int rows, int cols) {
    __shared__ uint32_t tab[256];
    __shared__ float sp[4][4];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word_q2(i);
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, j = lane & 7;
    const int pair = warp >> 1, half = warp & 1;
    const int row = (blockIdx.x * 4 + pair) * 4 + (lane >> 3);
    const int rc = min(row, rows - 1);

    const int blocks_per_row = (cols + 159) / 160, nb32 = cols / 32, sb = cols / 64;
    const int groups = (blocks_per_row + 3) >> 2, full_groups = blocks_per_row >> 2, tail = blocks_per_row & 3;
    const int mid = (groups + 1) >> 1;
    const int g0 = half ? mid : 0;
    const int g1 = half ? groups : mid;
    const uint32_t* wr = w + (size_t)rc * groups * 32;
    const __half* sc = wsc + (size_t)rc * sb;
    const float acc = q2_lane_dot(tab, wr, sc, qs, ad, g0, g1, full_groups, tail, nb32, j);
    if (j == 0 && half == 1) sp[pair][lane >> 3] = acc;
    __syncthreads();
    if (j == 0 && half == 0 && row < rows) out[row] = acc + sp[pair][lane >> 3];
}

extern "C" __global__ void __launch_bounds__(256) gemv_q2_moe_fast(
    const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ qs,
    const float* __restrict__ ad, float* __restrict__ out, const int* __restrict__ chosen,
    int rows, int cols, int qs_stride, int ad_stride, int out_stride) {
    __shared__ uint32_t tab[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word_q2(i);
    __syncthreads();

    const int slot = blockIdx.y, lane = threadIdx.x & 31, j = lane & 7;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + (lane >> 3);
    const int rc = min(row, rows - 1);

    const int blocks_per_row = (cols + 159) / 160, nb32 = cols / 32, sb = cols / 64;
    const int groups = (blocks_per_row + 3) >> 2, full_groups = blocks_per_row >> 2, tail = blocks_per_row & 3;
    const size_t expert = static_cast<size_t>(chosen[slot]);
    const uint32_t* wr = w + (expert * rows + rc) * blocks_per_row * 8;
    const __half* sc = wsc + (expert * rows + rc) * sb;
    const float acc = q2_lane_dot(tab, wr, sc, qs + (size_t)slot * qs_stride, ad + (size_t)slot * ad_stride, 0, groups, full_groups, tail, nb32, j);
    if (j == 0 && row < rows) out[(size_t)slot * out_stride + row] = acc;
}

extern "C" __global__ void __launch_bounds__(256) rms_norm_rows_fast(
    const float* x, const float* __restrict__ w_all, float* out, int cols, float eps,
    int x_off, int out_off, int in_stride, int out_stride, int w_stride) {
    const float* w = w_all + (size_t)blockIdx.x * w_stride;
    __shared__ float red[8];
    __shared__ float s_scale;
    const float* xr = x + x_off + (size_t)blockIdx.x * in_stride;
    float* orow = out + out_off + (size_t)blockIdx.x * out_stride;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int k = 0; k < 8; ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = xr[i] * scale * w[i];
}

// Single-precision RMSNorm (with optional in-place residual add `x += delta`) fused with `Q8_0` quantization.
// Grid: `tokens` blocks of 256 threads (8 warps; each warp handles `Q8_0` blocks `blk = warp, warp + 8, ...`).
// `q_stride` is the row stride of `qs` in bytes (pass `cols` for single-token decode or `act_stride(cols)` for `gemm_q2_tc`).
// Dynamic shared memory: `cols * sizeof(float)` when `gamma != nullptr` (and `cols <= shared_cols_limit`), 0 otherwise.
extern "C" __global__ void __launch_bounds__(256) rms_norm_q8_quant_fast(
    float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ delta,
    int8_t* __restrict__ qs, float* __restrict__ d, int cols, int q_stride, float eps) {
    extern __shared__ float ys[];
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb32 = cols >> 5;
    float* xr = x + (size_t)t * cols;
    const float* dr = delta ? (delta + (size_t)t * cols) : nullptr;

    float scale = 1.f;
    if (gamma != nullptr) {
        __shared__ float red[8];
        __shared__ float s_scale;
        float ss = 0.f;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) {
            float v = xr[i];
            if (dr) {
                v += dr[i];
                xr[i] = v;
            }
            ys[i] = v;
            ss = fmaf(v, v, ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.f;
            for (int k = 0; k < 8; ++k) tot += red[k];
            s_scale = rsqrtf(tot / static_cast<float>(cols) + eps);
        }
        __syncthreads();
        scale = s_scale;
    }

    int8_t* qrow = qs + (size_t)t * q_stride;
    float* drow = d + (size_t)t * nb32;
    for (int blk = warp; blk < nb32; blk += 8) {
        const int idx = blk * 32 + lane;
        const float v = gamma != nullptr ? (ys[idx] * scale * gamma[idx]) : (dr ? (xr[idx] + dr[idx]) : xr[idx]);
        if (gamma == nullptr && dr) xr[idx] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) drow[blk] = __half2float(__float2half_rn(amax / 127.0f));
        const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        qrow[idx] = static_cast<int8_t>(max(-128, min(127, q)));
    }
}

// Parallel Q8_0 quantization across all SMs when no RMSNorm/residual is fused: one warp per 32-element block, 8 warps per block.
extern "C" __global__ void __launch_bounds__(256) q8_quant_fast(
    const float* __restrict__ x, int8_t* __restrict__ qs, float* __restrict__ d, int cols, int q_stride) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    const int nb32 = cols >> 5;
    if (blk >= nb32) return;
    const float v = x[(size_t)t * cols + blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) d[(size_t)t * nb32 + blk] = __half2float(__float2half_rn(amax / 127.0f));
    const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    qs[(size_t)t * q_stride + blk * 32 + lane] = static_cast<int8_t>(max(-128, min(127, q)));
}

// Multi-block fused activation + Q8_0 quantization: 1 warp per 32-element Q8_0 block, 8 warps per block.
// `mode == 0`: unary relu2(src[t, i]); `mode == 1`: paired silu(gate) * up; `mode == 2`: paired relu2(gate) * up.
extern "C" __global__ void __launch_bounds__(256) act_q8_quant_fast(
    const float* __restrict__ src, int8_t* __restrict__ qs, float* __restrict__ d, int cols, int q_stride, int mode) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    const int nb32 = cols >> 5;
    if (blk >= nb32) return;
    const int i = blk * 32 + lane;
    float v;
    if (mode == 0) {
        const float x = src[(size_t)t * cols + i];
        const float p = x > 0.0f ? x : 0.0f;
        v = p * p;
    } else {
        const float* row = src + (size_t)t * (2 * static_cast<size_t>(cols));
        const float g = row[i], u = row[cols + i];
        if (mode == 1) {
            v = (g / (1.0f + __expf(-g))) * u;
        } else if (mode == 2) {
            const float p = g > 0.0f ? g : 0.0f;
            v = (p * p) * u;
        } else {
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
            v = a * u;
        }
    }
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) d[(size_t)t * nb32 + blk] = __half2float(__float2half_rn(amax / 127.0f));
    const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    qs[(size_t)t * q_stride + i] = static_cast<int8_t>(max(-128, min(127, q)));
}

// Single-precision final RMSNorm for `F16` output heads (`I2_S`): avoids FP64 accumulation and keeps F32 output.
extern "C" __global__ void __launch_bounds__(1024) final_norm_fast(
    const float* __restrict__ h, const float* __restrict__ w, float* __restrict__ out, int cols, float eps) {
    __shared__ float red[32];
    __shared__ float s_scale;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = h[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[i] = (h[i] * scale) * w[i];
}

// Vectorized F16 output head (`I2_S`): caches normalized input `x[K]` in shared memory and loads 8 `__half` weights per thread via `uint4`.
extern "C" __global__ void __launch_bounds__(256) lm_head_fast(
    const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ out, int vocab, int K) {
    extern __shared__ __align__(16) float sm_x[];
    const int n4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sm_x4 = reinterpret_cast<float4*>(sm_x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) sm_x4[i] = x4[i];
    __syncthreads();

    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= vocab) return;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 raw = __ldg(wr + i);
        const __half2* hw = reinterpret_cast<const __half2*>(&raw);
        const float4* xp = reinterpret_cast<const float4*>(sm_x + i * 8);
        const float4 xa = xp[0], xb = xp[1];
        const float2 w0 = __half22float2(hw[0]);
        const float2 w1 = __half22float2(hw[1]);
        const float2 w2 = __half22float2(hw[2]);
        const float2 w3 = __half22float2(hw[3]);
        acc = fmaf(xa.x, w0.x, acc);
        acc = fmaf(xa.y, w0.y, acc);
        acc = fmaf(xa.z, w1.x, acc);
        acc = fmaf(xa.w, w1.y, acc);
        acc = fmaf(xb.x, w2.x, acc);
        acc = fmaf(xb.y, w2.y, acc);
        acc = fmaf(xb.z, w3.x, acc);
        acc = fmaf(xb.w, w3.y, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = acc;
}


// Q8 weights with a signed 4-bit residual per weight and one F16 scale per 32 weights.
extern "C" __global__ void lm_head_q12(const int8_t* __restrict__ qs, const uint8_t* __restrict__ rs, const __half* __restrict__ scales,
                                         const float* __restrict__ x, float* __restrict__ out, int vocab, int cols) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= vocab) return;
    float acc = 0.f;
    for (int i = lane; i < cols; i += 32) {
        const size_t at = (size_t)row * cols + i;
        const int q = qs[at];
        const uint8_t packed = rs[at >> 1];
        const int r = ((i & 1) ? packed >> 4 : packed & 15) - 8;
        const float d = __half2float(scales[(size_t)row * (cols / 32) + i / 32]);
        acc = fmaf(sx[i], d * ((float)q + (float)r * (1.f / 16.f)), acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = acc;
}

// Single-precision per-tensor RMSNorm + INT8 quantization for `I2_S` decode & NAT prefill (eliminates FP64 accumulation while keeping TwoSum precision).
__device__ __forceinline__ void fast_two_sum(float& s, float& e, float x) {
    const float t = __fadd_rn(s, x);
    const float v = __fsub_rn(t, s);
    e = __fadd_rn(e, __fadd_rn(__fsub_rn(s, __fsub_rn(t, v)), __fsub_rn(x, v)));
    s = t;
}

template <int MAXPT, bool NAT>
__device__ __forceinline__ void fast_rq_body(
    float* __restrict__ x, const float* __restrict__ gamma, uint2* __restrict__ act_perm, int* __restrict__ act_sum,
    float* __restrict__ act_scale, int cols, float eps, int norm, const int* __restrict__ delta, float ws, float* ys) {
    const float ps_res = delta ? post_scale(ws, act_scale[0]) : 0.f;
    __shared__ float red_f[32];
    __shared__ float red_c[32];
    __shared__ int red_i[32];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    float vreg[MAXPT], greg[MAXPT];
    float mx = 0.f;
    if (norm) {
        float ss = 0.0f, cc = 0.0f;
#pragma unroll
        for (int k = 0; k < MAXPT; ++k) {
            const int i = tid + k * blockDim.x;
            if (i < cols) {
                float v = x[i];
                greg[k] = gamma[i];
                if (delta) {
                    v = __fadd_rn(v, __fmul_rn(static_cast<float>(__ldcg(delta + i)), ps_res));
                    x[i] = v;
                }
                vreg[k] = v;
                fast_two_sum(ss, cc, __fmul_rn(v, v));
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float os = __shfl_down_sync(0xffffffffu, ss, o);
            const float oc = __shfl_down_sync(0xffffffffu, cc, o);
            fast_two_sum(ss, cc, os);
            cc = __fadd_rn(cc, oc);
        }
        if (lane == 0) {
            red_f[wid] = ss;
            red_c[wid] = cc;
        }
        __syncthreads();
        float ts = lane < nw ? red_f[lane] : 0.0f;
        float tc = lane < nw ? red_c[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            const float os = __shfl_down_sync(0xffffffffu, ts, o);
            const float oc = __shfl_down_sync(0xffffffffu, tc, o);
            fast_two_sum(ts, tc, os);
            tc = __fadd_rn(tc, oc);
        }
        __shared__ float s_scale;
        if (tid == 0) {
            const float mean = static_cast<float>((static_cast<double>(ts) + static_cast<double>(tc)) / static_cast<double>(cols));
            s_scale = 1.0f / sqrtf(mean + eps);
        }
        __syncthreads();
        const float scale = s_scale;
#pragma unroll
        for (int k = 0; k < MAXPT; ++k) {
            const int i = tid + k * blockDim.x;
            if (i < cols) {
                const float y = (vreg[k] * scale) * greg[k];
                ys[i] = y;
                mx = fmaxf(mx, fabsf(y));
            }
        }
    } else {
        for (int i = tid; i < cols; i += blockDim.x) {
            const float y = x[i];
            ys[i] = y;
            mx = fmaxf(mx, fabsf(y));
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
    if (lane == 0) red_f[wid] = mx;
    __syncthreads();
    float m = lane < nw ? red_f[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    m = __shfl_sync(0xffffffffu, m, 0);
    const float s = m > 0.f ? 127.0f / m : 0.0f;
    if (tid == 0) act_scale[0] = s;
    const int entries = ((cols + 159) / 160) * 32;
    int sum = 0;
    if (NAT) {
        int8_t* nat = reinterpret_cast<int8_t*>(act_perm);
        for (int i = tid; i < entries * 5; i += blockDim.x) {
            int8_t q = 0;
            if (i < cols) {
                const float r = roundf(ys[i] * s);
                q = static_cast<int8_t>(max(-128, min(127, static_cast<int>(r))));
                sum += q;
            }
            nat[i] = q;
        }
    } else {
        for (int e = tid; e < entries; e += blockDim.x) {
            int8_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                const int i = (e >> 5) * 160 + p * 32 + (e & 31);
                if (i < cols) {
                    const float r = roundf(ys[i] * s);
                    q[p] = static_cast<int8_t>(max(-128, min(127, static_cast<int>(r))));
                    sum += q[p];
                }
            }
            act_perm[e] = *reinterpret_cast<uint2*>(q);
        }
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) red_i[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int t = lane < nw ? red_i[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) act_sum[0] = t;
    }
}

__device__ __forceinline__ void fast_prefetch_rows(const char* __restrict__ base, size_t row_bytes, int rows, int lines, int first_block, int blocks) {
    const int per_block = blockDim.x;
    for (int r = (blockIdx.x - first_block) * per_block + threadIdx.x; r < rows; r += blocks * per_block) {
        for (int l = 0; l < lines; ++l) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + (size_t)r * row_bytes + 128 * l));
    }
}

#define FAST_RMS_QUANT_ENTRY(MAXPT)                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(1024) rms_quant_i2s_fast_p##MAXPT(                                                                       \
        float* __restrict__ x, const float* __restrict__ gamma, uint2* __restrict__ act_perm, int* __restrict__ act_sum,                                  \
        float* __restrict__ act_scale, int cols, float eps, int norm, const int* __restrict__ delta, float ws, const char* __restrict__ pf_base,          \
        size_t pf_row_bytes, int pf_rows, int pf_lines) {                                                                                                 \
        if (blockIdx.x != 0) {                                                                                                                            \
            fast_prefetch_rows(pf_base, pf_row_bytes, pf_rows, pf_lines, 1, gridDim.x - 1);                                                               \
            return;                                                                                                                                       \
        }                                                                                                                                                 \
        extern __shared__ float ys[];                                                                                                                     \
        fast_rq_body<MAXPT, false>(x, gamma, act_perm, act_sum, act_scale, cols, eps, norm, delta, ws, ys);                                               \
    }
FAST_RMS_QUANT_ENTRY(6)
FAST_RMS_QUANT_ENTRY(8)
FAST_RMS_QUANT_ENTRY(14)
FAST_RMS_QUANT_ENTRY(18)

#define FAST_RMS_QUANT_NAT_ENTRY(MAXPT)                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(1024) rms_quant_nat_i2s_fast_p##MAXPT(                                                                   \
        float* __restrict__ x, const float* __restrict__ gamma, int8_t* __restrict__ act, int* __restrict__ act_sum, float* __restrict__ act_scale,       \
        int cols, float eps, int norm, const int* __restrict__ delta, float ws) {                                                                         \
        extern __shared__ float ys[];                                                                                                                     \
        const size_t t = blockIdx.x;                                                                                                                      \
        const size_t stride = static_cast<size_t>((cols + 159) / 160) * 160;                                                                              \
        fast_rq_body<MAXPT, true>(x + t * cols, gamma, reinterpret_cast<uint2*>(act + t * stride), act_sum + t, act_scale + t, cols, eps, norm,           \
                                  delta ? delta + t * cols : nullptr, ws, ys);                                                                            \
    }
FAST_RMS_QUANT_NAT_ENTRY(12)
FAST_RMS_QUANT_NAT_ENTRY(16)
FAST_RMS_QUANT_NAT_ENTRY(28)
FAST_RMS_QUANT_NAT_ENTRY(36)
