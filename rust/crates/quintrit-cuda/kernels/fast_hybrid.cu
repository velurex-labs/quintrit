// Fast NVIDIA GPU kernels for `GpuMode::Fast` on Qwen3.5 hybrid (`Bonsai-2`) and Nemotron-H MoE decoders.
//
// Compared to `hybrid.cu` / `prefill_hybrid.cu` / `nemotron.cu` / `prefill_nemotron.cu`:
// - `fast_hadamard_q8_quant` / `fast_hadamard_blocks`: runs Walsh-Hadamard stages 0..4 in warp registers via `__shfl_xor_sync` (eliminating 5 shared-memory
//   roundtrips and barriers), and fuses `hadamard + Q8_0 quantize` directly into `qs`/`ad` for `Ternary` projections (eliminating intermediate tensor writes).
// - Uses hardware `__expf`, `__logf`, `rsqrtf`, F32 RMSNorm reductions, vectorized `float4`/`uint4` F32/BF16 GEMV/GEMM with multi-warp row reduction on small
//   outputs (`alpha`, `beta`, `router`), and shared-memory-cached `int2` `Q8_0` GEMV for the Nemotron-H output head.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float fast_softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Fast Walsh-Hadamard transform (+ optional fused Q8_0 quantization)
// ---------------------------------------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float load_had_elem(
    const float* __restrict__ x, const float* __restrict__ signs, int g, float scale, int perm_hd, int perm_nk, int perm_rep) {
    int src = g;
    if (perm_hd > 0) {
        const int m = g / perm_hd, e = g % perm_hd;
        const int k = m / perm_rep, r = m % perm_rep;
        src = perm_hd * (k + perm_nk * r) + e;
    }
    float v = x[src];
    if (signs) v *= signs[g];
    return v * scale;
}

__device__ __forceinline__ float warp_hadamard_32(float v, int lane) {
#pragma unroll
    for (int lg = 0; lg < 5; ++lg) {
        const int s = 1 << lg;
        const float p = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (p - v) : (v + p);
    }
    return v;
}

__device__ __forceinline__ void write_q8_elem(float v, int8_t* __restrict__ qs_row, float* __restrict__ ad_row, int g, int lane) {
    const float amax = warp_max_xor(fabsf(v));
    if (lane == 0) ad_row[g >> 5] = __half2float(__float2half_rn(amax * (1.0f / 127.0f)));
    const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    qs_row[g] = static_cast<int8_t>(max(-128, min(127, q)));
}

// One CUDA block per Hadamard block of each token: grid (n / block, tokens). `block` must be a power of two >= 32 and <= 8192.
// When `block <= 1024`, launched with `block` threads; otherwise launched with 1024 threads. Dynamic smem: `block * sizeof(float)` when `block > 32`.
template <bool FUSED_Q8>
__device__ __forceinline__ void fast_hadamard_body(
    const float* __restrict__ x, float* __restrict__ out, int8_t* __restrict__ qs, float* __restrict__ ad,
    const float* __restrict__ signs, int block, float scale, int perm_hd, int perm_nk, int perm_rep, int n, int qs_stride) {
    extern __shared__ float sh[];
    const size_t t = blockIdx.y;
    const int b = blockIdx.x;
    const int base = b * block;
    const float* xt = x + t * n;
    const int lane = threadIdx.x & 31;

    if (block == 32) {
        const int g = base + threadIdx.x;
        const float v = warp_hadamard_32(load_had_elem(xt, signs, g, scale, perm_hd, perm_nk, perm_rep), lane);
        if constexpr (FUSED_Q8) {
            write_q8_elem(v, qs + t * qs_stride, ad + t * (n >> 5), g, lane);
        } else {
            out[t * n + g] = v;
        }
        return;
    }

    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        const float v = warp_hadamard_32(load_had_elem(xt, signs, base + i, scale, perm_hd, perm_nk, perm_rep), lane);
        sh[i] = v;
    }
    __syncthreads();

    for (int lg = 5; (1 << lg) < block; ++lg) {
        const int len = 1 << lg;
        for (int p = threadIdx.x; p < (block >> 1); p += blockDim.x) {
            const int i0 = ((p >> lg) << (lg + 1)) | (p & (len - 1));
            const float u = sh[i0], w = sh[i0 + len];
            sh[i0] = u + w;
            sh[i0 + len] = u - w;
        }
        __syncthreads();
    }

    if constexpr (FUSED_Q8) {
        int8_t* qs_row = qs + t * qs_stride;
        float* ad_row = ad + t * (n >> 5);
        for (int i = threadIdx.x; i < block; i += blockDim.x) {
            write_q8_elem(sh[i], qs_row, ad_row, base + i, lane);
        }
    } else {
        float* out_row = out + t * n;
        for (int i = threadIdx.x; i < block; i += blockDim.x) out_row[base + i] = sh[i];
    }
}

extern "C" __global__ void __launch_bounds__(1024) fast_hadamard_blocks(
    const float* __restrict__ x, float* __restrict__ out, const float* __restrict__ signs,
    int block, float scale, int perm_hd, int perm_nk, int perm_rep, int n) {
    fast_hadamard_body<false>(x, out, nullptr, nullptr, signs, block, scale, perm_hd, perm_nk, perm_rep, n, n);
}

extern "C" __global__ void __launch_bounds__(1024) fast_hadamard_q8_quant(
    const float* __restrict__ x, int8_t* __restrict__ qs, float* __restrict__ ad, const float* __restrict__ signs,
    int block, float scale, int perm_hd, int perm_nk, int perm_rep, int n, int qs_stride) {
    fast_hadamard_body<true>(x, nullptr, qs, ad, signs, block, scale, perm_hd, perm_nk, perm_rep, n, qs_stride);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Fast F32 and BF16 projections (`cols` a multiple of 32)
// ---------------------------------------------------------------------------------------------------------------------------------------------

// 1 block (256 threads) per row for small row counts (`rows <= 256`, single token), vectorized `float4` loads.
extern "C" __global__ void __launch_bounds__(256) fast_gemv_f32_blk(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float4* wr = reinterpret_cast<const float4*>(w + (size_t)row * cols);
    const float4* xv = reinterpret_cast<const float4*>(x);
    const int n4 = cols >> 2;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = wr[i], b = xv[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    acc = warp_sum_xor(acc);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[k];
        out[row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(256) fast_gemv_f32_batch(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols, int out_stride) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const size_t t = blockIdx.y;
    const float4* wr = reinterpret_cast<const float4*>(w + (size_t)row * cols);
    const float4* xv = reinterpret_cast<const float4*>(x + t * cols);
    const int n4 = cols >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 a = wr[i], b = xv[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    const float sum = warp_sum_xor(acc);
    if (lane == 0) out[t * out_stride + row] = sum;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }

__device__ __forceinline__ float dot_bf16_u4(uint4 wraw, const float4* xv, int i) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&wraw);
    const float4 x0 = xv[2 * i], x1 = xv[2 * i + 1];
    float acc = bf16_to_f32(h[0]) * x0.x;
    acc = fmaf(bf16_to_f32(h[1]), x0.y, acc);
    acc = fmaf(bf16_to_f32(h[2]), x0.z, acc);
    acc = fmaf(bf16_to_f32(h[3]), x0.w, acc);
    acc = fmaf(bf16_to_f32(h[4]), x1.x, acc);
    acc = fmaf(bf16_to_f32(h[5]), x1.y, acc);
    acc = fmaf(bf16_to_f32(h[6]), x1.z, acc);
    acc = fmaf(bf16_to_f32(h[7]), x1.w, acc);
    return acc;
}

extern "C" __global__ void __launch_bounds__(256) fast_gemv_bf16_blk(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * cols);
    const float4* xv = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) acc += dot_bf16_u4(wr[i], xv, i);
    acc = warp_sum_xor(acc);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[k];
        out[row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(256) fast_gemv_bf16_batch(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols, int out_stride) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const size_t t = blockIdx.y;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * cols);
    const float4* xv = reinterpret_cast<const float4*>(x + t * cols);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) acc += dot_bf16_u4(wr[i], xv, i);
    const float sum = warp_sum_xor(acc);
    if (lane == 0) out[t * out_stride + row] = sum;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Fast Q8_0 GEMV (caches quantized input `qs` and scales `ad` in dynamic shared memory)
// ---------------------------------------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) fast_gemv_q8(
    const int8_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ qs,
    const float* __restrict__ ad, float* __restrict__ out, int rows, int cols) {
    extern __shared__ __align__(16) unsigned char sm_raw[];
    int* sm_qs = reinterpret_cast<int*>(sm_raw);
    const int nb = cols >> 5;
    float* sm_ad = reinterpret_cast<float*>(sm_raw + cols);
    const int n_qs4 = cols >> 4;
    const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
    uint4* sm_qs4 = reinterpret_cast<uint4*>(sm_raw);
    for (int i = threadIdx.x; i < n_qs4; i += blockDim.x) sm_qs4[i] = qs4[i];
    if ((cols & 15) != 0) {
        const int tail = n_qs4 * 4;
        const int* qs1 = reinterpret_cast<const int*>(qs);
        for (int i = tail + threadIdx.x; i < (cols >> 2); i += blockDim.x) sm_qs[i] = qs1[i];
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) sm_ad[i] = ad[i];
    __syncthreads();

    // 16 threads per row (2 rows per warp, 16 rows per block): 4 threads per 32-weight Q8_0 block (8 bytes = int2 per thread -> 2 __dp4a).
    const int lane = threadIdx.x & 31, r_in_warp = lane >> 4, k = lane & 15;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2 + r_in_warp;
    if (row >= rows) return;
    const int grp = k >> 2, q4 = k & 3;
    const int8_t* wr = w + (size_t)row * cols;
    const __half* sc = wsc + (size_t)row * nb;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + grp;
        if (b < nb) {
            const int2 ww = __ldg(reinterpret_cast<const int2*>(wr + b * 32 + q4 * 8));
            const int qs_off = b * 8 + q4 * 2;
            const int d = __dp4a(ww.x, sm_qs[qs_off], __dp4a(ww.y, sm_qs[qs_off + 1], 0));
            const float dd = __half2float(__ldg(sc + b)) * sm_ad[b];
            acc = fmaf(dd, __int2float_rn(d), acc);
        }
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 8, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 16);
    if (k == 0) out[row] = acc;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Fast Gated DeltaNet & Attention Gate kernels (hybrid.cu / prefill_hybrid.cu)
// ---------------------------------------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) fast_gdn_gates_batch(
    const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw, const float* __restrict__ dt_bias,
    const float* __restrict__ a, float* __restrict__ beta, float* __restrict__ gate, int nv, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i % nv;
    beta[i] = fast_sigmoid(beta_raw[i]);
    gate[i] = fast_softplus(alpha_raw[i] + dt_bias[h]) * a[h];
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_conv(
    const float* __restrict__ a, float* __restrict__ conv_state, const float* __restrict__ w, float* __restrict__ out,
    const int* __restrict__ pos_dev, int ch, int kernel) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int km1 = kernel - 1;
    const bool fresh = pos_dev[0] == 0;
    float* st = conv_state + (size_t)c * km1;
    const float input = a[c];
    float prev[8];
    for (int i = 0; i < km1; ++i) prev[i] = fresh ? 0.0f : st[i];
    float sum = 0.0f;
    for (int i = 0; i < kernel; ++i) sum = fmaf(i < km1 ? prev[i] : input, w[(size_t)c * kernel + i], sum);
    out[c] = fast_silu(sum);
    for (int i = 0; i + 1 < km1; ++i) st[i] = prev[i + 1];
    st[km1 - 1] = input;
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_conv_batch(
    const float* __restrict__ a, float* __restrict__ conv_state, const float* __restrict__ w,
    float* __restrict__ out, int ch, int kernel, int tokens, int start) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int km1 = kernel - 1;
    float* st = conv_state + (size_t)c * km1;
    float win[8], wc[8];
    for (int i = 0; i < km1; ++i) win[i] = start ? 0.0f : st[i];
    for (int i = 0; i < kernel; ++i) wc[i] = w[(size_t)c * kernel + i];
    float input = a[c];
    for (int t = 0; t < tokens; ++t) {
        const float next = t + 1 < tokens ? a[(size_t)(t + 1) * ch + c] : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < kernel; ++i) sum = fmaf(i < km1 ? win[i] : input, wc[i], sum);
        out[(size_t)t * ch + c] = fast_silu(sum);
        for (int i = 0; i + 1 < km1; ++i) win[i] = win[i + 1];
        win[km1 - 1] = input;
        input = next;
    }
    for (int i = 0; i < km1; ++i) st[i] = win[i];
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_l2_batch(
    float* __restrict__ x, int hd, float eps_l2, float inv_sqrt, int ch) {
    __shared__ float red[8];
    __shared__ float s_scale;
    float* row = x + static_cast<size_t>(blockIdx.y) * ch + (size_t)blockIdx.x * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = row[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(hd) + eps_l2) * inv_sqrt;
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) row[i] *= scale;
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_recur(
    float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ beta,
    const float* __restrict__ gate, float* __restrict__ out, const int* __restrict__ pos_dev, int nk, int nv, int hd, float scale) {
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int h = warp / hd, j = warp % hd;
    if (h >= nv) return;
    const int key_dim = nk * hd;
    const int kh = h % nk;
    const float* q = conv + kh * hd;
    const float* k = conv + key_dim + kh * hd;
    const float vj = conv[2 * key_dim + h * hd + j];
    float* st = state + ((size_t)h * hd + j) * hd;
    const bool fresh = pos_dev[0] == 0;
    const float decay = __expf(gate[h]);
    const int chunks = hd / 32;
    float s[8];
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < chunks) {
            s[c] = (fresh ? 0.0f : st[32 * c + lane]) * decay;
            acc = fmaf(s[c], k[32 * c + lane], acc);
        }
    }
    const float sum = warp_sum_xor(acc);
    const float delta = (vj - sum) * beta[h];
    float acc2 = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < chunks) {
            s[c] = fmaf(k[32 * c + lane], delta, s[c]);
            acc2 = fmaf(s[c], q[32 * c + lane], acc2);
            st[32 * c + lane] = s[c];
        }
    }
    const float o = warp_sum_xor(acc2);
    if (lane == 0) out[h * hd + j] = o * scale;
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_recur_batch(
    float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ beta,
    const float* __restrict__ gate, float* __restrict__ out, int nk, int nv, int hd, float scale, int ch, int tokens, int start) {
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int h = warp / hd, j = warp % hd;
    if (h >= nv) return;
    const int key_dim = nk * hd;
    const int kh = h % nk;
    float* st = state + ((size_t)h * hd + j) * hd;
    const int chunks = hd / 32;
    float s[8], qv[8], kv[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) s[c] = c < chunks && !start ? st[32 * c + lane] : 0.0f;
    const float* cur = conv;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        qv[c] = c < chunks ? cur[kh * hd + 32 * c + lane] : 0.0f;
        kv[c] = c < chunks ? cur[key_dim + kh * hd + 32 * c + lane] : 0.0f;
    }
    float vj = cur[2 * key_dim + h * hd + j], bt = beta[h], gt = gate[h];
    for (int t = 0; t < tokens; ++t) {
        float qn[8], kn[8], vn = 0.0f, bn = 0.0f, gn = 0.0f;
        const bool more = t + 1 < tokens;
        if (more) {
            const float* nx = conv + (size_t)(t + 1) * ch;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                qn[c] = c < chunks ? nx[kh * hd + 32 * c + lane] : 0.0f;
                kn[c] = c < chunks ? nx[key_dim + kh * hd + 32 * c + lane] : 0.0f;
            }
            vn = nx[2 * key_dim + h * hd + j];
            bn = beta[(size_t)(t + 1) * nv + h];
            gn = gate[(size_t)(t + 1) * nv + h];
        }
        const float decay = __expf(gt);
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < chunks) {
                s[c] *= decay;
                acc = fmaf(s[c], kv[c], acc);
            }
        }
        const float sum = warp_sum_xor(acc);
        const float delta = (vj - sum) * bt;
        float acc2 = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < chunks) {
                s[c] = fmaf(kv[c], delta, s[c]);
                acc2 = fmaf(s[c], qv[c], acc2);
            }
        }
        const float o = warp_sum_xor(acc2);
        if (lane == 0) out[(size_t)t * nv * hd + h * hd + j] = o * scale;
        if (more) {
#pragma unroll
            for (int c = 0; c < 8; ++c) qv[c] = qn[c], kv[c] = kn[c];
            vj = vn, bt = bn, gt = gn;
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c)
        if (c < chunks) st[32 * c + lane] = s[c];
}

extern "C" __global__ void __launch_bounds__(256) fast_gdn_out_norm_batch(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ z,
    float* __restrict__ out, int hd, float eps, int n) {
    __shared__ float red[8];
    __shared__ float s_scale;
    const size_t base = static_cast<size_t>(blockIdx.y) * n + (size_t)blockIdx.x * hd;
    const float* row = x + base;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = row[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(hd) + eps);
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const size_t at = base + i;
        out[at] = (row[i] * scale) * w[i] * fast_silu(z[at]);
    }
}

extern "C" __global__ void __launch_bounds__(256) fast_attn_gate_batch(
    float* __restrict__ att, const float* __restrict__ joint, int hd, int n, int tokens) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)tokens * n;
    if (idx >= total) return;
    const size_t t = idx / n;
    const int i = static_cast<int>(idx - t * n);
    const int h = i / hd, e = i - h * hd;
    att[idx] *= fast_sigmoid(joint[t * 2 * n + 2 * h * hd + hd + e]);
}

extern "C" __global__ void __launch_bounds__(256) fast_rms_norm_joint_batch(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int cols, float eps, int x_stride, int out_stride) {
    const float* xr = x + (size_t)blockIdx.y * x_stride + (size_t)blockIdx.x * 2 * cols;
    float* orow = out + (size_t)blockIdx.y * out_stride + (size_t)blockIdx.x * cols;
    __shared__ float red[8];
    __shared__ float s_scale;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = (xr[i] * scale) * w[i];
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Fast Nemotron-H Mamba-2 & Norm kernels
// ---------------------------------------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) fast_mamba_conv(
    const float* __restrict__ a, int a_off, float* __restrict__ conv_state, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out, const int* __restrict__ pos_dev, int ch, int kernel) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int km1 = kernel - 1;
    const bool fresh = pos_dev[0] == 0;
    float* st = conv_state + (size_t)c * km1;
    const float input = a[a_off + c];
    float prev[8];
    for (int i = 0; i < km1; ++i) prev[i] = fresh ? 0.0f : st[i];
    float sum = 0.0f;
    for (int i = 0; i < kernel; ++i) sum = fmaf(i < km1 ? prev[i] : input, w[(size_t)c * kernel + i], sum);
    out[c] = fast_silu(sum + bias[c]);
    for (int i = 0; i + 1 < km1; ++i) st[i] = prev[i + 1];
    st[km1 - 1] = input;
}

extern "C" __global__ void __launch_bounds__(256) fast_mamba_conv_batch(
    const float* __restrict__ a, int a_off, int a_stride, float* __restrict__ conv_state,
    const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out, int ch, int kernel, int tokens, int start) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int km1 = kernel - 1;
    float* st = conv_state + (size_t)c * km1;
    float win[8], wc[8];
    for (int i = 0; i < km1; ++i) win[i] = start ? 0.0f : st[i];
    for (int i = 0; i < kernel; ++i) wc[i] = w[(size_t)c * kernel + i];
    const float bc = bias[c];
    float input = a[a_off + c];
    for (int t = 0; t < tokens; ++t) {
        const float next = t + 1 < tokens ? a[(size_t)(t + 1) * a_stride + a_off + c] : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < kernel; ++i) sum = fmaf(i < km1 ? win[i] : input, wc[i], sum);
        out[(size_t)t * ch + c] = fast_silu(sum + bc);
        for (int i = 0; i + 1 < km1; ++i) win[i] = win[i + 1];
        win[km1 - 1] = input;
        input = next;
    }
    for (int i = 0; i < km1; ++i) st[i] = win[i];
}

extern "C" __global__ void __launch_bounds__(256) fast_mamba_dt_batch(
    const float* __restrict__ a, int dt_off, int a_stride, const float* __restrict__ dt_bias,
    const float* __restrict__ a_param, float* __restrict__ sp_out, float* __restrict__ da_out, int nh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / nh, h = i - t * nh;
    const float sp = fast_softplus(a[(size_t)t * a_stride + dt_off + h] + dt_bias[h]);
    sp_out[i] = sp;
    da_out[i] = __expf(sp * a_param[h]);
}

extern "C" __global__ void __launch_bounds__(256) fast_mamba_scan(
    float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ dt,
    const float* __restrict__ dt_bias, const float* __restrict__ a_param, const float* __restrict__ d_param,
    float* __restrict__ y, const int* __restrict__ pos_dev, int d_inner, int d_state, int n_group, int n_head) {
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int hd = d_inner / n_head;
    const int h = warp / hd;
    if (h >= n_head) return;
    const int ii = warp;
    const float* bm = conv + d_inner;
    const float* cm = conv + d_inner + n_group * d_state;
    const int g = h / (n_head / n_group);
    const float* b = bm + g * d_state;
    const float* c = cm + g * d_state;
    const float sp = fast_softplus(dt[h] + dt_bias[h]);
    const float da = __expf(sp * a_param[h]);
    const float x = conv[ii];
    const float x_dt = x * sp;
    float* st = state + (size_t)ii * d_state;
    const bool fresh = pos_dev[0] == 0;
    const int chunks = d_state / 32;
    float acc = 0.0f;
    float s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < chunks) {
            const float e = fresh ? 0.0f : st[32 * k + lane];
            s[k] = fmaf(b[32 * k + lane], x_dt, e * da);
            st[32 * k + lane] = s[k];
            acc = fmaf(s[k], c[32 * k + lane], acc);
        }
    }
    const float sum = warp_sum_xor(acc);
    if (lane == 0) y[ii] = fmaf(x, d_param[h], sum);
}

template <int K, int C>
__device__ __forceinline__ void fast_mamba_scan_batch_body(
    float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ sp_all,
    const float* __restrict__ da_all, const float* __restrict__ d_param, float* __restrict__ y,
    int d_inner, int d_state, int n_group, int n_head, int tokens, int start) {
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int ii0 = warp * K;
    if (ii0 >= d_inner) return;
    const int hd = d_inner / n_head;
    const int h = ii0 / hd;
    const int ch = d_inner + 2 * n_group * d_state;
    const int g = h / (n_head / n_group);
    const int b_off = d_inner + g * d_state, c_off = d_inner + n_group * d_state + g * d_state;
    const int chunks = d_state / 32;
    const float dp = d_param[h];
    float* st = state + (size_t)ii0 * d_state;
    float s[K][C], b[C], c[C], x[K];
#pragma unroll
    for (int q = 0; q < K; ++q) {
#pragma unroll
        for (int k = 0; k < C; ++k) s[q][k] = k < chunks && !start ? st[(size_t)q * d_state + 32 * k + lane] : 0.0f;
        x[q] = conv[ii0 + q];
    }
#pragma unroll
    for (int k = 0; k < C; ++k) {
        b[k] = k < chunks ? conv[b_off + 32 * k + lane] : 0.0f;
        c[k] = k < chunks ? conv[c_off + 32 * k + lane] : 0.0f;
    }
    float sp = sp_all[h], da = da_all[h];
    for (int t = 0; t < tokens; ++t) {
        float bn[C], cn[C], xn[K];
        float spn = 0.0f, dan = 0.0f;
        const bool more = t + 1 < tokens;
        if (more) {
            const float* nx = conv + (size_t)(t + 1) * ch;
#pragma unroll
            for (int k = 0; k < C; ++k) {
                bn[k] = k < chunks ? nx[b_off + 32 * k + lane] : 0.0f;
                cn[k] = k < chunks ? nx[c_off + 32 * k + lane] : 0.0f;
            }
#pragma unroll
            for (int q = 0; q < K; ++q) xn[q] = nx[ii0 + q];
            spn = sp_all[(size_t)(t + 1) * n_head + h];
            dan = da_all[(size_t)(t + 1) * n_head + h];
        }
#pragma unroll
        for (int q = 0; q < K; ++q) {
            const float x_dt = x[q] * sp;
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < C; ++k) {
                if (k < chunks) {
                    s[q][k] = fmaf(b[k], x_dt, s[q][k] * da);
                    acc = fmaf(s[q][k], c[k], acc);
                }
            }
            const float sum = warp_sum_xor(acc);
            if (lane == 0) y[(size_t)t * d_inner + ii0 + q] = fmaf(x[q], dp, sum);
        }
        if (more) {
#pragma unroll
            for (int k = 0; k < C; ++k) b[k] = bn[k], c[k] = cn[k];
#pragma unroll
            for (int q = 0; q < K; ++q) x[q] = xn[q];
            sp = spn, da = dan;
        }
    }
#pragma unroll
    for (int q = 0; q < K; ++q) {
#pragma unroll
        for (int k = 0; k < C; ++k)
            if (k < chunks) st[(size_t)q * d_state + 32 * k + lane] = s[q][k];
    }
}

#define FAST_MAMBA_SCAN_ENTRY(K, C)                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) fast_mamba_scan_batch_k##K##_c##C(                                                                  \
        float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ sp, const float* __restrict__ da,                            \
        const float* __restrict__ d_param, float* __restrict__ y, int d_inner, int d_state, int n_group, int n_head, int tokens, int start) {             \
        fast_mamba_scan_batch_body<K, C>(state, conv, sp, da, d_param, y, d_inner, d_state, n_group, n_head, tokens, start);                              \
    }
FAST_MAMBA_SCAN_ENTRY(1, 4)
FAST_MAMBA_SCAN_ENTRY(2, 4)
FAST_MAMBA_SCAN_ENTRY(4, 4)
FAST_MAMBA_SCAN_ENTRY(1, 8)
FAST_MAMBA_SCAN_ENTRY(2, 8)
FAST_MAMBA_SCAN_ENTRY(4, 8)

extern "C" __global__ void __launch_bounds__(256) fast_rms_norm_groups_batch(
    float* __restrict__ x, const float* __restrict__ w_all, int cols, float eps, int token_stride) {
    float* row = x + (size_t)blockIdx.y * token_stride + (size_t)blockIdx.x * cols;
    const float* w = w_all + (size_t)blockIdx.x * cols;
    __shared__ float red[8];
    __shared__ float s_scale;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = row[i];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) t += red[k];
        s_scale = rsqrtf(t / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= scale * w[i];
}
