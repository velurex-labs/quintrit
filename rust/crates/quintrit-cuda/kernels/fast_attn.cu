// Fast NVIDIA GPU attention kernels for `GpuMode::Fast` (Flash-Decoding split-KV in F32 with hardware `__expf`).
//
// Unlike `layer.cu`, these kernels do not reproduce the sequential F16 accumulator chain or `glibc_expf` bit for bit:
// - Decode (`fast_attn_partial_h*`, `fast_attn_combine_h*`): splits the attended positions across `splits` parallel blocks per query head,
//   maintains online softmax in F32 with `__expf`, and merges partial results in a second small kernel. Position-independent (reads `L = pos_dev[0] + 1`).
// - Batched prefill (`fast_attn_batch_h*`): one block of 256 threads per `(query_head, token)` walks positions `0..=pos_dev[tok]` across 8 warps
//   in parallel with online softmax in F32 and `__expf`, with no global workspace or arrival atomics.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int FAST_ATTN_WARPS = 8;
constexpr int FAST_ATTN_THREADS = FAST_ATTN_WARPS * 32;

template <int HD>
__device__ __forceinline__ void load_kv_vec(const __half* ptr, float* dst);

template <>
__device__ __forceinline__ void load_kv_vec<32>(const __half* ptr, float* dst) {
    dst[0] = __half2float(ptr[0]);
}

template <>
__device__ __forceinline__ void load_kv_vec<64>(const __half* ptr, float* dst) {
    const __half2 h = *reinterpret_cast<const __half2*>(ptr);
    const float2 f = __half22float2(h);
    dst[0] = f.x;
    dst[1] = f.y;
}

template <>
__device__ __forceinline__ void load_kv_vec<128>(const __half* ptr, float* dst) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 f = __half22float2(h[i]);
        dst[2 * i] = f.x;
        dst[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void load_kv_vec<256>(const __half* ptr, float* dst) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        dst[2 * i] = f.x;
        dst[2 * i + 1] = f.y;
    }
}

template <int HD>
__device__ __forceinline__ void load_smem_kv_vec(const __half* ptr, float* dst);

template <>
__device__ __forceinline__ void load_smem_kv_vec<32>(const __half* ptr, float* dst) {
    dst[0] = __half2float(ptr[0]);
}

template <>
__device__ __forceinline__ void load_smem_kv_vec<64>(const __half* ptr, float* dst) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(ptr));
    dst[0] = f.x;
    dst[1] = f.y;
}

template <>
__device__ __forceinline__ void load_smem_kv_vec<128>(const __half* ptr, float* dst) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 f = __half22float2(h[i]);
        dst[2 * i] = f.x;
        dst[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void load_smem_kv_vec<256>(const __half* ptr, float* dst) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        dst[2 * i] = f.x;
        dst[2 * i + 1] = f.y;
    }
}

template <int HD, int G>
__device__ __forceinline__ void fast_attn_warp_loop_gqa(
    const __half* __restrict__ Kh, const __half* __restrict__ Vh, const float* __restrict__ q_base, float scale,
    int t0, int t1, float* __restrict__ sm_m, float* __restrict__ sm_l, float* __restrict__ sm_acc) {
    constexpr int EPL = HD / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e0 = lane * EPL;
    float qf[G][EPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < EPL; ++i) qf[g][i] = q_base[(size_t)g * HD + e0 + i] * scale;
    }

    float m[G], l[G];
    float acc[G][EPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < EPL; ++i) acc[g][i] = 0.f;
    }

    for (int t = t0 + warp; t < t1; t += FAST_ATTN_WARPS) {
        float kf[EPL], vf[EPL];
        load_kv_vec<HD>(Kh + (size_t)t * HD + e0, kf);
        load_kv_vec<HD>(Vh + (size_t)t * HD + e0, vf);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < EPL; ++i) a = fmaf(qf[g][i], kf[i], a);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            const float mn = fmaxf(m[g], a);
            const float c = __expf(m[g] - mn), p = __expf(a - mn);
            l[g] = l[g] * c + p;
#pragma unroll
            for (int i = 0; i < EPL; ++i) acc[g][i] = fmaf(acc[g][i], c, p * vf[i]);
            m[g] = mn;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            sm_m[g * FAST_ATTN_WARPS + warp] = m[g];
            sm_l[g * FAST_ATTN_WARPS + warp] = l[g];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < EPL; ++i) sm_acc[(g * FAST_ATTN_WARPS + warp) * HD + e0 + i] = acc[g][i];
    }
}

template <int HD>
__device__ __forceinline__ void fast_attn_merge_warps(
    const float* __restrict__ sm_m, const float* __restrict__ sm_l, const float* __restrict__ sm_acc,
    float& out_val, float& out_M, float& out_ls) {
    const int i = threadIdx.x;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < FAST_ATTN_WARPS; ++w) M = fmaxf(M, sm_m[w]);
    float a = 0.f, ls = 0.f;
    if (M > -INFINITY) {
#pragma unroll
        for (int w = 0; w < FAST_ATTN_WARPS; ++w) {
            if (sm_m[w] > -INFINITY) {
                const float c = __expf(sm_m[w] - M);
                a = fmaf(c, sm_acc[w * HD + i], a);
                ls = fmaf(c, sm_l[w], ls);
            }
        }
    }
    out_val = a;
    out_M = M;
    out_ls = ls;
}

template <int HD, int G>
__device__ __forceinline__ void fast_attn_partial_body(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
    float* __restrict__ part, int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int splits, int sliding_window) {
    if constexpr (G == 1) {
        const int s = blockIdx.x, qh = blockIdx.y, kvh = qh / gqa;
        const int L = pos_dev[0] + 1;
        const int t_start = (sliding_window > 0 && L > sliding_window) ? (L - sliding_window) : 0;
        const int span = L - t_start;
        const int chunk = (span + splits - 1) / splits;
        const int t0 = t_start + s * chunk, t1 = min(L, t0 + chunk);
        float* dst = part + ((size_t)qh * splits + s) * (HD + 2);
        if (t0 >= t1) {
            if (threadIdx.x == 0) {
                dst[HD] = -INFINITY;
                dst[HD + 1] = 0.f;
            }
            return;
        }
        __shared__ float sm_m[FAST_ATTN_WARPS];
        __shared__ float sm_l[FAST_ATTN_WARPS];
        __shared__ float sm_acc[FAST_ATTN_WARPS * HD];
        const __half* Kh = K + (size_t)kvh * cache_len * HD;
        const __half* Vh = V + (size_t)kvh * cache_len * HD;
        fast_attn_warp_loop_gqa<HD, 1>(Kh, Vh, q + (size_t)qh * HD, scale, t0, t1, sm_m, sm_l, sm_acc);
        __syncthreads();
        if (threadIdx.x < HD) {
            float a, M, ls;
            fast_attn_merge_warps<HD>(sm_m, sm_l, sm_acc, a, M, ls);
            dst[threadIdx.x] = a;
            if (threadIdx.x == 0) {
                dst[HD] = M;
                dst[HD + 1] = ls;
            }
        }
        return;
    }

    const int s = blockIdx.x, kvh = blockIdx.y, grp = blockIdx.z;
    const int qh0 = kvh * gqa + grp * G;
    const int L = pos_dev[0] + 1;
    const int t_start = (sliding_window > 0 && L > sliding_window) ? (L - sliding_window) : 0;
    const int span = L - t_start;
    const int chunk = (span + splits - 1) / splits;
    const int t0 = t_start + s * chunk, t1 = min(L, t0 + chunk);
    if (t0 >= t1) {
        if (threadIdx.x < G) {
            float* dst = part + ((size_t)(qh0 + threadIdx.x) * splits + s) * (HD + 2);
            dst[HD] = -INFINITY;
            dst[HD + 1] = 0.f;
        }
        return;
    }

    extern __shared__ float smem[];
    float* sm_m = smem;
    float* sm_l = sm_m + G * FAST_ATTN_WARPS;
    float* sm_acc = sm_l + G * FAST_ATTN_WARPS;
    const __half* Kh = K + (size_t)kvh * cache_len * HD;
    const __half* Vh = V + (size_t)kvh * cache_len * HD;
    fast_attn_warp_loop_gqa<HD, G>(Kh, Vh, q + (size_t)qh0 * HD, scale, t0, t1, sm_m, sm_l, sm_acc);
    __syncthreads();

    if (threadIdx.x < HD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float a, M, ls;
            fast_attn_merge_warps<HD>(sm_m + g * FAST_ATTN_WARPS, sm_l + g * FAST_ATTN_WARPS, sm_acc + g * FAST_ATTN_WARPS * HD, a, M, ls);
            float* dst = part + ((size_t)(qh0 + g) * splits + s) * (HD + 2);
            dst[threadIdx.x] = a;
            if (threadIdx.x == 0) {
                dst[HD] = M;
                dst[HD + 1] = ls;
            }
        }
    }
}

template <int HD>
__device__ __forceinline__ void fast_attn_combine_body(const float* __restrict__ part, float* __restrict__ out, int splits) {
    const int qh = blockIdx.x, i = threadIdx.x;
    const float* base = part + (size_t)qh * splits * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[(size_t)s * (HD + 2) + HD]);
    float a = 0.f, ls = 0.f;
    if (M > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float* p = base + (size_t)s * (HD + 2);
            const float ms = p[HD];
            if (ms > -INFINITY) {
                const float c = __expf(ms - M);
                a = fmaf(c, p[i], a);
                ls = fmaf(c, p[HD + 1], ls);
            }
        }
    }
    out[(size_t)qh * HD + i] = ls > 0.f ? (a / ls) : 0.f;
}

template <int HD>
__device__ __forceinline__ void fast_attn_combine_q8_body(
    const float* __restrict__ part, int8_t* __restrict__ qs, float* __restrict__ d, int splits) {
    const int qh = blockIdx.x, i = threadIdx.x;
    const float* base = part + (size_t)qh * splits * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[(size_t)s * (HD + 2) + HD]);
    float a = 0.f, ls = 0.f;
    if (M > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float* p = base + (size_t)s * (HD + 2);
            const float ms = p[HD];
            if (ms > -INFINITY) {
                const float c = __expf(ms - M);
                a = fmaf(c, p[i], a);
                ls = fmaf(c, p[HD + 1], ls);
            }
        }
    }
    const float val = ls > 0.f ? (a / ls) : 0.f;
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const int lane = i & 31, blk = qh * (HD >> 5) + (i >> 5);
    if (lane == 0) d[blk] = __half2float(__float2half_rn(amax * (1.0f / 127.0f)));
    const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
    qs[(size_t)qh * HD + i] = static_cast<int8_t>(max(-128, min(127, __float2int_rn(val * id))));
}

template <int HD>
__device__ __forceinline__ void fast_attn_batch_body(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
    float* __restrict__ out, int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int q_heads, int sliding_window) {
    const int qh = blockIdx.x, tok = blockIdx.y, kvh = qh / gqa;
    const int L = pos_dev[tok] + 1;
    const int t_start = (sliding_window > 0 && L > sliding_window) ? (L - sliding_window) : 0;

    __shared__ float sm_m[FAST_ATTN_WARPS];
    __shared__ float sm_l[FAST_ATTN_WARPS];
    __shared__ float sm_acc[FAST_ATTN_WARPS * HD];
    const __half* Kh = K + (size_t)kvh * cache_len * HD;
    const __half* Vh = V + (size_t)kvh * cache_len * HD;
    const size_t q_off = ((size_t)tok * q_heads + qh) * HD;
    fast_attn_warp_loop_gqa<HD, 1>(Kh, Vh, q + q_off, scale, t_start, L, sm_m, sm_l, sm_acc);
    __syncthreads();

    if (threadIdx.x < HD) {
        float a, M, ls;
        fast_attn_merge_warps<HD>(sm_m, sm_l, sm_acc, a, M, ls);
        out[q_off + threadIdx.x] = ls > 0.f ? (a / ls) : 0.f;
    }
}

template <int HD, int G>
__device__ __forceinline__ void fast_attn_batch_tile_body(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q,
    float* __restrict__ out, int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int q_heads, int tokens, int sliding_window) {
    constexpr int EPL = HD / 32;
    constexpr int KV_TILE = (HD == 256) ? 16 : 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e0 = lane * EPL;
    const int tok = blockIdx.x * FAST_ATTN_WARPS + warp;
    const int kvh = (G == 1) ? (static_cast<int>(blockIdx.y) / gqa) : static_cast<int>(blockIdx.y);
    const int qh0 = (G == 1) ? static_cast<int>(blockIdx.y) : (kvh * gqa + static_cast<int>(blockIdx.z) * G);
    const int L_tok = tok < tokens ? (pos_dev[tok] + 1) : 0;
    const int S_tok = (tok < tokens && sliding_window > 0 && L_tok > sliding_window) ? (L_tok - sliding_window) : 0;

    __shared__ __align__(16) __half sm_k[KV_TILE * HD];
    __shared__ __align__(16) __half sm_v[KV_TILE * HD];
    __shared__ int sm_Lmax;
    __shared__ int sm_Tmin;
    if (threadIdx.x == 0) {
        sm_Lmax = 0;
        sm_Tmin = cache_len;
    }
    __syncthreads();
    if (lane == 0 && L_tok > 0) {
        atomicMax(&sm_Lmax, L_tok);
        atomicMin(&sm_Tmin, S_tok);
    }
    __syncthreads();
    const int L_max = sm_Lmax;
    const int T_min = sm_Tmin;
    if (L_max <= 0 || T_min >= L_max) return;

    float qf[G][EPL];
    float m[G], l[G], acc[G][EPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.f;
        const size_t q_off = tok < tokens ? ((size_t)tok * q_heads + qh0 + g) * HD + e0 : 0;
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            qf[g][i] = tok < tokens ? (q[q_off + i] * scale) : 0.f;
            acc[g][i] = 0.f;
        }
    }

    const __half* Kh = K + (size_t)kvh * cache_len * HD;
    const __half* Vh = V + (size_t)kvh * cache_len * HD;
    constexpr int VEC_HALVES = (HD == 32) ? 4 : 8;
    constexpr int VECS_PER_ROW = HD / VEC_HALVES;
    constexpr int TOTAL_VECS = KV_TILE * VECS_PER_ROW;

    for (int t0 = T_min; t0 < L_max; t0 += KV_TILE) {
        for (int idx = threadIdx.x; idx < TOTAL_VECS; idx += FAST_ATTN_THREADS) {
            const int r = idx / VECS_PER_ROW, c = (idx % VECS_PER_ROW) * VEC_HALVES;
            const int t = t0 + r;
            if (t < L_max) {
                if constexpr (VEC_HALVES == 8) {
                    *reinterpret_cast<uint4*>(sm_k + r * HD + c) = __ldg(reinterpret_cast<const uint4*>(Kh + (size_t)t * HD + c));
                    *reinterpret_cast<uint4*>(sm_v + r * HD + c) = __ldg(reinterpret_cast<const uint4*>(Vh + (size_t)t * HD + c));
                } else {
                    *reinterpret_cast<uint2*>(sm_k + r * HD + c) = __ldg(reinterpret_cast<const uint2*>(Kh + (size_t)t * HD + c));
                    *reinterpret_cast<uint2*>(sm_v + r * HD + c) = __ldg(reinterpret_cast<const uint2*>(Vh + (size_t)t * HD + c));
                }
            }
        }
        __syncthreads();
        const int dt_lo = max(0, S_tok - t0);
        const int rem = L_tok - t0;
        const int dt_hi = rem > 0 ? (rem < KV_TILE ? rem : KV_TILE) : 0;
        for (int dt = dt_lo; dt < dt_hi; ++dt) {
            float kf[EPL], vf[EPL];
            load_smem_kv_vec<HD>(sm_k + dt * HD + e0, kf);
            load_smem_kv_vec<HD>(sm_v + dt * HD + e0, vf);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < EPL; ++i) a = fmaf(qf[g][i], kf[i], a);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                const float mn = fmaxf(m[g], a);
                const float c = __expf(m[g] - mn), p = __expf(a - mn);
                l[g] = l[g] * c + p;
#pragma unroll
                for (int i = 0; i < EPL; ++i) acc[g][i] = fmaf(acc[g][i], c, p * vf[i]);
                m[g] = mn;
            }
        }
        __syncthreads();
    }

    if (tok < tokens) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float inv_l = l[g] > 0.f ? (1.f / l[g]) : 0.f;
            const size_t out_off = ((size_t)tok * q_heads + qh0 + g) * HD + e0;
#pragma unroll
            for (int i = 0; i < EPL; ++i) out[out_off + i] = acc[g][i] * inv_l;
        }
    }
}

#define FAST_ATTN_PARTIAL_G(HD, G)                                                                                                            \
    extern "C" __global__ void __launch_bounds__(FAST_ATTN_THREADS) fast_attn_partial_h##HD##_g##G(                                           \
        const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ part,                    \
        int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int splits, int sliding_window) {                                                   \
        fast_attn_partial_body<HD, G>(K, V, q, part, gqa, cache_len, scale, pos_dev, splits, sliding_window);                                                 \
    }

#define FAST_ATTN_ENTRY(HD)                                                                                                                   \
    FAST_ATTN_PARTIAL_G(HD, 1)                                                                                                                \
    FAST_ATTN_PARTIAL_G(HD, 2)                                                                                                                \
    FAST_ATTN_PARTIAL_G(HD, 3)                                                                                                                \
    FAST_ATTN_PARTIAL_G(HD, 4)                                                                                                                \
    extern "C" __global__ void __launch_bounds__(HD) fast_attn_combine_h##HD(                                                                 \
        const float* __restrict__ part, float* __restrict__ out, int splits) {                                                                \
        fast_attn_combine_body<HD>(part, out, splits);                                                                                        \
    }                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(HD) fast_attn_combine_q8_h##HD(                                                              \
        const float* __restrict__ part, int8_t* __restrict__ qs, float* __restrict__ d, int splits) {                                         \
        fast_attn_combine_q8_body<HD>(part, qs, d, splits);                                                                                   \
    }                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(FAST_ATTN_THREADS) fast_attn_batch_h##HD(                                                    \
        const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out,                     \
        int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int q_heads, int sliding_window) {                                                  \
        fast_attn_batch_body<HD>(K, V, q, out, gqa, cache_len, scale, pos_dev, q_heads, sliding_window);                                                      \
    }                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(FAST_ATTN_THREADS) fast_attn_batch_tile_h##HD(                                               \
        const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out,                     \
        int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int q_heads, int tokens, int sliding_window) {                                       \
        fast_attn_batch_tile_body<HD, 1>(K, V, q, out, gqa, cache_len, scale, pos_dev, q_heads, tokens, sliding_window);                                      \
    }

FAST_ATTN_ENTRY(32)
FAST_ATTN_ENTRY(64)
FAST_ATTN_ENTRY(128)
FAST_ATTN_ENTRY(256)

// Generic fast Flash-Decoding attention for any even head dimension 2 <= hd <= 256 not in {32, 64, 128, 256} (e.g. hd=100).
extern "C" __global__ void __launch_bounds__(FAST_ATTN_THREADS) fast_attn_partial_any(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ part,
    int gqa, int hd, int cache_len, float scale, const int* __restrict__ pos_dev, int splits, int sliding_window) {
    const int s = blockIdx.x, qh = blockIdx.y, kvh = qh / gqa;
    const int L = pos_dev[0] + 1;
    const int t_start = (sliding_window > 0 && L > sliding_window) ? (L - sliding_window) : 0;
    const int span = L - t_start;
    const int chunk = (span + splits - 1) / splits;
    const int t0 = t_start + s * chunk, t1 = min(t0 + chunk, L);
    float* dst = part + ((size_t)qh * splits + s) * (hd + 2);
    if (t0 >= t1) {
        if (threadIdx.x == 0) {
            dst[hd] = -INFINITY;
            dst[hd + 1] = 0.f;
        }
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sm_m[FAST_ATTN_WARPS];
    __shared__ float sm_l[FAST_ATTN_WARPS];
    __shared__ float sm_acc[FAST_ATTN_WARPS * 256];
    float qf[8];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        qf[i] = idx < hd ? (q[(size_t)qh * hd + idx] * scale) : 0.f;
        acc[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half* Kh = K + (size_t)kvh * cache_len * hd;
    const __half* Vh = V + (size_t)kvh * cache_len * hd;
    for (int t = t0 + warp; t < t1; t += FAST_ATTN_WARPS) {
        float a = 0.f;
        float vf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            if (idx < hd) {
                a = fmaf(qf[i], __half2float(Kh[(size_t)t * hd + idx]), a);
                vf[i] = __half2float(Vh[(size_t)t * hd + idx]);
            } else {
                vf[i] = 0.f;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        const float mn = fmaxf(m, a);
        const float c = __expf(m - mn), p = __expf(a - mn);
        l = l * c + p;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], c, p * vf[i]);
        m = mn;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        if (idx < hd) sm_acc[warp * hd + idx] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x < hd) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < FAST_ATTN_WARPS; ++w) M = fmaxf(M, sm_m[w]);
        float a = 0.f, ls = 0.f;
#pragma unroll
        for (int w = 0; w < FAST_ATTN_WARPS; ++w) {
            const float mw = sm_m[w];
            if (mw > -INFINITY) {
                const float c = __expf(mw - M);
                ls = fmaf(c, sm_l[w], ls);
                a = fmaf(c, sm_acc[w * hd + threadIdx.x], a);
            }
        }
        dst[threadIdx.x] = a;
        if (threadIdx.x == 0) {
            dst[hd] = M;
            dst[hd + 1] = ls;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) fast_attn_combine_any(
    const float* __restrict__ part, float* __restrict__ out, int hd, int splits) {
    const int qh = blockIdx.x, i = threadIdx.x;
    if (i >= hd) return;
    const float* base = part + (size_t)qh * splits * (hd + 2);
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[(size_t)s * (hd + 2) + hd]);
    float a = 0.f, ls = 0.f;
    if (M > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float* p = base + (size_t)s * (hd + 2);
            const float ms = p[hd];
            if (ms > -INFINITY) {
                const float c = __expf(ms - M);
                a = fmaf(c, p[i], a);
                ls = fmaf(c, p[hd + 1], ls);
            }
        }
    }
    out[(size_t)qh * hd + i] = ls > 0.f ? (a / ls) : 0.f;
}

extern "C" __global__ void __launch_bounds__(FAST_ATTN_THREADS) fast_attn_batch_any(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out,
    int gqa, int hd, int cache_len, float scale, const int* __restrict__ pos_dev, int q_heads, int sliding_window) {
    const int qh = blockIdx.x, tok = blockIdx.y, kvh = qh / gqa;
    const int L = pos_dev[tok] + 1;
    const int t_start = (sliding_window > 0 && L > sliding_window) ? (L - sliding_window) : 0;
    const size_t q_off = ((size_t)tok * q_heads + qh) * hd;
    if (t_start >= L) {
        if (threadIdx.x < hd) out[q_off + threadIdx.x] = 0.f;
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sm_m[FAST_ATTN_WARPS];
    __shared__ float sm_l[FAST_ATTN_WARPS];
    __shared__ float sm_acc[FAST_ATTN_WARPS * 256];
    float qf[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        qf[i] = idx < hd ? (q[q_off + idx] * scale) : 0.f;
        acc[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half* Kh = K + (size_t)kvh * cache_len * hd;
    const __half* Vh = V + (size_t)kvh * cache_len * hd;
    for (int t = t_start + warp; t < L; t += FAST_ATTN_WARPS) {
        float a = 0.f, vf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            if (idx < hd) {
                a = fmaf(qf[i], __half2float(Kh[(size_t)t * hd + idx]), a);
                vf[i] = __half2float(Vh[(size_t)t * hd + idx]);
            } else {
                vf[i] = 0.f;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        const float mn = fmaxf(m, a);
        const float c = __expf(m - mn), p = __expf(a - mn);
        l = l * c + p;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], c, p * vf[i]);
        m = mn;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        if (idx < hd) sm_acc[warp * hd + idx] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x < hd) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < FAST_ATTN_WARPS; ++w) M = fmaxf(M, sm_m[w]);
        float a = 0.f, ls = 0.f;
#pragma unroll
        for (int w = 0; w < FAST_ATTN_WARPS; ++w) {
            const float mw = sm_m[w];
            if (mw > -INFINITY) {
                const float c = __expf(mw - M);
                ls = fmaf(c, sm_l[w], ls);
                a = fmaf(c, sm_acc[w * hd + threadIdx.x], a);
            }
        }
        out[q_off + threadIdx.x] = ls > 0.f ? (a / ls) : 0.f;
    }
}
