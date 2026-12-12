// Fast INT8 Tensor-Core GEMM for block-scaled (`Q2_0`) batched prefill (`GpuMode::Fast`).
//
// Reads `BlockScaledMatrix` weights directly (grouped by 4 blocks per row, F16 scales per 64 weights) and natural row-major `Q8_0` activations
// (`q8_quant_nat_batch`: codes `[T][act_stride]` + scales `[T][nb32]`). Each `k = 32` plane `s = 5*b + p` is executed via `mma.sync.m16n8k32`
// directly on signed trits `{-1, 0, +1}` into a zeroed `int[4]` tile and accumulated immediately into `float[4]` with `w_scale * a_scale` via `fmaf`.
#include "q2_words.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int Q2_TC_STAGE_BLOCKS = 2;
constexpr int Q2_TC_ACT_STRIDE = Q2_TC_STAGE_BLOCKS * 160 + 16;
constexpr int Q2_TC_TABLE_BYTES = 256 * static_cast<int>(sizeof(uint32_t));

__device__ __forceinline__ void q2_mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void q2_load_b(const unsigned char* row, uint32_t& b0, uint32_t& b1) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a));
}

__device__ __forceinline__ void q2_cp_async16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void q2_cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void q2_cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void q2_decode_word(uint32_t w, const uint32_t* __restrict__ tab, uint32_t (&pl)[5]) {
    const uint32_t b0 = w & 0xffu, b1 = (w >> 8) & 0xffu, b2 = (w >> 16) & 0xffu, b3 = w >> 24;
    const uint32_t e0 = tab[b0], e1 = tab[b1], e2 = tab[b2], e3 = tab[b3];
    const uint32_t t0 = __byte_perm(e0, e1, 0x5140), t1 = __byte_perm(e0, e1, 0x7362);
    const uint32_t t2 = __byte_perm(e2, e3, 0x5140), t3 = __byte_perm(e2, e3, 0x7362);
    pl[0] = __byte_perm(t0, t2, 0x5410);
    pl[1] = __byte_perm(t0, t2, 0x7632);
    pl[2] = __byte_perm(t1, t3, 0x5410);
    pl[3] = __byte_perm(t1, t3, 0x7632);
    pl[4] = __vsub4(((b0 * 781u) >> 16) | (((b1 * 781u) >> 16) << 8) | (((b2 * 781u) >> 16) << 16) | (((b3 * 781u) >> 16) << 24), 0x01010101u);
}

// Quantize `tokens` rows of `cols` floats into natural row-major `qs` (`[tokens][blocks_per_row * 160]`, padding untouched because `gemm_q2_tc`
// skips planes `s >= nb32`) and `ad` (`[tokens][nb32]`). One warp per 32-value block.
extern "C" __global__ void __launch_bounds__(256) q8_quant_nat_batch(
    const float* __restrict__ x, int8_t* __restrict__ qs, float* __restrict__ ad, int tokens, int cols) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb32 = cols >> 5;
    const int total_blocks = tokens * nb32;
    if (blk >= total_blocks) return;

    const int tok = blk / nb32, b = blk - tok * nb32;
    const int blocks_per_row = (cols + 159) / 160;
    const int act_stride = blocks_per_row * 160;
    const float v = x[(size_t)tok * cols + b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) ad[(size_t)tok * nb32 + b] = __half2float(__float2half_rn(amax / 127.0f));
    const float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    qs[(size_t)tok * act_stride + b * 32 + lane] = static_cast<int8_t>(max(-128, min(127, q)));
}

struct Q2TcDenseTile {
    int tok0, tokens;
    __device__ __forceinline__ int act_row(int slot) const { return min(tok0 + slot, tokens - 1); }
    __device__ __forceinline__ bool live(int slot) const { return tok0 + slot < tokens; }
    __device__ __forceinline__ int out(int slot) const { return tok0 + slot; }
};

struct Q2TcExpertTile {
    const int* entry;
    const int* act_idx;
    int count;
    __device__ __forceinline__ int act_row(int slot) const { return act_idx[slot]; }
    __device__ __forceinline__ bool live(int slot) const { return slot < count; }
    __device__ __forceinline__ int out(int slot) const { return entry[slot]; }
};

template <int WARPS, int NT, typename Tile>
__device__ __forceinline__ void gemm_q2_tc_body(
    const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ act, const float* __restrict__ ad,
    float* __restrict__ out, int rows, int cols, int words_per_row, int out_off, int out_stride, Tile tile) {
    constexpr int BN = 8 * NT;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem_raw);
    unsigned char* act_s = smem_raw + Q2_TC_TABLE_BYTES;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * WARPS + warp) * 16;
    const int blocks_per_row = (cols + 159) / 160, nb32 = cols >> 5, sb = cols >> 6;
    const int full_groups = blocks_per_row >> 2, tail = blocks_per_row & 3;
    const int act_stride = blocks_per_row * 160;
    const uint32_t* wa = w + (size_t)(row0 + g) * words_per_row;
    const uint32_t* wb = w + (size_t)(row0 + g + 8) * words_per_row;
    const __half* sca = wsc + (size_t)(row0 + g) * sb;
    const __half* scb = wsc + (size_t)(row0 + g + 8) * sb;

    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word_q2(i);

    const int stages = (blocks_per_row + Q2_TC_STAGE_BLOCKS - 1) / Q2_TC_STAGE_BLOCKS;
    auto issue = [&](int st, int buf) {
        for (int c = threadIdx.x; c < BN * 10 * Q2_TC_STAGE_BLOCKS; c += WARPS * 32) {
            const int r = c / (10 * Q2_TC_STAGE_BLOCKS), q = c - 10 * Q2_TC_STAGE_BLOCKS * r;
            if (st * Q2_TC_STAGE_BLOCKS + q / 10 >= blocks_per_row) continue;
            const int tk = tile.act_row(r);
            q2_cp_async16(act_s + (size_t)buf * BN * Q2_TC_ACT_STRIDE + r * Q2_TC_ACT_STRIDE + q * 16,
                          act + (size_t)tk * act_stride + (size_t)st * Q2_TC_STAGE_BLOCKS * 160 + q * 16);
        }
        q2_cp_async_commit();
    };

    auto fetch_word = [&](const uint32_t* wr, int kb, int j) -> uint32_t {
        const int grp = kb >> 2, u = kb & 3;
        if (grp < full_groups) return __ldg(wr + grp * 32 + 4 * j + u);
        return u < tail ? __ldg(wr + grp * 32 + tail * j + u) : 0u;
    };

    auto fetch = [&](int st, uint32_t (&dst)[Q2_TC_STAGE_BLOCKS][4]) {
#pragma unroll
        for (int k = 0; k < Q2_TC_STAGE_BLOCKS; ++k) {
            const int kb = st * Q2_TC_STAGE_BLOCKS + k;
            if (kb < blocks_per_row) {
                dst[k][0] = fetch_word(wa, kb, t);
                dst[k][1] = fetch_word(wa, kb, 4 + t);
                dst[k][2] = fetch_word(wb, kb, t);
                dst[k][3] = fetch_word(wb, kb, 4 + t);
            } else {
                dst[k][0] = 0u;
                dst[k][1] = 0u;
                dst[k][2] = 0u;
                dst[k][3] = 0u;
            }
        }
    };

    float facc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) facc[n][e] = 0.f;
    }

    uint32_t cur[Q2_TC_STAGE_BLOCKS][4], nxt[Q2_TC_STAGE_BLOCKS][4];
    issue(0, 0);
    fetch(0, cur);
    __syncthreads();

    for (int st = 0; st < stages; ++st) {
        const bool more = st + 1 < stages;
        if (more) {
            issue(st + 1, (st + 1) & 1);
            fetch(st + 1, nxt);
            q2_cp_async_wait<1>();
        } else {
            q2_cp_async_wait<0>();
        }
        __syncthreads();
        const unsigned char* ab = act_s + (size_t)(st & 1) * BN * Q2_TC_ACT_STRIDE;
#pragma unroll
        for (int k = 0; k < Q2_TC_STAGE_BLOCKS; ++k) {
            const int kb = st * Q2_TC_STAGE_BLOCKS + k;
            if (kb >= blocks_per_row) break;
            uint32_t pa_lo[5], pb_lo[5], pa_hi[5], pb_hi[5];
            q2_decode_word(cur[k][0], tab, pa_lo);
            q2_decode_word(cur[k][1], tab, pa_hi);
            q2_decode_word(cur[k][2], tab, pb_lo);
            q2_decode_word(cur[k][3], tab, pb_hi);
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                const int s = 5 * kb + p;
                if (s >= nb32) break;
                const float wsa = __half2float(__ldg(sca + (s >> 1)));
                const float wsb = __half2float(__ldg(scb + (s >> 1)));
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0, b1;
                    q2_load_b(ab + (n * 8 + (lane & 7)) * Q2_TC_ACT_STRIDE + k * 160 + p * 32 + ((lane >> 3) & 1) * 16, b0, b1);
                    int c[4] = {0, 0, 0, 0};
                    q2_mma_s8(c, pa_lo[p], pb_lo[p], pa_hi[p], pb_hi[p], b0, b1);
                    const int tok_e = tile.act_row(n * 8 + 2 * t);
                    const int tok_o = tile.act_row(n * 8 + 2 * t + 1);
                    const float as0 = __ldg(ad + (size_t)tok_e * nb32 + s);
                    const float as1 = __ldg(ad + (size_t)tok_o * nb32 + s);
                    facc[n][0] = fmaf(wsa * as0, static_cast<float>(c[0]), facc[n][0]);
                    facc[n][1] = fmaf(wsa * as1, static_cast<float>(c[1]), facc[n][1]);
                    facc[n][2] = fmaf(wsb * as0, static_cast<float>(c[2]), facc[n][2]);
                    facc[n][3] = fmaf(wsb * as1, static_cast<float>(c[3]), facc[n][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < Q2_TC_STAGE_BLOCKS; ++k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) cur[k][i] = nxt[k][i];
        }
    }

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = row0 + g + (e >> 1) * 8, slot = n * 8 + 2 * t + (e & 1);
            if (row < rows && tile.live(slot)) out[out_off + (size_t)tile.out(slot) * out_stride + row] = facc[n][e];
        }
    }
}

#define Q2_TC_ENTRY(WARPS, NT)                                                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) gemm_q2_tc_w##WARPS##_n##NT(                                                   \
        const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ act, const float* __restrict__ ad,       \
        float* __restrict__ out, int rows, int cols, int tokens, int out_off, int out_stride) {                                             \
        const int blocks_per_row = (cols + 159) / 160;                                                                                      \
        const int words_per_row = ((blocks_per_row + 3) >> 2) * 32;                                                                         \
        gemm_q2_tc_body<WARPS, NT>(w, wsc, act, ad, out, rows, cols, words_per_row, out_off, out_stride,                                    \
                                   Q2TcDenseTile{static_cast<int>(blockIdx.y) * 8 * NT, tokens});                                           \
    }

Q2_TC_ENTRY(1, 2)
Q2_TC_ENTRY(1, 4)
Q2_TC_ENTRY(4, 2)
Q2_TC_ENTRY(4, 4)
Q2_TC_ENTRY(4, 8)
Q2_TC_ENTRY(8, 2)
Q2_TC_ENTRY(8, 4)
Q2_TC_ENTRY(8, 8)

#define Q2_TC_EXPERTS_ENTRY(WARPS)                                                                                                          \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) gemm_q2_tc_experts_w##WARPS(                                                   \
        const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const int8_t* __restrict__ act, const float* __restrict__ ad,       \
        float* __restrict__ out, const int* __restrict__ tiles, const int* __restrict__ entries, int rows, int cols, int act_div,           \
        int out_stride) {                                                                                                                   \
        if (static_cast<int>(blockIdx.y) >= tiles[0]) return;                                                                               \
        const int* tl = tiles + 4 + 4 * blockIdx.y;                                                                                         \
        const int expert = tl[0], first = tl[1], count = tl[2];                                                                             \
        __shared__ int entry[16], act_row[16];                                                                                              \
        if (threadIdx.x < 16) {                                                                                                             \
            const int e = entries[first + min(static_cast<int>(threadIdx.x), count - 1)];                                                   \
            entry[threadIdx.x] = e;                                                                                                         \
            act_row[threadIdx.x] = e / act_div;                                                                                             \
        }                                                                                                                                   \
        __syncthreads();                                                                                                                    \
        const int blocks_per_row = (cols + 159) / 160;                                                                                      \
        const int words_per_row = blocks_per_row * 8;                                                                                       \
        const size_t base = static_cast<size_t>(expert) * rows;                                                                             \
        if (count <= 8) {                                                                                                                   \
            gemm_q2_tc_body<WARPS, 1>(w + base * words_per_row, wsc + base * (cols >> 6), act, ad, out, rows, cols, words_per_row, 0,       \
                                      out_stride, Q2TcExpertTile{entry, act_row, count});                                                   \
        } else {                                                                                                                            \
            gemm_q2_tc_body<WARPS, 2>(w + base * words_per_row, wsc + base * (cols >> 6), act, ad, out, rows, cols, words_per_row, 0,       \
                                      out_stride, Q2TcExpertTile{entry, act_row, count});                                                   \
        }                                                                                                                                   \
    }

Q2_TC_EXPERTS_ENTRY(1)
Q2_TC_EXPERTS_ENTRY(4)
Q2_TC_EXPERTS_ENTRY(8)
