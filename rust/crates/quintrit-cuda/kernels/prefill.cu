// Kernels of the batched prompt pass: several tokens go through one layer together, so that the weights are read and decoded once per token tile.
//
// Projection: exact int32 GEMM of the planar velurex-encoded ternary matrix (the layout of gemv.cu) with the int8 activations of up to BN tokens, on the
// integer tensor cores (mma.sync m16n8k32, s8 x s8 -> s32). The accumulation is exact integer arithmetic, so every result equals the one of the GEMV kernel
// token by token: out[t][r] = sum_k digit[r][k] * act[t][k] - act_sum[t] with digit = trit + 1 in {0, 1, 2}.
//
// Layout. A row of the matrix is a sequence of blocks of 160 trits = 32 bytes; byte j of a block holds the digits of the columns b * 160 + p * 32 + j for the
// planes p = 0..4. One plane of a block is therefore 32 consecutive columns, which is exactly one k step (K = 32) of the instruction, and the activations
// need no permutation: a token's quantized activations are a plain row of `blocks_per_row * 160` int8 values (the padding columns are zero).
//
// One warp computes 16 rows x BN tokens. For the A operand of plane p a thread (g = lane / 4, t = lane % 4) needs the digits of the columns 4t..4t+3 and
// 16+4t..19+4t of the plane for the rows g and g + 8, that is the weight words t and 4 + t of the block of those two rows. The digits d0..d3 of a byte are
// taken from a 256-entry table of 32-bit words in shared memory and d4 is computed ((b * 781) >> 16); byte permutations transpose them from byte-per-weight
// to byte-per-plane. The B operand (activations) is staged in shared memory with cp.async, STAGE_BLOCKS blocks of a row per stage and two stages in flight,
// and loaded into the fragments with ldmatrix (one instruction per operand; the 16-byte aligned rows of a stride of 336 bytes are free of bank conflicts).
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

constexpr int STAGE_BLOCKS = 2;                            // column blocks of one pipeline stage (one synchronization per stage)
constexpr int ACT_STRIDE = STAGE_BLOCKS * 160 + 16;        // bytes of one staged token row (STAGE_BLOCKS * 160 used)
constexpr int TABLE_BYTES = 256 * static_cast<int>(sizeof(uint32_t));

// The digits d0..d3 of an encoded byte as one word (byte p holds digit p).
__device__ __forceinline__ uint32_t digits_word(int i) {
    if (i > 250) return 0;
    const int r4 = i - 84 * (i / 84);
    const int d3 = r4 / 28, r3 = r4 - 28 * d3;
    const int d2 = r3 / 9, r2 = r3 - 9 * d2;
    const int d1 = r2 / 3, d0 = r2 - 3 * d1;
    return d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
}

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The B fragment of the instruction from shared memory: lanes 0..7 give the rows (tokens) of the columns 0..15, lanes 8..15 of the columns 16..31.
__device__ __forceinline__ void load_b(const unsigned char* row, uint32_t& b0, uint32_t& b1) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// The five plane registers (byte i = digit of the plane for byte i of the word) of four weight bytes.
__device__ __forceinline__ void decode_word(uint32_t w, const uint32_t* __restrict__ tab, uint32_t (&pl)[5]) {
    const uint32_t b0 = w & 0xffu, b1 = (w >> 8) & 0xffu, b2 = (w >> 16) & 0xffu, b3 = w >> 24;
    const uint32_t e0 = tab[b0], e1 = tab[b1], e2 = tab[b2], e3 = tab[b3];
    const uint32_t t0 = __byte_perm(e0, e1, 0x5140), t1 = __byte_perm(e0, e1, 0x7362);
    const uint32_t t2 = __byte_perm(e2, e3, 0x5140), t3 = __byte_perm(e2, e3, 0x7362);
    pl[0] = __byte_perm(t0, t2, 0x5410);
    pl[1] = __byte_perm(t0, t2, 0x7632);
    pl[2] = __byte_perm(t1, t3, 0x5410);
    pl[3] = __byte_perm(t1, t3, 0x7632);
    pl[4] = ((b0 * 781u) >> 16) | (((b1 * 781u) >> 16) << 8) | (((b2 * 781u) >> 16) << 16) | (((b3 * 781u) >> 16) << 24);
}

// w: the matrix [rows][blocks_per_row * 8] words; act: [tokens][act_stride] int8 (act_stride = blocks_per_row * 160); out: [tokens][rows] int32.
// rows must be a multiple of 16 * WARPS. The grid is (rows / (16 * WARPS), ceil(tokens / (8 * NT))).
template <int WARPS, int NT>
__device__ __forceinline__ void gemm_body(const uint32_t* __restrict__ w, const int8_t* __restrict__ act, const int* __restrict__ act_sum, int* __restrict__ out,
                                          int rows, int blocks_per_row, int tokens) {
    constexpr int BN = 8 * NT;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem_raw);
    unsigned char* act_s = smem_raw + TABLE_BYTES;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * WARPS + warp) * 16;
    const int tok0 = blockIdx.y * BN;
    const int words_per_row = blocks_per_row * 8, act_stride = blocks_per_row * 160;
    const uint32_t* wa = w + (size_t)(row0 + g) * words_per_row;
    const uint32_t* wb = w + (size_t)(row0 + g + 8) * words_per_row;

    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word(i);

    const int stages = (blocks_per_row + STAGE_BLOCKS - 1) / STAGE_BLOCKS;
    auto issue = [&](int st, int buf) {
        for (int c = threadIdx.x; c < BN * 10 * STAGE_BLOCKS; c += WARPS * 32) {
            const int r = c / (10 * STAGE_BLOCKS), q = c - 10 * STAGE_BLOCKS * r;
            if (st * STAGE_BLOCKS + q / 10 >= blocks_per_row) continue;
            const int tk = min(tok0 + r, tokens - 1);
            cp_async16(act_s + (size_t)buf * BN * ACT_STRIDE + r * ACT_STRIDE + q * 16,
                       act + (size_t)tk * act_stride + (size_t)st * STAGE_BLOCKS * 160 + q * 16);
        }
        cp_async_commit();
    };
    // The weight words of the blocks of a stage of this thread's two rows.
    auto fetch = [&](int st, uint32_t (&dst)[STAGE_BLOCKS][4]) {
#pragma unroll
        for (int k = 0; k < STAGE_BLOCKS; ++k) {
            const int kb = st * STAGE_BLOCKS + k;
            const bool in = kb < blocks_per_row;
            const int o = kb * 8;
            dst[k][0] = in ? __ldg(wa + o + t) : 0u;
            dst[k][1] = in ? __ldg(wa + o + 4 + t) : 0u;
            dst[k][2] = in ? __ldg(wb + o + t) : 0u;
            dst[k][3] = in ? __ldg(wb + o + 4 + t) : 0u;
        }
    };

    int acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = 0;
    }

    uint32_t cur[STAGE_BLOCKS][4], nxt[STAGE_BLOCKS][4];
    issue(0, 0);
    fetch(0, cur);
    __syncthreads();  // the table
    for (int st = 0; st < stages; ++st) {
        const bool more = st + 1 < stages;
        if (more) {
            issue(st + 1, (st + 1) & 1);
            fetch(st + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const unsigned char* ab = act_s + (size_t)(st & 1) * BN * ACT_STRIDE;
#pragma unroll
        for (int k = 0; k < STAGE_BLOCKS; ++k) {
            if (st * STAGE_BLOCKS + k >= blocks_per_row) break;
            uint32_t pa_lo[5], pb_lo[5], pa_hi[5], pb_hi[5];  // rows g / g + 8, columns 4t.. / 16 + 4t..
            decode_word(cur[k][0], tab, pa_lo);
            decode_word(cur[k][1], tab, pa_hi);
            decode_word(cur[k][2], tab, pb_lo);
            decode_word(cur[k][3], tab, pb_hi);
#pragma unroll
            for (int p = 0; p < 5; ++p) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0, b1;
                    load_b(ab + (n * 8 + (lane & 7)) * ACT_STRIDE + k * 160 + p * 32 + ((lane >> 3) & 1) * 16, b0, b1);
                    mma_s8(acc[n], pa_lo[p], pb_lo[p], pa_hi[p], pb_hi[p], b0, b1);
                }
            }
        }
        __syncthreads();  // the buffer is overwritten by the issue of the next-but-one stage
#pragma unroll
        for (int k = 0; k < STAGE_BLOCKS; ++k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) cur[k][i] = nxt[k][i];
        }
    }

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = row0 + g + (e >> 1) * 8, tok = tok0 + n * 8 + 2 * t + (e & 1);
            if (tok < tokens) out[(size_t)tok * rows + row] = acc[n][e] - act_sum[tok];
        }
    }
}

// WARPS = 8 (128 rows per block) for matrices whose row count is a multiple of 128, 4 otherwise; NT = the token tiles of 8 tokens.
#define GEMM_ENTRY(WARPS, NT)                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) gemm_w##WARPS##_n##NT(const uint32_t* __restrict__ w, const int8_t* __restrict__ act,  \
                                                                                    const int* __restrict__ act_sum, int* __restrict__ out,        \
                                                                                    int rows, int blocks_per_row, int tokens) {                    \
        gemm_body<WARPS, NT>(w, act, act_sum, out, rows, blocks_per_row, tokens);                                                                  \
    }
GEMM_ENTRY(4, 2)
GEMM_ENTRY(4, 4)
GEMM_ENTRY(4, 8)
GEMM_ENTRY(8, 2)
GEMM_ENTRY(8, 4)
GEMM_ENTRY(8, 8)
