// Kernels of the batched prompt pass of block-scaled (Q2_0) models: the kernels of q2.cu with a token dimension, bit-identical to feeding the tokens one by one.
//
// Projection (gemm_q2): the arithmetic of gemv_q2 for T tokens. A block-scaled matrix has one scale per 64 weights, and the CPU's result of a row is made of
// eight lane sums of four products each per activation block of 32 values, combined with fused multiply-adds in a fixed order (see q2.cu). Those lane sums
// cannot come out of the tensor cores (their dot products run over 32 values), so the batched kernel shares what does not depend on the token instead: one
// thread owns one lane j of R rows for TT tokens, loads and decodes the rows' weight words once and runs one pair of chains per row and token over the
// activation blocks in their order.
//
// The time of this kernel is set by the number of shared-memory loads, so the activations of a batch are stored as pairs {code word, scale} (q8_quant_pairs):
// one 128-bit load gives the codes and scales of two consecutive blocks of one lane, which share a weight scale and a chain. Layout of the pairs of a batch:
// [token][group of four weight blocks = 20 activation blocks][lane j][block in the group], one pair = two words (4 codes of the values 4j..4j+3 of the block,
// the block's scale as F32 bits). A group of one token is 1280 bytes; in shared memory the 160 bytes of a lane are spaced 176 bytes apart, so that the eight
// lanes of a warp row read distinct banks.
#include "q2.cu"

__device__ __forceinline__ void cp_async16_q2(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_async_commit_q2() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait_q2() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

constexpr int Q2_GROUP_SB = 20;                       // activation blocks of a group of four weight blocks
constexpr int Q2_MAGIC = 0x4B400000;                  // the bit pattern of 1.5 * 2^23 = 12582912.0f
constexpr int Q2_LANE_BYTES = Q2_GROUP_SB * 8;        // the pairs of one lane, group and token
constexpr int Q2_GROUP_BYTES = 8 * Q2_LANE_BYTES;     // the pairs of one group and token (global memory)
constexpr int Q2_LANE_STRIDE = Q2_LANE_BYTES + 16;    // spacing of the lanes in shared memory
constexpr int Q2_STAGE_BYTES = 8 * Q2_LANE_STRIDE;    // one group and token in shared memory

// Q8_0 quantization of a batch into the pair layout: the arithmetic of q8_quant, one warp per block of 32 values; x [T][nb32 * 32], out [T][groups][8][20]
// pairs with groups = ceil(nb32 / 20) (the pairs of the blocks past a token's end are not written). Grid ceil(T * nb32 / 8) x 256 threads.
extern "C" __global__ void __launch_bounds__(256) q8_quant_pairs(const float* __restrict__ x, uint2* __restrict__ out, int blocks, int nb32) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= blocks) return;
    const float v = x[(size_t)blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    // fmaxf ignores a NaN operand, like f32::max; a block of NaN only gives 0.
    const float d = __half2float(__float2half_rn(__fdiv_rn(amax, 127.0f)));
    const float id = amax != 0.0f ? __fdiv_rn(127.0f, amax) : 0.0f;
    const int q = max(-128, min(127, __float2int_rn(__fmul_rn(v, id))));
    uint32_t word = static_cast<uint32_t>(q & 0xff) << (8 * (lane & 3));
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    if ((lane & 3) == 0) {
        const int token = blk / nb32, s = blk % nb32, groups = (nb32 + Q2_GROUP_SB - 1) / Q2_GROUP_SB;
        const size_t at = ((size_t)(token * groups + s / Q2_GROUP_SB) * 8 + (lane >> 2)) * Q2_GROUP_SB + s % Q2_GROUP_SB;
        out[at] = make_uint2(word, __float_as_uint(d));
    }
}

// The signed trits of the four lane weights of plane p of a weight word (t0..t3 are the table words of its bytes).
__device__ __forceinline__ uint32_t q2_digits(uint32_t word, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int p) {
    if (p < 4) {
        const uint32_t u01 = __byte_perm(t0, t1, p | ((p + 4) << 4));
        const uint32_t u23 = __byte_perm(t2, t3, p | ((p + 4) << 4));
        return __byte_perm(u01, u23, 0x5410);
    }
    return __vsub4(((((word & 0xffu) * 781u) >> 16)) | (((((word >> 8) & 0xffu) * 781u) >> 16) << 8) | (((((word >> 16) & 0xffu) * 781u) >> 16) << 16) |
                       (((word >> 24) * 781u >> 16) << 24), 0x01010101u);
}

// The tokens of a tile of the projection: act(t) is the row of the activation pairs of token t of the tile, out(t) its output row, live(t) whether it has one.
// A tile of consecutive tokens of a batch (the dense and hybrid models): tokens past the end read the activations of the last one and are discarded.
struct DenseTile {
    int tok0, tokens;
    __device__ __forceinline__ int act(int t) const { return min(tok0 + t, tokens - 1); }
    __device__ __forceinline__ bool live(int t) const { return tok0 + t < tokens; }
    __device__ __forceinline__ int out(int t) const { return tok0 + t; }
};

// A tile of the entries of one expert (gemm_q2_experts): entry e (token * n_used + slot) reads the activation row e / act_div and writes the output row e. The
// entries lie in shared memory; the tokens of the tile past `count` read the row of the last entry and are discarded (skipping them with a branch costs more
// registers and time than it saves).
struct ExpertTile {
    const int* entry;    // shared: the entries of the tile
    const int* act_row;  // shared: their activation rows
    int count;
    __device__ __forceinline__ int act(int t) const { return act_row[t]; }
    __device__ __forceinline__ bool live(int t) const { return t < count; }
    __device__ __forceinline__ int out(int t) const { return entry[t]; }
};

// out receives the row r of token t of the tile at out[tile.out(t) * out_stride + r].
// A thread owns one lane j of R consecutive rows for TT tokens. 8 warps; a warp covers 4 * R rows. The first grid dimension is ceil(rows / (32 R)); rows past
// the end are computed and discarded. rows >= 1, cols a multiple of 64 (so every block has an even number of activation blocks). The rows of the matrix start
// row_words words apart (whole groups of four blocks for a padded matrix, 8 words per block for the experts of a mixture-of-experts layer).
// Dynamic shared memory: 1024 (the digit table) + 2 * TT * Q2_STAGE_BYTES.
template <int R, int TT, class Tile>
__device__ __forceinline__ void gemm_q2_body(const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const uint2* __restrict__ acts,
                                             float* __restrict__ out, int rows, int cols, int row_words, int out_stride, const Tile tile) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem_raw);
    unsigned char* stage = smem_raw + 1024;
    const int lane = threadIdx.x & 31, j = lane & 7;
    const int row0 = (blockIdx.x * 32 + (threadIdx.x >> 5) * 4 + (lane >> 3)) * R;
    const int blocks_per_row = (cols + 159) / 160, nb32 = cols / 32, sb = cols / 64;
    const int groups = (blocks_per_row + 3) >> 2, full_groups = blocks_per_row >> 2, tail = blocks_per_row & 3;
    const int act_groups = (nb32 + Q2_GROUP_SB - 1) / Q2_GROUP_SB;
    const uint32_t* wr[R];
    const __half* sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rc = min(row0 + r, rows - 1);
        wr[r] = w + (size_t)rc * row_words;
        sc[r] = wsc + (size_t)rc * sb;
    }

    for (int i = threadIdx.x; i < 256; i += blockDim.x) tab[i] = digits_word_q2(i);

    // Copies the pairs of group g of the tile's tokens into buffer buf (16-byte pieces of two pairs; the group of a matrix always has its activation group).
    auto issue = [&](int g, int buf) {
        if (g >= act_groups) return cp_async_commit_q2();
        constexpr int PIECES = Q2_LANE_BYTES / 16;
        for (int c = threadIdx.x; c < TT * 8 * PIECES; c += 256) {
            const int t = c / (8 * PIECES), rem = c - t * 8 * PIECES, jj = rem / PIECES, q = rem - jj * PIECES;
            const int tk = tile.act(t);
            const unsigned char* src = reinterpret_cast<const unsigned char*>(acts) + (size_t)(tk * act_groups + g) * Q2_GROUP_BYTES + jj * Q2_LANE_BYTES + q * 16;
            cp_async16_q2(stage + (size_t)(buf * TT + t) * Q2_STAGE_BYTES + jj * Q2_LANE_STRIDE + q * 16, src);
        }
        cp_async_commit_q2();
    };

    float acc[2][R][TT];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[c][r][t] = 0.f;

    issue(0, 0);
    uint32_t words[R][4], next[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) load_group(wr[r], 0, full_groups, tail, j, words[r]);
    __syncthreads();  // the table
    for (int g = 0; g < groups; ++g) {
        const bool more = g + 1 < groups;
        if (more) {
            issue(g + 1, (g + 1) & 1);
#pragma unroll
            for (int r = 0; r < R; ++r) load_group(wr[r], g + 1, full_groups, tail, j, next[r]);
            cp_async_wait_q2<1>();
        } else {
            cp_async_wait_q2<0>();
        }
        __syncthreads();
        const unsigned char* base = stage + (size_t)(g & 1) * TT * Q2_STAGE_BYTES + j * Q2_LANE_STRIDE;
        uint32_t t0[R][4], t1[R][4], t2[R][4], t3[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t word = words[r][u];
                t0[r][u] = tab[word & 0xffu], t1[r][u] = tab[(word >> 8) & 0xffu], t2[r][u] = tab[(word >> 16) & 0xffu], t3[r][u] = tab[word >> 24];
            }
        }
#pragma unroll
        for (int h = 0; h < Q2_GROUP_SB / 2; ++h) {
            // The blocks ls = 2h and 2h + 1 of the group: one weight scale (s >> 1) and one chain ((s >> 1) & 1 = h & 1, a group adds an even number of pairs).
            static_assert((Q2_GROUP_SB / 2) % 2 == 0, "the chain of a block does not depend on its group");
            const int s = g * Q2_GROUP_SB + 2 * h;
            if (s >= nb32) break;
            const int u0 = (2 * h) / 5, p0 = (2 * h) % 5, u1 = (2 * h + 1) / 5, p1 = (2 * h + 1) % 5;
            uint32_t dig0[R], dig1[R];
            float ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                dig0[r] = q2_digits(words[r][u0], t0[r][u0], t1[r][u0], t2[r][u0], t3[r][u0], p0);
                dig1[r] = q2_digits(words[r][u1], t0[r][u1], t1[r][u1], t2[r][u1], t3[r][u1], p1);
                ws[r] = __half2float(sc[r][s >> 1]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const uint4 a = *reinterpret_cast<const uint4*>(base + t * Q2_STAGE_BYTES + h * 16);
                const float s0 = __uint_as_float(a.y), s1 = __uint_as_float(a.w);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    // The lane sum as a float without an int-to-float conversion: dp4a adds it to the bit pattern of 1.5 * 2^23, whose float value is
                    // 1.5 * 2^23 + sum for |sum| < 2^22 (here at most 4 * 128 = 512), and one subtraction gives the sum exactly.
                    const float l0 = __fadd_rn(__int_as_float(__dp4a(static_cast<int>(dig0[r]), static_cast<int>(a.x), Q2_MAGIC)), -12582912.0f);
                    float c = __fmaf_rn(__fmul_rn(ws[r], s0), l0, acc[h & 1][r][t]);
                    const float l1 = __fadd_rn(__int_as_float(__dp4a(static_cast<int>(dig1[r]), static_cast<int>(a.z), Q2_MAGIC)), -12582912.0f);
                    acc[h & 1][r][t] = __fmaf_rn(__fmul_rn(ws[r], s1), l1, c);
                }
            }
        }
        __syncthreads();  // the buffer is overwritten by the issue of the next-but-one group
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int u = 0; u < 4; ++u) words[r][u] = next[r][u];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float l = __fadd_rn(acc[0][r][t], acc[1][r][t]);
            const float a = __fadd_rn(l, __shfl_down_sync(0xffffffffu, l, 4, 8));
            const float b = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
            const float z = __fadd_rn(b, __shfl_down_sync(0xffffffffu, b, 1, 8));
            if (j == 0 && row0 + r < rows && tile.live(t)) out[(size_t)tile.out(t) * out_stride + row0 + r] = z;
        }
    }
}

#define GEMM_Q2_ENTRY(R, TT)                                                                                                                               \
    extern "C" __global__ void __launch_bounds__(256) gemm_q2_r##R##_t##TT(const uint32_t* __restrict__ w, const __half* __restrict__ wsc,                 \
                                                                           const uint2* __restrict__ acts, float* __restrict__ out, int rows, int cols,    \
                                                                           int tokens, int out_stride) {                                                   \
        const int row_words = ((((cols + 159) / 160) + 3) >> 2) * 32; /* rows are padded to whole groups */                                               \
        gemm_q2_body<R, TT>(w, wsc, acts, out, rows, cols, row_words, out_stride, DenseTile{static_cast<int>(blockIdx.y) * TT, tokens});                  \
    }
// 2 rows x 16 tokens for the chunks, smaller token tiles for short tails (the other shapes measured slower).
GEMM_Q2_ENTRY(2, 16)
GEMM_Q2_ENTRY(4, 8)
GEMM_Q2_ENTRY(4, 4)

// The projections of the experts of a mixture-of-experts layer for the tokens of a batch. The entries (token * n_used + slot) are grouped by their expert
// (moe_group in prefill_nemotron.cu): tiles[0] is the number of tiles, tile k is {expert, first entry in `entries`, count <= TT} at tiles[4 + 4 k]. The grid is
// (ceil(rows / (32 R)), an upper bound of the number of tiles); the blocks past the last tile do nothing. The matrix of expert e starts e * rows * row_words
// words / e * rows * cols / 64 scales after the start of the stacked experts, whose rows are not padded. Entry e reads the activation row e / act_div
// (act_div = n_used: the row of its token; 1: its own row) and writes rows values to out[e * out_stride].
#define GEMM_Q2_EXPERTS_ENTRY(R, TT)                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) gemm_q2_experts_r##R##_t##TT(                                                                        \
        const uint32_t* __restrict__ w, const __half* __restrict__ wsc, const uint2* __restrict__ acts, float* __restrict__ out,                           \
        const int* __restrict__ tiles, const int* __restrict__ entries, int rows, int cols, int act_div, int out_stride) {                                 \
        if (static_cast<int>(blockIdx.y) >= tiles[0]) return;                                                                                              \
        const int* tl = tiles + 4 + 4 * blockIdx.y;                                                                                                        \
        const int expert = tl[0], first = tl[1], count = tl[2];                                                                                            \
        __shared__ int entry[TT], act_row[TT];                                                                                                             \
        if (threadIdx.x < TT) {                                                                                                                            \
            const int e = entries[first + min(static_cast<int>(threadIdx.x), count - 1)];                                                                  \
            entry[threadIdx.x] = e;                                                                                                                        \
            act_row[threadIdx.x] = e / act_div;                                                                                                            \
        }                                                                                                                                                  \
        __syncthreads();                                                                                                                                   \
        const int row_words = ((cols + 159) / 160) * 8;                                                                                                    \
        const size_t base = static_cast<size_t>(expert) * rows;                                                                                            \
        gemm_q2_body<R, TT>(w + base * row_words, wsc + base * (cols / 64), acts, out, rows, cols, row_words, out_stride,                                  \
                            ExpertTile{entry, act_row, count});                                                                                            \
    }
// 2 rows x 16 tokens (the other shapes measured slower).
GEMM_Q2_EXPERTS_ENTRY(2, 16)

// RMSNorm of the heads of T tokens: row (h, t) is `cols` values starting at x_off + t * token_stride + h * head_stride, written to the same place of `out`
// (in place is allowed); the weights are shared by all rows. Grid (heads, T), the arithmetic of rms_norm_rows.
extern "C" __global__ void __launch_bounds__(256) rms_norm_heads_batch(const float* x, const float* __restrict__ w, float* out, int cols, float eps, int x_off,
                                                                       int head_stride, int token_stride) {
    const size_t at = x_off + (size_t)blockIdx.y * token_stride + (size_t)blockIdx.x * head_stride;
    __shared__ double red[8];
    __shared__ float s_scale;
    const float* xr = x + at;
    float* orow = out + at;
    double ss = 0.0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) ss += static_cast<double>(__fmul_rn(xr[i], xr[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int k = 0; k < 8; ++k) t += red[k];
        const float mean = static_cast<float>(t / static_cast<double>(cols));
        s_scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
    __syncthreads();
    const float scale = s_scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = __fmul_rn(__fmul_rn(xr[i], scale), w[i]);
}

// Fast-mode RMSNorm of one head per block, with four warps and F32 accumulation.
extern "C" __global__ void rms_norm_heads_fast_batch(const float* x, const float* __restrict__ w, float* out, int cols, float eps, int x_off,
                                                      int head_stride, int token_stride) {
    const size_t at = x_off + (size_t)blockIdx.y * token_stride + (size_t)blockIdx.x * head_stride;
    __shared__ float red[4];
    __shared__ float scale;
    const int tid = threadIdx.x;
    float sum = 0.f;
    for (int i = tid; i < cols; i += 128) sum = fmaf(x[at + i], x[at + i], sum);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) scale = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) / (float)cols + eps);
    __syncthreads();
    for (int i = tid; i < cols; i += 128) out[at + i] = (x[at + i] * scale) * w[i];
}

// Rotary embedding and KV append of T tokens (rope_kv_f32 once per token, token t at position pos_dev[t]): qkv [T][(q_heads + 2 kv_heads) head_dim],
// q_out [T][q_heads head_dim]. One block per token; the positions of a launch are distinct, so the cache writes do not overlap.
extern "C" __global__ void __launch_bounds__(256) rope_kv_f32_batch(const float* __restrict__ qkv, const float* __restrict__ cs_all, const int* __restrict__ pos_dev,
                                                                    float* __restrict__ q_out, __half* __restrict__ Kc, __half* __restrict__ Vc, int q_heads,
                                                                    int kv_heads, int head_dim, int rope_dims, int neox, int cache_len) {
    const size_t t = blockIdx.x;
    rope_kv_f32_body(qkv + t * (q_heads + 2 * kv_heads) * head_dim, cs_all, pos_dev + t, q_out + t * q_heads * head_dim, Kc, Vc, q_heads, kv_heads, head_dim,
                     rope_dims, neox, cache_len);
}

// SwiGLU of T tokens: gate_up [T][gate n | up n], out [T][n] = silu(gate) * up. Grid (ceil(n / 256), T).
extern "C" __global__ void __launch_bounds__(256) swiglu_f32_batch(const float* __restrict__ gate_up, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i >= n) return;
    const float* row = gate_up + t * 2 * n;
    out[t * n + i] = __fmul_rn(ggml_silu(row[i]), row[n + i]);
}
