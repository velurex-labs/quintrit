// Kernels of the batched prompt pass of the Nemotron-H mixture-of-experts decoder: the kernels of nemotron.cu with a token dimension, bit-identical to feeding
// the tokens one by one. The block-scaled projections are those of prefill_q2.cu (the experts: gemm_q2_experts, over the entries that moe_group sorts by
// expert), the router's projection is gemv_f32_dot_batch of prefill_hybrid.cu and the attention is the batched F32 kernel of prefill_layer.cu.
//
// The two operations of a Mamba-2 layer that carry a state from token to token (the causal convolution and the state update of the scan) run the tokens of a
// chunk in order inside one launch, with the state held in registers.
//
// Layout of a batch of T tokens: row-major, one row per token, with the per-token layout of the decode buffers. An entry of a mixture-of-experts layer is the
// pair (token, slot) with the index token * n_used + slot.
// Every floating-point operation is an explicit round-to-nearest intrinsic or an fmaf, as in nemotron.cu.
#include "nemotron.cu"

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Mamba-2
// ---------------------------------------------------------------------------------------------------------------------------------------------

// mamba_conv for the tokens of a chunk in order: the channels of token t start at a[t * a_stride + a_off], out [T][ch]; conv_state [ch][kernel - 1] holds the
// inputs before the chunk and receives the last inputs of the chunk. start != 0: the chunk begins the sequence (position 0), the state before it is zero. A
// thread owns a channel; kernel 2 to 8.
extern "C" __global__ void __launch_bounds__(256) mamba_conv_batch(const float* __restrict__ a, int a_off, int a_stride, float* __restrict__ conv_state,
                                                                   const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out, int ch,
                                                                   int kernel, int tokens, int start) {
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
        // The next input is requested before the current output is computed.
        const float next = t + 1 < tokens ? a[(size_t)(t + 1) * a_stride + a_off + c] : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < kernel; ++i) sum = __fmaf_rn(i < km1 ? win[i] : input, wc[i], sum);
        out[(size_t)t * ch + c] = ggml_silu(__fadd_rn(sum, bc));
        for (int i = 0; i + 1 < km1; ++i) win[i] = win[i + 1];
        win[km1 - 1] = input;
        input = next;
    }
    for (int i = 0; i < km1; ++i) st[i] = win[i];
}

// The step width and the decay of every head of every token (the first two lines of mamba_scan): sp = softplus(dt + dt_bias[h]), da = expf(sp * A[h]); the
// time steps of token t start at a[t * a_stride + dt_off]. sp, da: [T][nh], n = T * nh.
extern "C" __global__ void __launch_bounds__(256) mamba_dt_batch(const float* __restrict__ a, int dt_off, int a_stride, const float* __restrict__ dt_bias,
                                                                 const float* __restrict__ a_param, float* __restrict__ sp_out, float* __restrict__ da_out, int nh,
                                                                 int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / nh, h = i - t * nh;
    const float sp = softplus_scan(__fadd_rn(a[(size_t)t * a_stride + dt_off + h], dt_bias[h]));
    sp_out[i] = sp;
    da_out[i] = glibc_expf(__fmul_rn(sp, a_param[h]));
}

// The state update and the output of mamba_scan for the tokens of a chunk in order. A warp owns K consecutive channels of one head for all tokens, keeping their
// state rows in registers (lane t holds the elements 32 c + t); the B and C rows, which the channels share, are read once per token. conv [T][channels], sp and
// da [T][n_head] (mamba_dt_batch), y [T][d_inner]. start != 0: the chunk begins the sequence, the state before it is zero. K divides d_inner / n_head; the grid
// is (ceil(d_inner / (8 K)), 1). C is the largest number of 32-element chunks of a state row the instance holds.
template <int K, int C>
__device__ __forceinline__ void mamba_scan_batch_body(float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ sp_all,
                                                      const float* __restrict__ da_all, const float* __restrict__ d_param, float* __restrict__ y, int d_inner,
                                                      int d_state, int n_group, int n_head, int tokens, int start) {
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
        // The values of the next token are requested before the current one is computed.
        float bn[C], cn[C], xn[K], spn = 0.0f, dan = 0.0f;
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
            const float x_dt = __fmul_rn(x[q], sp);
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < C; ++k) {
                if (k < chunks) {
                    s[q][k] = __fadd_rn(__fmul_rn(s[q][k], da), __fmul_rn(b[k], x_dt));
                    acc = __fmaf_rn(s[q][k], c[k], acc);
                }
            }
            const float sum = dot_reduce_f32(acc, lane);
            if (lane == 0) y[(size_t)t * d_inner + ii0 + q] = __fadd_rn(sum, __fmul_rn(x[q], dp));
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

#define MAMBA_SCAN_ENTRY(K, C)                                                                                                                             \
    extern "C" __global__ void __launch_bounds__(256) mamba_scan_batch_k##K##_c##C(                                                                        \
        float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ sp, const float* __restrict__ da,                             \
        const float* __restrict__ d_param, float* __restrict__ y, int d_inner, int d_state, int n_group, int n_head, int tokens, int start) {              \
        mamba_scan_batch_body<K, C>(state, conv, sp, da, d_param, y, d_inner, d_state, n_group, n_head, tokens, start);                                    \
    }
MAMBA_SCAN_ENTRY(1, 4)
MAMBA_SCAN_ENTRY(2, 4)
MAMBA_SCAN_ENTRY(4, 4)
MAMBA_SCAN_ENTRY(1, 8)
MAMBA_SCAN_ENTRY(2, 8)
MAMBA_SCAN_ENTRY(4, 8)

// swiglu2 of T tokens: the gate of token t starts at gate[t * gate_stride], up and out are [T][n]. Grid (ceil(n / 256), T).
extern "C" __global__ void __launch_bounds__(256) swiglu2_batch(const float* __restrict__ gate, int gate_stride, const float* __restrict__ up, float* __restrict__ out,
                                                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i < n) out[t * n + i] = __fmul_rn(ggml_silu(gate[t * gate_stride + i]), up[t * n + i]);
}

// RMSNorm in place of the groups of T tokens: group g of token t is the `cols` values at x[t * token_stride + g * cols] with the weights w[g * cols]. Grid
// (groups, T), the arithmetic of rms_norm_rows.
extern "C" __global__ void __launch_bounds__(256) rms_norm_groups_batch(float* __restrict__ x, const float* __restrict__ w_all, int cols, float eps,
                                                                        int token_stride) {
    float* row = x + (size_t)blockIdx.y * token_stride + (size_t)blockIdx.x * cols;
    const float* w = w_all + (size_t)blockIdx.x * cols;
    __shared__ double red[8];
    __shared__ float s_scale;
    double ss = 0.0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) ss += static_cast<double>(__fmul_rn(row[i], row[i]));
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
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] = __fmul_rn(__fmul_rn(row[i], scale), w[i]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Attention: kv_append_f32 of T tokens, token t at position pos_dev[t], one block per token. qkv [T][rows] holds q (q_dim) | k | v in its first values of a row;
// the query is copied to q_out [T][q_dim], the layout the batched attention reads. The positions of a launch are distinct, so the cache writes do not overlap.
// ---------------------------------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) kv_append_f32_batch(const float* __restrict__ qkv, const int* __restrict__ pos_dev, float* __restrict__ q_out,
                                                                      __half* __restrict__ Kc, __half* __restrict__ Vc, int kv_heads, int head_dim,
                                                                      int cache_len, int q_dim, int rows) {
    const size_t t = blockIdx.x;
    const int pos = pos_dev[t];
    const float* src = qkv + t * rows;
    const int kv_dim = kv_heads * head_dim;
    for (int idx = threadIdx.x; idx < kv_dim; idx += blockDim.x) {
        const int kvh = idx / head_dim, e = idx % head_dim;
        const size_t at = ((size_t)kvh * cache_len + pos) * head_dim + e;
        Kc[at] = __float2half_rn(src[q_dim + idx]);
        Vc[at] = __float2half_rn(src[q_dim + kv_dim + idx]);
    }
    for (int i = threadIdx.x; i < q_dim; i += blockDim.x) q_out[t * q_dim + i] = src[i];
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Mixture of experts
// ---------------------------------------------------------------------------------------------------------------------------------------------

// moe_route of T tokens, one block per token: logits [T][ne], chosen and weights [T][n_used].
extern "C" __global__ void moe_route_batch(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ chosen, float* __restrict__ weights,
                                           int ne, int n_used, int norm_weights, float weights_scale) {
    if (threadIdx.x != 0) return;
    __shared__ float probs[256], sel[256];
    __shared__ int order[256];
    const size_t t = blockIdx.x;
    moe_route_body(logits + t * ne, bias, chosen + t * n_used, weights + t * n_used, ne, n_used, norm_weights, weights_scale, probs, sel, order);
}

// Groups the n entries (token * n_used + slot) by their expert chosen[entry]: `entries` receives the entry indices, those of one expert together, and `tiles` the
// tiles of at most tt entries of one expert: tiles[0] their number, tile k = {expert, first entry in `entries`, count} at tiles[4 + 4 k] (at most
// min(n, n / tt + min(ne, n)) tiles). One block of 256 threads; ne at most 256. The order of the entries of one expert is not defined; every entry is computed
// on its own, so the results do not depend on it.
extern "C" __global__ void __launch_bounds__(256) moe_group(const int* __restrict__ chosen, int* __restrict__ entries, int* __restrict__ tiles, int n, int ne, int tt) {
    __shared__ int count[256], next[256];
    for (int e = threadIdx.x; e < 256; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&count[chosen[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int first = 0, n_tiles = 0;
        for (int e = 0; e < ne; ++e) {
            next[e] = first;
            for (int s = 0; s < count[e]; s += tt) {
                int* tl = tiles + 4 + 4 * n_tiles;
                tl[0] = e;
                tl[1] = first + s;
                tl[2] = min(tt, count[e] - s);
                tl[3] = 0;
                ++n_tiles;
            }
            first += count[e];
        }
        tiles[0] = n_tiles;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) entries[atomicAdd(&next[chosen[i]], 1)] = i;
}

// moe_combine of T tokens: heads [T][n_used][n], weights [T][n_used], shared and out [T][n]. Grid (ceil(n / 256), T).
extern "C" __global__ void __launch_bounds__(256) moe_combine_batch(const float* __restrict__ heads, const float* __restrict__ weights, const float* __restrict__ shared,
                                                                    float* __restrict__ out, int n, int n_used) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (o >= n) return;
    float routed = 0.0f;
    for (int i = 0; i < n_used; ++i) {
        const float v = __fmul_rn(heads[(t * n_used + i) * n + o], weights[t * n_used + i]);
        routed = i == 0 ? v : __fadd_rn(routed, v);
    }
    out[t * n + o] = __fadd_rn(routed, shared[t * n + o]);
}
