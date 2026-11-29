// Kernels of the batched prompt pass of the hybrid decoders of the Qwen3.5 family: the kernels of hybrid.cu with a token dimension, bit-identical to feeding the
// tokens one by one. The projections are those of prefill_q2.cu (block-scaled) and below (F32 and BF16); the per-token operations reuse the bodies of
// hybrid.cu with the pointers offset by the token. The two operations of the Gated DeltaNet layer that carry a state from token to token (the causal
// convolution and the recurrence) run the tokens of a chunk in order inside one launch, a thread of the convolution per channel and a warp of the
// recurrence per state row, with the state held in registers, so that a chunk costs one launch instead of one per token.
//
// Layout of a batch of T tokens: row-major, one row per token, with the per-token layout of the decode buffers (hybrid.rs).
// Every floating-point operation is an explicit round-to-nearest intrinsic or an fmaf, as in hybrid.cu.
#include "hybrid.cu"

// hadamard_blocks of T tokens: x, out [T][n]; grid (n / block, T).
extern "C" __global__ void __launch_bounds__(1024) hadamard_blocks_batch(const float* __restrict__ x, float* __restrict__ out, const float* __restrict__ signs, int block,
                                                                         float scale, int perm_hd, int perm_nk, int perm_rep, int n) {
    const size_t at = static_cast<size_t>(blockIdx.y) * n;
    hadamard_blocks_body(x + at, out + at, signs, block, scale, perm_hd, perm_nk, perm_rep);
}

// F32 / BF16 projections of T tokens: x [T][cols], row r of token t to out[t * out_stride + r]; grid (ceil(rows / 8), T).
extern "C" __global__ void __launch_bounds__(256) gemv_f32_dot_batch(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols,
                                                                     int out_stride) {
    const size_t t = blockIdx.y;
    gemv_f32_dot_body(w, x + t * cols, out + t * out_stride, rows, cols);
}

extern "C" __global__ void __launch_bounds__(256) gemv_bf16_dot_batch(const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows,
                                                                      int cols, int out_stride) {
    const size_t t = blockIdx.y;
    gemv_bf16_dot_body(w, x + t * cols, out + t * out_stride, rows, cols);
}

// beta and gate of every value head of T tokens (gdn_gates): all arrays [T][nv] except dt_bias and a ([nv]).
extern "C" __global__ void __launch_bounds__(256) gdn_gates_batch(const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw, const float* __restrict__ dt_bias,
                                                                  const float* __restrict__ a, float* __restrict__ beta, float* __restrict__ gate, int nv, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i % nv;
    beta[i] = sigmoid_dev(beta_raw[i]);
    gate[i] = __fmul_rn(softplus_dev(__fadd_rn(alpha_raw[i], dt_bias[h])), a[h]);
}

// gdn_conv for the tokens of a chunk in order: a, out [T][ch]; conv_state [ch][kernel - 1] holds the inputs before the chunk and receives the last inputs of
// the chunk. start != 0: the chunk begins the sequence (position 0), the state before it is zero. A thread owns a channel; kernel 2 to 8.
extern "C" __global__ void __launch_bounds__(256) gdn_conv_batch(const float* __restrict__ a, float* __restrict__ conv_state, const float* __restrict__ w,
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
        // The next input is requested before the current output is computed.
        const float next = t + 1 < tokens ? a[(size_t)(t + 1) * ch + c] : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < kernel; ++i) sum = __fmaf_rn(i < km1 ? win[i] : input, wc[i], sum);
        out[(size_t)t * ch + c] = ggml_silu(sum);
        for (int i = 0; i + 1 < km1; ++i) win[i] = win[i + 1];
        win[km1 - 1] = input;
        input = next;
    }
    for (int i = 0; i < km1; ++i) st[i] = win[i];
}

// gdn_l2 of the query and key heads of T tokens: x [T][ch]; grid (heads, T).
extern "C" __global__ void __launch_bounds__(256) gdn_l2_batch(float* __restrict__ x, int hd, float eps_l2, float inv_sqrt, int ch) {
    gdn_l2_body(x + static_cast<size_t>(blockIdx.y) * ch, hd, eps_l2, inv_sqrt);
}

// gdn_recur for the tokens of a chunk in order: conv [T][ch], beta and gate [T][nv], out [T][nv * hd], state as gdn_recur. start != 0: the chunk begins the
// sequence (position 0), the state before it is zero. A warp owns a state row (value head h, row j) for all tokens, keeping the row in registers; the grid is
// (ceil(nv * hd / 8), 1).
extern "C" __global__ void __launch_bounds__(256) gdn_recur_batch(float* __restrict__ state, const float* __restrict__ conv, const float* __restrict__ beta,
                                                                  const float* __restrict__ gate, float* __restrict__ out, int nk, int nv, int hd, float scale, int ch,
                                                                  int tokens, int start) {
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
    // The query and key rows, the value and the gates of a token are requested one token ahead.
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
        const float decay = glibc_expf(gt);
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < chunks) {
                s[c] = __fmul_rn(s[c], decay);
                acc = __fmaf_rn(s[c], kv[c], acc);
            }
        }
        const float sum = dot_reduce_f32(acc, lane);
        const float delta = __fmul_rn(__fsub_rn(vj, sum), bt);
        float acc2 = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < chunks) {
                s[c] = __fmaf_rn(kv[c], delta, s[c]);
                acc2 = __fmaf_rn(s[c], qv[c], acc2);
            }
        }
        const float o = dot_reduce_f32(acc2, lane);
        if (lane == 0) out[(size_t)t * nv * hd + h * hd + j] = __fmul_rn(o, scale);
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

// gdn_out_norm of T tokens: x, z, out [T][n]; grid (heads, T).
extern "C" __global__ void __launch_bounds__(256) gdn_out_norm_batch(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ z,
                                                                     float* __restrict__ out, int hd, float eps, int n) {
    const size_t at = static_cast<size_t>(blockIdx.y) * n;
    gdn_out_norm_body(x + at, w, z + at, out + at, hd, eps);
}

// attn_gate of T tokens: att [T][n], joint [T][2 n]; grid (ceil(n / 256), T).
extern "C" __global__ void __launch_bounds__(256) attn_gate_batch(float* __restrict__ att, const float* __restrict__ joint, int hd, int n) {
    const size_t t = blockIdx.y;
    attn_gate_body(att + t * n, joint + t * 2 * n, hd, n);
}

// RMSNorm of the query heads of the joint q and gate projection of T tokens into the stacked q, k, v buffer: head h of token t is read at
// x[t * x_stride + 2 h cols] and written to out[t * out_stride + h * cols]; the weights are shared. Grid (heads, T), the arithmetic of rms_norm_rows.
extern "C" __global__ void __launch_bounds__(256) rms_norm_joint_batch(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int cols, float eps,
                                                                       int x_stride, int out_stride) {
    const float* xr = x + (size_t)blockIdx.y * x_stride + (size_t)blockIdx.x * 2 * cols;
    float* orow = out + (size_t)blockIdx.y * out_stride + (size_t)blockIdx.x * cols;
    __shared__ double red[8];
    __shared__ float s_scale;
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
