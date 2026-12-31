// Layer kernels of the batched prompt pass: the kernels of layer.cu with a token dimension. Every token is processed by the same code as in the decode path
// (the bodies rq_body, rope_kv_body and attention_body of layer.cu are reused, only the pointers are offset by the token), so the results are bit-identical
// to the token-by-token path. The projection itself is in prefill.cu.
//
// Layout of a batch of T tokens (all row-major, one row per token): the hidden state h [T][cols] F32; the quantized activations [T][ceil(cols / 160) * 160]
// int8 (natural layout, see prefill.cu) with act_sum [T] and act_scale [T]; the projection results [T][rows] int32; the positions pos [T] (the position of
// token t, read on the device as in the decode path).
#include "layer.cu"
#include "ggml_silu.cuh"

// Norm and quantization of T rows, one block per token (see RMS_QUANT_ENTRY in layer.cu): norm != 0 with 256 threads (more blocks in flight than the 512 of the
// decode path), cols <= 256 * MAXPT; norm == 0: 1024 threads. Dynamic shared memory: cols floats.
#define RMS_QUANT_NAT_ENTRY(MAXPT)                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(1024) rms_quant_nat_p##MAXPT(                                                                     \
        float* __restrict__ x, const float* __restrict__ gamma, int8_t* __restrict__ act, int* __restrict__ act_sum, float* __restrict__ act_scale, \
        int cols, float eps, int norm, const int* __restrict__ delta, float ws) {                                                                  \
        extern __shared__ float ys[];                                                                                                              \
        const size_t t = blockIdx.x;                                                                                                               \
        const size_t stride = static_cast<size_t>((cols + 159) / 160) * 160;                                                                       \
        rq_body<MAXPT, true>(x + t * cols, gamma, reinterpret_cast<uint2*>(act + t * stride), act_sum + t, act_scale + t, cols, eps, norm,         \
                             delta ? delta + t * cols : nullptr, ws, ys);                                                                          \
    }
RMS_QUANT_NAT_ENTRY(12)  // cols <= 3072
RMS_QUANT_NAT_ENTRY(16)  // cols <= 4096
RMS_QUANT_NAT_ENTRY(28)  // cols <= 7168
RMS_QUANT_NAT_ENTRY(36)  // cols <= 9216

// Rotary embedding and KV append of T tokens, one block per token; token t is at position pos_dev[t]. qkv: [T][(q_heads + 2 * kv_heads) * head_dim] int32,
// q_out: [T][q_heads * head_dim] F32. The positions of one launch are distinct, so the cache writes do not overlap.
extern "C" __global__ void __launch_bounds__(256) rope_kv_batch(const int* __restrict__ qkv, const float* __restrict__ act_scale, float ws_q, float ws_k,
                                                                float ws_v, const float* __restrict__ cs_all, const int* __restrict__ pos_dev,
                                                                float* __restrict__ q_out, __half* __restrict__ Kc, __half* __restrict__ Vc, int q_heads,
                                                                int kv_heads, int head_dim, int rope_dims, int neox, int cache_len) {
    const size_t t = blockIdx.x;
    rope_kv_body(qkv + t * (q_heads + 2 * kv_heads) * head_dim, act_scale + t, ws_q, ws_k, ws_v, cs_all, pos_dev + t, q_out + t * q_heads * head_dim, Kc, Vc,
                 q_heads, kv_heads, head_dim, rope_dims, neox, cache_len);
}

// Attention of T tokens: the grid is (q_heads, chunks, T); token t attends to the positions 0..pos_dev[t] of the cache, which must hold them (the rope kernel of the
// same batch has written the keys and values of the batch before). q, out: [T][q_heads * HD]; part and arrivals are the workspace of attention_body with one
// slice per token ([T][q_heads * 4 * (HD + 2)] floats, [T][q_heads] counters).
// Threads per block and register budget: the batched grid has thousands of blocks, so more blocks per multiprocessor (more chains in flight) beat the
// large blocks of the decode path where that was measured: 192 threads for the head dimension 128 with both accumulators (attention of a chunk 35..38 %
// shorter on the RTX 4060). The other head dimensions keep the 384 threads and the two blocks per multiprocessor of the decode path (for 256 with the F16
// accumulator every smaller block measured slower). The host launches with the same thread counts (BATCH_ATTENTION_THREADS in prefill_layer.rs).
#define ATTENTION_BATCH_ENTRY(HD, SUFFIX, F32, NTH, ...)                                                                                            \
    extern "C" __global__ void __launch_bounds__(NTH, ##__VA_ARGS__) attention_batch_h##HD##SUFFIX(                                                 \
        const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out, float* __restrict__ part, \
        unsigned* __restrict__ arrivals, int gqa, int cache_len, float scale, const int* __restrict__ pos_dev, int l_chunk, int q_heads,            \
        int sliding_window) {                                                                                                                       \
        const size_t t = blockIdx.z;                                                                                                                \
        attention_body<HD, F32, NTH>(K, V, q + t * q_heads * HD, out + t * q_heads * HD, part + t * q_heads * ATTN_CHUNKS * (HD + 2),               \
                                     arrivals + t * q_heads, gqa, cache_len, scale, pos_dev + t, l_chunk, sliding_window);                          \
    }
ATTENTION_BATCH_ENTRY(32, , false, NT, 2)
ATTENTION_BATCH_ENTRY(64, , false, NT, 2)
ATTENTION_BATCH_ENTRY(128, , false, 192)
ATTENTION_BATCH_ENTRY(256, , false, NT, 2)
ATTENTION_BATCH_ENTRY(32, _f32, true, NT, 2)
ATTENTION_BATCH_ENTRY(64, _f32, true, NT, 2)
ATTENTION_BATCH_ENTRY(128, _f32, true, 192)
ATTENTION_BATCH_ENTRY(256, _f32, true, NT, 2)

extern "C" __global__ void __launch_bounds__(NT) attention_batch_any(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out,
    int gqa, int hd, int cache_len, float scale, const int* __restrict__ pos_dev, int l_chunk, int q_heads, int sliding_window) {
    const size_t t = blockIdx.z;
    attention_any_body<false>(K, V, q + t * q_heads * hd, out + t * q_heads * hd, gqa, hd, cache_len, scale, pos_dev + t, l_chunk, sliding_window);
}

extern "C" __global__ void __launch_bounds__(NT) attention_batch_any_f32(
    const __half* __restrict__ K, const __half* __restrict__ V, const float* __restrict__ q, float* __restrict__ out,
    int gqa, int hd, int cache_len, float scale, const int* __restrict__ pos_dev, int l_chunk, int q_heads, int sliding_window) {
    const size_t t = blockIdx.z;
    attention_any_body<true>(K, V, q + t * q_heads * hd, out + t * q_heads * hd, gqa, hd, cache_len, scale, pos_dev + t, l_chunk, sliding_window);
}

// Gated activation of T tokens: gu [T][2 * inter] int32 (the projection result with the activation sum already subtracted; the rows alternate gate, up),
// v [T][inter] = act(gate) * up with the post-scales (weight scale / act_scale[t]) of the gated epilogue of gemv.cu. Grid (ceil(inter / 256), T).
extern "C" __global__ void __launch_bounds__(256) gated_batch(const int* __restrict__ gu, const float* __restrict__ act_scale, float* __restrict__ v, int inter,
                                                              float ws_gate, float ws_up, int activation) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const float s = act_scale[t];
    const float psg = post_scale(ws_gate, s), psu = post_scale(ws_up, s);
    const int* row = gu + t * 2 * static_cast<size_t>(inter);
    const float g = static_cast<float>(row[2 * i]) * psg, u = static_cast<float>(row[2 * i + 1]) * psu;
    float r;
    if (activation == 0) {
        r = ggml_silu(g) * u;
    } else if (activation == 1) {
        const float p = g > 0.0f ? g : 0.0f;
        r = __fmul_rn(__fmul_rn(p, p), u);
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
        r = a * u;
    }
    v[t * inter + i] = r;
}

// Batched dequantization of `pf.gemm` int32 output (already centered by `act_sum`) into `dst[t * dst_stride + dst_off + i]`.
// Grid (ceil(cols / 256), tokens).
extern "C" __global__ void __launch_bounds__(256) post_scale_copy_batch(const int* __restrict__ raw, const float* __restrict__ act_scale, float ws,
                                                                        float* __restrict__ dst, int dst_stride, int dst_off, int cols) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const float ps = post_scale(ws, act_scale[t]);
    dst[t * static_cast<size_t>(dst_stride) + dst_off + i] = static_cast<float>(raw[t * static_cast<size_t>(cols) + i]) * ps;
}

// Batched gated activation of separately projected gate/up `pf.gemm` outputs with independent `act_scale[t]`.
// activation: 0 = SiLU (SwiGLU), 1 = squared ReLU, 2 = GGML_GELU_FP16 (GeGLU). Grid (ceil(inter / 256), tokens).
extern "C" __global__ void __launch_bounds__(256) post_scale_gated_batch(const int* __restrict__ raw_gate, const float* __restrict__ scale_gate, float ws_gate,
                                                                         const int* __restrict__ raw_up, const float* __restrict__ scale_up, float ws_up,
                                                                         int activation, float* __restrict__ dst, int inter) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const size_t idx = t * static_cast<size_t>(inter) + i;
    const float g = static_cast<float>(raw_gate[idx]) * post_scale(ws_gate, scale_gate[t]);
    const float u = static_cast<float>(raw_up[idx]) * post_scale(ws_up, scale_up[t]);
    float a;
    if (activation == 0) {
        a = ggml_silu(g);
    } else if (activation == 1) {
        const float p = g > 0.0f ? g : 0.0f;
        a = __fmul_rn(p, p);
    } else {
        if (g <= -10.0f) {
            a = 0.0f;
        } else if (g >= 10.0f) {
            a = g;
        } else {
            const float x16 = __half2float(__float2half_rn(g));
            const float y = 0.5f * x16 * (1.0f + tanhf(0.7978845608028654f * x16 * (1.0f + 0.044715f * x16 * x16)));
            a = __half2float(__float2half_rn(y));
        }
    }
    dst[idx] = a * u;
}
