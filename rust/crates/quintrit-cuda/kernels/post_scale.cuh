// The post-scale of a projection of per-tensor-scaled weights: weight scale / activation scale. A vector that quantizes to all zeros (for example the
// embedding row of a token that is all zero) has the activation scale 0, and the CPU runtime then fills the output of the projection with zeros
// (quintrit-runtime, layer.rs). The quotient would be infinite and 0 * infinity is not a number, so the post-scale is 0 in that case: the raw sums and the
// activation sum are zero, so the product is +0.0 as on the CPU.
#pragma once
#include <cuda_runtime.h>

__device__ __forceinline__ float post_scale(float weight_scale, float act_scale) { return act_scale > 0.f ? weight_scale / act_scale : 0.f; }
