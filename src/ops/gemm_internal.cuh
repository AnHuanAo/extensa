// Module: Shared internal header for split GEMM translation units.
// Siblings: gemm.cu (BlasContext, dequant/quant, cublasLt), gemm_blackwell.cu (sm_120a prefill kernels).
// Shared helpers: gemm_internal::{warp_max_f32, opaque_u32} (REDUX.MAX.U32 on sm_80+, opaque reg pin on sm_89+).
// Targets: portable CUDA across sm_61/sm_75/sm_86/sm_89/sm_120a.

#pragma once

#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/l2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace extensa::ops::gemm_internal {

__device__ __forceinline__ float warp_max_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // IEEE-754 non-negative finite floats are strictly order-isomorphic to uint32_t!
    // Single-instruction hardware REDUX.MAX.U32 replaces 5x SHFL.BFLY + 5x FMNMX on sm_80..sm_120a
    // (note: ptxas rejects redux.sync.max.abs.f32 on consumer Blackwell sm_120a, whereas redux.sync.max.u32 is native!).
    const uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
    uint32_t out_bits;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out_bits) : "r"(bits));
    return __uint_as_float(out_bits);
#else
    v = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
    asm("" : "+r"(v));
    return v;
}
#endif

}  // namespace extensa::ops::gemm_internal
