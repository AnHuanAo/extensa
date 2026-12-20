// Module: Shared internal header for split Q6_32 GEMV translation units.
// Siblings: gemv_q6.cu (dense/GDN/QSA/HC), gemv_q6_lmhead.cu (bitplane registry + lm_head).
// Shared helpers: q6_internal::{q6_h2_unpack, mma_q6_chunk16} half2/FP16-TC primitives.
// Cross-TU decls: q6_internal::try_launch_bp_{warp,batch8,gather} (single registry lives in gemv_q6_lmhead.cu).
// Targets: sm_75+ TC paths (sm_61 routed via gemv_sm61.cu).

#pragma once

#include "gemv_common.cuh"

#include <string>

namespace extensa::ops::q6_internal {

// Parallel 3-instruction half2 Q6 unpack: unpacks (even, odd) 6-bit weights simultaneously!
// (Reverted q6_h2_unpack_fma: extra nb0/nb1 registers regressed hc/gdn/qsa by +2.4-4.8% on sm_120a.)
__device__ __forceinline__ uint32_t q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Helper: execute 4 x m16n8k16 FP16 MMA instructions for 16 Q6 weights from (lo0, hi0, sc0) & (lo1, hi1, sc1)!
__device__ __forceinline__ void mma_q6_chunk16(float (&d)[4],
                                               uint2 lo0, uint32_t hi0, __half2 sc0,
                                               uint2 lo1, uint32_t hi1, __half2 sc1,
                                               uint4 xv0, uint4 xv1) {
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x,       hi0 << 4, sc0),
        q6_h2_unpack(lo1.x,       hi1 << 4, sc1),
        q6_h2_unpack(lo0.x >> 4,  hi0 << 2, sc0),
        q6_h2_unpack(lo1.x >> 4,  hi1 << 2, sc1),
        xv0.x, xv0.y);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x >> 8,  hi0,      sc0),
        q6_h2_unpack(lo1.x >> 8,  hi1,      sc1),
        q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0),
        q6_h2_unpack(lo1.x >> 12, hi1 >> 2, sc1),
        xv0.z, xv0.w);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y,       hi0 >> 4, sc0),
        q6_h2_unpack(lo1.y,       hi1 >> 4, sc1),
        q6_h2_unpack(lo0.y >> 4,  hi0 >> 6, sc0),
        q6_h2_unpack(lo1.y >> 4,  hi1 >> 6, sc1),
        xv1.x, xv1.y);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y >> 8,  hi0 >> 8,  sc0),
        q6_h2_unpack(lo1.y >> 8,  hi1 >> 8,  sc1),
        q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0),
        q6_h2_unpack(lo1.y >> 12, hi1 >> 10, sc1),
        xv1.z, xv1.w);
}

bool try_launch_bp_warp(const Q6Matrix& w,
                        const float* x_dev,
                        float* y_dev,
                        dim3 grid,
                        dim3 block,
                        cudaStream_t cs);

bool try_launch_bp_batch8(const Q6Matrix& w,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched);

bool try_launch_bp_gather(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          uint32_t max_rows,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched);

}  // namespace extensa::ops::q6_internal
