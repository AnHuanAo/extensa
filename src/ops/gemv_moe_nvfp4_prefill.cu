// Module: Grouped NVFP4 MoE prefill kernels (f16_tc_n32, W4A4 FP4-TC n32/n64/n128) and grouped dispatcher.
// Siblings: gemv_moe_nvfp4_decode.cu (decode/router/dense); shared header: gemv_moe_nvfp4_internal.cuh.
// Entry points: prefill_fp4_tc_{min_cnt,enabled}, nvfp4_experts_batch_grouped.
// Targets: sm_100+/sm_120a W4A4 FP4-TC wide tiles (n64/n128) and batch>=64 f16_tc_n32; routes smaller
//   decode batches and fallbacks to moe_internal::launch_grouped_* in gemv_moe_nvfp4_decode.cu.

#include "gemv_moe_nvfp4_internal.cuh"
#include "extensa/ops/gemm.hpp"

namespace extensa::ops {
using namespace detail;
using namespace moe_internal;

namespace {

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel:
// Reuses every NVFP4 weight load + FP4->FP16 unpack across 4 x 8 = 32 tokens (4x less GDDR7 traffic & unpack!)
template <bool HasSoftcap, uint32_t SmallCntLimit = 0u, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint16_t* __restrict__ x_f16,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (SmallCntLimit > 0u) {
        if (cnt >= SmallCntLimit) return;
    }
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_up_out[32][32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (x_f16 + static_cast<size_t>(s_tok[tg]) * hidden_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            // Unpack all 4 K=16 weight fragments ONCE and reuse across all 4 x 8-token slices!
            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                s_up_out[lr0][col0] = d[s][0] * sc2;
                s_up_out[lr0][col1] = d[s][1] * sc2;
                s_up_out[lr1][col0] = d[s][2] * sc2;
                s_up_out[lr1][col1] = d[s][3] * sc2;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                if (r0_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[s][0] * sc2, s_up_out[lr0][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[s][1] * sc2, s_up_out[lr0][col1]);
                }
                if (r1_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[s][2] * sc2, s_up_out[lr1][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[s][3] * sc2, s_up_out[lr1][col1]);
                }
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (4x less weight reads!).
template <uint32_t SmallCntLimit = 0u, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ out,
                                           float* __restrict__ acc,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (SmallCntLimit > 0u) {
        if (cnt >= SmallCntLimit) return;
    }
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + tg) * inter_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col0]) * hidden_size + r0, d[s][0] * s_w[col0]);
                if (col1 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col1]) * hidden_size + r0, d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col0]) * hidden_size + r1, d[s][2] * s_w[col0]);
                if (col1 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col1]) * hidden_size + r1, d[s][3] * s_w[col1]);
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Native Blackwell sm_100+/sm_120a W4A4 NVFP4 Tensor Core prefill MoE kernels
// -----------------------------------------------------------------------------
template <int TidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4_tidb(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (TidB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 1};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 2};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    }
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();
#endif
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
    mma_m16n8k64_nvfp4_tidb<0>(d, a0, a1, a2, a3, b0, b1, sA, sB);
}

// Variant with zero C accumulator (lets ptxas substitute RZ with 0 MOVs) for per-K64 block-scaled down_accum.
template <int TidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4_zero_c_tidb(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const float z = 0.0f;
    if constexpr (TidB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else if constexpr (TidB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 1};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else if constexpr (TidB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 2};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 3};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    }
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
#endif

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Quantize one group of 16 floats already in registers (v0..v3) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
[[maybe_unused]] __device__ __forceinline__ void quantize_f32x16_regs_to_nvfp4_hw(
    const float4 v0, const float4 v1, const float4 v2, const float4 v3,
    float amax,
    float inv_row_scale,
    uint32_t* dst_u32_2,
    uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) v0; (void) v1; (void) v2; (void) v3;
    (void) amax; (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();
#endif
}

// Quantize one group of 16 floats (already scaled by inv_row_scale so |v| <= 1536) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
// Uses native Blackwell hardware cvt.rn.satfinite.e2m1x2.f32 (8 instructions for 16 floats!).
[[maybe_unused]] __device__ __forceinline__ void quantize_f32_group16_to_nvfp4_hw(const float* __restrict__ src16,
                                                                 float inv_row_scale,
                                                                 uint32_t* dst_u32_2,
                                                                 uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    const float4 v0 = reinterpret_cast<const float4*>(src16)[0];
    const float4 v1 = reinterpret_cast<const float4*>(src16)[1];
    const float4 v2 = reinterpret_cast<const float4*>(src16)[2];
    const float4 v3 = reinterpret_cast<const float4*>(src16)[3];
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) src16;
    (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();
#endif
}

// Quantize [n_rows, cols] FP32 activations -> packed NVFP4 (data + UE4M3 group-16 scales + FP32 row_scale).
// 1 block of 128 threads per row (for cols <= 2048 -> single-pass register-cached: 0 re-reads of FP32 src!).
__global__ void __launch_bounds__(128)
quantize_f32_rows_to_nvfp4_kernel(const float* __restrict__ src,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const float* row_src = src + static_cast<size_t>(row) * cols;
    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;

    __shared__ float s_max[4];
    if (num_groups <= 128u) {
        float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
        float4 v2 = make_float4(0, 0, 0, 0), v3 = make_float4(0, 0, 0, 0);
        float amax = 0.0f;
        if (tid < num_groups) {
            const float4* p = reinterpret_cast<const float4*>(row_src + tid * 16u);
            v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        }
        const float wmax = warp_max(amax);
        if ((tid & 31u) == 0u) s_max[tid >> 5] = wmax;
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
        const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
        if (tid == 0u) dst_row_scales[row] = row_sc;
        if (tid < num_groups) {
            uint8_t sc_b = 0u;
            quantize_f32x16_regs_to_nvfp4_hw(v0, v1, v2, v3, amax, inv_row_sc, row_dst_u32 + tid * 2u, sc_b);
            row_dst_sc[tid] = sc_b;
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    }
    amax = warp_max(amax);
    if ((tid & 31u) == 0u) s_max[tid >> 5] = amax;
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (tid == 0u) dst_row_scales[row] = row_sc;

    for (uint32_t g = tid; g < num_groups; g += 128u) {
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(row_src + g * 16u, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// Quantize [n_rows, cols] FP16 intermediate activations -> packed NVFP4 (4 warps = 4 rows/block for cols=512!).
[[maybe_unused]] __global__ void __launch_bounds__(128)
quantize_f16_rows_to_nvfp4_kernel(const uint16_t* __restrict__ src_f16,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t n_rows,
                                  uint32_t cols) {
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_rows) return;
    const uint32_t num_groups = cols >> 4;
    const uint16_t* row_src = src_f16 + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float row_amax = warp_max(amax);
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (lane == 0u) dst_row_scales[row] = row_sc;

    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        alignas(16) float buf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            buf[j * 2] = f.x;
            buf[j * 2 + 1] = f.y;
        }
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(buf, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// High-utilization Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU+NVFP4-Quantize kernel (cnt >= 16)!
// - Wide BM=64 x BN=64 x BK=64 tile, 256 threads (8 warps: 4M x 2N, each warp 16x32 computing BOTH Gate & Up!)
// - 3-stage cp.async pipeline (16B coalesced data + 4B scales) with zero-bank-conflict XOR SMEM swizzle
// - Fused SwiGLU + warp-shuffle group-16/block-64 amax + hardware e2m1x2 quantization directly into inter_fp4
//   (eliminates FP16 intermediate writes AND the separate quantize_f16_rows_to_nvfp4 kernel!)
// - Grid: (ceil(inter_size / 64), z_split, num_unique) for L2 weight reuse & straggler load balancing
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_gate_up_fp4_tc_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp4_data,
                                        const uint8_t* __restrict__ x_fp4_scales,
                                        const float* __restrict__ x_row_scales,
                                        uint8_t* __restrict__ inter_fp4_data,
                                        uint8_t* __restrict__ inter_fp4_scales,
                                        uint16_t* __restrict__ inter_f16_blk_scales,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 contiguous rows (1 NVFP4 group!)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 32 contiguous tokens

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t r0 = m0 + w_m * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);

    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t num_k = hidden_size >> 6;
    const uint32_t inter_data_bytes = inter_size >> 1;
    const uint32_t inter_num_groups = inter_size >> 4;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t sw_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t sw_base_u8 = Sc6 ? ((tid < 192u) ? (meta->sc6_bases & 0xFFu) : ((meta->sc6_bases >> 8) & 0xFFu)) : 0u;

    // Precompute per-thread global weight & weight-scale base pointers once for all K & N tiles.
    const uint8_t* g_w_base = nullptr;
    int w_src_bytes = 0;
    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 128u) {
        const uint32_t wr = tid >> 1;
        const uint32_t wch = tid & 1u;
        const bool ok = (m0 + wr < inter_size);
        const uint32_t row_cl = ok ? (m0 + wr) : (inter_size - 1u);
        g_w_base = slot + gate_data_off + static_cast<size_t>(row_cl) * row_data_bytes + wch * 16u;
        w_src_bytes = ok ? 16 : 0;
    } else {
        const uint32_t t2 = tid - 128u;
        const uint32_t wr = t2 >> 1;
        const uint32_t wch = t2 & 1u;
        const bool ok = (m0 + wr < inter_size);
        const uint32_t row_cl = ok ? (m0 + wr) : (inter_size - 1u);
        g_w_base = slot + up_data_off + static_cast<size_t>(row_cl) * row_data_bytes + wch * 16u;
        w_src_bytes = ok ? 16 : 0;

        const uint32_t sr = (tid < 192u) ? (tid - 128u) : (tid - 192u);
        const bool sok = (m0 + sr < inter_size);
        const uint32_t srow_cl = sok ? (m0 + sr) : (inter_size - 1u);
        const uint64_t soff = (tid < 192u) ? gate_scale_off : up_scale_off;
        g_sw_base = slot + soff + static_cast<size_t>(srow_cl) * sw_sc_stride;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 wg[64][2];   // 2048 B
        uint4 wu[64][2];   // 2048 B
        uint4 x[64][2];    // 2048 B
        uint32_t swg[64];  //  256 B
        uint32_t swu[64];  //  256 B
        uint32_t sx[64];   //  256 B
    };
    struct EpiStage {
        alignas(16) uint8_t qdata[64][32];  // 2048 B
        alignas(4) uint8_t qsc[64][4];      //  256 B
        float qblk[64];                     //  256 B
    };
    __shared__ union {
        PipeStage pipe[3];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_x_rsc[64];
    __shared__ float s_gmax[4][64];

    const uint32_t ch0 = (g >> 2) & 1u;
    const uint32_t ch1 = ch0 ^ 1u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        // Precompute per-thread X & X-scale base pointers once for this token tile.
        const uint8_t* g_x_base = nullptr;
        int x_src_bytes = 0;
        const uint8_t* g_sx_base = nullptr;
        int sx_src_bytes = 0;
        if (tid < 128u) {
            const uint32_t xr = tid >> 1;
            const uint32_t xch = tid & 1u;
            const bool xok = (xr < tc);
            const uint32_t xtok = xok ? s_tok[xr] : s_tok[0];
            g_x_base = x_fp4_data + static_cast<size_t>(xtok) * row_data_bytes + xch * 16u;
            x_src_bytes = xok ? 16 : 0;
            if (tid < 64u) {
                const bool sxok = (tid < tc);
                const uint32_t sxtok = sxok ? s_tok[tid] : s_tok[0];
                g_sx_base = x_fp4_scales + static_cast<size_t>(sxtok) * num_groups;
                sx_src_bytes = sxok ? 4 : 0;
            }
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt) {
            const size_t data_off = static_cast<size_t>(kt) * 32u;
            const size_t sc_off = static_cast<size_t>(kt) * 4u;
            if (tid < 128u) {
                const uint32_t r = tid >> 1;
                const uint32_t swz = (tid & 1u) ^ ((r >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].wg[r][swz], g_w_base + data_off, w_src_bytes);
                cp_async_cg_16(&smem.pipe[stage].x[r][swz], g_x_base + data_off, x_src_bytes);
                if (tid < 64u) {
                    cp_async_ca_4(&smem.pipe[stage].sx[tid], g_sx_base + sc_off, sx_src_bytes);
                }
            } else {
                const uint32_t t2 = tid - 128u;
                const uint32_t r = t2 >> 1;
                const uint32_t swz = (t2 & 1u) ^ ((r >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].wu[r][swz], g_w_base + data_off, w_src_bytes);
                if (tid < 192u) {
                    if constexpr (Sc6) {
                        smem.pipe[stage].swg[tid - 128u] = sw_src_bytes
                            ? sc6_load_4_u32(g_sw_base + static_cast<size_t>(kt) * 3u, sw_base_u8)
                            : 0u;
                    } else {
                        cp_async_ca_4(&smem.pipe[stage].swg[tid - 128u], g_sw_base + sc_off, sw_src_bytes);
                    }
                } else {
                    if constexpr (Sc6) {
                        smem.pipe[stage].swu[tid - 192u] = sw_src_bytes
                            ? sc6_load_4_u32(g_sw_base + static_cast<size_t>(kt) * 3u, sw_base_u8)
                            : 0u;
                    } else {
                        cp_async_ca_4(&smem.pipe[stage].swu[tid - 192u], g_sw_base + sc_off, sw_src_bytes);
                    }
                }
            }
        };

        // 3-stage cp.async prologue (2 stages in flight, 1 barrier per K=64 step).
        issue_stage(0u, 0u);
        cp_async_commit();
        if (1u < num_k) {
            issue_stage(1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float dg[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        float du[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        uint32_t cur_st = 0u;
        uint32_t load_st = 2u;
        for (uint32_t kt = 0u; kt < num_k; ++kt) {
            if (kt + 2u < num_k) {
                issue_stage(load_st, kt + 2u);
            }
            cp_async_commit();

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t mrs = mr0 + (c & 1u) * 8u;
                const uint32_t ag0 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch0])[c];
                const uint32_t ag1 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch0])[c];
                const uint32_t ag2 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch1])[c];
                const uint32_t ag3 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch1])[c];
                const uint32_t sAg = st.swg[mrs];

                const uint32_t au0 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch0])[c];
                const uint32_t au1 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch0])[c];
                const uint32_t au2 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch1])[c];
                const uint32_t au3 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch1])[c];
                const uint32_t sAu = st.swu[mrs];

                const uint32_t sB = st.sx[base_n + c * 8u + g];

                // Unconditional 8x back-to-back OMMA (out-of-bounds tokens >= tc are zero-filled by cp.async!).
                {
                    const uint32_t tr = base_n + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<0>(dg[0], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<0>(du[0], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 8u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<1>(dg[1], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<1>(du[1], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 16u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<2>(dg[2], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<2>(du[2], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 24u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<3>(dg[3], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<3>(du[3], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
            }

            cur_st = (cur_st == 2u) ? 0u : (cur_st + 1u);
            load_st = (load_st == 2u) ? 0u : (load_st + 1u);
            cp_async_wait<1>();
            __syncthreads();
        }
        cp_async_wait<0>();

        // Fused Epilogue: SwiGLU + intra-warp group-16 amax + CTA block-64 amax + hardware NVFP4 quantize!
        auto swiglu_f32 = [&](float gv, float uv) -> float {
            if constexpr (HasSoftcap) {
                return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
            } else {
                return (gv / (1.0f + expf(-gv))) * uv;
            }
        };

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;
            const bool c0_ok = (col0 < tc);
            const bool c1_ok = (col1 < tc);
            const float xsc0 = c0_ok ? s_x_rsc[col0] : 0.0f;
            const float xsc1 = c1_ok ? s_x_rsc[col1] : 0.0f;
            const float gsc0 = xsc0 * g_sc2, usc0 = xsc0 * u_sc2;
            const float gsc1 = xsc1 * g_sc2, usc1 = xsc1 * u_sc2;

            dg[s][0] = (r0_ok && c0_ok) ? swiglu_f32(dg[s][0] * gsc0, du[s][0] * usc0) : 0.0f;
            dg[s][1] = (r0_ok && c1_ok) ? swiglu_f32(dg[s][1] * gsc1, du[s][1] * usc1) : 0.0f;
            dg[s][2] = (r1_ok && c0_ok) ? swiglu_f32(dg[s][2] * gsc0, du[s][2] * usc0) : 0.0f;
            dg[s][3] = (r1_ok && c1_ok) ? swiglu_f32(dg[s][3] * gsc1, du[s][3] * usc1) : 0.0f;

            float gm0 = fmaxf(fabsf(dg[s][0]), fabsf(dg[s][2]));
            float gm1 = fmaxf(fabsf(dg[s][1]), fabsf(dg[s][3]));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 4));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 8));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 16));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 4));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 8));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 16));
            if (g == 0u) {
                s_gmax[w_m][col0] = gm0;
                s_gmax[w_m][col1] = gm1;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;

            const float v0_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][0], 4);
            const float v0_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][2], 4);
            const float v1_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][1], 4);
            const float v1_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][3], 4);

            if ((g & 1u) == 0u) {
                const uint32_t pair_idx = g >> 1;
                if (col0 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col0], s_gmax[1][col0]),
                                             fmaxf(s_gmax[2][col0], s_gmax[3][col0]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col0] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    const uint8_t blo = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][0] * inv, v0_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    const uint8_t bhi = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][2] * inv, v0_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col0][w_m * 8u + pair_idx] = blo;
                    smem.epi.qdata[col0][w_m * 8u + 4u + pair_idx] = bhi;
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col0][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col0] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
                if (col1 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col1], s_gmax[1][col1]),
                                             fmaxf(s_gmax[2][col1], s_gmax[3][col1]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col1] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    const uint8_t blo = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][1] * inv, v1_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    const uint8_t bhi = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][3] * inv, v1_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col1][w_m * 8u + pair_idx] = blo;
                    smem.epi.qdata[col1][w_m * 8u + 4u + pair_idx] = bhi;
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col1][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col1] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
            }
        }
#else
        __trap();
#endif
        __syncthreads();

        // Coalesced global stores: 128 threads x 16B data + 64 threads x 4B scales + 64 threads x 4B block scales.
        if (tid < 128u) {
            const uint32_t t = tid >> 1;
            const uint32_t half = tid & 1u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<uint4*>(inter_fp4_data + p * inter_data_bytes + (m0 >> 1))[half] =
                    reinterpret_cast<const uint4*>(&smem.epi.qdata[t][0])[half];
            }
        } else if (tid < 192u) {
            const uint32_t t = tid - 128u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                *reinterpret_cast<uint32_t*>(inter_fp4_scales + p * inter_num_groups + (m0 >> 4)) =
                    *reinterpret_cast<const uint32_t*>(&smem.epi.qsc[t][0]);
            }
        } else {
            const uint32_t t = tid - 192u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<float*>(inter_f16_blk_scales + p * inter_size)[m0 >> 6] = smem.epi.qblk[t];
            }
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
}

// High-utilization Blackwell sm_120a W4A4 FP4 Tensor Core Down + Coalesced Vectorized Atomic Accumulate (cnt >= 16)!
// - Wide BM=128 x BN=64 x BK=64 tile, 256 threads (8 warps: 4M x 2N, each warp 32x32)
// - 3-stage cp.async pipeline with zero-bank-conflict XOR SMEM swizzle
// - Per-K64 block-scale fusion directly from inter_f16_blk_scales (zero intermediate FP16 round-trip!)
// - SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue
// - Grid: (ceil(hidden_size / 128), z_split, num_unique) for L2 weight reuse & zero intra-expert atomic contention
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_down_accum_fp4_tc_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint8_t* __restrict__ inter_fp4_data,
                                           const uint8_t* __restrict__ inter_fp4_scales,
                                           const uint16_t* __restrict__ inter_f16_blk_scales,
                                           float* __restrict__ out,
                                           float* __restrict__ acc,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 32 rows/warp (2 x m16)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 32 tokens/warp (4 x n8)

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t num_k = inter_size >> 6;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t d_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t d_base_u8 = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    // Precompute global W_down data base pointer once for all K & N tiles.
    const uint32_t wr = tid >> 1;
    const uint32_t wch = tid & 1u;
    const bool w_ok = (m0 + wr < hidden_size);
    const uint32_t wrow_cl = w_ok ? (m0 + wr) : (hidden_size - 1u);
    const uint8_t* g_wd_base = slot + down_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + wch * 16u;
    const int wd_src_bytes = w_ok ? 16 : 0;

    struct PipeStage {
        uint4 wd[128][2];   // 4096 B
        uint4 in[64][2];    // 2048 B
        uint32_t swd[128];  //  512 B
        uint32_t sin[64];   //  256 B
    };
    __shared__ union {
        PipeStage pipe[3];         // 20736 B
        float out_tile[32][132];   // 16896 B (0 bank conflicts!)
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_w[64];
    __shared__ float s_blk_sc[8][64];  // 2048 B ([k_sub][tok], float2-aligned, 0 bank conflicts!)

    const uint32_t ch0 = (g >> 2) & 1u;
    const uint32_t ch1 = ch0 ^ 1u;
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * d_sc2;
        }
        __syncthreads();

        // Unified aux pointer: tid < 128 holds inter_fp4_data base; tid >= 128 holds down_scale base (0 spills @ 80 regs!).
        const uint8_t* g_aux_base = nullptr;
        int aux_src_bytes = 0;
        if (tid < 128u) {
            const uint32_t ir = tid >> 1;
            const uint32_t ich = tid & 1u;
            const bool iok = (ir < tc);
            const size_t p_cl = static_cast<size_t>(off + t0 + (iok ? ir : 0u));
            g_aux_base = inter_fp4_data + p_cl * row_data_bytes + ich * 16u;
            aux_src_bytes = iok ? 16 : 0;
        } else {
            const uint32_t sr = tid - 128u;
            const bool sok = (m0 + sr < hidden_size);
            const uint32_t srow_cl = sok ? (m0 + sr) : (hidden_size - 1u);
            g_aux_base = slot + down_scale_off + static_cast<size_t>(srow_cl) * d_sc_stride;
            aux_src_bytes = sok ? 4 : 0;
        }

        auto load_blk_scales = [&](uint32_t k_chunk_base) {
#pragma unroll
            for (uint32_t idx = tid; idx < 512u; idx += 256u) {
                const uint32_t t = idx >> 3;
                const uint32_t kb = idx & 7u;
                float v = 0.0f;
                if (t < tc && (k_chunk_base + kb) < num_k) {
                    const size_t p = static_cast<size_t>(off + t0 + t);
                    const float* bptr = reinterpret_cast<const float*>(inter_f16_blk_scales + p * inter_size);
                    v = bptr[k_chunk_base + kb] * s_w[t];
                }
                s_blk_sc[kb][t] = v;
            }
        };

        auto issue_stage = [&](uint32_t stage, uint32_t kt) {
            const size_t data_off = static_cast<size_t>(kt) * 32u;
            const size_t sc_off = static_cast<size_t>(kt) * 4u;
            const uint32_t wswz = wch ^ ((wr >> 2) & 1u);
            cp_async_cg_16(&smem.pipe[stage].wd[wr][wswz], g_wd_base + data_off, wd_src_bytes);
            if (tid < 128u) {
                const uint32_t ir = tid >> 1;
                const uint32_t iswz = (tid & 1u) ^ ((ir >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].in[ir][iswz], g_aux_base + data_off, aux_src_bytes);
                if (tid < 64u) {
                    const bool siok = (tid < tc);
                    const size_t sp_cl = static_cast<size_t>(off + t0 + (siok ? tid : 0u));
                    cp_async_ca_4(&smem.pipe[stage].sin[tid],
                                  inter_fp4_scales + sp_cl * num_groups + sc_off,
                                  siok ? 4 : 0);
                }
            } else {
                if constexpr (Sc6) {
                    smem.pipe[stage].swd[tid - 128u] = aux_src_bytes
                        ? sc6_load_4_u32(g_aux_base + static_cast<size_t>(kt) * 3u, d_base_u8)
                        : 0u;
                } else {
                    cp_async_ca_4(&smem.pipe[stage].swd[tid - 128u], g_aux_base + sc_off, aux_src_bytes);
                }
            }
        };

        // Load first 8 K64 block scales (covers all of inter_size=512 in 1 shot!) + 3-stage cp.async prologue.
        load_blk_scales(0u);
        issue_stage(0u, 0u);
        cp_async_commit();
        if (1u < num_k) {
            issue_stage(1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

        uint32_t cur_st = 0u;
        uint32_t load_st = 2u;
        for (uint32_t kt = 0u; kt < num_k; ++kt) {
            if (num_k > 8u && kt > 0u && (kt & 7u) == 0u) {
                load_blk_scales(kt);
                __syncthreads();
            }
            if (kt + 2u < num_k) {
                issue_stage(load_st, kt + 2u);
            }
            cp_async_commit();

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t k_sub = kt & 7u;
                const uint32_t sc_off_m = (c & 1u) * 8u;
                const uint32_t sB = st.sin[base_n + c * 8u + g];

                // Process m=0 then m=1 (reusing 5 A-fragment regs -> <= 80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM!),
                // ping-ponging tA/tB across s=0..3 to hide OMMA latency!
                auto run_m_tile = [&](uint32_t m_idx, uint32_t mr0, uint32_t mr1) {
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch0])[c];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&st.wd[mr1][ch0])[c];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch1])[c];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&st.wd[mr1][ch1])[c];
                    const uint32_t sA = st.swd[mr0 + sc_off_m];

                    float tA[4], tB[4];
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<0>(tA, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<1>(tB, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 2u * c]);
                        d[m_idx][0][0] = fmaf(tA[0], bs.x, d[m_idx][0][0]);
                        d[m_idx][0][1] = fmaf(tA[1], bs.y, d[m_idx][0][1]);
                        d[m_idx][0][2] = fmaf(tA[2], bs.x, d[m_idx][0][2]);
                        d[m_idx][0][3] = fmaf(tA[3], bs.y, d[m_idx][0][3]);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<2>(tA, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 8u + 2u * c]);
                        d[m_idx][1][0] = fmaf(tB[0], bs.x, d[m_idx][1][0]);
                        d[m_idx][1][1] = fmaf(tB[1], bs.y, d[m_idx][1][1]);
                        d[m_idx][1][2] = fmaf(tB[2], bs.x, d[m_idx][1][2]);
                        d[m_idx][1][3] = fmaf(tB[3], bs.y, d[m_idx][1][3]);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<3>(tB, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 16u + 2u * c]);
                        d[m_idx][2][0] = fmaf(tA[0], bs.x, d[m_idx][2][0]);
                        d[m_idx][2][1] = fmaf(tA[1], bs.y, d[m_idx][2][1]);
                        d[m_idx][2][2] = fmaf(tA[2], bs.x, d[m_idx][2][2]);
                        d[m_idx][2][3] = fmaf(tA[3], bs.y, d[m_idx][2][3]);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 24u + 2u * c]);
                        d[m_idx][3][0] = fmaf(tB[0], bs.x, d[m_idx][3][0]);
                        d[m_idx][3][1] = fmaf(tB[1], bs.y, d[m_idx][3][1]);
                        d[m_idx][3][2] = fmaf(tB[2], bs.x, d[m_idx][3][2]);
                        d[m_idx][3][3] = fmaf(tB[3], bs.y, d[m_idx][3][3]);
                    }
                };
                run_m_tile(0u, m0_r0, m0_r1);
                run_m_tile(1u, m1_r0, m1_r1);
            }

            cur_st = (cur_st == 2u) ? 0u : (cur_st + 1u);
            load_st = (load_st == 2u) ? 0u : (load_st + 1u);
            cp_async_wait<1>();
            __syncthreads();
        }
        cp_async_wait<0>();

        // SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue (2 halves of 32 tokens).
        const uint32_t r2_off = (tid & 63u) * 2u;  // 0, 2, 4, ..., 126 (64 threads cover 128 floats via float2!)
        const uint32_t t_lane = tid >> 6;          // 0..3 -> 4 tokens per loop iteration!
        const uint32_t row_out = m0 + r2_off;
        const bool row_ok = (row_out < hidden_size);

        for (uint32_t half = 0u; half < 2u; ++half) {
            if (half * 32u >= tc) break;
            const uint32_t h_tc = (tc - half * 32u < 32u) ? (tc - half * 32u) : 32u;
            if (w_n == half) {
#pragma unroll
                for (uint32_t m = 0u; m < 2u; ++m) {
                    const uint32_t lr0 = w_m * 32u + m * 16u + g;
                    const uint32_t lr1 = lr0 + 8u;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t lc0 = s * 8u + 2u * c;
                        const uint32_t lc1 = lc0 + 1u;
                        smem.out_tile[lc0][lr0] = d[m][s][0];
                        smem.out_tile[lc1][lr0] = d[m][s][1];
                        smem.out_tile[lc0][lr1] = d[m][s][2];
                        smem.out_tile[lc1][lr1] = d[m][s][3];
                    }
                }
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t lt = t_lane; lt < h_tc; lt += 4u) {
                    const uint32_t tok = s_tok[half * 32u + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    detail::moe_out_add2(out, acc, static_cast<size_t>(tok) * hidden_size + row_out, v.x, v.y);
                }
            }
            if ((half == 0u && tc > 32u) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
}

// Ultra-wide Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU+NVFP4-Quantize kernel (BM=64, BN=128, BK=128)!
// - 256 threads (8 warps: 4M x 2N, each warp 16x64 computing BOTH Gate & Up -> 32 OMMAs per barrier, 227.6 FLOPs/B!)
// - 2-stage cp.async pipeline (16B coalesced data + 8B scales) with 2-bit XOR SMEM swizzle (0 bank conflicts)
// - Fused SwiGLU + warp-shuffle group-16/block-64 NVFP4 quantize directly into inter_fp4
// - Requires hidden_size % 128 == 0 && inter_size % 128 == 0; handles any cnt >= 8!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
nvfp4_grouped_gate_up_fp4_tc_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
                                         const uint32_t* __restrict__ unique_off,
                                         const uint32_t* __restrict__ unique_cnt,
                                         const uint32_t* __restrict__ pair_tok,
                                         const uint8_t* __restrict__ x_fp4_data,
                                         const uint8_t* __restrict__ x_fp4_scales,
                                         const float* __restrict__ x_row_scales,
                                         uint8_t* __restrict__ inter_fp4_data,
                                         uint8_t* __restrict__ inter_fp4_scales,
                                         uint16_t* __restrict__ inter_f16_blk_scales,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t gate_data_off,
                                         uint64_t gate_scale_off,
                                         uint64_t up_data_off,
                                         uint64_t up_scale_off,
                                         uint64_t meta_off,
                                         float gate_softcap = 0.0f,
                                         float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 contiguous rows (1 NVFP4 group!)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 64 contiguous tokens (8 x n8 slices!)

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t r0 = m0 + w_m * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);

    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t num_k128 = hidden_size >> 7;
    const uint32_t inter_data_bytes = inter_size >> 1;
    const uint32_t inter_num_groups = inter_size >> 4;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t sw_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t sw_base_u8 = Sc6 ? ((tid < 64u) ? (meta->sc6_bases & 0xFFu) : ((meta->sc6_bases >> 8) & 0xFFu)) : 0u;

    // 256 threads: each loads 1x16B of Wg (r=tid>>2, ch=tid&3) and 1x16B of Wu (same r, ch).
    const uint32_t lr = tid >> 2;        // 0..63
    const uint32_t lch = tid & 3u;       // 0..3
    const uint32_t lswz = lch ^ ((lr >> 1) & 3u);
    const bool w_ok = (m0 + lr < inter_size);
    const uint32_t wrow_cl = w_ok ? (m0 + lr) : (inter_size - 1u);
    const uint8_t* g_wg_base = slot + gate_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + lch * 16u;
    const uint8_t* g_wu_base = slot + up_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + lch * 16u;
    const int w_src_bytes = w_ok ? 16 : 0;

    struct PipeStage {
        uint4 wg[64][4];   // 4096 B
        uint4 wu[64][4];   // 4096 B
        uint4 x[128][4];   // 8192 B
        uint2 swg[64];     //  512 B (2 x uint32 for kk=0,1)
        uint2 swu[64];     //  512 B
        uint2 sx[128];     // 1024 B
    };  // 18432 B -> 2 stages = 36864 B!
    struct EpiStage {
        alignas(16) uint8_t qdata[128][32];  // 4096 B
        alignas(4) uint8_t qsc[128][4];      //  512 B
        float qblk[128];                     //  512 B
    };
    __shared__ union {
        PipeStage pipe[2];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_x_rsc[128];
    __shared__ float s_gmax[4][128];  // 2048 B -> Total SMEM = 39936 B (2 CTAs/SM = 79.9 KB <= 100 KB!)

    const uint32_t swz_g = (g >> 1) & 3u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t mrs = mr0 + (c & 1u) * 8u;
    const uint32_t base_n = w_n * 64u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        // Precompute per-thread X (2 rows: lr and lr+64) and unified 8B scale pointer (tid<64 sWg, 64..127 sWu, 128..255 sX).
        const bool x0_ok = (lr < tc);
        const bool x1_ok = (lr + 64u < tc);
        const uint8_t* g_x0_base = x_fp4_data + static_cast<size_t>(x0_ok ? s_tok[lr] : s_tok[0]) * row_data_bytes + lch * 16u;
        const uint8_t* g_x1_base = x_fp4_data + static_cast<size_t>(x1_ok ? s_tok[lr + 64u] : s_tok[0]) * row_data_bytes + lch * 16u;
        const int x0_src_bytes = x0_ok ? 16 : 0;
        const int x1_src_bytes = x1_ok ? 16 : 0;

        const uint8_t* g_sc_base = nullptr;
        int sc_src_bytes = 0;
        if (tid < 64u) {
            const bool ok = (m0 + tid < inter_size);
            g_sc_base = slot + gate_scale_off + static_cast<size_t>(ok ? (m0 + tid) : (inter_size - 1u)) * sw_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else if (tid < 128u) {
            const uint32_t r = tid - 64u;
            const bool ok = (m0 + r < inter_size);
            g_sc_base = slot + up_scale_off + static_cast<size_t>(ok ? (m0 + r) : (inter_size - 1u)) * sw_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else {
            const uint32_t t = tid - 128u;
            const bool ok = (t < tc);
            g_sc_base = x_fp4_scales + static_cast<size_t>(ok ? s_tok[t] : s_tok[0]) * num_groups;
            sc_src_bytes = ok ? 8 : 0;
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt128) {
            const size_t data_off = static_cast<size_t>(kt128) * 64u;
            const size_t sc_off = static_cast<size_t>(kt128) * 8u;
            cp_async_cg_16(&smem.pipe[stage].wg[lr][lswz], g_wg_base + data_off, w_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].wu[lr][lswz], g_wu_base + data_off, w_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].x[lr][lswz], g_x0_base + data_off, x0_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].x[lr + 64u][lswz], g_x1_base + data_off, x1_src_bytes);
            if (tid < 64u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swg[tid] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, sw_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swg[tid], g_sc_base + sc_off, sc_src_bytes);
                }
            } else if (tid < 128u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swu[tid - 64u] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, sw_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swu[tid - 64u], g_sc_base + sc_off, sc_src_bytes);
                }
            } else {
                cp_async_ca_8(&smem.pipe[stage].sx[tid - 128u], g_sc_base + sc_off, sc_src_bytes);
            }
        };

        // 2-stage double-buffered cp.async prologue
        issue_stage(0u, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float dg[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                          {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        float du[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                          {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        const bool has_hi32 = (base_n + 32u < tc);
        for (uint32_t kt = 0u; kt < num_k128; ++kt) {
            const uint32_t cur_st = kt & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kt + 1u < num_k128) {
                issue_stage(nxt_st, kt + 1u);
                cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                auto compute_k64 = [&](uint32_t ch_a, uint32_t ch_b, bool is_k1) {
                    const uint32_t ag0 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch_a])[c];
                    const uint32_t ag1 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch_a])[c];
                    const uint32_t ag2 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch_b])[c];
                    const uint32_t ag3 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch_b])[c];
                    const uint32_t sAg = is_k1 ? st.swg[mrs].y : st.swg[mrs].x;

                    const uint32_t au0 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch_a])[c];
                    const uint32_t au1 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch_a])[c];
                    const uint32_t au2 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch_b])[c];
                    const uint32_t au3 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch_b])[c];
                    const uint32_t sAu = is_k1 ? st.swu[mrs].y : st.swu[mrs].x;

                    const uint32_t sB0 = is_k1 ? st.sx[base_n + c * 8u + g].y : st.sx[base_n + c * 8u + g].x;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<0>(dg[0], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<0>(du[0], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<1>(dg[1], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<1>(du[1], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<2>(dg[2], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<2>(du[2], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<3>(dg[3], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<3>(du[3], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    if (has_hi32) {
                        const uint32_t sB1 = is_k1 ? st.sx[base_n + 32u + c * 8u + g].y : st.sx[base_n + 32u + c * 8u + g].x;
                        {
                            const uint32_t tr = base_n + 32u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<0>(dg[4], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<0>(du[4], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 40u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<1>(dg[5], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<1>(du[5], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 48u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<2>(dg[6], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<2>(du[6], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 56u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<3>(dg[7], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<3>(du[7], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                    }
                };
                compute_k64(0u ^ swz_g, 1u ^ swz_g, false);
                compute_k64(2u ^ swz_g, 3u ^ swz_g, true);
            }

            if (kt + 1u < num_k128) {
                cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Fused Epilogue: SwiGLU + group-16/block-64 amax + hardware NVFP4 quantize for 128 tokens!
        auto swiglu_f32 = [&](float gv, float uv) -> float {
            if constexpr (HasSoftcap) {
                return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
            } else {
                return (gv / (1.0f + expf(-gv))) * uv;
            }
        };

#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;
            const bool c0_ok = (col0 < tc);
            const bool c1_ok = (col1 < tc);
            const float xsc0 = c0_ok ? s_x_rsc[col0] : 0.0f;
            const float xsc1 = c1_ok ? s_x_rsc[col1] : 0.0f;
            const float gsc0 = xsc0 * g_sc2, usc0 = xsc0 * u_sc2;
            const float gsc1 = xsc1 * g_sc2, usc1 = xsc1 * u_sc2;

            dg[s][0] = (r0_ok && c0_ok) ? swiglu_f32(dg[s][0] * gsc0, du[s][0] * usc0) : 0.0f;
            dg[s][1] = (r0_ok && c1_ok) ? swiglu_f32(dg[s][1] * gsc1, du[s][1] * usc1) : 0.0f;
            dg[s][2] = (r1_ok && c0_ok) ? swiglu_f32(dg[s][2] * gsc0, du[s][2] * usc0) : 0.0f;
            dg[s][3] = (r1_ok && c1_ok) ? swiglu_f32(dg[s][3] * gsc1, du[s][3] * usc1) : 0.0f;

            float gm0 = fmaxf(fabsf(dg[s][0]), fabsf(dg[s][2]));
            float gm1 = fmaxf(fabsf(dg[s][1]), fabsf(dg[s][3]));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 4));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 8));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 16));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 4));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 8));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 16));
            if (g == 0u) {
                s_gmax[w_m][col0] = gm0;
                s_gmax[w_m][col1] = gm1;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;

            const float v0_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][0], 4);
            const float v0_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][2], 4);
            const float v1_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][1], 4);
            const float v1_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][3], 4);

            if ((g & 1u) == 0u) {
                const uint32_t pair_idx = g >> 1;
                if (col0 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col0], s_gmax[1][col0]),
                                             fmaxf(s_gmax[2][col0], s_gmax[3][col0]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col0] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    smem.epi.qdata[col0][w_m * 8u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][0] * inv, v0_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col0][w_m * 8u + 4u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][2] * inv, v0_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col0][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col0] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
                if (col1 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col1], s_gmax[1][col1]),
                                             fmaxf(s_gmax[2][col1], s_gmax[3][col1]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col1] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    smem.epi.qdata[col1][w_m * 8u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][1] * inv, v1_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col1][w_m * 8u + 4u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][3] * inv, v1_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col1][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col1] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
            }
        }
#else
        __trap();
#endif
        __syncthreads();

        // Coalesced global stores: all 256 threads write 128 x 32B data + 128 x 4B scales + 128 x 4B block scales!
        {
            const uint32_t t = tid >> 1;
            const uint32_t half = tid & 1u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<uint4*>(inter_fp4_data + p * inter_data_bytes + (m0 >> 1))[half] =
                    reinterpret_cast<const uint4*>(&smem.epi.qdata[t][0])[half];
            }
        }
        if (tid < 128u) {
            if (tid < tc) {
                const size_t p = static_cast<size_t>(off + t0 + tid);
                *reinterpret_cast<uint32_t*>(inter_fp4_scales + p * inter_num_groups + (m0 >> 4)) =
                    *reinterpret_cast<const uint32_t*>(&smem.epi.qsc[tid][0]);
            }
        } else {
            const uint32_t t = tid - 128u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<float*>(inter_f16_blk_scales + p * inter_size)[m0 >> 6] = smem.epi.qblk[t];
            }
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
}

// Ultra-wide Blackwell sm_120a W4A4 FP4 Tensor Core Down + Coalesced float2 Atomic Accumulate (BM=64, BN=128, BK=128)!
// - 256 threads (8 warps: 4M x 2N, each warp 16x64 -> 32 acc regs -> <= 80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM!)
// - 2-stage cp.async pipeline (16B coalesced data + 8B scales) with 2-bit XOR SMEM swizzle (0 bank conflicts)
// - 2-deep tA/tB OMMA/FFMA ping-pong hides 100% of OMMA latency; 2-half coalesced float2 atomicAdd epilogue!
// - Requires inter_size % 128 == 0 (handles any hidden_size % 64 == 0 and any cnt >= 8!)
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_down_accum_fp4_tc_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
                                            const uint32_t* __restrict__ unique_off,
                                            const uint32_t* __restrict__ unique_cnt,
                                            const uint32_t* __restrict__ pair_tok,
                                            const float* __restrict__ pair_w,
                                            const uint8_t* __restrict__ inter_fp4_data,
                                            const uint8_t* __restrict__ inter_fp4_scales,
                                            const uint16_t* __restrict__ inter_f16_blk_scales,
                                            float* __restrict__ out,
                                            float* __restrict__ acc,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t down_data_off,
                                            uint64_t down_scale_off,
                                            uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 rows/warp (1 x m16)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 64 tokens/warp (8 x n8)

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t num_k64 = inter_size >> 6;
    const uint32_t num_k128 = inter_size >> 7;

    const uint8_t* slot = unique_slots[u_idx];

    // 256 threads load 1x16B of W_down (64x64B = 256 x 16B) and 2x16B of inter_fp4 (128x64B = 512 x 16B).
    const uint32_t lr = tid >> 2;        // 0..63
    const uint32_t lch = tid & 3u;       // 0..3
    const uint32_t lswz = lch ^ ((lr >> 1) & 3u);
    const bool wd_ok = (m0 + lr < hidden_size);
    const uint8_t* g_wd_base = slot + down_data_off + static_cast<size_t>(wd_ok ? (m0 + lr) : (hidden_size - 1u)) * row_data_bytes + lch * 16u;
    const int wd_src_bytes = wd_ok ? 16 : 0;

    struct PipeStage {
        uint4 wd[64][4];   // 4096 B
        uint4 in[128][4];  // 8192 B
        uint2 swd[64];     //  512 B
        uint2 sin[128];    // 1024 B
    };  // 13824 B -> 2 stages = 27648 B!
    __shared__ union {
        PipeStage pipe[2];
        float out_tile[64][68];  // 17408 B (stride 68 = 4 mod 32 -> 0 bank conflicts on writes & float2 reads!)
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_w[128];
    __shared__ float s_blk_sc[8][128];  // 4096 B -> Total SMEM = 32768 B (3 CTAs/SM = 98.3 KB <= 100 KB!)

    const uint32_t swz_g = (g >> 1) & 3u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t base_n = w_n * 64u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * meta->down_weight_scale2;
        }
        __syncthreads();

        auto load_blk_scales = [&](uint32_t k64_chunk_base) {
#pragma unroll 1
            for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
                const uint32_t t = idx >> 3;
                const uint32_t kb = idx & 7u;
                float v = 0.0f;
                if (t < tc && (k64_chunk_base + kb) < num_k64) {
                    const size_t p = static_cast<size_t>(off + t0 + t);
                    const float* bptr = reinterpret_cast<const float*>(inter_f16_blk_scales + p * inter_size);
                    v = bptr[k64_chunk_base + kb] * s_w[t];
                }
                s_blk_sc[kb][t] = v;
            }
        };

        const bool i0_ok = (lr < tc);
        const bool i1_ok = (lr + 64u < tc);
        const uint8_t* g_in0_base = inter_fp4_data + static_cast<size_t>(off + t0 + (i0_ok ? lr : 0u)) * row_data_bytes + lch * 16u;
        const size_t in1_delta = i1_ok ? (static_cast<size_t>(64u) * row_data_bytes) : 0u;
        const int i0_src_bytes = i0_ok ? 16 : 0;
        const int i1_src_bytes = i1_ok ? 16 : 0;

        const uint32_t d_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
        const uint32_t d_base_u8 = Sc6 ? ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu) : 0u;
        const uint8_t* g_sc_base = nullptr;
        int sc_src_bytes = 0;
        if (tid < 64u) {
            const bool ok = (m0 + tid < hidden_size);
            g_sc_base = slot + down_scale_off + static_cast<size_t>(ok ? (m0 + tid) : (hidden_size - 1u)) * d_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else if (tid >= 128u) {
            const uint32_t t = tid - 128u;
            const bool ok = (t < tc);
            g_sc_base = inter_fp4_scales + static_cast<size_t>(off + t0 + (ok ? t : 0u)) * num_groups;
            sc_src_bytes = ok ? 8 : 0;
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt128) {
            const size_t data_off = static_cast<size_t>(kt128) * 64u;
            const size_t sc_off = static_cast<size_t>(kt128) * 8u;
            cp_async_cg_16(&smem.pipe[stage].wd[lr][lswz], g_wd_base + data_off, wd_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].in[lr][lswz], g_in0_base + data_off, i0_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].in[lr + 64u][lswz], g_in0_base + in1_delta + data_off, i1_src_bytes);
            if (tid < 64u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swd[tid] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, d_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swd[tid], g_sc_base + sc_off, sc_src_bytes);
                }
            } else if (tid >= 128u) {
                cp_async_ca_8(&smem.pipe[stage].sin[tid - 128u], g_sc_base + sc_off, sc_src_bytes);
            }
        };

        load_blk_scales(0u);
        issue_stage(0u, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float d[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                         {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        for (uint32_t kt = 0u; kt < num_k128; ++kt) {
            const uint32_t k64_base = kt * 2u;
            if (num_k64 > 8u && k64_base > 0u && (k64_base & 7u) == 0u) {
                load_blk_scales(k64_base);
                __syncthreads();
            }
            const uint32_t cur_st = kt & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kt + 1u < num_k128) {
                issue_stage(nxt_st, kt + 1u);
                cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
#pragma unroll 1
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    const uint32_t ch_a = (kk * 2u) ^ swz_g;
                    const uint32_t ch_b = (kk * 2u + 1u) ^ swz_g;
                    const uint32_t k_sub = (k64_base + kk) & 7u;
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch_a])[c];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&st.wd[mr0 + 8u][ch_a])[c];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch_b])[c];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&st.wd[mr0 + 8u][ch_b])[c];
                    const uint32_t mrs = mr0 + (c & 1u) * 8u;
                    const uint32_t sA = kk ? st.swd[mrs].y : st.swd[mrs].x;

                    auto run_4 = [&](uint32_t s_off, uint32_t sB) {
                        const uint32_t n_off = base_n + s_off * 8u;
#pragma unroll
                        for (uint32_t si = 0u; si < 4u; ++si) {
                            const uint32_t tr = n_off + si * 8u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch_b])[c];
                            float tv[4];
                            if (si == 0u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<0>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else if (si == 1u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<1>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else if (si == 2u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<2>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else {
                                mma_m16n8k64_nvfp4_zero_c_tidb<3>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            }
                            const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][n_off + si * 8u + 2u * c]);
                            const uint32_t sd = s_off + si;
                            d[sd][0] = fmaf(tv[0], bs.x, d[sd][0]);
                            d[sd][1] = fmaf(tv[1], bs.y, d[sd][1]);
                            d[sd][2] = fmaf(tv[2], bs.x, d[sd][2]);
                            d[sd][3] = fmaf(tv[3], bs.y, d[sd][3]);
                        }
                    };
                    const uint32_t sB0 = kk ? st.sin[base_n + c * 8u + g].y : st.sin[base_n + c * 8u + g].x;
                    run_4(0u, sB0);
                    if (base_n + 32u < tc) {
                        const uint32_t sB1 = kk ? st.sin[base_n + 32u + c * 8u + g].y : st.sin[base_n + 32u + c * 8u + g].x;
                        run_4(4u, sB1);
                    }
                }
            }

            if (kt + 1u < num_k128) {
                cp_async_wait<0>();
            }
            __syncthreads();
        }

        // SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue (2 halves of 64 tokens!).
        // 32 threads (1 full warp!) cover 64 floats via float2 -> 8 warps process 8 tokens in parallel!
#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 64u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 64u) ? (tc - h_off) : 64u;
            if (w_n == half) {
#pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t lc0 = s * 8u + 2u * c;
                    const uint32_t lc1 = lc0 + 1u;
                    smem.out_tile[lc0][mr0] = d[s][0];
                    smem.out_tile[lc1][mr0] = d[s][1];
                    smem.out_tile[lc0][mr0 + 8u] = d[s][2];
                    smem.out_tile[lc1][mr0 + 8u] = d[s][3];
                }
            }
            __syncthreads();
            const uint32_t r2_off = (tid & 31u) * 2u;  // 0, 2, ..., 62
            const uint32_t row_out = m0 + r2_off;
            if (row_out < hidden_size) {
                for (uint32_t lt = (tid >> 5); lt < h_tc; lt += 8u) {
                    const uint32_t tok = s_tok[h_off + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    detail::moe_out_add2(out, acc, static_cast<size_t>(tok) * hidden_size + row_out, v.x, v.y);
                }
            }
            if ((h_off + 64u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU kernel for high-multiplicity prefill experts (cnt >= 32)!
// Zero FP4->FP16 weight unpacking, zero scale shuffles, 4x fewer MMA instructions & 4x less activation bandwidth!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp4_data,
                                        const uint8_t* __restrict__ x_fp4_scales,
                                        const float* __restrict__ x_row_scales,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint8_t* s_r0_b = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint8_t* s_r1_b = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_x_rsc[32];
    __shared__ float s_up_out[32][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    x_fp4_data + static_cast<size_t>(s_tok[tg]) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(x_fp4_scales + static_cast<size_t>(s_tok[tok_sc_idx]) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            uint32_t sA = 0u;
            if constexpr (Sc6) {
                sA = (c == 0u) ? sc6_load_4_u32(s_r0_b + k_sf4 * 3u, sc_base)
                               : ((c == 1u) ? sc6_load_4_u32(s_r1_b + k_sf4 * 3u, sc_base) : 0u);
            } else {
                sA = (c == 0u) ? reinterpret_cast<const uint32_t*>(s_r0_b)[k_sf4]
                               : ((c == 1u) ? reinterpret_cast<const uint32_t*>(s_r1_b)[k_sf4] : 0u);
            }
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                s_up_out[lr0][col0] = d[s][0] * rsc0;
                s_up_out[lr0][col1] = d[s][1] * rsc1;
                s_up_out[lr1][col0] = d[s][2] * rsc0;
                s_up_out[lr1][col1] = d[s][3] * rsc1;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                if (r0_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] =
                            sw_f16(d[s][0] * rsc0, s_up_out[lr0][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] =
                            sw_f16(d[s][1] * rsc1, s_up_out[lr0][col1]);
                    }
                }
                if (r1_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] =
                            sw_f16(d[s][2] * rsc0, s_up_out[lr1][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] =
                            sw_f16(d[s][3] * rsc1, s_up_out[lr1][col1]);
                    }
                }
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Down + Atomic Accumulate kernel for cnt >= 32!
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint8_t* __restrict__ inter_fp4_data,
                                           const uint8_t* __restrict__ inter_fp4_scales,
                                           const float* __restrict__ inter_row_scales,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint8_t* s_r0_b = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint8_t* s_r1_b = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * d_sc2 * inter_row_scales[p];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    inter_fp4_data + static_cast<size_t>(off + t0 + tg) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(
                  inter_fp4_scales + static_cast<size_t>(off + t0 + tok_sc_idx) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            uint32_t sA = 0u;
            if constexpr (Sc6) {
                sA = (c == 0u) ? sc6_load_4_u32(s_r0_b + k_sf4 * 3u, sc_base)
                               : ((c == 1u) ? sc6_load_4_u32(s_r1_b + k_sf4 * 3u, sc_base) : 0u);
            } else {
                sA = (c == 0u) ? reinterpret_cast<const uint32_t*>(s_r0_b)[k_sf4]
                               : ((c == 1u) ? reinterpret_cast<const uint32_t*>(s_r1_b)[k_sf4] : 0u);
            }
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// One histogram row per CTA. No global atomics, even for a single hot expert.
__global__ void moe_route_hist_kernel(const int32_t* ids, uint32_t pairs, uint32_t* hist) {
    __shared__ uint32_t bins[256];
    const uint32_t t = threadIdx.x, p = blockIdx.x * 256u + t;
    bins[t] = 0;
    __syncthreads();
    if (p < pairs) atomicAdd(bins + ids[p], 1u);
    __syncthreads();
    hist[p] = bins[t];
}

__global__ void moe_route_prefix_kernel(uint32_t* hist, uint32_t blocks, uint32_t* offsets,
                                        uint32_t* counts, const int32_t* map, const uint8_t* cache,
                                        uint64_t stride, const uint8_t** slots, float* hits, bool first) {
    __shared__ uint32_t warp_totals[8];
    const uint32_t e = threadIdx.x, lane = e & 31u, warp = e >> 5;
    uint32_t sum = 0;
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t& bin = hist[b * 256u + e];
        const uint32_t n = bin;
        bin = sum;
        sum += n;
    }
    counts[e] = sum;
    if (hits) hits[e] = (first ? 0.0f : hits[e]) + static_cast<float>(sum);
    if (slots) slots[e] = cache + static_cast<uint64_t>(map[e]) * stride;
    uint32_t scan = sum;
#pragma unroll
    for (uint32_t d = 1; d < 32; d <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += prev;
    }
    if (lane == 31) warp_totals[warp] = scan;
    __syncthreads();
    for (uint32_t w = 0; w < warp; ++w) scan += warp_totals[w];
    offsets[e] = scan - sum;
}

__global__ void moe_route_scatter_kernel(const int32_t* ids, const float* weights, uint32_t pairs,
                                         uint32_t top_k, uint32_t base, const uint32_t* offsets,
                                         const uint32_t* hist, uint32_t* tokens, float* sorted_weights) {
    __shared__ uint32_t bins[8][256];
    const uint32_t t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const uint32_t p = blockIdx.x * 256u + t;
    const uint32_t e = p < pairs ? ids[p] : 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bins[w][t] = 0;
    __syncthreads();
#if __CUDA_ARCH__ >= 700
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
#else
    uint32_t peers = 0xffffffffu;
#pragma unroll
    for (unsigned bit = 1; bit < 256; bit <<= 1) {
        const uint32_t mask = __ballot_sync(0xffffffffu, (e & bit) != 0);
        peers &= (e & bit) ? mask : ~mask;
    }
#endif
    uint32_t rank = __popc(peers & ((1u << lane) - 1u));
    if (rank == 0) bins[warp][e] = __popc(peers);
    __syncthreads();
    // Padding lanes follow all valid pairs, so cannot contribute to their rank.
    if (p >= pairs) return;
    for (uint32_t w = 0; w < warp; ++w) rank += bins[w][e];
    const uint32_t pos = offsets[e] + hist[blockIdx.x * 256u + e] + rank;
    tokens[pos] = (base + p) / top_k;
    sorted_weights[pos] = weights[p];
}

// out += fixed-point accumulator (0 + x == x). hi * 2^21 + lo is the exact integer sum of v * 2^26 (below 2^45, so
// exact in double); the sum is rounded to FP32 once.
__global__ void moe_fixed_acc_add_f32_kernel(const float4* __restrict__ acc, float2* __restrict__ out, size_t n2) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n2;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float4 a = acc[i];
        const float2 o = out[i];
        const double s0 = (static_cast<double>(a.x) * 0x1p21 + static_cast<double>(a.y)) * 0x1p-26;
        const double s1 = (static_cast<double>(a.z) * 0x1p21 + static_cast<double>(a.w)) * 0x1p-26;
        out[i] = make_float2(o.x + static_cast<float>(s0), o.y + static_cast<float>(s1));
    }
}

}  // namespace

bool moe_fixed_acc_add_f32(const float* acc_dev, float* out_dev, size_t n, void* stream, std::string& err) {
    if (n == 0u) return true;
    if ((n & 1u) != 0u) {
        err = "moe_fixed_acc_add_f32 requires an even element count";
        return false;
    }
    const size_t n2 = n >> 1;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n2 + 255u) / 256u, 4096u));
    moe_fixed_acc_add_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(acc_dev), reinterpret_cast<float2*>(out_dev), n2);
    const cudaError_t ce = cudaGetLastError();
    if (ce == cudaSuccess) return true;
    err = std::string("moe_fixed_acc_add_f32: ") + cudaGetErrorString(ce);
    return false;
}

bool moe_build_all_vram_prefill_routing(const int32_t* ids, const float* weights,
                                        uint32_t pairs, uint32_t top_k,
                                        uint32_t* offsets, uint32_t* counts,
                                        uint32_t* tokens, float* sorted_weights,
                                        uint32_t* scratch, void* stream, std::string& err,
                                        uint32_t pair_base, const int32_t* layer_map,
                                        const uint8_t* cache, uint64_t slot_bytes,
                                        const uint8_t** slots, float* layer_hits) {
    if (!top_k || (slots && (!layer_map || !cache || !slot_bytes))) {
        err = "invalid all-VRAM MoE routing arguments";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t blocks = (pairs + 255u) >> 8;
    if (blocks) moe_route_hist_kernel<<<blocks, 256, 0, cs>>>(ids, pairs, scratch);
    moe_route_prefix_kernel<<<1, 256, 0, cs>>>(scratch, blocks, offsets, counts, layer_map, cache,
                                               slot_bytes, slots, layer_hits, pair_base == 0);
    if (blocks) moe_route_scatter_kernel<<<blocks, 256, 0, cs>>>(
        ids, weights, pairs, top_k, pair_base, offsets, scratch, tokens, sorted_weights);
    const cudaError_t ce = cudaGetLastError();
    if (ce == cudaSuccess) return true;
    err = std::string("all-VRAM MoE routing: ") + cudaGetErrorString(ce);
    return false;
}

uint32_t prefill_fp4_tc_min_cnt() {
    return 8u;
}

bool prefill_fp4_tc_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    return detail::current_device_cc() >= 120;
#endif
}

bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out,
                                 uint16_t* x_f16_dev,
                                 bool x_f16_ready,
                                 const uint32_t* num_unique_dev,
                                 float gate_softcap,
                                 float up_softcap,
                                 uint8_t* x_fp4_scratch_dev,
                                 bool x_fp4_ready,
                                 uint8_t* inter_fp4_scratch_dev,
                                 uint32_t wave_total_pairs,
                                 bool wave_has_small_cnt,
                                 bool force_fp4_tc,
                                 float* fixed_acc_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_fp4_tc_req =
        (x_f16_dev != nullptr && x_fp4_scratch_dev != nullptr && inter_fp4_scratch_dev != nullptr &&
         wave_total_pairs > 0u) &&
        (force_fp4_tc || (batch >= 1024u && prefill_fp4_tc_enabled()));
    const bool use_stream8 =
        (moe_stream8_enabled() && !detail::sm61_device() && x_f16_dev != nullptr &&
         !use_fp4_tc_req && num_unique > 0u && batch >= 1u && batch <= 8u &&
         (hidden_size & 127u) == 0u && (inter_size & 127u) == 0u);
    if (zero_out && !use_stream8) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }

    if (detail::sm61_device() && x_f16_dev != nullptr && (hidden_size & 15u) == 0 && (inter_size & 15u) == 0) {
        return detail::nvfp4_experts_batch_grouped_f16_sm61(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
            pair_tok_dev, pair_w_dev, x_dev, inter_dev, out_dev,
            batch, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off,
            down_data_off, down_scale_off, meta_off,
            cs, err, x_f16_dev, x_f16_ready, num_unique_dev,
            has_softcap, gate_softcap, up_softcap);
    }

    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);

    auto run_grouped = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if ((hidden_size & 63u) == 0 && (inter_size & 63u) == 0) {
            const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
            const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
            if (x_f16_dev != nullptr) {
                auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
                const bool use_fp4_tc =
                    (x_fp4_scratch_dev != nullptr && inter_fp4_scratch_dev != nullptr && wave_total_pairs > 0u) &&
                    (force_fp4_tc || (batch >= 1024u && prefill_fp4_tc_enabled()));
                if (use_fp4_tc) {
                    const uint64_t x_data_b = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
                    const uint64_t x_sc_b = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
                    uint8_t* x_fp4_data = x_fp4_scratch_dev;
                    uint8_t* x_fp4_sc = x_fp4_scratch_dev + x_data_b;
                    auto* x_fp4_rsc = reinterpret_cast<float*>(x_fp4_scratch_dev + x_data_b + x_sc_b);
                    if (!x_fp4_ready) {
                        quantize_f32_rows_to_nvfp4_kernel<<<batch, 128u, 0, cs>>>(
                            x_dev, x_fp4_data, x_fp4_sc, x_fp4_rsc, hidden_size);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("quantize_f32_rows_to_nvfp4 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }
                    if (wave_has_small_cnt && !x_f16_ready) {
                        const uint32_t total_x = batch * hidden_size;
                        launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                    }

                    const uint64_t i_data_b = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
                    uint8_t* inter_fp4_data = inter_fp4_scratch_dev;
                    uint8_t* inter_fp4_sc = inter_fp4_scratch_dev + i_data_b;

                    const uint32_t avg_cnt = (wave_total_pairs + num_unique - 1u) / num_unique;
                    const uint32_t zipf_eff_cnt = (num_unique >= 4u)
                        ? std::min<uint32_t>(wave_total_pairs, std::max<uint32_t>(avg_cnt * 4u, 512u))
                        : wave_total_pairs;
                    const bool use_n128 = ((hidden_size & 127u) == 0u) && ((inter_size & 127u) == 0u) && (avg_cnt >= 96u);

                    if (use_n128) {
                        uint32_t z_split_gu = (zipf_eff_cnt + 127u) / 128u;
                        uint32_t z_split_d = (zipf_eff_cnt + 127u) / 128u;
                        const uint32_t min_gu = (wave_total_pairs >= 512u) ? 4u : 1u;
                        const uint32_t min_d = (wave_total_pairs >= 512u) ? 2u : 1u;
                        z_split_gu = std::clamp<uint32_t>(z_split_gu, min_gu, 12u);
                        z_split_d = std::clamp<uint32_t>(z_split_d, min_d, 8u);
                        const dim3 grid_gu128((inter_size + 63u) / 64u, z_split_gu, num_unique);
                        const dim3 grid_d128((hidden_size + 63u) / 64u, z_split_d, num_unique);

                        if (has_softcap) {
                            nvfp4_grouped_gate_up_fp4_tc_n128_kernel<true, Sc6><<<grid_gu128, 256u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc,
                                inter_fp4_data, inter_fp4_sc, inter_f16,
                                hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                gate_softcap, up_softcap);
                        } else {
                            nvfp4_grouped_gate_up_fp4_tc_n128_kernel<false, Sc6><<<grid_gu128, 256u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc,
                                inter_fp4_data, inter_fp4_sc, inter_f16,
                                hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                        }
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_gate_up_fp4_tc_n128 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                    gate_softcap, up_softcap);
                            } else {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                            }
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }

                        nvfp4_grouped_down_accum_fp4_tc_n128_kernel<Sc6><<<grid_d128, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                            inter_fp4_data, inter_fp4_sc, inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                            down_data_off, down_scale_off, meta_off);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_down_accum_fp4_tc_n128 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            nvfp4_grouped_down_accum_f16_tc_n32_kernel<8u, Sc6><<<grid_d, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                                inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                                down_data_off, down_scale_off, meta_off);
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }
                        return true;
                    }

                    uint32_t z_split_gu = (zipf_eff_cnt + 63u) / 64u;
                    uint32_t z_split_d = (zipf_eff_cnt + 63u) / 64u;
                    const uint32_t min_gu = (wave_total_pairs >= 256u) ? 4u : 1u;
                    const uint32_t min_d = (wave_total_pairs >= 256u) ? 2u : 1u;
                    z_split_gu = std::clamp<uint32_t>(z_split_gu, min_gu, 12u);
                    z_split_d = std::clamp<uint32_t>(z_split_d, min_d, 8u);
                    const dim3 grid_gu64((inter_size + 63u) / 64u, z_split_gu, num_unique);
                    const dim3 grid_d64((hidden_size + 127u) / 128u, z_split_d, num_unique);

                    if (has_softcap) {
                        nvfp4_grouped_gate_up_fp4_tc_n64_kernel<true, Sc6><<<grid_gu64, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_fp4_data, x_fp4_sc, x_fp4_rsc,
                            inter_fp4_data, inter_fp4_sc, inter_f16,
                            hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_fp4_tc_n64_kernel<false, Sc6><<<grid_gu64, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_fp4_data, x_fp4_sc, x_fp4_rsc,
                            inter_fp4_data, inter_fp4_sc, inter_f16,
                            hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_fp4_tc_n64 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (wave_has_small_cnt) {
                        if (has_softcap) {
                            nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_f16_dev, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                gate_softcap, up_softcap);
                        } else {
                            nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_f16_dev, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                        }
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }

                    nvfp4_grouped_down_accum_fp4_tc_n64_kernel<Sc6><<<grid_d64, 256u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_fp4_data, inter_fp4_sc, inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_fp4_tc_n64 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (wave_has_small_cnt) {
                        nvfp4_grouped_down_accum_f16_tc_n32_kernel<8u, Sc6><<<grid_d, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                            inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                            down_data_off, down_scale_off, meta_off);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }
                    return true;
                }

                // Zero-barrier Direct-FP16 Blackwell TC path (~275+ GB/s, 87% GDDR7 roof!)
                if (!x_f16_ready) {
                    const uint32_t total_x = batch * hidden_size;
                    launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                }
                if (batch >= 64u) {
                    const uint32_t f16_z = (batch >= 256u) ? 4u : 1u;
                    const dim3 grid_gu_z(grid_gu.x, grid_gu.y, f16_z);
                    const dim3 grid_d_z(grid_d.x, grid_d.y, f16_z);
                    if (has_softcap) {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 0u, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 0u, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    nvfp4_grouped_down_accum_f16_tc_n32_kernel<0u, Sc6><<<grid_d_z, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    return true;
                }
                if (use_stream8) {
                    return moe_internal::launch_grouped_stream8<Sc6>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                        x_f16_dev, inter_f16, out_dev, batch, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                        down_data_off, down_scale_off, meta_off, num_unique_dev,
                        has_softcap, zero_out, gate_softcap, up_softcap, cs, err);
                }
                return moe_internal::launch_grouped_f16_tc<Sc6>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                    x_f16_dev, inter_f16, out_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                    down_data_off, down_scale_off, meta_off, num_unique_dev,
                    has_softcap, gate_softcap, up_softcap, cs, err);
            }
            return moe_internal::launch_grouped_tc_fallback<Sc6>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                x_dev, inter_dev, out_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                down_data_off, down_scale_off, meta_off,
                has_softcap, gate_softcap, up_softcap, cs, err);
        }
        return moe_internal::launch_grouped_scalar_fallback<Sc6>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
            x_dev, inter_dev, out_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off,
            down_data_off, down_scale_off, meta_off,
            has_softcap, gate_softcap, up_softcap, cs, err);
    };
    return use_sc6 ? run_grouped(std::true_type{}) : run_grouped(std::false_type{});
}

}  // namespace extensa::ops
