// Module: Shared internal header for split NVFP4 MoE translation units.
// Siblings: gemv_moe_nvfp4_decode.cu (decode/router/dense), gemv_moe_nvfp4_prefill.cu (prefill/dispatch).
// Shared helpers: ExpertMetaSc6Pod, is_sc6_scale_layout, sc6_* 6-bit scale unpackers.
// Cross-TU decls: moe_stream8_enabled, moe_internal::launch_grouped_{stream8,f16_tc,tc_fallback,scalar_fallback}.
// Targets: sm_75+ F16-TC, sm_100+/sm_120a stream8 decode & W4A4 FP4-TC prefill, plus scalar fallback.

#pragma once

#include "gemv_common.cuh"

#include <algorithm>
#include <cfloat>
#include <string>

namespace extensa::ops {
bool moe_stream8_enabled();
}  // namespace extensa::ops

namespace extensa::ops::moe_internal {

struct ExpertMetaSc6Pod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
    uint32_t scale_flags;
    uint32_t sc6_bases;  // gate_base | (up_base << 8) | (down_base << 16) | (0xC6u << 24)
};

inline bool is_sc6_scale_layout(uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t down_data_off,
                                uint64_t down_scale_off,
                                uint64_t meta_off) {
    if (((hidden_size >> 4) & 3u) != 0u || ((inter_size >> 4) & 3u) != 0u) return false;
    const uint64_t gu_u8 = static_cast<uint64_t>(inter_size) * (hidden_size >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(hidden_size) * (inter_size >> 4);
    const uint64_t gu_sc6 = (gu_u8 * 3ull) >> 2;
    const uint64_t dn_sc6 = (dn_u8 * 3ull) >> 2;
    const uint64_t gu_sc6_aln = (gu_sc6 + 255ull) & ~255ull;
    const uint64_t dn_sc6_aln = (dn_sc6 + 255ull) & ~255ull;
    return (up_data_off > gate_scale_off) && (down_data_off > up_scale_off) && (meta_off > down_scale_off) &&
           ((up_data_off - gate_scale_off) < gu_u8) && ((up_data_off - gate_scale_off) >= gu_sc6) &&
           ((up_data_off - gate_scale_off) <= gu_sc6_aln) &&
           ((down_data_off - up_scale_off) < gu_u8) && ((down_data_off - up_scale_off) >= gu_sc6) &&
           ((down_data_off - up_scale_off) <= gu_sc6_aln) &&
           ((meta_off - down_scale_off) < dn_u8) && ((meta_off - down_scale_off) >= dn_sc6) &&
           ((meta_off - down_scale_off) <= dn_sc6_aln);
}

__device__ __forceinline__ uint32_t sc6_unpack_3bytes_to_u32(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t base_u8) {
    const uint32_t w24 = b0 | (b1 << 8) | (b2 << 16);
    const uint32_t p = (w24 & 0x3Fu)
                     | (((w24 >> 6) & 0x3Fu) << 8)
                     | (((w24 >> 12) & 0x3Fu) << 16)
                     | (((w24 >> 18) & 0x3Fu) << 24);
    return p + base_u8 * 0x01010101u;
}

__device__ __forceinline__ uint8_t sc6_load_1(const uint8_t* row_sc6, uint32_t g, uint32_t base_u8) {
    const uint32_t off = (g >> 2) * 3u;
    const uint32_t w24 = static_cast<uint32_t>(__ldg(row_sc6 + off))
                       | (static_cast<uint32_t>(__ldg(row_sc6 + off + 1u)) << 8)
                       | (static_cast<uint32_t>(__ldg(row_sc6 + off + 2u)) << 16);
    return static_cast<uint8_t>(((w24 >> ((g & 3u) * 6u)) & 0x3Fu) + base_u8);
}

__device__ __forceinline__ uint16_t sc6_load_pair(const uint8_t* row_sc6, uint32_t pair_idx, uint32_t base_u8) {
    const uint32_t off = (pair_idx >> 1) * 3u;
    uint32_t v12;
    if ((pair_idx & 1u) == 0u) {
        const uint32_t b0 = __ldg(row_sc6 + off);
        const uint32_t b1 = __ldg(row_sc6 + off + 1u);
        v12 = b0 | ((b1 & 0x0Fu) << 8);
    } else {
        const uint32_t b1 = __ldg(row_sc6 + off + 1u);
        const uint32_t b2 = __ldg(row_sc6 + off + 2u);
        v12 = (b1 >> 4) | (b2 << 4);
    }
    const uint32_t s0 = (v12 & 0x3Fu) + base_u8;
    const uint32_t s1 = ((v12 >> 6) & 0x3Fu) + base_u8;
    return static_cast<uint16_t>(s0 | (s1 << 8));
}

__device__ __forceinline__ uint32_t sc6_load_4_u32(const uint8_t* p3, uint32_t base_u8) {
    return sc6_unpack_3bytes_to_u32(__ldg(p3), __ldg(p3 + 1u), __ldg(p3 + 2u), base_u8);
}

__device__ __forceinline__ uint2 sc6_load_8_u2(const uint8_t* p6, uint32_t base_u8) {
    return make_uint2(sc6_load_4_u32(p6, base_u8), sc6_load_4_u32(p6 + 3u, base_u8));
}

template <bool Sc6>
bool launch_grouped_stream8(const uint8_t* const* unique_slots_dev,
                            const uint32_t* unique_off_dev,
                            const uint32_t* unique_cnt_dev,
                            uint32_t num_unique,
                            const uint32_t* pair_tok_dev,
                            const float* pair_w_dev,
                            const uint16_t* x_f16_dev,
                            uint16_t* inter_f16,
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
                            const uint32_t* num_unique_dev,
                            bool has_softcap,
                            bool zero_out,
                            float gate_softcap,
                            float up_softcap,
                            cudaStream_t cs,
                            std::string& err);

template <bool Sc6>
bool launch_grouped_f16_tc(const uint8_t* const* unique_slots_dev,
                           const uint32_t* unique_off_dev,
                           const uint32_t* unique_cnt_dev,
                           uint32_t num_unique,
                           const uint32_t* pair_tok_dev,
                           const float* pair_w_dev,
                           const uint16_t* x_f16_dev,
                           uint16_t* inter_f16,
                           float* out_dev,
                           uint32_t hidden_size,
                           uint32_t inter_size,
                           uint64_t gate_data_off,
                           uint64_t gate_scale_off,
                           uint64_t up_data_off,
                           uint64_t up_scale_off,
                           uint64_t down_data_off,
                           uint64_t down_scale_off,
                           uint64_t meta_off,
                           const uint32_t* num_unique_dev,
                           bool has_softcap,
                           float gate_softcap,
                           float up_softcap,
                           cudaStream_t cs,
                           std::string& err);

template <bool Sc6>
bool launch_grouped_tc_fallback(const uint8_t* const* unique_slots_dev,
                                const uint32_t* unique_off_dev,
                                const uint32_t* unique_cnt_dev,
                                uint32_t num_unique,
                                const uint32_t* pair_tok_dev,
                                const float* pair_w_dev,
                                const float* x_dev,
                                float* inter_dev,
                                float* out_dev,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t down_data_off,
                                uint64_t down_scale_off,
                                uint64_t meta_off,
                                bool has_softcap,
                                float gate_softcap,
                                float up_softcap,
                                cudaStream_t cs,
                                std::string& err);

template <bool Sc6>
bool launch_grouped_scalar_fallback(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    float* inter_dev,
                                    float* out_dev,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    bool has_softcap,
                                    float gate_softcap,
                                    float up_softcap,
                                    cudaStream_t cs,
                                    std::string& err);

}  // namespace extensa::ops::moe_internal
