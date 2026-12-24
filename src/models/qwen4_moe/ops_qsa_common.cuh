// Module: Shared internal header for split Qwen4 QSA (sparse/dense attention) CUDA translation units.
// Siblings: ops_qsa_indexer.cu (scoring/radix top-K), ops_qsa_decode.cu (GQA decode), ops_qsa_prefill.cu (TC prefill).
// Shared helpers: qsa_set_max_smem, qsa_device_sm, use_qsa_prefill_v2, use_qsa_qmma_sf, is_sm61_qsa,
//   RoPE/quant/dequant helpers, kRadix12MaxBlocks, and qsa_internal::launch_* cross-TU decls.
// Targets: sm_61/sm_75/sm_86/sm_89/sm_120a (INT4/INT8 KV and FP8/FP32 indexer modes).

#pragma once

#include "ops_common.cuh"

#include <atomic>
#include <cstdlib>
#include <vector>


namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace qsa_internal {

// Wave 5A F5: register/constant-only TreeSpecDesc.depth[gstep] read (guarded gstep < kMaxNodes == 8).
// The dynamic-index tree.depth[gstep] in qsa_tree_seq_len/_total_tail otherwise forces the 64 B
// TreeSpecDesc kernel parameter into local memory (the STACK:64 spill); unrolled constant-offset
// reads stay in constant memory, so cuobjdump reports STACK:0. Semantically identical.
__device__ __forceinline__ int32_t qsa_tree_depth_at(const TreeSpecDesc& tree, uint32_t gstep) {
    uint8_t d = tree.depth[0];
#pragma unroll
    for (uint32_t i = 1u; i < TreeSpecDesc::kMaxNodes; ++i) {
        d = (gstep == i) ? tree.depth[i] : d;
    }
    return static_cast<int32_t>(d);
}

__device__ __forceinline__ int32_t qsa_tree_seq_len(int32_t base_pos, uint32_t gstep,
                                                    uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && gstep < tree.n_nodes) {
        return base_pos + 1 + qsa_tree_depth_at(tree, gstep);
    }
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    return is_b ? (base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                : (base_pos + static_cast<int32_t>(gstep) + 1);
}

__device__ __forceinline__ int32_t qsa_tree_total_tail(int32_t base_pos, uint32_t gstep,
                                                       uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && gstep < tree.n_nodes) {
        return ((base_pos + 1) & 3) + qsa_tree_depth_at(tree, gstep);
    }
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                 : (base_pos + static_cast<int32_t>(gstep) + 1);
    return is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(gstep - branch_split + 1u)) : (seq_len & 3);
}

__device__ __forceinline__ int32_t qsa_tree_dense_slot(int32_t base_pos, uint32_t step, int32_t idx,
                                                       uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && step < tree.n_nodes) {
        if (idx <= base_pos) return idx;
        return base_pos + static_cast<int32_t>(tree.anc(step, static_cast<uint32_t>(idx - base_pos)));
    }
    const bool is_b = (branch_split > 0u && step >= branch_split);
    return (is_b && idx > base_pos)
               ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
               : idx;
}

// Phase 13B: Exact FP64 RoPE inv_freq for Qwen4 QSA (theta=1e7, n_rot=64), used ONLY when |pos| >= 262144
// so < 256K stays 100% bit-identical to the fast FP32 path with 0.00% overhead while 512K-1M hits ~1e-7!
__constant__ double kQsaRopeInvFreq64F64[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01, 3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05, 1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318135e-07,
};

__device__ __forceinline__ void qsa_rope_sincos(int32_t pos,
                                                uint32_t pair,
                                                float theta_scale,
                                                float& s_ang,
                                                float& c_ang) {
    if (pos >= 262144 || pos <= -262144) {
        constexpr double kInvTwoPi = 1.59154943091895346e-01;
        constexpr double kTwoPiHi = 6.28318530717958623e+00;
        constexpr double kTwoPiLo = 2.44929359829470641e-16;
        const double inv_f = (theta_scale < 0.0f && pair < 32u)
                                 ? kQsaRopeInvFreq64F64[pair]
                                 : pow(static_cast<double>(theta_scale), static_cast<double>(pair));
        const double raw = static_cast<double>(pos) * inv_f;
        const double q = rint(raw * kInvTwoPi);
        const double red = fma(-q, kTwoPiLo, fma(-q, kTwoPiHi, raw));
        sincosf(static_cast<float>(red), &s_ang, &c_ang);
    } else {
        const float angle = static_cast<float>(pos) * qsa_rope_inv_freq(pair, theta_scale);
        sincosf(angle, &s_ang, &c_ang);
    }
}

// Quantize 256 floats in shared memory into int8_t[256] + 4 FP16 scales (1 scale per 64 dims).
__device__ __forceinline__ void quantize_256_i8_group64(const float val,
                                                        uint32_t tid,
                                                        int8_t* dst_i8,
                                                        uint16_t* dst_sc) {
    const uint32_t grp = tid >> 6;  // 0..3 (each group = 64 threads = 2 warps)
    const uint32_t lane = tid & 31u;
    const uint32_t subwarp = (tid >> 5) & 1u;
    float amax = warp_max(fabsf(val));
    __shared__ float g_max[8];
    if (lane == 0) g_max[grp * 2u + subwarp] = amax;
    __syncthreads();
    const float grp_amax = fmaxf(g_max[grp * 2u], g_max[grp * 2u + 1u]);
    const bool grp_nz = (grp_amax > 1e-30f);
    const float sc = grp_nz ? (grp_amax / 127.0f) : 1.0f;
    const float inv = grp_nz ? (127.0f / grp_amax) : 0.0f;
    const int q = __float2int_rn(val * inv);
    dst_i8[tid] = static_cast<int8_t>(max(-127, min(127, q)));
    if ((tid & 63u) == 0) {
        dst_sc[grp] = f32_to_f16(sc);
    }
}

// Sign-Magnitude Group-32 INT4 quantization: 256 threads = 8 warps = 8 groups of 32 dims!
// Bit 3 = sign, bits 0..2 = |q| in 0..7; packed 2 nibbles/byte -> 128 B + 8 FP16 scales.
// Zero __syncthreads() required (each group-32 is exactly one warp).
__device__ __forceinline__ void quantize_256_i4_group32(const float val,
                                                        uint32_t tid,
                                                        uint8_t* dst_q4,
                                                        uint16_t* dst_sc) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax = warp_max(fabsf(val));
    const __half h_sc = __float2half(fmaxf(amax * (1.0f / 7.0f), 1e-6f));
    const float sc = fmaxf(__half2float(h_sc), 1e-6f);
    if (lane == 0u) {
        dst_sc[wid] = *reinterpret_cast<const uint16_t*>(&h_sc);
    }
    const int q_s = max(-7, min(7, __float2int_rn(val / sc)));
    const uint32_t nib = static_cast<uint32_t>((q_s < 0) ? (8 | (-q_s)) : q_s);
    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((tid & 1u) == 0u) {
        dst_q4[tid >> 1] = static_cast<uint8_t>((nib_hi << 4) | (nib & 0xFu));
    }
}

__device__ __forceinline__ const uint8_t* kv_layer_page_ro(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ uint8_t* kv_layer_page_rw(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ const float* kv_layer_idx_pool_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<const float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<const float*>(kv_layer_page_ro(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ float* kv_layer_idx_pool_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<float*>(kv_layer_page_rw(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ const uint8_t* kv_layer_idx_fp8_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_ro(kv, page_id) + kv.idx_pool_off();
}
__device__ __forceinline__ uint8_t* kv_layer_idx_fp8_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_rw(kv, page_id) + kv.idx_pool_off();
}

__device__ __forceinline__ uint16_t qsa_f32_to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float qsa_fast_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t f32_to_order_key(float s) {
    const float v = s + 0.0f;
    if (isnan(v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint32_t block_exclusive_scan_bool_256(bool flag,
                                                                  uint32_t wid,
                                                                  uint32_t lane,
                                                                  uint32_t* s_warp_tot,
                                                                  uint32_t& out_total) {
    const uint32_t mask = __ballot_sync(0xffffffffu, flag);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t intra = __popc(mask & lane_mask);
    if (lane == 0u) s_warp_tot[wid] = __popc(mask);
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) warp_off += s_warp_tot[w];
        tot += s_warp_tot[w];
    }
    __syncthreads();
    out_total = tot;
    return warp_off + intra;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qsa_cp_async_16b_cg(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void qsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void qsa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

// Phase 7C: Zero-bank-conflict swizzle for transposed V tile s_vt[4][520] (64 dims x 8 4-token blocks + 8-word pad).
// Guarantees 0-way SMEM bank conflicts on BOTH 4-token STS.32 writes and PV MMA LDS.32 reads!
__device__ __forceinline__ uint32_t qsa_vt_col_swiz(uint32_t dv, uint32_t col) {
    return col ^ (dv & 4u) ^ ((dv >> 3) & 7u);
}

// Transpose 4 tokens x 8 FP8-E4M3 V elements (packed as 4 x uint32 INT4) into 8 x uint32 (each = 4 tokens for 1 dim)
// and store into s_vt[d_w4] with 0-way SMEM bank conflicts (4x fewer SMEM stores than scalar STS.U8!).
__device__ __forceinline__ void qsa_store_vt_blk4(uint32_t* __restrict__ s_vt_slice,
                                                  uint32_t d_loc0,
                                                  uint32_t b_idx,
                                                  uint32_t pv0,
                                                  uint32_t pv1,
                                                  uint32_t pv2,
                                                  uint32_t pv3) {
    // Low 4 dims (d_loc0 + 0..3)
    const uint32_t u0 = int4x4_to_fp8x4(pv0 & 0xFFFFu);
    const uint32_t u1 = int4x4_to_fp8x4(pv1 & 0xFFFFu);
    const uint32_t u2 = int4x4_to_fp8x4(pv2 & 0xFFFFu);
    const uint32_t u3 = int4x4_to_fp8x4(pv3 & 0xFFFFu);
    const uint32_t a01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t a23 = __byte_perm(u2, u3, 0x5140u);
    const uint32_t b01 = __byte_perm(u0, u1, 0x7362u);
    const uint32_t b23 = __byte_perm(u2, u3, 0x7362u);
    s_vt_slice[(d_loc0 + 0u) * 8u + qsa_vt_col_swiz(d_loc0 + 0u, b_idx)] = __byte_perm(a01, a23, 0x5410u);
    s_vt_slice[(d_loc0 + 1u) * 8u + qsa_vt_col_swiz(d_loc0 + 1u, b_idx)] = __byte_perm(a01, a23, 0x7632u);
    s_vt_slice[(d_loc0 + 2u) * 8u + qsa_vt_col_swiz(d_loc0 + 2u, b_idx)] = __byte_perm(b01, b23, 0x5410u);
    s_vt_slice[(d_loc0 + 3u) * 8u + qsa_vt_col_swiz(d_loc0 + 3u, b_idx)] = __byte_perm(b01, b23, 0x7632u);

    // High 4 dims (d_loc0 + 4..7)
    const uint32_t h0 = int4x4_to_fp8x4(pv0 >> 16);
    const uint32_t h1 = int4x4_to_fp8x4(pv1 >> 16);
    const uint32_t h2 = int4x4_to_fp8x4(pv2 >> 16);
    const uint32_t h3 = int4x4_to_fp8x4(pv3 >> 16);
    const uint32_t c01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t c23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t d01 = __byte_perm(h0, h1, 0x7362u);
    const uint32_t d23 = __byte_perm(h2, h3, 0x7362u);
    s_vt_slice[(d_loc0 + 4u) * 8u + qsa_vt_col_swiz(d_loc0 + 4u, b_idx)] = __byte_perm(c01, c23, 0x5410u);
    s_vt_slice[(d_loc0 + 5u) * 8u + qsa_vt_col_swiz(d_loc0 + 5u, b_idx)] = __byte_perm(c01, c23, 0x7632u);
    s_vt_slice[(d_loc0 + 6u) * 8u + qsa_vt_col_swiz(d_loc0 + 6u, b_idx)] = __byte_perm(d01, d23, 0x5410u);
    s_vt_slice[(d_loc0 + 7u) * 8u + qsa_vt_col_swiz(d_loc0 + 7u, b_idx)] = __byte_perm(d01, d23, 0x7632u);
}

// Wave 5A F5: Shared device body for the QSA MQA indexer K append (window variant). Used by BOTH the
// standalone qsa_indexer_append_k_window_kernel (ops_qsa_indexer.cu, blockDim == idx_dim) and the fused
// prep+append kernel (ops_qsa_decode.cu, blockDim == 256) so the two share 100% identical math. The caller
// must have already run pdl_wait(). In the fused 256-thread indexer block, threads with d >= idx_dim become
// barrier-only participants (clamped dc reads, active-guarded writes) so every __syncthreads() below stays
// block-uniform; for the standalone 128-thread launch active is always true and dc == d, so the math is
// byte-identical to the original kernel.
__device__ __forceinline__ void qsa_indexer_append_k_window_body(
    uint32_t d,
    const float* __restrict__ idx_qk,
    uint32_t idx_qk_stride,
    uint32_t idx_k_off,
    const float* __restrict__ k_ln,
    float* __restrict__ tail,
    float* __restrict__ pooled_k,
    int32_t base_pos,
    uint32_t batch,
    uint32_t idx_dim,
    uint32_t n_rot,
    float eps,
    float theta_scale,
    QsaKvView kv,
    uint32_t branch_split,
    float* __restrict__ save_k_raw,
    int32_t rope_delta,
    const int32_t* __restrict__ mrope_pos_3d_all,
    TreeSpecDesc tree,
    uint64_t path_packed,
    uint8_t* __restrict__ snap_base,
    uint64_t snap_stride_bytes,
    uint64_t idx_tail_small_off_bytes) {
    const bool active = (d < idx_dim);
    const uint32_t dc = active ? d : 0u;
    const float k_ln_d = k_ln[dc];
    float t0 = tail[dc];
    float t1 = tail[idx_dim + dc];
    float t2 = tail[2u * idx_dim + dc];
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t step = 0; step < batch; ++step) {
        const uint32_t src_row = (path_packed != 0ull && (step + 1u) < 8u)
                                     ? static_cast<uint32_t>((path_packed >> (8u * (step + 1u))) & 0xFFu)
                                     : step;
        const float incoming = idx_qk[static_cast<size_t>(src_row) * idx_qk_stride + idx_k_off + dc];
        if (active && save_k_raw != nullptr) {
            save_k_raw[static_cast<size_t>(step) * idx_dim + d] = incoming;
        }
        if (tree.has_branch()) {
            if (step > 0u) continue;
        } else if (branch_split > 0u && step >= branch_split) {
            continue;
        }
        const int32_t pos = base_pos + static_cast<int32_t>(step);
        const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
        if (slot == 0u) t0 = incoming;
        else if (slot == 1u) t1 = incoming;
        else if (slot == 2u) t2 = incoming;
        else {
            const float mean = 0.25f * (t0 + t1 + t2 + incoming);
            float ss = warp_sum(mean * mean);
            if (active && (d & 31u) == 0) smem[d >> 5] = ss;
            __syncthreads();
            const float total = smem[0] + smem[1] + smem[2] + smem[3];
            const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            if (active) normed[d] = mean * inv_rms * k_ln_d;
            __syncthreads();

            const uint32_t b = static_cast<uint32_t>(pos) >> 2;
            const uint32_t grp_start = b << 2;
            float y = normed[dc];
            if (dc < n_rot) {
                const uint32_t pair = (dc < half_rot) ? dc : (dc - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                           : (static_cast<int32_t>(grp_start) + rope_delta);
                float s_ang, c_ang;
                qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                const float a = normed[pair];
                const float z = normed[pair + half_rot];
                y = (dc < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            if (kv.idx_fp8) {
                __syncthreads();
                const float am = warp_max(fabsf(y));
                if (active && (d & 31u) == 0u) smem[d >> 5] = am;
                __syncthreads();
                const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
                const float sc = fmaxf(__half2float(h_sc), 1e-6f);
                if (active) {
                    const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
                    uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
                    const uint32_t lb = b & QsaKvView::kPageIdxMask;
                    ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
                    if (d == 0u) {
                        reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                            *reinterpret_cast<const uint16_t*>(&h_sc);
                    }
                }
            } else if (kv.pages != nullptr) {
                if (active) {
                    float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
                    pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
                }
            } else {
                if (active) {
                    pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
                }
            }
            __syncthreads();
        }
        if (active && snap_base != nullptr && (step + 1u) < batch) {
            float* st = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(step) * snap_stride_bytes + idx_tail_small_off_bytes);
            st[d] = t0;
            st[idx_dim + d] = t1;
            st[2u * idx_dim + d] = t2;
        }
    }
    if (active) {
        tail[d] = t0;
        tail[idx_dim + d] = t1;
        tail[2u * idx_dim + d] = t2;
    }
}

static constexpr uint32_t kRadix12MaxBlocks = 3072u;

inline void qsa_set_max_smem(const void* fn) {
    (void) cudaFuncSetAttribute(fn,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
}

// Cache states are 0 (unknown), -1 (query failed), or SM version + 1.
inline int qsa_device_sm_state(int dev) {
    static std::vector<std::atomic<int>> cached([]() -> size_t {
        int count = 0;
        return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0)
                   ? static_cast<size_t>(count)
                   : 0u;
    }());
    auto query = [dev]() -> int {
        cudaDeviceProp prop{};
        return (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
                   ? prop.major * 10 + prop.minor + 1
                   : -1;
    };
    if (dev < 0) return -1;
    const size_t index = static_cast<size_t>(dev);
    if (index >= cached.size()) return query();
    auto& slot = cached[index];
    int state = slot.load(std::memory_order_acquire);
    if (state == 0) {
        state = query();
        int expected = 0;
        slot.compare_exchange_strong(expected, state, std::memory_order_release,
                                     std::memory_order_relaxed);
        state = (expected == 0) ? state : expected;
    }
    return state;
}

inline int qsa_device_sm() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    const int state = qsa_device_sm_state(dev);
    return state > 0 ? state - 1 : 0;
}

inline bool use_qsa_prefill_v2() {
    return qsa_device_sm() >= 89;
}

inline bool use_qsa_qmma_sf() {
    if (const char* env = std::getenv("EXTENSA_QSA_QMMA_SF"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return qsa_device_sm() >= 120;
}

inline bool is_sm61_qsa() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const int state = qsa_device_sm_state(dev);
    return state > 0 && state - 1 < 70;
}

bool launch_indexer_append_k_prefill(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                     const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                     int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                     float eps, float theta_scale, QsaKvView kv,
                                     int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                     cudaStream_t cs, std::string& err);

bool launch_indexer_score_fp8tc_prefill(bool qmma_sf, uint32_t n_splits, uint32_t n_groups,
                                        const float* idx_qk_batch_dev, uint32_t idx_qk_stride,
                                        const float* idx_q_ln_dev, float* block_scores_batch_dev,
                                        uint32_t scores_stride, int32_t base_pos, uint32_t batch,
                                        int32_t budget, uint32_t idx_heads, uint32_t idx_dim,
                                        uint32_t n_rot, float eps, float theta_scale, QsaKvView kv,
                                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                        cudaStream_t cs, std::string& err);

bool launch_indexer_radix12_prefill(bool compact_blocks, const float* block_scores_batch_dev,
                                    uint32_t scores_stride, int32_t* out_batch_dev,
                                    int32_t base_pos, uint32_t batch, int32_t budget,
                                    cudaStream_t cs, std::string& err);

bool launch_prefill_i4_tc_f32_window(bool qmma_sf, bool all_dense,
                                     const float* q_dev, const int8_t* k_cache_i8_dev,
                                     const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                     const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                     float* out_dev, int32_t base_pos, uint32_t batch,
                                     uint32_t h_q, uint32_t h_kv,
                                     const int32_t* selected_cells_batch, int32_t budget,
                                     QsaKvView kv, cudaStream_t cs, std::string& err);

}  // namespace qsa_internal

}  // namespace extensa::models::qwen4_moe::kernels
