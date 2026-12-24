// Module: QSA QKV/RoPE prep, branch-B KV compaction, single-token/window GQA decode, and split-KV kernels.
// Siblings: ops_qsa_indexer.cu (scoring/radix top-K), ops_qsa_prefill.cu (TC prefill); shared header: ops_qsa_common.cuh.
// Entry points: qsa_prep_qkv_rope_i8{,_window}, qsa_prep_qkv_rope_bf16q_fp8_window,
//   qsa_compact_branch_b_kv, qsa_gqa_decode_i8_gated{,_window}.
// Targets: sm_61 INT8/scalar fallback and sm_75-sm_120a split-KV i4/i8/2tok (owns decode >48 KiB SMEM carveouts).

#include "ops_qsa_common.cuh"
#include "extensa/ops/gemv.hpp"

#include <mutex>

namespace extensa::models::qwen4_moe::kernels {
using namespace qsa_internal;

namespace {

// Grid: (h_q + h_kv + h_kv), Block: 256.
// Blocks 0..h_q-1: Q extract + RMSNorm + partial RoPE -> q_out[h, d].
// Blocks h_q..h_q+h_kv-1: K RMSNorm + partial RoPE -> INT8 k_cache[pos, kh].
// Blocks h_q+h_kv..h_q+2*h_kv-1: V -> INT8 v_cache[pos, kh].
__global__ void qsa_prep_qkv_rope_i8_kernel(const float* __restrict__ q_full,
                                            const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            float* __restrict__ q_out,
                                            int8_t* __restrict__ k_cache,
                                            uint16_t* __restrict__ k_scales,
                                            int8_t* __restrict__ v_cache,
                                            uint16_t* __restrict__ v_scales,
                                            int32_t pos,
                                            uint32_t h_q,
                                            uint32_t h_kv,
                                            uint32_t head_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = x * x;
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            float s_ang, c_ang;
            qsa_rope_sincos(pos + rope_delta, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Wave 5A F5: Shared device body for the batched QSA prep (Q/K/V RMSNorm + partial RoPE + INT8/INT4 KV
// quant). Used by BOTH qsa_prep_qkv_rope_i8_window_kernel and the fused prep+indexer-append kernel so the
// two share 100% identical math. The caller must have already run pdl_wait(); bid/t/tid replace the
// blockIdx/threadIdx of the original kernel.
__device__ __forceinline__ void qsa_prep_qkv_rope_i8_window_body(
    uint32_t bid, uint32_t t, uint32_t tid,
    const float* __restrict__ q_full_all, const float* __restrict__ k_in_all,
    const float* __restrict__ v_in_all, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, float* __restrict__ q_out_all,
    int8_t* __restrict__ k_cache, uint16_t* __restrict__ k_scales,
    int8_t* __restrict__ v_cache, uint16_t* __restrict__ v_scales,
    int32_t base_pos, uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
    float eps, float theta_scale, QsaKvView kv, uint32_t branch_split, int32_t rope_delta,
    const int32_t* __restrict__ mrope_pos_3d_all, TreeSpecDesc tree) {
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const int32_t rope_pos = qsa_tree_seq_len(base_pos, t, branch_split, tree) - 1;
    const float* q_full = q_full_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    float* q_out = q_out_all + static_cast<size_t>(t) * h_q * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];
    const float* gamma = (bid < h_q) ? q_norm : ((bid < h_q + h_kv) ? k_norm : nullptr);
    const float g_val = (gamma != nullptr) ? gamma[tid] : 0.0f;

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        buf[tid] = x * inv_rms * g_val;
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(rope_pos) * 3u + (pair % 3u)]
                                       : (rope_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA prep across `batch` tokens in ONE launch: Grid (h_q + 2*h_kv, batch), Block 256.
__global__ void qsa_prep_qkv_rope_i8_window_kernel(const float* __restrict__ q_full_all,
                                                   const float* __restrict__ k_in_all,
                                                   const float* __restrict__ v_in_all,
                                                   const float* __restrict__ q_norm,
                                                   const float* __restrict__ k_norm,
                                                   float* __restrict__ q_out_all,
                                                   int8_t* __restrict__ k_cache,
                                                   uint16_t* __restrict__ k_scales,
                                                   int8_t* __restrict__ v_cache,
                                                   uint16_t* __restrict__ v_scales,
                                                   int32_t base_pos,
                                                   uint32_t h_q,
                                                   uint32_t h_kv,
                                                   uint32_t head_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all,
                                                   TreeSpecDesc tree,
                                                   const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    qsa_prep_qkv_rope_i8_window_body(bid, t, tid, q_full_all, k_in_all, v_in_all, q_norm, k_norm,
                                     q_out_all, k_cache, k_scales, v_cache, v_scales,
                                     base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv,
                                     branch_split, rope_delta, mrope_pos_3d_all, tree);
    pdl_trigger();
}

// Wave 5A F5: Heterogeneous fused QSA prep + MQA indexer K append in ONE PDL-v2 launch.
// Grid: (h_q + 2*h_kv) x (batch + 1) blocks of head_dim threads (= 20 x (B+1) x 256 for Qwen4). Blocks with
// blockIdx.y < batch run qsa_prep_qkv_rope_i8_window_body (head = blockIdx.x, token = blockIdx.y); the final
// row (blockIdx.y == batch) runs the indexer append helper in its head-0 block (threads >= idx_dim are
// barrier-only participants). Shares 100% of the device bodies with the unfused kernels, so
// linear/tree/base_pos_dev/INT8/INT4 modes behave identically.
__global__ void qsa_prep_qkv_rope_and_indexer_append_i8_window_kernel(
    const float* __restrict__ q_full_all, const float* __restrict__ k_in_all,
    const float* __restrict__ v_in_all, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, float* __restrict__ q_out_all,
    int8_t* __restrict__ k_cache, uint16_t* __restrict__ k_scales,
    int8_t* __restrict__ v_cache, uint16_t* __restrict__ v_scales,
    int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
    uint32_t head_dim, uint32_t n_rot, float eps, float theta_scale, QsaKvView kv,
    uint32_t branch_split, int32_t rope_delta, const int32_t* __restrict__ mrope_pos_3d_all,
    TreeSpecDesc tree, const int32_t* __restrict__ base_pos_dev,
    const float* __restrict__ idx_qk, uint32_t idx_qk_stride, uint32_t idx_k_off,
    const float* __restrict__ idx_k_ln, float* __restrict__ idx_tail, float* __restrict__ idx_pooled_k,
    uint32_t idx_dim, uint8_t* __restrict__ snap_base, uint64_t snap_stride_bytes,
    uint64_t idx_tail_small_off_bytes, float* __restrict__ save_k_raw, uint64_t path_packed) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    // 2D grid (n_prep_heads, batch+1): blockIdx.x = prep head, blockIdx.y = token row; the final row
    // (blockIdx.y == batch) runs the MQA indexer append in its head-0 block only. This replaces the old
    // 1D head=bid%n / b=bid/n split (head varies fastest) with a division-free mapping. Every block runs
    // pdl_wait/pdl_trigger (no early return), preserving the PDL transitive dependency on all paths.
    const uint32_t head = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    if (b < batch) {
        qsa_prep_qkv_rope_i8_window_body(head, b, tid, q_full_all, k_in_all, v_in_all, q_norm, k_norm,
                                         q_out_all, k_cache, k_scales, v_cache, v_scales,
                                         base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv,
                                         branch_split, rope_delta, mrope_pos_3d_all, tree);
    } else if (head == 0) {
        qsa_indexer_append_k_window_body(tid, idx_qk, idx_qk_stride, idx_k_off, idx_k_ln, idx_tail,
                                         idx_pooled_k, base_pos, batch, idx_dim, n_rot, eps, theta_scale,
                                         kv, branch_split, save_k_raw, rope_delta, mrope_pos_3d_all, tree,
                                         path_packed, snap_base, snap_stride_bytes, idx_tail_small_off_bytes);
    }
    pdl_trigger();
}

// Phase 8A: Prefill QSA prep reading compact BF16 q_full [batch, h_q, 2, head_dim], emitting pre-quantized
// FP8-E4M3 Q [batch, h_q, head_dim] + per-head FP32 scales [batch, h_q] and writing INT4/INT8 K/V cache!
// Cuts Q+gate DRAM read 2x and Q write+read 4x, and removes Q quantization from attention CTAs.
__global__ void qsa_prep_qkv_rope_bf16q_fp8_window_kernel(const uint16_t* __restrict__ q_full_bf16_all,
                                                          const float* __restrict__ k_in_all,
                                                          const float* __restrict__ v_in_all,
                                                          const float* __restrict__ q_norm,
                                                          const float* __restrict__ k_norm,
                                                          uint8_t* __restrict__ q_fp8_out_all,
                                                          float* __restrict__ q_sc_out_all,
                                                          int8_t* __restrict__ k_cache,
                                                          uint16_t* __restrict__ k_scales,
                                                          int8_t* __restrict__ v_cache,
                                                          uint16_t* __restrict__ v_scales,
                                                          int32_t base_pos,
                                                          uint32_t h_q,
                                                          uint32_t h_kv,
                                                          uint32_t head_dim,
                                                          uint32_t n_rot,
                                                          float eps,
                                                          float theta_scale,
                                                          QsaKvView kv,
                                                          int32_t rope_delta,
                                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const uint16_t* q_full = q_full_bf16_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float* gamma = is_q ? q_norm : k_norm;
        const float g_val = gamma[tid];
        const float x = is_q ? bf16_to_f32(q_full[static_cast<size_t>(h) * 2u * head_dim + tid])
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        buf[tid] = x * inv_rms * g_val;
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(pos) * 3u + (pair % 3u)]
                                       : (pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            const float wm = warp_max(fabsf(val));
            if ((tid & 31u) == 0u) smem[tid >> 5] = wm;
            __syncthreads();
            float qm = (tid < 8u) ? smem[tid] : 0.0f;
            qm = warp_max(qm);
            __shared__ float s_inv_qsc;
            if (tid == 0u) {
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                q_sc_out_all[static_cast<size_t>(t) * h_q + h] = qsc;
                s_inv_qsc = 1.0f / qsc;
            }
            __syncthreads();
            q_fp8_out_all[(static_cast<size_t>(t) * h_q + h) * head_dim + tid] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * s_inv_qsc, __NV_SATFINITE, __NV_E4M3));
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Overlap-safe sequential compaction of winning Branch B INT8 K/V + scales:
// Moves slots [base_pos + branch_b_start + k] -> [base_pos + 1 + k] for k = 0..n_move-1 (dst < src always!).
// Grid: (2 * h_kv), Block: head_dim (256).
__global__ void qsa_compact_branch_b_kv_kernel(int8_t* __restrict__ k_cache,
                                               uint16_t* __restrict__ k_scales,
                                               int8_t* __restrict__ v_cache,
                                               uint16_t* __restrict__ v_scales,
                                               int32_t base_pos,
                                               uint32_t branch_b_start,
                                               uint32_t n_move,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv,
                                               uint64_t path_packed) {
    const uint32_t bid = blockIdx.x;
    const bool is_k = (bid < h_kv);
    const uint32_t h = is_k ? bid : (bid - h_kv);
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;
    for (uint32_t k = 0u; k < n_move; ++k) {
        const uint32_t src_off = (path_packed != 0ull && (k + 1u) < 8u)
                                     ? static_cast<uint32_t>((path_packed >> (8u * (k + 1u))) & 0xFFu)
                                     : (branch_b_start + k);
        if (src_off == (1u + k)) continue;
        const uint32_t src_pos = static_cast<uint32_t>(base_pos) + src_off;
        const uint32_t dst_pos = static_cast<uint32_t>(base_pos) + 1u + k;
        if (kv.pages != nullptr) {
            const uint8_t* spg = kv_layer_page_ro(kv, src_pos >> QsaKvView::kPageShift);
            uint8_t* dpg = kv_layer_page_rw(kv, dst_pos >> QsaKvView::kPageShift);
            const size_t srow = static_cast<size_t>(src_pos & QsaKvView::kPageMask) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                const uint64_t data_off = is_k ? QsaKvView::kQ4KDataOff : QsaKvView::kQ4VDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kQ4KScaleOff : QsaKvView::kQ4VScaleOff;
                const uint32_t half_dim = head_dim >> 1;
                if (d < half_dim) {
                    (dpg + data_off)[drow * half_dim + d] = (spg + data_off)[srow * half_dim + d];
                }
                if (d < 8u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 8u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 8u + d];
                }
            } else {
                const uint64_t data_off = is_k ? QsaKvView::kKDataOff : QsaKvView::kVDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kKScaleOff : QsaKvView::kVScaleOff;
                reinterpret_cast<int8_t*>(dpg + data_off)[drow * head_dim + d] =
                    reinterpret_cast<const int8_t*>(spg + data_off)[srow * head_dim + d];
                if (d < 4u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 4u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 4u + d];
                }
            }
        } else {
            const size_t srow = static_cast<size_t>(src_pos) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos) * h_kv + h;
            int8_t* dc = is_k ? k_cache : v_cache;
            uint16_t* ds = is_k ? k_scales : v_scales;
            if (kv.q4_kv) {
                const uint32_t half_dim = head_dim >> 1;
                auto* du8 = reinterpret_cast<uint8_t*>(dc);
                if (d < half_dim) du8[drow * half_dim + d] = du8[srow * half_dim + d];
                if (d < 8u) ds[drow * 8u + d] = ds[srow * 8u + d];
            } else {
                dc[drow * head_dim + d] = dc[srow * head_dim + d];
                if (d < 4u) ds[drow * 4u + d] = ds[srow * 4u + d];
            }
        }
    }
}

// High-throughput Warp-Parallel Split-KV online-softmax GQA decode over lossless INT8 KV cache
// (dense or sparse selected_cells), fused with sigmoid output gate from q_full[h, 1, d].
// Grid: h_q (16 blocks), Block: 256 (8 warps per head).
// Each warp processes 1/8 of the KV cells with ZERO __syncthreads() inside the KV loop!
// Each lane owns 8 contiguous dims [lane*8 .. lane*8+7] -> single 64-bit (int2) coalesced load per cell!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
// sm_61 only helper: pack 4 pre-scaled floats into one int8x4 word (per-64-dim amax quantization for
// the dp4a QSA Q*K dot). Values are quantized AFTER the log2(e)/sqrt(d) pre-scale fold.
__device__ __forceinline__ int32_t pack_i8x4_f32(float a, float b, float c, float d, float inv) {
    auto q1 = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return static_cast<int32_t>(q1(a) | (q1(b) << 8) | (q1(c) << 16) | (q1(d) << 24));
}
#endif

__global__ void qsa_gqa_decode_i8_gated_kernel(const float* __restrict__ q,
                                               const int8_t* __restrict__ k_cache,
                                               const uint16_t* __restrict__ k_scales,
                                               const int8_t* __restrict__ v_cache,
                                               const uint16_t* __restrict__ v_scales,
                                               const float* __restrict__ q_full,
                                               const int32_t* __restrict__ selected_cells,
                                               float* __restrict__ out,
                                               int32_t n_cells,
                                               uint32_t h_q,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t qh = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;    // 0..7 (8 warps split the KV sequence!)
    const uint32_t lane = tid & 31u;  // 0..31 (each lane owns 8 contiguous dims: lane*8 .. lane*8+7)
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;     // 0..3 (all 8 dims lie inside ONE 64-element scale group!)
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: per-64-dim-group q8 quantization on the SAME log2(e)/sqrt(d)-pre-scaled values as the
    // window/split2 kernels (bit-identical words -> exact cross-kernel parity); ln2 folds back into
    // q_sc so this kernel's natural-log expf softmax below stays domain-correct.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // ZERO __syncthreads() inside this entire loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (selected_cells != nullptr) ? selected_cells[idx] : idx;
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    // Merge the 8 warps' partial softmax accumulators in ONE single __syncthreads()!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    // Thread tid (0..255) merges dim `tid` across all 8 warps and applies sigmoid output gate!
    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out[static_cast<size_t>(qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid gate: Grid (h_q, batch), Block 256!
// Runs all `batch` tokens in parallel (96 blocks saturating all 26 SMs, sharing prefix KV cache in L2!).
__global__ void qsa_gqa_decode_i8_gated_window_kernel(const float* __restrict__ q_all,
                                                      const int8_t* __restrict__ k_cache,
                                                      const uint16_t* __restrict__ k_scales,
                                                      const int8_t* __restrict__ v_cache,
                                                      const uint16_t* __restrict__ v_scales,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      int32_t base_pos,
                                                      uint32_t h_q,
                                                      uint32_t h_kv,
                                                      uint32_t head_dim,
                                                      const int32_t* __restrict__ selected_cells_batch,
                                                      int32_t budget,
                                                      QsaKvView kv,
                                                      uint32_t branch_split,
                                                      TreeSpecDesc tree,
                                                      const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    const float* q_ptr = q_all + (static_cast<size_t>(step) * h_q + qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: same per-64-dim-group q8 quantization as qsa_gqa_decode_i8_gated_kernel (bit-identical
    // words -> exact parity); ln2 folds back for this kernel's natural-log expf softmax.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Split-KV QSA Attention (Grid (h_q/4, batch), Block 256):
// All 8 warps split n_cells in parallel with ZERO __syncthreads() in the K/V loop!
// Each thread holds 4 Q-heads sharing 1 KV head in registers -> 4x LESS L2/GDDR7 K/V traffic AND 4x fewer int8->f32 unpacks!
// Works identically for BOTH dense AND sparse QSA (all 4 Q-heads of token `step` share the exact same selected_cells)!
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_window_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         const float* __restrict__ q_full_all,
                                         float* __restrict__ out_all,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         TreeSpecDesc tree) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    // Load 4 Q-heads into registers (32 floats) and pre-scale by log2(e)/sqrt(d) ONCE!
    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    // ZERO __syncthreads() in the entire K/V loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        // Unpack K ONCE and reuse across all 4 Q-heads! (sm_61: raw int8 words feed __dp4a.)
        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610 && __CUDA_ARCH__ != 750)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        // Unpack V ONCE into 8 floats and reuse across all 4 Q-heads!
        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    // Reuse ONE 8 KB shared-memory slab sequentially across the 4 Q-heads (only 4 tiny merges total!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        const uint32_t qh = qh0 + h;
        const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
        out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
        if (h < 3u) __syncthreads();
    }
}

// Stage 3B: Split-KV=2 4-Head-Per-Warp QSA Attention (Grid (h_q/4, batch, 2) = 40..64 CTAs on 26 SMs!).
// Eliminates SM under-fill at batch=4..6 and wave tail at batch=7..8, writing 258-float partials per (step, qh, split).
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_split2_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         float* __restrict__ split_scratch,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         TreeSpecDesc tree) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    for (int32_t idx = static_cast<int32_t>(split * 8u + wid); idx < n_cells; idx += 16) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610 && __CUDA_ARCH__ != 750)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const uint32_t qh = qh0 + h;
        float* sp = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + split) * 258u;
        if (tid == 0u) {
            sp[0] = g_max;
            sp[1] = g_l;
        }
        sp[2u + tid] = g_o;
        if (h < 3u) __syncthreads();
    }
}

__global__ void qsa_gqa_decode_i8_gated_merge2_kernel(const float* __restrict__ split_scratch,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      uint32_t h_q,
                                                      uint32_t head_dim) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* s0 = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + 0u) * 258u;
    const float* s1 = s0 + 258u;
    const float m0 = s0[0], l0 = s0[1];
    const float m1 = s1[0], l1 = s1[1];
    const float g_max = fmaxf(m0, m1);
    const float w0 = (l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
    const float g_l = l0 * w0 + l1 * w1;
    const float g_o = s0[2u + tid] * w0 + s1[2u + tid] * w1;
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Unified Sparse + Dense Split-KV Tensor-Core Attention for Sign-Magnitude Group-32 INT4 KV!
// Unpacks 4 INT4 nibbles -> 4 FP8-E4M3 bytes in 6 instructions via __byte_perm (int4x4_to_fp8x4).
// Phase 5 cleanup:
//   - Unions s_k[32][272] & XOR-swizzled s_vt_u32[4][64][8] + shared s_sc[8][33] (24 KB -> 14.1 KiB SMEM -> 4+ CTAs/SM!)
//   - Zero SMEM bank conflicts on s_k (68 words/row: 68%32==4), s_vt_u32 (t4^grp), and s_sc[8][33]
//   - 4-token __byte_perm register transpose (16 STS.32 vs 64 bank-conflicted STS.U8!)
//   - 4-warp parallel online softmax (2 Q-heads/warp, 0 idle warps, log2(e) exp2f) overlapped with V loads + PDL!
// Grid: dim3(h_kv=2, n_splits, batch), Block: 128 (4 warps x 64 dims/warp = 2 Group-32 scales/warp).
template <bool SingleSplit = false, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 4)
qsa_sparse_splitkv_i4_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split,
                                TreeSpecDesc tree,
                                const int32_t* __restrict__ base_pos_dev = nullptr,
                                const float* __restrict__ q_full_all = nullptr,
                                float* __restrict__ out_all = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    union QsaI4TcSmem {
        alignas(16) uint8_t s_q_init[8][256];              //  2,048 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];          //  8,704 B (68 words/row -> 0 bank conflicts!)
                alignas(16) uint32_t s_vt_u32[4][64][8];   //  8,192 B (XOR-swizzled -> 0 read bank conflicts!)
            } buf;                                         //  8,704 B
            alignas(16) float s_sp[4][8][33];              //  4,224 B
            alignas(16) float s_sc[8][33];                 //  1,056 B (reused for K scales then V scales!)
            alignas(16) int32_t s_tok[32];                 //    128 B (cached cell indices for current tile)
            alignas(16) float s_al[8];                     //     32 B
        } kv;                                              // 14,144 B TOTAL (was 23,968 B!)
        alignas(16) float s_out[8][256];                   //  8,192 B
    };
    static_assert(sizeof(QsaI4TcSmem) <= 15360u, "QsaI4TcSmem must stay <= 15 KiB for >= 4 CTAs/SM");
    __shared__ QsaI4TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if constexpr (SingleSplit) {
            for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j * 32u + lane] = 0.0f;
            }
        } else if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3 (pre-scaled by log2(e)/sqrt(256) for exp2f!).
    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc * kAttnScaleLog2;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    const float qsc_sm0 = s_qsc[d_grp * 2u + 0u];
    const float qsc_sm1 = s_qsc[d_grp * 2u + 1u];
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    // Each warp owns 2 Q-heads for 4-warp parallel online softmax (0 idle warps!).
    float m_cur[2] = {-1e30f, -1e30f};
    float l_cur[2] = {0.0f, 0.0f};
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;           // 0..3 (64 dims each)
    const uint32_t d_loc0 = (lane & 7u) * 8u;  // 0, 8, ..., 56 (multiple of 8 -> (d_loc0 + j) & 7 == j!)

    // 1. CTA-uniform loop over 32-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
        // Phase A: Load K + K-scales for 8 consecutive tokens/warp (t_base = d_grp * 8 + 0..7) and cache s_tok[32].
        const int32_t t_base = static_cast<int32_t>(d_grp * 8u);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
                if (lane == 0u) sm.kv.s_tok[t_loc] = t;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                if (lane < 8u) {
                    sm.kv.s_sc[lane][t_loc] = f16_to_f32(ks_ptr[lane]);
                }
            } else {
                if (lane == 0u) sm.kv.s_tok[t_loc] = -1;
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                if (lane < 8u) sm.kv.s_sc[lane][t_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Phase B: QK^T via Tensor Cores (0 bank conflicts on s_k[32][272] and s_sc[8][33]!).
        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_sc[g][c0], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_sc[g][c1], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();  // s_k & K-scales are now DEAD -> reuse buf for s_vt_u32 & s_sc for V-scales!

        // Phase C1: Issue global V & V-scale loads for our 8 consecutive tokens BEFORE softmax to hide GDDR7/L2 latency!
        uint32_t pv[8];
        uint16_t vs_raw[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            const int32_t t = sm.kv.s_tok[t_loc];
            if (t >= 0) {
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                pv[k] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                vs_raw[k] = (lane < 8u) ? vs_ptr[lane] : 0u;
            } else {
                pv[k] = 0u;
                vs_raw[k] = 0u;
            }
        }

        // Phase C2: 4-warp parallel online softmax (2 Q-heads/warp, 32 lanes = 32 tokens, ZERO idle warps!).
        const float qsc_pair[2] = {qsc_sm0, qsc_sm1};
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h = d_grp * 2u + hi;
            const bool valid_t = (static_cast<int32_t>(lane) < n_t);
            const float s = valid_t
                ? ((sm.kv.s_sp[0][h][lane] + sm.kv.s_sp[1][h][lane] +
                    sm.kv.s_sp[2][h][lane] + sm.kv.s_sp[3][h][lane]) * qsc_pair[hi])
                : -1e30f;
            const float rmax = warp_max(s);
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur[hi], rmax) : m_cur[hi];
            const float alpha = has ? ((l_cur[hi] > 0.0f) ? exp2f(m_cur[hi] - nm) : 0.0f) : 1.0f;
            const float e = (has && valid_t) ? exp2f(s - nm) : 0.0f;
            const float rsum = warp_sum(e);
            if (has) {
                l_cur[hi] = fmaf(l_cur[hi], alpha, rsum);
                m_cur[hi] = nm;
            }
            sm.kv.s_sp[0][h][lane] = e;
            if (lane == 0u) sm.kv.s_al[h] = alpha;
        }

        // Phase C3: 4x4 in-register __byte_perm V transpose -> 16 coalesced STS.32 into XOR-swizzled s_vt_u32!
#pragma unroll
        for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
            const uint32_t t4_col = d_grp * 2u + g4;
            const uint32_t p0 = pv[g4 * 4u + 0u];
            const uint32_t p1 = pv[g4 * 4u + 1u];
            const uint32_t p2 = pv[g4 * 4u + 2u];
            const uint32_t p3 = pv[g4 * 4u + 3u];
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 & 0xFFFFu);
                const uint32_t a1 = int4x4_to_fp8x4(p1 & 0xFFFFu);
                const uint32_t a2 = int4x4_to_fp8x4(p2 & 0xFFFFu);
                const uint32_t a3 = int4x4_to_fp8x4(p3 & 0xFFFFu);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 0u][t4_col ^ 0u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 1u][t4_col ^ 1u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 2u][t4_col ^ 2u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 3u][t4_col ^ 3u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 >> 16);
                const uint32_t a1 = int4x4_to_fp8x4(p1 >> 16);
                const uint32_t a2 = int4x4_to_fp8x4(p2 >> 16);
                const uint32_t a3 = int4x4_to_fp8x4(p3 >> 16);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 4u][t4_col ^ 4u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 5u][t4_col ^ 5u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 6u][t4_col ^ 6u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 7u][t4_col ^ 7u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }
        if (lane < 8u) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                sm.kv.s_sc[lane][t_base + k] = (vs_raw[k] != 0u) ? f16_to_f32(vs_raw[k]) : 0.0f;
            }
        }
        __syncthreads();

        // Phase D: PV via Tensor Cores (0 bank conflicts on s_vt_u32 & s_sc[8][33]!).
        // Conditional __any_sync O-rescale skip: avoids 16 FMULs whenever no row max grew (bit-exact!).
        const float alpha = sm.kv.s_al[grp];
        if (__any_sync(0xffffffffu, alpha != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o[dt][0] *= alpha;
                o[dt][1] *= alpha;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_sc[g][k0 + j];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_sc[g][k1 + j];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.buf.s_vt_u32[d_grp][dv][t4 ^ grp];
                const uint32_t b1 = sm.kv.buf.s_vt_u32[d_grp][dv][(4u + t4) ^ grp];
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0]);
                o[dt][1] = fmaf(t1, psc, o[dt][1]);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_sc[g][ka + 0u];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_sc[g][ka + 1u];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_sc[g][kb + 0u];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_sc[g][kb + 1u];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t wa = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + (t4 >> 1)) ^ grp];
                    const uint32_t wb = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + 2u + (t4 >> 1)) ^ grp];
                    const uint16_t ha = static_cast<uint16_t>((t4 & 1u) ? (wa >> 16) : (wa & 0xFFFFu));
                    const uint16_t hb = static_cast<uint16_t>((t4 & 1u) ? (wb >> 16) : (wb & 0xFFFFu));
                    const uint32_t b0 = fp8x2_to_f16x2_u32(ha);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(hb);
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0]);
                o[dt][1] = fmaf(t1, psc, o[dt][1]);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Epilogue: SingleSplit fuses normalize + sigmoid gate directly to out_all (skips reduce launch!).
    if constexpr (SingleSplit) {
        if (lane == 0u) {
            s_qsc[d_grp * 2u + 0u] = (l_cur[0] > 0.0f) ? (1.0f / l_cur[0]) : 0.0f;
            s_qsc[d_grp * 2u + 1u] = (l_cur[1] > 0.0f) ? (1.0f / l_cur[1]) : 0.0f;
        }
        __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
        const float inv_l = s_qsc[grp];
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
            sm.s_out[grp][d0 + 0u] = o[dt][0] * inv_l;
            sm.s_out[grp][d0 + 1u] = o[dt][1] * inv_l;
        }
        __syncthreads();
        const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 512u;
        for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
            const uint32_t h_abs = kvh * 8u + h_loc;
            const float* gate_ptr = q_full + static_cast<size_t>(h_abs) * 512u + 256u;
            float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
            }
        }
        pdl_trigger();
        return;
    }

    // Multi-split: write split partial (m, l, o[256]) to split_scratch with 100% coalesced 128B warp stores.
    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h_abs = kvh * 8u + d_grp * 2u + hi;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u;
            dst[0] = m_cur[hi];
            dst[1] = l_cur[hi];
        }
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// 2-Token Packed m16n8k32 Dense QSA Verify (pos <= 2048) + Optional Single-Split Fused Epilogue!
// Pairs 2 consecutive verify tokens x 8 GQA heads = 16 full MMA rows (0 wasted TC rows, 2x fewer
// Q4 KV loads, INT4->FP8 unpacks, __byte_perm V transposes, and QK/PV MMAs!). Exact per-token causal mask!
// Grid: dim3(h_kv=2, n_splits, (batch+1)/2), Block: 128 (4 warps x 64 dims/warp).
template <bool SingleSplit = false, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 3)
qsa_dense_splitkv_2tok_i4_tc_kernel(const float* __restrict__ q_all,
                                    const int8_t* __restrict__ k_cache,
                                    const uint16_t* __restrict__ k_scales,
                                    const int8_t* __restrict__ v_cache,
                                    const uint16_t* __restrict__ v_scales,
                                    float* __restrict__ split_scratch,
                                    int32_t base_pos,
                                    uint32_t batch,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    QsaKvView kv,
                                    const float* __restrict__ q_full_all = nullptr,
                                    float* __restrict__ out_all = nullptr,
                                    const int32_t* __restrict__ base_pos_dev = nullptr) {
    union QsaDense2TokSmem {
        alignas(16) uint8_t s_q_init[2][8][256];           //  4,096 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];          //  8,704 B (0 bank conflicts!)
                alignas(16) uint32_t s_vt_u32[4][64][8];   //  8,192 B (XOR-swizzled -> 0 bank conflicts!)
            } buf;                                         //  8,704 B
            alignas(16) float s_sp[4][16][33];             //  8,448 B
            alignas(16) float s_sc[8][33];                 //  1,056 B
            alignas(16) float s_al[16];                    //     64 B
        } kv;                                              // 18,272 B TOTAL (<= 19 KiB -> >= 3-5 CTAs/SM!)
        alignas(16) float s_out[8][256];                   //  8,192 B (reused sequentially for step0 then step1)
    };
    static_assert(sizeof(QsaDense2TokSmem) <= 19456u, "QsaDense2TokSmem must fit >= 3 CTAs/SM");
    __shared__ QsaDense2TokSmem sm;
    __shared__ float s_qsc[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step0 = blockIdx.z * 2u;
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor is
    // still writing. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = seq_len0 + 1;
    const int32_t n_cells = has_q1 ? seq_len1 : seq_len0;

    const uint32_t eff_splits = SingleSplit
                                    ? 1u
                                    : min(n_splits, max(1u, static_cast<uint32_t>((n_cells + 31) >> 5)));
    const int32_t per_sp = SingleSplit
                               ? n_cells
                               : ((n_cells + static_cast<int32_t>(eff_splits) - 1) / static_cast<int32_t>(eff_splits));
    const int32_t idx_lo = SingleSplit ? 0 : (static_cast<int32_t>(sp) * per_sp);
    const int32_t idx_hi = SingleSplit
                               ? n_cells
                               : ((sp < eff_splits && idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo);
    const int32_t n_toks = idx_hi - idx_lo;

    if (n_toks <= 0) {
        if constexpr (SingleSplit) {
            for (uint32_t q_i = 0u; q_i < (has_q1 ? 2u : 1u); ++q_i) {
                const uint32_t st = step0 + q_i;
                for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                    const uint32_t h_abs = kvh * 8u + h_loc;
                    float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst[j * 32u + lane] = 0.0f;
                }
            }
        } else if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst0 = split_scratch + ((static_cast<size_t>(step0) * h_q + qh_w) * n_splits + sp) * 258u;
            dst0[0] = -FLT_MAX;
            dst0[1] = 0.0f;
            if (has_q1) {
                float* dst1 = split_scratch + ((static_cast<size_t>(step1) * h_q + qh_w) * n_splits + sp) * 258u;
                dst1[0] = -FLT_MAX;
                dst1[1] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // 0. Quantize all 8 GQA Q heads for step0 and (if has_q1) step1 to FP8-E4M3 (pre-scaled by log2(e)/16).
    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    const uint32_t n_qrows = has_q1 ? 16u : 8u;
    for (uint32_t qr = d_grp; qr < n_qrows; qr += 4u) {
        const uint32_t q_i = qr >> 3;
        const uint32_t h_loc = qr & 7u;
        const uint32_t st = step0 + q_i;
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[q_i][h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[qr] = qsc * kAttnScaleLog2;
    }
    if (!has_q1 && tid < 8u) {
        s_qsc[8u + tid] = 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa0[2][2], qa1[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa0[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[0][grp][ko + t4 * 4u]);
        qa0[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[0][grp][ko + 16u + t4 * 4u]);
        qa1[ki][0] = has_q1 ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[1][grp][ko + t4 * 4u]) : 0u;
        qa1[ki][1] = has_q1 ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[1][grp][ko + 16u + t4 * 4u]) : 0u;
    }
#else
    uint32_t qa16_0[4][2], qa16_1[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16_0[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[0][grp][ko + t4 * 2u]));
        qa16_0[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[0][grp][ko + 8u + t4 * 2u]));
        qa16_1[ki][0] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[1][grp][ko + t4 * 2u])) : 0u;
        qa16_1[ki][1] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[1][grp][ko + 8u + t4 * 2u])) : 0u;
    }
#endif
    const float qsc_sm[4] = {
        s_qsc[d_grp * 2u + 0u], s_qsc[d_grp * 2u + 1u],
        s_qsc[8u + d_grp * 2u + 0u], s_qsc[8u + d_grp * 2u + 1u]
    };
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o0[8][2], o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    const int32_t t_base = static_cast<int32_t>(d_grp * 8u);

    // 1. CTA-uniform loop over shared 32-token dense KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
        // Phase A: Load K + K-scales ONCE for both verify tokens!
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t t = idx_lo + off + t_loc;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                if (lane < 8u) {
                    sm.kv.s_sc[lane][t_loc] = f16_to_f32(ks_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                if (lane < 8u) sm.kv.s_sc[lane][t_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Phase B: Full 16-row QK^T via Tensor Cores (rows 0..7 = step0, rows 8..15 = step1!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa0[ki][0], qa1[ki][0], qa0[ki][1], qa1[ki][1], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, t2, t3,
                                     qa16_0[ki * 2u + sub][0], qa16_1[ki * 2u + sub][0],
                                     qa16_0[ki * 2u + sub][1], qa16_1[ki * 2u + sub][1], b0, b1);
                }
#endif
                const float sc0 = sm.kv.s_sc[g][c0];
                const float sc1 = sm.kv.s_sc[g][c1];
                ps0[nb][0] = fmaf(t0, sc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, sc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, sc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, sc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();  // s_k & K-scales dead -> reuse buf for s_vt_u32 & s_sc for V-scales!

        // Phase C1: Issue global V & V-scale loads ONCE for both verify tokens BEFORE softmax!
        uint32_t pv[8];
        uint16_t vs_raw[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t t = idx_lo + off + t_loc;
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                pv[k] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                vs_raw[k] = (lane < 8u) ? vs_ptr[lane] : 0u;
            } else {
                pv[k] = 0u;
                vs_raw[k] = 0u;
            }
        }

        // Phase C2: 4-warp parallel online softmax (4 rows/warp: 2 heads x 2 tokens) with exact causal mask!
        const bool valid_t0 = (static_cast<int32_t>(lane) < n_t) && ((idx_lo + off + static_cast<int32_t>(lane)) < seq_len0);
        const bool valid_t1 = has_q1 && (static_cast<int32_t>(lane) < n_t);
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
            const bool valid_t = (q_i == 0u) ? valid_t0 : valid_t1;
#pragma unroll
            for (uint32_t hi = 0u; hi < 2u; ++hi) {
                const uint32_t idx_sm = q_i * 2u + hi;
                const uint32_t h = q_i * 8u + d_grp * 2u + hi;
                const float s = valid_t
                    ? ((sm.kv.s_sp[0][h][lane] + sm.kv.s_sp[1][h][lane] +
                        sm.kv.s_sp[2][h][lane] + sm.kv.s_sp[3][h][lane]) * qsc_sm[idx_sm])
                    : -1e30f;
                const float rmax = warp_max(s);
                const bool has = (rmax > -1e29f);
                const float nm = has ? fmaxf(m_cur[idx_sm], rmax) : m_cur[idx_sm];
                const float alpha = has ? ((l_cur[idx_sm] > 0.0f) ? exp2f(m_cur[idx_sm] - nm) : 0.0f) : 1.0f;
                const float e = (has && valid_t) ? exp2f(s - nm) : 0.0f;
                const float rsum = warp_sum(e);
                if (has) {
                    l_cur[idx_sm] = fmaf(l_cur[idx_sm], alpha, rsum);
                    m_cur[idx_sm] = nm;
                }
                sm.kv.s_sp[0][h][lane] = e;
                if (lane == 0u) sm.kv.s_al[h] = alpha;
            }
        }

        // Phase C3: 4x4 in-register __byte_perm V transpose ONCE for both verify tokens!
#pragma unroll
        for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
            const uint32_t t4_col = d_grp * 2u + g4;
            const uint32_t p0 = pv[g4 * 4u + 0u];
            const uint32_t p1 = pv[g4 * 4u + 1u];
            const uint32_t p2 = pv[g4 * 4u + 2u];
            const uint32_t p3 = pv[g4 * 4u + 3u];
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 & 0xFFFFu);
                const uint32_t a1 = int4x4_to_fp8x4(p1 & 0xFFFFu);
                const uint32_t a2 = int4x4_to_fp8x4(p2 & 0xFFFFu);
                const uint32_t a3 = int4x4_to_fp8x4(p3 & 0xFFFFu);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 0u][t4_col ^ 0u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 1u][t4_col ^ 1u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 2u][t4_col ^ 2u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 3u][t4_col ^ 3u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 >> 16);
                const uint32_t a1 = int4x4_to_fp8x4(p1 >> 16);
                const uint32_t a2 = int4x4_to_fp8x4(p2 >> 16);
                const uint32_t a3 = int4x4_to_fp8x4(p3 >> 16);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 4u][t4_col ^ 4u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 5u][t4_col ^ 5u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 6u][t4_col ^ 6u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 7u][t4_col ^ 7u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }
        if (lane < 8u) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                sm.kv.s_sc[lane][t_base + k] = (vs_raw[k] != 0u) ? f16_to_f32(vs_raw[k]) : 0.0f;
            }
        }
        __syncthreads();

        // Phase D: Full 16-row PV via Tensor Cores + conditional __any_sync O-rescale skip!
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (has_q1 && __any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = sm.kv.s_sc[g][k0 + j];
                const float vsc1 = sm.kv.s_sc[g][k1 + j];
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.buf.s_vt_u32[d_grp][dv][t4 ^ grp];
                const uint32_t b1 = sm.kv.buf.s_vt_u32[d_grp][dv][(4u + t4) ^ grp];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_sc[g][ka + 0u];
                const float va1 = sm.kv.s_sc[g][ka + 1u];
                const float vb0 = sm.kv.s_sc[g][kb + 0u];
                const float vb1 = sm.kv.s_sc[g][kb + 1u];
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t wa = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + (t4 >> 1)) ^ grp];
                    const uint32_t wb = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + 2u + (t4 >> 1)) ^ grp];
                    const uint16_t ha = static_cast<uint16_t>((t4 & 1u) ? (wa >> 16) : (wa & 0xFFFFu));
                    const uint16_t hb = static_cast<uint16_t>((t4 & 1u) ? (wb >> 16) : (wb & 0xFFFFu));
                    const uint32_t b0 = fp8x2_to_f16x2_u32(ha);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(hb);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Epilogue: SingleSplit writes gated output directly (skips reduce!); else writes split partials!
    if constexpr (SingleSplit) {
        if (lane == 0u) {
            s_qsc[d_grp * 2u + 0u] = (l_cur[0] > 0.0f) ? (1.0f / l_cur[0]) : 0.0f;
            s_qsc[d_grp * 2u + 1u] = (l_cur[1] > 0.0f) ? (1.0f / l_cur[1]) : 0.0f;
            s_qsc[8u + d_grp * 2u + 0u] = (l_cur[2] > 0.0f) ? (1.0f / l_cur[2]) : 0.0f;
            s_qsc[8u + d_grp * 2u + 1u] = (l_cur[3] > 0.0f) ? (1.0f / l_cur[3]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
            if (q_i == 1u && !has_q1) break;
            const float inv_l = s_qsc[q_i * 8u + grp];
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
                sm.s_out[grp][d0 + 0u] = ((q_i == 0u) ? o0[dt][0] : o1[dt][0]) * inv_l;
                sm.s_out[grp][d0 + 1u] = ((q_i == 0u) ? o0[dt][1] : o1[dt][1]) * inv_l;
            }
            __syncthreads();
            const uint32_t st = step0 + q_i;
            const float* q_full = q_full_all + static_cast<size_t>(st) * h_q * 512u;
            for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* gate_ptr = q_full + static_cast<size_t>(h_abs) * 512u + 256u;
                float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
                }
            }
            if (q_i == 0u && has_q1) __syncthreads();
        }
        pdl_trigger();
        return;
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h_abs = kvh * 8u + d_grp * 2u + hi;
            float* dst0 = split_scratch + ((static_cast<size_t>(step0) * h_q + h_abs) * n_splits + sp) * 258u;
            dst0[0] = m_cur[hi];
            dst0[1] = l_cur[hi];
            if (has_q1) {
                float* dst1 = split_scratch + ((static_cast<size_t>(step1) * h_q + h_abs) * n_splits + sp) * 258u;
                dst1[0] = m_cur[2u + hi];
                dst1[1] = l_cur[2u + hi];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
        if (q_i == 1u && !has_q1) break;
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
            sm.s_out[grp][d0 + 0u] = (q_i == 0u) ? o0[dt][0] : o1[dt][0];
            sm.s_out[grp][d0 + 1u] = (q_i == 0u) ? o0[dt][1] : o1[dt][1];
        }
        __syncthreads();
        const uint32_t st = step0 + q_i;
        for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
            const uint32_t h_abs = kvh * 8u + h_loc;
            float* dst = split_scratch + ((static_cast<size_t>(st) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
            }
        }
        if (q_i == 0u && has_q1) __syncthreads();
    }
    pdl_trigger();
}

// Unified Sparse + Dense Split-KV FP16 Tensor-Core Attention for lossless Group-64 INT8 KV!
// Works identically on sm_86, sm_89, sm_120a, and sm_121a (int8 [-127..127] -> FP16 is 100% lossless!).
// Each warp owns 64 dims = exactly ONE INT8 scale group -> 21.4 KiB SMEM, 0 spills, up to 16 splits!
__global__ void __launch_bounds__(128, 3)
qsa_sparse_splitkv_i8_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split,
                                TreeSpecDesc tree,
                                const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    union QsaI8TcSmem {
        alignas(16) uint16_t s_q_init[8][256];      //  4,096 B (__half)
        struct {
            alignas(16) uint16_t s_k[16][264];      //  8,448 B (__half, 16-byte aligned rows)
            alignas(16) uint16_t s_vt[4][64][20];   // 10,240 B (__half, 4-byte aligned rows)
            alignas(16) float s_sp[4][8][17];       //  2,176 B
            alignas(16) float s_al[8];              //     32 B
            alignas(16) float s_ksc[16][4];         //    256 B
            alignas(16) float s_vsc[16][4];         //    256 B
        } kv;                                       // 21,408 B
        alignas(16) float s_out[8][256];            //  8,192 B
    };
    static_assert(sizeof(QsaI8TcSmem) <= 24576u, "QsaI8TcSmem must fit well within 48 KiB");
    __shared__ QsaI8TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 1 exact INT8 group-64!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t qh = kvh * 8u + grp;

    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Normalize and convert all 8 GQA Q heads to FP16 (immune to FP16 overflow/underflow).
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 256.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        uint4 out4;
        out4.x = pack_f32x2_f16x2_u32(q0.x * inv, q0.y * inv);
        out4.y = pack_f32x2_f16x2_u32(q0.z * inv, q0.w * inv);
        out4.z = pack_f32x2_f16x2_u32(q1.x * inv, q1.y * inv);
        out4.w = pack_f32x2_f16x2_u32(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint4*>(&sm.s_q_init[h_loc][lane * 8u]) = out4;
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)
    const float qsc = s_qsc[grp] * kAttnScaleLog2;

    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 2u]);
        qa16[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]);
    }
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    // 1. CTA-uniform loop over 16-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 16) {
        const int32_t n_t = min(16, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 4; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
                const int8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const int8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * 256u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                    v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * 256u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = k_cache + row_idx * 256u;
                    ks_ptr = k_scales + row_idx * 4u;
                    v_row_ptr = v_cache + row_idx * 256u;
                    vs_ptr = v_scales + row_idx * 4u;
                }
                const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + lane * 8u);
                uint4 kh4;
                kh4.x = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.x & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF)));
                kh4.y = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF)));
                kh4.z = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.y & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF)));
                kh4.w = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF)));
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = kh4;

                const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + lane * 8u);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.x & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.y & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF)));
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // QK^T via FP16 Tensor Cores (all 4 K=16 steps share ONE group-64 scale s_ksc[c][d_grp]).
#pragma unroll
        for (uint32_t nb = 0u; nb < 2u; ++nb) {
            const uint32_t kr = nb * 8u + grp;
            const uint32_t c0 = nb * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = d_grp * 64u + ki * 16u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 8u + t4 * 2u]);
                mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki][0], 0u, qa16[ki][1], 0u, b0, b1);
            }
            sm.kv.s_sp[d_grp][grp][c0] = t0 * sm.kv.s_ksc[c0][d_grp];
            sm.kv.s_sp[d_grp][grp][c1] = t1 * sm.kv.s_ksc[c1][d_grp];
        }
        __syncthreads();

        // Online softmax on warp 0 (d_grp == 0 is warp-uniform).
        if (d_grp == 0u) {
            float sv[2][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? exp2f(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? exp2f(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        // PV via FP16 Tensor Cores (1 Group-64 V scale per warp = 64 output dims).
        const float alpha = sm.kv.s_al[grp];
        const uint32_t ka = t4 * 2u;
        const uint32_t kb = 8u + t4 * 2u;
        const float p0 = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc[ka + 0u][d_grp];
        const float p1 = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc[ka + 1u][d_grp];
        const float p2 = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc[kb + 0u][d_grp];
        const float p3 = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc[kb + 1u][d_grp];
        float pmax = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
        const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
        const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
        const uint32_t pa0 = pack_f32x2_f16x2_u32(p0 * inv_p, p1 * inv_p);
        const uint32_t pa2 = pack_f32x2_f16x2_u32(p2 * inv_p, p3 * inv_p);
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t dv = dt * 8u + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][ka]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][kb]);
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
            o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
            o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch.
    if (d_grp == 0u && t4 == 0u) {
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * n_splits + sp) * 258u;
        dst[0] = m_cur;
        dst[1] = l_cur;
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// Each split stores both softmax statistics followed by all 256 output dimensions.
static_assert(QsaKvView::kSplitStrideFloats == 2u + 256u);
constexpr uint32_t kMaxDecodeSplits = 128u;

// Warp zero reduces up to four stripes. Keep the original one-stripe path for small grids.
template <uint32_t MaxSplits>
__global__ void qsa_sparse_splitkv_reduce_kernel(const float* __restrict__ split_scratch,
                                                 const float* __restrict__ q_full_all,
                                                 float* __restrict__ out_all,
                                                 uint32_t h_q,
                                                 uint32_t head_dim,
                                                 uint32_t n_splits) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    __shared__ float s_fac[MaxSplits];
    __shared__ float s_inv_gl;

    // Preload q_full output gate + sigmoid BEFORE pdl_wait() (written 3+ kernels earlier!).
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_sig = sigmoidf(q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid]);

    const float* base = split_scratch + (static_cast<size_t>(step) * h_q + qh) * n_splits * 258u;
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor is
    // still writing split_scratch. Guards moved here; the preload above intentionally stays before the wait.
    pdl_wait();
    if (tid >= head_dim || n_splits == 0u || n_splits > MaxSplits) return;
    // Warp 0 only (tid < 32 is strictly warp-uniform!).
    if (tid < 32u) {
        constexpr uint32_t stripes = MaxSplits / 32u;
        float m[stripes], l[stripes];
        float local_max = -FLT_MAX;
#pragma unroll
        for (uint32_t i = 0; i < stripes; ++i) {
            const uint32_t sp = tid + 32u * i;
            m[i] = sp < n_splits ? base[sp * 258u] : -FLT_MAX;
            l[i] = sp < n_splits ? base[sp * 258u + 1u] : 0.0f;
            if (l[i] > 0.0f) local_max = fmaxf(local_max, m[i]);
        }
        const float gm = warp_max(local_max);
        float local_sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < stripes; ++i) {
            const float f = l[i] > 0.0f ? exp2f(m[i] - gm) : 0.0f;
            s_fac[tid + 32u * i] = f;
            local_sum += l[i] * f;
        }
        const float gl = warp_sum(local_sum);
        if (tid == 0u) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float go = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float fac = s_fac[sp];
        if (fac > 0.0f) {
            go = fmaf(base[static_cast<size_t>(sp) * 258u + 2u + tid], fac, go);
        }
    }
    const float attn_d = go * s_inv_gl;
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * gate_sig;
    pdl_trigger();
}

}  // namespace

bool qsa_prep_qkv_rope_i8(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                          const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                          int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev, int32_t pos,
                          uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_i8_kernel<<<h_q + 2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_prep_qkv_rope_i8", err);
}

static uint32_t large_decode_splits(uint32_t target, uint32_t groups, uint32_t cells, uint32_t max_fit) {
    // Two KV heads per group. Avoid subdividing a full 32-token tile.
    const uint32_t want = (target + groups) / (2u * groups);
    const uint32_t useful = std::max(1u, cells / 32u);
    return std::min(std::min(want, kMaxDecodeSplits), std::min(useful, max_fit));
}

static uint32_t choose_qsa_tc_splits(uint32_t batch, uint32_t h_q, uint32_t max_cells, uint32_t split_scratch_floats) {
    const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
    if (per_split_floats == 0ull || split_scratch_floats < per_split_floats) return 0u;
    const uint32_t max_fit = static_cast<uint32_t>(split_scratch_floats / per_split_floats);
    if (batch <= 8u && ops::large_blackwell_decode()) {
        return large_decode_splits(256u, batch, max_cells, max_fit);
    }
    uint32_t want = 1u;
    if (batch == 1u) want = 26u;         // 52 CTAs = exact 2 CTAs/SM across 26 SMs
    else if (batch == 2u) want = 20u;    // 80 CTAs (~3 CTAs/SM)
    else if (batch <= 4u) want = 12u;    // 72..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 8u) want = 6u;     // 60..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 12u) want = 4u;    // 72..96 CTAs (1 wave!)
    else if (batch <= 16u) want = 3u;    // 78..96 CTAs (1 wave!)
    else want = 1u;                      // prefill already saturates 26 SMs
    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
    const uint32_t capped = std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                               std::min<uint32_t>(useful, 32u));
    return std::max<uint32_t>(1u, capped);
}

static void ensure_qsa_decode_tc_smem_carveout(bool q4_kv) {
    static std::once_flag i4_once;
    static std::once_flag i8_once;
    if (q4_kv) {
        std::call_once(i4_once, [] {
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<false, true>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<false, false>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<true, true>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<true, false>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<false, true>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<false, false>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<true, true>));
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<true, false>));
        });
    } else {
        std::call_once(i8_once, [] {
            qsa_set_max_smem(reinterpret_cast<const void*>(qsa_sparse_splitkv_i8_tc_kernel));
        });
    }
}

bool qsa_gqa_decode_i8_gated(const float* q_dev, const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                             const int32_t* selected_cells_dev, float* out_dev, int32_t n_cells,
                             uint32_t h_q, uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                             QsaKvView kv, float* split_scratch_dev, uint32_t split_scratch_floats) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u && n_cells > 0) {
        const uint32_t n_splits = choose_qsa_tc_splits(1u, h_q, static_cast<uint32_t>(n_cells), split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(h_q) * n_splits * QsaKvView::kSplitStrideFloats <= split_scratch_floats);
            ensure_qsa_decode_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                const bool qmma_sf = use_qsa_qmma_sf();
                if (n_splits == 1u) {
                    return qmma_sf
                        ? pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, true>,
                                     dim3(h_kv, 1u, 1u), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                     TreeSpecDesc{}, static_cast<const int32_t*>(nullptr), q_full_dev, out_dev)
                        : pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, false>,
                                     dim3(h_kv, 1u, 1u), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                     TreeSpecDesc{}, static_cast<const int32_t*>(nullptr), q_full_dev, out_dev);
                }
                const bool ok = qmma_sf
                    ? pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, true>,
                                 dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                 TreeSpecDesc{}, static_cast<const int32_t*>(nullptr),
                                 static_cast<const float*>(nullptr), static_cast<float*>(nullptr))
                    : pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, false>,
                                 dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                 TreeSpecDesc{}, static_cast<const int32_t*>(nullptr),
                                 static_cast<const float*>(nullptr), static_cast<float*>(nullptr));
                if (!ok) return false;
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                TreeSpecDesc{}, static_cast<const int32_t*>(nullptr))) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err,
                              n_splits <= 32u ? qsa_sparse_splitkv_reduce_kernel<32u>
                                              : qsa_sparse_splitkv_reduce_kernel<kMaxDecodeSplits>,
                              dim3(h_q, 1u), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    qsa_gqa_decode_i8_gated_kernel<<<h_q, head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, selected_cells_dev, out_dev, n_cells, h_q, h_kv, head_dim, kv);
    return check_launch("qsa_gqa_decode_i8_gated", err);
}

bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                                 const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                                 int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                 uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                 void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                 TreeSpecDesc tree, const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    return pdl_launch("qsa_prep_qkv_rope_i8_window", err, qsa_prep_qkv_rope_i8_window_kernel,
                      dim3(h_q + 2u * h_kv, batch), dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                      q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
                      k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                      base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, branch_split,
                      rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
}

// Wave 5A F5 launcher: fused QSA prep + MQA indexer K append in ONE PDL-v2 launch. Grid (h_q+2*h_kv) x
// (B+1) blocks of head_dim threads (= 20 x (B+1) x 256 for Qwen4). Mirrors qsa_prep_qkv_rope_i8_window +
// qsa_indexer_append_k_window.
bool qsa_prep_qkv_rope_and_indexer_append_i8_window(
    const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
    const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
    int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev, int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
    int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
    float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
    int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev, TreeSpecDesc tree, const int32_t* base_pos_dev,
    const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off, const float* idx_k_ln_dev,
    float* idx_tail_3x128_dev, float* idx_pooled_k_dev, uint32_t idx_dim, uint8_t* snap_base_dev,
    uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes, float* save_k_raw_dev, uint64_t path_packed) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    // The fused block is dim3(head_dim); the shared indexer body sums exactly the four warp partials in
    // smem[0..3] (steer/Opus round 2), so idx_dim must be exactly 128 and the block must cover it.
    EXTENSA_ASSERT(idx_dim == 128u && head_dim >= idx_dim);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    const uint32_t n_prep_heads = h_q + 2u * h_kv;
    // 2D grid: (n_prep_heads, batch+1). Rows [0, batch) run the prep body per head; the final row runs
    // the MQA indexer append in its head-0 block (see kernel comment). Removes the 1D division mapping.
    return pdl_launch("qsa_prep_qkv_rope_and_indexer_append_i8_window", err,
                      qsa_prep_qkv_rope_and_indexer_append_i8_window_kernel,
                      dim3(n_prep_heads, batch + 1u), dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                      q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
                      k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                      base_pos, batch, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, branch_split,
                      rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev,
                      idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
                      idx_dim, snap_base_dev, snap_stride_bytes, idx_tail_small_off_bytes, save_k_raw_dev, path_packed);
}

bool qsa_prep_qkv_rope_bf16q_fp8_window(const uint16_t* q_full_bf16_dev, const float* k_in_dev, const float* v_in_dev,
                                        const float* q_norm_dev, const float* k_norm_dev,
                                        uint8_t* q_fp8_out_dev, float* q_sc_out_dev,
                                        int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                        int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                        int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                        uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                        void* stream, std::string& err, QsaKvView kv,
                                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_bf16q_fp8_window_kernel<<<dim3(h_q + 2u * h_kv, batch), head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_bf16_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_fp8_out_dev, q_sc_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_prep_qkv_rope_bf16q_fp8_window", err);
}

bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv,
                             uint64_t path_packed) {
    if (n_move == 0u || (path_packed == 0ull && branch_b_start <= 1u)) return true;
    qsa_compact_branch_b_kv_kernel<<<2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, branch_b_start, n_move, h_kv, head_dim, kv, path_packed);
    return check_launch("qsa_compact_branch_b_kv", err);
}

bool qsa_gqa_decode_i8_gated_window(const float* q_dev, const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                    float* out_dev, int32_t base_pos, uint32_t batch,
                                    uint32_t h_q, uint32_t h_kv, uint32_t head_dim,
                                    void* stream, std::string& err,
                                    const int32_t* selected_cells_batch, int32_t budget,
                                    QsaKvView kv,
                                    float* split_scratch_dev,
                                    uint32_t branch_split,
                                    uint32_t split_scratch_floats,
                                    TreeSpecDesc tree,
                                    const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    // Prefill fast paths for INT4 KV: Phase 8A 4Q/CTA dense TC & pipelined 2Q/CTA sparse TC.
    const bool qmma_sf = use_qsa_qmma_sf();
    if (base_pos_dev == nullptr && !is_sm61_qsa() && batch >= 16u && branch_split == 0u && !tree.has_branch() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u) {
        const bool all_dense =
            (selected_cells_batch == nullptr) || (budget <= 0) ||
            (base_pos + static_cast<int32_t>(batch) <= budget);
        return launch_prefill_i4_tc_f32_window(
            qmma_sf, all_dense, q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv, cs, err);
    }
    // 2-Token Packed m16n8k32 Dense QSA Verify (pos <= 2048, BOTH non-graph & CUDA Graph base_pos_dev!)
    // Graph replay also caps active splits dynamically at the actual context length.
    if (!is_sm61_qsa() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u &&
        branch_split == 0u && !tree.has_branch() && batch >= 2u && batch < 16u) {
        const bool graph_dense = (base_pos_dev != nullptr && selected_cells_batch == nullptr && budget == 0);
        const bool host_dense = (base_pos_dev == nullptr) &&
                                ((selected_cells_batch == nullptr) || (budget <= 0) ||
                                 (base_pos + static_cast<int32_t>(batch) <= budget)) &&
                                (base_pos + static_cast<int32_t>(batch) >= 48);
        if (graph_dense || host_dense) {
            // A short capture must cover every replay in the dense bucket.
            const uint32_t cells = static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
            const uint32_t max_cells = graph_dense ? std::max(cells, 2048u) : cells;
            const uint32_t n_pairs = (batch + 1u) >> 1;
            uint32_t n_splits = 1u;
            if (max_cells > 32u && split_scratch_dev != nullptr && split_scratch_floats > 0u) {
                const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
                const uint32_t max_fit = (per_split_floats > 0ull)
                    ? static_cast<uint32_t>(split_scratch_floats / per_split_floats) : 0u;
                if (max_fit >= 2u && ops::large_blackwell_decode()) {
                    n_splits = large_decode_splits(170u, n_pairs, max_cells, max_fit);
                } else if (max_fit >= 2u) {
                    // Size splits for 1 full wave at 3 CTAs/SM on 26 SMs (<= 78 CTAs total).
                    uint32_t want = 6u;
                    if (n_pairs <= 1u) want = 26u;       // 52 CTAs
                    else if (n_pairs == 2u) want = 19u;  // 76 CTAs
                    else if (n_pairs == 3u) want = 13u;  // 78 CTAs
                    else if (n_pairs == 4u) want = 9u;   // 72 CTAs (avoids 104-CTA 2-wave tail!)
                    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
                    n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                                                         std::min<uint32_t>(useful, 32u)));
                }
            }
            ensure_qsa_decode_tc_smem_carveout(true);
            if (n_splits == 1u) {
                return qmma_sf
                    ? pdl_launch("qsa_dense_splitkv_2tok_i4_tc_1sp", err, qsa_dense_splitkv_2tok_i4_tc_kernel<true, true>,
                                 dim3(h_kv, 1u, n_pairs), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, batch, h_q, h_kv, kv, q_full_dev, out_dev, base_pos_dev)
                    : pdl_launch("qsa_dense_splitkv_2tok_i4_tc_1sp", err, qsa_dense_splitkv_2tok_i4_tc_kernel<true, false>,
                                 dim3(h_kv, 1u, n_pairs), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, batch, h_q, h_kv, kv, q_full_dev, out_dev, base_pos_dev);
            }
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            const bool ok = qmma_sf
                ? pdl_launch("qsa_dense_splitkv_2tok_i4_tc", err, qsa_dense_splitkv_2tok_i4_tc_kernel<false, true>,
                             dim3(h_kv, n_splits, n_pairs), dim3(128u), 0, cs,
                             q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                             split_scratch_dev, base_pos, batch, h_q, h_kv, kv,
                             static_cast<const float*>(nullptr), static_cast<float*>(nullptr), base_pos_dev)
                : pdl_launch("qsa_dense_splitkv_2tok_i4_tc", err, qsa_dense_splitkv_2tok_i4_tc_kernel<false, false>,
                             dim3(h_kv, n_splits, n_pairs), dim3(128u), 0, cs,
                             q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                             split_scratch_dev, base_pos, batch, h_q, h_kv, kv,
                             static_cast<const float*>(nullptr), static_cast<float*>(nullptr), base_pos_dev);
            if (!ok) return false;
            return pdl_launch("qsa_sparse_splitkv_reduce", err,
                              n_splits <= 32u ? qsa_sparse_splitkv_reduce_kernel<32u>
                                              : qsa_sparse_splitkv_reduce_kernel<kMaxDecodeSplits>,
                              dim3(h_q, batch), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u) {
        const uint32_t max_seq = (base_pos_dev != nullptr)
            ? static_cast<uint32_t>(budget > 0 ? budget : 2048)
            : static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
        const uint32_t max_cells = (selected_cells_batch != nullptr && budget > 0)
                                       ? std::min<uint32_t>(max_seq, static_cast<uint32_t>(budget))
                                       : max_seq;
        const uint32_t n_splits = choose_qsa_tc_splits(batch, h_q, max_cells, split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            ensure_qsa_decode_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                if (n_splits == 1u && base_pos_dev == nullptr) {
                    return qmma_sf
                        ? pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, true>,
                                     dim3(h_kv, 1u, batch), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                     tree, base_pos_dev, q_full_dev, out_dev)
                        : pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, false>,
                                     dim3(h_kv, 1u, batch), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                     tree, base_pos_dev, q_full_dev, out_dev);
                }
                const bool ok = qmma_sf
                    ? pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, true>,
                                 dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                 tree, base_pos_dev, static_cast<const float*>(nullptr), static_cast<float*>(nullptr))
                    : pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, false>,
                                 dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                 tree, base_pos_dev, static_cast<const float*>(nullptr), static_cast<float*>(nullptr));
                if (!ok) return false;
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                tree, base_pos_dev)) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err,
                              n_splits <= 32u ? qsa_sparse_splitkv_reduce_kernel<32u>
                                              : qsa_sparse_splitkv_reduce_kernel<kMaxDecodeSplits>,
                              dim3(h_q, batch), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    if (kv.q4_kv || base_pos_dev != nullptr) {
        qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split,
            tree, base_pos_dev);
        return check_launch("qsa_gqa_decode_i8_gated_window", err);
    }
    const uint32_t gqa_ratio = (h_kv > 0u) ? (h_q / h_kv) : 0u;
    if (split_scratch_dev != nullptr && head_dim == 256u && (h_q & 3u) == 0u &&
        (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u && batch >= 2u && batch <= 8u && base_pos >= 256) {
        qsa_gqa_decode_i8_gated_q4_split2_kernel<<<dim3(h_q >> 2, batch, 2u), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            split_scratch_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
        if (!check_launch("qsa_gqa_decode_i8_gated_q4_split2", err)) return false;
        qsa_gqa_decode_i8_gated_merge2_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            split_scratch_dev, q_full_dev, out_dev, h_q, head_dim);
        return check_launch("qsa_gqa_decode_i8_gated_merge2", err);
    }
    if (head_dim == 256u && (h_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u &&
        (batch >= 16u || (batch >= 2u && base_pos >= 256))) {
        qsa_gqa_decode_i8_gated_q4_window_kernel<<<dim3(h_q >> 2, batch), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
        return check_launch("qsa_gqa_decode_i8_gated_q4_window", err);
    }
    qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
    return check_launch("qsa_gqa_decode_i8_gated_window", err);
}

}  // namespace extensa::models::qwen4_moe::kernels
