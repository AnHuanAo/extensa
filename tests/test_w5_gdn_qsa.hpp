#pragma once

// Wave 5A GPU parity tests for the F4 inline GDN conv+recurrent fusion and the F5 heterogeneous
// QSA prep+indexer-append fusion (+ spill/PDL fixes). Header-only; registered from
// tests/test_qwen4_kernels.cpp in Wave 5B (after the --cpu-only gate, like the other wave suites).

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// Wave 5A fused launchers (defined in ops_gdn.cu / ops_qsa_decode.cu; not yet declared in a public header).
namespace extensa::models::qwen4_moe::kernels {
bool gdn_conv_silu_recurrent_window_f16(uint16_t* state_f16_dev, float* conv_hist_dev,
                                        const float* conv_in_dev, const float* conv_w_dev,
                                        const float* alpha_dev, const float* beta_in_dev,
                                        const float* dt_bias_dev, const float* a_negexp_dev,
                                        float* gate_out_dev, float* beta_out_dev, float* out_dev,
                                        uint32_t batch, uint32_t qkv_stride, uint32_t key_dim,
                                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err,
                                        float eps, bool write_state, float* raw_out_scratch_dev,
                                        uint32_t branch_split, TreeSpecDesc tree,
                                        const float* z_dev, const float* gamma_dev);

bool qsa_prep_qkv_rope_and_indexer_append_i8_window(
    const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
    const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
    int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev, int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
    int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
    float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
    int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev, TreeSpecDesc tree, const int32_t* base_pos_dev,
    const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off, const float* idx_k_ln_dev,
    float* idx_tail_3x128_dev, float* idx_pooled_k_dev, uint32_t idx_dim, uint8_t* snap_base_dev,
    uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes, float* save_k_raw_dev, uint64_t path_packed);
}  // namespace extensa::models::qwen4_moe::kernels

namespace extensa::tests {

namespace {

inline float max_abs_diff_f32(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

inline float max_abs_diff_f16(const uint16_t* a, const uint16_t* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float fa = __half2float(*reinterpret_cast<const __half*>(&a[i]));
        const float fb = __half2float(*reinterpret_cast<const __half*>(&b[i]));
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

inline void fill_det(std::vector<float>& v, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
}

}  // namespace

// F4: fused gdn_conv_silu_recurrent_window_f16 vs the unfused
// gdn_conv_silu_preprocess_window + gdn_recurrent_window_f16 pair. The only legitimate divergence is the
// Q/K L2-norm reduction order (fused: 2 warps x 2 ch; unfused: 1/4-warp variants), so output/state/hist/
// gate/beta must agree to < 2e-4 (conv taps, delta rule and gate/beta math are identical FMA orders).
inline void test_w5_gdn_conv_silu_recurrent_parity() {
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    constexpr uint32_t HK = S::kGdnKeyHeads;    // 16
    constexpr uint32_t HV = S::kGdnValHeads;    // 32
    constexpr uint32_t KD = S::kGdnKeyDim;      // 2048
    constexpr uint32_t STRIDE = S::kGdnQkvDim;  // 8192
    constexpr float EPS = 1e-6f;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(extensa::cuda_stream_create(stream, err));
    extensa::VramArena arena;
    // 96 MiB (steer/Opus round 2): the 22-case sweep accumulates ~63 MiB across cases (arena never frees);
    // 64 MiB was one B=16 case short.
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());
    std::mt19937 rng(0xA5A5u);

    auto floats = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    auto input = [&](size_t n, float scale, uint32_t seed) {
        std::vector<float> v(n);
        fill_det(v, seed, scale);
        auto* d = floats(n);
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d(d, v.data(), n * sizeof(float), err), err.c_str());
        return d;
    };

    // Shared read-only inputs (identical for the unfused and fused runs).
    auto* conv_w = input(4 * STRIDE, 0.3f, 11u);
    auto* dt_bias = input(HV, 0.2f, 12u);
    auto* a_negexp = input(HV, 0.5f, 13u);

    const size_t state_bytes = static_cast<size_t>(HV) * 128 * 128 * sizeof(uint16_t);
    std::vector<uint16_t> state0(HV * 128 * 128);
    for (auto& x : state0) x = extensa::ops::detail::f32_to_f16_scalar_rn((int(rng() % 201) - 100) * 0.001f);

    struct Case { uint32_t b; bool write_state; uint32_t split; TreeSpecDesc tree; };
    std::vector<Case> cases;
    for (uint32_t b : {1u, 4u, 8u, 16u}) {
        for (bool ws : {false, true}) {
            cases.push_back({b, ws, 0u, TreeSpecDesc{}});  // linear (HasBranch=false)
            if (b >= 2u) {
                cases.push_back({b, ws, 1u, TreeSpecDesc{}});  // 2-branch linear split (HasBranch=true)
                if (b >= 9u) {
                    // split=8 with B>8 exercises the cv_* cbit fix: a branch_split>=8 conv-history fork
                    // load is silently dropped by a t<8-only token bit (steer/Opus review).
                    cases.push_back({b, ws, 8u, TreeSpecDesc{}});
                }
                const uint8_t parents8[] = {0, 0, 1, 1, 3, 0, 5, 6};
                const uint8_t parents4[] = {0, 0, 1, 1};
                if (b == 4u || b == 8u) {
                    cases.push_back({b, ws, 0u,
                                     b == 8u ? TreeSpecDesc::from_parents(8, parents8)
                                             : TreeSpecDesc::from_parents(4, parents4)});  // tree (HasBranch=true)
                }
            }
        }
    }

    for (const Case& c : cases) {
        const uint32_t B = c.b;
        auto* conv_in = input(B * STRIDE, 0.1f, 21u + B);
        auto* alpha = input(B * HV, 0.2f, 31u + B);
        auto* beta_in = input(B * HV, 0.5f, 41u + B);
        // hist0 is DEVICE memory (steer review #2); keep the host values for the verify-mode
        // unchanged-state/history check below.
        std::vector<float> hist0_v(3 * STRIDE);
        fill_det(hist0_v, 51u, 0.1f);
        auto* hist0 = floats(3 * STRIDE);
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d(hist0, hist0_v.data(), 3 * STRIDE * sizeof(float), err), err.c_str());

        auto* state_ref = static_cast<uint16_t*>(arena.alloc(state_bytes, 256));
        auto* state_f = static_cast<uint16_t*>(arena.alloc(state_bytes, 256));
        auto* hist_ref = floats(3 * STRIDE);
        auto* hist_f = floats(3 * STRIDE);
        auto* qkv_ref = floats(B * STRIDE);
        auto* gate_ref = floats(B * HV);
        auto* beta_ref = floats(B * HV);
        auto* gate_f = floats(B * HV);
        auto* beta_f = floats(B * HV);
        auto* raw_ref = floats(B * HV * 128);
        auto* raw_f = floats(B * HV * 128);

        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(state_ref, state0.data(), state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(state_f, state0.data(), state_bytes, stream, err), err.c_str());
        // hist0 is a device pointer -> device-to-device copy (steer review #2).
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2d_async(hist_ref, hist0, 3 * STRIDE * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2d_async(hist_f, hist0, 3 * STRIDE * sizeof(float), stream, err), err.c_str());

        // Unfused: preprocess (conv+SiLU+L2norm -> qkv/gate/beta/hist) then recurrent FP16 delta rule.
        EXTENSA_ASSERT_MSG(dflash2_kernels::gdn_conv_silu_preprocess_window(
                               hist_ref, conv_in, conv_w, qkv_ref, alpha, beta_in, dt_bias, a_negexp,
                               gate_ref, beta_ref, B, STRIDE, KD, HK, HV, 128u, EPS, stream, err,
                               /*write_hist=*/c.write_state, c.split, c.tree),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                               state_ref, qkv_ref, gate_ref, beta_ref, raw_ref, B, STRIDE, KD, HK, HV,
                               stream, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, EPS, c.write_state,
                               /*raw_out_scratch=*/nullptr, c.split, c.tree),
                           err.c_str());

        // Fused: conv+SiLU+L2norm + recurrent delta rule in ONE launch.
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_recurrent_window_f16(
                               state_f, hist_f, conv_in, conv_w, alpha, beta_in, dt_bias, a_negexp,
                               gate_f, beta_f, raw_f, B, STRIDE, KD, HK, HV, stream, err, EPS,
                               c.write_state, /*raw_out_scratch=*/nullptr, c.split, c.tree,
                               /*z_dev=*/nullptr, /*gamma_dev=*/nullptr),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_stream_sync(stream, err), err.c_str());

        // Compare output (FP32 raw attention window).
        std::vector<float> raw_a(B * HV * 128), raw_b(B * HV * 128);
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(raw_a.data(), raw_ref, raw_a.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(raw_b.data(), raw_f, raw_b.size() * sizeof(float), err), err.c_str());
        const float d_raw = max_abs_diff_f32(raw_a.data(), raw_b.data(), raw_a.size());
        EXTENSA_ASSERT_MSG(d_raw < 2e-4f, ("F4 raw_out B=" + std::to_string(B) + " diff=" + std::to_string(d_raw)).c_str());

        if (c.write_state) {
            std::vector<uint16_t> st_a(HV * 128 * 128), st_b(HV * 128 * 128);
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(st_a.data(), state_ref, state_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(st_b.data(), state_f, state_bytes, err), err.c_str());
            const float d_st = max_abs_diff_f16(st_a.data(), st_b.data(), st_a.size());
            EXTENSA_ASSERT_MSG(d_st < 2e-4f, ("F4 state diff=" + std::to_string(d_st)).c_str());

            std::vector<float> h_a(3 * STRIDE), h_b(3 * STRIDE);
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(h_a.data(), hist_ref, h_a.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(h_b.data(), hist_f, h_b.size() * sizeof(float), err), err.c_str());
            const float d_h = max_abs_diff_f32(h_a.data(), h_b.data(), h_a.size());
            EXTENSA_ASSERT_MSG(d_h < 2e-4f, ("F4 conv_hist diff=" + std::to_string(d_h)).c_str());
        } else {
            // Verify mode (write_state=false): neither path may touch state or conv_hist (steer review #2).
            std::vector<uint16_t> st_a(HV * 128 * 128), st_b(HV * 128 * 128);
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(st_a.data(), state_ref, state_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(st_b.data(), state_f, state_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(st_a == state0 && st_b == state0, "F4 verify: state must be unchanged");
            std::vector<float> h_a(3 * STRIDE), h_b(3 * STRIDE);
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(h_a.data(), hist_ref, h_a.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(h_b.data(), hist_f, h_b.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(h_a == hist0_v && h_b == hist0_v, "F4 verify: conv_hist must be unchanged");

            // Verify mode: fused must emit the pre-exp gate / sigmoid beta for the deferred commit replay.
            std::vector<float> g_a(B * HV), g_b(B * HV), be_a(B * HV), be_b(B * HV);
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(g_a.data(), gate_ref, g_a.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(g_b.data(), gate_f, g_b.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(be_a.data(), beta_ref, be_a.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(be_b.data(), beta_f, be_b.size() * sizeof(float), err), err.c_str());
            const float d_g = max_abs_diff_f32(g_a.data(), g_b.data(), g_a.size());
            const float d_be = max_abs_diff_f32(be_a.data(), be_b.data(), be_a.size());
            EXTENSA_ASSERT_MSG(d_g < 2e-4f && d_be < 2e-4f,
                               ("F4 gate/beta diff gate=" + std::to_string(d_g) + " beta=" + std::to_string(d_be)).c_str());
        }
    }
    std::printf("[PASS] w5_gdn_conv_silu_recurrent_parity (F4 fused conv+recurrent vs unfused pair, "
                "B=1/4/8/16, WriteState=T/F, linear/2-branch/split8(B>=9)/tree, max_abs<2e-4)\n");
}

// F5: fused qsa_prep_qkv_rope_and_indexer_append_i8_window vs the unfused
// qsa_prep_qkv_rope_i8_window + qsa_indexer_append_k_window pair. The fused kernel shares the exact
// device bodies, so Q output, KV pages and indexer tail must be 100% bit-exact. Coverage (steer/Opus
// review round 2): B=1/8, linear/tree, INT8+INT4 KV, branch_split>0, device base_pos_dev,
// snap_base+save_k_raw+nonzero path_packed, and the non-FP8 index paths (INT8 KV with idx_fp8=false
// over pages, and pages=nullptr falling back to the idx_pooled_k buffer).
inline void test_w5_qsa_prep_append_fusion_parity() {
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    constexpr uint32_t HQ = S::kQsaQHeads;    // 16
    constexpr uint32_t HKV = S::kQsaKvHeads;  // 2
    constexpr uint32_t HD = S::kQsaHeadDim;   // 256
    constexpr uint32_t NROT = S::kQsaRopeDim; // 64
    constexpr uint32_t IH = S::kIdxQHeads;    // 4
    constexpr uint32_t ID = S::kIdxHeadDim;   // 128
    constexpr float EPS = 1e-6f;
    constexpr double THETA = 1000000.0;
    constexpr uint64_t SNAP_STRIDE = 3ull * ID * sizeof(float);  // t0/t1/t2 snapshot per step

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(extensa::cuda_stream_create(stream, err));
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto floats = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    auto input = [&](size_t n, float scale, uint32_t seed) {
        std::vector<float> v(n);
        fill_det(v, seed, scale);
        auto* d = floats(n);
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d(d, v.data(), n * sizeof(float), err), err.c_str());
        return d;
    };
    auto identical = [&](const char* tag, const void* a, const void* b, size_t bytes) {
        std::vector<uint8_t> x(bytes), y(bytes);
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(x.data(), a, bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_d2h(y.data(), b, bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(x == y, tag);
    };

    // Shared inputs.
    auto* d_q_norm = input(HD, 1.0f, 61u);
    auto* d_k_norm = input(HD, 1.0f, 62u);
    auto* d_idx_k_ln = input(ID, 1.0f, 63u);

    struct Case {
        uint32_t b;
        bool tree;
        bool q4;
        uint32_t split;       // branch_split for prep+append (0 = off)
        bool base_pos_dev;    // route base_pos through a device int32
        bool snap_save;       // snap_base + save_k_raw + nonzero path_packed
        bool idx_fp8;         // indexer K format: FP8 pages vs legacy FP32 pooled-k
        bool use_pages;       // false -> idx_pooled_k buffers instead of KV/idx pages
    };
    const std::vector<Case> cases = {
        {1u, false, false, 0u, false, false, true,  true},
        {1u, false, true,  0u, false, false, true,  true},
        {8u, false, false, 0u, false, false, true,  true},
        {8u, false, true,  0u, false, false, true,  true},
        {8u, true,  false, 0u, false, false, true,  true},
        {8u, true,  true,  0u, false, false, true,  true},
        // Steer/Opus review round 2 coverage:
        {8u, false, false, 3u, false, false, true,  true},   // branch_split=3
        {8u, false, false, 0u, true,  false, true,  true},   // device base_pos_dev
        {8u, false, false, 0u, false, true,  true,  true},   // snap_base + save_k_raw + path_packed
        {8u, false, false, 0u, false, false, false, true},   // INT8 KV, idx_fp8=false, pages set
        {8u, false, false, 0u, false, false, false, false},  // pages=nullptr -> idx_pooled_k
    };

    for (const Case& c : cases) {
        const uint32_t B = c.b;
        auto* d_qfull = input(B * HQ * 2u * HD, 0.4f, 71u + B);
        auto* d_k = input(B * HKV * HD, 0.4f, 81u + B);
        auto* d_v = input(B * HKV * HD, 0.4f, 91u + B);
        auto* d_idx_qk = input(B * (IH + 1u) * ID, 0.4f, 101u + B);

        const uint8_t parents8[] = {0, 0, 1, 1, 3, 0, 5, 6};
        const TreeSpecDesc tree = c.tree ? TreeSpecDesc::from_parents(B, parents8) : TreeSpecDesc{};
        // base_pos=3 -> the first token lands on slot 3 (pos & 3 == 3), so even B=1 exercises the
        // indexer's RMSNorm+RoPE+page/pooled write path (steer/Opus review: "F5 test B1 must exercise
        // indexer page writes (slot 3)"). B=8 still sweeps every slot. Fused and unfused share the
        // value, so the bit-exact comparison is unaffected.
        const int32_t base_pos = 3;

        // Two identical zeroed KV pages: A = unfused, B = fused. pages=nullptr cases instead use the
        // dense idx_pooled_k fallback (below).
        kernels::QsaKvView kv_a{};
        kv_a.layer_idx = 0u;
        kv_a.q4_kv = c.q4;
        kv_a.idx_fp8 = c.idx_fp8;
        const uint64_t page_bytes = kv_a.layer_stride();
        uint8_t* pg_a = nullptr;
        uint8_t* pg_b = nullptr;
        uint8_t** ptrs_a = nullptr;
        uint8_t** ptrs_b = nullptr;
        if (c.use_pages) {
            pg_a = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
            pg_b = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
            ptrs_a = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
            ptrs_b = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pg_a, page_bytes, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pg_b, page_bytes, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(ptrs_a, &pg_a, sizeof(uint8_t*), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(ptrs_b, &pg_b, sizeof(uint8_t*), stream, err), err.c_str());
        }
        kv_a.pages = ptrs_a;
        kernels::QsaKvView kv_b = kv_a;
        kv_b.pages = ptrs_b;

        // pages=nullptr: the prep body's K/V fallback writes the dense k_cache/v_cache buffers instead.
        int8_t* kc_a = nullptr;
        int8_t* kc_b = nullptr;
        uint16_t* ks_a = nullptr;
        uint16_t* ks_b = nullptr;
        int8_t* vc_a = nullptr;
        int8_t* vc_b = nullptr;
        uint16_t* vs_a = nullptr;
        uint16_t* vs_b = nullptr;
        float* pk_a = nullptr;
        float* pk_b = nullptr;
        const size_t kv_rows = static_cast<size_t>(base_pos + B) * HKV;  // row_idx = pos*h_kv + h
        if (!c.use_pages) {
            kc_a = static_cast<int8_t*>(arena.alloc(kv_rows * HD, 256));
            kc_b = static_cast<int8_t*>(arena.alloc(kv_rows * HD, 256));
            vc_a = static_cast<int8_t*>(arena.alloc(kv_rows * HD, 256));
            vc_b = static_cast<int8_t*>(arena.alloc(kv_rows * HD, 256));
            ks_a = static_cast<uint16_t*>(arena.alloc(kv_rows * 4u * sizeof(uint16_t), 256));
            ks_b = static_cast<uint16_t*>(arena.alloc(kv_rows * 4u * sizeof(uint16_t), 256));
            vs_a = static_cast<uint16_t*>(arena.alloc(kv_rows * 4u * sizeof(uint16_t), 256));
            vs_b = static_cast<uint16_t*>(arena.alloc(kv_rows * 4u * sizeof(uint16_t), 256));
            pk_a = floats(4u * ID);  // b = pos >> 2 <= (base_pos+B)>>2; 4 blocks is ample
            pk_b = floats(4u * ID);
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(kc_a, kv_rows * HD, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(kc_b, kv_rows * HD, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(vc_a, kv_rows * HD, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(vc_b, kv_rows * HD, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(ks_a, kv_rows * 4u * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(ks_b, kv_rows * 4u * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(vs_a, kv_rows * 4u * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(vs_b, kv_rows * 4u * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pk_a, 4u * ID * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pk_b, 4u * ID * sizeof(float), stream, err), err.c_str());
        }

        // base_pos_dev: a device int32 carrying the same base_pos (steer/Opus round 2).
        int32_t* bp_dev_a = nullptr;
        int32_t* bp_dev_b = nullptr;
        if (c.base_pos_dev) {
            const int32_t bp_host = base_pos;
            bp_dev_a = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));
            bp_dev_b = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(bp_dev_a, &bp_host, sizeof(int32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(bp_dev_b, &bp_host, sizeof(int32_t), stream, err), err.c_str());
        }

        // snap_base + save_k_raw + path_packed (steer/Opus round 2): path_packed byte (step+1) selects the
        // source idx_qk row for steps 0..6 (an identity+1 permutation), step 7 falls back to row 7.
        uint8_t* snap_a = nullptr;
        uint8_t* snap_b = nullptr;
        float* save_a = nullptr;
        float* save_b = nullptr;
        const uint64_t path_packed = c.snap_save ? 0x0706050403020100ull : 0ull;
        if (c.snap_save) {
            snap_a = static_cast<uint8_t*>(arena.alloc(B * SNAP_STRIDE, 256));
            snap_b = static_cast<uint8_t*>(arena.alloc(B * SNAP_STRIDE, 256));
            save_a = floats(B * ID);
            save_b = floats(B * ID);
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(snap_a, B * SNAP_STRIDE, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(snap_b, B * SNAP_STRIDE, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(save_a, B * ID * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(save_b, B * ID * sizeof(float), stream, err), err.c_str());
        }

        auto* q_a = floats(B * HQ * HD);
        auto* q_b = floats(B * HQ * HD);
        auto* tail_a = floats(4u * ID);
        auto* tail_b = floats(4u * ID);
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(tail_a, 4u * ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(tail_b, 4u * ID * sizeof(float), stream, err), err.c_str());

        // Unfused: prep then indexer append.
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qfull, d_k, d_v, d_q_norm, d_k_norm, q_a,
                               kc_a, ks_a, vc_a, vs_a, base_pos, B, HQ, HKV, HD, NROT, EPS,
                               THETA, stream, err, kv_a, c.split, /*rope_delta=*/0, nullptr,
                               tree, bp_dev_a),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, tail_a, pk_a,
                               base_pos, B, ID, NROT, EPS, THETA, snap_a, SNAP_STRIDE, 0, stream, err,
                               kv_a, c.split, save_a, /*rope_delta=*/0, nullptr,
                               tree, path_packed, bp_dev_a),
                           err.c_str());

        // Fused: prep + indexer append in ONE launch.
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_and_indexer_append_i8_window(
                               d_qfull, d_k, d_v, d_q_norm, d_k_norm, q_b,
                               kc_b, ks_b, vc_b, vs_b, base_pos, B, HQ, HKV, HD, NROT, EPS,
                               THETA, stream, err, kv_b, c.split, /*rope_delta=*/0, nullptr,
                               tree, bp_dev_b,
                               d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, tail_b, pk_b,
                               ID, snap_b, SNAP_STRIDE, 0, save_b, path_packed),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_stream_sync(stream, err), err.c_str());

        // 100% bit-exact: Q output, KV/idx page image, indexer tail.
        identical("F5 q_out", q_a, q_b, B * HQ * HD * sizeof(float));
        if (c.use_pages) {
            identical("F5 kv_page", pg_a, pg_b, page_bytes);
        } else {
            identical("F5 k_cache", kc_a, kc_b, kv_rows * HD);
            identical("F5 k_scales", ks_a, ks_b, kv_rows * 4u * sizeof(uint16_t));
            identical("F5 v_cache", vc_a, vc_b, kv_rows * HD);
            identical("F5 v_scales", vs_a, vs_b, kv_rows * 4u * sizeof(uint16_t));
            identical("F5 idx_pooled_k", pk_a, pk_b, 4u * ID * sizeof(float));
        }
        identical("F5 idx_tail", tail_a, tail_b, 3u * ID * sizeof(float));
        if (c.snap_save) {
            // snap_base + save_k_raw compared bit-exactly too (steer/Opus round 2).
            identical("F5 snap", snap_a, snap_b, B * SNAP_STRIDE);
            identical("F5 save_k_raw", save_a, save_b, B * ID * sizeof(float));
        }
    }
    std::printf("[PASS] w5_qsa_prep_append_fusion_parity (F5 fused prep+append bit-exact vs unfused, "
                "B=1/8, linear/tree, branch_split, base_pos_dev, snap/save_k_raw/path_packed, "
                "INT8+INT4 KV, FP8+pooled-K index paths)\n");
}

inline void run_w5_gdn_qsa_tests() {
    test_w5_gdn_conv_silu_recurrent_parity();
    test_w5_qsa_prep_append_fusion_parity();
    std::printf("ALL WAVE 5A GDN/QSA FUSION TESTS PASSED!\n");
}

}  // namespace extensa::tests