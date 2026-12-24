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
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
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
                "B=1/4/8, WriteState=T/F, linear/2-branch/tree, max_abs<2e-4)\n");
}

// F5: fused qsa_prep_qkv_rope_and_indexer_append_i8_window vs the unfused
// qsa_prep_qkv_rope_i8_window + qsa_indexer_append_k_window pair. The fused kernel shares the exact
// device bodies, so Q output, KV pages and indexer tail must be 100% bit-exact.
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

    struct Case { uint32_t b; bool tree; bool q4; };
    const std::vector<Case> cases = {
        {1u, false, false}, {1u, false, true},
        {8u, false, false}, {8u, false, true},
        {8u, true, false},  {8u, true, true},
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

        // Two identical zeroed KV pages: A = unfused, B = fused.
        kernels::QsaKvView kv_a{};
        kv_a.layer_idx = 0u;
        kv_a.q4_kv = c.q4;
        kv_a.idx_fp8 = true;
        const uint64_t page_bytes = kv_a.layer_stride();
        auto* pg_a = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* pg_b = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* ptrs_a = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        auto* ptrs_b = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pg_a, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(pg_b, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(ptrs_a, &pg_a, sizeof(uint8_t*), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_copy_h2d_async(ptrs_b, &pg_b, sizeof(uint8_t*), stream, err), err.c_str());
        kv_a.pages = ptrs_a;
        kernels::QsaKvView kv_b = kv_a;
        kv_b.pages = ptrs_b;

        auto* q_a = floats(B * HQ * HD);
        auto* q_b = floats(B * HQ * HD);
        auto* tail_a = floats(4u * ID);
        auto* tail_b = floats(4u * ID);
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(tail_a, 4u * ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_memset_zero_async(tail_b, 4u * ID * sizeof(float), stream, err), err.c_str());

        // Unfused: prep then indexer append.
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qfull, d_k, d_v, d_q_norm, d_k_norm, q_a,
                               nullptr, nullptr, nullptr, nullptr, base_pos, B, HQ, HKV, HD, NROT, EPS,
                               THETA, stream, err, kv_a, /*branch_split=*/0, /*rope_delta=*/0, nullptr,
                               tree, /*base_pos_dev=*/nullptr),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, tail_a, nullptr,
                               base_pos, B, ID, NROT, EPS, THETA, /*snap_base=*/nullptr, 0, 0, stream, err,
                               kv_a, /*branch_split=*/0, /*save_k_raw=*/nullptr, /*rope_delta=*/0, nullptr,
                               tree, /*path_packed=*/0, /*base_pos_dev=*/nullptr),
                           err.c_str());

        // Fused: prep + indexer append in ONE launch.
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_and_indexer_append_i8_window(
                               d_qfull, d_k, d_v, d_q_norm, d_k_norm, q_b,
                               nullptr, nullptr, nullptr, nullptr, base_pos, B, HQ, HKV, HD, NROT, EPS,
                               THETA, stream, err, kv_b, /*branch_split=*/0, /*rope_delta=*/0, nullptr,
                               tree, /*base_pos_dev=*/nullptr,
                               d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, tail_b, nullptr,
                               ID, /*snap_base=*/nullptr, 0, 0, /*save_k_raw=*/nullptr, /*path_packed=*/0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::cuda_stream_sync(stream, err), err.c_str());

        // 100% bit-exact: Q output, KV/idx page image, indexer tail.
        identical("F5 q_out", q_a, q_b, B * HQ * HD * sizeof(float));
        identical("F5 kv_page", pg_a, pg_b, page_bytes);
        identical("F5 idx_tail", tail_a, tail_b, 3u * ID * sizeof(float));
    }
    std::printf("[PASS] w5_qsa_prep_append_fusion_parity (F5 fused prep+append bit-exact vs unfused, "
                "B=1/8, linear/tree, INT8+INT4 KV)\n");
}

inline void run_w5_gdn_qsa_tests() {
    test_w5_gdn_conv_silu_recurrent_parity();
    test_w5_qsa_prep_append_fusion_parity();
    std::printf("ALL WAVE 5A GDN/QSA FUSION TESTS PASSED!\n");
}

}  // namespace extensa::tests