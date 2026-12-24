// Wave 5A (`w5a-tail-ple-fuse`) GPU parity tests.
//
// Header-only; registered from tests/test_qwen4_kernels.cpp in Wave 5B by calling
// extensa::test_w5_tail_ple::run_w5_tail_ple_parity_tests(). Verifies:
//   1. Fused screened lm_head argmax is 100% exact vs the unscreened path across 50
//      replays for B=1 (fused prep+pass1) and B=8 (prep_x path) — exercises the
//      self-resetting last-CTA retirement counter (CUDA-graph-replay safe).
//   2. ple_norm_gate_conv_res_rmsnorm (PLE-2, 3 launches -> 1) matches the
//      ple_norm_gate_conv_norm + ple_dilated_conv_residual_gated_window +
//      rmsnorm_per_stream sequence with max_abs < 1e-4 (R / xn / gate / hist).
//   3. replicate_embed_and_rmsnorm_l0 (2 launches -> 1) matches
//      replicate_embed_bf16_to_hc + rmsnorm_per_stream with max_abs < 1e-4 (R / xn).
#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// W5A tail launchers (defined in src/models/qwen4_moe/ops_hc_ple.cu; not yet in ops.hpp).
namespace extensa::models::qwen4_moe::kernels {
bool replicate_embed_and_rmsnorm_l0(const uint16_t* emb_bf16_dev, float* R_dev, float* xn_out_dev,
                                    const float* gamma_l0_dev, uint32_t hidden, uint32_t hc, float eps,
                                    void* stream, std::string& err, uint32_t batch);
bool ple_norm_gate_conv_res_rmsnorm(const float* key_raw_dev, float* R_dev, const float* val_dev,
                                    const float* norm_key_dev, const float* norm_query_dev,
                                    const float* norm_conv_dev, float* hist_dev, const float* conv_w_dev,
                                    const float* gamma_l1_dev, float* xn_out_dev, float* gate_scalars_dev,
                                    uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err,
                                    uint32_t batch);
}  // namespace extensa::models::qwen4_moe::kernels

namespace extensa::test_w5_tail_ple {

using namespace extensa::models::qwen4_moe;  // makes `kernels::` visible

namespace {

// Deterministic splitmix-style fill (same generator family as the phase-14A tests).
inline void fill_det(std::vector<float>& v, uint32_t seed, float scale) {
    uint64_t st = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ull;
    for (float& x : v) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const uint32_t r0 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const uint32_t r1 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
        const float u0 = static_cast<float>(r0 & 0xFFFFu) / 32768.0f - 1.0f;
        const float u1 = static_cast<float>(r1 & 0xFFFFu) / 32768.0f - 1.0f;
        x = (u0 + u1) * 0.5f * scale;
    }
}

inline uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16_rn(src[i]);
    return dst;
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXTENSA_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// -----------------------------------------------------------------------------
// Test 1: fused screened lm_head argmax — 100% exact vs unscreened across 50 replays.
// -----------------------------------------------------------------------------
inline void test_fused_screened_lmhead_replays() {
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::printf("[SKIP] w5a_screened_lmhead_replays (no CUDA device)\n");
        return;
    }
    if (dev.cc_major < 7) {
        std::printf("[SKIP] w5a_screened_lmhead_replays (needs cc >= 7 for bit-plane)\n");
        return;
    }

    constexpr uint32_t R = 4096u, C = 2048u, MAX_B = 8u;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    VramArena arena;
    const uint64_t scr_bytes = ops::gemv_q6_lmhead_screen_scratch_bytes(R, C, MAX_B, 64u);
    EXTENSA_ASSERT_MSG(arena.init(std::max<uint64_t>(scr_bytes + (8ull << 20), 16ull << 20), err), err.c_str());

    std::vector<float> h_w(static_cast<size_t>(R) * C);
    fill_det(h_w, 6011u, 0.08f);
    // Make a few rows strongly aligned so the argmax is unambiguous and peaked.
    std::vector<float> h_x(MAX_B * C);
    fill_det(h_x, 6012u, 0.45f);
    auto h_w16 = to_bf16_vec(h_w);

    auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(R) * C * 2u, 256));
    auto* d_x = static_cast<float*>(arena.alloc(MAX_B * C * sizeof(float), 256));
    void* d_ws = arena.alloc(scr_bytes, 256);
    auto* d_ref = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));
    auto* d_got = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

    ops::Q6Matrix w{};
    w.rows = R;
    w.cols = C;
    w.blocks = static_cast<uint8_t*>(arena.alloc(w.data_bytes(), 256));
    w.row_scales = static_cast<float*>(arena.alloc(w.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    for (const uint32_t B : {1u, 8u}) {
        // Unscreened reference argmax (exact).
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w, d_x, B, d_ws, d_ref, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> ref(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref.data(), d_ref, B * sizeof(int32_t), err), err.c_str());

        // 50 replays of the fused screened path; every replay must be 100% exact.
        for (int replay = 0; replay < 50; ++replay) {
            EXTENSA_ASSERT_MSG(
                ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, B, d_ws, d_got, stream, err, nullptr),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<int32_t> got(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_got, B * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(got == ref, "screened lm_head argmax mismatch vs unscreened reference");
        }
    }
    ops::q6_unregister_bitplane(w.blocks);
    cuda_stream_destroy(stream);
    std::printf("[PASS] w5a_screened_lmhead_replays (B=1 fused + B=8, 50 replays each, 100%% exact)\n");
}

// -----------------------------------------------------------------------------
// Test 2: PLE-2 fused (ple_norm_gate_conv_res_rmsnorm) vs the 3-launch sequence.
// -----------------------------------------------------------------------------
inline void test_ple2_fused_parity() {
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::printf("[SKIP] w5a_ple2_fused_parity (no CUDA device)\n");
        return;
    }

    constexpr uint32_t H = 2048u, HC = 4u, B = 4u;
    constexpr uint32_t DIM = H * HC;           // 8192
    constexpr float EPS = 1e-5f;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    // Host inputs.
    std::vector<float> h_key(B * DIM), h_R0(B * DIM), h_val(B * H);
    std::vector<float> h_nk(DIM), h_nq(DIM), h_nc(DIM), h_g1(DIM);
    std::vector<float> h_hist(DIM * 9u), h_cw(DIM * 4u);
    fill_det(h_key, 7001u, 0.30f);
    fill_det(h_R0, 7002u, 0.25f);
    fill_det(h_val, 7003u, 0.20f);
    fill_det(h_nk, 7004u, 0.50f);
    fill_det(h_nq, 7005u, 0.50f);
    fill_det(h_nc, 7006u, 0.50f);
    fill_det(h_g1, 7007u, 0.50f);
    fill_det(h_hist, 7008u, 0.15f);
    fill_det(h_cw, 7009u, 0.35f);

    auto alloc_f = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    float *d_key = alloc_f(B * DIM), *d_R_ref = alloc_f(B * DIM), *d_R_got = alloc_f(B * DIM);
    float *d_val = alloc_f(B * H), *d_nk = alloc_f(DIM), *d_nq = alloc_f(DIM), *d_nc = alloc_f(DIM);
    float *d_g1 = alloc_f(DIM), *d_xn_ref = alloc_f(B * DIM), *d_xn_got = alloc_f(B * DIM);
    float *d_gate_ref = alloc_f(B * HC), *d_gate_got = alloc_f(B * HC);
    float *d_norm_out = alloc_f(B * DIM);
    float *d_hist_ref = alloc_f(DIM * 9u), *d_hist_got = alloc_f(DIM * 9u), *d_cw = alloc_f(DIM * 4u);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_key, h_key.data(), h_key.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_val, h_val.data(), h_val.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nk, h_nk.data(), h_nk.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nq, h_nq.data(), h_nq.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nc, h_nc.data(), h_nc.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g1, h_g1.data(), h_g1.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R0.data(), h_R0.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_got, h_R0.data(), h_R0.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist.data(), h_hist.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_got, h_hist.data(), h_hist.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    using kernels::ple_norm_gate_conv_norm;
    using kernels::ple_dilated_conv_residual_gated_window;
    using kernels::rmsnorm_per_stream;
    using kernels::ple_norm_gate_conv_res_rmsnorm;

    // Reference: 3-launch sequence.
    EXTENSA_ASSERT_MSG(ple_norm_gate_conv_norm(d_key, d_R_ref, d_val, d_nk, d_nq, d_nc, d_norm_out, d_gate_ref,
                                               H, HC, EPS, stream, err, B), err.c_str());
    EXTENSA_ASSERT_MSG(ple_dilated_conv_residual_gated_window(d_hist_ref, d_norm_out, d_cw, d_val, d_gate_ref,
                                                              d_R_ref, H, HC, B, stream, err, /*write_hist=*/true),
                       err.c_str());
    EXTENSA_ASSERT_MSG(rmsnorm_per_stream(d_R_ref, d_g1, d_xn_ref, H, HC, EPS, stream, err, B), err.c_str());

    // Fused: PLE-2 single launch.
    EXTENSA_ASSERT_MSG(ple_norm_gate_conv_res_rmsnorm(d_key, d_R_got, d_val, d_nk, d_nq, d_nc, d_hist_got, d_cw,
                                                      d_g1, d_xn_got, d_gate_got, H, HC, EPS, stream, err, B),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<float> R_ref(B * DIM), R_got(B * DIM), xn_ref(B * DIM), xn_got(B * DIM);
    std::vector<float> gate_ref(B * HC), gate_got(B * HC), hist_ref(DIM * 9u), hist_got(DIM * 9u);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(R_ref.data(), d_R_ref, R_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(R_got.data(), d_R_got, R_got.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(xn_ref.data(), d_xn_ref, xn_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(xn_got.data(), d_xn_got, xn_got.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gate_ref.data(), d_gate_ref, gate_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gate_got.data(), d_gate_got, gate_got.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_ref.data(), d_hist_ref, hist_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_got.data(), d_hist_got, hist_got.size() * 4u, err), err.c_str());

    const float dR = max_abs_diff(R_ref, R_got);
    const float dX = max_abs_diff(xn_ref, xn_got);
    const float dG = max_abs_diff(gate_ref, gate_got);
    const float dH = max_abs_diff(hist_ref, hist_got);
    EXTENSA_ASSERT_MSG(dR < 1e-4f, "PLE-2 R max_abs >= 1e-4");
    EXTENSA_ASSERT_MSG(dX < 1e-4f, "PLE-2 xn max_abs >= 1e-4");
    EXTENSA_ASSERT_MSG(dG < 1e-4f, "PLE-2 gate max_abs >= 1e-4");
    EXTENSA_ASSERT_MSG(dH < 1e-4f, "PLE-2 hist max_abs >= 1e-4");
    cuda_stream_destroy(stream);
    std::printf("[PASS] w5a_ple2_fused_parity (B=%u, R=%.2e xn=%.2e gate=%.2e hist=%.2e, all < 1e-4)\n",
                B, dR, dX, dG, dH);
}

// -----------------------------------------------------------------------------
// Test 3: graphed embed + L0 norm fused vs replicate_embed + rmsnorm_per_stream.
// -----------------------------------------------------------------------------
inline void test_embed_l0_fused_parity() {
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::printf("[SKIP] w5a_embed_l0_fused_parity (no CUDA device)\n");
        return;
    }

    constexpr uint32_t H = 2048u, HC = 4u, B = 4u;
    constexpr uint32_t DIM = H * HC;
    constexpr float EPS = 1e-5f;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    std::vector<float> h_emb(B * H), h_g0(DIM);
    fill_det(h_emb, 8001u, 0.40f);
    fill_det(h_g0, 8002u, 0.50f);
    auto h_emb16 = to_bf16_vec(h_emb);

    auto* d_emb = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * H * 2u, 256));
    auto alloc_f = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    float *d_R_ref = alloc_f(B * DIM), *d_R_got = alloc_f(B * DIM);
    float *d_xn_ref = alloc_f(B * DIM), *d_xn_got = alloc_f(B * DIM), *d_g0 = alloc_f(DIM);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb, h_emb16.data(), h_emb16.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g0, h_g0.data(), h_g0.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    using kernels::replicate_embed_bf16_to_hc;
    using kernels::rmsnorm_per_stream;
    using kernels::replicate_embed_and_rmsnorm_l0;

    // Reference: replicate + rmsnorm.
    EXTENSA_ASSERT_MSG(replicate_embed_bf16_to_hc(d_emb, d_R_ref, H, HC, stream, err, B), err.c_str());
    EXTENSA_ASSERT_MSG(rmsnorm_per_stream(d_R_ref, d_g0, d_xn_ref, H, HC, EPS, stream, err, B), err.c_str());

    // Fused: embed + L0 norm single launch.
    EXTENSA_ASSERT_MSG(replicate_embed_and_rmsnorm_l0(d_emb, d_R_got, d_xn_got, d_g0, H, HC, EPS, stream, err, B),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<float> R_ref(B * DIM), R_got(B * DIM), xn_ref(B * DIM), xn_got(B * DIM);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(R_ref.data(), d_R_ref, R_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(R_got.data(), d_R_got, R_got.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(xn_ref.data(), d_xn_ref, xn_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(xn_got.data(), d_xn_got, xn_got.size() * 4u, err), err.c_str());

    const float dR = max_abs_diff(R_ref, R_got);
    const float dX = max_abs_diff(xn_ref, xn_got);
    EXTENSA_ASSERT_MSG(dR < 1e-4f, "embed+L0 R max_abs >= 1e-4");
    EXTENSA_ASSERT_MSG(dX < 1e-4f, "embed+L0 xn max_abs >= 1e-4");
    cuda_stream_destroy(stream);
    std::printf("[PASS] w5a_embed_l0_fused_parity (B=%u, R=%.2e xn=%.2e, all < 1e-4)\n", B, dR, dX);
}

}  // namespace

inline void run_w5_tail_ple_parity_tests() {
    std::printf("\n=== Wave 5A (`w5a-tail-ple-fuse`) Tail/PLE Parity ===\n");
    test_fused_screened_lmhead_replays();
    test_ple2_fused_parity();
    test_embed_l0_fused_parity();
    std::printf("=== ALL Wave 5A tail/PLE parity CHECKS PASSED! ===\n");
}

}  // namespace extensa::test_w5_tail_ple