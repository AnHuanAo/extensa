#pragma once
// Wave 5A Q6 fusion GPU parity tests (F1 HC residual+RMSNorm prologue, F3 GDN-out B1
// norm+gate+GEMV, F6-PLE1 PLE key/val fused GEMV). Registered in
// tests/test_qwen4_kernels.cpp by Wave 5B; self-contained otherwise.
//
// The three launchers below are defined in src/ops/gemv_q6.cu (namespace
// extensa::ops) and forward-declared here; Wave 5B promotes them to
// include/extensa/ops/gemv.hpp and wires engine_decode.cpp.

#include "extensa/core/assert.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/ops.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace extensa::ops {
// Wave 5B: hc_read_fused_q6_fp8_batch_with_residual, gemv_q6_gdn_out_norm_gate_b1 and
// gemv_q6_ple_key_val_fused are declared in include/extensa/ops/gemv.hpp (included above).
}  // namespace extensa::ops

namespace extensa::tests {
namespace w5_q6_detail {

inline uint16_t w5_f32_to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    return static_cast<uint16_t>(bits >> 16);
}

inline uint32_t w5_lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Deterministic uniform in [-0.5, 0.5).
inline float w5_uniform(uint32_t& s) {
    return static_cast<float>(w5_lcg(s) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

// Tracked device allocations, freed at scope exit.
struct W5Alloc {
    std::vector<void*> bufs;
    W5Alloc() = default;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        EXTENSA_ASSERT_MSG(e == cudaSuccess && p != nullptr, "w5 cudaMalloc failed");
        bufs.push_back(p);
        return p;
    }
    ~W5Alloc() {
        for (void* p : bufs) cudaFree(p);
    }
    W5Alloc(const W5Alloc&) = delete;
    W5Alloc& operator=(const W5Alloc&) = delete;
};

inline void w5_h2d(void* dst, const void* src, size_t bytes) {
    EXTENSA_ASSERT(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
}

inline void w5_d2h(void* dst, const void* src, size_t bytes) {
    EXTENSA_ASSERT(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
}

inline float w5_max_abs_diff(const float* a, const float* b, size_t n) {
    float worst = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        EXTENSA_ASSERT_MSG(std::isfinite(d), "w5 parity diff is nonfinite (NaN/inf in fused or reference output)");
        worst = std::max(worst, d);
    }
    return worst;
}

}  // namespace w5_q6_detail

// -----------------------------------------------------------------------------
// F1: hc_read_fused_q6_fp8_batch_with_residual vs unfused
// gr_post_residual_rmsnorm + hc_read_fused_q6_fp8_batch (ResMode 1 & 2, B = 1/2/4/8).
// -----------------------------------------------------------------------------
inline void test_w5_f1_hc_residual_parity() {
#ifdef EXTENSA_MODEL_QWEN4_MOE
    namespace kern = extensa::models::qwen4_moe::kernels;
    using extensa::ops::Fp8Matrix;
    using extensa::ops::Q6Matrix;
    using namespace extensa::tests::w5_q6_detail;
    constexpr uint32_t H = 2048u, HC = 4u, SD = 8192u, LR = 256u;
    const float eps = 1e-5f;
    std::string err;
    W5Alloc al;

    // Static weights: down [256, 8192] Q6, up [8192, 256] FP8, block_inject [4, 8192] BF16,
    // hc_norm gamma [4, 2048].
    uint32_t s0 = 0x5A5A5A5Au;
    std::vector<uint16_t> h_down(LR * SD), h_up(SD * LR), h_inj(HC * SD);
    for (auto& v : h_down) v = w5_f32_to_bf16(w5_uniform(s0) * 0.25f);
    for (auto& v : h_up) v = w5_f32_to_bf16(w5_uniform(s0) * 0.25f);
    for (auto& v : h_inj) v = w5_f32_to_bf16(w5_uniform(s0) * 0.25f);
    std::vector<float> h_gamma(HC * H);
    for (auto& v : h_gamma) v = 0.5f + w5_uniform(s0);

    void* d_down_bf16 = al.alloc(LR * SD * 2);
    w5_h2d(d_down_bf16, h_down.data(), LR * SD * 2);
    Q6Matrix down{};
    down.rows = LR;
    down.cols = SD;
    down.blocks = static_cast<uint8_t*>(al.alloc(down.data_bytes()));
    down.row_scales = static_cast<float*>(al.alloc(LR * 4));
    EXTENSA_ASSERT_MSG(extensa::ops::quantize_bf16_to_q6_32(d_down_bf16, down.blocks, down.row_scales, LR, SD, err),
                       err.c_str());

    void* d_up_bf16 = al.alloc(SD * LR * 2);
    w5_h2d(d_up_bf16, h_up.data(), SD * LR * 2);
    Fp8Matrix up{};
    up.rows = SD;
    up.cols = LR;
    up.data = static_cast<uint8_t*>(al.alloc(SD * LR));
    up.row_scales = static_cast<float*>(al.alloc(SD * 4));
    EXTENSA_ASSERT_MSG(extensa::ops::quantize_bf16_to_fp8_rowwise(d_up_bf16, up.data, up.row_scales, SD, LR, err),
                       err.c_str());

    void* d_inj = al.alloc(HC * SD * 2);
    w5_h2d(d_inj, h_inj.data(), HC * SD * 2);
    void* d_gamma = al.alloc(HC * H * 4);
    w5_h2d(d_gamma, h_gamma.data(), HC * H * 4);

    float overall = 0.0f;
    for (int res_mode : {1, 2}) {
        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            // Per-batch activations: R [B,4,2048], block_out/routed/shared [B,2048],
            // inject_in [B,4], moe_gate [B].
            std::vector<float> h_R(B * HC * H), h_bo(B * H), h_in(B * HC), h_rt(B * H), h_sh(B * H), h_sg(B);
            for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = std::sin(static_cast<float>(i) * 0.0113f) * 0.5f;
            for (size_t i = 0; i < h_bo.size(); ++i) h_bo[i] = std::sin(static_cast<float>(i) * 0.0097f) * 0.25f;
            for (size_t i = 0; i < h_rt.size(); ++i) h_rt[i] = std::sin(static_cast<float>(i) * 0.0131f) * 0.25f;
            for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = std::cos(static_cast<float>(i) * 0.0089f) * 0.25f;
            uint32_t s1 = 0x1234567u + B * 7919u + static_cast<uint32_t>(res_mode) * 104729u;
            for (auto& v : h_in) v = w5_uniform(s1) * 2.0f;
            for (auto& v : h_sg) v = w5_uniform(s1);

            void* d_R = al.alloc(B * HC * H * 4);
            w5_h2d(d_R, h_R.data(), B * HC * H * 4);
            void* d_Rref = al.alloc(B * HC * H * 4);
            void* d_Rout = al.alloc(B * HC * H * 4);
            void* d_bo = al.alloc(B * H * 4);
            w5_h2d(d_bo, h_bo.data(), B * H * 4);
            void* d_in = al.alloc(B * HC * 4);
            w5_h2d(d_in, h_in.data(), B * HC * 4);
            void* d_rt = al.alloc(B * H * 4);
            w5_h2d(d_rt, h_rt.data(), B * H * 4);
            void* d_sh = al.alloc(B * H * 4);
            w5_h2d(d_sh, h_sh.data(), B * H * 4);
            void* d_sg = al.alloc(B * 4);
            w5_h2d(d_sg, h_sg.data(), B * 4);
            void* d_xnref = al.alloc(B * SD * 4);
            void* d_xnf = al.alloc(B * SD * 4);
            void* d_partref = al.alloc(8 * B * LR * 4);
            void* d_partf = al.alloc(8 * B * LR * 4);
            void* d_mref = al.alloc(B * H * 4);
            void* d_mf = al.alloc(B * H * 4);
            void* d_iref = al.alloc(B * HC * 4);
            void* d_if = al.alloc(B * HC * 4);

            // Unfused reference: residual+norm, then the ResMode=0 fused HC read.
            // ResMode 2's residual addend is routed + sigmoid(moe_gate) * shared, not
            // block_out, so fold it in on the host before the reference norm.
            std::vector<float> h_bo_ref(B * H);
            if (res_mode == 2) {
                for (uint32_t b = 0; b < B; ++b) {
                    const float sg = 1.0f / (1.0f + std::exp(-h_sg[b]));
                    for (uint32_t i = 0; i < H; ++i) {
                        h_bo_ref[b * H + i] = h_rt[b * H + i] + sg * h_sh[b * H + i];
                    }
                }
            } else {
                h_bo_ref = h_bo;
            }
            void* d_bo_ref = al.alloc(B * H * 4);
            w5_h2d(d_bo_ref, h_bo_ref.data(), B * H * 4);
            w5_h2d(d_Rref, h_R.data(), B * HC * H * 4);
            EXTENSA_ASSERT_MSG(kern::gr_post_residual_rmsnorm(static_cast<float*>(d_Rref),
                                                              static_cast<const float*>(d_bo_ref),
                                                              static_cast<const float*>(d_in),
                                                              static_cast<const float*>(d_gamma),
                                                              static_cast<float*>(d_xnref), H, HC, eps, nullptr, err, B),
                               err.c_str());
            EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch(down, up,
                                                              static_cast<const float*>(d_xnref),
                                                              static_cast<float*>(d_partref),
                                                              static_cast<float*>(d_mref), B, nullptr, err,
                                                              static_cast<const uint16_t*>(d_inj),
                                                              static_cast<float*>(d_iref), nullptr),
                               err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

            // Fused residual path.
            EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch_with_residual(
                                   down, up, static_cast<const float*>(d_R), static_cast<float*>(d_Rout),
                                   static_cast<const float*>(d_bo), static_cast<const float*>(d_in),
                                   static_cast<const float*>(d_gamma), eps, static_cast<float*>(d_xnf),
                                   static_cast<float*>(d_partf), static_cast<float*>(d_mf), B, nullptr, err,
                                   static_cast<const uint16_t*>(d_inj), static_cast<float*>(d_if), nullptr,
                                   res_mode, static_cast<const float*>(d_rt), static_cast<const float*>(d_sh),
                                   static_cast<const float*>(d_sg)),
                               err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<float> h_Ro(B * HC * H), h_Rr(B * HC * H), h_xf(B * SD), h_xr(B * SD), h_mf(B * H),
                h_mr(B * H), h_if_(B * HC), h_ir(B * HC);
            w5_d2h(h_Ro.data(), d_Rout, B * HC * H * 4);
            w5_d2h(h_Rr.data(), d_Rref, B * HC * H * 4);
            w5_d2h(h_xf.data(), d_xnf, B * SD * 4);
            w5_d2h(h_xr.data(), d_xnref, B * SD * 4);
            w5_d2h(h_mf.data(), d_mf, B * H * 4);
            w5_d2h(h_mr.data(), d_mref, B * H * 4);
            w5_d2h(h_if_.data(), d_if, B * HC * 4);
            w5_d2h(h_ir.data(), d_iref, B * HC * 4);

            const float d_Rdiff = w5_max_abs_diff(h_Ro.data(), h_Rr.data(), B * HC * H);
            const float d_xn = w5_max_abs_diff(h_xf.data(), h_xr.data(), B * SD);
            const float d_mix = w5_max_abs_diff(h_mf.data(), h_mr.data(), B * H);
            const float d_inj = w5_max_abs_diff(h_if_.data(), h_ir.data(), B * HC);
            const float worst = std::max({d_Rdiff, d_xn, d_mix, d_inj});
            overall = std::max(overall, worst);
            EXTENSA_ASSERT_MSG(worst < 1e-3f, "w5 F1 HC residual+norm max_abs >= 1e-3");
            std::printf("  [w5-f1] res_mode=%d B=%u: R=%.2e xn=%.2e mixed=%.2e inject=%.2e\n", res_mode, B, d_Rdiff,
                        d_xn, d_mix, d_inj);
        }
    }

    // Wave 5B review 6a: (a) no-inject case -- block_inject=nullptr + inject_out=nullptr runs the
    // 128-CTA grid (no inject tail CTAs); inject_in stays a real buffer because the residual
    // prologue gates block_out with it. (b) pdl_v2_set_override(0) covers the generic
    // non-large-Blackwell hc_up<false,false,true,8u> path (saved/restored, never reset to -1).
    {
        const uint32_t B = 2u;
        std::vector<float> h_R2(B * HC * H), h_bo2(B * H), h_in2(B * HC), h_gam2(HC * H);
        for (size_t i = 0; i < h_R2.size(); ++i) h_R2[i] = std::sin(static_cast<float>(i) * 0.0113f) * 0.5f;
        for (size_t i = 0; i < h_bo2.size(); ++i) h_bo2[i] = std::cos(static_cast<float>(i) * 0.0097f) * 0.25f;
        uint32_t s2 = 0x9E3779B9u + B * 7919u;
        for (auto& v : h_in2) v = w5_uniform(s2) * 2.0f;
        for (size_t i = 0; i < h_gam2.size(); ++i) h_gam2[i] = 0.5f + w5_uniform(s2) * 0.5f;
        std::vector<uint16_t> h_inj2(HC * SD);
        for (size_t i = 0; i < h_inj2.size(); ++i) h_inj2[i] = w5_f32_to_bf16(w5_uniform(s2) * 0.25f);

        void* d_R2 = al.alloc(B * HC * H * 4);
        w5_h2d(d_R2, h_R2.data(), B * HC * H * 4);
        void* d_R2b = al.alloc(B * HC * H * 4);
        w5_h2d(d_R2b, h_R2.data(), B * HC * H * 4);
        // Pristine residual input for the fused calls: gr_post_residual_rmsnorm updates d_R2 / d_R2b
        // in place, so the fused path must read an untouched copy (it writes R to d_R2out).
        void* d_R2p = al.alloc(B * HC * H * 4);
        w5_h2d(d_R2p, h_R2.data(), B * HC * H * 4);
        void* d_R2out = al.alloc(B * HC * H * 4);
        void* d_bo2 = al.alloc(B * H * 4);
        w5_h2d(d_bo2, h_bo2.data(), B * H * 4);
        void* d_in2 = al.alloc(B * HC * 4);
        w5_h2d(d_in2, h_in2.data(), B * HC * 4);
        void* d_gam2 = al.alloc(HC * H * 4);
        w5_h2d(d_gam2, h_gam2.data(), HC * H * 4);
        void* d_inj2 = al.alloc(HC * SD * 2);
        w5_h2d(d_inj2, h_inj2.data(), HC * SD * 2);
        void* d_xn2ref = al.alloc(B * SD * 4);
        void* d_xn2f = al.alloc(B * SD * 4);
        void* d_part2ref = al.alloc(8 * B * LR * 4);
        void* d_part2f = al.alloc(8 * B * LR * 4);
        void* d_m2ref = al.alloc(B * H * 4);
        void* d_m2f = al.alloc(B * H * 4);
        void* d_if2 = al.alloc(B * HC * 4);
        void* d_iref2 = al.alloc(B * HC * 4);

        // (a) No-inject fused (grid 128) vs the legacy no-inject fused HC read.
        EXTENSA_ASSERT_MSG(kern::gr_post_residual_rmsnorm(static_cast<float*>(d_R2),
                                                          static_cast<const float*>(d_bo2),
                                                          static_cast<const float*>(d_in2),
                                                          static_cast<const float*>(d_gam2),
                                                          static_cast<float*>(d_xn2ref), H, HC, eps, nullptr, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch(down, up, static_cast<const float*>(d_xn2ref),
                                                                     static_cast<float*>(d_part2ref),
                                                                     static_cast<float*>(d_m2ref), B, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch_with_residual(
                               down, up, static_cast<const float*>(d_R2p), static_cast<float*>(d_R2out),
                               static_cast<const float*>(d_bo2), static_cast<const float*>(d_in2),
                               static_cast<const float*>(d_gam2), eps, static_cast<float*>(d_xn2f),
                               static_cast<float*>(d_part2f), static_cast<float*>(d_m2f), B, nullptr, err,
                               /*block_inject_bf16=*/nullptr, /*inject_out_dev=*/nullptr, nullptr,
                               /*res_mode=*/1, nullptr, nullptr, nullptr),
                           err.c_str());
        EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> h_R2o(B * HC * H), h_R2r(B * HC * H), h_x2f(B * SD), h_x2r(B * SD), h_m2f(B * H), h_m2r(B * H);
        w5_d2h(h_R2o.data(), d_R2out, B * HC * H * 4);
        w5_d2h(h_R2r.data(), d_R2, B * HC * H * 4);
        w5_d2h(h_x2f.data(), d_xn2f, B * SD * 4);
        w5_d2h(h_x2r.data(), d_xn2ref, B * SD * 4);
        w5_d2h(h_m2f.data(), d_m2f, B * H * 4);
        w5_d2h(h_m2r.data(), d_m2ref, B * H * 4);
        const float d_ni = std::max({w5_max_abs_diff(h_R2o.data(), h_R2r.data(), B * HC * H),
                                     w5_max_abs_diff(h_x2f.data(), h_x2r.data(), B * SD),
                                     w5_max_abs_diff(h_m2f.data(), h_m2r.data(), B * H)});
        EXTENSA_ASSERT_MSG(d_ni < 1e-3f, "w5 F1 no-inject max_abs >= 1e-3");
        std::printf("  [w5-f1] no-inject (grid 128, B=%u): max_abs=%.2e\n", B, d_ni);

        // (b) Legacy PDL override 0: generic non-large-Blackwell hc_up<false,false,true,8u> path.
        const int pdl_ov_saved = extensa::ops::pdl_v2_get_override();
        extensa::ops::pdl_v2_set_override(0);
        EXTENSA_ASSERT_MSG(kern::gr_post_residual_rmsnorm(static_cast<float*>(d_R2b),
                                                          static_cast<const float*>(d_bo2),
                                                          static_cast<const float*>(d_in2),
                                                          static_cast<const float*>(d_gam2),
                                                          static_cast<float*>(d_xn2ref), H, HC, eps, nullptr, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch(down, up, static_cast<const float*>(d_xn2ref),
                                                                     static_cast<float*>(d_part2ref),
                                                                     static_cast<float*>(d_m2ref), B, nullptr, err,
                                                                     static_cast<const uint16_t*>(d_inj2),
                                                                     static_cast<float*>(d_iref2)),
                           err.c_str());
        EXTENSA_ASSERT_MSG(extensa::ops::hc_read_fused_q6_fp8_batch_with_residual(
                               down, up, static_cast<const float*>(d_R2p), static_cast<float*>(d_R2out),
                               static_cast<const float*>(d_bo2), static_cast<const float*>(d_in2),
                               static_cast<const float*>(d_gam2), eps, static_cast<float*>(d_xn2f),
                               static_cast<float*>(d_part2f), static_cast<float*>(d_m2f), B, nullptr, err,
                               static_cast<const uint16_t*>(d_inj2), static_cast<float*>(d_if2), nullptr,
                               /*res_mode=*/1, nullptr, nullptr, nullptr),
                           err.c_str());
        extensa::ops::pdl_v2_set_override(pdl_ov_saved);
        EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> h_x2r2(B * SD), h_m2r2(B * H), h_i2f(B * HC), h_i2r(B * HC);
        w5_d2h(h_x2r2.data(), d_xn2ref, B * SD * 4);
        w5_d2h(h_m2r2.data(), d_m2ref, B * H * 4);
        w5_d2h(h_i2f.data(), d_if2, B * HC * 4);
        w5_d2h(h_i2r.data(), d_iref2, B * HC * 4);
        const float d_ov0 = std::max({w5_max_abs_diff(h_x2f.data(), h_x2r2.data(), B * SD),
                                      w5_max_abs_diff(h_m2f.data(), h_m2r2.data(), B * H),
                                      w5_max_abs_diff(h_i2f.data(), h_i2r.data(), B * HC)});
        EXTENSA_ASSERT_MSG(d_ov0 < 1e-3f, "w5 F1 pdl-override-0 max_abs >= 1e-3");
        std::printf("  [w5-f1] pdl_v2 override 0 (legacy hc_up path, B=%u): max_abs=%.2e\n", B, d_ov0);
        overall = std::max(overall, std::max(d_ni, d_ov0));
    }
    std::printf("[PASS] w5_f1_hc_residual_parity (ResMode 1/2, B in {1,2,4,8} + no-inject/override-0, max_abs=%.2e)\n", overall);
#else
    std::printf("[SKIP] w5_f1_hc_residual_parity (EXTENSA_MODEL_QWEN4_MOE)\n");
#endif
}

// -----------------------------------------------------------------------------
// F3: gemv_q6_gdn_out_norm_gate_b1 vs unfused gdn_out_norm_gate_v2 + gemv_q6 (B = 1).
// -----------------------------------------------------------------------------
inline void test_w5_f3_gdn_out_b1_parity() {
#ifdef EXTENSA_MODEL_QWEN4_MOE
    namespace kern = extensa::models::qwen4_moe::kernels;
    using extensa::ops::Q6Matrix;
    using namespace extensa::tests::w5_q6_detail;
    constexpr uint32_t ROWS = 2048u, COLS = 4096u, HEADS = 32u, HD = 128u;
    const float eps = 1e-5f;
    std::string err;
    W5Alloc al;

    uint32_t s0 = 0xCAFEBABEu;
    std::vector<uint16_t> h_w(ROWS * COLS);
    for (auto& v : h_w) v = w5_f32_to_bf16(w5_uniform(s0) * 0.125f);
    std::vector<float> h_attn(COLS), h_z(COLS), h_gamma(HD);
    for (size_t i = 0; i < COLS; ++i) h_attn[i] = std::sin(static_cast<float>(i) * 0.0107f);
    for (size_t i = 0; i < COLS; ++i) h_z[i] = w5_uniform(s0) * 2.0f;
    for (uint32_t i = 0; i < HD; ++i) h_gamma[i] = 0.5f + w5_uniform(s0);

    void* d_w_bf16 = al.alloc(ROWS * COLS * 2);
    w5_h2d(d_w_bf16, h_w.data(), ROWS * COLS * 2);
    Q6Matrix w{};
    w.rows = ROWS;
    w.cols = COLS;
    w.blocks = static_cast<uint8_t*>(al.alloc(w.data_bytes()));
    w.row_scales = static_cast<float*>(al.alloc(ROWS * 4));
    EXTENSA_ASSERT_MSG(extensa::ops::quantize_bf16_to_q6_32(d_w_bf16, w.blocks, w.row_scales, ROWS, COLS, err),
                       err.c_str());

    void* d_attn = al.alloc(COLS * 4);
    w5_h2d(d_attn, h_attn.data(), COLS * 4);
    void* d_z = al.alloc(COLS * 4);
    w5_h2d(d_z, h_z.data(), COLS * 4);
    void* d_gamma = al.alloc(HD * 4);
    w5_h2d(d_gamma, h_gamma.data(), HD * 4);
    void* d_outref = al.alloc(COLS * 4);
    void* d_yref = al.alloc(ROWS * 4);
    void* d_yf = al.alloc(ROWS * 4);

    // Unfused reference: gated norm then the standalone Q6 GEMV.
    // Force the legacy PDL path (override 0) so gemv_q6 does not dispatch to the new warp_pdl
    // kernel: the fused kernel is what is under test, the reference must stay the legacy baseline.
    // Wave 5B review 9d: save/restore the override instead of blindly resetting to -1.
    const int pdl_ov_saved = extensa::ops::pdl_v2_get_override();
    extensa::ops::pdl_v2_set_override(0);
    EXTENSA_ASSERT_MSG(kern::gdn_out_norm_gate(static_cast<const float*>(d_attn),
                                               static_cast<const float*>(d_z),
                                               static_cast<const float*>(d_gamma),
                                               static_cast<float*>(d_outref), HEADS, HD, eps, nullptr, err, 1u),
                       err.c_str());
    EXTENSA_ASSERT_MSG(extensa::ops::gemv_q6(w, static_cast<const float*>(d_outref),
                                             static_cast<float*>(d_yref), nullptr, err),
                       err.c_str());
    extensa::ops::pdl_v2_set_override(pdl_ov_saved);  // restore for the fused call below
    EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    EXTENSA_ASSERT_MSG(extensa::ops::gemv_q6_gdn_out_norm_gate_b1(w, static_cast<const float*>(d_attn),
                                                                  static_cast<const float*>(d_z),
                                                                  static_cast<const float*>(d_gamma),
                                                                  static_cast<float*>(d_yf), eps, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> h_yr(ROWS), h_yf(ROWS);
    w5_d2h(h_yr.data(), d_yref, ROWS * 4);
    w5_d2h(h_yf.data(), d_yf, ROWS * 4);
    const float worst = w5_max_abs_diff(h_yr.data(), h_yf.data(), ROWS);
    EXTENSA_ASSERT_MSG(worst < 1e-3f, "w5 F3 GDN-out B1 max_abs >= 1e-3");
    std::printf("[PASS] w5_f3_gdn_out_b1_parity (B=1, [2048,4096], max_abs=%.2e)\n", worst);
#else
    std::printf("[SKIP] w5_f3_gdn_out_b1_parity (EXTENSA_MODEL_QWEN4_MOE)\n");
#endif
}

// -----------------------------------------------------------------------------
// F6-PLE1: gemv_q6_ple_key_val_fused vs unfused ple_dequant_fp8 + gemv_q6 x2.
// -----------------------------------------------------------------------------
inline void test_w5_f6_ple_key_val_parity() {
#ifdef EXTENSA_MODEL_QWEN4_MOE
    namespace kern = extensa::models::qwen4_moe::kernels;
    using extensa::ops::Q6Matrix;
    using namespace extensa::tests::w5_q6_detail;
    constexpr uint32_t KROWS = 8192u, VROWS = 2048u, COLS = 2048u;
    std::string err;
    W5Alloc al;

    uint32_t s0 = 0xF00DBEEFu;
    std::vector<uint16_t> h_k(KROWS * COLS), h_v(VROWS * COLS);
    for (auto& v : h_k) v = w5_f32_to_bf16(w5_uniform(s0) * 0.125f);
    for (auto& v : h_v) v = w5_f32_to_bf16(w5_uniform(s0) * 0.125f);

    void* d_k_bf16 = al.alloc(KROWS * COLS * 2);
    w5_h2d(d_k_bf16, h_k.data(), KROWS * COLS * 2);
    Q6Matrix key{};
    key.rows = KROWS;
    key.cols = COLS;
    key.blocks = static_cast<uint8_t*>(al.alloc(key.data_bytes()));
    key.row_scales = static_cast<float*>(al.alloc(KROWS * 4));
    EXTENSA_ASSERT_MSG(extensa::ops::quantize_bf16_to_q6_32(d_k_bf16, key.blocks, key.row_scales, KROWS, COLS, err),
                       err.c_str());

    void* d_v_bf16 = al.alloc(VROWS * COLS * 2);
    w5_h2d(d_v_bf16, h_v.data(), VROWS * COLS * 2);
    Q6Matrix val{};
    val.rows = VROWS;
    val.cols = COLS;
    val.blocks = static_cast<uint8_t*>(al.alloc(val.data_bytes()));
    val.row_scales = static_cast<float*>(al.alloc(VROWS * 4));
    EXTENSA_ASSERT_MSG(extensa::ops::quantize_bf16_to_q6_32(d_v_bf16, val.blocks, val.row_scales, VROWS, COLS, err),
                       err.c_str());

    // Raw FP8 PLE embedding bytes (avoid the E4M3 NaN pattern 0x7F/0xFF).
    std::vector<uint8_t> h_fp8(COLS);
    // Wave 5B review 6b/9d: full 0..255 byte range, skipping the two FP8 NaN encodings
    // (0x7F, 0xFF); values >= 128 carry the sign bit, so negative FP8 weights are covered.
    for (size_t i = 0; i < COLS; ++i) {
        uint32_t cand = w5_lcg(s0) % 254u;  // 0..253
        if (cand >= 127u) ++cand;           // -> {0..126} u {128..254}, skipping 127 and 255
        h_fp8[i] = static_cast<uint8_t>(cand);
    }
    const float wscale = 0.01f;
    void* d_fp8 = al.alloc(COLS);
    w5_h2d(d_fp8, h_fp8.data(), COLS);
    void* d_embref = al.alloc(COLS * 4);
    void* d_kref = al.alloc(KROWS * 4);
    void* d_vref = al.alloc(VROWS * 4);
    void* d_kf = al.alloc(KROWS * 4);
    void* d_vf = al.alloc(VROWS * 4);

    // Unfused reference: dequant then two standalone Q6 GEMVs.
    // Force the legacy PDL path (override 0) so both gemv_q6 references stay on the legacy
    // kernel (the fused kernel is what is under test). Wave 5B review 9d: save/restore.
    const int pdl_ov_saved = extensa::ops::pdl_v2_get_override();
    extensa::ops::pdl_v2_set_override(0);
    EXTENSA_ASSERT_MSG(kern::ple_dequant_fp8(static_cast<const uint8_t*>(d_fp8), wscale,
                                             static_cast<float*>(d_embref), COLS, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(extensa::ops::gemv_q6(key, static_cast<const float*>(d_embref),
                                             static_cast<float*>(d_kref), nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(extensa::ops::gemv_q6(val, static_cast<const float*>(d_embref),
                                             static_cast<float*>(d_vref), nullptr, err),
                       err.c_str());
    extensa::ops::pdl_v2_set_override(pdl_ov_saved);  // restore for the fused call below
    EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    EXTENSA_ASSERT_MSG(extensa::ops::gemv_q6_ple_key_val_fused(key, val, static_cast<const uint8_t*>(d_fp8), wscale,
                                                               static_cast<float*>(d_kf),
                                                               static_cast<float*>(d_vf), nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> h_kr(KROWS), h_kf(KROWS), h_vr(VROWS), h_vf(VROWS);
    w5_d2h(h_kr.data(), d_kref, KROWS * 4);
    w5_d2h(h_kf.data(), d_kf, KROWS * 4);
    w5_d2h(h_vr.data(), d_vref, VROWS * 4);
    w5_d2h(h_vf.data(), d_vf, VROWS * 4);
    const float dk = w5_max_abs_diff(h_kr.data(), h_kf.data(), KROWS);
    const float dv = w5_max_abs_diff(h_vr.data(), h_vf.data(), VROWS);
    const float worst = std::max(dk, dv);
    EXTENSA_ASSERT_MSG(worst < 1e-3f, "w5 F6-PLE1 key/val max_abs >= 1e-3");
    std::printf("[PASS] w5_f6_ple_key_val_parity (key [8192,2048] + val [2048,2048], max_abs=%.2e)\n", worst);
#else
    std::printf("[SKIP] w5_f6_ple_key_val_parity (EXTENSA_MODEL_QWEN4_MOE)\n");
#endif
}

inline void run_w5_q6_fusion_tests() {
    // Wave 5B review 9d: the large-Blackwell PDL flag is sticky/order-dependent, so refresh
    // the cached grid hint explicitly at suite start (same pattern as test_w5_router.hpp).
    extensa::ops::cache_decode_grid_hint();
    test_w5_f1_hc_residual_parity();
    test_w5_f3_gdn_out_b1_parity();
    test_w5_f6_ple_key_val_parity();
    std::printf("ALL WAVE 5A Q6 FUSION TESTS PASSED!\n");
}

}  // namespace extensa::tests