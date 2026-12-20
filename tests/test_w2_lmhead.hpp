#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace extensa::tests {

#ifndef EXTENSA_CHECK
#define EXTENSA_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            const std::string _w2_msg = (msg); \
            ::extensa::panic_at(#cond, __FILE__, __LINE__, _w2_msg.c_str()); \
        } \
    } while (0)
#endif

namespace w2_detail {

inline uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float time_ms_events(cudaStream_t st, int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaEvent_t e0{}, e1{};
    EXTENSA_CHECK(cudaEventCreate(&e0) == cudaSuccess, "event create 0");
    EXTENSA_CHECK(cudaEventCreate(&e1) == cudaSuccess, "event create 1");
    EXTENSA_CHECK(cudaEventRecord(e0, st) == cudaSuccess, "event rec 0");
    for (int i = 0; i < iters; ++i) fn();
    EXTENSA_CHECK(cudaEventRecord(e1, st) == cudaSuccess, "event rec 1");
    EXTENSA_CHECK(cudaEventSynchronize(e1) == cudaSuccess, "event sync");
    float ms = 0.0f;
    EXTENSA_CHECK(cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess, "event elapsed");
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
    return ms / static_cast<float>(iters);
}

// -----------------------------------------------------------------------------
// Test 3: Low-Register Sister-Op Fusions (Router+Gate+Q8+Plan & PostRes+RMSNorm+Inject)
// -----------------------------------------------------------------------------
inline void test_w2_router_hc_fusions(cudaStream_t st) {
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    constexpr uint32_t B = 8u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t HC = 4u;
    constexpr uint32_t NG = H >> 4;
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // --- 3A: moe_router_top8_gate_q8_plan_batch ---
    std::vector<float> h_logits(B * 256u), h_mixed(B * H);
    std::vector<uint16_t> h_gate_bf16(H);
    std::vector<int32_t> h_e2s(256u, -1);
    for (auto& v : h_logits) v = nd(rng);
    for (auto& v : h_mixed) v = nd(rng) * 2.0f;
    for (auto& v : h_gate_bf16) v = f32_to_bf16_rn(nd(rng) * 0.1f);
    for (uint32_t e = 0u; e < 256u; ++e) h_e2s[e] = ((e & 1u) == 0u) ? static_cast<int32_t>(e >> 1) : -1;

    float *d_logits = nullptr, *d_mixed = nullptr;
    uint16_t* d_gate_bf16 = nullptr;
    int32_t* d_e2s = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_mixed, h_mixed.size() * sizeof(float)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_gate_bf16, H * sizeof(uint16_t)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_e2s, 256u * sizeof(int32_t)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_gate_bf16, h_gate_bf16.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_e2s, h_e2s.data(), 256u * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "3a");

    struct Out3A {
        int32_t* ids{nullptr};
        float* w{nullptr};
        float* gate{nullptr};
        const uint8_t** uslots{nullptr};
        uint32_t *uoff{nullptr}, *ucnt{nullptr}, *ptok{nullptr}, *nhits{nullptr};
        float* pw{nullptr};
        int8_t *qe{nullptr}, *qo{nullptr};
        int32_t* b12{nullptr};
        float* qsc{nullptr};
        uint16_t* mf16{nullptr};
        void alloc() {
            EXTENSA_CHECK(cudaMalloc(&ids, B * 8u * sizeof(int32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&w, B * 8u * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&gate, B * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&uslots, B * 8u * sizeof(uint8_t*)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&uoff, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&ucnt, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&ptok, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&pw, B * 8u * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&nhits, sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qe, B * NG * 8u) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qo, B * NG * 8u) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&b12, B * NG * sizeof(int32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qsc, B * NG * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&mf16, B * H * sizeof(uint16_t)) == cudaSuccess, "o3a");
        }
        void free_all() {
            (void) cudaFree(ids); (void) cudaFree(w); (void) cudaFree(gate);
            (void) cudaFree(uslots); (void) cudaFree(uoff); (void) cudaFree(ucnt);
            (void) cudaFree(ptok); (void) cudaFree(pw); (void) cudaFree(nhits);
            (void) cudaFree(qe); (void) cudaFree(qo); (void) cudaFree(b12);
            (void) cudaFree(qsc); (void) cudaFree(mf16);
        }
    } o_ref, o_f;
    o_ref.alloc();
    o_f.alloc();
    const uint8_t* dummy_cache = reinterpret_cast<const uint8_t*>(0x100000ull);
    constexpr uint64_t slot_b = 4096ull;

    fuse_router_hc_set_override(0);
    EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
        d_logits, d_mixed, d_gate_bf16, o_ref.ids, o_ref.w, o_ref.gate, H, B, st, err,
        d_e2s, dummy_cache, slot_b, o_ref.uslots, o_ref.uoff, o_ref.ucnt, o_ref.ptok, o_ref.pw, o_ref.nhits,
        o_ref.qe, o_ref.qo, o_ref.b12, o_ref.qsc, o_ref.mf16), "3a unfused: " + err);
    fuse_router_hc_set_override(1);
    EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
        d_logits, d_mixed, d_gate_bf16, o_f.ids, o_f.w, o_f.gate, H, B, st, err,
        d_e2s, dummy_cache, slot_b, o_f.uslots, o_f.uoff, o_f.ucnt, o_f.ptok, o_f.pw, o_f.nhits,
        o_f.qe, o_f.qo, o_f.b12, o_f.qsc, o_f.mf16), "3a fused: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "3a sync");

    // Verify exact parity on all 5 outputs!
    std::vector<int32_t> i0(B * 8u), i1(B * 8u), b12_0(B * NG), b12_1(B * NG);
    std::vector<float> w0(B * 8u), w1(B * 8u), g0(B), g1(B), sc0(B * NG), sc1(B * NG);
    std::vector<int8_t> qe0(B * NG * 8u), qe1(B * NG * 8u), qo0(B * NG * 8u), qo1(B * NG * 8u);
    std::vector<uint16_t> f0(B * H), f1(B * H);
    uint32_t nh0 = 0u, nh1 = 0u;
    cudaMemcpy(i0.data(), o_ref.ids, i0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(i1.data(), o_f.ids, i1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w0.data(), o_ref.w, w0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w1.data(), o_f.w, w1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g0.data(), o_ref.gate, B * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g1.data(), o_f.gate, B * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&nh0, o_ref.nhits, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&nh1, o_f.nhits, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(qe0.data(), o_ref.qe, qe0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qe1.data(), o_f.qe, qe1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qo0.data(), o_ref.qo, qo0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qo1.data(), o_f.qo, qo1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(b12_0.data(), o_ref.b12, b12_0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b12_1.data(), o_f.b12, b12_1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc0.data(), o_ref.qsc, sc0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc1.data(), o_f.qsc, sc1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(f0.data(), o_ref.mf16, f0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(f1.data(), o_f.mf16, f1.size() * 2, cudaMemcpyDeviceToHost);

    EXTENSA_CHECK(i0 == i1, "3a router ids bit-exact");
    EXTENSA_CHECK(nh0 == nh1 && nh0 > 0u, "3a num_unique_hits exact");
    EXTENSA_CHECK(qe0 == qe1 && qo0 == qo1 && b12_0 == b12_1 && sc0 == sc1, "3a q8_16 bit-exact");
    EXTENSA_CHECK(f0 == f1, "3a mixed_f16 bit-exact");
    float max_g_diff = 0.0f;
    for (uint32_t b = 0u; b < B; ++b) max_g_diff = std::max(max_g_diff, std::fabs(g0[b] - g1[b]));
    EXTENSA_CHECK(max_g_diff < 1e-4f, "3a shared_gate_scalar parity");

    // Micro-benchmark 40 layers fused vs unfused!
    fuse_router_hc_set_override(0);
    const float ms_3a_unfused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 40; ++l) {
            EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
                d_logits, d_mixed, d_gate_bf16, o_ref.ids, o_ref.w, o_ref.gate, H, B, st, err,
                d_e2s, dummy_cache, slot_b, o_ref.uslots, o_ref.uoff, o_ref.ucnt, o_ref.ptok, o_ref.pw, o_ref.nhits,
                o_ref.qe, o_ref.qo, o_ref.b12, o_ref.qsc, o_ref.mf16), "3a bench u");
        }
    });
    fuse_router_hc_set_override(1);
    const float ms_3a_fused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 40; ++l) {
            EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
                d_logits, d_mixed, d_gate_bf16, o_f.ids, o_f.w, o_f.gate, H, B, st, err,
                d_e2s, dummy_cache, slot_b, o_f.uslots, o_f.uoff, o_f.ucnt, o_f.ptok, o_f.pw, o_f.nhits,
                o_f.qe, o_f.qo, o_f.b12, o_f.qsc, o_f.mf16), "3a bench f");
        }
    });

    // --- 3B: gr_post_residual_rmsnorm_inject ---
    std::vector<float> h_R(B * HC * H), h_bo(B * H), h_pinj(B * HC), h_gamma(HC * H);
    std::vector<uint16_t> h_binj(HC * HC * H);
    for (auto& v : h_R) v = nd(rng);
    for (auto& v : h_bo) v = nd(rng) * 0.5f;
    for (auto& v : h_pinj) v = nd(rng);
    for (auto& v : h_gamma) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_binj) v = f32_to_bf16_rn(nd(rng) * 0.1f);

    float *d_R0 = nullptr, *d_R1 = nullptr, *d_bo = nullptr, *d_pinj = nullptr, *d_gam = nullptr;
    float *d_xn0 = nullptr, *d_xn1 = nullptr, *d_ninj0 = nullptr, *d_ninj1 = nullptr;
    uint16_t* d_binj = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_R0, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_R1, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_bo, h_bo.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_pinj, h_pinj.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_gam, h_gamma.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_xn0, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_xn1, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_ninj0, B * HC * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_ninj1, B * HC * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_binj, h_binj.size() * 2) == cudaSuccess, "3b");
    cudaMemcpy(d_R0, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R1, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pinj, h_pinj.data(), h_pinj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gam, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_binj, h_binj.data(), h_binj.size() * 2, cudaMemcpyHostToDevice);

    fuse_router_hc_set_override(0);
    EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R0, d_bo, d_pinj, d_gam, d_xn0, d_binj, d_ninj0, H, HC, 1e-6f, st, err, B), "3b u");
    fuse_router_hc_set_override(1);
    EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R1, d_bo, d_pinj, d_gam, d_xn1, d_binj, d_ninj1, H, HC, 1e-6f, st, err, B), "3b f");
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "3b sync");

    std::vector<float> xn0(h_R.size()), xn1(h_R.size()), nj0(B * HC), nj1(B * HC);
    cudaMemcpy(xn0.data(), d_xn0, h_R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xn1.data(), d_xn1, h_R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(nj0.data(), d_ninj0, B * HC * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(nj1.data(), d_ninj1, B * HC * 4, cudaMemcpyDeviceToHost);
    float max_xn_diff = 0.0f, max_nj_diff = 0.0f;
    for (size_t i = 0; i < xn0.size(); ++i) max_xn_diff = std::max(max_xn_diff, std::fabs(xn0[i] - xn1[i]));
    for (size_t i = 0; i < nj0.size(); ++i) max_nj_diff = std::max(max_nj_diff, std::fabs(nj0[i] - nj1[i]));
    EXTENSA_CHECK(max_xn_diff < 1e-5f && max_nj_diff < 1e-4f, "3b parity failed");

    fuse_router_hc_set_override(0);
    const float ms_3b_unfused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 80; ++l) {
            EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R0, d_bo, d_pinj, d_gam, d_xn0, d_binj, d_ninj0, H, HC, 1e-6f, st, err, B), "3b bu");
        }
    });
    fuse_router_hc_set_override(1);
    const float ms_3b_fused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 80; ++l) {
            EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R1, d_bo, d_pinj, d_gam, d_xn1, d_binj, d_ninj1, H, HC, 1e-6f, st, err, B), "3b bf");
        }
    });
    fuse_router_hc_set_override(-1);

    std::printf("[W2-D3] Sister-Op Fusions (B=%u, H=%u): PASS! (gate_diff=%.2e, xn_diff=%.2e, inj_diff=%.2e)\n"
                "        40L Router+Gate+Q8+Plan: unfused=%.3f ms vs fused=%.3f ms (%.2fx, -%.3f ms/r)\n"
                "        80x PostRes+RMSNorm+Inj: unfused=%.3f ms vs fused=%.3f ms (%.2fx, -%.3f ms/r)\n",
                B, H, max_g_diff, max_xn_diff, max_nj_diff,
                ms_3a_unfused, ms_3a_fused, ms_3a_unfused / ms_3a_fused, ms_3a_unfused - ms_3a_fused,
                ms_3b_unfused, ms_3b_fused, ms_3b_unfused / ms_3b_fused, ms_3b_unfused - ms_3b_fused);

    o_ref.free_all(); o_f.free_all();
    (void) cudaFree(d_logits); (void) cudaFree(d_mixed); (void) cudaFree(d_gate_bf16); (void) cudaFree(d_e2s);
    (void) cudaFree(d_R0); (void) cudaFree(d_R1); (void) cudaFree(d_bo); (void) cudaFree(d_pinj); (void) cudaFree(d_gam);
    (void) cudaFree(d_xn0); (void) cudaFree(d_xn1); (void) cudaFree(d_ninj0); (void) cudaFree(d_ninj1); (void) cudaFree(d_binj);
}

}  // namespace w2_detail

inline void run_w2_lmhead_tests_and_microbench() {
    cudaStream_t st{};
    EXTENSA_CHECK(cudaStreamCreate(&st) == cudaSuccess, "w2 stream create");
    w2_detail::test_w2_router_hc_fusions(st);
    (void) cudaStreamDestroy(st);
    std::printf("ALL WAVE 2 ROUTER/HC FUSION TESTS PASSED!\n");
}

}  // namespace extensa::tests
