#pragma once

// Wave 5A router parity tests: ops::moe_router_bf16_top8_plan_batch (fused BF16 router
// GEMV + top-8 + device route plan, src/ops/gemv_fp8_bf16.cu) vs the unfused pair
// ops::gemv_bf16_batch + dflash2_kernels::moe_router_top8_and_plan_batch.
// Registered from tests/test_qwen4_kernels.cpp in Wave 5B.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// Formatted assertion helper (EXTENSA_ASSERT_MSG takes a plain const char* message).
#define W5_ASSERT_MSG_FMT(cond, ...) \
    do { \
        if (!(cond)) [[unlikely]] { \
            char w5_msg_[256]; \
            std::snprintf(w5_msg_, sizeof(w5_msg_), __VA_ARGS__); \
            ::extensa::panic_at(#cond, __FILE__, __LINE__, w5_msg_); \
        } \
    } while (0)

namespace extensa {
namespace ops {
// Wave 5A F2 launcher (defined in src/ops/gemv_fp8_bf16.cu). Wave 5B promotes this
// declaration into include/extensa/ops/gemv.hpp when engine_decode.cpp switches over.
bool moe_router_bf16_top8_plan_batch(const uint16_t* router_gate_bf16_dev,
                                     const float* x_dev,
                                     float* logits_out_dev,
                                     int32_t* ids_dev,
                                     float* weights_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base,
                                     uint64_t slot_bytes,
                                     uint32_t batch,
                                     uint32_t* done_cnt_dev,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     void* stream,
                                     std::string& err);
}  // namespace ops
}  // namespace extensa

namespace extensa::tests {
namespace {

constexpr uint32_t kW5Experts = 256u;
constexpr uint32_t kW5Hidden = 2048u;
constexpr uint32_t kW5MaxB = 8u;
constexpr uint64_t kW5SlotBytes = 256u;

struct W5RouterPlanHost {
    std::vector<uint64_t> slots;
    std::vector<uint32_t> off;
    std::vector<uint32_t> cnt;
    std::vector<uint32_t> pair_tok;
    std::vector<float> pair_w;
    uint32_t num_unique = 0;
};

// One side (unfused reference "_a" or fused "_b") of the parity comparison.
struct W5RouterBuffers {
    // Device.
    int32_t* ids = nullptr;
    float* wts = nullptr;
    const uint8_t** us = nullptr;
    uint32_t* uo = nullptr;
    uint32_t* uc = nullptr;
    uint32_t* pt = nullptr;
    float* pw = nullptr;
    uint32_t* nu = nullptr;
    // Host staging.
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;
    W5RouterPlanHost plan;
};

inline bool w5_bits_equal_f32(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// Canonical, order-independent but fully bit-exact route-plan comparison. Phase 2 of
// BOTH kernels claims pair ranges with atomicAdd, so the order of unique_slots/off/cnt
// entries is scheduling-dependent in the reference kernel itself; group entries by slot
// pointer and compare (slot, cnt, pair_tok[], pair_w[]) bit-exactly per group. Every
// emitted value is verified; only the (semantically irrelevant) claim order is normalized.
inline void w5_assert_plans_match(const W5RouterPlanHost& a, const W5RouterPlanHost& b,
                                  const char* what, uint32_t run) {
    W5_ASSERT_MSG_FMT(a.num_unique == b.num_unique, "%s run %u: num_unique %u vs %u",
                      what, run, a.num_unique, b.num_unique);
    std::vector<uint32_t> ia(a.num_unique), ib(b.num_unique);
    std::iota(ia.begin(), ia.end(), 0u);
    std::iota(ib.begin(), ib.end(), 0u);
    std::sort(ia.begin(), ia.end(), [&](uint32_t x, uint32_t y) { return a.slots[x] < a.slots[y]; });
    std::sort(ib.begin(), ib.end(), [&](uint32_t x, uint32_t y) { return b.slots[x] < b.slots[y]; });
    for (uint32_t i = 0; i < a.num_unique; ++i) {
        const uint32_t ga = ia[i], gb = ib[i];
        W5_ASSERT_MSG_FMT(a.slots[ga] == b.slots[gb], "%s run %u: group %u slot mismatch", what, run, i);
        W5_ASSERT_MSG_FMT(a.cnt[ga] == b.cnt[gb], "%s run %u: group %u cnt %u vs %u",
                          what, run, i, a.cnt[ga], b.cnt[gb]);
        for (uint32_t j = 0; j < a.cnt[ga]; ++j) {
            const uint32_t pa = a.off[ga] + j, pb = b.off[gb] + j;
            W5_ASSERT_MSG_FMT(a.pair_tok[pa] == b.pair_tok[pb], "%s run %u: group %u pair %u tok mismatch",
                              what, run, i, j);
            W5_ASSERT_MSG_FMT(w5_bits_equal_f32(a.pair_w[pa], b.pair_w[pb]),
                              "%s run %u: group %u pair %u weight mismatch", what, run, i, j);
        }
    }
}

// Shared device state for one parity scenario.
struct W5RouterState {
    uint16_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_logits_ref = nullptr;
    float* d_logits_fused = nullptr;
    int32_t* d_map = nullptr;
    const uint8_t* d_cache = nullptr;
    uint32_t* d_done = nullptr;  // the single 4-byte done_cnt_dev, reused by every launch
    W5RouterBuffers a;           // unfused reference side
    W5RouterBuffers b;           // fused side
    // Host staging.
    std::vector<uint16_t> h_w;
    std::vector<float> h_x;
    std::vector<float> h_logits_ref;
    std::vector<float> h_logits_fused;
    uint32_t h_done = 0xDEADu;
};

inline void w5_alloc_router_state(W5RouterState& st, VramArena& arena) {
    st.d_w = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(kW5Experts) * kW5Hidden * 2u, 256));
    st.d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(kW5MaxB) * kW5Hidden * 4u, 256));
    st.d_logits_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(kW5MaxB) * kW5Experts * 4u, 256));
    st.d_logits_fused = static_cast<float*>(arena.alloc(static_cast<size_t>(kW5MaxB) * kW5Experts * 4u, 256));
    st.d_map = static_cast<int32_t*>(arena.alloc(kW5Experts * 4u, 256));
    st.d_cache = static_cast<const uint8_t*>(arena.alloc(kW5Experts * kW5SlotBytes, 256));
    st.d_done = static_cast<uint32_t*>(arena.alloc(4u, 4));
    for (W5RouterBuffers* side : {&st.a, &st.b}) {
        side->ids = static_cast<int32_t*>(arena.alloc(kW5MaxB * 8u * 4u, 256));
        side->wts = static_cast<float*>(arena.alloc(kW5MaxB * 8u * 4u, 256));
        side->us = static_cast<const uint8_t**>(arena.alloc(kW5Experts * sizeof(void*), 256));
        side->uo = static_cast<uint32_t*>(arena.alloc(kW5Experts * 4u, 256));
        side->uc = static_cast<uint32_t*>(arena.alloc(kW5Experts * 4u, 256));
        side->pt = static_cast<uint32_t*>(arena.alloc(kW5MaxB * 8u * 4u, 256));
        side->pw = static_cast<float*>(arena.alloc(kW5MaxB * 8u * 4u, 256));
        side->nu = static_cast<uint32_t*>(arena.alloc(4u, 4));
        side->h_ids.resize(kW5MaxB * 8u);
        side->h_wts.resize(kW5MaxB * 8u);
        side->plan.slots.resize(kW5Experts);
        side->plan.off.resize(kW5Experts);
        side->plan.cnt.resize(kW5Experts);
        side->plan.pair_tok.resize(kW5MaxB * 8u);
        side->plan.pair_w.resize(kW5MaxB * 8u);
    }
    st.h_w.resize(static_cast<size_t>(kW5Experts) * kW5Hidden);
    st.h_x.resize(static_cast<size_t>(kW5MaxB) * kW5Hidden);
    st.h_logits_ref.resize(static_cast<size_t>(kW5MaxB) * kW5Experts);
    st.h_logits_fused.resize(static_cast<size_t>(kW5MaxB) * kW5Experts);
}

inline uint16_t w5_f32_to_bf16_trunc(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

// Fill host weights + activations for the scenario.
//   0 = random + duplicated rows (5 == 40 == 200, 0 == 100 -> bit-exact logit ties)
//   1 = all-zero x (every logit ties at exactly 0.0)
//   2 = +/-R boundary tie (rows 0..9 == R, rows 10..255 == -R, x == R as FP32:
//       10-way tie at the top-8 boundary, ids 0..7 must win in both kernels)
inline void w5_fill_scenario(W5RouterState& st, uint32_t scenario_id,
                             std::mt19937& rng, std::normal_distribution<float>& nd) {
    if (scenario_id == 2u) {
        std::vector<uint16_t> R(kW5Hidden);
        for (uint32_t k = 0; k < kW5Hidden; ++k) R[k] = w5_f32_to_bf16_trunc(nd(rng));
        for (uint32_t e = 0; e < kW5Experts; ++e) {
            uint16_t* row = st.h_w.data() + static_cast<size_t>(e) * kW5Hidden;
            for (uint32_t k = 0; k < kW5Hidden; ++k) {
                row[k] = (e < 10u) ? R[k] : static_cast<uint16_t>(R[k] ^ 0x8000u);
            }
        }
        for (uint32_t b = 0; b < kW5MaxB; ++b) {
            float* xr = st.h_x.data() + static_cast<size_t>(b) * kW5Hidden;
            for (uint32_t k = 0; k < kW5Hidden; ++k) {
                const uint32_t bits = static_cast<uint32_t>(R[k]) << 16;  // BF16 -> FP32 exact
                std::memcpy(xr + k, &bits, sizeof(float));
            }
        }
    } else {
        for (auto& v : st.h_w) v = w5_f32_to_bf16_trunc(nd(rng));
        if (scenario_id == 0u) {
            std::memcpy(st.h_w.data() + static_cast<size_t>(40) * kW5Hidden,
                        st.h_w.data() + static_cast<size_t>(5) * kW5Hidden, kW5Hidden * sizeof(uint16_t));
            std::memcpy(st.h_w.data() + static_cast<size_t>(200) * kW5Hidden,
                        st.h_w.data() + static_cast<size_t>(5) * kW5Hidden, kW5Hidden * sizeof(uint16_t));
            std::memcpy(st.h_w.data() + static_cast<size_t>(100) * kW5Hidden,
                        st.h_w.data(), kW5Hidden * sizeof(uint16_t));
        }
        for (size_t i = 0; i < st.h_x.size(); ++i) {
            st.h_x[i] = (scenario_id == 1u) ? 0.0f : nd(rng);
        }
    }
}

// One fused-vs-unfused parity run at batch B: reference gemv_bf16_batch + top8 plan vs
// the single fused launch, then bit-exact comparison of logits, ids, weights, plan and
// the done_cnt self-reset.
inline void w5_router_parity_run(W5RouterState& st, const char* scenario, uint32_t scenario_id,
                                 uint32_t B, uint32_t run,
                                 std::mt19937& rng, std::normal_distribution<float>& nd,
                                 std::string& err) {
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    w5_fill_scenario(st, scenario_id, rng, nd);
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_w, st.h_w.data(),
                                 static_cast<size_t>(kW5Experts) * kW5Hidden * sizeof(uint16_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_x, st.h_x.data(),
                                 static_cast<size_t>(B) * kW5Hidden * sizeof(float), err));

    // --- Unfused reference: gemv_bf16_batch + moe_router_top8_and_plan_batch ---
    EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(st.d_w, st.d_x, st.d_logits_ref, B, kW5Experts, kW5Hidden,
                                            nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           st.d_logits_ref, st.a.ids, st.a.wts, st.d_map, st.d_cache, kW5SlotBytes, B,
                           st.a.us, st.a.uo, st.a.uc, st.a.pt, st.a.pw, st.a.nu, nullptr, err,
                           /*pack_weights_after_ids=*/false),
                       err.c_str());

    // --- Fused: ONE moe_router_bf16_top8_plan_batch launch (reuses st.d_done, must self-reset) ---
    EXTENSA_ASSERT_MSG(ops::moe_router_bf16_top8_plan_batch(
                           st.d_w, st.d_x, st.d_logits_fused, st.b.ids, st.b.wts, st.d_map, st.d_cache,
                           kW5SlotBytes, B, st.d_done, st.b.us, st.b.uo, st.b.uc, st.b.pt, st.b.pw,
                           st.b.nu, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    // --- D2H + bit-exact comparison ---
    const size_t n_logits = static_cast<size_t>(B) * kW5Experts;
    EXTENSA_ASSERT(cuda_copy_d2h(st.h_logits_ref.data(), st.d_logits_ref, n_logits * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(st.h_logits_fused.data(), st.d_logits_fused, n_logits * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(st.a.h_ids.data(), st.a.ids, B * 8u * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(st.b.h_ids.data(), st.b.ids, B * 8u * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(st.a.h_wts.data(), st.a.wts, B * 8u * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(st.b.h_wts.data(), st.b.wts, B * 8u * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(&st.h_done, st.d_done, sizeof(uint32_t), err));

    for (size_t i = 0; i < n_logits; ++i) {
        W5_ASSERT_MSG_FMT(w5_bits_equal_f32(st.h_logits_ref[i], st.h_logits_fused[i]),
                          "%s B=%u run %u: logits[%zu] %08x vs %08x", scenario, B, run, i,
                          *reinterpret_cast<uint32_t*>(&st.h_logits_ref[i]),
                          *reinterpret_cast<uint32_t*>(&st.h_logits_fused[i]));
    }
    for (uint32_t i = 0; i < B * 8u; ++i) {
        W5_ASSERT_MSG_FMT(st.a.h_ids[i] == st.b.h_ids[i], "%s B=%u run %u: ids[%u] %d vs %d",
                          scenario, B, run, i, st.a.h_ids[i], st.b.h_ids[i]);
        W5_ASSERT_MSG_FMT(w5_bits_equal_f32(st.a.h_wts[i], st.b.h_wts[i]),
                          "%s B=%u run %u: weights[%u] mismatch", scenario, B, run, i);
    }
    W5_ASSERT_MSG_FMT(st.h_done == 0u, "%s B=%u run %u: done_cnt not reset (%u)",
                      scenario, B, run, st.h_done);

    for (W5RouterBuffers* side : {&st.a, &st.b}) {
        W5RouterPlanHost& p = side->plan;
        EXTENSA_ASSERT(cuda_copy_d2h(&p.num_unique, side->nu, sizeof(uint32_t), err));
        EXTENSA_ASSERT(cuda_copy_d2h(p.slots.data(), side->us, kW5Experts * sizeof(uint64_t), err));
        EXTENSA_ASSERT(cuda_copy_d2h(p.off.data(), side->uo, kW5Experts * sizeof(uint32_t), err));
        EXTENSA_ASSERT(cuda_copy_d2h(p.cnt.data(), side->uc, kW5Experts * sizeof(uint32_t), err));
        EXTENSA_ASSERT(cuda_copy_d2h(p.pair_tok.data(), side->pt, B * 8u * sizeof(uint32_t), err));
        EXTENSA_ASSERT(cuda_copy_d2h(p.pair_w.data(), side->pw, B * 8u * sizeof(float), err));
    }
    w5_assert_plans_match(st.a.plan, st.b.plan, scenario, run);
}

}  // namespace

inline void test_w5_fused_bf16_router_top8_plan_parity() {
    using namespace extensa;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(8ull << 20, err), err.c_str());

    W5RouterState st;
    w5_alloc_router_state(st, arena);

    // Injective expert->slot map for e < 192 (distinct slots); unmapped tail exercises slot < 0.
    std::vector<int32_t> h_map(kW5Experts);
    for (uint32_t e = 0; e < kW5Experts; ++e) h_map[e] = (e < 192u) ? static_cast<int32_t>(e) : -1;
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_map, h_map.data(), kW5Experts * sizeof(int32_t), err));
    // done_cnt_dev starts at 0; the fused kernel must keep it at 0 across every launch.
    const std::vector<uint32_t> zero_done(1, 0u);
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_done, zero_done.data(), sizeof(uint32_t), err));

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // --- Parity across B = 1, 2, 4, 8 x {random+duplicate rows, all-zero x, +/-R boundary tie} ---
    for (const uint32_t B : {1u, 2u, 4u, 8u}) {
        for (uint32_t s = 0; s < 3u; ++s) {
            const char* scenario = (s == 0u) ? "w5_random_ties" : (s == 1u) ? "w5_zero_x_ties" : "w5_boundary_tie";
            w5_router_parity_run(st, scenario, s, B, 0, rng, nd, err);
        }
    }
    std::printf("[PASS] w5_fused_bf16_router_top8_plan_parity (B=1/2/4/8, tie cases, bit-exact vs unfused)\n");

    // --- 100 consecutive fused launches reusing the SAME 4-byte done_cnt_dev (no memset
    // between runs): the kernel must self-reset the counter and stay bit-exact vs the
    // unfused path on every single run. x varies per launch; weights keep the tie rows. ---
    for (uint32_t it = 0; it < 100u; ++it) {
        w5_router_parity_run(st, "w5_replay_100", 0, kW5MaxB, it, rng, nd, err);
    }
    std::printf("[PASS] w5_router_done_cnt_replay (100 launches, same 4-byte done_cnt_dev, self-reset + bit-exact)\n");
}

inline void run_w5_router_tests() {
    test_w5_fused_bf16_router_top8_plan_parity();
    std::printf("ALL WAVE 5A ROUTER TESTS PASSED!\n");
}

}  // namespace extensa::tests