#pragma once

// Wave 5A router parity tests: ops::moe_router_bf16_top8_plan_batch (fused BF16 router
// GEMV + top-8 + device route plan, src/ops/gemv_fp8_bf16.cu) vs the unfused pair
// ops::gemv_bf16_batch + dflash2_kernels::moe_router_top8_and_plan_batch.
// Registered from tests/test_qwen4_kernels.cpp (test_w5_router_top8_plan_parity).
// Coverage: B = 1..8 x {random+duplicate-row ties, all-zero x, +/-R boundary tie,
// NaN weight rows}, an unsynced back-to-back launch loop (done_cnt self-reset across
// consecutive grids, zero host sync between them) and a CUDA graph capture + replay
// loop (every replay bit-exact vs the unfused reference).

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

#include <cuda_runtime.h>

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
// Wave 5B: moe_router_bf16_top8_plan_batch is declared in include/extensa/ops/gemv.hpp.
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
//   3 = NaN weight rows (rows 7/100/200 = BF16 quiet NaN -> those experts' logits are
//       NaN for every token; both kernels clamp NaN to -FLT_MAX in top-8 and must
//       never select them while 253 finite logits remain)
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
        if (scenario_id == 3u) {
            for (const uint32_t e : {7u, 100u, 200u}) {
                uint16_t* row = st.h_w.data() + static_cast<size_t>(e) * kW5Hidden;
                for (uint32_t k = 0; k < kW5Hidden; ++k) row[k] = 0x7FC0u;  // BF16 quiet NaN
            }
        }
        for (size_t i = 0; i < st.h_x.size(); ++i) {
            st.h_x[i] = (scenario_id == 1u) ? 0.0f : nd(rng);
        }
    }
}

// Upload the scenario's host weights + activations (first B rows of x).
inline void w5_upload_inputs(W5RouterState& st, uint32_t B, std::string& err) {
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_w, st.h_w.data(),
                                 static_cast<size_t>(kW5Experts) * kW5Hidden * sizeof(uint16_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(st.d_x, st.h_x.data(),
                                 static_cast<size_t>(B) * kW5Hidden * sizeof(float), err));
}

// Unfused reference: gemv_bf16_batch + moe_router_top8_and_plan_batch on the default stream.
inline void w5_run_reference(W5RouterState& st, uint32_t B, std::string& err) {
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;
    EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(st.d_w, st.d_x, st.d_logits_ref, B, kW5Experts, kW5Hidden,
                                            nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           st.d_logits_ref, st.a.ids, st.a.wts, st.d_map, st.d_cache, kW5SlotBytes, B,
                           st.a.us, st.a.uo, st.a.uc, st.a.pt, st.a.pw, st.a.nu, nullptr, err,
                           /*pack_weights_after_ids=*/false),
                       err.c_str());
}

// ONE moe_router_bf16_top8_plan_batch launch on `stream` (reuses st.d_done, must self-reset).
inline void w5_launch_fused(W5RouterState& st, uint32_t B, void* stream, std::string& err) {
    EXTENSA_ASSERT_MSG(ops::moe_router_bf16_top8_plan_batch(
                           st.d_w, st.d_x, st.d_logits_fused, st.b.ids, st.b.wts, st.d_map, st.d_cache,
                           kW5SlotBytes, B, st.d_done, st.b.us, st.b.uo, st.b.uc, st.b.pt, st.b.pw,
                           st.b.nu, stream, err),
                       err.c_str());
}

// D2H both sides and assert bit-exact parity: logits, ids, weights, the done_cnt
// self-reset and the canonical route plan (claim-order independent).
inline void w5_d2h_and_assert_parity(W5RouterState& st, uint32_t B, const char* scenario,
                                     uint32_t run, std::string& err) {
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
        uint32_t bits_a = 0, bits_b = 0;
        std::memcpy(&bits_a, &st.h_logits_ref[i], sizeof(bits_a));
        std::memcpy(&bits_b, &st.h_logits_fused[i], sizeof(bits_b));
        W5_ASSERT_MSG_FMT(w5_bits_equal_f32(st.h_logits_ref[i], st.h_logits_fused[i]),
                          "%s B=%u run %u: logits[%zu] %08x vs %08x", scenario, B, run, i,
                          bits_a, bits_b);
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

// One fused-vs-unfused parity run at batch B: reference gemv_bf16_batch + top8 plan vs
// the single fused launch, then bit-exact comparison of logits, ids, weights, plan and
// the done_cnt self-reset.
inline void w5_router_parity_run(W5RouterState& st, const char* scenario, uint32_t scenario_id,
                                 uint32_t B, uint32_t run,
                                 std::mt19937& rng, std::normal_distribution<float>& nd,
                                 std::string& err) {
    w5_fill_scenario(st, scenario_id, rng, nd);
    w5_upload_inputs(st, B, err);
    w5_run_reference(st, B, err);
    w5_launch_fused(st, B, nullptr, err);
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    w5_d2h_and_assert_parity(st, B, scenario, run, err);
}

// Unsynchronized back-to-back: one reference run, then kLaunches fused grids issued
// back-to-back on ONE dedicated stream with ZERO host sync between them. The done_cnt
// self-reset must hold across consecutive grids (including PDL-overlapped consecutive
// launches), and the final state must be bit-exact vs the unfused reference.
inline void w5_back_to_back_unsynced_run(W5RouterState& st, std::mt19937& rng,
                                         std::normal_distribution<float>& nd, std::string& err) {
    constexpr uint32_t kLaunches = 64u;
    w5_fill_scenario(st, 0u, rng, nd);
    w5_upload_inputs(st, kW5MaxB, err);
    w5_run_reference(st, kW5MaxB, err);
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));
    for (uint32_t it = 0u; it < kLaunches; ++it) {
        w5_launch_fused(st, kW5MaxB, stream, err);  // no cuda_sync between launches
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());  // ONE sync for all 64 grids

    w5_d2h_and_assert_parity(st, kW5MaxB, "w5_back_to_back_unsynced", 0, err);
    cuda_stream_destroy(stream);
}

// CUDA graph capture + replay: capture ONE fused launch into a graph, then replay the
// graph kReplays times. Every replay must be bit-exact vs the unfused reference and
// must leave done_cnt at 0 (graph-replay safe with zero memset).
// Wave 5B review 6c: poison every fused output slot with 0xFF before each replay so a
// stale or unwritten output cannot masquerade as a match. d_done is NOT an output: it is
// the retirement counter whose documented entry contract is "MUST be 0 on entry" (the last
// CTA self-resets it). Poisoning it with 0xFF would make the 256 atomicAdds observe old
// values 0xFFFFFFFF, 0..254, so no CTA ever sees old == 255 and the last-CTA top-8/plan
// phase never runs. Restore the zero entry value instead; the done_cnt == 0 assertion after
// each replay still verifies the self-reset.
inline void w5_poison_fused_outputs(W5RouterState& st, uint32_t B, void* stream, std::string& err) {
    const uint32_t n_tok = B * 8u;
    const auto ms = [&](void* p, size_t bytes) {
        EXTENSA_ASSERT(cudaMemsetAsync(p, 0xFF, bytes, static_cast<cudaStream_t>(stream)) == cudaSuccess);
    };
    ms(st.d_logits_fused, static_cast<size_t>(B) * kW5Experts * 4u);
    EXTENSA_ASSERT(cudaMemsetAsync(st.d_done, 0, 4u, static_cast<cudaStream_t>(stream)) == cudaSuccess);
    ms(st.b.ids, n_tok * 4u);
    ms(st.b.wts, n_tok * 4u);
    ms(st.b.us, kW5Experts * sizeof(void*));
    ms(st.b.uo, kW5Experts * 4u);
    ms(st.b.uc, kW5Experts * 4u);
    ms(st.b.pt, n_tok * 4u);
    ms(st.b.pw, n_tok * 4u);
    ms(st.b.nu, 4u);
    (void)err;
}

inline void w5_graph_replay_run(W5RouterState& st, std::mt19937& rng,
                                std::normal_distribution<float>& nd, std::string& err) {
    constexpr uint32_t kReplays = 100u;
    w5_fill_scenario(st, 2u, rng, nd);  // +/-R boundary tie: 10-way tie at the top-8 boundary
    w5_upload_inputs(st, kW5MaxB, err);
    w5_run_reference(st, kW5MaxB, err);
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    void* cap_stream = nullptr;
    void* replay_stream = nullptr;
    void* graph_exec = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(cap_stream, err));
    EXTENSA_ASSERT(cuda_stream_create(replay_stream, err));
    EXTENSA_ASSERT(cuda_stream_begin_capture(cap_stream, err));
    w5_launch_fused(st, kW5MaxB, cap_stream, err);
    EXTENSA_ASSERT(cuda_stream_end_capture_instantiate(cap_stream, graph_exec, err));

    for (uint32_t it = 0u; it < kReplays; ++it) {
        w5_poison_fused_outputs(st, kW5MaxB, replay_stream, err);
        EXTENSA_ASSERT(cuda_graph_launch(graph_exec, replay_stream, err));
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        w5_d2h_and_assert_parity(st, kW5MaxB, "w5_graph_replay", it, err);
    }

    cuda_graph_exec_destroy(graph_exec);
    cuda_stream_destroy(cap_stream);
    cuda_stream_destroy(replay_stream);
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

    // --- Parity across B = 1..8 x {random+duplicate rows, all-zero x, +/-R boundary tie,
    //     NaN weight rows}: every B the fused launcher supports, bit-exact vs unfused. ---
    for (const uint32_t B : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        for (uint32_t s = 0; s < 4u; ++s) {
            const char* scenario = (s == 0u)   ? "w5_random_ties"
                                   : (s == 1u) ? "w5_zero_x_ties"
                                   : (s == 2u) ? "w5_boundary_tie"
                                               : "w5_nan_rows";
            w5_router_parity_run(st, scenario, s, B, 0, rng, nd, err);
        }
    }
    std::printf("[PASS] w5_fused_bf16_router_top8_plan_parity (B=1..8, tie + NaN cases, bit-exact vs unfused)\n");

    // --- Unsynchronized back-to-back fused grids on one stream (zero host sync between
    // launches): the done_cnt self-reset must hold across consecutive grids and the
    // final state must stay bit-exact vs the unfused reference. ---
    w5_back_to_back_unsynced_run(st, rng, nd, err);
    std::printf("[PASS] w5_router_back_to_back_unsynced (64 grids, no host sync, self-reset + bit-exact)\n");

    // --- CUDA graph capture + replay: ONE captured fused launch replayed 100 times,
    // every replay individually checked; each must be bit-exact vs the unfused reference
    // and leave done_cnt at 0. ---
    w5_graph_replay_run(st, rng, nd, err);
    std::printf("[PASS] w5_router_graph_replay (100 individually checked replays of one captured launch, bit-exact + self-reset)\n");
}

inline void run_w5_router_tests() {
    test_w5_fused_bf16_router_top8_plan_parity();
    std::printf("ALL WAVE 5A ROUTER TESTS PASSED!\n");
}

}  // namespace extensa::tests