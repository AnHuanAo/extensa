#pragma once

// Wave 5A parity tests: device-indirect spec-fold kernels vs their unfused references.
// Header-only; registered in tests/test_qwen4_kernels.cpp during Wave 5B.
//
// Every test drives the fused *_dev kernel and the existing unfused kernel (or the engine's host
// reference logic) over identical inputs and asserts bit-exact agreement on the fields the
// state-fold consumers read. Required coverage: linear V=3..8, 2-branch (6,2)/(7,1), tree,
// EOS-mid-window, max_accept < matched, and stop_tool_close_id.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace extensa::tests {

using namespace extensa::models::qwen4_moe;

namespace {

// Deterministic reproducible fill (splitmix64-style) so host references and device kernels see the
// exact same bits.
inline uint32_t w5_hash32(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>(x ^ (x >> 31));
}
inline float w5_f32(uint64_t i) {
    // Deterministic float in ~[-2, 2].
    return (static_cast<float>(w5_hash32(i)) / 4294967296.0f) * 4.0f - 2.0f;
}
inline int32_t w5_tok(uint64_t i, int32_t lo, int32_t hi) {
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int32_t>(w5_hash32(i) % span);
}

inline void w5_fill_f32(std::vector<float>& v, uint64_t seed_off) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = w5_f32(seed_off + i);
}

// Compare two VerifyAcceptResult structs on the accept-relevant fields (bit-exact).
inline void w5_assert_res_eq(const kernels::VerifyAcceptResult& a,
                             const kernels::VerifyAcceptResult& b,
                             const char* what) {
    EXTENSA_ASSERT_MSG(a.matched_drafts == b.matched_drafts, what);
    EXTENSA_ASSERT_MSG(a.accepted == b.accepted, what);
    EXTENSA_ASSERT_MSG(a.bonus_tok == b.bonus_tok, what);
    EXTENSA_ASSERT_MSG(a.stopped_on_eos == b.stopped_on_eos, what);
    EXTENSA_ASSERT_MSG(a.win_branch == b.win_branch, what);
    EXTENSA_ASSERT_MSG(a.win_leaf == b.win_leaf, what);
    EXTENSA_ASSERT_MSG(a.win_path_packed == b.win_path_packed, what);
    for (uint32_t i = 0; i < 8u; ++i) EXTENSA_ASSERT_MSG(a.win_tokens[i] == b.win_tokens[i], what);
    EXTENSA_ASSERT_MSG(a.rej_tok == b.rej_tok, what);
    EXTENSA_ASSERT_MSG(a.rej_count == b.rej_count, what);
}

// Engine host post-processing (engine_decode_spec.cpp L1301-1323) applied to an unfused result.
inline kernels::VerifyAcceptResult w5_host_postprocess(kernels::VerifyAcceptResult r,
                                                       const kernels::VerifyAcceptParams& p,
                                                       const std::vector<int32_t>& draft_ids) {
    const int32_t eos = p.eos_id, eot = p.eot_id, tclose = p.stop_tool_close_id;
    const bool tree = p.tree.has_branch();
    if (p.max_accept > 0u && r.matched_drafts >= p.max_accept) r.matched_drafts = p.max_accept - 1u;
    uint32_t accepted = r.matched_drafts + 1u;
    uint32_t stopped = 0u;
    const int32_t* win = tree ? r.win_tokens : draft_ids.data();
    for (uint32_t i = 0u; i < r.matched_drafts; ++i) {
        const int32_t dt = win[i];
        if (dt == eos || dt == eot || (tclose >= 0 && dt == tclose)) {
            accepted = i + 1u;
            stopped = 1u;
            break;
        }
    }
    if (stopped) r.bonus_tok = -1;
    if (tree) {
        const uint32_t cd = (accepted > 0u) ? (accepted - 1u) : 0u;
        r.win_leaf = (cd <= p.tree.depth[r.win_leaf]) ? p.tree.anc(r.win_leaf, cd) : r.win_leaf;
        r.win_path_packed = p.tree.pack_path_to(r.win_leaf);
    }
    r.accepted = accepted;
    r.stopped_on_eos = stopped;
    return r;
}

}  // namespace

// ---------------------------------------------------------------------------
// Greedy accept: dev kernel vs engine host reference (engine_decode_spec.cpp L1026-1050 + L1301-1318).
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_greedy_accept_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());

    auto* d_am = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
    auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));
    auto* d_res = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
    auto* d_meta = static_cast<DFlashCommitMeta*>(arena.alloc(sizeof(DFlashCommitMeta), 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(2u * sizeof(int32_t), 256));
    auto* d_stoch = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));

    // Host reference mirroring the engine greedy path.
    auto host_greedy = [](const std::vector<int32_t>& am, const VerifyAcceptParams& p,
                          VerifyAcceptResult& out, int32_t& out_anchor1, uint32_t& out_branch_b) {
        const uint32_t V_A = p.V_A, V_B = p.V_B;
        const int32_t* vids = p.verify_ids;
        uint32_t matched = 0u;
        int32_t bonus = -1;
        uint32_t wb = 0u;
        // V_A > 1 guard mirrors the kernel: an anchor-only Branch-A must not swallow the
        // Branch-B head sitting at vids[1].
        if (V_A > 1u && am[0] == vids[1]) {
            for (uint32_t r = 0u; r + 1u < V_A; ++r) {
                if (am[r] == vids[r + 1u]) ++matched;
                else { bonus = am[r]; break; }
            }
            if (bonus < 0) bonus = am[V_A - 1u];
        } else if (V_B > 0u && am[0] == vids[V_A]) {
            wb = 1u;
            matched = 1u;
            for (uint32_t r = 1u; r < V_B; ++r) {
                if (am[V_A + r - 1u] == vids[V_A + r]) ++matched;
                else { bonus = am[V_A + r - 1u]; break; }
            }
            if (bonus < 0) bonus = am[V_A + V_B - 1u];
        } else {
            bonus = am[0];
        }
        if (p.max_accept > 0u && matched >= p.max_accept) matched = p.max_accept - 1u;
        uint32_t accepted = matched + 1u;
        uint32_t stopped = 0u;
        int32_t stop_tok = -1;
        int32_t wt[8]{};
        for (uint32_t i = 0u; i < matched; ++i) {
            const int32_t dt = (wb == 1u) ? vids[V_A + i] : vids[i + 1u];
            if (i < 8u) wt[i] = dt;
            if (dt == p.eos_id || dt == p.eot_id || (p.stop_tool_close_id >= 0 && dt == p.stop_tool_close_id)) {
                accepted = i + 1u;
                stopped = 1u;
                stop_tok = dt;
                break;
            }
        }
        if (stopped) bonus = -1;
        out.matched_drafts = matched;
        out.accepted = accepted;
        out.bonus_tok = bonus;
        out.stopped_on_eos = stopped;
        out.win_branch = wb;
        out.win_leaf = matched;
        out.win_path_packed = 0ull;
        for (uint32_t i = 0u; i < 8u; ++i) out.win_tokens[i] = wt[i];
        out_anchor1 = stopped ? stop_tok : bonus;
        // Host commit selector (engine_decode_spec.cpp L1327): tree mode commits via path_packed,
        // never via branch_b_start.
        out_branch_b = (!p.tree.has_branch() && wb == 1u && accepted > 1u) ? V_A : 0u;
    };

    auto run_case = [&](const char* name, uint32_t V_A, uint32_t V_B, uint32_t max_accept,
                        int32_t stop_tool_close, const std::vector<int32_t>& am_pat,
                        const std::vector<int32_t>& draft_a, const std::vector<int32_t>& draft_b,
                        int32_t eos_at) {
        const uint32_t V = V_A + V_B;
        VerifyAcceptParams p{};
        p.seed = 0xC0FFEEull;
        p.base_pos = 100;
        p.V = V;
        p.V_A = V_A;
        p.V_B = V_B;
        p.max_accept = max_accept;
        p.eos_id = 999;
        p.eot_id = 998;
        p.stop_tool_close_id = stop_tool_close;
        p.flags = 1u;
        p.verify_ids[0] = 7;  // anchor
        for (uint32_t i = 0; i < V_A - 1u; ++i) p.verify_ids[1u + i] = draft_a[i];
        for (uint32_t j = 0; j < V_B; ++j) p.verify_ids[V_A + j] = draft_b[j];
        // Inject EOS mid-window if requested.
        if (eos_at >= 0 && static_cast<uint32_t>(eos_at) < V_A - 1u) {
            p.verify_ids[1u + static_cast<uint32_t>(eos_at)] = p.eos_id;
        }

        // Build argmax rows from the pattern: am[r] predicts draft_ids[r].
        std::vector<int32_t> am(V);
        for (uint32_t r = 0; r < V; ++r) am[r] = am_pat[r];

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_am, am.data(), V * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, nullptr, 0, err) || true, "");  // no-op guard
        // Zero the result slot.
        const std::vector<uint8_t> zero(sizeof(VerifyAcceptResult), 0);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, zero.data(), zero.size(), err), err.c_str());

        EXTENSA_ASSERT_MSG(spec_fold_verify_accept_greedy_dev(d_am, d_params, d_res, d_meta, d_anchor,
                                                              d_stoch, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        VerifyAcceptResult got{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got, d_res, sizeof(got), err), err.c_str());
        DFlashCommitMeta meta{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&meta, d_meta, sizeof(meta), err), err.c_str());
        int32_t anchor[2]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(anchor, d_anchor, sizeof(anchor), err), err.c_str());
        DraftStochParams sp{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&sp, d_stoch, sizeof(sp), err), err.c_str());

        VerifyAcceptResult exp{};
        int32_t exp_anchor1 = 0;
        uint32_t exp_bb = 0;
        host_greedy(am, p, exp, exp_anchor1, exp_bb);

        EXTENSA_ASSERT_MSG(got.matched_drafts == exp.matched_drafts, name);
        EXTENSA_ASSERT_MSG(got.accepted == exp.accepted, name);
        EXTENSA_ASSERT_MSG(got.bonus_tok == exp.bonus_tok, name);
        EXTENSA_ASSERT_MSG(got.stopped_on_eos == exp.stopped_on_eos, name);
        EXTENSA_ASSERT_MSG(got.win_branch == exp.win_branch, name);
        EXTENSA_ASSERT_MSG(got.win_path_packed == exp.win_path_packed, name);
        for (uint32_t i = 0; i < 8u; ++i) EXTENSA_ASSERT_MSG(got.win_tokens[i] == exp.win_tokens[i], name);
        // Commit-meta + anchor + stoch parity (flags bit 0). accepted > 8 overflows the fused
        // commit batch (kCommitBatch=8): the kernel publishes count=0 + pad[0]=1 instead.
        if (exp.accepted <= 8u) {
            EXTENSA_ASSERT_MSG(meta.count == exp.accepted, name);
            EXTENSA_ASSERT_MSG(meta.pad[0] == 0u, name);
        } else {
            EXTENSA_ASSERT_MSG(meta.count == 0u, name);
            EXTENSA_ASSERT_MSG(meta.pad[0] == 1u, name);
        }
        EXTENSA_ASSERT_MSG(meta.pos0 == p.base_pos, name);
        EXTENSA_ASSERT_MSG(meta.branch_b_start == exp_bb, name);
        EXTENSA_ASSERT_MSG(anchor[0] == p.base_pos + static_cast<int32_t>(exp.accepted), name);
        EXTENSA_ASSERT_MSG(anchor[1] == exp_anchor1, name);
        EXTENSA_ASSERT_MSG(sp.base_pos == p.base_pos + static_cast<int32_t>(exp.accepted), name);
        std::printf("[PASS] w5_greedy_accept %s (V=%u matched=%u accepted=%u wb=%u)\n", name, V,
                    got.matched_drafts, got.accepted, got.win_branch);
    };

    // Linear full-match V=3..16 (am[r] == draft_a[r] for all r; bonus = am[V_A-1]).
    // Wave 5B item 8: the verify window runs to kMaxVerifyWindow=16 (verify_ids[16]);
    // V>8 exercises the commit-overflow pad[0] signal (kCommitBatch=8).
    for (uint32_t V_A = 3; V_A <= 16; ++V_A) {
        std::vector<int32_t> da(V_A - 1), db, am(V_A);
        for (uint32_t i = 0; i < V_A - 1u; ++i) da[i] = static_cast<int32_t>(200 + i);
        for (uint32_t r = 0; r < V_A; ++r) am[r] = (r < V_A - 1u) ? da[r] : static_cast<int32_t>(300);
        char nm[64];
        std::snprintf(nm, sizeof(nm), "linear_v%u_full", V_A);
        run_case(nm, V_A, 0, V_A + 5, -1, am, da, db, -1);
    }
    // Linear mismatch at r=1 (V_A=5): matched=1, bonus=am[1].
    {
        std::vector<int32_t> da = {200, 201, 202, 203};
        std::vector<int32_t> am = {200, 999, 202, 203, 300};  // am[1]=999 != da[1]=201
        run_case("linear_mismatch_r1", 5, 0, 10, -1, am, da, {}, -1);
    }
    // 2-branch (6,2): B head matches, B chain full match.
    {
        uint32_t V_A = 6, V_B = 2;
        std::vector<int32_t> da = {200, 201, 202, 203, 204};       // A drafts (V_A-1)
        std::vector<int32_t> db = {400, 401};                       // B tokens
        // am[0]=400 (B head), am[V_A+0]=am[6]=401 (B row 1), am[V_A+V_B-1]=am[7]=bonus.
        std::vector<int32_t> am = {400, 201, 202, 203, 204, 205, 401, 500};
        run_case("two_branch_6_2", V_A, V_B, 10, -1, am, da, db, -1);
    }
    // 2-branch (7,1): B head matches, single B token.
    {
        uint32_t V_A = 7, V_B = 1;
        std::vector<int32_t> da = {200, 201, 202, 203, 204, 205};
        std::vector<int32_t> db = {400};
        std::vector<int32_t> am = {400, 201, 202, 203, 204, 205, 206, 500};
        run_case("two_branch_7_1", V_A, V_B, 10, -1, am, da, db, -1);
    }
    // EOS mid-window (linear V_A=5, EOS at draft index 1): accepted truncates to 2.
    {
        std::vector<int32_t> da = {200, 201, 202, 203};
        std::vector<int32_t> am = {200, 201, 202, 203, 300};
        run_case("eos_mid_window", 5, 0, 10, -1, am, da, {}, 1);
    }
    // max_accept < matched: V_A=6 full match (matched=5), max_accept=3 -> matched clamped to 2.
    {
        std::vector<int32_t> da = {200, 201, 202, 203, 204};
        std::vector<int32_t> am = {200, 201, 202, 203, 204, 300};
        run_case("max_accept_lt_matched", 6, 0, 3, -1, am, da, {}, -1);
    }
    // stop_tool_close_id: draft_a[2] == tool-close id -> accepted truncates to 3.
    {
        std::vector<int32_t> da = {200, 201, 777, 203};  // 777 = tool close
        std::vector<int32_t> am = {200, 201, 202, 203, 300};
        run_case("stop_tool_close", 5, 0, 10, 777, am, da, {}, -1);
    }
    // Linear V=12 full match: accepted=12 overflows the fused commit batch (kCommitBatch=8),
    // so the kernel must publish count=0 + pad[0]=1 (host falls back to unfused commit()).
    {
        std::vector<int32_t> da(11), am(12);
        for (uint32_t i = 0; i < 11u; ++i) da[i] = static_cast<int32_t>(200 + i);
        for (uint32_t r = 0; r < 12u; ++r) am[r] = (r < 11u) ? da[r] : static_cast<int32_t>(300);
        run_case("linear_v12_commit_overflow", 12, 0, 17, -1, am, da, {}, -1);
    }
    // Anchor-only Branch-A (V_A=1): vids[1] is the Branch-B head; the linear arm must not
    // swallow it (V_A > 1 guard), so the B arm wins with win_branch=1 and branch_b_start=V_A=1.
    {
        std::vector<int32_t> db = {400, 401};
        std::vector<int32_t> am = {400, 401, 500};
        run_case("anchor_only_a_v1", 1, 2, 10, -1, am, {}, db, -1);
    }
}

// ---------------------------------------------------------------------------
// Stochastic accept: dev kernel vs unfused verify_accept_stochastic_batch_ex + host postprocess.
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_stochastic_accept_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(8ull << 20, err), err.c_str());

    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(16u * 64u * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(16u * 64u * sizeof(float), 256));
    auto* d_dids = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
    auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(16u * sizeof(DraftPosDist), 256));
    auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));
    auto* d_res_f = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
    auto* d_res_u = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));

    const uint32_t eff_k = 8u;
    const int32_t eos = 999, eot = 998;

    auto run_case = [&](const char* name, uint32_t V, uint32_t V_A, uint32_t V_B, TreeSpecDesc tree,
                        uint32_t max_accept, int32_t stop_tool_close, bool has_stoch,
                        bool use_block, float temperature, uint64_t seed,
                        const std::vector<int32_t>& draft_ids,
                        const std::vector<DraftPosDist>& dists,
                        const std::vector<int32_t>* force_top1 = nullptr,
                        DFlashCommitMeta* d_meta = nullptr) {
        VerifyAcceptParams p{};
        p.seed = seed;
        p.base_pos = 50;
        p.V = V;
        p.V_A = V_A;
        p.V_B = V_B;
        p.eff_k = eff_k;
        p.max_accept = max_accept;
        p.has_stoch_draft = has_stoch ? 1u : 0u;
        p.use_block_verify = use_block ? 1u : 0u;
        p.greedy_relaxed = 0u;
        p.temperature = temperature;
        p.top_p = 1.0f;
        p.eos_id = eos;
        p.eot_id = eot;
        p.stop_tool_close_id = stop_tool_close;
        p.flags = 1u;
        p.tree = tree;
        p.verify_ids[0] = 7;
        for (uint32_t i = 0; i + 1u < V; ++i) p.verify_ids[1u + i] = draft_ids[i];

        // Target top-k rows: deterministic sorted logits over a small token set. With
        // force_top1, row r becomes an all-mass row (top-1 = (*force_top1)[r], everything else
        // underflows to p=0) so the tree walk is deterministic: a = min(1, wc/qc) = 1 for the
        // forced child and 0 for every sibling.
        std::vector<int32_t> h_ids(V * eff_k);
        std::vector<float> h_vals(V * eff_k);
        for (uint32_t r = 0; r < V; ++r) {
            if (force_top1 != nullptr) {
                h_ids[r * eff_k + 0] = (*force_top1)[r];
                h_vals[r * eff_k + 0] = 1000.0f;
                for (uint32_t i = 1u; i < eff_k; ++i) {
                    h_ids[r * eff_k + i] = w5_tok(seed + r * 131u + i, 10, 60);
                    h_vals[r * eff_k + i] = -1000.0f + static_cast<float>(i);
                }
            } else {
                for (uint32_t i = 0; i < eff_k; ++i) {
                    h_ids[r * eff_k + i] = w5_tok(seed + r * 131u + i, 10, 60);
                    h_vals[r * eff_k + i] = w5_f32(seed + r * 131u + i) + static_cast<float>(eff_k - i);
                }
            }
            // Sort descending by value (top-k order).
            std::vector<uint32_t> idx(eff_k);
            for (uint32_t i = 0; i < eff_k; ++i) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                return h_vals[r * eff_k + a] > h_vals[r * eff_k + b];
            });
            std::vector<int32_t> si(eff_k);
            std::vector<float> sv(eff_k);
            for (uint32_t i = 0; i < eff_k; ++i) {
                si[i] = h_ids[r * eff_k + idx[i]];
                sv[i] = h_vals[r * eff_k + idx[i]];
            }
            for (uint32_t i = 0; i < eff_k; ++i) {
                h_ids[r * eff_k + i] = si[i];
                h_vals[r * eff_k + i] = sv[i];
            }
        }

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_vals.data(), h_vals.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, draft_ids.data(), draft_ids.size() * sizeof(int32_t), err), err.c_str());
        if (!dists.empty()) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dists, dists.data(), dists.size() * sizeof(DraftPosDist), err), err.c_str());
        }
        const std::vector<uint8_t> zero(sizeof(VerifyAcceptResult), 0);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res_f, zero.data(), zero.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res_u, zero.data(), zero.size(), err), err.c_str());

        // Unfused reference.
        EXTENSA_ASSERT_MSG(verify_accept_stochastic_batch_ex(
                               d_tk_ids, d_tk_vals, V, eff_k, d_dids,
                               dists.empty() ? nullptr : d_dists, has_stoch, use_block, temperature, 1.0f,
                               seed, p.base_pos, eos, eot, d_res_u, nullptr, err, tree, 0.0f, 1.2f, false),
                           err.c_str());
        // Fused device-indirect.
        EXTENSA_ASSERT_MSG(spec_fold_verify_accept_stochastic_dev(
                               d_tk_ids, d_tk_vals, dists.empty() ? nullptr : d_dists, d_params, d_res_f,
                               d_meta, nullptr, nullptr, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        VerifyAcceptResult unfused{}, fused{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&unfused, d_res_u, sizeof(unfused), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&fused, d_res_f, sizeof(fused), err), err.c_str());

        const kernels::VerifyAcceptResult expected = w5_host_postprocess(unfused, p, draft_ids);
        w5_assert_res_eq(fused, expected, name);
        // Wave 5B spill-fix coverage: the ov_grid telemetry is computed by warps 1..7 from the
        // per-warp s_qp shared slot and the beta select chain -- both changed in the spill fix.
        // The dev compute_ov mirrors the unfused reference formula exactly, so these must be
        // bit-identical (same expf/fminf/reduction order).
        for (uint32_t i = 0; i < 7u; ++i) {
            EXTENSA_ASSERT_MSG(fused.ov_grid[i] == expected.ov_grid[i], name);
            EXTENSA_ASSERT_MSG(fused.ov_grid_p1[i] == expected.ov_grid_p1[i], name);
        }
        if (d_meta != nullptr) {
            DFlashCommitMeta meta{};
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&meta, d_meta, sizeof(meta), err), err.c_str());
            // Host commit-meta formulas (engine_decode_spec.cpp L1327 + kCommitBatch=8 overflow).
            const uint32_t exp_bb =
                (!p.tree.has_branch() && fused.win_branch == 1u && fused.accepted > 1u) ? p.V_A : 0u;
            EXTENSA_ASSERT_MSG(meta.branch_b_start == exp_bb, name);
            EXTENSA_ASSERT_MSG(meta.count == ((fused.accepted <= 8u) ? fused.accepted : 0u), name);
            EXTENSA_ASSERT_MSG(meta.pad[0] == ((fused.accepted > 8u) ? 1u : 0u), name);
        }
        std::printf("[PASS] w5_stochastic_accept %s (V=%u matched=%u accepted=%u wb=%u path=%llu)\n", name,
                    V, fused.matched_drafts, fused.accepted, fused.win_branch,
                    static_cast<unsigned long long>(fused.win_path_packed));
    };

    // Linear V=3..16 (token-level verify, no stochastic draft -> delta proposal).
    // Wave 5B item 8: through kMaxVerifyWindow=16; V>8 publishes commit-meta overflow.
    for (uint32_t V = 3; V <= 16; ++V) {
        std::vector<int32_t> drafts(V - 1);
        for (uint32_t i = 0; i < V - 1u; ++i) drafts[i] = static_cast<int32_t>(20 + i);
        char nm[64];
        std::snprintf(nm, sizeof(nm), "linear_v%u", V);
        run_case(nm, V, V, 0, TreeSpecDesc::make_linear(V), V + 5, -1, false, false, 0.8f,
                 0x5EED0000ull + V, drafts, {});
    }
    // 2-branch (6,2) and (7,1) stochastic trees.
    {
        std::vector<int32_t> drafts = {20, 21, 22, 23, 24, 25, 26};
        std::vector<DraftPosDist> dists(8);
        for (uint32_t r = 0; r < 8u; ++r) {
            dists[r].count = 3u;
            dists[r].ids[0] = 20 + static_cast<int32_t>(r % 5);
            dists[r].probs[0] = 0.5f;
            dists[r].ids[1] = 30;
            dists[r].probs[1] = 0.3f;
            dists[r].ids[2] = 40;
            dists[r].probs[2] = 0.2f;
            dists[r].entropy = 0.9f;
        }
        run_case("two_branch_6_2_stoch", 8, 6, 2, TreeSpecDesc::make_two_branch(6, 2), 12, -1, true,
                 true, 0.9f, 0xBEEF0001ull, drafts, dists);
        run_case("two_branch_7_1_stoch", 8, 7, 1, TreeSpecDesc::make_two_branch(7, 1), 12, -1, true,
                 true, 0.9f, 0xBEEF0002ull, drafts, dists);
    }
    // Arbitrary tree (template 4: 3-branch balanced).
    {
        std::vector<int32_t> drafts = {20, 21, 22, 23, 24, 25, 26};
        std::vector<DraftPosDist> dists(8);
        for (uint32_t r = 0; r < 8u; ++r) {
            dists[r].count = 2u;
            dists[r].ids[0] = 20 + static_cast<int32_t>(r % 6);
            dists[r].probs[0] = 0.6f;
            dists[r].ids[1] = 50;
            dists[r].probs[1] = 0.4f;
            dists[r].entropy = 0.7f;
        }
        run_case("tree_tpl4_stoch", 8, 8, 0, TreeSpecDesc::make_template(4, 8), 12, -1, true, false,
                 1.0f, 0xCAFE0003ull, drafts, dists);
    }
    // T2 tree with an all-mass target grid: the walk deterministically takes root -> node1 ->
    // node5 (A2', path [0,1,5], win_branch=1, win_path_packed != 0), then max_accept=2 clamps
    // the win to [0,1]: win_branch stays 1 while win_path_packed repacks to 0. The host
    // branch_b_start must be 0 in tree mode (engine_decode_spec.cpp L1327); the old
    // win_path_packed==0 shortcut wrongly returned V_A here.
    {
        std::vector<int32_t> drafts = {20, 21, 22, 23, 24, 25, 26};
        // Row r top-1: row0 -> node1 token (drafts[0]), row1 -> node5 token (drafts[4]);
        // the remaining rows are never visited by the walk.
        std::vector<int32_t> top1 = {20, 24, 20, 20, 20, 26, 25, 26};
        auto* d_meta_t2 = static_cast<DFlashCommitMeta*>(arena.alloc(sizeof(DFlashCommitMeta), 256));
        run_case("tree_t2_clamp_max_accept_2", 8, 8, 0, TreeSpecDesc::make_template(2, 8), 2, -1, false,
                 false, 1.0f, 0x7A2E0007ull, drafts, {}, &top1, d_meta_t2);
    }
    // EOS mid-window (stochastic linear, draft[1] == eos).
    {
        std::vector<int32_t> drafts = {20, eos, 22, 23};
        run_case("eos_mid_window_stoch", 5, 5, 0, TreeSpecDesc::make_linear(5), 10, -1, false, false,
                 0.8f, 0xD00D0004ull, drafts, {});
    }
    // max_accept < matched (stochastic linear full-ish match).
    {
        std::vector<int32_t> drafts = {20, 21, 22, 23, 24};
        run_case("max_accept_lt_matched_stoch", 6, 6, 0, TreeSpecDesc::make_linear(6), 3, -1, false,
                 false, 0.0f, 0xF00D0005ull, drafts, {});
    }
    // stop_tool_close_id (stochastic linear, draft[2] == tool close).
    {
        std::vector<int32_t> drafts = {20, 21, 777, 23};
        run_case("stop_tool_close_stoch", 5, 5, 0, TreeSpecDesc::make_linear(5), 10, 777, false, false,
                 0.8f, 0x77770006ull, drafts, {});
    }
}

// ---------------------------------------------------------------------------
// Wave 5B item 8: nonzero branch_b_dist_src vs copied slots. A 2-branch stochastic
// tree (V=8, V_A=6, V_B=2) with branch_b_dist_src=12: Branch-B node c reads proposal
// slot 12 + (c - V_A) instead of the copied slot c - 1 (eliminates the engine's
// copy_draft_dist_slot D2D). Reference = unfused kernel with the same Branch-B
// distributions copied into the c-1 slots (the engine layout); the fused run keeps
// DECOY distributions in the copied slots and must still match the reference, while
// the unfused run with the decoys must differ whenever Branch-B is actually visited.
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_branch_b_dist_src_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(8ull << 20, err), err.c_str());

    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(16u * 64u * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(16u * 64u * sizeof(float), 256));
    auto* d_dids = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
    auto* d_dists_ref = static_cast<DraftPosDist*>(arena.alloc(16u * sizeof(DraftPosDist), 256));
    auto* d_dists_fused = static_cast<DraftPosDist*>(arena.alloc(16u * sizeof(DraftPosDist), 256));
    auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));
    auto* d_res_ref = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
    auto* d_res_f = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));

    constexpr uint32_t V = 8u, V_A = 6u, V_B = 2u, eff_k = 8u, SRC = 12u;
    const int32_t eos = 999, eot = 998;
    const uint64_t seed = 0xBEEF0010ull;
    // Node c token = drafts[c-1]: A chain nodes 1..5 -> 20..24, B head node 6 -> 25,
    // B node 7 -> 26. Row 0 scores the ROOT's children (node 1 = A head token 20, node 6 =
    // B head token 25): force_top1[0]=25 gives the B head all the mass and kills the A head
    // (p=0), so the walk deterministically visits Branch-B. Row 6 scores node 7 (child of the
    // B head): force_top1[6]=26 accepts it. qc==0 -> a=0 convention (both walk branches use
    // (qc > 0.0) ? fmin(...) : 0.0) makes the decoy run reject Branch-B.
    const std::vector<int32_t> drafts = {20, 21, 22, 23, 24, 25, 26};
    const std::vector<int32_t> force_top1 = {25, 21, 22, 23, 24, 25, 26, 300};

    auto make_dist = [](int32_t id0, float p0, int32_t id1, float p1, int32_t id2, float p2) {
        DraftPosDist d{};
        d.count = 3u;
        d.ids[0] = id0;
        d.probs[0] = p0;
        d.ids[1] = id1;
        d.probs[1] = p1;
        d.ids[2] = id2;
        d.probs[2] = p2;
        d.entropy = 0.9f;
        return d;
    };
    const auto base = [&](uint32_t r) { return make_dist(20 + static_cast<int32_t>(r), 0.4f, 300 + static_cast<int32_t>(r), 0.35f, 400 + static_cast<int32_t>(r), 0.25f); };
    // True Branch-B distributions: B head needs token 25 (D_0), B node 2 needs token 26 (D_1).
    const DraftPosDist D0 = make_dist(25, 0.5f, 300, 0.3f, 400, 0.2f);
    const DraftPosDist D1 = make_dist(26, 0.5f, 301, 0.3f, 401, 0.2f);
    // Decoys: no draft token -> qc = 0 -> a = 0 whenever they are read.
    const DraftPosDist Dp0 = make_dist(500, 0.6f, 600, 0.25f, 700, 0.15f);
    const DraftPosDist Dp1 = make_dist(501, 0.6f, 601, 0.25f, 701, 0.15f);

    // Reference layout ("copied slots", the engine's copy_draft_dist_slot target): slot c-1
    // holds D_j for c = V_A + j. Fused layout: slot SRC + j holds D_j, copied slots hold decoys.
    std::vector<DraftPosDist> dists_ref(16u), dists_fused(16u);
    for (uint32_t r = 0; r < 16u; ++r) {
        dists_ref[r] = base(r);
        dists_fused[r] = base(r);
    }
    for (uint32_t j = 0; j < V_B; ++j) {
        dists_ref[V_A + j - 1u] = (j == 0u) ? D0 : D1;
        dists_fused[SRC + j] = (j == 0u) ? D0 : D1;
        dists_fused[V_A + j - 1u] = (j == 0u) ? Dp0 : Dp1;
    }

    VerifyAcceptParams p{};
    p.seed = seed;
    p.base_pos = 50;
    p.V = V;
    p.V_A = V_A;
    p.V_B = V_B;
    p.eff_k = eff_k;
    p.max_accept = 12;
    p.has_stoch_draft = 1u;
    p.use_block_verify = 1u;
    p.greedy_relaxed = 0u;
    p.branch_b_dist_src = SRC;
    p.temperature = 0.9f;
    p.top_p = 1.0f;
    p.eos_id = eos;
    p.eot_id = eot;
    p.stop_tool_close_id = -1;
    p.flags = 1u;
    p.tree = TreeSpecDesc::make_two_branch(V_A, V_B);
    p.verify_ids[0] = 7;
    for (uint32_t i = 0; i + 1u < V; ++i) p.verify_ids[1u + i] = drafts[i];

    // All-mass target rows (force_top1) so the walk is deterministic.
    std::vector<int32_t> h_ids(V * eff_k);
    std::vector<float> h_vals(V * eff_k);
    for (uint32_t r = 0; r < V; ++r) {
        h_ids[r * eff_k + 0] = force_top1[r];
        h_vals[r * eff_k + 0] = 1000.0f;
        for (uint32_t i = 1u; i < eff_k; ++i) {
            h_ids[r * eff_k + i] = w5_tok(seed + r * 131u + i, 10, 60);
            h_vals[r * eff_k + i] = -1000.0f + static_cast<float>(i);
        }
    }

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_vals.data(), h_vals.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, drafts.data(), drafts.size() * sizeof(int32_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dists_ref, dists_ref.data(), dists_ref.size() * sizeof(DraftPosDist), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dists_fused, dists_fused.data(), dists_fused.size() * sizeof(DraftPosDist), err), err.c_str());
    const std::vector<uint8_t> zero(sizeof(VerifyAcceptResult), 0);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res_ref, zero.data(), zero.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res_f, zero.data(), zero.size(), err), err.c_str());

    // Unfused reference: copied slots (c-1) hold the true Branch-B distributions.
    EXTENSA_ASSERT_MSG(verify_accept_stochastic_batch_ex(
                           d_tk_ids, d_tk_vals, V, eff_k, d_dids, d_dists_ref, 1, 1, 0.9f, 1.0f,
                           seed, p.base_pos, eos, eot, d_res_ref, nullptr, err, p.tree, 0.0f, 1.2f, false),
                       err.c_str());
    // Fused: branch_b_dist_src=SRC reads slots SRC + (c - V_A); copied slots hold decoys.
    EXTENSA_ASSERT_MSG(spec_fold_verify_accept_stochastic_dev(
                           d_tk_ids, d_tk_vals, d_dists_fused, d_params, d_res_f, nullptr, nullptr, nullptr,
                           nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    VerifyAcceptResult ref{}, fused{};
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(&ref, d_res_ref, sizeof(ref), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(&fused, d_res_f, sizeof(fused), err), err.c_str());
    const kernels::VerifyAcceptResult expected = w5_host_postprocess(ref, p, drafts);
    w5_assert_res_eq(fused, expected, "branch_b_dist_src");

    // Sanity (Wave 5B review B4, unconditional): row 0 forces the B head, so the reference
    // MUST visit Branch-B (win_branch==1, accepted>=3: B head + node 7 + bonus), and the
    // decoy run (qc==0 -> a=0) MUST reject Branch-B and differ from the reference.
    auto* d_res_dec = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res_dec, zero.data(), zero.size(), err), err.c_str());
    VerifyAcceptParams p_ref = p;
    p_ref.branch_b_dist_src = 0u;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p_ref, sizeof(p_ref), err), err.c_str());
    EXTENSA_ASSERT_MSG(verify_accept_stochastic_batch_ex(
                           d_tk_ids, d_tk_vals, V, eff_k, d_dids, d_dists_fused, 1, 1, 0.9f, 1.0f,
                           seed, p.base_pos, eos, eot, d_res_dec, nullptr, err, p.tree, 0.0f, 1.2f, false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    VerifyAcceptResult dec{};
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(&dec, d_res_dec, sizeof(dec), err), err.c_str());
    EXTENSA_ASSERT_MSG(ref.win_branch == 1u && ref.accepted >= 3u,
                       "branch_b_dist_src: Branch-B not visited (expected win_branch==1, accepted>=3)");
    EXTENSA_ASSERT_MSG(dec.win_branch != ref.win_branch || dec.accepted != ref.accepted,
                       "branch_b_dist_src: decoy slots did not change the unfused result");
    std::printf("[PASS] w5_spec_fold_branch_b_dist_src (SRC=%u, B visited: ref wb=%u acc=%u, decoy wb=%u acc=%u)\n",
                SRC, ref.win_branch, ref.accepted, dec.win_branch, dec.accepted);
}

// ---------------------------------------------------------------------------
// GDN FP16 / FP16-inline / conv-hist + PLE commit: dev kernel vs unfused kernel (bit-exact).
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_gdn_ple_commit_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    const uint32_t num_layers = 2u;
    const uint32_t h_k = 2u, h_v = 4u;
    const uint32_t key_dim = h_k * 128u;             // 256
    const uint32_t qkv_stride = 2u * key_dim + h_v * 128u;  // 1024
    const uint32_t max_window = 8u;
    const uint32_t state_stride_halves = h_v * 128u * 128u;
    const uint32_t channels = qkv_stride;

    auto* d_state_ref = static_cast<uint16_t*>(arena.alloc(num_layers * state_stride_halves * 2u, 256));
    auto* d_state_fus = static_cast<uint16_t*>(arena.alloc(num_layers * state_stride_halves * 2u, 256));
    auto* d_qkv = static_cast<float*>(arena.alloc(num_layers * max_window * qkv_stride * 4u, 256));
    auto* d_gate = static_cast<float*>(arena.alloc(num_layers * max_window * h_v * 4u, 256));
    auto* d_beta = static_cast<float*>(arena.alloc(num_layers * max_window * h_v * 4u, 256));
    auto* d_conv_in = static_cast<float*>(arena.alloc(num_layers * max_window * qkv_stride * 4u, 256));
    auto* d_conv_hist = static_cast<float*>(arena.alloc(num_layers * channels * 3u * 4u, 256));
    auto* d_conv_w = static_cast<float*>(arena.alloc(num_layers * channels * 4u * 4u, 256));
    auto* d_conv_w_ptrs = static_cast<const float**>(arena.alloc(num_layers * sizeof(float*), 256));
    auto* d_ple_norm = static_cast<float*>(arena.alloc(max_window * 8192u * 4u, 256));
    // Scratch buffers for the per-shape conv-hist / PLE comparisons (allocated once, reused).
    auto* d_hist_ref = static_cast<float*>(arena.alloc(num_layers * channels * 3u * 4u, 256));
    auto* d_hist_fus = static_cast<float*>(arena.alloc(num_layers * channels * 3u * 4u, 256));
    auto* d_ple_c_ref = static_cast<float*>(arena.alloc(8192u * 9u * 4u, 256));
    auto* d_ple_c_fus = static_cast<float*>(arena.alloc(8192u * 9u * 4u, 256));
    auto* d_res = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
    auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));

    // Deterministic inputs.
    std::vector<uint16_t> h_state(num_layers * state_stride_halves);
    for (size_t i = 0; i < h_state.size(); ++i) h_state[i] = static_cast<uint16_t>(w5_hash32(i * 3u + 11u));
    std::vector<float> h_qkv(num_layers * max_window * qkv_stride);
    w5_fill_f32(h_qkv, 0x1111);
    std::vector<float> h_gate(num_layers * max_window * h_v);
    w5_fill_f32(h_gate, 0x2222);
    std::vector<float> h_beta(num_layers * max_window * h_v);
    w5_fill_f32(h_beta, 0x3333);
    std::vector<float> h_conv_in(num_layers * max_window * qkv_stride);
    w5_fill_f32(h_conv_in, 0x4444);
    std::vector<float> h_conv_hist(num_layers * channels * 3u);
    w5_fill_f32(h_conv_hist, 0x5555);
    std::vector<float> h_conv_w(num_layers * channels * 4u);
    w5_fill_f32(h_conv_w, 0x6666);
    std::vector<float> h_ple_hist(8192u * 9u);
    w5_fill_f32(h_ple_hist, 0x7777);
    std::vector<float> h_ple_norm(max_window * 8192u);
    w5_fill_f32(h_ple_norm, 0x8888);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_in, h_conv_in.data(), h_conv_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_hist, h_conv_hist.data(), h_conv_hist.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_norm, h_ple_norm.data(), h_ple_norm.size() * 4u, err), err.c_str());
    // conv_w_ptrs[g] = d_conv_w + g * channels * 4.
    {
        std::vector<const float*> h_ptrs(num_layers);
        for (uint32_t g = 0; g < num_layers; ++g) h_ptrs[g] = d_conv_w + g * channels * 4u;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(float*), err), err.c_str());
    }

    auto set_res_params = [&](uint32_t accepted, uint32_t win_branch, uint64_t path_packed, uint32_t V_A,
                              TreeSpecDesc tree) {
        VerifyAcceptResult r{};
        r.accepted = accepted;
        r.win_branch = win_branch;
        r.win_path_packed = path_packed;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, &r, sizeof(r), err), err.c_str());
        VerifyAcceptParams p{};
        p.V_A = V_A;
        p.tree = tree;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());
    };

    auto compare_u16 = [&](const char* name, size_t n) {
        std::vector<uint16_t> a(n), b(n);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a.data(), d_state_ref, n * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b.data(), d_state_fus, n * 2u, err), err.c_str());
        for (size_t i = 0; i < n; ++i) EXTENSA_ASSERT_MSG(a[i] == b[i], name);
    };
    auto compare_f32 = [&](const char* name, const float* da, const float* db, size_t n) {
        std::vector<float> a(n), b(n);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a.data(), da, n * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b.data(), db, n * 4u, err), err.c_str());
        for (size_t i = 0; i < n; ++i) EXTENSA_ASSERT_MSG(a[i] == b[i], name);
    };

    // Commit shapes: linear, Branch-B (branch_b_start=V_A), tree (byte-packed path), and a
    // clamped tree win (win_branch=1, path repacks to 0 after the max_accept clamp): the fused
    // sf_branch_b_start must mirror the host (!tree.has_branch() && ...) and yield 0 in tree
    // mode, never V_A.
    struct Shape { const char* name; uint32_t accepted; uint32_t wb; uint64_t path; uint32_t V_A; TreeSpecDesc tree; };
    const uint64_t tree_path = 0x00010200ull;  // bytes [0,2,1] (non-contiguous)
    const Shape shapes[] = {
        {"linear", 5, 0, 0ull, 0, TreeSpecDesc::make_linear(1)},
        {"branch_b", 4, 1, 0ull, 5, TreeSpecDesc::make_linear(1)},
        {"tree", 3, 1, tree_path, 0, TreeSpecDesc::make_linear(1)},
        {"tree_clamped_b0", 2, 1, 0ull, 5, TreeSpecDesc::make_template(2, 8)},
    };

    for (const auto& sh : shapes) {
        set_res_params(sh.accepted, sh.wb, sh.path, sh.V_A, sh.tree);
        const uint64_t nib_path = TreeSpecDesc::pack_path_nibbles(sh.path, sh.accepted);
        // Host branch_b_start formula (engine_decode_spec.cpp L1327).
        const uint32_t ref_bbs =
            (!sh.tree.has_branch() && sh.wb == 1u && sh.accepted > 1u) ? sh.V_A : 0u;

        // --- GDN FP16 (non-inline) ---
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_state_ref, h_state.data(), h_state.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_state_fus, h_state.data(), h_state.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(gdn_commit_all_layers_f16(
                               d_state_ref, state_stride_halves, d_qkv, d_gate, d_beta, num_layers,
                               max_window, sh.accepted, qkv_stride, key_dim, h_k, h_v, nullptr, err,
                               ref_bbs, sh.path),
                           err.c_str());
        EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_all_layers_f16_dev(
                               d_state_fus, state_stride_halves, d_qkv, d_gate, d_beta, num_layers,
                               max_window, qkv_stride, key_dim, h_k, h_v, d_res, d_params, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        compare_u16(sh.name, num_layers * state_stride_halves);

        // --- GDN FP16 inline-conv ---
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_state_ref, h_state.data(), h_state.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_state_fus, h_state.data(), h_state.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(gdn_commit_all_layers_f16_inline(
                               d_state_ref, state_stride_halves, d_conv_in, d_conv_hist, channels * 3u,
                               d_conv_w_ptrs, d_gate, d_beta, num_layers, max_window, sh.accepted,
                               qkv_stride, key_dim, h_k, h_v, 1e-6f, nullptr, err,
                               ref_bbs, nib_path),
                           err.c_str());
        EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_all_layers_f16_inline_dev(
                               d_state_fus, state_stride_halves, d_conv_in, d_conv_hist, channels * 3u,
                               d_conv_w_ptrs, d_gate, d_beta, num_layers, max_window, qkv_stride, key_dim,
                               h_k, h_v, 1e-6f, d_res, d_params, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        compare_u16(sh.name, num_layers * state_stride_halves);

        // --- GDN conv-hist roll ---
        {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_conv_hist.data(), h_conv_hist.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_fus, h_conv_hist.data(), h_conv_hist.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(gdn_commit_conv_hist_all_layers(
                                   d_hist_ref, channels * 3u, d_conv_in, num_layers, max_window, sh.accepted,
                                   channels, nullptr, err,
                                   ref_bbs, sh.path),
                               err.c_str());
            EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_conv_hist_all_layers_dev(
                                   d_hist_fus, channels * 3u, d_conv_in, num_layers, max_window, channels,
                                   d_res, d_params, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            compare_f32(sh.name, d_hist_ref, d_hist_fus, num_layers * channels * 3u);
        }

        // --- PLE hist window commit ---
        {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_c_ref, h_ple_hist.data(), h_ple_hist.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_c_fus, h_ple_hist.data(), h_ple_hist.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(ple_commit_hist_window(
                                   d_ple_c_ref, d_ple_norm, sh.accepted, 8192u, nullptr, err,
                                   ref_bbs, sh.path),
                               err.c_str());
            EXTENSA_ASSERT_MSG(spec_fold_ple_commit_hist_window_dev(
                                   d_ple_c_fus, d_ple_norm, 8192u, d_res, d_params, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            compare_f32(sh.name, d_ple_c_ref, d_ple_c_fus, 8192u * 9u);
        }
        std::printf("[PASS] w5_gdn_ple_commit %s (accepted=%u wb=%u path=%llu)\n", sh.name, sh.accepted,
                    sh.wb, static_cast<unsigned long long>(sh.path));
    }
}

// ---------------------------------------------------------------------------
// QSA indexer tail restore + compact/append replay parity.
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_qsa_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    // ---- Restore parity ----
    {
        const uint64_t total_bytes = 10u * 3u * 128u * 4u;  // 10 layers x 3x128 floats
        const uint64_t snap_stride = (total_bytes + 255ull) & ~255ull;
        const uint32_t n_snaps = 8u;
        auto* d_tail = static_cast<float*>(arena.alloc(total_bytes, 256));
        std::vector<uint8_t> h_snap(n_snaps * snap_stride);
        for (uint32_t s = 0; s < n_snaps; ++s) {
            for (uint64_t b = 0; b < total_bytes; ++b) {
                // Non-overlapping per-snapshot fill so the correct snapshot is distinguishable.
                h_snap[s * snap_stride + b] =
                    static_cast<uint8_t>(w5_hash32((static_cast<uint64_t>(s) << 32) | b) & 0xFFu);
            }
        }
        auto* d_snaps = static_cast<uint8_t*>(arena.alloc(n_snaps * snap_stride, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_snaps, h_snap.data(), h_snap.size(), err), err.c_str());

        auto* d_res = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
        auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));

        struct RC { const char* name; uint32_t accepted; uint32_t wb; uint64_t path; bool tree; uint32_t V; };
        const RC cases[] = {
            {"linear_full", 8, 0, 0ull, false, 8},     // accepted==V -> no-op
            {"linear_partial", 3, 0, 0ull, false, 8},  // snap[accepted-1]
            {"branch_b", 4, 1, 0ull, false, 8},        // snap0
            {"tree", 3, 1, 0x00010200ull, true, 8},    // snap0
        };
        for (const auto& c : cases) {
            VerifyAcceptResult r{};
            r.accepted = c.accepted;
            r.win_branch = c.wb;
            r.win_path_packed = c.path;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, &r, sizeof(r), err), err.c_str());
            VerifyAcceptParams p{};
            p.V = c.V;
            p.tree = c.tree ? TreeSpecDesc::make_two_branch(5, 2) : TreeSpecDesc::make_linear(c.V);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());

            // Reference: expected snapshot source (HOST pointer into h_snap, not the device buffer).
            const uint8_t* ref_host;
            if (c.tree || c.wb != 0 || c.path != 0) {
                ref_host = h_snap.data();  // snap0
            } else {
                ref_host = (c.accepted >= c.V) ? nullptr : h_snap.data() + (c.accepted - 1u) * snap_stride;
            }
            // Fill tail with a known sentinel, run dev kernel, then compare to reference.
            std::vector<uint8_t> sentinel(total_bytes, 0xEE);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tail, sentinel.data(), total_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(spec_fold_qsa_restore_idx_tail_dev(d_tail, d_snaps, snap_stride, total_bytes,
                                                                  d_res, d_params, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint8_t> got(total_bytes);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_tail, total_bytes, err), err.c_str());
            if (ref_host == nullptr) {
                for (uint64_t b = 0; b < total_bytes; ++b) EXTENSA_ASSERT_MSG(got[b] == 0xEE, c.name);
            } else {
                for (uint64_t b = 0; b < total_bytes; ++b) EXTENSA_ASSERT_MSG(got[b] == ref_host[b], c.name);
            }
            std::printf("[PASS] w5_qsa_restore %s\n", c.name);
        }

        // Minimal 16-byte restore: single-uint4 grid path (n_u4=1) on 16B-aligned endpoints.
        {
            VerifyAcceptResult r{};
            r.accepted = 3u;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, &r, sizeof(r), err), err.c_str());
            VerifyAcceptParams p{};
            p.V = 8u;
            p.tree = TreeSpecDesc::make_linear(8);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());
            const std::vector<uint8_t> sentinel16(16, 0xCD);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tail, sentinel16.data(), 16, err), err.c_str());
            EXTENSA_ASSERT_MSG(spec_fold_qsa_restore_idx_tail_dev(d_tail, d_snaps, snap_stride, 16ull,
                                                                  d_res, d_params, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint8_t> got16(16);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got16.data(), d_tail, 16, err), err.c_str());
            for (uint32_t b = 0; b < 16u; ++b) {
                EXTENSA_ASSERT_MSG(got16[b] == h_snap[2u * snap_stride + b], "qsa_restore_min_16B");
            }
            std::printf("[PASS] w5_qsa_restore min_16B\n");
        }

        // Zero-byte restore: the launcher must return success without launching (a zero grid
        // would be an invalid launch); the tail must stay untouched.
        {
            EXTENSA_ASSERT_MSG(spec_fold_qsa_restore_idx_tail_dev(d_tail, d_snaps, snap_stride, 0ull,
                                                                  d_res, d_params, nullptr, err),
                               err.c_str());
            std::printf("[PASS] w5_qsa_restore zero_bytes_noop\n");
        }
    }

    // ---- Compact + append replay parity (single QSA layer, paged FP8 idx view) ----
    {
        const uint32_t idx_dim = 128u, n_rot = 64u, h_kv = 2u, head_dim = 256u;
        const int32_t base_pos = 10;
        const uint32_t accepted = 4u;
        const uint32_t n_move = accepted - 1u;
        const float eps = 1e-6f;
        const double rope_theta = 1e7;
        // Inline mirror of detail::qsa_rope_theta_scale_arg (not reachable from tests/):
        // (n_rot==64 && |theta-1e7|<1e-3) -> -1.0f (exact FP64 inv_freq fast path), else pow.
        const float theta_scale = (n_rot == 64u && std::fabs(rope_theta - 1e7) < 1e-3)
                                      ? -1.0f
                                      : static_cast<float>(std::pow(rope_theta, -2.0 / static_cast<double>(n_rot)));
        const int32_t rope_delta = 0;

        // Paged KV (legacy INT8) + paged FP8 idx, single layer (layer_idx 0), single page.
        auto* d_kv_page = static_cast<uint8_t*>(arena.alloc(QsaKvView::kLayerStride, 256));
        auto* d_idx_page = static_cast<uint8_t*>(arena.alloc(QsaKvView::kIdxFp8LayerStride, 256));
        std::vector<uint8_t> h_kv_page(QsaKvView::kLayerStride);
        for (size_t i = 0; i < h_kv_page.size(); ++i) h_kv_page[i] = static_cast<uint8_t>(w5_hash32(i) & 0xFFu);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_page, h_kv_page.data(), h_kv_page.size(), err), err.c_str());
        std::vector<uint8_t> h_idx_page(QsaKvView::kIdxFp8LayerStride, 0);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_page, h_idx_page.data(), h_idx_page.size(), err), err.c_str());

        // Page-pointer tables (device arrays of one pointer each).
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        auto* d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        {
            const uint8_t* kvp = d_kv_page;
            const uint8_t* idp = d_idx_page;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ptrs, &kvp, sizeof(kvp), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, &idp, sizeof(idp), err), err.c_str());
        }
        QsaKvView kv{nullptr, 0, nullptr, false, false};
        kv.pages = reinterpret_cast<uint8_t* const*>(d_kv_ptrs);
        kv.idx_pages = reinterpret_cast<uint8_t* const*>(d_idx_ptrs);
        kv.layer_idx = 0;
        kv.q4_kv = false;
        kv.idx_fp8 = true;

        // idx_tail (3x128), saved_idx_k (n_rows x 128), idx_k_ln (128).
        const uint32_t n_rows = 8u;
        auto* d_tail = static_cast<float*>(arena.alloc(3u * idx_dim * 4u, 256));
        auto* d_saved = static_cast<float*>(arena.alloc(n_rows * idx_dim * 4u, 256));
        auto* d_kln = static_cast<float*>(arena.alloc(idx_dim * 4u, 256));
        std::vector<float> h_tail(3u * idx_dim);
        w5_fill_f32(h_tail, 0x9999);
        std::vector<float> h_saved(n_rows * idx_dim);
        w5_fill_f32(h_saved, 0xAAAA);
        std::vector<float> h_kln(idx_dim);
        for (auto& x : h_kln) x = 1.0f;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tail, h_tail.data(), h_tail.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_saved, h_saved.data(), h_saved.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kln, h_kln.data(), h_kln.size() * 4u, err), err.c_str());

        // Tree with a non-contiguous winning path so compact + replay both fire.
        // parents: [0,0,1,1,3] -> node1 <- root, node2 <- 1, node3 <- 1 (depth-2 fork, slot 1
        // load mask), node4 <- 3. Winning leaf 4 has root path [0,1,3,4] (skips node 2), so
        // has_branch() is TRUE and pack_path_to(win_leaf) is non-zero: this is the only shape
        // that makes the engine's tree commit path (engine_decode_spec.cpp has_branch() branch)
        // fire. A chain like [0,0,1,2] is NOT a branch tree (parent[t]==t-1 for all t ->
        // is_linear() -> has_branch() false) and the engine would take the linear/Branch-B path.
        const uint8_t parents[5] = {0, 0, 1, 1, 3};
        const TreeSpecDesc tree = TreeSpecDesc::from_parents(5, parents, 0u);
        const uint32_t win_leaf = 4u;
        const uint64_t path_always = tree.pack_path_to_always(win_leaf);

        auto* d_res = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));
        auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));
        VerifyAcceptResult r{};
        r.accepted = accepted;
        r.win_branch = 1u;
        r.win_leaf = win_leaf;
        r.win_path_packed = tree.pack_path_to(win_leaf);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_res, &r, sizeof(r), err), err.c_str());
        VerifyAcceptParams p{};
        p.base_pos = base_pos;
        p.V = 4u;
        p.V_A = 4u;
        p.tree = tree;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_params, &p, sizeof(p), err), err.c_str());

        QsaLayerCommitDesc desc{};
        desc.kv = kv;
        desc.idx_k_ln = d_kln;
        desc.idx_tail = reinterpret_cast<uint8_t*>(d_tail);
        desc.saved_idx_k = d_saved;
        auto* d_descs = static_cast<QsaLayerCommitDesc*>(arena.alloc(sizeof(QsaLayerCommitDesc), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_descs, &desc, sizeof(desc), err), err.c_str());

        // Reference buffers (separate pages so we can compare).
        auto* d_kv_ref = static_cast<uint8_t*>(arena.alloc(QsaKvView::kLayerStride, 256));
        auto* d_idx_ref = static_cast<uint8_t*>(arena.alloc(QsaKvView::kIdxFp8LayerStride, 256));
        auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_dim * 4u, 256));
        auto* d_kv_ptrs2 = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        auto* d_idx_ptrs2 = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ref, h_kv_page.data(), h_kv_page.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ref, h_idx_page.data(), h_idx_page.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tail_ref, h_tail.data(), h_tail.size() * 4u, err), err.c_str());
        {
            const uint8_t* kvp = d_kv_ref;
            const uint8_t* idp = d_idx_ref;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ptrs2, &kvp, sizeof(kvp), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs2, &idp, sizeof(idp), err), err.c_str());
        }
        QsaKvView kv_ref = kv;
        kv_ref.pages = reinterpret_cast<uint8_t* const*>(d_kv_ptrs2);
        kv_ref.idx_pages = reinterpret_cast<uint8_t* const*>(d_idx_ptrs2);

        // Setup guard: the tree must be a real branch tree with a non-linear winning path, or
        // this block silently stops mirroring the engine's tree commit path.
        EXTENSA_ASSERT_MSG(tree.has_branch() && r.win_path_packed != 0ull && path_always != 0ull,
                           "qsa_compact_append tree setup: need has_branch() + non-zero packed paths");

        // Unfused reference mirroring engine_decode_spec.cpp's tree commit path EXACTLY:
        // compact ONLY when win_path_packed != 0 (engine_decode_spec.cpp: if (win_path_packed != 0ull)
        // qsa_compact_branch_b_kv(..., base_pos, 0u, n_move, ..., kv, win_path_packed)), then append
        // replay from saved row 0 with tree=empty + path_always (qsa_indexer_append_k_window with
        // TreeSpecDesc{}, path_always). NOTE: a linear tree (has_branch()==false) must NOT use this
        // shape: the engine replays Branch B from saved row V_A with no path instead.
        if (r.win_path_packed != 0ull) {
            EXTENSA_ASSERT_MSG(qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr, base_pos, 0u, n_move,
                                                       h_kv, head_dim, nullptr, err, kv_ref, r.win_path_packed),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(qsa_indexer_append_k_window(
                               d_saved, idx_dim, 0u, d_kln, d_tail_ref, nullptr, base_pos + 1, n_move,
                               idx_dim, n_rot, eps, rope_theta, nullptr, 0, 0, nullptr, err, kv_ref, 0u,
                               nullptr, rope_delta, nullptr, TreeSpecDesc{}, path_always, nullptr),
                           err.c_str());
        // Fused device-indirect.
        EXTENSA_ASSERT_MSG(spec_fold_qsa_compact_and_append_all_layers_dev(
                               d_descs, 1u, idx_dim, n_rot, h_kv, head_dim, eps, theta_scale,
                               rope_delta, d_res, d_params, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Compare idx_tail + idx page + KV page bit-exact.
        std::vector<float> gt(3u * idx_dim), rt(3u * idx_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(gt.data(), d_tail, gt.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rt.data(), d_tail_ref, rt.size() * 4u, err), err.c_str());
        for (size_t i = 0; i < gt.size(); ++i) EXTENSA_ASSERT_MSG(gt[i] == rt[i], "qsa_compact_append tail");
        std::vector<uint8_t> gi(QsaKvView::kIdxFp8LayerStride), ri(QsaKvView::kIdxFp8LayerStride);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(gi.data(), d_idx_page, gi.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ri.data(), d_idx_ref, ri.size(), err), err.c_str());
        for (size_t i = 0; i < gi.size(); ++i) EXTENSA_ASSERT_MSG(gi[i] == ri[i], "qsa_compact_append idx");
        std::vector<uint8_t> gk(QsaKvView::kLayerStride), rk(QsaKvView::kLayerStride);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(gk.data(), d_kv_page, gk.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rk.data(), d_kv_ref, rk.size(), err), err.c_str());
        for (size_t i = 0; i < gk.size(); ++i) EXTENSA_ASSERT_MSG(gk[i] == rk[i], "qsa_compact_append kv");
        std::printf("[PASS] w5_qsa_compact_append (tree accepted=%u n_move=%u)\n", accepted, n_move);
    }
}

// ---------------------------------------------------------------------------
// DFlash2 anchor embed re-seed parity (host memcpy vs dev kernel).
// ---------------------------------------------------------------------------
inline void test_w5_spec_fold_df2_anchor_embed_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    const uint32_t hidden = 2048u;
    const uint32_t vocab = 64u;
    auto* d_table = static_cast<uint16_t*>(arena.alloc(vocab * hidden * 2u, 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));
    auto* d_out = static_cast<uint16_t*>(arena.alloc(hidden * 2u, 256));
    std::vector<uint16_t> h_table(vocab * hidden);
    for (size_t i = 0; i < h_table.size(); ++i) {
        h_table[i] = static_cast<uint16_t>(w5_hash32(i * 7u + 13u));
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_table, h_table.data(), h_table.size() * 2u, err), err.c_str());

    struct AC { const char* name; int32_t tok; };
    const AC cases[] = {
        {"in_range", 30},
        {"neg_id_row0", -5},
        {"over_id_row0", static_cast<int32_t>(vocab) + 100},
        {"exact_last", static_cast<int32_t>(vocab) - 1},
    };
    for (const auto& c : cases) {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &c.tok, sizeof(c.tok), err), err.c_str());
        const std::vector<uint16_t> sentinel(hidden, 0xBEEF);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out, sentinel.data(), hidden * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(spec_fold_df2_load_anchor_embed_dev(d_table, d_anchor, d_out, hidden, vocab,
                                                               nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> got(hidden);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_out, hidden * 2u, err), err.c_str());
        // Negative and out-of-range IDs both map to row 0 (kernel + host-launcher contract).
        const int32_t clamped = (c.tok < 0 || static_cast<uint32_t>(c.tok) >= vocab) ? 0 : c.tok;
        for (uint32_t i = 0; i < hidden; ++i) {
            EXTENSA_ASSERT_MSG(got[i] == h_table[static_cast<size_t>(clamped) * hidden + i], c.name);
        }
        std::printf("[PASS] w5_df2_anchor_embed %s (tok=%d -> %d)\n", c.name, c.tok, clamped);
    }
}

inline void test_w5_spec_fold() {
    test_w5_spec_fold_greedy_accept_parity();
    test_w5_spec_fold_stochastic_accept_parity();
    test_w5_spec_fold_branch_b_dist_src_parity();
    test_w5_spec_fold_gdn_ple_commit_parity();
    test_w5_spec_fold_qsa_parity();
    test_w5_spec_fold_df2_anchor_embed_parity();
    std::printf("[PASS] w5_spec_fold: all device-indirect accept & state-fold parity checks passed\n");
}

}  // namespace extensa::tests
