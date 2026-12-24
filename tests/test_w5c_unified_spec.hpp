#pragma once

// Wave 5C CPU-only tests: unified spec graph (EXTENSA_UNIFIED_SPEC_GRAPH) eligibility decision
// + VerifyAcceptParams fill. Both are pure host logic added by Wave 5C; the GPU-gated end-to-end
// parity run is performed by the supervisor. Registered in tests/test_main.cpp next to the other
// w5 tests (runs under --cpu-only).

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/w5_fusions.hpp"

#include <cstdio>

namespace extensa::tests {

using namespace extensa::models::qwen4_moe;

namespace {

// Baseline: every eligibility condition satisfied -> eligible.
UnifiedSpecGraphInputs w5c_base_inputs() {
    UnifiedSpecGraphInputs in{};
    in.all_vram_large_blackwell = true;
    in.drafter_active = true;
    in.constrained = false;
    in.host_rep_pen = false;
    in.greedy_relaxed = false;
    in.gpu_accept_ready = true;
    in.stoch_dists_ready = true;
    in.gdn_fp16_state = true;
    in.greedy_reanchor_conflict = false;
    in.eff_k = 40u;
    in.V = 8u;
    return in;
}

}  // namespace

inline void test_w5c_unified_spec_cpu() {
    // Baseline eligibility.
    EXTENSA_ASSERT(unified_spec_graph_eligible(w5c_base_inputs()));

    // One flip per eligibility condition -> ineligible (mirrors the per-condition comments in
    // unified_spec_graph_eligible()).
    {
        auto in = w5c_base_inputs();
        in.all_vram_large_blackwell = false;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.drafter_active = false;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.constrained = true;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.host_rep_pen = true;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.greedy_relaxed = true;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.gpu_accept_ready = false;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.stoch_dists_ready = false;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.gdn_fp16_state = false;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.greedy_reanchor_conflict = true;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.dynamic_rope = true;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.eff_k = 0u;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    EXTENSA_ASSERT(unified_spec_qsa_theta_scale(1e7, 64u) == -1.0f);
    EXTENSA_ASSERT(unified_spec_qsa_theta_scale(16.0, 4u) == 0.25f);
    // eff_k <= 64 boundary.
    {
        auto in = w5c_base_inputs();
        in.eff_k = 64u;
        EXTENSA_ASSERT(unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.eff_k = 65u;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    // V <= 16 boundary (VerifyAcceptParams.verify_ids holds exactly 16 rows).
    {
        auto in = w5c_base_inputs();
        in.V = 16u;
        EXTENSA_ASSERT(unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.V = 17u;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }
    {
        auto in = w5c_base_inputs();
        in.V = 0u;
        EXTENSA_ASSERT(!unified_spec_graph_eligible(in));
    }

    // Params fill: field-for-field mirror of the scalars the legacy stochastic path passes to
    // verify_accept_stochastic_batch_ex.
    kernels::VerifyAcceptParams p{};
    const int32_t vids[16] = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115};
    const TreeSpecDesc tree = TreeSpecDesc::make_two_branch(6u, 2u);
    unified_spec_fill_params(p, /*seed=*/0xDEADBEEFCAFEull, /*base_pos=*/4096, /*V=*/8, /*V_A=*/6, /*V_B=*/2,
                             /*eff_k=*/40, /*max_accept=*/7, /*branch_split=*/6, /*has_stoch_draft=*/true,
                             /*use_block_verify=*/true, /*temperature=*/0.7f, /*top_p=*/0.9f,
                             /*tau=*/0.25f, /*entropy=*/1.2f, /*eos_id=*/555, /*eot_id=*/556,
                             /*stop_tool_close_id=*/-1, vids, tree);
    EXTENSA_ASSERT(p.seed == 0xDEADBEEFCAFEull);
    EXTENSA_ASSERT(p.base_pos == 4096);
    EXTENSA_ASSERT(p.V == 8u && p.V_A == 6u && p.V_B == 2u);
    EXTENSA_ASSERT(p.eff_k == 40u);
    EXTENSA_ASSERT(p.max_accept == 7u);
    EXTENSA_ASSERT(p.branch_split == 6u);
    EXTENSA_ASSERT(p.has_stoch_draft == 1u);
    EXTENSA_ASSERT(p.use_block_verify == 1u);
    EXTENSA_ASSERT(p.greedy_relaxed == 0u);  // eligibility excludes the relaxed path
    EXTENSA_ASSERT(p.branch_b_dist_src == 0u);
    EXTENSA_ASSERT(p.temperature == 0.7f && p.top_p == 0.9f);
    EXTENSA_ASSERT(p.spec_relaxed_tau == 0.25f && p.spec_relaxed_entropy == 1.2f);
    EXTENSA_ASSERT(p.eos_id == 555 && p.eot_id == 556 && p.stop_tool_close_id == -1);
    EXTENSA_ASSERT(p.flags == 1u);  // also publish DFlashCommitMeta + anchor pos + stoch base_pos
    for (int i = 0; i < 16; ++i) EXTENSA_ASSERT(p.verify_ids[i] == vids[i]);
    EXTENSA_ASSERT(p.tree.has_branch());
    EXTENSA_ASSERT(p.tree.n_nodes == tree.n_nodes);
    EXTENSA_ASSERT(p.tree.det_mask == tree.det_mask);

    // Greedy fill: no block verify, no stochastic draft, temperature 0, linear tree.
    unified_spec_fill_params(p, /*seed=*/7ull, /*base_pos=*/10, /*V=*/3, /*V_A=*/3, /*V_B=*/0,
                             /*eff_k=*/64, /*max_accept=*/4, /*branch_split=*/0, /*has_stoch_draft=*/false,
                             /*use_block_verify=*/false, /*temperature=*/0.0f, /*top_p=*/1.0f,
                             /*tau=*/0.0f, /*entropy=*/1.2f, /*eos_id=*/555, /*eot_id=*/556,
                             /*stop_tool_close_id=*/-1, vids, TreeSpecDesc{});
    EXTENSA_ASSERT(p.V == 3u && p.V_A == 3u && p.V_B == 0u);
    EXTENSA_ASSERT(p.has_stoch_draft == 0u && p.use_block_verify == 0u);
    EXTENSA_ASSERT(p.temperature == 0.0f && p.top_p == 1.0f);
    EXTENSA_ASSERT(p.max_accept == 4u && p.branch_split == 0u);
    EXTENSA_ASSERT(!p.tree.has_branch());
    EXTENSA_ASSERT(p.flags == 1u);

    std::printf("test_w5c_unified_spec_cpu: OK\n");
}

}  // namespace extensa::tests