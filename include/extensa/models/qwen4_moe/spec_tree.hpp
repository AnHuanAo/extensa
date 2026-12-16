#pragma once

#include <cmath>
#include <cstdint>
#include <string>

#ifdef __CUDACC__
#define EXTENSA_TREE_HD __host__ __device__ __forceinline__
#else
#define EXTENSA_TREE_HD inline
#endif

namespace extensa::models::qwen4_moe {

// Runtime A/B/B/A env toggles (read dynamically so harnesses/tests can flip them cleanly).
bool stoch_calib_enabled();    // EXTENSA_STOCH_CALIB (default 1): B1 0.45f fix + dual-stratum 7-warp calibration
bool stoch_kcand32_enabled();  // EXTENSA_STOCH_KCAND32 (default 0): k_cand=32 (keep 16 by default)
bool stoch_tree_enabled();     // EXTENSA_STOCH_TREE (default 0): C1 V<=8 Sequoia+SpecTr-GBV tree (fixed, ready for A/B)
bool stoch_ema_enabled();      // EXTENSA_STOCH_EMA (default = stoch_calib_enabled())

// qwengine 2.0 strictly-lossless speculative breakthroughs (default ON, toggleable for A/B/B/A gating):
bool draft_shaping_enabled();     // EXTENSA_DRAFT_SHAPING (default 1): 0.6 temp scale + 0.9 top-p on k_cand=16
float draft_shaping_scale();      // EXTENSA_DRAFT_SCALE (default 0.6)
float draft_shaping_top_p();      // EXTENSA_DRAFT_TOPP (default 0.9)
bool causal_trim_enabled();       // EXTENSA_CAUSAL_TRIM (default 0, opt-in): causal prefix-confidence verify trim
float causal_trim_tau(bool greedy);  // EXTENSA_TRIM_TAU (0.35 sampled) / EXTENSA_TRIM_TAU_GREEDY (0.25 greedy)
uint32_t causal_trim_kmin();      // EXTENSA_TRIM_KMIN (default 2 drafts -> V>=3; kmin=1 -> V>=2)

// Causal prefix-confidence verify window trim (100% lossless, zero lookahead bias):
// Verifies draft slot j only while prod_{i<j} conf[i] * conf_expected[j] >= tau,
// keeping at least kmin drafts (clamped to max_V - 1).
uint32_t compute_causal_trim_window(const float* conf,
                                    const float* conf_expected,
                                    uint32_t max_V,
                                    bool greedy,
                                    float tau_override = -1.0f,
                                    uint32_t kmin_override = 0u);

// Opt-in FLy entropy-gated relaxed speculation (EXTENSA_SPEC_RELAXED=0 / --spec-relaxed, STRICTLY OFF by default).
struct SpecRelaxedConfig {
    float tau{0.0f};
    float min_entropy{1.2f};
    bool enabled() const { return tau > 0.0f; }
};
bool parse_spec_relaxed_spec(const char* raw, SpecRelaxedConfig& out);
SpecRelaxedConfig spec_relaxed_from_env();

// B1 widened 7-warp counterfactual draft temperature multiplier grid.
inline constexpr uint32_t kStochBetaGridSize = 7u;
inline constexpr float kStochBetaGrid[kStochBetaGridSize] = {
    0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f
};

// Compact 64-byte by-value V<=8 speculative tree descriptor passed directly to CUDA kernels.
// Nodes are ordered in strict DFS topological order (node 0 = root anchor, parent[t] < t for t >= 1).
// Supports arbitrary root forks (2..7 branches) + internal depth>=2 forks using at most 2 recurrent fork slots
// (slot 0 = root node 0, slot 1 = active internal branching node e.g. A1), costing 0 B extra SMEM in FP16 GDN!
struct alignas(8) TreeSpecDesc {
    static constexpr uint32_t kMaxNodes = 8u;
    static constexpr uint32_t kNumTemplates = 6u;

    uint8_t n_nodes{1u};          // 1..8 (node 0 = root anchor)
    uint8_t root_fork_mask{0u};   // bit t=1 iff t > 1 && parent[t] == 0
    uint8_t save_slot0_mask{0u};  // bit t=1 -> save post-t recurrent state to fork slot 0
    uint8_t save_slot1_mask{0u};  // bit t=1 -> save post-t recurrent state to fork slot 1
    uint8_t load_slot0_mask{0u};  // bit t=1 -> load pre-t recurrent state from fork slot 0
    uint8_t load_slot1_mask{0u};  // bit t=1 -> load pre-t recurrent state from fork slot 1
    uint8_t det_mask{0u};         // bit t=1 -> deterministic point-mass proposal q = delta_{tok_t} (e.g. SAM)
    uint8_t flags{0u};            // bit 0: active non-linear tree, bit 1: uses slot 1 (depth>=2 fork)
    uint8_t parent[8]{};          // parent[0]=0; for t in 1..n_nodes-1, parent[t] < t
    uint8_t depth[8]{};           // depth[0]=0; depth[t] = depth[parent[t]] + 1
    uint8_t child_mask[8]{};      // bit c=1 iff c > 0 && parent[c] == u
    uint32_t anc_packed[8]{};     // nibble k (0..depth[t]) = node index at depth k along root->t path

    EXTENSA_TREE_HD uint32_t anc(uint32_t node, uint32_t d) const {
        return (anc_packed[node] >> (4u * d)) & 0xFu;
    }

    EXTENSA_TREE_HD bool is_linear() const {
        return (load_slot0_mask == 0u && load_slot1_mask == 0u);
    }

    EXTENSA_TREE_HD bool has_branch() const {
        return (n_nodes > 1u) && !is_linear();
    }

    EXTENSA_TREE_HD bool has_slot1() const {
        return (load_slot1_mask != 0u);
    }

    EXTENSA_TREE_HD bool is_det(uint32_t node) const {
        return ((det_mask >> node) & 1u) != 0u;
    }

    // Pack root->leaf physical node indices into bytes 0..depth[leaf] of a uint64_t.
    // Returns 0 if the path is strictly contiguous [0, 1, ..., depth[leaf]] (no compaction needed).
    EXTENSA_TREE_HD uint64_t pack_path_to(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        bool linear_prefix = true;
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            const uint32_t r = anc(leaf, k);
            if (r != k) linear_prefix = false;
            packed |= (static_cast<uint64_t>(r & 0xFFu) << (8u * k));
        }
        return linear_prefix ? 0ull : packed;
    }

    EXTENSA_TREE_HD uint64_t pack_path_to_always(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            packed |= (static_cast<uint64_t>(anc(leaf, k) & 0xFFu) << (8u * k));
        }
        return packed;
    }

    // Convert byte-packed root->leaf path (8 bits/node) to 4-bit nibble packing required by
    // ops_gdn.cu's gdn_commit_all_layers[_f16]_inline kernels (node indices 0..15).
    EXTENSA_TREE_HD static uint64_t pack_path_nibbles(uint64_t byte_packed, uint32_t count) {
        if (byte_packed == 0ull || count == 0u) return 0ull;
        const uint32_t lim = (count > 8u) ? 8u : count;
        uint64_t nib = 0ull;
        for (uint32_t k = 0u; k < lim; ++k) {
            const uint64_t r = (byte_packed >> (8u * k)) & 0xFull;
            nib |= (r << (4u * k));
        }
        return nib;
    }

    // Build a valid TreeSpecDesc from topological parent array `parents[0..n-1]` (parent[0]=0, parent[t] < t).
    // Automatically computes depth, child_mask, anc_packed, root_fork_mask, and 2-slot DFS save/load masks!
    EXTENSA_TREE_HD static TreeSpecDesc from_parents(uint32_t n, const uint8_t* parents, uint8_t det_m = 0u) {
        TreeSpecDesc d{};
        if (n < 1u) n = 1u;
        if (n > kMaxNodes) n = kMaxNodes;
        d.n_nodes = static_cast<uint8_t>(n);
        d.det_mask = static_cast<uint8_t>(det_m & ((1u << n) - 1u) & ~1u);
        d.parent[0] = 0u;
        d.depth[0] = 0u;
        d.anc_packed[0] = 0u;

        // Pass 1: parent, depth, child_mask, anc_packed, root_fork_mask
        uint8_t child_cnt[8]{};
        for (uint32_t t = 1u; t < n; ++t) {
            uint8_t p = parents[t];
            if (p >= t) p = 0u;
            d.parent[t] = p;
            const uint8_t dep = static_cast<uint8_t>(d.depth[p] + 1u);
            d.depth[t] = dep;
            d.child_mask[p] |= static_cast<uint8_t>(1u << t);
            ++child_cnt[p];
            d.anc_packed[t] = d.anc_packed[p] | (static_cast<uint32_t>(t) << (4u * dep));
            if (p == 0u && t > 1u) {
                d.root_fork_mask |= static_cast<uint8_t>(1u << t);
            }
        }

        // Pass 2: assign 2 recurrent fork slots (slot 0 = node 0, slot 1 = reusable internal fork node p > 0)
        // Whenever t >= 1 has parent[t] != t - 1, we must restore state from parent[t]'s saved fork slot.
        bool any_branch = false;
        bool any_slot1 = false;
        for (uint32_t t = 1u; t < n; ++t) {
            const uint8_t p = d.parent[t];
            if (p != static_cast<uint8_t>(t - 1u)) {
                any_branch = true;
                if (p == 0u) {
                    d.save_slot0_mask |= 1u;  // save after t=0
                    d.load_slot0_mask |= static_cast<uint8_t>(1u << t);
                } else {
                    d.save_slot1_mask |= static_cast<uint8_t>(1u << p);
                    d.load_slot1_mask |= static_cast<uint8_t>(1u << t);
                    any_slot1 = true;
                }
            }
        }
        d.flags = static_cast<uint8_t>((any_branch ? 1u : 0u) | (any_slot1 ? 2u : 0u));
        return d;
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_linear(uint32_t n) {
        uint8_t p[8] = {0, 0, 1, 2, 3, 4, 5, 6};
        return from_parents(n, p, 0u);
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_two_branch(uint32_t V_A, uint32_t V_B) {
        if (V_A < 1u) V_A = 1u;
        if (V_A + V_B > kMaxNodes) {
            if (V_A >= kMaxNodes) { V_A = kMaxNodes; V_B = 0u; }
            else { V_B = kMaxNodes - V_A; }
        }
        uint8_t p[8]{};
        for (uint32_t i = 1u; i < V_A; ++i) p[i] = static_cast<uint8_t>(i - 1u);
        for (uint32_t j = 0u; j < V_B; ++j) {
            p[V_A + j] = (j == 0u) ? 0u : static_cast<uint8_t>(V_A + j - 1u);
        }
        return from_parents(V_A + V_B, p, 0u);
    }

    // 6 Pareto V<=8 templates (all in strict DFS order, requiring <= 2 recurrent fork slots):
    //   0: Deep Linear                 [A1-A2-A3-A4-A5-A6-A7]                  (H0 < 0.7)
    //   1: Asymmetric 2-Branch         [A1-A2-A3-A4-A5 | B1-B2]                (moderate H0)
    //   2: 2-Branch + Depth-2 Fork     [A1->{A2-A3-A4, A2'} | B1-B2]           (strong A1, uncertain A2 + B backup)
    //   3: 3-Branch + Depth-2 Fork     [A1->{A2-A3, A2'} | B1-B2 | C1]         (high H0 sweet spot)
    //   4: 3-Branch Balanced           [A1-A2-A3 | B1-B2 | C1-C2]              (3 competitive branches)
    //   5: 4-Branch Wide + Depth-2     [A1->{A2, A2'} | B1-B2 | C1 | D1]       (very high H0 >= 1.6)
    EXTENSA_TREE_HD static TreeSpecDesc make_template(uint32_t tpl_id, uint32_t max_nodes = 8u) {
        if (max_nodes < 1u) max_nodes = 1u;
        if (max_nodes > kMaxNodes) max_nodes = kMaxNodes;
        static constexpr uint8_t kTemplates[kNumTemplates][8] = {
            {0, 0, 1, 2, 3, 4, 5, 6},  // T0: linear A1..A7
            {0, 0, 1, 2, 3, 4, 0, 6},  // T1: A1..A5, B1..B2
            {0, 0, 1, 2, 3, 1, 0, 6},  // T2: A1->{A2..A4, A2'}, B1..B2
            {0, 0, 1, 2, 1, 0, 5, 0},  // T3: A1->{A2..A3, A2'}, B1..B2, C1
            {0, 0, 1, 2, 0, 4, 0, 6},  // T4: A1..A3, B1..B2, C1..C2
            {0, 0, 1, 1, 0, 4, 0, 0},  // T5: A1->{A2, A2'}, B1..B2, C1, D1
        };
        const uint32_t id = (tpl_id < kNumTemplates) ? tpl_id : 0u;
        return from_parents(max_nodes, kTemplates[id], 0u);
    }
};
static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be exactly 64 bytes");

// Configuration uploaded once per draft round alongside DraftStochParams so the GPU selector kernel
// runs the MoE-aware 6-template topology DP using live round-0 entropy H_0 + live SpecCostModel costs,
// optionally attaches deterministic Hybrid SAM Branch B and lossless ReAnchor mixture proposals!
struct alignas(16) DraftTreeConfig {
    uint32_t max_nodes{8u};          // upper bound on V (<= 8, clamped by max_V, max_new_tokens, rem_ctx)
    uint32_t tree_enabled{1u};       // EXTENSA_STOCH_TREE (0 -> linear / legacy 2-branch only)
    uint32_t kcand32_enabled{1u};    // EXTENSA_STOCH_KCAND32
    uint32_t sam_alt_len{0u};        // 0..3 tokens of Hybrid SAM Branch B continuation
    int32_t sam_alt_ids[3]{-1, -1, -1};
    int32_t reanchor_tok{-1};        // previous round's first rejected draft token (for 1-tok shift match)
    float draft_overhead_ms{2.8f};
    float verify_fixed_ms{14.0f};
    float verify_var_unit_ms{2.2f};
    float sibling_discount{0.72f};   // CPU MoE miss sharing discount for sibling nodes sharing same parent prefix
    float sigma[8]{0.70f, 0.65f, 0.60f, 0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    uint32_t reanchor_count{0u};     // 0..8 top probs of previous round's rejected row (EXTENSA_DFLASH_REANCHOR=1)
    float reanchor_lambda{0.35f};    // lossless mixture weight lambda in q' = (1-lambda)*q_df2 + lambda*p_rej
    uint32_t min_nodes{3u};          // minimum verify window V
    uint32_t pad0{0u};
    int32_t reanchor_top_ids[8]{};
    float reanchor_top_probs[8]{};
};

// MoE-aware 6-template Pareto topology DP (identical on GPU and CPU!).
// Evaluates the 6 Pareto topologies (and trimmed V = min_nodes..max_nodes prefixes when MoE miss cost is high)
// using live H_0, top-4 nominal root probabilities, calibrated per-depth sigma[], and sibling-sharing MoE cost.
EXTENSA_TREE_HD TreeSpecDesc select_optimal_tree_topology(const DraftTreeConfig& cfg,
                                                          float H0,
                                                          const float* root_top_probs,
                                                          uint32_t root_top_cnt,
                                                          uint32_t max_nodes_override = 0u) {
    const uint32_t raw_max = (max_nodes_override > 0u && max_nodes_override < cfg.max_nodes)
                                 ? max_nodes_override
                                 : cfg.max_nodes;
    const uint32_t max_n = (raw_max > TreeSpecDesc::kMaxNodes)
                               ? TreeSpecDesc::kMaxNodes
                               : ((raw_max < 2u) ? 2u : raw_max);
    const uint32_t min_n = (cfg.min_nodes < 2u) ? 2u : ((cfg.min_nodes > max_n) ? max_n : cfg.min_nodes);
    if (!cfg.tree_enabled || max_n <= 2u) {
        return TreeSpecDesc::make_linear(max_n);
    }

    // Calibrated root acceptance probability alpha_0 and sibling marginal capture estimates
    const float alpha_h0 = fminf(0.98f, fmaxf(0.22f, 1.0f - 0.16f * H0));
    const float a0_base = fminf(0.98f, fmaxf(0.20f, 0.55f * alpha_h0 + 0.45f * cfg.sigma[0]));

    // Root top-k nominal probabilities (sorted descending) guide how much probability mass siblings capture!
    float rp[4] = {0.50f, 0.20f, 0.10f, 0.06f};
    if (root_top_probs != nullptr && root_top_cnt > 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            rp[i] = (i < root_top_cnt) ? fmaxf(0.0f, root_top_probs[i]) : 0.0f;
        }
    } else {
        // Fallback entropy-derived geometric mass decay
        rp[0] = fminf(0.95f, fmaxf(0.20f, expf(-0.45f * H0)));
        const float rem = 1.0f - rp[0];
        rp[1] = rem * 0.45f;
        rp[2] = rem * 0.25f;
        rp[3] = rem * 0.15f;
    }

    // Realistic marginal capture probability for the j-th root sibling under without-replacement Sequoia:
    // Sibling j >= 1 only fires on the rejected residual (1 - a0_base), capturing a conditional fraction
    // proportional to rp[j] / (1 - sum_{k<j} rp[k]) (never double-counting mass already accepted).
    float root_sib_cap[4]{};
    root_sib_cap[0] = a0_base;
    float rem_mass = fmaxf(0.0f, 0.96f - root_sib_cap[0]);
    float cum_rp = rp[0];
    for (uint32_t j = 1u; j < 4u; ++j) {
        const float denom = fmaxf(0.15f, 1.0f - cum_rp);
        const float frac = fminf(0.65f, (rp[j] / denom) * (1.0f + 0.15f * H0));
        const float cap = rem_mass * frac;
        root_sib_cap[j] = fminf(rem_mass, cap);
        rem_mass = fmaxf(0.0f, rem_mass - root_sib_cap[j]);
        cum_rp = fminf(0.99f, cum_rp + rp[j]);
    }

    // Depth-d continuation acceptance probability (first child) and depth-2 sibling capture
    float cont_p[8]{};
    for (uint32_t d = 0u; d < 8u; ++d) {
        const float s = (d < 8u) ? cfg.sigma[d] : 0.40f;
        cont_p[d] = fminf(0.95f, fmaxf(0.15f, s));
    }
    const float d2_fork_gain = fminf(0.35f, fmaxf(0.03f, (1.0f - cont_p[1]) * (0.20f + 0.10f * H0)));

    const float fixed_ov = fmaxf(0.1f, cfg.draft_overhead_ms + cfg.verify_fixed_ms);
    const float var_unit = fmaxf(0.0f, cfg.verify_var_unit_ms);
    // Conservative sibling discount (siblings share prefix context but still route distinct tokens through MoE)
    const float sib_disc = fminf(1.0f, fmaxf(0.85f, cfg.sibling_discount));

    auto eval_tree = [&](const TreeSpecDesc& t) -> float {
        float reach[8]{};
        reach[0] = 1.0f;
        uint8_t sib_rank_seen[8]{};
        float exp_tok = 1.0f;
        float w_eff = 1.0f;
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            const uint32_t p = t.parent[v];
            const uint32_t dep = t.depth[v];
            const uint32_t rank = sib_rank_seen[p]++;
            float edge_p = 0.0f;
            if (p == 0u) {
                edge_p = (rank < 4u) ? root_sib_cap[rank] : (rem_mass * 0.20f);
            } else if (rank == 0u) {
                const float branch_disc = (t.anc(v, 1u) == 1u) ? 1.0f : 0.85f;
                edge_p = cont_p[(dep - 1u) < 8u ? (dep - 1u) : 7u] * branch_disc;
            } else {
                edge_p = d2_fork_gain;
            }
            reach[v] = reach[p] * edge_p;
            exp_tok += reach[v];
            w_eff += (rank == 0u) ? 1.0f : sib_disc;
        }
        const float gpu_lin = 0.015f * cfg.verify_fixed_ms * static_cast<float>(t.n_nodes > 2u ? (t.n_nodes - 2u) : 0u);
        const float cpu_var = var_unit * powf(w_eff, 0.75f);
        const float step_ms = fmaxf(0.1f, fixed_ov + gpu_lin + cpu_var);
        return exp_tok / step_ms;
    };

    TreeSpecDesc best = TreeSpecDesc::make_linear(min_n);
    float best_rate = eval_tree(best);

    // 1. Evaluate trimmed linear windows V = min_n..max_n (ensures low-H0 & high-CPU-miss regimes never bloat V)
    for (uint32_t n = min_n; n <= max_n; ++n) {
        const TreeSpecDesc cand = TreeSpecDesc::make_linear(n);
        const float r = eval_tree(cand);
        if (r > best_rate) {
            best_rate = r;
            best = cand;
        }
    }

    // 2. Only consider multi-branch topologies on genuinely uncertain root steps (H0 >= 1.15 && top-1 < 0.62)
    //    so confident steps never sacrifice deep A4..A7 chain acceptance for redundant root siblings!
    if (H0 >= 1.15f && rp[0] < 0.62f && max_n >= 4u) {
        const uint32_t v_lo = (min_n > 4u) ? min_n : 4u;
        for (uint32_t n = v_lo; n <= max_n; ++n) {
            for (uint32_t tpl = 1u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
                const TreeSpecDesc cand = TreeSpecDesc::make_template(tpl, n);
                const float r = eval_tree(cand);
                if (r > best_rate) {
                    best_rate = r;
                    best = cand;
                }
            }
        }
    }
    return best;
}

// Host-side reference implementation of exact Sequoia + SpecTr-GBV Traversal Verification on any V<=8 tree
// (used by unit tests for GPU parity cross-checking & 50,000+ draw Monte-Carlo joint TVD verification).
struct TreeVerifyHostResult {
    uint32_t matched_drafts{0u};
    uint32_t accepted{1u};
    uint32_t win_leaf{0u};
    uint64_t win_path_packed{0ull};
    int32_t win_tokens[8]{};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0u};
};

struct DraftPosDist;  // forward decl from dflash2.hpp

TreeVerifyHostResult verify_tree_spectr_gbv_host(const TreeSpecDesc& tree,
                                                 const int32_t* node_toks,
                                                 const int32_t* target_ids,
                                                 const float* target_probs,
                                                 const uint32_t* target_cnts,
                                                 uint32_t target_stride,
                                                 const DraftPosDist* draft_dists,
                                                 bool use_block_verify,
                                                 uint64_t seed,
                                                 int32_t base_pos,
                                                 int32_t eos_id,
                                                 int32_t eot_id);

namespace kernels {
struct VerifyAcceptResult;

// Extended GPU speculative verify entry point supporting opt-in FLy entropy-gated relaxed speculation
// (both greedy and sampled; spec_relaxed_tau == 0.0f is bit-identical to lossless verify_accept_stochastic_batch).
bool verify_accept_stochastic_batch_ex(const int32_t* tk_ids_dev,
                                       const float* tk_vals_dev,
                                       uint32_t V,
                                       uint32_t eff_k,
                                       const int32_t* draft_ids_dev,
                                       const DraftPosDist* draft_dists_dev,
                                       bool has_stoch_draft,
                                       bool use_block_verify,
                                       float temperature,
                                       float top_p,
                                       uint64_t seed,
                                       int32_t base_pos,
                                       int32_t eos_id,
                                       int32_t eot_id,
                                       VerifyAcceptResult* out_res_dev,
                                       void* stream,
                                       std::string& err,
                                       TreeSpecDesc tree = {},
                                       float spec_relaxed_tau = 0.0f,
                                       float spec_relaxed_entropy = 1.2f,
                                       bool greedy_relaxed = false);
}  // namespace kernels

}  // namespace extensa::models::qwen4_moe
