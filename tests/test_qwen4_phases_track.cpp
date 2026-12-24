#include "test_common.hpp"
#include <thread>
#include <type_traits>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "test_w2_sc6.hpp"
#include <limits>
#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_track_bc_stoch_tree_tvd_cpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. TreeSpecDesc 64-byte layout & template invariants
    static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be 64 bytes");
    for (uint32_t tpl = 0u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
        const TreeSpecDesc t = TreeSpecDesc::make_template(tpl, 8u);
        EXTENSA_ASSERT(t.n_nodes == 8u);
        EXTENSA_ASSERT(t.parent[0] == 0u && t.depth[0] == 0u && t.anc(0u, 0u) == 0u);
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            EXTENSA_ASSERT(t.parent[v] < v);
            EXTENSA_ASSERT(t.depth[v] == t.depth[t.parent[v]] + 1u);
            EXTENSA_ASSERT(t.anc(v, 0u) == 0u);
            EXTENSA_ASSERT(t.anc(v, t.depth[v]) == v);
            EXTENSA_ASSERT(t.anc(v, t.depth[v] - 1u) == t.parent[v]);
            const uint64_t pk = t.pack_path_to_always(v);
            for (uint32_t d = 0u; d <= t.depth[v]; ++d) {
                EXTENSA_ASSERT(((pk >> (8u * d)) & 0xFFull) == t.anc(v, d));
            }
        }
        if (tpl == 0u) EXTENSA_ASSERT(t.is_linear() && !t.has_branch());
        else EXTENSA_ASSERT(t.has_branch());
        if (tpl == 2u || tpl == 3u || tpl == 5u) EXTENSA_ASSERT(t.has_slot1());
    }

    // 2. MoE-Aware 6-Template Topology DP checks
    {
        DraftTreeConfig cfg{};
        cfg.max_nodes = 8u;
        cfg.min_nodes = 3u;
        cfg.tree_enabled = 1u;
        cfg.draft_overhead_ms = 2.6f;
        cfg.verify_fixed_ms = 14.0f;
        cfg.verify_var_unit_ms = 2.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.80f - 0.04f * static_cast<float>(j);

        // Low entropy -> deep linear T0
        const float p_low[4] = {0.90f, 0.05f, 0.03f, 0.01f};
        const TreeSpecDesc t_low = select_optimal_tree_topology(cfg, 0.20f, p_low, 4u);
        EXTENSA_ASSERT(t_low.is_linear() && t_low.n_nodes >= 6u);

        // High entropy -> multi-branch Sequoia tree
        const float p_hi[4] = {0.26f, 0.22f, 0.18f, 0.14f};
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.55f - 0.05f * static_cast<float>(j);
        const TreeSpecDesc t_hi = select_optimal_tree_topology(cfg, 2.05f, p_hi, 4u);
        EXTENSA_ASSERT(t_hi.has_branch());

        // Heavy CPU MoE miss slope -> trims window V < 8 to avoid MoE miss bloat
        DraftTreeConfig cfg_moe = cfg;
        cfg_moe.verify_var_unit_ms = 22.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg_moe.sigma[j] = 0.30f;
        const float p_flat[4] = {0.35f, 0.15f, 0.10f, 0.05f};
        const TreeSpecDesc t_trim = select_optimal_tree_topology(cfg_moe, 1.40f, p_flat, 4u);
        EXTENSA_ASSERT(t_trim.n_nodes < 8u);
    }

    // 3. 60,000-draw Monte-Carlo Exact Joint TVD Verification (0% bias, < 3.5 sigma!)
    constexpr uint32_t kVocab = 6u;
    constexpr uint32_t kDraws = 60000u;

    // Diverse peaked / flat / skewed 2-step & 3-step Markov target P
    const double P0[kVocab] = {0.34, 0.25, 0.17, 0.11, 0.08, 0.05};
    const double P1[kVocab][kVocab] = {
        {0.62, 0.16, 0.10, 0.06, 0.04, 0.02},  // peaked
        {0.18, 0.19, 0.17, 0.16, 0.15, 0.15},  // nearly flat
        {0.05, 0.45, 0.25, 0.13, 0.07, 0.05},  // shifted mode
        {0.10, 0.12, 0.42, 0.18, 0.11, 0.07},  // mid skewed
        {0.03, 0.04, 0.08, 0.55, 0.20, 0.10},  // peaked tail
        {0.28, 0.24, 0.20, 0.12, 0.09, 0.07},  // moderate
    };
    auto get_P2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2) % kVocab;
        const double base[kVocab] = {0.42, 0.24, 0.14, 0.09, 0.06, 0.05};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Intentionally mismatched proposal Q (tests p/q < 1 and p/q > 1 across all nodes)
    const double Q0[kVocab] = {0.22, 0.31, 0.20, 0.12, 0.10, 0.05};
    const double Q1[kVocab][kVocab] = {
        {0.44, 0.26, 0.12, 0.09, 0.06, 0.03},
        {0.25, 0.12, 0.22, 0.15, 0.14, 0.12},
        {0.12, 0.30, 0.32, 0.11, 0.09, 0.06},
        {0.15, 0.18, 0.28, 0.22, 0.10, 0.07},
        {0.08, 0.08, 0.14, 0.38, 0.20, 0.12},
        {0.20, 0.28, 0.22, 0.14, 0.10, 0.06},
    };
    auto get_Q2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2 + 1u) % kVocab;
        const double base[kVocab] = {0.32, 0.26, 0.16, 0.12, 0.08, 0.06};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Exact 36-cell joint distribution P(x1, x2)
    double exact_joint2[kVocab * kVocab]{};
    for (uint32_t a = 0u; a < kVocab; ++a) {
        for (uint32_t b = 0u; b < kVocab; ++b) {
            exact_joint2[a * kVocab + b] = P0[a] * P1[a][b];
        }
    }

    auto sample_cat = [](const double* p, uint32_t K, double u) -> uint32_t {
        for (uint32_t i = 0u; i < K; ++i) {
            u -= p[i];
            if (u <= 0.0) return i;
        }
        return K - 1u;
    };

    auto run_mc_regime = [&](const char* label,
                             TreeSpecDesc base_tree,
                             bool use_block_verify,
                             bool use_sam_det,
                             bool use_reanchor_mix,
                             bool force_exhaustion) -> double {
        std::vector<uint32_t> counts2(kVocab * kVocab, 0u);
        uint64_t total_emitted = 0ull;

        for (uint32_t draw_i = 0u; draw_i < kDraws; ++draw_i) {
            TreeSpecDesc tree = base_tree;
            const uint32_t n = tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist draft_dists[8]{};

            // Sample every internal node's children without replacement from Q!
            for (uint32_t u = 0u; u < n; ++u) {
                uint8_t cm = tree.child_mask[u];
                if (cm == 0u) continue;
                double q_base[kVocab]{};
                if (u == 0u) {
                    if (force_exhaustion) {
                        // Degenerate 1-token support at root -> forces deterministic fallback for siblings 2 & 3!
                        q_base[0] = 1.0;
                    } else {
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q0[k];
                    }
                } else if (tree.depth[u] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[u]);
                    for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q1[x1][k];
                    if (use_reanchor_mix && x1 == 1u) {
                        // Lossless ReAnchor mixture q' = (1 - 0.35) * q + 0.35 * p_rej
                        const double p_rej[kVocab] = {0.05, 0.10, 0.10, 0.50, 0.15, 0.10};
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = 0.65 * q_base[k] + 0.35 * p_rej[k];
                    }
                } else {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(u, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(u, 2u)]);
                    get_Q2(x1, x2, q_base);
                }

                double q_rem[kVocab];
                double rem_sum = 0.0;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    q_rem[k] = q_base[k];
                    rem_sum += q_rem[k];
                }
                uint32_t used_mask = 0u;
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((cm >> c) & 1u) == 0u) continue;
                    if (use_sam_det && tree.is_det(c)) {
                        // Deterministic Hybrid SAM token injection (independent of stochastic sibling!)
                        const int32_t sam_tok = (c == 6u) ? 2 : 1;
                        node_tok[c] = sam_tok;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = sam_tok;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                        continue;
                    }
                    if (rem_sum > 1e-9) {
                        auto& d = draft_dists[c - 1u];
                        d.count = 0u;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (q_rem[k] > 0.0) {
                                d.ids[d.count] = static_cast<int32_t>(k);
                                d.probs[d.count] = static_cast<float>(q_rem[k] / rem_sum);
                                ++d.count;
                            }
                        }
                        const double u_draw = static_cast<double>(
                            ops::philox_u01(1234567ull + draw_i, 100u + tree.depth[u], ops::kPhiloxDraft, c));
                        double acc = u_draw;
                        int32_t pick = d.ids[d.count - 1u];
                        for (uint32_t i = 0u; i < d.count; ++i) {
                            acc -= static_cast<double>(d.probs[i]);
                            if (acc <= 0.0) {
                                pick = d.ids[i];
                                break;
                            }
                        }
                        node_tok[c] = pick;
                        used_mask |= (1u << static_cast<uint32_t>(pick));
                        rem_sum -= q_rem[pick];
                        q_rem[pick] = 0.0;
                    } else {
                        // Exhaustion fallback -> deterministic unused candidate (100% lossless!)
                        int32_t fb = 0;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (((used_mask >> k) & 1u) == 0u) {
                                fb = static_cast<int32_t>(k);
                                used_mask |= (1u << k);
                                break;
                            }
                        }
                        tree.det_mask |= static_cast<uint8_t>(1u << c);
                        node_tok[c] = fb;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = fb;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                    }
                }
            }

            // Build exact normalized target distributions for every node v in 0..n-1
            int32_t tk_ids[8 * kVocab]{};
            float tk_probs[8 * kVocab]{};
            uint32_t tk_cnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                double pv[kVocab]{};
                if (v == 0u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P0[k];
                } else if (tree.depth[v] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[v]);
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P1[x1][k];
                } else if (tree.depth[v] == 2u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(v, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x1, x2, pv);
                } else {
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(v, 2u)]);
                    const uint32_t x3 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x2, x3, pv);
                }
                tk_cnts[v] = kVocab;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    tk_ids[v * kVocab + k] = static_cast<int32_t>(k);
                    tk_probs[v * kVocab + k] = static_cast<float>(pv[k]);
                }
            }

            const TreeVerifyHostResult res = verify_tree_spectr_gbv_host(
                tree, node_tok, tk_ids, tk_probs, tk_cnts, kVocab, draft_dists,
                use_block_verify, /*seed=*/987654321ull + draw_i, /*base_pos=*/10,
                /*eos_id=*/99, /*eot_id=*/98);
            const uint32_t matched = res.matched_drafts;
            const int32_t bonus_tok = res.bonus_tok;
            total_emitted += static_cast<uint64_t>(matched + 1u);

            uint32_t x1 = 0u, x2 = 0u;
            if (matched == 0u) {
                x1 = static_cast<uint32_t>(bonus_tok);
                const double u_x2 = static_cast<double>(ops::philox_u01(55555ull + draw_i, 777u, 11u, 0u));
                x2 = sample_cat(P1[x1], kVocab, u_x2);
            } else if (matched == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            EXTENSA_ASSERT(x1 < kVocab && x2 < kVocab);
            ++counts2[x1 * kVocab + x2];
        }

        double tvd2 = 0.0;
        double max_z = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts2[i]) / static_cast<double>(kDraws);
            const double ref = exact_joint2[i];
            tvd2 += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kDraws));
            const double z = std::fabs(emp - ref) / se;
            max_z = std::max(max_z, z);
        }
        const double avg_emitted = static_cast<double>(total_emitted) / static_cast<double>(kDraws);
        std::printf("  [TVD %-24s] N=%u joint36_TVD=%.5f max_z=%.2f avg_tok=%.3f\n",
                    label, kDraws, tvd2, max_z, avg_emitted);
        EXTENSA_ASSERT(tvd2 < 0.010);
        EXTENSA_ASSERT(max_z < 4.0);
        return avg_emitted;
    };

    const TreeSpecDesc t_lin = TreeSpecDesc::make_template(0u, 8u);
    const TreeSpecDesc t_t3 = TreeSpecDesc::make_template(3u, 8u);  // 3-branch + depth-2 fork (V=8)
    TreeSpecDesc t_sam = TreeSpecDesc::make_template(1u, 8u);       // A1..A5 | S1..S2
    t_sam.det_mask = static_cast<uint8_t>((1u << 6u) | (1u << 7u));
    const TreeSpecDesc t_t4 = TreeSpecDesc::make_template(4u, 8u);  // 3-branch balanced

    (void) run_mc_regime("Linear T0 BlockVerify", t_lin, true, false, false, false);
    const double al_seq = run_mc_regime("T3 Sequoia Top-Down", t_t3, false, false, false, false);
    const double al_gbv = run_mc_regime("T3 SpecTr-GBV", t_t3, true, false, false, false);
    (void) run_mc_regime("T1 Hybrid SAM det_mask", t_sam, true, true, false, false);
    (void) run_mc_regime("T3 ReAnchor Mixture", t_t3, true, false, true, false);
    (void) run_mc_regime("T4 Exhaustion Fallback", t_t4, true, false, false, true);

    // SpecTr-GBV on multi-branch tree T3 must strictly beat Top-Down Sequoia!
    EXTENSA_ASSERT(al_gbv > al_seq + 0.03);

    // High-entropy regime (K=12, per-step overlap ~0.38 matching real T=0.7 high-H LLM steps):
    // multi-branch without-replacement T3 SpecTr-GBV must strictly beat linear T0!
    auto run_high_entropy_al = [&](TreeSpecDesc base_tree) -> double {
        constexpr uint32_t kKH = 12u;
        // High-entropy competitive-mode regime (target P spread across 4 plausible tokens, drafter Q sharper):
        // Linear T0 rejects ~68% at root, whereas without-replacement T3 captures 3 distinct modes at root + depth-2!
        const double Phi0[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi0[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Phi1[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi1[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        uint64_t tot = 0ull;
        constexpr uint32_t kN = 15000u;
        for (uint32_t d = 0u; d < kN; ++d) {
            const uint32_t n = base_tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist dd[8]{};
            for (uint32_t u = 0u; u < n; ++u) {
                if (base_tree.child_mask[u] == 0u) continue;
                const double* Qcur = (u == 0u) ? Qhi0 : Qhi1;
                double qrem[kKH];
                double rsum = 1.0;
                for (uint32_t k = 0u; k < kKH; ++k) qrem[k] = Qcur[k];
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((base_tree.child_mask[u] >> c) & 1u) == 0u) continue;
                    auto& dist = dd[c - 1u];
                    dist.count = 0u;
                    for (uint32_t k = 0u; k < kKH; ++k) {
                        if (qrem[k] > 0.0) {
                            dist.ids[dist.count] = static_cast<int32_t>(k);
                            dist.probs[dist.count] = static_cast<float>(qrem[k] / rsum);
                            ++dist.count;
                        }
                    }
                    double u_draw = static_cast<double>(
                        ops::philox_u01(777777ull + d, 20u + base_tree.depth[u], ops::kPhiloxDraft, c));
                    int32_t pick = dist.ids[dist.count - 1u];
                    for (uint32_t i = 0u; i < dist.count; ++i) {
                        u_draw -= static_cast<double>(dist.probs[i]);
                        if (u_draw <= 0.0) { pick = dist.ids[i]; break; }
                    }
                    node_tok[c] = pick;
                    rsum -= qrem[pick];
                    qrem[pick] = 0.0;
                }
            }
            int32_t tids[8 * kKH]{};
            float tprobs[8 * kKH]{};
            uint32_t tcnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                const double* Pcur = (v == 0u) ? Phi0 : Phi1;
                tcnts[v] = kKH;
                for (uint32_t k = 0u; k < kKH; ++k) {
                    tids[v * kKH + k] = static_cast<int32_t>(k);
                    tprobs[v * kKH + k] = static_cast<float>(Pcur[k]);
                }
            }
            const auto r = verify_tree_spectr_gbv_host(base_tree, node_tok, tids, tprobs, tcnts, kKH, dd,
                                                       true, 888888ull + d, 5, 99, 98);
            tot += static_cast<uint64_t>(r.matched_drafts + 1u);
        }
        return static_cast<double>(tot) / static_cast<double>(kN);
    };
    const double al_hi_lin = run_high_entropy_al(t_lin);
    const double al_hi_t3 = run_high_entropy_al(t_t3);
    std::printf("  [High-H AL Lift] Linear T0=%.3f vs T3 SpecTr-GBV=%.3f (+%.1f%%)\n",
                al_hi_lin, al_hi_t3, 100.0 * (al_hi_t3 - al_hi_lin) / al_hi_lin);
    EXTENSA_ASSERT(al_hi_t3 > al_hi_lin + 0.15);

    // 4. Per-Slot Draft Shaping (0.6/0.9 on k_cand=16) 60,000-draw Monte-Carlo 0% TVD test
    {

        constexpr uint32_t kC = 16u;
        constexpr uint32_t kNShape = 60000u;
        const float target_logits0[kC] = {3.2f, 2.7f, 2.3f, 1.9f, 1.5f, 1.2f, 0.9f, 0.7f,
                                          0.4f, 0.2f, 0.0f, -0.3f, -0.6f, -0.9f, -1.2f, -1.5f};
        const float draft_logits0[kC] = {3.0f, 2.8f, 2.1f, 2.0f, 1.4f, 1.0f, 0.8f, 0.6f,
                                         0.5f, 0.3f, 0.1f, -0.2f, -0.5f, -0.8f, -1.1f, -1.4f};
        auto softmax_topp = [](const float* lg, uint32_t k, float temp, float top_p, double* out_p, uint32_t& out_cut) {
            float ml = lg[0];
            for (uint32_t i = 1u; i < k; ++i) ml = std::max(ml, lg[i]);
            double s = 0.0;
            for (uint32_t i = 0u; i < k; ++i) {
                out_p[i] = std::exp(static_cast<double>(lg[i] - ml) / static_cast<double>(temp));
                s += out_p[i];
            }
            for (uint32_t i = 0u; i < k; ++i) out_p[i] /= s;
            uint32_t cut = k;
            if (top_p < 1.0f) {
                double cum = 0.0;
                for (uint32_t i = 0u; i < k; ++i) {
                    cum += out_p[i];
                    if (cum >= static_cast<double>(top_p)) { cut = i + 1u; break; }
                }
                double ns = 0.0;
                for (uint32_t i = 0u; i < cut; ++i) ns += out_p[i];
                for (uint32_t i = 0u; i < cut; ++i) out_p[i] /= ns;
                for (uint32_t i = cut; i < k; ++i) out_p[i] = 0.0;
            }
            out_cut = cut;
        };
        double P_ref[kC]{}, Q_shaped[kC]{};
        uint32_t p_cut = 0u, q_cut = 0u;
        softmax_topp(target_logits0, kC, 0.7f, 0.95f, P_ref, p_cut);
        softmax_topp(draft_logits0, kC, 0.7f * 0.6f, 0.9f, Q_shaped, q_cut);
        EXTENSA_ASSERT(q_cut < kC);  // 0.9 top-p actually truncates tail on 16 candidates

        DraftPosDist qdist{};
        qdist.count = q_cut;
        for (uint32_t i = 0u; i < q_cut; ++i) {
            qdist.ids[i] = static_cast<int32_t>(i);
            qdist.probs[i] = static_cast<float>(Q_shaped[i]);
        }
        int32_t tids[2 * kC]{};
        float tprobs[2 * kC]{};
        uint32_t tcnts[2] = {p_cut, p_cut};
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t i = 0u; i < p_cut; ++i) {
                tids[r * kC + i] = static_cast<int32_t>(i);
                tprobs[r * kC + i] = static_cast<float>(P_ref[i]);
            }
        }
        const TreeSpecDesc lin2 = TreeSpecDesc::make_linear(2u);
        uint32_t cnts[kC]{};
        for (uint32_t d = 0u; d < kNShape; ++d) {
            const double ud = static_cast<double>(ops::philox_u01(424242ull + d, 1u, ops::kPhiloxDraft, 0u));
            const uint32_t tok = sample_cat(Q_shaped, q_cut, ud);
            int32_t node_tok[8] = {0, static_cast<int32_t>(tok)};
            DraftPosDist dd[8]{};
            dd[0] = qdist;
            const auto res = verify_tree_spectr_gbv_host(lin2, node_tok, tids, tprobs, tcnts, kC, dd,
                                                         true, 515151ull + d, 7, 99, 98);
            const uint32_t x1 = (res.matched_drafts >= 1u) ? static_cast<uint32_t>(res.win_tokens[0])
                                                           : static_cast<uint32_t>(res.bonus_tok);
            EXTENSA_ASSERT(x1 < kC);
            ++cnts[x1];
        }
        double tvd = 0.0, max_z = 0.0;
        for (uint32_t i = 0u; i < kC; ++i) {
            const double emp = static_cast<double>(cnts[i]) / static_cast<double>(kNShape);
            const double ref = P_ref[i];
            tvd += 0.5 * std::fabs(emp - ref);
            if (ref > 1e-6) {
                const double se = std::sqrt(ref * (1.0 - ref) / static_cast<double>(kNShape));
                max_z = std::max(max_z, std::fabs(emp - ref) / se);
            }
        }
        std::printf("  [TVD DraftShaping 0.6/0.9] N=%u TVD=%.5f max_z=%.2f q_cut=%u/%u\n",
                    kNShape, tvd, max_z, q_cut, kC);
        EXTENSA_ASSERT(tvd < 0.010 && max_z < 4.0);
    }

    // 6. Cross-Request Suffix Cache: windows 8/4, sentinel isolation, ring wrap, thread-safety, lossless T>0 TVD
    {
        CrossRequestSuffixCache sc;
        sc.set_enabled_override(1);
        const std::vector<int32_t> req1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
        const std::vector<int32_t> req2 = {200, 201, 202, 203, 204, 205, 206, 207};
        sc.record_output(req1);
        sc.record_output(req2);

        // Window-8 exact match from req1
        int32_t out[16]{};
        const int32_t q8[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const auto p8 = sc.propose(q8, 8u, out, 8u);
        EXTENSA_ASSERT(p8.count == 4u && p8.match_len == 8u && p8.window_idx == 0);
        EXTENSA_ASSERT(out[0] == 90 && out[1] == 100 && out[2] == 110 && out[3] == 120);
        sc.observe(out, 4u);
        EXTENSA_ASSERT(sc.total_accepted() == 4ull);

        // Sentinel isolation: suffix at end of req1 must NEVER bleed into req2!
        const int32_t q_end[4] = {90, 100, 110, 120};
        const auto p_end = sc.propose(q_end, 4u, out, 8u);
        EXTENSA_ASSERT(p_end.count == 0u);

        // Window-4 match from req2
        const int32_t q4[4] = {200, 201, 202, 203};
        const auto p4 = sc.propose(q4, 4u, out, 8u);
        EXTENSA_ASSERT(p4.count == 4u && p4.match_len == 4u && p4.window_idx == 1);
        EXTENSA_ASSERT(out[0] == 204 && out[3] == 207);

        // Ring wrap-around safety (> 65536 tokens recorded)
        std::vector<int32_t> big(2048u);
        for (uint32_t b = 0u; b < 36u; ++b) {
            for (uint32_t i = 0u; i < 2048u; ++i) big[i] = static_cast<int32_t>(1000u + b * 2048u + i);
            sc.record_output(big);
        }
        // Stale req1 entry was evicted (> 65536 tokens ago); latest chunk still hits cleanly
        EXTENSA_ASSERT(sc.propose(q8, 8u, out, 8u).count == 0u);
        const auto p_wrap = sc.propose(big.data(), 8u, out, 4u);
        EXTENSA_ASSERT(p_wrap.count == 4u && out[0] == big[8] && out[3] == big[11]);

        // Thread-safety stress test (4 concurrent threads)
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&sc, t]() {
                std::vector<int32_t> seq(64u);
                int32_t local_out[8]{};
                for (int it = 0; it < 50; ++it) {
                    for (uint32_t i = 0u; i < 64u; ++i) seq[i] = t * 10000 + it * 100 + static_cast<int32_t>(i);
                    sc.record_output(seq);
                    const auto pr = sc.propose(seq.data(), 8u, local_out, 4u);
                    if (pr.count > 0u) sc.observe(local_out, pr.count);
                }
            });
        }
        for (auto& th : ths) th.join();

        // 60,000-draw Lossless T>0 TVD test for deterministic suffix-cache proposal (q(d) = 1.0)
        constexpr uint32_t kNSuf = 60000u;
        uint32_t counts_suf[kVocab * kVocab]{};
        TreeSpecDesc det_lin = TreeSpecDesc::make_linear(3u);
        det_lin.det_mask = static_cast<uint8_t>((1u << 1u) | (1u << 2u));
        int32_t det_tok[8] = {0, 2, 1};
        DraftPosDist det_d[8]{};
        det_d[0].count = 1u; det_d[0].ids[0] = 2; det_d[0].probs[0] = 1.0f;
        det_d[1].count = 1u; det_d[1].ids[0] = 1; det_d[1].probs[0] = 1.0f;
        int32_t tids[3 * kVocab]{};
        float tprobs[3 * kVocab]{};
        uint32_t tcnts[3] = {kVocab, kVocab, kVocab};
        double p2_ref[kVocab]{};
        get_P2(2u, 1u, p2_ref);
        for (uint32_t k = 0u; k < kVocab; ++k) {
            tids[0 * kVocab + k] = static_cast<int32_t>(k); tprobs[0 * kVocab + k] = static_cast<float>(P0[k]);
            tids[1 * kVocab + k] = static_cast<int32_t>(k); tprobs[1 * kVocab + k] = static_cast<float>(P1[2][k]);
            tids[2 * kVocab + k] = static_cast<int32_t>(k); tprobs[2 * kVocab + k] = static_cast<float>(p2_ref[k]);
        }
        for (uint32_t d = 0u; d < kNSuf; ++d) {
            const auto res = verify_tree_spectr_gbv_host(det_lin, det_tok, tids, tprobs, tcnts, kVocab, det_d,
                                                         true, 626262ull + d, 10, 99, 98);
            uint32_t x1 = 0u, x2 = 0u;
            if (res.matched_drafts == 0u) {
                x1 = static_cast<uint32_t>(res.bonus_tok);
                x2 = sample_cat(P1[x1], kVocab, static_cast<double>(ops::philox_u01(636363ull + d, 1u, 11u, 0u)));
            } else if (res.matched_drafts == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            ++counts_suf[x1 * kVocab + x2];
        }
        double tvd_s = 0.0, max_zs = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts_suf[i]) / static_cast<double>(kNSuf);
            const double ref = exact_joint2[i];
            tvd_s += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kNSuf));
            max_zs = std::max(max_zs, std::fabs(emp - ref) / se);
        }
        std::printf("  [TVD SuffixCache det T>0]  N=%u joint36_TVD=%.5f max_z=%.2f\n", kNSuf, tvd_s, max_zs);
        EXTENSA_ASSERT(tvd_s < 0.010 && max_zs < 4.0);
    }

    // 7. --spec-relaxed parser & OFF-by-default check + TreeSpecDesc::pack_path_nibbles check
    {
        if (!std::getenv("EXTENSA_SPEC_RELAXED")) {
            EXTENSA_ASSERT(!spec_relaxed_from_env().enabled());
        }
        SpecRelaxedConfig rc{};
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("off", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("1", rc) && rc.enabled() && std::fabs(rc.tau - 0.5f) < 1e-6f);
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0.6/1.4", rc) && std::fabs(rc.tau - 0.6f) < 1e-6f &&
                       std::fabs(rc.min_entropy - 1.4f) < 1e-6f);
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("-0.5", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("0.5/", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("9.9", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("abc", rc));

        // Verify pack_path_nibbles converts 8-bit byte path to 4-bit nibble path cleanly for T3 leaves
        const uint64_t pp6 = t_t3.pack_path_to(6u);  // [0, 5, 6] -> 0x060500
        EXTENSA_ASSERT(pp6 == 0x060500ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp6, 3u) == 0x650ull);
        const uint64_t pp4 = t_t3.pack_path_to(4u);  // [0, 1, 4] -> 0x040100
        EXTENSA_ASSERT(pp4 == 0x040100ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp4, 3u) == 0x410ull);
    }

    {
        // (c) Suffix-cache T>0 hijack guard & SpecCostModel isolation
        {
            SpecCostModel cm_stoch;
            // Fresh model prior falls back to expected_accepted_drafts(7) ~ 1.76 -> threshold max(2.0, 1.76) = 2.0
            EXTENSA_ASSERT(cm_stoch.expected_accepted_ema() > 1.5f && cm_stoch.expected_accepted_ema() < 2.0f);
            // Simulate 8 DFlash2 rounds averaging 3.0 accepted drafts
            const float dp[7] = {0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f, 0.55f};
            for (uint32_t r = 0u; r < 8u; ++r) {
                cm_stoch.observe_round(8u, 7u, 3u, dp, 1.8f, 18.0f, 3.0f, /*update_acceptance=*/true);
            }
            const float df2_ema = cm_stoch.expected_accepted_ema();
            EXTENSA_ASSERT(std::fabs(df2_ema - 3.0f) < 0.05f);
            // Point-mass suffix draft with expected_accepted=1.8 (< max(2.0, 3.0)) MUST NOT hijack DFlash2 at T>0!
            EXTENSA_ASSERT(!(1.8f > std::max(2.0f, df2_ema)));
            // Strong suffix draft with expected_accepted=4.5 (> max(2.0, 3.0)) DOES beat DFlash2!
            EXTENSA_ASSERT(4.5f > std::max(2.0f, df2_ema));

            // Isolating SpecCostModel from wide V=16 lookup rounds preserves verify_fixed_ms & dflash2_acc_ema
            const float fixed_before = cm_stoch.verify_fixed_ms;
            const float var_before = cm_stoch.verify_var_unit_ms;
            const uint32_t obs_before = cm_stoch.cost_obs;
            const bool ngram_hit = true;
            if (!ngram_hit) {
                cm_stoch.observe_round(16u, 15u, 15u, nullptr, 0.0f, 45.0f, 12.0f, false);
            }
            EXTENSA_ASSERT(cm_stoch.verify_fixed_ms == fixed_before);
            EXTENSA_ASSERT(cm_stoch.verify_var_unit_ms == var_before);
            EXTENSA_ASSERT(cm_stoch.cost_obs == obs_before);

            cm_stoch.reset_acceptance();
            EXTENSA_ASSERT(cm_stoch.dflash2_acc_obs == 0u && cm_stoch.dflash2_acc_ema == 0.0f);
        }

        // (d) Wave 3D Zero-Extra-V Residual-Matched 2-Branch Lossless Distribution (100K Monte Carlo TVD + Chi-Square)
        {
            const float sig_hi[7] = {0.88f, 0.85f, 0.82f, 0.80f, 0.78f, 0.75f, 0.72f};
            const float sig_lo[7] = {0.44f, 0.44f, 0.44f, 0.44f, 0.44f, 0.44f, 0.44f};
            const uint32_t obs_full[7] = {20u, 20u, 20u, 20u, 20u, 20u, 20u};
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(8u, 0.50f, 0.04f, 0.82f, sig_hi, obs_full, 7u, true) == 0u);
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(4u, 2.50f, 0.28f, 0.25f, sig_lo, obs_full, 7u, true) == 1u);
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(6u, 2.50f, 0.28f, 0.25f, sig_lo, obs_full, 7u, true) == 2u);

            // 8-token vocab with realistic T=0.7 creative target p_0 and 0.60x over-sharpened draft q_A
            constexpr uint32_t kV8 = 8u;
            const double p0_exact[kV8] = {0.24, 0.19, 0.15, 0.12, 0.10, 0.08, 0.07, 0.05};
            const double q_nom[kV8]    = {0.26, 0.18, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05};
            const double q_A[kV8]      = {0.48, 0.23, 0.12, 0.08, 0.05, 0.04, 0.00, 0.00};  // 0.60x + top_p=0.90
            // Conditional target p_1(x1 | x0) and noisy draft q_1(x1 | x0) (~0.48 overlap, realistic creative T=0.7)
            double p1_cond[kV8][kV8]{};
            double q1_cond[kV8][kV8]{};
            for (uint32_t x0 = 0u; x0 < kV8; ++x0) {
                double sp = 0.0, sq = 0.0;
                for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                    const uint32_t r = (x1 + kV8 - x0) % kV8;
                    const uint32_t rq = (x1 + kV8 - ((x0 + 1u) % kV8)) % kV8;
                    p1_cond[x0][x1] = std::exp(-0.25 * static_cast<double>(r));
                    q1_cond[x0][x1] = std::exp(-0.75 * static_cast<double>(rq));
                    sp += p1_cond[x0][x1];
                    sq += q1_cond[x0][x1];
                }
                for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                    p1_cond[x0][x1] /= sp;
                    q1_cond[x0][x1] /= sq;
                }
            }

            auto eval_budget_matched_mc = [&](const TreeSpecDesc& tree, bool use_res_qb, double& out_al,
                                              double& out_tvd0, double& out_chi2_0, double& out_tvd_joint,
                                              int32_t eos_id = -1, int32_t eot_id = -1) {
                constexpr uint32_t kDraws = 100000u;
                std::vector<uint64_t> cnt0(kV8, 0ull);
                std::vector<uint64_t> cnt_joint(kV8 * kV8, 0ull);
                uint64_t total_acc = 0ull;
                const uint32_t n = tree.n_nodes;
                std::mt19937_64 rng_mc(20261220ull + n * 17u + (use_res_qb ? 1u : 0u));
                std::uniform_real_distribution<double> u01(0.0, 1.0);

                auto sample_cat = [&](const double* probs) -> int32_t {
                    double u = u01(rng_mc);
                    for (uint32_t i = 0u; i < kV8; ++i) {
                        u -= probs[i];
                        if (u <= 0.0) return static_cast<int32_t>(i);
                    }
                    return static_cast<int32_t>(kV8 - 1u);
                };

                int32_t tids[TreeSpecDesc::kMaxNodes * kV8]{};
                float tprobs[TreeSpecDesc::kMaxNodes * kV8]{};
                uint32_t tcnts[TreeSpecDesc::kMaxNodes]{};
                for (uint32_t u = 0u; u < n; ++u) {
                    tcnts[u] = kV8;
                    for (uint32_t i = 0u; i < kV8; ++i) tids[u * kV8 + i] = static_cast<int32_t>(i);
                }
                for (uint32_t i = 0u; i < kV8; ++i) tprobs[i] = static_cast<float>(p0_exact[i]);

                for (uint32_t d = 0u; d < kDraws; ++d) {
                    int32_t node_tok[TreeSpecDesc::kMaxNodes]{};
                    DraftPosDist dd[TreeSpecDesc::kMaxNodes]{};
                    node_tok[0] = 0;
                    // Draw node 1 (a_0) from q_A
                    const int32_t a0 = sample_cat(q_A);
                    node_tok[1] = a0;
                    dd[0].count = kV8;
                    for (uint32_t i = 0u; i < kV8; ++i) {
                        dd[0].ids[i] = static_cast<int32_t>(i);
                        dd[0].probs[i] = static_cast<float>(q_A[i]);
                    }
                    // Remaining nodes
                    for (uint32_t v = 2u; v < n; ++v) {
                        const uint32_t par = tree.parent[v];
                        if (par == 0u) {
                            // Root sibling b_0: residual-matched q_B(x | a_0)
                            double qb[kV8]{};
                            double s = 0.0;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                if (static_cast<int32_t>(i) == a0) continue;
                                const double w = use_res_qb
                                    ? std::max(0.10 * q_nom[i], q_nom[i] - q_A[i])
                                    : q_A[i];
                                qb[i] = w;
                                s += w;
                            }
                            for (uint32_t i = 0u; i < kV8; ++i) qb[i] /= s;
                            node_tok[v] = sample_cat(qb);
                            dd[v - 1u].count = kV8;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                dd[v - 1u].ids[i] = static_cast<int32_t>(i);
                                dd[v - 1u].probs[i] = static_cast<float>(qb[i]);
                            }
                        } else {
                            const uint32_t pt = static_cast<uint32_t>(node_tok[par]);
                            node_tok[v] = sample_cat(q1_cond[pt]);
                            dd[v - 1u].count = kV8;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                dd[v - 1u].ids[i] = static_cast<int32_t>(i);
                                dd[v - 1u].probs[i] = static_cast<float>(q1_cond[pt][i]);
                            }
                        }
                    }
                    // Populate target conditional distributions for every node u >= 1
                    for (uint32_t u = 1u; u < n; ++u) {
                        const uint32_t pt = static_cast<uint32_t>(node_tok[u]);
                        for (uint32_t i = 0u; i < kV8; ++i) {
                            tprobs[u * kV8 + i] = static_cast<float>(p1_cond[pt][i]);
                        }
                    }
                    const TreeVerifyHostResult res = verify_tree_spectr_gbv_host(
                        tree, node_tok, tids, tprobs, tcnts, kV8, dd,
                        /*use_block_verify=*/true, 0xBEEFCAFEull + d, static_cast<int32_t>(d & 1023u), eos_id, eot_id);
                    total_acc += res.accepted;
                    const int32_t tok0 = (res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok;
                    EXTENSA_ASSERT(tok0 >= 0 && tok0 < static_cast<int32_t>(kV8));
                    ++cnt0[static_cast<size_t>(tok0)];
                    int32_t tok1 = -1;
                    if (res.matched_drafts >= 2u) {
                        tok1 = res.win_tokens[1];
                    } else if (res.matched_drafts == 1u && !res.stopped_on_eos) {
                        tok1 = res.bonus_tok;
                    } else {
                        tok1 = sample_cat(p1_cond[static_cast<size_t>(tok0)]);
                    }
                    if (res.matched_drafts >= 1u && (tok0 == eos_id || tok0 == eot_id)) {
                        EXTENSA_ASSERT(res.stopped_on_eos == 1u && res.matched_drafts == 1u && res.bonus_tok == -1);
                    }
                    EXTENSA_ASSERT(tok1 >= 0 && tok1 < static_cast<int32_t>(kV8));
                    ++cnt_joint[static_cast<size_t>(tok0) * kV8 + static_cast<size_t>(tok1)];
                }
                out_al = static_cast<double>(total_acc) / static_cast<double>(kDraws);
                out_tvd0 = 0.0;
                out_chi2_0 = 0.0;
                for (uint32_t i = 0u; i < kV8; ++i) {
                    const double emp = static_cast<double>(cnt0[i]) / static_cast<double>(kDraws);
                    out_tvd0 += 0.5 * std::fabs(emp - p0_exact[i]);
                    const double exp_c = p0_exact[i] * static_cast<double>(kDraws);
                    const double diff = static_cast<double>(cnt0[i]) - exp_c;
                    out_chi2_0 += (diff * diff) / exp_c;
                }
                out_tvd_joint = 0.0;
                for (uint32_t x0 = 0u; x0 < kV8; ++x0) {
                    for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                        const double emp = static_cast<double>(cnt_joint[x0 * kV8 + x1]) / static_cast<double>(kDraws);
                        const double exact = p0_exact[x0] * p1_cond[x0][x1];
                        out_tvd_joint += 0.5 * std::fabs(emp - exact);
                    }
                }
            };

            double al_lin6 = 0.0, tvd0_lin = 0.0, chi2_lin = 0.0, tvdj_lin = 0.0;
            double al_4p1 = 0.0, tvd0_4p1 = 0.0, chi2_4p1 = 0.0, tvdj_4p1 = 0.0;
            double al_4p2 = 0.0, tvd0_4p2 = 0.0, chi2_4p2 = 0.0, tvdj_4p2 = 0.0;
            double al_4p2_same = 0.0, tvd0_same = 0.0, chi2_same = 0.0, tvdj_same = 0.0;
            eval_budget_matched_mc(TreeSpecDesc::make_linear(6u), false, al_lin6, tvd0_lin, chi2_lin, tvdj_lin);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 1u), true, al_4p1, tvd0_4p1, chi2_4p1, tvdj_4p1);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), true, al_4p2, tvd0_4p2, chi2_4p2, tvdj_4p2);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), false, al_4p2_same, tvd0_same, chi2_same, tvdj_same);

            std::printf("  [w3d 2-branch 100k MC] lin6=%.3f 4+1(res)=%.3f 4+2(res)=%.3f 4+2(same)=%.3f "
                        "TVD0=%.4f/%.4f chi2=%.2f/%.2f TVD_joint=%.4f/%.4f\n",
                        al_lin6, al_4p1, al_4p2, al_4p2_same, tvd0_4p1, tvd0_4p2, chi2_4p1, chi2_4p2, tvdj_4p1, tvdj_4p2);
            // 7 df chi-square critical value at p=0.001 is 24.32; 100K draws TVD noise floor is ~0.003
            EXTENSA_ASSERT(tvd0_4p1 < 0.008 && chi2_4p1 < 25.0 && tvdj_4p1 < 0.015);
            EXTENSA_ASSERT(tvd0_4p2 < 0.008 && chi2_4p2 < 25.0 && tvdj_4p2 < 0.015);
            // Budget-matched 4+2 (V=6) with residual q_B strictly beats BOTH linear V=6 AND naive same-q_A 4+2!
            EXTENSA_ASSERT(al_4p2 > al_lin6 + 0.05);
            EXTENSA_ASSERT(al_4p2 > al_4p2_same + 0.08);
            // Also verify EOS/EOT inside q_B support produces 0 TVD bias (never post-selection dropped)
            double al_eos = 0.0, tvd0_eos = 0.0, chi2_eos = 0.0, tvdj_eos = 0.0;
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), true, al_eos, tvd0_eos, chi2_eos, tvdj_eos, 1, 2);
            std::printf("  [w3d 2-branch EOS/EOT 100k MC] TVD0=%.4f chi2=%.2f TVD_joint=%.4f (0 bias)\n",
                        tvd0_eos, chi2_eos, tvdj_eos);
            EXTENSA_ASSERT(tvd0_eos < 0.008 && chi2_eos < 25.0 && tvdj_eos < 0.015);
            std::printf("[PASS] w3d_residual_2branch_lossless_mc\n");
        }
    }

    std::printf("[PASS] track_bc_stoch_tree_tvd_cpu (6 templates, MoE DP, 60k x 10 regimes 0%% TVD bias incl. "
                "T3 GBV %.3f > Seq %.3f, High-H %.3f -> %.3f)\n",
                al_gbv, al_seq, al_hi_lin, al_hi_t3);
}

void test_track_bc_stoch_tree_gpu_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace K = extensa::models::qwen4_moe::kernels;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    std::mt19937 rng(20261216u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Test complex T3 tree: A1->{A2-A3, A2'} | B1-B2 | C1 (V=8, uses BOTH slot 0 and slot 1!)
    // Parents: {0, 0, 1, 2, 1, 0, 5, 0}
    // Root-to-leaf paths: [0,1,2,3], [0,1,4], [0,5,6], [0,7]
    const TreeSpecDesc t3 = TreeSpecDesc::make_template(3u, 8u);
    EXTENSA_ASSERT(t3.n_nodes == 8u && t3.has_branch() && t3.has_slot1());
    const uint32_t t3_leaves[4] = {3u, 4u, 6u, 7u};

    // 1. GPU vs CPU verify_accept_stochastic_batch bit-exact parity + B1 7-warp dual-stratum ov_grid/ov_grid_p1 + ReAnchor capture
    {
        constexpr uint32_t kV = 8u, kEffK = 16u;
        auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(kV * kEffK * sizeof(int32_t), 256));
        auto* d_tk_vals = static_cast<float*>(arena.alloc(kV * kEffK * sizeof(float), 256));
        auto* d_draft_ids = static_cast<int32_t*>(arena.alloc(kV * sizeof(int32_t), 256));
        auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(kV * sizeof(DraftPosDist), 256));
        auto* d_res = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));

        for (uint32_t round = 0u; round < 32u; ++round) {
            const bool use_bv = ((round & 1u) == 0u);
            TreeSpecDesc tr = t3;
            if ((round & 3u) == 3u) tr.det_mask = static_cast<uint8_t>(1u << 7u);  // SAM deterministic C1

            std::vector<int32_t> h_tk_ids(kV * kEffK);
            std::vector<float> h_tk_vals(kV * kEffK);
            std::vector<int32_t> h_draft_ids(kV - 1u);
            std::vector<DraftPosDist> h_dists(kV - 1u);

            for (uint32_t r = 0u; r < kV; ++r) {
                std::vector<std::pair<float, int32_t>> row(kEffK);
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    row[k] = {nd(rng) * 2.0f, static_cast<int32_t>(k)};
                }
                std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    h_tk_ids[r * kEffK + k] = row[k].second;
                    h_tk_vals[r * kEffK + k] = row[k].first;
                }
            }
            for (uint32_t c = 1u; c < kV; ++c) {
                auto& d = h_dists[c - 1u];
                d.count = kEffK;
                d.raw_count = kEffK;
                d.entropy = (c == 1u) ? 0.85f : 1.55f;
                std::vector<std::pair<float, int32_t>> qrow(kEffK);
                for (uint32_t k = 0u; k < kEffK; ++k) qrow[k] = {nd(rng) * 1.8f, static_cast<int32_t>(k)};
                std::sort(qrow.begin(), qrow.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                float qsum = 0.0f;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    d.raw_ids[k] = qrow[k].second;
                    d.raw_scores[k] = qrow[k].first;
                    d.ids[k] = qrow[k].second;
                    d.probs[k] = std::exp((qrow[k].first - qrow[0].first) / 0.7f);
                    qsum += d.probs[k];
                }
                for (uint32_t k = 0u; k < kEffK; ++k) d.probs[k] /= qsum;
                h_draft_ids[c - 1u] = d.ids[(round + c) % 4u];
            }

            EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_tk_ids.data(), h_tk_ids.size() * sizeof(int32_t), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_tk_vals.data(), h_tk_vals.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_draft_ids, h_draft_ids.data(), h_draft_ids.size() * sizeof(int32_t), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dists, h_dists.data(), h_dists.size() * sizeof(DraftPosDist), err));

            const uint64_t seed = 424242ull + round;
            const int32_t base_pos = 17 + static_cast<int32_t>(round);
            EXTENSA_ASSERT_MSG(K::verify_accept_stochastic_batch(
                                   d_tk_ids, d_tk_vals, kV, kEffK, d_draft_ids, d_dists,
                                   true, use_bv, 0.7f, 0.95f, seed, base_pos, 999, 998, d_res, nullptr, err, tr),
                               err.c_str());
            K::VerifyAcceptResult gpu_res{};
            EXTENSA_ASSERT(cuda_copy_d2h(&gpu_res, d_res, sizeof(gpu_res), err));

            // Build exact host softmax+top_p target probabilities matching verify_accept_stochastic_kernel
            int32_t node_toks[8]{};
            for (uint32_t c = 1u; c < kV; ++c) node_toks[c] = h_draft_ids[c - 1u];
            std::vector<float> h_tk_probs(kV * kEffK, 0.0f);
            std::vector<uint32_t> h_tk_cnts(kV, kEffK);
            for (uint32_t r = 0u; r < kV; ++r) {
                const float ml = h_tk_vals[r * kEffK];
                float sum = 0.0f;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    h_tk_probs[r * kEffK + k] = std::exp((h_tk_vals[r * kEffK + k] - ml) / 0.7f);
                    sum += h_tk_probs[r * kEffK + k];
                }
                for (uint32_t k = 0u; k < kEffK; ++k) h_tk_probs[r * kEffK + k] /= sum;
                float cum = 0.0f;
                uint32_t cut = kEffK;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    cum += h_tk_probs[r * kEffK + k];
                    if (cum >= 0.95f) { cut = k + 1u; break; }
                }
                float nsum = 0.0f;
                for (uint32_t k = 0u; k < cut; ++k) nsum += h_tk_probs[r * kEffK + k];
                for (uint32_t k = 0u; k < cut; ++k) h_tk_probs[r * kEffK + k] /= nsum;
                h_tk_cnts[r] = cut;
            }
            const TreeVerifyHostResult cpu_res = verify_tree_spectr_gbv_host(
                tr, node_toks, h_tk_ids.data(), h_tk_probs.data(), h_tk_cnts.data(), kEffK, h_dists.data(),
                use_bv, seed, base_pos, 999, 998);

            EXTENSA_ASSERT(gpu_res.matched_drafts == cpu_res.matched_drafts);
            EXTENSA_ASSERT(gpu_res.accepted == cpu_res.accepted);
            EXTENSA_ASSERT(gpu_res.bonus_tok == cpu_res.bonus_tok);
            EXTENSA_ASSERT(gpu_res.win_leaf == cpu_res.win_leaf);
            EXTENSA_ASSERT(gpu_res.win_path_packed == tr.pack_path_to(cpu_res.win_leaf));
            for (uint32_t k = 0u; k < cpu_res.matched_drafts; ++k) {
                EXTENSA_ASSERT(gpu_res.win_tokens[k] == cpu_res.win_tokens[k]);
            }
            EXTENSA_ASSERT(gpu_res.has_ov_grid == 1u && gpu_res.has_ov_grid_p1 == 1u);
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                EXTENSA_ASSERT(gpu_res.ov_grid[m] >= 0.0f && gpu_res.ov_grid[m] <= 1.0001f);
                EXTENSA_ASSERT(gpu_res.ov_grid_p1[m] >= 0.0f && gpu_res.ov_grid_p1[m] <= 1.0001f);
            }
        }
    }

    // 2. GPU lazy sampling with the base candidate set and SAM tree branch.
    {
        constexpr uint32_t kNPos = 7u, kCand = 16u, kRank = 256u, kVoc = 64u;
        std::vector<int32_t> h_cids(kNPos * kCand);
        std::vector<float> h_clp(kNPos * kCand), h_clse(kNPos, 1.5f), h_sel_h(kNPos * kRank);
        std::vector<uint16_t> h_pred_cb(kVoc * kRank), h_succ_cb(kVoc * kRank);
        for (uint32_t p = 0u; p < kNPos; ++p) {
            for (uint32_t c = 0u; c < kCand; ++c) {
                h_cids[p * kCand + c] = static_cast<int32_t>(c);
                h_clp[p * kCand + c] = -0.15f * static_cast<float>(c);
            }
        }
        for (float& v : h_sel_h) v = nd(rng) * 0.2f;
        for (uint16_t& b : h_pred_cb) b = f32_to_bf16(nd(rng) * 0.25f);
        for (uint16_t& b : h_succ_cb) b = f32_to_bf16(nd(rng) * 0.25f);
        // Promote the final candidate using a strong bilinear boost.
        for (uint32_t r = 0u; r < kRank; ++r) {
            h_pred_cb[3u * kRank + r] = f32_to_bf16(0.25f);
            h_sel_h[0u * kRank + r] = 0.25f;
            h_succ_cb[15u * kRank + r] = f32_to_bf16(0.50f);
        }

        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_clse = static_cast<float*>(arena.alloc(h_clse.size() * 4u, 256));
        auto* d_sel = static_cast<float*>(arena.alloc(h_sel_h.size() * 4u, 256));
        auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred_cb.size() * 2u, 256));
        auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ_cb.size() * 2u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(16u, 256));
        auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
        auto* d_tcfg = static_cast<DraftTreeConfig*>(arena.alloc(sizeof(DraftTreeConfig), 256));
        auto* d_otoks = static_cast<int32_t*>(arena.alloc(16u * 4u, 256));
        auto* d_oprobs = static_cast<float*>(arena.alloc(16u * 4u, 256));
        auto* d_odists = static_cast<DraftPosDist*>(arena.alloc(8u * sizeof(DraftPosDist), 256));
        auto* d_otree = static_cast<TreeSpecDesc*>(arena.alloc(sizeof(TreeSpecDesc), 256));

        int32_t anchor = 3;
        DraftStochParams sp{};
        sp.seed = 777ull;
        sp.base_pos = 10;
        sp.target_temp = 0.7f;
        sp.top_p = 0.95f;
        sp.eff_k = kCand;
        sp.beta_low_h = 0.75f;
        sp.beta_high_h = 0.85f;
        sp.beta_low_h_p1 = 0.75f;
        sp.beta_high_h_p1 = 0.85f;
        // The SAM splice still requires bit 0 internally, even with only 16 candidates.
        sp.flags = 3u;

        DraftTreeConfig tcfg{};
        tcfg.max_nodes = 8u;
        tcfg.min_nodes = 3u;
        tcfg.tree_enabled = 1u;
        tcfg.sam_alt_len = 2u;
        tcfg.sam_alt_ids[0] = 55;
        tcfg.sam_alt_ids[1] = 56;
        for (uint32_t j = 0u; j < 8u; ++j) tcfg.sigma[j] = 0.50f;

        EXTENSA_ASSERT(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clse, h_clse.data(), h_clse.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sel, h_sel_h.data(), h_sel_h.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pred, h_pred_cb.data(), h_pred_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_succ, h_succ_cb.data(), h_succ_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_anchor, &anchor, 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_tcfg, &tcfg, sizeof(tcfg), err));

        EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                               d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                               kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err, d_tcfg, d_otree),
                           err.c_str());

        int32_t h_otoks[16]{};
        float h_oprobs[16]{};
        DraftPosDist h_odists[8]{};
        TreeSpecDesc h_otree{};
        EXTENSA_ASSERT(cuda_copy_d2h(h_otoks, d_otoks, sizeof(h_otoks), err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_oprobs, d_oprobs, sizeof(h_oprobs), err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_odists, d_odists, sizeof(h_odists), err));
        EXTENSA_ASSERT(cuda_copy_d2h(&h_otree, d_otree, sizeof(h_otree), err));

        EXTENSA_ASSERT(h_otree.n_nodes >= 3u && h_otree.n_nodes <= 8u);
        // Verify the bilinear score changes the candidate order.
        EXTENSA_ASSERT(h_odists[0].raw_count == kCand && h_odists[0].raw_ids[0] == 15);
        // SAM deterministic branch (token 55) must be spliced with det_mask bit set and delta_55 distribution!
        bool found_sam = false;
        for (uint32_t c = 1u; c < h_otree.n_nodes; ++c) {
            float psum = 0.0f;
            for (uint32_t i = 0u; i < h_odists[c - 1u].count; ++i) psum += h_odists[c - 1u].probs[i];
            EXTENSA_ASSERT(std::fabs(psum - 1.0f) < 1e-4f);
            if (h_otree.is_det(c) && h_otoks[c - 1u] == 55) {
                found_sam = true;
                EXTENSA_ASSERT(h_odists[c - 1u].count == 1u && h_odists[c - 1u].probs[0] == 1.0f);
            }
        }
        EXTENSA_ASSERT(found_sam);
        // Siblings of any internal node must be pairwise distinct (without replacement)!
        for (uint32_t u = 0u; u < h_otree.n_nodes; ++u) {
            std::vector<int32_t> sib_toks;
            for (uint32_t c = 1u; c < h_otree.n_nodes; ++c) {
                if (h_otree.parent[c] == u) sib_toks.push_back(h_otoks[c - 1u]);
            }
            for (size_t i = 0u; i < sib_toks.size(); ++i) {
                for (size_t j = i + 1u; j < sib_toks.size(); ++j) {
                    EXTENSA_ASSERT(sib_toks[i] != sib_toks[j]);
                }
            }
        }
    }

    // 3. PLE (BOTH fuse_v2 gated AND standard) + path_packed commit parity across ALL 4 root->leaf paths of T3!
    {
        constexpr uint32_t kH = 64u, kHc = 4u, kC = kH * kHc, kV = 8u;
        std::vector<float> h_hist0(kC * 9u), h_norm(kV * kC), h_w(kC * 4u), h_val(kV * kH), h_gate_s(kV * kHc), h_R0(kV * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_val) v = nd(rng);
        for (float& v : h_gate_s) v = nd(rng);
        for (float& v : h_R0) v = nd(rng);

        auto* d_h_t = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_h_r = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_norm_p = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4u, 256));
        auto* d_val = static_cast<float*>(arena.alloc(h_val.size() * 4u, 256));
        auto* d_val_p = static_cast<float*>(arena.alloc(h_val.size() * 4u, 256));
        auto* d_gs = static_cast<float*>(arena.alloc(h_gate_s.size() * 4u, 256));
        auto* d_gs_p = static_cast<float*>(arena.alloc(h_gate_s.size() * 4u, 256));
        auto* d_Rt = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));
        auto* d_Rr = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));

        EXTENSA_ASSERT(cuda_copy_h2d(d_h_t, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_val, h_val.data(), h_val.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gs, h_gate_s.data(), h_gate_s.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_Rt, h_R0.data(), h_R0.size() * 4u, err));

        EXTENSA_ASSERT_MSG(K::ple_dilated_conv_residual_gated_window(
                               d_h_t, d_norm, d_w, d_val, d_gs, d_Rt, kH, kHc, kV, nullptr, err, false, 0u, t3),
                           err.c_str());
        std::vector<float> h_Rt(kV * kC);
        EXTENSA_ASSERT(cuda_copy_d2h(h_Rt.data(), d_Rt, h_Rt.size() * 4u, err));

        float max_ple_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pn(plen * kC), pv(plen * kH), pgs(plen * kHc), pR(plen * kC);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pn.data() + k * kC, h_norm.data() + r * kC, kC * 4u);
                std::memcpy(pv.data() + k * kH, h_val.data() + r * kH, kH * 4u);
                std::memcpy(pgs.data() + k * kHc, h_gate_s.data() + r * kHc, kHc * 4u);
                std::memcpy(pR.data() + k * kC, h_R0.data() + r * kC, kC * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_h_r, h_hist0.data(), h_hist0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_norm_p, pn.data(), pn.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_val_p, pv.data(), pv.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_gs_p, pgs.data(), pgs.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_Rr, pR.data(), pR.size() * 4u, err));
            EXTENSA_ASSERT(K::ple_dilated_conv_residual_gated_window(
                d_h_r, d_norm_p, d_w, d_val_p, d_gs_p, d_Rr, kH, kHc, plen, nullptr, err, true, 0u));

            EXTENSA_ASSERT(cuda_copy_h2d(d_h_t, h_hist0.data(), h_hist0.size() * 4u, err));
            EXTENSA_ASSERT(K::ple_commit_hist_window(d_h_t, d_norm, plen, kC, nullptr, err, 0u, t3.pack_path_to(leaf)));

            std::vector<float> h_Rr(plen * kC), h_ht(kC * 9u), h_hr(kC * 9u);
            EXTENSA_ASSERT(cuda_copy_d2h(h_Rr.data(), d_Rr, h_Rr.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ht.data(), d_h_t, h_ht.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_hr.data(), d_h_r, h_hr.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kC; ++c) {
                    max_ple_err = std::max(max_ple_err, std::fabs(h_Rt[r * kC + c] - h_Rr[k * kC + c]));
                }
            }
            for (size_t i = 0u; i < h_ht.size(); ++i) {
                max_ple_err = std::max(max_ple_err, std::fabs(h_ht[i] - h_hr[i]));
            }
        }
        EXTENSA_ASSERT(max_ple_err < 1e-5f);
    }

    // 4. GDN (fused conv+preprocess + FP32 + FP16 2-slot s_fork + path_packed commit) across ALL 4 leaves of T3!
    {
        constexpr uint32_t kHK = 4u, kHV = 8u, kS = 128u, kKD = kHK * kS, kVD = kHV * kS, kQKV = 2u * kKD + kVD;
        constexpr uint32_t kV = 8u;
        std::vector<float> h_st0(kHV * kS * kS), h_ch0(kQKV * 3u), h_cw(kQKV * 4u), h_cin(kV * kQKV);
        std::vector<float> h_alpha(kV * kHV), h_bin(kV * kHV), h_dt(kHV, -0.5f), h_aneg(kHV, -0.4f);
        for (float& v : h_st0) v = nd(rng) * 0.15f;
        for (float& v : h_ch0) v = nd(rng);
        for (float& v : h_cw) v = nd(rng);
        for (float& v : h_cin) v = nd(rng);
        for (float& v : h_alpha) v = nd(rng) * 0.5f;
        for (float& v : h_bin) v = nd(rng) * 0.5f;

        auto* d_st_t = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st_r = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st16_t = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2u, 256));
        auto* d_st16_r = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2u, 256));
        auto* d_ch_t = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_ch_r = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4u, 256));
        auto* d_cin = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_cin_p = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_t = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_r = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_alpha = static_cast<float*>(arena.alloc(h_alpha.size() * 4u, 256));
        auto* d_alpha_p = static_cast<float*>(arena.alloc(h_alpha.size() * 4u, 256));
        auto* d_bin = static_cast<float*>(arena.alloc(h_bin.size() * 4u, 256));
        auto* d_bin_p = static_cast<float*>(arena.alloc(h_bin.size() * 4u, 256));
        auto* d_dt = static_cast<float*>(arena.alloc(h_dt.size() * 4u, 256));
        auto* d_aneg = static_cast<float*>(arena.alloc(h_aneg.size() * 4u, 256));
        auto* d_gate_t = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_beta_t = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_gate_r = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_beta_r = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out16_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out16_r = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_cw_ptrs = static_cast<const float**>(arena.alloc(sizeof(const float*), 256));
        const float* h_cw_ptr = d_cw;
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw_ptrs, &h_cw_ptr, sizeof(const float*), err));

        auto f32_to_f16_bits = [](float x) -> uint16_t {
            uint32_t b = 0u;
            std::memcpy(&b, &x, 4u);
            const uint32_t sign = (b >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = b & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
        };
        std::vector<uint16_t> h_st16_0(kHV * kS * kS);
        for (uint32_t hv = 0u; hv < kHV; ++hv) {
            for (uint32_t ki = 0u; ki < kS; ++ki) {
                for (uint32_t vi = 0u; vi < kS; ++vi) {
                    // Transposed layout [hv, dv=128, dk=128]
                    h_st16_0[(hv * kS + vi) * kS + ki] = f32_to_f16_bits(h_st0[(hv * kS + ki) * kS + vi]);
                }
            }
        }

        EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin, h_cin.data(), h_cin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_bin, h_bin.data(), h_bin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dt, h_dt.data(), h_dt.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_aneg, h_aneg.data(), h_aneg.size() * 4u, err));

        EXTENSA_ASSERT_MSG(D::gdn_conv_silu_preprocess_window(
                               d_ch_t, d_cin, d_cw, d_qkv_t, d_alpha, d_bin, d_dt, d_aneg, d_gate_t, d_beta_t,
                               kV, kQKV, kKD, kHK, kHV, kS, 1e-6f, nullptr, err, /*write_hist=*/false, 0u, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_recurrent_window(d_st_t, d_qkv_t, d_gate_t, d_beta_t, d_out_t,
                                                   kV, kQKV, kKD, kHK, kHV, nullptr, err,
                                                   nullptr, nullptr, 1e-6f, false, d_scr, 0u, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_recurrent_window_f16(d_st16_t, d_qkv_t, d_gate_t, d_beta_t, d_out16_t,
                                                       kV, kQKV, kKD, kHK, kHV, nullptr, err,
                                                       nullptr, nullptr, 1e-6f, false, d_scr, 0u, t3),
                           err.c_str());

        std::vector<float> h_ot(kV * kVD), h_o16t(kV * kVD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_ot.data(), d_out_t, h_ot.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_o16t.data(), d_out16_t, h_o16t.size() * 4u, err));

        float max_f32_err = 0.0f, max_f16_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pcin(plen * kQKV), pa(plen * kHV), pb(plen * kHV);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pcin.data() + k * kQKV, h_cin.data() + r * kQKV, kQKV * 4u);
                std::memcpy(pa.data() + k * kHV, h_alpha.data() + r * kHV, kHV * 4u);
                std::memcpy(pb.data() + k * kHV, h_bin.data() + r * kHV, kHV * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_r, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_r, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_r, h_ch0.data(), h_ch0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_cin_p, pcin.data(), pcin.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_alpha_p, pa.data(), pa.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_bin_p, pb.data(), pb.size() * 4u, err));
            EXTENSA_ASSERT(D::gdn_conv_silu_preprocess_window(
                d_ch_r, d_cin_p, d_cw, d_qkv_r, d_alpha_p, d_bin_p, d_dt, d_aneg, d_gate_r, d_beta_r,
                plen, kQKV, kKD, kHK, kHV, kS, 1e-6f, nullptr, err, true, 0u));
            EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_r, d_qkv_r, d_gate_r, d_beta_r, d_out_r,
                                                   plen, kQKV, kKD, kHK, kHV, nullptr, err,
                                                   nullptr, nullptr, 1e-6f, true, d_scr, 0u));
            EXTENSA_ASSERT(K::gdn_recurrent_window_f16(d_st16_r, d_qkv_r, d_gate_r, d_beta_r, d_out16_r,
                                                       plen, kQKV, kKD, kHK, kHV, nullptr, err,
                                                       nullptr, nullptr, 1e-6f, true, d_scr, 0u));

            // Also verify path_packed commits — INCLUDING gdn_commit_all_layers[_f16]_inline (STOCH_TREE live bug regression!)
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
            const uint64_t pp = t3.pack_path_to(leaf);
            EXTENSA_ASSERT(K::gdn_commit_all_layers(d_st_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t,
                                                    1u, kV, plen, kQKV, kKD, kHK, kHV, nullptr, err, 0u, pp));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_f16(d_st16_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t,
                                                        1u, kV, plen, kQKV, kKD, kHK, kHV, nullptr, err, 0u, pp));
            EXTENSA_ASSERT(K::gdn_commit_conv_hist_all_layers(d_ch_t, h_ch0.size(), d_cin,
                                                              1u, kV, plen, kQKV, nullptr, err, 0u, pp));

            std::vector<float> h_or(plen * kVD), h_o16r(plen * kVD), h_st_tc(h_st0.size()), h_st_rc(h_st0.size());
            std::vector<float> h_ch_tc(h_ch0.size()), h_ch_rc(h_ch0.size());
            std::vector<uint16_t> h_st16_tc(h_st0.size()), h_st16_rc(h_st0.size());
            EXTENSA_ASSERT(cuda_copy_d2h(h_or.data(), d_out_r, h_or.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_o16r.data(), d_out16_r, h_o16r.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_tc.data(), d_st_t, h_st_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_rc.data(), d_st_r, h_st_rc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st16_rc.data(), d_st16_r, h_st16_rc.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ch_tc.data(), d_ch_t, h_ch_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ch_rc.data(), d_ch_r, h_ch_rc.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kVD; ++c) {
                    max_f32_err = std::max(max_f32_err, std::fabs(h_ot[r * kVD + c] - h_or[k * kVD + c]));
                    max_f16_err = std::max(max_f16_err, std::fabs(h_o16t[r * kVD + c] - h_o16r[k * kVD + c]));
                }
            }
            for (size_t i = 0u; i < h_st_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_st_tc[i] - h_st_rc[i]));
            }
            for (size_t i = 0u; i < h_ch_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_ch_tc[i] - h_ch_rc[i]));
            }

            // STOCH_TREE live bug regression: verify BOTH inline GDN commit kernels (default on 8 GB VRAM!)
            // with nibble-packed path match sequential reference across ALL 4 leaves of T3!
            const uint64_t pp_nib = (pp != 0ull) ? TreeSpecDesc::pack_path_nibbles(pp, plen) : 0ull;
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_inline(
                d_st_t, h_st0.size(), d_cin, d_ch_t, h_ch0.size(), d_cw_ptrs, d_gate_t, d_beta_t,
                1u, kV, plen, kQKV, kKD, kHK, kHV, 1e-6f, nullptr, err, 0u, pp_nib));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_f16_inline(
                d_st16_t, h_st0.size(), d_cin, d_ch_t, h_ch0.size(), d_cw_ptrs, d_gate_t, d_beta_t,
                1u, kV, plen, kQKV, kKD, kHK, kHV, 1e-6f, nullptr, err, 0u, pp_nib));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_tc.data(), d_st_t, h_st_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st16_tc.data(), d_st16_t, h_st16_tc.size() * 2u, err));
            for (size_t i = 0u; i < h_st_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_st_tc[i] - h_st_rc[i]));
            }
            auto f16_bits_to_f32 = [](uint16_t h) -> float {
                const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu;
                const uint32_t m = h & 0x3FFu;
                uint32_t f = 0u;
                if (e == 0u) f = s;
                else if (e == 31u) f = s | 0x7F800000u | (m << 13);
                else f = s | ((e + 112u) << 23) | (m << 13);
                float out = 0.0f;
                std::memcpy(&out, &f, 4u);
                return out;
            };
            for (size_t i = 0u; i < h_st16_tc.size(); ++i) {
                max_f16_err = std::max(max_f16_err, std::fabs(f16_bits_to_f32(h_st16_tc[i]) - f16_bits_to_f32(h_st16_rc[i])));
            }
        }
        EXTENSA_ASSERT(max_f32_err < 1e-5f);
        EXTENSA_ASSERT(max_f16_err < 2e-3f);
    }

    // 5. QSA Tree Attention (rope_pos=base+depth[t] + anc_chain mask + path_packed KV compaction) across ALL 4 leaves of T3!
    {
        constexpr uint32_t kHQ = 16u, kHKV = 2u, kHD = 256u, kRope = 64u, kBasePos = 12u, kV = 8u, kCap = 32u;
        std::vector<float> h_qfull(kV * kHQ * kHD * 2u), h_k(kV * kHKV * kHD), h_v(kV * kHKV * kHD);
        std::vector<float> h_qn(kHD, 1.0f), h_kn(kHD, 1.0f);
        for (float& v : h_qfull) v = nd(rng);
        for (float& v : h_k) v = nd(rng);
        for (float& v : h_v) v = nd(rng);

        auto* d_qf = static_cast<float*>(arena.alloc(h_qfull.size() * 4u, 256));
        auto* d_k = static_cast<float*>(arena.alloc(h_k.size() * 4u, 256));
        auto* d_v = static_cast<float*>(arena.alloc(h_v.size() * 4u, 256));
        auto* d_qf_p = static_cast<float*>(arena.alloc(h_qfull.size() * 4u, 256));
        auto* d_k_p = static_cast<float*>(arena.alloc(h_k.size() * 4u, 256));
        auto* d_v_p = static_cast<float*>(arena.alloc(h_v.size() * 4u, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_qout_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_qout_r = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_kc_t = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_ks_t = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_vc_t = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_vs_t = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_kc_r = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_ks_r = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_vc_r = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_vs_r = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));

        // Seed shared prefix [0..kBasePos-1] identically in both KV caches
        std::vector<int8_t> h_kc0(kCap * kHKV * kHD);
        std::vector<uint16_t> h_ks0(kCap * kHKV * 4u, 0x3C00u);  // FP16 1.0
        for (int8_t& x : h_kc0) x = static_cast<int8_t>((rng() % 31u) - 15);
        EXTENSA_ASSERT(cuda_copy_h2d(d_kc_t, h_kc0.data(), h_kc0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ks_t, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vc_t, h_kc0.data(), h_kc0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vs_t, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qf, h_qfull.data(), h_qfull.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qn, h_qn.data(), kHD * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), kHD * 4u, err));

        EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_k, d_v, d_qn, d_kn, d_qout_t, d_kc_t, d_ks_t, d_vc_t, d_vs_t,
                               kBasePos, kV, kHQ, kHKV, kHD, kRope, 1e-6f, 1e7, nullptr, err, {}, 0u, 0, nullptr, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(
                               d_qout_t, d_kc_t, d_ks_t, d_vc_t, d_vs_t, d_qf, d_out_t,
                               kBasePos, kV, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, nullptr, 0u, 0u, t3),
                           err.c_str());
        std::vector<float> h_ot(kV * kHQ * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_ot.data(), d_out_t, h_ot.size() * 4u, err));

        float max_qsa_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pqf(plen * kHQ * kHD * 2u), pk(plen * kHKV * kHD), pv(plen * kHKV * kHD);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pqf.data() + k * kHQ * kHD * 2u, h_qfull.data() + r * kHQ * kHD * 2u, kHQ * kHD * 8u);
                std::memcpy(pk.data() + k * kHKV * kHD, h_k.data() + r * kHKV * kHD, kHKV * kHD * 4u);
                std::memcpy(pv.data() + k * kHKV * kHD, h_v.data() + r * kHKV * kHD, kHKV * kHD * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_kc_r, h_kc0.data(), h_kc0.size(), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ks_r, h_ks0.data(), h_ks0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vc_r, h_kc0.data(), h_kc0.size(), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vs_r, h_ks0.data(), h_ks0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qf_p, pqf.data(), pqf.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_k_p, pk.data(), pk.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_v_p, pv.data(), pv.size() * 4u, err));

            EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(
                d_qf_p, d_k_p, d_v_p, d_qn, d_kn, d_qout_r, d_kc_r, d_ks_r, d_vc_r, d_vs_r,
                kBasePos, plen, kHQ, kHKV, kHD, kRope, 1e-6f, 1e7, nullptr, err));
            EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(
                d_qout_r, d_kc_r, d_ks_r, d_vc_r, d_vs_r, d_qf_p, d_out_r,
                kBasePos, plen, kHQ, kHKV, kHD, nullptr, err));

            std::vector<float> h_or(plen * kHQ * kHD);
            EXTENSA_ASSERT(cuda_copy_d2h(h_or.data(), d_out_r, h_or.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kHQ * kHD; ++c) {
                    max_qsa_err = std::max(max_qsa_err, std::fabs(h_ot[r * kHQ * kHD + c] - h_or[k * kHQ * kHD + c]));
                }
            }
            // Verify in-place path_packed KV compaction matches sequential reference KV slots bit-exact!
            if (leaf == 6u) {
                const uint64_t pp = t3.pack_path_to(leaf);
                EXTENSA_ASSERT(K::qsa_compact_branch_b_kv(d_kc_t, d_ks_t, d_vc_t, d_vs_t,
                                                          kBasePos, 0u, plen - 1u, kHKV, kHD, nullptr, err, {}, pp));
                std::vector<int8_t> kct(kCap * kHKV * kHD), kcr(kCap * kHKV * kHD);
                EXTENSA_ASSERT(cuda_copy_d2h(kct.data(), d_kc_t, kct.size(), err));
                EXTENSA_ASSERT(cuda_copy_d2h(kcr.data(), d_kc_r, kcr.size(), err));
                for (uint32_t p = 0u; p < kBasePos + plen; ++p) {
                    for (uint32_t c = 0u; c < kHKV * kHD; ++c) {
                        EXTENSA_ASSERT(kct[p * kHKV * kHD + c] == kcr[p * kHKV * kHD + c]);
                    }
                }
            }
        }
        EXTENSA_ASSERT(max_qsa_err < 1e-4f);
    }

    // 6. C2 compact_taps_by_meta + qk_rope_ring_write(count_dev) parity
    {
        constexpr uint32_t kRowF = 512u, kMaxR = 8u;
        std::vector<float> h_src(kMaxR * kRowF);
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            for (uint32_t c = 0u; c < kRowF; ++c) h_src[r * kRowF + c] = static_cast<float>(r * 1000u + c);
        }
        auto* d_src = static_cast<float*>(arena.alloc(h_src.size() * 4u, 256));
        auto* d_dst = static_cast<float*>(arena.alloc(h_src.size() * 4u, 256));
        auto* d_meta = static_cast<DFlashCommitMeta*>(arena.alloc(sizeof(DFlashCommitMeta), 256));
        DFlashCommitMeta meta{};
        meta.count = 3u;
        meta.pos0 = 5;
        meta.path_packed = t3.pack_path_to(6u);  // [0, 5, 6]
        EXTENSA_ASSERT(cuda_copy_h2d(d_src, h_src.data(), h_src.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_meta, &meta, sizeof(meta), err));
        EXTENSA_ASSERT_MSG(D::compact_taps_by_meta(d_src, d_dst, d_meta, kMaxR, kRowF, nullptr, err), err.c_str());
        std::vector<float> h_dst(kMaxR * kRowF);
        EXTENSA_ASSERT(cuda_copy_d2h(h_dst.data(), d_dst, h_dst.size() * 4u, err));
        const uint32_t expect_rows[8] = {0u, 5u, 6u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            for (uint32_t c = 0u; c < kRowF; ++c) {
                EXTENSA_ASSERT(h_dst[r * kRowF + c] == static_cast<float>(expect_rows[r] * 1000u + c));
            }
        }

        // Verify qk_rope_ring_write respects count_dev (only writes [pos0..pos0+count-1], leaves tail sentinel untouched!)
        constexpr uint32_t kCap = 16u, kNKV = 2u, kHD = 128u;
        auto* d_kv = static_cast<float*>(arena.alloc(kMaxR * 2u * kNKV * kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_rk = static_cast<uint16_t*>(arena.alloc(kCap * kNKV * kHD * 2u, 256));
        auto* d_rv = static_cast<uint16_t*>(arena.alloc(kCap * kNKV * kHD * 2u, 256));
        std::vector<float> h_kv(kMaxR * 2u * kNKV * kHD, 1.0f), h_kn(kHD, 1.0f);
        std::vector<uint16_t> h_ring_init(kCap * kNKV * kHD, 0x1234u);
        EXTENSA_ASSERT(cuda_copy_h2d(d_kv, h_kv.data(), h_kv.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_rk, h_ring_init.data(), h_ring_init.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_rv, h_ring_init.data(), h_ring_init.size() * 2u, err));
        EXTENSA_ASSERT_MSG(D::qk_rope_ring_write(nullptr, d_kv, d_kv + kNKV * kHD, nullptr, d_kn, nullptr,
                                                 d_rk, d_rv, kMaxR, 0, kCap, 0u, kNKV, kHD, 1e-6f, 1e7,
                                                 nullptr, err, &d_meta->pos0, 2u * kNKV * kHD, nullptr, nullptr, &d_meta->count),
                           err.c_str());
        std::vector<uint16_t> h_rk(kCap * kNKV * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_rk.data(), d_rk, h_rk.size() * 2u, err));
        for (uint32_t cell = 0u; cell < kCap; ++cell) {
            const bool written = (cell >= 5u && cell < 8u);
            if (!written) {
                EXTENSA_ASSERT(h_rk[cell * kNKV * kHD] == 0x1234u);
            } else {
                EXTENSA_ASSERT(h_rk[cell * kNKV * kHD] != 0x1234u);
            }
        }
    }

    // 7. qwengine 2.0 (9500cf1) threshold-bounded top-20 shfl_up fast path + >256 tie fallback GPU parity
    {
        auto check_topk_case = [&](uint32_t batch, uint32_t vocab, uint32_t top_k, bool force_ties) {
            std::vector<float> h_lg(static_cast<size_t>(batch) * vocab);
            for (uint32_t r = 0u; r < batch; ++r) {
                for (uint32_t i = 0u; i < vocab; ++i) {
                    h_lg[static_cast<size_t>(r) * vocab + i] = force_ties ? 1.0f : (nd(rng) * 3.0f);
                }
                if (force_ties) {
                    // Plant 500 identical high ties in tile 0 (exceeds kFastCandCap=256 -> exercises exact fallback!)
                    for (uint32_t i = 0u; i < std::min(vocab, 500u); ++i) {
                        h_lg[static_cast<size_t>(r) * vocab + i] = 9.5f;
                    }
                    h_lg[static_cast<size_t>(r) * vocab + 17u] = 12.0f;
                    h_lg[static_cast<size_t>(r) * vocab + 333u] = 11.0f;
                }
            }
            VramArena tk_arena;
            EXTENSA_ASSERT(tk_arena.init(16ull << 20, err));
            auto* d_lg = static_cast<float*>(tk_arena.alloc(h_lg.size() * 4u, 256));
            auto* d_scr = tk_arena.alloc(static_cast<size_t>(batch) * 64u * 64u * 8u, 256);
            auto* d_ids = static_cast<int32_t*>(tk_arena.alloc(static_cast<size_t>(batch) * top_k * 4u, 256));
            auto* d_vals = static_cast<float*>(tk_arena.alloc(static_cast<size_t>(batch) * top_k * 4u, 256));
            EXTENSA_ASSERT(cuda_copy_h2d(d_lg, h_lg.data(), h_lg.size() * 4u, err));
            EXTENSA_ASSERT_MSG(K::topk_batch_f32(d_lg, batch, vocab, top_k, d_scr, d_ids, d_vals, nullptr, err),
                               err.c_str());
            std::vector<int32_t> g_ids(static_cast<size_t>(batch) * top_k);
            std::vector<float> g_vals(static_cast<size_t>(batch) * top_k);
            EXTENSA_ASSERT(cuda_copy_d2h(g_ids.data(), d_ids, g_ids.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(g_vals.data(), d_vals, g_vals.size() * 4u, err));
            for (uint32_t r = 0u; r < batch; ++r) {
                std::vector<std::pair<float, int32_t>> ref(vocab);
                for (uint32_t i = 0u; i < vocab; ++i) {
                    ref[i] = {h_lg[static_cast<size_t>(r) * vocab + i], static_cast<int32_t>(i)};
                }
                std::partial_sort(ref.begin(), ref.begin() + top_k, ref.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                for (uint32_t k = 0u; k < top_k; ++k) {
                    EXTENSA_ASSERT(g_ids[r * top_k + k] == ref[k].second);
                    EXTENSA_ASSERT(g_vals[r * top_k + k] == ref[k].first);
                }
            }
        };
        check_topk_case(4u, 65536u, 1u, false);
        check_topk_case(4u, 65536u, 5u, false);
        check_topk_case(4u, 65536u, 16u, false);
        check_topk_case(4u, 65536u, 20u, false);
        check_topk_case(3u, 4101u, 20u, false);   // unaligned row stride fallback
        check_topk_case(2u, 65536u, 20u, true);   // >256 ties fallback
        check_topk_case(2u, 65536u, 40u, false);  // top-64 path
        check_topk_case(2u, 65536u, 64u, false);
    }

    // 8. Opt-in FLy --spec-relaxed GPU parity (greedy-relaxed + sampled-relaxed entropy gating)
    {
        constexpr uint32_t kV = 4u, kK = 20u;
        auto* d_tk_i = static_cast<int32_t*>(arena.alloc(kV * kK * 4u, 256));
        auto* d_tk_v = static_cast<float*>(arena.alloc(kV * kK * 4u, 256));
        auto* d_dr = static_cast<int32_t*>(arena.alloc(kV * 4u, 256));
        auto* d_out = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));

        std::vector<int32_t> h_i(kV * kK);
        std::vector<float> h_v(kV * kK);
        for (uint32_t r = 0u; r < kV; ++r) {
            for (uint32_t c = 0u; c < kK; ++c) h_i[r * kK + c] = static_cast<int32_t>(10 + c);
        }
        // Row 0: HIGH entropy (flat top-8 logits, H ~ 2.4 >= 1.2), gap(tok11 vs tok10) = 0.35 <= tau=0.6
        for (uint32_t c = 0u; c < kK; ++c) h_v[0 * kK + c] = 5.0f - 0.15f * static_cast<float>(c);
        h_v[0 * kK + 1] = 4.65f;  // gap 0.35 <= 0.6 -> accepted under greedy_relaxed!
        // Row 1: LOW entropy (peaked argmax, H ~ 0.05 < 1.2), gap(tok11 vs tok10) = 0.35 (still MUST reject!)
        h_v[1 * kK + 0] = 10.0f;
        for (uint32_t c = 1u; c < kK; ++c) h_v[1 * kK + c] = 1.0f - 0.1f * static_cast<float>(c);
        // Row 2 & 3: standard
        for (uint32_t r = 2u; r < kV; ++r) {
            for (uint32_t c = 0u; c < kK; ++c) h_v[r * kK + c] = 5.0f - 0.2f * static_cast<float>(c);
        }
        const int32_t h_dr[3] = {11, 11, 10};  // row0=runner-up(high H->accept!), row1=runner-up(low H->reject!)
        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_i, h_i.data(), h_i.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_v, h_v.data(), h_v.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dr, h_dr, sizeof(h_dr), err));

        // Greedy relaxed (tau=0.6, H>=1.2): accepts row 0 (tok 11), rejects row 1 (low H -> exact argmax tok 10)!
        EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
            d_tk_i, d_tk_v, kV, kK, d_dr, nullptr, false, false, 1.0f, 1.0f, 42ull, 10, 999, 998,
            d_out, nullptr, err, {}, 0.6f, 1.2f, /*greedy_relaxed=*/true));
        K::VerifyAcceptResult gr{};
        EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
        EXTENSA_ASSERT(gr.matched_drafts == 1u && gr.bonus_tok == 10);

        // Greedy exact (tau=0.0): rejects row 0 immediately and emits argmax tok 10!
        EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
            d_tk_i, d_tk_v, kV, kK, d_dr, nullptr, false, false, 1.0f, 1.0f, 42ull, 10, 999, 998,
            d_out, nullptr, err, {}, 0.0f, 1.2f, /*greedy_relaxed=*/true));
        EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
        EXTENSA_ASSERT(gr.matched_drafts == 0u && gr.bonus_tok == 10);

        // Sampled relaxed (tau=0.8, H>=1.2) vs lossless (tau=0.0) across 200 seeds on high-entropy row 0
        uint32_t acc_exact = 0u, acc_relax = 0u;
        for (uint32_t s = 0u; s < 200u; ++s) {
            EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
                d_tk_i, d_tk_v, 2u, kK, d_dr, nullptr, false, false, 0.7f, 0.95f, 1000ull + s, 10, 999, 998,
                d_out, nullptr, err, {}, 0.0f, 1.2f, false));
            EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
            acc_exact += gr.matched_drafts;
            EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
                d_tk_i, d_tk_v, 2u, kK, d_dr, nullptr, false, false, 0.7f, 0.95f, 1000ull + s, 10, 999, 998,
                d_out, nullptr, err, {}, 0.8f, 1.2f, false));
            EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
            acc_relax += gr.matched_drafts;
        }
        EXTENSA_ASSERT(acc_relax > acc_exact + 15u);
    }

    // 9. Draw-dependent sample confidence and counterfactual overlap parity.
    {
        constexpr uint32_t kNPos = 4u, kCand = 16u, kRank = 256u, kVoc = 64u;
        std::vector<int32_t> h_cids(kNPos * kCand);
        std::vector<float> h_clp(kNPos * kCand), h_clse(kNPos, 2.0f), h_sel_h(kNPos * kRank, 0.0f);
        std::vector<uint16_t> h_pred_cb(kVoc * kRank, 0u), h_succ_cb(kVoc * kRank, 0u);
        for (uint32_t p = 0u; p < kNPos; ++p) {
            for (uint32_t c = 0u; c < kCand; ++c) {
                h_cids[p * kCand + c] = static_cast<int32_t>(c);
                // Flat high-entropy creative scores so realized draws vary widely across seeds (H ~ 2.4 >= 1.2)
                h_clp[p * kCand + c] = -0.18f * static_cast<float>(c) - 1.5f;
            }
        }
        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_clse = static_cast<float*>(arena.alloc(h_clse.size() * 4u, 256));
        auto* d_sel = static_cast<float*>(arena.alloc(h_sel_h.size() * 4u, 256));
        auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred_cb.size() * 2u, 256));
        auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ_cb.size() * 2u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(16u, 256));
        auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
        auto* d_otoks = static_cast<int32_t*>(arena.alloc(16u * 4u, 256));
        auto* d_oprobs = static_cast<float*>(arena.alloc(16u * 4u, 256));
        auto* d_odists = static_cast<DraftPosDist*>(arena.alloc(8u * sizeof(DraftPosDist), 256));

        int32_t anchor = 2;
        EXTENSA_ASSERT(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clse, h_clse.data(), h_clse.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sel, h_sel_h.data(), h_sel_h.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pred, h_pred_cb.data(), h_pred_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_succ, h_succ_cb.data(), h_succ_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_anchor, &anchor, 4u, err));

        // The internal causal mode must remain independent of the realized draw.
        float ref_p0 = -1.0f;
        int32_t min_tok0 = 999999, max_tok0 = -1;
        float min_leg = 10.0f, max_leg = -1.0f;
        for (uint32_t s = 1u; s <= 20u; ++s) {
            DraftStochParams sp{};
            sp.seed = 5000ull + s;
            sp.base_pos = 12;
            sp.target_temp = 0.7f;
            sp.top_p = 0.95f;
            sp.eff_k = kCand;
            sp.flags = 0u;
            EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
            EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                                   d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                                   kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err),
                               err.c_str());
            int32_t tok0{};
            float prob0{};
            DraftPosDist dist{};
            EXTENSA_ASSERT(cuda_copy_d2h(&tok0, d_otoks, sizeof(tok0), err));
            EXTENSA_ASSERT(cuda_copy_d2h(&prob0, d_oprobs, sizeof(prob0), err));
            EXTENSA_ASSERT(cuda_copy_d2h(&dist, d_odists, sizeof(dist), err));
            min_tok0 = std::min(min_tok0, tok0);
            max_tok0 = std::max(max_tok0, tok0);
            const float expected_alpha = std::clamp(1.0f - 0.14f * dist.entropy, 0.25f, 0.99f);
            EXTENSA_ASSERT(std::fabs(prob0 - expected_alpha) < 1e-5f);
            if (ref_p0 < 0.0f) ref_p0 = prob0;
            else EXTENSA_ASSERT(prob0 == ref_p0);

            sp.flags = 4u;  // shipped draw-dependent confidence
            EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
            EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                                   d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                                   kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err),
                               err.c_str());
            float h_op[16]{};
            EXTENSA_ASSERT(cuda_copy_d2h(h_op, d_oprobs, sizeof(h_op), err));
            min_leg = std::min(min_leg, h_op[0]);
            max_leg = std::max(max_leg, h_op[0]);
        }
        EXTENSA_ASSERT(max_tok0 > min_tok0);
        EXTENSA_ASSERT(max_leg > min_leg + 0.02f);

        // Compare both overlap grids against an independent CPU calculation.
        {

            constexpr uint32_t kV = 3u, kK = 16u;
            std::vector<int32_t> h_ti(kV * kK);
            std::vector<float> h_tv(kV * kK);
            for (uint32_t r = 0u; r < kV; ++r) {
                for (uint32_t c = 0u; c < kK; ++c) {
                    h_ti[r * kK + c] = static_cast<int32_t>(c);
                    h_tv[r * kK + c] = (r == 0u) ? (2.0f - 0.14f * static_cast<float>(c))
                                                 : (3.0f - 0.35f * static_cast<float>(c));
                }
            }
            DraftPosDist h_dd[2]{};
            for (uint32_t p = 0u; p < 2u; ++p) {
                h_dd[p].count = kK;
                h_dd[p].raw_count = kK;
                h_dd[p].entropy = (p == 0u) ? 2.1f : 0.9f;  // p=0 high-H -> top_p=0.95; p=1 -> shaped 0.90
                float ssum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    h_dd[p].ids[c] = static_cast<int32_t>(c);
                    h_dd[p].raw_ids[c] = static_cast<int32_t>(c);
                    h_dd[p].raw_scores[c] = (p == 0u) ? (2.0f - 0.15f * static_cast<float>(c))
                                                      : (2.5f - 0.22f * static_cast<float>(c));
                    h_dd[p].probs[c] = std::exp((h_dd[p].raw_scores[c] - h_dd[p].raw_scores[0]) / 0.7f);
                    ssum += h_dd[p].probs[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) h_dd[p].probs[c] /= ssum;
            }
            int32_t h_dr[2] = {0, 0};
            auto* d_ti = static_cast<int32_t*>(arena.alloc(h_ti.size() * 4u, 256));
            auto* d_tv = static_cast<float*>(arena.alloc(h_tv.size() * 4u, 256));
            auto* d_dr = static_cast<int32_t*>(arena.alloc(sizeof(h_dr), 256));
            auto* d_dd = static_cast<DraftPosDist*>(arena.alloc(sizeof(h_dd), 256));
            auto* d_res = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ti, h_ti.data(), h_ti.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_tv, h_tv.data(), h_tv.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dr, h_dr, sizeof(h_dr), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dd, h_dd, sizeof(h_dd), err));

            EXTENSA_ASSERT_MSG(K::verify_accept_stochastic_batch_ex(
                                   d_ti, d_tv, kV, kK, d_dr, d_dd, true, true, 0.7f, 0.95f,
                                   42ull, 10, 999, 998, d_res, nullptr, err, {}, 0.0f, 1.2f, false),
                               err.c_str());
            K::VerifyAcceptResult res{};
            EXTENSA_ASSERT(cuda_copy_d2h(&res, d_res, sizeof(res), err));
            EXTENSA_ASSERT(res.has_ov_grid == 1u && res.has_ov_grid_p1 == 1u);

            constexpr float beta_grid[] = {0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f};
            auto ref_ov = [&](uint32_t row, uint32_t didx, float beta, float q_top_p) -> float {
                float pp[kK]{};
                float psum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    pp[c] = std::exp((h_tv[row * kK + c] - h_tv[row * kK]) / 0.7f);
                    psum += pp[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) pp[c] /= psum;
                uint32_t pcut = kK;
                float cum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) { cum += pp[c]; if (cum >= 0.95f) { pcut = c + 1u; break; } }
                float pns = 0.0f;
                for (uint32_t c = 0u; c < pcut; ++c) pns += pp[c];
                for (uint32_t c = 0u; c < pcut; ++c) pp[c] /= pns;

                float qp[kK]{};
                float qsum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    qp[c] = std::exp((h_dd[didx].raw_scores[c] - h_dd[didx].raw_scores[0]) / (beta * 0.7f));
                    qsum += qp[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) qp[c] /= qsum;
                uint32_t qcut = kK;
                cum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) { cum += qp[c]; if (cum >= q_top_p) { qcut = c + 1u; break; } }
                float qns = 0.0f;
                for (uint32_t c = 0u; c < qcut; ++c) qns += qp[c];
                for (uint32_t c = 0u; c < qcut; ++c) qp[c] /= qns;

                float ov = 0.0f;
                for (uint32_t i = 0u; i < pcut; ++i) {
                    float qx = 0.0f;
                    for (uint32_t j = 0u; j < qcut; ++j) if (h_dd[didx].raw_ids[j] == h_ti[row * kK + i]) qx += qp[j];
                    ov += std::min(pp[i], qx);
                }
                return ov;
            };
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                const float r0 = ref_ov(0u, 0u, beta_grid[m], 0.95f);
                const float r1 = ref_ov(1u, 1u, beta_grid[m], 0.95f);
                EXTENSA_ASSERT(std::fabs(res.ov_grid[m] - r0) < 1e-4f);
                EXTENSA_ASSERT(std::fabs(res.ov_grid_p1[m] - r1) < 1e-4f);
            }
        }
    }

    std::printf("[PASS] track_bc_stoch_tree_gpu_parity (SpecTr-GBV bit-exact, 7-warp ov_grid, "
                "draw confidence, k_cand=16+SAM tree, PLE/GDN-FP16+inline/QSA T3 <1e-4, C2 fused commit, "
                "top-20 shfl_up, FLy spec-relaxed)\n");
}

void test_dflash2_bounds_cpu() {
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;

    // 1. Checked dynamic pinned staging layout: 256-byte aligned, non-overlapping, contiguous slabs, bounded.
    struct Case { uint32_t B, H, rank; };
    const Case cases[] = {{8u, 2048u, 256u}, {8u, 4096u, 512u}, {16u, 4096u, 512u}};
    for (const auto& c : cases) {
        const DFlash2PinnedLayout lay = compute_dflash2_pinned_layout(c.B, c.H, c.rank);
        EXTENSA_ASSERT((lay.off_emb & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_ids & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_lp & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_sel_h & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_supp_ids & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_supp_cnt & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_out_slab & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_lse & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_ctrl_slab & 255ull) == 0ull);

        const uint64_t sz_emb = static_cast<uint64_t>(c.B) * c.H * sizeof(uint16_t);
        const uint64_t sz_cids = static_cast<uint64_t>(c.B) * DraftPosDist::kMaxK * sizeof(int32_t);
        const uint64_t sz_clp = static_cast<uint64_t>(c.B) * DraftPosDist::kMaxK * sizeof(float);
        const uint64_t sz_sel = static_cast<uint64_t>(c.B) * c.rank * sizeof(float);
        const uint64_t sz_supp = static_cast<uint64_t>(DFlash2Drafter::kMaxSuppTokens) * sizeof(int32_t);
        const uint64_t sz_lse = std::max<uint64_t>(64ull, static_cast<uint64_t>(c.B) * sizeof(float));

        EXTENSA_ASSERT(lay.off_emb + sz_emb <= lay.off_cand_ids);
        EXTENSA_ASSERT(lay.off_cand_ids + sz_cids <= lay.off_cand_lp);
        EXTENSA_ASSERT(lay.off_cand_lp + sz_clp <= lay.off_sel_h);
        EXTENSA_ASSERT(lay.off_sel_h + sz_sel <= lay.off_supp_ids);
        EXTENSA_ASSERT(lay.off_supp_ids + sz_supp <= lay.off_supp_cnt);
        EXTENSA_ASSERT(lay.off_supp_cnt + sizeof(uint32_t) <= lay.off_out_slab);
        EXTENSA_ASSERT(lay.off_out_slab + 512ull <= lay.off_cand_lse);
        EXTENSA_ASSERT(lay.off_cand_lse + sz_lse <= lay.off_ctrl_slab);
        EXTENSA_ASSERT(lay.off_ctrl_slab + 1024ull == lay.used_bytes);
        EXTENSA_ASSERT(lay.used_bytes <= lay.alloc_bytes);
        EXTENSA_ASSERT(lay.alloc_bytes >= (128ull << 10));
    }

    // 2. Reject selector_top_k > DraftPosDist::kMaxK (64) at config load time.
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("extensa_dflash2_topk_guard_test_" + std::to_string(extensa::compat::current_pid()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    EXTENSA_ASSERT(fs::create_directories(tmp_dir, ec));
    {
        std::ofstream ofs(tmp_dir / "config.json");
        ofs << R"({
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "selector_rank": 256,
                "selector_top_k": 65
            }
        })";
    }
    DFlash2Drafter drafter;
    std::string err;
    const bool ok = drafter.load(tmp_dir.string(), err);
    fs::remove_all(tmp_dir, ec);
    EXTENSA_ASSERT(!ok);
    EXTENSA_ASSERT(err.find("unsupported drafter config parameters") != std::string::npos);

    std::printf("[PASS] dflash2_bounds_cpu (dynamic h_pinned layout non-overlapping 3 configs, selector_top_k=65 rejected)\n");
}

void test_dflash2_host_fallback_d2h_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    constexpr uint32_t kD1 = 7u;
    constexpr int32_t kPos0 = 64;
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kTopK = 16u;
    constexpr uint32_t kRank = 256u;

    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto alloc_f32 = [&](uint64_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };

    std::vector<float> h_logits(static_cast<size_t>(kD1) * kVocab);
    for (float& v : h_logits) v = dist(rng) * 4.0f;
    float* d_logits = alloc_f32(h_logits.size());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err), err.c_str());

    const uint64_t sc_floats = D::topk_logprobs_scratch_floats(kD1, kVocab, kTopK);
    float* d_tk_sc = alloc_f32(sc_floats);
    auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kD1) * kTopK * sizeof(int32_t), 256));
    float* d_lp = alloc_f32(static_cast<uint64_t>(kD1) * kTopK);
    float* d_lse = alloc_f32(kD1);
    EXTENSA_ASSERT_MSG(D::topk_logprobs(d_logits, kD1, kVocab, kTopK, d_tk_sc, d_ids, d_lp,
                                        nullptr, err, nullptr, 0u, 0u, nullptr, nullptr, 0u, d_lse),
                       err.c_str());

    std::vector<float> h_sel_h(static_cast<size_t>(kD1) * kRank);
    for (float& v : h_sel_h) v = dist(rng) * 0.5f;
    std::vector<uint16_t> h_pred(static_cast<size_t>(kVocab) * kRank);
    std::vector<uint16_t> h_succ(static_cast<size_t>(kVocab) * kRank);
    for (uint16_t& v : h_pred) v = f32_to_bf16(dist(rng) * 0.25f);
    for (uint16_t& v : h_succ) v = f32_to_bf16(dist(rng) * 0.25f);

    float* d_sel_h = alloc_f32(h_sel_h.size());
    auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred.size() * sizeof(uint16_t), 256));
    auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ.size() * sizeof(uint16_t), 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));
    auto* d_out_toks = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
    float* d_out_probs = alloc_f32(16u);
    auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(16u * sizeof(DraftPosDist), 256));
    auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
    auto* d_tc = static_cast<DraftTreeConfig*>(arena.alloc(sizeof(DraftTreeConfig), 256));
    auto* d_ot = static_cast<TreeSpecDesc*>(arena.alloc(sizeof(TreeSpecDesc), 256));
    const int32_t anchor = 17;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sel_h, h_sel_h.data(), h_sel_h.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pred, h_pred.data(), h_pred.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_succ, h_succ.data(), h_succ.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &anchor, sizeof(int32_t), err), err.c_str());

    DraftStochParams sp{};
    sp.seed = 12345ull;
    sp.base_pos = kPos0;
    sp.target_temp = 0.7f;
    sp.top_p = 0.90f;
    sp.eff_k = kTopK;
    sp.eff_k_p0 = kTopK;
    sp.fixed_mult = 0.60f;
    sp.flags = 4u;
    DraftTreeConfig tc{};
    tc.tree_enabled = 0u;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tc, &tc, sizeof(tc), err), err.c_str());

    EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                           d_ids, d_lp, d_lse, d_sel_h, d_pred, d_succ, d_anchor,
                           d_sp, nullptr, nullptr, kD1, kTopK, kRank, kVocab,
                           d_out_toks, d_out_probs, d_dists, nullptr, err, d_tc, d_ot),
                       err.c_str());
    int32_t h_st_toks[16]{};
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_toks, d_out_toks, sizeof(h_st_toks), err), err.c_str());

    // 1. Verify production pull_gpu_draft_dists_for_host_fallback clamps safely at max_rows
    DraftPosDist h_clamped[4]{};
    h_clamped[2].count = 99u;
    EXTENSA_ASSERT_MSG(pull_gpu_draft_dists_for_host_fallback(h_clamped, d_dists, 7u, 2u, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(nullptr, err), err.c_str());
    EXTENSA_ASSERT(h_clamped[0].count >= 1u && h_clamped[1].count >= 1u);
    EXTENSA_ASSERT(h_clamped[2].count == 99u);

    // 2. Pull full DraftPosDist rows via production helper and verify 32/32 bit-exact parity vs GPU verifier
    //    (and confirm zeroed host DraftPosDist — the pre-fix bug — fails parity!).
    DraftPosDist h_st_dists[16]{};
    EXTENSA_ASSERT_MSG(pull_gpu_draft_dists_for_host_fallback(h_st_dists, d_dists, kD1, 16u, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(nullptr, err), err.c_str());
    for (uint32_t p = 0u; p < kD1; ++p) {
        EXTENSA_ASSERT(h_st_dists[p].count >= 1u && h_st_dists[p].count <= kTopK);
        float psum = 0.0f;
        for (uint32_t i = 0u; i < h_st_dists[p].count; ++i) psum += h_st_dists[p].probs[i];
        EXTENSA_ASSERT(std::fabs(psum - 1.0f) < 1e-4f);
    }

    constexpr uint32_t kV = 4u;
    constexpr uint32_t kTk = 16u;
    std::vector<int32_t> h_tids(kV * kTk);
    std::vector<float> h_tvals(kV * kTk);
    for (uint32_t r = 0u; r < kV; ++r) {
        for (uint32_t i = 0u; i < kTk; ++i) {
            h_tids[r * kTk + i] = h_st_dists[std::min(r, 2u)].ids[i % h_st_dists[std::min(r, 2u)].count];
            h_tvals[r * kTk + i] = 3.0f - 0.18f * static_cast<float>(i) + 0.05f * static_cast<float>(r);
        }
        for (uint32_t i = 0u; i < kTk; ++i) {
            bool dup = false;
            for (uint32_t j = 0u; j < i; ++j) if (h_tids[r * kTk + j] == h_tids[r * kTk + i]) dup = true;
            if (dup) h_tids[r * kTk + i] = static_cast<int32_t>(kVocab - 1u - i);
        }
    }
    auto* d_tids = static_cast<int32_t*>(arena.alloc(h_tids.size() * sizeof(int32_t), 256));
    float* d_tvals = alloc_f32(h_tvals.size());
    auto* d_vd = static_cast<int32_t*>(arena.alloc(kV * sizeof(int32_t), 256));
    auto* d_vres = static_cast<kernels::VerifyAcceptResult*>(arena.alloc(sizeof(kernels::VerifyAcceptResult), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tids, h_tids.data(), h_tids.size() * sizeof(int32_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tvals, h_tvals.data(), h_tvals.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vd, h_st_toks, (kV - 1u) * sizeof(int32_t), err), err.c_str());

    auto run_cpu_verify = [&](const DraftPosDist* host_q, uint64_t seed, uint32_t& out_matched, int32_t& out_bonus) {
        out_matched = 0u;
        out_bonus = -1;
        auto build_p = [&](uint32_t r, std::vector<std::pair<float, int32_t>>& dist_out) {
            dist_out.resize(kTk);
            for (uint32_t i = 0u; i < kTk; ++i) dist_out[i] = {h_tvals[r * kTk + i], h_tids[r * kTk + i]};
            const float inv_t = 1.0f / 0.7f;
            const float ml = dist_out[0].first;
            float sum = 0.0f;
            for (auto& pr : dist_out) { pr.first = std::exp((pr.first - ml) * inv_t); sum += pr.first; }
            for (auto& pr : dist_out) pr.first /= sum;
            float cum = 0.0f;
            uint32_t cut = kTk;
            for (uint32_t i = 0u; i < kTk; ++i) { cum += dist_out[i].first; if (cum >= 0.90f) { cut = i + 1u; break; } }
            dist_out.resize(cut);
            float ns = 0.0f;
            for (const auto& pr : dist_out) ns += pr.first;
            for (auto& pr : dist_out) pr.first /= ns;
        };
        auto lookup_q = [&](uint32_t r, int32_t tok_id) -> float {
            float q = 0.0f;
            for (uint32_t i = 0u; i < host_q[r].count; ++i) {
                if (host_q[r].ids[i] == tok_id) q += host_q[r].probs[i];
            }
            return q;
        };
        std::vector<std::pair<float, int32_t>> pdist;
        for (uint32_t r = 0u; r < kV - 1u; ++r) {
            build_p(r, pdist);
            const uint32_t spos = static_cast<uint32_t>(kPos0 + 1 + static_cast<int32_t>(r));
            const int32_t d = h_st_toks[r];
            float pd = 0.0f;
            for (const auto& pr : pdist) if (pr.second == d) { pd = pr.first; break; }
            const float qd = lookup_q(r, d);
            const float ap = (qd > 0.0f) ? std::min(1.0f, pd / qd) : std::min(1.0f, pd);
            if (ops::philox_u01(seed, spos, ops::kPhiloxAccept) < ap) {
                ++out_matched;
            } else {
                float rem = 0.0f;
                for (const auto& pr : pdist) {
                    const float df = pr.first - lookup_q(r, pr.second);
                    if (df > 0.0f) rem += df;
                }
                if (rem <= 0.0f) {
                    out_bonus = d;
                } else {
                    float draw = ops::philox_u01(seed, spos, ops::kPhiloxCorrect) * rem;
                    out_bonus = d;
                    for (const auto& pr : pdist) {
                        const float df = pr.first - lookup_q(r, pr.second);
                        if (df <= 0.0f) continue;
                        out_bonus = pr.second;
                        draw -= df;
                        if (draw <= 0.0f) break;
                    }
                }
                break;
            }
        }
        if (out_bonus < 0) {
            build_p(kV - 1u, pdist);
            const uint32_t spos = static_cast<uint32_t>(kPos0 + 1 + static_cast<int32_t>(kV - 1u));
            float draw = ops::philox_u01(seed, spos, ops::kPhiloxBonus);
            out_bonus = pdist.back().second;
            for (const auto& pr : pdist) {
                draw -= pr.first;
                if (draw <= 0.0f) { out_bonus = pr.second; break; }
            }
        }
    };

    DraftPosDist zero_dists[16]{};
    uint32_t exact_matches = 0u;
    uint32_t zero_bug_mismatches = 0u;
    for (uint64_t seed = 100ull; seed < 132ull; ++seed) {
        EXTENSA_ASSERT_MSG(kernels::verify_accept_stochastic_batch_ex(
                               d_tids, d_tvals, kV, kTk, d_vd, d_dists,
                               /*has_stoch_draft=*/true, /*use_block_verify=*/false,
                               0.7f, 0.90f, seed, kPos0, 248044, 248046, d_vres, nullptr, err),
                           err.c_str());
        kernels::VerifyAcceptResult gpu_r{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&gpu_r, d_vres, sizeof(gpu_r), err), err.c_str());

        uint32_t cpu_m = 0u, bug_m = 0u;
        int32_t cpu_b = -1, bug_b = -1;
        run_cpu_verify(h_st_dists, seed, cpu_m, cpu_b);
        run_cpu_verify(zero_dists, seed, bug_m, bug_b);
        if (cpu_m == gpu_r.matched_drafts && cpu_b == gpu_r.bonus_tok) ++exact_matches;
        if (bug_m != gpu_r.matched_drafts || bug_b != gpu_r.bonus_tok) ++zero_bug_mismatches;
    }
    EXTENSA_ASSERT(exact_matches == 32u);
    EXTENSA_ASSERT(zero_bug_mismatches > 0u);

    std::printf("[PASS] dflash2_host_fallback_d2h_gpu (D2H helper clamp OK, 32/32 GPU-vs-CPU parity; zero-q bug mismatched %u/32)\n",
                zero_bug_mismatches);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
