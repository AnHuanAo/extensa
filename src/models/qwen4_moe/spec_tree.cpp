#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace extensa::models::qwen4_moe {

bool stoch_calib_enabled() {
    const char* env = std::getenv("EXTENSA_STOCH_CALIB");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

bool stoch_kcand32_enabled() {
    const char* env = std::getenv("EXTENSA_STOCH_KCAND32");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool stoch_tree_enabled() {
    const char* env = std::getenv("EXTENSA_STOCH_TREE");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool stoch_ema_enabled() {
    const char* env = std::getenv("EXTENSA_STOCH_EMA");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return stoch_calib_enabled();
}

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
                                                 int32_t eot_id) {
    constexpr uint32_t kMaxN = TreeSpecDesc::kMaxNodes;
    constexpr uint32_t kMaxK = DraftPosDist::kMaxK;
    TreeVerifyHostResult out{};
    const uint32_t n = std::min<uint32_t>(std::max<uint32_t>(tree.n_nodes, 1u), kMaxN);

    auto lookup_q_norm = [&](uint32_t child_node, int32_t tok_id) -> double {
        if (child_node == 0u || child_node >= n) return 0.0;
        if (tree.is_det(child_node) || draft_dists == nullptr) {
            return (tok_id == node_toks[child_node]) ? 1.0 : 0.0;
        }
        const DraftPosDist& qd = draft_dists[child_node - 1u];
        const uint32_t cnt = std::min<uint32_t>(qd.count, kMaxK);
        if (cnt == 0u) return (tok_id == node_toks[child_node]) ? 1.0 : 0.0;
        double sum_all = 0.0;
        double match = 0.0;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const double p = static_cast<double>(qd.probs[i]);
            sum_all += p;
            if (qd.ids[i] == tok_id) match += p;
        }
        return (sum_all > 0.0) ? (match / sum_all) : 0.0;
    };

    auto sample_from_weights = [&](uint32_t node, const double* w, double total_w, uint32_t sample_pos,
                                   uint32_t purpose, uint32_t sub_seq) -> int32_t {
        const uint32_t pc = std::min<uint32_t>(target_cnts[node], kMaxK);
        const int32_t* ids = target_ids + static_cast<size_t>(node) * target_stride;
        if (pc == 0u) return -1;
        if (total_w <= 1e-15) {
            // Exact fallback to normalized target p_node
            const float* ps = target_probs + static_cast<size_t>(node) * target_stride;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq));
            int32_t pick = ids[pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(ps[i]);
                if (draw <= 0.0) { pick = ids[i]; break; }
            }
            return pick;
        }
        double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq)) * total_w;
        int32_t chosen = ids[0];
        for (uint32_t i = 0u; i < pc; ++i) {
            if (w[i] <= 0.0) continue;
            chosen = ids[i];
            draw -= w[i];
            if (draw <= 0.0) break;
        }
        return chosen;
    };

    double w_buf[kMaxN][kMaxK]{};
    double cur_W[kMaxN]{};
    uint8_t rem_children[kMaxN]{};

    auto init_node = [&](uint32_t u, double r_u) {
        const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
        const float* ps = target_probs + static_cast<size_t>(u) * target_stride;
        double sum = 0.0;
        for (uint32_t i = 0u; i < pc; ++i) {
            w_buf[u][i] = r_u * static_cast<double>(ps[i]);
            sum += w_buf[u][i];
        }
        cur_W[u] = sum;
        rem_children[u] = tree.child_mask[u];
    };

    auto apply_child_reject = [&](uint32_t u, uint32_t c) {
        const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
        const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
        double Z = 0.0;
        for (uint32_t i = 0u; i < pc; ++i) {
            const double qx = lookup_q_norm(c, ids[i]);
            const double diff = w_buf[u][i] - qx;
            w_buf[u][i] = (diff > 0.0) ? diff : 0.0;
            Z += w_buf[u][i];
        }
        // Exact vocabulary-wide identity: Zbar = sum_y max(0, q_c(y) - w_u(y)) = (1 - W_u) + Z
        const double Zbar = (1.0 - cur_W[u]) + Z;
        if (Zbar > 1e-15 && Z > 0.0) {
            const double inv_zb = 1.0 / Zbar;
            for (uint32_t i = 0u; i < pc; ++i) w_buf[u][i] *= inv_zb;
            cur_W[u] = Z * inv_zb;
        } else {
            for (uint32_t i = 0u; i < pc; ++i) w_buf[u][i] = 0.0;
            cur_W[u] = 0.0;
        }
    };

    uint32_t win_u = 0u;
    int32_t bonus_tok = -1;

    if (use_block_verify) {
        // Exact iterative DFS SpecTr-GBV / Traversal Verification (Sun et al. Alg 6 + Sequoia without-replacement)
        init_node(0u, 1.0);
        uint32_t u = 0u;
        for (;;) {
            if (rem_children[u] != 0u) {
                uint32_t c = 0u;
                while (((rem_children[u] >> c) & 1u) == 0u) ++c;
                rem_children[u] &= static_cast<uint8_t>(~(1u << c));

                const int32_t xc = node_toks[c];
                const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
                const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
                double wc = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    if (ids[i] == xc) { wc = w_buf[u][i]; break; }
                }
                const double qc = lookup_q_norm(c, xc);
                const double r_c = (qc > 0.0) ? std::min(1.0, wc / qc) : 0.0;
                if (r_c <= 0.0) {
                    apply_child_reject(u, c);
                    continue;
                }
                init_node(c, r_c);
                u = c;
            } else {
                const double Wu = cur_W[u];
                const double U = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(tree.depth[u])),
                                    ops::kPhiloxTreeAccept, u));
                if (u == 0u || U < Wu) {
                    win_u = u;
                    bonus_tok = sample_from_weights(
                        u, w_buf[u], Wu,
                        static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                        ops::kPhiloxTreeCorrect, u);
                    break;
                }
                const uint32_t c = u;
                u = tree.parent[c];
                apply_child_reject(u, c);
            }
        }
    } else {
        // Exact Top-Down Sequoia without-replacement residual verification
        uint32_t u = 0u;
        for (;;) {
            init_node(u, 1.0);
            uint8_t cm = tree.child_mask[u];
            bool accepted_child = false;
            while (cm != 0u) {
                uint32_t c = 0u;
                while (((cm >> c) & 1u) == 0u) ++c;
                cm &= static_cast<uint8_t>(~(1u << c));

                const int32_t xc = node_toks[c];
                const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
                const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
                double wc = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    if (ids[i] == xc) { wc = w_buf[u][i]; break; }
                }
                const double qc = lookup_q_norm(c, xc);
                const double a = (qc > 0.0) ? std::min(1.0, wc / qc) : 0.0;
                const double U = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                    ops::kPhiloxTreeAccept, c));
                if (U < a) {
                    u = c;
                    accepted_child = true;
                    break;
                }
                apply_child_reject(u, c);
            }
            if (!accepted_child) {
                win_u = u;
                bonus_tok = sample_from_weights(
                    u, w_buf[u], cur_W[u],
                    static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                    ops::kPhiloxTreeCorrect, u);
                break;
            }
        }
    }

    const uint32_t d = tree.depth[win_u];
    out.matched_drafts = d;
    out.accepted = d + 1u;
    out.win_leaf = win_u;
    out.bonus_tok = bonus_tok;
    out.stopped_on_eos = 0u;
    for (uint32_t k = 1u; k <= d; ++k) {
        const uint32_t node = tree.anc(win_u, k);
        const int32_t dt = node_toks[node];
        out.win_tokens[k - 1u] = dt;
        if (dt == eos_id || dt == eot_id) {
            out.matched_drafts = k;
            out.accepted = k + 1u;
            out.win_leaf = node;
            out.stopped_on_eos = 1u;
            out.bonus_tok = -1;
            break;
        }
    }
    out.win_path_packed = tree.pack_path_to(out.win_leaf);
    return out;
}

}  // namespace extensa::models::qwen4_moe
