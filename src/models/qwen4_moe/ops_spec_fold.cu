// Module: Wave 5A device-indirect speculative accept & state-fold kernels.
// Siblings (reference impls kept bit-exact): ops_gdn.cu (GDN ReplaySSM commit), ops_hc_ple.cu
//   (verify_accept_stochastic_kernel, ple_commit_hist_window_kernel), ops_qsa_decode.cu
//   (qsa_compact_branch_b_kv_kernel), ops_qsa_indexer.cu (qsa_indexer_append_k_window_kernel),
//   engine_decode_spec.cpp (greedy accept + host clamp/commit), dflash2.cpp (defer_commit meta).
// Entry points: spec_fold_* launchers declared in extensa/models/qwen4_moe/ops_spec_fold.hpp.
// Targets: sm_61/sm_75/sm_86/sm_89/sm_120a + Windows MSVC. Pure standard CUDA C++ (FP8 quantization
//   uses only the portable __nv_cvt_float_to_fp8 intrinsic shared with ops_qsa_indexer.cu; no
//   __nv_fp8 types, no Blackwell-only PTX, no std::min/std::max in device code). EXTENSA_ASSERT
//   host-only. Every kernel is launched via pdl_launch (programmatic stream serialization on
//   CC>=9), so each kernel calls ::extensa::pdl_wait() first and ::extensa::pdl_trigger() last.

#include "ops_qsa_common.cuh"

#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"

#include <string>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;
using namespace qsa_internal;

namespace {

// ---------------------------------------------------------------------------
// Local bit-exact mirrors of ops_gdn.cu anonymous-namespace FP16 state helpers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 sf_unpack_f16x4_u2_f32x4(uint2 u) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint2 sf_pack_f32x4_f16x4_u2(float4 v) {
    return make_uint2(pack_f32x2_f16x2_u32(v.x, v.y), pack_f32x2_f16x2_u32(v.z, v.w));
}
__device__ __forceinline__ float sf_reduce4_halfwarp(float p0, float p1, float p2, float p3, uint32_t l16) {
    const bool hi8 = (l16 & 8u) != 0u;
    const float k0 = (hi8 ? p2 : p0) + __shfl_xor_sync(0xffffffffu, hi8 ? p0 : p2, 8);
    const float k1 = (hi8 ? p3 : p1) + __shfl_xor_sync(0xffffffffu, hi8 ? p1 : p3, 8);
    const bool hi4 = (l16 & 4u) != 0u;
    float acc = (hi4 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, hi4 ? k0 : k1, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    return acc;
}

// Device-indirect commit selectors shared by the GDN/PLE fold kernels and both accept kernels.
// branch_b_start mirrors engine_decode_spec.cpp L1327 exactly:
//   (!active_tree.has_branch() && win_branch == 1 && accepted > 1) ? V_A : 0
// Tree mode (incl. 2-branch trees) commits via path_packed and must never use branch_b_start:
// win_branch is captured before the max_accept/tool-close clamp while win_path_packed is
// recomputed after it, so win_path_packed == 0 does NOT imply "no branch". path_packed is
// byte-packed except the inline-conv GDN kernel which consumes 4-bit nibble packing
// (TreeSpecDesc::pack_path_nibbles).
__device__ __forceinline__ uint32_t sf_branch_b_start(uint32_t win_branch, uint32_t accepted,
                                                      const VerifyAcceptParams* __restrict__ params) {
    return (!params->tree.has_branch() && win_branch == 1u && accepted > 1u) ? params->V_A : 0u;
}

// Publish the deferred-commit meta. The fused DFlash2 commit graph only processes kCommitBatch=8
// rows (dflash2.cpp draft(); dflash2_ops.cu applies min(max_rows, count)), so when accepted > 8
// the meta is published as count=0 + pad[0]=1 (overflow flag): the host/graph must fall back to
// the unfused commit()/flush_pending_commit path instead of silently dropping rows 8+.
__device__ __forceinline__ void sf_write_commit_meta(DFlashCommitMeta* __restrict__ out_commit,
                                                     uint32_t accepted, int32_t base_pos,
                                                     uint64_t path_packed, uint32_t branch_b_start) {
    const uint32_t overflow = (accepted > 8u) ? 1u : 0u;
    out_commit->count = overflow ? 0u : accepted;
    out_commit->pos0 = base_pos;
    out_commit->path_packed = path_packed;
    out_commit->branch_b_start = branch_b_start;
    out_commit->pad[0] = overflow;
    out_commit->pad[1] = 0u;
    out_commit->pad[2] = 0u;
}

// ---------------------------------------------------------------------------
// 1. Greedy linear + 2-branch accept (engine_decode_spec.cpp L1026-1050 + L1301-1318).
//    1 CTA x 32 threads; thread 0 runs the inherently sequential match scan.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
verify_accept_greedy_dev_kernel(const int32_t* __restrict__ argmax_ids,
                                const VerifyAcceptParams* __restrict__ params,
                                VerifyAcceptResult* __restrict__ out_res,
                                DFlashCommitMeta* __restrict__ out_commit,
                                int32_t* __restrict__ out_anchor_pos,
                                DraftStochParams* __restrict__ out_stoch) {
    ::extensa::pdl_wait();
    if (threadIdx.x != 0u) return;
    const uint32_t V_A = params->V_A;
    const uint32_t V_B = params->V_B;
    const int32_t* __restrict__ vids = params->verify_ids;

    uint32_t matched = 0u;
    int32_t bonus_tok = -1;
    uint32_t win_branch = 0u;
    // V_A > 1 guard: an anchor-only Branch-A (V_A == 1) has no A draft at vids[1]; vids[1] is
    // then the Branch-B head and must not be swallowed by the linear arm.
    if (V_A > 1u && argmax_ids[0] == vids[1]) {
        // Linear: verify row r predicts draft_ids[r] == vids[r+1]; bonus row = V_A-1.
        for (uint32_t r = 0u; r + 1u < V_A; ++r) {
            if (argmax_ids[r] == vids[r + 1u]) {
                ++matched;
            } else {
                bonus_tok = argmax_ids[r];
                break;
            }
        }
        if (bonus_tok < 0) bonus_tok = argmax_ids[V_A - 1u];
    } else if (V_B > 0u && argmax_ids[0] == vids[V_A]) {
        // 2-branch: row 0 predicts Branch-B head; B row r lives at verify row V_A + r.
        win_branch = 1u;
        matched = 1u;
        for (uint32_t r = 1u; r < V_B; ++r) {
            if (argmax_ids[V_A + r - 1u] == vids[V_A + r]) {
                ++matched;
            } else {
                bonus_tok = argmax_ids[V_A + r - 1u];
                break;
            }
        }
        if (bonus_tok < 0) bonus_tok = argmax_ids[V_A + V_B - 1u];
    } else {
        bonus_tok = argmax_ids[0];
    }

    // Host clamp (L1301-1303) + authoritative EOS/EOT/stop_tool_close scan (L1304-1318).
    if (params->max_accept > 0u && matched >= params->max_accept) {
        matched = params->max_accept - 1u;
    }
    uint32_t accepted = matched + 1u;
    uint32_t stopped = 0u;
    int32_t stop_tok = -1;
    int32_t win_tokens[8]{};
    const int32_t stop_tool_close = params->stop_tool_close_id;
    for (uint32_t i = 0u; i < matched; ++i) {
        const int32_t dt = (win_branch == 1u) ? vids[V_A + i] : vids[i + 1u];
        if (i < 8u) win_tokens[i] = dt;
        if (dt == params->eos_id || dt == params->eot_id ||
            (stop_tool_close >= 0 && dt == stop_tool_close)) {
            accepted = i + 1u;
            stopped = 1u;
            stop_tok = dt;
            break;
        }
    }
    if (stopped) bonus_tok = -1;

    out_res->matched_drafts = matched;
    out_res->accepted = accepted;
    out_res->bonus_tok = bonus_tok;
    out_res->stopped_on_eos = stopped;
    out_res->win_branch = win_branch;
    out_res->win_leaf = matched;  // unused downstream for greedy (no tree); kept consistent
    out_res->win_path_packed = 0ull;
    for (uint32_t i = 0u; i < 8u; ++i) out_res->win_tokens[i] = win_tokens[i];

    if ((params->flags & 1u) != 0u) {
        const uint32_t branch_b_commit = sf_branch_b_start(win_branch, accepted, params);
        if (out_commit != nullptr) {
            sf_write_commit_meta(out_commit, accepted, params->base_pos, out_res->win_path_packed,
                                 branch_b_commit);
        }
        if (out_anchor_pos != nullptr) {
            out_anchor_pos[0] = params->base_pos + static_cast<int32_t>(accepted);
            // "Clamp on EOS": when the round stopped on EOS/EOT/tool-close the next anchor is the
            // stop token itself, never the -1 bonus sentinel.
            out_anchor_pos[1] = stopped ? stop_tok : bonus_tok;
        }
        if (out_stoch != nullptr) {
            out_stoch->base_pos = params->base_pos + static_cast<int32_t>(accepted);
        }
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2. Stochastic accept (mirrors ops_hc_ple.cu verify_accept_stochastic_kernel L1881-2486).
//    Scalars + live tree (incl. det_mask) read from params_dev; draft ids from params->verify_ids+1.
//    dual_shaping_ema is a retired toggle hardcoded false (dflash2.cpp L620), so shaped_top_p == top_p.
//    1 CTA x 256 threads.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
verify_accept_stochastic_dev_kernel(const int32_t* __restrict__ tk_ids,
                                    const float* __restrict__ tk_vals,
                                    const DraftPosDist* __restrict__ draft_dists,
                                    const VerifyAcceptParams* __restrict__ params,
                                    VerifyAcceptResult* __restrict__ out_res,
                                    DFlashCommitMeta* __restrict__ out_commit,
                                    int32_t* __restrict__ out_anchor_pos,
                                    DraftStochParams* __restrict__ out_stoch) {
    ::extensa::pdl_wait();
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];
    __shared__ double s_w[TreeSpecDesc::kMaxNodes][kMaxK];
    // Wave 5B spill fix (REG 127 / STACK 592 -> 0): the five per-thread arrays below used to
    // live in local memory because every index is dynamic. Each is owned by a single thread
    // (tid 0 for the accept walk) or one slot per warp (s_qp, slot = wid), so shared memory
    // removes the spill with zero extra synchronization and zero arithmetic change -- the
    // loads/stores, order and RNG consumption are identical to the local-memory version.
    __shared__ float s_qp[8][kMaxK];                        // warps 1..7 counterfactual overlap
    __shared__ int32_t s_win_tokens[8];                     // tid 0 winning-path tokens
    __shared__ double s_cur_W[TreeSpecDesc::kMaxNodes];     // tid 0 tree-walk weights
    __shared__ uint8_t s_rem_children[TreeSpecDesc::kMaxNodes];  // tid 0 tree child masks
    __shared__ double s_rho[kMaxV + 1u];                    // tid 0 block-verify residuals
    // Wave 5B spill fix: params->tree used to be copied into a 64-byte per-thread local struct
    // whose fields are dynamically indexed (child_mask[u], depth[u], parent[c], anc_packed[node]),
    // forcing ptxas to cache it in local memory. Thread 0 loads it into shared once; the
    // __syncthreads() after the p-grid setup publishes it before the first read (is_tree_mode).
    __shared__ TreeSpecDesc s_tree;

    const uint32_t V = params->V;
    const uint32_t eff_k = params->eff_k;
    const uint64_t seed = params->seed;
    const int32_t base_pos = params->base_pos;
    const int32_t eos_id = params->eos_id;
    const int32_t eot_id = params->eot_id;
    const int32_t stop_tool_close = params->stop_tool_close_id;
    const bool has_stoch_draft = (params->has_stoch_draft != 0u);
    const bool use_block_verify = (params->use_block_verify != 0u);
    const bool greedy_relaxed = (params->greedy_relaxed != 0u);
    const uint32_t branch_b_dist_src = params->branch_b_dist_src;
    const uint32_t V_A = params->V_A;
    const float temperature = params->temperature;
    const float top_p = params->top_p;
    const float spec_relaxed_tau = params->spec_relaxed_tau;
    const float spec_relaxed_entropy = params->spec_relaxed_entropy;
    // Retired toggle (dual_shaping_ema_enabled() == false): legacy beta grid + raw top_p on q.
    constexpr bool dual_shaping_ema = false;

    // draft_ids[r] == verify_ids[r+1] (verify_ids[0] is the anchor).
    const int32_t* __restrict__ draft_ids = params->verify_ids + 1;

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;   // 0..31
    if (tid == 0u) s_tree = params->tree;  // single load; published by the p-grid __syncthreads()
    const TreeSpecDesc& tree = s_tree;
    const float inv_t = greedy_relaxed ? 1.0f : (1.0f / fmaxf(temperature, 1e-6f));
    const float eff_top_p = greedy_relaxed ? 1.0f : top_p;

    // 1. All 8 warps build exact normalized target distributions p_0 .. p_{V-1} in parallel.
    for (uint32_t r = wid; r < V; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            const float ml = tk_vals[base];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                s_p_ids[r][i] = tk_ids[base + i];
                const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                s_p_probs[r][i] = ex;
                sum += ex;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) s_p_probs[r][i] *= inv_sum;

            uint32_t cut = eff_k;
            if (eff_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_p_probs[r][i];
                    if (cum >= eff_top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
            }
            s_p_cnt[r] = cut;
        }
    }
    __syncthreads();

    const uint32_t n_draft = (V > 0u) ? (V - 1u) : 0u;
    const bool is_tree_mode = (tree.n_nodes > 1u && tree.n_nodes <= TreeSpecDesc::kMaxNodes && tree.has_branch());

    // 2. B1: Warps 1..7 compute 7-grid counterfactual overlap for BOTH p=0 AND p>=1.
    if (wid >= 1u && wid <= 7u && lane == 0u) {
        const uint32_t m = wid - 1u;
        // Wave 5B spill fix: the old constexpr kLegacyBetaGrid[7]/kDualBetaGrid[7] arrays were
        // dynamically indexed by m and materialized into local memory. A select chain over the
        // same exact float constants (m = wid-1 is 0..6) is bit-identical and register-only.
        const float beta_m = dual_shaping_ema
                                 ? (m == 0u ? 0.45f : m == 1u ? 0.55f : m == 2u ? 0.65f
                                    : m == 3u ? 0.75f : m == 4u ? 0.85f : m == 5u ? 0.95f : 1.05f)
                                 : (m == 0u ? 0.55f : m == 1u ? 0.65f : m == 2u ? 0.75f
                                    : m == 3u ? 0.85f : m == 4u ? 0.95f : m == 5u ? 1.05f : 1.15f);
        const float inv_dt = 1.0f / fmaxf(beta_m * temperature, 1e-4f);

        auto compute_ov = [&](uint32_t target_row, uint32_t dist_idx) -> float {
            if (!has_stoch_draft || draft_dists == nullptr || target_row >= V || dist_idx >= n_draft) return 0.0f;
            const DraftPosDist& qd = draft_dists[dist_idx];
            const uint32_t rk = min(qd.raw_count, kMaxK);
            if (rk == 0u) return 0.0f;
            const float max_s = qd.raw_scores[0];
            float* qp = s_qp[wid];  // per-warp slot; was a local float qp[kMaxK] (spill)
            float qsum = 0.0f;
            for (uint32_t i = 0u; i < rk; ++i) {
                qp[i] = expf((qd.raw_scores[i] - max_s) * inv_dt);
                qsum += qp[i];
            }
            const float inv_qs = (qsum > 0.0f) ? (1.0f / qsum) : (1.0f / static_cast<float>(rk));
            for (uint32_t i = 0u; i < rk; ++i) qp[i] *= inv_qs;
            const float eff_q_top_p =
                (dual_shaping_ema && !(dist_idx == 0u && qd.entropy >= 1.2f)) ? top_p : top_p;
            uint32_t qcut = rk;
            if (eff_q_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < rk; ++i) {
                    cum += qp[i];
                    if (cum >= eff_q_top_p) {
                        qcut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < qcut; ++i) nsum += qp[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < qcut; ++i) qp[i] *= inv_n;
                }
            }
            const uint32_t pc = s_p_cnt[target_row];
            float ov = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const int32_t pid = s_p_ids[target_row][i];
                float qx = 0.0f;
                for (uint32_t j = 0u; j < qcut; ++j) {
                    if (qd.raw_ids[j] == pid) qx += qp[j];
                }
                ov += fminf(s_p_probs[target_row][i], qx);
            }
            return ov;
        };

        out_res->ov_grid[m] = compute_ov(0u, 0u);
        const bool p1_valid = (V >= 3u) && (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u)));
        out_res->ov_grid_p1[m] = p1_valid ? compute_ov(1u, 1u) : 0.0f;
    }

    // 3. Thread 0 runs exact Token-Level / Block Verify (linear) OR Sequoia + SpecTr-GBV (tree).
    if (tid == 0u) {
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };

        // branch_b_dist_src offset lookup: Branch-B node c reads proposal slot
        // branch_b_dist_src + (c - V_A) instead of c - 1 (eliminates copy_draft_dist_slot D2D).
        auto lookup_q_sum = [&](uint32_t dist_row, uint32_t draft_row, int32_t tok_id) -> double {
            if (!has_stoch_draft || draft_dists == nullptr) return (tok_id == draft_ids[draft_row]) ? 1.0 : 0.0;
            const DraftPosDist& qd = draft_dists[dist_row];
            const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
            if (cnt == 0u) return (tok_id == draft_ids[draft_row]) ? 1.0 : 0.0;
            double sum_all = 0.0;
            double s = 0.0;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const double p = static_cast<double>(qd.probs[i]);
                sum_all += p;
                if (qd.ids[i] == tok_id) s += p;
            }
            return (sum_all > 0.0) ? (s / sum_all) : 0.0;
        };
        auto lookup_q = [&](uint32_t r, int32_t tok_id) -> double {
            return lookup_q_sum(r, r, tok_id);
        };

        auto row_entropy = [&](uint32_t r) -> float {
            const uint32_t pc = s_p_cnt[r];
            float H = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const float pj = s_p_probs[r][i];
                if (pj > 1e-12f) H -= pj * __logf(pj);
            }
            return H;
        };
        const bool relaxed = (spec_relaxed_tau > 0.0f);
        const double relax_boost = relaxed ? exp(static_cast<double>(spec_relaxed_tau)) : 1.0;
        const float greedy_ratio_min = relaxed ? expf(-spec_relaxed_tau) : 1.0f;

        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq = 0u) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };

        auto sample_from_w = [&](uint32_t r, double total_w, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            if (total_w <= 1e-15) return sample_from_p(r, sample_pos, purpose, sub_seq);
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq)) * total_w;
            int32_t chosen = s_p_ids[r][0];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_w[r][i] <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= s_w[r][i];
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q(r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q(r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        uint32_t accepted = 1u;
        int32_t bonus_tok = -1;
        uint32_t stopped_on_eos = 0u;
        uint32_t win_leaf = 0u;
        uint32_t win_branch = 0u;
        uint64_t win_path_packed = 0ull;
        int32_t* win_tokens = s_win_tokens;  // was int32_t win_tokens[8]{} (spill)
        for (uint32_t i = 0u; i < 8u; ++i) win_tokens[i] = 0;  // keep the {} zero-init semantics
        int32_t rej_tok = -1;
        uint32_t rej_row = 0u;

        if (n_draft == 0u) {
            bonus_tok = greedy_relaxed
                            ? s_p_ids[0][0]
                            : sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (greedy_relaxed) {
            if (is_tree_mode) {
                const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
                uint32_t u = 0u;
                for (;;) {
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    const int32_t top1 = s_p_ids[u][0];
                    uint32_t chosen_c = 0u;
                    for (uint8_t m = cm; m != 0u;) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        m &= static_cast<uint8_t>(~(1u << c));
                        if (draft_ids[c - 1u] == top1) {
                            chosen_c = c;
                            break;
                        }
                    }
                    if (chosen_c == 0u && relaxed && cm != 0u && row_entropy(u) >= spec_relaxed_entropy) {
                        const float min_p = s_p_probs[u][0] * greedy_ratio_min;
                        for (uint8_t m = cm; m != 0u;) {
                            const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                            m &= static_cast<uint8_t>(~(1u << c));
                            const float pd = static_cast<float>(lookup_p(u, draft_ids[c - 1u]));
                            if (pd > 0.0f && pd >= min_p) {
                                chosen_c = c;
                                break;
                            }
                        }
                    }
                    if (chosen_c != 0u) {
                        u = chosen_c;
                    } else {
                        win_leaf = u;
                        bonus_tok = top1;
                        break;
                    }
                }
                const uint32_t d = tree.depth[win_leaf];
                matched = d;
                accepted = d + 1u;
                for (uint32_t k = 1u; k <= d; ++k) {
                    const uint32_t node = tree.anc(win_leaf, k);
                    const int32_t dt = draft_ids[node - 1u];
                    win_tokens[k - 1u] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = k;
                        accepted = k;
                        win_leaf = tree.anc(win_leaf, k - 1u);
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
                win_path_packed = tree.pack_path_to(win_leaf);
                win_branch = (win_path_packed != 0ull) ? 1u : 0u;
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const int32_t d = draft_ids[r];
                    const int32_t top1 = s_p_ids[r][0];
                    if (d == top1) {
                        ++matched;
                        continue;
                    }
                    if (relaxed && row_entropy(r) >= spec_relaxed_entropy) {
                        const float pd = static_cast<float>(lookup_p(r, d));
                        if (pd > 0.0f && pd >= s_p_probs[r][0] * greedy_ratio_min) {
                            ++matched;
                            continue;
                        }
                    }
                    bonus_tok = top1;
                    break;
                }
                if (bonus_tok < 0) bonus_tok = s_p_ids[n_draft][0];
                accepted = matched + 1u;
                win_leaf = matched;
                for (uint32_t i = 0u; i < matched; ++i) {
                    const int32_t dt = draft_ids[i];
                    if (i < 8u) win_tokens[i] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = i + 1u;
                        accepted = i + 1u;
                        win_leaf = i;
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
            }
        } else if (is_tree_mode) {
            const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
            double* cur_W = s_cur_W;                // was double cur_W[kMaxNodes]{} (spill)
            uint8_t* rem_children = s_rem_children;  // was uint8_t rem_children[kMaxNodes]{} (spill)
            for (uint32_t u = 0u; u < TreeSpecDesc::kMaxNodes; ++u) {
                cur_W[u] = 0.0;
                rem_children[u] = 0u;
            }

            auto lookup_tree_q = [&](uint32_t child_node, int32_t tok_id) -> double {
                if (child_node == 0u || child_node >= n) return 0.0;
                const uint32_t r = child_node - 1u;
                if (tree.is_det(child_node) || !has_stoch_draft || draft_dists == nullptr) {
                    return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
                }
                const uint32_t dist_row =
                    (branch_b_dist_src != 0u && child_node >= V_A)
                        ? (branch_b_dist_src + (child_node - V_A))
                        : r;
                return lookup_q_sum(dist_row, r, tok_id);
            };

            auto init_node = [&](uint32_t u, double r_u) {
                const uint32_t pc = s_p_cnt[u];
                double sum = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    s_w[u][i] = r_u * static_cast<double>(s_p_probs[u][i]);
                    sum += s_w[u][i];
                }
                cur_W[u] = sum;
                rem_children[u] = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
            };

            auto apply_child_reject = [&](uint32_t u, uint32_t c) {
                const uint32_t pc = s_p_cnt[u];
                double Z = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    const double qx = lookup_tree_q(c, s_p_ids[u][i]);
                    const double diff = s_w[u][i] - qx;
                    s_w[u][i] = (diff > 0.0) ? diff : 0.0;
                    Z += s_w[u][i];
                }
                const double Zbar = (1.0 - cur_W[u]) + Z;
                if (Zbar > 1e-15 && Z > 0.0) {
                    const double inv_zb = 1.0 / Zbar;
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] *= inv_zb;
                    cur_W[u] = Z * inv_zb;
                } else {
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] = 0.0;
                    cur_W[u] = 0.0;
                }
            };

            if (use_block_verify && !relaxed) {
                init_node(0u, 1.0);
                uint32_t u = 0u;
                for (;;) {
                    if (rem_children[u] != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(rem_children[u])) - 1);
                        rem_children[u] &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        const double r_c = (qc > 0.0) ? fmin(1.0, wc / qc) : 0.0;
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
                            win_leaf = u;
                            bonus_tok = sample_from_w(
                                u, Wu,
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
                uint32_t u = 0u;
                for (;;) {
                    init_node(u, 1.0);
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    bool acc_child = false;
                    while (cm != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
                        cm &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        double accept_scale = 1.0;
                        if (relaxed && wc > 0.0 && row_entropy(u) >= spec_relaxed_entropy) {
                            accept_scale = relax_boost;
                        }
                        const double a = (qc > 0.0) ? fmin(1.0, (wc * accept_scale) / qc) : 0.0;
                        const double U = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                            ops::kPhiloxTreeAccept, c));
                        if (U < a) {
                            u = c;
                            acc_child = true;
                            break;
                        }
                        apply_child_reject(u, c);
                    }
                    if (!acc_child) {
                        win_leaf = u;
                        bonus_tok = sample_from_w(
                            u, cur_W[u],
                            static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                            ops::kPhiloxTreeCorrect, u);
                        break;
                    }
                }
            }

            const uint32_t d = tree.depth[win_leaf];
            matched = d;
            accepted = d + 1u;
            for (uint32_t k = 1u; k <= d; ++k) {
                const uint32_t node = tree.anc(win_leaf, k);
                const int32_t dt = draft_ids[node - 1u];
                win_tokens[k - 1u] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = k;
                    accepted = k;
                    win_leaf = tree.anc(win_leaf, k - 1u);
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            win_path_packed = tree.pack_path_to(win_leaf);
            win_branch = (win_path_packed != 0ull) ? 1u : 0u;

            const uint8_t rej_cm = tree.child_mask[win_leaf] & static_cast<uint8_t>((1u << n) - 1u);
            if (!stopped_on_eos && rej_cm != 0u) {
                const uint32_t rc = static_cast<uint32_t>(__ffs(static_cast<int>(rej_cm)) - 1);
                rej_row = rc;
                rej_tok = draft_ids[rc - 1u];
            }
        } else {
            if (use_block_verify && has_stoch_draft && !relaxed) {
                double* rho = s_rho;  // was double rho[kMaxV + 1] (spill); every read is a written entry
                rho[0] = 1.0;
                for (uint32_t j = 0u; j < n_draft; ++j) {
                    const int32_t d = draft_ids[j];
                    const double pd = lookup_p(j, d);
                    const double qd = lookup_q(j, d);
                    rho[j + 1u] = (qd > 0.0) ? fmin(1.0, rho[j] * (pd / qd)) : 0.0;
                }

                bool resolved = false;
                const double u_full = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                    ops::kPhiloxAccept, 1u));
                if (u_full < rho[n_draft]) {
                    matched = n_draft;
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                    resolved = true;
                }

                if (!resolved) {
                    for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                        const uint32_t iu = static_cast<uint32_t>(i);
                        const double ri = rho[iu];
                        if (ri <= 0.0) continue;
                        const uint32_t pc = s_p_cnt[iu];
                        double z = 0.0;
                        for (uint32_t k = 0u; k < pc; ++k) {
                            const double qx = lookup_q(iu, s_p_ids[iu][k]);
                            const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                            if (diff > 0.0) z += diff;
                        }
                        const double zbar = z + (1.0 - ri);
                        const double u_i = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                        if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                            matched = iu;
                            bonus_tok = sample_residual(iu, ri, draft_ids[iu],
                                                        static_cast<uint32_t>(base_pos + 1 + i));
                            resolved = true;
                            break;
                        }
                    }
                }

                if (!resolved) {
                    matched = 0u;
                    bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
                }
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                    const int32_t d = draft_ids[r];
                    const double pd = lookup_p(r, d);
                    const double qd = lookup_q(r, d);
                    double accept_scale = 1.0;
                    if (relaxed && pd > 0.0 && row_entropy(r) >= spec_relaxed_entropy) {
                        accept_scale = relax_boost;
                    }
                    const double accept_prob = (qd > 0.0) ? fmin(1.0, (pd * accept_scale) / qd)
                                                          : fmin(1.0, pd * accept_scale);
                    if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                        ++matched;
                    } else {
                        bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                        break;
                    }
                }
                if (bonus_tok < 0) {
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                }
            }

            accepted = matched + 1u;
            win_leaf = matched;
            for (uint32_t i = 0u; i < matched; ++i) {
                const int32_t dt = draft_ids[i];
                if (i < 8u) win_tokens[i] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = i + 1u;
                    accepted = i + 1u;
                    win_leaf = i;
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            if (!stopped_on_eos && matched < n_draft) {
                rej_row = matched + 1u;
                rej_tok = draft_ids[matched];
            }
        }

        // Capture rejected first child's target distribution for stochastic ReAnchor (C2), using the
        // kernel-internal stopped_on_eos exactly like the reference kernel (L2467-2484).
        out_res->rej_tok = -1;
        out_res->rej_count = 0u;
        if (!stopped_on_eos && rej_row > 0u && rej_row < V && bonus_tok >= 0 &&
            bonus_tok != eos_id && bonus_tok != eot_id) {
            const uint32_t pc = min(s_p_cnt[rej_row], 8u);
            float rsum = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) rsum += s_p_probs[rej_row][i];
            if (pc > 0u && rsum > 0.0f) {
                const float inv_r = 1.0f / rsum;
                out_res->rej_tok = rej_tok;
                out_res->rej_count = pc;
                for (uint32_t i = 0u; i < pc; ++i) {
                    out_res->rej_top_ids[i] = s_p_ids[rej_row][i];
                    out_res->rej_top_probs[i] = s_p_probs[rej_row][i] * inv_r;
                }
            }
        }

        // Entropy telemetry (reference L2455-2465).
        out_res->pos0_entropy = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr)
                                    ? draft_dists[0].entropy
                                    : 0.0f;
        const bool p1_has = (has_stoch_draft && V >= 3u && draft_dists != nullptr && draft_dists[1].raw_count > 0u &&
                             (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u))));
        out_res->pos1_entropy = p1_has ? draft_dists[1].entropy : 0.0f;
        out_res->has_ov_grid = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr &&
                                draft_dists[0].raw_count > 0u)
                                   ? 1u
                                   : 0u;
        out_res->has_ov_grid_p1 = p1_has ? 1u : 0u;

        // --- Engine host post-processing (engine_decode_spec.cpp L1301-1323) ---
        if (params->max_accept > 0u && matched >= params->max_accept) {
            matched = params->max_accept - 1u;
        }
        accepted = matched + 1u;
        uint32_t stopped = 0u;
        int32_t stop_tok = -1;
        const int32_t* win_drafts = is_tree_mode ? win_tokens : draft_ids;
        for (uint32_t i = 0u; i < matched; ++i) {
            const int32_t dt = win_drafts[i];
            if (dt == eos_id || dt == eot_id || (stop_tool_close >= 0 && dt == stop_tool_close)) {
                accepted = i + 1u;
                stopped = 1u;
                stop_tok = dt;
                break;
            }
        }
        if (stopped) bonus_tok = -1;
        if (is_tree_mode) {
            const uint32_t commit_depth = (accepted > 0u) ? (accepted - 1u) : 0u;
            win_leaf = (commit_depth <= tree.depth[win_leaf]) ? tree.anc(win_leaf, commit_depth) : win_leaf;
            win_path_packed = tree.pack_path_to(win_leaf);
        }

        out_res->matched_drafts = matched;
        out_res->accepted = accepted;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = stopped;
        out_res->win_branch = win_branch;
        out_res->win_leaf = win_leaf;
        out_res->win_path_packed = win_path_packed;
        for (uint32_t i = 0u; i < 8u; ++i) out_res->win_tokens[i] = win_tokens[i];

        if ((params->flags & 1u) != 0u) {
            const uint32_t branch_b_commit = sf_branch_b_start(win_branch, accepted, params);
            if (out_commit != nullptr) {
                sf_write_commit_meta(out_commit, accepted, params->base_pos, win_path_packed,
                                     branch_b_commit);
            }
            if (out_anchor_pos != nullptr) {
                out_anchor_pos[0] = params->base_pos + static_cast<int32_t>(accepted);
                out_anchor_pos[1] = stopped ? stop_tok : bonus_tok;
            }
            if (out_stoch != nullptr) {
                out_stoch->base_pos = params->base_pos + static_cast<int32_t>(accepted);
            }
        }
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 3. GDN ReplaySSM deferred commit (FP16) — mirrors ops_gdn.cu gdn_commit_all_layers_f16_kernel.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) gdn_commit_all_layers_f16_dev_kernel(
    uint16_t* __restrict__ state_base_f16,
    uint64_t state_layer_stride_halves,
    const float* __restrict__ verify_qkv,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    const VerifyAcceptResult* __restrict__ res,
    const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    constexpr uint32_t S = 128u;
    const uint32_t accepted = res->accepted;
    const uint32_t branch_b_start = sf_branch_b_start(res->win_branch, accepted, params);
    const uint64_t path_packed = res->win_path_packed;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;
    const uint32_t l16 = lane & 15u;
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    if (tid < 16u && tid < accepted) {
        const uint32_t row = (path_packed != 0ull && tid < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * tid)) & 0xFFu)
                                 : ((tid == 0u || branch_b_start == 0u) ? tid : (branch_b_start + tid - 1u));
        s_g[tid] = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        s_b[tid] = beta_layer[static_cast<size_t>(row) * h_v + head];
    }

    uint16_t* row_base = state_base_f16 + static_cast<size_t>(g) * state_layer_stride_halves
                       + (static_cast<size_t>(head) * S + dv0) * S;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
        s0[r] = sf_unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
        s1[r] = sf_unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
    }
    __syncthreads();

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        const float* kp = qt + key_dim + static_cast<size_t>(qh) * S + dk0;
        const float4 k0 = *reinterpret_cast<const float4*>(kp);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 4u);
        const float v_mine = qt[2u * key_dim + static_cast<size_t>(head) * S + dv0 + (l16 >> 2)];
        const float g_val = (t < 16u) ? s_g[t] : expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta_layer[static_cast<size_t>(row) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = sf_reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 lo = sf_pack_f32x4_f16x4_u2(s0[r]);
        const uint2 hi = sf_pack_f32x4_f16x4_u2(s1[r]);
        reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 4. GDN ReplaySSM deferred commit (FP16, inline conv) — mirrors gdn_commit_all_layers_f16_inline_kernel.
//    path_packed uses 4-bit nibble packing (TreeSpecDesc::pack_path_nibbles).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) gdn_commit_all_layers_f16_inline_dev_kernel(
    uint16_t* __restrict__ state_base_f16,
    uint64_t state_layer_stride_halves,
    const float* __restrict__ verify_conv_in,
    const float* __restrict__ conv_hist_base,
    uint64_t conv_hist_layer_stride_floats,
    const float* const* __restrict__ conv_w_ptrs,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps,
    const VerifyAcceptResult* __restrict__ res,
    const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    constexpr uint32_t S = 128u;
    const uint32_t accepted = res->accepted;
    const uint32_t branch_b_start = sf_branch_b_start(res->win_branch, accepted, params);
    const uint64_t path_packed = params->tree.pack_path_nibbles(res->win_path_packed, accepted);
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;
    const uint32_t l16 = lane & 15u;
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    const float* conv_in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* hist_layer = conv_hist_base + static_cast<size_t>(g) * conv_hist_layer_stride_floats;
    const float* conv_w = conv_w_ptrs[g];
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    __shared__ alignas(16) float s_k[S];
    __shared__ float s_v[32];
    __shared__ float s_ksq[4];

    if (tid < 16u && tid < accepted) {
        const uint32_t row = (path_packed != 0ull)
            ? static_cast<uint32_t>((path_packed >> (tid * 4u)) & 0xFu)
            : ((tid == 0u || branch_b_start == 0u) ? tid : (branch_b_start + tid - 1u));
        s_g[tid] = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        s_b[tid] = beta_layer[static_cast<size_t>(row) * h_v + head];
    }

    const uint32_t c_k = key_dim + qh * S + tid;
    const float4 wk_v = reinterpret_cast<const float4*>(conv_w)[c_k];
    const float wk0 = wk_v.x, wk1 = wk_v.y, wk2 = wk_v.z, wk3 = wk_v.w;
    const float* hk_p = hist_layer + static_cast<size_t>(c_k) * 3u;
    float hk0 = hk_p[0], hk1 = hk_p[1], hk2 = hk_p[2];

    const uint32_t c_v = 2u * key_dim + head * S + vtile * 32u + tid;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 32u) {
        const float4 wv_v = reinterpret_cast<const float4*>(conv_w)[c_v];
        wv0 = wv_v.x; wv1 = wv_v.y; wv2 = wv_v.z; wv3 = wv_v.w;
        const float* hv_p = hist_layer + static_cast<size_t>(c_v) * 3u;
        hv0 = hv_p[0]; hv1 = hv_p[1]; hv2 = hv_p[2];
    }

    uint16_t* row_base = state_base_f16 + static_cast<size_t>(g) * state_layer_stride_halves
                       + (static_cast<size_t>(head) * S + dv0) * S;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
        s0[r] = sf_unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
        s1[r] = sf_unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
    }
    __syncthreads();

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull)
            ? static_cast<uint32_t>((path_packed >> (t * 4u)) & 0xFu)
            : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* in_row = conv_in_layer + static_cast<size_t>(row) * qkv_stride;

        const float vk = in_row[c_k];
        const float k_sum = fmaf(hk0, wk0, fmaf(hk1, wk1, fmaf(hk2, wk2, vk * wk3)));
        const float ky = k_sum * sigmoidf(k_sum);
        hk0 = hk1; hk1 = hk2; hk2 = vk;
        const float ksq = warp_sum(ky * ky);
        if (lane == 0u) s_ksq[tid >> 5] = ksq;

        if (tid < 32u) {
            const float vv = in_row[c_v];
            const float v_sum = fmaf(hv0, wv0, fmaf(hv1, wv1, fmaf(hv2, wv2, vv * wv3)));
            s_v[tid] = v_sum * sigmoidf(v_sum);
            hv0 = hv1; hv1 = hv2; hv2 = vv;
        }
        __syncthreads();

        const float k_inv = rsqrtf(s_ksq[0] + s_ksq[1] + s_ksq[2] + s_ksq[3] + eps);
        s_k[tid] = ky * k_inv;
        __syncthreads();

        const float4 k0 = *reinterpret_cast<const float4*>(s_k + dk0);
        const float4 k1 = *reinterpret_cast<const float4*>(s_k + dk0 + 4u);
        const float v_mine = s_v[hwid * 4u + (l16 >> 2)];
        const float g_val = (t < 16u) ? s_g[t] : expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta_layer[static_cast<size_t>(row) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = sf_reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 lo = sf_pack_f32x4_f16x4_u2(s0[r]);
        const uint2 hi = sf_pack_f32x4_f16x4_u2(s1[r]);
        reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 5. GDN conv-history roll — mirrors gdn_commit_conv_hist_all_layers_kernel.
// ---------------------------------------------------------------------------
__global__ void gdn_commit_conv_hist_all_layers_dev_kernel(float* __restrict__ hist_base,
                                                           uint64_t hist_layer_stride_floats,
                                                           const float* __restrict__ verify_conv_in,
                                                           uint32_t max_window,
                                                           uint32_t channels,
                                                           const VerifyAcceptResult* __restrict__ res,
                                                           const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    const uint32_t accepted = res->accepted;
    const uint32_t branch_b_start = sf_branch_b_start(res->win_branch, accepted, params);
    const uint64_t path_packed = res->win_path_packed;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t g = blockIdx.y;
    if (c >= channels) return;
    float* h = hist_base + static_cast<size_t>(g) * hist_layer_stride_floats + static_cast<size_t>(c) * 3u;
    const float* in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * channels;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float v = in_layer[static_cast<size_t>(row) * channels + c];
        h0 = h1;
        h1 = h2;
        h2 = v;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 6. PLE dilated-conv history window commit — mirrors ple_commit_hist_window_kernel.
// ---------------------------------------------------------------------------
__global__ void ple_commit_hist_window_dev_kernel(float* __restrict__ hist,
                                                  const float* __restrict__ verify_ple_norm,
                                                  uint32_t hc_dim,
                                                  const VerifyAcceptResult* __restrict__ res,
                                                  const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    const uint32_t accepted = res->accepted;
    const uint32_t branch_b_start = sf_branch_b_start(res->win_branch, accepted, params);
    const uint64_t path_packed = res->win_path_packed;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float cur = verify_ple_norm[static_cast<size_t>(row) * hc_dim + c];
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 7. QSA indexer tail restore (uint4 vectorized).
// ---------------------------------------------------------------------------
__global__ void qsa_restore_idx_tail_dev_kernel(float* __restrict__ tail_base,
                                                const uint8_t* __restrict__ snap0,
                                                uint64_t snap_stride_bytes,
                                                uint64_t total_bytes,
                                                const VerifyAcceptResult* __restrict__ res,
                                                const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    const uint32_t accepted = res->accepted;
    const uint32_t V = params->V;
    const bool tree = params->tree.has_branch();
    const bool nonlinear = tree || (res->win_branch != 0u) || (res->win_path_packed != 0ull);
    const uint8_t* src;
    if (!nonlinear) {
        if (accepted >= V) return;  // linear full accept: tail already correct, nothing to restore
        src = snap0 + static_cast<size_t>(accepted - 1u) * snap_stride_bytes;
    } else {
        src = snap0;
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(tail_base);
    const uint32_t n_u4 = static_cast<uint32_t>(total_bytes >> 4);
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = gtid; i < n_u4; i += stride) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
    const uint32_t rem_off = n_u4 << 4;
    for (uint32_t b = rem_off + gtid; b < static_cast<uint32_t>(total_bytes); b += stride) {
        dst[b] = src[b];
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 8. QSA compact winning Branch-B/tree KV rows AND replay idx_k_ln + RoPE into idx_tail +
//    kv.idx_pages for all QSA layers in ONE launch (grid = num_qsa_layers, block = idx_dim).
//    Mirrors qsa_compact_branch_b_kv_kernel + qsa_indexer_append_k_window_kernel (tree=empty).
//    theta_scale must be qsa_rope_theta_scale_arg(rope_theta, n_rot) (ops_common.cuh), NOT the
//    raw rope_theta: it feeds qsa_rope_sincos directly.
// ---------------------------------------------------------------------------
__global__ void qsa_compact_and_append_all_layers_dev_kernel(const QsaLayerCommitDesc* __restrict__ descs,
                                                             uint32_t idx_dim,
                                                             uint32_t n_rot,
                                                             uint32_t h_kv,
                                                             uint32_t head_dim,
                                                             float eps,
                                                             float theta_scale,
                                                             int32_t rope_delta,
                                                             const VerifyAcceptResult* __restrict__ res,
                                                             const VerifyAcceptParams* __restrict__ params) {
    ::extensa::pdl_wait();
    const uint32_t l = blockIdx.x;
    const QsaLayerCommitDesc desc = descs[l];
    const QsaKvView kv = desc.kv;
    const int32_t base_pos = params->base_pos;
    const uint32_t accepted = res->accepted;
    const bool tree = params->tree.has_branch();
    const uint64_t win_path_packed = res->win_path_packed;
    const uint32_t win_branch = res->win_branch;

    // Early-return: nothing to compact/replay (strictly linear winning path).
    if (accepted <= 1u || (!tree && win_path_packed == 0ull && win_branch == 0u)) return;

    const uint32_t n_move = accepted - 1u;
    const uint32_t tid = threadIdx.x;

    // --- Phase A: compact winning Branch-B / tree KV rows (paged path; engine always uses pages) ---
    const uint32_t cbb_start = tree ? 0u : params->V_A;
    const uint64_t cpath = tree ? win_path_packed : 0ull;
    if (n_move > 0u && (cpath != 0ull || cbb_start > 1u) && kv.pages != nullptr) {
        for (uint32_t bid = 0u; bid < 2u * h_kv; ++bid) {
            const bool is_k = (bid < h_kv);
            const uint32_t h = is_k ? bid : (bid - h_kv);
            for (uint32_t k = 0u; k < n_move; ++k) {
                const uint32_t src_off = (cpath != 0ull && (k + 1u) < 8u)
                                             ? static_cast<uint32_t>((cpath >> (8u * (k + 1u))) & 0xFFu)
                                             : (cbb_start + k);
                if (src_off == (1u + k)) continue;
                const uint32_t src_pos = static_cast<uint32_t>(base_pos) + src_off;
                const uint32_t dst_pos = static_cast<uint32_t>(base_pos) + 1u + k;
                const uint8_t* spg = kv_layer_page_ro(kv, src_pos >> QsaKvView::kPageShift);
                uint8_t* dpg = kv_layer_page_rw(kv, dst_pos >> QsaKvView::kPageShift);
                const size_t srow = static_cast<size_t>(src_pos & QsaKvView::kPageMask) * h_kv + h;
                const size_t drow = static_cast<size_t>(dst_pos & QsaKvView::kPageMask) * h_kv + h;
                for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
                    if (kv.q4_kv) {
                        const uint64_t data_off = is_k ? QsaKvView::kQ4KDataOff : QsaKvView::kQ4VDataOff;
                        const uint64_t sc_off = is_k ? QsaKvView::kQ4KScaleOff : QsaKvView::kQ4VScaleOff;
                        const uint32_t half_dim = head_dim >> 1;
                        if (d < half_dim) {
                            (dpg + data_off)[drow * half_dim + d] = (spg + data_off)[srow * half_dim + d];
                        }
                        if (d < 8u) {
                            reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 8u + d] =
                                reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 8u + d];
                        }
                    } else {
                        const uint64_t data_off = is_k ? QsaKvView::kKDataOff : QsaKvView::kVDataOff;
                        const uint64_t sc_off = is_k ? QsaKvView::kKScaleOff : QsaKvView::kVScaleOff;
                        reinterpret_cast<int8_t*>(dpg + data_off)[drow * head_dim + d] =
                            reinterpret_cast<const int8_t*>(spg + data_off)[srow * head_dim + d];
                        if (d < 4u) {
                            reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 4u + d] =
                                reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 4u + d];
                        }
                    }
                }
            }
        }
    }

    // --- Phase B: replay idx_k_ln + RoPE into idx_tail + kv.idx_pages (n_move steps) ---
    if (n_move == 0u) return;
    const float* __restrict__ idx_qk = tree ? desc.saved_idx_k
                                            : (desc.saved_idx_k + static_cast<size_t>(params->V_A) * idx_dim);
    const uint64_t replay_path = tree ? params->tree.pack_path_to_always(res->win_leaf) : 0ull;
    const uint32_t idx_qk_stride = idx_dim;
    const uint32_t idx_k_off = 0u;
    const float* __restrict__ k_ln = desc.idx_k_ln;
    float* __restrict__ tail = reinterpret_cast<float*>(desc.idx_tail);

    const uint32_t d = tid;
    if (d >= idx_dim) return;  // block == idx_dim, so this never fires; keeps RoPE indexing safe
    const float k_ln_d = k_ln[d];
    float t0 = tail[d];
    float t1 = tail[idx_dim + d];
    float t2 = tail[2u * idx_dim + d];
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t step = 0u; step < n_move; ++step) {
        const uint32_t src_row = (replay_path != 0ull && (step + 1u) < 8u)
                                     ? static_cast<uint32_t>((replay_path >> (8u * (step + 1u))) & 0xFFu)
                                     : step;
        const float incoming = idx_qk[static_cast<size_t>(src_row) * idx_qk_stride + idx_k_off + d];
        const int32_t pos = base_pos + 1 + static_cast<int32_t>(step);
        const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
        if (slot == 0u) t0 = incoming;
        else if (slot == 1u) t1 = incoming;
        else if (slot == 2u) t2 = incoming;
        else {
            const float mean = 0.25f * (t0 + t1 + t2 + incoming);
            float ss = warp_sum(mean * mean);
            if ((d & 31u) == 0) smem[d >> 5] = ss;
            __syncthreads();
            const float total = smem[0] + smem[1] + smem[2] + smem[3];
            const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            normed[d] = mean * inv_rms * k_ln_d;
            __syncthreads();

            const uint32_t b = static_cast<uint32_t>(pos) >> 2;
            const uint32_t grp_start = b << 2;
            float y = normed[d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = static_cast<int32_t>(grp_start) + rope_delta;
                float s_ang, c_ang;
                qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                const float a = normed[pair];
                const float z = normed[pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            if (kv.idx_fp8) {
                __syncthreads();
                const float am = warp_max(fabsf(y));
                if ((d & 31u) == 0u) smem[d >> 5] = am;
                __syncthreads();
                const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
                const float sc = fmaxf(__half2float(h_sc), 1e-6f);
                const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
                uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
                const uint32_t lb = b & QsaKvView::kPageIdxMask;
                ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
                if (d == 0u) {
                    reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                        *reinterpret_cast<const uint16_t*>(&h_sc);
                }
            } else if (kv.pages != nullptr) {
                float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
                pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
            }
            __syncthreads();
        }
    }
    tail[d] = t0;
    tail[idx_dim + d] = t1;
    tail[2u * idx_dim + d] = t2;
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 9. DFlash2 anchor embed re-seed: 1 CTA x 256 threads, uint4 vectorized BF16 row copy.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
df2_load_anchor_embed_kernel(const uint16_t* __restrict__ embed_table_mapped,
                             const int32_t* __restrict__ anchor_tok_dev,
                             uint16_t* __restrict__ out_emb_bf16,
                             uint32_t hidden,
                             uint32_t vocab_size) {
    ::extensa::pdl_wait();
    // Defensive clamp: negative and out-of-range IDs both map to row 0 (host draft() never
    // clamps; the engine guarantees a valid anchor, this only guards corrupted state).
    int32_t anchor_tok = *anchor_tok_dev;
    anchor_tok = (anchor_tok < 0 || static_cast<uint32_t>(anchor_tok) >= vocab_size) ? 0 : anchor_tok;
    const uint16_t* src = embed_table_mapped + static_cast<size_t>(anchor_tok) * hidden;
    const uint32_t n_u4 = hidden >> 3;  // 8 uint16 per uint4 (hidden is a multiple of 8)
    const uint32_t stride = blockDim.x;
    for (uint32_t i = threadIdx.x; i < n_u4; i += stride) {
        reinterpret_cast<uint4*>(out_emb_bf16)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
    const uint32_t rem_off = n_u4 << 3;
    for (uint32_t e = rem_off + threadIdx.x; e < hidden; e += stride) {
        out_emb_bf16[e] = src[e];
    }
    ::extensa::pdl_trigger();
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers (zero round-varying host scalar args; launched via pdl_launch).
// ---------------------------------------------------------------------------

bool spec_fold_verify_accept_greedy_dev(const int32_t* argmax_ids_dev,
                                        const VerifyAcceptParams* params_dev,
                                        VerifyAcceptResult* out_res_dev,
                                        DFlashCommitMeta* out_df2_commit_dev,
                                        int32_t* out_anchor_pos_dev,
                                        DraftStochParams* out_stoch_params_dev,
                                        void* stream,
                                        std::string& err) {
    EXTENSA_ASSERT(argmax_ids_dev != nullptr && params_dev != nullptr && out_res_dev != nullptr);
    return pdl_launch("spec_fold_verify_accept_greedy_dev", err, verify_accept_greedy_dev_kernel,
                      dim3(1u), dim3(32u), 0, static_cast<cudaStream_t>(stream),
                      argmax_ids_dev, params_dev, out_res_dev, out_df2_commit_dev,
                      out_anchor_pos_dev, out_stoch_params_dev);
}

bool spec_fold_verify_accept_stochastic_dev(const int32_t* tk_ids_dev,
                                            const float* tk_vals_dev,
                                            const DraftPosDist* draft_dists_dev,
                                            const VerifyAcceptParams* params_dev,
                                            VerifyAcceptResult* out_res_dev,
                                            DFlashCommitMeta* out_df2_commit_dev,
                                            int32_t* out_anchor_pos_dev,
                                            DraftStochParams* out_stoch_params_dev,
                                            void* stream,
                                            std::string& err) {
    EXTENSA_ASSERT(tk_ids_dev != nullptr && tk_vals_dev != nullptr && params_dev != nullptr &&
                   out_res_dev != nullptr);
    return pdl_launch("spec_fold_verify_accept_stochastic_dev", err, verify_accept_stochastic_dev_kernel,
                      dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      tk_ids_dev, tk_vals_dev, draft_dists_dev, params_dev, out_res_dev,
                      out_df2_commit_dev, out_anchor_pos_dev, out_stoch_params_dev);
}

bool spec_fold_gdn_commit_all_layers_f16_dev(uint16_t* state_base_f16_dev,
                                             uint64_t state_layer_stride_halves,
                                             const float* verify_qkv_dev,
                                             const float* verify_gate_dev,
                                             const float* verify_beta_dev,
                                             uint32_t num_gdn_layers,
                                             uint32_t max_window,
                                             uint32_t qkv_stride,
                                             uint32_t key_dim,
                                             uint32_t h_k,
                                             uint32_t h_v,
                                             const VerifyAcceptResult* res_dev,
                                             const VerifyAcceptParams* params_dev,
                                             void* stream,
                                             std::string& err) {
    EXTENSA_ASSERT(state_base_f16_dev != nullptr && verify_qkv_dev != nullptr && res_dev != nullptr &&
                   params_dev != nullptr);
    return pdl_launch("spec_fold_gdn_commit_all_layers_f16_dev", err, gdn_commit_all_layers_f16_dev_kernel,
                      dim3(4u * h_v, num_gdn_layers), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      state_base_f16_dev, state_layer_stride_halves, verify_qkv_dev, verify_gate_dev,
                      verify_beta_dev, max_window, qkv_stride, key_dim, h_v, h_v / h_k, res_dev, params_dev);
}

bool spec_fold_gdn_commit_all_layers_f16_inline_dev(uint16_t* state_base_f16_dev,
                                                    uint64_t state_layer_stride_halves,
                                                    const float* verify_conv_in_dev,
                                                    const float* conv_hist_base_dev,
                                                    uint64_t conv_hist_layer_stride_floats,
                                                    const float* const* conv_w_ptrs_dev,
                                                    const float* verify_gate_dev,
                                                    const float* verify_beta_dev,
                                                    uint32_t num_gdn_layers,
                                                    uint32_t max_window,
                                                    uint32_t qkv_stride,
                                                    uint32_t key_dim,
                                                    uint32_t h_k,
                                                    uint32_t h_v,
                                                    float eps,
                                                    const VerifyAcceptResult* res_dev,
                                                    const VerifyAcceptParams* params_dev,
                                                    void* stream,
                                                    std::string& err) {
    EXTENSA_ASSERT(state_base_f16_dev != nullptr && verify_conv_in_dev != nullptr &&
                   conv_w_ptrs_dev != nullptr && res_dev != nullptr && params_dev != nullptr);
    return pdl_launch("spec_fold_gdn_commit_all_layers_f16_inline_dev", err,
                      gdn_commit_all_layers_f16_inline_dev_kernel,
                      dim3(4u * h_v, num_gdn_layers), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      state_base_f16_dev, state_layer_stride_halves, verify_conv_in_dev, conv_hist_base_dev,
                      conv_hist_layer_stride_floats, conv_w_ptrs_dev, verify_gate_dev, verify_beta_dev,
                      max_window, qkv_stride, key_dim, h_v, h_v / h_k, eps, res_dev, params_dev);
}

bool spec_fold_gdn_commit_conv_hist_all_layers_dev(float* hist_base_dev,
                                                   uint64_t hist_layer_stride_floats,
                                                   const float* verify_conv_in_dev,
                                                   uint32_t num_gdn_layers,
                                                   uint32_t max_window,
                                                   uint32_t channels,
                                                   const VerifyAcceptResult* res_dev,
                                                   const VerifyAcceptParams* params_dev,
                                                   void* stream,
                                                   std::string& err) {
    EXTENSA_ASSERT(hist_base_dev != nullptr && verify_conv_in_dev != nullptr && res_dev != nullptr &&
                   params_dev != nullptr);
    return pdl_launch("spec_fold_gdn_commit_conv_hist_all_layers_dev", err,
                      gdn_commit_conv_hist_all_layers_dev_kernel,
                      dim3((channels + 255u) / 256u, num_gdn_layers), dim3(256u), 0,
                      static_cast<cudaStream_t>(stream),
                      hist_base_dev, hist_layer_stride_floats, verify_conv_in_dev, max_window, channels,
                      res_dev, params_dev);
}

bool spec_fold_ple_commit_hist_window_dev(float* hist_dev,
                                          const float* verify_ple_norm_dev,
                                          uint32_t hc_dim,
                                          const VerifyAcceptResult* res_dev,
                                          const VerifyAcceptParams* params_dev,
                                          void* stream,
                                          std::string& err) {
    EXTENSA_ASSERT(hist_dev != nullptr && verify_ple_norm_dev != nullptr && res_dev != nullptr &&
                   params_dev != nullptr);
    return pdl_launch("spec_fold_ple_commit_hist_window_dev", err, ple_commit_hist_window_dev_kernel,
                      dim3((hc_dim + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_dev, verify_ple_norm_dev, hc_dim, res_dev, params_dev);
}

bool spec_fold_qsa_restore_idx_tail_dev(float* tail_base_dev,
                                        const uint8_t* snap0_dev,
                                        uint64_t snap_stride_bytes,
                                        uint64_t total_bytes,
                                        const VerifyAcceptResult* res_dev,
                                        const VerifyAcceptParams* params_dev,
                                        void* stream,
                                        std::string& err) {
    EXTENSA_ASSERT(tail_base_dev != nullptr && snap0_dev != nullptr && res_dev != nullptr &&
                   params_dev != nullptr);
    EXTENSA_ASSERT(total_bytes == 0ull || (total_bytes % 16ull) == 0ull);
    // The kernel copies uint4 (16 B) chunks: both endpoints and the snapshot stride must be
    // 16-byte aligned so snap0 + (accepted-1)*snap_stride stays aligned too.
    EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(tail_base_dev) & 15u) == 0u);
    EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(snap0_dev) & 15u) == 0u);
    EXTENSA_ASSERT((snap_stride_bytes & 15ull) == 0ull);
    if (total_bytes == 0ull) return true;  // nothing to restore; a zero grid would be an invalid launch
    const uint32_t n_u4 = static_cast<uint32_t>(total_bytes >> 4);
    const dim3 grid((n_u4 + 255u) / 256u);
    return pdl_launch("spec_fold_qsa_restore_idx_tail_dev", err, qsa_restore_idx_tail_dev_kernel,
                      grid, dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      tail_base_dev, snap0_dev, snap_stride_bytes, total_bytes, res_dev, params_dev);
}

bool spec_fold_qsa_compact_and_append_all_layers_dev(const QsaLayerCommitDesc* descs_dev,
                                                     uint32_t num_qsa_layers,
                                                     uint32_t idx_dim,
                                                     uint32_t n_rot,
                                                     uint32_t h_kv,
                                                     uint32_t head_dim,
                                                     float eps,
                                                     float theta_scale,
                                                     int32_t rope_delta,
                                                     const VerifyAcceptResult* res_dev,
                                                     const VerifyAcceptParams* params_dev,
                                                     void* stream,
                                                     std::string& err) {
    EXTENSA_ASSERT(descs_dev != nullptr && res_dev != nullptr && params_dev != nullptr);
    EXTENSA_ASSERT(idx_dim == 128u);
    return pdl_launch("spec_fold_qsa_compact_and_append_all_layers_dev", err,
                      qsa_compact_and_append_all_layers_dev_kernel,
                      dim3(num_qsa_layers), dim3(idx_dim), 0, static_cast<cudaStream_t>(stream),
                      descs_dev, idx_dim, n_rot, h_kv, head_dim, eps, theta_scale, rope_delta,
                      res_dev, params_dev);
}

bool spec_fold_df2_load_anchor_embed_dev(const uint16_t* embed_table_mapped_dev,
                                         const int32_t* anchor_tok_dev,
                                         uint16_t* out_emb_bf16_dev,
                                         uint32_t hidden,
                                         uint32_t vocab_size,
                                         void* stream,
                                         std::string& err) {
    EXTENSA_ASSERT(embed_table_mapped_dev != nullptr && anchor_tok_dev != nullptr &&
                   out_emb_bf16_dev != nullptr);
    EXTENSA_ASSERT((hidden % 8u) == 0u);
    EXTENSA_ASSERT(vocab_size > 0u);
    return pdl_launch("spec_fold_df2_load_anchor_embed_dev", err, df2_load_anchor_embed_kernel,
                      dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      embed_table_mapped_dev, anchor_tok_dev, out_emb_bf16_dev, hidden, vocab_size);
}

}  // namespace extensa::models::qwen4_moe::kernels
