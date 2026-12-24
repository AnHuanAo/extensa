#pragma once

// Wave 5A: Device-Indirect Accept & State-Fold Kernel Module.
//
// This module folds the per-round speculative-decode control flow (verify accept -> GDN/PLE/QSA
// state commit -> DFlash2 anchor re-seed) into pure-CUDA, device-indirect kernels so the entire
// round is 100% CUDA-graph capturable with ZERO host scalar arguments. Every round-varying scalar
// (V, V_A, V_B, eff_k, seed, base_pos, temperature, top_p, accepted, win_branch, win_path_packed,
// ...) is read from a device-resident VerifyAcceptParams / VerifyAcceptResult pair; only compile-
// time-constant buffer pointers and dimensions are passed as kernel arguments.
//
// Sibling reference implementations kept bit-exact by these kernels:
//   - engine_decode_spec.cpp  (greedy linear + 2-branch accept, EOS/EOT/tool-close clamp, commit)
//   - ops_hc_ple.cu           (verify_accept_stochastic_kernel, ple_commit_hist_window_kernel)
//   - ops_gdn.cu              (gdn_commit_all_layers[_f16][_inline]_kernel, gdn_commit_conv_hist_all_layers_kernel)
//   - ops_qsa_decode.cu       (qsa_compact_branch_b_kv_kernel)
//   - ops_qsa_indexer.cu      (qsa_indexer_append_k_window_kernel)
//   - dflash2.cpp             (defer_commit meta, anchor embed upload)
//
// Portability: pure standard CUDA C++ (FP8 quantization uses only the portable
// __nv_cvt_float_to_fp8 intrinsic shared with ops_qsa_indexer.cu; no __nv_fp8 types, no
// Blackwell-only PTX). Compiles for sm_61..sm_120a and Windows MSVC. EXTENSA_ASSERT is host-side
// only. All launchers use ::extensa::pdl_launch, and every kernel calls ::extensa::pdl_wait()
// first / ::extensa::pdl_trigger() last so producers/consumers stay ordered under programmatic
// stream serialization on CC>=9.

#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe::kernels {

// Device-indirect verify-accept parameter block. Uploaded once per round into a persistent VRAM
// slot; every accept kernel reads its scalars from here (no host scalar args -> graph capturable).
//
// Layout (alignas(16), sizeof == 224, sizeof % 16 == 0):
//   seed, base_pos, V, V_A, V_B, eff_k, max_accept, branch_split, has_stoch_draft,
//   use_block_verify, greedy_relaxed, branch_b_dist_src, temperature, top_p,
//   spec_relaxed_tau, spec_relaxed_entropy, eos_id, eot_id, stop_tool_close_id, flags,
//   verify_ids[16], tree.
//
// verify_ids[] mirrors the engine's verify window exactly:
//   verify_ids[0]              = anchor token
//   verify_ids[1 .. V_A-1]     = Branch-A draft tokens (draft_ids[r] == verify_ids[r+1])
//   verify_ids[V_A .. V_A+V_B-1] = Branch-B tokens (branch_b_ids[j] == verify_ids[V_A+j])
//
// flags bit 0: also populate DFlashCommitMeta (out_df2_commit_dev), anchor_pos_dev[0..1], and
//   stoch_params_dev->base_pos so the next round's DFlash2 draft graph re-seeds with zero host work.
//   DFlashCommitMeta overflow: the fused commit graph only processes kCommitBatch=8 rows, so when
//   accepted > 8 the meta is published as count=0 + pad[0]=1 (overflow flag) and the host/graph
//   must fall back to the unfused commit()/flush_pending_commit path (dflash2.cpp defer_commit
//   semantics) instead of silently dropping rows 8+.
struct alignas(16) VerifyAcceptParams {
    uint64_t seed{0};
    int32_t base_pos{0};
    uint32_t V{0};
    uint32_t V_A{0};
    uint32_t V_B{0};
    uint32_t eff_k{0};
    uint32_t max_accept{0};
    uint32_t branch_split{0};
    uint32_t has_stoch_draft{0};
    uint32_t use_block_verify{0};
    uint32_t greedy_relaxed{0};
    uint32_t branch_b_dist_src{0};  // DraftPosDist slot offset for Branch-B q lookup (0 -> use c-1)
    float temperature{0.0f};
    float top_p{1.0f};
    float spec_relaxed_tau{0.0f};
    float spec_relaxed_entropy{1.2f};
    int32_t eos_id{-1};
    int32_t eot_id{-1};
    int32_t stop_tool_close_id{-1};
    uint32_t flags{0};
    int32_t verify_ids[16]{};
    TreeSpecDesc tree{};
};
static_assert(sizeof(VerifyAcceptParams) % 16 == 0, "VerifyAcceptParams must be 16-byte sized");
static_assert(sizeof(VerifyAcceptParams) == 224u, "VerifyAcceptParams layout drift");

// Per-QSA-layer commit descriptor array element (one per QSA layer, indexed by qsa_i).
// kv            : paged KV view for this layer (pages + idx_pages page-pointer tables).
// idx_k_ln      : indexer K RMSNorm gamma for this layer (w_->layers[l].idx_k_ln).
// idx_tail      : this layer's 3x128 float indexer tail (d_idx_tail_[qsa_i]).
// saved_idx_k   : this layer's saved raw indexer-K verify rows
//                 (d_verify_qsa_idx_k_ + qsa_i * kMaxVerifyWindow * kIdxHeadDim).
struct alignas(16) QsaLayerCommitDesc {
    QsaKvView kv{};
    const float* idx_k_ln{nullptr};
    uint8_t* idx_tail{nullptr};
    const float* saved_idx_k{nullptr};
};
static_assert(sizeof(QsaLayerCommitDesc) % 16 == 0, "QsaLayerCommitDesc must be 16-byte sized");

// ---------------------------------------------------------------------------
// Host launchers (all launched via ::extensa::pdl_launch; zero host scalar round-varying args).
// ---------------------------------------------------------------------------

// Greedy linear + 2-branch accept (mirrors engine_decode_spec.cpp greedy path + EOS/tool-close
// clamp). 1 CTA x 32 threads. Reads scalars from params_dev; argmax_ids_dev holds V per-row
// argmax token ids. When params_dev->flags & 1, also writes out_df2_commit_dev / out_anchor_pos_dev
// / out_stoch_params_dev->base_pos (any of the three may be nullptr to skip).
bool spec_fold_verify_accept_greedy_dev(const int32_t* argmax_ids_dev,
                                        const VerifyAcceptParams* params_dev,
                                        VerifyAcceptResult* out_res_dev,
                                        DFlashCommitMeta* out_df2_commit_dev,
                                        int32_t* out_anchor_pos_dev,
                                        DraftStochParams* out_stoch_params_dev,
                                        void* stream,
                                        std::string& err);

// Stochastic accept (mirrors ops_hc_ple.cu verify_accept_stochastic_kernel) reading scalars + live
// tree (incl. det_mask) from params_dev, applying max_accept + stop_tool_close_id and the
// branch_b_dist_src offset lookup. 1 CTA x 256 threads. tk_ids_dev/tk_vals_dev hold the V x eff_k
// target top-k ids/logits; draft_dists_dev holds the per-position proposal distributions.
bool spec_fold_verify_accept_stochastic_dev(const int32_t* tk_ids_dev,
                                            const float* tk_vals_dev,
                                            const DraftPosDist* draft_dists_dev,
                                            const VerifyAcceptParams* params_dev,
                                            VerifyAcceptResult* out_res_dev,
                                            DFlashCommitMeta* out_df2_commit_dev,
                                            int32_t* out_anchor_pos_dev,
                                            DraftStochParams* out_stoch_params_dev,
                                            void* stream,
                                            std::string& err);

// GDN ReplaySSM deferred commit across all GDN layers. accepted / branch_b_start / path_packed are
// read from (res_dev, params_dev); math + grid/block identical to the ops_gdn.cu commit kernels.
//   f16:        state in FP16, reads verify_qkv directly (gdn_commit_all_layers_f16_kernel).
//   f16_inline: state in FP16, recomputes conv_silu + K L2-norm inline (gdn_commit_all_layers_f16_inline_kernel).
//   conv_hist:  rolls the depthwise conv history only (gdn_commit_conv_hist_all_layers_kernel).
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
                                             std::string& err);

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
                                                    std::string& err);

bool spec_fold_gdn_commit_conv_hist_all_layers_dev(float* hist_base_dev,
                                                   uint64_t hist_layer_stride_floats,
                                                   const float* verify_conv_in_dev,
                                                   uint32_t num_gdn_layers,
                                                   uint32_t max_window,
                                                   uint32_t channels,
                                                   const VerifyAcceptResult* res_dev,
                                                   const VerifyAcceptParams* params_dev,
                                                   void* stream,
                                                   std::string& err);

// PLE dilated-conv history window commit (mirrors ple_commit_hist_window_kernel).
bool spec_fold_ple_commit_hist_window_dev(float* hist_dev,
                                          const float* verify_ple_norm_dev,
                                          uint32_t hc_dim,
                                          const VerifyAcceptResult* res_dev,
                                          const VerifyAcceptParams* params_dev,
                                          void* stream,
                                          std::string& err);

// QSA indexer tail restore (uint4 vectorized). Linear accepted >= V -> early exit; linear
// accepted < V -> copy snap0 + (accepted-1)*snap_stride; non-linear (tree / Branch-B) -> copy snap0.
bool spec_fold_qsa_restore_idx_tail_dev(float* tail_base_dev,
                                        const uint8_t* snap0_dev,
                                        uint64_t snap_stride_bytes,
                                        uint64_t total_bytes,
                                        const VerifyAcceptResult* res_dev,
                                        const VerifyAcceptParams* params_dev,
                                        void* stream,
                                        std::string& err);

// QSA compact winning Branch-B/tree KV rows AND replay idx_k_ln + RoPE into idx_tail + kv.idx_pages
// for all QSA layers in ONE launch (grid = num_qsa_layers). Early-returns when accepted <= 1 or the
// winning path is strictly linear (no compaction / replay needed).
// theta_scale MUST be qsa_rope_theta_scale_arg(rope_theta, n_rot) (ops_common.cuh), NOT the raw
// rope_theta: the kernel feeds it straight into qsa_rope_sincos.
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
                                                     std::string& err);

// DFlash2 anchor embed re-seed: 1 CTA x 256 threads, uint4 vectorized copy of one BF16 embedding
// row (hidden uint16) from the mapped host embed table at row clamp0(*anchor_tok_dev) — negative
// and out-of-range IDs both map to row 0 — into out_emb_bf16_dev. Replaces the host memcpy + H2D
// in DFlash2Drafter::draft(). vocab_size must be > 0.
bool spec_fold_df2_load_anchor_embed_dev(const uint16_t* embed_table_mapped_dev,
                                         const int32_t* anchor_tok_dev,
                                         uint16_t* out_emb_bf16_dev,
                                         uint32_t hidden,
                                         uint32_t vocab_size,
                                         void* stream,
                                         std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
