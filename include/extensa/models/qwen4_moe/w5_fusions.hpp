#pragma once

#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"

// Wave 5B: EXTENSA_W5_F1..EXTENSA_W5_F6 fusion switches.
//
// F1..F6 default off (no F1/F2 scratch). Relative to 77dec51, eligible large-Blackwell
// non-bitplane B=1 Q6 uses a new PDL v2 warp kernel and some unfused lm_head and HC/PLE
// launches use PDL. With PDL enabled, v2 defaults on at CC >= 120, including HC and
// stream8 on 8 GB sm_120. EXTENSA_PDL_EARLY_TRIGGER controls P1-P4 and P6 timing only.
// P2/P4 preloads and fixed PLE/tail triggers (including cluster inject) remain when disabled.
//
// Switch map:
//   EXTENSA_W5_F1 = q6 hc_down fused residual+RMSNorm HC read (ResMode 1/2). P1 hc_up early
//                   trigger stays governed by EXTENSA_PDL_EARLY_TRIGGER independently.
//   EXTENSA_W5_F2 = fused BF16 router GEMV + top-8 + device route plan (batch <= 8 only;
//                   Q6 router and wider batches keep the legacy gemv + top8_plan path, which
//                   keeps P3's early-trigger lever under EXTENSA_PDL_EARLY_TRIGGER).
//   EXTENSA_W5_F3 = fused GDN-out RMSNorm*sigmoid(z) + gdn_out Q6 GEMV, single-token B==1 path.
//   EXTENSA_W5_F4 = inline GDN conv+SiLU+L2norm inside the recurrent window (batched chunk
//                   path; branching verify/spec keeps the unfused pair, fused HasBranch is
//                   REG ~172). Includes the gdn_conv_hist_qk_update_kernel follow-up.
//   EXTENSA_W5_F5 = heterogeneous QSA prep_qkv_rope + indexer_append_k fusion (one launch).
//   EXTENSA_W5_F6 = tail group: fused PLE key/val projections with in-kernel FP8 dequant
//                   (B==1), PLE-2 norm+gate+conv+residual+rmsnorm fusion (plain decode only;
//                   verify/spec keeps the 3-kernel path), graphed embed+L0 RMSNorm, and the
//                   W5A fused screened lm_head chain inside gemv_q6_lmhead_screened_argmax_batch
//                   (pass1 B==1 fused when w.cols <= 2048, seed_merge_eval, rescore_finalize).
//                   EXTENSA_W5_F6=0 keeps the unfused screened lm_head stages
//                   (prep_x, pass1, seed_merge, eval, compact, rescore, finalize).
//
// Wave 5C scope note: the spec-fold verify-accept kernel (ops_spec_fold.cu) is wired into the
// engine behind EXTENSA_UNIFIED_SPEC_GRAPH (default OFF): on the eligible path the whole
// accept -> GDN/PLE/QSA state-commit -> DFlash2 reseed tail runs as device-indirect kernels in
// ONE lazily-captured CUDA graph (<= 8 keys). With the switch off the engine runs the exact
// legacy verify_accept_stochastic_batch_ex / host-greedy path unchanged.
//
// Parsing (read ONCE by w5_fusions_init() at engine init; never in the token loop):
//   unset or empty -> off; "0" (or any atoi == 0 value) -> off; anything else -> on.
// The switches never relax the large_blackwell_decode() / all_vram / batch / layout /
// quantization guards of the fused launchers themselves.

namespace extensa::models::qwen4_moe {

struct W5FusionSwitches {
    bool f1{false};  // hc_read_fused_q6_fp8_batch_with_residual (ping-pong R scratch at init)
    bool f2{false};  // moe_router_bf16_top8_plan_batch (B <= 8, persistent done counter at init)
    bool f3{false};  // gemv_q6_gdn_out_norm_gate_b1 (single-token B==1)
    bool f4{false};  // gdn_conv_silu_recurrent_window_f16 (unfused branch path kept)
    bool f5{false};  // qsa_prep_qkv_rope_and_indexer_append_i8_window
    bool f6{false};  // ple_key_val fused (B==1) + PLE-2 (plain decode) + embed+L0 norm
};

// Cached switch state. w5_fusions_init() reads the environment exactly once (engine init);
// w5_fusion_switches() returns the cached struct without any getenv.
void w5_fusions_init();
const W5FusionSwitches& w5_fusion_switches();

// ---------------------------------------------------------------------------
// Wave 5C: EXTENSA_UNIFIED_SPEC_GRAPH (default OFF). Parsed EXACTLY ONCE by
// unified_spec_graph_init() at engine init (same discipline as w5_fusions_init());
// unset/empty/0 = off, anything else = on. Never re-read in the token loop.
// ---------------------------------------------------------------------------
void unified_spec_graph_init();
bool unified_spec_graph_enabled();

// Pure-host eligibility decision for the unified spec graph (one comment per condition in the
// definition). Returns true only when the round's accept -> state-commit tail can run entirely
// as device-indirect spec-fold kernels inside one CUDA graph; every other round keeps the
// legacy path unchanged.
struct UnifiedSpecGraphInputs {
    bool all_vram_large_blackwell;  // large_blackwell_decode() && every expert VRAM-resident (flat-graph guard)
    bool drafter_active;            // DFlash2 drafter loaded (the tail reseeds its commit/anchor ring)
    bool constrained;               // grammar or tool_choice constraining this round
    bool host_rep_pen;              // repetition penalty NOT applied on GPU (host penalty cannot fold)
    bool greedy_relaxed;            // EXTENSA_SPEC_RELAXED entropy-gated greedy verify
    bool gpu_accept_ready;          // d_verify_res_ / d_verify_draft_ids_ verify slots live
    bool stoch_dists_ready;         // !has_stochastic_draft || the GPU stochastic selector produced dists
    bool gdn_fp16_state;            // FP16 GDN state (f16 / f16_inline fold variants only)
    bool dynamic_rope;             // nonzero multimodal RoPE delta is a captured scalar
    bool greedy_reanchor_conflict;  // greedy round with ReAnchor enabled (needs host argmax D2H)
    uint32_t eff_k;                 // stochastic target top-k (kMaxVerifyWindow <= 16 window)
    uint32_t V;                     // verify window size V_A + V_B
};
bool unified_spec_graph_eligible(const UnifiedSpecGraphInputs& in);

// Pure-host fill of one host-pinned VerifyAcceptParams from the round state. Mirrors the scalars
// the legacy greedy host loop / verify_accept_stochastic_batch_ex call receive, so the spec-fold
// kernels reproduce them bit-exactly. verify_ids holds kMaxVerifyWindow (16) int32 entries.
void unified_spec_fill_params(kernels::VerifyAcceptParams& p,
                              uint64_t seed,
                              int32_t base_pos,
                              uint32_t V,
                              uint32_t V_A,
                              uint32_t V_B,
                              uint32_t eff_k,
                              uint32_t max_accept,
                              uint32_t branch_split,
                              bool has_stoch_draft,
                              bool use_block_verify,
                              float temperature,
                              float top_p,
                              float spec_relaxed_tau,
                              float spec_relaxed_entropy,
                              int32_t eos_id,
                              int32_t eot_id,
                              int32_t stop_tool_close_id,
                              const int32_t* verify_ids,
                              const TreeSpecDesc& tree);

// Host-side mirror of kernels::detail::qsa_rope_theta_scale_arg (ops_common.cuh): the QSA RoPE
// theta scale spec_fold_qsa_compact_and_append_all_layers_dev must receive (NOT raw rope_theta).
// Pure host math, identical formula; defined in engine_init.cpp so the .cpp orchestration code
// never has to include the __device__-bearing .cuh.
float unified_spec_qsa_theta_scale(double rope_theta, uint32_t n_rot);

}  // namespace extensa::models::qwen4_moe