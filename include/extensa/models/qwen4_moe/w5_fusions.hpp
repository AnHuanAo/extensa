#pragma once

// Wave 5B: EXTENSA_W5_F1..EXTENSA_W5_F6 fusion switches.
//
// Every Wave 5A fused kernel path in engine_decode.cpp sits behind one of these independent
// switches. ALL DEFAULT OFF: with every switch unset (or =0) the engine runs the exact
// pre-Wave-5 kernels, launch counts and CUDA graphs, with zero VRAM delta (the W5 scratch
// buffers are only allocated when their switch is on).
//
// Switch map (each also covers the PDL levers listed in docs/ENV.md):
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
//                   EXTENSA_W5_F6=0 restores the legacy 77dec51 screened lm_head chain
//                   (prep_x, pass1, seed_merge, eval, compact, rescore, finalize).
//
// Wave 5B scope note: the spec-fold verify-accept kernel (ops_spec_fold.cu) is declared and
// defined but NOT wired into the engine; the engine still runs
// verify_accept_stochastic_batch_ex with copied slots. Spec-fold wiring is Wave 5C.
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

}  // namespace extensa::models::qwen4_moe