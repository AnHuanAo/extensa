#pragma once

#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe::kernels {

// Runtime toggle for qwengine 2.0 Deferred GDN Fold (EXTENSA_GDN_DEFERRED_FOLD=1/0, default 1).
// Override: < 0 = env/default, 0 = disabled (fallback), > 0 = enabled.
bool gdn_deferred_fold_enabled();
void gdn_deferred_fold_set_override(int mode);

// Pending verify-column descriptor for fused cp.async-overlapped deferred GDN fold.
// Supports both pre-computed post-conv/L2-norm QKV (`qkv_dev != nullptr`) and B6 VRAM-reclaim
// inline-conv mode (`qkv_dev == nullptr`, using `conv_in_dev` + `conv_hist_dev` + `conv_w_dev`).
struct GdnDeferredFoldDesc {
    const float* qkv_dev{nullptr};          // [max_window, qkv_stride] post-conv/L2-norm QKV (preferred)
    const float* conv_in_dev{nullptr};      // [max_window, qkv_stride] pre-conv raw QKV (B6 inline fallback)
    const float* conv_hist_dev{nullptr};    // [qkv_stride, 3] pre-round conv history (B6 inline fallback)
    const float* conv_w_dev{nullptr};       // [qkv_stride, 4] depthwise conv weights (B6 inline fallback)
    const float* gate_dev{nullptr};         // [max_window, h_v]
    const float* beta_dev{nullptr};         // [max_window, h_v]
    const uint32_t* accepted_dev{nullptr};  // Optional device-resident pending count (overrides `accepted` when non-null)
    uint32_t accepted{0u};                  // Pending accepted verify columns to fold (0..8)
    uint32_t branch_b_start{0u};            // Optional 2-branch commit start (0 = linear)
    uint64_t path_packed{0ull};             // Optional 8-bit packed tree path (0 = linear / branch_b)
    float conv_eps{1e-6f};                  // L2-norm eps for inline-conv mode
};

// FP16 transposed GDN recurrent window with fused cp.async-overlapped deferred fold of prior round's
// pending verify columns (qwengine 2.0 commit b6cdace):
// - Ahead of pdl_wait(), issues 16B cp.async.cg.shared.global copies of pending K/V columns into SMEM
//   overlapped with the coalesced 128-bit FP16 state tile load, folds pending columns in-register,
//   and commits the folded state back once (eliminating a separate gdn_commit_all_layers HBM read pass).
// - Preserves exact fallback when `tree.has_branch()`, `branch_split > 0`, `pending == nullptr`, or
//   `!gdn_deferred_fold_enabled()`.
bool gdn_recurrent_window_f16_deferred(uint16_t* state_f16_dev,
                                       const float* qkv_dev,
                                       const float* gate_dev,
                                       const float* beta_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t qkv_stride,
                                       uint32_t key_dim,
                                       uint32_t h_k,
                                       uint32_t h_v,
                                       void* stream,
                                       std::string& err,
                                       const GdnDeferredFoldDesc* pending = nullptr,
                                       const float* z_dev = nullptr,
                                       const float* gamma_dev = nullptr,
                                       float eps = 1e-6f,
                                       bool write_state = false,
                                       float* raw_out_scratch_dev = nullptr,
                                       uint32_t branch_split = 0u,
                                       TreeSpecDesc tree = {});

}  // namespace extensa::models::qwen4_moe::kernels
