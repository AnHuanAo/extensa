#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace extensa::tokenizer {
class TiktokenTokenizer;
}  // namespace extensa::tokenizer

namespace extensa::models::qwen4_moe {

struct DFlash2Config {
    uint32_t num_hidden_layers{5};
    uint32_t hidden_size{2048};
    uint32_t intermediate_size{6144};
    uint32_t vocab_size{248320};
    uint32_t num_attention_heads{16};
    uint32_t num_key_value_heads{2};
    uint32_t head_dim{128};
    uint32_t sliding_window{2048};
    bool is_causal{true};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};

    uint32_t block_size{8};
    int32_t mask_token_id{248077};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    std::vector<uint32_t> target_layer_ids;
};

struct DFlash2LayerWeights {
    ops::Nvfp4Matrix q;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Q6Matrix kv;        // Fused Q6_32 K+V [512, 2048] (when NVFP4-all inactive)
    ops::Nvfp4Matrix kv_fp4; // Fused NVFP4 (4/6) K+V [512, 2048] (default when shape-eligible)
    ops::Nvfp4Matrix o;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Nvfp4Matrix gate;   // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix up;     // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix down;   // Four-over-Six NVFP4 [2048, 6144]
    ops::Q6Matrix conv_a;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_a_fp4;
    ops::Q6Matrix conv_f;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_f_fp4;
    float* input_ln{nullptr};
    float* post_ln{nullptr};
    float* q_norm{nullptr};
    float* k_norm{nullptr};
    float* base_a{nullptr};  // [4, hidden]
    float* base_f{nullptr};  // [4, hidden]
};

// DFlash2 block-diffusion speculative drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
// Optimized for 8 GB VRAM:
//   - Linear projections quantized to FP8-E4M3 (~258 MiB VRAM)
//   - 5-layer sliding-window BF16 KV ring (~10.3 MiB VRAM)
//   - Rank-256 selector codebooks kept in host RAM (0 MiB VRAM; reads ~60 KB/round in ~20 us!)
struct DraftPosDist {
    static constexpr uint32_t kMaxK = 64u;
    int32_t ids[kMaxK]{};
    float probs[kMaxK]{};
    int32_t raw_ids[kMaxK]{};
    float raw_scores[kMaxK]{};
    uint32_t count{0};
    uint32_t raw_count{0};
    float entropy{0.0f};
    uint32_t pad{0};
};

struct alignas(16) DraftStochParams {
    uint64_t seed{42ull};
    int32_t base_pos{0};
    float target_temp{0.7f};
    float top_p{0.95f};
    uint32_t eff_k{40u};
    float rep_penalty{1.0f};
    uint32_t n_pen{0u};
    float beta_low_h{0.75f};
    float beta_high_h{0.85f};
    float fixed_mult{0.0f};      // > 0 overrides adaptive beta_low_h/beta_high_h
    float beta_low_h_p1{0.75f};  // B1: separate p >= 1 low-entropy multiplier
    float beta_high_h_p1{0.85f}; // B1: separate p >= 1 high-entropy multiplier
    uint32_t flags{0u};          // bit 0: kcand32 (retired), bit 1: tree_mode, bit 2: legacy_noncausal_out_probs,
                                 // bits 3..5: retired (p0_kcand40, slot_shaping, online_spec_bias); keep 64B layout
    float top_p_p0_high_h{0.0f}; // > 0 overrides top_p specifically on p=0 high-entropy (H >= 1.2)
    uint32_t eff_k_p0{0u};       // reserved (formerly p0_kcand40 support); keeps 64B layout
};
static_assert(sizeof(DraftStochParams) == 64u, "DraftStochParams must remain 64 bytes");

// Widened 7-warp counterfactual draft shaping multiplier grid (kept for Packet C/D compatibility).
inline constexpr float kDualShapingBetaGrid[kStochBetaGridSize] = {
    0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f
};

// Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model (always enabled).
// Tracks live EMA per-slot conditional acceptance probabilities sigma[j] (calibrated against drafter probs)
// and measured step costs (fixed overhead D + fixed GPU verify cost + sublinear CPU MoE miss slope + N=8 TC stair).
// Picks W* = v* + 1 maximizing E[accepted(v) + 1] / (D + V(v + 1)).
struct SpecCostModel {
    static constexpr uint32_t kMaxSlots = 15u;
    static constexpr uint32_t kTcTileN = 8u;
    // Wave 5A mode 1: cold-start GPU-MoE slope prior (ms/token, projected into the exact 10-85%
    // slope band on activation/reset) and the hard floor for the online verify fixed cost. The
    // floor keeps verify_fixed_ms positive so the slope band clamp
    // [0.10 * verify_fixed_ms, 0.85 * verify_fixed_ms] never sees lo > hi (std::clamp UB).
    static constexpr float kGpuSlopePriorMs = 0.42f;
    static constexpr float kVerifyFixedFloorMs = 0.5f;

    float sigma[kMaxSlots]{};
    float draft_p_ema[kMaxSlots]{};
    uint32_t slot_obs[kMaxSlots]{};

    float draft_overhead_ms{1.2f};
    float verify_fixed_ms{11.5f};
    float verify_var_unit_ms{0.85f};
    // Wave 5A (EXTENSA_ALL_VRAM_ADAPTIVE_V): online 2-parameter GPU-MoE unique-expert slope for
    // all_vram verify rounds (cpu_miss_ms == 0), basis phi(W) = (W^0.72 - 1) / (8^0.72 - 1).
    // The engine projects the 0.42 ms/token prior into the exact 10-85% slope band via
    // set_all_vram() when every routed expert is VRAM-resident; hybrid setups keep 0.0f so the
    // legacy CPU miss slope keeps carrying the variable cost and output stays bit-identical.
    float gpu_var_unit_ms{0.0f};
    uint32_t gpu_slope_obs{0u};
    // Engine-set: true only when large_all_vram_spec && EXTENSA_ALL_VRAM_ADAPTIVE_V > 0. Gates the
    // online slope + {3,5,8} ladder so 8 GB hybrid / RTX 5060 never activate the adaptive path.
    bool all_vram_{false};
    uint32_t cost_obs{0u};
    float dflash2_acc_ema{0.0f};
    uint32_t dflash2_acc_obs{0u};

    SpecCostModel();
    void reset_acceptance();
    void reset_all();

    static bool enabled();

    // Wave 5A: EXTENSA_ALL_VRAM_ADAPTIVE_V mode (0 = legacy SpecCostModel, 1 = online GPU-MoE slope
    // + {3,5,8} bucketed ladder, 2 = causal trim snapped to {3,5,8}). Default 0 for clean A/B bring-up.
    static int adaptive_v_mode();
    // Wave 5A: engine syncs live expert residency. Projects the 0.42 ms/token GPU-MoE slope prior
    // into the exact 10-85% band on the false->true transition and clears it on true->false
    // (no-op when unchanged).
    void set_all_vram(bool resident);
    bool all_vram() const { return all_vram_; }

    float predict_step_ms(uint32_t W) const;
    float calibrated_slot_prob(uint32_t j, float raw_p) const;
    float expected_accepted_drafts(uint32_t max_drafts = 7u) const;
    float expected_accepted_ema() const;
    uint32_t choose_verify_window(const float* draft_probs,
                                  uint32_t max_V,
                                  uint32_t min_V = 3u,
                                  bool stochastic = false) const;
    void observe_round(uint32_t W_verified,
                       uint32_t n_draft_verify,
                       uint32_t matched_drafts,
                       const float* draft_probs,
                       float draft_plus_commit_ms,
                       float verify_ms,
                       float cpu_miss_ms,
                       bool update_acceptance = true);
};

// Phase 10B + Track C2: Rejected-row target argmax & stochastic distribution state for opt-in ReAnchor
// (EXTENSA_DFLASH_REANCHOR=1/0, default 0). In stochastic mode, feeds exact lossless mixture proposal
// q'_p = (1 - lambda) * q_{df2,p} + lambda * p_rej on 1-token insertion-shift triggers.
struct ReAnchorState {
    static constexpr uint32_t kMaxRej = 15u;
    int32_t rej_tokens[kMaxRej]{};
    int32_t rej_argmax[kMaxRej]{};
    uint32_t rej_count{0u};
    int32_t bonus_anchor{-1};

    // Stochastic rejected-row target distribution (top-8 normalized p_rej)
    int32_t stoch_rej_tok{-1};
    uint32_t stoch_rej_count{0u};
    int32_t stoch_rej_ids[8]{};
    float stoch_rej_probs[8]{};

    void clear() {
        rej_count = 0u;
        bonus_anchor = -1;
        stoch_rej_tok = -1;
        stoch_rej_count = 0u;
    }
    static bool enabled();
};

// Track C2: Device metadata for graph-fused commit+draft (zero loose commit launches!).
struct alignas(16) DFlashCommitMeta {
    uint32_t count{0u};
    int32_t pos0{0};
    uint64_t path_packed{0ull};
    uint32_t branch_b_start{0u};
    uint32_t pad[3]{};
};

// Phase 14B: Adaptive SAM-Skip DFlash2 controller (EXTENSA_SAM_SKIP_DRAFT=1/0, default 1;
// EXTENSA_SAM_SKIP_MIN_MATCH, default 5). Tracks live per-mode acceptance EMA, context-scaled
// match confidence, full-window verbatim streak (V<=8 -> V<=16 escalation), and fast backoff to
// hybrid DFlash2 + SAM Branch B when recent SAM-skip acceptance drops below 50%.
struct SamSkipController {
    float acc_ema{0.65f};
    uint32_t obs{0u};
    uint32_t cooldown_rounds{0u};
    uint32_t skip_rounds{0u};
    uint32_t backoff_events{0u};
    uint32_t consecutive_full_hits{0u};
    uint32_t momentum_rounds{0u};
    uint32_t miss_streak{0u};
    size_t prompt_len{0u};

    void reset() {
        acc_ema = 0.65f;
        obs = 0u;
        cooldown_rounds = 0u;
        skip_rounds = 0u;
        backoff_events = 0u;
        consecutive_full_hits = 0u;
        momentum_rounds = 0u;
        miss_streak = 0u;
        prompt_len = 0u;
    }

    static bool env_enabled();
    static uint32_t env_min_match();
    static bool env_min_match_explicit();

    // Decide whether a SAM match of `match_len` should skip DFlash2 GPU drafting this round.
    // `from_prompt` distinguishes prompt-sourced verbatim copies (code edits, refactoring, quoting)
    // from self-generated output template repeats (e.g. JSON arrays with changing IDs/IPs).
    bool should_skip(uint32_t match_len,
                     uint32_t min_match,
                     bool stochastic,
                     size_t context_len = 0u,
                     bool explicit_min = false,
                     bool from_prompt = true) const;

    // Only escalate verify window beyond the N=8 Blackwell TC sweet spot (up to V=16) after >=2
    // consecutive full-window (100% accepted) prompt-verbatim hits with match_len >= 12 (or >=3
    // hits with match_len >= 20 for self-generated repeats).
    bool allow_wide_window(uint32_t match_len, uint32_t min_match, bool stochastic, bool from_prompt = true) const;

    // Conservative cap for a cold marginal match (5..6 tokens without verified momentum) so prose
    // never forces a wide V=8 verify round on a weak coincidental n-gram.
    uint32_t max_skip_verify_window(uint32_t match_len,
                                    uint32_t min_match,
                                    bool stochastic,
                                    uint32_t max_v,
                                    uint32_t max_wide_v,
                                    bool from_prompt = true) const;

    // Record the outcome of a SAM-skip round (updating acc_ema, full-hit streak, and backoff).
    void observe_skip(uint32_t n_draft_verify, uint32_t matched_drafts);

    // Record a Hybrid DFlash2 + SAM Branch B win (immediately wakes from backoff and grants momentum).
    void observe_branch_b_win(uint32_t matched_drafts);

    // Tick down cooldown & momentum on non-SAM-skip rounds so prose -> code transitions re-probe cleanly.
    void tick_dflash_round();
};

// Retired runtime toggles hardcoded to their exact unset defaults (kept as temporary wrappers for engine callers).
bool decode_fuse_v2_enabled();          // true
bool causal_alpha_fix_enabled();        // false
bool no_det_branch_b_stoch_enabled();   // true
bool dual_shaping_ema_enabled();        // false
bool suffix_stoch_guard_enabled();      // true
bool ple_early_submit_enabled();        // false

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load config.json + model.safetensors from `dflash_dir`.
    bool load(const std::string& dflash_dir, std::string& err);
    void release();

    // Reset sliding-window KV ring (zeroes ring buffer).
    bool reset(void* stream, std::string& err);

    // Return tap slot [0..num_targets-1] if target layer `layer_idx` is tapped, else -1.
    int tap_slot(uint32_t layer_idx) const;

    // Record target taps from HC streams R_dev [batch, 4, hidden] into internal d_taps_ at `slot`.
    bool record_tap(const float* R_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from pre-mixed HC attention input mixed_dev [batch, hidden] into internal d_taps_ at `slot`.
    bool record_tap_mixed(const float* mixed_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from mixed_dev [batch, hidden] into an external buffer `dst_taps_dev [batch, NT, H]` at `slot`.
    bool record_tap_mixed_to(const float* mixed_dev, float* dst_taps_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);

    // Commit `count` recorded tap rows [0..count-1] (or [0, branch_b_start .. branch_b_start+count-2] when
    // branch_b_start > 0, or arbitrary tree `path_packed` when non-zero) at positions [pos0 .. pos0+count-1].
    bool commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Track C2: Defer commit (1 <= count <= 8) so it fuses into the next draft() cudaGraphExec_t launch!
    // Automatically falls back to immediate commit() when count > 8.
    bool defer_commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                      uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Flush any deferred commit before non-draft paths (SAM-skip, checkpoint save, single-token decode).
    bool ring_matches_position(int32_t pos) const {
        return ring_checkpoint_bytes() && (!pending_commit_.count ||
            int64_t(pending_commit_.pos0) + pending_commit_.count == pos);
    }
    bool flush_pending_commit(void* stream, std::string& err);
    bool has_pending_commit() const { return pending_commit_.count > 0u; }
    // Wave 5C unified spec graph (EXTENSA_UNIFIED_SPEC_GRAPH): the previous round's device-indirect
    // spec-fold accept kernel published this drafter's commit meta + anchor pos + stochastic
    // base_pos directly into the device ctrl slab (d_commit_meta_ / d_anchor_pos_ /
    // d_stoch_params_). arm_unified_reseed() makes the NEXT draft() consume them: fused_commit
    // from the device meta (no host pending_commit_ roundtrip), no ctrl-slab upload for the
    // device-filled regions, and the anchor embedding row re-seeded on-device by
    // spec_fold_df2_load_anchor_embed_dev instead of the host memcpy + H2D. One-shot: draft()
    // disarms after consumption; overflow rounds (accepted > 8) never arm and keep the unfused
    // commit()/flush_pending_commit path.
    void arm_unified_reseed() { unified_reseed_armed_ = true; }
    void disarm_unified_reseed() { unified_reseed_armed_ = false; }
    bool unified_reseed_armed() const { return unified_reseed_armed_; }
    // Wave 5C: host-side mirror of a device-published unified commit meta (identical values: the
    // engine knows count/pos0/branch_b_start/path_packed from the round result). draft() consumes
    // the device meta and clears this mirror; the non-draft flush sites (forward_token /
    // forward_chunk / checkpoint / rewind) use has_pending_commit() + flush_pending_commit() to
    // commit the taps eagerly when draft() has not consumed the meta yet.
    void set_pending_commit_mirror(uint32_t count, int32_t pos0, uint32_t branch_b_start,
                                   uint64_t path_packed) {
        pending_commit_.count = count;
        pending_commit_.pos0 = pos0;
        pending_commit_.branch_b_start = branch_b_start;
        pending_commit_.path_packed = path_packed;
    }
    // Engine-owned mapped host copy of the BF16 embedding table (device-readable rows for the
    // anchor-embed reseed kernel). nullptr = keep the legacy host upload.
    void set_unified_embed_table(const uint16_t* embed_table_mapped_dev) {
        unified_embed_mapped_dev_ = embed_table_mapped_dev;
    }
    // Wave 5C: device ctrl-slab slots the spec-fold accept kernel publishes into (flags bit 0):
    // DFlashCommitMeta / anchor pos [0]=pos [1]=anchor tok / stochastic base_pos.
    DFlashCommitMeta* unified_commit_meta_dev() const { return d_commit_meta_; }
    int32_t* unified_anchor_pos_dev() const { return d_anchor_pos_; }
    DraftStochParams* unified_stoch_params_dev() const { return d_stoch_params_; }
    // Commit `count` (<= 32) tap rows from an external device buffer `[count, NT, H]` into KV ring.
    bool commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err);

    // Run 8-token parallel draft starting from `anchor_tok` at position `pos`,
    // writing `block_size - 1` (7) speculative draft token IDs to `out_draft`
    // and optional marginal probabilities `exp(cand_lp)` to `out_probs` (for adaptive verify window!).
    // When `draft_temp > 0.0f && out_dists != nullptr`, samples stochastic drafts from the conditional
    // top-16 distribution q(·; T, top_p) using Philox4x32-10 and populates `out_dists[0..B-2]` for
    // exact lossless Leviathan-Chen speculative rejection sampling (min(1, p/q) + max(0, p-q)).
    bool draft(int32_t anchor_tok,
               int32_t pos,
               const Qwen4Weights& target_w,
               float* d_logits_buf,
               void* stream,
               int32_t* out_draft,
               std::string& err,
               float* out_probs = nullptr,
               DraftPosDist* out_dists = nullptr,
               float draft_temp = 0.0f,
               float draft_top_p = 1.0f,
               uint64_t draft_seed = 42ull,
               uint32_t target_top_k = 40u,
               float rep_penalty = 1.0f,
               const int32_t* pen_ids_dev = nullptr,
               const uint32_t* pen_counts_dev = nullptr,
               uint32_t n_pen = 0u,
               float beta_low_h = 0.75f,
               float beta_high_h = 0.85f,
               float fixed_mult = 0.0f,
               bool* out_gpu_stoch_used = nullptr,
               int32_t* out_pos0_alt_tok = nullptr,
               float* out_pos0_alt_prob = nullptr,
               float beta_low_h_p1 = 0.75f,
               float beta_high_h_p1 = 0.85f,
               const DraftTreeConfig* tree_cfg = nullptr,
               TreeSpecDesc* out_tree = nullptr,
               float* out_conf = nullptr,
               float* out_conf_exp = nullptr,
               float top_p_p0_high_h = 0.0f);

    struct StochAltBranch {
        int32_t b0_tok{-1};
        int32_t b1_tok{-1};
        float h0{0.0f};
        float res_mass0{0.0f};
        float top1_nom0{1.0f};
        float b1_prob{0.0f};
    };

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }
    const TreeSpecDesc* last_tree_dev() const { return d_out_tree_; }
    const StochAltBranch& last_stoch_alt() const { return last_stoch_alt_; }
    bool copy_draft_dist_slot(uint32_t dst_slot, uint32_t src_slot, uint32_t count, void* stream, std::string& err);

    // OnlineSPEC retired in Pass 1 (always returns nullptr / no-op until engine callers are removed).
    OnlineSpecEntry* online_bias_dev() const { return nullptr; }
    OnlineSpecEntry* online_bias_host() { return nullptr; }
    const OnlineSpecEntry* online_bias_host() const { return nullptr; }
    void reset_online_bias_host();
    ShadowViewSam& shadow_sam() { return shadow_sam_; }
    const ShadowViewSam& shadow_sam() const { return shadow_sam_; }
    void set_shadow_tokenizer(const tokenizer::TiktokenTokenizer* tok) { ext_shadow_tok_ = tok; }
    const tokenizer::TiktokenTokenizer* ensure_shadow_tokenizer(const std::string& model_dir);

    // Phase 10A online speculative draft-width cost models (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }

    // Phase 10B opt-in rejected-row re-anchor state and Markov Branch-B continuation from last draft().
    ReAnchorState& reanchor_state() { return reanchor_state_; }
    const ReAnchorState& reanchor_state() const { return reanchor_state_; }

    // Phase 14B adaptive SAM-skip controllers (separate EMAs for greedy vs stochastic decode).
    SamSkipController& sam_skip(bool stochastic) { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    const SamSkipController& sam_skip(bool stochastic) const { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    bool nvfp4_all_active() const { return nvfp4_all_active_; }
    uint32_t last_pos0_alt_cont(int32_t out_ids[2], float out_probs[2]) const {
        if (out_ids) { out_ids[0] = last_alt_cont_[0]; out_ids[1] = last_alt_cont_[1]; }
        if (out_probs) { out_probs[0] = last_alt_cont_probs_[0]; out_probs[1] = last_alt_cont_probs_[1]; }
        return last_alt_cont_len_;
    }

    // Save/restore the compact ~10.3 MiB KV ring for server prefix-caching checkpoints.
    bool save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const;
    bool restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err);
    uint64_t ring_checkpoint_bytes() const { return loaded_ ? ring_total_bytes_ : 0ull; }

    // 0 = full 248K vocab; otherwise prune draft lm_head to [0..limit) + dynamic 1024-token supplement (64 specials + 1024 context).
    void set_draft_vocab_limit(uint32_t limit);
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return supp_count_; }
    bool using_gpu_selector() const { return use_gpu_selector_; }

    const DFlash2Config& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    uint32_t block_size() const { return cfg_.block_size; }
    uint32_t num_draft_tokens() const { return cfg_.block_size > 0 ? cfg_.block_size - 1u : 0u; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used() + cb_vram_bytes_; }
    bool selector_codebooks_in_vram() const { return d_pred_cb_vram_ != nullptr && d_succ_cb_vram_ != nullptr; }
    double load_sec() const { return load_sec_; }

    static constexpr uint32_t kMaxTapBatch = 32;
    static constexpr uint32_t kSpecialBase = 248044;
    static constexpr uint32_t kSpecialCount = 64;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024;
    static constexpr uint32_t kMaxSuppTokens = kSpecialCount + kMaxDynamicSuppTokens;  // 1088 (<= kTopkChunk=2048)
    static constexpr uint32_t kDefaultDraftVocabLimit = 40960u;

private:
    struct DraftGraphEntry {
        void* exec{nullptr};
        const void* lm_head{nullptr};
        uint32_t eff_vocab{0};
        const void* logits{nullptr};
        const void* stream{nullptr};
        bool gpu_sel{false};
        bool stochastic{false};
        bool pdl_active{false};
        bool reanchor{false};
        const void* pen_ids{nullptr};
        const void* pen_counts{nullptr};
        uint32_t k_cand{16u};
        uint32_t row0_k_cand{0u};
        bool fused_commit{false};
        bool tree_mode{false};
    };

    DFlash2Config cfg_{};
    bool loaded_{false};
    bool nvfp4_all_active_{false};
    double load_sec_{0.0};
    uint32_t ring_cap_{2112};

    VramArena weights_vram_;
    VramArena runtime_vram_;

    ops::Q6Matrix fc_;
    ops::Nvfp4Matrix fc_fp4_;
    ops::Q6Matrix sel_h_;
    ops::Nvfp4Matrix sel_h_fp4_;
    float* hidden_norm_{nullptr};
    float* norm_{nullptr};
    std::vector<DFlash2LayerWeights> layers_;

    // Selector codebooks kept in host RAM (0 MiB VRAM!):
    // Prefer GPU-mapped pinned RAM so the GPU lazy selector reads ~60 KB/round directly inside draft_graph_exec_!
    // Falls back gracefully to pageable host vectors + CPU selector on low-RAM machines.
    void* h_pred_cb_mapped_{nullptr};
    void* d_pred_cb_mapped_{nullptr};
    void* h_succ_cb_mapped_{nullptr};
    void* d_succ_cb_mapped_{nullptr};
    bool use_gpu_selector_{false};
    // Large Blackwell (>= 128 SMs) with >= 24 GiB VRAM and >= 4 GiB headroom after the drafter loads: the codebooks
    // are promoted from mapped host RAM into owned device buffers (freed in release()), removing the selector's
    // serial PCIe round-trips. Never used on smaller GPUs; any failure keeps the mapped host path.
    void* d_pred_cb_vram_{nullptr};
    void* d_succ_cb_vram_{nullptr};
    uint64_t cb_vram_bytes_{0};
    void promote_selector_codebooks_to_vram(uint64_t cb_bytes);
    void free_selector_codebook_vram();
    const uint16_t* selector_pred_cb_dev() const {
        return static_cast<const uint16_t*>(d_pred_cb_vram_ ? d_pred_cb_vram_ : d_pred_cb_mapped_);
    }
    const uint16_t* selector_succ_cb_dev() const {
        return static_cast<const uint16_t*>(d_succ_cb_vram_ ? d_succ_cb_vram_ : d_succ_cb_mapped_);
    }
    std::vector<uint16_t> host_pred_cb_;  // Fallback BF16 [vocab, rank]
    std::vector<uint16_t> host_succ_cb_;  // Fallback BF16 [vocab, rank]

    // Contiguous BF16 or INT8+FP16-scale sliding-window KV ring (zeroed/checkpointed as one slab)
    bool kv_ring_int8_{false};
    uint8_t* d_ring_base_{nullptr};
    uint64_t ring_total_bytes_{0};
    std::vector<uint16_t*> d_ring_k_;      // uint16_t BF16 data when !kv_ring_int8_, else int8_t* cast to uint16_t*
    std::vector<uint16_t*> d_ring_v_;
    std::vector<uint16_t*> d_ring_k_sc_;   // per-(cell, kv_h) FP16 scale when kv_ring_int8_, else empty
    std::vector<uint16_t*> d_ring_v_sc_;

    // Device scratch buffers
    float* d_taps_{nullptr};      // [kMaxTapBatch, num_targets * hidden]
    float* d_ctx_raw_{nullptr};   // [kMaxTapBatch, hidden]
    float* d_ctx_{nullptr};       // [kMaxTapBatch, hidden]
    float* d_kvb_{nullptr};       // [kMaxTapBatch, 2 * kv_dim] (fused K+V output)

    uint16_t* d_emb_bf16_{nullptr};  // [block, hidden]
    float* d_x_{nullptr};            // [block, hidden]
    float* d_xn_{nullptr};           // [block, hidden]
    float* d_bh_{nullptr};           // [block, hidden]
    float* d_dyn_{nullptr};          // [block, 4 * groups]
    float* d_q_{nullptr};            // [block, q_dim]
    float* d_qo_{nullptr};           // [block, q_dim]
    float* d_ao_{nullptr};           // [block, q_dim]
    float* d_tmp_{nullptr};          // [block, hidden]
    float* d_gate_{nullptr};         // [block, ff]
    float* d_up_{nullptr};           // [block, ff]
    float* d_mlp_h_{nullptr};        // [block, ff]
    float* d_sel_h_out_{nullptr};    // [block, rank]
    int32_t* d_cand_ids_{nullptr};   // [block, 64]
    float* d_cand_lp_{nullptr};      // [block, 64]
    float* d_cand_lse_{nullptr};     // [block]
    DraftStochParams* d_stoch_params_{nullptr};
    DraftPosDist* d_draft_dists_{nullptr};  // [16]
    DraftTreeConfig* d_tree_cfg_{nullptr};
    TreeSpecDesc* d_out_tree_{nullptr};
    DFlashCommitMeta* d_commit_meta_{nullptr};
    OnlineSpecEntry* d_online_bias_{nullptr}; // 32 KB prompt-local OnlineSPEC table (fits inside runtime_vram_ slack = 0 MiB extra!)
    float* d_topk_scratch_{nullptr}; // 2-stage shared-memory topk_logprobs scratch (~160 KB)

    // Small pinned host staging for async D2H/H2D
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_cand_ids_{nullptr};
    float* h_cand_lp_{nullptr};
    float* h_cand_lse_{nullptr};
    float* h_sel_h_{nullptr};
    DraftStochParams* h_stoch_params_{nullptr};
    DraftTreeConfig* h_tree_cfg_{nullptr};
    TreeSpecDesc* h_out_tree_{nullptr};
    DFlashCommitMeta* h_commit_meta_{nullptr};
    DFlashCommitMeta pending_commit_{};
    // Wave 5C unified spec graph reseed state (see arm_unified_reseed()).
    bool unified_reseed_armed_{false};
    const uint16_t* unified_embed_mapped_dev_{nullptr};
    int32_t* h_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* d_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* h_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* h_supp_count_{nullptr};  // [1]
    int32_t* d_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* d_supp_count_{nullptr};  // [1]
    int32_t* h_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* h_out_probs_{nullptr};      // [16]
    float* h_out_conf_{nullptr};       // [16]
    float* h_out_conf_exp_{nullptr};   // [16]
    int32_t* d_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* d_out_probs_{nullptr};      // [16]
    float* d_out_conf_{nullptr};       // [16]
    float* d_out_conf_exp_{nullptr};   // [16]

    // Dynamic per-sequence supplement state (specials + prompt/history tokens >= draft_vocab_limit_)
    std::vector<uint8_t> supp_bitset_;
    uint32_t supp_count_{0};
    uint32_t supp_ring_cursor_{kSpecialCount};
    bool supp_dirty_{true};

    // Cached CUDA Graphs for up to 8 (eff_vocab, selector_mode, pdl) configurations (instant switching, zero recapture!)
    std::vector<DraftGraphEntry> draft_graphs_;
    const void* mask_init_emb_key_{nullptr};
    uint32_t draft_vocab_limit_{kDefaultDraftVocabLimit};  // Pruned [0..40960) + dynamic 1024-token supplement
    float* d_sp_logits_{nullptr};                          // [block, kMaxSuppTokens] dynamic supplement logits scratch

    // Phase 10A online cost models & Phase 10B opt-in re-anchor / Markov Branch-B continuation state
    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    ReAnchorState reanchor_state_{};
    SamSkipController sam_skip_greedy_{};
    SamSkipController sam_skip_stoch_{};
    int32_t last_alt_cont_[2]{-1, -1};
    float last_alt_cont_probs_[2]{0.0f, 0.0f};
    uint32_t last_alt_cont_len_{0u};
    StochAltBranch last_stoch_alt_{};

    // Shadow-View SAM + non-owning/lazy tokenizer
    ShadowViewSam shadow_sam_{};
    const tokenizer::TiktokenTokenizer* ext_shadow_tok_{nullptr};
    std::unique_ptr<tokenizer::TiktokenTokenizer> shadow_tok_;
    std::string shadow_tok_dir_;
    bool shadow_tok_tried_{false};
};

// CUDA kernels used by DFlash2Drafter (also exported for unit testing).
namespace dflash2_kernels {

// Mean of 4 HC streams: taps[b, slot * H + d] = 0.25f * sum_{c=0..3} R[b, c, d].
bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err);

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err);

// Convert BF16 [count] -> FP32 [count].
bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err);

// Fused BF16->FP32 unpack + RMSNorm: writes FP32 residual to `out_f32` and RMSNorm(out_f32)*w to `out_norm`
// (and optionally clamped FP16 copy to `out_norm_f16` for FP16-in NVFP4 GEMVs).
bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err,
                         uint16_t* out_norm_f16 = nullptr);

// Standard RMSNorm (NO +1.0f): out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * weight[d].
// When `out_f16` is non-null, writes clamped FP16 directly to `out_f16` (and skips `out_dev` if null).
bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err,
                  uint16_t* out_f16 = nullptr);

// In-place residual add: dst[i] += src[i].
bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err);

// DFlash2 two-tap grouped dynamic convolution along a block's rows:
//   out[t, c] = (base[0, c] + dyn[t, c / group]) * x[t, c]
//             + (t > 0 ? (base[1, c] + dyn[t, groups + c / group]) * x[t - 1, c] : 0)
// When `out_f16` is non-null, writes clamped FP16 directly to `out_f16` (and skips `out_dev` if null).
bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err,
               uint16_t* out_f16 = nullptr);

// Fused DFlash2 post-block dyn_conv2 + in-place residual add + next RMSNorm in ONE launch!
// Updates resid_inout_dev[t, :] += conv_out[t, :] for t in [out_row_start..T) and writes
// xn_out_dev[t - out_row_start, :] = RMSNorm(resid_inout_dev[t, :]) * ln_w_dev
// (plus optional clamped FP16 copy to `xn_out_f16`!).
bool dyn_conv2_add_rmsnorm(const float* x_conv_dev,
                           const float* dyn_dev,
                           uint32_t ld_dyn,
                           const float* base_dev,
                           float* resid_inout_dev,
                           const float* ln_w_dev,
                           float* xn_out_dev,
                           uint32_t T,
                           uint32_t H,
                           uint32_t group,
                           float eps,
                           uint32_t out_row_start,
                           void* stream,
                           std::string& err,
                           uint16_t* xn_out_f16 = nullptr);

// Q/K RMSNorm (NO +1) + full head_dim NeoX half-split RoPE + write K & V (BF16) into circular ring at (pos0+t) % cap.
// If q_in == nullptr (commit mode), only K and V are processed and written to the ring.
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If kv_row_stride > 0, k_in and v_in advance by kv_row_stride floats per token (for fused [T, 2*KV] projections).
bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        uint32_t kv_row_stride = 0u,
                        uint16_t* ring_k_sc = nullptr,
                        uint16_t* ring_v_sc = nullptr,
                        const uint32_t* count_dev = nullptr);

// Track C2: Compact tap rows into dst_taps_dev[0..max_rows-1] according to device commit metadata
// (path_packed or branch_b_start) for graph-fused commit+draft!
bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err);

// Sliding-window GQA over BF16 or INT8 circular KV ring (4-warp parallel Split-KV, zero barriers inside KV loop).
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If split_scratch_floats > 0, dynamically selects up to 6 splits (192 CTAs on 26 SMs) for 2K windows.
// If ring_k_sc != nullptr && ring_v_sc != nullptr, reads per-head INT8+FP16-scale KV ring (-5.16 MiB VRAM!).
bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        float* split_scratch_dev = nullptr,
                        uint32_t split_scratch_floats = 0u,
                        const uint16_t* ring_k_sc = nullptr,
                        const uint16_t* ring_v_sc = nullptr,
                        uint16_t* out_f16_dev = nullptr);

// Exact 2-stage shared-memory log-softmax + top-K (id, log_prob) selection across vocab logits.
// Scratch size required: topk_logprobs_scratch_floats(rows, vocab, top_k) floats.
uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t top_k);

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev = nullptr,
                   uint32_t sp_id_base = 0,
                   uint32_t sp_count = 0,
                   const int32_t* sp_ids_dev = nullptr,
                   const uint32_t* sp_count_dev = nullptr,
                   uint32_t total_vocab = 0,
                   float* out_lse_dev = nullptr,
                   uint32_t row0_top_k = 0u);

// GPU lazy rank-256 bilinear candidate path selector (1 block x 512 threads):
// Reads ONLY the ~119 needed BF16 rows (~60.9 KB) from GPU-mapped pinned host codebooks inside draft_graph_exec_!
bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err,
                                uint32_t alt_cont_steps = 0u,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr);

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, zero graph recapture!):
// Computes top-16 bilinear dots + tail widening (up to 64), applies exact raw-logit repetition penalty
// (cand_lp + cand_lse), entropy-adaptive draft temperature + top-p, writes DraftPosDist to VRAM,
// samples via Philox4x32-10, and emits AdaEDL entropy acceptance proxy in out_probs_dev.
bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err,
                                const DraftTreeConfig* tree_cfg_dev = nullptr,
                                TreeSpecDesc* out_tree_dev = nullptr,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr,
                                const OnlineSpecEntry* online_bias_dev = nullptr);

// Retired OnlineSPEC kernels (no-op stubs retained until engine callers are removed).
bool online_spec_reset(OnlineSpecEntry* table_dev, void* stream, std::string& err);

bool online_spec_update(OnlineSpecEntry* table_dev,
                        const int32_t* tk_ids_dev,
                        const float* tk_vals_dev,
                        uint32_t V,
                        uint32_t eff_k,
                        const DraftPosDist* draft_dists_dev,
                        uint32_t max_rows_to_update,
                        float temperature,
                        float top_p,
                        float alpha,
                        float eta,
                        void* stream,
                        std::string& err,
                        TreeSpecDesc tree = {});

// Phase 14B: Decode Per-Layer Kernel Fusions (100% bit-exact FP32):
// 1. Fused GDN 4-tap causal conv1d + SiLU + Q/K L2-norm + alpha/beta gate/beta preprocess in ONE launch!
//    Replaces gdn_conv_silu_window + gdn_preprocess_window across 30 GDN layers (-30 launches, -7.86 MB traffic/round).
bool gdn_conv_silu_preprocess_window(float* hist_dev,
                                     const float* qkv_in_dev,
                                     const float* conv_w_dev,
                                     float* qkv_out_dev,
                                     const float* alpha_dev,
                                     const float* beta_in_dev,
                                     const float* dt_bias_dev,
                                     const float* a_negexp_dev,
                                     float* gate_out_dev,
                                     float* beta_out_dev,
                                     uint32_t batch,
                                     uint32_t qkv_stride,
                                     uint32_t key_dim,
                                     uint32_t h_k,
                                     uint32_t h_v,
                                     uint32_t head_dim,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     bool write_hist = true,
                                     uint32_t branch_split = 0u,
                                     TreeSpecDesc tree = {});

// 2. Fused MoE Router Top-8 + Device Route Plan in ONE 1-CTA x 256-thread PDL launch (1 <= batch <= 16).
//    Replaces moe_router_top8 + moe_plan_route_batch across 40 layers (-40 launches + zero router_ids/weights reload).
bool moe_router_top8_and_plan_batch(const float* logits_dev,
                                    int32_t* ids_dev,
                                    float* weights_dev,
                                    const int32_t* layer_expert_to_slot_dev,
                                    const uint8_t* cache_base,
                                    uint64_t slot_bytes,
                                    uint32_t batch,
                                    const uint8_t** out_unique_slots_dev,
                                    uint32_t* out_unique_off_dev,
                                    uint32_t* out_unique_cnt_dev,
                                    uint32_t* out_pair_tok_dev,
                                    float* out_pair_w_dev,
                                    uint32_t* out_num_unique_hits_dev,
                                    void* stream,
                                    std::string& err,
                                    bool pack_weights_after_ids = false);

// 3. Fused MoE Combine (GPU hits + optional CPU misses + gated shared expert) + HC Post-Residual + Optional Next RMSNorm.
//    Replaces add_gated_shared_batch + gr_post_residual[_rmsnorm] across 40 layers (-40 launches, eliminates d_b_block_out_ R/W).
//    When next_gamma_dev == nullptr or xn_out_dev == nullptr, performs combine + post-residual write to R_dev only.
bool moe_combine_post_residual_rmsnorm(float* R_dev,
                                       const float* routed_out_dev,
                                       const float* shared_out_dev,
                                       const float* shared_gate_scalars_dev,
                                       const void* cpu_out_dev,
                                       uint32_t has_gpu_mask,
                                       uint32_t has_cpu_mask,
                                       const float* inject_dev,
                                       const float* next_gamma_dev,
                                       float* xn_out_dev,
                                       uint32_t hidden,
                                       uint32_t hc,
                                       float eps,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool cpu_out_f16 = false);

// Convert per-row top-K raw logits into normalized top-K log-probabilities + optional log-sum-exp (for SpecVocab).
bool topk_vals_to_logprobs(float* vals_inplace_dev,
                           float* out_lse_dev,
                           uint32_t batch,
                           uint32_t k,
                           void* stream,
                           std::string& err);

// Blackwell / Ampere+ FP16-activation NVFP4 DFlash2 GEMV + multi-projection fusion + fused 40K bitplane lm_head.
bool df2_fast_tc_supported();

bool df2_nvfp4_gemv_f16in(const ops::Nvfp4Matrix& w,
                          const uint16_t* x_f16_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

// Fused conv_a/conv_f NVFP4 GEMV + pre-block dyn_conv2 -> FP16 out (eliminates 10 launches/round!).
// Optional device allocation: returns false (and clears the non-sticky CUDA OOM error) instead of failing hard.
bool df2_try_alloc_device(void*& out_dev, uint64_t bytes);
void df2_free_device(void* dev);

bool df2_nvfp4_conv_dyn_f16in_f16out(const ops::Nvfp4Matrix& conv_w,
                                     const uint16_t* x_f16_dev,
                                     const float* x_f32_dev,
                                     const float* base_dev,
                                     float* dyn_post_out_dev,
                                     uint32_t ld_dyn,
                                     uint16_t* out_f16_dev,
                                     uint32_t batch,
                                     uint32_t H,
                                     uint32_t group,
                                     void* stream,
                                     std::string& err);

bool df2_nvfp4_qkv_fused_f16in(const ops::Nvfp4Matrix& q_w,
                               const ops::Nvfp4Matrix& kv_w,
                               const uint16_t* x_f16_dev,
                               float* q_out_dev,
                               float* kv_out_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err);

bool df2_nvfp4_gate_up_swiglu_f16in_f16out(const ops::Nvfp4Matrix& gate_w,
                                           const ops::Nvfp4Matrix& up_w,
                                           const uint16_t* x_f16_dev,
                                           uint16_t* out_f16_dev,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err);

// Fused commit FC: reads directly from d_taps_ via d_commit_meta_ indirection (skips compact_taps_by_meta!).
bool df2_nvfp4_commit_fc(const ops::Nvfp4Matrix& fc_w,
                         const float* taps_dev,
                         const DFlashCommitMeta* meta_dev,
                         float* ctx_raw_dev,
                         uint32_t max_rows,
                         void* stream,
                         std::string& err);

// Fused 5-layer commit KV projection + fused 5-layer commit RoPE & KV-ring write (10 launches -> 2 launches!).
bool df2_nvfp4_commit_kv5_f16in(const ops::Nvfp4Matrix* kv_w5,
                                const uint16_t* ctx_f16_dev,
                                float* kv_all_out_dev,
                                const DFlashCommitMeta* meta_dev,
                                uint32_t max_rows,
                                void* stream,
                                std::string& err);

bool df2_qk_rope_ring_write_commit5(const float* kv_all_in_dev,
                                    const float* const* k_norm5,
                                    uint16_t* const* ring_k5,
                                    uint16_t* const* ring_v5,
                                    uint16_t* const* ring_k_sc5,
                                    uint16_t* const* ring_v_sc5,
                                    const DFlashCommitMeta* meta_dev,
                                    uint32_t max_rows,
                                    uint32_t ring_cap,
                                    uint32_t n_kv,
                                    uint32_t head_dim,
                                    float eps,
                                    double rope_theta,
                                    void* stream,
                                    std::string& err);

// Persistent 104-CTA fused 40K bitplane Q6_32 lm_head + dynamic supplement + exact LogSumExp + Top-16!
// Eliminates gemv_q6_batch + gemv_q6_gather_batch + topk_chunk + 2.3 MB d_logits_buf round-trip!
bool df2_lmhead_bp_topk_lse(const ops::Q6Matrix& lm_head,
                            uint32_t eff_vocab,
                            const int32_t* supp_ids_dev,
                            const uint32_t* supp_count_dev,
                            uint32_t max_supp,
                            const uint16_t* x_f16_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            float* scratch_dev,
                            int32_t* out_ids_dev,
                            float* out_lp_dev,
                            float* out_lse_dev,
                            void* stream,
                            std::string& err);

}  // namespace dflash2_kernels

// CPU rank-256 bilinear candidate path selector (reads ~60 KB from host codebooks in ~20 us).
void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       int32_t* out_tokens,
                                       float* out_probs = nullptr,
                                       float* out_conf = nullptr,
                                       float* out_conf_exp = nullptr);

// Checked dynamic offsets for DFlash2Drafter's pinned host staging slab (256-byte aligned).
struct DFlash2PinnedLayout {
    uint64_t off_emb{0};
    uint64_t off_cand_ids{0};
    uint64_t off_cand_lp{0};
    uint64_t off_sel_h{0};
    uint64_t off_supp_ids{0};
    uint64_t off_supp_cnt{0};
    uint64_t off_out_slab{0};   // Contiguous 512-byte D2H output slab
    uint64_t off_cand_lse{0};
    uint64_t off_ctrl_slab{0};  // Contiguous 1024-byte H2D control slab
    uint64_t used_bytes{0};
    uint64_t alloc_bytes{0};
};

DFlash2PinnedLayout compute_dflash2_pinned_layout(uint32_t block_size,
                                                  uint32_t hidden_size,
                                                  uint32_t selector_rank,
                                                  uint32_t max_supp_tokens = DFlash2Drafter::kMaxSuppTokens);

// Pulls device-produced stochastic DraftPosDist rows D2H before CPU verification fallback so
// host rejection sampling uses the true draft distribution q(·) instead of zeroed host memory.
bool pull_gpu_draft_dists_for_host_fallback(DraftPosDist* host_out,
                                            const DraftPosDist* dev_in,
                                            uint32_t n_draft_verify,
                                            uint32_t max_rows,
                                            void* stream,
                                            std::string& err);

}  // namespace extensa::models::qwen4_moe
