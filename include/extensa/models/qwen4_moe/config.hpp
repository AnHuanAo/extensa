#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct Qwen4Config {
    std::string model_type;
    uint32_t hidden_size{0};
    uint32_t num_hidden_layers{0};
    uint32_t num_attention_heads{0};
    uint32_t num_key_value_heads{0};
    uint32_t head_dim{0};
    uint32_t num_experts{0};
    uint32_t num_experts_per_tok{0};
    uint32_t moe_intermediate_size{0};
    uint32_t shared_expert_intermediate_size{0};
    uint32_t vocab_size{0};
    uint32_t hc_count{0};
    uint32_t hc_lowrank{0};
    uint32_t max_position_embeddings{0};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};
    float partial_rotary_factor{0.25f};
    uint32_t indexer_budget{2048};
    uint32_t indexer_compress_ratio{4};
    uint32_t split_ngram_parts{128};
    std::vector<bool> is_full_attn;

    bool matches_a3b_shape(std::string& mismatch) const;
};

struct DenseNvfp4Policy {
    bool shared_nvfp4{false};  // EXTENSA_SHARED_NVFP4=1/0 (default 0; opt-in on sm_70+, ignored on <sm_70 / EXTENSA_DENSE_BF16=1)
    // Reserved policy fields retained for layout compatibility.
    bool qsa_nvfp4{false};
    bool qsa_qo_nvfp4{false};
    bool hc_nvfp4{false};      // EXTENSA_HC_NVFP4=1/0 (default 0; opt-in NVFP4 for both hc.down and hc.up)
    bool hc_up_nvfp4{false};   // EXTENSA_HC_UP_NVFP4=1/0 (default 0; opt-in NVFP4 for hc.up)

    bool any() const { return shared_nvfp4 || qsa_nvfp4 || qsa_qo_nvfp4 || hc_nvfp4 || hc_up_nvfp4; }
};

inline bool vram_reclaim_enabled() {
    if (const char* v = std::getenv("EXTENSA_VRAM_RECLAIM"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

// Opt-in dense weight compression (router_gate BF16->Q6_32, hc.up FP8->Q6_256).
// Kept OFF by default to preserve zero-KLD exact routing and native FP8-TC 1-launch decode HC.
inline bool vram_reclaim_weights_enabled() {
    if (const char* v = std::getenv("EXTENSA_VRAM_RECLAIM_WEIGHTS"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return false;
}

inline bool df2_kv_int8_enabled() {
    return vram_reclaim_enabled();
}

// Lossless 6-bit offset-packed UE4M3 scales for routed NVFP4 experts (EXTENSA_SC6_SCALES).
// Returns: 0 = explicitly disabled, 1 = explicitly enabled, -1 = auto (not set).
// Auto enables SC6 on VRAM-constrained GPUs (saves 48 KiB/expert: -480 MiB host RAM, +92..95 slots on 8 GB GPUs)
// and disables SC6 when all 10,240 legacy 8-bit experts + >= 1,024 KV surplus slots already fit in VRAM (24+ GB GPUs).
inline int sc6_scales_env_override() {
    if (const char* v = std::getenv("EXTENSA_SC6_SCALES"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0 ? 1 : 0;
    }
    return -1;
}

inline bool sc6_scales_enabled() {
    return sc6_scales_env_override() != 0;
}

DenseNvfp4Policy resolve_dense_nvfp4_policy(const DeviceInfo& dev, bool dense_bf16);

// Encodes the resolved dense weight packing policy into a stable bitmask for prefix/logit cache invalidation.
inline uint32_t dense_packing_fingerprint_bits(const DeviceInfo& dev, bool dense_bf16) {
    if (dense_bf16) return 1u;
    const DenseNvfp4Policy pol = resolve_dense_nvfp4_policy(dev, /*dense_bf16=*/false);
    const bool reclaim = vram_reclaim_enabled();
    const bool reclaim_weights = reclaim && vram_reclaim_weights_enabled();
    uint32_t bits = 0u;
    if (pol.shared_nvfp4) bits |= (1u << 1);
    if (pol.hc_nvfp4)     bits |= (1u << 2);
    if (pol.hc_up_nvfp4)  bits |= (1u << 3);
    if (reclaim)          bits |= (1u << 4);
    if (reclaim_weights)  bits |= (1u << 5);
    return bits;
}

struct MemoryPlan {
    uint64_t dense_vram_bytes{0};
    uint64_t gdn_state_vram_bytes{0};
    uint64_t qsa_kv_vram_bytes{0};
    uint64_t workspace_vram_bytes{0};
    uint64_t headroom_vram_bytes{0};
    uint64_t expert_cache_vram_bytes{0};
    uint32_t expert_cache_slots{0};
    uint64_t expert_slot_bytes{Qwen4A3BShape::kExpertSlotBytes};
    uint64_t pinned_experts_ram_bytes{0};
    uint64_t host_embed_ram_bytes{0};
    uint64_t ple_ssd_bytes{0};
    uint32_t ctx_tokens{32768};
    bool fp8_dense{true};
    bool q4_kv{false};
    bool gdn_state_fp16{true};
    bool sc6_scales{false};
    DenseNvfp4Policy nvfp4_policy{};
};

// All-VRAM prefill scratch reserve: expert slots kept above the 10,240 resident experts
// when the host expert arena is released, so megabatch prefill can always borrow scratch.
inline constexpr uint32_t kAllVramPrefillReserveSlots = 1024u;
// Minimum KV pages that must fit in the surplus before the host expert arena may be released.
inline constexpr uint32_t kMinAllVramKvPages = 1u;

uint32_t all_vram_prefill_reserve_slots();

// Smallest expert-slot count at which the host arena may be released (all experts resident,
// full prefill reserve, and at least kMinAllVramKvPages of KV). INT8 (7/page) -> 11,271;
// INT4 (4/page) -> 11,268.
inline constexpr uint32_t all_vram_host_release_min_slots(uint32_t slots_per_kv_page) {
    return Qwen4A3BShape::kTotalExperts + kAllVramPrefillReserveSlots +
           kMinAllVramKvPages * slots_per_kv_page;
}

bool load_config(const std::string& model_dir, Qwen4Config& out, std::string& err);
MemoryPlan compute_memory_plan(const Qwen4Config& cfg,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               bool fp8_dense,
                               bool q4_kv,
                               uint64_t headroom_mib = 256);

void print_memory_plan(const MemoryPlan& plan, const DeviceInfo& dev);

}  // namespace extensa::models::qwen4_moe
