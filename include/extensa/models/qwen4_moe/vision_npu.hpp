#pragma once

#include "extensa/models/qwen4_moe/vision.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

enum class NpuVisionPrecision : uint8_t {
    W8A16 = 0,
    FP16 = 1,
};

struct NpuVisionStats {
    double prep_ms{0.0};
    double load_or_compile_ms{0.0};
    double infer_ms{0.0};
    double total_ms{0.0};
    uint32_t last_bucket{0};
    bool compiled_cold{false};
    bool cache_hit_mem{false};
    bool cache_hit_disk{false};
    NpuVisionPrecision precision{NpuVisionPrecision::W8A16};
};

// Lightweight view into Qwen4VisionEncoder's host weight slabs so NPU can:
//  - Load only patch_b + pos_embed (~5.3 MB) on warm .blob cache hits (skipping 893 MB disk read!).
//  - Load full ViT weights lazily only when compiling a missing bucket .blob.
struct NpuVisionWeightProvider {
    std::function<bool(std::string&)> ensure_pos_loaded;
    std::function<bool(std::string&)> ensure_full_loaded;

    std::function<const float*()> patch_bias_f32;
    std::function<const uint16_t*()> pos_embed_bf16;
    std::function<const uint16_t*()> patch_weight_bf16;

    struct BlockPtrs {
        const float* norm1_w{nullptr};
        const float* norm1_b{nullptr};
        const uint16_t* qkv_w{nullptr};
        const float* qkv_b{nullptr};
        const uint16_t* proj_w{nullptr};
        const float* proj_b{nullptr};
        const float* norm2_w{nullptr};
        const float* norm2_b{nullptr};
        const uint16_t* fc1_w{nullptr};
        const float* fc1_b{nullptr};
        const uint16_t* fc2_w{nullptr};
        const float* fc2_b{nullptr};
    };
    struct MergerPtrs {
        const float* norm_w{nullptr};
        const float* norm_b{nullptr};
        const uint16_t* fc1_w{nullptr};
        const float* fc1_b{nullptr};
        const uint16_t* fc2_w{nullptr};
        const float* fc2_b{nullptr};
    };

    std::function<BlockPtrs(uint32_t)> block_ptrs;
    std::function<MergerPtrs()> merger_ptrs;
};

#ifdef ENABLE_EXPERIMENTAL_NPU_VISION
// Environment controls:
//   EXTENSA_NPU_VISION=1/0              (default: 0, opt-in)
//   EXTENSA_NPU_VISION_PREC=w8a16|fp16  (default: w8a16)
//   EXTENSA_NPU_VISION_MAX_PATCHES=N    (default: 2048, allowed 256..3200)
//   EXTENSA_NPU_VISION_CACHE_DIR=path   (default: $XDG_CACHE_HOME/extensa/npu-vision)
bool npu_vision_env_enabled();
NpuVisionPrecision npu_vision_env_precision();
uint32_t npu_vision_env_max_patches();
std::string default_npu_vision_cache_dir();

// Select tightest static bucket >= num_patches and <= max_patches, or 0 if unsupported (triggers CUDA fallback).
uint32_t select_npu_vision_bucket(uint32_t num_patches, uint32_t max_patches = 2048u);

// Pure math helpers (exposed for unit tests on hosts with or without an NPU).
uint16_t npu_f32_to_fp16(float f);
float npu_fp16_to_f32(uint16_t h);

// Fill [bucket_patches] FP16 additive attention mask: 0.0 for [0..valid_patches-1], -10000.0 for padded tail.
void fill_npu_vision_attention_mask(uint32_t valid_patches, uint32_t bucket_patches, uint16_t* dst_fp16);

// Fill [bucket_patches, head_dim/2] FP16 2D axial RoPE cos/sin tables matching vision_ops.cu exactly.
void fill_npu_vision_rope_2d(const ImageGridTHW& grid,
                             uint32_t merge_size,
                             uint32_t head_dim,
                             double rope_theta,
                             uint32_t bucket_patches,
                             uint16_t* dst_cos_fp16,
                             uint16_t* dst_sin_fp16);

// Zero-build-dep runtime-dlopen Intel NPU backend for Qwen4 Vision Encoder (0 MiB VRAM borrowed).
class Qwen4NpuVisionBackend {
public:
    Qwen4NpuVisionBackend();
    ~Qwen4NpuVisionBackend();

    Qwen4NpuVisionBackend(const Qwen4NpuVisionBackend&) = delete;
    Qwen4NpuVisionBackend& operator=(const Qwen4NpuVisionBackend&) = delete;

    // Probes libopenvino_c (via dlopen) and an "NPU" device. Returns false cleanly if unavailable.
    bool init(const std::string& model_dir, const VisionConfig& cfg, std::string& err);
    bool is_ready() const;
    uint32_t max_patches() const;
    NpuVisionPrecision precision() const;
    const std::string& device_name() const;

    // Returns true iff ready and every image fits within configured static NPU buckets.
    bool can_encode(const std::vector<PreprocessedImage>& images) const;

    // Encode all images on NPU (0 MiB VRAM), caching compiled .blob per bucket on disk + in-memory LRU.
    bool encode_images(const std::vector<PreprocessedImage>& images,
                       const NpuVisionWeightProvider& weights,
                       VisionEmbeddingBatch& out,
                       NpuVisionStats* stats,
                       std::string& err);

    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#else
inline bool npu_vision_env_enabled() { return false; }
inline NpuVisionPrecision npu_vision_env_precision() { return NpuVisionPrecision::W8A16; }
inline uint32_t npu_vision_env_max_patches() { return 0u; }
inline std::string default_npu_vision_cache_dir() { return {}; }
inline uint32_t select_npu_vision_bucket(uint32_t, uint32_t = 2048u) { return 0u; }

// No-op stub when built without --enable-npu-vision.
class Qwen4NpuVisionBackend {
public:
    Qwen4NpuVisionBackend() = default;
    ~Qwen4NpuVisionBackend() = default;

    Qwen4NpuVisionBackend(const Qwen4NpuVisionBackend&) = delete;
    Qwen4NpuVisionBackend& operator=(const Qwen4NpuVisionBackend&) = delete;

    bool init(const std::string&, const VisionConfig&, std::string& err) {
        err = "NPU vision backend disabled at build time (--enable-npu-vision)";
        return false;
    }
    bool is_ready() const { return false; }
    uint32_t max_patches() const { return 0u; }
    NpuVisionPrecision precision() const { return NpuVisionPrecision::W8A16; }
    const std::string& device_name() const {
        static const std::string kEmpty;
        return kEmpty;
    }
    bool can_encode(const std::vector<PreprocessedImage>&) const { return false; }
    bool encode_images(const std::vector<PreprocessedImage>&,
                       const NpuVisionWeightProvider&,
                       VisionEmbeddingBatch&,
                       NpuVisionStats*,
                       std::string& err) {
        err = "NPU vision backend disabled at build time (--enable-npu-vision)";
        return false;
    }
    void release() {}
};
#endif  // ENABLE_EXPERIMENTAL_NPU_VISION

}  // namespace extensa::models::qwen4_moe
