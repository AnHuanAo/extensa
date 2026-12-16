#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Returns true when FP8-E4M3 Tensor Core dense prefill (cublasLt) is supported & enabled
// (default ON on sm_89+ / Ada & Blackwell, toggleable via EXTENSA_PREFILL_FP8_TC=1/0).
bool prefill_fp8_tc_enabled();

// Lightweight cuBLAS/cuBLASLt Tensor Core wrapper for batched prefill GEMMs (B >= 2).
class BlasContext {
public:
    BlasContext() = default;
    ~BlasContext();

    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    bool init(void* stream, std::string& err);
    bool set_workspace(void* ws_dev, uint64_t bytes, std::string& err);
    void release();
    bool is_sm61() const { return is_sm61_; }
    bool is_sm75() const { return is_sm75_; }

    // Y[B, rows] = X[B, cols] @ (W_fp8[rows, cols] * row_scales[rows])^T
    // Uses `w_bf16_scratch` (at least rows * cols * 2 bytes) and `x_bf16_scratch` (at least B * cols * 2 bytes)
    // to execute on Blackwell BF16 Tensor Cores with FP32 accumulation!
    bool gemm_fp8_batch(const Fp8Matrix& w,
                        const float* x_f32_dev,
                        float* y_f32_dev,
                        uint32_t batch,
                        uint16_t* w_bf16_scratch,
                        uint16_t* x_bf16_scratch,
                        void* stream,
                        std::string& err);

    // Y[B, rows] = X[B, cols] @ (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32]))^T
    bool gemm_mxfp8_batch(const MxFp8Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (e2m1(W) * fp8(group_scales) * row_scales)^T
    bool gemm_nvfp4_batch(const Nvfp4Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (Q6_32(W) * fp8(group_scales) * row_scales)^T
    bool gemm_q6_batch(const Q6Matrix& w,
                       const float* x_f32_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint16_t* w_bf16_scratch,
                       uint16_t* x_bf16_scratch,
                       void* stream,
                       std::string& err);

    // Y[B, rows] = X[B, cols] @ W_bf16[rows, cols]^T
    bool gemm_bf16_batch(const uint16_t* w_bf16_dev,
                         const float* x_f32_dev,
                         float* y_f32_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         uint16_t* x_bf16_scratch,
                         void* stream,
                         std::string& err);

    // Dequant-once / pre-converted BF16 Tensor Core helpers (eliminates 11x redundant per-tile weight unpacks in prefill!):
    bool dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool dequant_mxfp8_to_bf16(const MxFp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err);
    bool gemm_bf16_raw(const uint16_t* w_bf16_dev,
                       const uint16_t* x_bf16_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint32_t rows,
                       uint32_t cols,
                       void* stream,
                       std::string& err);
    bool gemm_bf16_raw_to_bf16(const uint16_t* w_bf16_dev,
                               const uint16_t* x_bf16_dev,
                               uint16_t* y_bf16_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               void* stream,
                               std::string& err);

    // Phase 7A: Blackwell / Ada FP8-E4M3 Tensor Core dense prefill via cublasLt.
    // Q6_32 -> FP8-E4M3 scales (q * gs) from [-7936, +7936] into [-448, +448]; pass kQ6Fp8Alpha
    // with w.row_scales as w_row_scales_dev to recover exact unscaled product.
    static constexpr float kQ6Fp8Alpha = (31.0f * 256.0f) / 448.0f;

    bool fp8_tc_supported() const { return cc_ >= 89 && lt_handle_ != nullptr; }

    bool dequant_q6_to_fp8(const Q6Matrix& w, uint8_t* dst_fp8, void* stream, std::string& err);
    bool dequant_mxfp8_to_fp8(const MxFp8Matrix& w,
                              uint8_t* dst_fp8,
                              float* dst_row_scales,
                              void* stream,
                              std::string& err);
    bool quantize_f32_to_fp8_rowwise(const float* src_f32,
                                     uint8_t* dst_fp8,
                                     float* dst_row_scales,
                                     uint32_t rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err);
    // Phase 7C: Single-pass F32 -> (FP8 + per-row scale) AND BF16 (keeps GDN 512-tok super-tile L2-hot!).
    bool quantize_f32_to_fp8_and_bf16(const float* src_f32,
                                      uint8_t* dst_fp8,
                                      float* dst_row_scales,
                                      uint16_t* dst_bf16,
                                      uint32_t rows,
                                      uint32_t cols,
                                      void* stream,
                                      std::string& err);
    bool quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16,
                                      uint8_t* dst_fp8,
                                      float* dst_row_scales,
                                      uint32_t rows,
                                      uint32_t cols,
                                      void* stream,
                                      std::string& err);
    bool silu_scale_quantize_f32_to_fp8(const float* src_f32,
                                        uint8_t* dst_fp8,
                                        float* dst_row_scales,
                                        uint32_t rows,
                                        uint32_t cols,
                                        float mul,
                                        void* stream,
                                        std::string& err);
    bool fill_f32(float* dst_f32, float value, uint32_t count, void* stream, std::string& err);

    // Y_f32[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch]
    // Either scale pointer may be nullptr (treated as 1.0f).
    bool gemm_fp8_raw(const uint8_t* w_fp8_dev,
                      const float* w_row_scales_dev,
                      const uint8_t* x_fp8_dev,
                      const float* x_tok_scales_dev,
                      float* y_f32_dev,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols,
                      float alpha,
                      void* stream,
                      std::string& err);

    // Y_bf16[batch, rows] = bf16(alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch])
    bool gemm_fp8_raw_to_bf16(const uint8_t* w_fp8_dev,
                              const float* w_row_scales_dev,
                              const uint8_t* x_fp8_dev,
                              const float* x_tok_scales_dev,
                              uint16_t* y_bf16_dev,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols,
                              float alpha,
                              void* stream,
                              std::string& err);

    // sm_61 FP32 prefill hoist: dequant ONCE per layer into a big borrowed buffer, then per-tile
    // raw FP32 Sgemm — skips per-tile BF16 re-staging of weights+activations entirely
    // (Pascal has no BF16 tensor cores; cublasSgemm on FP32 is the fast path).
    bool dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool dequant_mxfp8_to_f32(const MxFp8Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err);
    bool gemm_f32_raw(const float* w_f32_dev,
                      const float* x_f32_dev,
                      float* y_f32_dev,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols,
                      void* stream,
                      std::string& err);

private:
    bool ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err);
    bool ensure_sm75_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err);
    bool gemm_fp8_impl(const uint8_t* w_fp8_dev,
                       const float* w_row_scales_dev,
                       const uint8_t* x_fp8_dev,
                       const float* x_tok_scales_dev,
                       void* y_dev,
                       bool out_bf16,
                       uint32_t batch,
                       uint32_t rows,
                       uint32_t cols,
                       float alpha,
                       void* stream,
                       std::string& err);

    void* handle_{nullptr};
    void* lt_handle_{nullptr};
    void* lt_cache_{nullptr};
    bool is_sm61_{false};
    bool is_sm75_{false};
    void* ws_dev_{nullptr};
    uint64_t ws_bytes_{0};
    void* fallback_ws_dev_{nullptr};
    uint64_t fallback_ws_bytes_{0};
    uint8_t* nvfp4_fp8_cache_dev_{nullptr};
    uint64_t nvfp4_fp8_cache_cap_{0};
    const void* nvfp4_fp8_cache_src_{nullptr};
    void* nvfp4_fp8_cache_stream_{nullptr};
    uint64_t nvfp4_fp8_cache_gen_{0};
    int cc_{0};
};

// -----------------------------------------------------------------------------
// v0.8 Prefill Accelerators (Blackwell sm_120a + portable fallbacks)
// -----------------------------------------------------------------------------

// Runtime toggle for Blackwell L2 discard of dead prefill scratch buffers
// (EXTENSA_PREFILL_L2_DISCARD=1/0, default 1 on sm_120a + CUDA >= 13.4, 0 otherwise).
bool prefill_l2_discard_enabled();

// Drop dead dirty cachelines strictly inside [ptr, ptr + bytes) from L2 without DRAM write-back.
// Safe no-op on non-Blackwell GPUs, CUDA < 13.4, or when EXTENSA_PREFILL_L2_DISCARD=0.
bool discard_l2_buffer(void* ptr, size_t bytes, void* stream, std::string& err);

// Runtime toggle for 2-Term Residual NVFP4 MoE Prefill (x ~= A_hi + A_lo, dual m16n8k64 FP4 TC MMA):
// (EXTENSA_MOE_PREFILL_FP4_2TERM=1/0, default 1 on sm_100+/sm_120a, 0 otherwise).
bool moe_prefill_fp4_2term_enabled();

// Scratch bytes required for 2-term residual NVFP4 activations of shape [n_rows, cols]:
//   c_hi[n_rows, cols/2] + c_lo[n_rows, cols/2] + s_hi[n_rows, cols/16] + s_lo[n_rows, cols/16] + s2[n_rows].
inline uint64_t nvfp4_2term_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t c_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t r_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return 2ull * c_b + 2ull * s_b + r_b;
}

// Scratch bytes required for 2-term residual NVFP4 intermediate + per-64-col block scale + exact tile table.
inline uint64_t nvfp4_2term_inter_scratch_bytes(uint32_t max_pairs,
                                                uint32_t inter_size,
                                                uint32_t max_tiles = 1024u) {
    const uint64_t c_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t b_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    const uint64_t t_b = (static_cast<uint64_t>(max_tiles) * 16ull + 256ull + 255ull) & ~255ull;
    return 2ull * c_b + 2ull * s_b + b_b + t_b;
}

// 2-Term Residual NVFP4 Grouped MoE Prefill (Blackwell sm_120a):
//   - Decomposes x ~= A_hi + A_lo (shared per-row s2) -> ~0.9% RMS error (11x tighter than 1-term FP4!).
//   - Exact GPU tile table (TM=64) handles ALL cnt >= 1 uniformly with ZERO empty CTAs & ZERO F16 fallback.
//   - Fetches each NVFP4 expert weight tile ONCE per dual m16n8k64 FP4 TC MMA with L2 Evict::first streaming.
//   - Fuses Gate + Up + SwiGLU + per-64-col 2-term inter quantization directly into inter_2term_scratch_dev.
//   - Requires hidden_size % 128 == 0 && inter_size % 128 == 0 on sm_100+/sm_120a.
bool nvfp4_experts_batch_grouped_2term(const uint8_t* const* unique_slots_dev,
                                       const uint32_t* unique_off_dev,
                                       const uint32_t* unique_cnt_dev,
                                       uint32_t num_unique,
                                       const uint32_t* pair_tok_dev,
                                       const float* pair_w_dev,
                                       const float* x_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t gate_data_off,
                                       uint64_t gate_scale_off,
                                       uint64_t up_data_off,
                                       uint64_t up_scale_off,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       void* stream,
                                       std::string& err,
                                       bool zero_out,
                                       float gate_softcap,
                                       float up_softcap,
                                       uint8_t* x_2term_scratch_dev,
                                       bool x_2term_ready,
                                       uint8_t* inter_2term_scratch_dev,
                                       uint32_t wave_total_pairs);

// Track D1: Runtime toggle for Fused FP8-TC Hyper-Connection Prefill (hc.up + silu + gated mix + quant):
// (EXTENSA_PREFILL_HC_FP8TC=1/0, default 1 on sm_120a, opt-in on sm_89, 0 on < sm_89).
bool prefill_hc_fp8tc_enabled();

// Track D1: Fused FP8-TC HC Prefill (eliminates 21+ GB hc_gate_bf16 materialization & 2 launches/tile):
//   Computes gate[b,c,d] = up[c*H+d, :] @ silu(hc_lo[b, :] / 4) in FP8 Tensor Cores (m16n8k32),
//   fuses mixed[b,d] = 0.25 * sum_c xn_bf16[b,c,d] * sigmoid(gate[b,c,d]) in registers,
//   and emits requested mixed_f32 / mixed_bf16 / rowwise mixed_fp8 (+ mixed_scales).
//   Requires hidden == 2048, hc_count == 4, up.rows == 8192, up.cols == 256,
//   and native FP8 weights (!up.is_nvfp4() && !up.is_q6_256() && up.bf16_ref == nullptr).
bool hc_up_silu_mix_quant_prefill_fp8_tc(const Fp8Matrix& up,
                                         const float* hc_lo_f32_dev,
                                         const uint16_t* xn_bf16_dev,
                                         float* mixed_f32_dev,
                                         uint16_t* mixed_bf16_dev,
                                         uint8_t* mixed_fp8_dev,
                                         float* mixed_scales_dev,
                                         uint16_t* tmp_mixed_bf16_dev,
                                         uint32_t batch,
                                         uint32_t hidden,
                                         uint32_t hc_count,
                                         void* stream,
                                         std::string& err,
                                         bool discard_xn_l2 = false);

}  // namespace extensa::ops
