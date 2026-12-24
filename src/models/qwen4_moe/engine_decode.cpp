// Module: Qwen4Engine core decode execution (single-token & batched HC read, MoE resolution, forward passes).
// Siblings: engine_decode_spec.cpp (DFlash2/SAM speculative step & rollback); shared header: engine_internal.hpp.
// Entry points: Qwen4Engine::{run_hyper_conn_read,resolve_and_run_moe,forward_token,
//   run_hyper_conn_read_batch,resolve_and_run_moe_batch,forward_chunk}.
// Targets: single-token & batch<=8 decode across all-VRAM device plan and PCIe-streaming CPU/GPU hybrid paths.

#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/w5_fusions.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#include <thread>

namespace extensa::models::qwen4_moe {

namespace {

// Wave 5B review B2: host-side predicates mirroring EVERY fused-launcher rejection (gemv_q6.cu)
// ANDed with large_blackwell_decode(). The engine guards AND these in, so unsupported configs
// FALL BACK to the legacy path instead of the launcher rejecting and aborting the round.
// sm_61 is covered by large_blackwell_decode() (it is false there), matching the F1 launcher's
// detail::sm61_device() rejection.
bool w5_f1_supported(const extensa::ops::Q6Matrix& down, const extensa::ops::Fp8Matrix& up) {
    return extensa::ops::large_blackwell_decode() &&
           down.bf16_ref == nullptr && up.bf16_ref == nullptr &&
           !down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256() &&
           down.blocks != nullptr && down.row_scales != nullptr &&
           up.data != nullptr && up.row_scales != nullptr;
}
bool w5_f3_supported(const extensa::ops::Q6Matrix& w) {
    return extensa::ops::large_blackwell_decode() &&
           w.bf16_ref == nullptr && !w.is_nvfp4() && !extensa::ops::q6_is_bitplane(w) &&
           w.blocks != nullptr && w.row_scales != nullptr;
}
bool w5_f6_ple1_supported(const extensa::ops::Q6Matrix& key_w, const extensa::ops::Q6Matrix& val_w) {
    return extensa::ops::large_blackwell_decode() &&
           key_w.bf16_ref == nullptr && val_w.bf16_ref == nullptr &&
           !key_w.is_nvfp4() && !val_w.is_nvfp4() &&
           !extensa::ops::q6_is_bitplane(key_w) && !extensa::ops::q6_is_bitplane(val_w) &&
           key_w.blocks != nullptr && val_w.blocks != nullptr &&
           key_w.row_scales != nullptr && val_w.row_scales != nullptr;
}

inline void host_cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_pause();
#endif
}

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
inline uint64_t host_rdtsc() { return __rdtsc(); }
inline uint64_t host_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        int r[4] = {0, 0, 0, 0};
        __cpuid(r, 0);
        const uint32_t max_leaf = static_cast<uint32_t>(r[0]);
        if (max_leaf >= 0x15u) {
            __cpuidex(r, 0x15, 0);
            const uint32_t denom = static_cast<uint32_t>(r[0]);
            const uint32_t num = static_cast<uint32_t>(r[1]);
            const uint32_t crystal = static_cast<uint32_t>(r[2]);
            if (denom > 0u && num > 0u && crystal > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal) * num) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) return std::max<uint64_t>(500ull, hz / 1000000ull);
            }
        }
        if (max_leaf >= 0x16u) {
            __cpuidex(r, 0x16, 0);
            const uint32_t mhz = static_cast<uint32_t>(r[0]) & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) return static_cast<uint64_t>(mhz);
        }
        return 3000ull;
    }();
    return cached;
}
#if defined(__clang__)
__attribute__((target("waitpkg")))
#endif
inline void host_umwait_c02_u32_lt(uint32_t* addr, uint32_t target, uint64_t deadline_tsc) {
    _umonitor(static_cast<void*>(addr));
    if (static_cast<int32_t>(std::atomic_ref<uint32_t>(*addr).load(std::memory_order_acquire) - target) < 0) {
        // Control bit 0 = 0 -> C0.2 deep power saving (preserves Dynamic Boost TDP) with instant PCIe snoop wake!
        (void) _umwait(0u, deadline_tsc);
    }
}
#define EXTENSA_DECODE_HAS_WAITPKG 1
#elif (defined(__x86_64__) || defined(__i386__)) && \
      ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9))
inline uint64_t host_rdtsc() { return __builtin_ia32_rdtsc(); }
inline uint64_t host_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        const uint32_t max_leaf = static_cast<uint32_t>(__get_cpuid_max(0u, nullptr));
        if (max_leaf >= 0x15u) {
            uint32_t denom = 0, num = 0, crystal = 0, edx = 0;
            __cpuid_count(0x15u, 0u, denom, num, crystal, edx);
            if (denom > 0u && num > 0u && crystal > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal) * num) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) return std::max<uint64_t>(500ull, hz / 1000000ull);
            }
        }
        if (max_leaf >= 0x16u) {
            uint32_t base_mhz = 0, max_mhz = 0, bus_mhz = 0, edx = 0;
            __cpuid_count(0x16u, 0u, base_mhz, max_mhz, bus_mhz, edx);
            const uint32_t mhz = base_mhz & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) return static_cast<uint64_t>(mhz);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = host_rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t c1 = host_rdtsc();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us > 100.0 && c1 > c0) {
            return std::clamp<uint64_t>(static_cast<uint64_t>((c1 - c0) / us), 500ull, 10000ull);
        }
        return 3000ull;
    }();
    return cached;
}
__attribute__((target("waitpkg")))
inline void host_umwait_c02_u32_lt(uint32_t* addr, uint32_t target, uint64_t deadline_tsc) {
    _umonitor(static_cast<void*>(addr));
    if (static_cast<int32_t>(std::atomic_ref<uint32_t>(*addr).load(std::memory_order_acquire) - target) < 0) {
        // Control bit 0 = 0 -> C0.2 deep power saving (preserves Dynamic Boost TDP) with instant PCIe snoop wake!
        (void) _umwait(0u, deadline_tsc);
    }
}
#define EXTENSA_DECODE_HAS_WAITPKG 1
#else
inline uint64_t host_rdtsc() { return 0ull; }
inline uint64_t host_tsc_per_us() { return 3000ull; }
inline void host_umwait_c02_u32_lt(uint32_t*, uint32_t, uint64_t) { host_cpu_pause(); }
#define EXTENSA_DECODE_HAS_WAITPKG 0
#endif

uint32_t device_join_spin_us() {
    static const uint32_t spin_us = []() -> uint32_t {
        const char* env_v = std::getenv("EXTENSA_PCORE_SPIN_US");
        if (env_v != nullptr && env_v[0] != '\0') {
            const int v = std::atoi(env_v);
            return static_cast<uint32_t>(std::clamp(v, 0, 500));
        }
        return 35u;
    }();
    return spin_us;
}

bool wait_mapped_seq_u32(uint32_t& field, uint32_t target, void* stream, bool kick_on_wait, std::string& err) {
    std::atomic_ref<uint32_t> ref(field);
    if (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) >= 0) return true;
    if (kick_on_wait) {
        if (!kernels::device_join_kick_stream(stream, err)) return false;
        if (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) >= 0) return true;
    }
    const bool use_waitpkg = (EXTENSA_DECODE_HAS_WAITPKG != 0) && ops::cpu_low_power_cuda_wait_enabled();
    const uint64_t tpu = host_tsc_per_us();
    const uint64_t spin_tsc = static_cast<uint64_t>(device_join_spin_us()) * tpu;
    const uint64_t umwait_slice_tsc = 15ull * tpu;
    const uint64_t t_start_tsc = host_rdtsc();
    uint32_t sleep_iters = 0u;
    uint32_t poll_iter = 0u;
    std::chrono::steady_clock::time_point t0{};
    while (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) < 0) {
        // Hybrid wait: P-core short-spin (EXTENSA_PCORE_SPIN_US), then UMWAIT C0.2 slices; pure pause without WAITPKG.
        if (!use_waitpkg) {
            host_cpu_pause();
            ++poll_iter;
            if ((poll_iter & 65535u) == 0u) ++sleep_iters;
        } else {
            const uint64_t now = host_rdtsc();
            if (spin_tsc > 0ull && (now - t_start_tsc) < spin_tsc) {
                // Keep Core 0 P-core boosted at max turbo across tight inter-layer waits (matches EXTENSA_PCORE_SPIN_US).
                host_cpu_pause();
                continue;
            }
            // Deep C0.2 UMONITOR/UMWAIT: matches TPAUSE C0.2 Dynamic Boost savings AND wakes instantly on PCIe snoop!
            host_umwait_c02_u32_lt(&field, target, now + umwait_slice_tsc);
            ++sleep_iters;
        }
        if (sleep_iters > 0u && (sleep_iters & 255u) == 0u) {
            if (t0 == std::chrono::steady_clock::time_point{}) t0 = std::chrono::steady_clock::now();
            if (!kernels::device_join_kick_stream(stream, err)) return false;
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms > 5000) {
                err = "device_join host doorbell wait timed out (>5000 ms)";
                return false;
            }
        }
    }
    return true;
}

// Any failure between submission and the PLE layer must retire the reads
// before another decode can reuse the engine's scratch or the store's ring.
struct ScopedPleWait {
    IoUringStore* io{nullptr};
    ~ScopedPleWait() {
        if (io) {
            std::string ignored;
            (void)io->wait_batch(ignored);
        }
    }
};

// C++20 zero-overhead hooks for Phase 13A integration (compiles cleanly standalone on feat/p13b
// and binds automatically to Qwen4Engine's Phase 13A methods/constants when merged!).
template <typename EngineT>
inline bool maybe_stage_nvme_kv_pages(EngineT* self,
                                      uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool compact_blocks,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    if constexpr (requires(EngineT& e) {
                      { e.has_nvme_spilled_kv() } -> std::convertible_to<bool>;
                      { e.stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err) } -> std::convertible_to<bool>;
                  }) {
        if (self->has_nvme_spilled_kv()) {
            return self->stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err);
        }
    }
    return true;
}

// Phase 14B: Thread-local handoff from resolve_and_run_moe_batch() -> forward_chunk() so MoE combine fuses
// directly into HC post-residual + next RMSNorm with zero edits to engine.hpp!
struct PendingMoeCombine {
    const Qwen4Engine* owner{nullptr};
    uint32_t has_gpu_mask{0u};
    uint32_t has_cpu_mask{0u};
    bool cpu_out_f16{false};
    bool defer_combine{false};
    bool valid{false};
    const uint16_t* mapped_cpu_out_f16{nullptr};
};

thread_local PendingMoeCombine tl_pending_moe_combine{};

struct ScopedPendingMoeCombineClear {
    ~ScopedPendingMoeCombineClear() { tl_pending_moe_combine = {}; }
};

// all_vram B=1 decode: forward_token() redirects into forward_chunk()'s fused batched lambdas + all_vram graph.
// The marker stops forward_chunk() from routing batch=1 straight back to forward_token() (zero engine.hpp edits).
thread_local bool tl_b1_graph_redirect = false;

struct ScopedB1GraphRedirect {
    ScopedB1GraphRedirect() {
        EXTENSA_ASSERT(!tl_b1_graph_redirect);
        tl_b1_graph_redirect = true;
    }
    ~ScopedB1GraphRedirect() { tl_b1_graph_redirect = false; }
    ScopedB1GraphRedirect(const ScopedB1GraphRedirect&) = delete;
    ScopedB1GraphRedirect& operator=(const ScopedB1GraphRedirect&) = delete;
};

// forward_token_and_sample() greedy request: the redirected all_vram B=1 graph may replace the full lm_head with a
// fused (screened) argmax into d_argmax_id_ (b1_lmhead_mode = 2). forward_chunk() sets `done` only when it actually
// did so; otherwise d_logits_ holds the exact full logits and the caller falls back to sample_next().
// Plain forward_token() never sets `requested`, so dump-logits & friends always get full d_logits_.
struct B1GreedyArgmaxRequest {
    bool requested{false};
    bool done{false};
};
thread_local B1GreedyArgmaxRequest tl_b1_greedy{};

struct ScopedB1GreedyArgmaxRequest {
    ScopedB1GreedyArgmaxRequest() {
        EXTENSA_ASSERT(!tl_b1_greedy.requested);
        tl_b1_greedy = B1GreedyArgmaxRequest{true, false};
    }
    ~ScopedB1GreedyArgmaxRequest() { tl_b1_greedy = B1GreedyArgmaxRequest{}; }
    bool done() const { return tl_b1_greedy.done; }
    ScopedB1GreedyArgmaxRequest(const ScopedB1GreedyArgmaxRequest&) = delete;
    ScopedB1GreedyArgmaxRequest& operator=(const ScopedB1GreedyArgmaxRequest&) = delete;
};

}  // namespace

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
    }
    if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, stream_, err)) return false;
    }
    return true;
}

// All ring copies share copy_stream_. Wait once on the first active slot when
// blocking, then publish in ring order regardless of individual DMA timing.
bool Qwen4Engine::drain_promo_ring(bool blocking, bool update_device_map, std::string& err) {
    bool synced = false;
    for (auto& ps : promo_ring_) {
        if (!ps.active) continue;
        if (blocking) {
            if (!synced && !cuda_stream_sync(copy_stream_, err)) return false;
            synced = true;
        } else if (!cuda_event_query_ready(ps.ev_done)) {
            continue;
        }
        if (ps.vram_slot < active_expert_slots_) {
            slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
            expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
            heap_push(ps.vram_slot);
            if (update_device_map) device_expert_map_dirty_ = true;
        }
        ps.active = false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // B3: Dedicated zero-sync all_vram path for B=1 decode on 24-96 GB GPUs:
    // 0 D2H, 0 ev_router_ syncs, 0 host grouping, 0 LRFU/heap updates!
    const auto& el = w_->expert_layout;
    const bool all_vram_1 = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                             w_->sc6_outlier_count == 0u &&
                             d_expert_to_slot_ != nullptr && w_->expert_cache_vram.base() != nullptr);
    if (all_vram_1) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        prof_start();
        if (w5_fusion_switches().f2 && lw.router_gate_q6.blocks == nullptr && d_w5_router_done_ != nullptr) {
            // F2: fused BF16 router GEMV + top-8 + device route plan (B=1 <= 8). Q6 router and
            // wider batches keep the legacy gemv + top8_plan path below.
            if (!ops::moe_router_bf16_top8_plan_batch(
                    lw.router_gate, d_mixed_, d_router_logits_, d_router_ids_, d_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    w_->expert_cache_vram.base(), el.slot_bytes, 1u,
                    d_w5_router_done_,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        } else {
            if (lw.router_gate_q6.blocks != nullptr) {
                if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, stream_, err)) return false;
            } else {
                if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err))
                    return false;
            }
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_router_logits_, d_router_ids_, d_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    w_->expert_cache_vram.base(), el.slot_bytes, 1u,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        }
        if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
        if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
        if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err))
            return false;
        prof_end(stats_.prof_router_shared_ms);

        prof_start();
        const bool use_sm61_q8 = blas_.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = (static_cast<size_t>(S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = (static_cast<size_t>(S::kTopK) * S::kMoeInter + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_b_moe_inter_, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/false,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        prof_end(stats_.prof_moe_gpu_ms);
        stats_.expert_cache_hits += S::kTopK;
        stats_.decode_expert_hits += S::kTopK;
        return kernels::add_gated_shared_batch(d_block_out_, d_shared_out_, d_shared_gate_scalar_, nullptr,
                                               1u, 0u, S::kHiddenSize, 1u, stream_, err);
    }

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (lw.router_gate_q6.blocks != nullptr) {
        if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, stream_, err)) return false;
    } else {
        if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    }
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(ev_router_, err)) return false;
    }

    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
    if (!drain_promo_ring(deterministic_promotions_, /*update_device_map=*/deterministic_promotions_, err)) return false;

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    if (layer_idx == 0 && (++lrfu_step_counter_ & 15ull) == 0) {
        lrfu_inv_decay_ /= 0.96;
        maybe_rescale_lrfu();
    }
    const float tok_inc = static_cast<float>(lrfu_inv_decay_);

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        expert_lrfu_[gid] += tok_inc;
        expert_session_hits_[gid] += 1.0;
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            heap_update(static_cast<uint32_t>(slot));
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
            ++stats_.decode_expert_hits;
        } else {
            if (host_base == nullptr) {
                err = "expert cache miss with host expert arena released";
                return false;
            }
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * el.slot_bytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
            ++stats_.decode_expert_misses;
        }
    }

    // --expert-store mmap: queue async readahead for every missed slot up front (overlaps with GPU hits)
    // so the CPU pool faults whole in-flight slots instead of ~430 serial 4 KiB MADV_RANDOM faults each.
    if (w_->pinned_experts.is_file_backed()) {
        for (uint32_t i = 0; i < n_miss; ++i) {
            w_->pinned_experts.advise_willneed_if_cold(static_cast<uint64_t>(miss_gids[i]) * el.slot_bytes,
                                                       el.slot_bytes);
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     el.gate_data_off, el.gate_scale_off,
                                     el.up_data_off, el.up_scale_off,
                                     el.down_data_off, el.down_scale_off,
                                     el.meta_off, stream_, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        cpu_pool_.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              el.gate_data_off, el.gate_scale_off,
                              el.up_data_off, el.up_scale_off,
                              el.down_data_off, el.down_scale_off,
                              el.meta_off);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   stream_, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (w_->is_expert_cpu_only(gid)) continue;
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else if (!heap_slot_.empty()) {
                // Stage 4 C1: Exact O(log N) global minimum victim from indexed binary min-heap!
                const uint32_t cand = heap_slot_[0];
                if (!is_used_slot(static_cast<int32_t>(cand)) && expert_lrfu_[gid] >= heap_min_score() * 1.05f) {
                    victim = heap_pop_min();
                }
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;

            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;

            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
            if (w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, copy_stream_, err)) return false;
            } else {
                std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, copy_stream_, err)) return false;
            }
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
        // Publish this layer's promotions before the next layer or token can select victims.
        if (deterministic_promotions_ && !drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (pos_ < 0 || static_cast<uint32_t>(pos_) >= max_ctx_) {
        err = "context length exceeded (max_ctx=" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (suffix_req_last_pos_ >= 0 && pos_ < suffix_req_last_pos_ && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }
    // all_vram B=1: replay the fused batched 40L decode graph (~14 launches/layer, 2 graph launches/token)
    // instead of ~950 eager launches/token below. Every condition here is also required by forward_chunk()'s
    // graph gate; forward_chunk() re-checks after its housekeeping and stays correct (eager batched) if a
    // rare mid-call flip (e.g. NVMe KV spill) disables the graph.
    if (!tl_b1_graph_redirect) {
        const bool all_vram_tok = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                                   w_->sc6_outlier_count == 0u && d_expert_to_slot_ != nullptr &&
                                   w_->expert_cache_vram.base() != nullptr);
        // Pascal (sm_61) all_vram keeps the eager B=1 path: its batched Q8 B=1 graph is not validated.
        if (all_vram_tok && !blas_.is_sm61() && decode_graph_enabled(/*all_vram=*/true) && decode_graphs_.is_initialized() &&
            !profile_ && !has_nvme_spilled_kv() && rope_delta_ == 0 && d_idx_scores_ == d_idx_scores_static_ &&
            static_cast<uint64_t>(pos_) + 1ull <= kStaticIdxScoresMaxCtx) {
            ScopedB1GraphRedirect redirect;
            return forward_chunk(&token_id, 1u, compute_logits, err);
        }
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, prev_tok1_, prev_tok2_, w_->ple, ple_rows);
    ScopedPleWait ple_wait;
    if (decode_ple_) {
        if (!submit_decode_ple(ple_rows, 1, h_ple_fp8_, err)) return false;
        ple_wait.io = &w_->ple.io;
    }
    if (!wait_commit_on_stream(err)) return false;
    if (drafter_ && drafter_->has_pending_commit()) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
    }
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + 1u, err)) return false;

    const float eps = w_->config.rms_norm_eps;

    // Update n-gram predecessor window.
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = w_->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    const W5FusionSwitches& w5sw = w5_fusion_switches();
    bool attn_xn_ready = false;
    if (w5sw.f6) {
        // F6: graphed Embed + Layer-0 attn_hc RMSNorm in ONE launch (replaces
        // replicate_embed_bf16_to_hc + the layer-0 rmsnorm_per_stream). Decode L0/L1 consumers
        // read only the FP32 xn (no rmsnorm_per_stream BF16-xn consumer exists on the decode
        // path), so the fused FP32-only output is sufficient.
        if (!kernels::replicate_embed_and_rmsnorm_l0(d_emb_bf16_, d_R_, d_xn_,
                                                     w_->layers[0].attn_hc.hc_norm,
                                                     S::kHiddenSize, S::kHcCount, eps, stream_, err, 1u)) {
            return false;
        }
        attn_xn_ready = true;
    } else {
        if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    }

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (ple_wait.io) {
            if (!finish_decode_ple(h_ple_fp8_, err)) return false;
            ple_wait.io = nullptr;
        } else if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (w5sw.f6 && w5_f6_ple1_supported(w_->ple_key_proj, w_->ple_val_proj)) {
                // F6-PLE1: in-kernel FP8 dequant + ple_key_proj + ple_val_proj in ONE launch (B=1).
                if (!ops::gemv_q6_ple_key_val_fused(w_->ple_key_proj, w_->ple_val_proj, d_ple_raw_fp8_,
                                                    w_->ple.weight_scale, d_ple_key_raw_, d_ple_val_,
                                                    stream_, err)) {
                    return false;
                }
            } else {
                if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, w_->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, stream_, err))
                    return false;
                if (!ops::gemv_q6(w_->ple_key_proj, d_ple_emb_, d_ple_key_raw_, stream_, err)) return false;
                if (!ops::gemv_q6(w_->ple_val_proj, d_ple_emb_, d_ple_val_, stream_, err)) return false;
            }
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, w_->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_R_, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, stream_, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_q6(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.gdn_z, d_mixed_, d_gdn_z_, stream_, err)) return false;
            if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_mixed_, d_gdn_alpha_, d_gdn_beta_in_,
                                           1u, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                return false;
            if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, stream_, err)) {
                return false;
            }
            if (gdn_state_fp16_ && w5sw.f3 && w5_f3_supported(lw.gdn_out)) {
                // F3: recurrent window writes the RAW GDN output (no in-kernel norm+gate), then
                // the fused gdn_out RMSNorm*sigmoid(z) + gdn_out Q6 GEMV runs as ONE launch
                // (attn=d_gdn_out_ != z=d_gdn_z_, 16 B-aligned arena buffers).
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                       d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                       d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                       /*z_dev=*/nullptr, /*gamma_dev=*/nullptr,
                                                       eps, /*write_state=*/true, nullptr)) {
                    return false;
                }
                if (!ops::gemv_q6_gdn_out_norm_gate_b1(lw.gdn_out, d_gdn_out_, d_gdn_z_, lw.gdn_norm,
                                                       d_block_out_, eps, stream_, err)) {
                    return false;
                }
            } else if (gdn_state_fp16_) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                       d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                       d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                       d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
                if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                   d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                   d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                   d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
                if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            }
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_q6(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.idx_qk, d_mixed_, d_idx_qk_, stream_, err)) return false;

            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, nullptr, nullptr, nullptr, nullptr, pos_,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               d_idx_tail_[qsa_idx], nullptr, pos_,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                               stream_, err, kv, rope_delta_)) {
                return false;
            }

            const int32_t seq_len = pos_ + 1;
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, pos_, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, w_->config.rope_theta, stream_, err, kv, rope_delta_,
                                                 nullptr, d_b_tmp8192_)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                           sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                           false, static_cast<uint32_t>(pos_), err)) {
                return false;
            }
            const uint32_t single_split_floats = static_cast<uint32_t>(
                std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, nullptr, nullptr, nullptr, nullptr,
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                  d_b_tmp8192_, single_split_floats)) {
                return false;
            }
            if (!ops::gemv_q6(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (w5sw.f1 && d_w5_f1_r_ != nullptr && w5_f1_supported(lw.mlp_hc.down, lw.mlp_hc.up) &&
            lw.mlp_hc.block_inject != nullptr) {
            // F1: residual + per-stream RMSNorm prologue fused into the Q6 hc.down Split-K GEMV
            // (ResMode=1 PostAttn) + fused block_inject over the NEW residual. R ping-pong:
            // R_in=d_R_ (read-only), R_out=d_w5_f1_r_ (write-only, never aliased; partial R
            // overlap is unsupported), then R_new/inject_new are copied back once for the next
            // layer's consumers. Graph-capture safe (fixed pointers, D2D copies only).
            // Wave 5B review F2: the inject copy-back below assumes the fused kernel's inject
            // CTAs ran, which requires block_inject != nullptr (guard above); assert the
            // invariant here. True pointer ping-pong across layers is NOT safe without threading
            // parity-dependent R pointers through every residual consumer (gr_post_residual,
            // PLE, final mixer, graphs) -- copy-back kept for Gate 1 to judge.
            EXTENSA_ASSERT_MSG(lw.mlp_hc.block_inject != nullptr,
                               "F1 fused HC read: inject copy-back requires block_inject weights");
            if (!ops::hc_read_fused_q6_fp8_batch_with_residual(
                    lw.mlp_hc.down, lw.mlp_hc.up, d_R_, d_w5_f1_r_, d_block_out_, d_hc_inject_,
                    lw.mlp_hc.hc_norm, eps, d_xn_, d_hc_gate_, d_mixed_, 1u, stream_, err,
                    lw.mlp_hc.block_inject, d_w5_f1_inj_, nullptr, /*res_mode=*/1,
                    nullptr, nullptr, nullptr)) {
                return false;
            }
            if (!cuda_copy_d2d_async(d_R_, d_w5_f1_r_, S::kHcStreamDim * sizeof(float), stream_, err)) return false;
            if (!cuda_copy_d2d_async(d_hc_inject_, d_w5_f1_inj_, S::kHcCount * sizeof(float), stream_, err)) return false;
        } else {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_, lw.mlp_hc.hc_norm,
                                                   d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        }
        prof_end(stats_.prof_hc_ms);

        // Early reads can overlap the MoE too. Reap them at the PLE layer.
        if (l == 0 && !ple_wait.io) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // Fused MLP Hyper-Connection Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && compute_logits) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_R_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (drafter_) {
        if (!drafter_->commit(1, pos_, stream_, err)) return false;
    }

    if (compute_logits) {
        prof_start();
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err, attn_xn_ready)) return false;
        if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++pos_;
    const size_t old_hist = history_tokens_.size();
    history_tokens_.push_back(token_id);
    ngram_index_range(old_hist, history_tokens_.size());
    ++stats_.tokens_processed;
    return true;
}

bool Qwen4Engine::forward_token_and_sample(int32_t token_id,
                                           const SamplingParams& params,
                                           const std::vector<int32_t>& recent_tokens,
                                           int32_t& out_token,
                                           std::string& err,
                                           const server::JsonGrammarRunner* grammar,
                                           server::ToolChoiceRunner* tool_choice) {
    // Mirrors sample_next()'s plain greedy branch: no active grammar / constraining tool_choice, T <= 0, no
    // repetition penalty. Only then may the all_vram B=1 graph skip the full logits write (b1_lmhead_mode = 2).
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr && tool_choice->is_active() &&
                            tool_choice->is_constraining());
    const bool greedy = (!grammar_active && !tc_active && params.temperature <= 0.0f &&
                         params.repetition_penalty == 1.0f && !profile_);
    if (greedy) {
        ScopedB1GreedyArgmaxRequest req;
        if (!forward_token(token_id, /*compute_logits=*/true, err)) return false;
        if (req.done()) {
            if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            out_token = *h_argmax_id_;
            return true;
        }
        // Graph not taken this step (hybrid GPU, NVMe KV spill, ...): d_logits_ holds the exact full logits.
    } else if (!forward_token(token_id, /*compute_logits=*/true, err)) {
        return false;
    }
    return sample_next(params, recent_tokens, out_token, err, grammar, tool_choice);
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready,
                                            uint16_t* mixed_f16_out, bool inject_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_b_R_, hc.hc_norm, d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch)) {
            return false;
        }
    }
    const bool do_inject = has_inject && !inject_ready;
    if (hc.down.bf16_ref != nullptr || hc.up.bf16_ref != nullptr) {
        if (!ops::gemv_q6_batch(hc.down, d_b_xn_, d_b_hc_lo_, batch, stream_, err)) return false;
        if (!kernels::gr_down_silu(d_b_hc_lo_, batch * S::kHcLowRank, S::kHcCount, stream_, err)) return false;
        if (!ops::gemv_fp8_batch(hc.up, d_b_hc_lo_, d_b_hc_gate_, batch, stream_, err)) return false;
        if (!kernels::gr_pre_gated_mix(d_b_xn_, d_b_hc_gate_, d_b_mixed_, S::kHiddenSize, S::kHcCount, stream_, err, batch)) {
            return false;
        }
        if (do_inject) {
            if (!ops::gemv_bf16_batch(hc.block_inject, d_b_xn_, d_b_hc_inject_, batch, S::kHcCount, S::kHcStreamDim,
                                      stream_, err)) {
                return false;
            }
        }
        if (mixed_f16_out != nullptr) {
            if (!ops::convert_f32_to_f16(d_b_mixed_, mixed_f16_out, batch * S::kHiddenSize, stream_, err)) {
                return false;
            }
        }
        return true;
    }
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = std::min<uint32_t>(8u, batch - off);
        // Fused 4-way Split-K Q6 hc.down + block_inject (68 blocks) + 2-tile 64/52-block hc.up + silu + pre_gated_mix -> 2 kernels!
        // Uses d_b_hc_gate_ (completely free here!) for the 32 KB split-K partial. Zero d_w_bf16_scratch_ needed!
        if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up,
                                             d_b_xn_ + static_cast<size_t>(off) * S::kHcStreamDim,
                                             d_b_hc_gate_,
                                             d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                             b, stream_, err,
                                             do_inject ? hc.block_inject : nullptr,
                                             do_inject ? (d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount) : nullptr,
                                             (mixed_f16_out != nullptr) ? (mixed_f16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::ensure_device_join_arena(std::string& err) {
    if (device_join_.h_arena != nullptr) return true;
    if (device_join_.init_failed) return false;
    if (!kernels::device_join_gpu_supported()) {
        device_join_.init_failed = true;
        return false;
    }
    void* hp = nullptr;
    void* dp = nullptr;
    std::string alloc_err;
    if (!cuda_alloc_pinned_mapped(hp, dp, sizeof(DeviceJoinArena), alloc_err)) {
        (void) err;
        device_join_.init_failed = true;
        return false;
    }
    std::memset(hp, 0, sizeof(DeviceJoinArena));
    device_join_.h_arena = static_cast<DeviceJoinArena*>(hp);
    device_join_.d_arena = static_cast<DeviceJoinArena*>(dp);
    device_join_.slot_seq[0] = 0u;
    device_join_.slot_seq[1] = 0u;
    device_join_.slot_q8_target[0] = 0u;
    device_join_.slot_q8_target[1] = 0u;
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode, bool pre_moe_graphed,
                                            bool mlp_x_f16_ready) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];
    const auto& el = w_->expert_layout;

    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const bool all_vram = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                           w_->sc6_outlier_count == 0u);
    const bool join_prof = (profile_ && verify_mode);

    // B3: Dedicated zero-sync all_vram path for 24-96 GB GPUs where all 10,240 experts fit in VRAM!
    // Uses moe_router_top8_and_plan_batch directly on d_expert_to_slot_ (identity gid -> gid) with
    // 0 D2H copies, 0 ev_router_ syncs, 0 host grouping, and 0 LRFU/heap updates!
    if (all_vram && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
        batch <= kMaxVerifyWindow) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !blas_.is_sm61()) ? d_x_bf16_scratch_ : nullptr;
        const bool w5_f2_ok = w5_fusion_switches().f2 && lw.router_gate_q6.blocks == nullptr &&
                              d_w5_router_done_ != nullptr && batch <= 8u;
        if (w5_f2_ok) {
            // F2: fused BF16 router GEMV + top-8 + device route plan (batch <= 8 only; the Q6
            // router and wider batches keep the legacy gemv + top8_plan/plan_route path).
            if (!ops::moe_router_bf16_top8_plan_batch(
                    lw.router_gate, d_b_mixed_, d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_w5_router_done_,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        } else {
            if (lw.router_gate_q6.blocks != nullptr) {
                if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, err, router_x_f16)) return false;
            } else {
                if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
                    return false;
            }
            if (batch <= 16u) {
                if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                        d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                        d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                        cache_base, el.slot_bytes, batch,
                        d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                        d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                    return false;
                }
            } else {
                if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch))
                    return false;
                if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                                   d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                                   cache_base, el.slot_bytes, batch,
                                                   d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                                   d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                    return false;
                }
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, stream_, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !blas_.is_sm61())) {
                return false;
            }
        }
        const bool use_sm61_q8 = blas_.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        const uint32_t all_gpu_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
        stats_.expert_cache_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (verify_mode) stats_.decode_expert_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (tl_pending_moe_combine.owner == this && tl_pending_moe_combine.defer_combine) {
            tl_pending_moe_combine.has_gpu_mask = all_gpu_mask;
            tl_pending_moe_combine.has_cpu_mask = 0u;
            tl_pending_moe_combine.valid = true;
            return true;
        }
        return kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                               nullptr, all_gpu_mask, 0u, S::kHiddenSize, batch, stream_, err);
    }

    const bool use_device_plan = (verify_mode && !all_vram &&
                                  batch <= kMaxVerifyWindow && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
                                  free_slot_cursor_ >= n_slots && !device_expert_map_dirty_);
    const bool fused_router_plan = (use_device_plan && batch <= 16u);
    const bool use_gpu_q8_f16 = (verify_mode && !all_vram &&
                                 d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                 !(igpu_enabled_ && vk_igpu_.is_ready()));
    const uint32_t q8_ng = S::kHiddenSize >> 4;
    const size_t q8_even_bytes = static_cast<size_t>(batch) * q8_ng * 8u;
    const size_t q8_odd_off = q8_even_bytes;
    const size_t q8_bias_off = q8_even_bytes * 2u;
    const size_t q8_scale_off = q8_bias_off + static_cast<size_t>(batch) * q8_ng * sizeof(int32_t);
    const size_t q8_total_bytes = q8_scale_off + static_cast<size_t>(batch) * q8_ng * sizeof(float);
    const bool probe_gpu_arm = (!pre_moe_graphed && verify_mode && !all_vram && !join_prof && !arm_probe_pending_ &&
                                ev_arm_start_ != nullptr && ev_arm_end_ != nullptr &&
                                (layer_idx == (static_cast<uint32_t>(rounds_since_prefill_) % S::kNumLayers)));
    const bool use_sm61_q8 = blas_.is_sm61();
    auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);

    const bool use_mapped_pub = (!pre_moe_graphed && fused_router_plan &&
                                 !all_vram && use_gpu_q8_f16 && !use_sm61_q8 && batch >= 1u && batch <= 8u &&
                                 ensure_device_join_arena(err));
    const uint32_t mapped_slot_idx = layer_idx & 1u;
    DeviceJoinSlot* h_mapped_slot = use_mapped_pub ? &device_join_.h_arena->slots[mapped_slot_idx] : nullptr;
    DeviceJoinSlot* d_mapped_slot = use_mapped_pub ? &device_join_.d_arena->slots[mapped_slot_idx] : nullptr;
    uint32_t mapped_pub_seq = 0u;
    uint32_t mapped_q8_target = 0u;

    const bool overlap_q8 = (!pre_moe_graphed && !use_mapped_pub && !all_vram && use_gpu_q8_f16 &&
                             verify_mode && !join_prof && copy_stream_ != nullptr &&
                             ev_pre_h2d_ != nullptr && ev_pcie_dma_done_ != nullptr);
    const bool fuse_router_q8 = (!pre_moe_graphed && !use_mapped_pub && !overlap_q8 && fused_router_plan && !all_vram &&
                                 use_gpu_q8_f16 && batch <= 8u && kernels::fuse_router_hc_enabled());
    const bool pack_router_d2h = (!pre_moe_graphed && !use_mapped_pub && !fuse_router_q8 && fused_router_plan && batch <= 8u);

    if (!pre_moe_graphed) {
        // Wave 2 Raid 2: Overlap Q8 activation quantize + 20 KB D2H on copy_stream_ with router_gate + top8_plan!
        if (overlap_q8) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, ev_pre_h2d_, err)) return false;
            if (!kernels::quantize_f32_to_q8_16_interleaved(
                    d_b_mixed_,
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                    reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                    reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                    S::kHiddenSize, batch, copy_stream_, err)) {
                return false;
            }
            if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, copy_stream_, err)) return false;
            if (!cuda_event_record(ev_pcie_dma_done_, copy_stream_, err)) return false;
        }
        // 1. Batched Router + top-8 (+ fused device route plan) + direct mapped publication or packed D2H!
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !use_sm61_q8) ? d_x_bf16_scratch_ : nullptr;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, err, router_x_f16)) return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
                return false;
        }
        if (use_mapped_pub) {
            const uint32_t prev_seq = device_join_.slot_seq[mapped_slot_idx];
            const uint32_t prev_q8_target = device_join_.slot_q8_target[mapped_slot_idx];
            mapped_pub_seq = prev_seq + 1u;
            mapped_q8_target = prev_q8_target + batch;
            device_join_.slot_seq[mapped_slot_idx] = mapped_pub_seq;
            device_join_.slot_q8_target[mapped_slot_idx] = mapped_q8_target;
            if (!kernels::moe_router_top8_q8_plan_publish(
                    d_b_small_a_, d_b_mixed_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, S::kHiddenSize, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_,
                    d_mapped_slot->router_ids, d_mapped_slot->router_weights,
                    d_mapped_slot->q8_even, d_mapped_slot->q8_odd,
                    d_mapped_slot->q8_bias12, d_mapped_slot->q8_scales,
                    &d_mapped_slot->gpu_router_seq, &d_mapped_slot->gpu_q8_done,
                    mapped_pub_seq, stream_, err)) {
                device_join_.slot_seq[mapped_slot_idx] = prev_seq;
                device_join_.slot_q8_target[mapped_slot_idx] = prev_q8_target;
                return false;
            }
        } else if (fuse_router_q8) {
            if (!kernels::moe_router_top8_gate_q8_plan_batch(
                    d_b_small_a_, d_b_mixed_, /*shared_expert_gate_bf16_dev=*/nullptr,
                    d_b_router_ids_, d_b_router_weights_, /*shared_gate_scalar_dev=*/nullptr,
                    S::kHiddenSize, batch, stream_, err,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_,
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                    reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                    reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                    /*out_mixed_f16_dev=*/nullptr)) {
                return false;
            }
        } else if (fused_router_plan) {
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err,
                    pack_router_d2h)) {
                return false;
            }
        } else {
            if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch)) {
                return false;
            }
        }
        if (!use_mapped_pub) {
            if (pack_router_d2h) {
                if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * (sizeof(int32_t) + sizeof(float)),
                                         stream_, err)) {
                    return false;
                }
            } else {
                if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, err)) return false;
                if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;
            }
            if (!all_vram && !overlap_q8) {
                if (use_gpu_q8_f16) {
                    if (!fuse_router_q8) {
                        if (!kernels::quantize_f32_to_q8_16_interleaved(
                                d_b_mixed_,
                                reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                                reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                                reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                                reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                                S::kHiddenSize, batch, stream_, err)) {
                            return false;
                        }
                    }
                    if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, stream_, err)) return false;
                } else {
                    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
                }
            }
        }
        if (!use_mapped_pub || join_prof) {
            if (!cuda_event_record(ev_router_, stream_, err)) return false;
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_start_, stream_, err)) return false;
        }

        // 2. Batched Shared Expert (overlaps with router D2H & CPU classification!)
        if (use_device_plan && !fused_router_plan) {
            if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                               d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                               cache_base, el.slot_bytes, batch,
                                               d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                               d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, stream_, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !blas_.is_sm61())) {
                return false;
            }
        }

        if (use_device_plan) {
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true,
                    /*num_unique_dev=*/d_num_unique_hits_);
            }
            if (!ok_hits) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
            }
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
        }
    }

    if (use_mapped_pub) {
        if (!wait_mapped_seq_u32(h_mapped_slot->gpu_router_seq, mapped_pub_seq, stream_, /*kick_on_wait=*/true, err)) return false;
    } else {
        if (!cuda_event_sync(ev_router_, err)) return false;
        if (pack_router_d2h) {
            std::memcpy(h_b_weights_, h_b_ids_ + static_cast<size_t>(batch) * S::kTopK,
                        static_cast<size_t>(batch) * S::kTopK * sizeof(float));
        }
    }
    const int32_t* rtr_ids_ptr = use_mapped_pub ? h_mapped_slot->router_ids : h_b_ids_;
    const float* rtr_w_ptr = use_mapped_pub ? h_mapped_slot->router_weights : h_b_weights_;
    const auto t_rtr_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Drain completed inter-round and legacy ring promotions (when not frozen by use_device_plan)
    if (!use_device_plan) {
        if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
        if (!drain_promo_ring(deterministic_promotions_, /*update_device_map=*/true, err)) return false;
    }

    // 3. Group BOTH VRAM hits (GPU) AND host misses (CPU) by unique expert ID using zero-heap stack arrays!
    uint8_t tok_has_miss[kMaxPrefillBatch]{};
    uint32_t tok_n_hit[kMaxPrefillBatch]{};
    int32_t layer_used_slots[kMaxPrefillBatch * S::kTopK]{};
    uint32_t n_used_slots = 0;

    uint32_t hit_tok[S::kNumExperts][kMaxPrefillBatch];
    float hit_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t hit_cnt[S::kNumExperts]{};
    uint32_t active_hit_exps[S::kNumExperts];
    uint32_t num_unique_hits = 0;

    uint32_t miss_tok[S::kNumExperts][kMaxPrefillBatch];
    float miss_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t miss_cnt[S::kNumExperts]{};
    uint32_t active_miss_exps[S::kNumExperts];
    uint32_t num_unique_misses = 0;

    // Stage 4 C1 + Phase 3: O(1) lazy global LRFU decay (stable 0.996 in steady state; gentle 0.990
    // ONLY during severe cold spikes so core hot experts are never eroded on T>0 workloads!).
    if (layer_idx == 0) {
        if (round_log_has_pending_) {
            apply_deferred_round_bookkeeping();
        }
        if (verify_mode) {
            round_decode_hits_ = 0;
            round_decode_misses_ = 0;
        }
        ++lrfu_step_counter_;
        const bool cold_spike = (verify_mode && (decode_miss_ema_ >= 0.42f ||
                                                 (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f)));
        const double decay = cold_spike ? 0.990 : 0.996;
        lrfu_inv_decay_ /= decay;
        maybe_rescale_lrfu();
    }

    uint32_t layer_hit_pairs = 0;
    uint32_t layer_miss_pairs = 0;
    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        uint32_t n_miss = 0;
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(rtr_ids_ptr[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                const uint8_t c = hit_cnt[e];
                if (c == 0) {
                    active_hit_exps[num_unique_hits++] = e;
                    layer_used_slots[n_used_slots++] = slot;
                }
                if (!use_device_plan) {
                    hit_tok[e][c] = t;
                    hit_w[e][c] = rtr_w_ptr[t * S::kTopK + k];
                }
                hit_cnt[e] = c + 1u;
                ++n_hit;
                ++layer_hit_pairs;
                ++stats_.expert_cache_hits;
                if (verify_mode) ++stats_.decode_expert_hits;
            } else {
                const uint8_t c = miss_cnt[e];
                if (c == 0) active_miss_exps[num_unique_misses++] = e;
                miss_tok[e][c] = t;
                miss_w[e][c] = rtr_w_ptr[t * S::kTopK + k];
                miss_cnt[e] = c + 1u;
                ++n_miss;
                ++layer_miss_pairs;
                ++stats_.expert_cache_misses;
                if (verify_mode) ++stats_.decode_expert_misses;
            }
        }
        tok_n_hit[t] = n_hit;
        tok_has_miss[t] = n_miss > 0 ? 1 : 0;
    }
    if (verify_mode) {
        round_decode_hits_ += layer_hit_pairs;
        round_decode_misses_ += layer_miss_pairs;
    }
    // --expert-store mmap: queue async readahead for cold missed slots up front (overlaps with GPU hits);
    // B5 mincore gate skips redundant page-table walks on page-cache-hot misses.
    if (w_->pinned_experts.is_file_backed()) {
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            w_->pinned_experts.advise_willneed_if_cold(
                static_cast<uint64_t>(layer_idx * S::kNumExperts + active_miss_exps[u]) * el.slot_bytes,
                el.slot_bytes);
        }
    }

    // Launch grouped GPU hits IMMEDIATELY (skipped when Stage 5B device moe_plan already launched them!)
    uint32_t total_hit_pairs = 0;
    if (!use_device_plan) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            h_g_unique_slots_[u] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_g_unique_off_[u] = total_hit_pairs;
            const uint32_t cnt = hit_cnt[e];
            h_g_unique_cnt_[u] = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_g_pair_tok_[total_hit_pairs] = hit_tok[e][i];
                h_g_pair_w_[total_hit_pairs] = hit_w[e][i];
                ++total_hit_pairs;
            }
        }

        if (num_unique_hits > 0) {
            // Single contiguous 6 KB H2D copy for all 5 grouped metadata arrays (replaces 5 separate CUDA calls!)
            if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, 6144u, stream_, err)) return false;
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_hits) {
                return false;
            }
        }
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
        }
    } else if (join_prof) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) total_hit_pairs += hit_cnt[active_hit_exps[u]];
    }
    if (probe_gpu_arm) {
        arm_probe_hits_ = num_unique_hits;
        arm_probe_pending_ = true;
    }

    // 4. Phase 4 Selective Multi-Token PCIe Miss-Splitting + Promote-in-Place + Concurrent AVX-VNNI CPU!
    //    LPT-sort misses by descending token count: route high-multiplicity pinned misses (cnt >= threshold)
    //    ONCE over copy_stream_ to a promote-in-place victim slot or staging buffer on Blackwell, while
    //    cpu_pool_ crunches cnt < threshold (or unpinned) misses concurrently!
    double layer_cpu_compute_ms = 0.0;
    uint32_t total_miss_pairs_prof = 0;
    uint8_t tok_has_pcie_miss[kMaxPrefillBatch]{};
    uint8_t tok_has_cpu_miss[kMaxPrefillBatch]{};
    const bool direct_mapped_cpu_ret = use_mapped_pub;
    if (overlap_q8) {
        if (num_unique_misses > 0) {
            if (!cuda_event_sync(ev_pcie_dma_done_, err)) return false;
        } else {
            if (!cuda_stream_wait_event(stream_, ev_pcie_dma_done_, err)) return false;
        }
    }
    if (num_unique_misses > 0) {
        if (num_unique_misses > 1u) {
            std::sort(active_miss_exps, active_miss_exps + num_unique_misses, [&](uint32_t a, uint32_t b) {
                return miss_cnt[a] > miss_cnt[b];
            });
        }

        const bool can_pcie_split = (verify_mode && !all_vram && decode_pcie_min_cnt_ > 0u &&
                                     d_decode_pcie_stage_ != nullptr && d_p_unique_slots_ != nullptr &&
                                     cache_base != nullptr && host_base != nullptr);
        const bool severe_spike_now =
            (decode_miss_ema_ >= 0.42f || (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
        const float inplace_hyst = severe_spike_now ? 1.06f : 1.15f;
        const bool gpu_out_zeroed = (use_device_plan || num_unique_hits > 0u);

        uint32_t u_pcie = 0u;
        uint32_t stage_used = 0u;
        uint32_t total_pcie_pairs = 0u;
        PinnedArena::H2DBatchCopy pcie_copies[kMaxDecodePciePerLayer];

        const uint8_t* m_slots[S::kNumExperts];
        uint32_t m_off[S::kNumExperts];
        uint32_t m_cnt[S::kNumExperts];
        uint32_t m_ptok[kMaxPrefillBatch * S::kTopK];
        float m_pw[kMaxPrefillBatch * S::kTopK];
        uint32_t u_cpu_total = 0u;
        uint32_t total_cpu_pairs = 0u;

        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            if (host_base == nullptr) {
                err = "expert cache miss with host expert arena released";
                return false;
            }
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint32_t cnt = miss_cnt[e];
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            const uint8_t* src_host = host_base + exp_off;
            total_miss_pairs_prof += cnt;

            const bool exp_pinned = can_pcie_split && !w_->is_expert_cpu_only(gid) &&
                                    w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes);
            uint8_t* pcie_dst = nullptr;
            if (can_pcie_split && !w_->is_expert_cpu_only(gid) && u_pcie < kMaxDecodePciePerLayer &&
                should_pcie_split_decode_miss(cnt, decode_pcie_min_cnt_, exp_pinned, /*has_target_slot=*/true)) {
                // Promote-in-place first: if this multi-token miss qualifies for VRAM promotion, DMA straight into
                // a race-free victim slot (empty or earlier layer < layer_idx) to eliminate a second PCIe copy!
                if (n_slots >= S::kTopK && promo_queued_bit_[gid] == 0) {
                    const float proj_sc =
                        expert_lrfu_[gid] + static_cast<float>(static_cast<double>(cnt) * lrfu_inv_decay_);
                    const int32_t victim = try_claim_inplace_victim(layer_idx, proj_sc, inplace_hyst);
                    if (victim >= 0) {
                        pcie_dst = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                        promo_queued_bit_[gid] = 1;
                        in_place_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
                        ++stats_.decode_pcie_inplace_promos;
                    }
                }
                if (pcie_dst == nullptr && stage_used < decode_pcie_stage_slots_) {
                    pcie_dst = d_decode_pcie_stage_ + static_cast<uint64_t>(stage_used++) * el.slot_bytes;
                }
            }

            if (pcie_dst != nullptr) {
                pcie_copies[u_pcie] = PinnedArena::H2DBatchCopy{pcie_dst, exp_off, el.slot_bytes};
                h_p_unique_slots_[u_pcie] = pcie_dst;
                h_p_unique_off_[u_pcie] = total_pcie_pairs;
                h_p_unique_cnt_[u_pcie] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    h_p_pair_tok_[total_pcie_pairs] = tok;
                    h_p_pair_w_[total_pcie_pairs] = miss_w[e][i];
                    tok_has_pcie_miss[tok] = 1u;
                    ++total_pcie_pairs;
                }
                ++u_pcie;
                ++stats_.decode_pcie_split_experts;
            } else {
                m_slots[u_cpu_total] = src_host;
                m_off[u_cpu_total] = total_cpu_pairs;
                m_cnt[u_cpu_total] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    m_ptok[total_cpu_pairs] = tok;
                    m_pw[total_cpu_pairs] = miss_w[e][i];
                    tok_has_cpu_miss[tok] = 1u;
                    ++total_cpu_pairs;
                }
                ++u_cpu_total;
            }
        }

        // Launch PCIe-split GPU misses IMMEDIATELY on stream_ (batched DMA on copy_stream_ overlaps Blackwell compute with cpu_pool_!)
        if (u_pcie > 0u) {
            if (!w_->pinned_experts.copy_h2d_batch_async(pcie_copies, u_pcie, copy_stream_, err)) return false;
            if (!cuda_event_record(ev_pcie_dma_done_, copy_stream_, err)) return false;
            if (!cuda_copy_h2d_async(d_p_unique_slots_, h_p_unique_slots_, 6144u, stream_, err)) return false;
            if (!cuda_stream_wait_event(stream_, ev_pcie_dma_done_, err)) return false;
            bool ok_pcie = false;
            if (use_sm61_q8) {
                ok_pcie = ops::nvfp4_experts_batch_grouped_q8(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_q8_ready=*/gpu_out_zeroed);
            } else {
                ok_pcie = ops::nvfp4_experts_batch_grouped(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_pcie) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
            }
            if (probe_gpu_arm) {
                if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
            }
        }

        // Concurrently compute remaining cnt < threshold (or unpinned) misses on AVX-VNNI CPU pool!
        if (u_cpu_total > 0u) {
            if (use_mapped_pub) {
                if (!wait_mapped_seq_u32(h_mapped_slot->gpu_q8_done, mapped_q8_target, stream_, /*kick_on_wait=*/false, err)) return false;
            }
            const auto t_cpu0 = std::chrono::steady_clock::now();
            bool igpu_dispatched = false;
            uint32_t u_igpu = 0u;
            if (igpu_enabled_ && vk_igpu_.is_ready() && u_cpu_total >= igpu_min_u_ &&
                batch <= ops::VkIgpuNvfp4::kMaxBatch) {
                if (igpu_frac_ >= 0.99f) {
                    u_igpu = std::min<uint32_t>(u_cpu_total, ops::VkIgpuNvfp4::kMaxUnique);
                } else {
                    u_igpu = std::clamp<uint32_t>(
                        static_cast<uint32_t>(std::lround(static_cast<float>(u_cpu_total) * igpu_frac_)),
                        1u, std::min<uint32_t>(u_cpu_total - 1u, ops::VkIgpuNvfp4::kMaxUnique));
                }
                igpu_dispatched = vk_igpu_.submit_grouped_misses(
                    m_slots, m_off, m_cnt, u_igpu, m_ptok, m_pw, h_b_mixed_, batch);
                if (!igpu_dispatched) u_igpu = 0u;
            }
            const uint32_t u_cpu = u_cpu_total - u_igpu;
            if (u_cpu > 0u) {
                if (use_gpu_q8_f16 && !igpu_dispatched) {
                    const int8_t* q_even_p = use_mapped_pub ? h_mapped_slot->q8_even : reinterpret_cast<const int8_t*>(h_b_q8_pkt_);
                    const int8_t* q_odd_p = use_mapped_pub ? h_mapped_slot->q8_odd : reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off);
                    const int32_t* q_bias_p = use_mapped_pub ? h_mapped_slot->q8_bias12 : reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off);
                    const float* q_sc_p = use_mapped_pub ? h_mapped_slot->q8_scales : reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off);
                    uint16_t* dst_f16_p = direct_mapped_cpu_ret ? h_mapped_slot->cpu_out_f16 : h_b_cpu_out_f16_;
                    cpu_pool_.run_grouped_misses_q8_f16(
                        m_slots, m_off, m_cnt, u_cpu, m_ptok, m_pw,
                        q_even_p, q_odd_p, q_bias_p, q_sc_p,
                        h_b_cpu_out_, dst_f16_p,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off,
                        join_prof ? &stats_.cpu_prof : nullptr);
                } else {
                    cpu_pool_.run_grouped_misses(m_slots + u_igpu, m_off + u_igpu, m_cnt + u_igpu, u_cpu, m_ptok, m_pw,
                                                 h_b_mixed_, h_b_cpu_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                 el.gate_data_off, el.gate_scale_off,
                                                 el.up_data_off, el.up_scale_off,
                                                 el.down_data_off, el.down_scale_off,
                                                 el.meta_off,
                                                 join_prof ? &stats_.cpu_prof : nullptr);
                }
            }
            if (igpu_dispatched) {
                vk_igpu_.wait_and_accum(h_b_cpu_out_, batch, S::kHiddenSize, /*overwrite=*/(u_cpu == 0u));
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
            layer_cpu_compute_ms = cpu_ms;
            stats_.miss_h2d_ms += cpu_ms;
            if (join_prof) {
                if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            }
            if (use_gpu_q8_f16 && !igpu_dispatched) {
                if (direct_mapped_cpu_ret) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_f16_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) {
                    return false;
                }
            } else {
                if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), stream_, err))
                    return false;
            }
        } else if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    } else {
        if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    }
    const auto t_cpu_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Stage 4 C1+C3+C4 / B7: defer heap_update() and promo_queue_ scanning
    // out of the per-layer join bubble into a flat L1-resident 40x128 RoundLayerLog flushed during idle-DDR5!
    const bool defer_bookkeeping = (verify_mode && !all_vram);
    if (defer_bookkeeping) {
        auto& log = round_layer_log_[layer_idx];
        log.valid = 1u;
        log.cpu_compute_ms = static_cast<float>(layer_cpu_compute_ms);
        const uint32_t nh = std::min<uint32_t>(num_unique_hits, kRoundLogMaxEntries);
        log.n_hits = static_cast<uint8_t>(nh);
        for (uint32_t u = 0u; u < nh; ++u) {
            const uint32_t e = active_hit_exps[u];
            log.hit_exp[u] = static_cast<uint8_t>(e);
            log.hit_cnt[u] = hit_cnt[e];
            expert_session_hits_[layer_idx * S::kNumExperts + e] += static_cast<double>(hit_cnt[e]);
        }
        const uint32_t nm = std::min<uint32_t>(num_unique_misses, kRoundLogMaxEntries);
        log.n_misses = static_cast<uint8_t>(nm);
        for (uint32_t u = 0u; u < nm; ++u) {
            const uint32_t e = active_miss_exps[u];
            log.miss_exp[u] = static_cast<uint8_t>(e);
            log.miss_cnt[u] = miss_cnt[e];
            expert_session_hits_[layer_idx * S::kNumExperts + e] += static_cast<double>(miss_cnt[e]);
        }
        round_log_has_pending_ = true;
    } else {
        const double est_gpu_ms = 0.023 + 0.00644 * static_cast<double>(num_unique_hits);
        const double exp_mult = (num_unique_misses > 0 && layer_cpu_compute_ms > est_gpu_ms) ? 1.25 : 1.00;
        const double scale = exp_mult * lrfu_inv_decay_;
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += static_cast<double>(hit_cnt[e]);
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(hit_cnt[e]) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) heap_update(static_cast<uint32_t>(slot));
        }
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += static_cast<double>(miss_cnt[e]);
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(miss_cnt[e]) * scale);
        }
    }

    // 5. Fuse GPU hits + PCIe-split GPU misses + CPU misses + gated shared expert for ALL tokens in ONE launch
    //    (or defer directly into forward_chunk()'s fused moe_combine_post_residual_rmsnorm).
    (void) tok_has_miss;
    uint32_t has_gpu_mask = 0u;
    uint32_t has_cpu_mask = 0u;
    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0 || tok_has_pcie_miss[t] != 0u) has_gpu_mask |= (1u << t);
        if (tok_has_cpu_miss[t] != 0u) has_cpu_mask |= (1u << t);
    }
    const bool cpu_ret_f16 = (has_cpu_mask != 0u && use_gpu_q8_f16);
    if (tl_pending_moe_combine.owner == this && tl_pending_moe_combine.defer_combine) {
        tl_pending_moe_combine.has_gpu_mask = has_gpu_mask;
        tl_pending_moe_combine.has_cpu_mask = has_cpu_mask;
        tl_pending_moe_combine.cpu_out_f16 = cpu_ret_f16;
        tl_pending_moe_combine.mapped_cpu_out_f16 =
            (direct_mapped_cpu_ret && d_mapped_slot != nullptr) ? d_mapped_slot->cpu_out_f16 : nullptr;
        tl_pending_moe_combine.valid = true;
    } else if (cpu_ret_f16) {
        if (direct_mapped_cpu_ret) {
            if (!kernels::add_gated_shared_batch_f16_cpu_mapped(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                                                d_mapped_slot->cpu_out_f16,
                                                                has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
                return false;
            }
        } else if (!kernels::add_gated_shared_batch_f16_cpu(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                                            reinterpret_cast<const uint16_t*>(d_b_tmp8192_),
                                                            has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
            return false;
        }
    } else {
        if (!kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                             has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                             has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
            return false;
        }
    }
    if (join_prof) {
        if (!cuda_event_record(ev_combine_done_, stream_, err)) return false;
        if (!cuda_event_sync(ev_combine_done_, err)) return false;
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_gpu_done_));
        update_gpu_arm_ema(gpu_base_ms_, gpu_per_hit_ms_, num_unique_hits, g_ms);
        const double join_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_pre_h2d_));
        const double cpu_bubble_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_gpu_done_, ev_pre_h2d_)));
        const double ret_comb_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_pre_h2d_, ev_combine_done_)));
        const double c_ms = std::chrono::duration<double, std::milli>(t_cpu_ready - t_rtr_ready).count();
        auto& lj = stats_.layer_join[layer_idx];
        lj.calls += 1;
        lj.hit_pairs += total_hit_pairs;
        lj.miss_pairs += total_miss_pairs_prof;
        lj.unique_hits += num_unique_hits;
        lj.unique_misses += num_unique_misses;
        lj.gpu_arm_ms += g_ms;
        lj.cpu_arm_ms += c_ms;
        lj.cpu_compute_ms += layer_cpu_compute_ms;
        lj.join_max_ms += std::max(g_ms, c_ms);
        lj.join_gpu_ms += join_gpu_ms;
        lj.cpu_bubble_ms += cpu_bubble_ms;
        lj.gpu_excess_ms += std::max(0.0, g_ms - c_ms);
        lj.return_combine_ms += ret_comb_ms;
        if (c_ms > g_ms) lj.cpu_bound_calls += 1;
    }

    // 6. Phase 3 + Phase 9C Reuse-Gated Round-Boundary Expert Promotion (planned off-path after lm_head!):
    //    deferred to apply_deferred_round_bookkeeping() in idle-DDR5 window.
    if (!defer_bookkeeping && num_unique_misses > 0 && n_slots >= S::kTopK) {
        if (expert_last_miss_step_.size() != S::kTotalExperts) {
            expert_last_miss_step_.assign(S::kTotalExperts, 0u);
        }
        const uint32_t cur_step = static_cast<uint32_t>(lrfu_step_counter_);
        const bool cache_full = (free_slot_cursor_ >= n_slots);
        if (cache_full && verify_mode) {
            const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                                       (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
            const float min_victim_sc = heap_min_score();
            constexpr uint32_t kMaxLayerPromoCand = 2u;
            uint32_t cand_gids[kMaxLayerPromoCand]{};
            float cand_scores[kMaxLayerPromoCand]{};
            uint32_t n_cand = 0u;

            for (uint32_t mi = 0; mi < num_unique_misses; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (w_->is_expert_cpu_only(gid)) continue;
                const uint32_t prev_step = expert_last_miss_step_[gid];
                expert_last_miss_step_[gid] = cur_step;
                const uint32_t steps_since =
                    (prev_step > 0u && cur_step >= prev_step) ? (cur_step - prev_step) : 0xFFFFFFFFu;
                const float sc = expert_lrfu_[gid];
                if (promo_queued_bit_[gid] != 0) continue;
                if (!should_admit_expert_swap(sc, min_victim_sc, miss_cnt[e], steps_since, severe_spike)) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }

                // Keep top kMaxLayerPromoCand candidates in this layer by LRFU score.
                if (n_cand < kMaxLayerPromoCand) {
                    uint32_t pos = n_cand++;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                } else if (sc > cand_scores[kMaxLayerPromoCand - 1u]) {
                    uint32_t pos = kMaxLayerPromoCand - 1u;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                }
            }
            for (uint32_t ci = 0u; ci < n_cand; ++ci) {
                const uint32_t gid = cand_gids[ci];
                promo_queued_bit_[gid] = 1;
                promo_queue_.push_back(gid);
            }
        } else {
            auto is_used = [&](int32_t s) {
                for (uint32_t i = 0; i < n_used_slots; ++i) if (layer_used_slots[i] == s) return true;
                for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
                return false;
            };
            uint32_t promoted_this_layer = 0;
            const uint32_t max_promo = cache_full ? 1u : 8u;
            for (uint32_t mi = 0; mi < num_unique_misses && promoted_this_layer < max_promo; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (w_->is_expert_cpu_only(gid)) continue;
                if (promo_queued_bit_[gid] != 0) continue;
                if (cache_full && miss_cnt[e] < 2u) {
                    if (miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    miss_seen_bit_[gid] = 0;
                }
                bool in_flight = false;
                PromoSlot* free_ps = nullptr;
                for (auto& ps : promo_ring_) {
                    if (ps.active && ps.expert_gid == gid) in_flight = true;
                    if (!ps.active && !free_ps) free_ps = &ps;
                }
                if (in_flight) continue;
                if (!free_ps) break;

                int32_t victim = -1;
                if (free_slot_cursor_ < n_slots) {
                    victim = static_cast<int32_t>(free_slot_cursor_++);
                } else if (!heap_slot_.empty()) {
                    const float min_sc = heap_min_score();
                    if (expert_lrfu_[gid] >= min_sc * 1.05f) {
                        // Fixed stack scratch: at most kMaxHeapSkip slots are popped before giving up.
                        constexpr uint32_t kMaxHeapSkip = 16u;
                        std::array<uint32_t, kMaxHeapSkip> skipped{};
                        uint32_t n_skipped = 0u;
                        while (!heap_slot_.empty()) {
                            const int32_t cand = heap_pop_min();
                            if (cand < 0) break;
                            if (!is_used(cand)) {
                                const int32_t eg = slot_to_expert_[cand];
                                const float sc = (eg >= 0) ? expert_lrfu_[eg] : -1.0f;
                                if (expert_lrfu_[gid] >= sc * 1.05f) {
                                    victim = cand;
                                } else {
                                    EXTENSA_ASSERT(n_skipped < kMaxHeapSkip);
                                    skipped[n_skipped++] = static_cast<uint32_t>(cand);
                                }
                                break;
                            }
                            EXTENSA_ASSERT(n_skipped < kMaxHeapSkip);
                            skipped[n_skipped++] = static_cast<uint32_t>(cand);
                            if (n_skipped >= kMaxHeapSkip) break;
                        }
                        for (uint32_t si = 0u; si < n_skipped; ++si) heap_push(skipped[si]);
                    }
                }
                if (victim < 0) continue;

                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
                if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
                if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                if (w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                    if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, copy_stream_, err)) return false;
                } else {
                    std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                    if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, copy_stream_, err)) return false;
                }
                if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
                free_ps->vram_slot = static_cast<uint32_t>(victim);
                free_ps->expert_gid = gid;
                free_ps->active = true;
                ++promoted_this_layer;
            }
            if (deterministic_promotions_ && !drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) {
                return false;
            }
        }
    }
    return true;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids,
                                uint32_t batch,
                                bool compute_last_logits,
                                std::string& err,
                                bool verify_mode,
                                bool greedy_verify,
                                int32_t* verify_argmax_out_dev,
                                int32_t* verify_topk_ids_dev,
                                float* verify_topk_vals_dev,
                                uint32_t verify_topk_k,
                                uint32_t branch_split,
                                const uint16_t* vision_embs_bf16,
                                uint32_t* vision_cursor,
                                uint32_t vision_emb_count,
                                const int32_t* d_mrope_pos3d_all,
                                TreeSpecDesc tree) {
    using S = Qwen4A3BShape;
    if (batch == 0) return true;
    if (batch == 1 && !verify_mode && vision_embs_bf16 == nullptr && d_mrope_pos3d_all == nullptr &&
        !tl_b1_graph_redirect) {
        return forward_token(token_ids[0], compute_last_logits, err);
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_chunk";
        return false;
    }
    if (verify_mode && (!drafter_ || batch > kMaxVerifyWindow)) {
        err = "invalid verify_mode batch size";
        return false;
    }

    // 0. Validate token IDs & compute PLE row IDs upfront at round entry so NVMe io_uring PLE reads
    //    can launch asynchronously before round housekeeping and Layer 0.
    //    Device chunk scratch is sized by kMaxPrefillBatch, so the PLE row IDs fit a fixed stack array.
    if (batch > kMaxPrefillBatch) {
        err = "forward_chunk batch exceeds kMaxPrefillBatch";
        return false;
    }
    std::array<uint64_t, kMaxPrefillBatch * S::kPleNumHeads> ple_rows_stack;
    uint64_t* ple_rows_ptr = ple_rows_stack.data();
    const int32_t init_prev1 = prev_tok1_;
    const int32_t init_prev2 = prev_tok2_;
    int32_t cur_p1 = init_prev1;
    int32_t cur_p2 = init_prev2;
    int32_t next_prev1 = init_prev1;
    int32_t next_prev2 = init_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        if (tree.has_branch() && t < tree.n_nodes) {
            int32_t tp1 = init_prev1;
            int32_t tp2 = init_prev2;
            if (t > 0u) {
                const uint32_t p = tree.parent[t];
                tp1 = token_ids[p];
                tp2 = (p == 0u) ? init_prev1 : token_ids[tree.parent[p]];
            }
            compute_ple_row_ids(tok, tp1, tp2, w_->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
        } else {
            if (branch_split > 0u && t == branch_split) {
                cur_p2 = init_prev1;
                cur_p1 = token_ids[0];
            }
            compute_ple_row_ids(tok, cur_p1, cur_p2, w_->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
            cur_p2 = cur_p1;
            cur_p1 = tok;
            if (branch_split == 0u || t < branch_split) {
                next_prev2 = next_prev1;
                next_prev1 = tok;
            }
        }
    }

    // Snapshot once per round: the resident flag only flips false -> true, so a round that saw it true always
    // takes the RAM copy in submit_decode_ple / fetch_ple_batch_with_cache and may use the flat 40-layer graph.
    const bool ple_ram_round = w_->ple.is_ram_resident();
    // The previous round's H2D from pinned h_b_ple_fp8_ may still be in flight on stream_: fence it before any
    // host write into the buffer (submit_decode_ple / finish_decode_ple / fetch_ple_batch_with_cache).
    auto fence_ple_host_buf = [&]() -> bool {
        if (!ple_h2d_recorded_) return true;
        if (!cuda_event_sync(ev_ple_h2d_, err)) return false;
        ple_h2d_recorded_ = false;
        return true;
    };
    ScopedPleWait ple_wait;
    bool ple_prefilled = false;  // submit_decode_ple already completed every row (RAM-resident or all cache hits)
    if (decode_ple_ && batch <= kMaxVerifyWindow) {
        if (!fence_ple_host_buf()) return false;
        if (!submit_decode_ple(ple_rows_ptr, batch, h_b_ple_fp8_, err)) return false;
        if (!ple_ram_round && decode_ple_->count > 0u) {
            ple_wait.io = &w_->ple.io;
        } else {
            ple_prefilled = true;
        }
    }
    if (!wait_commit_on_stream(err)) return false;
    if (drafter_ && drafter_->has_pending_commit()) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
    }
    // Normally leave unfinished round copies in flight until the next poll.
    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) return false;
    // Freeze the expert map only after publishing all outstanding ring copies.
    const bool freeze_map = (verify_mode || free_slot_cursor_ >= S::kTotalExperts) &&
                            (free_slot_cursor_ >= active_expert_slots_ || free_slot_cursor_ >= S::kTotalExperts) &&
                            d_expert_to_slot_ != nullptr;
    if (freeze_map || deterministic_promotions_) {
        if (!drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) return false;
    }
    if (freeze_map && device_expert_map_dirty_) {
        if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                 S::kTotalExperts * sizeof(int32_t), stream_, err)) {
            return false;
        }
        device_expert_map_dirty_ = false;
    }
    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;

    // Zero-copy immutable ReplaySSM + Stage 4 R4 immutable conv/PLE verify:
    // During verify_mode, d_gdn_state_, d_gdn_conv_hist_, and d_ple_hist_ are read-only;
    // exact commit runs once after accept for all 30 GDN layers + PLE!
    auto q6_proj = [&](const ops::Q6Matrix& m, const float* x, float* y) -> bool {
        if (batch <= 8u) {
            return ops::gemv_q6_batch(m, x, y, batch, stream_, err);
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = std::min<uint32_t>(8u, batch - off);
            if (!ops::gemv_q6_batch(m, x + static_cast<size_t>(off) * m.cols,
                                    y + static_cast<size_t>(off) * m.rows, b, stream_, err)) {
                return false;
            }
        }
        return true;
    };

    // 1. Advance n-gram predecessors & gather embeddings into persistent pinned host buffers
    prev_tok1_ = next_prev1;
    prev_tok2_ = next_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
            tok == vision_.config().image_token_id) {
            if (*vision_cursor >= vision_emb_count) {
                err = "vision embedding cursor overflow in forward_chunk";
                return false;
            }
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        } else {
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        }
    }

    if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (w5_fusion_switches().f6) {
        // F6: graphed Embed + Layer-0 attn_hc RMSNorm in ONE batched launch (replaces
        // replicate_embed_bf16_to_hc + the layer-0 rmsnorm_per_stream in the first
        // run_hyper_conn_read_batch). Decode consumers read only the FP32 xn here.
        if (!kernels::replicate_embed_and_rmsnorm_l0(d_b_emb_bf16_, d_b_R_, d_b_xn_,
                                                     w_->layers[0].attn_hc.hc_norm,
                                                     S::kHiddenSize, S::kHcCount, eps, stream_, err, batch)) {
            return false;
        }
    } else {
        if (!kernels::replicate_embed_bf16_to_hc(d_b_emb_bf16_, d_b_R_, S::kHiddenSize, S::kHcCount, stream_, err, batch)) {
            return false;
        }
    }

    bool ple_batch_fetched = false;
    auto ensure_ple_batch_ready = [&]() -> bool {
        if (ple_batch_fetched) return true;
        ple_batch_fetched = true;
        if (ple_wait.io) {
            if (!finish_decode_ple(h_b_ple_fp8_, err)) return false;
            ple_wait.io = nullptr;
        } else if (!ple_prefilled) {
            if (!fence_ple_host_buf()) return false;
            if (!fetch_ple_batch_with_cache(ple_rows_ptr, batch, h_b_ple_fp8_, err)) return false;
        }
        if (!cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, stream_, err)) return false;
        if (ev_ple_h2d_ != nullptr) {
            if (!cuda_event_record(ev_ple_h2d_, stream_, err)) return false;
            ple_h2d_recorded_ = true;
        }
        return true;
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    // Wave 5B review F4: the F6 embed fusion above already emitted the layer-0 attn_hc RMSNorm
    // into d_b_xn_, so seed attn_xn_ready from it and do not recompute the L0 norm.
    bool attn_xn_ready = w5_fusion_switches().f6;
    bool attn_inject_ready = false;
    ScopedPendingMoeCombineClear clear_pending_combine;

    auto prof_start = [&]() {
        if (profile_ && verify_mode) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_ && verify_mode) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // Track D3: Per-layer pre-MoE CUDA Graphs (40 graphs + CUDA 12.8+ IF conditional nodes) +
    // full 40-layer verify graph hook for all_vram (24-96 GB cards).
    const bool all_vram_g = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                             w_->sc6_outlier_count == 0u);
    // B=1 decode redirected from forward_token(): all_vram only (hybrid GPUs keep forward_token eager).
    const bool b1_decode_g = (!verify_mode && batch == 1u && tl_b1_graph_redirect && all_vram_g);
    // Device-planned MoE needs a frozen, uploaded expert map. `freeze_map` holds once every slot is filled
    // OR every expert is placed: all_vram has free_slot_cursor_ == kTotalExperts < active_expert_slots_,
    // so the old `free_slot_cursor_ >= active_expert_slots_` test never fired a graph on 24-96 GB GPUs.
    const bool dev_plan_ready_g = ((verify_mode || b1_decode_g) && freeze_map &&
                                   w_->expert_cache_vram.base() != nullptr && !device_expert_map_dirty_);
    // Branching rounds (2-branch tree or linear branch_split) graph only on all_vram, in BOTH QSA regimes: the
    // graph-mode indexer (qsa_indexer_select_window with base_pos_dev) and sparse split-KV attention read
    // *base_pos_dev and take branch_split/tree by value, so sparse branching bodies are replay-safe past 2,048 ctx.
    const bool has_branch_g = (branch_split > 0u || tree.has_branch());
    // Auto-on only for all_vram on sm_75+; EXTENSA_DECODE_GRAPH=0/1 overrides everywhere (incl. sm_61, hybrid).
    const bool use_decode_graph = (decode_graph_enabled(all_vram_g && !blas_.is_sm61()) && decode_graphs_.is_initialized() &&
                                   dev_plan_ready_g && batch >= 1u && batch <= 8u &&
                                   (!has_branch_g || all_vram_g) &&
                                   !profile_ && !has_nvme_spilled_kv() && vision_embs_bf16 == nullptr &&
                                   d_mrope_pos3d_all == nullptr && rope_delta_ == 0 &&
                                   d_idx_scores_ == d_idx_scores_static_ &&
                                   static_cast<uint64_t>(base_pos + static_cast<int32_t>(batch)) <= kStaticIdxScoresMaxCtx);
    EXTENSA_ASSERT(!use_decode_graph || verify_mode || all_vram_g);

    bool run_layers_loop = true;
    bool is_sparse_now_g = false;
    DecodeGraphKey gkey{};
    std::array<uint32_t, S::kNumLayers> layer_gdn_idx{};
    std::array<uint32_t, S::kNumLayers> layer_qsa_idx{};
    const int32_t budget_g = static_cast<int32_t>(w_->config.indexer_budget);
    const int32_t* d_base_pos_g = decode_graphs_.device_base_pos_ptr();
    const uint32_t static_scores_stride_g = static_cast<uint32_t>(d_idx_scores_cap_blocks_);
    float* qsa_split_buf_g = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
    const uint32_t chunk_split_floats_g = (d_logits_ != nullptr)
        ? (static_cast<uint32_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize)
        : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    const bool use_sm61_q8_g = blas_.is_sm61();
    auto* d_x_q8_g = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes_g = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes_g);
    auto* d_inter_q8_g = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes_g = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes_g);
    uint8_t* cache_base_g = w_->expert_cache_vram.base();

    auto record_ple_and_pre_branch = [&](uint32_t l, std::string& rerr) -> bool {
        const auto& lw = w_->layers[l];
        const W5FusionSwitches& w5sw_ple = w5_fusion_switches();
        // Wave 5B F6: the graphed embed+L0 fusion above already emitted the layer-0 attn_hc
        // RMSNorm into d_b_xn_, so layer 0's xn is ready without run_hyper_conn_read_batch's own norm.
        const bool layer_attn_xn_ready = (l >= 2u) || (l == 0u && w5sw_ple.f6);
        bool ple_xn_ready = false;
        if (l == S::kPleLayerIndex) {
            if (w5sw_ple.f6 && batch == 1u &&
                w5_f6_ple1_supported(w_->ple_key_proj, w_->ple_val_proj)) {
                // F6-PLE1: in-kernel FP8 dequant + ple_key_proj + ple_val_proj in ONE launch (B=1).
                if (!ops::gemv_q6_ple_key_val_fused(w_->ple_key_proj, w_->ple_val_proj, d_b_ple_fp8_,
                                                    w_->ple.weight_scale, d_b_tmp8192_, d_b_block_out_,
                                                    stream_, rerr)) {
                    return false;
                }
            } else {
                if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, rerr))
                    return false;
                if (!ops::gemv_q6_batch(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_, batch, stream_, rerr)) return false;
            }
            if (w5sw_ple.f6 && !verify_mode && branch_split == 0u && !tree.has_branch()) {
                // F6 PLE-2: ple_norm_gate_conv_norm + ple_dilated_conv_residual_gated_window +
                // rmsnorm_per_stream fused into ONE launch. Plain decode with write_hist and no
                // branch tree ONLY; verify/spec keeps the 3-kernel path below. gamma_l1 is this
                // layer's attn_hc norm -- exactly the rmsnorm the following
                // run_hyper_conn_read_batch would otherwise run (xn_ready=false at l==1).
                if (!kernels::ple_norm_gate_conv_res_rmsnorm(
                        d_b_tmp8192_, d_b_R_, d_b_block_out_,
                        w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                        d_ple_hist_, w_->ple_conv1d,
                        lw.attn_hc.hc_norm, d_b_xn_, d_b_hc_inject_,
                        S::kHiddenSize, S::kHcCount, eps, stream_, rerr, batch, /*write_hist=*/true,
                        /*norm_scratch_dev=*/d_b_xn_)) {
                    // Wave 5B review F5: d_b_xn_ doubles as the 3-kernel fallback scratch (the
                    // fallback's final rmsnorm rewrites it with the correct layer-1 xn, exactly
                    // like the else-branch's ple_norm_buf), so an ineligible fused config falls
                    // back instead of erroring out.
                    return false;
                }
                ple_xn_ready = true;
            } else {
                float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
                if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                                      w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                                                      ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                                      stream_, rerr, batch)) {
                    return false;
                }
                if (!kernels::ple_dilated_conv_residual_gated_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d,
                                                                     d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                                     S::kHiddenSize, S::kHcCount, batch, stream_, rerr,
                                                                     /*write_hist=*/!verify_mode, branch_split, tree)) {
                    return false;
                }
            }
        }
        uint16_t* attn_mixed_f16 = (!use_sm61_q8_g && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, rerr,
                                       layer_attn_xn_ready || ple_xn_ready, attn_mixed_f16)) return false;
        if (drafter_ && l > 0u) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, rerr)) return false;
            }
        }
        if (!lw.is_qsa) {
            const uint32_t gi = layer_gdn_idx[l];
            // Verify: immutable state/conv/PLE history (exact commit after accept). B=1 decode: in-place writes
            // through the same d_b_* scratch as the eager non-verify path (zero extra VRAM).
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (batch <= 8u) {
                if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                                   d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                                   batch, stream_, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_batch(lw.gdn_qkv, d_b_mixed_, gdn_conv_in, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.gdn_z, d_b_mixed_, d_b_tmp4096_, batch, stream_, rerr)) return false;
                if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_b_mixed_,
                                               d_b_small_a_, d_b_small_b_,
                                               batch, S::kGdnValHeads, S::kHiddenSize, stream_, rerr)) {
                    return false;
                }
            }
            float* qkv_base = (verify_mode && d_verify_gdn_qkv_ != nullptr)
                                  ? (d_verify_gdn_qkv_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnQkvDim)
                                  : d_b_xn_;
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_a_;
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_b_;
            // Wave 5B F4: inline conv+SiLU+L2norm inside the recurrent window (batched chunk path).
            // HasBranch stays on the unfused pair: the fused HasBranch instantiation is REG ~172,
            // so branching verify/spec keeps the legacy gdn_conv_silu_preprocess_window +
            // gdn_recurrent_window_f16 sequence unless parity + register budgets justify it.
            // Wave 5B review B1: in verify_mode the fused kernel never writes qkv_base
            // (d_verify_gdn_qkv_), so gdn_commit_all_layers_f16 would commit stale qkv whenever
            // that buffer exists (EXTENSA_VRAM_RECLAIM off). Keep the unfused pair there.
            const bool w5_f4_ok = w5_fusion_switches().f4 && gdn_state_fp16_ &&
                                  branch_split == 0u && !tree.has_branch() &&
                                  (!verify_mode || d_verify_gdn_qkv_ == nullptr);
            if (w5_f4_ok) {
                // The fused launcher also fires the gdn_conv_hist_qk_update_kernel follow-up when
                // write_state (stream-ordered + pdl_wait-guarded: zero races, zero allocations).
                if (!kernels::gdn_conv_silu_recurrent_window_f16(
                        static_cast<uint16_t*>(d_gdn_state_[gi]), d_gdn_conv_hist_[gi], gdn_conv_in,
                        lw.gdn_conv1d, d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                        gate_base, beta_base, d_b_tmp4096_,
                        batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                        stream_, rerr, eps, /*write_state=*/!verify_mode, d_b_hc_gate_,
                        /*branch_split=*/0u, TreeSpecDesc{},
                        /*z_dev=*/d_b_tmp4096_, /*gamma_dev=*/lw.gdn_norm)) {
                    return false;
                }
            } else {
                if (!dflash2_kernels::gdn_conv_silu_preprocess_window(
                        d_gdn_conv_hist_[gi], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                        d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                        batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                        eps, stream_, rerr, /*write_hist=*/!verify_mode, branch_split, tree)) {
                    return false;
                }
                if (gdn_state_fp16_) {
                    if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gi]),
                                                           qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                           batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                           S::kGdnKeyHeads, S::kGdnValHeads, stream_, rerr,
                                                           d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                           d_b_hc_gate_, branch_split, tree)) {
                        return false;
                    }
                } else {
                    if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gi]),
                                                       qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                       batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, rerr,
                                                       d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                       d_b_hc_gate_, branch_split, tree)) {
                        return false;
                    }
                }
            }
            if (!ops::gemv_q6_batch(lw.gdn_out, d_b_tmp4096_, d_b_block_out_, batch, stream_, rerr)) return false;
        } else {
            const uint32_t qi = layer_qsa_idx[l];
            if (batch <= 8u) {
                if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                   d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                                   batch, stream_, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_batch(lw.qsa_q, d_b_mixed_, d_b_tmp8192_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.idx_qk, d_b_mixed_, d_b_tmp512_, batch, stream_, rerr)) return false;
            }
            const auto kv = kv_view(qi);
            // Branching verify saves raw indexer K rows so the deferred commit replays the winning path.
            float* save_idx_k = (verify_mode && has_branch_g && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qi) * kMaxVerifyWindow * S::kIdxHeadDim)
                : nullptr;
            // Wave 5B review F3: the fused pair skips the legacy launch_indexer_append_k_prefill
            // route at batch >= 16 (ops_qsa_indexer.cu), so gate F5 to batch < 16.
            if (w5_fusion_switches().f5 && batch < 16u) {
                // F5: heterogeneous prep_qkv_rope + indexer_append_k fusion in ONE launch
                // (linear + tree, INT8/INT4 KV identical to the unfused pair; the launcher
                // asserts idx_dim <= 128 and head_dim coverage).
                if (!kernels::qsa_prep_qkv_rope_and_indexer_append_i8_window(
                        d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                        lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                        nullptr, nullptr, nullptr, nullptr,
                        base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                        S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                        stream_, rerr, kv, branch_split, /*rope_delta=*/0, nullptr, tree, d_base_pos_g,
                        d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                        lw.idx_k_ln, d_idx_tail_[qi], nullptr, S::kIdxHeadDim,
                        verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                        idx_tail_snap_stride_bytes_, idx_tail_off_[qi],
                        save_idx_k, /*path_packed=*/0ull)) {
                    return false;
                }
            } else {
                if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                          lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                          nullptr, nullptr, nullptr, nullptr,
                                                          base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                          S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                          stream_, rerr, kv, branch_split, 0, nullptr, tree, d_base_pos_g)) {
                    return false;
                }
                if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                          lw.idx_k_ln, d_idx_tail_[qi], nullptr,
                                                          base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                          eps, w_->config.rope_theta,
                                                          verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                          idx_tail_snap_stride_bytes_, idx_tail_off_[qi],
                                                          stream_, rerr, kv, branch_split, save_idx_k, 0, nullptr, tree, 0ull,
                                                          d_base_pos_g)) {
                    return false;
                }
            }
        }
        return true;
    };

    auto record_qsa_branch = [&](uint32_t l, bool sparse, std::string& rerr) -> bool {
        const auto& lw = w_->layers[l];
        const uint32_t qi = layer_qsa_idx[l];
        const auto kv = kv_view(qi);
        if (!sparse) {
            return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                           d_b_tmp8192_, d_b_tmp4096_,
                                                           base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                           S::kQsaHeadDim, stream_, rerr, nullptr, 0, kv,
                                                           qsa_split_buf_g, branch_split, chunk_split_floats_g, tree,
                                                           d_base_pos_g);
        }
        // Sparse body (> 2,048 ctx): branching shapes are baked by value exactly like the eager sparse path.
        if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                d_idx_scores_, static_scores_stride_g, d_idx_cells_,
                                                base_pos, batch, budget_g,
                                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                eps, w_->config.rope_theta, stream_, rerr, kv, branch_split,
                                                0, nullptr, false, false, nullptr, tree, d_base_pos_g)) {
            return false;
        }
        return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                       d_b_tmp8192_, d_b_tmp4096_,
                                                       base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                       S::kQsaHeadDim, stream_, rerr,
                                                       d_idx_cells_, budget_g, kv,
                                                       qsa_split_buf_g, branch_split, chunk_split_floats_g, tree, d_base_pos_g);
    };

    // all_vram flat graphs on large Blackwell: fork the shared expert onto moe_aux_stream_ so it overlaps router ->
    // plan -> grouped experts (captured as a parallel graph branch, joined before moe_combine). Bit-exact: the two
    // branches share only READ-ONLY inputs (d_b_mixed_ + the FP16 copy in d_x_bf16_scratch_ written by the MLP HC
    // read, x_f16_ready=true on both sides) and write disjoint arena buffers:
    //   main: d_b_small_a_, d_b_router_*, d_g_*, d_num_unique_hits_, d_b_moe_inter_, d_b_block_out_
    //   aux : d_b_tmp512_ (FP16 inter), d_b_tmp2048_ (shared out), d_b_small_b_ (shared gate scalar)
    const bool fork_shared_g = (all_vram_g && moe_aux_stream_ != nullptr && ev_moe_fork_ != nullptr &&
                                ev_moe_join_ != nullptr && ops::large_blackwell_decode() && !use_sm61_q8_g &&
                                batch <= 8u);

    // Tracks a moe_aux_stream_ fork so every exit path rejoins it onto stream_. During CUDA graph capture an
    // unjoined aux stream makes cudaStreamEndCapture fail with cudaErrorStreamCaptureUnjoined, so an early `false`
    // anywhere between the fork and the join must still emit the join (best effort; the original error wins).
    struct MoeAuxJoinGuard {
        void* main_stream;
        void* aux_stream;
        void* ev_join;
        bool forked = false;
        bool join_recorded = false;
        bool joined = false;
        MoeAuxJoinGuard(void* main, void* aux, void* ev) : main_stream(main), aux_stream(aux), ev_join(ev) {}
        MoeAuxJoinGuard(const MoeAuxJoinGuard&) = delete;
        MoeAuxJoinGuard& operator=(const MoeAuxJoinGuard&) = delete;
        bool join(std::string& err) {
            if (!forked || joined) return true;
            if (!join_recorded) {
                if (!cuda_event_record(ev_join, aux_stream, err)) return false;
                join_recorded = true;
            }
            if (!cuda_stream_wait_event(main_stream, ev_join, err)) return false;
            joined = true;
            return true;
        }
        ~MoeAuxJoinGuard() {
            if (!forked || joined) return;
            std::string dummy_err;
            (void) join(dummy_err);
        }
    };

    auto record_post_attn_to_shared = [&](uint32_t l, bool emit_d2h_and_event, bool fork_shared,
                                          std::string& rerr, MoeAuxJoinGuard* aux_join = nullptr) -> bool {
        const auto& lw = w_->layers[l];
        if (lw.is_qsa) {
            if (!ops::gemv_q6_batch(lw.qsa_o, d_b_tmp4096_, d_b_block_out_, batch, stream_, rerr)) return false;
        }
        uint16_t* mlp_mixed_f16 = (!use_sm61_q8_g && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        if (w5_fusion_switches().f1 && d_b_w5_f1_r_ != nullptr &&
            w5_f1_supported(lw.mlp_hc.down, lw.mlp_hc.up) && lw.mlp_hc.block_inject != nullptr) {
            // F1: residual + RMSNorm prologue fused into the Q6 hc.down Split-K GEMV (ResMode=1
            // PostAttn), chunked at 8 (the fused launcher's cap). R/inject ping-pong scratch is
            // allocated once at init; R_new/inject_new are copied back per chunk. Partial R
            // overlap is unsupported; xn (d_b_xn_) is disjoint from every streamed input.
            // Wave 5B review F2: inject copy-back requires block_inject (guard above); true
            // pointer ping-pong is not safe without threading parity-dependent R pointers
            // through every residual consumer -- copy-back kept for Gate 1 to judge.
            EXTENSA_ASSERT_MSG(lw.mlp_hc.block_inject != nullptr,
                               "F1 fused HC read (chunked): inject copy-back requires block_inject weights");
            for (uint32_t off = 0u; off < batch; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, batch - off);
                if (!ops::hc_read_fused_q6_fp8_batch_with_residual(
                        lw.mlp_hc.down, lw.mlp_hc.up,
                        d_b_R_ + static_cast<size_t>(off) * S::kHcStreamDim,
                        d_b_w5_f1_r_,
                        d_b_block_out_ + static_cast<size_t>(off) * S::kHiddenSize,
                        d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount,
                        lw.mlp_hc.hc_norm, eps,
                        d_b_xn_ + static_cast<size_t>(off) * S::kHcStreamDim,
                        d_b_hc_gate_,
                        d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                        b, stream_, rerr,
                        lw.mlp_hc.block_inject,
                        d_b_w5_f1_inj_,
                        (mlp_mixed_f16 != nullptr) ? (mlp_mixed_f16 + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                        /*res_mode=*/1, nullptr, nullptr, nullptr)) {
                    return false;
                }
                if (!cuda_copy_d2d_async(d_b_R_ + static_cast<size_t>(off) * S::kHcStreamDim, d_b_w5_f1_r_,
                                         b * S::kHcStreamDim * sizeof(float), stream_, rerr)) return false;
                if (!cuda_copy_d2d_async(d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount, d_b_w5_f1_inj_,
                                         b * S::kHcCount * sizeof(float), stream_, rerr)) return false;
            }
        } else {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                   d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, rerr, batch))
                return false;
            if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, rerr, /*xn_ready=*/true, mlp_mixed_f16)) return false;
        }
        // The fork requires the FP16 activations to be ready so the shared expert never writes d_x_bf16_scratch_.
        EXTENSA_ASSERT(!fork_shared || mlp_mixed_f16 != nullptr);
        EXTENSA_ASSERT(!fork_shared || aux_join != nullptr);
        if (fork_shared) {
            if (!cuda_event_record(ev_moe_fork_, stream_, rerr)) return false;
            if (!cuda_stream_wait_event(moe_aux_stream_, ev_moe_fork_, rerr)) return false;
            aux_join->forked = true;
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_, d_x_bf16_scratch_,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_, d_b_small_b_, batch, moe_aux_stream_, rerr,
                                                      /*x_f16_ready=*/true)) {
                return false;
            }
            if (!cuda_event_record(ev_moe_join_, moe_aux_stream_, rerr)) return false;
            aux_join->join_recorded = true;
        }
        const bool w5_f2_ok = w5_fusion_switches().f2 && lw.router_gate_q6.blocks == nullptr &&
                              d_w5_router_done_ != nullptr && cache_base_g != nullptr &&
                              d_expert_to_slot_ != nullptr && batch <= 8u;
        if (w5_f2_ok) {
            // F2: fused BF16 router GEMV + top-8 + device route plan (batch <= 8 only; the Q6
            // router, the hybrid mapped-publish path and wider batches keep the legacy pair).
            if (!ops::moe_router_bf16_top8_plan_batch(
                    lw.router_gate, d_b_mixed_, d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                    cache_base_g, w_->expert_layout.slot_bytes, batch,
                    d_w5_router_done_,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, rerr)) {
                return false;
            }
        } else {
            if (lw.router_gate_q6.blocks != nullptr) {
                if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, rerr, mlp_mixed_f16)) return false;
            } else {
                if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, rerr))
                    return false;
            }
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                    cache_base_g, w_->expert_layout.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, rerr)) {
                return false;
            }
        }
        if (emit_d2h_and_event) {
            if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, rerr)) return false;
            if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, rerr)) return false;
            if (!all_vram_g) {
                const bool use_gpu_q8_f16_g = (verify_mode &&
                                               d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                               !(igpu_enabled_ && vk_igpu_.is_ready()));
                if (use_gpu_q8_f16_g) {
                    const uint32_t q8_ng_g = S::kHiddenSize >> 4;
                    const size_t q8_even_g = static_cast<size_t>(batch) * q8_ng_g * 8u;
                    const size_t q8_odd_g = q8_even_g;
                    const size_t q8_bias_g = q8_even_g * 2u;
                    const size_t q8_scale_g = q8_bias_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(int32_t);
                    const size_t q8_total_g = q8_scale_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(float);
                    if (!kernels::quantize_f32_to_q8_16_interleaved(
                            d_b_mixed_,
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_g),
                            reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_g),
                            reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_g),
                            S::kHiddenSize, batch, stream_, rerr)) {
                        return false;
                    }
                    if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_g, stream_, rerr)) return false;
                } else {
                    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, rerr)) return false;
                }
            }
            if (!cuda_event_record_external(ev_router_, stream_, rerr)) return false;
        }
        if (fork_shared) return true;  // shared expert already queued on moe_aux_stream_ (joined by the caller)
        return ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                    lw.shared_expert_gate,
                                                    d_b_mixed_, d_x_bf16_scratch_,
                                                    reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                    d_b_tmp2048_, d_b_small_b_, batch, stream_, rerr,
                                                    /*x_f16_ready=*/(mlp_mixed_f16 != nullptr));
    };

    auto record_moe_hits = [&](std::string& rerr) -> bool {
        const auto& el = w_->expert_layout;
        if (use_sm61_q8_g) {
            return ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8_g, d_x_sc_g, d_inter_q8_g, d_inter_sc_g, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, rerr, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        }
        return ops::nvfp4_experts_batch_grouped(
            d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
            batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
            d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
            batch, S::kHiddenSize, S::kMoeInter,
            el.gate_data_off, el.gate_scale_off,
            el.up_data_off, el.up_scale_off,
            el.down_data_off, el.down_scale_off,
            el.meta_off, stream_, rerr, /*zero_out=*/true,
            /*x_f16_dev=*/d_x_bf16_scratch_,
            /*x_f16_ready=*/true,
            /*num_unique_dev=*/d_num_unique_hits_);
    };

    // Non-verify last-row logits: final_hc_mixer (fused Q6 hc.down + FP8 hc.up/mix, 2 launches) + lm_head.
    // all_vram B=1 decode captures this tail at the end of the flat 40-layer graph (DecodeGraphKey::b1_lmhead_mode):
    //   1 = exact full lm_head into d_logits_ (forward_token(), dump-logits),
    //   2 = greedy fused argmax into d_argmax_id_ (forward_token_and_sample() only), using d_logits_ as scratch.
    const auto& lmh = w_->lm_head;
    // Actual d_logits_ reservation: widened to the B=1 screen scratch on large-Blackwell all_vram no-drafter runs.
    const uint64_t logits_bytes_g = static_cast<uint64_t>(logits_alloc_bytes_);
    const bool lmh_packed_g = (lmh.bf16_ref == nullptr && !lmh.is_nvfp4() && lmh.blocks != nullptr &&
                               lmh.row_scales != nullptr && (lmh.cols & 1023u) == 0u && !blas_.is_sm61() &&
                               d_logits_ != nullptr && d_argmax_id_ != nullptr);
    // Screened argmax (reads only the 68% hi4+gs plane for most rows) needs ~1.5 MiB scratch at batch 1: it fits the
    // 8-row d_logits_ of drafter builds and the widened large-Blackwell no-drafter buffer; any other 1-row (993 KB)
    // buffer takes the bit-identical full-read fused argmax.
    const bool b1_screen_g = (lmh_packed_g && ops::screened_lmhead_enabled() && ops::q6_is_bitplane(lmh) &&
                              ops::gemv_q6_lmhead_screen_scratch_bytes(lmh.rows, lmh.cols, 1u) <= logits_bytes_g);
    const bool b1_argmax_ok_g = (lmh_packed_g &&
                                 static_cast<uint64_t>((lmh.rows + 15u) / 16u) * sizeof(uint64_t) <= logits_bytes_g);
    uint8_t b1_lmhead_mode = 0u;
    if (b1_decode_g && use_decode_graph && compute_last_logits) {
        b1_lmhead_mode = (tl_b1_greedy.requested && (b1_screen_g || b1_argmax_ok_g)) ? 2u : 1u;
    }
    bool last_logits_in_graph = false;
    auto enqueue_last_logits = [&](uint8_t mode, bool final_xn_ready, std::string& rerr) -> bool {
        EXTENSA_ASSERT(mode == 1u || mode == 2u);
        const auto& hc = w_->final_hc_mixer;
        const float* last_xn = d_xn_;
        if (final_xn_ready) {
            // final_hc_mixer.hc_norm was fused into layer 39's combine (d_b_xn_, per-row 8192-float stride).
            last_xn = d_b_xn_ + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
        } else {
            const float* last_R = d_b_R_ + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, rerr))
                return false;
        }
        if (hc.down.bf16_ref == nullptr && hc.up.bf16_ref == nullptr && !blas_.is_sm61()) {
            // d_hc_gate_ (8192 floats) holds the <= 4 KB batch-1 Split-K partial; mixed row -> d_mixed_.
            if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up, last_xn, d_hc_gate_, d_mixed_, 1u, stream_, rerr))
                return false;
        } else {
            if (!ops::gemv_q6(hc.down, last_xn, d_hc_lo_, stream_, rerr)) return false;
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, rerr)) return false;
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, rerr)) return false;
            if (!kernels::gr_pre_gated_mix(last_xn, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, rerr))
                return false;
        }
        if (mode == 2u) {
            if (b1_screen_g) {
                return ops::gemv_q6_lmhead_screened_argmax_batch(lmh, d_mixed_, 1u, d_logits_, d_argmax_id_,
                                                                 stream_, rerr);
            }
            EXTENSA_ASSERT(b1_argmax_ok_g);
            return ops::gemv_q6_lmhead_argmax_batch(lmh, d_mixed_, 1u, d_logits_, d_argmax_id_, stream_, rerr);
        }
        return ops::gemv_q6(lmh, d_mixed_, d_logits_, stream_, rerr);
    };

    if (use_decode_graph) {
        uint32_t gi = 0u, qi = 0u;
        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            layer_gdn_idx[l] = gi;
            layer_qsa_idx[l] = qi;
            if (w_->layers[l].is_qsa) {
                ++qi;
            } else {
                ++gi;
            }
        }
        is_sparse_now_g = (base_pos + static_cast<int32_t>(batch) > budget_g);
        DecodeGraphParams gparams{};
        gparams.base_pos = base_pos;
        gparams.n_tok = batch;
        gparams.is_sparse = is_sparse_now_g ? 1u : 0u;
        gparams.has_hits = 1u;
        gparams.rope_delta = rope_delta_;
        if (!decode_graphs_.update_round_params(gparams, stream_, err)) return false;

        const bool use_gpu_q8_f16_key = (!all_vram_g && verify_mode &&
                                         d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr &&
                                         h_b_cpu_out_f16_ != nullptr &&
                                         !(igpu_enabled_ && vk_igpu_.is_ready()));
        gkey = DecodeGraphKey{batch,
                              q4_kv_,
                              gdn_state_fp16_,
                              /*fuse_v2=*/true,
                              drafter_ != nullptr,
                              all_vram_g,
                              pdl_enabled(),
                              blas_.is_sm61(),
                              d_idx_scores_,
                              stream_,
                              d_kv_page_ptrs_,
                              d_idx_page_ptrs_,
                              d_verify_gdn_qkv_,
                              use_gpu_q8_f16_key};
        gkey.verify_mode = verify_mode;
        gkey.branch_split = branch_split;
        gkey.single_segment = all_vram_g && ple_ram_round;
        gkey.b1_lmhead_mode = b1_lmhead_mode;
        // The 64 B TreeSpecDesc is passed by value into tree-aware kernels, so its bytes are baked into the graph.
        static_assert(sizeof(TreeSpecDesc) == sizeof(gkey.tree_bytes));
        // det_mask only steers the GPU stochastic acceptance pass (verify_accept_stochastic_kernel), which runs outside
        // the captured forward graph; no forward-pass kernel reads it. Zeroing it in the key is therefore safe and
        // keeps per-round mask changes from spawning duplicate (otherwise identical) graph buckets.
        TreeSpecDesc tree_key = tree;
        tree_key.det_mask = 0u;
        std::memcpy(gkey.tree_bytes.data(), &tree_key, sizeof(TreeSpecDesc));

        if (all_vram_g) {
            DecodeGraphManager::AllVramLayerCallbacks av_cbs{};
            av_cbs.is_qsa_layer = [&](uint32_t l) { return w_->layers[l].is_qsa; };
            av_cbs.record_pre_qsa = [&](uint32_t l, std::string& rerr) {
                return record_ple_and_pre_branch(l, rerr);
            };
            av_cbs.record_qsa_body = [&](uint32_t l, bool sparse, std::string& rerr) {
                return record_qsa_branch(l, sparse, rerr);
            };
            av_cbs.record_post_qsa = [&](uint32_t l, std::string& rerr) -> bool {
                // The guard rejoins moe_aux_stream_ on every early return so graph capture never ends unjoined.
                MoeAuxJoinGuard aux_join(stream_, moe_aux_stream_, ev_moe_join_);
                if (!record_post_attn_to_shared(l, /*emit_d2h_and_event=*/false, fork_shared_g, rerr, &aux_join))
                    return false;
                if (!record_moe_hits(rerr)) return false;
                // Join the shared-expert branch before the combine reads d_b_tmp2048_ / d_b_small_b_.
                if (!aux_join.join(rerr)) return false;
                const uint32_t full_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
                const float* next_gamma = nullptr;
                if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                    next_gamma = w_->layers[l + 1u].attn_hc.hc_norm;
                } else if (l + 1u == S::kNumLayers) {
                    next_gamma = w_->final_hc_mixer.hc_norm;
                }
                if (!dflash2_kernels::moe_combine_post_residual_rmsnorm(
                        d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                        nullptr, full_mask, 0u, d_b_hc_inject_,
                        next_gamma, next_gamma ? d_b_xn_ : nullptr,
                        S::kHiddenSize, S::kHcCount, eps, batch, stream_, rerr)) {
                    return false;
                }
                if (drafter_ && l + 1u == S::kNumLayers) {
                    const int slot = drafter_->tap_slot(l);
                    if (slot >= 0) {
                        if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, rerr)) return false;
                    }
                }
                return true;
            };
            if (b1_lmhead_mode != 0u) {
                // Layer 39's combine already wrote final_hc_mixer.hc_norm(R) into d_b_xn_ (next_gamma above).
                av_cbs.record_tail = [&](std::string& rerr) -> bool {
                    return enqueue_last_logits(b1_lmhead_mode, /*final_xn_ready=*/true, rerr);
                };
            }
            if (gkey.single_segment) {
                // RAM-resident PLE: the rows were already copied into h_b_ple_fp8_ at round entry, so queue their
                // H2D behind the embedding H2D and replay ONE flat 40-layer graph (no host wait mid-round).
                if (!ensure_ple_batch_ready()) return false;
                if (!decode_graphs_.run_or_capture_all_vram_verify(gkey, is_sparse_now_g, av_cbs, stream_, err)) {
                    return false;
                }
            } else {
                // Segment 0 = layer 0 (needs no PLE) runs on the GPU while the host reaps the PLE rows (NVMe/RAM)
                // and queues their H2D; segment 1 = layers 1..39 (PLE block at layer 1). Restores eager overlap.
                static_assert(S::kPleLayerIndex == 1u, "all_vram graph split assumes the PLE block at layer 1");
                if (!decode_graphs_.run_or_capture_all_vram_segment(gkey, 0u, 0u, S::kPleLayerIndex,
                                                                    is_sparse_now_g, av_cbs, stream_, err)) {
                    return false;
                }
                if (!ensure_ple_batch_ready()) return false;
                if (!decode_graphs_.run_or_capture_all_vram_segment(gkey, 1u, S::kPleLayerIndex, S::kNumLayers,
                                                                    is_sparse_now_g, av_cbs, stream_, err)) {
                    return false;
                }
            }
            if (verify_mode) {
                if (!cuda_event_record(ev_promo_wait_, stream_, err)) return false;
                promo_wait_recorded_ = true;
            }
            stats_.expert_cache_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            stats_.decode_expert_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            attn_xn_ready = true;
            run_layers_loop = false;
            if (b1_lmhead_mode != 0u) {
                last_logits_in_graph = true;
                if (b1_lmhead_mode == 2u) tl_b1_greedy.done = true;
            }
        }
    }

    auto enqueue_verify_lm_head = [&](bool final_xn_ready) -> bool {
        (void) greedy_verify;
        prof_start();
        if (!run_hyper_conn_read_batch(w_->final_hc_mixer, batch, /*has_inject=*/false, err, final_xn_ready)) return false;
        const bool can_screen = (ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head) &&
                                 w_->lm_head.bf16_ref == nullptr && d_logits_ != nullptr && drafter_ != nullptr);
        if (verify_argmax_out_dev != nullptr && batch <= kMaxVerifyWindow) {
            if (w_->lm_head.bf16_ref != nullptr) {
                for (uint32_t off = 0u; off < batch; off += kMaxLogitsRows) {
                    const uint32_t b = std::min<uint32_t>(kMaxLogitsRows, batch - off);
                    if (!ops::gemv_q6_batch(w_->lm_head,
                                            d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                            d_logits_, b, stream_, err)) {
                        return false;
                    }
                    if (!kernels::argmax_batch_f32(d_logits_, b, w_->lm_head.rows, d_b_tmp8192_,
                                                   verify_argmax_out_dev + off, stream_, err)) {
                        return false;
                    }
                }
            } else if (can_screen) {
                if (!ops::gemv_q6_lmhead_screened_argmax_batch(w_->lm_head, d_b_mixed_, batch,
                                                               d_logits_, verify_argmax_out_dev, stream_, err)) {
                    return false;
                }
            } else {
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_q6_lmhead_argmax_batch(w_->lm_head,
                                                          d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          b, d_b_tmp8192_, verify_argmax_out_dev + off, stream_, err)) {
                        return false;
                    }
                }
            }
        } else if (verify_topk_ids_dev != nullptr && verify_topk_vals_dev != nullptr &&
                   verify_topk_k > 0u && verify_topk_k <= 64u && batch <= kMaxLogitsRows) {
            // d_b_tmp8192_ holds >= 262,144 floats (1 MiB): covers the 336- and 240-CTA grids for all V*k <= 512.
            EXTENSA_ASSERT(ops::gemv_q6_lmhead_topk_scratch_bytes(w_->lm_head.cols, batch, verify_topk_k) <=
                           262144ull * sizeof(float));
            if (!ops::gemv_q6_lmhead_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k, d_b_tmp8192_,
                                                verify_topk_ids_dev, verify_topk_vals_dev, stream_, err)) {
                return false;
            }
        } else {
            if (batch > kMaxLogitsRows) {
                err = "enqueue_verify_lm_head: full-logits fallback batch=" + std::to_string(batch) +
                      " exceeds kMaxLogitsRows=" + std::to_string(kMaxLogitsRows);
                return false;
            }
            if (!ops::gemv_q6_batch(w_->lm_head, d_b_mixed_, d_logits_, batch, stream_, err)) return false;
        }
        prof_end(stats_.prof_lm_head_ms);
        return true;
    };

    for (uint32_t l = 0; run_layers_loop && l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        if (use_decode_graph) {
            if (l == S::kPleLayerIndex) {
                if (!ensure_ple_batch_ready()) return false;
            }
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = lw.is_qsa;
            cbs.has_conditional_hits = !use_sm61_q8_g;
            cbs.d_num_unique_hits = d_num_unique_hits_;
            if (!lw.is_qsa) {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    if (!record_ple_and_pre_branch(l, rerr)) return false;
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, /*fork_shared=*/false, rerr);
                };
            } else {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    return record_ple_and_pre_branch(l, rerr);
                };
                cbs.record_qsa_dense = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/false, rerr);
                };
                cbs.record_qsa_sparse = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/true, rerr);
                };
                cbs.record_post_qsa_to_shared = [&](std::string& rerr) -> bool {
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, /*fork_shared=*/false, rerr);
                };
            }
            cbs.record_moe_hits = record_moe_hits;
            cbs.record_moe_zero = [&](std::string& rerr) -> bool {
                return cuda_memset_zero_async(d_b_block_out_, batch * S::kHiddenSize * sizeof(float), stream_, rerr);
            };
            if (!decode_graphs_.run_or_capture_layer_pre_moe(gkey, l, is_sparse_now_g, cbs, stream_, err)) {
                return false;
            }
            if (l == 0u && !ple_wait.io) {
                if (!ensure_ple_batch_ready()) return false;
            }
        } else {

        // Layer 1 PLE block (fully batched; fuses 4 norm/gate launches into 1)
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_batch_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, err))
                return false;
            if (!q6_proj(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_)) return false;
            if (!q6_proj(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_)) return false;
            float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
            if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                                  w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                                                  ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                                  stream_, err, batch)) {
                return false;
            }
            if (!kernels::ple_dilated_conv_residual_gated_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d,
                                                                 d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                                 S::kHiddenSize, S::kHcCount, batch, stream_, err,
                                                                 /*write_hist=*/!verify_mode, branch_split, tree)) {
                return false;
            }
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        uint16_t* attn_mixed_f16 = (!blas_.is_sm61() && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err, attn_xn_ready, attn_mixed_f16,
                                       /*inject_ready=*/attn_inject_ready)) return false;
        attn_xn_ready = false;
        attn_inject_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (batch <= 8u) {
                if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                                   d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                                   batch, stream_, err, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!q6_proj(lw.gdn_qkv, d_b_mixed_, gdn_conv_in)) return false;
                if (!q6_proj(lw.gdn_z, d_b_mixed_, d_b_tmp4096_)) return false;
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b,
                                                   d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                   d_b_small_a_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                                   d_b_small_b_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                                   b, S::kGdnValHeads, S::kHiddenSize, stream_, err)) {
                        return false;
                    }
                }
            }

            // Stage 4 R4: Immutable GDN conv history during verify_mode (pre-conv QKV saved in d_verify_gdn_conv_in_,
            // exact commit runs once after accept — eliminates 21 MiB small-state snapshot ring!)
            float* qkv_base = (verify_mode && d_verify_gdn_qkv_ != nullptr)
                ? (d_verify_gdn_qkv_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_xn_;      // [batch, 8192] free during GDN attention!
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_a_; // overwritten in-place after alpha read
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_b_; // overwritten in-place after beta_in read

            if (!dflash2_kernels::gdn_conv_silu_preprocess_window(
                    d_gdn_conv_hist_[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                    d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                    batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                    eps, stream_, err, /*write_hist=*/!verify_mode, branch_split, tree)) {
                return false;
            }
            // ReplaySSM immutable verify: read d_gdn_state_[g] without writing back during verify_mode
            // (zero GDDR7 write traffic; exact commit happens once after accept!).
            // FP16 transposed recurrent state.
            if (gdn_state_fp16_) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                       qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                       batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                       d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                       d_b_hc_gate_, branch_split, tree)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                   qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                   batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                   d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                   d_b_hc_gate_, branch_split, tree)) {
                    return false;
                }
            }
            if (!q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (batched prep + batched indexer append + batched dense GQA window when <= budget!)
            prof_start();
            if (batch <= 8u) {
                if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                   d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                                   batch, stream_, err, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!q6_proj(lw.qsa_q, d_b_mixed_, d_b_tmp8192_)) return false;
                if (!q6_proj(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_)) return false;
                if (!q6_proj(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_)) return false;
                if (!q6_proj(lw.idx_qk, d_b_mixed_, d_b_tmp512_)) return false;
            }

            // Reuse d_b_hc_gate_ (32 x 8192 free during QSA!) to store batched q_out [batch, 4096]
            const auto kv = kv_view(qsa_idx);
            float* save_idx_k = (verify_mode && (branch_split > 0u || tree.has_branch()) && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_idx) * kMaxVerifyWindow * S::kIdxHeadDim)
                : nullptr;
            // Wave 5B review F3: batch >= 16 keeps the legacy launch_indexer_append_k_prefill route.
            if (w5_fusion_switches().f5 && batch < 16u) {
                // F5: heterogeneous prep_qkv_rope + indexer_append_k fusion in ONE launch
                // (linear + tree, INT8/INT4 KV identical to the unfused pair).
                if (!kernels::qsa_prep_qkv_rope_and_indexer_append_i8_window(
                        d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                        lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                        nullptr, nullptr, nullptr, nullptr,
                        base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                        S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                        stream_, err, kv, branch_split, rope_delta_, d_mrope_pos3d_all, tree, /*base_pos_dev=*/nullptr,
                        d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                        lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr, S::kIdxHeadDim,
                        verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                        idx_tail_snap_stride_bytes_, idx_tail_off_[qsa_idx],
                        save_idx_k, /*path_packed=*/0ull)) {
                    return false;
                }
            } else {
                if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                          lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                          nullptr, nullptr, nullptr, nullptr,
                                                          base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                          S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                          stream_, err, kv, branch_split, rope_delta_, d_mrope_pos3d_all, tree)) {
                    return false;
                }
                if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                          lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                          base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                          eps, w_->config.rope_theta,
                                                          verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                          idx_tail_snap_stride_bytes_, idx_tail_off_[qsa_idx],
                                                          stream_, err, kv, branch_split, save_idx_k,
                                                          rope_delta_, d_mrope_pos3d_all, tree)) {
                    return false;
                }
            }

            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            // Reuse free d_logits_ (1.98M floats when drafter active, 248K otherwise) for full 26-SM Split-KV wave fill!
            float* qsa_split_buf = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
            const uint32_t chunk_split_floats = (d_logits_ != nullptr)
                ? (static_cast<uint32_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize)
                : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
            if (base_pos + static_cast<int32_t>(batch) <= budget) {
                // Fast batched causal GQA across all `batch` tokens (TC Split-KV via free d_logits_!).
                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                               static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats, tree)) {
                    return false;
                }
            } else if (batch <= kMaxVerifyWindow) {
                // Fast batched sparse QSA (> 2048 context): 26-SM FP8-TC indexer + multi-CTA radix + TC Split-KV!
                const uint32_t scores_stride = (static_cast<uint32_t>(base_pos) + batch) / S::kIdxCompressRatio + 16u;
                void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                                     kernels::qsa_radix_par_scratch_bytes(8u))
                                        ? static_cast<void*>(qsa_split_buf)
                                        : nullptr;
                if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                        d_idx_scores_, scores_stride, d_idx_cells_,
                                                        base_pos, batch, budget,
                                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                        eps, w_->config.rope_theta, stream_, err, kv, branch_split,
                                                        rope_delta_, d_mrope_pos3d_all, false, false, par_scratch, tree)) {
                    return false;
                }
                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_idx_cells_, batch * static_cast<uint32_t>(budget),
                                               false, static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err,
                                                             d_idx_cells_, budget, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats, tree)) {
                    return false;
                }
            } else {
                // Sparse indexer path (> 2048 context): exact per-token top-K block selection + GQA
                void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                                     kernels::qsa_radix_par_scratch_bytes(1u))
                                        ? static_cast<void*>(qsa_split_buf)
                                        : nullptr;
                for (uint32_t t = 0; t < batch; ++t) {
                    const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
                    const int32_t seq_len = cur_pos + 1;
                    const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
                    const float* q_t = d_b_hc_gate_ + t * S::kQsaQDim;
                    const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
                    const int32_t* sel_ptr = nullptr;
                    int32_t n_cells = seq_len;
                    if (seq_len > budget) {
                        if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, nullptr,
                                                         d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                         S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                         eps, w_->config.rope_theta, stream_, err, kv,
                                                         rope_delta_, d_mrope_pos3d_all, par_scratch))
                            return false;
                        const int32_t tail_len = seq_len & 3;
                        const int32_t need_blocks = (budget - tail_len) >> 2;
                        n_cells = (need_blocks << 2) + tail_len;
                        sel_ptr = d_idx_cells_;
                    }
                    if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                                   sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                                   false, static_cast<uint32_t>(cur_pos), err))
                        return false;
                    if (!kernels::qsa_gqa_decode_i8_gated(q_t, nullptr, nullptr, nullptr, nullptr,
                                                          qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                          S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                          qsa_split_buf, chunk_split_floats))
                        return false;
                }
            }
            if (!q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention HC Write + MLP HC RMSNorm (+ inline block_inject) + Fused MLP HC Read!
        uint16_t* mlp_mixed_f16 = (!blas_.is_sm61() && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        const bool fuse_mlp_inj = kernels::fuse_router_hc_enabled() && batch <= 8u && lw.mlp_hc.block_inject != nullptr;
        if (fuse_mlp_inj) {
            if (!kernels::gr_post_residual_rmsnorm_inject(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                          d_b_xn_, lw.mlp_hc.block_inject, d_b_hc_inject_,
                                                          S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
        } else {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                   d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
        }
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err, /*xn_ready=*/true, mlp_mixed_f16,
                                       /*inject_ready=*/fuse_mlp_inj))
            return false;
        prof_end(stats_.prof_hc_ms);

        // Only the synchronous path fetches before Layer 0 MoE.
        if (l == 0 && !ple_wait.io) {
            if (!ensure_ple_batch_ready()) return false;
        }
        }

        // Batched MoE (grouped GPU hits + grouped CPU misses)
        const bool defer_combine = (verify_mode && !profile_ && batch <= 32u);
        tl_pending_moe_combine = PendingMoeCombine{
            .owner = this,
            .has_gpu_mask = 0u,
            .has_cpu_mask = 0u,
            .cpu_out_f16 = false,
            .defer_combine = defer_combine,
            .valid = false,
            .mapped_cpu_out_f16 = nullptr,
        };
        prof_start();
        if (!resolve_and_run_moe_batch(l, batch, err, verify_mode, use_decode_graph, (!blas_.is_sm61() && batch <= 8u))) return false;
        prof_end(stats_.prof_moe_gpu_ms);

        // Phase 9C: Record ev_promo_wait_ immediately after Layer 39 MoE finishes on stream_, then launch
        // final_hc_mixer + lm_head BEFORE host victim planning & batched DMA so planning is 100% off the critical path!
        if (l + 1u == S::kNumLayers && verify_mode) {
            if (!cuda_event_record(ev_promo_wait_, stream_, err)) return false;
            promo_wait_recorded_ = true;
        }

        // Fused MoE Combine + MLP HC Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        const PendingMoeCombine comb = tl_pending_moe_combine;
        tl_pending_moe_combine = {};
        if (comb.owner == this && comb.valid) {
            const float* next_gamma = nullptr;
            const uint16_t* next_block_inject = nullptr;
            if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                next_gamma = w_->layers[l + 1u].attn_hc.hc_norm;
                next_block_inject = w_->layers[l + 1u].attn_hc.block_inject;
                attn_xn_ready = true;
            } else if (l + 1u == S::kNumLayers && (verify_mode || compute_last_logits)) {
                next_gamma = w_->final_hc_mixer.hc_norm;
                attn_xn_ready = true;
            } else {
                attn_xn_ready = false;
            }
            attn_inject_ready = false;
            if (comb.mapped_cpu_out_f16 != nullptr && S::kHiddenSize == 2048u && S::kHcCount == 4u) {
                const bool fuse_next_inj = (next_gamma != nullptr && next_block_inject != nullptr &&
                                            kernels::fuse_router_hc_enabled() && batch <= 8u);
                if (!kernels::moe_combine_mapped_post_residual_rmsnorm(
                        d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                        comb.has_cpu_mask ? comb.mapped_cpu_out_f16 : nullptr,
                        comb.has_gpu_mask, comb.has_cpu_mask, d_b_hc_inject_,
                        next_gamma, next_gamma ? d_b_xn_ : nullptr,
                        S::kHiddenSize, S::kHcCount, eps, batch, stream_, err,
                        fuse_next_inj ? next_block_inject : nullptr,
                        fuse_next_inj ? d_b_hc_inject_ : nullptr)) {
                    return false;
                }
                attn_inject_ready = fuse_next_inj;
            } else if (!dflash2_kernels::moe_combine_post_residual_rmsnorm(
                           d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                           comb.has_cpu_mask ? static_cast<const void*>(d_b_tmp8192_) : nullptr,
                           comb.has_gpu_mask, comb.has_cpu_mask, d_b_hc_inject_,
                           next_gamma, next_gamma ? d_b_xn_ : nullptr,
                           S::kHiddenSize, S::kHcCount, eps, batch, stream_, err, comb.cpu_out_f16)) {
                return false;
            }
        } else if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
            attn_inject_ready = false;
        } else if (l + 1u == S::kNumLayers && (verify_mode || compute_last_logits)) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
            attn_inject_ready = false;
        } else {
            if (!kernels::gr_post_residual(d_b_R_, d_b_block_out_, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err, batch))
                return false;
            attn_xn_ready = false;
            attn_inject_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        // Fallback tap if target_layer_ids includes the final layer
        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (verify_mode) {
        // Compute exact Q6_32 lm_head for ALL `batch` verify rows in ONE weight read!
        // Phase 9A: Bit-exact screened lm_head reads ONLY hi4+gs (68% of bytes) and rescores survivors in exact FP16-TC order!
        // Reuses free d_logits_ (7.58 MiB when drafter active) as zero-extra-VRAM screen scratch (~5.20 MiB max).
        if (!enqueue_verify_lm_head(attn_xn_ready)) return false;
        // Phase 9C: Off-path promotion planning + batched DMA submission while GPU runs lm_head + DFlash2::draft()!
        if (!flush_round_promotions(err)) return false;
    } else {
        if (drafter_) {
            if (!drafter_->commit(batch, base_pos, stream_, err)) return false;
        }
        if (compute_last_logits && !last_logits_in_graph) {
            if (!enqueue_last_logits(/*mode=*/1u, attn_xn_ready, err)) return false;
        }
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    for (uint32_t t = 0; t < batch; ++t) history_tokens_.push_back(token_ids[t]);
    if (!verify_mode) ngram_index_range(old_hist, history_tokens_.size());
    stats_.tokens_processed += batch;
    return true;
}

}  // namespace extensa::models::qwen4_moe
