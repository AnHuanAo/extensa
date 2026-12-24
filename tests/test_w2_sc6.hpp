#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
}

namespace extensa::test_w2_sc6 {

inline void set_env_local(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

struct EnvRestore {
    std::string key;
    bool had_old{false};
    std::string old_val;
    explicit EnvRestore(const char* k) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_old = true;
            old_val = p;
        }
    }
    ~EnvRestore() {
        set_env_local(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
};

struct SynthSlotLayout {
    uint32_t H{0};
    uint32_t I{0};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_u8_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_u8_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_u8_bytes{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
    bool sc6{false};
};

inline SynthSlotLayout make_synth_layout(uint32_t H, uint32_t I, bool sc6) {
    SynthSlotLayout l{};
    l.H = H;
    l.I = I;
    l.sc6 = sc6;
    const uint64_t gu_data = static_cast<uint64_t>(I) * (H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(H) * (I >> 1);
    l.g_scale_u8_bytes = static_cast<uint64_t>(I) * (H >> 4);
    l.u_scale_u8_bytes = l.g_scale_u8_bytes;
    l.d_scale_u8_bytes = static_cast<uint64_t>(H) * (I >> 4);
    const uint64_t gu_sc = sc6 ? ((l.g_scale_u8_bytes * 3ull) >> 2) : l.g_scale_u8_bytes;
    const uint64_t dn_sc = sc6 ? ((l.d_scale_u8_bytes * 3ull) >> 2) : l.d_scale_u8_bytes;
    uint64_t off = 0;
    l.g_data_off = off; off = align_up(off + gu_data, 256);
    l.g_scale_off = off; off = align_up(off + gu_sc, 256);
    l.u_data_off = off; off = align_up(off + gu_data, 256);
    l.u_scale_off = off; off = align_up(off + gu_sc, 256);
    l.d_data_off = off; off = align_up(off + dn_data, 256);
    l.d_scale_off = off; off = align_up(off + dn_sc, 256);
    l.meta_off = off; off = align_up(off + 256ull, 256);
    l.slot_bytes = off;
    return l;
}

// Fill a legacy 8-bit slot with deterministic pseudo-random weights and scales in [min_sc, max_sc].
inline void fill_synth_legacy_slot(uint8_t* slot,
                                   const SynthSlotLayout& u8l,
                                   uint32_t seed,
                                   uint8_t min_sc = 0x20u,
                                   uint8_t max_sc = 0x5Fu,
                                   bool inject_outlier = false) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(u8l.slot_bytes));
    auto fill_bytes = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    };
    auto fill_scales = [&](uint64_t off, uint64_t n) {
        const uint32_t span = static_cast<uint32_t>(max_sc - min_sc) + 1u;
        for (uint64_t i = 0; i < n; ++i) {
            slot[off + i] = static_cast<uint8_t>(min_sc + (rng() % span));
        }
    };
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    fill_bytes(u8l.g_data_off, gu_data);
    fill_bytes(u8l.u_data_off, gu_data);
    fill_bytes(u8l.d_data_off, dn_data);
    fill_scales(u8l.g_scale_off, u8l.g_scale_u8_bytes);
    fill_scales(u8l.u_scale_off, u8l.u_scale_u8_bytes);
    fill_scales(u8l.d_scale_off, u8l.d_scale_u8_bytes);
    if (inject_outlier) {
        slot[u8l.g_scale_off] = 0x05u;          // subnormal + huge span (> 63)
        slot[u8l.g_scale_off + 7u] = 0x6Cu;     // span = 0x67 = 103 > 63
        slot[u8l.d_scale_off + 3u] = 0x02u;
        slot[u8l.d_scale_off + 19u] = 0x60u;
    }
    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + u8l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.015f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.013f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.017f;
    ops::stamp_expert_scale_flags(slot,
                                  u8l.g_scale_off, u8l.g_scale_u8_bytes,
                                  u8l.u_scale_off, u8l.u_scale_u8_bytes,
                                  u8l.d_scale_off, u8l.d_scale_u8_bytes,
                                  u8l.meta_off);
}

// Convert a legacy 8-bit slot into an SC6 slot (or cpu-only outlier with side table).
inline bool convert_legacy_to_sc6_slot(const uint8_t* src_u8,
                                       const SynthSlotLayout& u8l,
                                       uint8_t* dst_sc6,
                                       const SynthSlotLayout& sc6l,
                                       std::unique_ptr<uint8_t[]>& out_outlier_buf) {
    std::memset(dst_sc6, 0, static_cast<size_t>(sc6l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    std::memcpy(dst_sc6 + sc6l.g_data_off, src_u8 + u8l.g_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.u_data_off, src_u8 + u8l.u_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.d_data_off, src_u8 + u8l.d_data_off, static_cast<size_t>(dn_data));
    std::memcpy(dst_sc6 + sc6l.meta_off, src_u8 + u8l.meta_off, 24u);

    const bool packed = ops::pack_expert_slot_sc6(
        dst_sc6,
        src_u8 + u8l.g_scale_off, u8l.g_scale_u8_bytes, sc6l.g_scale_off,
        src_u8 + u8l.u_scale_off, u8l.u_scale_u8_bytes, sc6l.u_scale_off,
        src_u8 + u8l.d_scale_off, u8l.d_scale_u8_bytes, sc6l.d_scale_off,
        sc6l.meta_off);
    if (!packed) {
        const uint64_t tot = u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes + u8l.d_scale_u8_bytes;
        out_outlier_buf = std::make_unique<uint8_t[]>(static_cast<size_t>(tot));
        std::memcpy(out_outlier_buf.get(), src_u8 + u8l.g_scale_off, static_cast<size_t>(u8l.g_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes, src_u8 + u8l.u_scale_off, static_cast<size_t>(u8l.u_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes, src_u8 + u8l.d_scale_off, static_cast<size_t>(u8l.d_scale_u8_bytes));
        ops::stamp_expert_sc6_outlier(dst_sc6, sc6l.meta_off, out_outlier_buf.get(),
                                      u8l.g_scale_u8_bytes, u8l.u_scale_u8_bytes, u8l.d_scale_u8_bytes);
    }
    return packed;
}

inline bool test_sc6_pack_unpack() {
    std::printf("[w2_sc6] 1. SC6 pack/unpack bit-exactness + outlier...\n");
    // Exhaustive sliding 64-value windows across ALL 128 UE4M3 values [0x00..0x7F].
    for (uint32_t base = 0; base <= 64u; ++base) {
        uint8_t src[64], packed[48], unpacked[64];
        for (uint32_t i = 0; i < 64u; ++i) src[i] = static_cast<uint8_t>(base + i);
        const auto sr = ops::sc6_scan_scales(src, 64u);
        if (!sr.fits_sc6 || sr.min_val != base || sr.max_val != base + 63u) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales window base=%u\n", base);
            return false;
        }
        const bool expect_normal = (base >= 0x08u && (base + 63u) <= 0x7Eu);
        if (sr.all_normal != expect_normal) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales all_normal mismatch base=%u\n", base);
            return false;
        }
        ops::sc6_pack_scales(src, 64u, sr.min_val, packed);
        ops::sc6_unpack_scales(packed, 64u, sr.min_val, unpacked);
        if (std::memcmp(src, unpacked, 64u) != 0) {
            std::fprintf(stderr, "FAIL: sc6 unpack mismatch at base=%u\n", base);
            return false;
        }
    }

    // Outlier span == 64 must be rejected by sc6_scan_scales.
    {
        uint8_t out_arr[64];
        std::memset(out_arr, 0x20, sizeof(out_arr));
        out_arr[0] = 0x10u;
        out_arr[33] = 0x50u;  // span = 64 > 63
        const auto sr = ops::sc6_scan_scales(out_arr, sizeof(out_arr));
        if (sr.fits_sc6) {
            std::fprintf(stderr, "FAIL: expected fits_sc6=false for span=64\n");
            return false;
        }
    }

    return true;
}

// Pure host fixtures. Keep the planner's 256 MiB default headroom distinct from
// generate's runtime allocation after loading weights, BLAS and the drafter.
inline void test_release_memory_plans() {
    using namespace models::qwen4_moe;
    using S = Qwen4A3BShape;
    EnvRestore sc6("EXTENSA_SC6_SCALES"), reclaim("EXTENSA_VRAM_RECLAIM"),
               weights("EXTENSA_VRAM_RECLAIM_WEIGHTS"), shared("EXTENSA_SHARED_NVFP4"),
               hc("EXTENSA_HC_NVFP4"), up("EXTENSA_HC_UP_NVFP4"),
               max_slots("EXTENSA_MAX_VRAM_SLOTS");
    for (const auto* setting : {&sc6, &reclaim, &weights, &shared, &hc, &up, &max_slots}) {
        set_env_local(setting->key.c_str(), nullptr);
    }

    Qwen4Config cfg{};
    DeviceInfo dev{};
    dev.cc_major = 12;
    dev.sm_count = 26;
    dev.vram_total_bytes = 8151ull << 20;
    dev.vram_free_bytes = 7550ull << 20;
    const auto laptop = compute_memory_plan(cfg, dev, 16384u, true, false);
    EXTENSA_ASSERT(laptop.sc6_scales && laptop.expert_slot_bytes == S::kSc6ExpertSlotBytes);
    EXTENSA_ASSERT(laptop.expert_cache_slots == 3293u);
    EXTENSA_ASSERT(laptop.workspace_vram_bytes == (19ull << 20));
    set_env_local(sc6.key.c_str(), "0");
    const auto legacy = compute_memory_plan(cfg, dev, 16384u, true, false);
    EXTENSA_ASSERT(!legacy.sc6_scales && legacy.expert_slot_bytes == S::kExpertSlotBytes);
    EXTENSA_ASSERT(legacy.expert_cache_slots == 3201u);
    EXTENSA_ASSERT(legacy.pinned_experts_ram_bytes == laptop.pinned_experts_ram_bytes + (480ull << 20));

    set_env_local(sc6.key.c_str(), nullptr);
    dev.vram_total_bytes = 8ull << 30;
    dev.vram_free_bytes = 7800ull << 20;
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, true).expert_cache_slots == 3445u);
    set_env_local(reclaim.key.c_str(), "0");
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, true).expert_cache_slots == 3427u);
    set_env_local(reclaim.key.c_str(), nullptr);

    dev.sm_count = 170;
    dev.vram_total_bytes = 32607ull << 20;
    dev.vram_free_bytes = 31500ull << 20;
    const auto desktop = compute_memory_plan(cfg, dev, 131072u, true, false);
    EXTENSA_ASSERT(!desktop.sc6_scales && desktop.expert_cache_slots == 12160u);
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 40960u, true, false).expert_cache_slots == 11544u);

    // Probe the auto policy in legacy-slot units. SC6 packs more experts
    // into the same bytes, so do not equate this capacity with actual slots.
    const uint64_t fixed = desktop.dense_vram_bytes + desktop.gdn_state_vram_bytes +
                           desktop.qsa_kv_vram_bytes + desktop.workspace_vram_bytes + desktop.headroom_vram_bytes;
    static_assert(all_vram_host_release_min_slots(7u) == 11271u);
    static_assert(all_vram_host_release_min_slots(4u) == 11268u);
    EXTENSA_ASSERT(all_vram_prefill_reserve_slots() == 1024u);
    for (bool q4 : {false, true}) {
        const uint32_t minimum = q4 ? 11268u : 11271u;
        for (uint32_t slots : {10239u, 10240u, 11264u, minimum - 1u, minimum}) {
            dev.vram_free_bytes = fixed + slots * S::kExpertSlotBytes;
            const auto plan = compute_memory_plan(cfg, dev, 131072u, true, q4);
            EXTENSA_ASSERT(plan.sc6_scales == (slots < minimum));
            set_env_local(sc6.key.c_str(), "0");
            EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, q4).expert_cache_slots == slots);
            set_env_local(sc6.key.c_str(), nullptr);
        }
    }
    std::printf("[PASS] release_memory_plans (5060 legacy/SC6 3201/3293, reclaim off/on 3427/3445, "
                "5090 INT8 40K/128K 11544/12160, SC6 saves 480 MiB)\n");
}

inline bool test_sc6_cpu_avx2_parity() {
    std::printf("[w2_sc6] 2. CPU AVX2 SC6 + outlier bit-exact parity...\n");
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);

    // 4 experts: [0]=normal SC6, [1]=subnormal-containing SC6, [2]=normal SC6 high base, [3]=outlier cpu_only!
    constexpr uint32_t kNumExp = 4u;
    std::vector<std::vector<uint8_t>> u8_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(u8l.slot_bytes)));
    std::vector<std::vector<uint8_t>> sc6_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(sc6l.slot_bytes)));
    std::vector<std::unique_ptr<uint8_t[]>> outlier_bufs(kNumExp);

    fill_synth_legacy_slot(u8_slots[0].data(), u8l, 1001u, 0x20u, 0x5Au, false);
    fill_synth_legacy_slot(u8_slots[1].data(), u8l, 1002u, 0x02u, 0x3Eu, false);  // includes subnormals, fits SC6!
    fill_synth_legacy_slot(u8_slots[2].data(), u8l, 1003u, 0x38u, 0x76u, false);
    fill_synth_legacy_slot(u8_slots[3].data(), u8l, 1004u, 0x20u, 0x50u, true);   // span > 63 outlier!

    const bool p0 = convert_legacy_to_sc6_slot(u8_slots[0].data(), u8l, sc6_slots[0].data(), sc6l, outlier_bufs[0]);
    const bool p1 = convert_legacy_to_sc6_slot(u8_slots[1].data(), u8l, sc6_slots[1].data(), sc6l, outlier_bufs[1]);
    const bool p2 = convert_legacy_to_sc6_slot(u8_slots[2].data(), u8l, sc6_slots[2].data(), sc6l, outlier_bufs[2]);
    const bool p3 = convert_legacy_to_sc6_slot(u8_slots[3].data(), u8l, sc6_slots[3].data(), sc6l, outlier_bufs[3]);
    if (!p0 || !p1 || !p2 || p3) {
        std::fprintf(stderr, "FAIL: unexpected pack flags (%d,%d,%d,%d)\n", p0, p1, p2, p3);
        return false;
    }

    const uint8_t* u8_ptrs[kNumExp] = {u8_slots[0].data(), u8_slots[1].data(), u8_slots[2].data(), u8_slots[3].data()};
    const uint8_t* sc6_ptrs[kNumExp] = {sc6_slots[0].data(), sc6_slots[1].data(), sc6_slots[2].data(), sc6_slots[3].data()};

    constexpr uint32_t B = 8u;
    std::vector<float> x_batch(static_cast<size_t>(B) * H);
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (float& v : x_batch) v = dist(rng);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        return md;
    };

    // Test Stage 58 (V2 decode grouped) across cnt = {1, 2, 3, 4, 5, 6, 7, 8} + Stage 57 (prefill) + Stage 1/2!
    auto pool_storage = std::make_unique<ops::CpuNvfp4Pool>();
    auto& pool = *pool_storage;
    pool.init(8u);

    // Stage 1 & 2 (run_experts)
    {
        const float ws[kNumExp] = {0.31f, 0.24f, 0.27f, 0.18f};
        std::vector<float> out_u8(H, 0.0f), out_sc6(H, 0.0f);
        pool.run_experts(u8_ptrs, ws, kNumExp, x_batch.data(), out_u8.data(), H, I,
                         u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                         u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_experts(sc6_ptrs, ws, kNumExp, x_batch.data(), out_sc6.data(), H, I,
                         sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                         sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 1/2 SC6 diff=%.3e\n", md);
            return false;
        }
    }

    // Stage 58 grouped decode across cnt = 1..8 (covers cnt=1,2,3 specialized, cnt=4, and one-pass for cnt=5,6,7,8!)
    for (uint32_t cnt = 1u; cnt <= 8u; ++cnt) {
        std::vector<uint32_t> u_off(kNumExp), u_cnt(kNumExp, cnt);
        std::vector<uint32_t> pair_tok;
        std::vector<float> pair_w;
        for (uint32_t u = 0; u < kNumExp; ++u) {
            u_off[u] = static_cast<uint32_t>(pair_tok.size());
            for (uint32_t k = 0; k < cnt; ++k) {
                pair_tok.push_back((u + k) % B);
                pair_w.push_back(0.15f + 0.03f * static_cast<float>((u + k) & 3u));
            }
        }
        std::vector<float> out_u8(static_cast<size_t>(B) * H, 0.0f);
        std::vector<float> out_sc6(static_cast<size_t>(B) * H, 0.0f);
        pool.run_grouped_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_u8.data(), B, H, I,
                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_grouped_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_sc6.data(), B, H, I,
                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 58 SC6 parity cnt=%u diff=%.3e\n", cnt, md);
            return false;
        }

        // Also test Stage 57 (prefill) at cnt = 1, 3, 7
        if (cnt == 1u || cnt == 3u || cnt == 7u) {
            std::vector<float> pf_u8(static_cast<size_t>(B) * H, 0.0f);
            std::vector<float> pf_sc6(static_cast<size_t>(B) * H, 0.0f);
            const uint32_t total_pairs = static_cast<uint32_t>(pair_tok.size());
            pool.run_prefill_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_u8.data(), B, H, I,
                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
            pool.run_prefill_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_sc6.data(), B, H, I,
                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
            const float pmd = max_diff(pf_u8, pf_sc6);
            if (pmd != 0.0f) {
                std::fprintf(stderr, "FAIL: CPU Stage 57 SC6 parity cnt=%u diff=%.3e\n", cnt, pmd);
                return false;
            }
        }
    }

    std::printf("  PASS: CPU AVX2 SC6 + outlier (cnt=1..8, Stages 1/2/57/58) max_abs = 0.00e+00!\n");
    return true;
}

inline bool test_sc6_gpu_parity_and_bench() {
    std::printf("[w2_sc6] 3. GPU SC6 parity (topk, stream8, f16_tc, f16_tc_n32, fp4_tc, f32_tc) + stream8 microbench...\n");
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "FAIL: query_device_info: %s\n", err.c_str());
        return false;
    }
    // SC6 scale slots are only selected for cc >= 7 (config.cpp), so the legacy sm_61
    // fallback kernels do not implement the SC6 layout.
    if (dev.cc_major < 7) {
        std::printf("[SKIP] w2_sc6 GPU parity (cc %d.%d < 7: SC6 disabled on pre-Volta)\n",
                    dev.cc_major, dev.cc_minor);
        return true;
    }

    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);
    constexpr uint32_t kU = 16u;  // ~28 MiB legacy + ~27 MiB SC6 = ~55 MiB total VRAM (<150 MiB!)

    VramArena v_u8, v_sc6, v_work;
    if (!v_u8.init(kU * u8l.slot_bytes, err) ||
        !v_sc6.init(kU * sc6l.slot_bytes, err) ||
        !v_work.init(32ull << 20, err)) {
        std::fprintf(stderr, "FAIL: VramArena init: %s\n", err.c_str());
        return false;
    }

    std::vector<uint8_t> h_u8(static_cast<size_t>(u8l.slot_bytes));
    std::vector<uint8_t> h_sc6(static_cast<size_t>(sc6l.slot_bytes));
    std::vector<const uint8_t*> d_u8_ptrs(kU), d_sc6_ptrs(kU);
    for (uint32_t u = 0; u < kU; ++u) {
        // Mix normal-only and subnormal-containing experts (all span <= 63).
        const uint8_t lo = (u % 4u == 1u) ? 0x02u : 0x22u;
        const uint8_t hi = static_cast<uint8_t>(lo + 58u);
        fill_synth_legacy_slot(h_u8.data(), u8l, 2000u + u, lo, hi, false);
        std::unique_ptr<uint8_t[]> dummy;
        if (!convert_legacy_to_sc6_slot(h_u8.data(), u8l, h_sc6.data(), sc6l, dummy)) {
            std::fprintf(stderr, "FAIL: GPU test expert %u did not pack SC6\n", u);
            return false;
        }
        uint8_t* du = static_cast<uint8_t*>(v_u8.alloc(u8l.slot_bytes, 256));
        uint8_t* ds = static_cast<uint8_t*>(v_sc6.alloc(sc6l.slot_bytes, 256));
        if (!cuda_copy_h2d(du, h_u8.data(), u8l.slot_bytes, err) ||
            !cuda_copy_h2d(ds, h_sc6.data(), sc6l.slot_bytes, err)) {
            std::fprintf(stderr, "FAIL: H2D expert upload: %s\n", err.c_str());
            return false;
        }
        d_u8_ptrs[u] = du;
        d_sc6_ptrs[u] = ds;
    }

    void* stream = nullptr;
    if (!cuda_stream_create(stream, err)) {
        std::fprintf(stderr, "FAIL: stream create: %s\n", err.c_str());
        return false;
    }

    constexpr uint32_t kMaxB = 128u;
    constexpr uint32_t kMaxPairs = 128u * 8u;
    auto* d_ptrs_u8  = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_ptrs_sc6 = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_uoff     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ucnt     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ptok     = static_cast<uint32_t*>(v_work.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw       = static_cast<float*>(v_work.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_x        = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xf16     = static_cast<uint16_t*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(uint16_t), 256));
    auto* d_inter    = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxPairs) * I * sizeof(float), 256));
    auto* d_out_u8   = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_out_sc6  = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xfp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));
    auto* d_ifp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));

    if (!cuda_copy_h2d(d_ptrs_u8, d_u8_ptrs.data(), kU * sizeof(const uint8_t*), err) ||
        !cuda_copy_h2d(d_ptrs_sc6, d_sc6_ptrs.data(), kU * sizeof(const uint8_t*), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    std::vector<float> h_x(static_cast<size_t>(kMaxB) * H);
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    for (float& v : h_x) v = dist(rng);
    if (!cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    auto check_gpu_diff = [&](uint32_t B, const char* label, float tol) -> bool {
        std::vector<float> hu(static_cast<size_t>(B) * H), hs(static_cast<size_t>(B) * H);
        if (!cuda_stream_sync(stream, err) ||
            !cuda_copy_d2h(hu.data(), d_out_u8, hu.size() * sizeof(float), err) ||
            !cuda_copy_d2h(hs.data(), d_out_sc6, hs.size() * sizeof(float), err)) {
            std::fprintf(stderr, "FAIL: D2H %s: %s\n", label, err.c_str());
            return false;
        }
        float md = 0.0f, mrel = 0.0f;
        for (size_t i = 0; i < hu.size(); ++i) {
            const float d = std::fabs(hu[i] - hs[i]);
            md = std::max(md, d);
            mrel = std::max(mrel, d / std::max(1.0f, std::fabs(hu[i])));
        }
        std::printf("  GPU %-28s max_abs = %.3e  max_rel = %.3e (tol=%.1e)\n", label, md, mrel, tol);
        const bool ok = (tol == 0.0f) ? (md == 0.0f) : (md <= std::max(tol, 5e-4f) || mrel <= 1e-4f);
        if (!ok) {
            std::fprintf(stderr, "FAIL: GPU %s diff=%.3e rel=%.3e > %.1e\n", label, md, mrel, tol);
            return false;
        }
        return true;
    };

    // 3a. nvfp4_experts_topk
    {
        const float h_w[8] = {0.20f, 0.15f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f};
        if (!cuda_copy_h2d(d_pw, h_w, sizeof(h_w), err)) { cuda_stream_destroy(stream); return false; }
        if (!ops::nvfp4_experts_topk(d_ptrs_u8, d_pw, d_x, d_inter, d_out_u8, 8u, H, I,
                                     u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                     u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err) ||
            !ops::nvfp4_experts_topk(d_ptrs_sc6, d_pw, d_x, d_inter, d_out_sc6, 8u, H, I,
                                     sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                     sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err) ||
            !check_gpu_diff(1u, "topk(B=1,K=8)", 0.0f)) {
            cuda_stream_destroy(stream);
            return false;
        }
    }

    auto upload_routing = [&](uint32_t B, uint32_t U, uint32_t cnt_per_u) -> uint32_t {
        std::vector<uint32_t> off(U), cnt(U, cnt_per_u), ptok;
        std::vector<float> pw;
        for (uint32_t u = 0; u < U; ++u) {
            off[u] = static_cast<uint32_t>(ptok.size());
            for (uint32_t k = 0; k < cnt_per_u; ++k) {
                ptok.push_back((u + k) % B);
                pw.push_back(0.125f);
            }
        }
        (void) cuda_copy_h2d(d_uoff, off.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ucnt, cnt.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ptok, ptok.data(), ptok.size() * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_pw, pw.data(), pw.size() * sizeof(float), err);
        return static_cast<uint32_t>(ptok.size());
    };

    // 3b. stream8 DownPar=4 parity
    {
        ops::set_moe_stream8_override(1);
        const uint32_t B = 8u;
        const uint32_t pairs = upload_routing(B, 14u, 4u);
        if (!ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                              d_x, d_inter, d_out_u8, B, H, I,
                                              u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                              u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                              true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs) ||
            !ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                              d_x, d_inter, d_out_sc6, B, H, I,
                                              sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                              sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                              true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs)) {
            std::fprintf(stderr, "FAIL: stream8 launch: %s\n", err.c_str());
            ops::set_moe_stream8_override(-1);
            cuda_stream_destroy(stream);
            return false;
        }
        if (!check_gpu_diff(B, "stream8(DownPar=4)", 0.0f)) {
            ops::set_moe_stream8_override(-1);
            cuda_stream_destroy(stream);
            return false;
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3c. f16_tc (stream8=0, B=4) + f16_tc_n32 (B=64) + f32_tc (x_f16=null, B=4)
    {
        ops::set_moe_stream8_override(0);
        const uint32_t pairs4 = upload_routing(4u, 8u, 4u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs4);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs4);
        if (!check_gpu_diff(4u, "f16_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f32_tc (x_f16 = nullptr)
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err, true, nullptr);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err, true, nullptr);
        if (!check_gpu_diff(4u, "f32_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f16_tc_n32 (B=64)
        const uint32_t pairs64 = upload_routing(64u, 8u, 32u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 64u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs64);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 64u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs64);
        if (!check_gpu_diff(64u, "f16_tc_n32(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // fp4_tc n64 & n128 on Blackwell
        if (ops::prefill_fp4_tc_enabled()) {
            const uint32_t pairs_n64 = upload_routing(64u, 8u, 64u);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_u8, 64u, H, I,
                                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, false, d_ifp4,
                                                    pairs_n64, false, true);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_sc6, 64u, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, true, d_ifp4,
                                                    pairs_n64, false, true);
            if (!check_gpu_diff(64u, "fp4_tc_n64(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

            const uint32_t pairs_n128 = upload_routing(128u, 4u, 128u);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_u8, 128u, H, I,
                                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                    true, d_xf16, false, nullptr, 0.0f, 0.0f, d_xfp4, false, d_ifp4,
                                                    pairs_n128, false, true);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_sc6, 128u, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, true, d_ifp4,
                                                    pairs_n128, false, true);
            if (!check_gpu_diff(128u, "fp4_tc_n128(B=128,U=4)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3d. Live RTX 5060 microbench of stream8 (U=8, 16; B=1, 8) comparing legacy vs SC6 at DownPar=4!
    {
        ops::set_moe_stream8_override(1);
        void *ev0 = nullptr, *ev1 = nullptr;
        (void) cuda_event_create(ev0, err);
        (void) cuda_event_create(ev1, err);
        for (uint32_t U : {8u, 16u}) {
            const uint32_t B = (U == 8u) ? 1u : 8u;
            const uint32_t cnt_u = (U == 8u) ? 1u : 4u;
            const uint32_t pairs = upload_routing(B, U, cnt_u);
            auto bench = [&](const char* label, bool sc6) {
                const auto& l = sc6 ? sc6l : u8l;
                const uint8_t* const* dp = sc6 ? d_ptrs_sc6 : d_ptrs_u8;
                for (int w = 0; w < 20; ++w) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
                }
                constexpr int kIters = 200;
                (void) cuda_event_record(ev0, stream, err);
                for (int it = 0; it < kIters; ++it) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
                }
                (void) cuda_event_record(ev1, stream, err);
                (void) cuda_event_sync(ev1, err);
                const float ms = cuda_event_elapsed_ms(ev0, ev1) / static_cast<float>(kIters);
                const double bw_gbs = (static_cast<double>(U) * static_cast<double>(l.slot_bytes)) / (ms * 1e6);
                std::printf("  [gpu-bench U=%2u B=%u] %-24s: %.4f ms/call (%.1f GB/s)\n", U, B, label, ms, bw_gbs);
            };
            bench("u8  DownPar=4", false);
            bench("sc6 DownPar=4", true);
        }
        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        ops::set_moe_stream8_override(-1);
    }

    cuda_stream_destroy(stream);
    return true;
}

inline bool test_thp() {
    std::printf("[w2_sc6] 4. THP (MADV_HUGEPAGE) checks...\n");
    std::string err;

    // THP check
    {
        cpu_thp_set_override(1);
        PinnedArena thp_arena;
        if (!thp_arena.reserve_thp_host(8ull << 20, err)) {
            std::fprintf(stderr, "FAIL: reserve_thp_host: %s\n", err.c_str());
            cpu_thp_set_override(-1);
            return false;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(thp_arena.host_base());
        const bool aligned_2m = (addr & ((2ull << 20) - 1ull)) == 0u;
        const bool madv_ok = thp_arena.apply_cpu_thp(true);
        const bool madv_off = thp_arena.apply_cpu_thp(false);
        std::printf("  THP arena: base=0x%llx 2MiB_aligned=%d madv_huge=%d madv_nohuge=%d\n",
                    static_cast<unsigned long long>(addr), aligned_2m ? 1 : 0, madv_ok ? 1 : 0, madv_off ? 1 : 0);
        cpu_thp_set_override(-1);
        if (!aligned_2m) {
            std::fprintf(stderr, "FAIL: THP arena not 2 MiB aligned\n");
            return false;
        }
    }

    return true;
}

inline bool run_all_w2_sc6_tests() {
    if (!test_sc6_pack_unpack()) return false;
    if (!test_sc6_cpu_avx2_parity()) return false;
    if (!test_sc6_gpu_parity_and_bench()) return false;
    if (!test_thp()) return false;
    std::printf("[w2_sc6] ALL TESTS PASSED!\n");
    return true;
}

}  // namespace extensa::test_w2_sc6
