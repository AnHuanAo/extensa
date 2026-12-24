#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tests {

// 5. Shadow-View SAM (JSON-escaped, unified diff +/- strip, degree 0..3 numeric progressions)
inline void test_w2_shadow_view_sam() {
    using namespace extensa::models::qwen4_moe;

    // 5A. JSON unescape/escape round-trip
    const std::string raw_code = "std::printf(\"hello\\n\");\nreturn 0;\n";
    const std::string esc = json_escape_for_string(raw_code);
    EXTENSA_ASSERT(esc == "std::printf(\\\"hello\\\\n\\\");\\nreturn 0;\\n");
    EXTENSA_ASSERT(json_unescape_view(esc) == raw_code);

    // 5B. Unified diff strip & reapply
    const std::string diff_txt = "--- a/foo.cpp\n+++ b/foo.cpp\n@@ -1,2 +1,2 @@\n+int x = 1;\n+return x;\n";
    char active_p = '\0';
    const std::string stripped = diff_strip_prefix_view(diff_txt, &active_p);
    EXTENSA_ASSERT(active_p == '+');
    EXTENSA_ASSERT(stripped.find("\nint x = 1;\nreturn x;\n") != std::string::npos);
    EXTENSA_ASSERT(diff_reapply_prefix("a\nb\nc", '+') == "a\n+b\n+c");

    // 5C. Degree 0..3 polynomial progression predictor
    int64_t nxt = 0;
    uint32_t deg = 99u;
    const int64_t s0[] = {7, 7, 7};
    EXTENSA_ASSERT(predict_poly_progression(s0, 3u, nxt, deg) && nxt == 7 && deg == 0u);
    const int64_t s1[] = {10, 20, 30};
    EXTENSA_ASSERT(predict_poly_progression(s1, 3u, nxt, deg) && nxt == 40 && deg == 1u);
    const int64_t s1_neg[] = {5, 4};
    EXTENSA_ASSERT(predict_poly_progression(s1_neg, 2u, nxt, deg) && nxt == 3 && deg == 1u);
    const int64_t s2[] = {0, 1, 4, 9};
    EXTENSA_ASSERT(predict_poly_progression(s2, 4u, nxt, deg) && nxt == 16 && deg == 2u);
    const int64_t s3[] = {0, 1, 8, 27, 64};
    EXTENSA_ASSERT(predict_poly_progression(s3, 5u, nxt, deg) && nxt == 125 && deg == 3u);
    const int64_t s_exp[] = {1, 2, 4, 8, 16};
    EXTENSA_ASSERT(!predict_poly_progression(s_exp, 5u, nxt, deg));

    // 5D. End-to-end ShadowViewSam: JSON-escaped write_file match
    {
        ShadowViewSam sam;
        sam.extend_raw_text(
            "Here is the file:\n"
            "int compute_sum(int a, int b) {\n"
            "    std::printf(\"sum=%d\\n\", a + b);\n"
            "    return a + b;\n"
            "}\n"
            "Now call write_file:\n"
            "{\"path\":\"a.cpp\",\"content\":\"int compute_sum(int a, int b) {\\n");
        std::string cont;
        const auto prop = sam.propose_text("    std::printf(", cont, 96u);
        EXTENSA_ASSERT(prop.kind == ShadowViewSam::MatchKind::JsonEscaped);
        EXTENSA_ASSERT(cont.find("\\\"sum=%d\\\\n\\\", a + b);\\n") != std::string::npos);
    }

    // 5E. End-to-end ShadowViewSam: Unified diff +/- match
    {
        ShadowViewSam sam;
        sam.extend_raw_text(
            "Original file:\n"
            "void fast_path(float* dst, const float* src, int n) {\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        dst[i] = src[i] * 2.0f;\n"
            "    }\n"
            "}\n"
            "Unified diff:\n"
            "@@ -1,4 +1,4 @@\n"
            "+void fast_path(float* dst, const float* src, int n) {\n"
            "+    for (int i = 0; i < n;");
        std::string cont;
        const auto prop = sam.propose_text(" ++i)", cont, 96u);
        EXTENSA_ASSERT(prop.kind == ShadowViewSam::MatchKind::UnifiedDiff);
        EXTENSA_ASSERT(cont.find(" {\n+        dst[i] = src[i] * 2.0f;") != std::string::npos);
    }

    // 5F. End-to-end ShadowViewSam: Degree 1 (zero-padded), Degree 2 (quadratic), Degree 3 (cubic inline)
    {
        ShadowViewSam sam;
        sam.extend_raw_text("item_001\nitem_002\nitem_003\nitem");
        std::string cont;
        const auto p1 = sam.propose_text("_", cont, 64u);
        EXTENSA_ASSERT(p1.kind == ShadowViewSam::MatchKind::NumericProg && p1.poly_degree == 1u);
        EXTENSA_ASSERT(cont.starts_with("004\nitem_005\n"));

        sam.reset();
        sam.extend_raw_text("sq: 0\nsq: 1\nsq: 4\nsq: 9\nsq:");
        const auto p2 = sam.propose_text(" ", cont, 64u);
        EXTENSA_ASSERT(p2.kind == ShadowViewSam::MatchKind::NumericProg && p2.poly_degree == 2u);
        EXTENSA_ASSERT(cont.starts_with("16\nsq: 25\n"));

        sam.reset();
        sam.extend_raw_text("cubes = [0, 1, 8, 27, 64,");
        const auto p3 = sam.propose_text(" ", cont, 64u);
        EXTENSA_ASSERT(p3.kind == ShadowViewSam::MatchKind::NumericProg && p3.poly_degree == 3u);
        EXTENSA_ASSERT(cont.starts_with("125, 216, 343"));
    }

    // 5G. Token-level BPE boundary-exact propose_tokens check (byte-level mock tokenizer)
    {
        ShadowViewSam sam;
        auto dec = [](int32_t id) -> std::string { return std::string(1u, static_cast<char>(id)); };
        auto enc = [](std::string_view sv) -> std::vector<int32_t> {
            std::vector<int32_t> out;
            out.reserve(sv.size());
            for (char c : sv) out.push_back(static_cast<int32_t>(static_cast<unsigned char>(c)));
            return out;
        };
        const std::string hist_s = "item_01\nitem_02\nitem_03\nitem";
        const std::vector<int32_t> hist = enc(hist_s);
        int32_t out_toks[16]{};
        const auto tp = sam.propose_tokens(hist.data(), hist.size(), static_cast<int32_t>('_'),
                                           out_toks, 12u, dec, enc, -1, -1);
        EXTENSA_ASSERT(tp.kind == ShadowViewSam::MatchKind::NumericProg && tp.count >= 6u);
        std::string decoded;
        for (uint32_t i = 0u; i < tp.count; ++i) decoded.push_back(static_cast<char>(out_toks[i]));
        EXTENSA_ASSERT(decoded.starts_with("04\nitem_05"));
    }

    std::printf("[PASS] w2_shadow_view_sam (JSON unescape/escape, unified diff +/-, degree 0..3 poly, token boundary)\n");
}

inline void test_w2_router_packed_d2h_and_zero_spill() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(2ull << 20, err), err.c_str());

    constexpr uint32_t kB = 8u;
    constexpr uint32_t kE = 256u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_logits(kB * kE);
    for (float& x : h_logits) x = nd(rng);
    std::vector<int32_t> h_map(kE, -1);
    for (uint32_t e = 0u; e < kE; e += 3u) h_map[e] = static_cast<int32_t>(e / 3u);

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float), 256));
    auto* d_map = static_cast<int32_t*>(arena.alloc(h_map.size() * sizeof(int32_t), 256));
    auto* d_ids_a = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_a = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_ids_b = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_b = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_us = static_cast<const uint8_t**>(arena.alloc(256 * sizeof(const uint8_t*), 256));
    auto* d_uo = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_uc = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pt = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pw = static_cast<float*>(arena.alloc(256 * sizeof(float), 256));
    auto* d_nu = static_cast<uint32_t*>(arena.alloc(64, 256));
    auto* d_fake_cache = static_cast<const uint8_t*>(arena.alloc(256, 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_map, h_map.data(), h_map.size() * sizeof(int32_t), err));

    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_a, d_w_a, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_b, d_w_b, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/true),
                       err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<int32_t> h_ids_a(kB * 8u), h_packed_b(kB * 16u);
    std::vector<float> h_w_a(kB * 8u), h_w_b(kB * 8u);
    EXTENSA_ASSERT(cuda_copy_d2h(h_ids_a.data(), d_ids_a, h_ids_a.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_a.data(), d_w_a, h_w_a.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_packed_b.data(), d_ids_b, h_packed_b.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_b.data(), d_w_b, h_w_b.size() * sizeof(float), err));

    std::vector<float> h_packed_w(kB * 8u);
    std::memcpy(h_packed_w.data(), h_packed_b.data() + kB * 8u, kB * 8u * sizeof(float));
    for (uint32_t i = 0u; i < kB * 8u; ++i) {
        EXTENSA_ASSERT(h_packed_b[i] == h_ids_a[i]);
        EXTENSA_ASSERT(h_w_b[i] == h_w_a[i]);
        EXTENSA_ASSERT(h_packed_w[i] == h_w_a[i]);
    }
    std::printf("[PASS] w2_router_packed_d2h_and_zero_spill (bit-exact 512B packed ids+weights)\n");
}

// Wave 5A: all_vram adaptive verify width (EXTENSA_ALL_VRAM_ADAPTIVE_V) + shaping env knobs.
// Saves/restores one EXTENSA_* env var across a test scope (cross-platform via win_compat).
struct W5aEnvGuard {
    const char* key;
    bool had_old{false};
    std::string old_val;
    explicit W5aEnvGuard(const char* k, const char* v) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_old = true;
            old_val = p;
        }
        if (v != nullptr) {
            extensa::compat::set_env(k, v);
        } else {
            extensa::compat::unset_env(k);
        }
    }
    ~W5aEnvGuard() {
        if (had_old) {
            extensa::compat::set_env(key, old_val.c_str());
        } else {
            extensa::compat::unset_env(key);
        }
    }
};

inline void test_w5a_adaptive_v() {
    using namespace extensa::models::qwen4_moe;

    // ---- Mode 1: online GPU-MoE slope prior, update direction, and clamping ----
    {
        const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", "1");
        EXTENSA_ASSERT(SpecCostModel::adaptive_v_mode() == 1);

        SpecCostModel cm;
        cm.set_all_vram(true);  // projects the 0.42 ms/token prior into the exact 10-85% band
        EXTENSA_ASSERT(std::fabs(cm.gpu_var_unit_ms - 0.10f * cm.verify_fixed_ms) < 1e-5f);
        EXTENSA_ASSERT(cm.gpu_slope_obs == 0u);

        // A round costing more than the current prediction must raise the GPU-MoE slope.
        const float before = cm.gpu_var_unit_ms;
        cm.observe_round(8u, 7u, 3u, nullptr, 2.0f, 14.0f, 0.0f, /*update_acceptance=*/false);
        EXTENSA_ASSERT(cm.gpu_var_unit_ms > before);
        EXTENSA_ASSERT(cm.gpu_slope_obs == 1u);
        EXTENSA_ASSERT(cm.gpu_var_unit_ms >= 0.10f * cm.verify_fixed_ms);
        EXTENSA_ASSERT(cm.gpu_var_unit_ms <= 0.85f * cm.verify_fixed_ms);

        // A hybrid round (cpu_miss_ms > 0) must NOT touch the GPU-MoE slope (legacy path instead).
        SpecCostModel hyb;
        hyb.set_all_vram(true);
        const float hyb_slope = hyb.gpu_var_unit_ms;
        hyb.observe_round(8u, 7u, 3u, nullptr, 2.0f, 14.0f, 5.0f, false);
        EXTENSA_ASSERT(hyb.gpu_var_unit_ms == hyb_slope);
        EXTENSA_ASSERT(hyb.gpu_slope_obs == 0u);

        // Repeated over-cost rounds drive the slope up to the 0.85 * verify_fixed_ms ceiling.
        SpecCostModel hot;
        hot.set_all_vram(true);
        for (int i = 0; i < 40; ++i) {
            hot.observe_round(8u, 7u, 0u, nullptr, 2.0f, 60.0f, 0.0f, false);
            EXTENSA_ASSERT(hot.gpu_var_unit_ms <= 0.85f * hot.verify_fixed_ms + 1e-3f);
            EXTENSA_ASSERT(hot.gpu_var_unit_ms >= 0.10f * hot.verify_fixed_ms - 1e-3f);
        }
        EXTENSA_ASSERT(hot.gpu_var_unit_ms > 0.42f);
    }

    // ---- Mode 1: {3, 5, 8} bucketed ladder on low / med / high entropy ----
    {
        const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", "1");
        const float lo[7] = {0.10f, 0.08f, 0.06f, 0.05f, 0.04f, 0.03f, 0.03f};
        const float md[7] = {0.50f, 0.40f, 0.30f, 0.25f, 0.20f, 0.15f, 0.10f};
        const float hi[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};

        SpecCostModel cm;
        cm.set_all_vram(true);
        // High entropy (weak tail) collapses to the minimal V=3 window ...
        EXTENSA_ASSERT(cm.choose_verify_window(lo, 8u, 3u, false) == 3u);
        // ... moderate entropy lands on the V=5 rung ...
        EXTENSA_ASSERT(cm.choose_verify_window(md, 8u, 3u, false) == 5u);
        // ... and a sharp chain keeps the full V=8 window.
        EXTENSA_ASSERT(cm.choose_verify_window(hi, 8u, 3u, false) == 8u);
        // The ladder is capped by max_V (never exceeds it).
        EXTENSA_ASSERT(cm.choose_verify_window(hi, 5u, 3u, false) == 5u);
    }

    // ---- Mode 1 hardening: fast cold round, band projection, W>8 tile fit, ladder floor ----
    {
        const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", "1");

        // A single fast cold round (W=8 at 0.15 ms) must not drive verify_fixed_ms negative or
        // invert the slope clamp band (std::clamp lo > hi is UB); repeated fast rounds stay bounded.
        {
            SpecCostModel cm;
            cm.set_all_vram(true);
            cm.observe_round(8u, 7u, 0u, nullptr, 2.0f, 0.15f, 0.0f, false);
            EXTENSA_ASSERT(cm.verify_fixed_ms > 0.0f);
            EXTENSA_ASSERT(cm.gpu_var_unit_ms >= 0.10f * cm.verify_fixed_ms - 1e-4f);
            EXTENSA_ASSERT(cm.gpu_var_unit_ms <= 0.85f * cm.verify_fixed_ms + 1e-4f);
            for (int i = 0; i < 20; ++i) {
                cm.observe_round(8u, 7u, 0u, nullptr, 2.0f, 0.15f, 0.0f, false);
                EXTENSA_ASSERT(cm.verify_fixed_ms >= SpecCostModel::kVerifyFixedFloorMs);
                EXTENSA_ASSERT(cm.gpu_var_unit_ms >= 0.10f * cm.verify_fixed_ms - 1e-4f);
                EXTENSA_ASSERT(cm.gpu_var_unit_ms <= 0.85f * cm.verify_fixed_ms + 1e-4f);
            }
        }

        // The cold prior is projected into the exact 10-85% band on activation, so the first
        // observation can never override it from outside the band; a fast round clamps the slope
        // down to the band floor (0.10 * verify_fixed_ms), never below it.
        {
            SpecCostModel cm;
            cm.set_all_vram(true);
            EXTENSA_ASSERT(std::fabs(cm.gpu_var_unit_ms - 0.10f * cm.verify_fixed_ms) < 1e-5f);
            cm.observe_round(3u, 2u, 0u, nullptr, 2.0f, 5.0f, 0.0f, false);
            EXTENSA_ASSERT(std::fabs(cm.gpu_var_unit_ms - 0.10f * cm.verify_fixed_ms) < 1e-5f);
            EXTENSA_ASSERT(cm.verify_fixed_ms > 0.0f);
        }

        // W > 8 alt-branch rounds are fit WITH the N=8 tile term: a round whose verify_ms matches
        // verify_fixed_ms * tile_mult + slope * phi leaves both coefficients untouched. The seed
        // is in-band (projected prior), so the parity round cannot be clamped off the seed.
        {
            SpecCostModel cm;
            cm.set_all_vram(true);
            const float vf0 = cm.verify_fixed_ms;
            const float s0 = cm.gpu_var_unit_ms;
            EXTENSA_ASSERT(s0 >= 0.10f * vf0 && s0 <= 0.85f * vf0);  // in-band seed
            // W=16: n_tiles=2 -> tile_mult=1.65; phi(16) = (16^0.72 - 1) / (8^0.72 - 1).
            const float phi16 = (std::pow(16.0f, 0.72f) - 1.0f) / (std::pow(8.0f, 0.72f) - 1.0f);
            cm.observe_round(16u, 15u, 0u, nullptr, 2.0f, vf0 * 1.65f + s0 * phi16, 0.0f, false);
            EXTENSA_ASSERT(std::fabs(cm.verify_fixed_ms - vf0) < 0.01f);
            EXTENSA_ASSERT(std::fabs(cm.gpu_var_unit_ms - s0) < 0.01f);
        }

        // A sampled min_V of 4 must never skip ladder rung 3 nor return an off-ladder 4.
        {
            const float lo[7] = {0.10f, 0.08f, 0.06f, 0.05f, 0.04f, 0.03f, 0.03f};
            SpecCostModel cm;
            cm.set_all_vram(true);
            EXTENSA_ASSERT(cm.choose_verify_window(lo, 8u, 4u, false) == 3u);
            EXTENSA_ASSERT(cm.choose_verify_window(lo, 4u, 4u, false) == 3u);
            EXTENSA_ASSERT(cm.choose_verify_window(nullptr, 4u, 4u, false) == 3u);
        }
    }

    // ---- EXTENSA_ALL_VRAM_ADAPTIVE_V exact mode matching (no atoi coercion) ----
    {
        const char* bad[] = {"2x", " 1", "1 ", "01", "+1", "99999999999999999999", "-1", "3"};
        for (const char* v : bad) {
            const W5aEnvGuard g("EXTENSA_ALL_VRAM_ADAPTIVE_V", v);
            EXTENSA_ASSERT(SpecCostModel::adaptive_v_mode() == 0);
        }
        {
            const W5aEnvGuard g("EXTENSA_ALL_VRAM_ADAPTIVE_V", "2");
            EXTENSA_ASSERT(SpecCostModel::adaptive_v_mode() == 2);
        }
    }

    // ---- Mode 2: causal trim + {3, 5, 8} snapping + V==3 -> V_B==0 ----
    {
        float conf[8], conf_exp[8];
        for (int i = 0; i < 8; ++i) { conf[i] = 0.9f; conf_exp[i] = 0.9f; }
        // High confidence keeps the full window -> 8.
        EXTENSA_ASSERT(compute_causal_trim_window(conf, conf_exp, 8u, false, 0.30f, 2u) == 8u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(8u, 8u) == 8u);

        // Medium confidence: 4 surviving drafts then a dead slot -> window 5.
        for (int i = 0; i < 8; ++i) { conf[i] = 0.9f; conf_exp[i] = (i < 4) ? 0.9f : 0.1f; }
        EXTENSA_ASSERT(compute_causal_trim_window(conf, conf_exp, 8u, false, 0.30f, 2u) == 5u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(5u, 8u) == 5u);

        // Low confidence collapses to the kmin floor -> window 3.
        for (int i = 0; i < 8; ++i) { conf[i] = 0.1f; conf_exp[i] = 0.1f; }
        EXTENSA_ASSERT(compute_causal_trim_window(conf, conf_exp, 8u, false, 0.30f, 2u) == 3u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(3u, 8u) == 3u);

        // Snapping map {2,3}->3, {4,5}->5, {6,7,8}->8, capped at the largest fitting bucket.
        EXTENSA_ASSERT(quantize_all_vram_verify_width(2u, 8u) == 3u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(4u, 8u) == 5u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(6u, 8u) == 8u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(7u, 8u) == 8u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(8u, 5u) == 5u);
        // Saturated caps snap to the largest fitting bucket, never an off-ladder width:
        // cap 4 -> 3, cap 6 -> 5, cap 7 -> 5.
        EXTENSA_ASSERT(quantize_all_vram_verify_width(5u, 4u) == 3u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(8u, 4u) == 3u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(6u, 6u) == 5u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(7u, 7u) == 5u);
        EXTENSA_ASSERT(quantize_all_vram_verify_width(3u, 2u) == 2u);

        // Dead End #33: choose_stoch_alt_branch_width requires V >= 4, so V==3 forces V_B == 0 even
        // with inputs that would branch at V >= 4.
        const float sigma[8] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
        const uint32_t slot_obs[8] = {100u, 100u, 100u, 100u, 100u, 100u, 100u, 100u};
        EXTENSA_ASSERT(choose_stoch_alt_branch_width(5u, 0.95f, 0.9f, 0.30f, sigma, slot_obs, 8u, true) >= 1u);
        EXTENSA_ASSERT(choose_stoch_alt_branch_width(3u, 0.95f, 0.9f, 0.30f, sigma, slot_obs, 8u, true) == 0u);
        EXTENSA_ASSERT(choose_stoch_alt_branch_width(2u, 0.95f, 0.9f, 0.30f, sigma, slot_obs, 8u, true) == 0u);
        EXTENSA_ASSERT(choose_stoch_alt_branch_width(9u, 0.95f, 0.9f, 0.30f, sigma, slot_obs, 8u, true) == 0u);

        // EXTENSA_ALL_VRAM_TRIM_TAU override + per-mode defaults.
        {
            const W5aEnvGuard tau("EXTENSA_ALL_VRAM_TRIM_TAU", nullptr);
            EXTENSA_ASSERT(std::fabs(all_vram_trim_tau(true) - 0.22f) < 1e-5f);
            EXTENSA_ASSERT(std::fabs(all_vram_trim_tau(false) - 0.30f) < 1e-5f);
        }
        {
            const W5aEnvGuard tau("EXTENSA_ALL_VRAM_TRIM_TAU", "0.5");
            EXTENSA_ASSERT(std::fabs(all_vram_trim_tau(true) - 0.5f) < 1e-5f);
            EXTENSA_ASSERT(std::fabs(all_vram_trim_tau(false) - 0.5f) < 1e-5f);
        }
        {
            const W5aEnvGuard tau("EXTENSA_ALL_VRAM_TRIM_TAU", "-1.0");
            EXTENSA_ASSERT(std::fabs(all_vram_trim_tau(true) - 0.22f) < 1e-5f);
        }
    }

    // ---- Shaping env overrides (EXTENSA_DRAFT_TEMP_SCALE / EXTENSA_DRAFT_TOP_P) ----
    {
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TEMP_SCALE", "1.2");
            EXTENSA_ASSERT(std::fabs(draft_shaping_scale() - 1.2f) < 1e-5f);
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TEMP_SCALE", "2.0");
            EXTENSA_ASSERT(std::fabs(draft_shaping_scale() - 1.5f) < 1e-5f);  // clamped high
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TEMP_SCALE", "0.05");
            EXTENSA_ASSERT(std::fabs(draft_shaping_scale() - 0.2f) < 1e-5f);  // clamped low
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TEMP_SCALE", nullptr);
            EXTENSA_ASSERT(std::fabs(draft_shaping_scale() - 0.6f) < 1e-5f);  // default
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TOP_P", "0.5");
            EXTENSA_ASSERT(std::fabs(draft_shaping_top_p() - 0.5f) < 1e-5f);
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TOP_P", "1.5");
            EXTENSA_ASSERT(std::fabs(draft_shaping_top_p() - 1.0f) < 1e-5f);  // clamped to 1
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TOP_P", "0.0");
            EXTENSA_ASSERT(std::fabs(draft_shaping_top_p() - 0.9f) < 1e-5f);  // <= 0 falls back
        }
        {
            const W5aEnvGuard g("EXTENSA_DRAFT_TOP_P", nullptr);
            EXTENSA_ASSERT(std::fabs(draft_shaping_top_p() - 0.9f) < 1e-5f);  // default
        }
    }

    // ---- Shaping overrides are gated on all_vram: hybrid keeps historical 0.60 / 0.90 ----
    {
        const W5aEnvGuard ts("EXTENSA_DRAFT_TEMP_SCALE", "1.2");
        const W5aEnvGuard tp("EXTENSA_DRAFT_TOP_P", "0.5");
        // Hybrid: env overrides ignored, historical constants preserved bit-identically.
        EXTENSA_ASSERT(std::fabs(draft_shaping_fixed_mult(true, false) - 0.60f) < 1e-5f);
        EXTENSA_ASSERT(std::fabs(draft_shaping_eff_top_p(0.95f, true, false) - 0.90f) < 1e-5f);
        // all_vram: env overrides applied.
        EXTENSA_ASSERT(std::fabs(draft_shaping_fixed_mult(true, true) - 1.2f) < 1e-5f);
        EXTENSA_ASSERT(std::fabs(draft_shaping_eff_top_p(0.95f, true, true) - 0.5f) < 1e-5f);
        // Greedy (use_stoch=false): no shaping at all.
        EXTENSA_ASSERT(draft_shaping_fixed_mult(false, true) == 0.0f);
        EXTENSA_ASSERT(draft_shaping_eff_top_p(0.95f, false, true) == 1.0f);
    }

    // ---- 8 GB hybrid invariance: mode 1 env + !all_vram == bit-identical legacy (mode 0) ----
    {
        const float probs[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
        float leg_p3 = 0.0f, leg_p8 = 0.0f, hyb_p3 = 0.0f, hyb_p8 = 0.0f;
        uint32_t leg_v = 0u, hyb_v = 0u;
        {
            const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", nullptr);  // legacy mode 0
            SpecCostModel legacy;
            legacy.set_all_vram(false);
            for (int i = 0; i < 5; ++i) {
                legacy.observe_round(8u, 7u, 3u, nullptr, 2.0f, 13.0f + 0.5f * i, 4.0f, false);
            }
            leg_p3 = legacy.predict_step_ms(3u);
            leg_p8 = legacy.predict_step_ms(8u);
            leg_v = legacy.choose_verify_window(probs, 8u, 3u, false);
        }
        {
            const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", "1");  // mode 1 env, but hybrid
            SpecCostModel hybrid;
            hybrid.set_all_vram(false);
            for (int i = 0; i < 5; ++i) {
                hybrid.observe_round(8u, 7u, 3u, nullptr, 2.0f, 13.0f + 0.5f * i, 4.0f, false);
            }
            hyb_p3 = hybrid.predict_step_ms(3u);
            hyb_p8 = hybrid.predict_step_ms(8u);
            hyb_v = hybrid.choose_verify_window(probs, 8u, 3u, false);
        }
        EXTENSA_ASSERT(leg_p3 == hyb_p3);
        EXTENSA_ASSERT(leg_p8 == hyb_p8);
        EXTENSA_ASSERT(leg_v == hyb_v);

        // Contrast: with all_vram actually set, the adaptive slope changes the predicted cost.
        {
            const W5aEnvGuard mode("EXTENSA_ALL_VRAM_ADAPTIVE_V", "1");
            SpecCostModel active;
            active.set_all_vram(true);
            EXTENSA_ASSERT(active.predict_step_ms(8u) != leg_p8);
        }
    }

    std::printf("[PASS] w5a_adaptive_v (GPU-MoE slope update+clamp, fast-cold-round floor, band-projected "
                "prior, W>8 tile fit, {3,5,8} ladder + min-3 floor, causal trim snap, quantize cap buckets, "
                "V==3->V_B==0, exact mode matching, shaping env gating, 8 GB hybrid invariance)\n");
}

inline void run_w2_spec_tests() {
    test_w2_shadow_view_sam();
    test_w2_router_packed_d2h_and_zero_spill();
    test_w5a_adaptive_v();
    std::printf("ALL WAVE 2 SAM AND ROUTER TESTS PASSED!\n");
}

}  // namespace extensa::tests
