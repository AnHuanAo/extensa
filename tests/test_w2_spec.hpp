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

inline void run_w2_spec_tests() {
    test_w2_shadow_view_sam();
    test_w2_router_packed_d2h_and_zero_spill();
    std::printf("ALL WAVE 2 SAM AND ROUTER TESTS PASSED!\n");
}

}  // namespace extensa::tests
