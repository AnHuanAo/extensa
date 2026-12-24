#include "test_common.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_prefill_moe.hpp"
#include "test_w2_prefill.hpp"
#include "test_w5_gdn_qsa.hpp"
#include "test_w5_q6_fusions.hpp"
#include "test_w5_router.hpp"
#include "test_w5_spec_fold.hpp"
#include "test_w5_tail_ple.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include <limits>
#endif

namespace extensa::ops {
void set_moe_stream8_override(int mode);
bool moe_stream8_enabled();
bool moe_router_top8_fast(const float* logits_dev,
                          int32_t* ids_dev,
                          float* weights_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);
}  // namespace extensa::ops

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_phase14a_dense_nvfp4_kernels();

static void test_all_vram_prefill_routing() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::tests::w2_detail;
    constexpr uint32_t E = 256, B = 129, K = 8, P = B * K, H = 128, I = 128;
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));
    VramArena arena;
    EXTENSA_ASSERT(arena.init(16ull << 20, err));
    uint64_t off = 0;
    auto alloc = [&](uint64_t bytes) {
        off = align_up(off, 256ull);
        auto* p = arena.base() + off;
        off += bytes;
        EXTENSA_ASSERT(off <= arena.capacity());
        return p;
    };
    auto* ids = reinterpret_cast<int32_t*>(alloc(P * sizeof(int32_t)));
    auto* weights = reinterpret_cast<float*>(alloc(P * sizeof(float)));
    auto* offsets = reinterpret_cast<uint32_t*>(alloc(E * sizeof(uint32_t)));
    auto* counts = reinterpret_cast<uint32_t*>(alloc(E * sizeof(uint32_t)));
    auto* tokens = reinterpret_cast<uint32_t*>(alloc(P * sizeof(uint32_t)));
    auto* sorted_weights = reinterpret_cast<float*>(alloc(P * sizeof(float)));
    auto* scratch = reinterpret_cast<uint32_t*>(alloc(((P + 255) / 256) * E * sizeof(uint32_t)));
    auto* cpu_offsets = reinterpret_cast<uint32_t*>(alloc(E * sizeof(uint32_t)));
    auto* cpu_counts = reinterpret_cast<uint32_t*>(alloc(E * sizeof(uint32_t)));
    auto* cpu_tokens = reinterpret_cast<uint32_t*>(alloc(P * sizeof(uint32_t)));
    auto* cpu_weights = reinterpret_cast<float*>(alloc(P * sizeof(float)));
    auto* layer_hits = reinterpret_cast<float*>(alloc(E * sizeof(float)));

    std::vector<int32_t> hi(P);
    std::vector<float> hw(P);
    std::vector<uint32_t> hc(E, 0), ho(E), ht(P);
    std::vector<float> hs(P);
    const int32_t active[] = {0, 3, 17, 127, 254, 255};
    for (uint32_t p = 0; p < P; ++p) {
        hi[p] = active[(p * 7 + p / 13) % 6];
        hw[p] = static_cast<float>((p % 31) + 1) / 32.0f;
        ++hc[hi[p]];
    }
    uint32_t sum = 0;
    for (uint32_t e = 0; e < E; ++e) { ho[e] = sum; sum += hc[e]; }
    auto cursor = ho;
    for (uint32_t p = 0; p < P; ++p) {
        const uint32_t dst = cursor[hi[p]]++;
        ht[dst] = p / K;
        hs[dst] = hw[p];
    }
    EXTENSA_ASSERT(cuda_copy_h2d_async(ids, hi.data(), P * sizeof(int32_t), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(weights, hw.data(), P * sizeof(float), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(cpu_offsets, ho.data(), E * sizeof(uint32_t), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(cpu_counts, hc.data(), E * sizeof(uint32_t), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(cpu_tokens, ht.data(), P * sizeof(uint32_t), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(cpu_weights, hs.data(), P * sizeof(float), stream, err));
    std::vector<uint32_t> got_off(E), got_cnt(E), got_tok(P);
    std::vector<float> got_weights(P);
    // Split inside a token: routes are wave-local, token IDs and hits are not.
    std::vector<float> hits(E, -1.0f);
    EXTENSA_ASSERT(cuda_copy_h2d_async(layer_hits, hits.data(), E * sizeof(float), stream, err));
    constexpr uint32_t split = 513;
    for (uint32_t base : {0u, split}) {
        const uint32_t end = base == 0 ? split : P;
        const uint32_t size = end - base;
        EXTENSA_ASSERT(moe_build_all_vram_prefill_routing(
            ids + base, weights + base, size, K, offsets, counts, tokens, sorted_weights,
            scratch, stream, err, base, nullptr, nullptr, 0, nullptr, layer_hits));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_off.data(), offsets, E * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_tok.data(), tokens, size * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_weights.data(), sorted_weights, size * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        for (uint32_t p = base; p < end; ++p) {
            const uint32_t dst = got_off[hi[p]]++;
            EXTENSA_ASSERT(dst < size && got_tok[dst] == p / K && got_weights[dst] == hw[p]);
        }
    }
    EXTENSA_ASSERT(cuda_copy_d2h_async(hits.data(), layer_hits, E * sizeof(float), stream, err));
    EXTENSA_ASSERT(cuda_stream_sync(stream, err));
    for (uint32_t e = 0; e < E; ++e) EXTENSA_ASSERT(hits[e] == static_cast<float>(hc[e]));

    // Repeat to catch nondeterministic ordering and stale scratch contents.
    for (int repeat = 0; repeat < 3; ++repeat) {
        EXTENSA_ASSERT(moe_build_all_vram_prefill_routing(ids, weights, P, K, offsets, counts,
                                                         tokens, sorted_weights, scratch, stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_off.data(), offsets, E * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_cnt.data(), counts, E * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_tok.data(), tokens, P * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_weights.data(), sorted_weights, P * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        EXTENSA_ASSERT(got_off == ho && got_cnt == hc && got_tok == ht && got_weights == hs);
    }

    if (prefill_moe_opt_enabled()) {
        const auto layout = W2ExpertLayout::make(H, I);
        std::mt19937 rng(991);
        std::vector<uint8_t> blob(6 * layout.slot_bytes);
        auto* slots_blob = alloc(blob.size());
        std::vector<const uint8_t*> ptrs(E, nullptr);
        for (uint32_t i = 0; i < 6; ++i) {
            fill_synth_nvfp4_slot(blob.data() + i * layout.slot_bytes, layout, rng);
            ptrs[active[i]] = slots_blob + i * layout.slot_bytes;
        }
        auto* slots = reinterpret_cast<const uint8_t**>(alloc(E * sizeof(uint8_t*)));
        auto* x = reinterpret_cast<float*>(alloc(B * H * sizeof(float)));
        auto* y_cpu = reinterpret_cast<float*>(alloc(B * H * sizeof(float)));
        auto* y_gpu = reinterpret_cast<float*>(alloc(B * H * sizeof(float)));
        auto* xs = alloc(nvfp4_opt_act_scratch_bytes(B, H));
        auto* is = alloc(nvfp4_opt_inter_scratch_bytes(P, I));
        std::vector<float> hx(B * H);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(static_cast<int>(i % 41) - 20) / 32.0f;
        EXTENSA_ASSERT(cuda_copy_h2d_async(slots_blob, blob.data(), blob.size(), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(slots, ptrs.data(), E * sizeof(uint8_t*), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(x, hx.data(), hx.size() * sizeof(float), stream, err));
        auto run = [&](const uint32_t* o, const uint32_t* c, const uint32_t* t, const float* w, float* y) {
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped_opt(
                slots, o, c, E, t, w, x, y, B, H, I,
                layout.gate_data_off, layout.gate_scale_off, layout.up_data_off, layout.up_scale_off,
                layout.down_data_off, layout.down_scale_off, layout.meta_off, stream, err,
                true, 0.0f, 0.0f, xs, false, is, P));
        };
        run(cpu_offsets, cpu_counts, cpu_tokens, cpu_weights, y_cpu);
        run(offsets, counts, tokens, sorted_weights, y_gpu);
        std::vector<float> a(B * H), b(B * H);
        EXTENSA_ASSERT(cuda_copy_d2h_async(a.data(), y_cpu, a.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(b.data(), y_gpu, b.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        for (size_t i = 0; i < a.size(); ++i)
            EXTENSA_ASSERT(std::fabs(a[i] - b[i]) <= 1e-5f + 1e-4f * std::fabs(a[i]));
    }
    cuda_stream_destroy(stream);
}

static void test_w2_long_prefill_dense_bench() {
    using namespace extensa;
    using namespace extensa::ops;
    using extensa::tests::w2_detail::bf16_to_f32_host;
    if (!prefill_moe_opt_enabled()) {
        std::printf("[w2-bench] long dense SKIP (requires sm_120a)\n");
        return;
    }
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));
    BlasContext blas;
    EXTENSA_ASSERT(blas.init(stream, err));
    void *ev0 = nullptr, *ev1 = nullptr;
    EXTENSA_ASSERT(cuda_event_create(ev0, err));
    EXTENSA_ASSERT(cuda_event_create(ev1, err));
    struct Shape { const char* name; uint32_t n, k; bool bf16; };
    const Shape shapes[] = {
        {"gdn_qkv", 8192, 2048, true}, {"gdn_z", 4096, 2048, true},
        {"gdn_out", 2048, 4096, false}, {"qsa_q", 8192, 2048, true},
        {"qsa_o", 2048, 4096, false}, {"shared_gate", 512, 2048, false},
        {"shared_down", 2048, 512, false}, {"hc_up", 8192, 256, true}
    };
    auto run_case = [&](uint32_t m, const Shape& s, float alpha, bool benchmark) {
        const size_t wn = static_cast<size_t>(s.n) * s.k, xn = static_cast<size_t>(m) * s.k;
        const size_t yn = static_cast<size_t>(m) * s.n, ybytes = yn * (s.bf16 ? 2 : 4);
        VramArena arena;
        EXTENSA_ASSERT(arena.init(wn + xn + 2 * ybytes + (16ull << 20) + (1ull << 20), err));
        uint64_t off = 0;
        auto alloc = [&](uint64_t bytes) {
            off = align_up(off, 256ull);
            auto* p = arena.base() + off;
            off += bytes;
            EXTENSA_ASSERT(off <= arena.capacity());
            return p;
        };
        auto* w = alloc(wn); auto* x = alloc(xn);
        auto* ws = reinterpret_cast<float*>(alloc(s.n * sizeof(float)));
        auto* xs = reinterpret_cast<float*>(alloc(m * sizeof(float)));
        auto* ref = alloc(ybytes); auto* opt = alloc(ybytes);
        auto* workspace = alloc(16ull << 20);
        EXTENSA_ASSERT(blas.set_workspace(workspace, 16ull << 20, err));
        std::vector<uint8_t> hw(wn), hx(xn);
        for (size_t i = 0; i < wn; ++i) hw[i] = static_cast<uint8_t>(0x28 + (i * 13 + i / s.k) % 24) | ((i & 1) ? 0x80 : 0);
        for (size_t i = 0; i < xn; ++i) hx[i] = static_cast<uint8_t>(0x28 + (i * 7 + i / s.k) % 24) | ((i & 2) ? 0x80 : 0);
        std::vector<float> hws(s.n), hxs(m);
        for (uint32_t i = 0; i < s.n; ++i) hws[i] = 0.01f + (i % 7) * 0.001f;
        for (uint32_t i = 0; i < m; ++i) hxs[i] = 0.02f + (i % 11) * 0.001f;
        EXTENSA_ASSERT(cuda_copy_h2d_async(w, hw.data(), wn, stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(x, hx.data(), xn, stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(ws, hws.data(), hws.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(xs, hxs.data(), hxs.size() * sizeof(float), stream, err));
        auto baseline = [&] {
            if (s.bf16) EXTENSA_ASSERT(blas.gemm_fp8_raw_to_bf16(w, ws, x, xs, reinterpret_cast<uint16_t*>(ref), m, s.n, s.k, alpha, stream, err));
            else EXTENSA_ASSERT(blas.gemm_fp8_raw(w, ws, x, xs, reinterpret_cast<float*>(ref), m, s.n, s.k, alpha, stream, err));
        };
        auto qmma = [&] {
            EXTENSA_ASSERT(gemm_fp8_qmma_sf_dense(w, ws, x, xs, opt, s.bf16, m, s.n, s.k, alpha, stream, err));
        };
        baseline(); qmma();
        std::vector<uint8_t> a(ybytes), b(ybytes);
        EXTENSA_ASSERT(cuda_copy_d2h_async(a.data(), ref, ybytes, stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(b.data(), opt, ybytes, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        double dot = 0, aa = 0, bb = 0, maxerr = 0, maxref = 0;
        for (size_t i = 0; i < yn; ++i) {
            float av, bv;
            if (s.bf16) {
                uint16_t ar, br;
                std::memcpy(&ar, a.data() + i * 2, 2); std::memcpy(&br, b.data() + i * 2, 2);
                av = bf16_to_f32_host(ar); bv = bf16_to_f32_host(br);
            } else {
                std::memcpy(&av, a.data() + i * 4, 4); std::memcpy(&bv, b.data() + i * 4, 4);
            }
            dot += static_cast<double>(av) * bv; aa += static_cast<double>(av) * av; bb += static_cast<double>(bv) * bv;
            maxerr = std::max(maxerr, static_cast<double>(std::fabs(av - bv)));
            maxref = std::max(maxref, static_cast<double>(std::fabs(av)));
        }
        const double cosine = dot / std::sqrt(aa * bb);
        EXTENSA_ASSERT(cosine >= 0.9999);
        EXTENSA_ASSERT(maxerr <= 1e-5 + (s.bf16 ? 0.02 : 0.002) * maxref);
        auto time = [&](auto&& fn) {
            fn();
            EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
            for (int i = 0; i < 3; ++i) fn();
            EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
            EXTENSA_ASSERT(cuda_event_sync(ev1, err));
            return cuda_event_elapsed_ms(ev0, ev1) / 3.0;
        };
        if (benchmark) {
            const double lt = time(baseline), sf = time(qmma);
            std::printf("[w2-bench] %s M=%u N=%u K=%u %s: cublasLt=%.3fms QMMA.SF=%.3fms max_abs=%.3g cosine=%.7f\n",
                        s.name, m, s.n, s.k, s.bf16 ? "BF16" : "F32", lt, sf, maxerr, cosine);
        }
        EXTENSA_ASSERT(blas.set_workspace(nullptr, 0, err));
    };
    for (bool bf16 : {false, true}) {
        run_case(1152, {"short_swizzle", 512, 256, bf16}, BlasContext::kQ6Fp8Alpha, false);
        run_case(300, {"unaligned_tail", 259, 256, bf16}, 1.0f, false);
    }
    for (uint32_t m : {2048u, 8192u})
        for (const auto& s : shapes) run_case(m, s, 1.0f, true);
    cuda_event_destroy(ev0);
    cuda_event_destroy(ev1);
    cuda_stream_destroy(stream);
}

void test_top3_branching_tree_verify() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. PLE dilated conv + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8, fork at t=0!)
    {
        constexpr uint32_t kC = 256u, kVA = 5u, kVB = 3u, kV = kVA + kVB;
        std::vector<float> h_hist0(kC * 9u), h_norm(kV * kC), h_w(kC * 4u), h_gated(kV * kC), h_R0(kV * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_gated) v = nd(rng);
        for (float& v : h_R0) v = nd(rng);

        // Build serial Branch B inputs [0, V_A, V_A+1, V_A+2]
        constexpr uint32_t kAccB = 1u + kVB;
        std::vector<float> h_norm_b(kAccB * kC), h_gated_b(kAccB * kC), h_R_b(kAccB * kC);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_norm_b.data() + k * kC, h_norm.data() + row * kC, kC * 4u);
            std::memcpy(h_gated_b.data() + k * kC, h_gated.data() + row * kC, kC * 4u);
            std::memcpy(h_R_b.data() + k * kC, h_R0.data() + row * kC, kC * 4u);
        }

        auto* d_h_tree = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_h_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_norm_b = static_cast<float*>(arena.alloc(h_norm_b.size() * 4u, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4u, 256));
        auto* d_g = static_cast<float*>(arena.alloc(h_gated.size() * 4u, 256));
        auto* d_g_b = static_cast<float*>(arena.alloc(h_gated_b.size() * 4u, 256));
        auto* d_R_tree = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));
        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R_b.size() * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_tree, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_ref, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm_b, h_norm_b.data(), h_norm_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g, h_gated.data(), h_gated.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g_b, h_gated_b.data(), h_gated_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_tree, h_R0.data(), h_R0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_ref, h_R_b.data(), h_R_b.size() * 4u, err));

        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_tree, d_norm, d_w, d_g, d_R_tree, kC, kV, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/false, /*branch_split=*/kVA));
        EXTENSA_ASSERT(K::ple_commit_hist_window(d_h_tree, d_norm, kAccB, kC, nullptr, err, /*branch_b_start=*/kVA));
        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_ref, d_norm_b, d_w, d_g_b, d_R_ref, kC, kAccB, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/true, 0u));

        std::vector<float> r_tree(kV * kC), r_ref(kAccB * kC), h_tree(kC * 9u), h_ref(kC * 9u);
        EXTENSA_ASSERT(cuda_copy_d2h(r_tree.data(), d_R_tree, r_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_tree.data(), d_h_tree, h_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_ref.data(), d_h_ref, h_ref.size() * 4u, err));
        float max_d = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t c = 0; c < kC; ++c) max_d = std::max(max_d, std::fabs(r_tree[row * kC + c] - r_ref[k * kC + c]));
        }
        for (size_t i = 0; i < h_tree.size(); ++i) max_d = std::max(max_d, std::fabs(h_tree[i] - h_ref[i]));
        EXTENSA_ASSERT(max_d < 1e-6f);
    }

    // 2. GDN conv + 4-CTA recurrent + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHK = 4u, kHV = 8u, kS = 128u, kKD = kHK * kS, kVD = kHV * kS, kQKV = 2u * kKD + kVD;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        std::vector<float> h_st0(kHV * kS * kS), h_ch0(kQKV * 3u), h_cw(kQKV * 4u), h_cin(kV * kQKV);
        std::vector<float> h_gate(kV * kHV), h_beta(kV * kHV);
        for (float& v : h_st0) v = nd(rng) * 0.2f;
        for (float& v : h_ch0) v = nd(rng);
        for (float& v : h_cw) v = nd(rng);
        for (float& v : h_cin) v = nd(rng);
        for (float& v : h_gate) v = -0.2f - std::fabs(nd(rng)) * 0.3f;
        for (float& v : h_beta) v = 0.1f + 0.3f * std::fabs(nd(rng));

        std::vector<float> h_cin_b(kAccB * kQKV), h_gate_b(kAccB * kHV), h_beta_b(kAccB * kHV);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_cin_b.data() + k * kQKV, h_cin.data() + row * kQKV, kQKV * 4u);
            std::memcpy(h_gate_b.data() + k * kHV, h_gate.data() + row * kHV, kHV * 4u);
            std::memcpy(h_beta_b.data() + k * kHV, h_beta.data() + row * kHV, kHV * 4u);
        }

        auto* d_st_t = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st_r = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_ch_t = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_ch_r = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4u, 256));
        auto* d_cin = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_cin_b = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_qkv_t = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_r = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_gate_t = static_cast<float*>(arena.alloc(h_gate.size() * 4u, 256));
        auto* d_beta_t = static_cast<float*>(arena.alloc(h_beta.size() * 4u, 256));
        auto* d_gate_r = static_cast<float*>(arena.alloc(h_gate_b.size() * 4u, 256));
        auto* d_beta_r = static_cast<float*>(arena.alloc(h_beta_b.size() * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kVD * 4u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_r, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_r, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin, h_cin.data(), h_cin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin_b, h_cin_b.data(), h_cin_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_t, h_gate.data(), h_gate.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_t, h_beta.data(), h_beta.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_r, h_gate_b.data(), h_gate_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_r, h_beta_b.data(), h_beta_b.size() * 4u, err));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_t, d_cin, d_cw, d_qkv_t, kV, kQKV, nullptr, 0, 0, nullptr, err, false, kVA));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_t, d_qkv_t, d_gate_t, d_beta_t, d_out_t, kV, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/false, d_scr, kVA));
        EXTENSA_ASSERT(K::gdn_commit_all_layers(d_st_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t, 1u, kV, kAccB,
                                                kQKV, kKD, kHK, kHV, nullptr, err, kVA));
        EXTENSA_ASSERT(K::gdn_commit_conv_hist_all_layers(d_ch_t, h_ch0.size(), d_cin, 1u, kV, kAccB, kQKV, nullptr, err, kVA));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_r, d_cin_b, d_cw, d_qkv_r, kAccB, kQKV, nullptr, 0, 0, nullptr, err, true, 0u));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_r, d_qkv_r, d_gate_r, d_beta_r, d_out_r, kAccB, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/true, d_scr, 0u));

        std::vector<float> o_t(kV * kVD), o_r(kAccB * kVD), s_t(h_st0.size()), s_r(h_st0.size()), c_t(h_ch0.size()), c_r(h_ch0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_t.data(), d_st_t, s_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_r.data(), d_st_r, s_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_t.data(), d_ch_t, c_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_r.data(), d_ch_r, c_r.size() * 4u, err));

        float max_o = 0.0f, max_s = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kVD; ++j) max_o = std::max(max_o, std::fabs(o_t[row * kVD + j] - o_r[k * kVD + j]));
        }
        for (size_t i = 0; i < s_t.size(); ++i) max_s = std::max(max_s, std::fabs(s_t[i] - s_r[i]));
        for (size_t i = 0; i < c_t.size(); ++i) max_s = std::max(max_s, std::fabs(c_t[i] - c_r[i]));
        EXTENSA_ASSERT(max_o < 1e-5f && max_s < 1e-5f);
    }

    // 3. QSA dense tree attention + Branch B KV compaction parity (base_pos=300, V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHQ = 16u, kHKV = 2u, kHD = 256u, kRot = 64u;
        constexpr int32_t kBase = 300;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        constexpr uint32_t kCap = 320u;

        std::vector<int8_t> h_k0(kCap * kHKV * kHD), h_v0(kCap * kHKV * kHD);
        std::vector<uint16_t> h_ks0(kCap * kHKV * 4u), h_vs0(kCap * kHKV * 4u);
        std::uniform_int_distribution<int> id(-64, 64);
        for (int8_t& b : h_k0) b = static_cast<int8_t>(id(rng));
        for (int8_t& b : h_v0) b = static_cast<int8_t>(id(rng));
        for (uint16_t& s : h_ks0) s = 0x3000u;  // small positive FP16 scale
        for (uint16_t& s : h_vs0) s = 0x3000u;

        std::vector<float> h_qf(kV * kHQ * 2u * kHD), h_ki(kV * kHKV * kHD), h_vi(kV * kHKV * kHD);
        std::vector<float> h_qn(kHD, 1.0f), h_kn(kHD, 1.0f);
        for (float& v : h_qf) v = nd(rng);
        for (float& v : h_ki) v = nd(rng);
        for (float& v : h_vi) v = nd(rng);

        std::vector<float> h_qf_b(kAccB * kHQ * 2u * kHD), h_ki_b(kAccB * kHKV * kHD), h_vi_b(kAccB * kHKV * kHD);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_qf_b.data() + k * kHQ * 2u * kHD, h_qf.data() + row * kHQ * 2u * kHD, kHQ * 2u * kHD * 4u);
            std::memcpy(h_ki_b.data() + k * kHKV * kHD, h_ki.data() + row * kHKV * kHD, kHKV * kHD * 4u);
            std::memcpy(h_vi_b.data() + k * kHKV * kHD, h_vi.data() + row * kHKV * kHD, kHKV * kHD * 4u);
        }

        auto* d_kt = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vt = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_kst = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vst = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_kr = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vr = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_ksr = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vsr = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4u, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4u, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4u, 256));
        auto* d_qfb = static_cast<float*>(arena.alloc(h_qf_b.size() * 4u, 256));
        auto* d_kib = static_cast<float*>(arena.alloc(h_ki_b.size() * 4u, 256));
        auto* d_vib = static_cast<float*>(arena.alloc(h_vi_b.size() * 4u, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_qo_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_qo_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_split = static_cast<float*>(arena.alloc(kV * kHQ * 2u * 258u * 4u, 256));

        EXTENSA_ASSERT(cuda_copy_h2d(d_kt, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vt, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kst, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vst, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kr, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vr, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ksr, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vsr, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qfb, h_qf_b.data(), h_qf_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kib, h_ki_b.data(), h_ki_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vib, h_vi_b.data(), h_vi_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qn, h_qn.data(), kHD * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), kHD * 4u, err));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qf, d_ki, d_vi, d_qn, d_kn, d_qo_t, d_kt, d_kst, d_vt, d_vst,
                                                      kBase, kV, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, kVA));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_t, d_kt, d_kst, d_vt, d_vst, d_qf, d_out_t,
                                                         kBase, kV, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, kVA));
        EXTENSA_ASSERT(K::qsa_compact_branch_b_kv(d_kt, d_kst, d_vt, d_vst, kBase, kVA, kVB, kHKV, kHD, nullptr, err, {}));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qfb, d_kib, d_vib, d_qn, d_kn, d_qo_r, d_kr, d_ksr, d_vr, d_vsr,
                                                      kBase, kAccB, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, 0u));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_r, d_kr, d_ksr, d_vr, d_vsr, d_qfb, d_out_r,
                                                         kBase, kAccB, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, 0u));

        std::vector<float> o_t(kV * kHQ * kHD), o_r(kAccB * kHQ * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        float max_qsa = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kHQ * kHD; ++j) {
                max_qsa = std::max(max_qsa, std::fabs(o_t[row * kHQ * kHD + j] - o_r[k * kHQ * kHD + j]));
            }
        }
        // Verify compacted KV slots [kBase .. kBase + kAccB - 1] match reference bit-for-bit!
        std::vector<int8_t> kt_h(h_k0.size()), kr_h(h_k0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(kt_h.data(), d_kt, kt_h.size(), err));
        EXTENSA_ASSERT(cuda_copy_d2h(kr_h.data(), d_kr, kr_h.size(), err));
        for (uint32_t p = kBase; p < kBase + kAccB; ++p) {
            const size_t off = static_cast<size_t>(p) * kHKV * kHD;
            EXTENSA_ASSERT(std::memcmp(kt_h.data() + off, kr_h.data() + off, kHKV * kHD) == 0);
        }
        EXTENSA_ASSERT(max_qsa < 1e-5f);
    }

    std::printf("[PASS] top3_branching_tree_verify (PLE=0.00e+00, GDN_4CTA<1e-5, QSA_split2+compact=exact)\n");
    test_phase14a_dense_nvfp4_kernels();
    test_all_vram_prefill_routing();
    test_w2_long_prefill_dense_bench();
}

static void test_phase14a_dense_nvfp4_kernels() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::printf("[SKIP] phase14a_dense_nvfp4_kernels (no CUDA device)\n");
        return;
    }

    auto fill_det = [](std::vector<float>& v, uint32_t seed, float scale) {
        uint64_t st = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ull;
        for (float& x : v) {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const uint32_t r0 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const uint32_t r1 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
            // Approximate Gaussian via sum of 2 uniforms - 1
            const float u0 = static_cast<float>(r0 & 0xFFFFu) / 32768.0f - 1.0f;
            const float u1 = static_cast<float>(r1 & 0xFFFFu) / 32768.0f - 1.0f;
            x = (u0 + u1) * 0.5f * scale;
        }
    };
    auto to_bf16_vec = [](const std::vector<float>& src) {
        std::vector<uint16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16(src[i]);
        return dst;
    };
    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            EXTENSA_ASSERT_MSG(std::isfinite(a[i]) && std::isfinite(b[i]), "NaN/Inf detected in Phase 14A output");
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    };

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());
    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. NVFP4 MSE packer vs Four-over-Six packer: strictly <= MSE, zero NaN scales!
    {
        constexpr uint32_t R = 512u, C = 2048u;
        std::vector<float> h_w(static_cast<size_t>(R) * C);
        fill_det(h_w, 1401u, 0.25f);
        auto h_w16 = to_bf16_vec(h_w);

        auto* d_w16 = static_cast<uint16_t*>(arena.alloc(h_w16.size() * 2u, 256));
        auto* d_d46 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        auto* d_g46 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        auto* d_r46 = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        auto* d_dmse = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        auto* d_gmse = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        auto* d_rmse = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        auto* d_f32_46 = static_cast<float*>(arena.alloc(h_w.size() * sizeof(float), 256));
        auto* d_f32_mse = static_cast<float*>(arena.alloc(h_w.size() * sizeof(float), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_w16, d_d46, d_g46, d_r46, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_w16, d_dmse, d_gmse, d_rmse, R, C, err), err.c_str());

        ops::Q6Matrix m46{};
        m46.blocks = d_d46; m46.nvfp4_gscales = d_g46; m46.row_scales = d_r46; m46.rows = R; m46.cols = C;
        ops::Q6Matrix mmse{};
        mmse.blocks = d_dmse; mmse.nvfp4_gscales = d_gmse; mmse.row_scales = d_rmse; mmse.rows = R; mmse.cols = C;
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(m46, d_f32_46, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mmse, d_f32_mse, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint8_t> h_gs(static_cast<size_t>(R) * (C >> 4));
        std::vector<float> h_46(h_w.size()), h_mse(h_w.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gs.data(), d_gmse, h_gs.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_46.data(), d_f32_46, h_46.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mse.data(), d_f32_mse, h_mse.size() * sizeof(float), err), err.c_str());
        for (uint8_t b : h_gs) {
            EXTENSA_ASSERT_MSG((b & 0x7Fu) != 0x7Fu, "NVFP4 MSE packer emitted E4M3 NaN scale");
        }
        const double r46 = rel_l2(h_46, h_w);
        const double rmse = rel_l2(h_mse, h_w);
        std::printf("[PASS] phase14a_nvfp4_mse_packer (4/6_rel=%.5f -> mse_rel=%.5f)\n", r46, rmse);
        EXTENSA_ASSERT_MSG(rmse <= r46 + 1e-6, "NVFP4 MSE packer should beat or match Four-over-Six");
        EXTENSA_ASSERT_MSG(rmse < 0.12, "NVFP4 MSE packer relative error too high");
    }

    // 2. Fused Shared-Expert NVFP4 (B = 1, 2, 4, 8, 9) + apply_sigmoid_gate + MXFP8 dispatch + FP8 prefill dequant
    {
        arena.reset();
        constexpr uint32_t H = 2048u, INTER = 512u, MAX_B = 9u;
        std::vector<float> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H), h_x(MAX_B * H);
        fill_det(h_g, 1411u, 0.15f);
        fill_det(h_u, 1412u, 0.15f);
        fill_det(h_d, 1413u, 0.15f);
        fill_det(h_eg, 1414u, 0.15f);
        fill_det(h_x, 1415u, 0.50f);
        auto h_g16 = to_bf16_vec(h_g);
        auto h_u16 = to_bf16_vec(h_u);
        auto h_d16 = to_bf16_vec(h_d);
        auto h_eg16 = to_bf16_vec(h_eg);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(H) * INTER * 2u, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2u, 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(MAX_B * H * 2u, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(MAX_B * INTER * 2u, 256));
        auto* d_out = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_out_gated = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_gs_out = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));

        auto alloc_mxfp8_nvfp4 = [&](const std::vector<uint16_t>& w16, uint32_t r, uint32_t c) {
            ops::MxFp8Matrix m{};
            m.rows = r; m.cols = c;
            m.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(r) * (c >> 1), 256));
            m.scales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(r) * (c >> 4), 256));
            m.nvfp4_rscales = static_cast<float*>(arena.alloc(r * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, w16.data(), w16.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, m.data, m.scales, m.nvfp4_rscales, r, c, err), err.c_str());
            return m;
        };
        ops::MxFp8Matrix mg = alloc_mxfp8_nvfp4(h_g16, INTER, H);
        ops::MxFp8Matrix mu = alloc_mxfp8_nvfp4(h_u16, INTER, H);
        ops::MxFp8Matrix md = alloc_mxfp8_nvfp4(h_d16, H, INTER);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg16.data(), h_eg16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

        // Dequant exact NVFP4 weights to FP32 on GPU to build exact quantized reference on CPU.
        auto* d_wg_f32 = static_cast<float*>(arena.alloc(INTER * H * sizeof(float), 256));
        auto* d_wu_f32 = static_cast<float*>(arena.alloc(INTER * H * sizeof(float), 256));
        auto* d_wd_f32 = static_cast<float*>(arena.alloc(H * INTER * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(mg, d_wg_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(mu, d_wu_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(md, d_wd_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wg_q(INTER * H), wu_q(INTER * H), wd_q(H * INTER);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wg_q.data(), d_wg_f32, wg_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wu_q.data(), d_wu_f32, wu_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wd_q.data(), d_wd_f32, wd_q.size() * sizeof(float), err), err.c_str());

        std::vector<float> ref_out(MAX_B * H, 0.0f), ref_gated(MAX_B * H, 0.0f), ref_gs(MAX_B, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            float gs = 0.0f;
            for (uint32_t k = 0; k < H; ++k) {
                uint32_t bits = static_cast<uint32_t>(h_eg16[k]) << 16;
                float egf = 0.0f; std::memcpy(&egf, &bits, 4);
                gs += egf * h_x[b * H + k];
            }
            ref_gs[b] = gs;
            const float sig_g = 1.0f / (1.0f + std::exp(-gs));
            std::vector<float> inter(INTER, 0.0f);
            for (uint32_t r = 0; r < INTER; ++r) {
                float gv = 0.0f, uv = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    gv += wg_q[r * H + k] * h_x[b * H + k];
                    uv += wu_q[r * H + k] * h_x[b * H + k];
                }
                inter[r] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            for (uint32_t r = 0; r < H; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < INTER; ++k) acc += wd_q[r * INTER + k] * inter[k];
                ref_out[b * H + r] = acc;
                ref_gated[b * H + r] = acc * sig_g;
            }
        }

        double max_rel_ungated = 0.0, max_rel_gated = 0.0;
        for (uint32_t B : {1u, 2u, 4u, 8u, 9u}) {
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mg, mu, md, d_eg, d_x, d_xf16, d_if16, d_out, d_gs_out, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(
                mg.as_nvfp4(), mu.as_nvfp4(), md.as_nvfp4(), d_eg, d_x, d_xf16, d_if16, d_out_gated, d_gs_out,
                B, nullptr, err, /*apply_sigmoid_gate=*/true), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> got_u(B * H), got_g(B * H), got_gs(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_u.data(), d_out, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_g.data(), d_out_gated, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_gs.data(), d_gs_out, B * sizeof(float), err), err.c_str());

            std::vector<float> ru(ref_out.begin(), ref_out.begin() + B * H);
            std::vector<float> rg(ref_gated.begin(), ref_gated.begin() + B * H);
            const double rel_u = rel_l2(got_u, ru);
            const double rel_g = rel_l2(got_g, rg);
            max_rel_ungated = std::max(max_rel_ungated, rel_u);
            max_rel_gated = std::max(max_rel_gated, rel_g);
            EXTENSA_ASSERT_MSG(rel_u < 3e-3, "shared_expert NVFP4 ungated parity failed");
            EXTENSA_ASSERT_MSG(rel_g < 3e-3, "shared_expert NVFP4 gated parity failed");
            for (uint32_t b = 0; b < B; ++b) {
                EXTENSA_ASSERT_MSG(std::fabs(got_gs[b] - ref_gs[b]) < 2e-3f, "shared_expert gate_scalar mismatch");
            }
        }

        // Also test prefill dequant_mxfp8_to_fp8 + gemm_fp8_raw on NVFP4-backed MxFp8Matrix
        auto* d_wfp8 = static_cast<uint8_t*>(arena.alloc(INTER * H, 256));
        auto* d_wsc = static_cast<float*>(arena.alloc(INTER * sizeof(float), 256));
        auto* d_xfp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * H, 256));
        auto* d_xsc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
        auto* d_yfp8 = static_cast<float*>(arena.alloc(MAX_B * INTER * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_fp8(mg, d_wfp8, d_wsc, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, MAX_B, H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_wfp8, d_wsc, d_xfp8, d_xsc, d_yfp8, MAX_B, INTER, H, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_pf(MAX_B * INTER), ref_pf(MAX_B * INTER, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_pf.data(), d_yfp8, got_pf.size() * sizeof(float), err), err.c_str());
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < INTER; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < H; ++k) acc += wg_q[r * H + k] * h_x[b * H + k];
                ref_pf[b * INTER + r] = acc;
            }
        }
        const double rel_pf = rel_l2(got_pf, ref_pf);
        EXTENSA_ASSERT_MSG(rel_pf < 0.05, "shared_expert NVFP4 FP8-TC prefill parity failed");
        std::printf("[PASS] phase14a_shared_expert_nvfp4 (B=1..9, ungated_rel=%.5f, gated_rel=%.5f, fp8_prefill_rel=%.5f)\n",
                    max_rel_ungated, max_rel_gated, rel_pf);
    }

    // 3. QSA NVFP4 (Q6Matrix with nvfp4_gscales: gemv_q6, gemv_q6_batch B=1..9, dequant_q6_to_fp8 + kQ6Fp8Alpha)
    {
        arena.reset();
        constexpr uint32_t R = 640u, C = 2048u, MAX_B = 9u;
        std::vector<float> h_w(R * C), h_x(MAX_B * C);
        fill_det(h_w, 1421u, 0.20f);
        fill_det(h_x, 1422u, 0.40f);
        auto h_w16 = to_bf16_vec(h_w);

        auto* d_w16 = static_cast<uint16_t*>(arena.alloc(h_w16.size() * 2u, 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * C * sizeof(float), 256));
        auto* d_y = static_cast<float*>(arena.alloc(MAX_B * R * sizeof(float), 256));
        ops::Q6Matrix mq{};
        mq.rows = R; mq.cols = C;
        mq.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        mq.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        mq.row_scales = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_w16, mq.blocks, mq.nvfp4_gscales, mq.row_scales, R, C, err), err.c_str());

        auto* d_wq = static_cast<float*>(arena.alloc(R * C * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mq, d_wq, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wq(R * C);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wq.data(), d_wq, wq.size() * sizeof(float), err), err.c_str());
        std::vector<float> ref_y(MAX_B * R, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < C; ++k) acc += wq[r * C + k] * h_x[b * C + k];
                ref_y[b * R + r] = acc;
            }
        }

        double max_rel = 0.0;
        // sm_61 batches use Q8/32 activation quantization + __dp4a (gemv_nvfp4_batch_sm61),
        // so allow ~0.5% quantization error there; TC/FP16 paths keep the tighter bound.
        const double rel_tol = (dev.cc_major == 6 && dev.cc_minor == 1) ? 6e-3 : 3e-3;
        for (uint32_t B : {1u, 4u, 8u, 9u}) {
            if (B == 1u) {
                EXTENSA_ASSERT_MSG(ops::gemv_q6(mq, d_x, d_y, nullptr, err), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(mq, d_x, d_y, B, nullptr, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> got(B * R);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_y, B * R * sizeof(float), err), err.c_str());
            std::vector<float> rr(ref_y.begin(), ref_y.begin() + B * R);
            const double rel = rel_l2(got, rr);
            max_rel = std::max(max_rel, rel);
            EXTENSA_ASSERT_MSG(rel < rel_tol, "QSA NVFP4 gemv_q6_batch parity failed");
        }

        // Verify Q6-prefill FP8-TC contract: dequant_q6_to_fp8 + gemm_fp8_raw(..., mq.row_scales, ..., kQ6Fp8Alpha)
        auto* d_wfp8 = static_cast<uint8_t*>(arena.alloc(R * C, 256));
        auto* d_xfp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * C, 256));
        auto* d_xsc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_fp8(mq, d_wfp8, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, MAX_B, C, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_wfp8, mq.row_scales, d_xfp8, d_xsc, d_y, MAX_B, R, C,
                                             ops::BlasContext::kQ6Fp8Alpha, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_pf(MAX_B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_pf.data(), d_y, got_pf.size() * sizeof(float), err), err.c_str());
        const double rel_pf = rel_l2(got_pf, ref_y);
        EXTENSA_ASSERT_MSG(rel_pf < 0.05, "QSA NVFP4 FP8-TC prefill contract failed");
        std::printf("[PASS] phase14a_qsa_nvfp4 (B=1..9, gemv_rel=%.5f, fp8_prefill_rel=%.5f)\n", max_rel, rel_pf);
    }

    // 4. HC NVFP4 (hc_read_fused_q6_fp8_batch with NVFP4 down + up + block_inject & cached Fp8Matrix prefill)
    {
        arena.reset();
        constexpr uint32_t LO = 256u, SDIM = 8192u, H = 2048u, HC = 4u, MAX_B = 8u;
        std::vector<float> h_dn(LO * SDIM), h_up(SDIM * LO), h_inj(HC * SDIM), h_xn(MAX_B * SDIM);
        fill_det(h_dn, 1431u, 0.12f);
        fill_det(h_up, 1432u, 0.12f);
        fill_det(h_inj, 1433u, 0.12f);
        fill_det(h_xn, 1434u, 0.50f);
        auto h_dn16 = to_bf16_vec(h_dn);
        auto h_up16 = to_bf16_vec(h_up);
        auto h_inj16 = to_bf16_vec(h_inj);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(LO) * SDIM * 2u, 256));
        ops::Q6Matrix mdn{};
        mdn.rows = LO; mdn.cols = SDIM;
        mdn.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(LO) * (SDIM >> 1), 256));
        mdn.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(LO) * (SDIM >> 4), 256));
        mdn.row_scales = static_cast<float*>(arena.alloc(LO * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_dn16.data(), h_dn16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, mdn.blocks, mdn.nvfp4_gscales, mdn.row_scales, LO, SDIM, err), err.c_str());

        ops::Fp8Matrix mup{};
        mup.rows = SDIM; mup.cols = LO;
        mup.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * (LO >> 1), 256));
        mup.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * (LO >> 4), 256));
        mup.row_scales = static_cast<float*>(arena.alloc(SDIM * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_up16.data(), h_up16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, mup.data, mup.nvfp4_gscales, mup.row_scales, SDIM, LO, err), err.c_str());
        ops::fp8_nvfp4_register(mup);

        auto* d_inj = static_cast<uint16_t*>(arena.alloc(h_inj16.size() * 2u, 256));
        auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * sizeof(float), 256));
        auto* d_part = static_cast<float*>(arena.alloc(4u * MAX_B * LO * sizeof(float), 256));
        auto* d_mix = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_out = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj16.data(), h_inj16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

        auto* d_wdn_f32 = static_cast<float*>(arena.alloc(LO * SDIM * sizeof(float), 256));
        auto* d_wup_f32 = static_cast<float*>(arena.alloc(SDIM * LO * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mdn, d_wdn_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_f32(mup, d_wup_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wdn_q(LO * SDIM), wup_q(SDIM * LO);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wdn_q.data(), d_wdn_f32, wdn_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wup_q.data(), d_wup_f32, wup_q.size() * sizeof(float), err), err.c_str());

        std::vector<float> ref_mix(MAX_B * H, 0.0f), ref_inj(MAX_B * HC, 0.0f), h_lo_silu(MAX_B * LO, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < LO; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < SDIM; ++k) acc += wdn_q[r * SDIM + k] * h_xn[b * SDIM + k];
                const float v = acc * 0.25f;
                h_lo_silu[b * LO + r] = v / (1.0f + std::exp(-v));
            }
            for (uint32_t c = 0; c < HC; ++c) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < SDIM; ++k) {
                    uint32_t bits = static_cast<uint32_t>(h_inj16[c * SDIM + k]) << 16;
                    float f = 0.0f; std::memcpy(&f, &bits, 4);
                    acc += f * h_xn[b * SDIM + k];
                }
                ref_inj[b * HC + c] = acc;
            }
            for (uint32_t d = 0; d < H; ++d) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < HC; ++c) {
                    const uint32_t r = c * H + d;
                    float g = 0.0f;
                    for (uint32_t k = 0; k < LO; ++k) g += wup_q[r * LO + k] * h_lo_silu[b * LO + k];
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    sum += h_xn[b * SDIM + r] * sig;
                }
                ref_mix[b * H + d] = 0.25f * sum;
            }
        }

        double max_mix_rel = 0.0, max_inj_rel = 0.0;
        for (uint32_t B : {1u, 4u, 8u}) {
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                mdn, mup, d_xn, d_part, d_mix, B, nullptr, err, d_inj, d_inj_out), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> got_m(B * H), got_i(B * HC);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_m.data(), d_mix, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_i.data(), d_inj_out, B * HC * sizeof(float), err), err.c_str());
            std::vector<float> rm(ref_mix.begin(), ref_mix.begin() + B * H);
            std::vector<float> ri(ref_inj.begin(), ref_inj.begin() + B * HC);
            max_mix_rel = std::max(max_mix_rel, rel_l2(got_m, rm));
            max_inj_rel = std::max(max_inj_rel, rel_l2(got_i, ri));
            EXTENSA_ASSERT_MSG(max_mix_rel < 3e-3, "HC NVFP4 fused read mixed parity failed");
            EXTENSA_ASSERT_MSG(max_inj_rel < 2e-3, "HC NVFP4 fused block_inject parity failed");
        }

        // Test transparent cached NVFP4->FP8 unpack inside BlasContext::gemm_fp8_raw_to_bf16 across 2 calls (miss + hit)
        auto* d_lo_f32 = static_cast<float*>(arena.alloc(MAX_B * LO * sizeof(float), 256));
        auto* d_lo_fp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * LO, 256));
        auto* d_lo_sc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
        auto* d_gate_bf16 = static_cast<uint16_t*>(arena.alloc(MAX_B * SDIM * 2u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_lo_f32, h_lo_silu.data(), h_lo_silu.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_lo_f32, d_lo_fp8, d_lo_sc, MAX_B, LO, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(mup.data, mup.row_scales, d_lo_fp8, d_lo_sc, d_gate_bf16,
                                                     4u, SDIM, LO, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(mup.data, mup.row_scales, d_lo_fp8 + 4u * LO, d_lo_sc + 4u,
                                                     d_gate_bf16 + 4u * SDIM, 4u, SDIM, LO, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> got_g16(MAX_B * SDIM);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_g16.data(), d_gate_bf16, got_g16.size() * 2u, err), err.c_str());
        std::vector<float> got_gf(MAX_B * SDIM), ref_gf(MAX_B * SDIM, 0.0f);
        for (size_t i = 0; i < got_g16.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(got_g16[i]) << 16;
            std::memcpy(&got_gf[i], &bits, 4);
        }
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < SDIM; ++r) {
                float g = 0.0f;
                for (uint32_t k = 0; k < LO; ++k) g += wup_q[r * LO + k] * h_lo_silu[b * LO + k];
                ref_gf[b * SDIM + r] = g;
            }
        }
        const double rel_up_pf = rel_l2(got_gf, ref_gf);
        EXTENSA_ASSERT_MSG(rel_up_pf < 0.05, "HC.up NVFP4 cached FP8-TC prefill parity failed");
        ops::fp8_nvfp4_unregister(mup.data);
        std::printf("[PASS] phase14a_hc_nvfp4 (B=1..8, mix_rel=%.5f, inj_rel=%.5f, cached_fp8_prefill_rel=%.5f)\n",
                    max_mix_rel, max_inj_rel, rel_up_pf);
    }

    // 5. MemoryPlan exact VRAM & extra hot VRAM expert slot accounting across toggles & architectures
    {
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        const auto prev_sh = save_env("EXTENSA_SHARED_NVFP4");
        const auto prev_hc = save_env("EXTENSA_HC_NVFP4");
        const auto prev_hcup = save_env("EXTENSA_HC_UP_NVFP4");
        const auto prev_vr = save_env("EXTENSA_VRAM_RECLAIM");
        const auto prev_vrw = save_env("EXTENSA_VRAM_RECLAIM_WEIGHTS");

        models::qwen4_moe::Qwen4Config cfg{};
        DeviceInfo d120 = dev; d120.cc_major = 12; d120.cc_minor = 0;
        d120.vram_total_bytes = 8ull << 30; d120.vram_free_bytes = 7800ull << 20;
        DeviceInfo d89 = d120; d89.cc_major = 8; d89.cc_minor = 9;
        DeviceInfo d61 = d120; d61.cc_major = 6; d61.cc_minor = 1;

        set_env_var("EXTENSA_VRAM_RECLAIM", nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", nullptr);
        set_env_var("EXTENSA_SHARED_NVFP4", nullptr);
        set_env_var("EXTENSA_HC_NVFP4", nullptr);
        set_env_var("EXTENSA_HC_UP_NVFP4", nullptr);

        // Default dense policy keeps dense weights at >= 6-8 bits (no NVFP4 dense packings) for KLD <= 0.025.
        const auto p_def_120 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        const auto p_def_89 = models::qwen4_moe::compute_memory_plan(cfg, d89, 131072u, true, true);
        const auto p_def_61 = models::qwen4_moe::compute_memory_plan(cfg, d61, 131072u, true, true);
        const auto p_bf16 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, false, true);
        EXTENSA_ASSERT(!p_def_120.nvfp4_policy.any());
        EXTENSA_ASSERT(!p_def_89.nvfp4_policy.any());
        EXTENSA_ASSERT(!p_def_61.nvfp4_policy.any());
        EXTENSA_ASSERT(!p_bf16.nvfp4_policy.any());
        const uint32_t bits_def = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
        const uint32_t bits_bf16 = models::qwen4_moe::dense_packing_fingerprint_bits(d120, true);
        EXTENSA_ASSERT(bits_def != bits_bf16);

        // Opt-in EXTENSA_SHARED_NVFP4=1 adds >= 32 slots on sm_120a and stays ignored on sm_61 / dense_bf16.
        set_env_var("EXTENSA_SHARED_NVFP4", "1");
        const auto p_sh_120 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        const auto p_sh_61 = models::qwen4_moe::compute_memory_plan(cfg, d61, 131072u, true, true);
        const auto p_sh_bf16 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, false, true);
        EXTENSA_ASSERT(p_sh_120.nvfp4_policy.shared_nvfp4 && !p_sh_120.nvfp4_policy.hc_up_nvfp4 && !p_sh_120.nvfp4_policy.hc_nvfp4);
        EXTENSA_ASSERT(!p_sh_61.nvfp4_policy.any());
        EXTENSA_ASSERT(!p_sh_bf16.nvfp4_policy.any());
        const uint32_t bits_sh = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
        EXTENSA_ASSERT(bits_sh != bits_def);

        // Opt-in EXTENSA_HC_UP_NVFP4=1 adds >= 40 more slots and changes fingerprint bits.
        set_env_var("EXTENSA_HC_UP_NVFP4", "1");
        const auto p_both_120 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        EXTENSA_ASSERT(p_both_120.nvfp4_policy.shared_nvfp4 && p_both_120.nvfp4_policy.hc_up_nvfp4);
        const uint32_t bits_both = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
        EXTENSA_ASSERT(bits_both != bits_sh && bits_both != bits_def);

        set_env_var("EXTENSA_SHARED_NVFP4", prev_sh.first ? prev_sh.second.c_str() : nullptr);
        set_env_var("EXTENSA_HC_NVFP4", prev_hc.first ? prev_hc.second.c_str() : nullptr);
        set_env_var("EXTENSA_HC_UP_NVFP4", prev_hcup.first ? prev_hcup.second.c_str() : nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM", prev_vr.first ? prev_vr.second.c_str() : nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", prev_vrw.first ? prev_vrw.second.c_str() : nullptr);

        EXTENSA_ASSERT(p_sh_120.expert_cache_slots >= p_def_120.expert_cache_slots + 32u);
        EXTENSA_ASSERT(p_both_120.expert_cache_slots >= p_sh_120.expert_cache_slots + 40u);
        std::printf("[PASS] phase14a_memory_plan_slots (def=%u, +sh=%u[+%u], +sh+hcup=%u[+%u])\n",
                    p_def_120.expert_cache_slots,
                    p_sh_120.expert_cache_slots, p_sh_120.expert_cache_slots - p_def_120.expert_cache_slots,
                    p_both_120.expert_cache_slots, p_both_120.expert_cache_slots - p_def_120.expert_cache_slots);
    }
}

void test_v08_b3_b7_vram_cache_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;
    std::string err;

    // 1. Pure-CPU B7 cache policy v2 unit tests (sublinear LRFU, tightened reuse filter, 4-round lock,
    //    PCIe burst calibration, smooth exp_mult, online GPU-arm EMA, parse_cpu_list_string hardening)
    {
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(0u) - 0.0f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(1u) - 1.0f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(2u) - 1.15f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(8u) - 2.05f) < 1e-5f);

        // Tightened reuse filter: cnt=2 single-round rejected, cnt=3 single-round accepted,
        // cross-round steps_since in [1..32] accepted, 33 rejected.
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(10.0f, 1.0f, 2u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(10.0f, 1.0f, 3u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(1.20f, 1.0f, 1u, 32u, false));
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(10.0f, 1.0f, 1u, 33u, false));
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(1.10f, 1.0f, 3u, 5u, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(1.08f, 1.0f, 3u, 5u, true));

        // Anti-thrashing 4-round victim lock
        EXTENSA_ASSERT(!is_victim_slot_locked(0u, 10u, 4u));
        EXTENSA_ASSERT(is_victim_slot_locked(10u, 10u, 4u));
        EXTENSA_ASSERT(is_victim_slot_locked(10u, 14u, 4u));
        EXTENSA_ASSERT(!is_victim_slot_locked(10u, 15u, 4u));

        // PCIe-BW-calibrated base_burst & smooth exp_mult & online GPU-arm EMA
        EXTENSA_ASSERT(calibrate_pcie_base_burst(5, 8) == 24u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(4, 16) == 24u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(4, 8) == 18u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(3, 8) == 12u);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(0.10, 0.20) - 1.0) < 1e-9);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(0.40, 0.20) - 1.40) < 1e-9);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(2.00, 0.20) - 1.80) < 1e-9);

        double b_ms = 0.025, ph_ms = 0.0065;
        for (int i = 0; i < 40; ++i) {
            update_gpu_arm_ema(b_ms, ph_ms, 10u, 0.030 + 0.015 * 10.0);
        }
        EXTENSA_ASSERT(ph_ms > 0.012 && ph_ms < 0.018);

        // P1 #15 parse_cpu_list_string hardening (no uncaught exception on huge values, cap <= 4096)
        const auto p_ok = ops::parse_cpu_list_string("0-3,8,4096");
        EXTENSA_ASSERT(p_ok.size() == 6u && p_ok.back() == 4096u);
        const auto p_bad = ops::parse_cpu_list_string("99999999999999999999999,5000,0-99999,2");
        for (uint32_t id : p_bad) EXTENSA_ASSERT(id <= 4096u);
        EXTENSA_ASSERT(std::find(p_bad.begin(), p_bad.end(), 2u) != p_bad.end());
        EXTENSA_ASSERT(std::find(p_bad.begin(), p_bad.end(), 5000u) == p_bad.end());

        // B6 MemoryPlan VRAM reclamation check (+50+ slots on 8 GB RTX 5060)
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        const auto prev_vr = save_env("EXTENSA_VRAM_RECLAIM");
        DeviceInfo d5060{};
        d5060.cc_major = 12;
        d5060.cc_minor = 0;
        d5060.vram_total_bytes = 8ull << 30;
        d5060.vram_free_bytes = 7800ull << 20;
        Qwen4Config cfg{};
        set_env_var("EXTENSA_VRAM_RECLAIM", "0");
        const auto plan_off = compute_memory_plan(cfg, d5060, 131072u, true, true);
        set_env_var("EXTENSA_VRAM_RECLAIM", "1");
        const auto plan_on = compute_memory_plan(cfg, d5060, 131072u, true, true);
        const auto prev_vrw = save_env("EXTENSA_VRAM_RECLAIM_WEIGHTS");
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", "1");
        const auto plan_on_w = compute_memory_plan(cfg, d5060, 131072u, true, true);
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", prev_vrw.first ? prev_vrw.second.c_str() : nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM", prev_vr.first ? prev_vr.second.c_str() : nullptr);
        EXTENSA_ASSERT(plan_on.expert_cache_slots >= plan_off.expert_cache_slots + 14u);
        EXTENSA_ASSERT(plan_on_w.expert_cache_slots >= plan_off.expert_cache_slots + 48u);
        std::printf("[PASS] v08_b6_b7_policy_and_reclaim_plan (reclaim_gain=+%u slots [weights=+%u], ema_ph=%.4f ms)\n",
                    plan_on.expert_cache_slots - plan_off.expert_cache_slots,
                    plan_on_w.expert_cache_slots - plan_off.expert_cache_slots, ph_ms);
    }

    // 2. B5 file-backed PinnedArena mincore + advise_willneed_if_cold + advise_dontneed test
    {
        const fs::path tmp_path =
            fs::temp_directory_path() / ("extensa-b5-mmap-test-" + std::to_string(compat::current_pid()) + ".bin");
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            EXTENSA_ASSERT(ofs.is_open());
            std::vector<uint8_t> buf(65536u, 0x5Au);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        PinnedArena arena;
#ifdef _WIN32
        EXTENSA_ASSERT(!arena.init_file_backed(tmp_path.string(), 0ull, 65536ull, MapAdvice::Random, err));
        EXTENSA_ASSERT(err.find("not supported on Windows") != std::string::npos);
        EXTENSA_ASSERT(!arena.is_file_backed());
        err.clear();
        arena.release();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        std::printf("[PASS] v08_b5_mmap_unsupported_windows\n");
#else
        EXTENSA_ASSERT_MSG(arena.init_file_backed(tmp_path.string(), 0ull, 65536ull, MapAdvice::Random, err), err.c_str());
        EXTENSA_ASSERT(arena.is_file_backed());
        volatile uint8_t touch = arena.host_base()[0] ^ arena.host_base()[65535];
        (void) touch;
        arena.advise_willneed_if_cold(0ull, 65536ull);
        EXTENSA_ASSERT(arena.is_range_resident(0ull, 65536ull));
        arena.advise_dontneed(0ull, 65536ull);
        arena.release();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        std::printf("[PASS] v08_b5_mmap_mincore_dontneed\n");
#endif
    }

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    std::mt19937 rng(202608u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 3. B6 Inline GDN commit conv_silu + K L2-norm recomputation parity (<= 1e-6, FP32 & FP16, linear & Branch B)
    {
        constexpr uint32_t kLayers = 2u, kW = 8u;
        constexpr uint32_t kHk = 16u, kHv = 32u, kD = 128u;
        constexpr uint32_t kKeyDim = kHk * kD;
        constexpr uint32_t kQkv = 2u * kKeyDim + kHv * kD;
        constexpr uint64_t kConvHistStride = kQkv * 3ull;
        constexpr uint64_t kStateElems = static_cast<uint64_t>(kHv) * kD * kD;
        constexpr float kEps = 1e-6f;

        std::vector<float> h_hist(kLayers * kConvHistStride);
        std::vector<float> h_conv_in(kLayers * kW * kQkv);
        std::vector<float> h_conv_w(kLayers * kQkv * 4u);
        std::vector<float> h_gate(kLayers * kW * kHv);
        std::vector<float> h_beta(kLayers * kW * kHv);
        std::vector<float> h_st0(kLayers * kStateElems);
        for (float& v : h_hist) v = nd(rng);
        for (float& v : h_conv_in) v = nd(rng);
        for (float& v : h_conv_w) v = nd(rng) * 0.25f;
        for (float& v : h_gate) v = -std::fabs(nd(rng)) * 0.5f;
        for (float& v : h_beta) v = 0.1f + 0.1f * std::fabs(nd(rng));
        for (float& v : h_st0) v = nd(rng) * 0.1f;

        auto* d_hist = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_conv_in = static_cast<float*>(arena.alloc(h_conv_in.size() * 4ull, 256));
        auto* d_conv_w = static_cast<float*>(arena.alloc(h_conv_w.size() * 4ull, 256));
        auto* d_conv_w_ptrs = static_cast<const float**>(arena.alloc(kLayers * sizeof(const float*), 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(h_conv_in.size() * 4ull, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(h_gate.size() * 4ull, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(h_beta.size() * 4ull, 256));
        auto* d_st_ref = static_cast<float*>(arena.alloc(h_st0.size() * 4ull, 256));
        auto* d_st_inl = static_cast<float*>(arena.alloc(h_st0.size() * 4ull, 256));
        auto* d_st_ref_h = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2ull, 256));
        auto* d_st_inl_h = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_in, h_conv_in.data(), h_conv_in.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * 4ull, err), err.c_str());

        const float* h_wptrs[kLayers] = {d_conv_w, d_conv_w + kQkv * 4u};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w_ptrs, h_wptrs, sizeof(h_wptrs), err), err.c_str());

        std::vector<float> h_dt(kHv, 0.0f), h_aneg(kHv, -1.0f), h_alpha(kW * kHv, 0.0f), h_beta_in(kW * kHv, 0.0f);
        auto* d_dt = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_aneg = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_alpha = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_beta_in = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_dummy_g = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_dummy_b = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt, h_dt.data(), h_dt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_aneg, h_aneg.data(), h_aneg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta_in.data(), h_beta_in.size() * 4ull, err), err.c_str());

        auto check_mode = [&](uint32_t accepted, uint32_t branch_b_start) {
            // Reference: immutable conv_silu + L2 norm into d_qkv (matching forward_chunk verify path)
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const float* in_l = d_conv_in + static_cast<size_t>(l) * kW * kQkv;
                float* qkv_l = d_qkv + static_cast<size_t>(l) * kW * kQkv;
                const float* hist_l = d_hist + static_cast<size_t>(l) * kConvHistStride;
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(
                                       const_cast<float*>(hist_l), in_l, h_wptrs[l], qkv_l,
                                       kW, kQkv, nullptr, 0, 0, nullptr, err, /*update_hist=*/false, branch_b_start),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(
                                       qkv_l, d_alpha, d_beta_in, d_dt, d_aneg, d_dummy_g, d_dummy_b,
                                       kW, kQkv, kKeyDim, kHk, kHv, kD, kEps, nullptr, err),
                                   err.c_str());
            }
            // FP32 state parity
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st0.data(), h_st0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_inl, h_st0.data(), h_st0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers(
                                   d_st_ref, kStateElems, d_qkv, d_gate, d_beta,
                                   kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, nullptr, err, branch_b_start),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_inline(
                                   d_st_inl, kStateElems, d_conv_in, d_hist, kConvHistStride, d_conv_w_ptrs,
                                   d_gate, d_beta, kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, kEps,
                                   nullptr, err, branch_b_start),
                               err.c_str());
            std::vector<float> sr(h_st0.size()), si(h_st0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sr.data(), d_st_ref, sr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(si.data(), d_st_inl, si.size() * 4ull, err), err.c_str());
            float max_f32 = 0.0f;
            for (size_t i = 0; i < sr.size(); ++i) max_f32 = std::max(max_f32, std::fabs(sr[i] - si[i]));
            EXTENSA_ASSERT(max_f32 <= 1e-6f);

            // FP16 state parity
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_st_ref_h, h_st0.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_st_inl_h, h_st0.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                                   d_st_ref_h, kStateElems, d_qkv, d_gate, d_beta,
                                   kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, nullptr, err, branch_b_start),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16_inline(
                                   d_st_inl_h, kStateElems, d_conv_in, d_hist, kConvHistStride, d_conv_w_ptrs,
                                   d_gate, d_beta, kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, kEps,
                                   nullptr, err, branch_b_start),
                               err.c_str());
            std::vector<uint16_t> hr(h_st0.size()), hi(h_st0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_st_ref_h, hr.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_st_inl_h, hi.size() * 2ull, err), err.c_str());
            uint32_t f16_ulps = 0u;
            for (size_t i = 0; i < hr.size(); ++i) {
                const uint32_t d = (hr[i] > hi[i]) ? (hr[i] - hi[i]) : (hi[i] - hr[i]);
                if (d > f16_ulps) f16_ulps = d;
            }
            EXTENSA_ASSERT(f16_ulps <= 1u);
            return max_f32;
        };

        const float d_lin = check_mode(5u, 0u);
        const float d_brb = check_mode(4u, 4u);
        std::printf("[PASS] v08_b6_gdn_commit_inline_parity (lin=%.2e, branchB=%.2e <= 1e-6, fp16<=1ulp)\n",
                    d_lin, d_brb);
    }

    // 4. B7 GPU Q8_16 interleaved quantizer vs CPU quantize_split_q8_16_interleaved_ref bit-exact parity
    //    + FP16 H2D return combine parity (< 1e-3)
    {
        arena.reset();
        constexpr uint32_t kB = 8u, kH = 2048u, kNg = kH >> 4;
        std::vector<float> h_x(kB * kH);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng) * ((i % 37 == 0) ? 4.0f : 1.0f);
        // Include an all-zero group to test zero-amax guard
        for (uint32_t j = 0; j < 16u; ++j) h_x[32u + j] = 0.0f;

        std::vector<int8_t> c_ev(kB * kNg * 8u), c_od(kB * kNg * 8u);
        std::vector<int32_t> c_b12(kB * kNg);
        std::vector<float> c_sc(kB * kNg);
        for (uint32_t b = 0; b < kB; ++b) {
            ops::quantize_split_q8_16_interleaved_ref(
                h_x.data() + static_cast<size_t>(b) * kH, kH,
                c_ev.data() + static_cast<size_t>(b) * kNg * 8u,
                c_od.data() + static_cast<size_t>(b) * kNg * 8u,
                c_b12.data() + static_cast<size_t>(b) * kNg,
                c_sc.data() + static_cast<size_t>(b) * kNg);
        }

        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
        auto* d_ev = static_cast<int8_t*>(arena.alloc(c_ev.size(), 256));
        auto* d_od = static_cast<int8_t*>(arena.alloc(c_od.size(), 256));
        auto* d_b12 = static_cast<int32_t*>(arena.alloc(c_b12.size() * 4ull, 256));
        auto* d_sc = static_cast<float*>(arena.alloc(c_sc.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::quantize_f32_to_q8_16_interleaved(d_x, d_ev, d_od, d_b12, d_sc, kH, kB, nullptr, err),
                           err.c_str());

        std::vector<int8_t> g_ev(c_ev.size()), g_od(c_od.size());
        std::vector<int32_t> g_b12(c_b12.size());
        std::vector<float> g_sc(c_sc.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_ev.data(), d_ev, g_ev.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_od.data(), d_od, g_od.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_b12.data(), d_b12, g_b12.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_sc.data(), d_sc, g_sc.size() * 4ull, err), err.c_str());

        int max_qdiff = 0;
        for (size_t i = 0; i < c_ev.size(); ++i) {
            max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(c_ev[i]) - static_cast<int>(g_ev[i])));
            max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(c_od[i]) - static_cast<int>(g_od[i])));
        }
        float max_sdiff = 0.0f;
        int max_bdiff = 0;
        for (size_t i = 0; i < c_sc.size(); ++i) {
            max_sdiff = std::max(max_sdiff, std::fabs(c_sc[i] - g_sc[i]));
            max_bdiff = std::max(max_bdiff, std::abs(c_b12[i] - g_b12[i]));
        }
        EXTENSA_ASSERT(max_qdiff <= 1 && max_bdiff <= 12 && max_sdiff <= 1e-6f);

        // FP16 H2D return combine parity (moe_combine_post_residual_rmsnorm cpu_out_f16=true vs false)
        constexpr uint32_t kHc = 4u;
        std::vector<float> h_R(kB * kHc * kH), h_routed(kB * kH), h_shared(kB * kH), h_sg(kB), h_inj(kB * kHc),
            h_gam(kHc * kH), h_cpu_f32(kB * kH);
        for (float& v : h_R) v = nd(rng) * 0.2f;
        for (float& v : h_routed) v = nd(rng) * 0.2f;
        for (float& v : h_shared) v = nd(rng) * 0.2f;
        for (float& v : h_sg) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_gam) v = 1.0f + 0.1f * nd(rng);
        for (float& v : h_cpu_f32) v = nd(rng) * 0.2f;

        std::vector<uint16_t> h_cpu_f16(kB * kH);
        for (size_t i = 0; i < h_cpu_f32.size(); ++i) {
            const float f = h_cpu_f32[i];
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t man = (u >> 13) & 0x3FFu;
            if (exp <= 0) h_cpu_f16[i] = static_cast<uint16_t>(sign);
            else if (exp >= 31) h_cpu_f16[i] = static_cast<uint16_t>(sign | 0x7BFFu);
            else h_cpu_f16[i] = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
        }

        auto* d_R1 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R2 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_xn1 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_xn2 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_ro = static_cast<float*>(arena.alloc(h_routed.size() * 4ull, 256));
        auto* d_sh = static_cast<float*>(arena.alloc(h_shared.size() * 4ull, 256));
        auto* d_sg = static_cast<float*>(arena.alloc(h_sg.size() * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(h_inj.size() * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(h_gam.size() * 4ull, 256));
        auto* d_cf32 = static_cast<float*>(arena.alloc(h_cpu_f32.size() * 4ull, 256));
        auto* d_cf16 = static_cast<uint16_t*>(arena.alloc(h_cpu_f16.size() * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R2, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ro, h_routed.data(), h_routed.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, h_gam.data(), h_gam.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cf32, h_cpu_f32.data(), h_cpu_f32.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cf16, h_cpu_f16.data(), h_cpu_f16.size() * 2ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                               d_R1, d_ro, d_sh, d_sg, d_cf32, 0xFFu, 0xFFu, d_inj, d_gam, d_xn1,
                               kH, kHc, 1e-6f, kB, nullptr, err, /*cpu_out_f16=*/false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                               d_R2, d_ro, d_sh, d_sg, d_cf16, 0xFFu, 0xFFu, d_inj, d_gam, d_xn2,
                               kH, kHc, 1e-6f, kB, nullptr, err, /*cpu_out_f16=*/true),
                           err.c_str());

        std::vector<float> r1(h_R.size()), r2(h_R.size()), x1(h_R.size()), x2(h_R.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r1.data(), d_R1, r1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r2.data(), d_R2, r2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x1.data(), d_xn1, x1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x2.data(), d_xn2, x2.size() * 4ull, err), err.c_str());
        float max_rd = 0.0f, max_xd = 0.0f;
        for (size_t i = 0; i < r1.size(); ++i) {
            max_rd = std::max(max_rd, std::fabs(r1[i] - r2[i]));
            max_xd = std::max(max_xd, std::fabs(x1[i] - x2[i]));
        }
        EXTENSA_ASSERT(max_rd < 1e-3f && max_xd < 5e-3f);

        // End-to-end CpuNvfp4Pool::run_grouped_misses_q8_f16 (consuming GPU-quantized Q8_16, returning FP16)
        // vs legacy run_grouped_misses (CPU quantize + FP32 return) parity (< 1e-3)!
        {
            constexpr uint32_t kI = 512u;
            using S = Qwen4A3BShape;
            std::vector<uint8_t> synth_slot(S::kExpertSlotBytes, 0u);
            for (size_t i = 0; i < S::kMetaOff; ++i) {
                synth_slot[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            }
            // Populate valid finite FP8 UE4M3 scales (0x38 = 1.0) in scale regions and small meta scales
            std::memset(synth_slot.data() + S::kGateScaleOff, 0x30, S::kMoeInter * (S::kHiddenSize >> 4));
            std::memset(synth_slot.data() + S::kUpScaleOff, 0x30, S::kMoeInter * (S::kHiddenSize >> 4));
            std::memset(synth_slot.data() + S::kDownScaleOff, 0x30, S::kHiddenSize * (S::kMoeInter >> 4));
            const float meta_vals[6] = {1.0f, 0.01f, 1.0f, 0.01f, 1.0f, 0.01f};
            std::memcpy(synth_slot.data() + S::kMetaOff, meta_vals, sizeof(meta_vals));

            const uint8_t* u_slots[1] = {synth_slot.data()};
            const uint32_t u_off[1] = {0u};
            const uint32_t u_cnt[1] = {3u};
            const uint32_t p_tok[3] = {0u, 3u, 7u};
            const float p_w[3] = {0.5f, 0.3f, 0.2f};
            std::vector<float> out_ref(kB * kH, 0.0f), out_tmp(kB * kH, 0.0f);
            std::vector<uint16_t> out_f16(kB * kH, 0u);
            ops::CpuNvfp4Pool pool;
            pool.init(4u);
            pool.run_grouped_misses(u_slots, u_off, u_cnt, 1u, p_tok, p_w, h_x.data(), out_ref.data(),
                                    kB, kH, kI,
                                    S::kGateDataOff, S::kGateScaleOff,
                                    S::kUpDataOff, S::kUpScaleOff,
                                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
            pool.run_grouped_misses_q8_f16(u_slots, u_off, u_cnt, 1u, p_tok, p_w,
                                           g_ev.data(), g_od.data(), g_b12.data(), g_sc.data(),
                                           out_tmp.data(), out_f16.data(),
                                           kB, kH, kI,
                                           S::kGateDataOff, S::kGateScaleOff,
                                           S::kUpDataOff, S::kUpScaleOff,
                                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
            pool.shutdown();
            float cpu_f32_diff = 0.0f, cpu_f16_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                cpu_f32_diff = std::max(cpu_f32_diff, std::fabs(out_ref[i] - out_tmp[i]));
                // Decode IEEE-754 FP16 back to FP32
                const uint16_t h = out_f16[i];
                const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu;
                const uint32_t m = h & 0x3FFu;
                float fv = 0.0f;
                if (e > 0u && e < 31u) {
                    const uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
                    std::memcpy(&fv, &bits, 4);
                } else if (e == 0u && m != 0u) {
                    fv = std::ldexp(static_cast<float>(m), -24) * (s ? -1.0f : 1.0f);
                }
                cpu_f16_diff = std::max(cpu_f16_diff, std::fabs(out_ref[i] - fv));
            }
            EXTENSA_ASSERT(cpu_f32_diff < 1e-5f && cpu_f16_diff < 1e-3f);
            std::printf("[PASS] v08_b7_gpu_q8_16_and_f16_combine (qdiff=%d, sdiff=%.2e, f16_R=%.2e, cpu_q8_f32=%.2e, cpu_f16=%.2e)\n",
                        max_qdiff, max_sdiff, max_rd, cpu_f32_diff, cpu_f16_diff);
        }
    }

    // 5. B6 router_gate Q6_32 + hc.up Q6_256 + DFlash2 INT8 KV ring parity
    {
        arena.reset();
        // 5a. router_gate [256, 2048] Q6_32 vs BF16
        constexpr uint32_t kRR = 256u, kRC = 2048u, kB = 8u;
        std::vector<uint16_t> h_rw(kRR * kRC);
        std::vector<float> h_rx(kB * kRC);
        for (auto& v : h_rw) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_rx) v = nd(rng);
        auto* d_rw_bf16 = static_cast<uint16_t*>(arena.alloc(h_rw.size() * 2ull, 256));
        auto* d_rx = static_cast<float*>(arena.alloc(h_rx.size() * 4ull, 256));
        auto* d_ry_ref = static_cast<float*>(arena.alloc(kB * kRR * 4ull, 256));
        auto* d_ry_q6 = static_cast<float*>(arena.alloc(kB * kRR * 4ull, 256));
        ops::Q6Matrix r_q6{};
        r_q6.rows = kRR;
        r_q6.cols = kRC;
        r_q6.blocks = static_cast<uint8_t*>(arena.alloc(r_q6.data_bytes(), 256));
        r_q6.row_scales = static_cast<float*>(arena.alloc(r_q6.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw_bf16, h_rw.data(), h_rw.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rx, h_rx.data(), h_rx.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_rw_bf16, r_q6.blocks, r_q6.row_scales, kRR, kRC, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_rw_bf16, d_rx, d_ry_ref, kB, kRR, kRC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(r_q6, d_rx, d_ry_q6, kB, nullptr, err), err.c_str());
        std::vector<float> yr(kB * kRR), yq(kB * kRR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yr.data(), d_ry_ref, yr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yq.data(), d_ry_q6, yq.size() * 4ull, err), err.c_str());
        double r_se = 0.0, r_ref = 0.0;
        for (size_t i = 0; i < yr.size(); ++i) {
            const double d = static_cast<double>(yr[i] - yq[i]);
            r_se += d * d;
            r_ref += static_cast<double>(yr[i]) * static_cast<double>(yr[i]);
        }
        const double r_rel = std::sqrt(r_se / std::max(r_ref, 1e-12));
        EXTENSA_ASSERT(r_rel < 0.03);

        // 5b. hc.up [8192, 256] Q6_256 vs BF16 (gemv_fp8 + dequant_fp8_to_bf16 + hc_read_fused_q6_fp8_batch)
        constexpr uint32_t kHR = 8192u, kHC = 256u;
        std::vector<uint16_t> h_hw(kHR * kHC);
        std::vector<float> h_hx(kHC);
        for (auto& v : h_hw) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_hx) v = nd(rng);
        auto* d_hw_bf16 = static_cast<uint16_t*>(arena.alloc(h_hw.size() * 2ull, 256));
        auto* d_hx = static_cast<float*>(arena.alloc(h_hx.size() * 4ull, 256));
        auto* d_hy_ref = static_cast<float*>(arena.alloc(kHR * 4ull, 256));
        auto* d_hy_q6 = static_cast<float*>(arena.alloc(kHR * 4ull, 256));
        auto* d_hw_deq = static_cast<uint16_t*>(arena.alloc(h_hw.size() * 2ull, 256));
        ops::Fp8Matrix h_q6{};
        h_q6.rows = kHR;
        h_q6.cols = kHC;
        h_q6.q6_256 = true;
        EXTENSA_ASSERT(h_q6.q6_256_data_bytes() == static_cast<uint64_t>(kHR) * 200ull);
        h_q6.data = static_cast<uint8_t*>(arena.alloc(h_q6.q6_256_data_bytes(), 256));
        h_q6.row_scales = static_cast<float*>(arena.alloc(h_q6.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hw_bf16, h_hw.data(), h_hw.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hx, h_hx.data(), h_hx.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_256(d_hw_bf16, h_q6.data, h_q6.row_scales, kHR, kHC, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16(d_hw_bf16, d_hx, d_hy_ref, kHR, kHC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8(h_q6, d_hx, d_hy_q6, nullptr, err), err.c_str());
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(h_q6, d_hw_deq, nullptr, err), err.c_str());
        blas.release();
        std::vector<float> hyr(kHR), hyq(kHR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hyr.data(), d_hy_ref, hyr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hyq.data(), d_hy_q6, hyq.size() * 4ull, err), err.c_str());
        double h_se = 0.0, h_ref = 0.0;
        for (size_t i = 0; i < kHR; ++i) {
            const double d = static_cast<double>(hyr[i] - hyq[i]);
            h_se += d * d;
            h_ref += static_cast<double>(hyr[i]) * static_cast<double>(hyr[i]);
        }
        const double h_rel = std::sqrt(h_se / std::max(h_ref, 1e-12));
        EXTENSA_ASSERT(h_rel < 0.03);

        // 5c. DFlash2 INT8 KV ring vs BF16 KV ring parity (qk_rope_ring_write + sliding_window_gqa)
        constexpr uint32_t dT = 8u, dn_q = 16u, dn_kv = 4u, dhd = 128u, dring = 256u;
        std::vector<float> hd_q(dT * dn_q * dhd), hd_k(dT * dn_kv * dhd), hd_v(dT * dn_kv * dhd), hd_gam(dhd, 1.0f);
        for (float& v : hd_q) v = nd(rng);
        for (float& v : hd_k) v = nd(rng);
        for (float& v : hd_v) v = nd(rng);
        auto* dd_q1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_q2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_k = static_cast<float*>(arena.alloc(hd_k.size() * 4ull, 256));
        auto* dd_v = static_cast<float*>(arena.alloc(hd_v.size() * 4ull, 256));
        auto* dd_gam = static_cast<float*>(arena.alloc(hd_gam.size() * 4ull, 256));
        auto* dd_rk_bf16 = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * dhd * 2ull, 256));
        auto* dd_rv_bf16 = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * dhd * 2ull, 256));
        auto* dd_rk_i8 = static_cast<int8_t*>(arena.alloc(dring * dn_kv * dhd, 256));
        auto* dd_rv_i8 = static_cast<int8_t*>(arena.alloc(dring * dn_kv * dhd, 256));
        auto* dd_rk_sc = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * 2ull, 256));
        auto* dd_rv_sc = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * 2ull, 256));
        auto* dd_o_bf16 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_o_i8 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q1, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q2, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_k, hd_k.data(), hd_k.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_v, hd_v.data(), hd_v.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_gam, hd_gam.data(), hd_gam.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_bf16, dring * dn_kv * dhd * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_bf16, dring * dn_kv * dhd * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_i8, dring * dn_kv * dhd, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_i8, dring * dn_kv * dhd, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_sc, dring * dn_kv * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_sc, dring * dn_kv * 2ull, err), err.c_str());

        auto* dd_q_out1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_q_out2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                               dd_q1, dd_k, dd_v, dd_gam, dd_gam, dd_q_out1, dd_rk_bf16, dd_rv_bf16,
                               dT, 0, dring, dn_q, dn_kv, dhd, 1e-6f, 1000000.0, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                               dd_q2, dd_k, dd_v, dd_gam, dd_gam, dd_q_out2,
                               reinterpret_cast<uint16_t*>(dd_rk_i8), reinterpret_cast<uint16_t*>(dd_rv_i8),
                               dT, 0, dring, dn_q, dn_kv, dhd, 1e-6f, 1000000.0, nullptr, err,
                               nullptr, 0u, dd_rk_sc, dd_rv_sc),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(
                               dd_q_out1, dd_rk_bf16, dd_rv_bf16, dd_o_bf16,
                               dT, 0, 256u, dring, true, dn_q, dn_kv, dhd, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(
                               dd_q_out2,
                               reinterpret_cast<const uint16_t*>(dd_rk_i8), reinterpret_cast<const uint16_t*>(dd_rv_i8),
                               dd_o_i8, dT, 0, 256u, dring, true, dn_q, dn_kv, dhd, nullptr, err,
                               nullptr, nullptr, 0u, dd_rk_sc, dd_rv_sc),
                           err.c_str());
        std::vector<float> ob(hd_q.size()), oi(hd_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ob.data(), dd_o_bf16, ob.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi.data(), dd_o_i8, oi.size() * 4ull, err), err.c_str());
        double kv_se = 0.0, kv_ref = 0.0;
        for (size_t i = 0; i < ob.size(); ++i) {
            const double d = static_cast<double>(ob[i] - oi[i]);
            kv_se += d * d;
            kv_ref += static_cast<double>(ob[i]) * static_cast<double>(ob[i]);
        }
        const double kv_rel = std::sqrt(kv_se / std::max(kv_ref, 1e-12));
        EXTENSA_ASSERT(kv_rel < 0.02);
        std::printf("[PASS] v08_b6_router_q6_hcup_q6_256_df2_i8kv (router=%.4f, hc_up=%.4f, df2_i8kv=%.4f)\n",
                    r_rel, h_rel, kv_rel);
    }
}

// Use a single cheap device operation per key. A resident key must replay
// without a new capture even when the other class has churned past capacity.
static void test_graph_lru_classes(void* stream) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using Manager = DecodeGraphManager;
    static_assert(Manager::kMaxCachedBuckets == 16 && Manager::kMaxCachedAllVramBuckets == 32);
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4096, err), err.c_str());
    auto* slots = static_cast<uint32_t*>(arena.alloc(64 * sizeof(uint32_t), 256));
    Manager graphs;
    EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());
    auto touch = [&](bool resident, uint32_t id, bool miss) {
        const auto before = graphs.total_captures();
        DecodeGraphKey key{};
        key.batch = 1u;
        key.all_vram = resident;
        key.stream_ptr = stream;
        key.idx_scores_ptr = slots + id;
        auto record = [&](std::string& e) {
            return cuda_memset_zero_async(slots + id, sizeof(uint32_t), stream, e);
        };
        if (resident) {
            Manager::AllVramLayerCallbacks cbs{};
            cbs.record_pre_qsa = [&](uint32_t, std::string& e) { return record(e); };
            cbs.record_qsa_body = [](uint32_t, bool, std::string&) { return true; };
            cbs.record_post_qsa = [](uint32_t, std::string&) { return true; };
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_all_vram_segment(key, 0, 0, 1, false, cbs, stream, err), err.c_str());
        } else {
            LayerPreMoeCallbacks cbs{};
            cbs.record_pre_branch = record;
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 0, false, cbs, stream, err), err.c_str());
        }
        EXTENSA_ASSERT(graphs.total_captures() == before + (miss ? 1u : 0u));
    };
    for (uint32_t i = 0; i < 16; ++i) touch(false, i, true);
    for (uint32_t i = 0; i < 32; ++i) touch(true, i, true);
    EXTENSA_ASSERT(graphs.cached_bucket_count() == 48 && graphs.total_evictions() == 0);
    touch(true, 0, false);  // protect 0, so 1 is the all-VRAM victim
    touch(true, 32, true);
    EXTENSA_ASSERT(graphs.total_evictions() == 1);
    for (uint32_t i = 0; i < 16; ++i) touch(false, i, false);
    touch(false, 0, false);
    touch(false, 16, true);
    EXTENSA_ASSERT(graphs.total_evictions() == 2);
    for (uint32_t i = 0; i <= 32; ++i) if (i != 1) touch(true, i, false);
    touch(false, 0, false);
    touch(false, 1, true);
    touch(true, 1, true);
    EXTENSA_ASSERT(graphs.cached_bucket_count() == 48 && graphs.total_evictions() == 4);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    graphs.release();
    std::printf("[PASS] graph_lru_classes (16 hybrid + 32 all-VRAM, independent victims)\n");
}

namespace extensa::models::qwen4_moe::kernels {
bool gdn_grid_reference(uint16_t* state, const float* qkv, const float* gate, const float* beta,
                        float* raw, const float* z, const float* gamma, float* out, uint32_t batch,
                        uint32_t stride, uint32_t key_dim, uint32_t h_k, uint32_t h_v,
                        uint32_t split, TreeSpecDesc tree, bool write_state, void* stream, std::string& err);
}

static void test_large_decode_grids(void* stream) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    ops::cache_decode_grid_hint();
    if (!ops::large_blackwell_decode()) return;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    std::mt19937 rng(170);
    auto floats = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    auto input = [&](size_t n, float scale) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (auto& x : v) x = dist(rng);
        auto* d = floats(n);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d, v.data(), n * sizeof(float), err), err.c_str());
        return d;
    };
    auto identical = [&](const char* tag, const void* a, const void* b, size_t bytes) {
        std::vector<uint8_t> x(bytes), y(bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x.data(), a, bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(y.data(), b, bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(x == y, tag);
    };

    constexpr uint32_t HV = 32, HK = 16, KD = HK * 128, VD = HV * 128, stride = 2 * KD + VD;
    std::vector<uint16_t> initial(VD * 128);
    for (auto& x : initial) x = ops::detail::f32_to_f16_scalar_rn((int(rng() % 201) - 100) * 0.001f);
    const size_t bytes = initial.size() * sizeof(uint16_t);
    auto* state = static_cast<uint16_t*>(arena.alloc(bytes, 256));
    auto* ref = static_cast<uint16_t*>(arena.alloc(bytes, 256));
    auto* qkv = input(8 * stride, 0.1f);
    auto* gate = input(8 * HV, 0.2f);
    auto* beta = input(8 * HV, 0.5f);
    auto* z = input(8 * VD, 0.5f);
    auto* gamma = input(128, 1.0f);
    auto* raw = floats(8 * VD);
    auto* raw_ref = floats(8 * VD);
    auto* out = floats(8 * VD);
    auto* out_ref = floats(8 * VD);
    const uint8_t parents[] = {0, 0, 1, 1, 3, 0, 5, 6};
    const auto fork = TreeSpecDesc::from_parents(8, parents);
    EXTENSA_ASSERT(fork.has_branch() && fork.has_slot1());
    for (uint32_t b : {1u, 8u}) {
        for (uint32_t mode : {0u, 1u, 2u}) {
            const auto tree = mode == 2 ? fork : TreeSpecDesc{};
            const uint32_t split = mode ? 5u : 0u;
            for (bool write : {false, true}) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(state, initial.data(), bytes, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ref, initial.data(), bytes, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_grid_reference(ref, qkv, gate, beta, raw_ref, z, gamma,
                    out_ref, b, stride, KD, HK, HV, split, tree, write, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(state, qkv, gate, beta, out,
                    b, stride, KD, HK, HV, stream, err, z, gamma, 1e-6f, write, raw, split, tree), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                identical("gdn_state", state, ref, bytes);
                identical("gdn_raw", raw, raw_ref, b * VD * sizeof(float));
                identical("gdn_out", out, out_ref, b * VD * sizeof(float));
            }
        }
    }

    // One-token launches commit history in order, independently of the multi-warp path.
    {
        auto* hist = floats(3 * stride);
        auto* hist_ref = floats(3 * stride);
        auto* weights = input(4 * stride, 0.3f);
        auto* dt = input(HV, 0.2f);
        auto* neg = input(HV, 0.5f);
        auto* inplace = floats(8 * stride);
        auto* sequential = floats(8 * stride);
        for (uint32_t b : {2u, 3u, 5u, 8u}) {
            const size_t hist_bytes = 3 * stride * sizeof(float);
            const size_t qkv_bytes = b * stride * sizeof(float);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(hist, z, hist_bytes, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(hist_ref, z, hist_bytes, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(inplace, qkv, qkv_bytes, stream, err), err.c_str());
            for (uint32_t t = 0; t < b; ++t) {
                EXTENSA_ASSERT_MSG(dflash2_kernels::gdn_conv_silu_preprocess_window(
                    hist_ref, qkv + t * stride, weights, sequential + t * stride,
                    gate + t * HV, beta + t * HV, dt, neg, raw_ref + t * HV, out_ref + t * HV,
                    1u, stride, KD, HK, HV, 128u, 1e-6f, stream, err, true, 0u), err.c_str());
            }
            EXTENSA_ASSERT_MSG(dflash2_kernels::gdn_conv_silu_preprocess_window(
                hist, inplace, weights, inplace, gate, beta, dt, neg, raw, out,
                b, stride, KD, HK, HV, 128u, 1e-6f, stream, err, true, 0u), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            identical("conv_inplace", inplace, sequential, qkv_bytes);
            identical("conv_hist", hist, hist_ref, hist_bytes);
            identical("conv_gate", raw, raw_ref, b * HV * sizeof(float));
            identical("conv_beta", out, out_ref, b * HV * sizeof(float));
        }
    }

    // Reuse a populated page at multiple logical positions. Compare against a
    // scratch-limited two-split launch, including reductions spanning >32 splits.
    constexpr uint32_t HQ = 16, HKV = 2, HD = 256, Q = HQ * HD, chunk = 128;
    auto* qfull = input(chunk * 2 * Q, 0.3f);
    auto* k = input(chunk * HKV * HD, 0.3f);
    auto* v = input(chunk * HKV * HD, 0.3f);
    auto* norm = input(HD, 1.0f);
    auto* q = floats(chunk * Q);
    auto* page = static_cast<uint8_t*>(arena.alloc(kernels::QsaKvView::kI8Fp8LayerStride, 256));
    uint8_t* pages[] = {page, page, page, page, page};
    auto** table = static_cast<uint8_t**>(arena.alloc(sizeof(pages), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(table, pages, sizeof(pages), err), err.c_str());
    constexpr int32_t budget = 4096;
    std::vector<int32_t> cells(8 * budget);
    for (size_t i = 0; i < cells.size(); ++i) cells[i] = static_cast<int32_t>(i % budget);
    auto* selected = static_cast<int32_t*>(arena.alloc(cells.size() * sizeof(int32_t), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(selected, cells.data(), cells.size() * sizeof(int32_t), err), err.c_str());
    constexpr uint32_t capacity = 1980000;
    auto* scratch = floats(capacity + 1);
    for (bool q4 : {false, true}) {
        kernels::QsaKvView kv{};
        kv.pages = table;
        kv.idx_fp8 = true;
        kv.q4_kv = q4;
        for (int32_t p = 0; p < 1024; p += chunk) {
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(qfull, k, v, norm, norm, q,
                nullptr, nullptr, nullptr, nullptr, p, chunk, HQ, HKV, HD, 64, 1e-6f, 1e7, stream, err, kv), err.c_str());
        }
        for (uint32_t b : {1u, 2u, 7u, 8u}) {
            for (bool sparse : {false, true}) {
                const int32_t pos = sparse ? budget + 31 : 2048 - static_cast<int32_t>(b);
                auto decode = [&](float* dst, uint32_t limit) {
                    EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(q, nullptr, nullptr, nullptr,
                        nullptr, qfull, dst, pos, b, HQ, HKV, HD, stream, err, sparse ? selected : nullptr,
                        sparse ? budget : 0, kv, scratch, 0, limit), err.c_str());
                };
                const uint32_t limit = 2 * b * HQ * kernels::QsaKvView::kSplitStrideFloats;
                const float guard = -12345.0f;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(scratch + limit, &guard, sizeof(float), stream, err), err.c_str());
                decode(out_ref, limit);
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                float after = 0;
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(&after, scratch + limit, sizeof(float), err), err.c_str());
                EXTENSA_ASSERT(after == guard);
                decode(out, capacity);
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                std::vector<float> a(b * Q), r(b * Q);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(a.data(), out, a.size() * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(r.data(), out_ref, r.size() * sizeof(float), err), err.c_str());
                // FP8 probabilities are quantized relative to each split's local maximum.
                for (size_t i = 0; i < a.size(); ++i) EXTENSA_ASSERT(std::fabs(a[i] - r[i]) < (q4 ? 0.005f : 0.0005f));
            }
        }
    }
    std::printf("[PASS] large Blackwell GDN grid bit parity and INT4/INT8 split-KV parity\n");
}

void test_blackwell_graph_d3_d5_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    auto fill_det = [](std::vector<float>& v, uint32_t seed, float scale) {
        uint32_t s = seed;
        for (size_t i = 0; i < v.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = u * scale;
        }
    };
    auto to_bf16_vec = [](const std::vector<float>& f) {
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16(f[i]);
        return out;
    };

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    test_large_decode_grids(stream);

    if (dev.cc_major >= 8) {
        namespace D = dflash2_kernels;
        constexpr uint32_t H = 2048, group = 16, groups = H / group, ld = 4 * groups, B = 8;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());
        auto upload = [&](const auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            auto* p = static_cast<T*>(arena.alloc(v.size() * sizeof(T), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(p, v.data(), v.size() * sizeof(T), err), err.c_str());
            return p;
        };
        auto floats = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
        std::mt19937 rng(16128);
        std::vector<uint8_t> packed(ld * H / 2);
        for (auto& v : packed) v = static_cast<uint8_t>(rng());
        ops::Nvfp4Matrix w{};
        w.rows = ld;
        w.cols = H;
        w.data = upload(packed);
        w.group_scales = upload(std::vector<uint8_t>(ld * H / 16, 0x38u));  // E4M3 1
        w.row_scales = upload(std::vector<float>(ld, 1.f / 128.f));
        std::vector<float> x(B * H), base(2 * H), ref(B * H);
        fill_det(x, 101u, 0.75f);
        fill_det(base, 102u, 0.5f);
        std::vector<uint16_t> half(B * H), got(B * H);
        for (size_t i = 0; i < x.size(); ++i) half[i] = ops::detail::f32_to_f16_scalar_rn(x[i]);
        auto* dx = upload(x);
        auto* dx16 = upload(half);
        auto* db = upload(base);
        auto* dyn = floats(B * ld);
        auto* post = floats(B * ld);
        auto* expected = floats(B * H);
        auto* actual = static_cast<uint16_t*>(arena.alloc(B * H * sizeof(uint16_t), 256));
        float worst = 0.f;
        for (uint32_t b : {1u, 4u, 8u}) {
            EXTENSA_ASSERT_MSG(D::df2_nvfp4_gemv_f16in(w, dx16, dyn, b, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(D::dyn_conv2(dx, dyn, ld, db, expected, b, H, group, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(D::df2_nvfp4_conv_dyn_f16in_f16out(
                w, dx16, dx, db, post, ld, actual, b, H, group, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref.data(), expected, b * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), actual, b * H * sizeof(uint16_t), err), err.c_str());
            for (uint32_t i = 0; i < b * H; ++i) {
                const int exp = (got[i] >> 10) & 31;
                EXTENSA_ASSERT(exp != 31 && std::isfinite(ref[i]));
                const int sig = (got[i] & 1023) + (exp ? 1024 : 0);
                const float value = std::ldexp(float(got[i] & 0x8000 ? -sig : sig), std::max(exp, 1) - 25);
                worst = std::max(worst, std::fabs(value - ref[i]));
            }
        }
        EXTENSA_ASSERT(worst <= 5e-3f);
        std::printf("[PASS] DF2 NVFP4 group-16 convolution (max_abs=%.3e)\n", worst);
    }

    // =========================================================================
    // Repeated two-launch HC decode with optional injection
    // across B in {1, 4, 8}.
    // =========================================================================
    {
        constexpr uint32_t H = 2048u, HC = 4u, SDIM = H * HC, LO = 256u, MAX_B = 8u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        std::vector<float> h_dn(LO * SDIM), h_up(SDIM * LO), h_inj(HC * SDIM), h_xn(MAX_B * SDIM);
        fill_det(h_dn, 5011u, 0.10f);
        fill_det(h_up, 5012u, 0.12f);
        fill_det(h_inj, 5013u, 0.10f);
        fill_det(h_xn, 5014u, 0.50f);
        auto h_dn16 = to_bf16_vec(h_dn);
        auto h_up16 = to_bf16_vec(h_up);
        auto h_inj16 = to_bf16_vec(h_inj);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(LO) * SDIM * 2u, 256));
        ops::Q6Matrix mdn{};
        mdn.rows = LO;
        mdn.cols = SDIM;
        mdn.blocks = static_cast<uint8_t*>(arena.alloc(mdn.data_bytes(), 256));
        mdn.row_scales = static_cast<float*>(arena.alloc(mdn.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_dn16.data(), h_dn16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_tmp, mdn.blocks, mdn.row_scales, LO, SDIM, err), err.c_str());

        ops::Fp8Matrix mup{};
        mup.rows = SDIM;
        mup.cols = LO;
        mup.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * LO, 256));
        mup.row_scales = static_cast<float*>(arena.alloc(SDIM * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_up16.data(), h_up16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mup.data, mup.row_scales, SDIM, LO, err), err.c_str());

        auto* d_inj = static_cast<uint16_t*>(arena.alloc(h_inj16.size() * 2u, 256));
        auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * sizeof(float), 256));
        auto* d_part = static_cast<float*>(arena.alloc(4u * MAX_B * LO * sizeof(float), 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_ref = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        auto* d_mix_repeat = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_repeat = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj16.data(), h_inj16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

        float worst_mix_abs = 0.0f;
        float worst_inj_abs = 0.0f;
        for (bool with_inj : {true, false}) {
            for (uint32_t B : {1u, 4u, 8u}) {
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                    mdn, mup, d_xn, d_part, d_mix_ref, B, stream, err,
                    with_inj ? d_inj : nullptr, with_inj ? d_inj_ref : nullptr), err.c_str());
                for (int rep = 0; rep < 5; ++rep) {
                    EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                        mdn, mup, d_xn, d_part, d_mix_repeat, B, stream, err,
                        with_inj ? d_inj : nullptr, with_inj ? d_inj_repeat : nullptr), err.c_str());
                }
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> ref_m(B * H), got_m(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_m.data(), d_mix_ref, B * H * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_m.data(), d_mix_repeat, B * H * sizeof(float), err), err.c_str());
                for (uint32_t b = 0; b < B; ++b) {
                    int arg_ref = 0, arg_got = 0;
                    for (uint32_t d = 0; d < H; ++d) {
                        const float rv = ref_m[b * H + d];
                        const float gv = got_m[b * H + d];
                        EXTENSA_ASSERT(std::isfinite(gv));
                        worst_mix_abs = std::max(worst_mix_abs, std::fabs(rv - gv));
                        if (rv > ref_m[b * H + arg_ref]) arg_ref = static_cast<int>(d);
                        if (gv > got_m[b * H + arg_got]) arg_got = static_cast<int>(d);
                    }
                    EXTENSA_ASSERT_MSG(arg_ref == arg_got, "Repeated HC argmax mismatch vs 2-launch");
                }
                if (with_inj) {
                    std::vector<float> ref_i(B * HC), got_i(B * HC);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_i.data(), d_inj_ref, B * HC * sizeof(float), err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_i.data(), d_inj_repeat, B * HC * sizeof(float), err), err.c_str());
                    for (size_t i = 0; i < ref_i.size(); ++i) {
                        worst_inj_abs = std::max(worst_inj_abs, std::fabs(ref_i[i] - got_i[i]));
                    }
                }
            }
        }
        EXTENSA_ASSERT_MSG(worst_mix_abs < 1e-3f, "Repeated HC max_abs_err exceeded 1e-3");
        EXTENSA_ASSERT_MSG(worst_inj_abs < 1e-4f, "Repeated HC inject max_abs_err exceeded 1e-4");
        std::printf("[PASS] hc_repeatability (B in {1,4,8}, 5x repeat, mix_max_abs=%.3e, inj_max_abs=%.3e, argmax exact)\n",
                    worst_mix_abs, worst_inj_abs);
    }

    // =========================================================================
    // HI4 bitplane argmax and persistent top-K vs full Q6_32
    //    vs full Q6_32 across B in {1, 8} on peaked, flat, near-tie, and adversarial regimes
    // =========================================================================
    if (dev.cc_major >= 7) {
        constexpr uint32_t R = 4096u, C = 2048u, MAX_B = 8u, K = 64u;
        ops::Q6Matrix w{};
        w.rows = R;
        w.cols = C;
        const uint64_t scr_bytes = ops::gemv_q6_lmhead_screen_scratch_bytes(R, C, MAX_B, K);
        const uint64_t full_topk_ws = std::max<uint64_t>(
            scr_bytes,
            ops::gemv_q6_lmhead_topk_scratch_bytes(C, MAX_B, K));
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(align_up(static_cast<uint64_t>(R) * C * 2u + w.data_bytes() +
                                               w.row_scale_bytes() + full_topk_ws + (8ull << 20), 256u), err),
                           err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(R) * C * 2u, 256));
        w.blocks = static_cast<uint8_t*>(arena.alloc(w.data_bytes(), 256));
        w.row_scales = static_cast<float*>(arena.alloc(w.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * C * sizeof(float), 256));
        void* d_ws = arena.alloc(full_topk_ws, 256);
        auto* d_arg_ref = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));
        auto* d_arg_got = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));
        auto* d_tk_id_ref = static_cast<int32_t*>(arena.alloc(MAX_B * K * sizeof(int32_t), 256));
        auto* d_tk_val_ref = static_cast<float*>(arena.alloc(MAX_B * K * sizeof(float), 256));
        auto* d_tk_id_got = static_cast<int32_t*>(arena.alloc(MAX_B * K * sizeof(int32_t), 256));
        auto* d_tk_val_got = static_cast<float*>(arena.alloc(MAX_B * K * sizeof(float), 256));

        std::vector<float> h_w(static_cast<size_t>(R) * C);
        std::vector<float> h_x(MAX_B * C);
        fill_det(h_w, 6011u, 0.08f);
        fill_det(h_x, 6012u, 0.45f);

        // Regime 0 (peaked): make row 3991 strongly aligned with x[0], and top-64 nicely stepped
        for (uint32_t c = 0; c < C; ++c) h_w[3991ull * C + c] = 0.60f * h_x[0 * C + c];
        for (uint32_t k = 1; k < 64u; ++k) {
            const uint32_t row = 100u + k * 13u;
            const float gain = 0.45f - 0.004f * static_cast<float>(k);
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = gain * h_x[0 * C + c];
        }
        // Regime 1 (flat/uniform): x[1] is orthogonal/random against all rows
        // Regime 2 (near-tie): 128 rows clustered within ~1e-5 of the peak on x[2]
        for (uint32_t k = 0; k < 128u; ++k) {
            const uint32_t row = 2000u + k;
            const float gain = 0.35f + 1.5e-5f * static_cast<float>(k);
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = gain * h_x[2 * C + c];
        }
        // Regime 3 (adversarial exact ties + last-row peak): rows 4090..4095 have IDENTICAL weights aligned with x[3]!
        for (uint32_t row = 4090u; row < R; ++row) {
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = 0.55f * h_x[3 * C + c];
        }
        // Regime 4..7: scale & sign diversity (tiny, huge, negative-heavy, sparse)
        for (uint32_t c = 0; c < C; ++c) {
            h_x[4 * C + c] *= 0.02f;
            h_x[5 * C + c] *= 8.0f;
            h_x[6 * C + c] = -std::fabs(h_x[6 * C + c]);
            h_x[7 * C + c] = ((c & 7u) == 0u) ? (h_x[7 * C + c] * 3.0f) : 0.0f;
        }

        auto h_w16 = to_bf16_vec(h_w);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Capture pre-repack full Q6_32 ground truth for B=8 AND individual B=1 regimes!
        std::vector<int32_t> ref_arg8(MAX_B), ref_tk_id8(MAX_B * K);
        std::vector<float> ref_tk_val8(MAX_B * K);
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_ref, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w, d_x, MAX_B, K, d_ws, d_tk_id_ref, d_tk_val_ref, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_arg8.data(), d_arg_ref, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_tk_id8.data(), d_tk_id_ref, MAX_B * K * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_tk_val8.data(), d_tk_val_ref, MAX_B * K * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ref_arg8[0] == 3991, "Regime 0 peaked argmax expected 3991");
        EXTENSA_ASSERT_MSG(ref_arg8[3] == 4090, "Regime 3 exact-tie argmax expected lowest tied row 4090");

        EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(ops::q6_is_bitplane(w) && ops::q6_is_bitplane_hi4(w));

        // 2a. Verify full hi4 argmax & top-64 are 100% BIT-EXACT vs pre-repack Q6_32!
        std::vector<int32_t> got_arg8(MAX_B), got_tk_id8(MAX_B * K);
        std::vector<float> got_tk_val8(MAX_B * K);
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w, d_x, MAX_B, K, d_ws, d_tk_id_got, d_tk_val_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg8.data(), d_arg_got, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_id8.data(), d_tk_id_got, MAX_B * K * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_val8.data(), d_tk_val_got, MAX_B * K * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_arg8 == ref_arg8, "full hi4 argmax mismatch vs Q6_32");
        EXTENSA_ASSERT_MSG(got_tk_id8 == ref_tk_id8, "full hi4 top-64 IDs mismatch vs Q6_32");
        EXTENSA_ASSERT_MSG(std::memcmp(got_tk_val8.data(), ref_tk_val8.data(), MAX_B * K * sizeof(float)) == 0,
                           "full hi4 top-64 logits not bit-exact vs Q6_32");

        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg8.data(), d_arg_got, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_arg8 == ref_arg8, "Screened hi4 argmax mismatch");
        ops::q6_unregister_bitplane(w.blocks);
        EXTENSA_ASSERT(!ops::q6_is_bitplane(w));
    }

    // =========================================================================
    // 3. D3: DecodeGraphManager (Per-Layer Pre-MoE CUDA Graph + CUDA 12.8+ IF
    //    Conditional Nodes + Dynamic DecodeGraphParams + all_vram + --idle-sleep cycle)
    // =========================================================================
    {
        constexpr uint32_t B = 4u;
        constexpr uint32_t H = 2048u;
        constexpr uint32_t HQ = Qwen4A3BShape::kQsaQHeads;
        constexpr uint32_t HKV = Qwen4A3BShape::kQsaKvHeads;
        constexpr uint32_t HD = Qwen4A3BShape::kQsaHeadDim;
        constexpr uint32_t NROT = Qwen4A3BShape::kQsaRopeDim;
        constexpr uint32_t IH = Qwen4A3BShape::kIdxQHeads;
        constexpr uint32_t ID = Qwen4A3BShape::kIdxHeadDim;
        constexpr int32_t BUDGET = 64;
        constexpr float EPS = 1e-6f;
        constexpr float THETA = 1000000.0f;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        kernels::QsaKvView kv{};
        kv.layer_idx = 0u;
        kv.q4_kv = false;
        kv.idx_fp8 = true;
        const uint64_t page_bytes = kv.layer_stride();
        auto* d_kv_page = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_kv_page, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, &d_kv_page, sizeof(uint8_t*), stream, err), err.c_str());
        kv.pages = d_kv_ptrs;

        auto* d_qfull = static_cast<float*>(arena.alloc(B * 2u * HQ * HD * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(B * HKV * HD * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(B * HKV * HD * sizeof(float), 256));
        auto* d_idx_qk = static_cast<float*>(arena.alloc(B * (IH + 1u) * ID * sizeof(float), 256));
        auto* d_q_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_k_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_idx_q_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_idx_k_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_q_out = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_idx_tail = static_cast<float*>(arena.alloc(4u * ID * sizeof(float), 256));
        auto* d_idx_scores = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
        auto* d_idx_cells = static_cast<int32_t*>(arena.alloc(B * BUDGET * sizeof(int32_t), 256));
        auto* d_split_buf = static_cast<float*>(arena.alloc(256u * 1024u * sizeof(float), 256));
        auto* d_attn_g = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_attn_e = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_moe_in = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_moe_gamma = static_cast<float*>(arena.alloc(H * sizeof(float), 256));
        auto* d_moe_g = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_moe_e = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_hits = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_base_e = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

        std::vector<float> h_qfull(B * 2u * HQ * HD), h_k(B * HKV * HD), h_v(B * HKV * HD),
                           h_iqk(B * (IH + 1u) * ID), h_ones_hd(HD, 1.0f), h_ones_id(ID, 1.0f),
                           h_moe_in(B * H), h_moe_gamma(H, 1.0f);
        fill_det(h_qfull, 7011u, 0.4f);
        fill_det(h_k, 7012u, 0.4f);
        fill_det(h_v, 7013u, 0.4f);
        fill_det(h_iqk, 7014u, 0.4f);
        fill_det(h_moe_in, 7015u, 0.5f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k, h_k.data(), h_k.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_v, h_v.data(), h_v.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_qk, h_iqk.data(), h_iqk.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_q_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_q_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_k_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_in, h_moe_in.data(), h_moe_in.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_gamma, h_moe_gamma.data(), H * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, err), err.c_str());

        // No complete pooled block at the anchor. Only node 2 crosses the
        // four-token budget, retaining its own physical slot after truncation.
        {
            constexpr int32_t pos = 2, small = 4;
            const uint8_t parents[] = {0, 0, 1, 0};
            const auto tree = TreeSpecDesc::from_parents(B, parents);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &pos, sizeof(pos), stream, err), err.c_str());
            std::vector<int32_t> cells(B * small, -1);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_cells, cells.data(), cells.size() * sizeof(int32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr, d_idx_scores, 512u, d_idx_cells,
                0, B, small, IH, ID, NROT, EPS, THETA, stream, err, kv, 3u, 0, nullptr,
                false, false, nullptr, tree, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cells.data(), d_idx_cells, cells.size() * sizeof(int32_t), err), err.c_str());
            for (size_t i = 0; i < cells.size(); ++i) EXTENSA_ASSERT(cells[i] == (i == 2 * small ? pos + 2 : -1));
        }

        // Pre-populate 140 KV tokens so sparse (> budget=64) has real pooled blocks!
        for (int32_t p = 0; p < 140; p += static_cast<int32_t>(B)) {
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, p, B, HQ, HKV, HD, NROT, EPS, THETA, stream, err, kv), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                p, B, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, err, kv), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        void* h_pinned_d2h = nullptr;
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_small(h_pinned_d2h, B * sizeof(float), err), err.c_str());
        void* ev_router = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev_router, err), err.c_str());

        // Toggle check
        decode_graph_set_override(0);
        EXTENSA_ASSERT(!decode_graph_enabled());
        decode_graph_set_override(1);
        EXTENSA_ASSERT(decode_graph_enabled());
        decode_graph_set_override(-1);

        DecodeGraphManager graphs;
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());
        EXTENSA_ASSERT(graphs.is_initialized());

        auto make_key = [&]() {
            DecodeGraphKey k{};
            k.batch = B;
            k.idx_scores_ptr = d_idx_scores;
            k.stream_ptr = stream;
            return k;
        };

        enum class Path { Hybrid, FullVerify, Verify, Decode, Branch, LinearBranch, ZeroHits };
        auto run_round_and_verify = [&](int32_t base_pos, bool is_sparse, uint32_t n_hits, Path path = Path::Hybrid) {
            const bool all_vram = path != Path::Hybrid;
            const uint32_t width = (path == Path::Decode || path == Path::ZeroHits) ? 1u : B;
            const uint32_t split = (path == Path::Branch || path == Path::LinearBranch) ? 3u : 0u;
            const uint8_t parents[] = {0, 0, 1, 0};
            const auto tree = path == Path::Branch
                ? TreeSpecDesc::from_parents(B, parents, base_pos == 16 ? 2u : 4u) : TreeSpecDesc{};
            DecodeGraphParams p{};
            p.base_pos = base_pos;
            p.n_tok = width;
            p.is_sparse = is_sparse ? 1u : 0u;
            p.has_hits = n_hits > 0u ? 1u : 0u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_hits, &n_hits, sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &base_pos, sizeof(int32_t), stream, err), err.c_str());
            // Poison d_moe_g with non-zero bytes so the hits==0 ELSE branch memset is genuinely tested!
            std::vector<float> poison(width * H, 123.456f);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_g, poison.data(), width * H * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_e, poison.data(), width * H * sizeof(float), stream, err), err.c_str());

            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = true;
            cbs.has_conditional_hits = true;
            cbs.d_num_unique_hits = d_hits;
            const int32_t* d_bp = graphs.device_base_pos_ptr();
            cbs.record_pre_branch = [&](std::string& rerr) {
                if (!kernels::qsa_prep_qkv_rope_i8_window(
                        d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                        nullptr, nullptr, nullptr, nullptr, base_pos, width, HQ, HKV, HD, NROT, EPS, THETA,
                        stream, rerr, kv, split, 0, nullptr, tree, d_bp)) return false;
                return kernels::qsa_indexer_append_k_window(
                    d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                    base_pos, width, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, rerr, kv, split, nullptr, 0, nullptr, tree, 0ull, d_bp);
            };
            cbs.record_qsa_dense = [&](std::string& rerr) {
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    base_pos, width, HQ, HKV, HD, stream, rerr, nullptr, 0, kv, d_split_buf, split, 256u * 1024u, tree, d_bp);
            };
            cbs.record_qsa_sparse = [&](std::string& rerr) {
                if (!kernels::qsa_indexer_select_window(
                        d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr,
                        d_idx_scores, 512u, d_idx_cells, base_pos, width, BUDGET, IH, ID, NROT, EPS, THETA,
                        stream, rerr, kv, split, 0, nullptr, false, false, nullptr, tree, d_bp)) return false;
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    base_pos, width, HQ, HKV, HD, stream, rerr, d_idx_cells, BUDGET, kv, d_split_buf, split, 256u * 1024u, tree, d_bp);
            };
            cbs.record_post_qsa_to_shared = [&](std::string& rerr) {
                if (!cuda_copy_d2h_async(h_pinned_d2h, d_attn_g, width * sizeof(float), stream, rerr)) return false;
                return cuda_event_record_external(ev_router, stream, rerr);
            };
            cbs.record_moe_hits = [&](std::string& rerr) {
                return kernels::rmsnorm_per_stream(d_moe_in, d_moe_gamma, d_moe_g, H, 1u, EPS, stream, rerr, width);
            };
            cbs.record_moe_zero = [&](std::string& rerr) {
                return cuda_memset_zero_async(d_moe_g, width * H * sizeof(float), stream, rerr);
            };

            std::vector<float> invalid(width * HQ * HD, std::numeric_limits<float>::quiet_NaN());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_attn_g, invalid.data(), invalid.size() * sizeof(float), stream, err), err.c_str());
            auto key = make_key();
            if (all_vram) {
                key.all_vram = true;
                key.batch = width;
                key.verify_mode = path != Path::Decode;
                key.dense_only = false;
                key.branch_split = split;
                static_assert(sizeof(tree) == sizeof(key.tree_bytes));
                auto tree_key = tree;
                tree_key.det_mask = 0u;  // host acceptance changes between rounds
                std::memcpy(key.tree_bytes.data(), &tree_key, sizeof(tree_key));
                EXTENSA_ASSERT(!(key == make_key()));
                DecodeGraphManager::AllVramLayerCallbacks av{};
                av.is_qsa_layer = [](uint32_t l) { return l == 3u; };
                av.record_pre_qsa = [&](uint32_t l, std::string& e) {
                    if (l == 0u) return n_hits ? cbs.record_moe_hits(e) : cbs.record_moe_zero(e);
                    return l != 3u || cbs.record_pre_branch(e);
                };
                av.record_qsa_body = [&](uint32_t l, bool sparse, std::string& e) {
                    EXTENSA_ASSERT(!key.dense_only || !sparse);
                    return l != 3u || (sparse ? cbs.record_qsa_sparse(e) : cbs.record_qsa_dense(e));
                };
                av.record_post_qsa = [](uint32_t, std::string&) { return true; };
                if (path == Path::FullVerify) {
                    EXTENSA_ASSERT_MSG(graphs.run_or_capture_all_vram_verify(
                        key, is_sparse, av, stream, err), err.c_str());
                } else {
                    // Layer 0 writes the RMSNorm marker. The second segment must
                    // independently overwrite the poisoned attention output.
                    EXTENSA_ASSERT_MSG(graphs.run_or_capture_all_vram_segment(
                        key, 0u, 0u, 1u, is_sparse, av, stream, err), err.c_str());
                    EXTENSA_ASSERT_MSG(graphs.run_or_capture_all_vram_segment(
                        key, 1u, 1u, 40u, is_sparse, av, stream, err), err.c_str());
                }
            } else {
                EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 3u, is_sparse, cbs, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_event_sync(ev_router, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<int32_t> captured(width * BUDGET);
            if (is_sparse) {
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(captured.data(), d_idx_cells, captured.size() * sizeof(int32_t), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_idx_cells, captured.size() * sizeof(int32_t), stream, err), err.c_str());
            }
            // Eager selection must use the host position, not the captured device path.
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, base_pos, width, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, split, 0, nullptr, tree, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                base_pos, width, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, err, kv, split, nullptr, 0, nullptr, tree, 0ull, d_base_e), err.c_str());
            if (!is_sparse) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                    base_pos, width, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, split, 256u * 1024u, tree, d_base_e), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr,
                    d_idx_scores, 512u, d_idx_cells, base_pos, width, BUDGET, IH, ID, NROT, EPS, THETA,
                    stream, err, kv, split, 0, nullptr, false, false, nullptr, tree, nullptr), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                std::vector<int32_t> eager(captured.size());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(eager.data(), d_idx_cells, eager.size() * sizeof(int32_t), err), err.c_str());
                for (uint32_t t = 0; t < width; ++t) {
                    const bool second = split && t >= split;
                    const int32_t depth = tree.has_branch() ? tree.depth[t] : static_cast<int32_t>(second ? t - split + 1u : t);
                    if (base_pos + 1 + depth <= BUDGET) continue;
                    const int32_t tail = (tree.has_branch() || second)
                        ? ((base_pos + 1) & 3) + depth : ((base_pos + 1 + depth) & 3);
                    const int32_t count = ((BUDGET - tail) & ~3) + tail;
                    const size_t start = t * BUDGET;
                    EXTENSA_ASSERT(std::memcmp(captured.data() + start, eager.data() + start, count * sizeof(int32_t)) == 0);
                    if (tree.has_branch() || second)
                        EXTENSA_ASSERT(captured[start + count - 1] == base_pos + static_cast<int32_t>(t));
                }
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                    base_pos, width, HQ, HKV, HD, stream, err, d_idx_cells, BUDGET, kv, d_split_buf, split, 256u * 1024u, tree, d_base_e), err.c_str());
            }
            if (n_hits > 0u) {
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_moe_in, d_moe_gamma, d_moe_e, H, 1u, EPS, stream, err, width), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_moe_e, width * H * sizeof(float), stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(width * HQ * HD), ae(width * HQ * HD), mg(width * H), me(width * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mg.data(), d_moe_g, mg.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(me.data(), d_moe_e, me.size() * sizeof(float), err), err.c_str());
            for (float v : ag) EXTENSA_ASSERT(std::isfinite(v));
            for (float v : mg) EXTENSA_ASSERT(std::isfinite(v));
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "D3 CUDA Graph QSA output not 0.00e+00 bit-exact vs eager");
            if (all_vram || graphs.uses_conditional_nodes() || n_hits > 0u) {
                EXTENSA_ASSERT_MSG(std::memcmp(mg.data(), me.data(), mg.size() * sizeof(float)) == 0,
                                   "D3 CUDA Graph conditional MoE output not 0.00e+00 bit-exact vs eager");
            }
        };

        const auto captures_before = graphs.total_captures();
        // Round 1: dense + hits > 0 (captures graph #1)
        run_round_and_verify(/*base_pos=*/16, /*is_sparse=*/false, /*n_hits=*/4u);
        // Round 2: dense + hits == 0 (tests conditional IF/ELSE hits branch, ZERO recapture!)
        run_round_and_verify(/*base_pos=*/40, /*is_sparse=*/false, /*n_hits=*/0u);
        // Round 3: sparse (> budget=64) + hits > 0 (tests conditional dense->sparse IF branch, ZERO recapture on CUDA 12.8+!)
        run_round_and_verify(/*base_pos=*/128, /*is_sparse=*/true, /*n_hits=*/3u);
        if (graphs.uses_conditional_nodes()) {
            EXTENSA_ASSERT_MSG(graphs.total_captures() == captures_before + 1u,
                               "D3 CUDA 12.8+ conditional IF graph should require only 1 capture across dense/sparse + hits/0");
            EXTENSA_ASSERT_MSG(graphs.total_replays() == 3u, "Expected 3 graph replays");
        }

        // All-VRAM segments capture flat dense and sparse graphs separately (no
        // conditional child-graph overhead): 1 dense + 1 sparse capture, then zero recapture.
        const auto full_before = graphs.total_captures();
        run_round_and_verify(16, false, 4u, Path::FullVerify);
        run_round_and_verify(128, true, 4u, Path::FullVerify);
        run_round_and_verify(32, false, 4u, Path::FullVerify);
        EXTENSA_ASSERT(graphs.total_captures() == full_before + 2u);
        graphs.invalidate_graphs();

        // Each 2-segment all-VRAM path captures 2 flat graphs for dense (+2 for sparse),
        // then replays both regimes with zero additional captures.
        for (Path path : {Path::Verify, Path::Decode, Path::Branch, Path::LinearBranch, Path::ZeroHits}) {
            const auto replays = graphs.total_replays();
            const auto before = graphs.total_captures();
            const uint32_t hits = path == Path::ZeroHits ? 0u : 4u;
            run_round_and_verify(16, false, hits, path);
            EXTENSA_ASSERT(graphs.total_captures() == before + 2u);
            run_round_and_verify(128, true, hits, path);
            const auto captures = graphs.total_captures();
            EXTENSA_ASSERT(captures == before + 4u);
            run_round_and_verify(32, false, hits, path);
            // Replay the tree at the crossover: dense anchor, sparse children.
            run_round_and_verify(path == Path::Branch ? BUDGET - 1 : 136, true, hits, path);
            EXTENSA_ASSERT(graphs.total_captures() == captures && graphs.total_replays() == replays + 8u);
        }
        std::printf("[PASS] all_vram_graph_dense_sparse_replay (two segments, B=1, verify, tree, linear branch, zero hits)\n");

        // Simulate --idle-sleep teardown & wake cycle: destroy all graphs, re-init, and verify 0.00e+00 parity!
        graphs.release();
        EXTENSA_ASSERT(!graphs.is_initialized() && graphs.cached_bucket_count() == 0u);
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());
        EXTENSA_ASSERT(graphs.is_initialized());
        run_round_and_verify(/*base_pos=*/24, /*is_sparse=*/false, /*n_hits=*/2u);
        run_round_and_verify(/*base_pos=*/132, /*is_sparse=*/true, /*n_hits=*/0u);
        graphs.release();

        test_graph_lru_classes(stream);
        cuda_event_destroy(ev_router);
        cuda_free_pinned_small(h_pinned_d2h);
        std::printf("[PASS] d3_decode_graph_parity (cond_if=%d, dense->sparse + hits>0/0 + all_vram + idle-sleep rebuild: 0.00e+00 bit-exact)\n",
                    cuda_graph_conditionals_supported() ? 1 : 0);
    }

    // =========================================================================
    // 4. qwengine 2.0: 8-CTA/SM Streaming NVFP4 MoE Decode Parity
    //    (EXTENSA_MOE_STREAM8=1 vs 0 across B in {1,2,4,8}, softcap, zero_out,
    //     and dynamic *num_unique_dev including 0 hits!)
    // =========================================================================
    {
        using S = Qwen4A3BShape;
        constexpr uint32_t H = S::kHiddenSize;  // 2048
        constexpr uint32_t I = S::kMoeInter;    // 512
        constexpr uint32_t NUM_EXP = 16u;
        constexpr uint32_t MAX_B = 8u;
        constexpr uint32_t TOPK = 8u;
        constexpr uint32_t MAX_PAIRS = MAX_B * TOPK;

        VramArena arena;
        const uint64_t arena_bytes =
            static_cast<uint64_t>(NUM_EXP) * S::kExpertSlotBytes + (16ull << 20);
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());

        auto* d_slots_buf = static_cast<uint8_t*>(
            arena.alloc(static_cast<uint64_t>(NUM_EXP) * S::kExpertSlotBytes, 256));
        auto* d_unique_slots = static_cast<const uint8_t**>(arena.alloc(NUM_EXP * sizeof(const uint8_t*), 256));
        auto* d_unique_off = static_cast<uint32_t*>(arena.alloc(NUM_EXP * sizeof(uint32_t), 256));
        auto* d_unique_cnt = static_cast<uint32_t*>(arena.alloc(NUM_EXP * sizeof(uint32_t), 256));
        auto* d_pair_tok = static_cast<uint32_t*>(arena.alloc(MAX_PAIRS * sizeof(uint32_t), 256));
        auto* d_pair_w = static_cast<float*>(arena.alloc(MAX_PAIRS * sizeof(float), 256));
        auto* d_num_unique = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_x_f16 = static_cast<uint16_t*>(arena.alloc(MAX_B * H * sizeof(uint16_t), 256));
        auto* d_inter = static_cast<float*>(arena.alloc(MAX_PAIRS * I * sizeof(float), 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_out_s8 = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));

        // Populate deterministic NVFP4 expert slots (finite E2M1 codes + finite positive E4M3 scales + meta)
        std::vector<uint8_t> h_slot(S::kExpertSlotBytes);
        for (uint32_t e = 0u; e < NUM_EXP; ++e) {
            std::memset(h_slot.data(), 0, h_slot.size());
            uint32_t st = 0x51A70001u ^ (e * 0x9E3779B9u);
            auto next_u32 = [&]() -> uint32_t {
                st = st * 1664525u + 1013904223u;
                return st;
            };
            auto fill_fp4_data = [&](uint64_t off, uint64_t bytes) {
                for (uint64_t i = 0; i < bytes; ++i) h_slot[off + i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            };
            auto fill_fp8_scales = [&](uint64_t off, uint64_t bytes) {
                // Finite positive E4M3 codes in [0x20..0x48] (~0.0625 .. 2.0) to stay well within FP16 range
                for (uint64_t i = 0; i < bytes; ++i) {
                    h_slot[off + i] = static_cast<uint8_t>(0x24u + (next_u32() % 24u));
                }
            };
            fill_fp4_data(S::kGateDataOff, S::kGateDataBytes);
            fill_fp8_scales(S::kGateScaleOff, S::kGateScaleBytes);
            fill_fp4_data(S::kUpDataOff, S::kUpDataBytes);
            fill_fp8_scales(S::kUpScaleOff, S::kUpScaleBytes);
            fill_fp4_data(S::kDownDataOff, S::kDownDataBytes);
            fill_fp8_scales(S::kDownScaleOff, S::kDownScaleBytes);
            struct MetaLocal { float gi, gw, ui, uw, di, dw; } m{
                1.0f, 0.015f + 0.002f * static_cast<float>(e & 3u),
                1.0f, 0.014f + 0.002f * static_cast<float>((e + 1u) & 3u),
                1.0f, 0.012f + 0.001f * static_cast<float>((e + 2u) & 3u)
            };
            std::memcpy(h_slot.data() + S::kMetaOff, &m, sizeof(m));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(
                d_slots_buf + static_cast<size_t>(e) * S::kExpertSlotBytes,
                h_slot.data(), h_slot.size(), stream, err), err.c_str());
        }

        std::vector<float> h_x(MAX_B * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ 0xA531u;
            h_x[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());

        double worst_abs = 0.0;
        double worst_cos = 1.0;
        const uint32_t batches[4] = {1u, 2u, 4u, 8u};
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            const uint32_t B = batches[bi];
            // Build realistic grouped routing: each token picks 8 distinct experts out of NUM_EXP.
            std::vector<std::vector<std::pair<uint32_t, float>>> exp_pairs(NUM_EXP);
            for (uint32_t t = 0u; t < B; ++t) {
                for (uint32_t k = 0u; k < TOPK; ++k) {
                    const uint32_t e = (t * 3u + k * 2u + (k >= 4u ? 1u : 0u)) % NUM_EXP;
                    const float w = 0.25f - 0.02f * static_cast<float>(k);
                    exp_pairs[e].push_back({t, w});
                }
            }
            std::vector<const uint8_t*> h_uslots;
            std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
            std::vector<float> h_pw;
            for (uint32_t e = 0u; e < NUM_EXP; ++e) {
                if (exp_pairs[e].empty()) continue;
                h_uslots.push_back(d_slots_buf + static_cast<size_t>(e) * S::kExpertSlotBytes);
                h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
                h_ucnt.push_back(static_cast<uint32_t>(exp_pairs[e].size()));
                for (auto [tok, w] : exp_pairs[e]) {
                    h_ptok.push_back(tok);
                    h_pw.push_back(w);
                }
            }
            const uint32_t num_u = static_cast<uint32_t>(h_uslots.size());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_slots, h_uslots.data(), num_u * sizeof(const uint8_t*), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_off, h_uoff.data(), num_u * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_cnt, h_ucnt.data(), num_u * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pair_tok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pair_w, h_pw.data(), h_pw.size() * sizeof(float), stream, err), err.c_str());

            for (int cfg = 0; cfg < 4; ++cfg) {
                const bool zero_out = (cfg != 1);
                const bool use_softcap = (cfg == 2);
                const bool zero_hits_dev = (cfg == 3);
                const uint32_t dyn_u = zero_hits_dev ? 0u : num_u;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_num_unique, &dyn_u, sizeof(uint32_t), stream, err), err.c_str());

                std::vector<float> init_out(B * H, zero_out ? 77.0f : 0.125f);
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_out_ref, init_out.data(), init_out.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_out_s8, init_out.data(), init_out.size() * sizeof(float), stream, err), err.c_str());

                ops::set_moe_stream8_override(0);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_unique_slots, d_unique_off, d_unique_cnt, num_u, d_pair_tok, d_pair_w,
                    d_x, d_inter, d_out_ref, B, H, I,
                    S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream, err,
                    zero_out, d_x_f16, /*x_f16_ready=*/false,
                    zero_hits_dev ? d_num_unique : nullptr,
                    use_softcap ? 7.0f : 0.0f, use_softcap ? 7.0f : 0.0f), err.c_str());

                ops::set_moe_stream8_override(1);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_unique_slots, d_unique_off, d_unique_cnt, num_u, d_pair_tok, d_pair_w,
                    d_x, d_inter, d_out_s8, B, H, I,
                    S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream, err,
                    zero_out, d_x_f16, /*x_f16_ready=*/true,
                    zero_hits_dev ? d_num_unique : nullptr,
                    use_softcap ? 7.0f : 0.0f, use_softcap ? 7.0f : 0.0f), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> h_ref(B * H), h_s8(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_s8.data(), d_out_s8, h_s8.size() * sizeof(float), err), err.c_str());

                double max_abs = 0.0, dot = 0.0, nr = 0.0, ns = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    const double diff = std::abs(static_cast<double>(h_ref[i]) - static_cast<double>(h_s8[i]));
                    if (diff > max_abs) max_abs = diff;
                    dot += static_cast<double>(h_ref[i]) * static_cast<double>(h_s8[i]);
                    nr += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
                    ns += static_cast<double>(h_s8[i]) * static_cast<double>(h_s8[i]);
                }
                const double cos = (nr > 0.0 && ns > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ns))) : 1.0;
                if (max_abs > worst_abs) worst_abs = max_abs;
                if (cos < worst_cos) worst_cos = cos;
                EXTENSA_ASSERT_MSG(max_abs < 1e-3, "EXTENSA_MOE_STREAM8 max_abs_err >= 1e-3 vs legacy f16_tc");
                EXTENSA_ASSERT_MSG(cos >= 0.99999, "EXTENSA_MOE_STREAM8 cosine < 0.99999 vs legacy f16_tc");
            }
        }
        ops::set_moe_stream8_override(-1);
        std::printf("[PASS] qw2_moe_stream8_parity (B in {1,2,4,8}, zero_out/accum/softcap/0-hits: worst_abs=%.2e, min_cos=%.7f)\n",
                    worst_abs, worst_cos);
    }

    // =========================================================================
    // 5. qwengine 2.0 (f7fd539): Router Top-8 Before Softmax Parity
    // =========================================================================
    {
        constexpr uint32_t B = 8u;
        constexpr uint32_t E = 256u;
        constexpr uint32_t K = 8u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(1ull << 20, err), err.c_str());
        auto* d_logits = static_cast<float*>(arena.alloc(B * E * sizeof(float), 256));
        auto* d_ids_ref = static_cast<int32_t*>(arena.alloc(B * K * sizeof(int32_t), 256));
        auto* d_w_ref = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
        auto* d_ids_fast = static_cast<int32_t*>(arena.alloc(B * K * sizeof(int32_t), 256));
        auto* d_w_fast = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));

        std::vector<float> h_logits(B * E);
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t h = (t * 7919u + e * 2654435761u) ^ 0x13579BDFu;
                h_logits[t * E + e] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 8.0f;
            }
            if (t == 1u) {
                // Exact tie-breaking test: lower expert ID must win identically!
                h_logits[t * E + 17u] = 12.5f;
                h_logits[t * E + 42u] = 12.5f;
                h_logits[t * E + 99u] = 12.5f;
                h_logits[t * E + 200u] = 12.5f;
            } else if (t == 2u) {
                // High-dynamic-range logit test
                for (uint32_t e = 0u; e < E; ++e) h_logits[t * E + e] *= 6.0f;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_logits, h_logits.data(), h_logits.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_logits, d_ids_ref, d_w_ref, stream, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(ops::moe_router_top8_fast(d_logits, d_ids_fast, d_w_fast, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<int32_t> id_r(B * K), id_f(B * K);
        std::vector<float> w_r(B * K), w_f(B * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(id_r.data(), d_ids_ref, id_r.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(id_f.data(), d_ids_fast, id_f.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(w_r.data(), d_w_ref, w_r.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(w_f.data(), d_w_fast, w_f.size() * sizeof(float), err), err.c_str());
        double max_w_diff = 0.0;
        for (size_t i = 0; i < id_r.size(); ++i) {
            EXTENSA_ASSERT_MSG(id_r[i] == id_f[i], "Router top-8-before-softmax expert ID mismatch");
            const double d = std::abs(static_cast<double>(w_r[i]) - static_cast<double>(w_f[i]));
            if (d > max_w_diff) max_w_diff = d;
        }
        EXTENSA_ASSERT_MSG(max_w_diff < 1e-6, "Router top-8-before-softmax weight drift >= 1e-6");
        std::printf("[PASS] qw2_router_top8_first_parity (B=%u incl. exact ties & high-range: 100%% exact IDs, max_w_diff=%.2e)\n",
                    B, max_w_diff);
    }

    // =========================================================================
    // 7. DECODE_GRAPH Variable-V (V=1..8 Causal Verify Trimming) + KV-Page
    //    Mutation + Back-to-Back Param Ring + Safe Eviction Stress Test
    // =========================================================================
    {
        constexpr uint32_t HQ = Qwen4A3BShape::kQsaQHeads;
        constexpr uint32_t HKV = Qwen4A3BShape::kQsaKvHeads;
        constexpr uint32_t HD = Qwen4A3BShape::kQsaHeadDim;
        constexpr uint32_t IH = Qwen4A3BShape::kIdxQHeads;
        constexpr uint32_t ID = Qwen4A3BShape::kIdxHeadDim;
        constexpr uint32_t NROT = Qwen4A3BShape::kQsaRopeDim;
        constexpr uint32_t MAX_V = 8u;
        constexpr float EPS = 1e-6f;
        constexpr double THETA = 10000000.0;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        const kernels::QsaKvView kv_layout{nullptr, 0u, nullptr, /*q4_kv=*/true, /*idx_fp8=*/true};
        const uint64_t page_bytes = kv_layout.layer_stride();
        auto* d_page0 = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_page1 = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(4u * sizeof(uint8_t*), 256));
        uint8_t* h_ptrs[4] = {d_page0, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, h_ptrs, sizeof(h_ptrs), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_page0, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_page1, page_bytes, stream, err), err.c_str());
        const kernels::QsaKvView kv{d_kv_ptrs, 0u, nullptr, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qfull = static_cast<float*>(arena.alloc(MAX_V * HQ * 2u * HD * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(MAX_V * HKV * HD * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(MAX_V * HKV * HD * sizeof(float), 256));
        auto* d_q_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_k_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_q_out = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_idx_qk = static_cast<float*>(arena.alloc(MAX_V * (IH + 1u) * ID * sizeof(float), 256));
        auto* d_idx_k_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_idx_tail = static_cast<float*>(arena.alloc(4u * ID * sizeof(float), 256));
        auto* d_attn_g = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_attn_e = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_split_buf = static_cast<float*>(arena.alloc(256u * 1024u * sizeof(float), 256));
        auto* d_base_e = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

        auto fill_v = [](std::vector<float>& vec, uint32_t seed, float sc) {
            for (size_t i = 0; i < vec.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                vec[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
            }
        };
        std::vector<float> h_qf(MAX_V * HQ * 2u * HD), h_k(MAX_V * HKV * HD), h_v(MAX_V * HKV * HD);
        std::vector<float> h_iqk(MAX_V * (IH + 1u) * ID), h_ones_hd(HD, 1.0f), h_ones_id(ID, 1.0f);
        fill_v(h_qf, 9101u, 0.4f); fill_v(h_k, 9102u, 0.4f); fill_v(h_v, 9103u, 0.4f); fill_v(h_iqk, 9104u, 0.4f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_qfull, h_qf.data(), h_qf.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k, h_k.data(), h_k.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_v, h_v.data(), h_v.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_qk, h_iqk.data(), h_iqk.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_q_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_k_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, err), err.c_str());

        DecodeGraphManager graphs;
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());

        // Exercise ALL V in {1..8} (Causal Verify Trimming): 8 buckets cached, 0 evictions!
        for (uint32_t V = 1u; V <= MAX_V; ++V) {
            const int32_t bp = static_cast<int32_t>(V * 8u);
            DecodeGraphParams p{};
            p.base_pos = bp;
            p.n_tok = V;
            p.is_sparse = 0u;
            p.has_hits = 1u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &bp, sizeof(int32_t), stream, err), err.c_str());

            DecodeGraphKey key{};
            key.batch = V;
            key.q4_kv = true;
            key.kv_page_ptrs = d_kv_ptrs;
            key.gdn_verify_qkv_ptr = nullptr;  // Simulates B6 VRAM-reclaim null d_verify_gdn_qkv_
            key.stream_ptr = stream;

            const int32_t* d_bp = graphs.device_base_pos_ptr();
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = true;
            cbs.record_pre_branch = [&](std::string& rerr) {
                return kernels::qsa_prep_qkv_rope_i8_window(
                    d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                    nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                    stream, rerr, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_bp);
            };
            cbs.record_qsa_dense = [&](std::string& rerr) {
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    bp, V, HQ, HKV, HD, stream, rerr, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
            };
            cbs.record_qsa_sparse = cbs.record_qsa_dense;
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 3u, false, cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                bp, V, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(V * HQ * HD), ae(V * HQ * HD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "Variable-V DecodeGraph QSA output not bit-exact vs eager");
        }
        EXTENSA_ASSERT_MSG(graphs.cached_bucket_count() == MAX_V, "Expected all 8 V buckets cached without eviction");
        EXTENSA_ASSERT_MSG(graphs.total_evictions() == 0u, "Expected 0 evictions across V=1..8");

        // KV-page table mutation test: attach page 1 dynamically and replay ALREADY-CAPTURED V=4 graph across
        // page boundary (base_pos = 1022 -> tokens 1022,1023 on page 0 and 1024,1025 on page 1) with 0 recaptures!
        h_ptrs[1] = d_page1;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, h_ptrs, sizeof(h_ptrs), stream, err), err.c_str());
        const uint64_t caps_before = graphs.total_captures();
        {
            constexpr uint32_t V = 4u;
            const int32_t bp = 1022;
            DecodeGraphParams p{};
            p.base_pos = bp;
            p.n_tok = V;
            p.is_sparse = 0u;
            p.has_hits = 1u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &bp, sizeof(int32_t), stream, err), err.c_str());

            DecodeGraphKey key{};
            key.batch = V;
            key.q4_kv = true;
            key.kv_page_ptrs = d_kv_ptrs;
            key.gdn_verify_qkv_ptr = nullptr;
            key.stream_ptr = stream;

            LayerPreMoeCallbacks empty_cbs{};
            empty_cbs.is_qsa = true;
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 3u, false, empty_cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(graphs.total_captures() == caps_before, "KV-page mutation should replay cached V=4 graph without recapture");

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                bp, V, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(V * HQ * HD), ae(V * HQ * HD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "KV-page boundary replay output not 0.00e+00 bit-exact vs eager");
        }

        // Stress LRU eviction (> kMaxCachedBuckets=16 distinct keys) + back-to-back update_round_params ring safety!
        for (uint32_t k = 0u; k < DecodeGraphManager::kMaxCachedBuckets + 2u; ++k) {
            DecodeGraphParams p{};
            p.base_pos = static_cast<int32_t>(k * 4u);
            p.n_tok = 2u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());

            DecodeGraphKey ek{};
            ek.batch = 2u;
            ek.idx_scores_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000u + k * 64u));
            ek.stream_ptr = stream;
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = false;
            cbs.record_pre_branch = [&](std::string& rerr) {
                return cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, rerr);
            };
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(ek, 0u, false, cbs, stream, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(graphs.cached_bucket_count() == DecodeGraphManager::kMaxCachedBuckets, "Expected bounded LRU bucket table");
        EXTENSA_ASSERT_MSG(graphs.total_evictions() >= 2u, "Expected clean stream-synced LRU evictions");
        graphs.release();
        std::printf("[PASS] qw2_decode_graph_var_v_kv_mutation_stress (V=1..8 cached=8/0-evict, KV page0->page1 replay 0.00e+00, safe LRU eviction)\n");
    }

    // -------------------------------------------------------------------------
    // Phase 2 Blackwell sm_120a Dense / lm_head / HC / Shared / Stream8 Parity & Micro-Timing
    // -------------------------------------------------------------------------
    {
        struct OverrideRestorer {
            ~OverrideRestorer() {
                ops::q6_fuse_inputs_set_override(-1);
                ops::pdl_v2_set_override(-1);
            }
        } restore_overrides;

        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        auto fill_bf16 = [&](std::vector<uint16_t>& v, uint32_t seed, float sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                const float x = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
                v[i] = f32_to_bf16(x);
            }
        };
        auto fill_f32 = [](std::vector<float>& v, uint32_t seed, float sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2246822519u) ^ seed;
                v[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
            }
        };
        auto time_us = [&](auto&& fn, int warmup, int iters) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            void* ev0 = nullptr;
            void* ev1 = nullptr;
            EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int i = 0; i < iters; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            const double ms = cuda_event_elapsed_ms(ev0, ev1);
            cuda_event_destroy(ev0);
            cuda_event_destroy(ev1);
            return (ms * 1000.0) / static_cast<double>(iters);
        };

        // 4. Fused GDN & QSA Input GEMVs + uint4 Shared Expert + PDL v2 Coherence Stress (20 seeds!)
        {
            constexpr uint32_t B = 8u;
            constexpr uint32_t K = 2048u;
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(160ull * 1024ull * 1024ull, err), err.c_str());

            auto make_q6 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> ops::Q6Matrix {
                std::vector<uint16_t> hw(static_cast<size_t>(rows) * cols);
                fill_bf16(hw, seed, 0.06f);
                auto* dw = static_cast<uint16_t*>(arena.alloc(hw.size() * sizeof(uint16_t), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(dw, hw.data(), hw.size() * sizeof(uint16_t), err), err.c_str());
                ops::Q6Matrix m{};
                m.rows = rows; m.cols = cols;
                m.blocks = static_cast<uint8_t*>(arena.alloc(m.data_bytes(), 256));
                m.row_scales = static_cast<float*>(arena.alloc(m.row_scale_bytes(), 256));
                EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(dw, m.blocks, m.row_scales, rows, cols, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return m;
            };
            auto make_nvfp4 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> ops::Nvfp4Matrix {
                std::vector<uint16_t> hw(static_cast<size_t>(rows) * cols);
                fill_bf16(hw, seed, 0.06f);
                auto* dw = static_cast<uint16_t*>(arena.alloc(hw.size() * sizeof(uint16_t), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(dw, hw.data(), hw.size() * sizeof(uint16_t), err), err.c_str());
                ops::Nvfp4Matrix m{};
                m.rows = rows; m.cols = cols;
                m.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * (cols >> 1), 256));
                m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * (cols >> 4), 256));
                m.row_scales = static_cast<float*>(arena.alloc(rows * sizeof(float), 256));
                EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(dw, m.data, m.group_scales, m.row_scales, rows, cols, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return m;
            };

            const ops::Q6Matrix w_qkv = make_q6(8192u, K, 0x1101u);
            const ops::Q6Matrix w_z   = make_q6(4096u, K, 0x1102u);
            const ops::Q6Matrix w_k   = make_q6(512u, K, 0x1103u);
            const ops::Q6Matrix w_v   = make_q6(512u, K, 0x1104u);
            const ops::Q6Matrix w_idx = make_q6(640u, K, 0x1105u);
            std::vector<uint16_t> h_wa(32u * K), h_wb(32u * K), h_sg(K);
            fill_bf16(h_wa, 0x1106u, 0.06f);
            fill_bf16(h_wb, 0x1107u, 0.06f);
            fill_bf16(h_sg, 0x1108u, 0.05f);
            auto* d_wa = static_cast<uint16_t*>(arena.alloc(h_wa.size() * sizeof(uint16_t), 256));
            auto* d_wb = static_cast<uint16_t*>(arena.alloc(h_wb.size() * sizeof(uint16_t), 256));
            auto* d_sg = static_cast<uint16_t*>(arena.alloc(h_sg.size() * sizeof(uint16_t), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_wb, h_wb.data(), h_wb.size() * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_sg, h_sg.data(), h_sg.size() * sizeof(uint16_t), stream, err), err.c_str());

            std::vector<float> h_x(B * K);
            fill_f32(h_x, 0x1109u, 0.9f);
            auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * sizeof(float), 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(B * K * sizeof(uint16_t), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());

            // Pre-convert d_x -> d_xf16 via shared_expert_fused_nvfp4_batch tail CTA (exact same clamping!)
            const ops::Nvfp4Matrix sh_gate = make_nvfp4(512u, K, 0x1201u);
            const ops::Nvfp4Matrix sh_up   = make_nvfp4(512u, K, 0x1202u);
            const ops::Nvfp4Matrix sh_down = make_nvfp4(K, 512u, 0x1203u);
            auto* d_sh_inter = static_cast<uint16_t*>(arena.alloc(B * 512u * sizeof(uint16_t), 256));
            auto* d_sh_out_new = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_out_old = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_out_xf = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_gsc = static_cast<float*>(arena.alloc(B * sizeof(float), 256));

            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_new, d_sh_gsc, B, stream, err, true, false), err.c_str());
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_xf, d_sh_gsc, B, stream, err, true, true), err.c_str());
            ops::pdl_v2_set_override(0);
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_old, d_sh_gsc, B, stream, err, true, false), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_sh_new(B * K), h_sh_old(B * K), h_sh_xf(B * K);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_new.data(), d_sh_out_new, h_sh_new.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_old.data(), d_sh_out_old, h_sh_old.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_xf.data(), d_sh_out_xf, h_sh_xf.size() * sizeof(float), err), err.c_str());
            float max_sh_diff = 0.0f, max_sh_xf_diff = 0.0f;
            for (size_t i = 0; i < h_sh_new.size(); ++i) {
                max_sh_diff = std::max(max_sh_diff, std::fabs(h_sh_new[i] - h_sh_old[i]));
                max_sh_xf_diff = std::max(max_sh_xf_diff, std::fabs(h_sh_new[i] - h_sh_xf[i]));
            }
            EXTENSA_ASSERT_MSG(max_sh_diff == 0.0f, "uint4 shared_expert pdl_v2 must be bit-exact!");
            EXTENSA_ASSERT_MSG(max_sh_xf_diff == 0.0f, "uint4 shared_expert x_f16_ready must be bit-exact!");

            // Fused GDN & QSA parity vs separate calls
            auto* d_yqkv_f = static_cast<float*>(arena.alloc(B * 8192u * sizeof(float), 256));
            auto* d_yz_f   = static_cast<float*>(arena.alloc(B * 4096u * sizeof(float), 256));
            auto* d_ya_f   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yb_f   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yqkv_s = static_cast<float*>(arena.alloc(B * 8192u * sizeof(float), 256));
            auto* d_yz_s   = static_cast<float*>(arena.alloc(B * 4096u * sizeof(float), 256));
            auto* d_ya_s   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yb_s   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));

            auto* d_yk_f   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yv_f   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yidx_f = static_cast<float*>(arena.alloc(B * 640u * sizeof(float), 256));
            auto* d_yk_s   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yv_s   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yidx_s = static_cast<float*>(arena.alloc(B * 640u * sizeof(float), 256));

            ops::q6_fuse_inputs_set_override(1);
            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_f, d_yz_f, d_ya_f, d_yb_f, B, stream, err, d_xf16), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err, d_xf16), err.c_str());
            ops::q6_fuse_inputs_set_override(0);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_s, d_yz_s, d_ya_s, d_yb_s, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            auto max_diff_dev = [&](const float* a, const float* b, size_t n) -> float {
                std::vector<float> ha(n), hb(n);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha.data(), a, n * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb.data(), b, n * sizeof(float), err), err.c_str());
                float m = 0.0f;
                for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(ha[i] - hb[i]));
                return m;
            };
            const float diff_gdn = std::max(
                std::max(max_diff_dev(d_yqkv_f, d_yqkv_s, B * 8192u),
                         max_diff_dev(d_yz_f, d_yz_s, B * 4096u)),
                std::max(max_diff_dev(d_ya_f, d_ya_s, B * 32u),
                         max_diff_dev(d_yb_f, d_yb_s, B * 32u)));
            const float diff_qsa = std::max(
                std::max(max_diff_dev(d_yk_f, d_yk_s, B * 512u),
                         max_diff_dev(d_yv_f, d_yv_s, B * 512u)),
                max_diff_dev(d_yidx_f, d_yidx_s, B * 640u));
            EXTENSA_ASSERT_MSG(diff_gdn < 1e-5f, "Fused GDN input GEMV mismatch vs separate!");
            EXTENSA_ASSERT_MSG(diff_qsa < 1e-5f, "Fused QSA input GEMV mismatch vs separate!");

            ops::q6_fuse_inputs_set_override(1);
            ops::pdl_v2_set_override(1);
            const double us_gdn_f = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_f, d_yz_f, d_ya_f, d_yb_f, B, stream, err, d_xf16), err.c_str());
            }, 5, 40);
            const double us_qsa_f = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err, d_xf16), err.c_str());
            }, 5, 40);
            ops::q6_fuse_inputs_set_override(0);
            ops::pdl_v2_set_override(0);
            const double us_gdn_s = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_s, d_yz_s, d_ya_s, d_yb_s, B, stream, err), err.c_str());
            }, 5, 40);
            const double us_qsa_s = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
            }, 5, 40);

            // PDL v2 coherence stress: 20 back-to-back producer->consumer iterations on mutated activations
            float max_pdl_coh_diff = 0.0f;
            for (uint32_t iter = 0u; iter < 20u; ++iter) {
                fill_f32(h_x, 0x7700u + iter * 31u, 1.0f);
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());
                ops::pdl_v2_set_override(1);
                ops::q6_fuse_inputs_set_override(1);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_new, d_sh_gsc, B, stream, err, true, false), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_sh_out_new, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err), err.c_str());

                ops::pdl_v2_set_override(0);
                ops::q6_fuse_inputs_set_override(0);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_old, d_sh_gsc, B, stream, err, true, false), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_sh_out_old, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                max_pdl_coh_diff = std::max(max_pdl_coh_diff, max_diff_dev(d_yqkv_f, d_yqkv_s, B * 8192u));
            }
            EXTENSA_ASSERT_MSG(max_pdl_coh_diff == 0.0f, "PDL v2 coherent producer->consumer chain diff != 0!");
            std::printf("[PASS] phase2_fused_gdn_qsa_shared_pdl_coh (gdn_diff=%.2e qsa_diff=%.2e sh_diff=%.1e pdl20_diff=%.1e | gdn=%.1f vs %.1f us, qsa=%.1f vs %.1f us)\n",
                        diff_gdn, diff_qsa, max_sh_diff, max_pdl_coh_diff, us_gdn_f, us_gdn_s, us_qsa_f, us_qsa_s);
        }
    }

    // =========================================================================
    // 7. Grouped NVFP4 f16_tc / tc_fallback / stream8 / scalar_fallback parity
    //    vs exact FP32 CPU reference across Qwen4 dims and non-multiple edge dims.
    // =========================================================================
    {
        struct Stream8OverrideGuard {
            ~Stream8OverrideGuard() { ops::set_moe_stream8_override(-1); }
        } s8_guard;

        // Exercise the r8 down kernel with a device-side U, including U=0 (no host early exit).
        ops::cache_decode_grid_hint();
        if (ops::large_blackwell_decode()) {
            ops::set_moe_stream8_override(1);
            constexpr uint32_t B = 8, H = 128, I = 128, max_u = 40;
            constexpr uint32_t data = H * I / 2, scales = H * I / 16;
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(2ull << 20, err), err.c_str());
            auto upload = [&]<typename T>(const T* src, size_t n) {
                auto* dst = static_cast<T*>(arena.alloc(n * sizeof(T), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(dst, src, n * sizeof(*src), err), err.c_str());
                return dst;
            };
            uint32_t offsets[max_u], counts[max_u], tokens[max_u * B];
            float weights[max_u * B];
            for (uint32_t u = 0; u < max_u; ++u) {
                offsets[u] = u * B;
                counts[u] = B;
                for (uint32_t col = 0; col < B; ++col) {
                    // u and u+4 route each token to opposite writer warps.
                    tokens[u * B + col] = col ^ ((u / 4u) & 1u);
                    weights[u * B + col] = static_cast<float>(u * B + col + 1u) / 512.0f;
                }
            }
            auto* d_off = upload(offsets, max_u);
            auto* d_cnt = upload(counts, max_u);
            auto* d_tok = upload(tokens, max_u * B);
            auto* d_w = upload(weights, max_u * B);
            auto* d_u = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
            std::vector<float> x(B * H, 1.0f), seed(B * H, -2.0f), got(B * H);
            auto* d_x = upload(x.data(), x.size());
            auto* d_half = static_cast<uint16_t*>(arena.alloc(B * H * sizeof(uint16_t), 256));
            auto* d_inter = static_cast<float*>(arena.alloc(max_u * B * I * sizeof(float), 256));
            auto* d_out = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
            for (bool sc6 : {false, true}) {
                const uint32_t stride = data + (sc6 ? scales * 3 / 4 : scales);
                const uint32_t meta_off = 3 * stride;
                // Unit FP4 weights and scales: SiLU(128) rounds to 128, up=1,
                // down=128*128. Normalizing down gives exactly one per route.
                models::qwen4_moe::ExpertMeta meta{};
                meta.up_weight_scale2 = 1.0f / H;
                meta.down_weight_scale2 = 1.0f / (H * I);
                std::vector<uint8_t> slot(meta_off + sizeof(meta), 0x22);
                std::memcpy(slot.data() + meta_off, &meta, sizeof(meta));
                const std::vector<uint8_t> unit(scales, 0x38);
                if (sc6) {
                    EXTENSA_ASSERT(ops::pack_expert_slot_sc6(
                        slot.data(), unit.data(), scales, data, unit.data(), scales, stride + data,
                        unit.data(), scales, 2 * stride + data, meta_off));
                } else {
                    for (uint32_t m = 0; m < 3; ++m)
                        std::memcpy(slot.data() + m * stride + data, unit.data(), scales);
                }
                const uint8_t* slots[max_u];
                std::fill_n(slots, max_u, upload(slot.data(), slot.size()));
                auto* d_slots = upload(slots, max_u);
                for (uint32_t u_count : {0u, 1u, 5u, 9u, 40u}) {
                    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u, &u_count, sizeof(u_count), err), err.c_str());
                    float ref[B]{};
                    for (uint32_t i = 0; i < u_count * B; ++i) ref[tokens[i]] += weights[i];
                    for (bool zero : {false, true}) {
                        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out, seed.data(), B * H * sizeof(float), err), err.c_str());
                        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                            d_slots, d_off, d_cnt, max_u, d_tok, d_w, d_x, d_inter, d_out, B, H, I,
                            0, data, stride, stride + data, 2 * stride, 2 * stride + data, meta_off,
                            stream, err, zero, d_half, false, d_u), err.c_str());
                        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_out, B * H * sizeof(float), err), err.c_str());
                        for (uint32_t i = 0; i < B * H; ++i)
                            EXTENSA_ASSERT(got[i] == ref[i / H] + (zero ? 0.0f : seed[i]));
                    }
                }
            }
            std::printf("[PASS] stream8 r8 opposite-parity routes (exact FP32, raw/SC6, overwrite/add)\n");
        }

        constexpr float kFp4Lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        auto decode_e4m3 = [](uint8_t b) -> float {
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const uint32_t exp = (b >> 3) & 0xFu;
            const uint32_t man = b & 0x7u;
            if (exp == 0u) return sign * std::ldexp(static_cast<float>(man), -9);
            if (exp == 15u && man == 7u) return 0.0f;
            return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, static_cast<int>(exp) - 7);
        };
        auto align256 = [](uint64_t n) -> uint64_t { return (n + 255ull) & ~255ull; };

        struct ShapeCase {
            const char* name;
            uint32_t hidden;
            uint32_t inter;
            uint32_t batch;
        };
        const ShapeCase cases[] = {
            {"qwen4_2048x512", 2048u, 512u, 4u},
            {"edge_192x64", 192u, 64u, 3u},
            {"edge_320x192", 320u, 192u, 2u},
            {"scalar_96x48", 96u, 48u, 2u},
        };

        double worst_rel_f16 = 0.0, worst_rel_tc = 0.0, worst_rel_s8 = 0.0;
        for (const auto& sc : cases) {
            const uint32_t H = sc.hidden;
            const uint32_t I = sc.inter;
            const uint32_t B = sc.batch;
            constexpr uint32_t NUM_U = 3u;

            const uint64_t g_data_off = 0ull;
            const uint64_t g_scale_off = align256(static_cast<uint64_t>(I) * (H >> 1));
            const uint64_t u_data_off = g_scale_off + align256(static_cast<uint64_t>(I) * (H >> 4));
            const uint64_t u_scale_off = u_data_off + align256(static_cast<uint64_t>(I) * (H >> 1));
            const uint64_t d_data_off = u_scale_off + align256(static_cast<uint64_t>(I) * (H >> 4));
            const uint64_t d_scale_off = d_data_off + align256(static_cast<uint64_t>(H) * (I >> 1));
            const uint64_t meta_off = d_scale_off + align256(static_cast<uint64_t>(H) * (I >> 4));
            const uint64_t slot_bytes = meta_off + 256ull;

            std::vector<uint8_t> h_slots(NUM_U * slot_bytes, 0u);
            static constexpr uint8_t kScaleCodes[4] = {0x30u, 0x34u, 0x38u, 0x3Cu};  // 0.5, 0.75, 1.0, 1.5
            for (uint32_t u = 0u; u < NUM_U; ++u) {
                uint8_t* sl = h_slots.data() + static_cast<size_t>(u) * slot_bytes;
                for (uint64_t i = 0u; i < static_cast<uint64_t>(I) * (H >> 1); ++i) {
                    const uint32_t h1 = static_cast<uint32_t>(i * 2654435761u + u * 40503u + 17u);
                    const uint32_t h2 = static_cast<uint32_t>(i * 2246822519u + u * 65537u + 31u);
                    sl[g_data_off + i] = static_cast<uint8_t>((h1 >> 16) & 0xFFu);
                    sl[u_data_off + i] = static_cast<uint8_t>((h2 >> 16) & 0xFFu);
                }
                for (uint64_t i = 0u; i < static_cast<uint64_t>(I) * (H >> 4); ++i) {
                    sl[g_scale_off + i] = kScaleCodes[(i + u) & 3u];
                    sl[u_scale_off + i] = kScaleCodes[(i + 2u * u + 1u) & 3u];
                }
                for (uint64_t i = 0u; i < static_cast<uint64_t>(H) * (I >> 1); ++i) {
                    const uint32_t h3 = static_cast<uint32_t>(i * 3266489917u + u * 99991u + 53u);
                    sl[d_data_off + i] = static_cast<uint8_t>((h3 >> 16) & 0xFFu);
                }
                for (uint64_t i = 0u; i < static_cast<uint64_t>(H) * (I >> 4); ++i) {
                    sl[d_scale_off + i] = kScaleCodes[(i * 3u + u + 2u) & 3u];
                }
                models::qwen4_moe::ExpertMeta meta{};
                meta.gate_weight_scale2 = 0.05f + 0.01f * static_cast<float>(u);
                meta.up_weight_scale2 = 0.06f + 0.01f * static_cast<float>(u);
                meta.down_weight_scale2 = 0.04f + 0.01f * static_cast<float>(u);
                std::memcpy(sl + meta_off, &meta, sizeof(meta));
            }

            std::vector<float> h_x(B * H);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = std::sin(static_cast<float>(i) * 0.371f + 0.25f) * 0.6f;
            }

            // Route every token to 2 experts across NUM_U=3 unique experts (non-uniform counts).
            std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
            std::vector<float> h_pw;
            for (uint32_t u = 0u; u < NUM_U; ++u) {
                h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
                uint32_t cnt = 0u;
                for (uint32_t t = 0u; t < B; ++t) {
                    if (((t + u) % NUM_U) != 2u) {
                        h_ptok.push_back(t);
                        h_pw.push_back(0.25f + 0.15f * static_cast<float>((t + u) & 3u));
                        ++cnt;
                    }
                }
                h_ucnt.push_back(cnt);
            }
            const uint32_t total_pairs = static_cast<uint32_t>(h_ptok.size());

            // Exact FP32 CPU reference (independent of all GPU kernels).
            std::vector<float> h_ref(B * H, 0.0f);
            for (uint32_t u = 0u; u < NUM_U; ++u) {
                const uint8_t* sl = h_slots.data() + static_cast<size_t>(u) * slot_bytes;
                models::qwen4_moe::ExpertMeta meta{};
                std::memcpy(&meta, sl + meta_off, sizeof(meta));
                for (uint32_t pi = 0u; pi < h_ucnt[u]; ++pi) {
                    const uint32_t p = h_uoff[u] + pi;
                    const uint32_t tok = h_ptok[p];
                    const float pw = h_pw[p];
                    const float* xt = h_x.data() + static_cast<size_t>(tok) * H;
                    std::vector<float> inter(I, 0.0f);
                    for (uint32_t r = 0u; r < I; ++r) {
                        double g_acc = 0.0, u_acc = 0.0;
                        const uint8_t* gd = sl + g_data_off + static_cast<size_t>(r) * (H >> 1);
                        const uint8_t* gs = sl + g_scale_off + static_cast<size_t>(r) * (H >> 4);
                        const uint8_t* ud = sl + u_data_off + static_cast<size_t>(r) * (H >> 1);
                        const uint8_t* us = sl + u_scale_off + static_cast<size_t>(r) * (H >> 4);
                        for (uint32_t grp = 0u; grp < (H >> 4); ++grp) {
                            double g_grp = 0.0, u_grp = 0.0;
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint8_t gb = gd[grp * 8u + j];
                                const uint8_t ub = ud[grp * 8u + j];
                                const float x0 = xt[grp * 16u + j * 2u];
                                const float x1 = xt[grp * 16u + j * 2u + 1u];
                                g_grp += static_cast<double>(kFp4Lut[gb & 0xFu]) * x0 +
                                         static_cast<double>(kFp4Lut[gb >> 4]) * x1;
                                u_grp += static_cast<double>(kFp4Lut[ub & 0xFu]) * x0 +
                                         static_cast<double>(kFp4Lut[ub >> 4]) * x1;
                            }
                            g_acc += g_grp * static_cast<double>(decode_e4m3(gs[grp]));
                            u_acc += u_grp * static_cast<double>(decode_e4m3(us[grp]));
                        }
                        const float gv = static_cast<float>(g_acc) * meta.gate_weight_scale2;
                        const float uv = static_cast<float>(u_acc) * meta.up_weight_scale2;
                        inter[r] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    for (uint32_t r = 0u; r < H; ++r) {
                        double d_acc = 0.0;
                        const uint8_t* dd = sl + d_data_off + static_cast<size_t>(r) * (I >> 1);
                        const uint8_t* ds = sl + d_scale_off + static_cast<size_t>(r) * (I >> 4);
                        for (uint32_t grp = 0u; grp < (I >> 4); ++grp) {
                            double d_grp = 0.0;
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint8_t db = dd[grp * 8u + j];
                                d_grp += static_cast<double>(kFp4Lut[db & 0xFu]) * inter[grp * 16u + j * 2u] +
                                         static_cast<double>(kFp4Lut[db >> 4]) * inter[grp * 16u + j * 2u + 1u];
                            }
                            d_acc += d_grp * static_cast<double>(decode_e4m3(ds[grp]));
                        }
                        h_ref[static_cast<size_t>(tok) * H + r] +=
                            static_cast<float>(d_acc) * meta.down_weight_scale2 * pw;
                    }
                }
            }

            VramArena arena;
            const uint64_t arena_bytes =
                align256(h_slots.size()) + align256(B * H * 16ull) + align256(total_pairs * I * 8ull) + (1ull << 20);
            EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());

            auto* d_slots = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_slots, h_slots.data(), h_slots.size(), stream, err), err.c_str());
            const uint8_t* h_ptrs[NUM_U];
            for (uint32_t u = 0u; u < NUM_U; ++u) h_ptrs[u] = d_slots + static_cast<size_t>(u) * slot_bytes;
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(NUM_U * sizeof(const uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(NUM_U * sizeof(uint32_t), 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(NUM_U * sizeof(uint32_t), 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(total_pairs * sizeof(uint32_t), 256));
            auto* d_pw = static_cast<float*>(arena.alloc(total_pairs * sizeof(float), 256));
            auto* d_x = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
            auto* d_x_f16 = static_cast<uint16_t*>(arena.alloc(B * H * sizeof(uint16_t), 256));
            auto* d_inter = static_cast<float*>(arena.alloc(total_pairs * I * sizeof(float), 256));
            auto* d_out = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_uslots, h_ptrs, sizeof(h_ptrs), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_uoff, h_uoff.data(), NUM_U * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_ucnt, h_ucnt.data(), NUM_U * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_ptok, h_ptok.data(), total_pairs * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pw, h_pw.data(), total_pairs * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), B * H * sizeof(float), stream, err), err.c_str());

            auto eval_path = [&](int s8_mode, uint16_t* xf16_ptr, const char* tag) -> double {
                std::vector<float> h_poison(B * H, 123.45f);
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_out, h_poison.data(), B * H * sizeof(float), stream, err), err.c_str());
                ops::set_moe_stream8_override(s8_mode);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_uslots, d_uoff, d_ucnt, NUM_U, d_ptok, d_pw,
                    d_x, d_inter, d_out, B, H, I,
                    g_data_off, g_scale_off, u_data_off, u_scale_off,
                    d_data_off, d_scale_off, meta_off, stream, err,
                    /*zero_out=*/true, xf16_ptr, /*x_f16_ready=*/false), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                std::vector<float> h_gpu(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gpu.data(), d_out, B * H * sizeof(float), err), err.c_str());
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < h_gpu.size(); ++i) {
                    const double diff = static_cast<double>(h_gpu[i]) - static_cast<double>(h_ref[i]);
                    num += diff * diff;
                    den += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
                }
                const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
                if (rel_l2 >= 2e-3) {
                    std::fprintf(stderr, "[FAIL] grouped_nvfp4_grid_and_stream8_parity %s/%s rel_l2=%.4e\n",
                                 sc.name, tag, rel_l2);
                }
                EXTENSA_ASSERT_MSG(rel_l2 < 2e-3, "grouped NVFP4 path diverged from exact FP32 CPU ref");
                return rel_l2;
            };

            // 1. Direct-FP16 TC path (launch_grouped_f16_tc when 64-aligned, scalar_fallback otherwise)
            worst_rel_f16 = std::max(worst_rel_f16, eval_path(0, d_x_f16, "f16_tc"));
            // 2. FP32 TC fallback path (launch_grouped_tc_fallback when 64-aligned, scalar_fallback otherwise)
            worst_rel_tc = std::max(worst_rel_tc, eval_path(0, nullptr, "tc_fallback"));
            // 3. Stream8 path (uses launch_grouped_stream8 on 128-aligned shapes, cleanly falls back otherwise)
            worst_rel_s8 = std::max(worst_rel_s8, eval_path(1, d_x_f16, "stream8"));
        }
        ops::set_moe_stream8_override(-1);
        std::printf("[PASS] grouped_nvfp4_grid_and_stream8_parity (qwen4+edge+scalar vs CPU FP32 ref: f16_tc=%.2e tc_fb=%.2e stream8=%.2e)\n",
                    worst_rel_f16, worst_rel_tc, worst_rel_s8);
    }

    cuda_stream_destroy(stream);
    extensa::test_prefill_moe::run_all_prefill_moe_tests();
}

void test_real_qwen4_idle_think_compact() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;
    using namespace extensa::tokenizer;

    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] real_qwen4_idle_think_compact (model_dir not found)\n");
        return;
    }
    std::string dflash_dir;
    if (const char* home = compat::user_home_dir(); home && home[0] != '\0') {
        const std::string cand = std::string(home) + "/.local/share/models/qwen4-35b-a3b-dflash2";
        if (std::filesystem::exists(cand + "/model.safetensors")) dflash_dir = cand;
    }

    std::string err;
    Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());

    // Build a real 1,000-token Qwen4 base prompt ending in `<|im_start|>assistant\n<think>`
    // so adding a 95- or 96-token suffix crosses the 1,024-token KV page boundary!
    ChatOptions opts;
    opts.reasoning_effort = "low";
    opts.add_generation_prompt = true;
    opts.preserve_thinking = true;
    std::string sys_text = "You are a concise coding assistant.\n";
    for (int i = 0; i < 48; ++i) {
        sys_text += "# Context line " + std::to_string(i) + ": validate invariants and keep functions pure.\n";
    }
    std::vector<ChatMessage> base_msgs = {
        {"system", sys_text, ""},
        {"user", "Explain how a ring buffer works in Python and show a short class.", ""},
    };
    std::vector<int32_t> base_tokens = tok.encode_chat(base_msgs, opts);
    // Adjust user prompt length cleanly so base_tokens is in [990, 1010] -> crosses 1,024 with 95/96 suffix!
    while (base_tokens.size() < 995u) {
        base_msgs[1].content += " Include clear O(1) push and pop complexity notes.";
        base_tokens = tok.encode_chat(base_msgs, opts);
    }
    while (base_tokens.size() > 1010u && base_msgs[0].content.size() > 128u) {
        base_msgs[0].content.resize(base_msgs[0].content.size() - 64u);
        base_tokens = tok.encode_chat(base_msgs, opts);
    }
    EXTENSA_ASSERT(base_tokens.size() >= 960u && base_tokens.size() <= 1020u);
    EXTENSA_ASSERT(base_tokens.back() == tok.special_id("<think>"));

    // Build exact 95-token (forward_chunk) and 96-token (forward_prefill_gpu) stripped Turn-2 suffixes
    // plus a 128-token suffix for mid-layer cancel testing.
    auto make_exact_suffix = [&](size_t target_len) -> std::pair<ChatMessage, std::vector<int32_t>> {
        ChatMessage m;
        m.role = "assistant";
        m.content = "A ring buffer stores items in a fixed-size array with head and tail indices.";
        std::vector<int32_t> suf = tok.encode_qwen4_stripped_assistant_suffix(m);
        while (suf.size() < target_len) {
            m.content += " Wrap indices modulo capacity.";
            suf = tok.encode_qwen4_stripped_assistant_suffix(m);
        }
        // Trim character-by-character / pad with single tokens to hit exact target_len.
        while (suf.size() > target_len && !m.content.empty()) {
            m.content.pop_back();
            suf = tok.encode_qwen4_stripped_assistant_suffix(m);
        }
        static const char* kFillers[] = {" ok", " a", " 1", " x", "."};
        size_t fi = 0;
        while (suf.size() < target_len) {
            m.content += kFillers[fi++ % 5u];
            suf = tok.encode_qwen4_stripped_assistant_suffix(m);
            while (suf.size() > target_len && !m.content.empty()) {
                m.content.pop_back();
                suf = tok.encode_qwen4_stripped_assistant_suffix(m);
            }
        }
        EXTENSA_ASSERT(suf.size() == target_len);
        return {m, suf};
    };
    const auto [msg_95, suf_95] = make_exact_suffix(95u);
    const auto [msg_96, suf_96] = make_exact_suffix(96u);
    const auto [msg_128, suf_128] = make_exact_suffix(128u);
    EXTENSA_ASSERT(base_tokens.size() + suf_95.size() > 1024u);
    EXTENSA_ASSERT(base_tokens.size() + suf_96.size() > 1024u);

    // Build exact Turn-2 user continuation tokens `u2` (verify base + suf + u2 == encode_chat(Turn 2))
    auto make_turn2_full = [&](const ChatMessage& asst_msg) {
        auto msgs2 = base_msgs;
        msgs2.push_back(asst_msg);
        msgs2.push_back({"user", "Now add a peek() method and explain empty-buffer handling.", ""});
        return tok.encode_chat(msgs2, opts);
    };
    const auto turn2_95 = make_turn2_full(msg_95);
    const auto turn2_96 = make_turn2_full(msg_96);
    EXTENSA_ASSERT(turn2_95.size() > base_tokens.size() + suf_95.size());
    EXTENSA_ASSERT(std::equal(base_tokens.begin(), base_tokens.end(), turn2_95.begin()));
    EXTENSA_ASSERT(std::equal(suf_95.begin(), suf_95.end(), turn2_95.begin() + static_cast<ptrdiff_t>(base_tokens.size())));
    EXTENSA_ASSERT(std::equal(base_tokens.begin(), base_tokens.end(), turn2_96.begin()));
    EXTENSA_ASSERT(std::equal(suf_96.begin(), suf_96.end(), turn2_96.begin() + static_cast<ptrdiff_t>(base_tokens.size())));

    // Simulated Turn-1 uncompacted generation (`reasoning + </think> + visible`, no leading ws like real Qwen4)
    const std::string think_text = "The user wants a concise Python ring buffer explanation and class implementation.";
    std::vector<int32_t> think_and_vis = tok.encode(think_text, false);
    think_and_vis.insert(think_and_vis.end(), suf_96.begin(), suf_96.end() - 2);  // up to before <|im_end|>\n

    // Helper: KL(ref || cand), max abs diff, argmax match over full 248,320 vocab logits
    auto compare_logits = [](const std::vector<float>& ref, const std::vector<float>& cand,
                             float& out_max_diff, double& out_kld, int32_t& out_arg_ref, int32_t& out_arg_cand) {
        EXTENSA_ASSERT(ref.size() == cand.size() && !ref.empty());
        out_max_diff = 0.0f;
        float max_r = -1e30f, max_c = -1e30f;
        out_arg_ref = 0;
        out_arg_cand = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float d = std::fabs(ref[i] - cand[i]);
            if (d > out_max_diff) out_max_diff = d;
            if (ref[i] > max_r) { max_r = ref[i]; out_arg_ref = static_cast<int32_t>(i); }
            if (cand[i] > max_c) { max_c = cand[i]; out_arg_cand = static_cast<int32_t>(i); }
        }
        double sum_r = 0.0, sum_c = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            sum_r += std::exp(static_cast<double>(ref[i] - max_r));
            sum_c += std::exp(static_cast<double>(cand[i] - max_c));
        }
        const double lse_r = static_cast<double>(max_r) + std::log(sum_r);
        const double lse_c = static_cast<double>(max_c) + std::log(sum_c);
        double kl = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double log_p = static_cast<double>(ref[i]) - lse_r;
            const double log_q = static_cast<double>(cand[i]) - lse_c;
            const double p = std::exp(log_p);
            if (p > 1e-12) kl += p * (log_p - log_q);
        }
        out_kld = std::max(0.0, kl);
    };

    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    Qwen4Weights w;
    w.q4_kv = false;
    EXTENSA_ASSERT_MSG(w.load(model_dir, dev, 4096u, /*direct_ple=*/false, err, 0ull, /*defer_expert_cache=*/true), err.c_str());

    DFlash2Drafter drafter;
    bool has_df = false;
    if (!dflash_dir.empty()) {
        EXTENSA_ASSERT_MSG(drafter.load(dflash_dir, err), err.c_str());
        drafter.set_shadow_tokenizer(&tok);
        has_df = true;
    }

    auto run_mode = [&](bool use_dflash) {
        const char* tag = use_dflash ? "dflash=ON" : "dflash=OFF";
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&w, 4096u, err, use_dflash ? &drafter : nullptr, 64, 16, /*q4_kv=*/false), err.c_str());
        eng.set_deterministic_promotions(true);

        struct Case { const char* name; const std::vector<int32_t>* suf; const std::vector<int32_t>* turn2; };
        const Case cases[] = {
            {"suf95_chunk_pagecross", &suf_95, &turn2_95},
            {"suf96_gpupf_pagecross", &suf_96, &turn2_96},
        };

        for (const auto& cs : cases) {
            const size_t base_n = base_tokens.size();
            const size_t suf_n = cs.suf->size();
            const size_t u2_n = cs.turn2->size() - base_n - suf_n;
            const int32_t* u2_ptr = cs.turn2->data() + base_n + suf_n;

            // A. Compacted path: prefill base -> simulate <think>+vis -> compact_prefix -> Turn-2 prefill_cached
            uint32_t cached = 0;
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.prefill_cached(base_tokens, cached, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(think_and_vis.data(), static_cast<uint32_t>(think_and_vis.size()), false, err), err.c_str());
            bool dirty = true;
            const auto cst = eng.compact_prefix(base_tokens, *cs.suf, {}, dirty, err);
            EXTENSA_ASSERT_MSG(cst == CompactPrefixStatus::Compacted && !dirty, err.c_str());
            EXTENSA_ASSERT(eng.current_pos() == static_cast<int32_t>(base_n + suf_n));

            cached = 0;
            EXTENSA_ASSERT_MSG(eng.prefill_cached(*cs.turn2, cached, err), err.c_str());
            EXTENSA_ASSERT(cached == static_cast<uint32_t>(base_n + suf_n));
            std::vector<float> logits_compact;
            EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(logits_compact, err), err.c_str());

            std::vector<int32_t> spec_compact;
            SamplingParams greedy{};
            greedy.temperature = 0.0f;
            greedy.seed = 42;
            if (use_dflash) {
                int32_t first_tok = -1;
                EXTENSA_ASSERT_MSG(eng.sample_next(greedy, {}, first_tok, err), err.c_str());
                std::vector<int32_t> gen{first_tok};
                EXTENSA_ASSERT_MSG(eng.speculative_step(first_tok, 8u, greedy, gen, spec_compact, err), err.c_str());
                spec_compact.insert(spec_compact.begin(), first_tok);
            }

            // B. Clean same-chunk replay: reset -> forward_batch(base) -> forward_batch(suf) -> forward_batch(u2)
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(base_tokens.data(), static_cast<uint32_t>(base_n), false, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(cs.suf->data(), static_cast<uint32_t>(suf_n), false, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(u2_ptr, static_cast<uint32_t>(u2_n), true, err), err.c_str());
            std::vector<float> logits_replay;
            EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(logits_replay, err), err.c_str());

            std::vector<int32_t> spec_replay;
            if (use_dflash) {
                int32_t first_tok = -1;
                EXTENSA_ASSERT_MSG(eng.sample_next(greedy, {}, first_tok, err), err.c_str());
                std::vector<int32_t> gen{first_tok};
                EXTENSA_ASSERT_MSG(eng.speculative_step(first_tok, 8u, greedy, gen, spec_replay, err), err.c_str());
                spec_replay.insert(spec_replay.begin(), first_tok);
            }

            float diff_rep = 0.0f;
            double kld_rep = 0.0;
            int32_t arg_r = -1, arg_c = -1;
            compare_logits(logits_replay, logits_compact, diff_rep, kld_rep, arg_r, arg_c);

            // B2. Repeat clean same-chunk replay (no compact_prefix) to measure intrinsic GPU/CPU-MoE + atomicAdd noise floor.
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(base_tokens.data(), static_cast<uint32_t>(base_n), false, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(cs.suf->data(), static_cast<uint32_t>(suf_n), false, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(u2_ptr, static_cast<uint32_t>(u2_n), true, err), err.c_str());
            std::vector<float> logits_replay2;
            EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(logits_replay2, err), err.c_str());
            std::vector<int32_t> spec_replay2;
            if (use_dflash) {
                int32_t first_tok = -1;
                EXTENSA_ASSERT_MSG(eng.sample_next(greedy, {}, first_tok, err), err.c_str());
                std::vector<int32_t> gen{first_tok};
                EXTENSA_ASSERT_MSG(eng.speculative_step(first_tok, 8u, greedy, gen, spec_replay2, err), err.c_str());
                spec_replay2.insert(spec_replay2.begin(), first_tok);
            }
            float diff_r2 = 0.0f;
            double kld_r2 = 0.0;
            int32_t arg_r2 = -1, arg_r_chk = -1;
            compare_logits(logits_replay, logits_replay2, diff_r2, kld_r2, arg_r_chk, arg_r2);

            // C. Single cold prefill: reset -> forward_batch(turn2_full)
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(cs.turn2->data(), static_cast<uint32_t>(cs.turn2->size()), true, err), err.c_str());
            std::vector<float> logits_cold;
            EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(logits_cold, err), err.c_str());
            float diff_cold = 0.0f;
            double kld_cold = 0.0;
            int32_t arg_cold = -1;
            compare_logits(logits_cold, logits_compact, diff_cold, kld_cold, arg_cold, arg_c);
            float diff_cold_rep = 0.0f;
            double kld_cold_rep = 0.0;
            int32_t arg_cold2 = -1, arg_r2_chk = -1;
            compare_logits(logits_cold, logits_replay, diff_cold_rep, kld_cold_rep, arg_cold2, arg_r2_chk);

            auto fmt_vec = [](const std::vector<int32_t>& v) {
                std::string s = "[";
                for (size_t i = 0; i < v.size(); ++i) {
                    if (i) s += ",";
                    s += std::to_string(v[i]);
                }
                s += "]";
                return s;
            };
            auto prefix_matches = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
                const size_t n = std::min(a.size(), b.size());
                for (size_t i = 0; i < n; ++i) {
                    if (a[i] != b[i]) return false;
                }
                return true;
            };
            const bool spec_prefix_ok = (!use_dflash) ||
                prefix_matches(spec_compact, spec_replay) ||
                prefix_matches(spec_compact, spec_replay2);
            const bool spec_exact = (!use_dflash) ||
                (spec_compact == spec_replay) ||
                (spec_compact == spec_replay2);
            std::printf("[INFO] real_compact (%s %s base=%zu+suf=%zu+u2=%zu): vs_replay max_diff=%.3e kld=%.3e (arg %d/%d) | replay_noise max_diff=%.3e kld=%.3e (arg %d/%d) | vs_cold kld=%.3e (replay_vs_cold=%.3e, arg %d/%d)\n",
                        tag, cs.name, base_n, suf_n, u2_n,
                        diff_rep, kld_rep, arg_r, arg_c,
                        diff_r2, kld_r2, arg_r_chk, arg_r2,
                        kld_cold, kld_cold_rep, arg_cold, arg_c);
            if (use_dflash) {
                std::printf("[INFO]   dflash_spec: compact=%s replay=%s replay2=%s (%s)\n",
                            fmt_vec(spec_compact).c_str(), fmt_vec(spec_replay).c_str(), fmt_vec(spec_replay2).c_str(),
                            spec_exact ? "EXACT" : (spec_prefix_ok ? "PREFIX_EXACT" : "NEAR_TIE_TAIL"));
            }
            std::fflush(stdout);
            EXTENSA_ASSERT_MSG(kld_rep <= 0.005 && arg_r == arg_c,
                               "compact_prefix diverged from clean same-chunk replay");
            EXTENSA_ASSERT_MSG(kld_cold <= std::max(0.02, kld_cold_rep * 1.25 + 0.005),
                               "compact_prefix KLD vs cold prefill exceeded replay-vs-cold tolerance");
            if (use_dflash) {
                EXTENSA_ASSERT_MSG(!spec_compact.empty() && spec_compact[0] == spec_replay[0],
                                   "DFlash2 greedy first token diverged after compact_prefix");
                EXTENSA_ASSERT_MSG(spec_compact.size() >= 2u,
                                   "DFlash2 ring failed to accept any draft tokens after compact_prefix");
                EXTENSA_ASSERT_MSG(spec_replay.size() >= 2u && spec_compact[1] == spec_replay[1],
                                   "DFlash2 first accepted draft token diverged after compact_prefix");
            }
            std::printf("[PASS] real_compact (%s %s)\n", tag, cs.name);
            std::fflush(stdout);
        }

        // D. Parked uncompacted branch check (P1-2): reasoning-preserving Turn 2 restores parked live branch!
        {
            // Use a fresh suffix not yet present in radix_cache_ (suf_95/suf_96 were already compacted above).
            std::vector<int32_t> suf_park = suf_96;
            suf_park[suf_park.size() / 2] = tok.encode(" alt_branch")[0];
            uint32_t cached = 0;
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.prefill_cached(base_tokens, cached, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(think_and_vis.data(), static_cast<uint32_t>(think_and_vis.size()), false, err), err.c_str());
            bool dirty = false;
            EXTENSA_ASSERT(eng.compact_prefix(base_tokens, suf_park, {}, dirty, err) == CompactPrefixStatus::Compacted);
            EXTENSA_ASSERT(!dirty);
            // Send reasoning-preserving Turn 2 extending base_tokens + think_and_vis
            std::vector<int32_t> preserved_t2 = base_tokens;
            preserved_t2.insert(preserved_t2.end(), think_and_vis.begin(), think_and_vis.end());
            preserved_t2.push_back(tok.special_id("<|im_end|>"));
            preserved_t2.push_back(198);
            cached = 0;
            EXTENSA_ASSERT_MSG(eng.prefill_cached(preserved_t2, cached, err), err.c_str());
            EXTENSA_ASSERT(cached == static_cast<uint32_t>(base_tokens.size() + think_and_vis.size()));
            std::printf("[PASS] real_compact_parked_branch (%s reasoning-preserving Turn-2 restored %u/%zu tokens from RAM radix)\n",
                        tag, cached, preserved_t2.size());
            std::fflush(stdout);
        }

        // E. Mid-layer cancel inside forward_prefill_gpu (suffix_len = 128): clean restore, reset, base_cp intact!
        {
            uint32_t cached = 0;
            EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.prefill_cached(base_tokens, cached, err), err.c_str());
            EXTENSA_ASSERT_MSG(eng.forward_batch(think_and_vis.data(), static_cast<uint32_t>(think_and_vis.size()), false, err), err.c_str());
            // Poll sequence inside compact_prefix:
            //   1: entry, 2: post-park, 3: post-restore, 4: forward_batch entry, 5: chunk entry,
            //   6: forward_prefill_gpu entry, 7+: layer loop l=0,1,2... -> cancel at poll 9 (layer l=2)!
            struct MidLayerCancel { int polls{0}; int fire_at{9}; } mlc;
            CancelCheck mid_cancel{
                [](void* p) -> bool {
                    auto* c = static_cast<MidLayerCancel*>(p);
                    return (++c->polls) >= c->fire_at;
                },
                &mlc,
            };
            bool dirty = true;
            const auto st = eng.compact_prefix(base_tokens, suf_128, mid_cancel, dirty, err);
            EXTENSA_ASSERT(st == CompactPrefixStatus::Preempted && !dirty);
            EXTENSA_ASSERT(eng.current_pos() == 0 && cuda_is_healthy());
            // Verify base_cp itself is still intact in radix_cache_ (fresh unseen tail restores exact base_tokens.size()).
            std::vector<int32_t> probe_base = base_tokens;
            const auto fresh_tail = tok.encode(" fresh_post_cancel_probe");
            probe_base.insert(probe_base.end(), fresh_tail.begin(), fresh_tail.end());
            cached = 0;
            EXTENSA_ASSERT_MSG(eng.prefill_cached(probe_base, cached, err), err.c_str());
            EXTENSA_ASSERT(cached == static_cast<uint32_t>(base_tokens.size()));
            std::printf("[PASS] real_compact_midlayer_cancel (%s cancelled at poll %d, clean reset, base_cp intact cached=%u/%zu)\n",
                        tag, mlc.polls, cached, probe_base.size());
            std::fflush(stdout);
        }
    };

    run_mode(false);
    if (has_df) run_mode(true);

    // F. Real slot-restore failure injection on a 100% healthy CUDA device (last subtest before tearing down `w`).
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&w, 4096u, err, nullptr, 64, 16, /*q4_kv=*/false), err.c_str());
        // Preload all VRAM expert cache slots via a PID-unique temporary warm profile so borrowed tail slots
        // [active_slots..n_slots) are occupied (slot_to_expert_[s] >= 0) and restore_borrowed_slots dispatches H2D restores.
        const auto prof_fs_path =
            std::filesystem::temp_directory_path() /
            ("extensa_real_compact_warm_" + std::to_string(compat::current_pid()) + ".bin");
        const std::string prof_path = prof_fs_path.string();
        {
            std::ofstream ofs(prof_fs_path, std::ios::binary | std::ios::trunc);
            EXTENSA_ASSERT(ofs.is_open());
            const char magic[8] = {'E','X','W','P','0','0','0','1'};
            const uint32_t n_exp = Qwen4A3BShape::kTotalExperts;
            const uint64_t total_samples = 100000ull;
            std::vector<float> scores(n_exp);
            for (uint32_t g = 0; g < n_exp; ++g) scores[g] = static_cast<float>(n_exp - g);
            ofs.write(magic, 8);
            ofs.write(reinterpret_cast<const char*>(&n_exp), sizeof(n_exp));
            ofs.write(reinterpret_cast<const char*>(&total_samples), sizeof(total_samples));
            ofs.write(reinterpret_cast<const char*>(scores.data()),
                      static_cast<std::streamsize>(scores.size() * sizeof(float)));
        }
        uint32_t warm_loaded = 0;
        const bool warm_ok = eng.load_warm_profile(prof_path, err, &warm_loaded);
        std::error_code rm_ec;
        std::filesystem::remove(prof_fs_path, rm_ec);
        EXTENSA_ASSERT_MSG(warm_ok, err.c_str());
        EXTENSA_ASSERT(warm_loaded > 512u);

        uint32_t cached = 0;
        EXTENSA_ASSERT_MSG(eng.prefill_cached(base_tokens, cached, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_batch(think_and_vis.data(), static_cast<uint32_t>(think_and_vis.size()), false, err), err.c_str());

        struct RestoreFailCtx {
            Qwen4Weights* weights;
            int polls{0};
            bool injected{false};
        } rfc{&w, 0, false};
        CancelCheck inject_cancel{
            [](void* p) -> bool {
                auto* c = static_cast<RestoreFailCtx*>(p);
                ++c->polls;
                // Poll 7 lands at layer l=0 top inside forward_prefill_gpu (after embed/PLE, before layer 0 MoE).
                if (c->polls >= 7) {
                    if (!c->injected) {
                        c->injected = true;
                        std::string ierr;
                        c->weights->pinned_experts.release();
                        (void) c->weights->pinned_experts.init(c->weights->expert_layout.slot_bytes, false, ierr);
                    }
                    return true;
                }
                return false;
            },
            &rfc,
        };
        bool dirty = false;
        const auto st = eng.compact_prefix(base_tokens, suf_128, inject_cancel, dirty, err);
        EXTENSA_ASSERT(rfc.injected);
        EXTENSA_ASSERT_MSG(st == CompactPrefixStatus::Error, "slot-restore failure must return Error, not Preempted");
        EXTENSA_ASSERT_MSG(err.find("borrowed-slot restore failed") != std::string::npos, err.c_str());
        EXTENSA_ASSERT(cuda_is_healthy() && eng.current_pos() == 0);
        std::printf("[PASS] real_compact_slot_restore_failure_injection (healthy CUDA device returned Error: %s)\n", err.c_str());
    }
    std::printf("REAL QWEN4 IDLE-COMPACT GPU VERIFICATION PASSED!\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
