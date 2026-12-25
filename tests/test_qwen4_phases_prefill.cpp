#include "test_common.hpp"
#include <thread>
#include <type_traits>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "test_w2_sc6.hpp"
#include <limits>
#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase1_megabatch_hybrid_and_ple() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    // 1. Smart default PLE cache sizing based on host RAM (64 MiB >= 24 GiB, 8 MiB < 24 GiB)
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(8ull << 30) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(16ull << 30) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram((24ull << 30) - 1ull) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(24ull << 30) == 64u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(30ull << 30) == 64u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(64ull << 30) == 64u);

    // 2. Dynamic mega-batch sizing up to 16384 tokens
    {
        const auto p8k = compute_prefill_megabatch_plan(8406u, 2800u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(p8k.mega_batch == 8406u);
        EXTENSA_ASSERT(p8k.dense_tile == 256u);
        EXTENSA_ASSERT(p8k.n_borrow_slots + 64u <= 2800u);
        EXTENSA_ASSERT(p8k.n_borrow_slots <= 650u);  // compact borrowing thanks to aliased mixed_16 + 4 stage bufs

        const auto p16k = compute_prefill_megabatch_plan(16384u, 2800u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(p16k.mega_batch == 16384u);
        EXTENSA_ASSERT(p16k.dense_tile == 256u);
        EXTENSA_ASSERT(p16k.n_borrow_slots + 64u <= 2800u);

        // Tight VRAM gracefully scales mega_batch down while preserving >= 64 resident slots
        const auto ptight = compute_prefill_megabatch_plan(16384u, 520u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(ptight.mega_batch >= 2048u && ptight.mega_batch < 16384u);
        EXTENSA_ASSERT(ptight.n_borrow_slots + 64u <= 520u);

        // Tiny VRAM pool safely signals fallback (mega_batch == 0)
        const auto ptiny = compute_prefill_megabatch_plan(4096u, 64u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(ptiny.mega_batch == 0u);
    }

    // 3. Hybrid CPU + GPU prefill MoE split planner
    {
        constexpr uint32_t kNMiss = 190u;
        std::vector<uint32_t> cnts(kNMiss);
        for (uint32_t i = 0; i < kNMiss; ++i) {
            // Realistic skewed routing distribution for B=8406 (tail 10..150, heavy 200..900)
            cnts[i] = (i < 80u) ? (10u + i * 2u) : (180u + (i - 80u) * 5u);
        }
        const auto s_off = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.0f, false);
        EXTENSA_ASSERT(s_off.cpu_experts == 0u && s_off.gpu_experts == kNMiss && s_off.cpu_pairs == 0u);

        const auto s_all = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 1.0f, false);
        EXTENSA_ASSERT(s_all.cpu_experts == kNMiss && s_all.gpu_experts == 0u && s_all.gpu_pairs == 0u);

        const auto s_exp = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.40f, false);
        EXTENSA_ASSERT(s_exp.cpu_experts == 76u && s_exp.gpu_experts == 114u);

        const auto s_auto_page = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, false, false);
        EXTENSA_ASSERT(s_auto_page.cpu_experts >= 30u && s_auto_page.cpu_experts <= 95u);
        EXTENSA_ASSERT(s_auto_page.cpu_experts + s_auto_page.gpu_experts == kNMiss);

        const auto s_auto_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, false, true);
        EXTENSA_ASSERT(s_auto_pin.cpu_experts <= 48u && s_auto_pin.cpu_experts <= s_auto_page.cpu_experts);
        EXTENSA_ASSERT(s_auto_pin.cpu_experts + s_auto_pin.gpu_experts == kNMiss);

        const auto s_auto_fp4 = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, true, false);
        EXTENSA_ASSERT(s_auto_fp4.cpu_experts > 0u && s_auto_fp4.cpu_experts <= s_auto_page.cpu_experts);

        // On pinned RAM + Blackwell FP4 TC at batch >= 1024, auto split keeps 100% of misses on GPU (0 CPU round-trip).
        const auto s_auto_fp4_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, true, true);
        EXTENSA_ASSERT(s_auto_fp4_pin.cpu_experts == 0u && s_auto_fp4_pin.gpu_experts == kNMiss);
        // Explicit user override still takes precedence even on pinned FP4 TC.
        const auto s_exp_fp4_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.25f, true, true);
        EXTENSA_ASSERT(s_exp_fp4_pin.cpu_experts > 0u && s_exp_fp4_pin.cpu_experts + s_exp_fp4_pin.gpu_experts == kNMiss);
    }

    // 4. CpuNvfp4Pool::run_prefill_misses exact parity vs run_grouped_misses (small B)
    //    AND hybrid CPU + GPU split accumulation parity on B=96 (> 64 & > 32!) with cnt > 64!
    {
        constexpr uint32_t H = 256u, I = 128u, n_exps = 6u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(20261209u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(16, 72);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
        for (uint32_t s = 0; s < n_exps; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            auto* m = reinterpret_cast<float*>(p + meta_off);
            for (int k = 0; k < 6; ++k) m[k] = 0.02f;
        }

        ops::CpuNvfp4Pool pool;
        pool.init(8);

        // 4a. Exact bit-for-bit parity vs run_grouped_misses across cnt in {1, 2, 3, 4, 7, 15}
        {
            constexpr uint32_t B_sm = 16u;
            std::vector<float> h_x(B_sm * H);
            for (float& v : h_x) v = nd(rng);
            const uint32_t cnts[n_exps] = {1u, 2u, 3u, 4u, 7u, 15u};
            uint32_t offs[n_exps];
            const uint8_t* ptrs[n_exps];
            std::vector<uint32_t> ptok;
            std::vector<float> pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                ptrs[e] = h_slots.data() + e * slot_bytes;
                offs[e] = static_cast<uint32_t>(ptok.size());
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    ptok.push_back((e * 3u + k) % B_sm);
                    pw.push_back(0.1f + 0.02f * static_cast<float>(e));
                }
            }
            std::vector<float> out_ref(B_sm * H, -1.0f), out_pf(B_sm * H, -2.0f);
            pool.run_grouped_misses(ptrs, offs, cnts, n_exps, ptok.data(), pw.data(), h_x.data(), out_ref.data(),
                                    B_sm, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            pool.run_prefill_misses(ptrs, offs, cnts, n_exps, ptok.data(), pw.data(), static_cast<uint32_t>(ptok.size()),
                                    h_x.data(), out_pf.data(), B_sm, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_pf[i]));
            }
            EXTENSA_ASSERT_MSG(max_diff < 1e-5f, "run_prefill_misses diverged from run_grouped_misses");
        }

        // 4b. Large batch B=96 (> 64, > 32) hybrid split (3 low-cnt experts on CPU + 3 high-cnt experts on GPU, incl. cnt=73 > 64!)
        //     combined via add_gated_shared_batch(has_cpu_mask=0xFFFFFFFFu) vs 100%-GPU reference!
        {
            constexpr uint32_t B_lg = 96u;
            std::vector<float> h_x(B_lg * H), h_shared(B_lg * H), h_sgate(B_lg);
            for (float& v : h_x) v = nd(rng);
            for (float& v : h_shared) v = nd(rng);
            for (float& v : h_sgate) v = nd(rng);

            const uint32_t cnts[n_exps] = {1u, 5u, 29u, 41u, 65u, 73u};  // first 3 -> CPU, last 3 -> GPU
            std::vector<uint32_t> all_ptok, cpu_ptok, gpu_ptok;
            std::vector<float> all_pw, cpu_pw, gpu_pw;
            std::vector<uint32_t> all_off(n_exps), cpu_off(3), gpu_off(3);
            std::vector<uint32_t> all_cnt(n_exps), cpu_cnt(3), gpu_cnt(3);
            std::vector<const uint8_t*> cpu_ptrs(3);

            for (uint32_t e = 0; e < n_exps; ++e) {
                all_off[e] = static_cast<uint32_t>(all_ptok.size());
                all_cnt[e] = cnts[e];
                if (e < 3u) {
                    cpu_ptrs[e] = h_slots.data() + e * slot_bytes;
                    cpu_off[e] = static_cast<uint32_t>(cpu_ptok.size());
                    cpu_cnt[e] = cnts[e];
                } else {
                    gpu_off[e - 3u] = static_cast<uint32_t>(gpu_ptok.size());
                    gpu_cnt[e - 3u] = cnts[e];
                }
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    const uint32_t tok = (e * 17u + k * 5u) % B_lg;
                    const float w = 0.08f + 0.03f * static_cast<float>(e);
                    all_ptok.push_back(tok);
                    all_pw.push_back(w);
                    if (e < 3u) {
                        cpu_ptok.push_back(tok);
                        cpu_pw.push_back(w);
                    } else {
                        gpu_ptok.push_back(tok);
                        gpu_pw.push_back(w);
                    }
                }
            }

            std::vector<float> h_cpu_out(B_lg * H, -99.0f), h_cpu_out2(B_lg * H, -88.0f);
            pool.run_prefill_misses(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                    cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                    h_x.data(), h_cpu_out.data(), B_lg, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            pool.run_prefill_misses(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                    cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                    h_x.data(), h_cpu_out2.data(), B_lg, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            EXTENSA_ASSERT(h_cpu_out == h_cpu_out2);

            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(all_ptok.size() * I * 4ull, 256));
            auto* d_out_ref = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_out_hyb = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_cpu_out = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_shared = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_sgate = static_cast<float*>(arena.alloc(B_lg * 4ull, 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(all_ptok.size() * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(all_pw.size() * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_shared, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sgate, h_sgate.data(), h_sgate.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cpu_out, h_cpu_out.data(), h_cpu_out.size() * 4ull, err), err.c_str());

            // 100% GPU reference
            std::vector<const uint8_t*> d_all_ptrs(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) d_all_ptrs[e] = d_cache + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_all_ptrs.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, all_off.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, all_cnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, all_ptok.data(), all_ptok.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, all_pw.data(), all_pw.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_ref, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_out_ref, d_shared, d_sgate, nullptr, 0xFFFFFFFFu, 0u, H, B_lg, nullptr, err),
                               err.c_str());

            // Hybrid: GPU runs experts 3..5, CPU ran experts 0..2, fused via add_gated_shared_batch(has_cpu_mask=0xFFFFFFFFu)!
            std::vector<const uint8_t*> d_gpu_ptrs(3);
            for (uint32_t i = 0; i < 3u; ++i) d_gpu_ptrs[i] = d_cache + (i + 3u) * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_gpu_ptrs.data(), 3u * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, gpu_off.data(), 3u * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, gpu_cnt.data(), 3u * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, gpu_ptok.data(), gpu_ptok.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, gpu_pw.data(), gpu_pw.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, 3u, d_ptok, d_pw,
                                   d_x, d_inter, d_out_hyb, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_out_hyb, d_shared, d_sgate, d_cpu_out, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_lg, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_ref(B_lg * H), h_hyb(B_lg * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, h_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hyb.data(), d_out_hyb, h_hyb.size() * 4ull, err), err.c_str());
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const float d = std::fabs(h_ref[i] - h_hyb[i]);
                max_abs = std::max(max_abs, d);
                sum_sq_err += static_cast<double>(d) * d;
                sum_sq_ref += static_cast<double>(h_ref[i]) * h_ref[i];
            }
            const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            EXTENSA_ASSERT_MSG(rel_l2 < 1e-2, "hybrid CPU+GPU prefill MoE accumulation diverged from 100%-GPU reference");

            // 4c. Compact BF16-in / FP16-out hybrid CPU path + add_gated_shared_batch_f16_cpu parity!
            std::vector<uint16_t> h_x_bf16(B_lg * H), h_cpu_out_f16(B_lg * H, 0u);
            for (size_t i = 0; i < h_x.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &h_x[i], 4);
                h_x_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            pool.run_prefill_misses_bf16_f16(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                             cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                             h_x_bf16.data(), h_cpu_out_f16.data(), B_lg, H, I,
                                             g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            auto* d_cpu_f16 = reinterpret_cast<uint16_t*>(d_cpu_out);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cpu_f16, h_cpu_out_f16.data(), h_cpu_out_f16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, 3u, d_ptok, d_pw,
                                   d_x, d_inter, d_out_hyb, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch_f16_cpu(
                                   d_out_hyb, d_shared, d_sgate, d_cpu_f16, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_lg, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> h_hyb16(B_lg * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hyb16.data(), d_out_hyb, h_hyb16.size() * 4ull, err), err.c_str());
            double sq_e16 = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const double d = static_cast<double>(h_ref[i]) - static_cast<double>(h_hyb16[i]);
                sq_e16 += d * d;
            }
            const double rel_l2_16 = std::sqrt(sq_e16 / std::max(sum_sq_ref, 1e-12));
            std::printf("[PASS] prefill_phase1_megabatch_hybrid_and_ple (B=96 f32_rel=%.4f bf16_f16_rel=%.4f max_abs=%.2e)\n",
                        rel_l2, rel_l2_16, max_abs);
            EXTENSA_ASSERT_MSG(rel_l2_16 < 1.5e-2, "BF16/FP16 hybrid CPU+GPU prefill MoE diverged from 100%-GPU reference");
        }
        pool.shutdown();
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase2_fp4_tc_hc_and_qsa() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    auto compute_rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got, float& out_max_abs) -> double {
        double num = 0.0, den = 0.0;
        float mx = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            mx = std::max(mx, static_cast<float>(std::fabs(d)));
        }
        out_max_abs = mx;
        return std::sqrt(num / std::max(den, 1e-12));
    };

    // 1. Blackwell sm_120a W4A4 FP4 Tensor Core grouped MoE parity (mixed cnt<32 + cnt>=32, pure cnt>=32,
    //    distinct gate/up/down scale2 to catch cross-warp scale2 bugs, and exact-E2M1 input check!)
    double fp4_mixed_rel = -1.0;
    double fp4_pure_rel = -1.0;
    double fp4_exactx_rel = -1.0;
    if (ops::prefill_fp4_tc_enabled()) {
        constexpr uint32_t B = 64u, H = 256u, I = 128u, n_exps = 4u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(202612092u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(18, 70);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
        for (uint32_t s = 0; s < n_exps; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            // Distinct gate/up/down weight_scale2 (ExpertMetaPod: g_w2, g_in, u_w2, u_in, d_w2, d_in)
            auto* m = reinterpret_cast<float*>(p + meta_off);
            m[0] = 0.021f + 0.004f * static_cast<float>(s);  // gate_weight_scale2
            m[1] = 1.0f;                                      // gate_input_scale
            m[2] = 0.067f + 0.009f * static_cast<float>(s);  // up_weight_scale2 (distinct from gate!)
            m[3] = 1.0f;                                      // up_input_scale
            m[4] = 0.033f + 0.005f * static_cast<float>(s);  // down_weight_scale2
            m[5] = 1.0f;                                      // down_input_scale
        }
        std::vector<float> h_x(B * H);
        for (float& v : h_x) v = nd(rng);
        static constexpr float kE2M1Levels[15] = {
            -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
        };
        std::uniform_int_distribution<int> e2m1_dist(0, 14);
        std::vector<float> h_x_exact(B * H);
        for (uint32_t r = 0; r < B; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                h_x_exact[r * H + c] = kE2M1Levels[e2m1_dist(rng)] * 0.125f;
            }
            // Pin one element per group-16 to +/-0.75 so row_sc and group sc are exact powers of 2 -> 0 x-quant error!
            for (uint32_t g = 0; g < (H >> 4); ++g) {
                h_x_exact[r * H + g * 16u] = ((r + g) & 1u) ? 0.75f : -0.75f;
            }
        }

        auto run_case = [&](const std::vector<float>& x_in, const uint32_t cnts[4], bool has_small) -> double {
            std::vector<uint32_t> uoff(n_exps), ucnt(n_exps), ptok;
            std::vector<float> pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                uoff[e] = static_cast<uint32_t>(ptok.size());
                ucnt[e] = cnts[e];
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    ptok.push_back((e * 13u + k) % B);
                    pw.push_back(0.12f + 0.04f * static_cast<float>(e));
                }
            }
            const uint32_t tot_p = static_cast<uint32_t>(ptok.size());
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(x_in.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(x_in.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(tot_p * I * 4ull, 256));
            auto* d_out_w4a16 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
            auto* d_out_w4a4 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(B, H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(tot_p, I), 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(tot_p * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(tot_p * 4ull, 256));

            std::vector<const uint8_t*> d_ptrs(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) d_ptrs[e] = d_cache + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, x_in.data(), x_in.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), tot_p * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), tot_p * 4ull, err), err.c_str());

            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_w4a16, B, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_w4a4, B, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false, nullptr, 0.0f, 0.0f,
                                   d_x_fp4, false, d_i_fp4, tot_p, has_small, /*force_fp4_tc=*/true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> href(B * H), hgot(B * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_out_w4a16, href.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hgot.data(), d_out_w4a4, hgot.size() * 4ull, err), err.c_str());
            float mx = 0.0f;
            return compute_rel_l2(href, hgot, mx);
        };

        const uint32_t mixed_cnts[4] = {12u, 32u, 48u, 64u};
        const uint32_t pure_cnts[4] = {32u, 40u, 48u, 64u};
        fp4_mixed_rel = run_case(h_x, mixed_cnts, true);
        fp4_pure_rel = run_case(h_x, pure_cnts, false);
        fp4_exactx_rel = run_case(h_x_exact, pure_cnts, false);
        std::printf("  [diag] fp4_tc rel_l2 vs W4A16: mixed=%.4f pure=%.4f exact_x=%.4f\n",
                    fp4_mixed_rel, fp4_pure_rel, fp4_exactx_rel);
        // 3-GEMM random-Gaussian W4A4 SwiGLU compounds x->E2M1 (~10.5% on Gate & Up) + inter->E2M1 (~12%) -> ~0.18-0.21;
        // exact-E2M1 x eliminates Gate+Up input error so only inter->E2M1 (~0.10-0.13) remains!
        EXTENSA_ASSERT_MSG(fp4_exactx_rel < 0.16, "W4A4 FP4 TC exact-E2M1-input MoE diverged from W4A16 reference");
        EXTENSA_ASSERT_MSG(fp4_mixed_rel < 0.25, "W4A4 FP4 TC mixed-cnt MoE diverged from W4A16 reference");
        EXTENSA_ASSERT_MSG(fp4_pure_rel < 0.25, "W4A4 FP4 TC pure-cnt>=32 MoE diverged from W4A16 reference");

        // 1b. Boundary cnt sweeps:
        //     - N=64 sweep: {1, 7, 8, 15, 16, 31, 32, 63, 64, 129} (avg=37 -> N=64 path + <8 W4A16 fallback + cnt=8 floor)
        //     - N=128 sweep: {7, 8, 63, 127, 128, 129, 257} (avg=103 >= 96 -> N=128 path + <8 W4A16 fallback + multi-tile t0!)
        {
            const std::vector<uint32_t> n64_cnts = {1u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 129u};
            const std::vector<uint32_t> n128_cnts = {7u, 8u, 63u, 127u, 128u, 129u, 257u};
            auto run_sweep = [&](const char* label, const std::vector<uint32_t>& sweep_cnts, uint32_t sweep_b) {
                const uint32_t kSweepExps = static_cast<uint32_t>(sweep_cnts.size());
                std::vector<uint8_t> sw_slots(kSweepExps * slot_bytes, 0);
                for (uint32_t s = 0u; s < kSweepExps; ++s) {
                    std::memcpy(sw_slots.data() + s * slot_bytes, h_slots.data() + (s % n_exps) * slot_bytes, slot_bytes);
                    auto* m = reinterpret_cast<float*>(sw_slots.data() + s * slot_bytes + meta_off);
                    m[0] = 0.019f + 0.003f * static_cast<float>(s);
                    m[2] = 0.059f + 0.006f * static_cast<float>(s);
                    m[4] = 0.029f + 0.004f * static_cast<float>(s);
                }
                std::vector<float> sw_x(sweep_b * H);
                for (float& v : sw_x) v = nd(rng);
                std::vector<uint32_t> uoff(kSweepExps), ucnt(kSweepExps), ptok;
                std::vector<float> pw;
                for (uint32_t e = 0u; e < kSweepExps; ++e) {
                    uoff[e] = static_cast<uint32_t>(ptok.size());
                    ucnt[e] = sweep_cnts[e];
                    for (uint32_t k = 0u; k < sweep_cnts[e]; ++k) {
                        ptok.push_back((e * 17u + k) % sweep_b);
                        pw.push_back(0.11f + 0.03f * static_cast<float>(e));
                    }
                }
                const uint32_t tot_p = static_cast<uint32_t>(ptok.size());
                VramArena arena;
                EXTENSA_ASSERT_MSG(arena.init(24ull << 20, err), err.c_str());
                auto* d_cache = static_cast<uint8_t*>(arena.alloc(sw_slots.size(), 256));
                auto* d_x = static_cast<float*>(arena.alloc(sw_x.size() * 4ull, 256));
                auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(sw_x.size() * 2ull, 256));
                auto* d_inter = static_cast<float*>(arena.alloc(tot_p * I * 4ull, 256));
                auto* d_out_ref = static_cast<float*>(arena.alloc(sweep_b * H * 4ull, 256));
                auto* d_out_got = static_cast<float*>(arena.alloc(sweep_b * H * 4ull, 256));
                auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(sweep_b, H), 256));
                auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(tot_p, I), 256));
                auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(kSweepExps * sizeof(uint8_t*), 256));
                auto* d_uoff = static_cast<uint32_t*>(arena.alloc(kSweepExps * 4ull, 256));
                auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(kSweepExps * 4ull, 256));
                auto* d_ptok = static_cast<uint32_t*>(arena.alloc(tot_p * 4ull, 256));
                auto* d_pw = static_cast<float*>(arena.alloc(tot_p * 4ull, 256));

                std::vector<const uint8_t*> d_ptrs(kSweepExps);
                for (uint32_t e = 0u; e < kSweepExps; ++e) d_ptrs[e] = d_cache + e * slot_bytes;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, sw_slots.data(), sw_slots.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, sw_x.data(), sw_x.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), kSweepExps * sizeof(uint8_t*), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), kSweepExps * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), kSweepExps * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), tot_p * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), tot_p * 4ull, err), err.c_str());

                for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
                    const float gsc = (sc_mode == 1) ? 7.0f : 0.0f;
                    const float usc = (sc_mode == 1) ? 7.0f : 0.0f;
                    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                           d_uslots, d_uoff, d_ucnt, kSweepExps, d_ptok, d_pw,
                                           d_x, d_inter, d_out_ref, sweep_b, H, I,
                                           g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                           nullptr, err, true, d_xf16, false, nullptr, gsc, usc),
                                       err.c_str());
                    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                           d_uslots, d_uoff, d_ucnt, kSweepExps, d_ptok, d_pw,
                                           d_x, d_inter, d_out_got, sweep_b, H, I,
                                           g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                           nullptr, err, true, d_xf16, false, nullptr, gsc, usc,
                                           d_x_fp4, false, d_i_fp4, tot_p, /*wave_has_small_cnt=*/true, /*force_fp4_tc=*/true),
                                       err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                    std::vector<float> href(sweep_b * H), hgot(sweep_b * H);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_out_ref, href.size() * 4ull, err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hgot.data(), d_out_got, hgot.size() * 4ull, err), err.c_str());
                    float mx = 0.0f;
                    const double rel = compute_rel_l2(href, hgot, mx);
                    std::printf("  [diag] fp4_tc boundary sweep (%s) softcap=%d: rel_l2=%.4f max_abs=%.4f\n",
                                label, sc_mode, rel, mx);
                    EXTENSA_ASSERT_MSG(rel < 0.25, "W4A4 FP4 TC boundary cnt sweep diverged from W4A16 reference");
                }
            };
            run_sweep("n64 {1,7,8,15,16,31,32,63,64,129}", n64_cnts, 136u);
            run_sweep("n128 {7,8,63,127,128,129,257}", n128_cnts, 264u);
        }

        // 1c. Production-scale MoE micro-benchmark & parity: 32 experts x cnt=256 (B=8192, H=2048, I=512),
        //     timing wide-tile FP4 TC with prequantized activations.
        {
            constexpr uint32_t kBM_E = 32u;
            constexpr uint32_t kBM_Cnt = 256u;
            constexpr uint32_t kBM_B = 8192u;
            constexpr uint32_t kBM_H = S::kHiddenSize;   // 2048
            constexpr uint32_t kBM_I = S::kMoeInter;     // 512
            constexpr uint32_t kBM_Pairs = kBM_E * kBM_Cnt;  // 8192
            constexpr uint64_t kSlotB = S::kExpertSlotBytes;

            // Fast deterministic init (< 20 ms on CPU)
            std::vector<uint8_t> h_exp_slots(static_cast<size_t>(kBM_E) * kSlotB, 0);
            uint32_t lcg = 0x9E3779B9u;
            auto next_u32 = [&]() -> uint32_t {
                lcg = lcg * 1664525u + 1013904223u;
                return lcg;
            };
            // Populate expert 0 with random bytes + valid UE4M3 scales, then stamp across 32 experts with distinct meta scales
            {
                uint8_t* p0 = h_exp_slots.data();
                auto fill_data = [&](uint64_t off_b, uint64_t len) {
                    auto* u32 = reinterpret_cast<uint32_t*>(p0 + off_b);
                    for (uint64_t i = 0; i < len / 4ull; ++i) u32[i] = next_u32();
                };
                auto fill_sc = [&](uint64_t off_b, uint64_t len) {
                    for (uint64_t i = 0; i < len; ++i) p0[off_b + i] = static_cast<uint8_t>(24u + (next_u32() & 31u));
                };
                fill_data(S::kGateDataOff, S::kGateDataBytes);
                fill_sc(S::kGateScaleOff, S::kGateScaleBytes);
                fill_data(S::kUpDataOff, S::kUpDataBytes);
                fill_sc(S::kUpScaleOff, S::kUpScaleBytes);
                fill_data(S::kDownDataOff, S::kDownDataBytes);
                fill_sc(S::kDownScaleOff, S::kDownScaleBytes);
                for (uint32_t e = 1u; e < kBM_E; ++e) {
                    std::memcpy(h_exp_slots.data() + static_cast<size_t>(e) * kSlotB, p0, kSlotB);
                }
                for (uint32_t e = 0u; e < kBM_E; ++e) {
                    auto* m = reinterpret_cast<float*>(h_exp_slots.data() + static_cast<size_t>(e) * kSlotB + S::kMetaOff);
                    m[0] = 0.015f + 0.0005f * static_cast<float>(e);
                    m[1] = 1.0f;
                    m[2] = 0.025f + 0.0007f * static_cast<float>(e);
                    m[3] = 1.0f;
                    m[4] = 0.018f + 0.0004f * static_cast<float>(e);
                    m[5] = 1.0f;
                }
            }
            std::vector<float> h_bm_x(static_cast<size_t>(kBM_B) * kBM_H);
            for (size_t i = 0; i < h_bm_x.size(); ++i) {
                h_bm_x[i] = (static_cast<float>(next_u32() & 1023u) * (1.0f / 512.0f) - 1.0f) * 0.45f;
            }
            std::vector<uint32_t> uoff(kBM_E), ucnt(kBM_E, kBM_Cnt), ptok(kBM_Pairs);
            std::vector<float> pw(kBM_Pairs);
            for (uint32_t e = 0u; e < kBM_E; ++e) {
                uoff[e] = e * kBM_Cnt;
                for (uint32_t k = 0u; k < kBM_Cnt; ++k) {
                    ptok[e * kBM_Cnt + k] = (e * 251u + k * 31u) % kBM_B;
                    pw[e * kBM_Cnt + k] = 0.125f + 0.002f * static_cast<float>(e);
                }
            }

            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(360ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_exp_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(h_bm_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_bm_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kBM_Pairs) * kBM_I * 2ull, 256));
            auto* d_out_new = static_cast<float*>(arena.alloc(h_bm_x.size() * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(kBM_B, kBM_H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(kBM_Pairs, kBM_I), 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(kBM_E * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(kBM_E * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(kBM_E * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(kBM_Pairs * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(kBM_Pairs * 4ull, 256));

            std::vector<const uint8_t*> d_ptrs(kBM_E);
            for (uint32_t e = 0u; e < kBM_E; ++e) d_ptrs[e] = d_cache + static_cast<size_t>(e) * kSlotB;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_exp_slots.data(), h_exp_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_bm_x.data(), h_bm_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), kBM_E * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), kBM_E * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), kBM_E * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), kBM_Pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), kBM_Pairs * 4ull, err), err.c_str());

            auto run_one = [&](float* out_p, bool x_ready) {
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                       d_uslots, d_uoff, d_ucnt, kBM_E, d_ptok, d_pw,
                                       d_x, d_inter, out_p, kBM_B, kBM_H, kBM_I,
                                       S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                                       S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                                       nullptr, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/true,
                                       nullptr, 0.0f, 0.0f,
                                       d_x_fp4, /*x_fp4_ready=*/x_ready, d_i_fp4, kBM_Pairs,
                                       /*wave_has_small_cnt=*/false, /*force_fp4_tc=*/true),
                                   err.c_str());
            };

            constexpr int kIters = 10;
            EXTENSA_ASSERT(ops::prefill_fp4_tc_min_cnt() == 8u);
            run_one(d_out_new, false);  // warmup and quantize activations
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const auto t_new0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) run_one(d_out_new, true);
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const double new_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_new0).count() / kIters;

            std::vector<float> h_new(static_cast<size_t>(kBM_B) * kBM_H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_new.data(), d_out_new, h_new.size() * 4ull, err), err.c_str());
            const double flops = 3.0 * 2.0 * static_cast<double>(kBM_Pairs) * kBM_H * kBM_I;
            const double new_tflops = flops / (new_ms * 1e9);
            std::printf("  [bench] fp4_tc MoE (32 exp x cnt=256, B=8192, H=2048, I=512): "
                        "%.3f ms (%.1f TFLOPS)\n", new_ms, new_tflops);
            for (float v : h_new) EXTENSA_ASSERT(std::isfinite(v));
        }
    }

    // 2. Fused Phase 2 HC kernels parity (register-cached RMSNorm+BF16, gr_down_silu_to_bf16, gemm_bf16_raw_to_bf16,
    //    gr_pre_gated_mix_bf16_gate, vectorized gr_post_residual) vs original FP32 HC path!
    double hc_rel = 0.0;
    float res_max_abs = 0.0f;
    {
        constexpr uint32_t B = 32u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim, LR = S::kHcLowRank;
        std::mt19937 rng(202612093u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_R(B * D), h_bo(B * H), h_inj(B * HC), h_gamma(D);
        std::vector<uint16_t> h_wdown(LR * D), h_wup(D * LR);
        for (float& v : h_R) v = nd(rng);
        for (float& v : h_bo) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_gamma) v = 0.8f + 0.2f * nd(rng);
        auto f2b = [](float v) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        for (uint16_t& v : h_wdown) v = f2b(nd(rng) * 0.05f);
        for (uint16_t& v : h_wup) v = f2b(nd(rng) * 0.05f);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R_new = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_bo = static_cast<float*>(arena.alloc(h_bo.size() * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(h_inj.size() * 4ull, 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(h_gamma.size() * 4ull, 256));
        auto* d_wdown = static_cast<uint16_t*>(arena.alloc(h_wdown.size() * 2ull, 256));
        auto* d_wup = static_cast<uint16_t*>(arena.alloc(h_wup.size() * 2ull, 256));
        auto* d_xn_ref = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_xn_new = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_xbf16 = static_cast<uint16_t*>(arena.alloc(B * D * 2ull, 256));
        auto* d_lo = static_cast<float*>(arena.alloc(B * LR * 4ull, 256));
        auto* d_gate_f32 = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_gate_bf16 = static_cast<uint16_t*>(arena.alloc(B * D * 2ull, 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_mix_new = static_cast<float*>(arena.alloc(B * H * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_new, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wdown, h_wdown.data(), h_wdown.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wup, h_wup.data(), h_wup.size() * 2ull, err), err.c_str());

        // Reference pipeline
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(
                               d_R_ref, d_bo, d_inj, d_gamma, d_xn_ref, H, HC, 1e-6f, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_xn_ref, d_xbf16, B * D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wdown, d_xbf16, d_lo, B, LR, D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_lo, d_xbf16, B * LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wup, d_xbf16, d_gate_f32, B, D, LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix(d_xn_ref, d_gate_f32, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        // New fused BF16 HC pipeline
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(
                               d_R_new, d_bo, d_inj, d_gamma, d_xn_new, H, HC, 1e-6f, nullptr, err, B, d_xbf16), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wdown, d_xbf16, d_lo, B, LR, D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_down_silu_to_bf16(d_lo, d_xbf16, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw_to_bf16(d_wup, d_xbf16, d_gate_bf16, B, D, LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(d_xn_new, d_gate_bf16, d_mix_new, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual(d_R_new, d_bo, d_inj, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> m_ref(B * H), m_new(B * H), r_ref(B * D), r_new(B * D);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(m_ref.data(), d_mix_ref, m_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(m_new.data(), d_mix_new, m_new.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_new.data(), d_R_new, r_new.size() * 4ull, err), err.c_str());
        float mx_hc = 0.0f;
        hc_rel = compute_rel_l2(m_ref, m_new, mx_hc);
        EXTENSA_ASSERT_MSG(hc_rel < 5e-3, "Fused BF16 HC pipeline diverged from FP32 reference");

        // Verify float4 gr_post_residual against scalar formula on top of d_R_ref!
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < HC; ++c) {
                const float w = 2.0f / (1.0f + std::exp(-h_inj[b * HC + c] / static_cast<float>(HC)));
                for (uint32_t d = 0; d < H; ++d) {
                    const size_t ri = (static_cast<size_t>(b) * HC + c) * H + d;
                    const float exp_v = r_ref[ri] + h_bo[b * H + d] * w;
                    res_max_abs = std::max(res_max_abs, std::fabs(r_new[ri] - exp_v));
                }
            }
        }
        EXTENSA_ASSERT_MSG(res_max_abs < 1e-5f, "Vectorized gr_post_residual diverged from scalar reference");
        blas.release();
    }

    // 3. Prefill QSA kernels parity: parallel append_k (non-aligned base_pos=3, batch=37),
    //    2D-grid scores_full_batch=true indexer select (bit-exact vs false),
    //    2-query-per-CTA dense INT4 TC (odd batch=33), and fused sparse INT4 TC (batch=32)!
    double qsa_dense_tc_rel = 0.0, qsa_dense_sc_rel = 0.0;
    double qsa_sparse_tc_rel = 0.0, qsa_sparse_sc_rel = 0.0;
    {
        constexpr uint32_t h_q = S::kQsaQHeads, h_kv = S::kQsaKvHeads, hd = S::kQsaHeadDim;
        constexpr uint32_t n_rot = S::kQsaRopeDim, idx_h = S::kIdxQHeads, idx_d = S::kIdxHeadDim;
        constexpr uint32_t idx_proj = S::kIdxProjOut;
        constexpr uint32_t kTotalPos = 192u;
        constexpr int32_t kBudget = 64;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        // Allocate 1 paged QSA layer (pages cover 256 tokens -> 1 page!)
        const uint64_t pg_bytes = kernels::QsaKvView::kQ4PageBytes;
        auto* d_pg = static_cast<uint8_t*>(arena.alloc(pg_bytes, 256));
        auto* d_pg_arr = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*) * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_pg, pg_bytes, err), err.c_str());
        uint8_t* h_pg_ptrs[4] = {d_pg, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg_arr, h_pg_ptrs, sizeof(h_pg_ptrs), err), err.c_str());
        kernels::QsaKvView kv{};
        kv.pages = d_pg_arr;
        kv.idx_pages = nullptr;
        kv.layer_idx = 0u;
        kv.q4_kv = true;
        kv.idx_fp8 = true;

        std::mt19937 rng(202612094u);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> h_qf(kTotalPos * h_q * 2u * hd), h_ki(kTotalPos * h_kv * hd), h_vi(kTotalPos * h_kv * hd);
        std::vector<float> h_iqk(kTotalPos * idx_proj), h_qn(hd, 1.0f), h_kn(hd, 1.0f), h_iqn(idx_d, 1.0f), h_ikn(idx_d, 1.0f);
        for (float& v : h_qf) v = nd(rng);
        for (float& v : h_ki) v = nd(rng);
        for (float& v : h_vi) v = nd(rng);
        for (float& v : h_iqk) v = nd(rng);

        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4ull, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4ull, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4ull, 256));
        auto* d_qo = static_cast<float*>(arena.alloc(kTotalPos * h_q * hd * 4ull, 256));
        auto* d_iqk = static_cast<float*>(arena.alloc(h_iqk.size() * 4ull, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
        auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_pg_ref = static_cast<uint8_t*>(arena.alloc(pg_bytes, 256));
        auto* d_pg_ref_arr = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*) * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_pg_ref, pg_bytes, err), err.c_str());
        uint8_t* h_pg_ref_ptrs[4] = {d_pg_ref, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg_ref_arr, h_pg_ref_ptrs, sizeof(h_pg_ref_ptrs), err), err.c_str());
        kernels::QsaKvView kv_ref = kv;
        kv_ref.pages = d_pg_ref_arr;
        kv_ref.idx_pages = nullptr;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), hd * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), hd * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());

        // Populate all 192 KV slots
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               0, kTotalPos, h_q, h_kv, hd, n_rot, 1e-6f, 1e7, nullptr, err, kv),
                           err.c_str());

        // 3a. Parallel append_k on non-aligned split (3 tokens + 37 tokens + 152 tokens) vs serial 1-by-1!
        for (uint32_t p = 0; p < kTotalPos; ++p) {
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk + static_cast<size_t>(p) * idx_proj, idx_proj, idx_h * idx_d, d_ikn,
                                   d_tail_ref, nullptr, static_cast<int32_t>(p), 1u, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, nullptr, err, kv_ref),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               0, 3u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk + 3u * idx_proj, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               3, 37u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk + 40u * idx_proj, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               40, kTotalPos - 40u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint8_t> pg_par(pg_bytes), pg_ser(pg_bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(pg_par.data(), d_pg, pg_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(pg_ser.data(), d_pg_ref, pg_bytes, err), err.c_str());
        const size_t idx_fp8_off = kernels::QsaKvView::kQ4IdxPoolOff;
        const size_t idx_fp8_bytes = kernels::QsaKvView::kIdxFp8LayerStride;
        EXTENSA_ASSERT_MSG(std::memcmp(pg_par.data() + idx_fp8_off, pg_ser.data() + idx_fp8_off, idx_fp8_bytes) == 0,
                           "Parallel qsa_indexer_append_k_prefill_par diverged from serial append_k");

        // 3b. 2D-grid scores_full_batch=true indexer select vs scores_full_batch=false (bit-exact cells!)
        constexpr uint32_t kSelB = 32u;
        constexpr int32_t kSelBase = 96;
        constexpr uint32_t kScoreStride = 64u;
        auto* d_scores = static_cast<float*>(arena.alloc(kSelB * kScoreStride * 4ull, 256));
        auto* d_cells_loop = static_cast<int32_t*>(arena.alloc(kSelB * kBudget * 4ull, 256));
        auto* d_cells_2d = static_cast<int32_t*>(arena.alloc(kSelB * kBudget * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk + static_cast<size_t>(kSelBase) * idx_proj, idx_proj, d_iqn, nullptr,
                               d_scores, kScoreStride, d_cells_loop, kSelBase, kSelB, kBudget,
                               idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv, 0u, 0, nullptr, false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk + static_cast<size_t>(kSelBase) * idx_proj, idx_proj, d_iqn, nullptr,
                               d_scores, kScoreStride, d_cells_2d, kSelBase, kSelB, kBudget,
                               idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv, 0u, 0, nullptr, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> c_loop(kSelB * kBudget), c_2d(kSelB * kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c_loop.data(), d_cells_loop, c_loop.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c_2d.data(), d_cells_2d, c_2d.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(c_loop == c_2d, "2D-grid scores_full_batch=true indexer diverged from chunked loop");

        // 3c. 2-query-per-CTA dense INT4 TC (odd batch=33, base_pos=15) vs 1-split FP8-TC AND scalar INT4 references!
        constexpr uint32_t kDenseB = 33u;
        constexpr int32_t kDenseBase = 15;
        // 1-split scratch aligns 32-token FP8 P-quantization tile boundaries with single-pass prefill kernels.
        constexpr uint32_t kSplitFloats = h_q * kernels::QsaKvView::kSplitStrideFloats;
        auto* d_split = static_cast<float*>(arena.alloc(kSplitFloats * 4ull, 256));
        auto* d_out_new = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        auto* d_out_tc = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo + static_cast<size_t>(kDenseBase) * h_q * hd,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kDenseBase) * h_q * 2u * hd,
                               d_out_new, kDenseBase, kDenseB, h_q, h_kv, hd, nullptr, err, nullptr, 0, kv),
                           err.c_str());
        for (uint32_t s = 0; s < kDenseB; ++s) {
            const uint32_t p = static_cast<uint32_t>(kDenseBase) + s;
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   nullptr, d_out_tc + static_cast<size_t>(s) * h_q * hd,
                                   static_cast<int32_t>(p + 1u), h_q, h_kv, hd, nullptr, err, kv, d_split, kSplitFloats),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   nullptr, d_out_ref + static_cast<size_t>(s) * h_q * hd,
                                   static_cast<int32_t>(p + 1u), h_q, h_kv, hd, nullptr, err, kv),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> od_tc(kDenseB * h_q * hd), od_ref(kDenseB * h_q * hd), od_new(kDenseB * h_q * hd);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_tc.data(), d_out_tc, od_tc.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_ref.data(), d_out_ref, od_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_new.data(), d_out_new, od_new.size() * 4ull, err), err.c_str());
        float mx_dt = 0.0f, mx_ds = 0.0f;
        qsa_dense_tc_rel = compute_rel_l2(od_tc, od_new, mx_dt);
        qsa_dense_sc_rel = compute_rel_l2(od_ref, od_new, mx_ds);
        std::printf("  [diag] qsa_dense2q rel_l2: vs_fp8_tc_1sp=%.4e (max=%.2e), vs_scalar=%.4e (max=%.2e)\n",
                    qsa_dense_tc_rel, mx_dt, qsa_dense_sc_rel, mx_ds);
        EXTENSA_ASSERT_MSG(qsa_dense_tc_rel < 5e-3, "qsa_prefill_dense_i4_tc_2q diverged from 1-split FP8-TC reference");
        EXTENSA_ASSERT_MSG(qsa_dense_sc_rel < 5e-2, "qsa_prefill_dense_i4_tc_2q diverged from scalar INT4 reference");

        // 3d. Fused sparse INT4 TC (batch=32, base_pos=96, budget=64) vs 1-split FP8-TC AND scalar INT4 references!
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo + static_cast<size_t>(kSelBase) * h_q * hd,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kSelBase) * h_q * 2u * hd,
                               d_out_new, kSelBase, kSelB, h_q, h_kv, hd, nullptr, err, d_cells_2d, kBudget, kv),
                           err.c_str());
        for (uint32_t s = 0; s < kSelB; ++s) {
            const uint32_t p = static_cast<uint32_t>(kSelBase) + s;
            const uint32_t seq_l = p + 1u;
            const uint32_t tlen = seq_l & 3u;
            const int32_t n_sel = static_cast<int32_t>(((static_cast<uint32_t>(kBudget) - tlen) & ~3u) + tlen);
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   d_cells_2d + static_cast<size_t>(s) * kBudget,
                                   d_out_tc + static_cast<size_t>(s) * h_q * hd,
                                   n_sel, h_q, h_kv, hd, nullptr, err, kv, d_split, kSplitFloats),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   d_cells_2d + static_cast<size_t>(s) * kBudget,
                                   d_out_ref + static_cast<size_t>(s) * h_q * hd,
                                   n_sel, h_q, h_kv, hd, nullptr, err, kv),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> os_tc(kSelB * h_q * hd), os_ref(kSelB * h_q * hd), os_new(kSelB * h_q * hd);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_tc.data(), d_out_tc, os_tc.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_ref.data(), d_out_ref, os_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_new.data(), d_out_new, os_new.size() * 4ull, err), err.c_str());
        float mx_st = 0.0f, mx_ss = 0.0f, mx_1sp = 0.0f;
        qsa_sparse_tc_rel = compute_rel_l2(os_tc, os_new, mx_st);
        qsa_sparse_sc_rel = compute_rel_l2(os_ref, os_new, mx_ss);
        const double qsa_1sp_sc_rel = compute_rel_l2(os_ref, os_tc, mx_1sp);
        std::printf("  [diag] qsa_sparse_2q rel_l2: vs_fp8_tc_1sp=%.4e (max=%.2e), vs_scalar=%.4e (1sp_vs_sc=%.4e, max=%.2e)\n",
                    qsa_sparse_tc_rel, mx_st, qsa_sparse_sc_rel, qsa_1sp_sc_rel, mx_ss);
        // 2Q union-tile sparse merges 2 queries' selected blocks into shared 32-token tiles, shifting FP8-E4M3 P-quant
        // tile boundaries vs 1-split (~1.7e-2 diff between two independent FP8 P-roundings) while matching scalar INT4
        // accuracy identically (|2q_vs_sc - 1sp_vs_sc| < 5e-3)!
        EXTENSA_ASSERT_MSG(qsa_sparse_tc_rel < 3.5e-2, "qsa_prefill_sparse_i4_tc_2q diverged from 1-split FP8-TC reference");
        EXTENSA_ASSERT_MSG(qsa_sparse_sc_rel < 5e-2, "qsa_prefill_sparse_i4_tc_2q diverged from scalar INT4 reference");
        EXTENSA_ASSERT_MSG(std::fabs(qsa_sparse_sc_rel - qsa_1sp_sc_rel) < 5e-3,
                           "qsa_prefill_sparse_i4_tc_2q accuracy vs scalar degraded relative to 1-split FP8-TC");
    }

    std::printf("[PASS] prefill_phase2_fp4_tc_hc_and_qsa (fp4_tc mixed=%.4f pure=%.4f exact_x=%.4f, hc_bf16=%.4e res_max=%.2e, "
                "qsa_dense2q_tc=%.4e/sc=%.4e qsa_sparse_tc=%.4e/sc=%.4e)\n",
                fp4_mixed_rel, fp4_pure_rel, fp4_exactx_rel, hc_rel, res_max_abs,
                qsa_dense_tc_rel, qsa_dense_sc_rel, qsa_sparse_tc_rel, qsa_sparse_sc_rel);
}

void test_prefill_phase7a_fp8_dense_gemm() {
    using namespace extensa;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(stream, err), err.c_str());
    void* d_ws = arena.alloc(16ull << 20, 256);
    EXTENSA_ASSERT_MSG(blas.set_workspace(d_ws, 16ull << 20, err), err.c_str());

    auto compute_rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got, float& max_abs) -> double {
        double num = 0.0, den = 0.0;
        max_abs = 0.0f;
        EXTENSA_ASSERT(ref.size() == got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(got[i]));
            const float d = std::fabs(ref[i] - got[i]);
            if (d > max_abs) max_abs = d;
            num += static_cast<double>(d) * d;
            den += static_cast<double>(ref[i]) * ref[i];
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    };

    auto bf16_to_f32_host = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    std::mt19937 rng(70701u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    double q6_rel = 0.0, fp8_direct_rel = 0.0, mxfp8_rel = 0.0, odd_rel = 0.0;

    // 1. Q6Matrix -> dequant_q6_to_fp8 + quantize_f32_to_fp8_rowwise + gemm_fp8_raw vs BF16 Q6 reference (M=512, N=256, K=2048)
    {
        constexpr uint32_t M = 512u, N = 256u, K = 2048u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);
        // Row 0 = all zeros, Row 1 = tiny subnormal (tests subnormal/zero guards!)
        for (uint32_t k = 0; k < K; ++k) {
            h_x[0u * K + k] = 0.0f;
            h_x[1u * K + k] = 1e-36f;
        }

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Q6Matrix w_q6{};
        w_q6.rows = M;
        w_q6.cols = K;
        w_q6.blocks = static_cast<uint8_t*>(arena.alloc(w_q6.data_bytes(), 256));
        w_q6.row_scales = static_cast<float*>(arena.alloc(w_q6.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16_in, w_q6.blocks, w_q6.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * K * 2ull, 256));
        auto* d_y_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_bf16(w_q6, d_w_bf16, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_x_f32, d_x_bf16, N * K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_w_bf16, d_x_bf16, d_y_ref, N, M, K, stream, err), err.c_str());

        auto* d_w_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(M) * K, 256));
        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_fp8(w_q6, d_w_fp8, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x_f32, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_w_fp8, w_q6.row_scales, d_x_fp8, d_x_sc, d_y_fp8,
                                             N, M, K, ops::BlasContext::kQ6Fp8Alpha, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_ref(static_cast<size_t>(N) * M), h_got(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_y_ref, h_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());

        for (uint32_t m = 0; m < M; ++m) {
            EXTENSA_ASSERT(h_got[0u * M + m] == 0.0f);
            EXTENSA_ASSERT(std::isfinite(h_got[1u * M + m]) && std::fabs(h_got[1u * M + m]) < 1e-20f);
        }
        float mx = 0.0f;
        q6_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(q6_rel < 0.04, "Phase 7A Q6->FP8 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 2. Direct Fp8Matrix reuse (zero dequant!) + silu_scale_quantize_f32_to_fp8 + gemm_fp8_raw_to_bf16 (HC up pattern)
    {
        constexpr uint32_t M = 1024u, N = 128u, K = 256u;
        constexpr float kMul = 0.25f;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.3f);
        for (auto& v : h_x) v = nd(rng) * 2.0f;

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Fp8Matrix w_fp8{};
        w_fp8.rows = M;
        w_fp8.cols = K;
        w_fp8.data = static_cast<uint8_t*>(arena.alloc(w_fp8.data_bytes(), 256));
        w_fp8.row_scales = static_cast<float*>(arena.alloc(w_fp8.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16_in, w_fp8.data, w_fp8.row_scales, M, K, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * M * 2ull, 256));
        EXTENSA_ASSERT_MSG(blas.silu_scale_quantize_f32_to_fp8(d_x_f32, d_x_fp8, d_x_sc, N, K, kMul, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(w_fp8.data, w_fp8.row_scales, d_x_fp8, d_x_sc, d_y_bf16,
                                                     N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint16_t> h_y_bf16(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_bf16.data(), d_y_bf16, h_y_bf16.size() * 2ull, err), err.c_str());
        std::vector<float> h_got(static_cast<size_t>(N) * M), h_ref(static_cast<size_t>(N) * M, 0.0f);
        for (size_t i = 0; i < h_got.size(); ++i) h_got[i] = bf16_to_f32_host(h_y_bf16[i]);

        std::vector<float> h_x_act(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < h_x_act.size(); ++i) {
            const float v = h_x[i] * kMul;
            h_x_act[i] = v / (1.0f + std::exp(-v));
        }
        for (uint32_t t = 0; t < N; ++t) {
            for (uint32_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_x_act[t * K + k]) * bf16_to_f32_host(h_w_bf16[r * K + k]);
                }
                h_ref[t * M + r] = static_cast<float>(acc);
            }
        }
        float mx = 0.0f;
        fp8_direct_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(fp8_direct_rel < 0.04, "Phase 7A direct Fp8Matrix + silu + gemm_fp8_raw_to_bf16 rel_l2 exceeded 0.04");
    }

    // 3. MxFp8Matrix -> dequant_mxfp8_to_fp8 + quantize_f32_to_fp8_rowwise + gemm_fp8_raw (Shared Expert pattern)
    {
        constexpr uint32_t M = 512u, N = 256u, K = 2048u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * K * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::MxFp8Matrix w_mx{};
        w_mx.rows = M;
        w_mx.cols = K;
        w_mx.data = static_cast<uint8_t*>(arena.alloc(w_mx.data_bytes(), 256));
        w_mx.scales = static_cast<uint8_t*>(arena.alloc(w_mx.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_w_bf16_in, w_mx.data, w_mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_y_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(w_mx, d_x_f32, d_y_ref, N, d_w_bf16, d_x_bf16, stream, err), err.c_str());

        auto* d_w_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(M) * K, 256));
        auto* d_w_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(M) * 4ull, 256));
        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_fp8(w_mx, d_w_fp8, d_w_sc, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x_f32, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_w_fp8, d_w_sc, d_x_fp8, d_x_sc, d_y_fp8, N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_ref(static_cast<size_t>(N) * M), h_got(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_y_ref, h_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());
        float mx = 0.0f;
        mxfp8_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(mxfp8_rel < 0.04, "Phase 7A MXFP8->FP8 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 4. Odd tail batch N=17 (tests non-16-aligned batch + fallback/lt handling)
    {
        constexpr uint32_t M = 256u, N = 17u, K = 1024u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Fp8Matrix w_fp8{};
        w_fp8.rows = M;
        w_fp8.cols = K;
        w_fp8.data = static_cast<uint8_t*>(arena.alloc(w_fp8.data_bytes(), 256));
        w_fp8.row_scales = static_cast<float*>(arena.alloc(w_fp8.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16_in, w_fp8.data, w_fp8.row_scales, M, K, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x_f32, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(w_fp8.data, w_fp8.row_scales, d_x_fp8, d_x_sc, d_y_fp8,
                                             N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_got(static_cast<size_t>(N) * M), h_ref(static_cast<size_t>(N) * M, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());
        for (uint32_t t = 0; t < N; ++t) {
            for (uint32_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_x[t * K + k]) * bf16_to_f32_host(h_w_bf16[r * K + k]);
                }
                h_ref[t * M + r] = static_cast<float>(acc);
            }
        }
        float mx = 0.0f;
        odd_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(odd_rel < 0.04, "Phase 7A odd N=17 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 5. Verify EXTENSA_PREFILL_FP8_TC=0 runtime disable toggle
    {
        const char* prev = std::getenv("EXTENSA_PREFILL_FP8_TC");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
#ifdef _WIN32
        _putenv_s("EXTENSA_PREFILL_FP8_TC", "0");
#else
        setenv("EXTENSA_PREFILL_FP8_TC", "0", 1);
#endif
        EXTENSA_ASSERT_MSG(!ops::prefill_fp8_tc_enabled(), "EXTENSA_PREFILL_FP8_TC=0 must disable FP8 TC");
#ifdef _WIN32
        _putenv_s("EXTENSA_PREFILL_FP8_TC", had_prev ? saved.c_str() : "");
#else
        if (had_prev) setenv("EXTENSA_PREFILL_FP8_TC", saved.c_str(), 1);
        else unsetenv("EXTENSA_PREFILL_FP8_TC");
#endif
    }

    EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
    blas.release();
    cuda_stream_destroy(stream);

    std::printf("[PASS] prefill_phase7a_fp8_dense_gemm (q6_fp8=%.4e fp8_direct_bf16out=%.4e mxfp8_fp8=%.4e odd17=%.4e)\n",
                q6_rel, fp8_direct_rel, mxfp8_rel, odd_rel);
}

void test_prefill_phase7c_dense_floor_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());
    void* d_blas_ws = arena.alloc(32ull << 20, 256);
    if (!blas.is_sm61()) {
        EXTENSA_ASSERT_MSG(blas.set_workspace(d_blas_ws, 32ull << 20, err), err.c_str());
    }

    auto bf16_to_f32_host = [](uint16_t bits) -> float {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto fp8_e4m3_to_f32_host = [](uint8_t b) -> float {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0xFu;
        const int man = b & 0x7u;
        if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
        if (exp == 15 && man == 7) return 0.0f;
        return sign * std::ldexp(static_cast<float>(8 + man), exp - 10);
    };
    auto rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        return std::sqrt(num / (den + 1e-30));
    };

    std::mt19937 rng(70703);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    double hc_inj_rel = 0.0, hc_fp8_rel = 0.0, hc_mix_rel = 0.0;
    // 1. Fused HC gr_rmsnorm_fp8_inject (all 4 modes + in-place prev_inject==next_inject) & gr_pre_gated_mix_bf16_xn_gate
    {
        constexpr uint32_t B = 33u;
        constexpr uint32_t H = 2048u;
        constexpr uint32_t HC = 4u;
        constexpr uint32_t HD = H * HC;
        constexpr float eps = 1e-6f;

        std::vector<float> h_R_init(static_cast<size_t>(B) * HD);
        std::vector<float> h_bo(static_cast<size_t>(B) * H);
        std::vector<float> h_prev_inj(static_cast<size_t>(B) * HC);
        std::vector<float> h_gamma(HD);
        std::vector<uint16_t> h_inj_w(static_cast<size_t>(HC) * HD);
        std::vector<uint16_t> h_gate(static_cast<size_t>(B) * HD);
        for (auto& v : h_R_init) v = nd(rng);
        for (auto& v : h_bo) v = nd(rng) * 0.5f;
        for (auto& v : h_prev_inj) v = nd(rng);
        for (auto& v : h_gamma) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_inj_w) v = f32_to_bf16(nd(rng) * 0.05f);
        for (auto& v : h_gate) v = f32_to_bf16(nd(rng));
        // Token 0 all-zero R & block_out to test zero-row FP8 guard!
        std::fill(h_R_init.begin(), h_R_init.begin() + HD, 0.0f);
        std::fill(h_bo.begin(), h_bo.begin() + H, 0.0f);

        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R_init.size() * 4ull, 256));
        auto* d_R_got = static_cast<float*>(arena.alloc(h_R_init.size() * 4ull, 256));
        auto* d_bo = static_cast<float*>(arena.alloc(h_bo.size() * 4ull, 256));
        auto* d_inj_ref = static_cast<float*>(arena.alloc(h_prev_inj.size() * 4ull, 256));
        auto* d_inj_got = static_cast<float*>(arena.alloc(h_prev_inj.size() * 4ull, 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(h_gamma.size() * 4ull, 256));
        auto* d_inj_w = static_cast<uint16_t*>(arena.alloc(h_inj_w.size() * 2ull, 256));
        auto* d_gate = static_cast<uint16_t*>(arena.alloc(h_gate.size() * 2ull, 256));
        auto* d_xn_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HD * 4ull, 256));
        auto* d_xn_bf16_ref = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * HD * 2ull, 256));
        auto* d_xn_bf16_got = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * HD * 2ull, 256));
        auto* d_fp8_ref = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(B) * HD, 256));
        auto* d_sc_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(B) * HD, 256));
        auto* d_sc_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * 4ull, 256));
        auto* d_mix_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 2ull, err), err.c_str());

        for (bool post_res : {false, true}) {
            for (bool has_inj : {false, true}) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R_init.data(), h_R_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_got, h_R_init.data(), h_R_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_ref, h_prev_inj.data(), h_prev_inj.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_got, h_prev_inj.data(), h_prev_inj.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

                if (post_res) {
                    EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(d_R_ref, d_bo, d_inj_ref, d_gamma, d_xn_ref,
                                                                         H, HC, eps, stream, err, B, d_xn_bf16_ref),
                                       err.c_str());
                } else {
                    EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R_ref, d_gamma, d_xn_ref,
                                                                   H, HC, eps, stream, err, B, d_xn_bf16_ref),
                                       err.c_str());
                }
                EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_xn_ref, d_fp8_ref, d_sc_ref, B, HD, stream, err),
                                   err.c_str());
                // Pass d_inj_got as BOTH prev_inject & next_inject_out to verify in-place aliasing safety!
                EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                       d_R_got, post_res ? d_bo : nullptr, post_res ? d_inj_got : nullptr, d_gamma,
                                       d_xn_bf16_got, d_fp8_got, d_sc_got, has_inj ? d_inj_w : nullptr,
                                       has_inj ? d_inj_got : nullptr, H, HC, eps, stream, err, B),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> hRr(h_R_init.size()), hRg(h_R_init.size()), hXnRef(B * HD);
                std::vector<uint16_t> hXbRef(B * HD), hXbGot(B * HD);
                std::vector<uint8_t> hFr(B * HD), hFg(B * HD);
                std::vector<float> hSr(B), hSg(B);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hRr.data(), d_R_ref, hRr.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hRg.data(), d_R_got, hRg.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXnRef.data(), d_xn_ref, hXnRef.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXbRef.data(), d_xn_bf16_ref, hXbRef.size() * 2ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXbGot.data(), d_xn_bf16_got, hXbGot.size() * 2ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_ref, hFr.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_got, hFg.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_ref, hSr.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_got, hSg.size() * 4ull, err), err.c_str());

                EXTENSA_ASSERT(rel_l2(hRr, hRg) < 1e-6);
                std::vector<float> fXbRef(B * HD), fXbGot(B * HD), fFp8Ref(B * HD), fFp8Got(B * HD);
                for (size_t i = 0; i < B * HD; ++i) {
                    fXbRef[i] = bf16_to_f32_host(hXbRef[i]);
                    fXbGot[i] = bf16_to_f32_host(hXbGot[i]);
                    const uint32_t row = static_cast<uint32_t>(i / HD);
                    fFp8Ref[i] = fp8_e4m3_to_f32_host(hFr[i]) * hSr[row];
                    fFp8Got[i] = fp8_e4m3_to_f32_host(hFg[i]) * hSg[row];
                }
                EXTENSA_ASSERT(std::isfinite(hSg[0]));
                for (uint32_t d = 0; d < HD; ++d) EXTENSA_ASSERT(hFg[d] == 0u);
                EXTENSA_ASSERT(rel_l2(fXbRef, fXbGot) < 1e-4);
                hc_fp8_rel = std::max(hc_fp8_rel, rel_l2(fFp8Ref, fFp8Got));
                EXTENSA_ASSERT(hc_fp8_rel < 1e-3);

                if (has_inj) {
                    std::vector<float> hInjGot(B * HC), hInjRef(B * HC, 0.0f);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hInjGot.data(), d_inj_got, hInjGot.size() * 4ull, err), err.c_str());
                    for (uint32_t b = 0; b < B; ++b) {
                        for (uint32_t j = 0; j < HC; ++j) {
                            double acc = 0.0;
                            for (uint32_t d = 0; d < HD; ++d) {
                                acc += static_cast<double>(hXnRef[static_cast<size_t>(b) * HD + d]) *
                                       static_cast<double>(bf16_to_f32_host(h_inj_w[static_cast<size_t>(j) * HD + d]));
                            }
                            hInjRef[static_cast<size_t>(b) * HC + j] = static_cast<float>(acc);
                        }
                    }
                    hc_inj_rel = std::max(hc_inj_rel, rel_l2(hInjRef, hInjGot));
                    EXTENSA_ASSERT(hc_inj_rel < 1e-4);
                }
            }
        }

        // Check gr_pre_gated_mix_bf16_xn_gate vs gr_pre_gated_mix_bf16_gate
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(d_xn_ref, d_gate, d_mix_ref, H, HC, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_xn_gate(d_xn_bf16_got, d_gate, d_mix_got, H, HC, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<float> hMr(B * H), hMg(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hMr.data(), d_mix_ref, hMr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hMg.data(), d_mix_got, hMg.size() * 4ull, err), err.c_str());
        hc_mix_rel = rel_l2(hMr, hMg);
        EXTENSA_ASSERT(hc_mix_rel < 5e-3);
    }

    double gdn_fp8_rel = 0.0;
    // 2. Fused GDN gdn_out_norm_gate_to_fp8 vs gdn_out_norm_gate + quantize_f32_to_fp8_rowwise
    {
        constexpr uint32_t B = 35u;
        constexpr uint32_t HV = 32u;
        constexpr uint32_t HD = 128u;
        constexpr uint32_t D = HV * HD;
        constexpr float eps = 1e-6f;

        std::vector<float> h_attn(static_cast<size_t>(B) * D);
        std::vector<float> h_z(static_cast<size_t>(B) * D);
        std::vector<float> h_g(HD);
        for (auto& v : h_attn) v = nd(rng);
        for (auto& v : h_z) v = nd(rng) * 1.5f;
        for (auto& v : h_g) v = 0.8f + 0.2f * nd(rng);
        std::fill(h_attn.begin(), h_attn.begin() + D, 0.0f);           // token 0: exact zero
        std::fill(h_attn.begin() + D, h_attn.begin() + 2 * D, 1e-25f); // token 1: tiny subnormal

        auto* d_attn = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_z = static_cast<float*>(arena.alloc(h_z.size() * 4ull, 256));
        auto* d_g = static_cast<float*>(arena.alloc(h_g.size() * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_fp8_ref = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_attn, h_attn.data(), h_attn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), h_z.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g, h_g.data(), h_g.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_z_bf16 = static_cast<uint16_t*>(arena.alloc(h_z.size() * 2ull, 256));
        auto* d_z_round = static_cast<float*>(arena.alloc(h_z.size() * 4ull, 256));
        auto* d_out_bfref = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_fp8_bfref = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_bfref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got_bf16z = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_got_bf16z = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_z, d_z_bf16, B * D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_bf16_to_f32(d_z_bf16, d_z_round, B * D, stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate(d_attn, d_z, d_g, d_out_ref, HV, HD, eps, stream, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_out_ref, d_fp8_ref, d_sc_ref, B, D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate(d_attn, d_z_round, d_g, d_out_bfref, HV, HD, eps, stream, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_out_bfref, d_fp8_bfref, d_sc_bfref, B, D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_to_fp8(d_attn, d_z, d_g, d_fp8_got, d_sc_got, HV, HD, eps, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_bf16z_to_fp8(d_attn, d_z_bf16, d_g, d_fp8_got_bf16z, d_sc_got_bf16z,
                                                                   HV, HD, eps, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint8_t> hFr(B * D), hFg(B * D), hFbr(B * D), hFb(B * D);
        std::vector<float> hSr(B), hSg(B), hSbr(B), hSb(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_ref, hFr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_got, hFg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFbr.data(), d_fp8_bfref, hFbr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFb.data(), d_fp8_got_bf16z, hFb.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_ref, hSr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_got, hSg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSbr.data(), d_sc_bfref, hSbr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSb.data(), d_sc_got_bf16z, hSb.size() * 4ull, err), err.c_str());

        EXTENSA_ASSERT(std::isfinite(hSg[0]) && hSg[0] > 0.0f && std::isfinite(hSg[1]));
        EXTENSA_ASSERT(std::isfinite(hSb[0]) && hSb[0] > 0.0f && std::isfinite(hSb[1]));
        for (uint32_t d = 0; d < D; ++d) EXTENSA_ASSERT(hFg[d] == 0u && hFb[d] == 0u);
        std::vector<float> fRef(B * D), fGot(B * D), fBfRef(B * D), fBf(B * D);
        for (size_t i = 0; i < B * D; ++i) {
            const uint32_t r = static_cast<uint32_t>(i / D);
            fRef[i] = fp8_e4m3_to_f32_host(hFr[i]) * hSr[r];
            fGot[i] = fp8_e4m3_to_f32_host(hFg[i]) * hSg[r];
            fBfRef[i] = fp8_e4m3_to_f32_host(hFbr[i]) * hSbr[r];
            fBf[i] = fp8_e4m3_to_f32_host(hFb[i]) * hSb[r];
        }
        gdn_fp8_rel = rel_l2(fRef, fGot);
        EXTENSA_ASSERT(gdn_fp8_rel < 1e-3);
        EXTENSA_ASSERT(rel_l2(fBfRef, fBf) < 1e-3);  // exact BF16-z kernel parity!
        EXTENSA_ASSERT(rel_l2(fRef, fBf) < 2e-2);    // cross-precision FP8 rounding flip bound

        // Also test gdn_conv_silu_prefill_par_bf16in vs gdn_conv_silu_prefill_par
        constexpr uint32_t C = 8192u;
        constexpr uint32_t CB = 67u;
        std::vector<float> h_qkv(static_cast<size_t>(CB) * C), h_cw(static_cast<size_t>(C) * 4u), h_hist(static_cast<size_t>(C) * 3u);
        for (auto& v : h_qkv) v = nd(rng) * 0.5f;
        for (auto& v : h_cw) v = nd(rng) * 0.5f;
        for (auto& v : h_hist) v = nd(rng) * 0.5f;
        auto* d_qkv_f = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        auto* d_qkv_b = static_cast<uint16_t*>(arena.alloc(h_qkv.size() * 2ull, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4ull, 256));
        auto* d_hr = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_hb = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_or = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        auto* d_ob = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_f, h_qkv.data(), h_qkv.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hr, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hb, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_qkv_f, d_qkv_b, CB * C, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hr, d_qkv_f, d_cw, d_or, CB, C, stream, err, true), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in(d_hb, d_qkv_b, d_cw, d_ob, CB, C, stream, err, true), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<float> hOr(CB * C), hOb(CB * C), hHr(C * 3u), hHb(C * 3u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hOr.data(), d_or, hOr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hOb.data(), d_ob, hOb.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hHr.data(), d_hr, hHr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hHb.data(), d_hb, hHb.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(rel_l2(hOr, hOb) < 5e-3);
        EXTENSA_ASSERT(rel_l2(hHr, hHb) < 5e-3);
    }

    // 3. Fused quantize_f32_to_fp8_and_bf16 across cols={2048, 4096, 512}
    for (uint32_t cols : {2048u, 4096u, 512u}) {
        const uint32_t rows = (cols == 2048u) ? 33u : ((cols == 4096u) ? 19u : 7u);
        std::vector<float> h_in(static_cast<size_t>(rows) * cols);
        for (auto& v : h_in) v = nd(rng) * 3.0f;
        std::fill(h_in.begin(), h_in.begin() + cols, 0.0f);

        auto* d_in = static_cast<float*>(arena.alloc(h_in.size() * 4ull, 256));
        auto* d_fp8_r = static_cast<uint8_t*>(arena.alloc(h_in.size(), 256));
        auto* d_sc_r = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * 4ull, 256));
        auto* d_bf_r = static_cast<uint16_t*>(arena.alloc(h_in.size() * 2ull, 256));
        auto* d_fp8_g = static_cast<uint8_t*>(arena.alloc(h_in.size(), 256));
        auto* d_sc_g = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * 4ull, 256));
        auto* d_bf_g = static_cast<uint16_t*>(arena.alloc(h_in.size() * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_in, h_in.data(), h_in.size() * 4ull, err), err.c_str());
        // cudaMemcpy(H2D) from pageable host memory may return once staged on stream 0 before DMA finishes;
        // sync device before launching on non-blocking `stream`!
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_in, d_fp8_r, d_sc_r, rows, cols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_in, d_bf_r, rows * cols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_and_bf16(d_in, d_fp8_g, d_sc_g, d_bf_g, rows, cols, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint8_t> hFr(h_in.size()), hFg(h_in.size());
        std::vector<float> hSr(rows), hSg(rows);
        std::vector<uint16_t> hBr(h_in.size()), hBg(h_in.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_r, hFr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_g, hFg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_r, hSr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_g, hSg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hBr.data(), d_bf_r, hBr.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hBg.data(), d_bf_g, hBg.size() * 2ull, err), err.c_str());

        if (std::memcmp(hBr.data(), hBg.data(), hBr.size() * 2ull) != 0) {
            for (size_t i = 0; i < hBr.size(); ++i) {
                if (hBr[i] != hBg[i]) {
                    std::printf("  [diag] quantize_f32_to_fp8_and_bf16 mismatch cols=%u idx=%zu ref=0x%04x got=0x%04x in=%g\n",
                                cols, i, hBr[i], hBg[i], h_in[i]);
                    break;
                }
            }
        }
        EXTENSA_ASSERT(std::memcmp(hBr.data(), hBg.data(), hBr.size() * 2ull) == 0);
        EXTENSA_ASSERT(std::memcmp(hFr.data(), hFg.data(), hFr.size()) == 0);
        EXTENSA_ASSERT(rel_l2(hSr, hSg) < 1e-6);
    }

    double qsa_dense_tc = 0.0, qsa_same_sel_tc = 0.0, qsa_cross_tc = 0.0, qsa_sparse_tc = 0.0;
    // 4. QSA 2Q Dense & Sparse INT4-TC + Register-Cached Radix Select (odd batches, boundary crossing, all mod-4 alignments)
    {
        using KV = kernels::QsaKvView;
        constexpr uint32_t kTotalToks = 160u;
        constexpr int32_t kBudget = 64;
        constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
        constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
        constexpr uint32_t kPages = 2u;

        uint8_t* h_i4_ptrs[kPages]{};
        uint8_t* h_idx_ptrs[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_i4_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kIdxFp8PageBytes, 256));
        }
        auto** d_i4_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());
        KV kv_i4{d_i4_ptrs, 0u, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
        auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());

        std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

        std::vector<float> h_qf(kTotalToks * h_q * 2u * head_dim);
        std::vector<float> h_ki(kTotalToks * h_kv * head_dim);
        std::vector<float> h_vi(kTotalToks * h_kv * head_dim);
        std::vector<float> h_iqk(kTotalToks * idx_proj);
        for (auto& v : h_qf) v = nd(rng) * 0.6f;
        for (auto& v : h_ki) v = nd(rng) * 0.6f;
        for (auto& v : h_vi) v = nd(rng) * 0.6f;
        for (auto& v : h_iqk) v = nd(rng) * 0.6f;
        for (uint32_t t = 0; t < kTotalToks; ++t) {
            const float boost = ((t >> 2) % 3u == 0u) ? 2.0f : 0.5f;
            for (uint32_t d = 0; d < idx_d; ++d) h_iqk[static_cast<size_t>(t) * idx_proj + idx_h * idx_d + d] *= boost;
        }

        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4ull, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4ull, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4ull, 256));
        auto* d_iqk = static_cast<float*>(arena.alloc(h_iqk.size() * 4ull, 256));
        auto* d_qo = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               0, kTotalToks, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               0, kTotalToks, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, stream, err, kv_i4),
                           err.c_str());

        constexpr uint32_t kSplitFloats = h_q * KV::kSplitStrideFloats;  // 1-split aligns 32-token FP8 P-quant boundaries!
        auto* d_split = static_cast<float*>(arena.alloc(static_cast<size_t>(kSplitFloats) * 4ull, 256));
        const uint32_t s_stride = 64u;
        auto* d_scores = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * s_stride * 4ull, 256));
        auto* d_cells = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kTotalToks) * kBudget * 4ull, 256));
        auto* d_out_2q = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        auto* d_out_1q = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        auto* d_out_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));

        auto verify_window = [&](int32_t base_p, uint32_t W, bool use_sparse, bool dup_pairs, double& out_tc_rel) {
            const float* q_win = d_qo + static_cast<size_t>(base_p) * h_q * head_dim;
            const float* qf_win = d_qf + static_cast<size_t>(base_p) * h_q * 2u * head_dim;
            const int32_t* cells_ptr = nullptr;
            if (use_sparse) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                       d_iqk + static_cast<size_t>(base_p) * idx_proj, idx_proj, d_iqn, nullptr,
                                       d_scores, s_stride, d_cells, base_p, W, kBudget,
                                       idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_i4, 0u, 0, nullptr, true),
                                   err.c_str());
                if (dup_pairs) {
                    // Copy sel[2k] -> sel[2k+1] (same 15 selected blocks) so union tile boundaries align 100% with 1-split!
                    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                    std::vector<int32_t> hc(W * kBudget);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hc.data(), d_cells, hc.size() * 4ull, err), err.c_str());
                    for (uint32_t s = 0; s + 1u < W; s += 2u) {
                        const uint32_t seq0 = static_cast<uint32_t>(base_p + static_cast<int32_t>(s) + 1);
                        const uint32_t seq1 = seq0 + 1u;
                        const uint32_t nblk0 = (static_cast<uint32_t>(kBudget) - (seq0 & 3u)) >> 2;
                        std::memcpy(hc.data() + static_cast<size_t>(s + 1u) * kBudget,
                                    hc.data() + static_cast<size_t>(s) * kBudget,
                                    static_cast<size_t>(nblk0) * 4u * sizeof(int32_t));
                        if ((seq1 & 3u) == 0u) {
                            const int32_t tblk = static_cast<int32_t>(seq0 & ~3u);
                            for (int32_t j = 0; j < 4; ++j) {
                                hc[static_cast<size_t>(s + 1u) * kBudget + nblk0 * 4u + static_cast<uint32_t>(j)] = tblk + j;
                            }
                        }
                    }
                    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cells, hc.data(), hc.size() * 4ull, err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                }
                cells_ptr = d_cells;
            }
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                   q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_2q,
                                   base_p, W, h_q, h_kv, head_dim, stream, err, cells_ptr, use_sparse ? kBudget : 0,
                                   kv_i4, d_split, 0u, kSplitFloats),
                               err.c_str());
            for (uint32_t t = 0; t < W; ++t) {
                const int32_t* c1 = use_sparse ? (d_cells + static_cast<size_t>(t) * kBudget) : nullptr;
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       q_win + static_cast<size_t>(t) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                                       qf_win + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_1q + static_cast<size_t>(t) * h_q * head_dim,
                                       base_p + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       c1, use_sparse ? kBudget : 0, kv_i4, d_split, 0u, kSplitFloats),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       q_win + static_cast<size_t>(t) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                                       qf_win + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_sc + static_cast<size_t>(t) * h_q * head_dim,
                                       base_p + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       c1, use_sparse ? kBudget : 0, kv_i4, nullptr, 0u, 0u),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h2q(W * h_q * head_dim), h1q(W * h_q * head_dim), hsc(W * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h2q.data(), d_out_2q, h2q.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h1q.data(), d_out_1q, h1q.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hsc.data(), d_out_sc, hsc.size() * 4ull, err), err.c_str());
            out_tc_rel = rel_l2(h1q, h2q);
            const double sc_rel = rel_l2(hsc, h2q);
            const double sc_1q_rel = rel_l2(hsc, h1q);
            if (!use_sparse || dup_pairs) {
                EXTENSA_ASSERT(out_tc_rel < 1e-4);  // exact tile-boundary match => bit-exact vs 1-split!
            } else {
                EXTENSA_ASSERT(out_tc_rel < 3.5e-2);
                EXTENSA_ASSERT(std::fabs(sc_rel - sc_1q_rel) < 5e-3);
            }
            EXTENSA_ASSERT(sc_rel < 5e-2);
        };

        verify_window(0, 33u, false, false, qsa_dense_tc);       // pure dense, odd batch (bit-exact vs 1-split!)
        verify_window(128, 32u, true, true, qsa_same_sel_tc);    // identical-block sparse (proves 0 union/mask/swizzle bugs!)
        verify_window(48, 33u, true, false, qsa_cross_tc);       // crosses dense->sparse budget=64, odd batch
        verify_window(125, 35u, true, false, qsa_sparse_tc);     // pure sparse, all 4 mod-4 alignments + odd tail
    }

    // 4. Phase 8C / 9C / 9D parity: batched PinnedArena DMA, Zipf-skewed MoE Z-split,
    //    fused PLE post-GEMM kernels, HC alias & fused mixed_bf16, vectorized add_gated_shared,
    //    and reuse-gated expert cache admission!
    {
        using S = Qwen4A3BShape;
        // 4a. Phase 9C reuse-gated admission helper unit checks
        EXTENSA_ASSERT(should_admit_expert_swap(0.1f, -1.0f, 1u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(!should_admit_expert_swap(100.0f, 1.0f, 1u, 0xFFFFFFFFu, false));  // 1-hit wonder rejected
        EXTENSA_ASSERT(!should_admit_expert_swap(100.0f, 1.0f, 1u, 33u, false));          // stale repeat rejected
        EXTENSA_ASSERT(!should_admit_expert_swap(1.10f, 1.0f, 1u, 12u, false));           // below 1.15x hysteresis
        EXTENSA_ASSERT(should_admit_expert_swap(1.16f, 1.0f, 1u, 12u, false));            // recent + above 1.15x
        EXTENSA_ASSERT(should_admit_expert_swap(1.08f, 1.0f, 1u, 12u, true));             // spike hysteresis 1.06x
        EXTENSA_ASSERT(should_admit_expert_swap(1.20f, 1.0f, 2u, 0xFFFFFFFFu, false));    // multi-token immediate

        // 4b. PinnedArena::copy_h2d_batch_async parity (count = 0, 1, 4, 17, 128, 129)
        {
            PinnedArena pa;
            constexpr uint64_t kPaBytes = 4ull << 20;
            EXTENSA_ASSERT_MSG(pa.init(kPaBytes, /*pin=*/true, err), err.c_str());
            uint8_t* h_pa = pa.host_base();
            for (uint64_t i = 0; i < kPaBytes; ++i) {
                h_pa[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            }
            VramArena dma_vram;
            EXTENSA_ASSERT_MSG(dma_vram.init(kPaBytes, err), err.c_str());
            auto* d_dst = static_cast<uint8_t*>(dma_vram.alloc(kPaBytes, 256));
            const size_t counts[] = {0u, 1u, 4u, 17u, 128u, 129u};
            for (size_t cnt : counts) {
                EXTENSA_ASSERT_MSG(cuda_memset_zero(d_dst, kPaBytes, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                std::vector<PinnedArena::H2DBatchCopy> copies(cnt);
                constexpr size_t kChunk = 8192u;
                for (size_t i = 0; i < cnt; ++i) {
                    const uint64_t src_off = static_cast<uint64_t>((i * 3u + 1u) % 250u) * kChunk;
                    copies[i] = PinnedArena::H2DBatchCopy{d_dst + i * kChunk, src_off, kChunk};
                }
                EXTENSA_ASSERT_MSG(pa.copy_h2d_batch_async(copies.data(), copies.size(), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                if (cnt > 0u) {
                    std::vector<uint8_t> got(cnt * kChunk);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_dst, got.size(), err), err.c_str());
                    for (size_t i = 0; i < cnt; ++i) {
                        EXTENSA_ASSERT(std::memcmp(got.data() + i * kChunk, h_pa + copies[i].offset, kChunk) == 0);
                    }
                }
            }
        }

        // 4c. Fused PLE post-GEMM parity (ple_norm_gate_conv_norm + ple_dilated_conv_residual_gated_window)
        double ple_fused_rel = 0.0;
        double ple_hist_rel = 0.0;
        {
            constexpr uint32_t kMaxB = 64u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim;
            std::mt19937 rng_ple(202612098u);
            std::normal_distribution<float> nd(0.0f, 0.45f);
            std::vector<float> h_key(kMaxB * D), h_R_init(kMaxB * D), h_val(kMaxB * H);
            std::vector<float> h_nk(D), h_nq(D), h_nc(D), h_cw(D * 4u), h_hist_init(9u * D);
            for (float& v : h_key) v = nd(rng_ple);
            for (float& v : h_R_init) v = nd(rng_ple);
            for (float& v : h_val) v = nd(rng_ple);
            for (float& v : h_nk) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_nq) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_nc) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_cw) v = 0.25f * nd(rng_ple);
            for (float& v : h_hist_init) v = nd(rng_ple);

            VramArena ple_va;
            EXTENSA_ASSERT_MSG(ple_va.init(32ull << 20, err), err.c_str());
            auto* d_key = static_cast<float*>(ple_va.alloc(h_key.size() * 4ull, 256));
            auto* d_val = static_cast<float*>(ple_va.alloc(h_val.size() * 4ull, 256));
            auto* d_nk = static_cast<float*>(ple_va.alloc(h_nk.size() * 4ull, 256));
            auto* d_nq = static_cast<float*>(ple_va.alloc(h_nq.size() * 4ull, 256));
            auto* d_nc = static_cast<float*>(ple_va.alloc(h_nc.size() * 4ull, 256));
            auto* d_cw = static_cast<float*>(ple_va.alloc(h_cw.size() * 4ull, 256));
            auto* d_R_ref = static_cast<float*>(ple_va.alloc(h_R_init.size() * 4ull, 256));
            auto* d_R_fus = static_cast<float*>(ple_va.alloc(h_R_init.size() * 4ull, 256));
            auto* d_h_ref = static_cast<float*>(ple_va.alloc(h_hist_init.size() * 4ull, 256));
            auto* d_h_fus = static_cast<float*>(ple_va.alloc(h_hist_init.size() * 4ull, 256));
            auto* d_t1 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_t2 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_t3 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_gs = static_cast<float*>(ple_va.alloc(kMaxB * HC * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_key, h_key.data(), h_key.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_val, h_val.data(), h_val.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nk, h_nk.data(), h_nk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nq, h_nq.data(), h_nq.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nc, h_nc.data(), h_nc.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4ull, err), err.c_str());

            for (uint32_t B_ple : {1u, 7u, 33u, 64u}) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R_init.data(), static_cast<size_t>(B_ple) * D * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_fus, h_R_init.data(), static_cast<size_t>(B_ple) * D * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist_init.data(), h_hist_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_fus, h_hist_init.data(), h_hist_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

                // Unfused 5-kernel reference
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_key, d_nk, d_t1, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R_ref, d_nq, d_t2, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_t1, d_t2, d_val, d_t3, H, HC, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_t3, d_nc, d_t1, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_ref, d_t1, d_cw, d_t3, d_R_ref, D, B_ple, stream, err),
                                   err.c_str());

                // Fused 2-kernel Phase 8C path
                EXTENSA_ASSERT_MSG(kernels::ple_norm_gate_conv_norm(d_key, d_R_fus, d_val, d_nk, d_nq, d_nc,
                                                                    d_t1, d_gs, H, HC, 1e-6f, stream, err, B_ple),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_gated_window(d_h_fus, d_t1, d_cw, d_val, d_gs,
                                                                                   d_R_fus, H, HC, B_ple, stream, err),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> r_ref(B_ple * D), r_fus(B_ple * D), hist_ref(9u * D), hist_fus(9u * D);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_fus.data(), d_R_fus, r_fus.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_ref.data(), d_h_ref, hist_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_fus.data(), d_h_fus, hist_fus.size() * 4ull, err), err.c_str());
                ple_fused_rel = std::max(ple_fused_rel, rel_l2(r_ref, r_fus));
                ple_hist_rel = std::max(ple_hist_rel, rel_l2(hist_ref, hist_fus));
            }
            EXTENSA_ASSERT_MSG(ple_fused_rel < 1e-5, "Fused PLE post-GEMM R output diverged from unfused reference");
            EXTENSA_ASSERT_MSG(ple_hist_rel < 1e-5, "Fused PLE post-GEMM history diverged from unfused reference");
        }

        // 4d. Phase 9D HC alias parity (aliased prev_inject == next_inject_out + fused mixed_bf16 + float4 add_gated_shared)
        {
            constexpr uint32_t B_hc = 37u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim;
            std::mt19937 rng_hc(202612099u);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<float> h_R(B_hc * D), h_bo(B_hc * H), h_inj(B_hc * HC), h_gamma(D);
            std::vector<float> h_shared(B_hc * H), h_sgate(B_hc), h_cpu(B_hc * H);
            std::vector<uint16_t> h_binj(HC * D), h_gate_bf16(B_hc * D);
            auto f2b = [](float v) -> uint16_t {
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            };
            for (float& v : h_R) v = nd(rng_hc);
            for (float& v : h_bo) v = nd(rng_hc);
            for (float& v : h_inj) v = nd(rng_hc);
            for (float& v : h_gamma) v = 0.9f + 0.1f * nd(rng_hc);
            for (float& v : h_shared) v = nd(rng_hc);
            for (float& v : h_sgate) v = nd(rng_hc);
            for (float& v : h_cpu) v = nd(rng_hc);
            for (uint16_t& v : h_binj) v = f2b(0.05f * nd(rng_hc));
            for (uint16_t& v : h_gate_bf16) v = f2b(nd(rng_hc));

            VramArena hc_va;
            EXTENSA_ASSERT_MSG(hc_va.init(32ull << 20, err), err.c_str());
            auto* d_R1 = static_cast<float*>(hc_va.alloc(h_R.size() * 4ull, 256));
            auto* d_R2 = static_cast<float*>(hc_va.alloc(h_R.size() * 4ull, 256));
            auto* d_bo = static_cast<float*>(hc_va.alloc(h_bo.size() * 4ull, 256));
            auto* d_inj1 = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_inj_out1 = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_inj_alias = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_gamma = static_cast<float*>(hc_va.alloc(h_gamma.size() * 4ull, 256));
            auto* d_binj = static_cast<uint16_t*>(hc_va.alloc(h_binj.size() * 2ull, 256));
            auto* d_xn1 = static_cast<uint16_t*>(hc_va.alloc(B_hc * D * 2ull, 256));
            auto* d_xn2 = static_cast<uint16_t*>(hc_va.alloc(B_hc * D * 2ull, 256));
            auto* d_xn_f32 = static_cast<float*>(hc_va.alloc(B_hc * D * 4ull, 256));
            auto* d_fp8_1 = static_cast<uint8_t*>(hc_va.alloc(B_hc * D, 256));
            auto* d_fp8_2 = static_cast<uint8_t*>(hc_va.alloc(B_hc * D, 256));
            auto* d_sc1 = static_cast<float*>(hc_va.alloc(B_hc * 4ull, 256));
            auto* d_sc2 = static_cast<float*>(hc_va.alloc(B_hc * 4ull, 256));
            auto* d_gate = static_cast<uint16_t*>(hc_va.alloc(h_gate_bf16.size() * 2ull, 256));
            auto* d_mix = static_cast<float*>(hc_va.alloc(B_hc * H * 4ull, 256));
            auto* d_mix_bf16_fus = static_cast<uint16_t*>(hc_va.alloc(B_hc * H * 2ull, 256));
            auto* d_mix_bf16_ref = static_cast<uint16_t*>(hc_va.alloc(B_hc * H * 2ull, 256));
            auto* d_sh = static_cast<float*>(hc_va.alloc(h_shared.size() * 4ull, 256));
            auto* d_sg = static_cast<float*>(hc_va.alloc(h_sgate.size() * 4ull, 256));
            auto* d_cp = static_cast<float*>(hc_va.alloc(h_cpu.size() * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R2, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj1, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_alias, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_binj, h_binj.data(), h_binj.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate_bf16.data(), h_gate_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Aliased vs non-aliased gr_rmsnorm_fp8_inject (must be bit-exact!)
            EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                   d_R1, d_bo, d_inj1, d_gamma, d_xn1, d_fp8_1, d_sc1, d_binj, d_inj_out1,
                                   H, HC, 1e-6f, stream, err, B_hc),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                   d_R2, d_bo, d_inj_alias, d_gamma, d_xn2, d_fp8_2, d_sc2, d_binj, d_inj_alias,
                                   H, HC, 1e-6f, stream, err, B_hc),
                               err.c_str());
            // Fused mixed_bf16 in gr_pre_gated_mix_bf16_xn_gate vs standalone convert_f32_to_bf16
            EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_xn_gate(
                                   d_xn1, d_gate, d_mix, H, HC, stream, err, B_hc, d_mix_bf16_fus),
                               err.c_str());
            EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_mix, d_mix_bf16_ref, B_hc * H, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> o1(B_hc * HC), o2(B_hc * HC);
            std::vector<uint16_t> mb_fus(B_hc * H), mb_ref(B_hc * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o1.data(), d_inj_out1, o1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o2.data(), d_inj_alias, o2.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_fus.data(), d_mix_bf16_fus, mb_fus.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_ref.data(), d_mix_bf16_ref, mb_ref.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(o1.data(), o2.data(), o1.size() * 4ull) == 0);
            EXTENSA_ASSERT(std::memcmp(mb_fus.data(), mb_ref.data(), mb_fus.size() * 2ull) == 0);

            // Also verify gr_pre_gated_mix_bf16_gate fused mixed_bf16
            EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R1, d_gamma, d_xn_f32, H, HC, 1e-6f, stream, err, B_hc), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(
                                   d_xn_f32, d_gate, d_mix, H, HC, stream, err, B_hc, d_mix_bf16_fus),
                               err.c_str());
            EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_mix, d_mix_bf16_ref, B_hc * H, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_fus.data(), d_mix_bf16_fus, mb_fus.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_ref.data(), d_mix_bf16_ref, mb_ref.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(mb_fus.data(), mb_ref.data(), mb_fus.size() * 2ull) == 0);

            // Vectorized float4 add_gated_shared_batch check
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sgate.data(), h_sgate.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cp, h_cpu.data(), h_cpu.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_bo, d_sh, d_sg, d_cp, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_hc, stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> got_add(B_hc * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_add.data(), d_bo, got_add.size() * 4ull, err), err.c_str());
            float max_add_err = 0.0f;
            for (uint32_t b = 0; b < B_hc; ++b) {
                const float g = 1.0f / (1.0f + std::exp(-h_sgate[b]));
                for (uint32_t d = 0; d < H; ++d) {
                    const float ref = h_bo[b * H + d] + h_cpu[b * H + d] + g * h_shared[b * H + d];
                    max_add_err = std::max(max_add_err, std::fabs(got_add[b * H + d] - ref));
                }
            }
            EXTENSA_ASSERT(max_add_err < 1e-5f);
        }

        // 4e. Zipf-skewed MoE Z-split parity (hot cnt=512 + cold cnt=8..40 across FP4 TC / FP16 TC!)
        double zipf_moe_rel = 0.0;
        if (!blas.is_sm61()) {
            constexpr uint32_t B_z = 512u, H = 256u, I = 128u, n_exps = 6u;
            const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
            const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
            const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
            const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
            const uint64_t g_data_off = 0ull;
            const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
            const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
            const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
            const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
            const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
            const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
            const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

            std::mt19937 rng_z(202612097u);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(18, 65);
            std::normal_distribution<float> nd(0.0f, 0.3f);

            std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
            for (uint32_t s = 0; s < n_exps; ++s) {
                uint8_t* p = h_slots.data() + s * slot_bytes;
                for (uint64_t i = 0; i < g_data_b; ++i) {
                    p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                    p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                }
                for (uint64_t i = 0; i < g_sc_b; ++i) {
                    p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                    p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                }
                for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                auto* m = reinterpret_cast<float*>(p + meta_off);
                m[0] = 0.025f; m[1] = 1.0f; m[2] = 0.031f; m[3] = 1.0f; m[4] = 0.029f; m[5] = 1.0f;
            }
            std::vector<float> h_x(B_z * H);
            for (float& v : h_x) v = nd(rng_z);

            const uint32_t cnts[n_exps] = {512u, 256u, 64u, 40u, 16u, 8u};
            uint32_t total_pairs = 0u;
            std::vector<uint32_t> h_uoff(n_exps), h_ucnt(n_exps), h_ptok;
            std::vector<float> h_pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                h_uoff[e] = total_pairs;
                h_ucnt[e] = cnts[e];
                for (uint32_t i = 0; i < cnts[e]; ++i) {
                    h_ptok.push_back((i * 7u + e * 13u) % B_z);
                    h_pw.push_back(0.25f + 0.1f * static_cast<float>((i + e) & 3u));
                }
                total_pairs += cnts[e];
            }

            VramArena z_va;
            EXTENSA_ASSERT_MSG(z_va.init(32ull << 20, err), err.c_str());
            auto* d_slots_mem = static_cast<uint8_t*>(z_va.alloc(h_slots.size(), 256));
            auto* d_uslots = static_cast<const uint8_t**>(z_va.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(z_va.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(z_va.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(z_va.alloc(total_pairs * 4ull, 256));
            auto* d_pw = static_cast<float*>(z_va.alloc(total_pairs * 4ull, 256));
            auto* d_x = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(z_va.alloc(h_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(z_va.alloc(static_cast<size_t>(total_pairs) * I * 4ull, 256));
            auto* d_out_ref = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_out_zipf = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(z_va.alloc(ops::nvfp4_act_scratch_bytes(B_z, H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(z_va.alloc(ops::nvfp4_act_scratch_bytes(total_pairs, I), 256));

            std::vector<const uint8_t*> h_sptr(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) h_sptr[e] = d_slots_mem + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots_mem, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, h_sptr.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok.data(), total_pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw.data(), total_pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Reference: FP16 grouped path (no FP4 scratch)
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_ref, B_z, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   stream, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/false),
                               err.c_str());
            // Zipf-split path (exercises Z-split on sm_120a FP4 TC when enabled, and f16_tc_n32 Z-split otherwise!)
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_zipf, B_z, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   stream, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/true,
                                   nullptr, 0.0f, 0.0f,
                                   ops::prefill_fp4_tc_enabled() ? d_x_fp4 : nullptr, /*x_fp4_ready=*/false,
                                   ops::prefill_fp4_tc_enabled() ? d_i_fp4 : nullptr,
                                   /*wave_total_pairs=*/total_pairs, /*wave_has_small_cnt=*/true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(B_z * H), o_zipf(B_z * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_out_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_zipf.data(), d_out_zipf, o_zipf.size() * 4ull, err), err.c_str());
            zipf_moe_rel = rel_l2(o_ref, o_zipf);
            EXTENSA_ASSERT_MSG(zipf_moe_rel < (ops::prefill_fp4_tc_enabled() ? 0.16 : 1e-4),
                               "Zipf-split grouped MoE diverged from reference");
        }
        std::printf("[PASS] phase8c_9c_9d_moe_pcie_ple_hc_parity (ple_rel=%.2e hist_rel=%.2e zipf_moe_rel=%.3e)\n",
                    ple_fused_rel, ple_hist_rel, zipf_moe_rel);
    }

    // 5. Phase 8A QSA Prefill Parity (>2048 sparse regime, 16x64 FP8-TC indexer, compact-block radix top-k,
    //    BF16-Q/FP8-Q prep, 4Q/CTA chunk-independent dense TC, and pipelined 2Q/CTA sparse v2 with 64-block SMEM refills!)
    double p8a_dense_rel = 0.0, p8a_chunk_diff = 0.0, p8a_sparse2k_rel = 0.0, p8a_idx_score_rel = 0.0;
    if (!blas.is_sm61()) {
        auto f32_to_bf16_host = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>((u + rounding_bias) >> 16);
        };
        using KV = kernels::QsaKvView;
        constexpr uint32_t kTotalToks = 2176u;  // > 2048 sparse threshold (3 KV pages, 544 pooled blocks!)
        constexpr int32_t kBudget = 2048;
        constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
        constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
        constexpr uint32_t kPages = 3u;

        // Use a dedicated local GPU arena for the 2,176-token 3-page test (~112 MiB, freed immediately on scope exit).
        VramArena p8_arena;
        EXTENSA_ASSERT_MSG(p8_arena.init(112ull << 20, err), err.c_str());

        uint8_t* h_i4_ptrs[kPages]{};
        uint8_t* h_idx_ptrs[kPages]{};
        uint8_t* h_i4_ref_ptrs[kPages]{};
        uint8_t* h_idx_ref_ptrs[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_i4_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kIdxFp8PageBytes, 256));
            h_i4_ref_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ref_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kIdxFp8PageBytes, 256));
        }
        auto** d_i4_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_i4_ref_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ref_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ref_ptrs, h_i4_ref_ptrs, sizeof(h_i4_ref_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ref_ptrs, h_idx_ref_ptrs, sizeof(h_idx_ref_ptrs), err), err.c_str());
        KV kv_p8{d_i4_ptrs, 0u, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};
        KV kv_ref{d_i4_ref_ptrs, 0u, d_idx_ref_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qn = static_cast<float*>(p8_arena.alloc(head_dim * 4ull, 256));
        auto* d_kn = static_cast<float*>(p8_arena.alloc(head_dim * 4ull, 256));
        auto* d_iqn = static_cast<float*>(p8_arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(p8_arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(p8_arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_tail_ref = static_cast<float*>(p8_arena.alloc(3u * idx_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());

        std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

        // Populate all 2,176 tokens in 256-token chunks to keep host/device scratch compact.
        constexpr uint32_t kChunk = 256u;
        auto* d_qf_f32 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 2u * head_dim * 4ull, 256));
        auto* d_qf_bf16 = static_cast<uint16_t*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 2u * head_dim * 2ull, 256));
        auto* d_ki = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_kv * head_dim * 4ull, 256));
        auto* d_vi = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_kv * head_dim * 4ull, 256));
        auto* d_iqk = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * idx_proj * 4ull, 256));
        auto* d_q_f32 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * head_dim * 4ull, 256));
        auto* d_q_fp8 = static_cast<uint8_t*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * head_dim, 256));
        auto* d_q_sc = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 4ull, 256));

        // Save first 64 tokens (dense test) and last 67 tokens [2045..2111] (sparse >2048 test)!
        std::vector<float> h_qf_dense(64u * h_q * 2u * head_dim);
        std::vector<uint16_t> h_qf_dense_bf16(64u * h_q * 2u * head_dim);
        std::vector<float> h_qf_sp(67u * h_q * 2u * head_dim);
        std::vector<uint16_t> h_qf_sp_bf16(67u * h_q * 2u * head_dim);
        std::vector<float> h_iqk_sp(67u * idx_proj);
        std::vector<float> h_ki_chunk(kChunk * h_kv * head_dim), h_vi_chunk(kChunk * h_kv * head_dim);
        std::vector<float> h_qf_chunk(kChunk * h_q * 2u * head_dim), h_iqk_chunk(kChunk * idx_proj);
        std::vector<uint16_t> h_qf_bf16_chunk(kChunk * h_q * 2u * head_dim);

        for (uint32_t off = 0; off < kTotalToks; off += kChunk) {
            const uint32_t tc = std::min<uint32_t>(kChunk, kTotalToks - off);
            for (size_t i = 0; i < static_cast<size_t>(tc) * h_q * 2u * head_dim; ++i) {
                const float v = nd(rng) * 0.5f;
                h_qf_chunk[i] = v;
                h_qf_bf16_chunk[i] = f32_to_bf16_host(v);
            }
            for (size_t i = 0; i < static_cast<size_t>(tc) * h_kv * head_dim; ++i) {
                h_ki_chunk[i] = nd(rng) * 0.5f;
                h_vi_chunk[i] = nd(rng) * 0.5f;
            }
            for (uint32_t t = 0; t < tc; ++t) {
                const uint32_t gt = off + t;
                const float boost = ((gt >> 2) % 5u == 0u) ? 2.2f : (((gt >> 2) % 3u == 0u) ? 1.3f : 0.4f);
                for (uint32_t d = 0; d < idx_proj; ++d) {
                    float v = nd(rng) * 0.6f;
                    if (d >= idx_h * idx_d) v *= boost;
                    h_iqk_chunk[static_cast<size_t>(t) * idx_proj + d] = v;
                }
            }
            if (off == 0u) {
                std::memcpy(h_qf_dense.data(), h_qf_chunk.data(), h_qf_dense.size() * sizeof(float));
                std::memcpy(h_qf_dense_bf16.data(), h_qf_bf16_chunk.data(), h_qf_dense_bf16.size() * sizeof(uint16_t));
            }
            for (uint32_t t = 0; t < tc; ++t) {
                const uint32_t gt = off + t;
                if (gt >= 2045u && gt < 2045u + 67u) {
                    const uint32_t dst = gt - 2045u;
                    std::memcpy(h_qf_sp.data() + static_cast<size_t>(dst) * h_q * 2u * head_dim,
                                h_qf_chunk.data() + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                h_q * 2u * head_dim * sizeof(float));
                    std::memcpy(h_qf_sp_bf16.data() + static_cast<size_t>(dst) * h_q * 2u * head_dim,
                                h_qf_bf16_chunk.data() + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                h_q * 2u * head_dim * sizeof(uint16_t));
                    std::memcpy(h_iqk_sp.data() + static_cast<size_t>(dst) * idx_proj,
                                h_iqk_chunk.data() + static_cast<size_t>(t) * idx_proj,
                                idx_proj * sizeof(float));
                }
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_chunk.data(), static_cast<size_t>(tc) * h_q * 2u * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_bf16_chunk.data(), static_cast<size_t>(tc) * h_q * 2u * head_dim * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki_chunk.data(), static_cast<size_t>(tc) * h_kv * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi_chunk.data(), static_cast<size_t>(tc) * h_kv * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk_chunk.data(), static_cast<size_t>(tc) * idx_proj * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(off), tc,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(off), tc,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                                   static_cast<int32_t>(off), tc, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_ref, nullptr,
                                   static_cast<int32_t>(off), tc, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        }

        // 5a. Dense 4Q/CTA (FP8-Q + BF16 gate/out) parity vs FP32 1-split AND chunk-size independence (64 vs 29+35)!
        auto* d_out_bf16 = static_cast<uint16_t*>(p8_arena.alloc(67u * h_q * head_dim * 2ull, 256));
        auto* d_out_bf16_b = static_cast<uint16_t*>(p8_arena.alloc(67u * h_q * head_dim * 2ull, 256));
        auto* d_out_ref = static_cast<float*>(p8_arena.alloc(67u * h_q * head_dim * 4ull, 256));
        constexpr uint32_t kSplit1 = h_q * KV::kSplitStrideFloats;
        auto* d_sp1 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSplit1) * 4ull, 256));
        {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_dense.data(), h_qf_dense.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_dense_bf16.data(), h_qf_dense_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            // Re-prep Q for the 64 dense tokens (K/V already in cache; overwrite same slots identically).
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            // Wait: use kv_p8 (whose K/V were populated from the exact random stream!) for both reference & p8a!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16,
                                   0, 64u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            // Chunked 29 + 35 (non-multiple-of-4 boundary!) must be BIT-EXACT vs single 64-token launch!
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16_b,
                                   0, 29u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8 + 29u * h_q * head_dim, d_q_sc + 29u * h_q,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf_bf16 + 29u * h_q * 2u * head_dim, d_out_bf16_b + 29u * h_q * head_dim,
                                   29, 35u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            for (uint32_t t = 0; t < 64u; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref + static_cast<size_t>(t) * h_q * head_dim,
                                       static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       nullptr, 0, kv_p8, d_sp1, 0u, kSplit1),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<uint16_t> h_o1(64u * h_q * head_dim), h_o2(64u * h_q * head_dim);
            std::vector<float> h_or(64u * h_q * head_dim), h_o1_f(64u * h_q * head_dim), h_o2_f(64u * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_o1.data(), d_out_bf16, h_o1.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_o2.data(), d_out_bf16_b, h_o2.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < h_o1.size(); ++i) {
                h_o1_f[i] = bf16_to_f32_host(h_o1[i]);
                h_o2_f[i] = bf16_to_f32_host(h_o2[i]);
            }
            p8a_dense_rel = rel_l2(h_or, h_o1_f);
            p8a_chunk_diff = rel_l2(h_o1_f, h_o2_f);
            // Verify 4Q<false,false> on exact same FP32 d_q_f32/d_qf_f32 vs 1-split TC reference (must be ~1e-7!)
            auto* d_out_4q_f32 = static_cast<float*>(p8_arena.alloc(64u * h_q * head_dim * 4ull, 256));
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                   d_q_f32, nullptr, nullptr, nullptr, nullptr, d_qf_f32, d_out_4q_f32,
                                   0, 64u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, nullptr, 0u, 0u),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            // Verify BF16-rounded q_full -> 1-split TC vs BF16-Q/FP8-Q 4Q<true,true> (isolates prep+4Q exactness!)
            std::vector<float> h_qf_dense_bf16_f32(h_qf_dense_bf16.size());
            for (size_t i = 0; i < h_qf_dense_bf16.size(); ++i) h_qf_dense_bf16_f32[i] = bf16_to_f32_host(h_qf_dense_bf16[i]);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_dense_bf16_f32.data(), h_qf_dense_bf16_f32.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            auto* d_out_ref_bf16in = static_cast<float*>(p8_arena.alloc(64u * h_q * head_dim * 4ull, 256));
            for (uint32_t t = 0; t < 64u; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref_bf16in + static_cast<size_t>(t) * h_q * head_dim,
                                       static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       nullptr, 0, kv_p8, d_sp1, 0u, kSplit1),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_4q_f32(64u * h_q * head_dim), h_or_bf16in(64u * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_4q_f32.data(), d_out_4q_f32, h_4q_f32.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or_bf16in.data(), d_out_ref_bf16in, h_or_bf16in.size() * 4ull, err), err.c_str());
            const double p8a_4q_f32_rel = rel_l2(h_or, h_4q_f32);
            const double p8a_bf16in_rel = rel_l2(h_or_bf16in, h_o1_f);
            EXTENSA_ASSERT(p8a_chunk_diff < 1e-6);  // chunk-size-independent exactness!
            EXTENSA_ASSERT(p8a_4q_f32_rel < 1e-5);  // 4Q FP32-Q kernel exact vs 1-split TC!
            EXTENSA_ASSERT(p8a_bf16in_rel < 5e-3);  // BF16-Q/FP8-Q prep + 4Q<true,true> exact to BF16 output rounding!
            EXTENSA_ASSERT(p8a_dense_rel < 3.5e-2); // BF16 Q/gate/out + FP8 TC vs FP32 1-split
        }

        // 5b. Real >2048 Sparse Regime (base_pos=2045, W=67: crosses budget=2048, exercises 512-block SMEM refills!):
        //     Check 16x64 FP8-TC indexer + compact-block radix top-k + pipelined 2Q/CTA sparse v2 vs reference!
        {
            constexpr int32_t kSpBase = 2045;
            constexpr uint32_t kSpW = 67u;
            constexpr uint32_t kStride = 560u;
            auto* d_sc_p8 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kStride * 4ull, 256));
            auto* d_sc_ref = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kStride * 4ull, 256));
            auto* d_blks_p8 = static_cast<int32_t*>(p8_arena.alloc(static_cast<size_t>(kSpW) * (kBudget >> 2) * 4ull, 256));
            auto* d_cells_ref = static_cast<int32_t*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kBudget * 4ull, 256));
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_sc_p8, static_cast<size_t>(kSpW) * kStride * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_sc_ref, static_cast<size_t>(kSpW) * kStride * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk_sp.data(), h_iqk_sp.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_sp.data(), h_qf_sp.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_sp_bf16.data(), h_qf_sp_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Score + compact-block top-k via Phase 8A 16x64 FP8-TC path
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_score_fp8_prefill(
                                   d_iqk, idx_proj, d_iqn, d_sc_p8, kStride, kSpBase, kSpW, kBudget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_topk_prefill(
                                   d_sc_p8, kStride, d_blks_p8, kSpBase, kSpW, kBudget, /*compact_blocks=*/true,
                                   stream, err),
                               err.c_str());
            // Reference: 8x32 FP8-TC scorer + expanded cell top-k (scores_full_batch=false loops 8 tokens at a time)
            for (uint32_t off = 0; off < kSpW; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, kSpW - off);
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                       d_iqk + static_cast<size_t>(off) * idx_proj, idx_proj, d_iqn, nullptr,
                                       d_sc_ref + static_cast<size_t>(off) * kStride, kStride,
                                       d_cells_ref + static_cast<size_t>(off) * kBudget,
                                       kSpBase + static_cast<int32_t>(off), b, kBudget,
                                       idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_p8, 0u, 0, nullptr,
                                       /*scores_full_batch=*/false, /*compact_blocks=*/false),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            // Verify 16x64 scores AND compact block IDs match 8x32 reference 100% identically!
            std::vector<float> h_sp8(kSpW * kStride), h_sref(kSpW * kStride);
            std::vector<int32_t> h_bp8(kSpW * (kBudget >> 2)), h_cref(kSpW * kBudget);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp8.data(), d_sc_p8, h_sp8.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sref.data(), d_sc_ref, h_sref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bp8.data(), d_blks_p8, h_bp8.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cref.data(), d_cells_ref, h_cref.size() * 4ull, err), err.c_str());
            std::vector<float> v_p8, v_ref;
            for (uint32_t t = 0; t < kSpW; ++t) {
                const uint32_t sl = static_cast<uint32_t>(kSpBase + static_cast<int32_t>(t) + 1);
                if (static_cast<int32_t>(sl) <= kBudget) continue;
                const uint32_t nb = sl >> 2;
                const uint32_t need = (static_cast<uint32_t>(kBudget) - (sl & 3u)) >> 2;
                for (uint32_t b = 0; b < nb; ++b) {
                    v_p8.push_back(h_sp8[static_cast<size_t>(t) * kStride + b]);
                    v_ref.push_back(h_sref[static_cast<size_t>(t) * kStride + b]);
                }
                for (uint32_t i = 0; i < need; ++i) {
                    EXTENSA_ASSERT(h_bp8[static_cast<size_t>(t) * (kBudget >> 2) + i] ==
                                   h_cref[static_cast<size_t>(t) * kBudget + i * 4u]);
                }
            }
            p8a_idx_score_rel = rel_l2(v_ref, v_p8);
            EXTENSA_ASSERT(p8a_idx_score_rel < 1e-6);  // bit-exact 16x64 vs 8x32 FP8-TC!

            // Prep Q for [2045..2111] into kv_ref (scratch) so kv_p8 K/V stay untouched, then compare attention!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, kSpBase, kSpW,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, kSpBase, kSpW,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16,
                                   kSpBase, kSpW, h_q, h_kv, head_dim, stream, err, d_blks_p8, kBudget, kv_p8, true),
                               err.c_str());
            for (uint32_t t = 0; t < kSpW; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref + static_cast<size_t>(t) * h_q * head_dim,
                                       kSpBase + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       d_cells_ref + static_cast<size_t>(t) * kBudget, kBudget, kv_p8, nullptr, 0u, 0u),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<uint16_t> h_sp_out(kSpW * h_q * head_dim);
            std::vector<float> h_sp_out_f(kSpW * h_q * head_dim), h_sp_ref(kSpW * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp_out.data(), d_out_bf16, h_sp_out.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp_ref.data(), d_out_ref, h_sp_ref.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < h_sp_out.size(); ++i) h_sp_out_f[i] = bf16_to_f32_host(h_sp_out[i]);
            p8a_sparse2k_rel = rel_l2(h_sp_ref, h_sp_out_f);
            EXTENSA_ASSERT(p8a_sparse2k_rel < 5e-2);  // matches scalar INT4 reference within FP8-TC noise!
        }
    }

    if (!blas.is_sm61()) {
        EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
    }
    blas.release();
    cuda_stream_destroy(stream);

    std::printf("[PASS] prefill_phase7c_dense_floor_kernels (hc_fp8=%.3e hc_inj=%.3e hc_mix=%.3e gdn_fp8=%.3e "
                "qsa_2q=dense:%.2e/same:%.2e/cross:%.2e/sparse:%.2e "
                "p8a=idx:%.2e/d4q:%.2e/chk:%.2e/sp2k:%.2e)\n",
                hc_fp8_rel, hc_inj_rel, hc_mix_rel, gdn_fp8_rel,
                qsa_dense_tc, qsa_same_sel_tc, qsa_cross_tc, qsa_sparse_tc,
                p8a_idx_score_rel, p8a_dense_rel, p8a_chunk_diff, p8a_sparse2k_rel);
}

#ifdef ENABLE_EXPERIMENTAL_NPU_VISION
void test_qwen4_npu_vision() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    struct ScopedEnv {
        const char* name;
        bool had{false};
        std::string old_val;
        explicit ScopedEnv(const char* k) : name(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnv() {
            if (had) compat::set_env(name, old_val.c_str());
            else compat::unset_env(name);
        }
    };

    // 1. Env toggle defaults & parsing
    {
        ScopedEnv g_en("EXTENSA_NPU_VISION");
        ScopedEnv g_pr("EXTENSA_NPU_VISION_PREC");
        ScopedEnv g_mp("EXTENSA_NPU_VISION_MAX_PATCHES");

        compat::unset_env("EXTENSA_NPU_VISION");
        EXTENSA_ASSERT(!npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "0");
        EXTENSA_ASSERT(!npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "1");
        EXTENSA_ASSERT(npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "true");
        EXTENSA_ASSERT(npu_vision_env_enabled());

        compat::unset_env("EXTENSA_NPU_VISION_PREC");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::W8A16);
        compat::set_env("EXTENSA_NPU_VISION_PREC", "fp16");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::FP16);
        compat::set_env("EXTENSA_NPU_VISION_PREC", "w8a16");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::W8A16);

        compat::unset_env("EXTENSA_NPU_VISION_MAX_PATCHES");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 2048u);
        compat::set_env("EXTENSA_NPU_VISION_MAX_PATCHES", "100");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 256u);
        compat::set_env("EXTENSA_NPU_VISION_MAX_PATCHES", "9999");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 3200u);
    }

    // 2. Static bucket selection & CUDA fallback boundary
    EXTENSA_ASSERT(select_npu_vision_bucket(0u) == 0u);
    EXTENSA_ASSERT(select_npu_vision_bucket(4u) == 256u);
    EXTENSA_ASSERT(select_npu_vision_bucket(256u) == 256u);
    EXTENSA_ASSERT(select_npu_vision_bucket(260u) == 576u);
    EXTENSA_ASSERT(select_npu_vision_bucket(576u) == 576u);
    EXTENSA_ASSERT(select_npu_vision_bucket(580u) == 1024u);
    EXTENSA_ASSERT(select_npu_vision_bucket(1024u) == 1024u);
    EXTENSA_ASSERT(select_npu_vision_bucket(1028u) == 2048u);
    EXTENSA_ASSERT(select_npu_vision_bucket(2048u) == 2048u);
    EXTENSA_ASSERT(select_npu_vision_bucket(2052u, 2048u) == 0u);
    EXTENSA_ASSERT(select_npu_vision_bucket(3192u, 3200u) == 3200u);
    EXTENSA_ASSERT(select_npu_vision_bucket(3204u, 3200u) == 0u);

    // 3. FP16 conversion & finite clamping
    EXTENSA_ASSERT(npu_fp16_to_f32(npu_f32_to_fp16(0.0f)) == 0.0f);
    EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(npu_f32_to_fp16(1.0f)) - 1.0f) < 1e-6f);
    EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(npu_f32_to_fp16(-10000.0f)) + 10000.0f) < 16.0f);
    EXTENSA_ASSERT(std::isfinite(npu_fp16_to_f32(npu_f32_to_fp16(1.0e8f))));
    EXTENSA_ASSERT(npu_fp16_to_f32(npu_f32_to_fp16(1.0e8f)) == 65504.0f);

    // 4. Padding attention mask math (valid -> 0.0, padded -> -10000.0)
    {
        std::vector<uint16_t> mask(576u, 0);
        fill_npu_vision_attention_mask(480u, 576u, mask.data());
        for (uint32_t j = 0; j < 480u; ++j) {
            EXTENSA_ASSERT(npu_fp16_to_f32(mask[j]) == 0.0f);
        }
        for (uint32_t j = 480u; j < 576u; ++j) {
            const float mv = npu_fp16_to_f32(mask[j]);
            EXTENSA_ASSERT(mv <= -9900.0f && std::isfinite(mv));
        }
    }

    // 5. 2D axial RoPE cos/sin table math & padded tail identity
    {
        ImageGridTHW g{1u, 4u, 6u};  // 24 patches in 2x2 merge-block order
        const uint32_t bucket = 32u;
        const uint32_t hd = 72u;
        const uint32_t hd2 = hd / 2u;
        std::vector<uint16_t> ctab(bucket * hd2, 0), stab(bucket * hd2, 0);
        fill_npu_vision_rope_2d(g, 2u, hd, 10000.0, bucket, ctab.data(), stab.data());

        // Patch 0 -> (row=0, col=0) => cos=1, sin=0 for all dims
        for (uint32_t j = 0; j < hd2; ++j) {
            EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[j]) - 1.0f) < 1e-3f);
            EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[j])) < 1e-3f);
        }
        // Patch 3 in 2x2 block 0 -> (row=1, col=1) => j=0 uses row=1*inv_freq[0]=1.0, j=18 uses col=1*inv_freq[0]=1.0
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[3u * hd2 + 0u]) - std::cos(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[3u * hd2 + 0u]) - std::sin(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[3u * hd2 + 18u]) - std::cos(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[3u * hd2 + 18u]) - std::sin(1.0f)) < 2e-3f);
        // Padded tail patches [24..31] => identity (cos=1, sin=0)
        for (uint32_t p = 24u; p < bucket; ++p) {
            for (uint32_t j = 0; j < hd2; ++j) {
                EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[p * hd2 + j]) - 1.0f) < 1e-3f);
                EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[p * hd2 + j])) < 1e-3f);
            }
        }
    }

    // 6. Graceful no-op / fallback when disabled or uninitialized
    {
        Qwen4NpuVisionBackend npu;
        EXTENSA_ASSERT(!npu.is_ready());
        std::string err;
        VisionConfig no_vis{};
        no_vis.has_vision = false;
        EXTENSA_ASSERT(!npu.init("/nonexistent", no_vis, err));
        EXTENSA_ASSERT(!err.empty());
        PreprocessedImage dummy{};
        dummy.grid = ImageGridTHW{1u, 16u, 16u};
        EXTENSA_ASSERT(!npu.can_encode({dummy}));
        VisionEmbeddingBatch vb;
        NpuVisionWeightProvider wp{};
        EXTENSA_ASSERT(!npu.encode_images({dummy}, wp, vb, nullptr, err));
    }

    // 7. Live NPU vs CUDA BF16 cosine-similarity parity test (when EXTENSA_TEST_MODEL_DIR + EXTENSA_NPU_VISION=1)
    if (const char* mdir = std::getenv("EXTENSA_TEST_MODEL_DIR"); mdir && mdir[0] != '\0' && npu_vision_env_enabled()) {
        std::string err;
        VisionConfig vcfg{};
        EXTENSA_ASSERT(load_vision_config(mdir, vcfg, err));

        auto make_synth_rgb = [](uint32_t w, uint32_t h) {
            RgbImage im;
            im.width = w;
            im.height = h;
            im.pixels.resize(static_cast<size_t>(w) * h * 3u);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                    im.pixels[idx + 0u] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
                    im.pixels[idx + 1u] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
                    im.pixels[idx + 2u] = static_cast<uint8_t>(((x ^ y) * 37u) & 255u);
                }
            }
            return im;
        };

        // Test both exact-bucket (256x256 -> 256p) and padded-bucket (384x320 -> 480p in bucket 576)
        PreprocessedImage pp_exact{}, pp_pad{};
        EXTENSA_ASSERT(preprocess_image(make_synth_rgb(256u, 256u), vcfg, pp_exact, err));
        EXTENSA_ASSERT(preprocess_image(make_synth_rgb(384u, 320u), vcfg, pp_pad, err));
        EXTENSA_ASSERT(pp_exact.grid.num_patches() == 256u && pp_pad.grid.num_patches() == 480u);

        Qwen4VisionEncoder enc;
        EXTENSA_ASSERT(enc.init(mdir, err));
        if (enc.npu_available()) {
            EXTENSA_ASSERT(enc.can_encode_on_npu({pp_exact, pp_pad}));

            // CUDA BF16 ground truth
            VisionEmbeddingBatch gpu_exact{}, gpu_pad{};
            EXTENSA_ASSERT(enc.encode_images({pp_exact}, gpu_exact, nullptr, nullptr, nullptr, nullptr, 0, err));
            EXTENSA_ASSERT(enc.encode_images({pp_pad}, gpu_pad, nullptr, nullptr, nullptr, nullptr, 0, err));

            // NPU forward (0 MiB VRAM)
            VisionEmbeddingBatch npu_exact{}, npu_pad{}, npu_exact_mem{};
            NpuVisionStats st_exact{}, st_pad{}, st_mem{};
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_exact}, npu_exact, &st_exact, err), err.c_str());
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_pad}, npu_pad, &st_pad, err), err.c_str());
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_exact}, npu_exact_mem, &st_mem, err), err.c_str());
            EXTENSA_ASSERT(st_mem.cache_hit_mem);

            auto bf16_to_f32 = [](uint16_t b) {
                const uint32_t u = static_cast<uint32_t>(b) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                return f;
            };
            auto check_cos = [&](const VisionEmbeddingBatch& g, const VisionEmbeddingBatch& n) -> double {
                EXTENSA_ASSERT(g.total_tokens == n.total_tokens);
                EXTENSA_ASSERT(g.embeddings_bf16.size() == n.embeddings_bf16.size());
                double dot = 0.0, ng = 0.0, nn = 0.0;
                for (size_t i = 0; i < g.embeddings_bf16.size(); ++i) {
                    const float fg = bf16_to_f32(g.embeddings_bf16[i]);
                    const float fn = bf16_to_f32(n.embeddings_bf16[i]);
                    EXTENSA_ASSERT(std::isfinite(fn));
                    dot += static_cast<double>(fg) * fn;
                    ng += static_cast<double>(fg) * fg;
                    nn += static_cast<double>(fn) * fn;
                }
                return (ng > 0.0 && nn > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nn))) : 0.0;
            };

            const double cos_exact = check_cos(gpu_exact, npu_exact);
            const double cos_pad = check_cos(gpu_pad, npu_pad);
            EXTENSA_ASSERT(cos_exact >= 0.995);
            EXTENSA_ASSERT(cos_pad >= 0.995);
            enc.release();

            // Fresh encoder instance must hit disk .blob cache WITHOUT loading 893 MB vision weights!
            Qwen4VisionEncoder enc_cold;
            EXTENSA_ASSERT(enc_cold.init(mdir, err));
            EXTENSA_ASSERT(enc_cold.npu_available());
            VisionEmbeddingBatch npu_disk{};
            NpuVisionStats st_disk{};
            EXTENSA_ASSERT_MSG(enc_cold.encode_images_npu({pp_exact}, npu_disk, &st_disk, err), err.c_str());
            EXTENSA_ASSERT(st_disk.cache_hit_disk);
            EXTENSA_ASSERT(!enc_cold.weights_loaded());  // Skipped 893 MB safetensors read!
            EXTENSA_ASSERT(check_cos(gpu_exact, npu_disk) >= 0.995);
            enc_cold.release();

            std::printf("[PASS] live_qwen4_npu_vision (N=256 cos=%.6f infer=%.1fms; N=480->576 cos=%.6f infer=%.1fms; "
                        "blob_import=%.1fms, 0 MiB VRAM)\n",
                        cos_exact, st_mem.infer_ms, cos_pad, st_pad.infer_ms, st_disk.load_or_compile_ms);
        }
    }

    std::printf("[PASS] qwen4_npu_vision (env toggle, buckets, FP16/mask/2D-RoPE math, graceful fallback)\n");
}
#endif  // ENABLE_EXPERIMENTAL_NPU_VISION

#endif  // EXTENSA_MODEL_QWEN4_MOE
