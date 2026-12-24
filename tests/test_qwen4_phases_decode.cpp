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
static void test_large_blackwell_hc_router() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    ops::cache_decode_grid_hint();
    if (!ops::large_blackwell_decode()) return;

    constexpr uint32_t H = 2048, S = 4, D = H * S, L = 256, B = 8;
    constexpr float eps = 1e-6f;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto upload = [&](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        auto* p = static_cast<T*>(arena.alloc(v.size() * sizeof(T), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(p, v.data(), v.size() * sizeof(T), err), err.c_str());
        return p;
    };
    auto floats = [&](size_t n) { return static_cast<float*>(arena.alloc(n * sizeof(float), 256)); };
    uint32_t seed = 0x51371u;
    auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    std::vector<float> x(B * D), gamma(D), inject(B * S);
    for (auto& v : x) v = (int(random() % 97u) - 48) / 32.f;
    for (auto& v : gamma) v = 0.5f + (random() % 64u) / 64.f;
    for (auto& v : inject) v = (int(random() % 65u) - 32) / 8.f;
    auto* dx = upload(x);
    auto* dg = upload(gamma);
    auto* di = upload(inject);
    std::vector<uint16_t> half_x(B * H);
    for (size_t i = 0; i < half_x.size(); ++i) half_x[i] = ops::detail::f32_to_f16_scalar_rn(x[i]);
    auto* dx16 = upload(half_x);

    // Every group reaches 31, so Q6 has exact scale 256 and row scale 2^-18.
    // Dyadic inputs keep even the unreduced router dot exactly representable in FP32.
    std::vector<float> weights(L * D);
    std::vector<uint16_t> bf(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        const int q = i % 32 == 0 ? 31 : int(random() % 63u) - 31;
        weights[i] = q / 1024.f;
        bf[i] = f32_to_bf16(weights[i]);
    }
    auto* dbf = upload(bf);
    auto pack = [&](uint32_t cols) {
        ops::Q6Matrix w{};
        w.rows = L;
        w.cols = cols;
        w.blocks = static_cast<uint8_t*>(arena.alloc(w.data_bytes(), 256));
        w.row_scales = floats(L);
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(dbf, w.blocks, w.row_scales, L, cols, err), err.c_str());
        return w;
    };
    const auto down = pack(D);
    const auto router = pack(H);
    ops::Fp8Matrix up{};
    up.rows = D;
    up.cols = L;
    std::vector<uint8_t> signs(D * L);
    for (auto& v : signs) v = random() & 1u ? 0x38u : 0xb8u;  // E4M3 +/-1
    up.data = upload(signs);
    up.row_scales = upload(std::vector<float>(D, 1.f / 32.f));

    std::vector<float> mix(B * H), logits(B * L);
    std::vector<uint16_t> slices(8 * B * L);
    for (uint32_t b = 0; b < B; ++b) {
        float lo[L];
        for (uint32_t r = 0; r < L; ++r) {
            float sum = 0;
            for (uint32_t sk = 0; sk < 8; ++sk) {
                float part = 0;
                for (uint32_t k = sk * 1024; k < (sk + 1) * 1024; ++k)
                    part += x[b * D + k] * weights[r * D + k];
                slices[(sk * B + b) * L + r] = ops::detail::f32_to_f16_scalar_rn(part);
                sum += part;
            }
            lo[r] = (sum / S) / (1.f + std::exp(-sum / S));
            for (uint32_t k = 0; k < H; ++k) logits[b * L + r] += x[b * H + k] * weights[r * H + k];
        }
        for (uint32_t r = 0; r < D; ++r) {
            float gate = 0;
            for (uint32_t k = 0; k < L; ++k) gate += signs[r * L + k] == 0x38u ? lo[k] : -lo[k];
            mix[b * H + r % H] += x[b * D + r] / (S * (1.f + std::exp(-gate / 32.f)));
        }
    }

    constexpr size_t scratch = 32768;
    std::vector<uint32_t> guard(64, 0xdeadbeefu), actual_guard(guard.size());
    auto* raw = static_cast<uint8_t*>(arena.alloc(scratch + guard.size() * sizeof(uint32_t), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(raw + scratch, guard.data(), guard.size() * sizeof(uint32_t), err), err.c_str());
    auto* dm = floats(B * H);
    auto* dl = floats(B * L);
    auto* dr = floats(B * D);
    auto* dn = floats(B * D);
    auto* dr_ref = upload(x);
    auto* dn_ref = floats(B * D);
    EXTENSA_ASSERT_MSG(kernels::gr_post_residual(dr_ref, dx, di, H, S, nullptr, err, B), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(dr_ref, dg, dn_ref, H, S, eps, nullptr, err, B), err.c_str());
    std::vector<float> residual(B * D), norm(B * D);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(residual.data(), dr_ref, B * D * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(norm.data(), dn_ref, B * D * sizeof(float), err), err.c_str());

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    auto* dn16 = static_cast<uint16_t*>(arena.alloc(B * D * sizeof(uint16_t), 256));
    std::vector<uint16_t> norm16(B * D);
    for (uint32_t batch : {1u, 2u, 3u, 4u, 5u, 7u, 8u}) {
        std::vector<float> first, observed(batch * (H + L + 2 * D));
        std::vector<uint16_t> partial(8 * batch * L);
        for (unsigned rep = 0; rep <= 5; ++rep) {
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                down, up, dx, reinterpret_cast<float*>(raw), dm, batch, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(router, dx, dl, batch, nullptr, err, rep & 1u ? dx16 : nullptr), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(dr, x.data(), batch * D * sizeof(float), stream, err), err.c_str());
            const bool dual = (rep & 1u) != 0u;
            EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(
                dr, dx, di, dg, dn, H, S, eps, stream, err, batch, dual ? dn16 : nullptr), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(actual_guard.data(), raw + scratch, guard.size() * sizeof(uint32_t), err), err.c_str());
            EXTENSA_ASSERT(guard == actual_guard);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(partial.data(), raw, partial.size() * sizeof(uint16_t), err), err.c_str());
            for (uint32_t sk = 0; sk < 8; ++sk)
                EXTENSA_ASSERT(std::memcmp(partial.data() + sk * batch * L, slices.data() + sk * B * L,
                                           batch * L * sizeof(uint16_t)) == 0);
            size_t offset = 0;
            auto check = [&](const float* p, const std::vector<float>& ref, uint32_t cols, float tol) {
                float* out = observed.data() + offset;
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(out, p, batch * cols * sizeof(float), err), err.c_str());
                for (uint32_t i = 0; i < batch * cols; ++i)
                    EXTENSA_ASSERT(std::isfinite(out[i]) && std::fabs(out[i] - ref[i]) <= tol);
                offset += batch * cols;
            };
            check(dm, mix, H, 5e-4f);
            check(dl, logits, L, 0.f);
            check(dr, residual, D, 1e-6f);
            check(dn, norm, D, 1e-6f);
            if (dual) {
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(norm16.data(), dn16, batch * D * sizeof(uint16_t), err), err.c_str());
                const float* xn = observed.data() + offset - batch * D;
                for (uint32_t i = 0; i < batch * D; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, xn + i, sizeof(bits));
                    bits += 0x7fffu + ((bits >> 16) & 1u);
                    EXTENSA_ASSERT(norm16[i] == (bits >> 16));
                }
            }
            if (!rep) first = observed;
            else EXTENSA_ASSERT(std::memcmp(first.data(), observed.data(), observed.size() * sizeof(float)) == 0);
        }
    }
    cuda_stream_destroy(stream);
    std::printf("[PASS] large Blackwell HC scratch, router and dual residual RMSNorm (B=1,2,3,4,5,7,8; five exact repeats)\n");
}

// =============================================================================
// Wave 4 B1: dedicated batch == 1 NVFP4 MoE down kernel and PDL MXFP8 shared expert (B=1 vector / B=8 TC).
// =============================================================================
namespace extensa::ops {
bool moe_stream8_enabled();  // defined in gemv_moe_nvfp4_decode.cu (internal; test-only declaration)
}

namespace w4b1 {
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    float v;
    if (exp == 0u) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31u) v = man ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(1.0f + static_cast<float>(man) / 1024.0f, static_cast<int>(exp) - 15);
    return sign ? -v : v;
}
inline float round_f16(float v) { return f16_to_f32(extensa::ops::detail::f32_to_f16_scalar_rn(v)); }
inline float e4m3_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0xFu, man = b & 0x7u;
    if (exp == 0u) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, static_cast<int>(exp) - 7);
}
inline float ue8m0_to_f32(uint8_t e) { return e == 0u ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127); }
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
constexpr float kFp4Lut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
struct Cmp {
    double max_abs = 0.0;
    double cos = 1.0;
};
inline Cmp compare(const float* ref, const float* got, size_t n) {
    Cmp c;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < n; ++i) {
        c.max_abs = std::max(c.max_abs, static_cast<double>(std::fabs(ref[i] - got[i])));
        dot += static_cast<double>(ref[i]) * got[i];
        nr += static_cast<double>(ref[i]) * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
    }
    c.cos = (nr > 0.0 && ng > 0.0) ? dot / std::sqrt(nr * ng) : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
    return c;
}
}  // namespace w4b1

// nvfp4_b1_down_kernel (via nvfp4_experts_batch_grouped batch == 1) vs exact CPU reference and vs the
// stream8 down kernel (batch == 2 with a duplicated token): raw E4M3 + SC6 scales, overwrite + accumulate,
// direct num_unique + device num_unique (eager and CUDA-graph replay with U = 8 / 5 / 0), PDL v2 on/off,
// permuted unique_off.
// I = 512 is the Qwen4 shape (single K chunk); I = 1024 exercises the multi-chunk k0 != 0 __syncthreads() path.
static void run_w4_b1_moe_down_parity(uint32_t I) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    ops::cache_decode_grid_hint();
    struct OverrideGuard {
        ~OverrideGuard() {
            ops::set_moe_stream8_override(-1);
            ops::pdl_v2_set_override(-1);
        }
    } guard;
    ops::set_moe_stream8_override(1);

    constexpr uint32_t H = 2048u, U = 8u;
    EXTENSA_ASSERT(I != 0u && (I & 511u) == 0u);
    const uint32_t kData = H * I / 2u, kScales = H * I / 16u;  // identical for gate/up [I,H] and down [H,I]
    std::string err;
    std::mt19937 rng(0xB1D0Bu ^ I);

    // Expert content: FP4 bytes and raw UE4M3 scales (span <= 12 so SC6 packing never needs outliers).
    std::vector<uint8_t> wdat(static_cast<size_t>(U) * 3u * kData), wsc(static_cast<size_t>(U) * 3u * kScales);
    for (auto& b : wdat) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& b : wsc) b = static_cast<uint8_t>(0x30u + rng() % 13u);
    float sc2[U][3];
    for (uint32_t u = 0; u < U; ++u) {
        sc2[u][0] = 0.020f + 0.001f * static_cast<float>(u);
        sc2[u][1] = 0.021f + 0.001f * static_cast<float>(u);
        sc2[u][2] = 0.030f + 0.001f * static_cast<float>(u);
    }
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> h_x(H);
    for (float& v : h_x) v = ud(rng);
    float pw[U];
    uint32_t perm[U];
    for (uint32_t u = 0; u < U; ++u) {
        pw[u] = 0.05f + 0.02f * static_cast<float>(u);
        perm[u] = (u * 5u + 3u) % U;  // permuted pair slots: unique_off[u] != u
    }

    // Exact CPU reference per expert (FP16 x and FP16 inter rounding exactly as the GPU pipeline).
    std::vector<double> contrib(static_cast<size_t>(U) * H);
    {
        std::vector<float> xh(H), inter(I);
        for (uint32_t k = 0; k < H; ++k) xh[k] = w4b1::round_f16(h_x[k]);
        for (uint32_t u = 0; u < U; ++u) {
            const uint8_t* gd = wdat.data() + (u * 3u + 0u) * static_cast<size_t>(kData);
            const uint8_t* updat = wdat.data() + (u * 3u + 1u) * static_cast<size_t>(kData);
            const uint8_t* dd = wdat.data() + (u * 3u + 2u) * static_cast<size_t>(kData);
            const uint8_t* gs = wsc.data() + (u * 3u + 0u) * static_cast<size_t>(kScales);
            const uint8_t* us = wsc.data() + (u * 3u + 1u) * static_cast<size_t>(kScales);
            const uint8_t* ds = wsc.data() + (u * 3u + 2u) * static_cast<size_t>(kScales);
            for (uint32_t r = 0; r < I; ++r) {
                double ga = 0.0, ua = 0.0;
                for (uint32_t grp = 0; grp < H / 16u; ++grp) {
                    double gg = 0.0, uu = 0.0;
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const size_t bi = static_cast<size_t>(r) * (H / 2u) + grp * 8u + j;
                        const double x0 = xh[grp * 16u + 2u * j], x1 = xh[grp * 16u + 2u * j + 1u];
                        gg += w4b1::kFp4Lut[gd[bi] & 0xFu] * x0 + w4b1::kFp4Lut[gd[bi] >> 4] * x1;
                        uu += w4b1::kFp4Lut[updat[bi] & 0xFu] * x0 + w4b1::kFp4Lut[updat[bi] >> 4] * x1;
                    }
                    ga += gg * w4b1::e4m3_to_f32(gs[static_cast<size_t>(r) * (H / 16u) + grp]);
                    ua += uu * w4b1::e4m3_to_f32(us[static_cast<size_t>(r) * (H / 16u) + grp]);
                }
                const float gv = static_cast<float>(ga) * sc2[u][0];
                const float uv = static_cast<float>(ua) * sc2[u][1];
                inter[r] = w4b1::round_f16((gv / (1.0f + std::exp(-gv))) * uv);
            }
            for (uint32_t r = 0; r < H; ++r) {
                double acc = 0.0;
                for (uint32_t grp = 0; grp < I / 16u; ++grp) {
                    double dg = 0.0;
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint8_t b = dd[static_cast<size_t>(r) * (I / 2u) + grp * 8u + j];
                        dg += w4b1::kFp4Lut[b & 0xFu] * inter[grp * 16u + 2u * j] +
                              w4b1::kFp4Lut[b >> 4] * inter[grp * 16u + 2u * j + 1u];
                    }
                    acc += dg * w4b1::e4m3_to_f32(ds[static_cast<size_t>(r) * (I / 16u) + grp]);
                }
                contrib[static_cast<size_t>(u) * H + r] = acc * sc2[u][2] * pw[u];
            }
        }
    }
    auto ref_for = [&](uint32_t u_eff) {
        std::vector<float> ref(H, 0.0f);
        for (uint32_t r = 0; r < H; ++r) {
            double s = 0.0;
            for (uint32_t u = 0; u < u_eff; ++u) s += contrib[static_cast<size_t>(u) * H + r];
            ref[r] = static_cast<float>(s);
        }
        return ref;
    };
    const std::vector<float> ref8 = ref_for(8u), ref5 = ref_for(5u), ref0(H, 0.0f);

    // Slot images: tensor m at m * stride (data then scales), ExpertMeta at 3 * stride.
    const uint64_t stride_raw = kData + kScales, stride_sc6 = kData + kScales * 3u / 4u;
    const uint64_t slot_raw = 3u * stride_raw + 256u, slot_sc6 = 3u * stride_sc6 + 256u;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(U * (slot_raw + slot_sc6) + (8ull << 20), err), err.c_str());
    auto upload = [&](const void* src, size_t bytes) {
        void* dst = arena.alloc(bytes, 256);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dst, src, bytes, err), err.c_str());
        return dst;
    };
    auto build_slots = [&](bool sc6) {
        const uint64_t stride = sc6 ? stride_sc6 : stride_raw;
        const uint64_t slot_bytes = sc6 ? slot_sc6 : slot_raw;
        const uint64_t meta_off = 3u * stride;
        std::vector<uint8_t> img(U * slot_bytes, 0u);
        for (uint32_t u = 0; u < U; ++u) {
            uint8_t* sl = img.data() + u * slot_bytes;
            for (uint32_t m = 0; m < 3u; ++m) {
                std::memcpy(sl + m * stride, wdat.data() + (u * 3u + m) * static_cast<size_t>(kData), kData);
                if (!sc6) std::memcpy(sl + m * stride + kData, wsc.data() + (u * 3u + m) * static_cast<size_t>(kScales), kScales);
            }
            ExpertMeta meta{};
            meta.gate_weight_scale2 = sc2[u][0];
            meta.up_weight_scale2 = sc2[u][1];
            meta.down_weight_scale2 = sc2[u][2];
            std::memcpy(sl + meta_off, &meta, sizeof(meta));
            if (sc6) {
                const uint8_t* s0 = wsc.data() + (u * 3u + 0u) * static_cast<size_t>(kScales);
                EXTENSA_ASSERT(ops::pack_expert_slot_sc6(sl, s0, kScales, kData, s0 + kScales, kScales, stride + kData,
                                                         s0 + 2u * kScales, kScales, 2u * stride + kData, meta_off));
            }
        }
        auto* base = static_cast<const uint8_t*>(upload(img.data(), img.size()));
        std::vector<const uint8_t*> ptrs(U);
        for (uint32_t u = 0; u < U; ++u) ptrs[u] = base + u * slot_bytes;
        return static_cast<const uint8_t* const*>(upload(ptrs.data(), U * sizeof(const uint8_t*)));
    };
    const uint8_t* const* d_slots[2] = {build_slots(false), build_slots(true)};

    // batch == 1 routing (permuted) and batch == 2 routing (token 1 duplicates token 0: stream8 path).
    std::vector<uint32_t> off1(U), cnt1(U, 1u), tok1(U, 0u), off2(U), cnt2(U, 2u), tok2(2u * U);
    std::vector<float> pw1(U), pw2(2u * U);
    for (uint32_t u = 0; u < U; ++u) {
        off1[u] = perm[u];
        pw1[perm[u]] = pw[u];
        off2[u] = 2u * u;
        tok2[2u * u] = 0u;
        tok2[2u * u + 1u] = 1u;
        pw2[2u * u] = pw2[2u * u + 1u] = pw[u];
    }
    auto* d_off1 = static_cast<uint32_t*>(upload(off1.data(), U * 4u));
    auto* d_cnt1 = static_cast<uint32_t*>(upload(cnt1.data(), U * 4u));
    auto* d_tok1 = static_cast<uint32_t*>(upload(tok1.data(), U * 4u));
    auto* d_pw1 = static_cast<float*>(upload(pw1.data(), U * 4u));
    auto* d_off2 = static_cast<uint32_t*>(upload(off2.data(), U * 4u));
    auto* d_cnt2 = static_cast<uint32_t*>(upload(cnt2.data(), U * 4u));
    auto* d_tok2 = static_cast<uint32_t*>(upload(tok2.data(), 2u * U * 4u));
    auto* d_pw2 = static_cast<float*>(upload(pw2.data(), 2u * U * 4u));
    std::vector<float> h_x2(2u * H);
    std::copy(h_x.begin(), h_x.end(), h_x2.begin());
    std::copy(h_x.begin(), h_x.end(), h_x2.begin() + H);
    auto* d_x = static_cast<float*>(upload(h_x2.data(), 2u * H * 4u));
    auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(2u * H * 2u, 256));
    auto* d_inter = static_cast<float*>(arena.alloc(2u * U * I * 4u, 256));
    auto* d_out = static_cast<float*>(arena.alloc(2u * H * 4u, 256));
    auto* d_u = static_cast<uint32_t*>(arena.alloc(256u, 256));
    std::vector<float> seed(2u * H), got(2u * H), got_b2(2u * H);
    for (uint32_t i = 0; i < 2u * H; ++i) seed[i] = 0.25f * std::sin(0.37f * static_cast<float>(i));

    void* st = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());
    const uint64_t g_do = 0u;
    auto launch = [&](bool sc6, bool zero, uint32_t batch, const uint32_t* d_nu) {
        const uint64_t s = sc6 ? stride_sc6 : stride_raw;
        const bool b1 = (batch == 1u);
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_slots[sc6 ? 1 : 0], b1 ? d_off1 : d_off2, b1 ? d_cnt1 : d_cnt2, U,
                               b1 ? d_tok1 : d_tok2, b1 ? d_pw1 : d_pw2, d_x, d_inter, d_out, batch, H, I,
                               g_do, kData, s, s + kData, 2u * s, 2u * s + kData, 3u * s,
                               st, err, zero, d_xf16, /*x_f16_ready=*/false, d_nu),
                           err.c_str());
    };
    auto set_u = [&](uint32_t v) { EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u, &v, 4u, err), err.c_str()); };
    auto seed_out = [&]() { EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out, seed.data(), 2u * H * 4u, err), err.c_str()); };
    auto fetch = [&](std::vector<float>& dst) {
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(dst.data(), d_out, 2u * H * 4u, err), err.c_str());
    };
    w4b1::Cmp worst{0.0, 1.0};
    double worst_s8 = 0.0;
    uint32_t n_checks = 0u;
    auto check = [&](const std::vector<float>& ref, bool zero, const char* tag) {
        std::vector<float> exp(H);
        for (uint32_t r = 0; r < H; ++r) exp[r] = ref[r] + (zero ? 0.0f : seed[r]);
        const w4b1::Cmp c = w4b1::compare(exp.data(), got.data(), H);
        // Rows past batch 1 must never be touched.
        for (uint32_t r = H; r < 2u * H; ++r) EXTENSA_ASSERT_MSG(got[r] == seed[r], tag);
        if (!(c.max_abs <= 1e-2 && c.cos >= 0.9999)) {
            std::printf("  w4_b1_moe_down %s: max_abs=%.3e cos=%.7f\n", tag, c.max_abs, c.cos);
            EXTENSA_ASSERT_MSG(false, "nvfp4_b1_down parity vs FP32 reference failed");
        }
        worst.max_abs = std::max(worst.max_abs, c.max_abs);
        worst.cos = std::min(worst.cos, c.cos);
        ++n_checks;
    };

    for (int pdl : {0, 1}) {
        ops::pdl_v2_set_override(pdl);
        for (bool sc6 : {false, true}) {
            for (bool zero : {true, false}) {
                seed_out();
                launch(sc6, zero, 1u, nullptr);
                fetch(got);
                check(ref8, zero, "direct U=8");
                // uv = 12 > max_unique = 8: the kernel must clamp *num_unique_dev to 8 (never read past s_x/s_slot).
                for (uint32_t uv : {8u, 5u, 0u, 12u}) {
                    set_u(uv);
                    seed_out();
                    launch(sc6, zero, 1u, d_u);
                    fetch(got);
                    check(uv >= 8u ? ref8 : (uv == 5u ? ref5 : ref0), zero, "device U");
                }
            }
            // CUDA graph: capture once with num_unique_dev, replay with U changed on device (no recapture).
            void* gexec = nullptr;
            EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(st, err), err.c_str());
            launch(sc6, /*zero=*/true, 1u, d_u);
            EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(st, gexec, err), err.c_str());
            for (uint32_t uv : {5u, 8u, 0u, 12u, 8u}) {
                set_u(uv);
                seed_out();
                EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, st, err), err.c_str());
                fetch(got);
                check(uv >= 8u ? ref8 : (uv == 5u ? ref5 : ref0), true, "graph U");
            }
            cuda_graph_exec_destroy(gexec);

            // Cross-check vs the stream8 down kernel (batch == 2, both tokens == token 0 of batch 1).
            seed_out();
            launch(sc6, true, 1u, nullptr);
            fetch(got);
            seed_out();
            launch(sc6, true, 2u, nullptr);
            fetch(got_b2);
            for (uint32_t r = 0; r < H; ++r) {
                worst_s8 = std::max(worst_s8, static_cast<double>(std::fabs(got[r] - got_b2[r])));
                worst_s8 = std::max(worst_s8, static_cast<double>(std::fabs(got[r] - got_b2[H + r])));
            }
            EXTENSA_ASSERT_MSG(worst_s8 <= 2e-3, "nvfp4_b1_down vs nvfp4_grouped_down_stream8 mismatch");
        }
    }
    ops::pdl_v2_set_override(-1);
    cuda_stream_destroy(st);
    std::printf("[PASS] w4_b1_moe_down I=%u (%s path, %u checks: raw/SC6 x zero/acc x direct/device/graph "
                "U=8,5,0,12(clamp) x PDL0/1, permuted off) max_abs=%.3e cos=%.7f | vs stream8 max_abs=%.3e\n",
                I, ops::large_blackwell_decode() ? "nvfp4_b1_down" : "stream8", n_checks, worst.max_abs, worst.cos,
                worst_s8);
}

static void test_w4_b1_moe_down_parity() {
    if (!extensa::ops::moe_stream8_enabled()) {
        std::printf("[SKIP] w4_b1_moe_down (stream8 decode unavailable on this GPU)\n");
        return;
    }
    run_w4_b1_moe_down_parity(512u);
    run_w4_b1_moe_down_parity(1024u);
}

// shared_expert_fused_mxfp8_batch: batch == 1 (vector + PDL path on large Blackwell) and batch == 8
// (m16n8k16 TC + PDL path) vs exact CPU reference, PDL0 vs PDL1 bit-exactness, B=1 vs B=8 row-0 agreement,
// x_f16_ready=true reuse, and a PDL CUDA-graph replay.
static void test_w4_shared_expert_mxfp8_b1_b8() {
    using namespace extensa;
    ops::cache_decode_grid_hint();
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major * 10 + dev.cc_minor < 75) {
        std::printf("[SKIP] w4_shared_expert_mxfp8 (needs sm_75+ TC path)\n");
        return;
    }
    struct OverrideGuard {
        ~OverrideGuard() { ops::pdl_v2_set_override(-1); }
    } guard;
    constexpr uint32_t Hd = 2048u, Ii = 512u, Bmax = 8u;
    std::mt19937 rng(0x5E8B1u);
    auto rand_fp8 = [&]() -> uint8_t {
        const uint32_t sign = rng() & 1u, exp = 5u + rng() % 5u, man = rng() & 7u;  // |w| in [2^-2, 2^2)
        return static_cast<uint8_t>((sign << 7) | (exp << 3) | man);
    };
    std::vector<uint8_t> gw(static_cast<size_t>(Ii) * Hd), uw(gw.size()), dw(static_cast<size_t>(Hd) * Ii);
    std::vector<uint8_t> gs(Ii * (Hd / 32u)), us(gs.size()), ds(Hd * (Ii / 32u));
    for (auto& b : gw) b = rand_fp8();
    for (auto& b : uw) b = rand_fp8();
    for (auto& b : dw) b = rand_fp8();
    for (auto& b : gs) b = static_cast<uint8_t>(121u + rng() % 3u);  // 2^-6 .. 2^-4
    for (auto& b : us) b = static_cast<uint8_t>(121u + rng() % 3u);
    for (auto& b : ds) b = static_cast<uint8_t>(121u + rng() % 3u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<uint16_t> eg(Hd);
    for (auto& v : eg) v = w4b1::f32_to_bf16_rn(0.05f * ud(rng));
    std::vector<float> h_x(Bmax * Hd);
    for (float& v : h_x) v = ud(rng);

    // Exact CPU reference.
    std::vector<float> ref_out(Bmax * Hd), ref_gs(Bmax);
    for (uint32_t b = 0; b < Bmax; ++b) {
        std::vector<float> xh(Hd), inter(Ii);
        double gsum = 0.0;
        for (uint32_t k = 0; k < Hd; ++k) {
            xh[k] = w4b1::round_f16(h_x[b * Hd + k]);
            gsum += static_cast<double>(w4b1::bf16_to_f32(eg[k])) * h_x[b * Hd + k];
        }
        ref_gs[b] = static_cast<float>(gsum);
        for (uint32_t r = 0; r < Ii; ++r) {
            double ga = 0.0, ua = 0.0;
            for (uint32_t k = 0; k < Hd; ++k) {
                const size_t wi = static_cast<size_t>(r) * Hd + k, si = static_cast<size_t>(r) * (Hd / 32u) + k / 32u;
                ga += static_cast<double>(w4b1::e4m3_to_f32(gw[wi])) * w4b1::ue8m0_to_f32(gs[si]) * xh[k];
                ua += static_cast<double>(w4b1::e4m3_to_f32(uw[wi])) * w4b1::ue8m0_to_f32(us[si]) * xh[k];
            }
            const float gv = static_cast<float>(ga), uv = static_cast<float>(ua);
            inter[r] = w4b1::round_f16((gv / (1.0f + std::exp(-gv))) * uv);
        }
        for (uint32_t r = 0; r < Hd; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0; k < Ii; ++k) {
                acc += static_cast<double>(w4b1::e4m3_to_f32(dw[static_cast<size_t>(r) * Ii + k])) *
                       w4b1::ue8m0_to_f32(ds[static_cast<size_t>(r) * (Ii / 32u) + k / 32u]) * inter[k];
            }
            ref_out[b * Hd + r] = static_cast<float>(acc);
        }
    }

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto upload = [&](const void* src, size_t bytes) {
        void* dst = arena.alloc(bytes, 256);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dst, src, bytes, err), err.c_str());
        return dst;
    };
    ops::MxFp8Matrix mg{}, mu{}, md{};
    mg.rows = mu.rows = Ii;
    mg.cols = mu.cols = Hd;
    md.rows = Hd;
    md.cols = Ii;
    mg.data = static_cast<uint8_t*>(upload(gw.data(), gw.size()));
    mu.data = static_cast<uint8_t*>(upload(uw.data(), uw.size()));
    md.data = static_cast<uint8_t*>(upload(dw.data(), dw.size()));
    mg.scales = static_cast<uint8_t*>(upload(gs.data(), gs.size()));
    mu.scales = static_cast<uint8_t*>(upload(us.data(), us.size()));
    md.scales = static_cast<uint8_t*>(upload(ds.data(), ds.size()));
    auto* d_eg = static_cast<uint16_t*>(upload(eg.data(), eg.size() * 2u));
    auto* d_x = static_cast<float*>(upload(h_x.data(), h_x.size() * 4u));
    auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(Bmax * Hd * 2u, 256));
    auto* d_inter = static_cast<uint16_t*>(arena.alloc(Bmax * Ii * 2u, 256));
    auto* d_out = static_cast<float*>(arena.alloc(Bmax * Hd * 4u, 256));
    auto* d_gs = static_cast<float*>(arena.alloc(256u, 256));
    void* st = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());

    auto run = [&](uint32_t batch, int pdl, bool ready, std::vector<float>& out, std::vector<float>& gsc) {
        ops::pdl_v2_set_override(pdl);
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_out, Bmax * Hd * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(mg, mu, md, d_eg, d_x, d_xf16, d_inter, d_out, d_gs,
                                                                batch, st, err, ready),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        out.assign(batch * Hd, 0.0f);
        gsc.assign(batch, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(out.data(), d_out, batch * Hd * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(gsc.data(), d_gs, batch * 4u, err), err.c_str());
    };
    auto verify = [&](uint32_t batch, const std::vector<float>& out, const std::vector<float>& gsc, const char* tag) {
        const w4b1::Cmp c = w4b1::compare(ref_out.data(), out.data(), batch * Hd);
        double gerr = 0.0;
        for (uint32_t b = 0; b < batch; ++b) gerr = std::max(gerr, static_cast<double>(std::fabs(gsc[b] - ref_gs[b])));
        if (!(c.max_abs <= 1e-2 && c.cos >= 0.99999 && gerr <= 1e-4)) {
            std::printf("  w4_shared_mxfp8 %s: max_abs=%.3e cos=%.7f gate_err=%.3e\n", tag, c.max_abs, c.cos, gerr);
            EXTENSA_ASSERT_MSG(false, "shared_expert_fused_mxfp8_batch parity vs FP32 reference failed");
        }
        return c;
    };

    std::vector<float> o1p0, g1p0, o1p1, g1p1, o8p0, g8p0, o8p1, g8p1, o1r, g1r;
    run(1u, 0, false, o1p0, g1p0);
    run(1u, 1, false, o1p1, g1p1);
    run(8u, 0, false, o8p0, g8p0);
    run(8u, 1, false, o8p1, g8p1);
    run(1u, 1, true, o1r, g1r);  // x_f16 already populated by the previous launch
    const w4b1::Cmp c1 = verify(1u, o1p1, g1p1, "B=1 PDL1");
    verify(1u, o1p0, g1p0, "B=1 PDL0");
    const w4b1::Cmp c8 = verify(8u, o8p1, g8p1, "B=8 PDL1");
    verify(8u, o8p0, g8p0, "B=8 PDL0");
    verify(1u, o1r, g1r, "B=1 x_f16_ready");
    EXTENSA_ASSERT_MSG(o1p0 == o1p1 && g1p0 == g1p1, "B=1 shared expert PDL0 vs PDL1 not bit-exact");
    EXTENSA_ASSERT_MSG(o8p0 == o8p1 && g8p0 == g8p1, "B=8 shared expert PDL0 vs PDL1 not bit-exact");
    EXTENSA_ASSERT_MSG(o1r == o1p1, "B=1 x_f16_ready=true result differs");
    double cross = 0.0;
    for (uint32_t r = 0; r < Hd; ++r) cross = std::max(cross, static_cast<double>(std::fabs(o1p1[r] - o8p1[r])));
    EXTENSA_ASSERT_MSG(cross <= 2e-3, "B=1 vector path vs B=8 TC path row 0 mismatch");

    // Fresh second input (h_x row 1 uploaded into d_x row 0): eager B=1 PDL1 reference for the graph replays.
    auto set_x_row0 = [&](uint32_t src_row) {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data() + static_cast<size_t>(src_row) * Hd, Hd * 4u, err),
                           err.c_str());
    };
    std::vector<float> o1b, g1b;
    set_x_row0(1u);
    run(1u, 1, false, o1b, g1b);
    {
        const w4b1::Cmp cb = w4b1::compare(ref_out.data() + Hd, o1b.data(), Hd);
        const double gerr_b = std::fabs(static_cast<double>(g1b[0]) - ref_gs[1]);
        if (!(cb.max_abs <= 1e-2 && cb.cos >= 0.99999 && gerr_b <= 1e-4)) {
            std::printf("  w4_shared_mxfp8 B=1 x2: max_abs=%.3e cos=%.7f gate_err=%.3e\n", cb.max_abs, cb.cos, gerr_b);
            EXTENSA_ASSERT_MSG(false, "shared_expert_fused_mxfp8_batch second-input parity failed");
        }
    }
    EXTENSA_ASSERT_MSG(o1b != o1p1, "second shared-expert input must produce a distinct output");
    set_x_row0(0u);

    // PDL CUDA graph: f32->f16 + gate_up + down captured with programmatic edges. Every intermediate starts
    // zeroed and replays 2/3 run on a fresh x, so stale d_xf16 / d_inter / d_gs / d_out can never mask a
    // broken PDL edge.
    std::vector<float> og, gg;
    {
        ops::pdl_v2_set_override(1);
        void* gexec = nullptr;
        auto zero_all = [&]() {
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_out, Bmax * Hd * 4u, st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_xf16, Bmax * Hd * 2u, st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_inter, Bmax * Ii * 2u, st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_gs, 256u, st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        };
        auto read_back = [&]() {
            og.assign(Hd, 0.0f);
            gg.assign(1u, 0.0f);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(og.data(), d_out, Hd * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gg.data(), d_gs, 4u, err), err.c_str());
        };
        zero_all();
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(mg, mu, md, d_eg, d_x, d_xf16, d_inter, d_out, d_gs,
                                                                1u, st, err, false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(st, gexec, err), err.c_str());
        // Replay 1: original x.
        EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        read_back();
        EXTENSA_ASSERT_MSG(og == o1p1 && gg == g1p1, "B=1 shared expert PDL graph replay 1 not bit-exact");
        // Replays 2/3: fresh x, intermediates re-zeroed before replay 2.
        set_x_row0(1u);
        zero_all();
        for (int it = 0; it < 2; ++it) {
            EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, st, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
            read_back();
            EXTENSA_ASSERT_MSG(og == o1b && gg == g1b, "B=1 shared expert PDL graph replay on fresh x not bit-exact");
        }
        cuda_graph_exec_destroy(gexec);
        set_x_row0(0u);
    }
    ops::pdl_v2_set_override(-1);
    cuda_stream_destroy(st);
    std::printf("[PASS] w4_shared_expert_mxfp8 (B=1 %s, B=8 tc; PDL0==PDL1 bit-exact, graph replay) "
                "B1 max_abs=%.3e cos=%.7f | B8 max_abs=%.3e cos=%.7f | B1 vs B8 row0=%.3e\n",
                ops::large_blackwell_decode() ? "vector b1" : "tc", c1.max_abs, c1.cos, c8.max_abs, c8.cos, cross);
}

void test_phase5_kernel_floor_and_pdl() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Verify compact DFlash2 shortlist & 1024-token dynamic supplement constants.
    static_assert(DFlash2Drafter::kDefaultDraftVocabLimit == 40960u, "Default draft shortlist must be 40960");
    static_assert(DFlash2Drafter::kMaxDynamicSuppTokens == 1024u, "Dynamic supplement must hold 1024 context tokens");
    static_assert(DFlash2Drafter::kMaxSuppTokens == 1088u, "Total supplement = 64 specials + 1024 dynamic");
    static_assert(DFlash2Drafter::kMaxSuppTokens <= 2048u, "Supplement must fit in 1 topk_chunk block");

    // 2. Verify Blackwell/Hopper PDL runtime capability guard & override toggle.
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    const bool expect_hw_pdl = (dev.cc_major >= 9);
    EXTENSA_ASSERT(pdl_supported() == expect_hw_pdl);
    pdl_set_override(0);
    EXTENSA_ASSERT(!pdl_enabled());
    pdl_set_override(1);
    EXTENSA_ASSERT(pdl_enabled() == expect_hw_pdl);
    pdl_set_override(-1);
    test_large_blackwell_hc_router();
    test_w4_b1_moe_down_parity();
    test_w4_shared_expert_mxfp8_b1_b8();

    // 3. Verify fused DFlash2 kernels (bf16_to_f32_rmsnorm, dyn_conv2_add_rmsnorm, interleaved qk_rope_ring_write,
    //    6-split sliding_window_gqa) match unfused references AND verify PDL=1 vs PDL=0 parity inside CUDA Graph!
    constexpr uint32_t B = 8u, H = 2048u, G = 16u, groups = H / G, ld_dyn = 4u * groups;
    constexpr uint32_t n_q = 16u, n_kv = 2u, hd = 128u, KV = n_kv * hd, ring_cap = 2112u, window = 2048u;
    constexpr float eps = 1e-6f;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    std::mt19937 rng(20261209);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint16_t> h_emb(B * H);
    std::vector<float> h_w(H), h_xconv(B * H), h_dyn(B * ld_dyn), h_base(4u * H), h_res(B * H);
    for (auto& v : h_emb) v = f32_to_bf16(nd(rng));
    for (auto& v : h_w) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_xconv) v = nd(rng);
    for (auto& v : h_dyn) v = 0.2f * nd(rng);
    for (auto& v : h_base) v = 0.3f * nd(rng);
    for (auto& v : h_res) v = nd(rng);

    auto* d_emb = static_cast<uint16_t*>(arena.alloc(h_emb.size() * 2ull, 256));
    auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
    auto* d_x1 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_x2 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xn1 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xn2 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xc = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_dyn = static_cast<float*>(arena.alloc(B * ld_dyn * 4ull, 256));
    auto* d_base = static_cast<float*>(arena.alloc(4u * H * 4ull, 256));
    auto* d_bh = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb, h_emb.data(), h_emb.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xc, h_xconv.data(), h_xconv.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dyn, h_dyn.data(), h_dyn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_base, h_base.data(), h_base.size() * 4ull, err), err.c_str());

    // 3a. bf16_to_f32_rmsnorm vs unfused bf16_to_f32 + rmsnorm_rows
    EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32(d_emb, d_x1, B * H, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::rmsnorm_rows(d_x1, d_w, d_xn1, B, H, eps, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32_rmsnorm(d_emb, d_w, d_x2, d_xn2, B, H, eps, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> ox1(B * H), ox2(B * H), oxn1(B * H), oxn2(B * H);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox1.data(), d_x1, ox1.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox2.data(), d_x2, ox2.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn1, oxn1.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn2, oxn2.size() * 4ull, err), err.c_str());
    float bf_diff = 0.0f;
    for (size_t i = 0; i < ox1.size(); ++i) {
        bf_diff = std::max(bf_diff, std::fabs(ox1[i] - ox2[i]));
        bf_diff = std::max(bf_diff, std::fabs(oxn1[i] - oxn2[i]));
    }
    EXTENSA_ASSERT(bf_diff < 1e-5f);

    // 3b. dyn_conv2_add_rmsnorm (out_row_start=0 and out_row_start=1) vs unfused 3 kernels
    auto check_fused_conv = [&](uint32_t out_row_start) -> float {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x1, h_res.data(), h_res.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x2, h_res.data(), h_res.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_xc, d_dyn + 2u * groups, ld_dyn, d_base + 2u * H,
                                                      d_bh, B, H, G, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::add_inplace(d_x1, d_bh, B * H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::rmsnorm_rows(d_x1 + static_cast<size_t>(out_row_start) * H,
                                                         d_w, d_xn1, B - out_row_start, H, eps, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2_add_rmsnorm(d_xc, d_dyn + 2u * groups, ld_dyn, d_base + 2u * H,
                                                                  d_x2, d_w, d_xn2, B, H, G, eps, out_row_start,
                                                                  nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox1.data(), d_x1, ox1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox2.data(), d_x2, ox2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn1, (B - out_row_start) * H * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn2, (B - out_row_start) * H * 4ull, err), err.c_str());
        float md = 0.0f;
        for (size_t i = static_cast<size_t>(out_row_start) * H; i < ox1.size(); ++i) {
            md = std::max(md, std::fabs(ox1[i] - ox2[i]));
        }
        for (size_t i = 0; i < (B - out_row_start) * H; ++i) {
            md = std::max(md, std::fabs(oxn1[i] - oxn2[i]));
        }
        return md;
    };
    const float conv_diff0 = check_fused_conv(0u);
    const float conv_diff1 = check_fused_conv(1u);
    EXTENSA_ASSERT(conv_diff0 < 1e-5f && conv_diff1 < 1e-5f);

    // 3c. Interleaved qk_rope_ring_write (kv_row_stride=2*KV) + 6-split sliding_window_gqa + CUDA Graph PDL=0 vs PDL=1
    std::vector<float> h_q(B * n_q * hd), h_k(B * KV), h_v(B * KV), h_kv_int(B * 2u * KV), h_qn(hd), h_kn(hd);
    for (auto& v : h_q) v = nd(rng);
    for (uint32_t t = 0u; t < B; ++t) {
        for (uint32_t i = 0u; i < KV; ++i) {
            const float kv = nd(rng);
            const float vv = nd(rng);
            h_k[t * KV + i] = kv;
            h_v[t * KV + i] = vv;
            h_kv_int[t * 2u * KV + i] = kv;
            h_kv_int[t * 2u * KV + KV + i] = vv;
        }
    }
    for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);

    std::vector<uint16_t> h_rk(ring_cap * KV), h_rv(ring_cap * KV);
    for (auto& v : h_rk) v = f32_to_bf16(nd(rng));
    for (auto& v : h_rv) v = f32_to_bf16(nd(rng));

    auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_k = static_cast<float*>(arena.alloc(h_k.size() * 4ull, 256));
    auto* d_v = static_cast<float*>(arena.alloc(h_v.size() * 4ull, 256));
    auto* d_kv_int = static_cast<float*>(arena.alloc(h_kv_int.size() * 4ull, 256));
    auto* d_qn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
    auto* d_qo1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_qo2 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_rk1 = static_cast<uint16_t*>(arena.alloc(h_rk.size() * 2ull, 256));
    auto* d_rv1 = static_cast<uint16_t*>(arena.alloc(h_rv.size() * 2ull, 256));
    auto* d_rk2 = static_cast<uint16_t*>(arena.alloc(h_rk.size() * 2ull, 256));
    auto* d_rv2 = static_cast<uint16_t*>(arena.alloc(h_rv.size() * 2ull, 256));
    auto* d_ao_ref = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_sp6 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_pdl0 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_pdl1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    constexpr uint32_t kSwaScratchFloats = 248320u;
    auto* d_swa_sc = static_cast<float*>(arena.alloc(kSwaScratchFloats * 4ull, 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_int, h_kv_int.data(), h_kv_int.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), hd * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), hd * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk1, h_rk.data(), h_rk.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv1, h_rv.data(), h_rv.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk2, h_rk.data(), h_rk.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv2, h_rv.data(), h_rv.size() * 2ull, err), err.c_str());

    constexpr int32_t kPos0 = 2040;
    EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_k, d_v, d_qn, d_kn, d_qo1, d_rk1, d_rv1,
                                                           B, kPos0, ring_cap, n_q, n_kv, hd, eps, 1e7,
                                                           nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_kv_int, d_kv_int + KV, d_qn, d_kn, d_qo2, d_rk2, d_rv2,
                                                           B, kPos0, ring_cap, n_q, n_kv, hd, eps, 1e7,
                                                           nullptr, err, nullptr, 2u * KV), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo1, d_rk1, d_rv1, d_ao_ref, B, kPos0, window, ring_cap,
                                                           true, n_q, n_kv, hd, nullptr, err, nullptr, nullptr), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo2, d_rk2, d_rv2, d_ao_sp6, B, kPos0, window, ring_cap,
                                                           true, n_q, n_kv, hd, nullptr, err, nullptr,
                                                           d_swa_sc, kSwaScratchFloats), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> ao_ref(h_q.size()), ao_sp6(h_q.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_ref.data(), d_ao_ref, ao_ref.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_sp6.data(), d_ao_sp6, ao_sp6.size() * 4ull, err), err.c_str());
    float swa6_diff = 0.0f;
    for (size_t i = 0; i < ao_ref.size(); ++i) swa6_diff = std::max(swa6_diff, std::fabs(ao_ref[i] - ao_sp6[i]));
    EXTENSA_ASSERT(swa6_diff < 1e-4f);

    // 3d. Capture & launch a chained DFlash2 CUDA Graph under PDL=0 vs PDL=1 and assert bit-exact/exact parity!
    void* st = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());
    auto run_graph_with_pdl = [&](int pdl_mode, float* out_dev) {
        pdl_set_override(pdl_mode);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rk2, h_rk.data(), h_rk.size() * 2ull, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rv2, h_rv.data(), h_rv.size() * 2ull, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32_rmsnorm(d_emb, d_w, d_x2, d_xn2, B, H, eps, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_xn2, d_dyn, ld_dyn, d_base, d_bh, B, H, G, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_kv_int, d_kv_int + KV, d_qn, d_kn, d_qo2,
                                                               d_rk2, d_rv2, B, kPos0, ring_cap, n_q, n_kv, hd,
                                                               eps, 1e7, st, err, nullptr, 2u * KV), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo2, d_rk2, d_rv2, out_dev, B, kPos0, window, ring_cap,
                                                               true, n_q, n_kv, hd, st, err, nullptr,
                                                               d_swa_sc, kSwaScratchFloats), err.c_str());
        void* gexec = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(st, gexec, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        cuda_graph_exec_destroy(gexec);
    };
    run_graph_with_pdl(0, d_ao_pdl0);
    run_graph_with_pdl(1, d_ao_pdl1);
    pdl_set_override(-1);
    cuda_stream_destroy(st);

    std::vector<float> ao_p0(h_q.size()), ao_p1(h_q.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_p0.data(), d_ao_pdl0, ao_p0.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_p1.data(), d_ao_pdl1, ao_p1.size() * 4ull, err), err.c_str());
    float pdl_diff = 0.0f;
    for (size_t i = 0; i < ao_p0.size(); ++i) pdl_diff = std::max(pdl_diff, std::fabs(ao_p0[i] - ao_p1[i]));
    EXTENSA_ASSERT(pdl_diff < 1e-6f);

    std::printf("[PASS] phase5_kernel_floor_and_pdl (cc=%d.%d, pdl_hw=%d, bf_norm=%.2e, conv0=%.2e, conv1=%.2e, swa6=%.2e, pdl_graph_diff=%.2e)\n",
                dev.cc_major, dev.cc_minor, expect_hw_pdl ? 1 : 0, bf_diff, conv_diff0, conv_diff1, swa6_diff, pdl_diff);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_q6_bitplane_registry_lifecycle() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;
    constexpr uint32_t R = 64u;
    constexpr uint32_t C = 1024u;

    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] q6_bitplane_registry_lifecycle (SM61)\n");
        return;
    }
    void* stream = nullptr;

    EXTENSA_ASSERT_MSG(
        cuda_stream_create(stream, err), err.c_str());

    Q6Matrix released_view{};

    {
        Qwen4Weights weights;
        auto& q6 = weights.lm_head;

        q6.rows = R;
        q6.cols = C;

        const uint64_t arena_bytes =
            static_cast<uint64_t>(R) * C * sizeof(uint16_t)
            + q6.data_bytes()
            + q6.row_scale_bytes()
            + 4096u;

        EXTENSA_ASSERT_MSG(
            weights.dense_vram.init(arena_bytes, err),
            err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(
            weights.dense_vram.alloc(
                R * C * sizeof(uint16_t), 256));

        q6.blocks = static_cast<uint8_t*>(
            weights.dense_vram.alloc(q6.data_bytes(), 256));

        q6.row_scales = static_cast<float*>(
            weights.dense_vram.alloc(q6.row_scale_bytes(), 256));

        std::vector<uint16_t> h_bf16(R * C, 0x3F80u);

        EXTENSA_ASSERT_MSG(
            cuda_copy_h2d(
                d_bf16, h_bf16.data(),
                h_bf16.size() * sizeof(uint16_t), err),
            err.c_str());

        EXTENSA_ASSERT_MSG(
            quantize_bf16_to_q6_32(
                d_bf16, q6.blocks, q6.row_scales,
                R, C, err),
            err.c_str());

        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT(!q6_is_bitplane(q6));

        EXTENSA_ASSERT_MSG(
            q6_repack_bitplane_inplace(q6, stream, err),
            err.c_str());

        EXTENSA_ASSERT_MSG(
            cuda_stream_sync(stream, err), err.c_str());

        EXTENSA_ASSERT(q6_is_bitplane(q6));

        released_view = q6;
    }

    // The owner has been destroyed. Inspect metadata only;
    // never dereference the released GPU allocation.
    EXTENSA_ASSERT(!q6_is_bitplane(released_view));

    cuda_stream_destroy(stream);

    std::printf(
        "[PASS] q6_bitplane_registry_lifecycle\n");
}

static void test_q6_bitplane_lifecycle_reload_and_parity() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;
    constexpr uint32_t R = 128u;
    constexpr uint32_t C = 1024u;

    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] q6_bitplane_lifecycle_reload_and_parity (SM61)\n");
        return;
    }

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    const uint64_t screen_ws = gemv_q6_lmhead_screen_scratch_bytes(R, C, 1u, 1u);
    const uint64_t full_ws = static_cast<uint64_t>((R + 15u) / 16u) * 8ull * 8ull;
    const uint64_t ws_bytes = std::max(screen_ws, full_ws);

    VramArena eval_arena;
    EXTENSA_ASSERT_MSG(
        eval_arena.init(align_up(C * sizeof(float) + ws_bytes + 4096u, 256u), err),
        err.c_str());
    auto* d_x = static_cast<float*>(eval_arena.alloc(C * sizeof(float), 256));
    void* d_ws = eval_arena.alloc(ws_bytes, 256);
    auto* d_id = static_cast<int32_t*>(eval_arena.alloc(sizeof(int32_t), 256));

    std::vector<float> h_x(C);
    for (uint32_t c = 0u; c < C; ++c) {
        h_x[c] = ((c & 1u) == 0u) ? 0.5f : -0.25f;
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

    auto make_weights = [&](uint32_t hot_row) {
        std::vector<uint16_t> h_bf16(static_cast<size_t>(R) * C);
        for (uint32_t r = 0u; r < R; ++r) {
            const float gain = (r == hot_row) ? 0.5f : -0.1f;
            for (uint32_t c = 0u; c < C; ++c) {
                h_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(gain * h_x[c]);
            }
        }
        return h_bf16;
    };

    auto check_screened_argmax = [&](const Q6Matrix& q6, int32_t expected_row) {
        int32_t full_id = -1;
        int32_t scr_id = -1;
        EXTENSA_ASSERT_MSG(
            gemv_q6_lmhead_argmax_batch(q6, d_x, 1u, d_ws, d_id, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&full_id, d_id, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT_MSG(
            gemv_q6_lmhead_screened_argmax_batch(q6, d_x, 1u, d_ws, d_id, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&scr_id, d_id, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT(full_id == expected_row);
        EXTENSA_ASSERT(scr_id == expected_row);
    };

    Q6Matrix probe_sz{};
    probe_sz.rows = R;
    probe_sz.cols = C;
    const uint64_t dense_bytes = align_up(
        static_cast<uint64_t>(R) * C * sizeof(uint16_t) +
        probe_sz.data_bytes() + probe_sz.row_scale_bytes() + 4096u, 256u);

    auto populate_weights = [&](Qwen4Weights& w, uint16_t*& d_bf16_out, uint32_t hot_row) {
        w.lm_head = {};
        w.lm_head.rows = R;
        w.lm_head.cols = C;
        EXTENSA_ASSERT_MSG(w.dense_vram.init(dense_bytes, err), err.c_str());
        d_bf16_out = static_cast<uint16_t*>(w.dense_vram.alloc(static_cast<size_t>(R) * C * sizeof(uint16_t), 256));
        w.lm_head.blocks = static_cast<uint8_t*>(w.dense_vram.alloc(w.lm_head.data_bytes(), 256));
        w.lm_head.row_scales = static_cast<float*>(w.dense_vram.alloc(w.lm_head.row_scale_bytes(), 256));
        auto h_bf16 = make_weights(hot_row);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16_out, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16_out, w.lm_head.blocks, w.lm_head.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    };

    // 1. Destroy + recreate lifecycle (simulating idle-sleep release + address reuse) with distinct weights.
    const void* first_blocks = nullptr;
    bool reused_addr = false;
    {
        Qwen4Weights w1;
        uint16_t* d_bf16 = nullptr;
        populate_weights(w1, d_bf16, 17u);
        first_blocks = w1.lm_head.blocks;
        EXTENSA_ASSERT(!q6_is_bitplane(w1.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w1.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w1.lm_head));
        check_screened_argmax(w1.lm_head, 17);
    }

    {
        Qwen4Weights w2;
        uint16_t* d_bf16 = nullptr;
        populate_weights(w2, d_bf16, 83u);
        reused_addr = (w2.lm_head.blocks == first_blocks);
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 83);

        // 2. In-place re-quantize into the exact same blocks pointer WITHOUT manual unregister.
        auto h_bf16_c = make_weights(119u);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16_c.data(), h_bf16_c.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16, w2.lm_head.blocks, w2.lm_head.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 119);

        // 3. Same-object dense_vram reallocation (matching Qwen4Weights::load() reload sequence).
        q6_unregister_bitplane(w2.lm_head.blocks);
        w2.lm_head = {};
        populate_weights(w2, d_bf16, 42u);
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 42);

        // 4. Global registry clear (called right before cuda_device_reset on idle sleep).
        q6_clear_bitplane_registry();
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
    }

    cuda_stream_destroy(stream);
    std::printf("[PASS] q6_bitplane_lifecycle_reload_and_parity (reused_addr=%d)\n", reused_addr ? 1 : 0);
}
static void test_phase9a_screened_lmhead_exact_and_bench() {
    using namespace extensa;
    using namespace extensa::ops;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 1. Primary bit-exactness test across B = 1..9 (argmax & top-k k=40, plus k=1,16,64, sliced vocab, and gemv_q6 parity)
    {
        constexpr uint32_t R = 8192u;
        constexpr uint32_t C = 2048u;
        constexpr uint32_t kMaxB = 9u;
        constexpr uint32_t kTopK = 40u;

        std::mt19937 rng(9091u);
        std::uniform_real_distribution<float> wdist(-0.12f, 0.12f);
        std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

        std::vector<uint16_t> h_bf16(static_cast<size_t>(R) * C);
        for (uint32_t r = 0u; r < R; ++r) {
            const float row_gain = (r < 64u) ? (1.25f + 0.04f * static_cast<float>(64u - r))
                                             : ((r % 37u == 0u) ? 0.05f : 1.0f);
            for (uint32_t c = 0u; c < C; ++c) {
                h_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(wdist(rng) * row_gain);
            }
        }
        // Inject exact duplicate rows to verify strict lowest-index tie-breaking!
        std::memcpy(h_bf16.data() + static_cast<size_t>(4097u) * C,
                    h_bf16.data() + static_cast<size_t>(17u) * C,
                    static_cast<size_t>(C) * sizeof(uint16_t));
        std::memcpy(h_bf16.data() + static_cast<size_t>(7001u) * C,
                    h_bf16.data() + static_cast<size_t>(3u) * C,
                    static_cast<size_t>(C) * sizeof(uint16_t));

        std::vector<float> h_x(static_cast<size_t>(kMaxB) * C);
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            for (uint32_t c = 0u; c < C; ++c) h_x[static_cast<size_t>(b) * C + c] = xdist(rng);
            // Inject realistic RMSNorm outlier channels
            h_x[static_cast<size_t>(b) * C + (b * 113u) % C] = 7.5f;
            h_x[static_cast<size_t>(b) * C + (b * 257u + 31u) % C] = -6.75f;
            // Align one hot row per batch element strongly with x[b] so top-40 has realistic margins
            const uint32_t hot_r = 5u + b * 5u;
            for (uint32_t c = 0u; c < C; ++c) {
                const float v = 0.09f * h_x[static_cast<size_t>(b) * C + c] + 0.03f * wdist(rng);
                h_bf16[static_cast<size_t>(hot_r) * C + c] = f32_to_bf16(v);
            }
            // Exact tie on winner for batch 0 (row 5 == row 6005, lower index 5 MUST win!)
            if (b == 0u) {
                std::memcpy(h_bf16.data() + static_cast<size_t>(6005u) * C,
                            h_bf16.data() + static_cast<size_t>(5u) * C,
                            static_cast<size_t>(C) * sizeof(uint16_t));
            }
        }

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t screen_ws = gemv_q6_lmhead_screen_scratch_bytes(R, C, kMaxB, 64u);
        const uint64_t full_ws = std::max<uint64_t>(
            static_cast<uint64_t>((R + 15u) / 16u) * 8ull * 8ull,
            8ull * C * 2ull + 104ull * 8ull * 64ull * 8ull);
        const uint64_t ws_bytes = std::max(screen_ws, full_ws);

        const uint64_t arena_bytes = align_up(
            static_cast<uint64_t>(R) * C * sizeof(uint16_t) +
            q6.data_bytes() + q6.row_scale_bytes() +
            static_cast<uint64_t>(kMaxB) * C * sizeof(float) +
            static_cast<uint64_t>(4u) * R * sizeof(float) +
            ws_bytes + (1ull << 20), 256ull);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(R) * C * sizeof(uint16_t), 256));
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(kMaxB) * C * sizeof(float), 256));
        auto* d_y = static_cast<float*>(arena.alloc(static_cast<size_t>(4u) * R * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kMaxB) * 64u * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(kMaxB) * 64u * sizeof(float), 256));
        auto* d_surv = static_cast<uint32_t*>(arena.alloc(256u, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Capture full Q6Block1024 references BEFORE repacking!
        std::vector<float> ref_y1(R), ref_y4(4u * R);
        EXTENSA_ASSERT_MSG(gemv_q6(q6, d_x, d_y, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_y1.data(), d_y, ref_y1.size() * sizeof(float), err), err.c_str());

        EXTENSA_ASSERT_MSG(gemv_q6_batch(q6, d_x, d_y, 4u, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_y4.data(), d_y, ref_y4.size() * sizeof(float), err), err.c_str());

        auto run_full_argmax = [&](const Q6Matrix& m, uint32_t B, std::vector<int32_t>& out_ids) {
            out_ids.resize(B);
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                const uint32_t sub = std::min(8u, B - b0);
                EXTENSA_ASSERT_MSG(
                    gemv_q6_lmhead_argmax_batch(m, d_x + static_cast<size_t>(b0) * C, sub, d_ws, d_ids + b0, stream, err),
                    err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ids.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
        };
        auto run_full_topk = [&](const Q6Matrix& m, uint32_t B, uint32_t K,
                                 std::vector<int32_t>& out_ids, std::vector<float>& out_vals) {
            out_ids.resize(static_cast<size_t>(B) * K);
            out_vals.resize(static_cast<size_t>(B) * K);
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                const uint32_t sub = std::min(8u, B - b0);
                EXTENSA_ASSERT_MSG(
                    gemv_q6_lmhead_topk_batch(m, d_x + static_cast<size_t>(b0) * C, sub, K, d_ws,
                                              d_ids + static_cast<size_t>(b0) * K,
                                              d_vals + static_cast<size_t>(b0) * K, stream, err),
                    err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ids.data(), d_ids, out_ids.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_vals.data(), d_vals, out_vals.size() * sizeof(float), err), err.c_str());
        };

        std::vector<int32_t> ref_arg[kMaxB + 1u];
        std::vector<int32_t> ref_tk_ids[kMaxB + 1u];
        std::vector<float> ref_tk_vals[kMaxB + 1u];
        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            run_full_argmax(q6, B, ref_arg[B]);
            run_full_topk(q6, B, kTopK, ref_tk_ids[B], ref_tk_vals[B]);
        }
        std::vector<int32_t> ref_k1_ids, ref_k16_ids, ref_k64_ids;
        std::vector<float> ref_k1_vals, ref_k16_vals, ref_k64_vals;
        run_full_topk(q6, 8u, 1u, ref_k1_ids, ref_k1_vals);
        run_full_topk(q6, 8u, 16u, ref_k16_ids, ref_k16_vals);
        run_full_topk(q6, 8u, 64u, ref_k64_ids, ref_k64_vals);

        // Repack IN-PLACE to zero-extra-VRAM split-plane bit-plane layout!
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        // Check 0-ULP bit-exact parity of gemv_q6 / gemv_q6_batch after in-place repacking!
        std::vector<float> got_y1(R), got_y4(4u * R);
        EXTENSA_ASSERT_MSG(gemv_q6(q6, d_x, d_y, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y1.data(), d_y, got_y1.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(got_y1.data(), ref_y1.data(), got_y1.size() * sizeof(float)) == 0);

        EXTENSA_ASSERT_MSG(gemv_q6_batch(q6, d_x, d_y, 4u, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y4.data(), d_y, got_y4.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(got_y4.data(), ref_y4.data(), got_y4.size() * sizeof(float)) == 0);

        // Verify 100% bit-exact screened argmax AND screened top-K (k=40) across ALL B = 1..9!
        uint32_t last_surv_arg = 0u;
        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            std::vector<int32_t> got_arg(B);
            EXTENSA_ASSERT_MSG(
                gemv_q6_lmhead_screened_argmax_batch(q6, d_x, B, d_ws, d_ids, stream, err, d_surv),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&last_surv_arg, d_surv, sizeof(uint32_t), err), err.c_str());
            EXTENSA_ASSERT(got_arg == ref_arg[B]);
            // Verify batch 0 tie-break chose lower index (row 5 over duplicate row 6005)
            EXTENSA_ASSERT(got_arg[0] == 5);

            if (B <= 8u) {
                std::vector<int32_t> got_ids(static_cast<size_t>(B) * kTopK);
                std::vector<float> got_vals(static_cast<size_t>(B) * kTopK);
                EXTENSA_ASSERT_MSG(
                    gemv_q6_lmhead_topk_batch(q6, d_x, B, kTopK, d_ws, d_ids, d_vals, stream, err),
                    err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_vals.data(), d_vals, got_vals.size() * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT(got_ids == ref_tk_ids[B]);
                EXTENSA_ASSERT(std::memcmp(got_vals.data(), ref_tk_vals[B].data(), got_vals.size() * sizeof(float)) == 0);
            }
        }

        // Verify K = 1, 16, 64 at B = 8
        auto check_k = [&](uint32_t K, const std::vector<int32_t>& rids, const std::vector<float>& rvals) {
            std::vector<int32_t> gids(static_cast<size_t>(8u) * K);
            std::vector<float> gvals(static_cast<size_t>(8u) * K);
            EXTENSA_ASSERT_MSG(
                gemv_q6_lmhead_topk_batch(q6, d_x, 8u, K, d_ws, d_ids, d_vals, stream, err),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gids.data(), d_ids, gids.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gvals.data(), d_vals, gvals.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT(gids == rids);
            EXTENSA_ASSERT(std::memcmp(gvals.data(), rvals.data(), gvals.size() * sizeof(float)) == 0);
        };
        check_k(1u, ref_k1_ids, ref_k1_vals);
        check_k(16u, ref_k16_ids, ref_k16_vals);
        check_k(64u, ref_k64_ids, ref_k64_vals);

        // Verify sliced vocab (simulates DFlash2 pruned lm_lo where rows < total_rows!)
        Q6Matrix q6_sub = q6;
        q6_sub.rows = 4096u;
        std::vector<int32_t> sub_ref_arg, sub_got_arg(4u), sub_ref_ids, sub_got_ids(4u * 16u);
        std::vector<float> sub_ref_vals, sub_got_vals(4u * 16u);
        run_full_argmax(q6_sub, 4u, sub_ref_arg);
        run_full_topk(q6_sub, 4u, 16u, sub_ref_ids, sub_ref_vals);
        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6_sub, d_x, 4u, d_ws, d_ids, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_arg.data(), d_ids, 4u * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT(sub_got_arg == sub_ref_arg);
        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6_sub, d_x, 4u, 16u, d_ws, d_ids, d_vals, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_ids.data(), d_ids, sub_got_ids.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_vals.data(), d_vals, sub_got_vals.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(sub_got_ids == sub_ref_ids);
        EXTENSA_ASSERT(std::memcmp(sub_got_vals.data(), sub_ref_vals.data(), sub_got_vals.size() * sizeof(float)) == 0);

        const bool bp = q6_is_bitplane(q6);
        q6_unregister_bitplane(q6.blocks);
        std::printf("[PASS] phase9a_screened_lmhead_bit_exact (R=%u C=%u B=1..9 argmax+topk40/1/16/64+slice bitplane=%d surv_arg=%u)\n",
                    R, C, bp ? 1 : 0, last_surv_arg);
    }

    // 2. Adversarial 100%-survivor stress test (all-zero weights -> every row ties at 0.0f!)
    {
        constexpr uint32_t R = 2048u;
        constexpr uint32_t C = 1024u;
        constexpr uint32_t B = 8u;
        constexpr uint32_t K = 40u;

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t ws_bytes = gemv_q6_lmhead_screen_scratch_bytes(R, C, B, K);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(q6.data_bytes() + q6.row_scale_bytes() +
                                      static_cast<uint64_t>(B) * C * 4ull + ws_bytes + (512ull << 10), err),
                           err.c_str());
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * C * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(B) * K * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * K * sizeof(float), 256));

        EXTENSA_ASSERT_MSG(cuda_memset_zero(q6.blocks, q6.data_bytes(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(q6.row_scales, q6.row_scale_bytes(), err), err.c_str());
        std::vector<float> hx(static_cast<size_t>(B) * C, 1.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, hx.data(), hx.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, B, d_ws, d_ids, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> g_arg(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_arg.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
        for (uint32_t b = 0u; b < B; ++b) EXTENSA_ASSERT(g_arg[b] == 0);

        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, B, K, d_ws, d_ids, d_vals, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> g_ids(static_cast<size_t>(B) * K);
        std::vector<float> g_vals(static_cast<size_t>(B) * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_ids.data(), d_ids, g_ids.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_vals.data(), d_vals, g_vals.size() * sizeof(float), err), err.c_str());
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t k = 0u; k < K; ++k) {
                EXTENSA_ASSERT(g_ids[static_cast<size_t>(b) * K + k] == static_cast<int32_t>(k));
                EXTENSA_ASSERT(g_vals[static_cast<size_t>(b) * K + k] == 0.0f);
            }
        }
        q6_unregister_bitplane(q6.blocks);
        std::printf("[PASS] phase9a_screened_lmhead_adversarial_all_tie (100%% survivor fallback bit-exact)\n");
    }

    // 3. Full-vocab Qwen4 micro-benchmark (248,320 x 2048 when >= 640 MiB VRAM free, else 32,768 x 2048)
    {
        uint64_t free_vram = 0, total_vram = 0;
        const bool have_vram = query_vram_usage(free_vram, total_vram, err);
        const uint32_t R = (have_vram && free_vram >= (640ull << 20)) ? 248320u : 32768u;
        constexpr uint32_t C = 2048u;
        constexpr uint32_t kTileR = 1024u;
        constexpr uint32_t kB = 8u;
        constexpr uint32_t kTopK = 40u;

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t ws_bytes = std::max<uint64_t>(
            gemv_q6_lmhead_screen_scratch_bytes(R, C, kB, kTopK),
            static_cast<uint64_t>((R + 15u) / 16u) * kB * 8ull);
        const uint64_t tile_bf16_bytes = static_cast<uint64_t>(kTileR) * C * sizeof(uint16_t);
        const uint64_t arena_bytes = align_up(
            q6.data_bytes() + q6.row_scale_bytes() + tile_bf16_bytes +
            static_cast<uint64_t>(kB) * C * sizeof(float) + ws_bytes + (1ull << 20), 256ull);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_tile_bf16 = static_cast<uint16_t*>(arena.alloc(tile_bf16_bytes, 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(kB) * C * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kB) * kTopK * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(kB) * kTopK * sizeof(float), 256));
        auto* d_surv = static_cast<uint32_t*>(arena.alloc(256u, 256));

        std::mt19937 rng(9092u);
        std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
        std::uniform_real_distribution<float> xdist(-0.7f, 0.7f);
        std::vector<uint16_t> h_tile_bf16(static_cast<size_t>(kTileR) * C);
        for (auto& v : h_tile_bf16) v = f32_to_bf16(wdist(rng));
        std::vector<float> h_x(static_cast<size_t>(kB) * C);
        for (auto& v : h_x) v = xdist(rng);
        // Make 8 distinct rows in the 1024-row tile align cleanly with x[0..7] (realistic peaked LM logits!)
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t r = 13u + b * 17u;
            for (uint32_t c = 0u; c < C; ++c) {
                h_tile_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(0.11f * h_x[static_cast<size_t>(b) * C + c]);
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tile_bf16, h_tile_bf16.data(), tile_bf16_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_tile_bf16, q6.blocks, q6.row_scales, kTileR, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Replicate the 1024-row quantized tile across all R rows on GPU (~2 ms) and give unique row scales!
        std::vector<float> h_tile_rs(kTileR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tile_rs.data(), q6.row_scales, kTileR * sizeof(float), err), err.c_str());
        for (uint32_t r0 = kTileR; r0 < R; r0 += kTileR) {
            const uint32_t n = std::min(kTileR, R - r0);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(q6.blocks + static_cast<uint64_t>(r0) * q6.row_bytes(),
                                                   q6.blocks,
                                                   static_cast<uint64_t>(n) * q6.row_bytes(), stream, err),
                               err.c_str());
        }
        std::vector<float> h_rs(R);
        std::uniform_real_distribution<float> sdist(0.55f, 1.05f);
        for (uint32_t r = 0u; r < R; ++r) h_rs[r] = h_tile_rs[r % kTileR] * sdist(rng);
        // Make one peaked winner tile near the middle of the vocab (realistic LM logit distribution!)
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t win_r = (R / 2u / kTileR) * kTileR + 13u + b * 17u;
            h_rs[win_r] = h_tile_rs[13u + b * 17u] * 2.2f;
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(q6.row_scales, h_rs.data(), R * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        void* ev0 = nullptr;
        void* ev1 = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());

        auto bench_ms = [&](auto&& fn) -> float {
            for (int w = 0; w < 3; ++w) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int it = 0; it < 10; ++it) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
            return cuda_event_elapsed_ms(ev0, ev1) / 10.0f;
        };

        // Measure FULL Q6_32 argmax & top-k40 BEFORE repacking (and capture exact references!)
        std::vector<int32_t> ref_a1(1u), ref_a8(kB), ref_t1_ids(kTopK), ref_t8_ids(kB * kTopK);
        std::vector<float> ref_t1_vals(kTopK), ref_t8_vals(kB * kTopK);

        const float full_a1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_argmax_batch(q6, d_x, 1u, d_ws, d_ids, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_a1.data(), d_ids, sizeof(int32_t), err), err.c_str());

        const float full_a8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_argmax_batch(q6, d_x, kB, d_ws, d_ids, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_a8.data(), d_ids, kB * sizeof(int32_t), err), err.c_str());

        const float full_t1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, 1u, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t1_ids.data(), d_ids, kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t1_vals.data(), d_vals, kTopK * sizeof(float), err), err.c_str());

        const float full_t8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, kB, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t8_ids.data(), d_ids, kB * kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t8_vals.data(), d_vals, kB * kTopK * sizeof(float), err), err.c_str());

        // Repack in-place (one-shot init cost)
        EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
        const float repack_ms = cuda_event_elapsed_ms(ev0, ev1);

        // Measure screened argmax and persistent top-k40 and verify 100% bit-exactness on full vocab!
        std::vector<int32_t> got_a1(1u), got_a8(kB), got_t1_ids(kTopK), got_t8_ids(kB * kTopK);
        std::vector<float> got_t1_vals(kTopK), got_t8_vals(kB * kTopK);
        uint32_t surv_a1 = 0u, surv_a8 = 0u;

        const float scr_a1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, 1u, d_ws, d_ids, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_a1.data(), d_ids, sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_a1, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_a1 == ref_a1);

        const float scr_a8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, kB, d_ws, d_ids, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_a8.data(), d_ids, kB * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_a8, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_a8 == ref_a8);

        const float bp_t1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, 1u, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t1_ids.data(), d_ids, kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t1_vals.data(), d_vals, kTopK * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(got_t1_ids == ref_t1_ids);
        EXTENSA_ASSERT(std::memcmp(got_t1_vals.data(), ref_t1_vals.data(), kTopK * sizeof(float)) == 0);

        const float bp_t8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, kB, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t8_ids.data(), d_ids, kB * kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t8_vals.data(), d_vals, kB * kTopK * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(got_t8_ids == ref_t8_ids);
        EXTENSA_ASSERT(std::memcmp(got_t8_vals.data(), ref_t8_vals.data(), kB * kTopK * sizeof(float)) == 0);

        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        q6_unregister_bitplane(q6.blocks);

        std::printf("[BENCH] phase9a_lmhead (R=%u C=%u repack=%.2fms): "
                    "argmax B=1 %.3f->%.3fms (%.2fx, surv=%u) | B=8 %.3f->%.3fms (%.2fx, surv=%u) | "
                    "persistent topk40 B=1 %.3f->%.3fms | B=8 %.3f->%.3fms\n",
                    R, C, repack_ms,
                    full_a1_ms, scr_a1_ms, full_a1_ms / std::max(scr_a1_ms, 1e-4f), surv_a1,
                    full_a8_ms, scr_a8_ms, full_a8_ms / std::max(scr_a8_ms, 1e-4f), surv_a8,
                    full_t1_ms, bp_t1_ms, full_t8_ms, bp_t8_ms);
    }

    cuda_stream_destroy(stream);
}

static void test_phase13b_radix_and_rope() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 1. Multi-CTA Parallel QSA Radix Top-K: 100% bit-exact parity vs 1-CTA legacy + standalone speedup!
    {
        constexpr int32_t kBudget = 2048;
        constexpr uint32_t kMaxBlocks = 262144u;   // 1M tokens!
        constexpr uint32_t kStride = kMaxBlocks + 19u;  // Deliberately non-multiple-of-4 stride!
        constexpr uint32_t kMaxB = 16u;

        // Allocate single arena for scores [16, kStride], outputs [16, kBudget] x2, and scratch.
        const uint64_t scores_bytes = static_cast<uint64_t>(kMaxB) * kStride * sizeof(float);
        const uint64_t out_bytes = static_cast<uint64_t>(kMaxB) * static_cast<uint32_t>(kBudget) * sizeof(int32_t);
        const uint64_t scratch_bytes = kernels::qsa_radix_par_scratch_bytes(8u);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(scores_bytes + 2u * out_bytes + scratch_bytes + (1ull << 20), err), err.c_str());
        auto* d_scores = static_cast<float*>(arena.alloc(scores_bytes, 256));
        auto* d_out_ref = static_cast<int32_t*>(arena.alloc(out_bytes, 256));
        auto* d_out_par = static_cast<int32_t*>(arena.alloc(out_bytes, 256));
        void* d_scratch = arena.alloc(scratch_bytes, 256);

        std::mt19937 rng(13001u);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> h_scores(static_cast<size_t>(kMaxB) * kStride, 0.0f);
        for (uint32_t r = 0u; r < kMaxB; ++r) {
            float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
            if (r == 1u) {
                // Adversarial heavy-tie distribution with exact duplicates, -0.0f, negatives, and NaNs!
                for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                    const uint32_t m = b % 17u;
                    if (m == 0u) row[b] = 4.25f;
                    else if (m == 1u) row[b] = -0.0f;
                    else if (m == 2u) row[b] = -1.5f;
                    else if (m == 3u) row[b] = std::numeric_limits<float>::quiet_NaN();
                    else row[b] = static_cast<float>(m) * 0.25f;
                }
                for (uint32_t b = 0u; b < 300u; ++b) row[(b * 7919u) % kMaxBlocks] = 9.5f;
            } else if (r == 2u) {
                // All-equal scores (maximum tie-breaking stress!)
                std::fill(row, row + kMaxBlocks, 3.1415926f);
            } else {
                // Realistic QSA ReLU-sum score distribution (sparse zeros + exponential tail + spikes)
                for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                    const float u = ud(rng);
                    if (u < 0.35f) {
                        row[b] = 0.0f;
                    } else {
                        row[b] = -std::log(std::max(1e-7f, 1.0f - u)) * 2.5f;
                    }
                }
                // Inject exact ties near the top-512 boundary
                for (uint32_t k = 0u; k < 200u; ++k) {
                    row[(k * 1009u + r * 37u) % kMaxBlocks] = 14.5f;
                }
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_scores, h_scores.data(), scores_bytes, err), err.c_str());

        auto verify_case = [&](uint32_t n_blocks, uint32_t tail_rem, uint32_t batch, uint32_t branch_split,
                               bool compact_blocks) {
            const int32_t base_pos = static_cast<int32_t>(n_blocks * 4u + tail_rem) - 1;
            const uint32_t out_stride = compact_blocks ? (static_cast<uint32_t>(kBudget) >> 2)
                                                       : static_cast<uint32_t>(kBudget);
            const size_t total_out = static_cast<size_t>(batch) * out_stride;
            std::vector<int32_t> sentinel(total_out, -777);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, sentinel.data(), total_out * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_par, sentinel.data(), total_out * sizeof(int32_t), err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                d_scores, kStride, d_out_ref, base_pos, 0u, batch, kBudget, branch_split, compact_blocks,
                /*force_parallel=*/false, nullptr, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, branch_split, compact_blocks,
                /*force_parallel=*/true, d_scratch, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<int32_t> h_ref(total_out), h_par(total_out);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, total_out * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_par.data(), d_out_par, total_out * sizeof(int32_t), err), err.c_str());
            for (size_t i = 0; i < total_out; ++i) {
                if (h_ref[i] != h_par[i]) {
                    std::fprintf(stderr,
                                 "[FAIL] phase13b_radix mismatch n_blocks=%u tail=%u B=%u bsplit=%u compact=%d idx=%zu ref=%d par=%d\n",
                                 n_blocks, tail_rem, batch, branch_split, compact_blocks ? 1 : 0, i, h_ref[i], h_par[i]);
                    EXTENSA_ASSERT(false);
                }
            }
        };

        // Parity across 256K (65,536), 512K (131,072), 1M (262,144) blocks: B=1, B=8, B=8+branch_split, B=16 compact/full!
        for (uint32_t nb : {65536u, 131072u, 262144u}) {
            verify_case(nb, 0u, 1u, 0u, false);
            verify_case(nb, 3u, 8u, 0u, false);
            verify_case(nb, 2u, 8u, 5u, false);
            verify_case(nb, 1u, 16u, 0u, true);
            verify_case(nb, 0u, 16u, 0u, false);
        }

        // Measure standalone kernel speedup (1-CTA vs Multi-CTA) at 256K, 512K, 1M for B=8!
        void* ev0 = nullptr;
        void* ev1 = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());

        auto bench_radix = [&](uint32_t nb, uint32_t batch, bool par) -> float {
            const int32_t base_pos = static_cast<int32_t>(nb * 4u) - 1;
            for (int w = 0; w < 2; ++w) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                    d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, 0u, false, par,
                    par ? d_scratch : nullptr, stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            constexpr int kIters = 10;
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int it = 0; it < kIters; ++it) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                    d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, 0u, false, par,
                    par ? d_scratch : nullptr, stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
            const float ms = cuda_event_elapsed_ms(ev0, ev1);
            return ms / static_cast<float>(kIters);
        };

        const float ms_256k_1cta = bench_radix(65536u, 8u, false);
        const float ms_256k_par  = bench_radix(65536u, 8u, true);
        const float ms_512k_1cta = bench_radix(131072u, 8u, false);
        const float ms_512k_par  = bench_radix(131072u, 8u, true);
        const float ms_1m_1cta   = bench_radix(262144u, 8u, false);
        const float ms_1m_par    = bench_radix(262144u, 8u, true);

        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);

        std::printf("[PASS] phase13b_radix_par_exact (100%% bit-exact @ 256K/512K/1M B=1,8,8-tree,16; "
                    "B=8 10L: 256K %.2f->%.2fms [%.2fx], 512K %.2f->%.2fms [%.2fx], 1M %.2f->%.2fms [%.2fx])\n",
                    ms_256k_1cta * 10.0f, ms_256k_par * 10.0f, ms_256k_1cta / std::max(1e-4f, ms_256k_par),
                    ms_512k_1cta * 10.0f, ms_512k_par * 10.0f, ms_512k_1cta / std::max(1e-4f, ms_512k_par),
                    ms_1m_1cta * 10.0f, ms_1m_par * 10.0f, ms_1m_1cta / std::max(1e-4f, ms_1m_par));
    }

    // 2. High-Position FP64 RoPE Precision (< 1e-6 vs FP64 ref at 512K & 1M, bit-identical to FP32 < 256K!)
    {
        constexpr uint32_t h_q = 1u;
        constexpr uint32_t h_kv = 1u;
        constexpr uint32_t hd = 256u;
        constexpr uint32_t n_rot = 64u;
        constexpr float eps = 1e-6f;
        constexpr double rope_theta = 1e7;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());
        auto* d_qfull = static_cast<float*>(arena.alloc(h_q * 2u * hd * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(h_kv * hd * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(h_kv * hd * sizeof(float), 256));
        auto* d_qn = static_cast<float*>(arena.alloc(hd * sizeof(float), 256));
        auto* d_kn = static_cast<float*>(arena.alloc(hd * sizeof(float), 256));
        auto* d_qout = static_cast<float*>(arena.alloc(h_q * hd * sizeof(float), 256));
        // Small 1-slot dummy flat KV cache (kv.pages == nullptr) at pos=0 via rope_delta!
        auto* d_kc = static_cast<int8_t*>(arena.alloc(h_kv * hd, 256));
        auto* d_ks = static_cast<uint16_t*>(arena.alloc(h_kv * 8u * sizeof(uint16_t), 256));
        auto* d_vc = static_cast<int8_t*>(arena.alloc(h_kv * hd, 256));
        auto* d_vs = static_cast<uint16_t*>(arena.alloc(h_kv * 8u * sizeof(uint16_t), 256));

        std::vector<float> h_qfull(h_q * 2u * hd, 0.0f);
        std::vector<float> h_zero(h_kv * hd, 0.0f);
        std::vector<float> h_ones(hd, 1.0f);
        // Unit RMSNorm vector: x[d] = cos(0.37 * d + 0.1) normalized to RMS=1 so RMSNorm(x)*1 == x!
        double sum_sq = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) {
            const float v = std::cos(0.37f * static_cast<float>(d) + 0.1f);
            h_qfull[d] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv_rms_ref = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(hd)) + eps);
        std::vector<float> x_norm(hd);
        for (uint32_t d = 0u; d < hd; ++d) x_norm[d] = h_qfull[d] * inv_rms_ref;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_zero.data(), h_zero.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_zero.data(), h_zero.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_ones.data(), hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_ones.data(), hd * sizeof(float), err), err.c_str());

        auto check_qsa_rope_pos = [&](int32_t test_pos) -> float {
            // Write KV to slot 0 while applying RoPE at `pos + rope_delta = test_pos`!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                /*pos=*/0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, /*rope_delta=*/test_pos), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_qout, hd * sizeof(float), err), err.c_str());

            float max_err = 0.0f;
            const uint32_t half = n_rot >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(n_rot));
                const double ang = static_cast<double>(test_pos) * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const float ref0 = static_cast<float>(x_norm[p] * c - x_norm[p + half] * s);
                const float ref1 = static_cast<float>(x_norm[p] * s + x_norm[p + half] * c);
                max_err = std::max(max_err, std::fabs(h_out[p] - ref0));
                max_err = std::max(max_err, std::fabs(h_out[p + half] - ref1));
            }
            return max_err;
        };

        const float err_512k = check_qsa_rope_pos(524288);
        const float err_1m   = check_qsa_rope_pos(1048575);
        EXTENSA_ASSERT(err_512k < 1e-6f);
        EXTENSA_ASSERT(err_1m < 1e-6f);

        // Also check < 262144 stays on the exact FP32 path (pos=16 < 2e-6 vs FP32 ref under --use_fast_math,
        // and pos=131071/262143/1048575 are bit-identical across single & window kernels)!
        {
            constexpr int32_t kLoPos = 16;
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, kLoPos), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_qout, hd * sizeof(float), err), err.c_str());
            float max_f32_diff = 0.0f;
            const uint32_t half = n_rot >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const float inv_f32 = static_cast<float>(std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(n_rot)));
                const float ang32 = static_cast<float>(kLoPos) * inv_f32;
                const float c32 = std::cos(ang32);
                const float s32 = std::sin(ang32);
                const float ref0 = x_norm[p] * c32 - x_norm[p + half] * s32;
                const float ref1 = x_norm[p] * s32 + x_norm[p + half] * c32;
                max_f32_diff = std::max(max_f32_diff, std::fabs(h_out[p] - ref0));
                max_f32_diff = std::max(max_f32_diff, std::fabs(h_out[p + half] - ref1));
            }
            EXTENSA_ASSERT(max_f32_diff < 2e-6f);

            // Bit-identical parity between single & window kernels at pos=131071, 262143 (< 256K) and 1048575 (1M)!
            auto* d_qout2 = static_cast<float*>(arena.alloc(h_q * hd * sizeof(float), 256));
            for (int32_t bp : {131071, 262143, 1048575}) {
                EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                    d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                    0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, bp), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                    d_qfull, d_k, d_v, d_qn, d_kn, d_qout2, d_kc, d_ks, d_vc, d_vs,
                    0, 1u, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, 0u, bp), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                std::vector<float> a1(hd), a2(hd);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), d_qout, hd * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(a2.data(), d_qout2, hd * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT(std::memcmp(a1.data(), a2.data(), hd * sizeof(float)) == 0);
            }
        }

        // Also check DFlash2 qk_rope_ring_write at pos = 524288 and pos = 1048575 (< 1e-6 vs FP64 ref!)
        constexpr uint32_t df_hd = 128u;
        constexpr uint32_t df_ring = 64u;
        auto* d_df_q = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_kv = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_n = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_qo = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_rk = static_cast<uint16_t*>(arena.alloc(df_ring * df_hd * sizeof(uint16_t), 256));
        auto* d_df_rv = static_cast<uint16_t*>(arena.alloc(df_ring * df_hd * sizeof(uint16_t), 256));
        std::vector<float> h_df_q(df_hd), h_df_n(df_hd, 1.0f), h_df_z(df_hd, 0.0f);
        double df_ss = 0.0;
        for (uint32_t d = 0u; d < df_hd; ++d) {
            h_df_q[d] = std::sin(0.29f * static_cast<float>(d) + 0.3f);
            df_ss += static_cast<double>(h_df_q[d]) * static_cast<double>(h_df_q[d]);
        }
        const float df_inv = 1.0f / std::sqrt(static_cast<float>(df_ss / static_cast<double>(df_hd)) + eps);
        std::vector<float> df_xn(df_hd);
        for (uint32_t d = 0u; d < df_hd; ++d) df_xn[d] = h_df_q[d] * df_inv;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_q, h_df_q.data(), df_hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_kv, h_df_z.data(), df_hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_n, h_df_n.data(), df_hd * sizeof(float), err), err.c_str());

        auto check_df_rope_pos = [&](int32_t test_pos) -> float {
            EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                d_df_q, d_df_kv, d_df_kv, d_df_n, d_df_n, d_df_qo, d_df_rk, d_df_rv,
                1u, test_pos, df_ring, 1u, 1u, df_hd, eps, rope_theta, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(df_hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_df_qo, df_hd * sizeof(float), err), err.c_str());
            float max_err = 0.0f;
            const uint32_t half = df_hd >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(df_hd));
                const double ang = static_cast<double>(test_pos) * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const float ref0 = static_cast<float>(df_xn[p] * c - df_xn[p + half] * s);
                const float ref1 = static_cast<float>(df_xn[p] * s + df_xn[p + half] * c);
                max_err = std::max(max_err, std::fabs(h_out[p] - ref0));
                max_err = std::max(max_err, std::fabs(h_out[p + half] - ref1));
            }
            return max_err;
        };

        const float df_err_512k = check_df_rope_pos(524288);
        const float df_err_1m   = check_df_rope_pos(1048575);
        EXTENSA_ASSERT(df_err_512k < 1e-6f);
        EXTENSA_ASSERT(df_err_1m < 1e-6f);

        std::printf("[PASS] phase13b_fp64_rope (QSA 512K=%.2e 1M=%.2e; DFlash2 512K=%.2e 1M=%.2e < 1e-6)\n",
                    err_512k, err_1m, df_err_512k, df_err_1m);
    }

    // 3. Sub-tiled prefill borrow reduction at 512K/1M (with 0 delta at <= 128K!)
    {
        const auto p_8k = compute_prefill_megabatch_plan(8406u, 3200u, 0u, 2048u, 2048u, 5u, true);
        const auto p_128k = compute_prefill_megabatch_plan(16384u, 2895u, 114688u, 2048u, 2048u, 5u, true);
        const auto p_1m = compute_prefill_megabatch_plan(16384u, 2711u, 1032192u, 2048u, 2048u, 5u, true);
        EXTENSA_ASSERT(p_8k.mega_batch == 8406u);
        EXTENSA_ASSERT(p_128k.mega_batch == 16384u);
        EXTENSA_ASSERT(p_1m.mega_batch == 16384u);
        // At 1M with 64-row sub-tiling, d_t_idx_scores is 64 MiB (38 slots) instead of 256 MiB (152 slots)!
        EXTENSA_ASSERT(p_1m.n_borrow_slots < 900u);
        std::printf("[PASS] phase13b_prefill_subtile_borrow (8K=%u sl, 128K=%u sl, 1M=%u sl)\n",
                    p_8k.n_borrow_slots, p_128k.n_borrow_slots, p_1m.n_borrow_slots);
    }

    cuda_stream_destroy(stream);
}

static void test_phase14b_spec_decode_fuse() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;

    struct ScopedEnv14B {
        const char* name;
        bool had{false};
        std::string old_val;
        explicit ScopedEnv14B(const char* k) : name(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnv14B() {
            if (had) compat::set_env(name, old_val.c_str());
            else compat::unset_env(name);
        }
    };

    // 1. SAM-Skip DFlash2 adaptive controller, env toggles, backoff (<50%), V=16 credit, and cooldown recovery
    {
        ScopedEnv14B g_en("EXTENSA_SAM_SKIP_DRAFT");
        ScopedEnv14B g_mm("EXTENSA_SAM_SKIP_MIN_MATCH");

        compat::unset_env("EXTENSA_SAM_SKIP_DRAFT");
        compat::unset_env("EXTENSA_SAM_SKIP_MIN_MATCH");
        EXTENSA_ASSERT(SamSkipController::env_enabled());
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 5u);
        EXTENSA_ASSERT(!SamSkipController::env_min_match_explicit());
        compat::set_env("EXTENSA_SAM_SKIP_DRAFT", "0");
        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "7");
        EXTENSA_ASSERT(!SamSkipController::env_enabled());
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 7u);
        EXTENSA_ASSERT(SamSkipController::env_min_match_explicit());

        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "1");
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 3u);
        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "999");
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 64u);

        SamSkipController ctrl;
        EXTENSA_ASSERT(!ctrl.should_skip(4u, 5u, false, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, false, 256u));
        // Long 8K+ context without copy momentum guards against coincidental 5..7-token matches (requires >=8 unless explicit)
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(!ctrl.should_skip(7u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, true));  // explicit env override honored
        EXTENSA_ASSERT(!ctrl.should_skip(7u, 5u, true, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, true, 256u));

        // Self-generated repeats (e.g. JSON arrays with changing values) stay on Hybrid DFlash2+Branch B until match_len >= 14!
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(!ctrl.should_skip(13u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(ctrl.should_skip(14u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u, true, false));  // explicit env override honored

        // Default SAM-skip caps cold 5..6-token matches at V<=6, stays on V<=8 TC sweet spot until >=2
        // consecutive full-window prompt-verbatim hits with match_len >= 12 (or >=3 & >=20 for self-repeats)!
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(5u, 5u, false, 8u, 16u, true) == 6u);
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(7u, 5u, false, 8u, 16u, true) == 8u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));
        ctrl.observe_skip(7u, 7u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));   // 1 hit not enough
        ctrl.observe_skip(7u, 7u);
        EXTENSA_ASSERT(ctrl.acc_ema > 0.80f && ctrl.cooldown_rounds == 0u);
        EXTENSA_ASSERT(ctrl.allow_wide_window(12u, 5u, false, true));    // 2x full prompt hits -> V=16!
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(12u, 5u, false, 8u, 16u, true) == 16u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, false));  // self-repeat needs 3x & >=20!
        EXTENSA_ASSERT(!ctrl.allow_wide_window(11u, 5u, false, true));
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, true, true));
        // Any partial rejection drops immediately back to V<=8!
        ctrl.observe_skip(15u, 10u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));
        // Verified momentum drops 8K context threshold back to min_match=5!
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, false));

        // 1-strike false-positive backoff (< 50% accepted) -> backs off immediately for 32 rounds to hybrid DFlash2+SAM Branch B!
        ctrl.reset();
        ctrl.observe_skip(7u, 2u);
        EXTENSA_ASSERT(ctrl.acc_ema < 0.50f);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 32u && ctrl.backoff_events == 1u);
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 256u));
        EXTENSA_ASSERT(!ctrl.should_skip(10u, 5u, false, 256u));
        EXTENSA_ASSERT(!ctrl.should_skip(8u, 5u, false, 8192u));
        EXTENSA_ASSERT(!ctrl.should_skip(8u, 5u, true, 256u));

        // Hybrid Branch-B win (>=3 tokens) wakes immediately from cooldown & grants copy momentum!
        ctrl.observe_branch_b_win(3u);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 0u && ctrl.acc_ema >= 0.70f);
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, false));

        // Tick 32 DFlash2 rounds -> cooldown expires cleanly without Branch-B win too!
        ctrl.reset();
        ctrl.observe_skip(7u, 0u);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 32u);
        for (uint32_t i = 0u; i < 32u; ++i) ctrl.tick_dflash_round();
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 0u && ctrl.acc_ema >= 0.55f);
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u));
        std::printf("[PASS] phase14b_sam_skip_controller (min=5/8K=8/self=14, prompt2x_self3x_V16=ok, 1-strike_32r_backoff+branchB_wake=ok)\n");
    }

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 2. DFlash2 2-Term FP16-TC Shared-KV Multi-Split SWA parity (< 1e-4) + dynamic CUDA Graph pos0_dev update
    {
        constexpr uint32_t kNQ = 16u, kNKV = 2u, kHD = 128u, kWin = 2048u, kCap = 2112u;
        constexpr uint32_t kScratchFloats = 7u * 248320u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(24ull << 20, err), err.c_str());
        auto* d_q = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_rk = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kCap) * kNKV * kHD * 2ull, 256));
        auto* d_rv = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kCap) * kNKV * kHD * 2ull, 256));
        auto* d_o_ref = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_o_fast = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_sc = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kScratchFloats) * 4ull, 256));
        auto* d_pos = static_cast<int32_t*>(arena.alloc(256, 256));

        std::vector<float> hq(8u * kNQ * kHD);
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = std::sin(static_cast<float>(i) * 0.0173f) * 0.7f + std::cos(static_cast<float>(i) * 0.0041f) * 0.3f;
        }
        std::vector<uint16_t> hrk(kCap * kNKV * kHD), hrv(kCap * kNKV * kHD);
        for (size_t i = 0; i < hrk.size(); ++i) {
            hrk[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.0131f) * 0.6f);
            hrv[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.0097f) * 0.8f);
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, hq.data(), hq.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk, hrk.data(), hrk.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv, hrv.data(), hrv.size() * 2ull, err), err.c_str());

        struct SwaCase { uint32_t T; int32_t pos0; bool causal; };
        const SwaCase cases[] = {
            {1u, 0, true},
            {5u, 0, true},
            {8u, 0, false},
            {8u, 32, true},
            {8u, 2040, true},
            {8u, 2048, true},
            {8u, 2048, false},
            {8u, 524288, true},
        };
        float worst_diff = 0.0f;
        for (const auto& c : cases) {
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_ref, c.T, c.pos0, kWin, kCap,
                                                                   c.causal, kNQ, kNKV, kHD, stream, err,
                                                                   nullptr, nullptr, 0u), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_fast, c.T, c.pos0, kWin, kCap,
                                                                   c.causal, kNQ, kNKV, kHD, stream, err,
                                                                   nullptr, d_sc, kScratchFloats), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(c.T * kNQ * kHD), o_fast(c.T * kNQ * kHD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_o_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_fast.data(), d_o_fast, o_fast.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < o_ref.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(o_fast[i]));
                worst_diff = std::max(worst_diff, std::fabs(o_ref[i] - o_fast[i]));
            }
        }
        EXTENSA_ASSERT(worst_diff < 1e-4f);

        // CUDA Graph capture with dynamic pos0_dev transitioning from short (32) -> full 2K (2048) without recapture!
        int32_t pos_val = 32;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, &pos_val, 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_fast, 8u, 0, kWin, kCap, true,
                                                               kNQ, kNKV, kHD, stream, err, d_pos, d_sc, kScratchFloats),
                           err.c_str());
        void* gexec = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(stream, gexec, err), err.c_str());
        float graph_diff = 0.0f;
        for (int32_t pv : {32, 2048}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, &pv, 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_ref, 8u, pv, kWin, kCap, true,
                                                                   kNQ, kNKV, kHD, stream, err, nullptr, nullptr, 0u),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(8u * kNQ * kHD), o_fast(8u * kNQ * kHD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_o_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_fast.data(), d_o_fast, o_fast.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < o_ref.size(); ++i) graph_diff = std::max(graph_diff, std::fabs(o_ref[i] - o_fast[i]));
        }
        cuda_graph_exec_destroy(gexec);
        EXTENSA_ASSERT(graph_diff < 1e-4f);
        std::printf("[PASS] phase14b_dflash2_swa_tc_multisplit_parity (8 cases max_abs=%.2e, graph_32_2K=%.2e < 1e-4)\n",
                    worst_diff, graph_diff);
    }

    // 4. Decode Fuse V2 bit-exact FP32 parity (GDN conv+prep, MoE router+plan, MoE combine+post_residual+rmsnorm)
    {
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        // 4a. GDN conv1d+SiLU+preprocess across B={1,8,16}, branch_split={0,5}, write_hist={false,true}
        constexpr uint32_t kQkv = 8192u, kKey = 2048u, kHk = 16u, kHv = 32u, kHd = 128u;
        auto* d_h0 = static_cast<float*>(arena.alloc(kQkv * 3ull * 4ull, 256));
        auto* d_h1 = static_cast<float*>(arena.alloc(kQkv * 3ull * 4ull, 256));
        auto* d_qin = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(kQkv * 4ull * 4ull, 256));
        auto* d_qo0 = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_qo1 = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_a0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_b0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_a1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_b1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_dt = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_an = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_g0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_bo0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_g1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_bo1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));

        std::vector<float> hh(kQkv * 3u), hqin(16u * kQkv), hcw(kQkv * 4u), ha(16u * kHv), hb(16u * kHv), hdt(kHv), han(kHv);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = std::sin(static_cast<float>(i) * 0.011f);
        for (size_t i = 0; i < hqin.size(); ++i) hqin[i] = std::cos(static_cast<float>(i) * 0.007f);
        for (size_t i = 0; i < hcw.size(); ++i) hcw[i] = 0.25f * std::sin(static_cast<float>(i) * 0.03f);
        for (size_t i = 0; i < ha.size(); ++i) { ha[i] = std::sin(static_cast<float>(i) * 0.13f); hb[i] = std::cos(static_cast<float>(i) * 0.17f); }
        for (uint32_t i = 0; i < kHv; ++i) { hdt[i] = -0.3f + 0.05f * static_cast<float>(i); han[i] = -0.5f; }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qin, hqin.data(), hqin.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, hcw.data(), hcw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt, hdt.data(), hdt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_an, han.data(), han.size() * 4ull, err), err.c_str());

        float gdn_max = 0.0f;
        struct GdnCase { uint32_t B; uint32_t bsplit; bool wh; bool inplace_ab; };
        const GdnCase gcases[] = {{1u, 0u, true, true}, {8u, 0u, false, false}, {8u, 5u, false, false}, {16u, 0u, true, true}};
        for (const auto& gc : gcases) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h0, hh.data(), hh.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h1, hh.data(), hh.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a0, ha.data(), ha.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b0, hb.data(), hb.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a1, ha.data(), ha.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b1, hb.data(), hb.size() * 4ull, err), err.c_str());
            float* go0 = gc.inplace_ab ? d_a0 : d_g0;
            float* bo0 = gc.inplace_ab ? d_b0 : d_bo0;
            float* go1 = gc.inplace_ab ? d_a1 : d_g1;
            float* bo1 = gc.inplace_ab ? d_b1 : d_bo1;

            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_h0, d_qin, d_cw, d_qo0, gc.B, kQkv,
                                                             nullptr, 0, 0, stream, err, gc.wh, gc.bsplit), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qo0, d_a0, d_b0, d_dt, d_an, go0, bo0,
                                                              gc.B, kQkv, kKey, kHk, kHv, kHd, 1e-6f, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::gdn_conv_silu_preprocess_window(
                                   d_h1, d_qin, d_cw, d_qo1, d_a1, d_b1, d_dt, d_an, go1, bo1,
                                   gc.B, kQkv, kKey, kHk, kHv, kHd, 1e-6f, stream, err, gc.wh, gc.bsplit), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> q0(gc.B * kQkv), q1(gc.B * kQkv), g0(gc.B * kHv), g1(gc.B * kHv), b0(gc.B * kHv), b1(gc.B * kHv);
            std::vector<float> h0(kQkv * 3u), h1(kQkv * 3u);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(q0.data(), d_qo0, q0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(q1.data(), d_qo1, q1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(g0.data(), go0, g0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(g1.data(), go1, g1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(b0.data(), bo0, b0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1.data(), bo1, b1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h0.data(), d_h0, h0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h1.data(), d_h1, h1.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < q0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(q0[i] - q1[i]));
            for (size_t i = 0; i < g0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(g0[i] - g1[i]));
            for (size_t i = 0; i < b0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(b0[i] - b1[i]));
            for (size_t i = 0; i < h0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(h0[i] - h1[i]));
        }
        EXTENSA_ASSERT(gdn_max < 1e-6f);

        // 4b. MoE router_top8 + plan_route_batch bit-exact parity across B={1,8,16}
        auto* d_rlog = static_cast<float*>(arena.alloc(16ull * 256u * 4ull, 256));
        auto* d_id0 = static_cast<int32_t*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_w0 = static_cast<float*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_id1 = static_cast<int32_t*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_w1 = static_cast<float*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_e2s = static_cast<int32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_us0 = static_cast<const uint8_t**>(arena.alloc(256ull * 8ull, 256));
        auto* d_uo0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_uc0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pt0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pw0 = static_cast<float*>(arena.alloc(256ull * 4ull, 256));
        auto* d_nu0 = static_cast<uint32_t*>(arena.alloc(16, 256));
        auto* d_us1 = static_cast<const uint8_t**>(arena.alloc(256ull * 8ull, 256));
        auto* d_uo1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_uc1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pt1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pw1 = static_cast<float*>(arena.alloc(256ull * 4ull, 256));
        auto* d_nu1 = static_cast<uint32_t*>(arena.alloc(16, 256));

        std::vector<float> hrl(16u * 256u);
        for (size_t i = 0; i < hrl.size(); ++i) hrl[i] = std::sin(static_cast<float>(i) * 0.27f) * 3.0f;
        std::vector<int32_t> he2s(256u, -1);
        for (uint32_t e = 0; e < 256u; ++e) if ((e % 3u) != 0u) he2s[e] = static_cast<int32_t>(e);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rlog, hrl.data(), hrl.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_e2s, he2s.data(), he2s.size() * 4ull, err), err.c_str());
        const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x100000ull);
        for (uint32_t B : {1u, 8u, 16u}) {
            EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_rlog, d_id0, d_w0, stream, err, B), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(d_id0, d_w0, d_e2s, fake_base, 1024u, B,
                                                             d_us0, d_uo0, d_uc0, d_pt0, d_pw0, d_nu0, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::moe_router_top8_and_plan_batch(
                                   d_rlog, d_id1, d_w1, d_e2s, fake_base, 1024u, B,
                                   d_us1, d_uo1, d_uc1, d_pt1, d_pw1, d_nu1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<int32_t> id0(B * 8u), id1(B * 8u);
            std::vector<float> w0(B * 8u), w1(B * 8u);
            uint32_t nu0 = 0, nu1 = 0;
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(id0.data(), d_id0, id0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(id1.data(), d_id1, id1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(w0.data(), d_w0, w0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(w1.data(), d_w1, w1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&nu0, d_nu0, 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&nu1, d_nu1, 4ull, err), err.c_str());
            EXTENSA_ASSERT(id0 == id1);
            EXTENSA_ASSERT(nu0 == nu1);
            for (size_t i = 0; i < w0.size(); ++i) EXTENSA_ASSERT(std::fabs(w0[i] - w1[i]) < 1e-6f);
        }

        // 4c. MoE combine + post_residual + optional next RMSNorm across B={1,8,16} & all gpu/cpu mask patterns
        constexpr uint32_t kH = 2048u, kHc = 4u;
        auto* d_R0 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_R1 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_xn0 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_xn1 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_rt0 = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_rt1 = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_sh = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_cp = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_sg = static_cast<float*>(arena.alloc(16ull * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(16ull * kHc * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(kHc * kH * 4ull, 256));

        std::vector<float> hR(16u * kHc * kH), hrt(16u * kH), hsh(16u * kH), hcp(16u * kH), hsg(16u), hinj(16u * kHc), hgam(kHc * kH);
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = std::sin(static_cast<float>(i) * 0.005f);
        for (size_t i = 0; i < hrt.size(); ++i) {
            hrt[i] = std::cos(static_cast<float>(i) * 0.009f);
            hsh[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
            hcp[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.7f;
        }
        for (uint32_t i = 0; i < 16u; ++i) hsg[i] = -0.5f + 0.1f * static_cast<float>(i);
        for (size_t i = 0; i < hinj.size(); ++i) hinj[i] = std::sin(static_cast<float>(i) * 0.3f);
        for (size_t i = 0; i < hgam.size(); ++i) hgam[i] = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.02f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, hsh.data(), hsh.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cp, hcp.data(), hcp.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, hsg.data(), hsg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, hinj.data(), hinj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, hgam.data(), hgam.size() * 4ull, err), err.c_str());

        float comb_max = 0.0f;
        struct CombCase { uint32_t B; uint32_t gm; uint32_t cm; bool with_norm; };
        const CombCase ccases[] = {
            {1u, 0x1u, 0x0u, true},
            {8u, 0xFFu, 0x0u, true},
            {8u, 0x0u, 0xFFu, true},
            {8u, 0xAAu, 0x55u, true},
            {8u, 0xFFu, 0xFFu, false},
            {16u, 0xF0F0u, 0x0FF0u, true},
        };
        for (const auto& cc : ccases) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R0, hR.data(), hR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, hR.data(), hR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rt0, hrt.data(), hrt.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rt1, hrt.data(), hrt.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_rt0, d_sh, d_sg, cc.cm ? d_cp : nullptr,
                                                               cc.gm, cc.cm, kH, cc.B, stream, err), err.c_str());
            if (cc.with_norm) {
                EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(d_R0, d_rt0, d_inj, d_gam, d_xn0,
                                                                     kH, kHc, 1e-6f, stream, err, cc.B), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::gr_post_residual(d_R0, d_rt0, d_inj, kH, kHc, stream, err, cc.B), err.c_str());
            }
            EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                                   d_R1, d_rt1, d_sh, d_sg, cc.cm ? d_cp : nullptr, cc.gm, cc.cm,
                                   d_inj, cc.with_norm ? d_gam : nullptr, cc.with_norm ? d_xn1 : nullptr,
                                   kH, kHc, 1e-6f, cc.B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> r0(cc.B * kHc * kH), r1(cc.B * kHc * kH);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r0.data(), d_R0, r0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r1.data(), d_R1, r1.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < r0.size(); ++i) comb_max = std::max(comb_max, std::fabs(r0[i] - r1[i]));
            if (cc.with_norm) {
                std::vector<float> x0(cc.B * kHc * kH), x1(cc.B * kHc * kH);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(x0.data(), d_xn0, x0.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(x1.data(), d_xn1, x1.size() * 4ull, err), err.c_str());
                for (size_t i = 0; i < x0.size(); ++i) comb_max = std::max(comb_max, std::fabs(x0[i] - x1[i]));
            }
        }
        EXTENSA_ASSERT(comb_max < 1e-6f);
        std::printf("[PASS] phase14b_decode_fuse_v2_bit_exact_parity (gdn=%.2e, router_plan=exact, combine_res_norm=%.2e)\n",
                    gdn_max, comb_max);
    }

    cuda_stream_destroy(stream);
}

static void test_phase10_cost_model_and_reanchor() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model
    {
        SpecCostModel cm;
        const float hi[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
        const float weak[7] = {0.50f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.05f};

        // Hot VRAM cache (low variable miss slope): full window W = 8 on high probs
        cm.draft_overhead_ms = 2.5f;
        cm.verify_fixed_ms = 14.0f;
        cm.verify_var_unit_ms = 0.1f;
        cm.cost_obs = 10u;
        EXTENSA_ASSERT(cm.choose_verify_window(hi, 8u, 3u, false) == 8u);

        // Heavy CPU MoE miss regime: weak tail is trimmed (W <= 4), strong chain still keeps W >= 7!
        cm.verify_var_unit_ms = 5.5f;
        const uint32_t w_weak = cm.choose_verify_window(weak, 8u, 3u, false);
        const uint32_t w_hi = cm.choose_verify_window(hi, 8u, 3u, false);
        EXTENSA_ASSERT(w_weak >= 3u && w_weak <= 4u);
        EXTENSA_ASSERT(w_hi >= 7u && w_hi <= 8u);

        // N=8 FP16 TC tile stair: step cost jumps across W=8 -> W=9; weak 9th token snaps to <= 8!
        cm.verify_var_unit_ms = 1.8f;
        const float step_7_to_8 = cm.predict_step_ms(8u) - cm.predict_step_ms(7u);
        const float step_8_to_9 = cm.predict_step_ms(9u) - cm.predict_step_ms(8u);
        EXTENSA_ASSERT(step_8_to_9 > step_7_to_8);

        const float stair_probs[15] = {
            0.90f, 0.88f, 0.85f, 0.82f, 0.80f, 0.78f, 0.75f,
            0.30f, 0.25f, 0.20f, 0.15f, 0.15f, 0.10f, 0.10f, 0.10f
        };
        const uint32_t w_stair = cm.choose_verify_window(stair_probs, 16u, 3u, false);
        EXTENSA_ASSERT(w_stair <= 8u);

        // Online EMA calibration via observe_round: repeated rejections pull sigma down and trim W;
        // repeated full accepts pull sigma back up and restore W = 8!
        cm.reset_all();
        cm.verify_var_unit_ms = 4.5f;
        cm.cost_obs = 10u;
        const float med[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.45f, 0.42f};
        for (int i = 0; i < 20; ++i) {
            cm.observe_round(8u, 7u, 0u, med, 2.5f, 24.0f, 10.0f, true);
        }
        const float sigma0_low = cm.sigma[0];
        const uint32_t w_after_rej = cm.choose_verify_window(med, 8u, 3u, false);
        for (int i = 0; i < 30; ++i) {
            cm.observe_round(8u, 7u, 7u, med, 2.5f, 16.0f, 2.0f, true);
        }
        const float sigma0_hi = cm.sigma[0];
        const uint32_t w_after_acc = cm.choose_verify_window(med, 8u, 3u, false);
        EXTENSA_ASSERT(sigma0_low < 0.35f);
        EXTENSA_ASSERT(sigma0_hi > 0.75f);
        EXTENSA_ASSERT(w_after_rej < w_after_acc);
        EXTENSA_ASSERT(std::isfinite(cm.draft_overhead_ms) && std::isfinite(cm.verify_fixed_ms) &&
                       std::isfinite(cm.verify_var_unit_ms));

        std::printf("[PASS] phase10a_spec_cost_model (weak=%u hi=%u stair<=8=%u adapt=%u->%u sigma0=%.2f->%.2f)\n",
                    w_weak, w_hi, w_stair, w_after_rej, w_after_acc, sigma0_low, sigma0_hi);
    }

    // 2. Phase 10B: ReAnchorState + GPU lazy_select_candidate_path(..., alt_cont_steps=2) parity vs CPU Markov walk!
    {
        ReAnchorState ra;
        ra.rej_count = 3u;
        ra.bonus_anchor = 42;
        ra.clear();
        EXTENSA_ASSERT(ra.rej_count == 0u && ra.bonus_anchor == -1);

        std::string err;
        constexpr uint32_t kB = 7u;
        constexpr uint32_t kTopK = 16u;
        constexpr uint32_t kRank = 256u;
        constexpr uint32_t kVocab = 512u;

        std::mt19937 rng(10101u);
        std::uniform_real_distribution<float> wdist(-0.4f, 0.4f);
        std::uniform_real_distribution<float> lpdist(-3.5f, -0.05f);

        void* h_pred_p = nullptr;
        void* d_pred_p = nullptr;
        void* h_succ_p = nullptr;
        void* d_succ_p = nullptr;
        const uint64_t cb_bytes = static_cast<uint64_t>(kVocab) * kRank * sizeof(uint16_t);
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pred_p, d_pred_p, cb_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_succ_p, d_succ_p, cb_bytes, err), err.c_str());
        auto* hp = static_cast<uint16_t*>(h_pred_p);
        auto* hs = static_cast<uint16_t*>(h_succ_p);
        for (uint64_t i = 0; i < static_cast<uint64_t>(kVocab) * kRank; ++i) {
            hp[i] = f32_to_bf16(wdist(rng));
            hs[i] = f32_to_bf16(wdist(rng));
        }

        std::vector<int32_t> h_cids(kB * kTopK);
        std::vector<float> h_clp(kB * kTopK);
        std::vector<float> h_selh(kB * kRank);
        for (uint32_t p = 0u; p < kB; ++p) {
            for (uint32_t c = 0u; c < kTopK; ++c) {
                h_cids[p * kTopK + c] = static_cast<int32_t>((p * 31u + c * 19u + 7u) % kVocab);
                h_clp[p * kTopK + c] = lpdist(rng);
            }
        }
        for (auto& v : h_selh) v = wdist(rng);
        const int32_t anchor = 99;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(1ull << 20, err), err.c_str());
        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_selh = static_cast<float*>(arena.alloc(h_selh.size() * 4u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_tok0 = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_prob0 = static_cast<float*>(arena.alloc(256u, 256));
        auto* d_out_tok2 = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_prob2 = static_cast<float*>(arena.alloc(256u, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_selh, h_selh.data(), h_selh.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &anchor, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::lazy_select_candidate_path(
                               d_cids, d_clp, d_selh,
                               static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                               d_anchor, kB, kTopK, kRank, kVocab, d_out_tok0, d_out_prob0, nullptr, err, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::lazy_select_candidate_path(
                               d_cids, d_clp, d_selh,
                               static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                               d_anchor, kB, kTopK, kRank, kVocab, d_out_tok2, d_out_prob2, nullptr, err, 2u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        int32_t tok0[10]{}, tok2[10]{};
        float prob0[10]{}, prob2[10]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(tok0, d_out_tok0, sizeof(tok0), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(prob0, d_out_prob0, sizeof(prob0), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(tok2, d_out_tok2, sizeof(tok2), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(prob2, d_out_prob2, sizeof(prob2), err), err.c_str());

        // Branch A (0..kB) MUST be bit-identical with or without alt_cont_steps=2!
        for (uint32_t i = 0u; i <= kB; ++i) {
            EXTENSA_ASSERT(tok0[i] == tok2[i]);
            EXTENSA_ASSERT(prob0[i] == prob2[i]);
        }
        EXTENSA_ASSERT(tok2[kB] != tok2[0]);

        // Independent CPU bilinear Markov walk for Branch B continuation (pos 1 and pos 2 from tok2[kB])
        auto bf16_to_f32 = [](uint16_t u) {
            uint32_t bits = static_cast<uint32_t>(u) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        };
        int32_t cpu_prev = tok2[kB];
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t p = 1u + s;
            float best_sc = -1e30f;
            int32_t best_id = h_cids[p * kTopK];
            for (uint32_t c = 0u; c < kTopK; ++c) {
                const int32_t cid = h_cids[p * kTopK + c];
                float dot = 0.0f;
                for (uint32_t r = 0u; r < kRank; ++r) {
                    const float ph = bf16_to_f32(hp[static_cast<size_t>(cpu_prev) * kRank + r]) * h_selh[p * kRank + r];
                    dot += ph * bf16_to_f32(hs[static_cast<size_t>(cid) * kRank + r]);
                }
                const float sc = h_clp[p * kTopK + c] + dot;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            EXTENSA_ASSERT(tok2[kB + 1u + s] == best_id);
            cpu_prev = best_id;
        }

        cuda_free_pinned_small(h_pred_p);
        cuda_free_pinned_small(h_succ_p);
        std::printf("[PASS] phase10b_reanchor_markov_branch_b (Branch-A unchanged, 2-step GPU Branch-B exact match)\n");
    }
}

void test_phase3_decode_spec_promo_and_partial_pin() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 2. Burst-adaptive expert cache promotion budget (transient spike bursts, zero steady-state spillover!)
    {
        // Warm steady state -> 18/round (100% hidden behind lm_head + draft)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.15f, 0.18f, 50u, 18u, 72u) == 18u);
        // Steady-state T=0.7 (~31% miss, no sudden spike, post-warmup) -> gentle 24/round (NO 72-96 spillover!)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.31f, 0.30f, 50u, 18u, 72u) == 24u);
        // Post-prefill cold warm-up -> 3x burst (54/round), severe cold -> 4x burst (72/round)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.28f, 0.25f, 3u, 18u, 72u) == 54u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.38f, 0.30f, 3u, 18u, 72u) == 72u);
        // Sudden topic-switch spike mid-session -> 3x/4x burst
        EXTENSA_ASSERT(compute_promo_burst_limit(0.40f, 0.22f, 50u, 18u, 72u) == 54u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.48f, 0.22f, 50u, 18u, 72u) == 72u);
        // Severe cold cache (ema >= 0.42) -> 4x burst
        EXTENSA_ASSERT(compute_promo_burst_limit(0.44f, 0.43f, 50u, 18u, 72u) == 72u);
        // Caps and disable
        EXTENSA_ASSERT(compute_promo_burst_limit(0.50f, 0.50f, 1u, 18u, 48u) == 48u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.50f, 0.50f, 1u, 18u, 0u) == 0u);
        std::printf("[PASS] phase3_burst_adaptive_promo_budget (18/24 steady-state, 54-72 transient spike)\n");
    }

    // 3. Zero-cliff partial 2 MiB THP pin planner
    {
        const uint64_t arena_16_88g = static_cast<uint64_t>(Qwen4A3BShape::kTotalExperts) * Qwen4A3BShape::kExpertSlotBytes;
        const uint64_t headroom = 2560ull << 20;  // 2.5 GiB
        const uint64_t slab = 512ull << 20;

        // Ample RAM -> 100% pinned
        const auto p_full = compute_partial_pin_plan(arena_16_88g, 24ull << 30, headroom, slab);
        EXTENSA_ASSERT(p_full.target_pin_bytes == p_full.total_bytes);
        EXTENSA_ASSERT((p_full.total_bytes & ((2ull << 20) - 1ull)) == 0ull);

        // 17.5 GiB free (< old 18.9 GiB cliff!) -> 15.0 GiB pinned in 30 x 512 MiB slabs!
        const auto p_part = compute_partial_pin_plan(arena_16_88g, (17ull << 30) + (512ull << 20), headroom, slab);
        EXTENSA_ASSERT(p_part.target_pin_bytes == (15ull << 30));
        EXTENSA_ASSERT(p_part.num_slabs == 30u);
        EXTENSA_ASSERT(p_part.slab_bytes == slab);

        // Tight 2.0 GiB free (< 2.5 GiB headroom) -> 0 pinned (laptop-safe pageable)
        const auto p_low = compute_partial_pin_plan(arena_16_88g, 2ull << 30, headroom, slab);
        EXTENSA_ASSERT(p_low.target_pin_bytes == 0ull && p_low.num_slabs == 0u);
        std::printf("[PASS] phase3_partial_pin_plan (full/partial/low-RAM zero-cliff math)\n");
    }

    // 4. Live PinnedArena partial 2 MiB THP slab registration + slab-boundary check + H2D/D2H round-trip
    {
        std::string err;
        PinnedArena pa;
        constexpr uint64_t kCap = 32ull << 20;
        constexpr uint64_t kMaxPin = 16ull << 20;
        constexpr uint64_t kSlab = 8ull << 20;
        EXTENSA_ASSERT_MSG(pa.init(kCap, /*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/(256ull << 20), kMaxPin, kSlab),
                           err.c_str());
        EXTENSA_ASSERT(pa.capacity() == kCap);
        EXTENSA_ASSERT(!pa.is_pinned());
        EXTENSA_ASSERT(pa.is_partially_pinned());
        EXTENSA_ASSERT(pa.is_thp_registered());
        EXTENSA_ASSERT(pa.pinned_bytes() == kMaxPin);
        EXTENSA_ASSERT(pa.pinned_slab_count() == 2u);
        EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(pa.host_base()) & ((2ull << 20) - 1ull)) == 0ull);

        // Range containment: inside slab 0, straddling slab 0|1, inside slab 1, straddling pinned|tail, in tail
        EXTENSA_ASSERT(pa.is_range_pinned(0ull, 1ull << 20));
        EXTENSA_ASSERT(pa.is_range_pinned(0ull, kSlab));
        EXTENSA_ASSERT(!pa.is_range_pinned(7ull << 20, 2ull << 20));
        EXTENSA_ASSERT(pa.is_range_fully_pinned(7ull << 20, 2ull << 20));
        EXTENSA_ASSERT(pa.is_range_pinned(kSlab, kSlab));
        EXTENSA_ASSERT(!pa.is_range_pinned(15ull << 20, 2ull << 20));
        EXTENSA_ASSERT(!pa.is_range_fully_pinned(15ull << 20, 2ull << 20));
        EXTENSA_ASSERT(!pa.is_range_pinned(kMaxPin, 1ull << 20));

        // Verify slab-boundary-safe copy_h2d_async & copy_h2d across:
        //   (a) slab 0 | slab 1 boundary [7 MiB, 9 MiB)
        //   (b) slab 1 | unpinned tail boundary [15 MiB, 17 MiB)
        //   (c) full span [6 MiB, 18 MiB) crossing BOTH slab0|slab1 AND pinned|unpinned boundaries!
        constexpr uint64_t kCrossBytes = 2ull << 20;
        constexpr uint64_t kSpanOff = 6ull << 20;
        constexpr uint64_t kSpanBytes = 12ull << 20;
        uint8_t* h_base = pa.host_base();
        for (uint64_t i = 0; i < kSpanBytes; ++i) {
            h_base[kSpanOff + i] = static_cast<uint8_t>(((i * 37u) ^ (i >> 11) ^ 0x5Au) & 0xFFu);
        }
        VramArena dv;
        EXTENSA_ASSERT_MSG(dv.init(kSpanBytes + 2ull * kCrossBytes + 4096ull, err), err.c_str());
        auto* d_cross_slab = static_cast<uint8_t*>(dv.alloc(kCrossBytes, 256));
        auto* d_cross_tail = static_cast<uint8_t*>(dv.alloc(kCrossBytes, 256));
        auto* d_span = static_cast<uint8_t*>(dv.alloc(kSpanBytes, 256));

        void* st = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d_async(d_cross_slab, 7ull << 20, kCrossBytes, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d_async(d_cross_tail, 15ull << 20, kCrossBytes, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        cuda_stream_destroy(st);
        EXTENSA_ASSERT_MSG(pa.copy_h2d(d_span, kSpanOff, kSpanBytes, err), err.c_str());

        std::vector<uint8_t> rb0(kCrossBytes), rb1(kCrossBytes), rb_span(kSpanBytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb0.data(), d_cross_slab, kCrossBytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb1.data(), d_cross_tail, kCrossBytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb_span.data(), d_span, kSpanBytes, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb0.data(), h_base + (7ull << 20), kCrossBytes) == 0);
        EXTENSA_ASSERT(std::memcmp(rb1.data(), h_base + (15ull << 20), kCrossBytes) == 0);
        EXTENSA_ASSERT(std::memcmp(rb_span.data(), h_base + kSpanOff, kSpanBytes) == 0);

        pa.release();
        EXTENSA_ASSERT(pa.pinned_bytes() == 0ull && pa.pinned_slab_count() == 0u && !pa.is_partially_pinned());
        std::printf("[PASS] phase3_partial_thp_pin_arena (16/32 MiB in 2 slabs, cross-slab & pinned|tail DMA verified)\n");
    }

    // 4b. Two-phase reserve_thp_host + populate + finalize_thp_pin round-trip parity
    {
        PinnedArena pa;
        std::string err;
        constexpr uint64_t kCap = 16ull << 20;
        EXTENSA_ASSERT_MSG(pa.reserve_thp_host(kCap, err), err.c_str());
        EXTENSA_ASSERT(pa.host_base() != nullptr && pa.capacity() == kCap);
        EXTENSA_ASSERT(!pa.is_pinned() && !pa.is_thp_registered());
        for (uint64_t i = 0; i < kCap; i += 4096) {
            pa.host_base()[i] = static_cast<uint8_t>(((i >> 12) * 19u + 7u) & 0xFFu);
        }
        EXTENSA_ASSERT_MSG(pa.finalize_thp_pin(/*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/0ull,
                                               kCap, /*slab_bytes=*/8ull << 20, /*already_populated=*/true),
                           err.c_str());
        EXTENSA_ASSERT(pa.is_pinned() && pa.is_thp_registered() && pa.pinned_bytes() == kCap);
        VramArena dv;
        EXTENSA_ASSERT_MSG(dv.init(kCap, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d(dv.base(), 0ull, kCap, err), err.c_str());
        std::vector<uint8_t> rb(kCap);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb.data(), dv.base(), kCap, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb.data(), pa.host_base(), kCap) == 0);
        pa.release();
        std::printf("[PASS] two_phase_thp_pin_arena (16 MiB reserve->populate->pin H2D/D2H exact)\n");
    }

    // 5. Phase 9A bit-exact screened lm_head + Phase 10A/10B online cost model & Markov Branch-B re-anchoring
    test_q6_bitplane_registry_lifecycle();
    test_q6_bitplane_lifecycle_reload_and_parity();
    test_phase9a_screened_lmhead_exact_and_bench();
    test_phase10_cost_model_and_reanchor();
    test_phase13b_radix_and_rope();
    test_phase14b_spec_decode_fuse();
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase4_decode_pcie_split_and_inplace_promo() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;

    // 1. Policy gate unit checks
    {
        EXTENSA_ASSERT(should_pcie_split_decode_miss(4u, 4u, true, true));
        EXTENSA_ASSERT(should_pcie_split_decode_miss(8u, 4u, true, true));
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(3u, 4u, true, true));
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 0u, true, true));   // min_cnt=0 disables
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 4u, false, true));  // unpinned rejected
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 4u, true, false));  // no target slot
    }

    // 2. Live GPU + CPU hybrid decode PCIe miss-splitting & promote-in-place parity test
    std::string err;
    constexpr uint32_t kNumExp = 12u;
    constexpr uint32_t kB = 8u;
    const uint64_t arena_bytes = align_up(static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes, 2ull << 20);
    PinnedArena host_exp;
    EXTENSA_ASSERT_MSG(host_exp.init(arena_bytes, /*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/(256ull << 20)),
                       err.c_str());
    EXTENSA_ASSERT(host_exp.is_range_fully_pinned(0ull, static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes));

    std::mt19937 rng(4044);
    uint8_t* h_exp_base = host_exp.host_base();
    for (uint32_t e = 0u; e < kNumExp; ++e) {
        uint8_t* ep = h_exp_base + static_cast<uint64_t>(e) * S::kExpertSlotBytes;
        for (uint64_t i = 0; i < S::kMetaOff; i += 4u) {
            uint32_t v = rng();
            std::memcpy(ep + i, &v, 4u);
        }
        auto fix_sc = [&](uint64_t off, uint64_t sz) {
            for (uint64_t i = 0; i < sz; ++i) ep[off + i] = static_cast<uint8_t>(0x24 + (ep[off + i] & 0x17));
        };
        fix_sc(S::kGateScaleOff, S::kGateScaleBytes);
        fix_sc(S::kUpScaleOff, S::kUpScaleBytes);
        fix_sc(S::kDownScaleOff, S::kDownScaleBytes);
        float meta[6] = {1.0f, 0.02f, 1.0f, 0.02f, 1.0f, 0.02f};
        std::memcpy(ep + S::kMetaOff, meta, sizeof(meta));
    }

    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> h_x(kB * S::kHiddenSize);
    std::vector<float> h_shared(kB * S::kHiddenSize);
    std::vector<float> h_sg(kB);
    for (float& v : h_x) v = ud(rng);
    for (float& v : h_shared) v = ud(rng) * 0.25f;
    for (float& v : h_sg) v = ud(rng);

    // Layout:
    //   Experts 0, 1: VRAM hits (resident in vram slots 0, 1)
    //   Experts 2, 3: cnt >= 4 misses -> PCIe-split & promote-in-place into victim slots 2, 3!
    //   Expert  4:    cnt >= 4 miss   -> PCIe-split into staging slot 0!
    //   Experts 5..11: cnt < 4 misses -> computed concurrently on CpuNvfp4Pool!
    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());
    auto* d_cache = static_cast<uint8_t*>(vram.alloc(4ull * S::kExpertSlotBytes, 256));
    auto* d_stage = static_cast<uint8_t*>(vram.alloc(2ull * S::kExpertSlotBytes, 256));
    auto* d_x = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_x_f16 = static_cast<uint16_t*>(vram.alloc(kB * S::kHiddenSize * sizeof(uint16_t), 256));
    auto* d_shared = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_sg = static_cast<float*>(vram.alloc(kB * sizeof(float), 256));
    auto* d_inter = static_cast<float*>(vram.alloc(kB * S::kTopK * S::kMoeInter * sizeof(float), 256));
    auto* d_out_ref = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_out_hyb = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_out_pcie_only = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_cpu_out = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_meta_hit = static_cast<uint8_t*>(vram.alloc(6144u, 256));
    auto* d_meta_pcie = static_cast<uint8_t*>(vram.alloc(6144u, 256));

    // Pre-populate VRAM cache slots 0 & 1 with hit experts 0 & 1
    EXTENSA_ASSERT_MSG(host_exp.copy_h2d(d_cache, 0ull, 2ull * S::kExpertSlotBytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_shared, h_shared.data(), h_shared.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * sizeof(float), err), err.c_str());

    // Build routing assignments: hits (0,1), multi-token misses (2:cnt=6, 3:cnt=5, 4:cnt=4), low-count misses (5..11:cnt=2)
    struct RouteSpec { uint32_t exp; std::vector<uint32_t> toks; std::vector<float> ws; };
    std::vector<RouteSpec> specs = {
        {0u, {0, 1, 2, 3, 4}, {0.20f, 0.15f, 0.18f, 0.12f, 0.22f}},
        {1u, {2, 3, 5, 6}, {0.14f, 0.19f, 0.25f, 0.11f}},
        {2u, {0, 1, 2, 3, 4, 5}, {0.16f, 0.12f, 0.18f, 0.15f, 0.10f, 0.21f}},
        {3u, {1, 2, 4, 6, 7}, {0.13f, 0.17f, 0.19f, 0.14f, 0.23f}},
        {4u, {0, 3, 5, 7}, {0.11f, 0.22f, 0.16f, 0.18f}},
        {5u, {0, 4}, {0.15f, 0.12f}},
        {6u, {1, 5}, {0.17f, 0.14f}},
        {7u, {2, 6}, {0.19f, 0.13f}},
        {8u, {3, 7}, {0.11f, 0.20f}},
        {9u, {0, 6}, {0.14f, 0.16f}},
        {10u, {1, 7}, {0.12f, 0.18f}},
        {11u, {2, 5}, {0.15f, 0.11f}},
    };

    ops::CpuNvfp4Pool cpu;
    cpu.init(8);

    // Pack helper for grouped GPU metadata (matches Qwen4Engine contiguous 6,144 B layout)
    auto upload_meta = [&](uint8_t* d_meta, const std::vector<const uint8_t*>& slots,
                           const std::vector<uint32_t>& offs, const std::vector<uint32_t>& cnts,
                           const std::vector<uint32_t>& ptoks, const std::vector<float>& pws, void* st) {
        std::vector<uint8_t> buf(6144u, 0u);
        std::memcpy(buf.data() + 0u, slots.data(), slots.size() * sizeof(const uint8_t*));
        std::memcpy(buf.data() + 2048u, offs.data(), offs.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 3072u, cnts.data(), cnts.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 4096u, ptoks.data(), ptoks.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 5120u, pws.data(), pws.size() * sizeof(float));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_meta, buf.data(), 6144u, st, err), err.c_str());
    };

    void* st_comp = nullptr;
    void* st_copy = nullptr;
    void* ev_dma = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st_comp, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(st_copy, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_dma, err), err.c_str());

    // Reference: hits (0,1) on GPU + ALL misses (2..11) on CPU
    std::vector<const uint8_t*> hit_slots;
    std::vector<uint32_t> hit_off, hit_cnt, hit_ptok;
    std::vector<float> hit_pw;
    uint32_t hit_mask = 0u;
    for (size_t idx = 0; idx < 2u; ++idx) {
        const auto& sp = specs[idx];
        hit_slots.push_back(d_cache + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        hit_off.push_back(static_cast<uint32_t>(hit_ptok.size()));
        hit_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            hit_ptok.push_back(sp.toks[i]);
            hit_pw.push_back(sp.ws[i]);
            hit_mask |= (1u << sp.toks[i]);
        }
    }
    upload_meta(d_meta_hit, hit_slots, hit_off, hit_cnt, hit_ptok, hit_pw, st_comp);
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_hit),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 3072u),
                           2u,
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 4096u),
                           reinterpret_cast<const float*>(d_meta_hit + 5120u),
                           d_x, d_inter, d_out_ref, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/false),
                       err.c_str());

    std::vector<const uint8_t*> ref_m_slots;
    std::vector<uint32_t> ref_m_off, ref_m_cnt, ref_m_ptok;
    std::vector<float> ref_m_pw;
    uint32_t ref_cpu_mask = 0u;
    for (size_t idx = 2u; idx < specs.size(); ++idx) {
        const auto& sp = specs[idx];
        ref_m_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        ref_m_off.push_back(static_cast<uint32_t>(ref_m_ptok.size()));
        ref_m_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            ref_m_ptok.push_back(sp.toks[i]);
            ref_m_pw.push_back(sp.ws[i]);
            ref_cpu_mask |= (1u << sp.toks[i]);
        }
    }
    std::vector<float> h_cpu_ref(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(ref_m_slots.data(), ref_m_off.data(), ref_m_cnt.data(),
                           static_cast<uint32_t>(ref_m_slots.size()), ref_m_ptok.data(), ref_m_pw.data(),
                           h_x.data(), h_cpu_ref.data(), kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_cpu_out, h_cpu_ref.data(), h_cpu_ref.size() * sizeof(float), st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_out_ref, d_shared, d_sg, d_cpu_out,
                                                       hit_mask, ref_cpu_mask, S::kHiddenSize, kB, st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(st_comp, err), err.c_str());

    // Phase 4 Hybrid Split: hits (0,1) on GPU + PCIe-split (2,3 promote-in-place -> cache[2,3]; 4 -> stage[0]) + CPU (5..11)!
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_hit),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 3072u),
                           2u,
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 4096u),
                           reinterpret_cast<const float*>(d_meta_hit + 5120u),
                           d_x, d_inter, d_out_hyb, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());

    uint8_t* pcie_dsts[3] = {
        d_cache + 2ull * S::kExpertSlotBytes,  // promote-in-place victim slot 2
        d_cache + 3ull * S::kExpertSlotBytes,  // promote-in-place victim slot 3
        d_stage + 0ull * S::kExpertSlotBytes,  // staging slot 0
    };
    std::vector<const uint8_t*> pcie_slots;
    std::vector<uint32_t> pcie_off, pcie_cnt, pcie_ptok;
    std::vector<float> pcie_pw;
    uint32_t hyb_gpu_mask = hit_mask;
    for (uint32_t j = 0u; j < 3u; ++j) {
        const auto& sp = specs[2u + j];
        EXTENSA_ASSERT_MSG(host_exp.copy_h2d_async(pcie_dsts[j], static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes,
                                                   S::kExpertSlotBytes, st_copy, err),
                           err.c_str());
        pcie_slots.push_back(pcie_dsts[j]);
        pcie_off.push_back(static_cast<uint32_t>(pcie_ptok.size()));
        pcie_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            pcie_ptok.push_back(sp.toks[i]);
            pcie_pw.push_back(sp.ws[i]);
            hyb_gpu_mask |= (1u << sp.toks[i]);
        }
    }
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_dma, st_copy, err), err.c_str());
    upload_meta(d_meta_pcie, pcie_slots, pcie_off, pcie_cnt, pcie_ptok, pcie_pw, st_comp);
    EXTENSA_ASSERT_MSG(cuda_stream_wait_event(st_comp, ev_dma, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_hyb, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/false, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());

    // Concurrently run cnt < 4 misses (5..11) on CPU
    std::vector<const uint8_t*> hyb_c_slots;
    std::vector<uint32_t> hyb_c_off, hyb_c_cnt, hyb_c_ptok;
    std::vector<float> hyb_c_pw;
    uint32_t hyb_cpu_mask = 0u;
    for (size_t idx = 5u; idx < specs.size(); ++idx) {
        const auto& sp = specs[idx];
        hyb_c_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        hyb_c_off.push_back(static_cast<uint32_t>(hyb_c_ptok.size()));
        hyb_c_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            hyb_c_ptok.push_back(sp.toks[i]);
            hyb_c_pw.push_back(sp.ws[i]);
            hyb_cpu_mask |= (1u << sp.toks[i]);
        }
    }
    std::vector<float> h_cpu_hyb(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(hyb_c_slots.data(), hyb_c_off.data(), hyb_c_cnt.data(),
                           static_cast<uint32_t>(hyb_c_slots.size()), hyb_c_ptok.data(), hyb_c_pw.data(),
                           h_x.data(), h_cpu_hyb.data(), kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_cpu_out, h_cpu_hyb.data(), h_cpu_hyb.size() * sizeof(float), st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_out_hyb, d_shared, d_sg, d_cpu_out,
                                                       hyb_gpu_mask, hyb_cpu_mask, S::kHiddenSize, kB, st_comp, err),
                       err.c_str());

    // Also test 0-hit, 100%-PCIe-split path (zero_out=true, has_cpu_mask=0) vs GPU FP32-act reference & CPU Bias-12!
    auto* d_out_pcie_gpu_ref = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_pcie_only, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_pcie_gpu_ref, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, /*x_f16_dev=*/nullptr, /*x_f16_ready=*/false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(st_comp, err), err.c_str());

    std::vector<float> y_ref(kB * S::kHiddenSize), y_hyb(kB * S::kHiddenSize);
    std::vector<float> y_pcie_only(kB * S::kHiddenSize), y_pcie_gpu_ref(kB * S::kHiddenSize);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_ref.data(), d_out_ref, y_ref.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_hyb.data(), d_out_hyb, y_hyb.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_pcie_only.data(), d_out_pcie_only, y_pcie_only.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_pcie_gpu_ref.data(), d_out_pcie_gpu_ref, y_pcie_gpu_ref.size() * sizeof(float), err),
                       err.c_str());

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    const double r_hyb = rel_l2(y_hyb, y_ref);
    EXTENSA_ASSERT(r_hyb < 0.02);
    const double r_pcie_gpu = rel_l2(y_pcie_only, y_pcie_gpu_ref);
    EXTENSA_ASSERT(r_pcie_gpu < 0.001);

    std::vector<const uint8_t*> p_cpu_slots;
    std::vector<uint32_t> p_cpu_off, p_cpu_cnt, p_cpu_ptok;
    std::vector<float> p_cpu_pw;
    for (uint32_t j = 0u; j < 3u; ++j) {
        const auto& sp = specs[2u + j];
        p_cpu_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        p_cpu_off.push_back(static_cast<uint32_t>(p_cpu_ptok.size()));
        p_cpu_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            p_cpu_ptok.push_back(sp.toks[i]);
            p_cpu_pw.push_back(sp.ws[i]);
        }
    }
    std::vector<float> y_pcie_cpu_ref(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(p_cpu_slots.data(), p_cpu_off.data(), p_cpu_cnt.data(), 3u,
                           p_cpu_ptok.data(), p_cpu_pw.data(), h_x.data(), y_pcie_cpu_ref.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    const double r_pcie_cpu = rel_l2(y_pcie_only, y_pcie_cpu_ref);
    EXTENSA_ASSERT(r_pcie_cpu < 0.035);

    // Verify promote-in-place slots 2 & 3 hold byte-exact copies of experts 2 & 3 (zero second PCIe copy!)
    std::vector<uint8_t> rb_slot(S::kExpertSlotBytes);
    for (uint32_t j = 0u; j < 2u; ++j) {
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb_slot.data(), d_cache + static_cast<uint64_t>(2u + j) * S::kExpertSlotBytes,
                                         S::kExpertSlotBytes, err),
                           err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb_slot.data(),
                                   h_exp_base + static_cast<uint64_t>(2u + j) * S::kExpertSlotBytes,
                                   S::kExpertSlotBytes) == 0);
    }

    cuda_event_destroy(ev_dma);
    cuda_stream_destroy(st_copy);
    cuda_stream_destroy(st_comp);
    cpu.shutdown();
    std::printf("[PASS] phase4_decode_pcie_split_and_inplace_promo (hyb_rel=%.4f, pcie_gpu_rel=%.4f, pcie_cpu_rel=%.4f, 2 inplace slots exact)\n",
                r_hyb, r_pcie_gpu, r_pcie_cpu);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
