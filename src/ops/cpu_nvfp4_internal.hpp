// Module: Shared internal header for split CPU NVFP4 MoE expert-pool translation units.
// Siblings: cpu_nvfp4.cpp (pool, threading, dispatch), cpu_nvfp4_kernels.cpp (topology, sc6, spin/wait).
// Shared helpers: cpu_nvfp4_detail inline AVX2/AVX-VNNI/F16C/portable microkernels, Q8 quantization,
//   extern globals (g_low_power_cuda_wait, g_hybrid_cuda_wait, g_pcore_spin_us), read_pcore_spin_us_env.
// Targets: x86-64 (AVX2/F16C/AVX-VNNI/WAITPKG) with portable scalar fallbacks.

#pragma once

#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/core/win_compat.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>

namespace extensa::ops {
namespace cpu_nvfp4_detail {

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
    uint32_t scale_flags;        // ExpertMeta::pad[0]: kExpertScaleFlagsMagic | {FastGate,Up,Down,PackedSc6,Outlier}
    uint32_t sc6_bases;          // ExpertMeta::pad[1]: gate_base | (up_base<<8) | (down_base<<16) | kExpertSc6BasesTag
    uint64_t outlier_scales_ptr; // ExpertMeta::pad[2..3]: contiguous raw 8-bit [gate,up,down] scales when outlier
};

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
inline void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t& eax, uint32_t& ebx, uint32_t& ecx, uint32_t& edx) {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<uint32_t>(regs[0]);
    ebx = static_cast<uint32_t>(regs[1]);
    ecx = static_cast<uint32_t>(regs[2]);
    edx = static_cast<uint32_t>(regs[3]);
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    eax = a;
    ebx = b;
    ecx = c;
    edx = d;
#endif
}

inline uint32_t cpuid_max_leaf() {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    return static_cast<uint32_t>(regs[0]);
#else
    return static_cast<uint32_t>(__get_cpuid_max(0, nullptr));
#endif
}

inline uint64_t read_tsc_fast() {
    return __rdtsc();
}

#if defined(_MSC_VER) && _MSC_VER >= 1922
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>* addr, uint64_t seen, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) == seen) {
        // State 1 = C0.1 (fast ~1.5 us wake on cache-line store with low power draw & zero C0.2 tail jitter)
        (void) _umwait(1u, deadline_tsc);
    }
}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>* addr, uint32_t expected, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) < expected) {
        (void) _umwait(1u, deadline_tsc);
    }
}
inline void waitpkg_tpause_c02(uint64_t deadline_tsc) {
    // State 0 = C0.2 (deeper power savings for single-thread Core 0 CUDA polling; drops Core 0 by ~20-26 C!)
    (void) _tpause(0u, deadline_tsc);
}
#define EXTENSA_HAS_WAITPKG_INTRIN 1
#elif (defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9)
__attribute__((target("waitpkg")))
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>* addr, uint64_t seen, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) == seen) {
        // State 1 = C0.1 (fast ~1.5 us wake on cache-line store with low power draw & zero C0.2 tail jitter)
        (void) _umwait(1u, deadline_tsc);
    }
}
__attribute__((target("waitpkg")))
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>* addr, uint32_t expected, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) < expected) {
        (void) _umwait(1u, deadline_tsc);
    }
}
__attribute__((target("waitpkg")))
inline void waitpkg_tpause_c02(uint64_t deadline_tsc) {
    // State 0 = C0.2 (deeper power savings for single-thread Core 0 CUDA polling; drops Core 0 by ~20-26 C!)
    (void) _tpause(0u, deadline_tsc);
}
#define EXTENSA_HAS_WAITPKG_INTRIN 1
#else
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>*, uint64_t, uint64_t) {
    _mm_pause();
}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>*, uint32_t, uint64_t) {
    _mm_pause();
}
inline void waitpkg_tpause_c02(uint64_t) {
    _mm_pause();
}
#define EXTENSA_HAS_WAITPKG_INTRIN 0
#endif

// VEX-encoded AVX-VNNI (VPDPBUSD on YMM, CPUID.07H.1:EAX[4]):
// - Linux GCC/Clang: enabled at compile time when -mavxvnni defines __AVXVNNI__.
// - Windows MSVC (VS 2022 17.4+, _MSC_VER >= 1934) under /arch:AVX2: compiled into a noinline
//   specialization via _mm256_dpbusd_avx_epi32 (explicit VEX encoding — never EVEX AVX-512
//   _mm256_dpbusd_epi32) and selected at runtime via CPUID.07H.1:EAX[4] so binaries stay 100%
//   safe on pre-Alder-Lake CPUs and --portable builds without build-time probing.
#if defined(__AVXVNNI__)
#define EXTENSA_HAS_AVXVNNI_INTRIN 1
#define EXTENSA_AVXVNNI_RUNTIME_DISPATCH 0
#elif defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1934 && defined(__AVX2__)
#define EXTENSA_HAS_AVXVNNI_INTRIN 1
#define EXTENSA_AVXVNNI_RUNTIME_DISPATCH 1
#else
#define EXTENSA_HAS_AVXVNNI_INTRIN 0
#define EXTENSA_AVXVNNI_RUNTIME_DISPATCH 0
#endif

inline bool cpu_supports_avx_vnni() {
    static const bool supported = []() -> bool {
#if EXTENSA_HAS_AVXVNNI_INTRIN
        if (cpuid_max_leaf() < 7u) return false;
        uint32_t eax0 = 0, ebx0 = 0, ecx0 = 0, edx0 = 0;
        query_cpuid(7u, 0u, eax0, ebx0, ecx0, edx0);
        if (eax0 < 1u || (ebx0 & (1u << 5)) == 0u) return false;  // Require Leaf 7 subleaf 1 + AVX2
        uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
        query_cpuid(7u, 1u, eax1, ebx1, ecx1, edx1);
        return (eax1 & (1u << 4)) != 0u;  // CPUID.07H.1:EAX[4] = AVX-VNNI (VEX)
#else
        return false;
#endif
    }();
    return supported;
}

template <bool UseVnni, typename Fn>
EXTENSA_NOINLINE void invoke_noinline_vnni(Fn&& fn) {
    fn(std::bool_constant<UseVnni>{});
}

inline uint64_t query_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        const uint32_t max_leaf = cpuid_max_leaf();
        if (max_leaf >= 0x15u) {
            uint32_t denom = 0, num = 0, crystal_hz = 0, edx = 0;
            query_cpuid(0x15u, 0u, denom, num, crystal_hz, edx);
            if (denom > 0u && num > 0u && crystal_hz > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal_hz) * static_cast<uint64_t>(num)) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) {
                    return std::max<uint64_t>(500ull, hz / 1000000ull);
                }
            }
        }
        if (max_leaf >= 0x16u) {
            uint32_t base_mhz = 0, max_mhz = 0, bus_mhz = 0, edx = 0;
            query_cpuid(0x16u, 0u, base_mhz, max_mhz, bus_mhz, edx);
            const uint32_t mhz = base_mhz & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) {
                return static_cast<uint64_t>(mhz);
            }
        }
        // Portable fallback (e.g. AMD Zen where CPUID leaf 0x15/0x16 are 0): quick 2 ms calibration once per process.
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = read_tsc_fast();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t c1 = read_tsc_fast();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us > 100.0 && c1 > c0) {
            return std::clamp<uint64_t>(static_cast<uint64_t>((c1 - c0) / us), 500ull, 10000ull);
        }
        return 3000ull;
    }();
    return cached;
}
#else
inline uint64_t read_tsc_fast() { return 0; }
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>*, uint64_t, uint64_t) {}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>*, uint32_t, uint64_t) {}
inline void waitpkg_tpause_c02(uint64_t) {}
inline uint64_t query_tsc_per_us() { return 3000ull; }
#define EXTENSA_HAS_WAITPKG_INTRIN 0
#define EXTENSA_HAS_AVXVNNI_INTRIN 0
#define EXTENSA_AVXVNNI_RUNTIME_DISPATCH 0
inline bool cpu_supports_avx_vnni() { return false; }
template <bool UseVnni, typename Fn>
EXTENSA_NOINLINE void invoke_noinline_vnni(Fn&& fn) {
    fn(std::bool_constant<UseVnni>{});
}
#endif

extern std::atomic<int> g_low_power_cuda_wait;
extern std::atomic<int> g_hybrid_cuda_wait;
extern std::atomic<uint32_t> g_pcore_spin_us;
uint32_t read_pcore_spin_us_env();

}  // namespace cpu_nvfp4_detail

// Keep the microkernels visible to the pool's hot loops.
namespace {
using namespace cpu_nvfp4_detail;

EXTENSA_FORCEINLINE bool expert_has_fast_scales(const ExpertMetaPod* meta, uint32_t mask, bool enabled) {
    return enabled &&
           ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & mask) == mask);
}

EXTENSA_FORCEINLINE bool expert_is_sc6_packed(const ExpertMetaPod* meta) {
    return ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & kExpertScalePackedSc6) != 0u);
}

EXTENSA_FORCEINLINE bool expert_is_sc6_outlier(const ExpertMetaPod* meta) {
    return ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & kExpertScaleOutlierCpuOnly) != 0u) &&
           (meta->outlier_scales_ptr != 0ull);
}

struct ResolvedExpertScales {
    const uint8_t* gate_base_ptr{nullptr};
    const uint8_t* up_base_ptr{nullptr};
    const uint8_t* down_base_ptr{nullptr};
    uint32_t gu_row_stride{0};
    uint32_t dn_row_stride{0};
    uint8_t gate_base_u8{0};
    uint8_t up_base_u8{0};
    uint8_t down_base_u8{0};
    bool is_sc6{false};
};

EXTENSA_FORCEINLINE ResolvedExpertScales resolve_expert_scales(const uint8_t* slot,
                                                               const ExpertMetaPod* meta,
                                                               uint64_t gate_scale_off,
                                                               uint64_t up_scale_off,
                                                               uint64_t down_scale_off,
                                                               uint32_t ng_in,
                                                               uint32_t inter_size,
                                                               uint32_t ng_dn) {
    ResolvedExpertScales r{};
    if (expert_is_sc6_outlier(meta)) {
        const auto* raw = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(meta->outlier_scales_ptr));
        const uint64_t gu_bytes = static_cast<uint64_t>(inter_size) * ng_in;
        r.gate_base_ptr = raw;
        r.up_base_ptr = raw + gu_bytes;
        r.down_base_ptr = raw + 2ull * gu_bytes;
        r.gu_row_stride = ng_in;
        r.dn_row_stride = ng_dn;
        r.is_sc6 = false;
    } else if (expert_is_sc6_packed(meta)) {
        r.gate_base_ptr = slot + gate_scale_off;
        r.up_base_ptr = slot + up_scale_off;
        r.down_base_ptr = slot + down_scale_off;
        r.gu_row_stride = (ng_in * 3u) >> 2;
        r.dn_row_stride = (ng_dn * 3u) >> 2;
        r.gate_base_u8 = static_cast<uint8_t>(meta->sc6_bases & 0xFFu);
        r.up_base_u8 = static_cast<uint8_t>((meta->sc6_bases >> 8) & 0xFFu);
        r.down_base_u8 = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
        r.is_sc6 = true;
    } else {
        r.gate_base_ptr = slot + gate_scale_off;
        r.up_base_ptr = slot + up_scale_off;
        r.down_base_ptr = slot + down_scale_off;
        r.gu_row_stride = ng_in;
        r.dn_row_stride = ng_dn;
        r.is_sc6 = false;
    }
    return r;
}

template <typename Fn>
EXTENSA_FORCEINLINE void dispatch_fast_sc6(bool fast, bool sc6, Fn&& fn) {
    if (sc6) {
        if (fast) fn(std::true_type{}, std::true_type{});
        else      fn(std::false_type{}, std::true_type{});
    } else {
        if (fast) fn(std::true_type{}, std::false_type{});
        else      fn(std::false_type{}, std::false_type{});
    }
}

EXTENSA_FORCEINLINE const uint8_t* resolve_row_u8_scales(const uint8_t* base_ptr,
                                                         uint32_t row,
                                                         uint32_t row_stride,
                                                         uint32_t num_groups,
                                                         bool is_sc6,
                                                         uint8_t base_u8,
                                                         uint8_t* scratch_u8) {
    const uint8_t* p = base_ptr + static_cast<size_t>(row) * row_stride;
    if (!is_sc6) return p;
    sc6_unpack_scales(p, num_groups, base_u8, scratch_u8);
    return scratch_u8;
}

// Exact FP8-E4M3 -> FP32 table (used only for rare tail groups when num_groups % 8 != 0).
struct Fp8E4M3Lut {
    float v[256]{};
    Fp8E4M3Lut() {
        for (int i = 0; i < 256; ++i) {
            const int sign = (i >> 7) & 1;
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;
            } else {
                val = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            v[i] = sign ? -val : val;
        }
    }
};

inline const float* fp8_lut() {
    static const Fp8E4M3Lut lut;
    return lut.v;
}

// Stage 5A: Branchless 8-wide AVX2 UE4M3 -> FP32 scale decode (0 LUT loads, 100% bit-exact for all 128 UE4M3 codes!)
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_from_m128i(__m128i raw8) {
    const __m256i u = _mm256_and_si256(_mm256_cvtepu8_epi32(raw8), _mm256_set1_epi32(0x7F));
    const __m256i norm_bits = _mm256_add_epi32(_mm256_slli_epi32(u, 20), _mm256_set1_epi32(120 << 23));
    const __m256 norm = _mm256_castsi256_ps(norm_bits);
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(u), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), u);
    __m256 res = _mm256_blendv_ps(norm, sub, _mm256_castsi256_ps(is_sub));
    const __m256i is_nan = _mm256_cmpeq_epi32(u, _mm256_set1_epi32(127));
    return _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), res);
}

EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    return decode_ue4m3_x8_from_m128i(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

// Interleaved lane order [0, 4, 1, 5, 2, 6, 3, 7] matching zero-Port-5 dot8_*_interleaved!
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i inter = _mm_unpacklo_epi8(raw8, _mm_srli_si128(raw8, 4));
    return decode_ue4m3_x8_from_m128i(inter);
}

// Phase 12C: 16-wide F16C UE4M3 -> FP16 -> FP32 scale decode (2 rows at once, 256/256 bit-exact incl. subnormals & NaN!).
// Cuts per-row scale decode cost by ~45% on Skymont E-cores (+17% E-core DRAM throughput) & Lion Cove P-cores.
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                           const uint8_t* EXTENSA_RESTRICT p1,
                                                           __m256& out0,
                                                           __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0));
    const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i i1 = _mm_unpacklo_epi8(r1, _mm_srli_si128(r1, 4));
    const __m128i raw16 = _mm_unpacklo_epi64(i0, i1);
    const __m256i u16 = _mm256_and_si256(_mm256_cvtepu8_epi16(raw16), _mm256_set1_epi16(0x007F));
    __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(u16, 7), _mm256_set1_epi16(0x2000));
    const __m256i is_sub = _mm256_cmpgt_epi16(_mm256_set1_epi16(8), u16);
    const __m256i kSubHiLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i sub_h = _mm256_slli_epi16(_mm256_shuffle_epi8(kSubHiLut, u16), 8);
    h16 = _mm256_blendv_epi8(h16, sub_h, is_sub);
    h16 = _mm256_andnot_si256(_mm256_cmpeq_epi16(u16, _mm256_set1_epi16(127)), h16);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    out0 = decode_ue4m3_x8_interleaved_avx2(p0);
    out1 = decode_ue4m3_x8_interleaved_avx2(p1);
#endif
}

// Load-verified 100% bit-exact 3-instruction F16C UE4M3 -> FP32 scale decode for scale tensors
// verified to lie strictly in [0x08..0x7E] (99.987% of Qwen4-35B routed experts!).
// Skips 7 SIMD ops (and 0x7F, cmpgt, pshufb, slli, blendv, cmpeq, andnot) per 16 scales.
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                                const uint8_t* EXTENSA_RESTRICT p1,
                                                                __m256& out0,
                                                                __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0));
    const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i i1 = _mm_unpacklo_epi8(r1, _mm_srli_si128(r1, 4));
    const __m128i raw16 = _mm_unpacklo_epi64(i0, i1);
    const __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(raw16), 7),
                                         _mm256_set1_epi16(0x2000));
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    out0 = decode_ue4m3_x8_interleaved_avx2(p0);
    out1 = decode_ue4m3_x8_interleaved_avx2(p1);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i h8 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(i0), 7),
                                     _mm_set1_epi16(0x2000));
    return _mm256_cvtph_ps(h8);
#else
    return decode_ue4m3_x8_interleaved_avx2(p);
#endif
}

// Safe 6-byte (48-bit) load for 8 SC6 scales (zero overread even at exact end-of-buffer).
EXTENSA_FORCEINLINE __m128i load_sc6_6bytes(const uint8_t* EXTENSA_RESTRICT p) {
    uint32_t lo = 0;
    uint16_t hi = 0;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 2);
    const uint64_t w48 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return _mm_cvtsi64_si128(static_cast<long long>(w48));
}

// Bit-exact scalar SC6 scale load for arbitrary group index `g`.
EXTENSA_FORCEINLINE uint8_t load_sc6_scalar(const uint8_t* EXTENSA_RESTRICT s_row, uint32_t g, uint8_t base_u8) {
    const uint8_t* p = s_row + (g >> 2) * 3u;
    const uint32_t w24 = static_cast<uint32_t>(p[0])
                       | (static_cast<uint32_t>(p[1]) << 8)
                       | (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<uint8_t>(((w24 >> ((g & 3u) * 6u)) & 0x3Fu) + base_u8);
}

// Unpack 16 SC6 6-bit offsets (6 bytes per row -> 2 x 8 uint16_t lanes) directly into interleaved
// lane order [0, 4, 1, 5, 2, 6, 3, 7] per 128-bit lane in 3 SIMD ops (vpshufb + vpmullw + vpsrlw 10).
EXTENSA_FORCEINLINE __m256i unpack_sc6_x16_interleaved_v6(__m128i b6_0, __m128i b6_1) {
    const __m256i b6 = _mm256_inserti128_si256(_mm256_castsi128_si256(b6_0), b6_1, 1);
    const __m256i kShuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1,  3, 4,  0, 1,  3, 4,  1, 2,  4, 5,  2, -1,  5, -1));
    const __m256i kMult = _mm256_broadcastsi128_si256(_mm_setr_epi16(
        0x0400, 0x0400, 0x0010, 0x0010, 0x0040, 0x0040, 0x0100, 0x0100));
    const __m256i pairs = _mm256_shuffle_epi8(b6, kShuf);
    return _mm256_srli_epi16(_mm256_mullo_epi16(pairs, kMult), 10);
}

EXTENSA_FORCEINLINE __m128i unpack_sc6_x8_interleaved_v6(__m128i b6) {
    const __m128i kShuf = _mm_setr_epi8(
        0, 1,  3, 4,  0, 1,  3, 4,  1, 2,  4, 5,  2, -1,  5, -1);
    const __m128i kMult = _mm_setr_epi16(
        0x0400, 0x0400, 0x0010, 0x0010, 0x0040, 0x0040, 0x0100, 0x0100);
    const __m128i pairs = _mm_shuffle_epi8(b6, kShuf);
    return _mm_srli_epi16(_mm_mullo_epi16(pairs, kMult), 10);
}

EXTENSA_FORCEINLINE void decode_sc6_x16_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                         const uint8_t* EXTENSA_RESTRICT p1,
                                                         uint8_t base0,
                                                         uint8_t base1,
                                                         __m256& out0,
                                                         __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256i v6 = unpack_sc6_x16_interleaved_v6(load_sc6_6bytes(p0), load_sc6_6bytes(p1));
    const __m256i vbase = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(base0))),
        _mm_set1_epi16(static_cast<short>(base1)), 1);
    const __m256i u16 = _mm256_and_si256(_mm256_add_epi16(v6, vbase), _mm256_set1_epi16(0x007F));
    __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(u16, 7), _mm256_set1_epi16(0x2000));
    const __m256i is_sub = _mm256_cmpgt_epi16(_mm256_set1_epi16(8), u16);
    const __m256i kSubHiLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i sub_h = _mm256_slli_epi16(_mm256_shuffle_epi8(kSubHiLut, u16), 8);
    h16 = _mm256_blendv_epi8(h16, sub_h, is_sub);
    h16 = _mm256_andnot_si256(_mm256_cmpeq_epi16(u16, _mm256_set1_epi16(127)), h16);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    uint8_t u0[8], u1[8];
    sc6_unpack_scales(p0, 8u, base0, u0);
    sc6_unpack_scales(p1, 8u, base1, u1);
    out0 = decode_ue4m3_x8_interleaved_avx2(u0);
    out1 = decode_ue4m3_x8_interleaved_avx2(u1);
#endif
}

EXTENSA_FORCEINLINE void decode_sc6_x16_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                              const uint8_t* EXTENSA_RESTRICT p1,
                                                              uint8_t base0,
                                                              uint8_t base1,
                                                              __m256& out0,
                                                              __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256i v6 = unpack_sc6_x16_interleaved_v6(load_sc6_6bytes(p0), load_sc6_6bytes(p1));
    // Fuse base_u8 into FP16 exponent bias: ((v6 + base) << 7) + 0x2000 = (v6 << 7) + ((base << 7) + 0x2000)!
    const short bias0 = static_cast<short>((static_cast<uint16_t>(base0) << 7) + 0x2000u);
    const short bias1 = static_cast<short>((static_cast<uint16_t>(base1) << 7) + 0x2000u);
    const __m256i vbias = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi16(bias0)),
        _mm_set1_epi16(bias1), 1);
    const __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(v6, 7), vbias);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    decode_sc6_x16_interleaved_avx2(p0, p1, base0, base1, out0, out1);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_sc6_x8_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p, uint8_t base_u8) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i v6 = unpack_sc6_x8_interleaved_v6(load_sc6_6bytes(p));
    const __m128i u16 = _mm_and_si128(_mm_add_epi16(v6, _mm_set1_epi16(static_cast<short>(base_u8))), _mm_set1_epi16(0x007F));
    __m128i h8 = _mm_add_epi16(_mm_slli_epi16(u16, 7), _mm_set1_epi16(0x2000));
    const __m128i is_sub = _mm_cmpgt_epi16(_mm_set1_epi16(8), u16);
    const __m128i kSubHiLut = _mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i sub_h = _mm_slli_epi16(_mm_shuffle_epi8(kSubHiLut, u16), 8);
    h8 = _mm_blendv_epi8(h8, sub_h, is_sub);
    h8 = _mm_andnot_si128(_mm_cmpeq_epi16(u16, _mm_set1_epi16(127)), h8);
    return _mm256_cvtph_ps(h8);
#else
    uint8_t u0[8];
    sc6_unpack_scales(p, 8u, base_u8, u0);
    return decode_ue4m3_x8_interleaved_avx2(u0);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_sc6_x8_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p, uint8_t base_u8) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i v6 = unpack_sc6_x8_interleaved_v6(load_sc6_6bytes(p));
    const short bias = static_cast<short>((static_cast<uint16_t>(base_u8) << 7) + 0x2000u);
    const __m128i h8 = _mm_add_epi16(_mm_slli_epi16(v6, 7), _mm_set1_epi16(bias));
    return _mm256_cvtph_ps(h8);
#else
    return decode_sc6_x8_interleaved_avx2(p, base_u8);
#endif
}

template <bool FastScales, bool Sc6 = false>
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_t(const uint8_t* EXTENSA_RESTRICT s_row,
                                                         uint32_t g,
                                                         uint8_t base_u8 = 0u) {
    if constexpr (Sc6) {
        const uint8_t* p = s_row + (g >> 2) * 3u;
        if constexpr (FastScales) {
            return decode_sc6_x8_interleaved_fast_avx2(p, base_u8);
        } else {
            return decode_sc6_x8_interleaved_avx2(p, base_u8);
        }
    } else {
        (void) base_u8;
        if constexpr (FastScales) {
            return decode_ue4m3_x8_interleaved_fast_avx2(s_row + g);
        } else {
            return decode_ue4m3_x8_interleaved_avx2(s_row + g);
        }
    }
}

template <bool FastScales, bool Sc6 = false>
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_t(const uint8_t* EXTENSA_RESTRICT s0,
                                                        const uint8_t* EXTENSA_RESTRICT s1,
                                                        uint32_t g,
                                                        __m256& out0,
                                                        __m256& out1,
                                                        uint8_t base0 = 0u,
                                                        uint8_t base1 = 0u) {
    if constexpr (Sc6) {
        const uint32_t off = (g >> 2) * 3u;
        if constexpr (FastScales) {
            decode_sc6_x16_interleaved_fast_avx2(s0 + off, s1 + off, base0, base1, out0, out1);
        } else {
            decode_sc6_x16_interleaved_avx2(s0 + off, s1 + off, base0, base1, out0, out1);
        }
    } else {
        (void) base0;
        (void) base1;
        if constexpr (FastScales) {
            decode_ue4m3_x16_interleaved_fast_avx2(s0 + g, s1 + g, out0, out1);
        } else {
            decode_ue4m3_x16_interleaved_avx2(s0 + g, s1 + g, out0, out1);
        }
    }
}

#if EXTENSA_HAS_AVXVNNI_INTRIN
EXTENSA_FORCEINLINE __m256i dpbusd_vex_epi32(__m256i acc, __m256i u8, __m256i s8) {
    // Explicit VEX-encoded AVX-VNNI intrinsic (VPDPBUSD on YMM).
    // Never call _mm256_dpbusd_epi32 on MSVC under /arch:AVX2, as MSVC lowers it to EVEX (AVX-512).
    return _mm256_dpbusd_avx_epi32(acc, u8, s8);
}
#endif

// Phase 12C: Unified zero-Port-5 interleaved 8-group dot (AVX-VNNI AND pure AVX2!).
// Eliminates vphaddd (3 uops) + vpermq (cross-lane shuffle) in BOTH VNNI and non-VNNI builds,
// keeping Q8_16 quantization layout 100% invariant across compile-time and runtime VNNI dispatch.
template <bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
EXTENSA_FORCEINLINE __m256i dot8_v2_interleaved(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8_perm) {
    __m256i s0, s1;
#if EXTENSA_HAS_AVXVNNI_INTRIN
    if constexpr (UseVnni) {
        s0 = dpbusd_vex_epi32(_mm256_setzero_si256(), u0_ev, xe0);
        s0 = dpbusd_vex_epi32(s0, u0_od, xo0);
        s1 = dpbusd_vex_epi32(_mm256_setzero_si256(), u1_ev, xe1);
        s1 = dpbusd_vex_epi32(s1, u1_od, xo1);
    } else
#endif
    {
        const __m256i kOnes16 = _mm256_set1_epi16(1);
        s0 = _mm256_madd_epi16(
            _mm256_add_epi16(_mm256_maddubs_epi16(u0_ev, xe0), _mm256_maddubs_epi16(u0_od, xo0)), kOnes16);
        s1 = _mm256_madd_epi16(
            _mm256_add_epi16(_mm256_maddubs_epi16(u1_ev, xe1), _mm256_maddubs_epi16(u1_od, xo1)), kOnes16);
    }
    const __m256i p0 = _mm256_add_epi32(s0, _mm256_srli_epi64(s0, 32));
    const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi64(s1, 32), s1);
    const __m256i dots8 = _mm256_blend_epi32(p0, p1, 0xAA);
    return _mm256_sub_epi32(dots8, bias8_perm);
}

// Always-interleaved group slot for Phase 12C V2 (both AVX-VNNI and pure AVX2).
EXTENSA_FORCEINLINE uint32_t group_slot_interleaved(uint32_t g, uint32_t total_groups) {
    const uint32_t base = g & ~7u;
    if (base + 8u > total_groups) return g;
    return base | ((g & 3u) << 1) | ((g >> 2) & 1u);
}

// Stage 5A: Fast 8-wide AVX2 SiLU(x) = x / (1 + exp(-x)) using degree-5 minimax exp2f (max err < 1e-6, ~20x faster than libm!)
EXTENSA_FORCEINLINE __m256 fast_silu_x8_avx2(__m256 x) {
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    const __m256 clamped = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), neg_x));
    const __m256 t = _mm256_mul_ps(clamped, _mm256_set1_ps(1.4426950408889634f));  // log2(e)
    const __m256 k_f = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, k_f);  // in [-0.5, 0.5]
    // Minimax polynomial for 2^f on [-0.5, 0.5]
    __m256 p = _mm256_set1_ps(1.89428209e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.61812911e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.55041087e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40226507e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93147181e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    const __m256 exp_neg_x = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), exp_neg_x));
}

inline float apply_gated_swiglu_scalar(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + std::exp(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (std::tanh(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (std::tanh(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

// Storage slot for the unified zero-Port-5 interleaved [0,4,1,5,2,6,3,7] lane order:
// quantizers store bias12/scales at this slot so every hot dot loop drops BOTH
// vphaddd and _mm256_permutevar8x32_* across both AVX-VNNI and pure AVX2 paths.
static inline uint32_t avx2_group_slot(uint32_t g, uint32_t total_groups) {
    return group_slot_interleaved(g, total_groups);
}

// Inline single-group (16-element) q8_16 quantization: used both for x_batch and fused inline inside Stage 58!
EXTENSA_FORCEINLINE void quantize_one_group_q8_16(const float* EXTENSA_RESTRICT xg,
                                                                    int8_t* EXTENSA_RESTRICT q_even,
                                                                    int8_t* EXTENSA_RESTRICT q_odd,
                                                                    int32_t& bias12_out,
                                                                    float& scale_out) {
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    const __m256 v0 = _mm256_loadu_ps(xg);
    const __m256 v1 = _mm256_loadu_ps(xg + 8u);
    const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
    const float amax = _mm_cvtss_f32(a128);
    const bool nz = (amax > 1e-30f);
    const float sc = nz ? (amax / 127.0f) : 0.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    scale_out = sc * 0.5f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
    const __m256i sum8 = _mm256_add_epi32(i0, i1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    bias12_out = _mm_cvtsi128_si32(s4) * 12;

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i packed = _mm_packs_epi16(p0, p1);
    const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even), split);
    _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd), _mm_castsi128_ps(split));
}

EXTENSA_FORCEINLINE void quantize_one_group_bf16_q8_16(const uint16_t* EXTENSA_RESTRICT xb,
                                                       int8_t* EXTENSA_RESTRICT q_even,
                                                       int8_t* EXTENSA_RESTRICT q_odd,
                                                       int32_t& bias12_out,
                                                       float& scale_out) {
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 8u));
    const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
    const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
    const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
    const float amax = _mm_cvtss_f32(a128);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    scale_out = sc * 0.5f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
    const __m256i sum8 = _mm256_add_epi32(i0, i1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    bias12_out = _mm_cvtsi128_si32(s4) * 12;

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i packed = _mm_packs_epi16(p0, p1);
    const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even), split);
    _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd), _mm_castsi128_ps(split));
}

using ::extensa::ops::detail::f32_to_f16_scalar_rn;

EXTENSA_FORCEINLINE void store_f32_to_f16_slice(const float* EXTENSA_RESTRICT src,
                                                uint16_t* EXTENSA_RESTRICT dst,
                                                uint32_t n) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256 kLo = _mm256_set1_ps(-65504.0f);
    const __m256 kHi = _mm256_set1_ps(65504.0f);
    uint32_t i = 0u;
    for (; i + 7u < n; i += 8u) {
        const __m256 v = _mm256_min_ps(kHi, _mm256_max_ps(kLo, _mm256_loadu_ps(src + i)));
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_f16_scalar_rn(src[i]);
#else
    for (uint32_t i = 0u; i < n; ++i) dst[i] = f32_to_f16_scalar_rn(src[i]);
#endif
}

[[maybe_unused]] void quantize_split_q8_16(const float* EXTENSA_RESTRICT x,
                          uint32_t n,
                          int8_t* EXTENSA_RESTRICT q_even,
                          int8_t* EXTENSA_RESTRICT q_odd,
                          int32_t* EXTENSA_RESTRICT bias12,
                          float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = avx2_group_slot(g, ng);
        quantize_one_group_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

EXTENSA_FORCEINLINE float hsum_m128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

EXTENSA_FORCEINLINE float hsum_m256(__m256 v) {
    return hsum_m128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

// 4-way vectorized horizontal sum of 4 __m256 accumulators -> __m128 {hsum(a0), hsum(a1), hsum(a2), hsum(a3)}.
EXTENSA_FORCEINLINE __m128 hsum4_m256(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 s01 = _mm256_hadd_ps(a0, a1);
    const __m256 s23 = _mm256_hadd_ps(a2, a3);
    const __m256 s = _mm256_hadd_ps(s01, s23);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

[[maybe_unused]] void quantize_split_bf16_q8_16_interleaved(const uint16_t* EXTENSA_RESTRICT x,
                                           uint32_t n,
                                           int8_t* EXTENSA_RESTRICT q_even,
                                           int8_t* EXTENSA_RESTRICT q_odd,
                                           int32_t* EXTENSA_RESTRICT bias12,
                                           float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = group_slot_interleaved(g, ng);
        quantize_one_group_bf16_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

[[maybe_unused]] void quantize_split_q8_16_interleaved(const float* EXTENSA_RESTRICT x,
                                      uint32_t n,
                                      int8_t* EXTENSA_RESTRICT q_even,
                                      int8_t* EXTENSA_RESTRICT q_odd,
                                      int32_t* EXTENSA_RESTRICT bias12,
                                      float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = group_slot_interleaved(g, ng);
        quantize_one_group_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

// Phase 12C V2 1-Row interleaved dot (handles arbitrary num_groups and linear tail when num_groups % 8 != 0)
template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline float nvfp4_row_dot_v2_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                   const uint8_t* EXTENSA_RESTRICT w_scales,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   uint8_t base_u8 = 0u,
                                   uint32_t scale_g_off = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 acc8 = _mm256_setzero_ps();
    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F));
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_interleaved_t<FastScales, Sc6>(w_scales, scale_g_off + g, base_u8);
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
        acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc8);
    }
    float total = hsum_m256(acc8);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    const float* f8 = fp8_lut();
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        const uint8_t sc_byte = Sc6 ? load_sc6_scalar(w_scales, scale_g_off + g, base_u8) : w_scales[scale_g_off + g];
        total += static_cast<float>(dot) * (f8[sc_byte] * x_scales[g]);
    }
    return total;
}

// Phase 12C V2 4-Row ILP dot: 16-wide F16C scale decode + zero-Port-5 interleaved dot + software prefetch + hsum4!
template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_row_dot4_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                   const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                   const uint8_t* EXTENSA_RESTRICT w2, const uint8_t* EXTENSA_RESTRICT s2,
                                   const uint8_t* EXTENSA_RESTRICT w3, const uint8_t* EXTENSA_RESTRICT s3,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   float out[4],
                                   uint8_t base0 = 0u,
                                   uint8_t base1 = 0u,
                                   uint8_t base2 = 0u,
                                   uint8_t base3 = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);

        __m256 wsc0, wsc1, wsc2, wsc3;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, wsc0, wsc1, base0, base1);
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, wsc2, wsc3, base2, base3);

#define DOT8_V2_STEP(W, WSC, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps((WSC), xsc), (ACC)); \
    } while (0)
        DOT8_V2_STEP(w0, wsc0, a0);
        DOT8_V2_STEP(w1, wsc1, a1);
        DOT8_V2_STEP(w2, wsc2, a2);
        DOT8_V2_STEP(w3, wsc3, a3);
#undef DOT8_V2_STEP
    }
    _mm_storeu_ps(out, hsum4_m256(a0, a1, a2, a3));
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        out[0] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w0 + g * 8u, s0, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base0, g);
        out[1] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w1 + g * 8u, s1, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base1, g);
        out[2] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w2 + g * 8u, s2, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base2, g);
        out[3] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w3 + g * 8u, s3, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base3, g);
    }
}

// Phase 12C V2 2-Row x K-Token microkernel (K in {1,2,3,4}) with 16-wide F16C scale decode + interleaved dot!
template <uint32_t K, bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_row_dot2_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                     const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                     const int8_t* EXTENSA_RESTRICT x_even_base,
                                     const int8_t* EXTENSA_RESTRICT x_odd_base,
                                     const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                     const float* EXTENSA_RESTRICT x_scales_base,
                                     const uint32_t* EXTENSA_RESTRICT tok_ids,
                                     uint32_t num_groups,
                                     float* EXTENSA_RESTRICT out0,
                                     float* EXTENSA_RESTRICT out1,
                                     uint8_t base0 = 0u,
                                     uint8_t base1 = 0u) {
    static_assert(K >= 1u && K <= 4u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        __m256 wsc0, wsc1;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, wsc0, wsc1, base0, base1);

        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }

        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u + 32u));
        const __m256i u1a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F));
        const __m256i u1a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F));
        const __m256i u1b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F));
        const __m256i u1b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w0 + g * 8u, s0, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base0, g);
            out1[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w1 + g * 8u, s1, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base1, g);
        }
    }
}

// Wave 1 1-Pass 1-Row x K-Token (K in {5,6,7,8}) V2 microkernel.
template <uint32_t K, bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_row_dot1_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0,
                                     const uint8_t* EXTENSA_RESTRICT s0,
                                     const int8_t* EXTENSA_RESTRICT x_even_base,
                                     const int8_t* EXTENSA_RESTRICT x_odd_base,
                                     const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                     const float* EXTENSA_RESTRICT x_scales_base,
                                     const uint32_t* EXTENSA_RESTRICT tok_ids,
                                     uint32_t num_groups,
                                     float* EXTENSA_RESTRICT out0,
                                     uint8_t base0 = 0u) {
    static_assert(K >= 5u && K <= 8u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        const __m256 wsc0 = decode_ue4m3_x8_interleaved_t<FastScales, Sc6>(s0, g, base0);
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(w0 + g * 8u, s0, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base0, g);
        }
    }
}

template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_row_dot2_multi_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                         const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                         const int8_t* EXTENSA_RESTRICT x_even_base,
                                         const int8_t* EXTENSA_RESTRICT x_odd_base,
                                         const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                         const float* EXTENSA_RESTRICT x_scales_base,
                                         const uint32_t* EXTENSA_RESTRICT tok_ids,
                                         uint32_t cnt,
                                         uint32_t num_groups,
                                         float* EXTENSA_RESTRICT out0,
                                         float* EXTENSA_RESTRICT out1,
                                         uint8_t base0 = 0u,
                                         uint8_t base1 = 0u) {
    uint32_t k = 0;
    if (cnt >= 5u) {
        while (k + 8u <= cnt) {
            nvfp4_row_dot1_k_v2_avx2<8u, FastScales, Sc6, UseVnni>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<8u, FastScales, Sc6, UseVnni>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            k += 8u;
        }
        const uint32_t rem = cnt - k;
        if (rem == 7u) {
            nvfp4_row_dot1_k_v2_avx2<7u, FastScales, Sc6, UseVnni>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<7u, FastScales, Sc6, UseVnni>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
        if (rem == 6u) {
            nvfp4_row_dot1_k_v2_avx2<6u, FastScales, Sc6, UseVnni>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<6u, FastScales, Sc6, UseVnni>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
        if (rem == 5u) {
            nvfp4_row_dot1_k_v2_avx2<5u, FastScales, Sc6, UseVnni>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<5u, FastScales, Sc6, UseVnni>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
    }
    while (k + 4u <= cnt) {
        nvfp4_row_dot2_k_v2_avx2<4u, FastScales, Sc6, UseVnni>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_row_dot2_k_v2_avx2<3u, FastScales, Sc6, UseVnni>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 2u) {
        nvfp4_row_dot2_k_v2_avx2<2u, FastScales, Sc6, UseVnni>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 1u) {
        nvfp4_row_dot2_k_v2_avx2<1u, FastScales, Sc6, UseVnni>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    }
}

// Wave 3A-4 staged Stage 6 down_proj row prefetch (EXTENSA_CPU_DOWN_PF16=1, default on; 0 restores the legacy
// 4..8-row L1-only prefetch). Each `step`-row iteration issues an L2 (_MM_HINT_T1) far prefetch for rows
// [row+12, row+12+step) and an L1 (_MM_HINT_T0) near prefetch for rows [row+4, row+4+step), covering every 64B
// line of the row data and its scale bytes. Windows are clamped to r1: no row at or past r1 is ever touched.
inline constexpr uint32_t kDownPfNearRows = 4u;
inline constexpr uint32_t kDownPfFarRows = 12u;

template <bool Far>
inline void prefetch_down_span(const uint8_t* begin, const uint8_t* end) {
    const uintptr_t e = reinterpret_cast<uintptr_t>(end);
    for (uintptr_t a = reinterpret_cast<uintptr_t>(begin) & ~static_cast<uintptr_t>(63u); a < e; a += 64u) {
        if constexpr (Far) {
            _mm_prefetch(reinterpret_cast<const char*>(a), _MM_HINT_T1);
        } else {
            _mm_prefetch(reinterpret_cast<const char*>(a), _MM_HINT_T0);
        }
    }
}

template <bool Far>
inline void prefetch_down_rows(const uint8_t* d_base, const uint8_t* s_base, uint32_t lo, uint32_t hi,
                               uint32_t r1, uint32_t row_bytes, uint32_t sc_stride) {
    hi = std::min(hi, r1);
    if (lo >= hi) return;
    prefetch_down_span<Far>(d_base + static_cast<size_t>(lo) * row_bytes, d_base + static_cast<size_t>(hi) * row_bytes);
    prefetch_down_span<Far>(s_base + static_cast<size_t>(lo) * sc_stride, s_base + static_cast<size_t>(hi) * sc_stride);
}

// Range entry: warm rows [r0+4, r0+12) into L2 so the first far stride (+12) is not the only lookahead.
inline void prefetch_down_prologue(const uint8_t* d_base, const uint8_t* s_base, uint32_t r0, uint32_t r1,
                                   uint32_t row_bytes, uint32_t sc_stride) {
    prefetch_down_rows<true>(d_base, s_base, r0 + kDownPfNearRows, r0 + kDownPfFarRows, r1, row_bytes, sc_stride);
}

inline void prefetch_down_staged(const uint8_t* d_base, const uint8_t* s_base, uint32_t row, uint32_t step,
                                 uint32_t r1, uint32_t row_bytes, uint32_t sc_stride) {
    prefetch_down_rows<true>(d_base, s_base, row + kDownPfFarRows, row + kDownPfFarRows + step, r1, row_bytes,
                             sc_stride);
    prefetch_down_rows<false>(d_base, s_base, row + kDownPfNearRows, row + kDownPfNearRows + step, r1, row_bytes,
                              sc_stride);
}

// Phase 12C specialized Stage 6 down_proj for inter_size == 512 (ng == 32, 256B/row, 4 rows = 1 KB contiguous):
// Hoists constants across [r0, r1), fully unrolls g = 0,8,16,24, prefetches 8 rows ahead (16-row staged L2/L1
// lookahead when pf16), uses hsum4 + FMADD!
template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void down_range_cnt1_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie,
                                    const int8_t* EXTENSA_RESTRICT io,
                                    const int32_t* EXTENSA_RESTRICT ib,
                                    const float* EXTENSA_RESTRICT is,
                                    float* EXTENSA_RESTRICT dst,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float w,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u,
                                    bool pf16 = false) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const __m128 vw = _mm_set1_ps(w);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    if (pf16) prefetch_down_prologue(d_base, s_base, r0, r1, kRowBytes, kScStride);
    for (; row + 3u < r1; row += 4u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* w2 = w1 + kRowBytes;
        const uint8_t* w3 = w2 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        const uint8_t* s2 = s1 + kScStride;
        const uint8_t* s3 = s2 + kScStride;
        if (pf16) {
            prefetch_down_staged(d_base, s_base, row, 4u, r1, kRowBytes, kScStride);
        } else if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 384u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 640u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 768u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 896u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride + 64u), _MM_HINT_T0);
        }
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(),
               a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib + g));
            const __m256 xsc = _mm256_loadu_ps(is + g);
            __m256 ws0, ws1, ws2, ws3;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, ws2, ws3, base_u8, base_u8);
#define DOWN1_STEP(W, WS, A) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b8); \
            (A) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps((WS), xsc), (A)); \
        } while (0)
            DOWN1_STEP(w0, ws0, a0);
            DOWN1_STEP(w1, ws1, a1);
            DOWN1_STEP(w2, ws2, a2);
            DOWN1_STEP(w3, ws3, a3);
#undef DOWN1_STEP
        }
        const uint32_t dr = row - out_row_off;
        const __m128 sums = hsum4_m256(a0, a1, a2, a3);
        _mm_storeu_ps(dst + dr, _mm_fmadd_ps(sums, vw, _mm_loadu_ps(dst + dr)));
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        dst[row - out_row_off] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie, io, ib, is, kNg, base_u8) * w;
    }
}

// Phase 12C specialized Stage 6 down_proj for cnt == 2, inter_size == 512 (4 rows x 2 tokens = 8 YMM accs, zero spills!).
template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void down_range_cnt2_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie0,
                                    const int8_t* EXTENSA_RESTRICT io0,
                                    const int32_t* EXTENSA_RESTRICT ib0,
                                    const float* EXTENSA_RESTRICT is0,
                                    const int8_t* EXTENSA_RESTRICT ie1,
                                    const int8_t* EXTENSA_RESTRICT io1,
                                    const int32_t* EXTENSA_RESTRICT ib1,
                                    const float* EXTENSA_RESTRICT is1,
                                    float* EXTENSA_RESTRICT dst0,
                                    float* EXTENSA_RESTRICT dst1,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float wt0,
                                    float wt1,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u,
                                    bool pf16 = false) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const __m128 vw0 = _mm_set1_ps(wt0);
    const __m128 vw1 = _mm_set1_ps(wt1);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    if (pf16) prefetch_down_prologue(d_base, s_base, r0, r1, kRowBytes, kScStride);
    for (; row + 3u < r1; row += 4u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* w2 = w1 + kRowBytes;
        const uint8_t* w3 = w2 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        const uint8_t* s2 = s1 + kScStride;
        const uint8_t* s3 = s2 + kScStride;
        if (pf16) {
            prefetch_down_staged(d_base, s_base, row, 4u, r1, kRowBytes, kScStride);
        } else if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 768u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
        }
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            __m256 ws0, ws1, ws2, ws3;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, ws2, ws3, base_u8, base_u8);
#define DOWN2_STEP(W, WS, A0, A1) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u + 32u)); \
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib0 + g)); \
                const __m256 xs0 = _mm256_loadu_ps(is0 + g); \
                const __m256i d0 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b0); \
                (A0) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps((WS), xs0), (A0)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u + 32u)); \
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib1 + g)); \
                const __m256 xs1 = _mm256_loadu_ps(is1 + g); \
                const __m256i d1 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b1); \
                (A1) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps((WS), xs1), (A1)); \
            } \
        } while (0)
            DOWN2_STEP(w0, ws0, a00, a10);
            DOWN2_STEP(w1, ws1, a01, a11);
            DOWN2_STEP(w2, ws2, a02, a12);
            DOWN2_STEP(w3, ws3, a03, a13);
#undef DOWN2_STEP
        }
        const uint32_t dr = row - out_row_off;
        _mm_storeu_ps(dst0 + dr, _mm_fmadd_ps(hsum4_m256(a00, a01, a02, a03), vw0, _mm_loadu_ps(dst0 + dr)));
        _mm_storeu_ps(dst1 + dr, _mm_fmadd_ps(hsum4_m256(a10, a11, a12, a13), vw1, _mm_loadu_ps(dst1 + dr)));
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint32_t dr = row - out_row_off;
        dst0[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie0, io0, ib0, is0, kNg, base_u8) * wt0;
        dst1[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie1, io1, ib1, is1, kNg, base_u8) * wt1;
    }
}

// Specialized Stage 6 down_proj for cnt == 3, inter_size == 512 (heaviest CPU verify multiplicity when
// decode_pcie_min_cnt_ == 4!): 2 rows x 3 tokens = 6 YMM accumulators (zero spills!), unrolled ng==32,
// 16-wide F16C scale decode, 8-row software prefetch, vectorized hsum4 + scalar-safe aliased accum!
template <bool FastScales = false, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void down_range_cnt3_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie0,
                                    const int8_t* EXTENSA_RESTRICT io0,
                                    const int32_t* EXTENSA_RESTRICT ib0,
                                    const float* EXTENSA_RESTRICT is0,
                                    const int8_t* EXTENSA_RESTRICT ie1,
                                    const int8_t* EXTENSA_RESTRICT io1,
                                    const int32_t* EXTENSA_RESTRICT ib1,
                                    const float* EXTENSA_RESTRICT is1,
                                    const int8_t* EXTENSA_RESTRICT ie2,
                                    const int8_t* EXTENSA_RESTRICT io2,
                                    const int32_t* EXTENSA_RESTRICT ib2,
                                    const float* EXTENSA_RESTRICT is2,
                                    float* EXTENSA_RESTRICT dst0,
                                    float* EXTENSA_RESTRICT dst1,
                                    float* EXTENSA_RESTRICT dst2,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float wt0,
                                    float wt1,
                                    float wt2,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u,
                                    bool pf16 = false) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    if (pf16) prefetch_down_prologue(d_base, s_base, r0, r1, kRowBytes, kScStride);
    for (; row + 1u < r1; row += 2u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        if (pf16) {
            prefetch_down_staged(d_base, s_base, row, 2u, r1, kRowBytes, kScStride);
        } else if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 384u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
        }
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps(), a20 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            __m256 ws0, ws1;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
#define DOWN3_STEP(W, WS, A0, A1, A2) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u + 32u)); \
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib0 + g)); \
                const __m256 xs0 = _mm256_loadu_ps(is0 + g); \
                const __m256i d0 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b0); \
                (A0) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps((WS), xs0), (A0)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u + 32u)); \
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib1 + g)); \
                const __m256 xs1 = _mm256_loadu_ps(is1 + g); \
                const __m256i d1 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b1); \
                (A1) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps((WS), xs1), (A1)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie2 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io2 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie2 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io2 + g * 8u + 32u)); \
                const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib2 + g)); \
                const __m256 xs2 = _mm256_loadu_ps(is2 + g); \
                const __m256i d2 = dot8_v2_interleaved<UseVnni>(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b2); \
                (A2) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_mul_ps((WS), xs2), (A2)); \
            } \
        } while (0)
            DOWN3_STEP(w0, ws0, a00, a10, a20);
            DOWN3_STEP(w1, ws1, a01, a11, a21);
#undef DOWN3_STEP
        }
        const uint32_t dr = row - out_row_off;
        dst0[dr] += hsum_m256(a00) * wt0;
        dst0[dr + 1u] += hsum_m256(a01) * wt0;
        dst1[dr] += hsum_m256(a10) * wt1;
        dst1[dr + 1u] += hsum_m256(a11) * wt1;
        dst2[dr] += hsum_m256(a20) * wt2;
        dst2[dr + 1u] += hsum_m256(a21) * wt2;
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint32_t dr = row - out_row_off;
        dst0[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie0, io0, ib0, is0, kNg, base_u8) * wt0;
        dst1[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie1, io1, ib1, is1, kNg, base_u8) * wt1;
        dst2[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6, UseVnni>(d0, s0, ie2, io2, ib2, is2, kNg, base_u8) * wt2;
    }
}

// 1-Row 8-group 256-bit AVX-VNNI / AVX2 dot product (with clean tail for num_groups % 8 != 0)
template <bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline float nvfp4_row_dot_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                const uint8_t* EXTENSA_RESTRICT w_scales,
                                const int8_t* EXTENSA_RESTRICT x_even,
                                const int8_t* EXTENSA_RESTRICT x_odd,
                                const int32_t* EXTENSA_RESTRICT x_bias12,
                                const float* EXTENSA_RESTRICT x_scales,
                                uint32_t num_groups) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 acc8 = _mm256_setzero_ps();
    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F));
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_interleaved_avx2(w_scales + g);
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
        acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc8);
    }
    float total = hsum_m256(acc8);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    const float* f8 = fp8_lut();
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        total += static_cast<float>(dot) * (f8[w_scales[g]] * x_scales[g]);
    }
    return total;
}

// Stage 5A: Templated Zero-Spill 2-Row x K-Token (K in {1,2,3,4}) 8-group 256-bit AVX-VNNI / AVX2 microkernel!
// Holds all 2*K <= 8 YMM accumulators strictly in registers (zero stack spills!), unpacks weights ONCE per K tokens!
template <uint32_t K, bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_row_dot2_k_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                  const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                  const int8_t* EXTENSA_RESTRICT x_even_base,
                                  const int8_t* EXTENSA_RESTRICT x_odd_base,
                                  const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                  const float* EXTENSA_RESTRICT x_scales_base,
                                  const uint32_t* EXTENSA_RESTRICT tok_ids,
                                  uint32_t num_groups,
                                  float* EXTENSA_RESTRICT out0,
                                  float* EXTENSA_RESTRICT out1) {
    static_assert(K >= 1u && K <= 4u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        // Unpack row 0 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
        const __m256 wsc0 = decode_ue4m3_x8_interleaved_avx2(s0 + g);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }

        // Unpack row 1 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens (x hot in L1!)
        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u + 32u));
        const __m256i u1a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F));
        const __m256i u1a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F));
        const __m256i u1b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F));
        const __m256i u1b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F));
        const __m256 wsc1 = decode_ue4m3_x8_interleaved_avx2(s1 + g);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_avx2<UseVnni>(w0 + g * 8u, s0 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
            out1[k] += nvfp4_row_dot_avx2<UseVnni>(w1 + g * 8u, s1 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
        }
    }
}

// Stage 57 V2 pre-unpack (2 rows at once with 16-wide F16C / fast scale decode + zero-Port-5 interleaved dot!)
template <bool FastScales = false, bool Sc6 = false>
inline void unpack_nvfp4_row2_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0_data,
                                      const uint8_t* EXTENSA_RESTRICT w0_scales,
                                      const uint8_t* EXTENSA_RESTRICT w1_data,
                                      const uint8_t* EXTENSA_RESTRICT w1_scales,
                                      uint32_t num_groups,
                                      uint8_t* EXTENSA_RESTRICT u0_ev,
                                      uint8_t* EXTENSA_RESTRICT u0_od,
                                      float* EXTENSA_RESTRICT wsc0,
                                      uint8_t* EXTENSA_RESTRICT u1_ev,
                                      uint8_t* EXTENSA_RESTRICT u1_od,
                                      float* EXTENSA_RESTRICT wsc1,
                                      uint8_t base0 = 0u,
                                      uint8_t base1 = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    for (uint32_t g = 0; g + 7u < num_groups; g += 8u) {
        __m256 ws0, ws1;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(w0_scales, w1_scales, g, ws0, ws1, base0, base1);
        _mm256_store_ps(wsc0 + g, ws0);
        _mm256_store_ps(wsc1 + g, ws1);

        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_data + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_data + g * 8u + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_ev + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_od + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_ev + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_od + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F)));

        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_data + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_data + g * 8u + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_ev + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_od + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_ev + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_od + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F)));
    }
}

template <uint32_t K, bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_preunpacked_dot2_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                             const uint8_t* EXTENSA_RESTRICT u0_od,
                                             const float* EXTENSA_RESTRICT wsc0,
                                             const uint8_t* EXTENSA_RESTRICT u1_ev,
                                             const uint8_t* EXTENSA_RESTRICT u1_od,
                                             const float* EXTENSA_RESTRICT wsc1,
                                             const uint8_t* EXTENSA_RESTRICT w0_raw,
                                             const uint8_t* EXTENSA_RESTRICT s0_raw,
                                             const uint8_t* EXTENSA_RESTRICT w1_raw,
                                             const uint8_t* EXTENSA_RESTRICT s1_raw,
                                             const int8_t* EXTENSA_RESTRICT x_even_base,
                                             const int8_t* EXTENSA_RESTRICT x_odd_base,
                                             const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                             const float* EXTENSA_RESTRICT x_scales_base,
                                             const uint32_t* EXTENSA_RESTRICT tok_ids,
                                             uint32_t num_groups,
                                             float* EXTENSA_RESTRICT out0,
                                             float* EXTENSA_RESTRICT out1,
                                             uint8_t base0 = 0u,
                                             uint8_t base1 = 0u) {
    static_assert(K >= 1u && K <= 4u);
    const uint32_t x_stride_b = num_groups * 8u;
    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i u0a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u));
        const __m256i u0a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u));
        const __m256i u0b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u + 32u));
        const __m256i u0b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u + 32u));
        const __m256 ws0 = _mm256_load_ps(wsc0 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws0, xsc), a0[k]);
        }

        const __m256i u1a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u));
        const __m256i u1a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u));
        const __m256i u1b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u + 32u));
        const __m256i u1b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u + 32u));
        const __m256 ws1 = _mm256_load_ps(wsc1 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved<UseVnni>(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws1, xsc), a1[k]);
        }
    }
    if constexpr (K == 4u) {
        _mm_storeu_ps(out0, hsum4_m256(a0[0], a0[1], a0[2], a0[3]));
        _mm_storeu_ps(out1, hsum4_m256(a1[0], a1[1], a1[2], a1[3]));
    } else {
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] = hsum_m256(a0[k]);
            out1[k] = hsum_m256(a1[k]);
        }
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<false, Sc6, UseVnni>(w0_raw + g * 8u, s0_raw, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                         xb_p[k] + g, xs_p[k] + g, rem, base0, g);
            out1[k] += nvfp4_row_dot_v2_avx2<false, Sc6, UseVnni>(w1_raw + g * 8u, s1_raw, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                         xb_p[k] + g, xs_p[k] + g, rem, base1, g);
        }
    }
}

template <bool Sc6 = false,
          bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_preunpacked_dot2_multi_v2_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                                 const uint8_t* EXTENSA_RESTRICT u0_od,
                                                 const float* EXTENSA_RESTRICT wsc0,
                                                 const uint8_t* EXTENSA_RESTRICT u1_ev,
                                                 const uint8_t* EXTENSA_RESTRICT u1_od,
                                                 const float* EXTENSA_RESTRICT wsc1,
                                                 const uint8_t* EXTENSA_RESTRICT w0_raw,
                                                 const uint8_t* EXTENSA_RESTRICT s0_raw,
                                                 const uint8_t* EXTENSA_RESTRICT w1_raw,
                                                 const uint8_t* EXTENSA_RESTRICT s1_raw,
                                                 const int8_t* EXTENSA_RESTRICT x_even_base,
                                                 const int8_t* EXTENSA_RESTRICT x_odd_base,
                                                 const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                                 const float* EXTENSA_RESTRICT x_scales_base,
                                                 const uint32_t* EXTENSA_RESTRICT tok_ids,
                                                 uint32_t cnt,
                                                 uint32_t num_groups,
                                                 float* EXTENSA_RESTRICT out0,
                                                 float* EXTENSA_RESTRICT out1,
                                                 uint8_t base0 = 0u,
                                                 uint8_t base1 = 0u) {
    uint32_t k = 0;
    while (k + 4u <= cnt) {
        nvfp4_preunpacked_dot2_k_v2_avx2<4u, Sc6, UseVnni>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<3u, Sc6, UseVnni>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 2u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<2u, Sc6, UseVnni>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 1u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<1u, Sc6, UseVnni>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    }
}

// Fused Gate + Up 8-group 256-bit AVX-VNNI / AVX2 dot (1 token, loads x ONCE for gate + up!)
template <bool UseVnni = (EXTENSA_HAS_AVXVNNI_INTRIN != 0 && EXTENSA_AVXVNNI_RUNTIME_DISPATCH == 0)>
inline void nvfp4_gate_up_dot_avx2(const uint8_t* EXTENSA_RESTRICT g_data,
                                   const uint8_t* EXTENSA_RESTRICT g_scales,
                                   const uint8_t* EXTENSA_RESTRICT u_data,
                                   const uint8_t* EXTENSA_RESTRICT u_scales,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   float& out_g,
                                   float& out_u) {
    const uint32_t tok0 = 0u;
    nvfp4_row_dot2_k_avx2<1u, UseVnni>(g_data, g_scales, u_data, u_scales,
                              x_even, x_odd, x_bias12, x_scales,
                              &tok0, num_groups, &out_g, &out_u);
}

}  // namespace
}  // namespace extensa::ops
