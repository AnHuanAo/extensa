#pragma once

// Blackwell L2 cache-policy hints (evict_first / evict_normal / evict_last) and
// non-writeback L2 cacheline invalidation (discard.global.L2).
//
// Ported from qwengine 2.0 (Apache 2.0) and guarded cleanly for Extensa's multi-arch
// target matrix (sm_61 / sm_75 / sm_86 / sm_89 / sm_120a):
//   - PTX L2 cache hints & discard.global.L2 require sm_120a+ and CUDA >= 13.4
//     (CUDA 13.1 ptxas left hint operands uninitialized on some fills).
//   - On older architectures (sm_61/75/86/89) or older CUDA toolkits, every helper
//     compiles to a clean, warning-free fallback / no-op.

#include <cuda_runtime.h>

#include <cstdint>

#ifndef EXTENSA_L2_HINTS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(CUDART_VERSION) && CUDART_VERSION >= 13040
#define EXTENSA_L2_HINTS 1
#else
#define EXTENSA_L2_HINTS 0
#endif
#endif

namespace extensa::ops::l2 {

enum class Evict { none, first, normal, last };

template <Evict E>
inline constexpr bool hinted = (EXTENSA_L2_HINTS != 0) && (E != Evict::none);

// Construct a 64-bit L2 eviction policy descriptor once per thread.
template <Evict E>
__device__ __forceinline__ uint64_t policy() {
    unsigned long long p = 0ull;
    if constexpr (hinted<E>) {
        if constexpr (E == Evict::first) {
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
        } else if constexpr (E == Evict::last) {
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
        } else {
            asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
        }
    }
    return static_cast<uint64_t>(p);
}

// 16-byte non-coherent streaming load bypassing L1 allocation (with optional L2 eviction hint).
template <Evict E>
__device__ __forceinline__ uint4 ld_stream(const void* p, uint64_t pol) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
    } else {
        (void) pol;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p));
    }
#else
    (void) pol;
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

template <Evict E>
__device__ __forceinline__ uint2 ld_stream_u2(const void* p, uint64_t pol) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
    } else {
        (void) pol;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(p));
    }
#else
    (void) pol;
    r = __ldg(reinterpret_cast<const uint2*>(p));
#endif
    return r;
}

template <Evict E>
__device__ __forceinline__ uint32_t ld_stream_u32(const void* p, uint64_t pol) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                     : "=r"(r)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
    } else {
        (void) pol;
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                     : "=r"(r)
                     : "l"(p));
    }
#else
    (void) pol;
    r = __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
    return r;
}

// 16-byte asynchronous global -> shared copy (bypassing L1) with optional L2 eviction policy.
template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    if constexpr (hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :
                     : "r"(dst), "l"(gmem), "l"(static_cast<unsigned long long>(pol))
                     : "memory");
    } else {
        (void) pol;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :
                     : "r"(dst), "l"(gmem)
                     : "memory");
    }
#else
    (void) smem;
    (void) gmem;
    (void) pol;
#endif
}

// 16-byte asynchronous global -> shared copy with zero-fill predicate `src_bytes` (0 or 16) + L2 hint.
template <Evict E>
__device__ __forceinline__ void cp_async16_z(void* smem, const void* gmem, int src_bytes, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    if constexpr (hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                     :
                     : "r"(dst), "l"(gmem), "r"(src_bytes), "l"(static_cast<unsigned long long>(pol))
                     : "memory");
    } else {
        (void) pol;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :
                     : "r"(dst), "l"(gmem), "r"(src_bytes)
                     : "memory");
    }
#else
    (void) smem;
    (void) gmem;
    (void) src_bytes;
    (void) pol;
#endif
}

// 16-byte global store with L2 eviction class E.
template <Evict E>
__device__ __forceinline__ void st16(void* p, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (hinted<E>) {
        asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                     :
                     : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(static_cast<unsigned long long>(pol))
                     : "memory");
    } else {
        (void) pol;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
#else
    (void) pol;
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

// Invalidate a dead 128-byte aligned L2 cacheline without writing it back to GDDR7/DRAM.
// Caller MUST guarantee `line` is 128-byte aligned and the entire 128-byte line is dead
// (every future read of those bytes must follow a new write).
__device__ __forceinline__ void discard_l2_128B(const void* line) {
#if EXTENSA_L2_HINTS
    asm volatile("discard.global.L2 [%0], 128;" : : "l"(line) : "memory");
#else
    (void) line;
#endif
}

__device__ __forceinline__ void discard_line(const void* line) {
    discard_l2_128B(line);
}

// Non-blocking L2 prefetch of the cacheline holding `p`.
template <Evict E>
__device__ __forceinline__ void prefetch(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (hinted<E> && E == Evict::last) {
        asm volatile("prefetch.global.L2::evict_last [%0];" : : "l"(p));
    } else if constexpr (hinted<E> && E == Evict::normal) {
        asm volatile("prefetch.global.L2::evict_normal [%0];" : : "l"(p));
    } else {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
#else
    (void) p;
#endif
}

}  // namespace extensa::ops::l2
