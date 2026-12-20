// Module: Blackwell sm_120a prefill accelerators (L2 discard, 1-term mxf4nvf4 MoE, QMMA.SF dense GEMM).
// Siblings: gemm.cu (BlasContext, dequant/quant, fallbacks); shared header: gemm_internal.cuh.
// Entry points: prefill_l2_discard_enabled, discard_l2_buffer, prefill_moe_opt_enabled,
//   nvfp4_experts_batch_grouped_opt (wgemm_nvfp4_1term_*), gemm_fp8_qmma_sf_dense.
// Targets: sm_120a default-ON (CUDA>=13.4 for L2 discard; safe no-op/arch guards on older GPUs).

#include "gemm_internal.cuh"

namespace extensa::ops {
using gemm_internal::warp_max_f32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
using gemm_internal::opaque_u32;
#endif

// =============================================================================
// v0.8 Prefill Accelerators: Blackwell L2 Discard + 2-Term Residual NVFP4 MoE
// =============================================================================

namespace {

__global__ void discard_l2_buffer_kernel(uintptr_t start_addr, size_t num_lines) {
#if EXTENSA_L2_HINTS
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < num_lines; i += stride) {
        l2::discard_l2_128B(reinterpret_cast<const void*>(start_addr + (i << 7)));
    }
#else
    (void) start_addr;
    (void) num_lines;
#endif
}

struct Moe2TermMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

__device__ __forceinline__ unsigned moe2_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void moe2_cp_async8(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(moe2_smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void moe2_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void moe2_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ void moe2_mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                                    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                    unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    constexpr unsigned short kScaleBlockId = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kScaleBlockId), "h"(kScaleThreadId),
                   "r"(sfb), "h"(kScaleBlockId), "h"(kScaleThreadId));
}

__device__ __forceinline__ uint8_t moe2_cvt_e2m1_pair(float lo, float hi) {
    uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(packed & 0xffu);
}

__device__ __forceinline__ void moe2_atomic_add_f32x2(float* addr, float x, float y) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" : : "l"(addr), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ float moe2_swiglu_softcap(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (tanhf(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (tanhf(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

#endif  // __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

}  // namespace

bool prefill_l2_discard_enabled() {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 13040
    return false;
#else
    static int s_is_sm120 = -1;
    if (s_is_sm120 < 0) {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_is_sm120 = (major >= 12) ? 1 : 0;
        } else {
            s_is_sm120 = 0;
        }
    }
    return s_is_sm120 == 1;
#endif
}

bool discard_l2_buffer(void* ptr, size_t bytes, void* stream, std::string& err) {
    if (!ptr || bytes < 128u || !prefill_l2_discard_enabled()) return true;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = (raw + 127u) & ~static_cast<uintptr_t>(127u);
    const uintptr_t end = (raw + bytes) & ~static_cast<uintptr_t>(127u);
    if (end <= start) return true;
    const size_t num_lines = (end - start) >> 7;
    if (num_lines == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((num_lines + 255u) / 256u, 208u));
    discard_l2_buffer_kernel<<<blocks, 256u, 0, cs>>>(start, num_lines);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("discard_l2_buffer_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// =============================================================================
// Wave 2 Blackwell sm_120a Prefill Accelerators:
//   1. Basalt-style BM=128, BD=32 Full-Rate QMMA.SF Fused hc.up Prefill (T_hc=512)
//   2. Compute-Bound 1-Term mxf4nvf4 Grouped MoE Prefill (TM=128 Exact Tile Table)
//   3. Compute-Bound Full-Rate QMMA.SF Dense Prefill GEMM (BM=128, BN=128, BK=64)
// =============================================================================

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ unsigned w2_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void w2_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                               unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void w2_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void w2_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void w2_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

// Full-rate QMMA.SF (2.0x FP8-TC: 2,048 FLOP/clk/SM on sm_120a) with opaque-pinned unit UE8M0 scale.
__device__ __forceinline__ void w2_mma_fp8_qmma_sf(float& c0, float& c1, float& c2, float& c3,
                                                   unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                   unsigned b0, unsigned b1, unsigned unit_sc) {
#if __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sc), "r"(unit_sc));
#else
    (void) unit_sc;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ int w2_swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

#endif  // __CUDA_ARCH__ >= 890

// -----------------------------------------------------------------------------
// 2. Compute-Bound 1-Term Blackwell sm_120a mxf4nvf4 Grouped MoE Prefill
//    (TM=128 Exact GPU Tile Table + ldmatrix.x4/x2 + Evict::first + redux.sync.max.abs.f32 + opaque)
// -----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

__device__ __forceinline__ void w2_quant_block16_1term(
    const float (&v)[16], float bmax, float s2,
    uint8_t* dst_c, uint8_t& out_s) {
    const float raw_s = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const uint8_t sh = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3));
    out_s = sh;
    __nv_fp8_e4m3 fh;
    fh.__x = sh;
    const float eff = static_cast<float>(fh) * s2;
    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    uint8_t b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = moe2_cvt_e2m1_pair(v[2 * i] * inv, v[2 * i + 1] * inv);
    }
    uint2 out_u;
    std::memcpy(&out_u, b, 8);
    *reinterpret_cast<uint2*>(dst_c) = out_u;
}

#endif

__global__ void __launch_bounds__(128)
quantize_f32_to_nvfp4_1term_kernel(const float* __restrict__ src,
                                   uint8_t* __restrict__ c_out,
                                   uint8_t* __restrict__ s_out,
                                   float* __restrict__ scale2,
                                   uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    __shared__ float wmax[4];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_groups = cols >> 4;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();

    if (cols == 2048u) {
        const float* in = src + static_cast<size_t>(row) * 2048u + tid * 16u;
        const uint4 u0 = l2::ld_stream<l2::Evict::first>(in, pol_first);
        const uint4 u1 = l2::ld_stream<l2::Evict::first>(in + 4, pol_first);
        const uint4 u2 = l2::ld_stream<l2::Evict::first>(in + 8, pol_first);
        const uint4 u3 = l2::ld_stream<l2::Evict::first>(in + 12, pol_first);
        const float4 f0 = *reinterpret_cast<const float4*>(&u0);
        const float4 f1 = *reinterpret_cast<const float4*>(&u1);
        const float4 f2 = *reinterpret_cast<const float4*>(&u2);
        const float4 f3 = *reinterpret_cast<const float4*>(&u3);
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        float wm = warp_max_f32(bmax);
        if (lane == 0u) wmax[warp] = wm;
        __syncthreads();
        const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
        const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0u) scale2[row] = s2;

        uint8_t sh = 0u;
        w2_quant_block16_1term(v, bmax, s2, c_out + static_cast<size_t>(row) * 1024u + tid * 8u, sh);
        s_out[static_cast<size_t>(row) * 128u + tid] = sh;
        return;
    }

    const float* row_src = src + static_cast<size_t>(row) * cols;
    float local_max = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 f = p[j];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }
    float wm = warp_max_f32(local_max);
    if (lane == 0u) wmax[warp] = wm;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0u) scale2[row] = s2;

    const size_t row_coff = static_cast<size_t>(row) * (cols >> 1);
    const size_t row_soff = static_cast<size_t>(row) * num_groups;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        uint8_t sh = 0u;
        w2_quant_block16_1term(v, bmax, s2, c_out + row_coff + g * 8u, sh);
        s_out[row_soff + g] = sh;
    }
#else
    (void) src; (void) c_out; (void) s_out; (void) scale2; (void) cols;
    __trap();
#endif
}

// Single-CTA exact TM=128 tile table builder (zero empty CTAs, zero small-cnt fallback!).
__global__ void __launch_bounds__(256)
build_moe_tile_table_t128_kernel(const uint32_t* __restrict__ unique_off,
                                 const uint32_t* __restrict__ unique_cnt,
                                 uint32_t num_unique,
                                 uint32_t max_tiles,
                                 int4* __restrict__ tiles_out,
                                 uint32_t* __restrict__ tiles_n_out) {
    __shared__ uint32_t s_warp_t[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (num_unique <= 256u) {
        const uint32_t cnt = (tid < num_unique) ? unique_cnt[tid] : 0u;
        const uint32_t off = (tid < num_unique) ? unique_off[tid] : 0u;
        const uint32_t nt = (cnt + 127u) >> 7;
        uint32_t ti = nt;
#pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, ti, d);
            if (lane >= d) ti += prev;
        }
        if (lane == 31u) s_warp_t[warp] = ti;
        __syncthreads();
        uint32_t base = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) base += s_warp_t[w];
        }
        const uint32_t my_t0 = base + ti - nt;
        if (tid == 255u) {
            const uint32_t total = base + ti;
            *tiles_n_out = (total < max_tiles) ? total : max_tiles;
        }
        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t idx = my_t0 + i;
            if (idx < max_tiles) {
                const uint32_t t0 = i * 128u;
                const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
                tiles_out[idx] = make_int4(static_cast<int>(tid), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        return;
    }

    if (tid == 0u) {
        uint32_t total = 0u;
        for (uint32_t u = 0u; u < num_unique; ++u) {
            const uint32_t cnt = unique_cnt[u];
            const uint32_t off = unique_off[u];
            for (uint32_t t0 = 0u; t0 < cnt && total < max_tiles; t0 += 128u) {
                const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
                tiles_out[total++] = make_int4(static_cast<int>(u), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        *tiles_n_out = total;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
constexpr int kOptTM = 128;
constexpr int kOptTN = 128;
constexpr int kOptBK = 128;
constexpr int kOptStages = 2;
constexpr int kOptABytes = kOptTM * (kOptBK / 2);     // 8192 B
constexpr int kOptWBytes = kOptTN * (kOptBK / 2);     // 8192 B
constexpr int kOptScABytes = kOptTM * (kOptBK / 16);  // 1024 B
constexpr int kOptScWBytes = kOptTN * (kOptBK / 16);  // 1024 B
#endif

inline bool w2_is_sc6_scale_layout(uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t gate_scale_off,
                                   uint64_t up_data_off,
                                   uint64_t up_scale_off,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    if (((hidden_size >> 4) & 3u) != 0u || ((inter_size >> 4) & 3u) != 0u) return false;
    const uint64_t gu_u8 = static_cast<uint64_t>(inter_size) * (hidden_size >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(hidden_size) * (inter_size >> 4);
    const uint64_t gu_sc6 = (gu_u8 * 3ull) >> 2;
    const uint64_t dn_sc6 = (dn_u8 * 3ull) >> 2;
    const uint64_t gu_sc6_aln = (gu_sc6 + 255ull) & ~255ull;
    const uint64_t dn_sc6_aln = (dn_sc6 + 255ull) & ~255ull;
    return (up_data_off > gate_scale_off) && (down_data_off > up_scale_off) && (meta_off > down_scale_off) &&
           ((up_data_off - gate_scale_off) < gu_u8) && ((up_data_off - gate_scale_off) >= gu_sc6) &&
           ((up_data_off - gate_scale_off) <= gu_sc6_aln) &&
           ((down_data_off - up_scale_off) < gu_u8) && ((down_data_off - up_scale_off) >= gu_sc6) &&
           ((down_data_off - up_scale_off) <= gu_sc6_aln) &&
           ((meta_off - down_scale_off) < dn_u8) && ((meta_off - down_scale_off) >= dn_sc6) &&
           ((meta_off - down_scale_off) <= dn_sc6_aln);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
__device__ __forceinline__ uint32_t w2_sc6_load_4_u32(const uint8_t* p3, uint32_t base_u8) {
    const uint32_t w24 = static_cast<uint32_t>(__ldg(p3))
                       | (static_cast<uint32_t>(__ldg(p3 + 1u)) << 8)
                       | (static_cast<uint32_t>(__ldg(p3 + 2u)) << 16);
    const uint32_t p = (w24 & 0x3Fu)
                     | (((w24 >> 6) & 0x3Fu) << 8)
                     | (((w24 >> 12) & 0x3Fu) << 16)
                     | (((w24 >> 18) & 0x3Fu) << 24);
    return p + base_u8 * 0x01010101u;
}

__device__ __forceinline__ uint2 w2_sc6_load_8_u2(const uint8_t* p6, uint32_t base_u8) {
    return make_uint2(w2_sc6_load_4_u32(p6, base_u8), w2_sc6_load_4_u32(p6 + 3u, base_u8));
}
#endif

// 1-Term Blackwell sm_120a mxf4nvf4 Grouped Gate+Up+SwiGLU+Fused Quantize (TM=128, TN=128, BK=128, 2 CTAs/SM):
// - 2x weight reuse over TM=64; 32 OMMAs per warp per barrier (256 OMMAs/CTA/barrier)!
// - Exact GPU tile table: 0 empty CTAs, uniform cnt >= 1 handling (no small-cnt F16 fallback!).
// - ldmatrix.x4/x2 + L2 Evict::first weights + opaque register pin + 2-half zero-extra-SMEM epilogue!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_1term_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                 const uint32_t* __restrict__ pair_tok,
                                 const int4* __restrict__ tiles,
                                 const uint32_t* __restrict__ tiles_n,
                                 const uint8_t* __restrict__ x_c,
                                 const uint8_t* __restrict__ x_s,
                                 const float* __restrict__ x_s2,
                                 uint8_t* __restrict__ inter_c,
                                 uint8_t* __restrict__ inter_s,
                                 float* __restrict__ inter_s2_blk,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t meta_off,
                                 float gate_softcap,
                                 float up_softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = inter_size >> 6;  // inter_size / 64
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t m0 = n_tile * 64u;

    struct PipeSmem {
        alignas(128) unsigned char a[kOptStages][kOptABytes];     // 16384 B
        alignas(128) unsigned char w[kOptStages][kOptWBytes];     // 16384 B
        alignas(16) unsigned char sca[kOptStages][kOptScABytes];  //  2048 B
        alignas(16) unsigned char scw[kOptStages][kOptScWBytes];  //  2048 B -> 36864 B
    };
    struct EpiSmem {
        float gate[64][68];  // 17408 B
        float up[64][68];    // 17408 B -> 34816 B <= 36864 B!
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "1-term Gate+Up epilogue fits inside PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_a_s2[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 tokens/warp (4 x m16)
    const int wn = warp & 3;   // 0..1 = Gate [0..63], 2..3 = Up [64..127]

    if (tid < n) {
        const uint32_t tok = pair_tok[pb + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_a_s2[tid] = __ldg(x_s2 + tok);
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(hidden_size >> 1);
    const uint32_t scale_row = opaque_u32(hidden_size >> 4);
    const uint32_t scale_row_sc6 = opaque_u32(((hidden_size >> 4) * 3u) >> 2);
    const int ks_total = static_cast<int>(hidden_size >> 7);

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
    const uint32_t g_base = sc6_bases & 0xFFu;
    const uint32_t u_base = (sc6_bases >> 8) & 0xFFu;
    const uint8_t* wg_tile = slot + gate_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* wu_tile = slot + up_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* sg_tile = slot + gate_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);
    const uint8_t* su_tile = slot + up_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int ar1 = ar + 64;  // 64..127
    const uint32_t src_a0 = (ar < n) ? s_tok[ar] : 0u;
    const uint32_t src_a1 = (ar1 < n) ? s_tok[ar1] : 0u;
    const int ab0 = (ar < n) ? 16 : 0;
    const int ab1 = (ar1 < n) ? 16 : 0;
    const uint32_t sc_a_src = (tid < 128 && tid < n) ? s_tok[tid] : 0u;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.pipe.a[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* scas = smem.pipe.sca[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar, ac), x_c + static_cast<size_t>(src_a0) * code_row + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar1, ac), x_c + static_cast<size_t>(src_a1) * code_row + koff, ab1, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar, ac), wg_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar1, ac), wu_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        if (tid < 128) {
            moe2_cp_async8(scas + tid * 8,
                           x_s + static_cast<size_t>(sc_a_src) * scale_row + static_cast<size_t>(ks) * 8u,
                           (tid < n) ? 8 : 0);
        } else if (tid < 192) {
            const int r = tid - 128;
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + r * 8) =
                    w2_sc6_load_8_u2(sg_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, g_base);
            } else {
                moe2_cp_async8(scws + r * 8, sg_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        } else {
            const int r = tid - 192;
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + (r + 64) * 8) =
                    w2_sc6_load_8_u2(su_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, u_base);
            } else {
                moe2_cp_async8(scws + (r + 64) * 8, su_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* as_p = smem.pipe.a[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* scas = smem.pipe.sca[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a_reg[4][4];
                unsigned sfa[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    w2_ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                   w2_smem_addr(as_p + w2_swz64(r, seg)));
                    const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                    sfa[mt] = *reinterpret_cast<const unsigned*>(scas + sr);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0, b1;
                    w2_ldmatrix_x2(b0, b1, w2_smem_addr(ws_p + w2_swz64(br, bseg)));
                    const unsigned sfb = *reinterpret_cast<const unsigned*>(
                        scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        moe2_mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                            a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                            b0, b1, sfa[mt], sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kOptStages < ks_total) {
            stage_tile(stage, ks + kOptStages);
        }
    }

    // 2-half epilogue (rows 0..63 then 64..127 if n > 64) fits cleanly inside dead PipeSmem!
    const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
    const bool is_up = (wn >= 2);
    const float w_s2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const int col_base = (wn & 1) * 32;
    float (*dst_mat)[68] = is_up ? smem.epi.up : smem.epi.gate;
    const int q_row = tid >> 2;
    const int q_grp = tid & 3;

#pragma unroll 1
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int h_off = half_idx * 64;
        if (h_off >= n) break;
        const int h_n = (n - h_off < 64) ? (n - h_off) : 64;

        if (wm == half_idx) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mt * 16 + mg + rhalf * 8;
                    if (loc_r >= h_n) continue;
                    const float sc = w_s2 * s_a_s2[h_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = col_base + nt * 8 + mc * 2;
                        dst_mat[loc_r][cl] = acc[mt][nt][2 * rhalf] * sc;
                        dst_mat[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * sc;
                    }
                }
            }
        }
        __syncthreads();

        float v[16];
        float bmax = 0.0f;
        if (q_row < h_n) {
            const float4* g4 = reinterpret_cast<const float4*>(&smem.epi.gate[q_row][q_grp * 16]);
            const float4* u4 = reinterpret_cast<const float4*>(&smem.epi.up[q_row][q_grp * 16]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 gf = g4[j];
                const float4 uf = u4[j];
                float r0, r1, r2, r3;
                if constexpr (HasSoftcap) {
                    r0 = moe2_swiglu_softcap(gf.x, uf.x, gate_softcap, up_softcap);
                    r1 = moe2_swiglu_softcap(gf.y, uf.y, gate_softcap, up_softcap);
                    r2 = moe2_swiglu_softcap(gf.z, uf.z, gate_softcap, up_softcap);
                    r3 = moe2_swiglu_softcap(gf.w, uf.w, gate_softcap, up_softcap);
                } else {
                    r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                    r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                    r2 = (gf.z / (1.0f + expf(-gf.z))) * uf.z;
                    r3 = (gf.w / (1.0f + expf(-gf.w))) * uf.w;
                }
                v[j * 4 + 0] = r0;
                v[j * 4 + 1] = r1;
                v[j * 4 + 2] = r2;
                v[j * 4 + 3] = r3;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
            }
        }
        float bmax64 = bmax;
        bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 1));
        bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 2));
        const float s2_blk = (bmax64 > 0.0f) ? (bmax64 / (6.0f * 448.0f)) : 0.0f;

        uint8_t sh = 0u;
        if (q_row < h_n) {
            const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(h_off + q_row));
            const size_t coff = p * (inter_size >> 1) + (m0 >> 1) + static_cast<size_t>(q_grp) * 8u;
            w2_quant_block16_1term(v, bmax, s2_blk, inter_c + coff, sh);
        }
        const uint32_t sh0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 0);
        const uint32_t sh1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 1);
        const uint32_t sh2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 2);
        const uint32_t sh3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 3);
        if (q_row < h_n && q_grp == 0) {
            const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(h_off + q_row));
            const size_t soff = p * (inter_size >> 4) + (m0 >> 4);
            *reinterpret_cast<uint32_t*>(inter_s + soff) = sh0 | (sh1 << 8) | (sh2 << 16) | (sh3 << 24);
            inter_s2_blk[p * (inter_size >> 6) + n_tile] = s2_blk;
        }
        if (half_idx == 0 && n > 64) __syncthreads();
    }
#else
    (void) unique_slots; (void) pair_tok; (void) tiles; (void) tiles_n;
    (void) x_c; (void) x_s; (void) x_s2;
    (void) inter_c; (void) inter_s; (void) inter_s2_blk;
    (void) hidden_size; (void) inter_size;
    (void) gate_data_off; (void) gate_scale_off; (void) up_data_off; (void) up_scale_off; (void) meta_off;
    (void) gate_softcap; (void) up_softcap;
    __trap();
#endif
}

// 1-Term Blackwell sm_120a mxf4nvf4 Grouped Down + Coalesced float2 Atomic Accumulate (TM=128, TN=128, BK=128):
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_1term_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ pair_tok,
                                    const float* __restrict__ pair_w,
                                    const int4* __restrict__ tiles,
                                    const uint32_t* __restrict__ tiles_n,
                                    const uint8_t* __restrict__ inter_c,
                                    const uint8_t* __restrict__ inter_s,
                                    const float* __restrict__ inter_s2_blk,
                                    float* __restrict__ out,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = hidden_size >> 7;  // hidden_size / 128
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t n0 = n_tile * 128u;

    struct PipeSmem {
        alignas(128) unsigned char a[kOptStages][kOptABytes];     // 16384 B
        alignas(128) unsigned char w[kOptStages][kOptWBytes];     // 16384 B
        alignas(16) unsigned char sca[kOptStages][kOptScABytes];  //  2048 B
        alignas(16) unsigned char scw[kOptStages][kOptScWBytes];  //  2048 B
        alignas(16) float s2_blk[kOptStages][128][2];             //  2048 B -> 38912 B (2 CTAs/SM!)
    };
    struct EpiSmem {
        float out_tile[64][132];                                  // 33792 B <= 38912 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "1-term Down epilogue fits inside PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_w[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 tokens/warp
    const int wn = warp & 3;   // 0..3 -> 32 hidden cols/warp

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    if (tid < n) {
        const uint32_t p = pb + static_cast<uint32_t>(tid);
        s_tok[tid] = pair_tok[p];
        s_w[tid] = pair_w[p] * d_sc2;
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(inter_size >> 1);
    const uint32_t scale_row = opaque_u32(inter_size >> 4);
    const uint32_t scale_row_sc6 = opaque_u32(((inter_size >> 4) * 3u) >> 2);
    const uint32_t num_k64 = opaque_u32(inter_size >> 6);
    const int ks_total = static_cast<int>(inter_size >> 7);

    const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
    const uint32_t d_base = (sc6_bases >> 16) & 0xFFu;
    const uint8_t* w_code_tile = slot + down_data_off + static_cast<size_t>(n0) * code_row;
    const uint8_t* w_scale_tile = slot + down_scale_off + static_cast<size_t>(n0) * (Sc6 ? scale_row_sc6 : scale_row);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int ar1 = ar + 64;  // 64..127
    const uint32_t src_p0 = (ar < n) ? (pb + static_cast<uint32_t>(ar)) : pb;
    const uint32_t src_p1 = (ar1 < n) ? (pb + static_cast<uint32_t>(ar1)) : pb;
    const int ab0 = (ar < n) ? 16 : 0;
    const int ab1 = (ar1 < n) ? 16 : 0;
    const uint32_t sc_a_p = (tid < 128 && tid < n) ? (pb + static_cast<uint32_t>(tid)) : pb;
    const int sc_w_r = tid - 128;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.pipe.a[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* scas = smem.pipe.sca[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar, ac), inter_c + static_cast<size_t>(src_p0) * code_row + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar1, ac), inter_c + static_cast<size_t>(src_p1) * code_row + koff, ab1, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar, ac), w_code_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar1, ac), w_code_tile + static_cast<size_t>(ar1) * code_row + koff, pol_first);
        if (tid < 128) {
            const int sb = (tid < n) ? 8 : 0;
            moe2_cp_async8(scas + tid * 8,
                           inter_s + static_cast<size_t>(sc_a_p) * scale_row + static_cast<size_t>(ks) * 8u, sb);
            moe2_cp_async8(&smem.pipe.s2_blk[stage][tid][0],
                           inter_s2_blk + static_cast<size_t>(sc_a_p) * num_k64 + static_cast<size_t>(ks) * 2u, sb);
        } else {
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + sc_w_r * 8) =
                    w2_sc6_load_8_u2(w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, d_base);
            } else {
                moe2_cp_async8(scws + sc_w_r * 8,
                               w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* as_p = smem.pipe.a[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* scas = smem.pipe.sca[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll 1
            for (int kk = 0; kk < 2; ++kk) {
                unsigned b_reg[4][2], sfb[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    w2_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1], w2_smem_addr(ws_p + w2_swz64(br, bseg)));
                    sfb[nt] = *reinterpret_cast<const unsigned*>(scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    unsigned a0, a1, a2, a3;
                    w2_ldmatrix_x4(a0, a1, a2, a3, w2_smem_addr(as_p + w2_swz64(r, seg)));
                    const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfa = *reinterpret_cast<const unsigned*>(scas + sr);
                    const float s2_0 = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg][kk];
                    const float s2_1 = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg + 8][kk];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, a0, a1, a2, a3,
                                            b_reg[nt][0], b_reg[nt][1], sfa, sfb[nt]);
                        acc[mt][nt][0] = fmaf(t0, s2_0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(t1, s2_0, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(t2, s2_1, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(t3, s2_1, acc[mt][nt][3]);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kOptStages < ks_total) {
            stage_tile(stage, ks + kOptStages);
        }
    }

    // 2-half coalesced float2 relaxed atomicAdd epilogue!
    const uint32_t r2_off = (static_cast<uint32_t>(tid) & 63u) * 2u;  // 0, 2, ..., 126
    const int t_lane = tid >> 6;                                      // 0..3
#pragma unroll 1
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int h_off = half_idx * 64;
        if (h_off >= n) break;
        const int h_n = (n - h_off < 64) ? (n - h_off) : 64;

        if (wm == half_idx) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mt * 16 + mg + rhalf * 8;
                    if (loc_r >= h_n) continue;
                    const float w = s_w[h_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = wn_base + nt * 8 + mc * 2;
                        smem.epi.out_tile[loc_r][cl] = acc[mt][nt][2 * rhalf] * w;
                        smem.epi.out_tile[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * w;
                    }
                }
            }
        }
        __syncthreads();

        for (int lt = t_lane; lt < h_n; lt += 4) {
            const uint32_t tok = s_tok[h_off + lt];
            const float2 v = *reinterpret_cast<const float2*>(&smem.epi.out_tile[lt][r2_off]);
            moe2_atomic_add_f32x2(&out[static_cast<size_t>(tok) * hidden_size + n0 + r2_off], v.x, v.y);
        }
        if (half_idx == 0 && n > 64) __syncthreads();
    }
#else
    (void) unique_slots; (void) pair_tok; (void) pair_w; (void) tiles; (void) tiles_n;
    (void) inter_c; (void) inter_s; (void) inter_s2_blk;
    (void) out; (void) hidden_size; (void) inter_size;
    (void) down_data_off; (void) down_scale_off; (void) meta_off;
    __trap();
#endif
}

// -----------------------------------------------------------------------------
// 3. Full-Rate QMMA.SF Dense Prefill GEMM (BM=128, BN=128, BK=64, 2-stage)
//    Y[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_sc[rows] * x_sc[batch]
// -----------------------------------------------------------------------------
template <bool OutBf16>
__global__ void __launch_bounds__(256, 2)
gemm_fp8_qmma_sf_dense_kernel(const uint8_t* __restrict__ w_fp8,
                              const float* __restrict__ w_scales,
                              const uint8_t* __restrict__ x_fp8,
                              const float* __restrict__ x_scales,
                              void* __restrict__ y_out,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols,
                              float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 64;
    constexpr int kStages = 2;

    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(kBM);
    const uint32_t n0 = blockIdx.x * static_cast<uint32_t>(kBN);
    if (m0 >= batch || n0 >= rows) return;
    const uint32_t mc_lim = (batch - m0 < static_cast<uint32_t>(kBM)) ? (batch - m0) : static_cast<uint32_t>(kBM);
    const uint32_t nc_lim = (rows - n0 < static_cast<uint32_t>(kBN)) ? (rows - n0) : static_cast<uint32_t>(kBN);

    struct PipeSmem {
        alignas(128) uint8_t a[kStages][kBM * kBK];  // 16384 B
        alignas(128) uint8_t b[kStages][kBN * kBK];  // 16384 B -> 32768 B (32 KiB -> 2-3 CTAs/SM!)
    };
    __shared__ union {
        PipeSmem pipe;
        float epi_tile[32][132];                     // 16896 B <= 32768 B!
    } smem;
    __shared__ float s_xsc[kBM];
    __shared__ float s_wsc[kBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 M-rows/warp (4 x m16)
    const int wn = warp & 3;   // 0..3 -> 32 N-cols/warp (4 x n8)

    if (tid < kBM) {
        const float xs = (static_cast<uint32_t>(tid) < mc_lim) ? (x_scales ? __ldg(x_scales + m0 + tid) : 1.0f) : 0.0f;
        s_xsc[tid] = xs * alpha;
    } else {
        const int ni = tid - kBM;
        s_wsc[ni] = (static_cast<uint32_t>(ni) < nc_lim) ? (w_scales ? __ldg(w_scales + n0 + ni) : 1.0f) : 0.0f;
    }

    const int lr = tid >> 2;  // 0..63
    const int lc = tid & 3;   // 0..3 (4 x 16B = 64B = BK!)
    const int lr1 = lr + 64;  // 64..127
    const int ab0 = (static_cast<uint32_t>(lr) < mc_lim) ? 16 : 0;
    const int ab1 = (static_cast<uint32_t>(lr1) < mc_lim) ? 16 : 0;
    const int bb0 = (static_cast<uint32_t>(lr) < nc_lim) ? 16 : 0;
    const int bb1 = (static_cast<uint32_t>(lr1) < nc_lim) ? 16 : 0;
    const uint32_t a_r0 = m0 + (ab0 ? static_cast<uint32_t>(lr) : 0u);
    const uint32_t a_r1 = m0 + (ab1 ? static_cast<uint32_t>(lr1) : 0u);
    const uint32_t b_r0 = n0 + (bb0 ? static_cast<uint32_t>(lr) : 0u);
    const uint32_t b_r1 = n0 + (bb1 ? static_cast<uint32_t>(lr1) : 0u);
    const uint32_t k_stride = opaque_u32(cols);
    const int ks_total = static_cast<int>(cols >> 6);
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        uint8_t* as_p = smem.pipe.a[stage];
        uint8_t* bs_p = smem.pipe.b[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(lc) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(lr, lc), x_fp8 + static_cast<size_t>(a_r0) * k_stride + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(lr1, lc), x_fp8 + static_cast<size_t>(a_r1) * k_stride + koff, ab1, pol_none);
        l2::cp_async16_z<l2::Evict::first>(bs_p + w2_swz64(lr, lc), w_fp8 + static_cast<size_t>(b_r0) * k_stride + koff, bb0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(bs_p + w2_swz64(lr1, lc), w_fp8 + static_cast<size_t>(b_r1) * k_stride + koff, bb1, pol_first);
        w2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    const unsigned unit_sc = opaque_u32(0x7f7f7f7fu);
    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (static_cast<uint32_t>(wm_base) < mc_lim);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) w2_cp_wait<1>();
        else w2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const uint8_t* as_p = smem.pipe.a[stage];
            const uint8_t* bs_p = smem.pipe.b[stage];
#pragma unroll 1
            for (int kk = 0; kk < 2; ++kk) {
                unsigned b_reg[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    w2_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1], w2_smem_addr(bs_p + w2_swz64(br, bseg)));
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    unsigned a0, a1, a2, a3;
                    w2_ldmatrix_x4(a0, a1, a2, a3, w2_smem_addr(as_p + w2_swz64(r, seg)));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        w2_mma_fp8_qmma_sf(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                           a0, a1, a2, a3, b_reg[nt][0], b_reg[nt][1], unit_sc);
                    }
                }
            }
        }
        __syncthreads();
        if (ks + kStages < ks_total) {
            stage_tile(stage, ks + kStages);
        }
    }

    // 4-slice coalesced epilogue (32 rows x 128 cols per slice fits inside 32 KiB PipeSmem!)
    const uint32_t out_r = static_cast<uint32_t>(tid) >> 5;   // 0..7
    const uint32_t out_v4 = static_cast<uint32_t>(tid) & 31u; // 0..31 (32 x float4 = 128 floats = exact kBN!)
#pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        const int s_off = slice * 32;
        if (static_cast<uint32_t>(s_off) >= mc_lim) break;
        const uint32_t s_rows = (mc_lim - static_cast<uint32_t>(s_off) < 32u) ? (mc_lim - static_cast<uint32_t>(s_off)) : 32u;
        const int owner_wm = slice >> 1;
        const int mt_base = (slice & 1) * 2;
        if (wm == owner_wm) {
#pragma unroll
            for (int mti = 0; mti < 2; ++mti) {
                const int mt = mt_base + mti;
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mti * 16 + mg + rhalf * 8;
                    if (static_cast<uint32_t>(loc_r) >= s_rows) continue;
                    const float xs = s_xsc[s_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = wn_base + nt * 8 + mc * 2;
                        smem.epi_tile[loc_r][cl] = acc[mt][nt][2 * rhalf] * xs * s_wsc[cl];
                        smem.epi_tile[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * xs * s_wsc[cl + 1];
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t c_idx = out_v4 * 4u;
        if (c_idx + 3u < nc_lim) {
            for (uint32_t lr_o = out_r; lr_o < s_rows; lr_o += 8u) {
                const float4 v = *reinterpret_cast<const float4*>(&smem.epi_tile[lr_o][c_idx]);
                const size_t goff = static_cast<size_t>(m0 + static_cast<uint32_t>(s_off) + lr_o) * rows + n0 + c_idx;
                if constexpr (OutBf16) {
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
                    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(y_out) + goff) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
                } else {
                    *reinterpret_cast<float4*>(static_cast<float*>(y_out) + goff) = v;
                }
            }
        } else if (c_idx < nc_lim) {
            for (uint32_t lr_o = out_r; lr_o < s_rows; lr_o += 8u) {
                const size_t goff = static_cast<size_t>(m0 + static_cast<uint32_t>(s_off) + lr_o) * rows + n0 + c_idx;
                for (uint32_t k = 0u; c_idx + k < nc_lim && k < 4u; ++k) {
                    const float fv = smem.epi_tile[lr_o][c_idx + k];
                    if constexpr (OutBf16) {
                        const __nv_bfloat16 bv = __float2bfloat16(fv);
                        static_cast<uint16_t*>(y_out)[goff + k] = *reinterpret_cast<const uint16_t*>(&bv);
                    } else {
                        static_cast<float*>(y_out)[goff + k] = fv;
                    }
                }
            }
        }
        if (slice < 3 && static_cast<uint32_t>(s_off + 32) < mc_lim) __syncthreads();
    }
#else
    (void) w_fp8; (void) w_scales; (void) x_fp8; (void) x_scales;
    (void) y_out; (void) batch; (void) rows; (void) cols; (void) alpha;
    __trap();
#endif
}

int query_device_cc() {
    static int s_cc = -1;
    if (s_cc < 0) {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_cc = major * 10 + minor;
        } else {
            s_cc = 0;
        }
    }
    return s_cc;
}

}  // namespace

bool prefill_moe_opt_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_MOE_OPT"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
        return query_device_cc() >= 100;
    }
    return query_device_cc() >= 120;  // Default ON on Blackwell sm_120a!
#endif
}

bool nvfp4_experts_batch_grouped_opt(const uint8_t* const* unique_slots_dev,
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
                                     uint8_t* x_opt_scratch_dev,
                                     bool x_opt_ready,
                                     uint8_t* inter_opt_scratch_dev,
                                     uint32_t wave_total_pairs) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out) {
        const cudaError_t ze = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_opt memset: ") + cudaGetErrorString(ze);
            return false;
        }
    }
    if (num_unique == 0u || batch == 0u || wave_total_pairs == 0u) return true;
    if ((hidden_size & 127u) != 0u || (inter_size & 127u) != 0u) {
        err = "nvfp4_experts_batch_grouped_opt requires hidden_size % 128 == 0 and inter_size % 128 == 0";
        return false;
    }
    if (!x_opt_scratch_dev || !inter_opt_scratch_dev) {
        err = "nvfp4_experts_batch_grouped_opt requires non-null scratch buffers";
        return false;
    }

    const uint64_t x_cb = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
    const uint64_t x_sb = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
    uint8_t* x_c = x_opt_scratch_dev;
    uint8_t* x_s = x_c + x_cb;
    auto* x_s2 = reinterpret_cast<float*>(x_s + x_sb);

    if (!x_opt_ready) {
        quantize_f32_to_nvfp4_1term_kernel<<<batch, 128u, 0, cs>>>(x_dev, x_c, x_s, x_s2, hidden_size);
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_f32_to_nvfp4_1term_kernel: ") + cudaGetErrorString(qe);
            return false;
        }
    }

    const uint32_t max_tiles = num_unique + (wave_total_pairs >> 7);
    const uint64_t i_cb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t i_sb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t i_bb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    uint8_t* inter_c = inter_opt_scratch_dev;
    uint8_t* inter_s = inter_c + i_cb;
    auto* inter_s2_blk = reinterpret_cast<float*>(inter_s + i_sb);
    auto* tiles_n_dev = reinterpret_cast<uint32_t*>(inter_s + i_sb + i_bb);
    auto* tiles_dev = reinterpret_cast<int4*>(inter_s + i_sb + i_bb + 256ull);

    build_moe_tile_table_t128_kernel<<<1u, 256u, 0, cs>>>(
        unique_off_dev, unique_cnt_dev, num_unique, max_tiles, tiles_dev, tiles_n_dev);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("build_moe_tile_table_t128_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_gu = (inter_size >> 6) * max_tiles;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_sc6 = w2_is_sc6_scale_layout(hidden_size, inter_size,
                                                gate_scale_off, up_data_off, up_scale_off,
                                                down_data_off, down_scale_off, meta_off);
    if (use_sc6) {
        if (has_softcap) {
            wgemm_nvfp4_1term_gate_up_kernel<true, true><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
                x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
                hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            wgemm_nvfp4_1term_gate_up_kernel<false, true><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
                x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
                hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                0.0f, 0.0f);
        }
    } else if (has_softcap) {
        wgemm_nvfp4_1term_gate_up_kernel<true, false><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        wgemm_nvfp4_1term_gate_up_kernel<false, false><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            0.0f, 0.0f);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_1term_gate_up_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_dn = (hidden_size >> 7) * max_tiles;
    if (use_sc6) {
        wgemm_nvfp4_1term_down_accum_kernel<true><<<grid_dn, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
            inter_c, inter_s, inter_s2_blk, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
    } else {
        wgemm_nvfp4_1term_down_accum_kernel<false><<<grid_dn, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
            inter_c, inter_s, inter_s2_blk, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_1term_down_accum_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool gemm_fp8_qmma_sf_dense(const uint8_t* w_fp8_dev,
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
                            std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    if ((cols & 63u) != 0u || query_device_cc() < 89) {
        err = "gemm_fp8_qmma_sf_dense requires cols % 64 == 0 on sm_89+";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((rows + 127u) / 128u, (batch + 127u) / 128u);
    if (out_bf16) {
        gemm_fp8_qmma_sf_dense_kernel<true><<<grid, 256u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    } else {
        gemm_fp8_qmma_sf_dense_kernel<false><<<grid, 256u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("gemm_fp8_qmma_sf_dense_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
