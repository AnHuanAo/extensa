#include "gemv_common.cuh"

namespace extensa::ops {
using namespace detail;

namespace {

// =============================================================================
// Phase 14A: Fused Blackwell NVFP4 Shared Expert (Gate + Up + SwiGLU + Gate-Scalar + x->FP16 + Down)
// =============================================================================
// Kernel 1:
//   - Blocks 0..n_gu_blocks-1 (256 threads = 8 warps):
//       Warps 0..3 compute 4-way Split-K NVFP4 gate_w @ x_f32;
//       Warps 4..7 compute 4-way Split-K NVFP4 up_w   @ x_f32;
//       Uses native Blackwell cvt.rn.f16x2.e2m1x2 + coalesced 16B scale prefetch + zero barriers in K-loop;
//       Fuses SwiGLU -> inter_f16 [batch, inter_size].
//   - Tail block n_gu_blocks:
//       Computes shared_expert_gate [1, hidden_size] BF16 dot x_f32 [batch, hidden_size] -> gate_scalar[batch]
//       AND simultaneously writes x_f16_out [batch, hidden_size] (if non-null) for zero-launch-cost MoE reuse!
template <bool TwoN>
__global__ void __launch_bounds__(256)
shared_gate_up_swiglu_gate_nvfp4_tc_kernel(const uint8_t* __restrict__ gate_w,
                                           const uint8_t* __restrict__ gate_gs,
                                           const float* __restrict__ gate_rs,
                                           const uint8_t* __restrict__ up_w,
                                           const uint8_t* __restrict__ up_gs,
                                           const float* __restrict__ up_rs,
                                           const uint16_t* __restrict__ exp_gate_bf16,
                                           const float* __restrict__ x_f32,
                                           uint16_t* __restrict__ x_f16_out,
                                           uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ gate_scalar,
                                           uint32_t batch,
                                           uint32_t inter_size,
                                           uint32_t hidden_size,
                                           uint32_t n_gu_blocks) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        const bool do_gate = (exp_gate_bf16 != nullptr && gate_scalar != nullptr);
        float acc[kMaxB];
#pragma unroll
        for (uint32_t b = 0u; b < kMaxB; ++b) acc[b] = 0.0f;

        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            float2 w01 = make_float2(0.0f, 0.0f);
            float2 w23 = make_float2(0.0f, 0.0f);
            if (do_gate) {
                const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
                w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
                w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            }
#pragma unroll
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                    if (x_f16_out != nullptr) {
                        const __half2 h01 = __floats2half2_rn(
                            fminf(fmaxf(xv.x, -65504.0f), 65504.0f),
                            fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                        const __half2 h23 = __floats2half2_rn(
                            fminf(fmaxf(xv.z, -65504.0f), 65504.0f),
                            fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                        *reinterpret_cast<uint2*>(x_f16_out + static_cast<size_t>(b) * hidden_size + k) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
                    }
                    if (do_gate) {
                        acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                    }
                }
            }
        }
        if (do_gate) {
            __shared__ float s_g[kMaxB][8];
#pragma unroll
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                if (b < batch) {
                    const float ws = warp_sum(acc[b]);
                    if (lane == 0u) s_g[b][warp] = ws;
                }
            }
            __syncthreads();
            if (tid < batch) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_g[tid][w];
                gate_scalar[tid] = sum;
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    const bool is_up = (warp >= 4u);
    const uint32_t sw = warp & 3u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_bytes = hidden_size >> 1;
    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* s_base = is_up ? up_gs : gate_gs;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = s_base + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = s_base + static_cast<size_t>(r1_s) * num_groups;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x_f32 + static_cast<size_t>(g) * hidden_size + k0 + c * 16u, xv0, xv1);

        uint4 yv0 = make_uint4(0, 0, 0, 0), yv1 = make_uint4(0, 0, 0, 0);
        if constexpr (TwoN) {
            if (g + 8u < batch) {
                load_x_f16_16_clamped(x_f32 + static_cast<size_t>(g + 8u) * hidden_size + k0 + c * 16u, yv0, yv1);
            }
        }

        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.x, xv0.y);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.x, yv0.y);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.z, xv0.w);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.z, yv0.w);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.x, xv1.y);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.x, yv1.y);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.z, xv1.w);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.z, yv1.w);
        }
    };

    if ((hidden_size & 1023u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = sw * 256u; k0 < hidden_size; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = sw * 64u; k0 < hidden_size; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    __shared__ float s_red[8][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        auto swiglu_f16 = [](float gv, float uv) -> uint16_t {
            return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        };
        if (r0_ok) {
            const float gsc = gate_rs[r0], usc = up_rs[r0];
            if (c0 < batch) {
                const float gv = ((s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0])) * gsc;
                const float uv = ((s_red[4][g][c0] + s_red[5][g][c0]) + (s_red[6][g][c0] + s_red[7][g][c0])) * usc;
                inter_f16[static_cast<size_t>(c0) * inter_size + r0] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = ((s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1])) * gsc;
                const float uv = ((s_red[4][g][c1] + s_red[5][g][c1]) + (s_red[6][g][c1] + s_red[7][g][c1])) * usc;
                inter_f16[static_cast<size_t>(c1) * inter_size + r0] = swiglu_f16(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = gate_rs[r1], usc = up_rs[r1];
            if (c0 < batch) {
                const float gv = ((s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0])) * gsc;
                const float uv = ((s_red[4][g + 8u][c0] + s_red[5][g + 8u][c0]) + (s_red[6][g + 8u][c0] + s_red[7][g + 8u][c0])) * usc;
                inter_f16[static_cast<size_t>(c0) * inter_size + r1] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = ((s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1])) * gsc;
                const float uv = ((s_red[4][g + 8u][c1] + s_red[5][g + 8u][c1]) + (s_red[6][g + 8u][c1] + s_red[7][g + 8u][c1])) * usc;
                inter_f16[static_cast<size_t>(c1) * inter_size + r1] = swiglu_f16(gv, uv);
            }
        }
    }
    ::extensa::pdl_trigger();
}

// Kernel 2: 4-way Split-K NVFP4 down_proj reading FP16 activations directly from L1/L2,
// optionally fusing `* sigmoid(gate_scalar[b])` into the store epilogue (`ApplyGate == true`).
template <bool TwoN, bool ApplyGate>
__global__ void __launch_bounds__(128)
shared_down_nvfp4_f16in_tc_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_gs,
                                  const float* __restrict__ w_rs,
                                  const uint16_t* __restrict__ x_f16,
                                  const float* __restrict__ gate_scalar,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = w_gs + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = w_gs + static_cast<size_t>(r1_s) * num_groups;
    const uint16_t* x_g0 = (g < batch) ? (x_f16 + static_cast<size_t>(g) * cols) : nullptr;
    const uint16_t* x_g1 = (TwoN && (g + 8u < batch)) ? (x_f16 + static_cast<size_t>(g + 8u) * cols) : nullptr;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (x_g0 != nullptr) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_g0 + k0 + c * 16u);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        uint4 yv0 = make_uint4(0, 0, 0, 0), yv1 = make_uint4(0, 0, 0, 0);
        if constexpr (TwoN) {
            if (x_g1 != nullptr) {
                const uint4* yp = reinterpret_cast<const uint4*>(x_g1 + k0 + c * 16u);
                yv0 = yp[0];
                yv1 = yp[1];
            }
        }

        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.x, xv0.y);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.x, yv0.y);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.z, xv0.w);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.z, yv0.w);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.x, xv1.y);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.x, yv1.y);
        }
        {
            const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);
            mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.z, xv1.w);
            if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.z, yv1.w);
        }
    };

    if ((cols & 1023u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    __shared__ float s_red[4][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        float g0 = 1.0f, g1 = 1.0f;
        if constexpr (ApplyGate) {
            if (c0 < batch) g0 = 1.0f / (1.0f + expf(-gate_scalar[c0]));
            if (c1 < batch) g1 = 1.0f / (1.0f + expf(-gate_scalar[c1]));
        }
        if (r0_ok) {
            const float rsc0 = w_rs[r0];
            if (c0 < batch) {
                const float v = ((s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0])) * rsc0;
                y[static_cast<size_t>(c0) * rows + r0] = ApplyGate ? (v * g0) : v;
            }
            if (c1 < batch) {
                const float v = ((s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1])) * rsc0;
                y[static_cast<size_t>(c1) * rows + r0] = ApplyGate ? (v * g1) : v;
            }
        }
        if (r1_ok) {
            const float rsc1 = w_rs[r1];
            if (c0 < batch) {
                const float v = ((s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0])) * rsc1;
                y[static_cast<size_t>(c0) * rows + r1] = ApplyGate ? (v * g0) : v;
            }
            if (c1 < batch) {
                const float v = ((s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1])) * rsc1;
                y[static_cast<size_t>(c1) * rows + r1] = ApplyGate ? (v * g1) : v;
            }
        }
    }
}

// =============================================================================
// Phase 14A: Fused 4-way Split-K NVFP4 hc.down + 2-tile 64-block NVFP4 hc.up
// =============================================================================
// Exact drop-in partial[4, B, 256] contract with hc_down_splitk_q6_tc_kernel / hc_up_silu_mix_4sk_fp8_tc_kernel!
__global__ void __launch_bounds__(128)
hc_down_splitk_nvfp4_tc_kernel(const uint8_t* __restrict__ w_data,
                               const uint8_t* __restrict__ w_gs,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ xn,
                               float* __restrict__ partial,
                               uint32_t batch,
                               const uint16_t* __restrict__ block_inject_bf16,
                               float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kRowBytes = kCols >> 1;    // 4096 B
    constexpr uint32_t kNumGroups = kCols >> 4;   // 512 groups
    constexpr uint32_t kSlice = 2048u;            // 8192 / 4

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 64..67 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= 64u) {
        const uint32_t r = blockIdx.x - 64u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..3
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0) * kRowBytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1) * kRowBytes;
    const uint8_t* s_r0 = w_gs + static_cast<size_t>(r0) * kNumGroups;
    const uint8_t* s_r1 = w_gs + static_cast<size_t>(r1) * kNumGroups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t k_start = sk * kSlice + warp * 256u;
    const uint32_t k_end = (sk + 1u) * kSlice;
    for (uint32_t k0 = k_start; k0 < k_end; k0 += 1024u) {
        const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
        const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
            const uint32_t k_sub = k0 + sub * 64u;
            const uint32_t grp = (k_sub >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k_sub + c * 16u, xv0, xv1);

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        const float sc0 = r_scales[r0];
        const float sc1 = r_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_nvfp4_tc_kernel(const uint8_t* __restrict__ up_data,
                                   const uint8_t* __restrict__ up_gs,
                                   const float* __restrict__ up_rscales,
                                   const float* __restrict__ partial,
                                   const float* __restrict__ xn,
                                   float* __restrict__ mixed,
                                   uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kRowBytes = kLo >> 1;    // 128 B
    constexpr uint32_t kNumGroups = kLo >> 4;   // 16 groups
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
            const float v = sum * 0.25f;
            s_lo[b][k] = f32_to_f16_clamped(v / (1.0f + expf(-v)));
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    for (uint32_t tile = 0u; tile < 2u; ++tile) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kRowBytes;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kRowBytes;
        const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(up_gs + static_cast<size_t>(r0) * kNumGroups)[c];
        const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(up_gs + static_cast<size_t>(r1) * kNumGroups)[c];

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
            const uint32_t k0 = sub * 64u;
            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const float sc0 = up_rscales[r0];
        const float sc1 = up_rscales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0u) {
            if (col0 < batch) {
                mixed[static_cast<size_t>(col0) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
            }
            if (col1 < batch) {
                mixed[static_cast<size_t>(col1) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
            }
        }
        if (tile == 0u) __syncthreads();
    }
}

}  // namespace

namespace detail {

bool launch_hc_down_splitk_nvfp4(const Nvfp4Matrix& down,
                                 const float* xn_dev,
                                 float* partial_dev,
                                 uint32_t batch,
                                 cudaStream_t cs,
                                 std::string& err,
                                 const uint16_t* block_inject_bf16,
                                 float* inject_out_dev) {
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 68u : 64u;
    hc_down_splitk_nvfp4_tc_kernel<<<grid_down, 128u, 0, cs>>>(
        down.data, down.group_scales, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool launch_hc_up_silu_mix_4sk_nvfp4(const Nvfp4Matrix& up,
                                     const float* partial_dev,
                                     const float* xn_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err) {
    hc_up_silu_mix_4sk_nvfp4_tc_kernel<<<64u, 128u, 0, cs>>>(
        up.data, up.group_scales, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace detail

bool shared_expert_fused_nvfp4_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const Nvfp4Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool apply_sigmoid_gate) {
    if (batch == 0u) return true;
    if (batch > 16u || (gate_w.cols & 63u) != 0u || (gate_w.rows & 63u) != 0u ||
        up_w.rows != gate_w.rows || up_w.cols != gate_w.cols ||
        down_w.rows != gate_w.cols || down_w.cols != gate_w.rows) {
        err = "shared_expert_fused_nvfp4_batch: invalid shape or batch > 16";
        return false;
    }
    if (apply_sigmoid_gate && (expert_gate_bf16 == nullptr || gate_scalar_dev == nullptr)) {
        err = "shared_expert_fused_nvfp4_batch: apply_sigmoid_gate requires expert_gate_bf16 and gate_scalar_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_gu_blocks = (gate_w.rows + 15u) / 16u;
    const uint32_t n_dn_blocks = (down_w.rows + 15u) / 16u;

    if (batch <= 8u) {
        if (!::extensa::pdl_launch("shared_gate_up_swiglu_gate_nvfp4_tc", err,
                                   shared_gate_up_swiglu_gate_nvfp4_tc_kernel<false>,
                                   dim3(n_gu_blocks + 1u), dim3(256u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev,
                                   batch, gate_w.rows, gate_w.cols, n_gu_blocks)) {
            return false;
        }
        if (apply_sigmoid_gate) {
            if (!::extensa::pdl_launch("shared_down_nvfp4_f16in_tc_gated", err,
                                       shared_down_nvfp4_f16in_tc_kernel<false, true>,
                                       dim3(n_dn_blocks), dim3(128u), 0, cs,
                                       down_w.data, down_w.group_scales, down_w.row_scales,
                                       inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols)) {
                return false;
            }
        } else {
            if (!::extensa::pdl_launch("shared_down_nvfp4_f16in_tc", err,
                                       shared_down_nvfp4_f16in_tc_kernel<false, false>,
                                       dim3(n_dn_blocks), dim3(128u), 0, cs,
                                       down_w.data, down_w.group_scales, down_w.row_scales,
                                       inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols)) {
                return false;
            }
        }
    } else {
        if (!::extensa::pdl_launch("shared_gate_up_swiglu_gate_nvfp4_tc_2n", err,
                                   shared_gate_up_swiglu_gate_nvfp4_tc_kernel<true>,
                                   dim3(n_gu_blocks + 1u), dim3(256u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev,
                                   batch, gate_w.rows, gate_w.cols, n_gu_blocks)) {
            return false;
        }
        if (apply_sigmoid_gate) {
            if (!::extensa::pdl_launch("shared_down_nvfp4_f16in_tc_2n_gated", err,
                                       shared_down_nvfp4_f16in_tc_kernel<true, true>,
                                       dim3(n_dn_blocks), dim3(128u), 0, cs,
                                       down_w.data, down_w.group_scales, down_w.row_scales,
                                       inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols)) {
                return false;
            }
        } else {
            if (!::extensa::pdl_launch("shared_down_nvfp4_f16in_tc_2n", err,
                                       shared_down_nvfp4_f16in_tc_kernel<true, false>,
                                       dim3(n_dn_blocks), dim3(128u), 0, cs,
                                       down_w.data, down_w.group_scales, down_w.row_scales,
                                       inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols)) {
                return false;
            }
        }
    }
    return true;
}

bool hc_read_fused_nvfp4_batch(const Nvfp4Matrix& down,
                               const Nvfp4Matrix& up,
                               const float* xn_dev,
                               float* partial_dev,
                               float* mixed_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err,
                               const uint16_t* block_inject_bf16,
                               float* inject_out_dev) {
    if (batch == 0u || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_nvfp4_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (!detail::launch_hc_down_splitk_nvfp4(down, xn_dev, partial_dev, batch, cs, err, block_inject_bf16, inject_out_dev)) {
        return false;
    }
    return detail::launch_hc_up_silu_mix_4sk_nvfp4(up, partial_dev, xn_dev, mixed_dev, batch, cs, err);
}

}  // namespace extensa::ops
