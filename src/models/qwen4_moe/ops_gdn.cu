#include "ops_common.cuh"

#include <cstdlib>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {


__global__ void gdn_conv_silu_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    const float v0 = h[0], v1 = h[1], v2 = h[2], v3 = qkv_in[c];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    qkv_out[c] = sum * sigmoidf(sum);
    h[0] = v1;
    h[1] = v2;
    h[2] = v3;
}

__global__ void gdn_conv_silu_window_kernel(float* __restrict__ hist,
                                            const float* __restrict__ qkv_in,
                                            const float* __restrict__ conv_w,
                                            float* __restrict__ qkv_out,
                                            uint32_t batch,
                                            uint32_t channels,
                                            uint8_t* __restrict__ snap_base,
                                            uint64_t snap_stride_bytes,
                                            uint64_t conv_small_off_bytes,
                                            bool write_hist,
                                            uint32_t branch_split) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    pdl_wait();
    float* h = hist + static_cast<size_t>(c) * 3u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    for (uint32_t t = 0; t < batch; ++t) {
        if (branch_split > 0u && t == branch_split) {
            h0 = f0; h1 = f1; h2 = f2;
        }
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
        if (branch_split > 0u && t == 0u) {
            f0 = h0; f1 = h1; f2 = h2;
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(t) * snap_stride_bytes + conv_small_off_bytes)
                + static_cast<size_t>(c) * 3u;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    if (write_hist) {
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    pdl_trigger();
}

constexpr uint32_t kGdnConvParChunkT = 32u;

// 2D-parallel 4-tap causal conv1d + SiLU for prefill (out-of-place qkv_in != qkv_out).
// Grid: dim3((channels + 255) / 256, n_chunks), Block: 256.
// Bit-exact with gdn_conv_silu_window_kernel! When n_chunks == 1 && update_hist_inline, updates hist inline;
// otherwise gdn_conv_update_hist_tail_kernel commits the final 3 raw rows race-free in a tiny 2nd launch.
template <bool kBf16In>
__device__ __forceinline__ float gdn_load_qkv_elem(const void* qkv_in, size_t idx) {
    if constexpr (kBf16In) {
        return bf16_to_f32(static_cast<const uint16_t*>(qkv_in)[idx]);
    } else {
        return static_cast<const float*>(qkv_in)[idx];
    }
}

template <bool kBf16In>
__global__ void gdn_conv_silu_prefill_par_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 const float* __restrict__ conv_w,
                                                 float* __restrict__ qkv_out,
                                                 uint32_t batch,
                                                 uint32_t channels,
                                                 bool update_hist_inline) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t ch = blockIdx.y;
    const uint32_t b0 = ch * kGdnConvParChunkT;
    if (b0 >= batch) return;
    const uint32_t b1 = (b0 + kGdnConvParChunkT < batch) ? (b0 + kGdnConvParChunkT) : batch;

    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0, h1, h2;
    if (ch == 0u) {
        const float* h = hist + static_cast<size_t>(c) * 3u;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        // ch >= 1 => b0 >= 32 >= 3, so reading the 3 preceding raw rows is always in bounds & coalesced!
        h0 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 3u) * channels + c);
        h1 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 2u) * channels + c);
        h2 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 1u) * channels + c);
    }

    for (uint32_t t = b0; t < b1; ++t) {
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = gdn_load_qkv_elem<kBf16In>(qkv_in, idx);
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
    }

    if (update_hist_inline) {
        float* h = hist + static_cast<size_t>(c) * 3u;
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

template <bool kBf16In>
__global__ void gdn_conv_update_hist_tail_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 uint32_t batch,
                                                 uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    h[0] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 3u) * channels + c);
    h[1] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 2u) * channels + c);
    h[2] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 1u) * channels + c);
}

__global__ void gdn_commit_conv_hist_all_layers_kernel(float* __restrict__ hist_base,
                                                       uint64_t hist_layer_stride_floats,
                                                       const float* __restrict__ verify_conv_in,
                                                       uint32_t max_window,
                                                       uint32_t accepted,
                                                       uint32_t channels,
                                                       uint32_t branch_b_start) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t g = blockIdx.y;
    if (c >= channels) return;
    float* h = hist_base + static_cast<size_t>(g) * hist_layer_stride_floats + static_cast<size_t>(c) * 3u;
    const float* in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * channels;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float v = in_layer[static_cast<size_t>(row) * channels + c];
        h0 = h1;
        h1 = h2;
        h2 = v;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// Blocks 0..h_k-1 normalize Q heads; blocks h_k..2*h_k-1 normalize K heads; block 2*h_k computes gate & beta.
__global__ void gdn_preprocess_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_negexp,
                                      float* __restrict__ gate_out,
                                      float* __restrict__ beta_out,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      uint32_t head_dim,
                                      float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* row = (bid < h_k) ? (q + static_cast<size_t>(bid) * head_dim)
                                 : (k + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_norm;
        if (tid == 0) inv_norm = rsqrtf(total + eps);
        __syncthreads();
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        beta_out[tid] = sigmoidf(beta_in[tid]);
        const float v = alpha[tid] + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[tid] = sp * a_negexp[tid];
    }
}

__global__ void gdn_preprocess_window_kernel(float* __restrict__ qkv,
                                             const float* __restrict__ alpha,
                                             const float* __restrict__ beta_in,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_negexp,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ beta_out,
                                             uint32_t qkv_stride,
                                             uint32_t key_dim,
                                             uint32_t h_k,
                                             uint32_t h_v,
                                             uint32_t head_dim,
                                             float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    if (bid < 2u * h_k) {
        float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        float* row = (bid < h_k) ? (qt + static_cast<size_t>(bid) * head_dim)
                                 : (qt + key_dim + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        const float total = smem[0] + smem[1] + smem[2] + smem[3];
        const float inv_norm = rsqrtf(total + eps);
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        const size_t off = static_cast<size_t>(t) * h_v + tid;
        const float a = alpha[off];
        const float b = beta_in[off];
        beta_out[off] = sigmoidf(b);
        const float v = a + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[off] = sp * a_negexp[tid];
    }
    pdl_trigger();
}

// Coalesced 1-block-per-head GDN recurrent step (dim3(128, 4) = 512 threads):
// State layout: [h_v, 128(row), 128(col)]. Adjacent threads (col=0..127) access contiguous floats
// -> 100% coalesced 128-byte GDDR7 cache lines (8x less memory traffic than strided col-per-warp!).
__global__ __launch_bounds__(512, 2) void gdn_recurrent_step_kernel(float* __restrict__ state,
                                                                    const float* __restrict__ q,
                                                                    const float* __restrict__ k,
                                                                    const float* __restrict__ v,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ attn_out,
                                                                    uint32_t ratio_v_per_k) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];

    if (rg == 0) smem_q[col] = q[static_cast<size_t>(qh) * S + col];
    else if (rg == 1) smem_k[col] = k[static_cast<size_t>(qh) * S + col];
    else if (rg == 2) smem_v[col] = v[static_cast<size_t>(head) * S + col];
    __syncthreads();

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float sv = head_state[static_cast<size_t>(row_base + r) * S + col];
        s_reg[r] = sv;
        kv_part = fmaf(sv, smem_k[row_base + r], kv_part);
    }
    smem_kv[rg][col] = kv_part;
    __syncthreads();

    const float g_val = expf(gate[head]);
    const float b_val = beta[head];
    const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
    const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

    float attn_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        head_state[static_cast<size_t>(row_base + r) * S + col] = nv;
        attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
    }
    smem_attn[rg][col] = attn_part;
    __syncthreads();

    if (rg == 0) {
        const float attn_col = smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col];
        attn_out[static_cast<size_t>(head) * S + col] = attn_col * 0.08838834764831844f;
    }
}

// Coalesced + Fused-RMSNorm-Gate Batched GDN Recurrent Window:
// Grid: (h_v), Block: (128, 4) = 512 threads/block.
// 1. Loads state[head][0..127][col] ONCE with 100% coalesced 128B GDDR7 cache lines into 32 registers/thread.
// 2. Runs all `batch` recurrent steps in registers (with smem Q/K/V reuse).
// 3. When z != nullptr && gamma != nullptr, fuses RMSNorm(o)*gamma*sigmoid(z) directly into `out` (zero intermediate traffic!).
// 4. Stores state back ONCE with 100% coalesced 128B writes.
__global__ __launch_bounds__(512, 2) void gdn_recurrent_window_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ qkv,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ out,
                                                                      const float* __restrict__ z,
                                                                      const float* __restrict__ gamma,
                                                                      float eps,
                                                                      uint32_t batch,
                                                                      uint32_t qkv_stride,
                                                                      uint32_t key_dim,
                                                                      uint32_t h_v,
                                                                      uint32_t ratio_v_per_k,
                                                                      bool write_state) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];
    __shared__ float smem_norm[4];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const bool fuse_norm_gate = (out != nullptr && z != nullptr && gamma != nullptr);
    const float gamma_col = fuse_norm_gate ? gamma[col] : 0.0f;

    for (uint32_t t = 0; t < batch; ++t) {
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (rg == 0) smem_q[col] = qt[static_cast<size_t>(qh) * S + col];
        else if (rg == 1) smem_k[col] = qt[key_dim + static_cast<size_t>(qh) * S + col];
        else if (rg == 2) smem_v[col] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][col] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
        const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }

        if (out != nullptr) {
            smem_attn[rg][col] = attn_part;
            __syncthreads();
            float o_col = 0.0f;
            if (rg == 0) {
                o_col = (smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col])
                        * 0.08838834764831844f;
                if (fuse_norm_gate) {
                    const float sq = warp_sum(o_col * o_col);
                    if ((col & 31u) == 0) smem_norm[col >> 5] = sq;
                } else {
                    out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
                }
            }
            if (fuse_norm_gate) {
                __syncthreads();
                if (rg == 0) {
                    const float total = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
                    const float inv_rms = rsqrtf(total * (1.0f / 128.0f) + eps);
                    const size_t base = (static_cast<size_t>(t) * h_v + head) * S + col;
                    out[base] = (o_col * inv_rms * gamma_col) * sigmoidf(z[base]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Stage 3B + Top-3 Branching Tree: 4-CTA/head Batched GDN Recurrent Window.
// Templated on HasBranch so linear verify (HasBranch=false) keeps exact 2 KB smem & zero overhead,
// while 2-branch tree verify (HasBranch=true) forks at t==0 using 16 KB smem_fork (still 4 blocks/SM!).
template <bool HasBranch>
__global__ __launch_bounds__(128, 4) void gdn_recurrent_window_4cta_kernel(float* __restrict__ state,
                                                                           const float* __restrict__ qkv,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           float* __restrict__ raw_out,
                                                                           uint32_t batch,
                                                                           uint32_t qkv_stride,
                                                                           uint32_t key_dim,
                                                                           uint32_t h_v,
                                                                           uint32_t ratio_v_per_k,
                                                                           bool write_state,
                                                                           uint32_t branch_split) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];
    __shared__ float smem_attn[4][32];
    __shared__ float smem_fork[HasBranch ? 32 : 1][HasBranch ? 4 : 1][HasBranch ? 32 : 1];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    for (uint32_t t = 0; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    s_reg[r] = smem_fork[r][rg][c_local];
                }
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (raw_out != nullptr) {
            smem_q[row_base + c_local] = qt[static_cast<size_t>(qh) * S + row_base + c_local];
        }
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (raw_out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    smem_fork[r][rg][c_local] = s_reg[r];
                }
            }
        }

        if (raw_out != nullptr) {
            smem_attn[rg][c_local] = attn_part;
            __syncthreads();
            if (rg == 0) {
                const float o_col = (smem_attn[0][c_local] + smem_attn[1][c_local] +
                                     smem_attn[2][c_local] + smem_attn[3][c_local]) * 0.08838834764831844f;
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
            }
        }
        if (t + 1u < batch) __syncthreads();
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Single-launch 4-CTA/head ReplaySSM deferred commit across all 30 GDN layers!
// Grid: (4 * h_v, num_gdn_layers), Block: (32, 4) = 128 threads (4 blocks/SM, 100% coalesced 128B warp R/W!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_kernel(float* __restrict__ state_base,
                                                                       uint64_t state_layer_stride_floats,
                                                                       const float* __restrict__ verify_qkv,
                                                                       const float* __restrict__ verify_gate,
                                                                       const float* __restrict__ verify_beta,
                                                                       uint32_t max_window,
                                                                       uint32_t accepted,
                                                                       uint32_t qkv_stride,
                                                                       uint32_t key_dim,
                                                                       uint32_t h_v,
                                                                       uint32_t ratio_v_per_k,
                                                                       uint32_t branch_b_start) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];

    float* head_state = state_base + static_cast<size_t>(g) * state_layer_stride_floats
                      + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    for (uint32_t t = 0; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        // All 128 threads cooperatively load the 128-element K vector (4 warps x 32!)
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            s_reg[r] = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
    }
}

// ============================================================================
// Phase 9B: Zero-Barrier Transposed FP16 GDN Recurrent State Kernels
// State layout: S[h_v][dv=128][dk=128] stored as FP16 (__half, 10 mantissa bits).
// Each warp owns 4 contiguous dv rows (128 halves = 256 B/row = 32 lanes x uint2).
// Every k^T S and q^T S reduction is a pure warp shuffle -> 0 SMEM, 0 __syncthreads(),
// 100% coalesced 256B warp loads/stores, ALL arithmetic in pure FP32!
// ============================================================================
__device__ __forceinline__ float4 unpack_f16x4_u2_f32x4(uint2 u) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 pack_f32x4_f16x4_u2(float4 v) {
    return make_uint2(pack_f32x2_f16x2_u32(v.x, v.y), pack_f32x2_f16x2_u32(v.z, v.w));
}

template <bool HasBranch>
__global__ __launch_bounds__(128, 6) void gdn_recurrent_window_f16_kernel(
    uint16_t* __restrict__ state_f16,
    const float* __restrict__ qkv,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ raw_out,
    uint32_t batch,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state,
    uint32_t branch_split
) {
    constexpr uint32_t S = 128u;
    constexpr float kQScale = 0.08838834764831844f;
    const uint32_t head = blockIdx.x >> 3;
    const uint32_t vtile = blockIdx.x & 7u;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dv0 = vtile * 16u + wid * 4u;
    const uint32_t qh = head / ratio_v_per_k;

    uint16_t* row_base = state_f16 + (static_cast<size_t>(head) * S + dv0) * S;
    pdl_wait();
    float4 s[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 raw = reinterpret_cast<const uint2*>(row_base + static_cast<size_t>(r) * S)[lane];
        s[r] = unpack_f16x4_u2_f32x4(raw);
    }

    float4 fork_s[HasBranch ? 4 : 1];
    if constexpr (HasBranch) {
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) fork_s[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) s[r] = fork_s[r];
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        const float4 kv = reinterpret_cast<const float4*>(qt + key_dim + static_cast<size_t>(qh) * S)[lane];
        const float4 vv = *reinterpret_cast<const float4*>(qt + 2u * key_dim + static_cast<size_t>(head) * S + dv0);
        const float4 qv = (raw_out != nullptr)
            ? reinterpret_cast<const float4*>(qt + static_cast<size_t>(qh) * S)[lane]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];

        float o_val[4];
        const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float sx = s[r].x * g_val;
            const float sy = s[r].y * g_val;
            const float sz = s[r].z * g_val;
            const float sw = s[r].w * g_val;
            const float kv_r = warp_sum(fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w))));
            const float d_r = (v_arr[r] - kv_r) * b_val;
            s[r].x = fmaf(kv.x, d_r, sx);
            s[r].y = fmaf(kv.y, d_r, sy);
            s[r].z = fmaf(kv.z, d_r, sz);
            s[r].w = fmaf(kv.w, d_r, sw);
            if (raw_out != nullptr) {
                o_val[r] = warp_sum(fmaf(s[r].x, qv.x, fmaf(s[r].y, qv.y, fmaf(s[r].z, qv.z, s[r].w * qv.w)))) * kQScale;
            }
        }
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) fork_s[r] = s[r];
            }
        }
        if (raw_out != nullptr && lane == 0u) {
            *reinterpret_cast<float4*>(raw_out + (static_cast<size_t>(t) * h_v + head) * S + dv0) =
                make_float4(o_val[0], o_val[1], o_val[2], o_val[3]);
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            reinterpret_cast<uint2*>(row_base + static_cast<size_t>(r) * S)[lane] = pack_f32x4_f16x4_u2(s[r]);
        }
    }
    pdl_trigger();
}

__global__ __launch_bounds__(128, 6) void gdn_commit_all_layers_f16_kernel(
    uint16_t* __restrict__ state_base_f16,
    uint64_t state_layer_stride_halves,
    const float* __restrict__ verify_qkv,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t accepted,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    uint32_t branch_b_start
) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 3;
    const uint32_t vtile = blockIdx.x & 7u;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dv0 = vtile * 16u + wid * 4u;
    const uint32_t qh = head / ratio_v_per_k;

    uint16_t* row_base = state_base_f16 + static_cast<size_t>(g) * state_layer_stride_halves
                       + (static_cast<size_t>(head) * S + dv0) * S;
    float4 s[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 raw = reinterpret_cast<const uint2*>(row_base + static_cast<size_t>(r) * S)[lane];
        s[r] = unpack_f16x4_u2_f32x4(raw);
    }

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        const float4 kv = reinterpret_cast<const float4*>(qt + key_dim + static_cast<size_t>(qh) * S)[lane];
        const float4 vv = *reinterpret_cast<const float4*>(qt + 2u * key_dim + static_cast<size_t>(head) * S + dv0);
        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float sx = s[r].x * g_val;
            const float sy = s[r].y * g_val;
            const float sz = s[r].z * g_val;
            const float sw = s[r].w * g_val;
            const float kv_r = warp_sum(fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w))));
            const float d_r = (v_arr[r] - kv_r) * b_val;
            s[r].x = fmaf(kv.x, d_r, sx);
            s[r].y = fmaf(kv.y, d_r, sy);
            s[r].z = fmaf(kv.z, d_r, sz);
            s[r].w = fmaf(kv.w, d_r, sw);
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        reinterpret_cast<uint2*>(row_base + static_cast<size_t>(r) * S)[lane] = pack_f32x4_f16x4_u2(s[r]);
    }
}

// 1 block of 128 threads per (value head h = blockIdx.x, token b = blockIdx.y).
__global__ void gdn_out_norm_gate_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         uint32_t h_v,
                                         uint32_t head_dim,
                                         float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * h_v + h) * head_dim;
    const float g_w = (tid < head_dim) ? gamma[tid] : 0.0f;
    pdl_wait();
    const float x = (tid < head_dim) ? attn[base + tid] : 0.0f;
    float sum_sq = x * x;
    __shared__ float smem[4];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 4u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    if (tid < head_dim) {
        const float norm_x = x * inv_rms * g_w;
        out[base + tid] = norm_x * sigmoidf(z[base + tid]);
    }
    pdl_trigger();
}

// Phase 7C: Fused GDN output RMSNorm * sigmoid(z) -> per-token FP8-E4M3 + scale.
// 1 CTA of 256 threads (8 warps) per token b = blockIdx.x; handles head_dim == 128, h_v <= 32.
// Keeps gamma[128] and all gated outputs in registers (0 SMEM spills, 100% coalesced loads + uint32 stores).
template <bool kBf16Z>
__global__ void __launch_bounds__(256, 4)
gdn_out_norm_gate_to_fp8_kernel(const float* __restrict__ attn,
                                const void* __restrict__ z,
                                const float* __restrict__ gamma,
                                uint8_t* __restrict__ dst_fp8,
                                float* __restrict__ dst_scales,
                                uint32_t h_v,
                                float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    const size_t tok_base = static_cast<size_t>(b) * h_v * 128u;

    pdl_wait();
    float4 v_reg[4];
    float tmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            const float4 a = reinterpret_cast<const float4*>(attn + h_base)[lane];
            float4 zv;
            if constexpr (kBf16Z) {
                const uint2 zr = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(z) + h_base)[lane];
                const float2 z01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.x));
                const float2 z23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.y));
                zv = make_float4(z01.x, z01.y, z23.x, z23.y);
            } else {
                zv = reinterpret_cast<const float4*>(static_cast<const float*>(z) + h_base)[lane];
            }
            float sum_sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sum_sq = warp_sum(sum_sq);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
            float4 outv;
            outv.x = a.x * inv_rms * g.x * sigmoidf(zv.x);
            outv.y = a.y * inv_rms * g.y * sigmoidf(zv.y);
            outv.z = a.z * inv_rms * g.z * sigmoidf(zv.z);
            outv.w = a.w * inv_rms * g.w * sigmoidf(zv.w);
            v_reg[k] = outv;
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(outv.x), fabsf(outv.y)),
                                     fmaxf(fabsf(outv.z), fabsf(outv.w))));
        }
    }

    tmax = warp_max(tmax);
    __shared__ float s_wmax[8];
    __shared__ float s_inv_scale;
    if (lane == 0u) s_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0u) {
        float bm = (lane < 8u) ? s_wmax[lane] : 0.0f;
        bm = warp_max(bm);
        if (lane == 0u) {
            const float scale = fmaxf(bm * (1.0f / 448.0f), 1e-30f);
            dst_scales[b] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_s = s_inv_scale;

#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            const float4 outv = v_reg[k];
            const uint16_t lo = f32x2_to_fp8x2_u16(outv.x * inv_s, outv.y * inv_s);
            const uint16_t hi = f32x2_to_fp8x2_u16(outv.z * inv_s, outv.w * inv_s);
            reinterpret_cast<uint32_t*>(dst_fp8 + h_base)[lane] =
                static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        }
    }
    pdl_trigger();
}

// ============================================================================
// Chunk-64 32x32 Schur-Complement WY GDN Prefill (Blackwell / Ampere / Ada)
//   - gdn_wy_prep_kernel:          Grid (h_v, n_chunks), Block 128, 33.5 KiB SMEM, 0 spills
//   - gdn_wy_state_and_out_kernel: Grid (h_v, 4),        Block 256, 28.9 KiB SMEM, 0 spills
// Preserves Extensa's global FP32 state layout [h_v, K=128, V=128] via coalesced SMEM
// transpose once on load and once on store per prefill tile.
// ============================================================================
struct GdnWyScratchLayout {
    uint32_t n_chunks{0};
    uint32_t c_pad{0};
    uint64_t off_W{0};
    uint64_t off_U{0};
    uint64_t off_Q{0};
    uint64_t off_K{0};
    uint64_t off_M{0};
    uint64_t off_G{0};
    uint64_t total_bytes{0};

    static GdnWyScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 63u) / 64u;
        L.c_pad = L.n_chunks * 64u;
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t mat_bytes = static_cast<uint64_t>(h_v) * L.c_pad * 128ull * sizeof(__nv_bfloat16);
        const uint64_t mqk_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * 64ull * 64ull * sizeof(__nv_bfloat16);
        const uint64_t gl_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(float);
        uint64_t off = 0;
        L.off_W = off; off = align256(off + mat_bytes);
        L.off_U = off; off = align256(off + mat_bytes);
        L.off_Q = off; off = align256(off + mat_bytes);
        L.off_K = off; off = align256(off + mat_bytes);
        L.off_M = off; off = align256(off + mqk_bytes);
        L.off_G = off; off = align256(off + gl_bytes);
        L.total_bytes = off;
        return L;
    }
};

union GdnWyPrepSmem {
    struct QkView {
        alignas(16) __nv_bfloat16 s_q[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k[64][132];   // 16,896 B (offset 16,896)
    } qk;
    struct AkView {
        alignas(16) float         s_A[64][66];    // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k2[64][132];  // 16,896 B (offset 16,896)
    } ak;
    struct InvView {
        alignas(16) float         s_A2[64][66];   // 16,896 B (offset 0)
        alignas(16) float         s_T[64][66];    // 16,896 B (offset 16,896)
    } inv;
    struct SchurView {
        alignas(16) __nv_bfloat16 s_T00t[32][34]; //  2,176 B
        alignas(16) __nv_bfloat16 s_T11[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_A10[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_Bt[32][34];   //  2,176 B (8,704 B total <= 16,896 B)
        alignas(16) uint8_t       pad_to_16896[16896 - 8704];
        alignas(16) float         s_T_keep[64][66]; // EXACT offset 16,896!
    } schur;
    struct MmView {
        alignas(16) __nv_bfloat16 s_x[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_Tbf[64][68];  //  8,704 B (offset 16,896)
    } mm;
};

static_assert(sizeof(GdnWyPrepSmem) == 33792u, "GdnWyPrepSmem must stay 33,792 B");
static_assert(offsetof(GdnWyPrepSmem::QkView, s_k) == 16896u, "QkView::s_k offset");
static_assert(offsetof(GdnWyPrepSmem::AkView, s_k2) == 16896u, "AkView::s_k2 offset");
static_assert(offsetof(GdnWyPrepSmem::InvView, s_T) == 16896u, "InvView::s_T offset");
static_assert(offsetof(GdnWyPrepSmem::SchurView, s_T_keep) == 16896u, "SchurView::s_T_keep offset");
static_assert(offsetof(GdnWyPrepSmem::MmView, s_Tbf) == 16896u, "MmView::s_Tbf offset");

__global__ __launch_bounds__(128, 2) void gdn_wy_prep_kernel(
    const float* __restrict__ qkv,         // [batch, qkv_stride] (post-conv FP32, pre-L2-norm)
    const float* __restrict__ alpha,       // [batch, h_v] (raw a)
    const float* __restrict__ beta_in,     // [batch, h_v] (raw b)
    const float* __restrict__ dt_bias,     // [h_v]
    const float* __restrict__ a_negexp,    // [h_v] (-exp(A_log))
    __nv_bfloat16* __restrict__ W_chunk,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,      // [h_v, n_chunks, 64, 64]
    float* __restrict__ G_last,            // [h_v, n_chunks]
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepSmem sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const uint32_t vh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const uint32_t b0 = ch * 64u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const float nA = a_negexp[vh];
    const float dtb = dt_bias[vh];
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load FP32 Q, K from post-conv qkv, L2-normalize (+ kQScale on Q), compute beta & g_t.
    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            const float* row = qkv + static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = reinterpret_cast<const float4*>(row + static_cast<size_t>(kh) * 128u)[lane];
            const float4 kv = reinterpret_cast<const float4*>(row + key_dim + static_cast<size_t>(kh) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            qsq = warp_sum(qsq);
            ksq = warp_sum(ksq);
            const float qi = rsqrtf(qsq + eps) * kQScale;
            const float ki = rsqrtf(ksq + eps);
            const __nv_bfloat162 qout0 = __floats2bfloat162_rn(qv.x * qi, qv.y * qi);
            const __nv_bfloat162 qout1 = __floats2bfloat162_rn(qv.z * qi, qv.w * qi);
            const __nv_bfloat162 kout0 = __floats2bfloat162_rn(kv.x * ki, kv.y * ki);
            const __nv_bfloat162 kout1 = __floats2bfloat162_rn(kv.z * ki, kv.w * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qout0), *reinterpret_cast<const uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kout0), *reinterpret_cast<const uint32_t*>(&kout1));
            if (lane == 0) {
                const size_t off = static_cast<size_t>(b0 + t) * h_v + vh;
                const float b_raw = beta_in[off];
                const float a_raw = alpha[off];
                s_beta[t] = sigmoidf(b_raw);
                const float sp_in = a_raw + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[t] = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) {
                s_beta[t] = 0.0f;
                s_G[t] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) {
            acc += s_G[t];
            s_G[t] = acc;
        }
        const float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[static_cast<size_t>(vh) * n_chunks + ch] = expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = static_cast<size_t>(vh) * c_pad + b0;

    // 2. Write Q_scaled, K_scaled, and K_be (staged into W_chunk).
    for (int t = wid; t < 64; t += 4) {
        const float eg = (t < nb) ? expf(s_G[t]) : 0.0f;
        const float egl = (t < nb) ? expf(G_end - s_G[t]) : 0.0f;
        const float be = (t < nb) ? (s_beta[t] * eg) : 0.0f;
        const uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[lane];
        const uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        const float2 qf0 = __bfloat1622float2(qp[0]);
        const float2 qf1 = __bfloat1622float2(qp[1]);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        const __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        const __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        const __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        const __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qs0), *reinterpret_cast<const uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&ks0), *reinterpret_cast<const uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }

    // 3. Causal intra-chunk attention matrix M_qk[64, 64] = (Q @ K^T) * exp(G[r] - G[c]) for c <= r.
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            const float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * expf(G_lo - s_G[col0])) : 0.0f;
            const float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * expf(G_lo - s_G[col1])) : 0.0f;
            const float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * expf(G_hi - s_G[col0])) : 0.0f;
            const float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    // 4. Strictly lower-triangular A[64, 64] into sm.ak.s_A (reuses s_q slot while s_k2 aliases s_k).
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo];
        const float B_hi = s_beta[r_hi];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 5. Parallel 32x32 Schur-Complement inversion T = (I + A)^-1.
    //    Step 5a: Invert T_00 (threads 0..31) & T_11 (threads 32..63) in parallel; zero T_01 (threads 64..127).
    if (tid < 32) {
        const int s = tid;
        const int nb0 = (nb < 32) ? nb : 32;
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb0 ? s + 1 : nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        const int s = tid;
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb ? s + 1 : nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        const int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) {
            sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5b: Stage A_10[32, 32] in registers before reusing s_A2 as sm.schur (s_T_keep untouched!).
    float a10_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        sm.schur.s_A10[r][c] = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c] = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    // Step 5c: B = A_10 @ T_00 via Tensor Cores -> store B^T into sm.schur.s_Bt.
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
            sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
            sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    // Step 5d: T_10 = -T_11 @ B -> write into s_T_keep[32..63][0..31].
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Compact FP32 s_T -> BF16 sm.mm.s_Tbf (via sm.mm.s_x so offset-16896 copy is race-free).
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) =
            __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) =
            *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

    // 6. WY Factors: W_chunk = T @ K_be (pass=0), U_tilde = T @ (beta * V) (pass=1).
    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(
                        W_chunk + (head_tok_off + t) * 128u + dh * 64)[lane];
                    sm.mm.s_x[lane * 2 + 0][t] = v2.x;
                    sm.mm.s_x[lane * 2 + 1][t] = v2.y;
                } else if (t < nb) {
                    const float* vrow = qkv + static_cast<size_t>(b0 + t) * qkv_stride
                                      + 2u * key_dim + static_cast<size_t>(vh) * 128u + dh * 64;
                    const float bt = s_beta[t];
                    const float2 vf = *reinterpret_cast<const float2*>(vrow + lane * 2);
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            const int r0 = wid * 16;
            const int r_lo = r0 + grp;
            const int r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                const int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int ko = ki * 16;
                    if (ko > r0 + 15) break;
                    const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                const int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128u + col) =
                    __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128u + col) =
                    __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

// Stage 2 (Legacy Chunk-64 BF16): V_TILE=32 WY State Carry & Output.
// Grid: dim3(h_v, 4), Block: 256 (8 warps = 2 V-halves of 16 dims x 4 warps).
// SMEM: 8,448 + 4,224 + 16,896 = 29,568 B (28.9 KiB <= 48 KiB; 3 CTAs/SM on RTX 5060).
template <bool kFp16TransposedState>
__global__ __launch_bounds__(256, 3) void gdn_wy_state_and_out_kernel(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    void* __restrict__ state_void,      // FP32 [h_v, K=128, V=128] or FP16 [h_v, V=128, K=128]
    float* __restrict__ out,            // [batch, h_v * 128] FP32 (optional; nullptr for state-only)
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];   //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];   //  4,224 B
    union {
        alignas(16) __nv_bfloat16 s_Kt[128][66];            // 16,896 B
        alignas(16) float         s_trans[128][33];         // 16,896 B (coalesced [K,V] <-> [V,K] transpose)
    } __shared__ u_kt;

    if (n_chunks == 0u) return;

    const uint32_t vh = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int vh_loc = wid >> 2;  // 0..1
    const int wid4 = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_tile_base = static_cast<int>(blockIdx.y) * 32;
    const int v0 = v_tile_base + vh_loc * 16;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    float S[4][4];
    if constexpr (kFp16TransposedState) {
        const __half* head_f16 = static_cast<const __half*>(state_void)
                               + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_tile_base)) * 128u;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(head_f16 + static_cast<size_t>(v_lo_loc) * 128u + kc));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(head_f16 + static_cast<size_t>(v_hi_loc) * 128u + kc));
            S[kt][0] = f01.x;
            S[kt][1] = f01.y;
            S[kt][2] = f23.x;
            S[kt][3] = f23.y;
        }
    } else {
        // 1. Coalesced load of Extensa state[vh, K=0..127, V=v_tile_base..v_tile_base+31] -> transposed S[4][4]
        float* head_state = static_cast<float*>(state_void) + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
        for (int k = wid; k < 128; k += 8) {
            u_kt.s_trans[k][lane] = head_state[static_cast<size_t>(k) * 128u + lane];
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            S[kt][0] = u_kt.s_trans[kc][v_lo_loc];
            S[kt][1] = u_kt.s_trans[kc + 1][v_lo_loc];
            S[kt][2] = u_kt.s_trans[kc][v_hi_loc];
            S[kt][3] = u_kt.s_trans[kc + 1][v_hi_loc];
        }
        __syncthreads();
    }

    const size_t head_tok_base = static_cast<size_t>(vh) * c_pad;
    const int r0 = wid4 * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r0 + grp + 8;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t b0 = ch * 64u;
        const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

        // Stage BF16 copy of S[V_half=16, K=128] into s_S and cooperatively preload K_scaled^T[128, 64].
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc]) = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        for (int t = wid; t < 64; t += 8) {
            const uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128u)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            u_kt.s_Kt[lane * 4 + 0][t] = kp[0];
            u_kt.s_Kt[lane * 4 + 1][t] = kp[1];
            u_kt.s_Kt[lane * 4 + 2][t] = kp[2];
            u_kt.s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // U = U_tilde - W_chunk @ S^T -> store transposed into s_Ut[vh_loc][16][66].
        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128u;
            float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128u + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128u + v0;
            const float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            const float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            const float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            const float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            const float mlo = (r_lo < nb) ? 1.0f : 0.0f;
            const float mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // O = Q_scaled @ S^T + M_qk @ U -> write FP32 out[batch, h_v * 128].
        if (out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128u;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                float* out_lo = out + (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_lo + t4 * 2) = make_float2(o0[0], o0[1]);
                *reinterpret_cast<float2*>(out_lo + 8 + t4 * 2) = make_float2(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                float* out_hi = out + (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_hi + t4 * 2) = make_float2(o0[2], o0[3]);
                *reinterpret_cast<float2*>(out_hi + 8 + t4 * 2) = make_float2(o1[2], o1[3]);
            }
        }

        // S = G_last * S + U^T @ K_scaled (FP32 accumulation in registers!).
        const float gl = G_last[static_cast<size_t>(vh) * n_chunks + ch];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl;
            S[kt][1] *= gl;
            S[kt][2] *= gl;
            S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kr = wid4 * 32 + kt * 8 + grp;
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        __syncthreads();
    }

    // 2. Store final FP32 S[4][4] back to global state.
    if (write_state) {
        if constexpr (kFp16TransposedState) {
            __half* head_f16 = static_cast<__half*>(state_void)
                             + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_tile_base)) * 128u;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wid4 * 32 + kt * 8 + t4 * 2;
                const uint32_t p01 = pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
                const uint32_t p23 = pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
                *reinterpret_cast<uint32_t*>(head_f16 + static_cast<size_t>(v_lo_loc) * 128u + kc) = p01;
                *reinterpret_cast<uint32_t*>(head_f16 + static_cast<size_t>(v_hi_loc) * 128u + kc) = p23;
            }
        } else {
            float* head_state = static_cast<float*>(state_void) + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wid4 * 32 + kt * 8 + t4 * 2;
                u_kt.s_trans[kc][v_lo_loc] = S[kt][0];
                u_kt.s_trans[kc + 1][v_lo_loc] = S[kt][1];
                u_kt.s_trans[kc][v_hi_loc] = S[kt][2];
                u_kt.s_trans[kc + 1][v_hi_loc] = S[kt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = wid; k < 128; k += 8) {
                head_state[static_cast<size_t>(k) * 128u + lane] = u_kt.s_trans[k][lane];
            }
        }
    }
}

// ============================================================================
// Phase 8B: 2-Pass Chunk-32 Split-FP16 + 2x-Rate GeForce f16 Cross-Term WY GDN Prefill
//   - Pass 1 (`gdn_wy_prep_v2_kernel`): Grid (h_k, n_chunks), Block 128 (33.4 KiB SMEM, 3 CTAs/SM).
//     Computes QK = Q @ K^T and KK = K @ K^T ONCE per key head via split-FP16 + f16-acc cross terms,
//     solves 32x32 T = (I + A)^-1 in pure FP32 per value head, writes compact 8,960 B GdnWyChunkRec
//     (4x smaller scratch than legacy Chunk-64, zero W/U/Q_scaled/K_scaled DRAM materialization!).
//   - Pass 2 (`gdn_wy_scan_v2_kernel`): Grid (4, h_v) [same head's 4 V-tiles share L2 in same wave!],
//     Block 128 (33.5 KiB SMEM, 3 CTAs/SM on Ampere/Ada/Blackwell).
//     Keeps S[32][128] register-resident in FP32 MMA accumulators, uses 16B XOR-swizzled SMEM + ldmatrix
//     (including hardware .trans for K^T) + volatile global prefetch + 2x-rate f16 cross terms -> <1e-5 parity!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gdn_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_m16n8k16_f16_accf16(
    uint32_t& c0, uint32_t& c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#else
// Keep pre-sm_80 software MMA fallback out-of-line so sm_61/sm_75 compile in ~2s instead of unrolling 50K+ PTX ops!
__device__ __noinline__ void gdn_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __noinline__ void mma_m16n8k16_f16_accf16(
    uint32_t& c0, uint32_t& c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&c0));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&c1));
    mma_m16n8k16_f16(f01.x, f01.y, f23.x, f23.y, a0, a1, a2, a3, b0, b1);
    c0 = pack_f32x2_f16x2_u32(f01.x, f01.y);
    c1 = pack_f32x2_f16x2_u32(f23.x, f23.y);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t gdn_smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void gdn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void gdn_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void gdn_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}
#endif

__device__ __forceinline__ int swiz128(int r, int c) {
    return (c & 7) | (((c >> 3) ^ (r & 7)) << 3);
}

__device__ __forceinline__ int swiz32(int r, int c) {
    return (c & 7) | (((c >> 3) ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ void load_a_128(
    const __half (&tile)[32][128], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdn_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_128(
    const __half (&tile)[32][128], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdn_ldmatrix_x2(b0, b1, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_128_trans(
    const __half (&tile)[32][128], int to, int kc, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = to + (lane & 15);
    gdn_ldmatrix_x2_trans(b0, b1, &tile[lr][swiz128(lr, kc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const __half h00 = tile[to + t4 * 2][swiz128(to + t4 * 2, kc + grp)];
    const __half h01 = tile[to + t4 * 2 + 1][swiz128(to + t4 * 2 + 1, kc + grp)];
    const __half h10 = tile[to + 8 + t4 * 2][swiz128(to + 8 + t4 * 2, kc + grp)];
    const __half h11 = tile[to + 8 + t4 * 2 + 1][swiz128(to + 8 + t4 * 2 + 1, kc + grp)];
    const __half2 p0 = __halves2half2(h00, h01);
    const __half2 p1 = __halves2half2(h10, h11);
    b0 = *reinterpret_cast<const uint32_t*>(&p0);
    b1 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
}

__device__ __forceinline__ void load_a_32(
    const __half (&tile)[32][32], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdn_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_32(
    const __half (&tile)[32][32], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdn_ldmatrix_x2(b0, b1, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ float2 ld_global_nc_f2(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float2 v;
    asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void gdn_pow2_scale(float max_abs, float& out_scale, float& out_inv_scale) {
    if (max_abs <= 1e-30f) {
        out_scale = 1.0f;
        out_inv_scale = 1.0f;
        return;
    }
    const int bits = __float_as_int(max_abs);
    const int true_exp = ((bits >> 23) & 0xFF) - 127;
    // Scale max_abs into [4.0, 8.0) -> exact power of 2, guarantees f16-acc cross sum <= 8192 << 65504!
    int shift = 2 - true_exp;
    if (shift > 100) shift = 100;
    if (shift < -100) shift = -100;
    out_scale = __int_as_float((shift + 127) << 23);
    out_inv_scale = __int_as_float((-shift + 127) << 23);
}

__device__ __forceinline__ void gdn_split_f16_elem(float x, __half& hi, __half& lo) {
    const __half h = __float2half(x);
    const float hf = __half2float(h);
    hi = h;
    lo = __float2half((x - hf) * 1024.0f);
}

__device__ __forceinline__ void gdn_split_f16_pair(float a, float b, uint32_t& hi_u32, uint32_t& lo_u32) {
    const __half ha = __float2half(a);
    const __half hb = __float2half(b);
    const __half2 h2 = __halves2half2(ha, hb);
    const float2 hf = __half22float2(h2);
    const __half2 l2 = __halves2half2(__float2half((a - hf.x) * 1024.0f),
                                      __float2half((b - hf.y) * 1024.0f));
    hi_u32 = *reinterpret_cast<const uint32_t*>(&h2);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&l2);
}

__device__ __forceinline__ void gdn_split_f16_vec4(float4 v, uint2& hi_out, uint2& lo_out) {
    gdn_split_f16_pair(v.x, v.y, hi_out.x, lo_out.x);
    gdn_split_f16_pair(v.z, v.w, hi_out.y, lo_out.y);
}

__device__ __forceinline__ void gdn_fold_cross_f16(
    float& d0, float& d1, float& d2, float& d3, uint32_t c0, uint32_t c1
) {
    constexpr float kLoScale = 1.0f / 1024.0f;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&c0));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&c1));
    d0 = fmaf(f01.x, kLoScale, d0);
    d1 = fmaf(f01.y, kLoScale, d1);
    d2 = fmaf(f23.x, kLoScale, d2);
    d3 = fmaf(f23.y, kLoScale, d3);
}

struct alignas(16) GdnWyV2Header {
    const float* qkv;
    uint32_t batch;
    uint32_t n_chunks;
    uint32_t qkv_stride;
    uint32_t key_dim;
    uint32_t h_k;
    uint32_t h_v;
    uint32_t ratio_v_per_k;
    uint32_t pad[55];
};
static_assert(sizeof(GdnWyV2Header) == 256u, "GdnWyV2Header must be 256 B");

struct alignas(16) GdnWyChunkRec {
    __half t_hi[32][32];       // 2,048 B
    __half t_lo[32][32];       // 2,048 B
    __half p_hi[32][32];       // 2,048 B
    __half p_lo[32][32];       // 2,048 B
    float  beta[32];           //   128 B
    float  exp_G[32];          //   128 B
    float  exp_Glast_m_G[32];  //   128 B
    float  inv_norm_q[32];     //   128 B (1 / ||q||, WITHOUT kQScale)
    float  inv_norm_k[32];     //   128 B (1 / ||k||)
    float  G_last;             //     4 B
    float  t_inv_scale;        //     4 B
    float  p_inv_scale;        //     4 B
    int32_t nb;                //     4 B
    uint32_t pad[28];          //   112 B
};
static_assert(sizeof(GdnWyChunkRec) == 8960u, "GdnWyChunkRec must be 8,960 B (128B aligned)");

struct GdnWyV2ScratchLayout {
    uint32_t n_chunks{0};
    uint64_t off_recs{256ull};
    uint64_t total_bytes{0};

    static GdnWyV2ScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyV2ScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 31u) / 32u;
        L.off_recs = sizeof(GdnWyV2Header);
        const uint64_t rec_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(GdnWyChunkRec);
        L.total_bytes = (L.off_recs + rec_bytes + 255ull) & ~255ull;
        return L;
    }
};

union GdnWyPrepV2Smem {
    struct QkView {
        alignas(16) __half q_hi[32][128];  //  8,192 B
        alignas(16) __half q_lo[32][128];  //  8,192 B
        alignas(16) __half k_hi[32][128];  //  8,192 B
        alignas(16) __half k_lo[32][128];  //  8,192 B
    } qk;
    struct SolveView {
        alignas(16) float s_QK[32][33];    //  4,224 B
        alignas(16) float s_KK[32][33];    //  4,224 B
        alignas(16) float s_A[32][33];     //  4,224 B
        alignas(16) float s_T[32][33];     //  4,224 B
        alignas(16) float s_P[32][33];     //  4,224 B
    } solve;
};
static_assert(sizeof(GdnWyPrepV2Smem) == 32768u, "GdnWyPrepV2Smem must be 32,768 B");

__global__ __launch_bounds__(128, 3) void gdn_wy_prep_v2_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_negexp,
    GdnWyV2Header* __restrict__ hdr,
    GdnWyChunkRec* __restrict__ recs,
    uint32_t batch,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepV2Smem sm;
    __shared__ float s_inv_q[32];
    __shared__ float s_inv_k[32];
    __shared__ float s_beta[32];
    __shared__ float s_G[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGl[32];
    __shared__ float s_wmax[4];
    __shared__ float s_G_end;
    __shared__ float s_G_last;
    __shared__ float s_t_scale;
    __shared__ float s_t_inv_scale;
    __shared__ float s_p_scale;
    __shared__ float s_p_inv_scale;

    const uint32_t kh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const int tid = static_cast<int>(threadIdx.x);
    if (kh == 0u && ch == 0u && tid == 0) {
        hdr->qkv = qkv;
        hdr->batch = batch;
        hdr->n_chunks = n_chunks;
        hdr->qkv_stride = qkv_stride;
        hdr->key_dim = key_dim;
        hdr->h_k = h_k;
        hdr->h_v = h_v;
        hdr->ratio_v_per_k = ratio_v_per_k;
    }

    const uint32_t b0 = ch * 32u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 32u) ? static_cast<int>(batch - b0) : 32;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load FP32 Q & K ONCE per key head, L2-normalize, scale by 4.0f (exact power of 2), split-FP16 into swizzled SMEM.
    for (int t = wid; t < 32; t += 4) {
        const int col = lane * 4;
        const int sw = swiz128(t, col);
        if (t < nb) {
            const float* row = qkv + static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = ld_global_nc_f4(row + static_cast<size_t>(kh) * 128u + col);
            const float4 kv = ld_global_nc_f4(row + key_dim + static_cast<size_t>(kh) * 128u + col);
            const float qsq = warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
            const float ksq = warp_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
            const float qi = rsqrtf(qsq + eps);
            const float ki = rsqrtf(ksq + eps);
            if (lane == 0) {
                s_inv_q[t] = qi;
                s_inv_k[t] = ki;
            }
            const float qs = qi * 4.0f;
            const float ks = ki * 4.0f;
            uint2 qhi, qlo, khi, klo;
            gdn_split_f16_vec4(make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs), qhi, qlo);
            gdn_split_f16_vec4(make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks), khi, klo);
            *reinterpret_cast<uint2*>(&sm.qk.q_hi[t][sw]) = qhi;
            *reinterpret_cast<uint2*>(&sm.qk.q_lo[t][sw]) = qlo;
            *reinterpret_cast<uint2*>(&sm.qk.k_hi[t][sw]) = khi;
            *reinterpret_cast<uint2*>(&sm.qk.k_lo[t][sw]) = klo;
        } else {
            if (lane == 0) {
                s_inv_q[t] = 0.0f;
                s_inv_k[t] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.qk.q_hi[t][sw]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.qk.q_lo[t][sw]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.qk.k_hi[t][sw]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.qk.k_lo[t][sw]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. Compute lower-triangular QK = Q_norm @ K_norm^T and KK = K_norm @ K_norm^T ONCE per key head!
    const int tm = wid >> 1;   // 0..1 (rows 0..15 or 16..31)
    const int cn = wid & 1;    // 0..1 (cols 0..15 or 16..31)
    const int r0 = tm * 16;
    const int c0 = cn * 16;
    float qk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (c0 <= r0 + 15) {
        uint32_t qkc0[2] = {0u, 0u}, qkc1[2] = {0u, 0u};
        uint32_t kkc0[2] = {0u, 0u}, kkc1[2] = {0u, 0u};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t qah0, qah1, qah2, qah3, qal0, qal1, qal2, qal3;
            uint32_t kah0, kah1, kah2, kah3, kal0, kal1, kal2, kal3;
            uint32_t kbh00, kbh01, kbl00, kbl01, kbh10, kbh11, kbl10, kbl11;
            load_a_128(sm.qk.q_hi, r0, ko, lane, qah0, qah1, qah2, qah3);
            load_a_128(sm.qk.q_lo, r0, ko, lane, qal0, qal1, qal2, qal3);
            load_a_128(sm.qk.k_hi, r0, ko, lane, kah0, kah1, kah2, kah3);
            load_a_128(sm.qk.k_lo, r0, ko, lane, kal0, kal1, kal2, kal3);
            load_b_128(sm.qk.k_hi, c0, ko, lane, kbh00, kbh01);
            load_b_128(sm.qk.k_lo, c0, ko, lane, kbl00, kbl01);
            load_b_128(sm.qk.k_hi, c0 + 8, ko, lane, kbh10, kbh11);
            load_b_128(sm.qk.k_lo, c0 + 8, ko, lane, kbl10, kbl11);

            gdn_mma_f16_f32(qk0[0], qk0[1], qk0[2], qk0[3], qah0, qah1, qah2, qah3, kbh00, kbh01);
            gdn_mma_f16_f32(qk1[0], qk1[1], qk1[2], qk1[3], qah0, qah1, qah2, qah3, kbh10, kbh11);
            mma_m16n8k16_f16_accf16(qkc0[0], qkc0[1], qah0, qah1, qah2, qah3, kbl00, kbl01);
            mma_m16n8k16_f16_accf16(qkc0[0], qkc0[1], qal0, qal1, qal2, qal3, kbh00, kbh01);
            mma_m16n8k16_f16_accf16(qkc1[0], qkc1[1], qah0, qah1, qah2, qah3, kbl10, kbl11);
            mma_m16n8k16_f16_accf16(qkc1[0], qkc1[1], qal0, qal1, qal2, qal3, kbh10, kbh11);

            gdn_mma_f16_f32(kk0[0], kk0[1], kk0[2], kk0[3], kah0, kah1, kah2, kah3, kbh00, kbh01);
            gdn_mma_f16_f32(kk1[0], kk1[1], kk1[2], kk1[3], kah0, kah1, kah2, kah3, kbh10, kbh11);
            mma_m16n8k16_f16_accf16(kkc0[0], kkc0[1], kah0, kah1, kah2, kah3, kbl00, kbl01);
            mma_m16n8k16_f16_accf16(kkc0[0], kkc0[1], kal0, kal1, kal2, kal3, kbh00, kbh01);
            mma_m16n8k16_f16_accf16(kkc1[0], kkc1[1], kah0, kah1, kah2, kah3, kbl10, kbl11);
            mma_m16n8k16_f16_accf16(kkc1[0], kkc1[1], kal0, kal1, kal2, kal3, kbh10, kbh11);
        }
        gdn_fold_cross_f16(qk0[0], qk0[1], qk0[2], qk0[3], qkc0[0], qkc0[1]);
        gdn_fold_cross_f16(qk1[0], qk1[1], qk1[2], qk1[3], qkc1[0], qkc1[1]);
        gdn_fold_cross_f16(kk0[0], kk0[1], kk0[2], kk0[3], kkc0[0], kkc0[1]);
        gdn_fold_cross_f16(kk1[0], kk1[1], kk1[2], kk1[3], kkc1[0], kkc1[1]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qk0[i] *= 0.0625f;
            qk1[i] *= 0.0625f;
            kk0[i] *= 0.0625f;
            kk1[i] *= 0.0625f;
        }
    }
    __syncthreads();  // sm.qk is now dead; switch union to sm.solve!

    {
        const int r_lo = r0 + grp;
        const int r_hi = r_lo + 8;
        const int col0 = c0 + t4 * 2;
        const int col2 = c0 + 8 + t4 * 2;
        sm.solve.s_QK[r_lo][col0] = qk0[0];
        sm.solve.s_QK[r_lo][col0 + 1] = qk0[1];
        sm.solve.s_QK[r_hi][col0] = qk0[2];
        sm.solve.s_QK[r_hi][col0 + 1] = qk0[3];
        sm.solve.s_QK[r_lo][col2] = qk1[0];
        sm.solve.s_QK[r_lo][col2 + 1] = qk1[1];
        sm.solve.s_QK[r_hi][col2] = qk1[2];
        sm.solve.s_QK[r_hi][col2 + 1] = qk1[3];

        sm.solve.s_KK[r_lo][col0] = kk0[0];
        sm.solve.s_KK[r_lo][col0 + 1] = kk0[1];
        sm.solve.s_KK[r_hi][col0] = kk0[2];
        sm.solve.s_KK[r_hi][col0 + 1] = kk0[3];
        sm.solve.s_KK[r_lo][col2] = kk1[0];
        sm.solve.s_KK[r_lo][col2 + 1] = kk1[1];
        sm.solve.s_KK[r_hi][col2] = kk1[2];
        sm.solve.s_KK[r_hi][col2 + 1] = kk1[3];
    }
    __syncthreads();

    // 3. For each value head sharing this key head: solve T=(I+A)^-1 in FP32, emit compact split-FP16 GdnWyChunkRec.
    for (uint32_t vr = 0u; vr < ratio_v_per_k; ++vr) {
        const uint32_t vh = kh * ratio_v_per_k + vr;
        const float nA = a_negexp[vh];
        const float dtb = dt_bias[vh];

        if (tid < 32) {
            if (tid < nb) {
                const size_t off = static_cast<size_t>(b0 + tid) * h_v + vh;
                s_beta[tid] = sigmoidf(beta_in[off]);
                const float sp_in = alpha[off] + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[tid] = nA * sp;
            } else {
                s_beta[tid] = 0.0f;
                s_G[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < nb; ++t) {
                acc += s_G[t];
                s_G[t] = acc;
            }
            const float gl = acc;
            for (int t = nb; t < 32; ++t) s_G[t] = gl;
            s_G_end = gl;
            s_G_last = expf(gl);
        }
        __syncthreads();

        if (tid < 32) {
            s_expG[tid] = (tid < nb) ? expf(s_G[tid]) : 0.0f;
            s_expGl[tid] = (tid < nb) ? expf(s_G_end - s_G[tid]) : 0.0f;
        }

        // Build strictly lower-triangular A[32, 32] and lower-triangular P[32, 32] + track p_max!
        float p_max_loc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = tid + k * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            const bool valid_p = (r < nb && c <= r);
            const float decay = valid_p ? expf(s_G[r] - s_G[c]) : 0.0f;
            const float pval = valid_p ? (kQScale * decay * sm.solve.s_QK[r][c]) : 0.0f;
            const float aval = (r < nb && c < r) ? (s_beta[r] * decay * sm.solve.s_KK[r][c]) : 0.0f;
            sm.solve.s_P[r][c] = pval;
            sm.solve.s_A[r][c] = aval;
            p_max_loc = fmaxf(p_max_loc, fabsf(pval));
        }
        p_max_loc = warp_max(p_max_loc);
        if (lane == 0) s_wmax[wid] = p_max_loc;
        __syncthreads();

        // Pure FP32 triangular inversion T = (I + A)^-1 (32 threads in warp 0 compute 32 columns in parallel).
        if (tid < 32) {
            const int s = tid;
            for (int r = 0; r < s; ++r) sm.solve.s_T[r][s] = 0.0f;
            const float diag = (s < nb) ? 1.0f : 0.0f;
            sm.solve.s_T[s][s] = diag;
            float t_max_loc = diag;
            for (int r = s + 1; r < nb; ++r) {
                float acc = 0.0f;
                for (int j = s; j < r; ++j) {
                    acc = fmaf(sm.solve.s_A[r][j], sm.solve.s_T[j][s], acc);
                }
                const float tv = -acc;
                sm.solve.s_T[r][s] = tv;
                t_max_loc = fmaxf(t_max_loc, fabsf(tv));
            }
            for (int r = (s + 1 > nb ? s + 1 : nb); r < 32; ++r) sm.solve.s_T[r][s] = 0.0f;
            const float t_max = warp_max(t_max_loc);
            if (tid == 0) {
                const float p_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                gdn_pow2_scale(t_max, s_t_scale, s_t_inv_scale);
                gdn_pow2_scale(p_max, s_p_scale, s_p_inv_scale);
            }
        }
        __syncthreads();

        // Emit compact GdnWyChunkRec via coalesced 16-byte stores (8 halves/thread = 1 uint4 per matrix!).
        GdnWyChunkRec* rec = recs + static_cast<size_t>(vh) * n_chunks + ch;
        const int wr = tid >> 2;         // 0..31
        const int wc = (tid & 3) * 8;    // 0, 8, 16, 24
        const float ts = s_t_scale;
        const float ps = s_p_scale;
        uint4 thi, tlo, phi, plo;
        gdn_split_f16_pair(sm.solve.s_T[wr][wc + 0] * ts, sm.solve.s_T[wr][wc + 1] * ts, thi.x, tlo.x);
        gdn_split_f16_pair(sm.solve.s_T[wr][wc + 2] * ts, sm.solve.s_T[wr][wc + 3] * ts, thi.y, tlo.y);
        gdn_split_f16_pair(sm.solve.s_T[wr][wc + 4] * ts, sm.solve.s_T[wr][wc + 5] * ts, thi.z, tlo.z);
        gdn_split_f16_pair(sm.solve.s_T[wr][wc + 6] * ts, sm.solve.s_T[wr][wc + 7] * ts, thi.w, tlo.w);
        *reinterpret_cast<uint4*>(&rec->t_hi[wr][wc]) = thi;
        *reinterpret_cast<uint4*>(&rec->t_lo[wr][wc]) = tlo;

        gdn_split_f16_pair(sm.solve.s_P[wr][wc + 0] * ps, sm.solve.s_P[wr][wc + 1] * ps, phi.x, plo.x);
        gdn_split_f16_pair(sm.solve.s_P[wr][wc + 2] * ps, sm.solve.s_P[wr][wc + 3] * ps, phi.y, plo.y);
        gdn_split_f16_pair(sm.solve.s_P[wr][wc + 4] * ps, sm.solve.s_P[wr][wc + 5] * ps, phi.z, plo.z);
        gdn_split_f16_pair(sm.solve.s_P[wr][wc + 6] * ps, sm.solve.s_P[wr][wc + 7] * ps, phi.w, plo.w);
        *reinterpret_cast<uint4*>(&rec->p_hi[wr][wc]) = phi;
        *reinterpret_cast<uint4*>(&rec->p_lo[wr][wc]) = plo;

        if (tid < 32) {
            rec->beta[tid] = s_beta[tid];
            rec->exp_G[tid] = s_expG[tid];
            rec->exp_Glast_m_G[tid] = s_expGl[tid];
            rec->inv_norm_q[tid] = s_inv_q[tid];
            rec->inv_norm_k[tid] = s_inv_k[tid];
        }
        if (tid == 0) {
            rec->G_last = s_G_last;
            rec->t_inv_scale = s_t_inv_scale;
            rec->p_inv_scale = s_p_inv_scale;
            rec->nb = nb;
        }
        if (vr + 1u < ratio_v_per_k) __syncthreads();
    }
}

union GdnWyScanV2Smem {
    struct MainView {
        alignas(16) __half s_xk_hi[32][128];  //  8,192 B
        alignas(16) __half s_xk_lo[32][128];  //  8,192 B
        union {
            struct StateView {
                alignas(16) __half s_hi[32][128];  // 8,192 B
                alignas(16) __half s_lo[32][128];  // 8,192 B
            } st;
            struct WorkView {
                alignas(16) __half t_hi[32][32];   // 2,048 B
                alignas(16) __half t_lo[32][32];   // 2,048 B
                alignas(16) __half p_hi[32][32];   // 2,048 B
                alignas(16) __half p_lo[32][32];   // 2,048 B
                alignas(16) __half b0_hi[32][32];  // 2,048 B (RHS^T, then D^T)
                alignas(16) __half b0_lo[32][32];  // 2,048 B
                alignas(16) __half b1_hi[32][32];  // 2,048 B (Ds^T)
                alignas(16) __half b1_lo[32][32];  // 2,048 B
            } wk;
        } u;
    } m;
    struct TransF32View {
        alignas(16) float s_trans[128][33];   // 16,896 B
    } tr;
};
static_assert(sizeof(GdnWyScanV2Smem) == 32768u, "GdnWyScanV2Smem must be 32,768 B");

// Pass 2: Chunk-32 Split-FP16 + 2x-Rate GeForce f16 Cross-Term Sequential Scan.
// Grid: dim3(4, h_v) -> all 4 V-tiles of head vh run in the same wave for 100% L2 sharing of Q, K, T, P!
// Block: 128 threads (4 warps), SMEM: ~33.5 KiB -> 3 CTAs/SM on Ampere/Ada/Blackwell!
template <bool kFp16TransposedState>
__global__ __launch_bounds__(128, 3) void gdn_wy_scan_v2_kernel(
    const GdnWyV2Header* __restrict__ hdr,
    const GdnWyChunkRec* __restrict__ recs,
    void* __restrict__ state_void,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ GdnWyScanV2Smem sm;
    __shared__ float s_beta[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGl[32];
    __shared__ float s_inv_q[32];
    __shared__ float s_inv_k[32];
    __shared__ float s_wmax0[4];
    __shared__ float s_wmax1[4];
    __shared__ float s_sc0;
    __shared__ float s_inv_sc0;
    __shared__ float s_sc1;
    __shared__ float s_inv_sc1;

    if (n_chunks == 0u) return;

    const float* qkv = hdr->qkv;
    const uint32_t qkv_stride = hdr->qkv_stride;
    const uint32_t key_dim = hdr->key_dim;
    const uint32_t ratio_v_per_k = hdr->ratio_v_per_k;

    const int v_tile = static_cast<int>(blockIdx.x);  // 0..3 (varies fastest -> same head shares L2!)
    const uint32_t vh = blockIdx.y;                   // 0..h_v-1
    const uint32_t kh = vh / ratio_v_per_k;
    const int v_base = v_tile * 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    // Warp partition for State S[32(V), 128(K)]:
    //   vh_loc = wid >> 1 (0..1 -> V rows 0..15, 16..31)
    //   kh_loc = wid & 1  (0..1 -> K cols 0..63, 64..127)
    const int vh_loc = wid >> 1;
    const int kh_loc = wid & 1;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    // Warp partition for [32(T), 32(V)] matrices (QS0, KS0, RHS, D, O):
    const int tm_loc = wid >> 1;
    const int vn_loc = wid & 1;
    const int r0 = tm_loc * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r_lo + 8;
    const int c0 = vn_loc * 16;
    const int vcol0 = c0 + t4 * 2;
    const int vcol1 = vcol0 + 1;
    const int vcol2 = c0 + 8 + t4 * 2;
    const int vcol3 = vcol2 + 1;
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load initial state into FP32 MMA accumulators S[8][4] (32 regs/thread).
    float S[8][4];
    if constexpr (kFp16TransposedState) {
        const uint16_t* st_f16 = static_cast<const uint16_t*>(state_void)
                               + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
        for (int r = wid; r < 32; r += 4) {
            const uint2 raw = reinterpret_cast<const uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane];
            *reinterpret_cast<uint2*>(&sm.m.u.st.s_hi[r][swiz128(r, lane * 4)]) = raw;
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            const float2 f01 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u.st.s_hi[v_lo_loc][swiz128(v_lo_loc, kc)]));
            const float2 f23 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u.st.s_hi[v_hi_loc][swiz128(v_hi_loc, kc)]));
            S[kt][0] = f01.x;
            S[kt][1] = f01.y;
            S[kt][2] = f23.x;
            S[kt][3] = f23.y;
        }
        __syncthreads();
    } else {
        const float* st_f32 = static_cast<const float*>(state_void)
                            + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
        for (int k = wid; k < 128; k += 4) {
            sm.tr.s_trans[k][lane] = st_f32[static_cast<size_t>(k) * 128u + lane];
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            S[kt][0] = sm.tr.s_trans[kc][v_lo_loc];
            S[kt][1] = sm.tr.s_trans[kc + 1][v_lo_loc];
            S[kt][2] = sm.tr.s_trans[kc][v_hi_loc];
            S[kt][3] = sm.tr.s_trans[kc + 1][v_hi_loc];
        }
        __syncthreads();
    }

    const GdnWyChunkRec* head_recs = recs + static_cast<size_t>(vh) * n_chunks;
    const int rec_wr = tid >> 2;
    const int rec_wc = (tid & 3) * 8;
    const int rec_sw = swiz32(rec_wr, rec_wc);

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const GdnWyChunkRec* rec = head_recs + ch;
        const uint32_t b0 = ch * 32u;
        const int nb = (batch - b0 < 32u) ? static_cast<int>(batch - b0) : 32;

        // Load chunk scalars (5 x 32 floats) + compute S max_abs in parallel!
        if (tid < 32) {
            s_beta[tid] = rec->beta[tid];
            s_expG[tid] = rec->exp_G[tid];
            s_expGl[tid] = rec->exp_Glast_m_G[tid];
            s_inv_q[tid] = rec->inv_norm_q[tid];
            s_inv_k[tid] = rec->inv_norm_k[tid];
        }

        float smax = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            smax = fmaxf(smax, fmaxf(fmaxf(fabsf(S[kt][0]), fabsf(S[kt][1])),
                                     fmaxf(fabsf(S[kt][2]), fabsf(S[kt][3]))));
        }
        smax = warp_max(smax);
        if (lane == 0) s_wmax0[wid] = smax;
        __syncthreads();

        if (tid == 0) {
            const float bm = fmaxf(fmaxf(s_wmax0[0], s_wmax0[1]), fmaxf(s_wmax0[2], s_wmax0[3]));
            gdn_pow2_scale(bm, s_sc0, s_inv_sc0);
        }
        __syncthreads();

        const float s_scale = s_sc0;
        const float s_inv_scale = s_inv_sc0;

        // Stage S[32][128] -> split-FP16 (s_hi, s_lo) with 16B XOR swizzle!
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            uint32_t hi01, lo01, hi23, lo23;
            gdn_split_f16_pair(S[kt][0] * s_scale, S[kt][1] * s_scale, hi01, lo01);
            gdn_split_f16_pair(S[kt][2] * s_scale, S[kt][3] * s_scale, hi23, lo23);
            const int sw_lo = swiz128(v_lo_loc, kc);
            const int sw_hi = swiz128(v_hi_loc, kc);
            *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_hi[v_lo_loc][sw_lo]) = hi01;
            *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_lo[v_lo_loc][sw_lo]) = lo01;
            *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_hi[v_hi_loc][sw_hi]) = hi23;
            *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_lo[v_hi_loc][sw_hi]) = lo23;
        }

        // Phase A: If out != nullptr, load Q -> s_xk_hi/lo and compute QS0 = exp(G) * kQScale * (Q_norm @ S0^T).
        float qs0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qs1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (out != nullptr) {
#pragma unroll
            for (int t = wid; t < 32; t += 4) {
                const int col = lane * 4;
                const int sw = swiz128(t, col);
                if (t < nb) {
                    const float* qrow = qkv + static_cast<size_t>(b0 + t) * qkv_stride + static_cast<size_t>(kh) * 128u;
                    const float4 qv = ld_global_nc_f4(qrow + col);
                    const float qs = s_inv_q[t] * 4.0f;
                    uint2 qhi, qlo;
                    gdn_split_f16_vec4(make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs), qhi, qlo);
                    *reinterpret_cast<uint2*>(&sm.m.s_xk_hi[t][sw]) = qhi;
                    *reinterpret_cast<uint2*>(&sm.m.s_xk_lo[t][sw]) = qlo;
                } else {
                    *reinterpret_cast<uint2*>(&sm.m.s_xk_hi[t][sw]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sm.m.s_xk_lo[t][sw]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t qcr0[2] = {0u, 0u}, qcr1[2] = {0u, 0u};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh00, bh01, bl00, bl01, bh10, bh11, bl10, bl11;
                load_a_128(sm.m.s_xk_hi, r0, ko, lane, ah0, ah1, ah2, ah3);
                load_a_128(sm.m.s_xk_lo, r0, ko, lane, al0, al1, al2, al3);
                load_b_128(sm.m.u.st.s_hi, c0, ko, lane, bh00, bh01);
                load_b_128(sm.m.u.st.s_lo, c0, ko, lane, bl00, bl01);
                load_b_128(sm.m.u.st.s_hi, c0 + 8, ko, lane, bh10, bh11);
                load_b_128(sm.m.u.st.s_lo, c0 + 8, ko, lane, bl10, bl11);
                gdn_mma_f16_f32(qs0[0], qs0[1], qs0[2], qs0[3], ah0, ah1, ah2, ah3, bh00, bh01);
                gdn_mma_f16_f32(qs1[0], qs1[1], qs1[2], qs1[3], ah0, ah1, ah2, ah3, bh10, bh11);
                mma_m16n8k16_f16_accf16(qcr0[0], qcr0[1], ah0, ah1, ah2, ah3, bl00, bl01);
                mma_m16n8k16_f16_accf16(qcr0[0], qcr0[1], al0, al1, al2, al3, bh00, bh01);
                mma_m16n8k16_f16_accf16(qcr1[0], qcr1[1], ah0, ah1, ah2, ah3, bl10, bl11);
                mma_m16n8k16_f16_accf16(qcr1[0], qcr1[1], al0, al1, al2, al3, bh10, bh11);
            }
            gdn_fold_cross_f16(qs0[0], qs0[1], qs0[2], qs0[3], qcr0[0], qcr0[1]);
            gdn_fold_cross_f16(qs1[0], qs1[1], qs1[2], qs1[3], qcr1[0], qcr1[1]);
            const float qf_lo = (kQScale * 0.25f) * s_expG[r_lo];
            const float qf_hi = (kQScale * 0.25f) * s_expG[r_hi];
            qs0[0] = (qs0[0] * s_inv_scale) * qf_lo;
            qs0[1] = (qs0[1] * s_inv_scale) * qf_lo;
            qs0[2] = (qs0[2] * s_inv_scale) * qf_hi;
            qs0[3] = (qs0[3] * s_inv_scale) * qf_hi;
            qs1[0] = (qs1[0] * s_inv_scale) * qf_lo;
            qs1[1] = (qs1[1] * s_inv_scale) * qf_lo;
            qs1[2] = (qs1[2] * s_inv_scale) * qf_hi;
            qs1[3] = (qs1[3] * s_inv_scale) * qf_hi;
            __syncthreads();  // Done reading Q from s_xk_hi/lo!
        }

        // Phase B: Load K -> s_xk_hi/lo (kept alive through State Update!).
#pragma unroll
        for (int t = wid; t < 32; t += 4) {
            const int col = lane * 4;
            const int sw = swiz128(t, col);
            if (t < nb) {
                const float* krow = qkv + static_cast<size_t>(b0 + t) * qkv_stride
                                  + key_dim + static_cast<size_t>(kh) * 128u;
                const float4 kv = ld_global_nc_f4(krow + col);
                const float ks = s_inv_k[t] * 4.0f;
                uint2 khi, klo;
                gdn_split_f16_vec4(make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks), khi, klo);
                *reinterpret_cast<uint2*>(&sm.m.s_xk_hi[t][sw]) = khi;
                *reinterpret_cast<uint2*>(&sm.m.s_xk_lo[t][sw]) = klo;
            } else {
                *reinterpret_cast<uint2*>(&sm.m.s_xk_hi[t][sw]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm.m.s_xk_lo[t][sw]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Prefetch V tile (4 x float2) via volatile nc loads so latency hides behind KS0 MMAs!
        float2 v_lo0 = make_float2(0.0f, 0.0f), v_lo1 = make_float2(0.0f, 0.0f);
        float2 v_hi0 = make_float2(0.0f, 0.0f), v_hi1 = make_float2(0.0f, 0.0f);
        if (r_lo < nb) {
            const float* vlo = qkv + static_cast<size_t>(b0 + r_lo) * qkv_stride
                             + 2u * key_dim + static_cast<size_t>(vh) * 128u + v_base;
            v_lo0 = ld_global_nc_f2(vlo + vcol0);
            v_lo1 = ld_global_nc_f2(vlo + vcol2);
        }
        if (r_hi < nb) {
            const float* vhi = qkv + static_cast<size_t>(b0 + r_hi) * qkv_stride
                             + 2u * key_dim + static_cast<size_t>(vh) * 128u + v_base;
            v_hi0 = ld_global_nc_f2(vhi + vcol0);
            v_hi1 = ld_global_nc_f2(vhi + vcol2);
        }

        // Compute KS0 = K_norm @ S0^T.
        float ks0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ks1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t kcr0[2] = {0u, 0u}, kcr1[2] = {0u, 0u};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            uint32_t bh00, bh01, bl00, bl01, bh10, bh11, bl10, bl11;
            load_a_128(sm.m.s_xk_hi, r0, ko, lane, ah0, ah1, ah2, ah3);
            load_a_128(sm.m.s_xk_lo, r0, ko, lane, al0, al1, al2, al3);
            load_b_128(sm.m.u.st.s_hi, c0, ko, lane, bh00, bh01);
            load_b_128(sm.m.u.st.s_lo, c0, ko, lane, bl00, bl01);
            load_b_128(sm.m.u.st.s_hi, c0 + 8, ko, lane, bh10, bh11);
            load_b_128(sm.m.u.st.s_lo, c0 + 8, ko, lane, bl10, bl11);
            gdn_mma_f16_f32(ks0[0], ks0[1], ks0[2], ks0[3], ah0, ah1, ah2, ah3, bh00, bh01);
            gdn_mma_f16_f32(ks1[0], ks1[1], ks1[2], ks1[3], ah0, ah1, ah2, ah3, bh10, bh11);
            mma_m16n8k16_f16_accf16(kcr0[0], kcr0[1], ah0, ah1, ah2, ah3, bl00, bl01);
            mma_m16n8k16_f16_accf16(kcr0[0], kcr0[1], al0, al1, al2, al3, bh00, bh01);
            mma_m16n8k16_f16_accf16(kcr1[0], kcr1[1], ah0, ah1, ah2, ah3, bl10, bl11);
            mma_m16n8k16_f16_accf16(kcr1[0], kcr1[1], al0, al1, al2, al3, bh10, bh11);
        }
        gdn_fold_cross_f16(ks0[0], ks0[1], ks0[2], ks0[3], kcr0[0], kcr0[1]);
        gdn_fold_cross_f16(ks1[0], ks1[1], ks1[2], ks1[3], kcr1[0], kcr1[1]);

        // Prefetch T_hi, T_lo (+ P_hi, P_lo if out != nullptr) before switching sm.m.u to WorkView!
        const uint4 t_hi_v = ld_global_nc_u4(&rec->t_hi[rec_wr][rec_wc]);
        const uint4 t_lo_v = ld_global_nc_u4(&rec->t_lo[rec_wr][rec_wc]);
        uint4 p_hi_v = make_uint4(0u, 0u, 0u, 0u), p_lo_v = make_uint4(0u, 0u, 0u, 0u);
        if (out != nullptr) {
            p_hi_v = ld_global_nc_u4(&rec->p_hi[rec_wr][rec_wc]);
            p_lo_v = ld_global_nc_u4(&rec->p_lo[rec_wr][rec_wc]);
        }

        // Compute RHS = beta * (V - exp(G) * KS0) in registers + block-wide max_abs for split-FP16!
        const float b_lo = s_beta[r_lo];
        const float b_hi = s_beta[r_hi];
        const float g_lo = s_expG[r_lo] * 0.25f;
        const float g_hi = s_expG[r_hi] * 0.25f;
        float rhs0[4], rhs1[4];
        rhs0[0] = (r_lo < nb) ? (b_lo * (v_lo0.x - (ks0[0] * s_inv_scale) * g_lo)) : 0.0f;
        rhs0[1] = (r_lo < nb) ? (b_lo * (v_lo0.y - (ks0[1] * s_inv_scale) * g_lo)) : 0.0f;
        rhs0[2] = (r_hi < nb) ? (b_hi * (v_hi0.x - (ks0[2] * s_inv_scale) * g_hi)) : 0.0f;
        rhs0[3] = (r_hi < nb) ? (b_hi * (v_hi0.y - (ks0[3] * s_inv_scale) * g_hi)) : 0.0f;
        rhs1[0] = (r_lo < nb) ? (b_lo * (v_lo1.x - (ks1[0] * s_inv_scale) * g_lo)) : 0.0f;
        rhs1[1] = (r_lo < nb) ? (b_lo * (v_lo1.y - (ks1[1] * s_inv_scale) * g_lo)) : 0.0f;
        rhs1[2] = (r_hi < nb) ? (b_hi * (v_hi1.x - (ks1[2] * s_inv_scale) * g_hi)) : 0.0f;
        rhs1[3] = (r_hi < nb) ? (b_hi * (v_hi1.y - (ks1[3] * s_inv_scale) * g_hi)) : 0.0f;

        float rmax = fmaxf(fmaxf(fmaxf(fabsf(rhs0[0]), fabsf(rhs0[1])), fmaxf(fabsf(rhs0[2]), fabsf(rhs0[3]))),
                           fmaxf(fmaxf(fabsf(rhs1[0]), fabsf(rhs1[1])), fmaxf(fabsf(rhs1[2]), fabsf(rhs1[3]))));
        rmax = warp_max(rmax);
        if (lane == 0) s_wmax0[wid] = rmax;
        __syncthreads();  // Done reading s_S_hi/lo -> safe to switch sm.m.u to WorkView!

        if (tid == 0) {
            const float bm = fmaxf(fmaxf(s_wmax0[0], s_wmax0[1]), fmaxf(s_wmax0[2], s_wmax0[3]));
            gdn_pow2_scale(bm, s_sc0, s_inv_sc0);
        }
        // Write T_hi/lo (+ P_hi/lo) into swizzled WorkView!
        *reinterpret_cast<uint4*>(&sm.m.u.wk.t_hi[rec_wr][rec_sw]) = t_hi_v;
        *reinterpret_cast<uint4*>(&sm.m.u.wk.t_lo[rec_wr][rec_sw]) = t_lo_v;
        if (out != nullptr) {
            *reinterpret_cast<uint4*>(&sm.m.u.wk.p_hi[rec_wr][rec_sw]) = p_hi_v;
            *reinterpret_cast<uint4*>(&sm.m.u.wk.p_lo[rec_wr][rec_sw]) = p_lo_v;
        }
        __syncthreads();

        const float rhs_scale = s_sc0;
        const float rhs_inv_scale = s_inv_sc0;

        // Stage transposed RHS^T[v][t] -> sm.m.u.wk.b0_hi/lo with swiz32!
        {
            const int sw_v0_lo = swiz32(vcol0, r_lo), sw_v1_lo = swiz32(vcol1, r_lo);
            const int sw_v0_hi = swiz32(vcol0, r_hi), sw_v1_hi = swiz32(vcol1, r_hi);
            const int sw_v2_lo = swiz32(vcol2, r_lo), sw_v3_lo = swiz32(vcol3, r_lo);
            const int sw_v2_hi = swiz32(vcol2, r_hi), sw_v3_hi = swiz32(vcol3, r_hi);
            gdn_split_f16_elem(rhs0[0] * rhs_scale, sm.m.u.wk.b0_hi[vcol0][sw_v0_lo], sm.m.u.wk.b0_lo[vcol0][sw_v0_lo]);
            gdn_split_f16_elem(rhs0[1] * rhs_scale, sm.m.u.wk.b0_hi[vcol1][sw_v1_lo], sm.m.u.wk.b0_lo[vcol1][sw_v1_lo]);
            gdn_split_f16_elem(rhs0[2] * rhs_scale, sm.m.u.wk.b0_hi[vcol0][sw_v0_hi], sm.m.u.wk.b0_lo[vcol0][sw_v0_hi]);
            gdn_split_f16_elem(rhs0[3] * rhs_scale, sm.m.u.wk.b0_hi[vcol1][sw_v1_hi], sm.m.u.wk.b0_lo[vcol1][sw_v1_hi]);
            gdn_split_f16_elem(rhs1[0] * rhs_scale, sm.m.u.wk.b0_hi[vcol2][sw_v2_lo], sm.m.u.wk.b0_lo[vcol2][sw_v2_lo]);
            gdn_split_f16_elem(rhs1[1] * rhs_scale, sm.m.u.wk.b0_hi[vcol3][sw_v3_lo], sm.m.u.wk.b0_lo[vcol3][sw_v3_lo]);
            gdn_split_f16_elem(rhs1[2] * rhs_scale, sm.m.u.wk.b0_hi[vcol2][sw_v2_hi], sm.m.u.wk.b0_lo[vcol2][sw_v2_hi]);
            gdn_split_f16_elem(rhs1[3] * rhs_scale, sm.m.u.wk.b0_hi[vcol3][sw_v3_hi], sm.m.u.wk.b0_lo[vcol3][sw_v3_hi]);
        }
        __syncthreads();

        // Phase C: D = T @ RHS (2 k16 steps!).
        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t dcr0[2] = {0u, 0u}, dcr1[2] = {0u, 0u};
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int to = ti * 16;
            if (to > r0 + 15) break;
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            uint32_t bh00, bh01, bl00, bl01, bh10, bh11, bl10, bl11;
            load_a_32(sm.m.u.wk.t_hi, r0, to, lane, ah0, ah1, ah2, ah3);
            load_a_32(sm.m.u.wk.t_lo, r0, to, lane, al0, al1, al2, al3);
            load_b_32(sm.m.u.wk.b0_hi, c0, to, lane, bh00, bh01);
            load_b_32(sm.m.u.wk.b0_lo, c0, to, lane, bl00, bl01);
            load_b_32(sm.m.u.wk.b0_hi, c0 + 8, to, lane, bh10, bh11);
            load_b_32(sm.m.u.wk.b0_lo, c0 + 8, to, lane, bl10, bl11);
            gdn_mma_f16_f32(d0[0], d0[1], d0[2], d0[3], ah0, ah1, ah2, ah3, bh00, bh01);
            gdn_mma_f16_f32(d1[0], d1[1], d1[2], d1[3], ah0, ah1, ah2, ah3, bh10, bh11);
            mma_m16n8k16_f16_accf16(dcr0[0], dcr0[1], ah0, ah1, ah2, ah3, bl00, bl01);
            mma_m16n8k16_f16_accf16(dcr0[0], dcr0[1], al0, al1, al2, al3, bh00, bh01);
            mma_m16n8k16_f16_accf16(dcr1[0], dcr1[1], ah0, ah1, ah2, ah3, bl10, bl11);
            mma_m16n8k16_f16_accf16(dcr1[0], dcr1[1], al0, al1, al2, al3, bh10, bh11);
        }
        gdn_fold_cross_f16(d0[0], d0[1], d0[2], d0[3], dcr0[0], dcr0[1]);
        gdn_fold_cross_f16(d1[0], d1[1], d1[2], d1[3], dcr1[0], dcr1[1]);

        const float t_inv = rec->t_inv_scale;
        const float m_lo = (r_lo < nb) ? 1.0f : 0.0f;
        const float m_hi = (r_hi < nb) ? 1.0f : 0.0f;
        d0[0] = ((d0[0] * t_inv) * rhs_inv_scale) * m_lo;
        d0[1] = ((d0[1] * t_inv) * rhs_inv_scale) * m_lo;
        d0[2] = ((d0[2] * t_inv) * rhs_inv_scale) * m_hi;
        d0[3] = ((d0[3] * t_inv) * rhs_inv_scale) * m_hi;
        d1[0] = ((d1[0] * t_inv) * rhs_inv_scale) * m_lo;
        d1[1] = ((d1[1] * t_inv) * rhs_inv_scale) * m_lo;
        d1[2] = ((d1[2] * t_inv) * rhs_inv_scale) * m_hi;
        d1[3] = ((d1[3] * t_inv) * rhs_inv_scale) * m_hi;

        const float egl_lo = s_expGl[r_lo];
        const float egl_hi = s_expGl[r_hi];
        const float ds0[4] = {d0[0] * egl_lo, d0[1] * egl_lo, d0[2] * egl_hi, d0[3] * egl_hi};
        const float ds1[4] = {d1[0] * egl_lo, d1[1] * egl_lo, d1[2] * egl_hi, d1[3] * egl_hi};

        // Joint max reduction for D (if out != nullptr) and Ds in ONE barrier!
        float dmax = fmaxf(fmaxf(fmaxf(fabsf(d0[0]), fabsf(d0[1])), fmaxf(fabsf(d0[2]), fabsf(d0[3]))),
                           fmaxf(fmaxf(fabsf(d1[0]), fabsf(d1[1])), fmaxf(fabsf(d1[2]), fabsf(d1[3]))));
        float dsmax = fmaxf(fmaxf(fmaxf(fabsf(ds0[0]), fabsf(ds0[1])), fmaxf(fabsf(ds0[2]), fabsf(ds0[3]))),
                            fmaxf(fmaxf(fabsf(ds1[0]), fabsf(ds1[1])), fmaxf(fabsf(ds1[2]), fabsf(ds1[3]))));
        dmax = warp_max(dmax);
        dsmax = warp_max(dsmax);
        if (lane == 0) {
            s_wmax0[wid] = dmax;
            s_wmax1[wid] = dsmax;
        }
        __syncthreads();  // Done reading RHS from b0_hi/lo!

        if (tid == 0) {
            const float bm0 = fmaxf(fmaxf(s_wmax0[0], s_wmax0[1]), fmaxf(s_wmax0[2], s_wmax0[3]));
            const float bm1 = fmaxf(fmaxf(s_wmax1[0], s_wmax1[1]), fmaxf(s_wmax1[2], s_wmax1[3]));
            gdn_pow2_scale(bm0, s_sc0, s_inv_sc0);
            gdn_pow2_scale(bm1, s_sc1, s_inv_sc1);
        }
        __syncthreads();

        const float d_scale = s_sc0;
        const float d_inv_scale = s_inv_sc0;
        const float ds_scale = s_sc1;
        const float ds_inv_scale = s_inv_sc1;

        // Stage D^T -> b0_hi/lo (if out != nullptr) AND Ds^T -> b1_hi/lo!
        {
            const int sw_v0_lo = swiz32(vcol0, r_lo), sw_v1_lo = swiz32(vcol1, r_lo);
            const int sw_v0_hi = swiz32(vcol0, r_hi), sw_v1_hi = swiz32(vcol1, r_hi);
            const int sw_v2_lo = swiz32(vcol2, r_lo), sw_v3_lo = swiz32(vcol3, r_lo);
            const int sw_v2_hi = swiz32(vcol2, r_hi), sw_v3_hi = swiz32(vcol3, r_hi);
            if (out != nullptr) {
                gdn_split_f16_elem(d0[0] * d_scale, sm.m.u.wk.b0_hi[vcol0][sw_v0_lo], sm.m.u.wk.b0_lo[vcol0][sw_v0_lo]);
                gdn_split_f16_elem(d0[1] * d_scale, sm.m.u.wk.b0_hi[vcol1][sw_v1_lo], sm.m.u.wk.b0_lo[vcol1][sw_v1_lo]);
                gdn_split_f16_elem(d0[2] * d_scale, sm.m.u.wk.b0_hi[vcol0][sw_v0_hi], sm.m.u.wk.b0_lo[vcol0][sw_v0_hi]);
                gdn_split_f16_elem(d0[3] * d_scale, sm.m.u.wk.b0_hi[vcol1][sw_v1_hi], sm.m.u.wk.b0_lo[vcol1][sw_v1_hi]);
                gdn_split_f16_elem(d1[0] * d_scale, sm.m.u.wk.b0_hi[vcol2][sw_v2_lo], sm.m.u.wk.b0_lo[vcol2][sw_v2_lo]);
                gdn_split_f16_elem(d1[1] * d_scale, sm.m.u.wk.b0_hi[vcol3][sw_v3_lo], sm.m.u.wk.b0_lo[vcol3][sw_v3_lo]);
                gdn_split_f16_elem(d1[2] * d_scale, sm.m.u.wk.b0_hi[vcol2][sw_v2_hi], sm.m.u.wk.b0_lo[vcol2][sw_v2_hi]);
                gdn_split_f16_elem(d1[3] * d_scale, sm.m.u.wk.b0_hi[vcol3][sw_v3_hi], sm.m.u.wk.b0_lo[vcol3][sw_v3_hi]);
            }
            gdn_split_f16_elem(ds0[0] * ds_scale, sm.m.u.wk.b1_hi[vcol0][sw_v0_lo], sm.m.u.wk.b1_lo[vcol0][sw_v0_lo]);
            gdn_split_f16_elem(ds0[1] * ds_scale, sm.m.u.wk.b1_hi[vcol1][sw_v1_lo], sm.m.u.wk.b1_lo[vcol1][sw_v1_lo]);
            gdn_split_f16_elem(ds0[2] * ds_scale, sm.m.u.wk.b1_hi[vcol0][sw_v0_hi], sm.m.u.wk.b1_lo[vcol0][sw_v0_hi]);
            gdn_split_f16_elem(ds0[3] * ds_scale, sm.m.u.wk.b1_hi[vcol1][sw_v1_hi], sm.m.u.wk.b1_lo[vcol1][sw_v1_hi]);
            gdn_split_f16_elem(ds1[0] * ds_scale, sm.m.u.wk.b1_hi[vcol2][sw_v2_lo], sm.m.u.wk.b1_lo[vcol2][sw_v2_lo]);
            gdn_split_f16_elem(ds1[1] * ds_scale, sm.m.u.wk.b1_hi[vcol3][sw_v3_lo], sm.m.u.wk.b1_lo[vcol3][sw_v3_lo]);
            gdn_split_f16_elem(ds1[2] * ds_scale, sm.m.u.wk.b1_hi[vcol2][sw_v2_hi], sm.m.u.wk.b1_lo[vcol2][sw_v2_hi]);
            gdn_split_f16_elem(ds1[3] * ds_scale, sm.m.u.wk.b1_hi[vcol3][sw_v3_hi], sm.m.u.wk.b1_lo[vcol3][sw_v3_hi]);
        }
        __syncthreads();

        // Phase D: Output O = qs0 + P @ D -> store FP32 out directly!
        if (out != nullptr) {
            float pd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float pd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t pcr0[2] = {0u, 0u}, pcr1[2] = {0u, 0u};
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh00, bh01, bl00, bl01, bh10, bh11, bl10, bl11;
                load_a_32(sm.m.u.wk.p_hi, r0, to, lane, ah0, ah1, ah2, ah3);
                load_a_32(sm.m.u.wk.p_lo, r0, to, lane, al0, al1, al2, al3);
                load_b_32(sm.m.u.wk.b0_hi, c0, to, lane, bh00, bh01);
                load_b_32(sm.m.u.wk.b0_lo, c0, to, lane, bl00, bl01);
                load_b_32(sm.m.u.wk.b0_hi, c0 + 8, to, lane, bh10, bh11);
                load_b_32(sm.m.u.wk.b0_lo, c0 + 8, to, lane, bl10, bl11);
                gdn_mma_f16_f32(pd0[0], pd0[1], pd0[2], pd0[3], ah0, ah1, ah2, ah3, bh00, bh01);
                gdn_mma_f16_f32(pd1[0], pd1[1], pd1[2], pd1[3], ah0, ah1, ah2, ah3, bh10, bh11);
                mma_m16n8k16_f16_accf16(pcr0[0], pcr0[1], ah0, ah1, ah2, ah3, bl00, bl01);
                mma_m16n8k16_f16_accf16(pcr0[0], pcr0[1], al0, al1, al2, al3, bh00, bh01);
                mma_m16n8k16_f16_accf16(pcr1[0], pcr1[1], ah0, ah1, ah2, ah3, bl10, bl11);
                mma_m16n8k16_f16_accf16(pcr1[0], pcr1[1], al0, al1, al2, al3, bh10, bh11);
            }
            gdn_fold_cross_f16(pd0[0], pd0[1], pd0[2], pd0[3], pcr0[0], pcr0[1]);
            gdn_fold_cross_f16(pd1[0], pd1[1], pd1[2], pd1[3], pcr1[0], pcr1[1]);
            const float p_inv = rec->p_inv_scale;
            if (r_lo < nb) {
                float* out_lo = out + (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + v_base;
                *reinterpret_cast<float2*>(out_lo + vcol0) = make_float2(
                    fmaf(pd0[0] * p_inv, d_inv_scale, qs0[0]),
                    fmaf(pd0[1] * p_inv, d_inv_scale, qs0[1]));
                *reinterpret_cast<float2*>(out_lo + vcol2) = make_float2(
                    fmaf(pd1[0] * p_inv, d_inv_scale, qs1[0]),
                    fmaf(pd1[1] * p_inv, d_inv_scale, qs1[1]));
            }
            if (r_hi < nb) {
                float* out_hi = out + (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + v_base;
                *reinterpret_cast<float2*>(out_hi + vcol0) = make_float2(
                    fmaf(pd0[2] * p_inv, d_inv_scale, qs0[2]),
                    fmaf(pd0[3] * p_inv, d_inv_scale, qs0[3]));
                *reinterpret_cast<float2*>(out_hi + vcol2) = make_float2(
                    fmaf(pd1[2] * p_inv, d_inv_scale, qs1[2]),
                    fmaf(pd1[3] * p_inv, d_inv_scale, qs1[3]));
            }
        }

        // Phase E: State Update S = G_last * S + Ds^T @ K (hardware ldmatrix.trans on K!).
        const float gl = rec->G_last;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            uint32_t uc0 = 0u, uc1 = 0u;
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int to = ti * 16;
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh0, bh1, bl0, bl1;
                load_a_32(sm.m.u.wk.b1_hi, vh_loc * 16, to, lane, ah0, ah1, ah2, ah3);
                load_a_32(sm.m.u.wk.b1_lo, vh_loc * 16, to, lane, al0, al1, al2, al3);
                load_b_128_trans(sm.m.s_xk_hi, to, kc, lane, bh0, bh1);
                load_b_128_trans(sm.m.s_xk_lo, to, kc, lane, bl0, bl1);
                gdn_mma_f16_f32(u0, u1, u2, u3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_f16_accf16(uc0, uc1, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_f16_accf16(uc0, uc1, al0, al1, al2, al3, bh0, bh1);
            }
            gdn_fold_cross_f16(u0, u1, u2, u3, uc0, uc1);
            S[kt][0] = fmaf(u0 * ds_inv_scale, 0.25f, S[kt][0] * gl);
            S[kt][1] = fmaf(u1 * ds_inv_scale, 0.25f, S[kt][1] * gl);
            S[kt][2] = fmaf(u2 * ds_inv_scale, 0.25f, S[kt][2] * gl);
            S[kt][3] = fmaf(u3 * ds_inv_scale, 0.25f, S[kt][3] * gl);
        }
        __syncthreads();
    }

    // 2. Store final FP32 S[8][4] back to global state (FP16 transposed or legacy FP32).
    if (write_state) {
        if constexpr (kFp16TransposedState) {
            uint16_t* st_f16 = static_cast<uint16_t*>(state_void)
                             + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_hi[v_lo_loc][swiz128(v_lo_loc, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
                *reinterpret_cast<uint32_t*>(&sm.m.u.st.s_hi[v_hi_loc][swiz128(v_hi_loc, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
            }
            __syncthreads();
#pragma unroll
            for (int r = wid; r < 32; r += 4) {
                reinterpret_cast<uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane] =
                    *reinterpret_cast<const uint2*>(&sm.m.u.st.s_hi[r][swiz128(r, lane * 4)]);
            }
        } else {
            float* st_f32 = static_cast<float*>(state_void)
                          + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
                sm.tr.s_trans[kc][v_lo_loc] = S[kt][0];
                sm.tr.s_trans[kc + 1][v_lo_loc] = S[kt][1];
                sm.tr.s_trans[kc][v_hi_loc] = S[kt][2];
                sm.tr.s_trans[kc + 1][v_hi_loc] = S[kt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = wid; k < 128; k += 4) {
                st_f32[static_cast<size_t>(k) * 128u + lane] = sm.tr.s_trans[k][lane];
            }
        }
    }
}



}  // namespace

bool gdn_conv_silu(float* hist_dev, const float* qkv_in_dev, const float* conv_w_dev,
                   float* qkv_out_dev, uint32_t channels, void* stream, std::string& err) {
    gdn_conv_silu_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, channels);
    return check_launch("gdn_conv_silu", err);
}

bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    return pdl_launch("gdn_conv_silu_window", err, gdn_conv_silu_window_kernel,
                      dim3((channels + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels,
                      snap_base_dev, snap_stride_bytes, conv_small_off_bytes, write_hist, branch_split);
}

bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    if (qkv_in_dev == qkv_out_dev) {
        return gdn_conv_silu_window(hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                    batch, channels, nullptr, 0, 0, stream, err, write_hist, 0u);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<false><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<false><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail", err)) return false;
    }
    return true;
}

bool gdn_conv_silu_prefill_par_bf16in(float* hist_dev,
                                      const uint16_t* qkv_in_bf16_dev,
                                      const float* conv_w_dev,
                                      float* qkv_out_dev,
                                      uint32_t batch,
                                      uint32_t channels,
                                      void* stream,
                                      std::string& err,
                                      bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    EXTENSA_ASSERT(static_cast<const void*>(qkv_in_bf16_dev) != static_cast<const void*>(qkv_out_dev));
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<true><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_bf16_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par_bf16in", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<true><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_bf16_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail_bf16in", err)) return false;
    }
    return true;
}

bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid((channels + 255u) / 256u, num_gdn_layers);
    gdn_commit_conv_hist_all_layers_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_base_dev, hist_layer_stride_floats, verify_conv_in_dev, max_window, accepted, channels, branch_b_start);
    return check_launch("gdn_commit_conv_hist_all_layers", err);
}

bool gdn_preprocess(float* q_dev, float* k_dev, const float* alpha_dev, const float* beta_in_dev,
                    const float* dt_bias_dev, const float* a_negexp_dev, float* gate_out_dev,
                    float* beta_out_dev, uint32_t h_k, uint32_t h_v, uint32_t head_dim,
                    float eps, void* stream, std::string& err) {
    gdn_preprocess_kernel<<<2u * h_k + 1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        gate_out_dev, beta_out_dev, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess", err);
}

bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    return pdl_launch("gdn_preprocess_window", err, gdn_preprocess_window_kernel,
                      dim3(2u * h_k + 1u, batch), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                      qkv_stride, key_dim, h_k, h_v, head_dim, eps);
}

bool gdn_recurrent_step(float* state_dev, const float* q_dev, const float* k_dev, const float* v_dev,
                        const float* gate_dev, const float* beta_dev, float* attn_out_dev,
                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err) {
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    gdn_recurrent_step_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, q_dev, k_dev, v_dev, gate_dev, beta_dev, attn_out_dev, h_v / h_k);
    return check_launch("gdn_recurrent_step", err);
}

bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev,
                          const float* gamma_dev,
                          float eps,
                          bool write_state,
                          float* raw_out_scratch_dev,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (raw_out_scratch_dev != nullptr && out_dev != nullptr) {
        const bool fuse_norm_gate = (z_dev != nullptr && gamma_dev != nullptr);
        float* raw_dst = fuse_norm_gate ? raw_out_scratch_dev : out_dev;
        if (branch_split > 0u) {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<true>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split)) {
                return false;
            }
        } else {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<false>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u)) {
                return false;
            }
        }
        if (fuse_norm_gate) {
            return pdl_launch("gdn_out_norm_gate_4cta", err, gdn_out_norm_gate_kernel,
                              dim3(h_v, batch), dim3(128u), 0, cs,
                              raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps);
        }
        return true;
    }
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    return pdl_launch("gdn_recurrent_window", err, gdn_recurrent_window_kernel,
                      grid, block, 0, cs,
                      state_dev, qkv_dev, gate_dev, beta_dev, out_dev, z_dev, gamma_dev, eps,
                      batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state);
}

bool gdn_recurrent_window_f16(uint16_t* state_f16_dev,
                              const float* qkv_dev,
                              const float* gate_dev,
                              const float* beta_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t qkv_stride,
                              uint32_t key_dim,
                              uint32_t h_k,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              const float* z_dev,
                              const float* gamma_dev,
                              float eps,
                              bool write_state,
                              float* raw_out_scratch_dev,
                              uint32_t branch_split) {
    if (batch == 0u || h_v == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_recurrent_window_f16: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (branch_split > 0u) {
        if (!pdl_launch("gdn_recurrent_window_f16_branch", err, gdn_recurrent_window_f16_kernel<true>,
                        dim3(8u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split)) {
            return false;
        }
    } else {
        if (!pdl_launch("gdn_recurrent_window_f16", err, gdn_recurrent_window_f16_kernel<false>,
                        dim3(8u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u)) {
            return false;
        }
    }
    if (apply_norm_gate) {
        return pdl_launch("gdn_out_norm_gate_f16", err, gdn_out_norm_gate_kernel,
                          dim3(h_v, batch), dim3(128u), 0, cs,
                          raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps);
    }
    return true;
}

bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start) {
    if (accepted == 0 || num_gdn_layers == 0) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(32u, 4u);
    gdn_commit_all_layers_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start);
    return check_launch("gdn_commit_all_layers", err);
}

bool gdn_commit_all_layers_f16(uint16_t* state_base_f16_dev,
                               uint64_t state_layer_stride_halves,
                               const float* verify_qkv_dev,
                               const float* verify_gate_dev,
                               const float* verify_beta_dev,
                               uint32_t num_gdn_layers,
                               uint32_t max_window,
                               uint32_t accepted,
                               uint32_t qkv_stride,
                               uint32_t key_dim,
                               uint32_t h_k,
                               uint32_t h_v,
                               void* stream,
                               std::string& err,
                               uint32_t branch_b_start) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid(8u * h_v, num_gdn_layers);
    const dim3 block(128u);
    gdn_commit_all_layers_f16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_f16_dev, state_layer_stride_halves, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start);
    return check_launch("gdn_commit_all_layers_f16", err);
}

bool gdn_out_norm_gate(const float* attn_dev, const float* z_dev, const float* gamma_dev,
                       float* out_dev, uint32_t h_v, uint32_t head_dim, float eps,
                       void* stream, std::string& err, uint32_t batch) {
    return pdl_launch("gdn_out_norm_gate", err, gdn_out_norm_gate_kernel,
                      dim3(h_v, batch), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, z_dev, gamma_dev, out_dev, h_v, head_dim, eps);
}

bool gdn_out_norm_gate_to_fp8(const float* attn_dev,
                              const float* z_dev,
                              const float* gamma_dev,
                              uint8_t* dst_fp8_dev,
                              float* dst_scales_dev,
                              uint32_t h_v,
                              uint32_t head_dim,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<false>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, static_cast<const void*>(z_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_out_norm_gate_bf16z_to_fp8(const float* attn_dev,
                                    const uint16_t* z_bf16_dev,
                                    const float* gamma_dev,
                                    uint8_t* dst_fp8_dev,
                                    float* dst_scales_dev,
                                    uint32_t h_v,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_bf16_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_bf16z_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<true>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, static_cast<const void*>(z_bf16_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_wy_use_legacy() {
    const char* env = std::getenv("EXTENSA_GDN_WY_LEGACY");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static inline bool resolve_wy_legacy(int force_legacy) {
    if (force_legacy >= 0) return force_legacy != 0;
    return gdn_wy_use_legacy();
}

uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v, int force_legacy) {
    if (resolve_wy_legacy(force_legacy)) {
        return GdnWyScratchLayout::compute(batch, h_v).total_bytes;
    }
    return GdnWyV2ScratchLayout::compute(batch, h_v).total_bytes;
}

bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err,
                 int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u) {
        err = "gdn_wy_prep: invalid h_k/h_v ratio";
        return false;
    }
    if ((qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u) {
        err = "gdn_wy_prep: qkv_stride and key_dim must be multiples of 4";
        return false;
    }
    if (scratch_dev == nullptr) {
        err = "gdn_wy_prep: null scratch_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (resolve_wy_legacy(force_legacy)) {
        const auto L = GdnWyScratchLayout::compute(batch, h_v);
        auto* base = static_cast<uint8_t*>(scratch_dev);
        auto* W_chunk = reinterpret_cast<__nv_bfloat16*>(base + L.off_W);
        auto* U_tilde = reinterpret_cast<__nv_bfloat16*>(base + L.off_U);
        auto* Q_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_Q);
        auto* K_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_K);
        auto* M_qk = reinterpret_cast<__nv_bfloat16*>(base + L.off_M);
        auto* G_last = reinterpret_cast<float*>(base + L.off_G);
        static bool prep_carveout_set = false;
        if (!prep_carveout_set) {
            (void) cudaFuncSetAttribute(gdn_wy_prep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            prep_carveout_set = true;
        }
        gdn_wy_prep_kernel<<<dim3(h_v, L.n_chunks), 128u, 0, cs>>>(
            qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
            W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
            batch, L.c_pad, L.n_chunks, qkv_stride, key_dim, h_v, h_v / h_k, eps);
        return check_launch("gdn_wy_prep", err);
    }

    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* hdr = reinterpret_cast<GdnWyV2Header*>(base);
    auto* recs = reinterpret_cast<GdnWyChunkRec*>(base + L.off_recs);
    static bool prep_v2_carveout_set = false;
    if (!prep_v2_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_prep_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        prep_v2_carveout_set = true;
    }
    gdn_wy_prep_v2_kernel<<<dim3(h_k, L.n_chunks), 128u, 0, cs>>>(
        qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        hdr, recs, batch, L.n_chunks, qkv_stride, key_dim, h_k, h_v, h_v / h_k, eps);
    return check_launch("gdn_wy_prep_v2", err);
}

template <bool kFp16TransposedState>
static bool gdn_wy_state_and_out_impl(void* state_void,
                                      const void* scratch_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t h_v,
                                      void* stream,
                                      std::string& err,
                                      bool write_state,
                                      int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    if (scratch_dev == nullptr) {
        err = "gdn_wy_state_and_out: null scratch_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (resolve_wy_legacy(force_legacy)) {
        const auto L = GdnWyScratchLayout::compute(batch, h_v);
        const auto* base = static_cast<const uint8_t*>(scratch_dev);
        const auto* W_chunk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_W);
        const auto* U_tilde = reinterpret_cast<const __nv_bfloat16*>(base + L.off_U);
        const auto* Q_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_Q);
        const auto* K_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_K);
        const auto* M_qk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_M);
        const auto* G_last = reinterpret_cast<const float*>(base + L.off_G);
        static bool so_carveout_set = false;
        if (!so_carveout_set) {
            (void) cudaFuncSetAttribute(gdn_wy_state_and_out_kernel<kFp16TransposedState>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            so_carveout_set = true;
        }
        gdn_wy_state_and_out_kernel<kFp16TransposedState><<<dim3(h_v, 4u), 256u, 0, cs>>>(
            W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
            state_void, out_dev, batch, L.c_pad, L.n_chunks, h_v, write_state);
        return check_launch("gdn_wy_state_and_out", err);
    }

    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    const auto* base = static_cast<const uint8_t*>(scratch_dev);
    const auto* hdr = reinterpret_cast<const GdnWyV2Header*>(base);
    const auto* recs = reinterpret_cast<const GdnWyChunkRec*>(base + L.off_recs);
    static bool scan_v2_carveout_set = false;
    if (!scan_v2_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_scan_v2_kernel<kFp16TransposedState>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        scan_v2_carveout_set = true;
    }
    gdn_wy_scan_v2_kernel<kFp16TransposedState><<<dim3(4u, h_v), 128u, 0, cs>>>(
        hdr, recs, state_void, out_dev, batch, L.n_chunks, h_v, write_state);
    return check_launch("gdn_wy_scan_v2", err);
}

bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state,
                          int force_legacy) {
    return gdn_wy_state_and_out_impl<false>(
        state_dev, scratch_dev, out_dev, batch, h_v, stream, err, write_state, force_legacy);
}

bool gdn_wy_state_and_out_f16(uint16_t* state_f16_dev,
                              const void* scratch_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              bool write_state,
                              int force_legacy) {
    return gdn_wy_state_and_out_impl<true>(
        state_f16_dev, scratch_dev, out_dev, batch, h_v, stream, err, write_state, force_legacy);
}

bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev,
                    const float* gamma_dev,
                    float eps,
                    bool write_state,
                    float* raw_out_scratch_dev,
                    int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!resolve_wy_legacy(force_legacy) && raw_dst != nullptr && raw_dst == qkv_dev) {
        err = "gdn_wy_prefill: out_dev/raw_out_scratch_dev must not alias qkv_dev";
        return false;
    }
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, force_legacy)) {
        return false;
    }
    if (!gdn_wy_state_and_out(state_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state, force_legacy)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}

bool gdn_wy_prefill_f16(uint16_t* state_f16_dev,
                        const float* qkv_dev,
                        const float* alpha_dev,
                        const float* beta_in_dev,
                        const float* dt_bias_dev,
                        const float* a_negexp_dev,
                        float* out_dev,
                        void* scratch_dev,
                        uint32_t batch,
                        uint32_t qkv_stride,
                        uint32_t key_dim,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err,
                        const float* z_dev,
                        const float* gamma_dev,
                        float eps,
                        bool write_state,
                        float* raw_out_scratch_dev,
                        int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill_f16: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!resolve_wy_legacy(force_legacy) && raw_dst != nullptr && raw_dst == qkv_dev) {
        err = "gdn_wy_prefill_f16: out_dev/raw_out_scratch_dev must not alias qkv_dev";
        return false;
    }
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, force_legacy)) {
        return false;
    }
    if (!gdn_wy_state_and_out_f16(state_f16_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state, force_legacy)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}



}  // namespace extensa::models::qwen4_moe::kernels
