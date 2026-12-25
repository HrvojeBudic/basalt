// src/models/dory2/kernels/dory2_kernels.cu - Blackwell CUDA kernels for Dory 2.0.
#include "basalt/models/dory2/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::dory2 {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nwarps) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint16_t to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float from_bf16(uint16_t x) {
    return __bfloat162float(__ushort_as_bfloat16(x));
}

__device__ __forceinline__ uint8_t to_f8(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float from_f8(uint8_t x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)));
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_exact(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void embed_rows_k(const uint16_t* __restrict__ embd, const int32_t* __restrict__ tok_ids,
                             int rows, int H, float* __restrict__ x) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int64_t tok = tok_ids[row];
    const uint16_t* src = embd + tok * H;
    float* dst = x + (size_t) row * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = from_bf16(src[i]);
    }
}

__global__ void norm_modulate_pack_k(const float* __restrict__ x, const float* __restrict__ norm_w,
                                     const float* __restrict__ scale, const float* __restrict__ shift,
                                     float eps, int H, uint16_t* __restrict__ act_bf16, float* __restrict__ y_f32) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const float* xr = x + (size_t) row * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, smem);
    const float inv = rsqrtf(ss / (float) H + eps);
    uint16_t* ao = act_bf16 ? act_bf16 + (size_t) row * H : nullptr;
    float* yo = y_f32 ? y_f32 + (size_t) row * H : nullptr;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float y = xr[i] * inv * norm_w[i];
        if (scale != nullptr) y = y * scale[i] + shift[i];
        if (ao) ao[i] = to_bf16(y);
        if (yo) yo[i] = y;
    }
}

__global__ void pack_bf16_k(const float* __restrict__ x, size_t n, uint16_t* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_bf16(x[i]);
}

__global__ void mul_vec_pack_k(const float* __restrict__ a, const float* __restrict__ g,
                               int rows, int D, uint16_t* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * D;
    if (idx < total) out[idx] = to_bf16(a[idx] * g[idx % D]);
}

__global__ void add_pack_k(const float* __restrict__ a, const float* __restrict__ b,
                           size_t total, uint16_t* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = to_bf16(a[idx] + b[idx]);
}

__global__ void relu2_pack_k(const float* __restrict__ up, size_t total, uint16_t* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float v = up[idx];
        const float r = v > 0.0f ? v : 0.0f;
        out[idx] = to_bf16(r * r);
    }
}

__global__ void relu2_f32_k(const float* __restrict__ up, size_t total, float* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float v = up[idx];
        const float r = v > 0.0f ? v : 0.0f;
        out[idx] = r * r;
    }
}

__global__ void residual_gate_add_k(float* __restrict__ x, const float* __restrict__ branch,
                                    const float* __restrict__ gate, int rows, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * H;
    if (idx < total) {
        const float g = gate ? gate[idx % H] : 1.0f;
        x[idx] += branch[idx] * g;
    }
}

__global__ void loop_seam_entry_k(const float* __restrict__ state, const float* __restrict__ input_h,
                                  const float* __restrict__ norm_w, const float* __restrict__ scale,
                                  const float* __restrict__ beta, const float* __restrict__ input_mix,
                                  bool first_loop, float eps, int H,
                                  float* __restrict__ loop_input_out, float* __restrict__ cur_out) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const size_t off = (size_t) row * H;
    const float* sr = state + off;
    const float* ir = input_h + off;
    float* li = loop_input_out + off;
    float* co = cur_out + off;
    if (first_loop) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = sr[i] + ir[i];
            li[i] = v;
            co[i] = v;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = sr[i] + ir[i];
        li[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, smem);
    const float inv = rsqrtf(ss / (float) H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float y = li[i] * inv * norm_w[i] * scale[i] + beta[i];
        if (input_mix) y += ir[i] * input_mix[i];
        co[i] = y;
    }
}

__global__ void state_update_exit_k(float* __restrict__ state, const float* __restrict__ cur,
                                    const float* __restrict__ proj, const float* __restrict__ proj_bias,
                                    const float* __restrict__ base_alpha_raw, const float* __restrict__ exit_gate,
                                    int rows, int H) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * H;
    if (idx < total) {
        const int h = (int) (idx % H);
        const float b = sigmoid_exact(proj[idx] + proj_bias[h]) * softplus_exact(base_alpha_raw[h]);
        const float s = state[idx];
        const float ns = s + b * (cur[idx] - s);
        state[idx] = s + exit_gate[h] * (ns - s);
    }
}

__global__ void gdp_conv1d_silu_k(const float* __restrict__ mixed, const float* __restrict__ conv_w,
                                  float* __restrict__ conv_state, int rows, int C,
                                  float* __restrict__ conv_out, float* __restrict__ conv_snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[c];
    float s1 = conv_state[C + c];
    float s2 = conv_state[2 * C + c];
    const float w0 = conv_w[c];
    const float w1 = conv_w[C + c];
    const float w2 = conv_w[2 * C + c];
    const float w3 = conv_w[3 * C + c];

    for (int t = 0; t < rows; ++t) {
        const size_t off = (size_t) t * C + c;
        const float x = mixed[off];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        conv_out[off] = silu(sum);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snaps) {
            float* sn = conv_snaps + (size_t) t * 3 * C;
            sn[c] = s0;
            sn[C + c] = s1;
            sn[2 * C + c] = s2;
        }
    }
    conv_state[c] = s0;
    conv_state[C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// 1 warp (32 threads) per value head (96 heads -> 96 blocks).
// Each thread v = 0..31 holds the ENTIRE row S[v, 0..63] in registers!
// Zero cross-thread reduction for S @ k_s and S @ q -> maximal Blackwell throughput.
template <int SK = 64, int SV = 32, int M = 3>
__global__ void gdp_recurrence_k(const float* __restrict__ conv_out, const float* __restrict__ ab,
                                 const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                                 float* __restrict__ ssm_state, int rows, int hk, int hv,
                                 float* __restrict__ gdp_out, float* __restrict__ state_snaps) {
    const int head = blockIdx.x;
    const int v = threadIdx.x;   // 0..31
    if (head >= hv || v >= SV) return;
    const int g_idx = head / (hv / hk);
    const int vd = hv * SV;
    const int kd = hk * SK;
    const int cd = M * vd + (M + 1) * kd;
    const int ab_stride = (M + 1) * hv;
    const float neg_a = ssm_a[head];   // already -exp(A_log)
    const float dt_b = dt_bias[head];
    const float q_scale = 1.0f / sqrtf((float) SK);

    __shared__ float k_sh[SK];
    __shared__ float q_sh[SK];

    // Load S[v, 0..63] into registers
    float* st_base = ssm_state + ((size_t) head * SV + v) * SK;
    float s_reg[SK];
#pragma unroll
    for (int j = 0; j < SK; ++j) s_reg[j] = st_base[j];

    for (int t = 0; t < rows; ++t) {
        const float* crow = conv_out + (size_t) t * cd;
        const float* ab_row = ab + (size_t) t * ab_stride;

        // Decay on step s = 0 only
        const float a_val = ab_row[head];
        const float g_val = neg_a * softplus_exact(a_val + dt_b);
        const float decay = expf(g_val);
#pragma unroll
        for (int j = 0; j < SK; ++j) s_reg[j] *= decay;

        // M Householder delta-rule updates
#pragma unroll
        for (int s = 0; s < M; ++s) {
            const float* kp = crow + (size_t) M * vd + (size_t) s * kd + (size_t) g_idx * SK;
            const float k0 = kp[v];
            const float k1 = kp[v + 32];
            const float n2 = warp_sum(k0 * k0 + k1 * k1);
            const float k_inv = rsqrtf(n2 + 1e-6f);
            k_sh[v] = k0 * k_inv;
            k_sh[v + 32] = k1 * k_inv;
            __syncwarp();

            const float v_val = crow[(size_t) s * vd + (size_t) head * SV + v];
            const float beta = sigmoid_exact(ab_row[(s + 1) * hv + head]);

            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < SK; ++j) dot += s_reg[j] * k_sh[j];
            const float delta = (v_val - dot) * beta;
#pragma unroll
            for (int j = 0; j < SK; ++j) s_reg[j] += delta * k_sh[j];
            __syncwarp();
        }

        // Output read after final Householder update
        const float* qp = crow + (size_t) M * vd + (size_t) M * kd + (size_t) g_idx * SK;
        const float q0 = qp[v];
        const float q1 = qp[v + 32];
        const float qn2 = warp_sum(q0 * q0 + q1 * q1);
        const float q_inv = rsqrtf(qn2 + 1e-6f) * q_scale;
        q_sh[v] = q0 * q_inv;
        q_sh[v + 32] = q1 * q_inv;
        __syncwarp();

        float o_val = 0.0f;
#pragma unroll
        for (int j = 0; j < SK; ++j) o_val += s_reg[j] * q_sh[j];
        gdp_out[(size_t) t * vd + (size_t) head * SV + v] = o_val;

        if (state_snaps) {
            float* sn = state_snaps + ((size_t) t * hv + head) * SV * SK + v * SK;
#pragma unroll
            for (int j = 0; j < SK; ++j) sn[j] = s_reg[j];
        }
        __syncwarp();
    }

#pragma unroll
    for (int j = 0; j < SK; ++j) st_base[j] = s_reg[j];
}

// Grid: (rows, hk=8), Block: 128 threads; group_size = vd / hk (384 for Dory 2.0 4B).
__global__ void gated_group_rms_norm_pack_k(const float* __restrict__ o, const float* __restrict__ z,
                                            const float* __restrict__ norm_w, float eps, int vd, int hk,
                                            uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    const int gsize = vd / hk;
    const int col0 = grp * gsize;
    const size_t base = (size_t) row * vd + col0;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) {
        const float zv = z[base + i];
        const float y = o[base + i] * zv * sigmoid_exact(zv);
        ss += y * y;
    }
    ss = block_sum(ss, smem);
    const float inv = rsqrtf(ss / (float) gsize + eps);
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) {
        const float zv = z[base + i];
        const float y = o[base + i] * zv * sigmoid_exact(zv) * inv * norm_w[col0 + i];
        if (act_bf16) act_bf16[base + i] = to_bf16(y);
        if (out_f32) out_f32[base + i] = y;
    }
}

__global__ void nope_gqa_write_kv_k(const float* __restrict__ k, const float* __restrict__ v,
                                    const int32_t* __restrict__ pos, int rows, int kvd,
                                    void* __restrict__ k_cache, void* __restrict__ v_cache, int kv_f8) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int64_t p = pos[row];
    const size_t src_off = (size_t) row * kvd;
    const size_t dst_off = (size_t) p * kvd;
    if (kv_f8) {
        uint8_t* kc = static_cast<uint8_t*>(k_cache) + dst_off;
        uint8_t* vc = static_cast<uint8_t*>(v_cache) + dst_off;
        for (int i = threadIdx.x; i < kvd; i += blockDim.x) {
            kc[i] = to_f8(k[src_off + i]);
            vc[i] = to_f8(v[src_off + i]);
        }
    } else {
        uint16_t* kc = static_cast<uint16_t*>(k_cache) + dst_off;
        uint16_t* vc = static_cast<uint16_t*>(v_cache) + dst_off;
        for (int i = threadIdx.x; i < kvd; i += blockDim.x) {
            kc[i] = __half_as_ushort(__float2half_rn(k[src_off + i]));
            vc[i] = __half_as_ushort(__float2half_rn(v[src_off + i]));
        }
    }
}

// Fast multi-warp online-softmax NoPE GQA (hd=128, zero __syncthreads() in KV loop!).
// Grid: (rows, n_head=24), Block: kWarps * 32 threads (8 warps for rows<=4, 4 warps otherwise).
// Each warp processes t = warp, warp+kWarps, ... with 4 dims/lane in registers, then 1 final warp-merge.
template <int kWarps>
__global__ void nope_gqa_attn_fast_k(const float* __restrict__ q, const int32_t* __restrict__ pos,
                                     int n_head, int n_kv, int hd,
                                     const void* __restrict__ k_cache, const void* __restrict__ v_cache, int kv_f8,
                                     uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_acc[kWarps][128];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kv_h = h / (n_head / n_kv);
    const int kvd = n_kv * hd;
    const int qd = n_head * hd;
    const int p_end = pos[row];
    const float scale = 1.0f / sqrtf((float) hd);

    // Load 4 query elements per lane into registers (hd == 128).
    const int d0 = lane * 4;
    const float* qr = q + (size_t) row * qd + h * hd + d0;
    const float q0 = qr[0] * scale;
    const float q1 = qr[1] * scale;
    const float q2 = qr[2] * scale;
    const float q3 = qr[3] * scale;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const uint8_t* kc8 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc8 = static_cast<const uint8_t*>(v_cache);
    const uint16_t* kc16 = static_cast<const uint16_t*>(k_cache);
    const uint16_t* vc16 = static_cast<const uint16_t*>(v_cache);

    const size_t base_col = (size_t) kv_h * hd + d0;
    for (int t = warp; t <= p_end; t += kWarps) {
        const size_t kv_off = (size_t) t * kvd + base_col;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (kv_f8) {
            const uchar4 kp = *reinterpret_cast<const uchar4*>(kc8 + kv_off);
            const uchar4 vp = *reinterpret_cast<const uchar4*>(vc8 + kv_off);
            k0 = from_f8(kp.x); k1 = from_f8(kp.y); k2 = from_f8(kp.z); k3 = from_f8(kp.w);
            v0 = from_f8(vp.x); v1 = from_f8(vp.y); v2 = from_f8(vp.z); v3 = from_f8(vp.w);
        } else {
            const ushort4 kp = *reinterpret_cast<const ushort4*>(kc16 + kv_off);
            const ushort4 vp = *reinterpret_cast<const ushort4*>(vc16 + kv_off);
            k0 = __half2float(__ushort_as_half(kp.x));
            k1 = __half2float(__ushort_as_half(kp.y));
            k2 = __half2float(__ushort_as_half(kp.z));
            k3 = __half2float(__ushort_as_half(kp.w));
            v0 = __half2float(__ushort_as_half(vp.x));
            v1 = __half2float(__ushort_as_half(vp.y));
            v2 = __half2float(__ushort_as_half(vp.z));
            v3 = __half2float(__ushort_as_half(vp.w));
        }
        const float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        const float m_new = fmaxf(m_run, dot);
        const float alpha = __expf(m_run - m_new);
        const float beta = __expf(dot - m_new);
        l_run = l_run * alpha + beta;
        a0 = a0 * alpha + beta * v0;
        a1 = a1 * alpha + beta * v1;
        a2 = a2 * alpha + beta * v2;
        a3 = a3 * alpha + beta * v3;
        m_run = m_new;
    }

    if (lane == 0) {
        sm_m[warp] = m_run;
        sm_l[warp] = l_run;
    }
    sm_acc[warp][d0 + 0] = a0;
    sm_acc[warp][d0 + 1] = a1;
    sm_acc[warp][d0 + 2] = a2;
    sm_acc[warp][d0 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) mg = fmaxf(mg, sm_m[w]);
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float sc = __expf(sm_m[w] - mg);
                lg += sm_l[w] * sc;
                o0 += sm_acc[w][d0 + 0] * sc;
                o1 += sm_acc[w][d0 + 1] * sc;
                o2 += sm_acc[w][d0 + 2] * sc;
                o3 += sm_acc[w][d0 + 3] * sc;
            }
        }
        const float inv = lg > 0.0f ? (1.0f / lg) : 0.0f;
        const size_t out_off = (size_t) row * qd + h * hd + d0;
        if (act_bf16) {
            act_bf16[out_off + 0] = to_bf16(o0 * inv);
            act_bf16[out_off + 1] = to_bf16(o1 * inv);
            act_bf16[out_off + 2] = to_bf16(o2 * inv);
            act_bf16[out_off + 3] = to_bf16(o3 * inv);
        }
        if (out_f32) {
            out_f32[out_off + 0] = o0 * inv;
            out_f32[out_off + 1] = o1 * inv;
            out_f32[out_off + 2] = o2 * inv;
            out_f32[out_off + 3] = o3 * inv;
        }
    }
}

// Generic fallback for any head_dim != 128
__global__ void nope_gqa_attn_k(const float* __restrict__ q, const int32_t* __restrict__ pos,
                                int n_head, int n_kv, int hd,
                                const void* __restrict__ k_cache, const void* __restrict__ v_cache, int kv_f8,
                                uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= hd) return;

    const int kv_h = h / (n_head / n_kv);
    const int kvd = n_kv * hd;
    const int qd = n_head * hd;
    const int p_end = pos[row];
    const float scale = 1.0f / sqrtf((float) hd);
    const float q_val = q[(size_t) row * qd + h * hd + d] * scale;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float acc = 0.0f;

    const uint8_t* kc8 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc8 = static_cast<const uint8_t*>(v_cache);
    const uint16_t* kc16 = static_cast<const uint16_t*>(k_cache);
    const uint16_t* vc16 = static_cast<const uint16_t*>(v_cache);

    for (int t = 0; t <= p_end; ++t) {
        const size_t kv_off = (size_t) t * kvd + kv_h * hd + d;
        const float k_val = kv_f8 ? from_f8(kc8[kv_off]) : __half2float(__ushort_as_half(kc16[kv_off]));
        const float v_val = kv_f8 ? from_f8(vc8[kv_off]) : __half2float(__ushort_as_half(vc16[kv_off]));
        const float dot = block_sum(q_val * k_val, smem);
        const float m_new = fmaxf(m_run, dot);
        const float alpha = __expf(m_run - m_new);
        const float beta = __expf(dot - m_new);
        l_run = l_run * alpha + beta;
        acc = acc * alpha + beta * v_val;
        m_run = m_new;
    }

    const float out_val = l_run > 0.0f ? (acc / l_run) : 0.0f;
    const size_t out_off = (size_t) row * qd + h * hd + d;
    if (act_bf16) act_bf16[out_off] = to_bf16(out_val);
    if (out_f32) out_f32[out_off] = out_val;
}

__global__ void add_f32_k(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

}  // namespace

void embed_rows(const uint16_t* embd, const int32_t* tok_ids, int rows, int H, float* x, void* stream) {
    if (rows <= 0) return;
    embed_rows_k<<<rows, 256, 0, (cudaStream_t) stream>>>(embd, tok_ids, rows, H, x);
}

void norm_modulate_pack(const float* x, const float* norm_w, const float* scale, const float* shift,
                        float eps, int rows, int H, uint16_t* act_bf16, float* y_f32, void* stream) {
    if (rows <= 0) return;
    norm_modulate_pack_k<<<rows, 256, 0, (cudaStream_t) stream>>>(x, norm_w, scale, shift, eps, H, act_bf16, y_f32);
}

void pack_bf16(const float* x, int rows, int H, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    pack_bf16_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, n, act_bf16);
}

void mul_vec_pack(const float* a, const float* gate_vec, int rows, int D, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * D;
    if (n == 0) return;
    mul_vec_pack_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(a, gate_vec, rows, D, act_bf16);
}

void add_pack(const float* a, const float* b, int rows, int H, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    add_pack_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(a, b, n, act_bf16);
}

void relu2_pack(const float* up, int rows, int F, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * F;
    if (n == 0) return;
    relu2_pack_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(up, n, act_bf16);
}

void relu2_f32(const float* up, int rows, int F, float* out, void* stream) {
    const size_t n = (size_t) rows * F;
    if (n == 0) return;
    relu2_f32_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(up, n, out);
}

void residual_gate_add(float* x, const float* branch, const float* gate, int rows, int H, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    residual_gate_add_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, branch, gate, rows, H);
}

void loop_seam_entry(const float* state, const float* input_h, const float* entry_norm_w,
                     const float* entry_scale, const float* entry_beta, const float* input_mix,
                     bool first_loop, float eps, int rows, int H,
                     float* loop_input_out, float* cur_out, void* stream) {
    if (rows <= 0) return;
    loop_seam_entry_k<<<rows, 256, 0, (cudaStream_t) stream>>>(
        state, input_h, entry_norm_w, entry_scale, entry_beta, input_mix, first_loop, eps, H, loop_input_out, cur_out);
}

void state_update_exit(float* state, const float* cur, const float* proj, const float* proj_bias,
                       const float* base_alpha_raw, const float* exit_gate,
                       int rows, int H, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    state_update_exit_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        state, cur, proj, proj_bias, base_alpha_raw, exit_gate, rows, H);
}

void copy_f32(float* dst, const float* src, size_t count, void* stream) {
    if (count == 0) return;
    cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}

void gdp_conv1d_silu(const float* mixed, const float* conv_w, float* conv_state,
                     int rows, int C, float* conv_out, float* conv_snaps, void* stream) {
    if (rows <= 0) return;
    gdp_conv1d_silu_k<<<(C + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        mixed, conv_w, conv_state, rows, C, conv_out, conv_snaps);
}

void gdp_recurrence(const float* conv_out, const float* ab, const float* ssm_a, const float* dt_bias,
                    float* ssm_state, int rows, int hk, int hv, int sk, int sv, int m,
                    float* gdp_out, float* state_snaps, void* stream) {
    if (rows <= 0) return;
    (void) sk; (void) sv; (void) m;   // Dory 2.0 4B specializes sk=64, sv=32, m=3
    gdp_recurrence_k<64, 32, 3><<<hv, 32, 0, (cudaStream_t) stream>>>(
        conv_out, ab, ssm_a, dt_bias, ssm_state, rows, hk, hv, gdp_out, state_snaps);
}

void gated_group_rms_norm_pack(const float* gdp_out, const float* z, const float* norm_w,
                               float eps, int rows, int vd, int hk,
                               uint16_t* act_bf16, float* out_f32, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) hk);
    gated_group_rms_norm_pack_k<<<grid, 128, 0, (cudaStream_t) stream>>>(
        gdp_out, z, norm_w, eps, vd, hk, act_bf16, out_f32);
}

void nope_gqa_write_kv(const float* k, const float* v, const int32_t* pos, int rows,
                       int n_kv, int hd, void* k_cache, void* v_cache, KvType kv_type, void* stream) {
    if (rows <= 0) return;
    nope_gqa_write_kv_k<<<rows, 256, 0, (cudaStream_t) stream>>>(
        k, v, pos, rows, n_kv * hd, k_cache, v_cache, kv_type == KvType::F8 ? 1 : 0);
}

void nope_gqa_attn(const float* q, const int32_t* pos, int rows, int n_head, int n_kv, int hd,
                   const void* k_cache, const void* v_cache, KvType kv_type,
                   uint16_t* act_bf16, float* out_f32, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) n_head);
    const int kv_f8 = kv_type == KvType::F8 ? 1 : 0;
    if (hd == 128) {
        if (rows <= 4) {
            nope_gqa_attn_fast_k<8><<<grid, 256, 0, (cudaStream_t) stream>>>(
                q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, act_bf16, out_f32);
        } else {
            nope_gqa_attn_fast_k<4><<<grid, 128, 0, (cudaStream_t) stream>>>(
                q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, act_bf16, out_f32);
        }
        return;
    }
    nope_gqa_attn_k<<<grid, 128, 0, (cudaStream_t) stream>>>(
        q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, act_bf16, out_f32);
}

void copy_gdp_state(float* dst_ssm, const float* src_ssm, float* dst_conv, const float* src_conv,
                    size_t ssm_floats, size_t conv_floats, void* stream) {
    auto s = (cudaStream_t) stream;
    if (ssm_floats > 0) cudaMemcpyAsync(dst_ssm, src_ssm, ssm_floats * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (conv_floats > 0) cudaMemcpyAsync(dst_conv, src_conv, conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void add_f32(float* dst, const float* a, const float* b, size_t count, void* stream) {
    if (count == 0) return;
    add_f32_k<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(dst, a, b, count);
}

void copy_slice_f32(float* dst, const float* snaps, size_t idx, size_t slice_floats, void* stream) {
    if (slice_floats == 0) return;
    cudaMemcpyAsync(dst, snaps + idx * slice_floats, slice_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}

}  // namespace basalt::models::dory2
