// src/models/dory2/kernels/dory2_kernels.cu - Blackwell (sm_120) CUDA kernels for Dory 2.0 (PDL + vectorized + fused + Split-K).
#include "basalt/models/dory2/kernels.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::dory2 {
namespace {

using kernels::launch_pdl;
using kernels::pdl_launch_dependents;
using kernels::pdl_wait;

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

__device__ __forceinline__ uint2 pack_bf16x4(float a, float b, float c, float d) {
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(c, d);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 v) {
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 f0 = __bfloat1622float2(p0);
    const float2 f1 = __bfloat1622float2(p1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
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
    pdl_launch_dependents();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int64_t tok = tok_ids[row];
    const uint16_t* src = embd + tok * H;
    float* dst = x + (size_t) row * H;
    if ((H & 3) == 0) {
        const uint2* src4 = reinterpret_cast<const uint2*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) dst4[i] = unpack_bf16x4(src4[i]);
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = from_bf16(src[i]);
    }
}

__global__ void norm_modulate_pack_k(const float* __restrict__ x, const float* __restrict__ norm_w,
                                     const float* __restrict__ scale, const float* __restrict__ shift,
                                     float eps, int H, uint16_t* __restrict__ act_bf16, float* __restrict__ y_f32) {
    __shared__ float smem[32];
    pdl_launch_dependents();
    const int row = blockIdx.x;
    const bool vec4 = (H & 3) == 0;
    const float* xr = x + (size_t) row * H;
    uint16_t* ao = act_bf16 ? act_bf16 + (size_t) row * H : nullptr;
    float* yo = y_f32 ? y_f32 + (size_t) row * H : nullptr;

    pdl_wait();
    float ss = 0.0f;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum(ss, smem);
        const float inv = rsqrtf(ss / (float) H + eps);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        const float4* sc4 = scale ? reinterpret_cast<const float4*>(scale) : nullptr;
        const float4* sh4 = shift ? reinterpret_cast<const float4*>(shift) : nullptr;
        uint2* ao4 = ao ? reinterpret_cast<uint2*>(ao) : nullptr;
        float4* yo4 = yo ? reinterpret_cast<float4*>(yo) : nullptr;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 nw = nw4[i];
            float4 o = make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w);
            if (sc4) {
                const float4 sc = sc4[i];
                const float4 sh = sh4[i];
                o = make_float4(o.x * sc.x + sh.x, o.y * sc.y + sh.y, o.z * sc.z + sh.z, o.w * sc.w + sh.w);
            }
            if (ao4) ao4[i] = pack_bf16x4(o.x, o.y, o.z, o.w);
            if (yo4) yo4[i] = o;
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = xr[i];
            ss += v * v;
        }
        ss = block_sum(ss, smem);
        const float inv = rsqrtf(ss / (float) H + eps);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float y = xr[i] * inv * norm_w[i];
            if (scale != nullptr) y = y * scale[i] + shift[i];
            if (ao) ao[i] = to_bf16(y);
            if (yo) yo[i] = y;
        }
    }
}

// Fused x += branch * prev_gate; y = RMSNorm(x, next_norm_w, eps) * next_scale + next_shift; pack BF16 (+ optional F32).
__global__ void residual_gate_norm_modulate_pack_k(float* __restrict__ x, const float* __restrict__ branch,
                                                   const float* __restrict__ prev_gate,
                                                   const float* __restrict__ next_norm_w,
                                                   const float* __restrict__ next_scale,
                                                   const float* __restrict__ next_shift,
                                                   float eps, int H,
                                                   uint16_t* __restrict__ act_bf16, float* __restrict__ y_f32) {
    __shared__ float smem[32];
    pdl_launch_dependents();
    const int row = blockIdx.x;
    const size_t off = (size_t) row * H;
    float* xr = x + off;
    const float* br = branch + off;
    uint16_t* ao = act_bf16 ? act_bf16 + off : nullptr;
    float* yo = y_f32 ? y_f32 + off : nullptr;

    pdl_wait();
    float ss = 0.0f;
    if ((H & 3) == 0) {
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        const float4* g4 = prev_gate ? reinterpret_cast<const float4*>(prev_gate) : nullptr;
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            float4 v = x4[i];
            const float4 b = b4[i];
            if (g4) {
                const float4 g = g4[i];
                v.x += b.x * g.x; v.y += b.y * g.y; v.z += b.z * g.z; v.w += b.w * g.w;
            } else {
                v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
            }
            x4[i] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum(ss, smem);
        const float inv = rsqrtf(ss / (float) H + eps);
        const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w);
        const float4* sc4 = next_scale ? reinterpret_cast<const float4*>(next_scale) : nullptr;
        const float4* sh4 = next_shift ? reinterpret_cast<const float4*>(next_shift) : nullptr;
        uint2* ao4 = ao ? reinterpret_cast<uint2*>(ao) : nullptr;
        float4* yo4 = yo ? reinterpret_cast<float4*>(yo) : nullptr;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 nw = nw4[i];
            float4 o = make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w);
            if (sc4) {
                const float4 sc = sc4[i];
                const float4 sh = sh4[i];
                o = make_float4(o.x * sc.x + sh.x, o.y * sc.y + sh.y, o.z * sc.z + sh.z, o.w * sc.w + sh.w);
            }
            if (ao4) ao4[i] = pack_bf16x4(o.x, o.y, o.z, o.w);
            if (yo4) yo4[i] = o;
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float g = prev_gate ? prev_gate[i] : 1.0f;
            const float v = xr[i] + br[i] * g;
            xr[i] = v;
            ss += v * v;
        }
        ss = block_sum(ss, smem);
        const float inv = rsqrtf(ss / (float) H + eps);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float y = xr[i] * inv * next_norm_w[i];
            if (next_scale != nullptr) y = y * next_scale[i] + next_shift[i];
            if (ao) ao[i] = to_bf16(y);
            if (yo) yo[i] = y;
        }
    }
}

__global__ void mul_row_scales_k(float* __restrict__ y, const float* __restrict__ row_scales,
                                 int rows, int cols, int64_t ld_y) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    float* yr = y + (size_t) row * (size_t) ld_y;
    if ((cols & 3) == 0 && (ld_y & 3) == 0) {
        float4* y4 = reinterpret_cast<float4*>(yr);
        const float4* s4 = reinterpret_cast<const float4*>(row_scales);
        const int c4 = cols >> 2;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c4; i += gridDim.x * blockDim.x) {
            const float4 v = y4[i];
            const float4 s = s4[i];
            y4[i] = make_float4(v.x * s.x, v.y * s.y, v.z * s.z, v.w * s.w);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
            yr[i] *= row_scales[i];
        }
    }
}

__global__ void pack_bf16_k(const float* __restrict__ x, size_t n, uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    if ((n & 3) == 0) {
        const size_t n4 = n >> 2;
        const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n4) {
            const float4 v = reinterpret_cast<const float4*>(x)[i];
            reinterpret_cast<uint2*>(out)[i] = pack_bf16x4(v.x, v.y, v.z, v.w);
        }
    } else {
        const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) out[i] = to_bf16(x[i]);
    }
}

__global__ void mul_vec_pack_k(const float* __restrict__ a, const float* __restrict__ g,
                               int rows, int D, uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        const size_t total4 = (size_t) rows * D4;
        if (idx < total4) {
            const float4 av = reinterpret_cast<const float4*>(a)[idx];
            const float4 gv = reinterpret_cast<const float4*>(g)[idx % D4];
            reinterpret_cast<uint2*>(out)[idx] = pack_bf16x4(av.x * gv.x, av.y * gv.y, av.z * gv.z, av.w * gv.w);
        }
    } else {
        const size_t total = (size_t) rows * D;
        if (idx < total) out[idx] = to_bf16(a[idx] * g[idx % D]);
    }
}

__global__ void add_pack_k(const float* __restrict__ a, const float* __restrict__ b,
                           size_t total, uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t t4 = total >> 2;
        if (idx < t4) {
            const float4 av = reinterpret_cast<const float4*>(a)[idx];
            const float4 bv = reinterpret_cast<const float4*>(b)[idx];
            reinterpret_cast<uint2*>(out)[idx] = pack_bf16x4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
        }
    } else {
        if (idx < total) out[idx] = to_bf16(a[idx] + b[idx]);
    }
}

__global__ void relu2_pack_k(const float* __restrict__ up, size_t total, uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t t4 = total >> 2;
        if (idx < t4) {
            const float4 v = reinterpret_cast<const float4*>(up)[idx];
            const float rx = v.x > 0.0f ? v.x * v.x : 0.0f;
            const float ry = v.y > 0.0f ? v.y * v.y : 0.0f;
            const float rz = v.z > 0.0f ? v.z * v.z : 0.0f;
            const float rw = v.w > 0.0f ? v.w * v.w : 0.0f;
            reinterpret_cast<uint2*>(out)[idx] = pack_bf16x4(rx, ry, rz, rw);
        }
    } else if (idx < total) {
        const float v = up[idx];
        const float r = v > 0.0f ? v : 0.0f;
        out[idx] = to_bf16(r * r);
    }
}

__global__ void relu2_f32_k(const float* __restrict__ up, size_t total, float* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t t4 = total >> 2;
        if (idx < t4) {
            const float4 v = reinterpret_cast<const float4*>(up)[idx];
            reinterpret_cast<float4*>(out)[idx] = make_float4(
                v.x > 0.0f ? v.x * v.x : 0.0f,
                v.y > 0.0f ? v.y * v.y : 0.0f,
                v.z > 0.0f ? v.z * v.z : 0.0f,
                v.w > 0.0f ? v.w * v.w : 0.0f);
        }
    } else if (idx < total) {
        const float v = up[idx];
        const float r = v > 0.0f ? v : 0.0f;
        out[idx] = r * r;
    }
}

__global__ void residual_gate_add_k(float* __restrict__ x, const float* __restrict__ branch,
                                    const float* __restrict__ gate, int rows, int H) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const size_t total4 = (size_t) rows * H4;
        if (idx < total4) {
            float4* x4 = reinterpret_cast<float4*>(x);
            const float4* b4 = reinterpret_cast<const float4*>(branch);
            float4 v = x4[idx];
            const float4 b = b4[idx];
            if (gate) {
                const float4 g = reinterpret_cast<const float4*>(gate)[idx % H4];
                v.x += b.x * g.x; v.y += b.y * g.y; v.z += b.z * g.z; v.w += b.w * g.w;
            } else {
                v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
            }
            x4[idx] = v;
        }
    } else {
        const size_t total = (size_t) rows * H;
        if (idx < total) {
            const float g = gate ? gate[idx % H] : 1.0f;
            x[idx] += branch[idx] * g;
        }
    }
}

__global__ void loop_seam_entry_k(const float* __restrict__ state, const float* __restrict__ input_h,
                                  const float* __restrict__ norm_w, const float* __restrict__ scale,
                                  const float* __restrict__ beta, const float* __restrict__ input_mix,
                                  bool first_loop, float eps, int H,
                                  float* __restrict__ loop_input_out, float* __restrict__ cur_out) {
    __shared__ float smem[32];
    pdl_launch_dependents();
    const int row = blockIdx.x;
    const size_t off = (size_t) row * H;
    const float* sr = state + off;
    const float* ir = input_h + off;
    float* li = loop_input_out + off;
    float* co = cur_out + off;

    pdl_wait();
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(sr);
        const float4* i4 = reinterpret_cast<const float4*>(ir);
        float4* li4 = reinterpret_cast<float4*>(li);
        float4* co4 = reinterpret_cast<float4*>(co);
        if (first_loop) {
            for (int i = threadIdx.x; i < H4; i += blockDim.x) {
                const float4 s = s4[i];
                const float4 ih = i4[i];
                const float4 v = make_float4(s.x + ih.x, s.y + ih.y, s.z + ih.z, s.w + ih.w);
                li4[i] = v;
                co4[i] = v;
            }
            return;
        }
        float ss = 0.0f;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 s = s4[i];
            const float4 ih = i4[i];
            const float4 v = make_float4(s.x + ih.x, s.y + ih.y, s.z + ih.z, s.w + ih.w);
            li4[i] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum(ss, smem);
        const float inv = rsqrtf(ss / (float) H + eps);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        const float4* sc4 = reinterpret_cast<const float4*>(scale);
        const float4* bt4 = reinterpret_cast<const float4*>(beta);
        const float4* im4 = input_mix ? reinterpret_cast<const float4*>(input_mix) : nullptr;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 v = li4[i];
            const float4 nw = nw4[i];
            const float4 sc = sc4[i];
            const float4 bt = bt4[i];
            float4 y = make_float4(v.x * inv * nw.x * sc.x + bt.x, v.y * inv * nw.y * sc.y + bt.y,
                                   v.z * inv * nw.z * sc.z + bt.z, v.w * inv * nw.w * sc.w + bt.w);
            if (im4) {
                const float4 ih = i4[i];
                const float4 im = im4[i];
                y.x += ih.x * im.x; y.y += ih.y * im.y; y.z += ih.z * im.z; y.w += ih.w * im.w;
            }
            co4[i] = y;
        }
        return;
    }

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
    pdl_launch_dependents();
    pdl_wait();
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const size_t total4 = (size_t) rows * H4;
        if (idx < total4) {
            const int h4 = (int) (idx % H4);
            float4* st4 = reinterpret_cast<float4*>(state);
            const float4 s = st4[idx];
            const float4 c = reinterpret_cast<const float4*>(cur)[idx];
            const float4 p = reinterpret_cast<const float4*>(proj)[idx];
            const float4 pb = reinterpret_cast<const float4*>(proj_bias)[h4];
            const float4 ba = reinterpret_cast<const float4*>(base_alpha_raw)[h4];
            const float4 eg = reinterpret_cast<const float4*>(exit_gate)[h4];
            const float bx = sigmoid_exact(p.x + pb.x) * softplus_exact(ba.x);
            const float by = sigmoid_exact(p.y + pb.y) * softplus_exact(ba.y);
            const float bz = sigmoid_exact(p.z + pb.z) * softplus_exact(ba.z);
            const float bw = sigmoid_exact(p.w + pb.w) * softplus_exact(ba.w);
            st4[idx] = make_float4(
                s.x + eg.x * bx * (c.x - s.x),
                s.y + eg.y * by * (c.y - s.y),
                s.z + eg.z * bz * (c.z - s.z),
                s.w + eg.w * bw * (c.w - s.w));
        }
    } else {
        const size_t total = (size_t) rows * H;
        if (idx < total) {
            const int h = (int) (idx % H);
            const float b = sigmoid_exact(proj[idx] + proj_bias[h]) * softplus_exact(base_alpha_raw[h]);
            const float s = state[idx];
            const float ns = s + b * (cur[idx] - s);
            state[idx] = s + exit_gate[h] * (ns - s);
        }
    }
}

__global__ void gdp_conv1d_silu_k(const float* __restrict__ mixed, const float* __restrict__ conv_w,
                                  float* __restrict__ conv_state, int rows, int C,
                                  float* __restrict__ conv_out, float* __restrict__ conv_snaps) {
    pdl_launch_dependents();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    // Constant weights loaded before pdl_wait to overlap with previous GEMM tail.
    const float w0 = conv_w[c];
    const float w1 = conv_w[C + c];
    const float w2 = conv_w[2 * C + c];
    const float w3 = conv_w[3 * C + c];
    pdl_wait();
    float s0 = conv_state[c];
    float s1 = conv_state[C + c];
    float s2 = conv_state[2 * C + c];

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
// Vectorized float4 load/store of S[v, 0..63] in registers (16x128-bit transactions).
template <int SK = 64, int SV = 32, int M = 3>
__global__ void gdp_recurrence_k(const float* __restrict__ conv_out, const float* __restrict__ ab,
                                 const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                                 float* __restrict__ ssm_state, int rows, int hk, int hv,
                                 float* __restrict__ gdp_out, float* __restrict__ state_snaps) {
    pdl_launch_dependents();
    const int head = blockIdx.x;
    const int v = threadIdx.x;   // 0..31
    if (head >= hv || v >= SV) return;
    const int g_idx = head / (hv / hk);
    const int vd = hv * SV;
    const int kd = hk * SK;
    const int cd = M * vd + (M + 1) * kd;
    const int ab_stride = (M + 1) * hv;
    const float neg_a = ssm_a[head];
    const float dt_b = dt_bias[head];
    const float q_scale = 1.0f / sqrtf((float) SK);

    __shared__ float k_sh[SK];
    __shared__ float q_sh[SK];

    pdl_wait();
    // Vectorized float4 load of S[v, 0..63] into registers
    float* st_base = ssm_state + ((size_t) head * SV + v) * SK;
    float s_reg[SK];
    const float4* st4 = reinterpret_cast<const float4*>(st_base);
#pragma unroll
    for (int j = 0; j < SK / 4; ++j) {
        const float4 r = st4[j];
        s_reg[j * 4 + 0] = r.x;
        s_reg[j * 4 + 1] = r.y;
        s_reg[j * 4 + 2] = r.z;
        s_reg[j * 4 + 3] = r.w;
    }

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
            float4* sn4 = reinterpret_cast<float4*>(state_snaps + ((size_t) t * hv + head) * SV * SK + v * SK);
#pragma unroll
            for (int j = 0; j < SK / 4; ++j) {
                sn4[j] = make_float4(s_reg[j * 4 + 0], s_reg[j * 4 + 1], s_reg[j * 4 + 2], s_reg[j * 4 + 3]);
            }
        }
        __syncwarp();
    }

    float4* dst4 = reinterpret_cast<float4*>(st_base);
#pragma unroll
    for (int j = 0; j < SK / 4; ++j) {
        dst4[j] = make_float4(s_reg[j * 4 + 0], s_reg[j * 4 + 1], s_reg[j * 4 + 2], s_reg[j * 4 + 3]);
    }
}

// Grid: (rows, hk=8), Block: 128 threads; group_size = vd / hk (384 for Dory 2.0 4B).
__global__ void gated_group_rms_norm_pack_k(const float* __restrict__ o, const float* __restrict__ z,
                                            const float* __restrict__ norm_w, float eps, int vd, int hk,
                                            uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    __shared__ float smem[32];
    pdl_launch_dependents();
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    const int gsize = vd / hk;
    const int col0 = grp * gsize;
    const size_t base = (size_t) row * vd + col0;

    pdl_wait();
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
    pdl_launch_dependents();
    pdl_wait();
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
template <int kWarps>
__global__ void nope_gqa_attn_fast_k(const float* __restrict__ q, const int32_t* __restrict__ pos,
                                     int n_head, int n_kv, int hd,
                                     const void* __restrict__ k_cache, const void* __restrict__ v_cache, int kv_f8,
                                     uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_acc[kWarps][128];

    pdl_launch_dependents();
    pdl_wait();
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kv_h = h / (n_head / n_kv);
    const int kvd = n_kv * hd;
    const int qd = n_head * hd;
    const int p_end = pos[row];
    const float scale = 1.0f / sqrtf((float) hd);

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
            *reinterpret_cast<uint2*>(act_bf16 + out_off) = pack_bf16x4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
        }
        if (out_f32) {
            *reinterpret_cast<float4*>(out_f32 + out_off) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
        }
    }
}

// FlashDecoding Split-K stage 1: grid (rows, n_head=24, kAttnSplits=8), block 128 threads (4 warps).
// Keeps all RTX 5090 SMs saturated on 2K-128K contexts.
template <int kWarps = 4, int kSplits = kAttnSplits>
__global__ void nope_gqa_attn_splitk_k(const float* __restrict__ q, const int32_t* __restrict__ pos,
                                       int n_head, int n_kv, int hd,
                                       const void* __restrict__ k_cache, const void* __restrict__ v_cache, int kv_f8,
                                       float* __restrict__ split_m, float* __restrict__ split_l,
                                       float* __restrict__ split_acc) {
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_acc[kWarps][128];

    pdl_launch_dependents();
    pdl_wait();
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int p_end = pos[row];
    const size_t part_idx = ((size_t) row * n_head + h) * kSplits + sp;

    const int t_start = sp * kWarps + warp;
    if (sp * kWarps > p_end) {
        if (threadIdx.x == 0) {
            split_m[part_idx] = -INFINITY;
            split_l[part_idx] = 0.0f;
        }
        return;
    }

    const int kv_h = h / (n_head / n_kv);
    const int kvd = n_kv * hd;
    const int qd = n_head * hd;
    const float scale = 1.0f / sqrtf((float) hd);
    const int d0 = lane * 4;
    const float4 qv = *reinterpret_cast<const float4*>(q + (size_t) row * qd + h * hd + d0);
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const uint8_t* kc8 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc8 = static_cast<const uint8_t*>(v_cache);
    const uint16_t* kc16 = static_cast<const uint16_t*>(k_cache);
    const uint16_t* vc16 = static_cast<const uint16_t*>(v_cache);
    const size_t base_col = (size_t) kv_h * hd + d0;
    constexpr int stride = kSplits * kWarps;

    for (int t = t_start; t <= p_end; t += stride) {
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
        if (lane == 0) {
            split_m[part_idx] = mg;
            split_l[part_idx] = lg;
        }
        *reinterpret_cast<float4*>(split_acc + part_idx * 128 + d0) = make_float4(o0, o1, o2, o3);
    }
}

template <int kSplits = kAttnSplits>
__global__ void nope_gqa_attn_reduce_k(int n_head, int hd,
                                       const float* __restrict__ split_m, const float* __restrict__ split_l,
                                       const float* __restrict__ split_acc,
                                       uint16_t* __restrict__ act_bf16, float* __restrict__ out_f32) {
    pdl_launch_dependents();
    pdl_wait();
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;
    const size_t base = ((size_t) row * n_head + h) * kSplits;

    float mg = -INFINITY;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        if (split_l[base + s] > 0.0f) mg = fmaxf(mg, split_m[base + s]);
    }
    float lg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float lv = split_l[base + s];
        if (lv > 0.0f) {
            const float sc = __expf(split_m[base + s] - mg);
            lg += lv * sc;
            const float4 a = *reinterpret_cast<const float4*>(split_acc + (base + s) * 128 + d0);
            o0 += a.x * sc; o1 += a.y * sc; o2 += a.z * sc; o3 += a.w * sc;
        }
    }
    const float inv = lg > 0.0f ? (1.0f / lg) : 0.0f;
    const size_t out_off = (size_t) row * (n_head * hd) + h * hd + d0;
    if (act_bf16) *reinterpret_cast<uint2*>(act_bf16 + out_off) = pack_bf16x4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
    if (out_f32) *reinterpret_cast<float4*>(out_f32 + out_off) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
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
    launch_pdl(embed_rows_k, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, embd, tok_ids, rows, H, x);
}

void norm_modulate_pack(const float* x, const float* norm_w, const float* scale, const float* shift,
                        float eps, int rows, int H, uint16_t* act_bf16, float* y_f32, void* stream) {
    if (rows <= 0) return;
    launch_pdl(norm_modulate_pack_k, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream,
               x, norm_w, scale, shift, eps, H, act_bf16, y_f32);
}

void residual_gate_norm_modulate_pack(float* x, const float* branch, const float* prev_gate,
                                      const float* next_norm_w, const float* next_scale, const float* next_shift,
                                      float eps, int rows, int H, uint16_t* act_bf16, float* y_f32, void* stream) {
    if (rows <= 0) return;
    launch_pdl(residual_gate_norm_modulate_pack_k, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream,
               x, branch, prev_gate, next_norm_w, next_scale, next_shift, eps, H, act_bf16, y_f32);
}

void mul_row_scales(float* y, const float* row_scales, int rows, int cols, int64_t ld_y, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int work = ((cols & 3) == 0 && (ld_y & 3) == 0) ? (cols >> 2) : cols;
    dim3 grid((unsigned) ((work + 255) / 256), (unsigned) rows);
    mul_row_scales_k<<<grid, 256, 0, (cudaStream_t) stream>>>(y, row_scales, rows, cols, ld_y);
}

void pack_bf16(const float* x, int rows, int H, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    const size_t work = (n & 3) == 0 ? (n >> 2) : n;
    launch_pdl(pack_bf16_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               x, n, act_bf16);
}

void mul_vec_pack(const float* a, const float* gate_vec, int rows, int D, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * D;
    if (n == 0) return;
    const size_t work = (D & 3) == 0 ? ((size_t) rows * (D >> 2)) : n;
    launch_pdl(mul_vec_pack_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               a, gate_vec, rows, D, act_bf16);
}

void add_pack(const float* a, const float* b, int rows, int H, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    const size_t work = (n & 3) == 0 ? (n >> 2) : n;
    launch_pdl(add_pack_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               a, b, n, act_bf16);
}

void relu2_pack(const float* up, int rows, int F, uint16_t* act_bf16, void* stream) {
    const size_t n = (size_t) rows * F;
    if (n == 0) return;
    const size_t work = (n & 3) == 0 ? (n >> 2) : n;
    launch_pdl(relu2_pack_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               up, n, act_bf16);
}

void relu2_f32(const float* up, int rows, int F, float* out, void* stream) {
    const size_t n = (size_t) rows * F;
    if (n == 0) return;
    const size_t work = (n & 3) == 0 ? (n >> 2) : n;
    relu2_f32_k<<<(unsigned) ((work + 255) / 256), 256, 0, (cudaStream_t) stream>>>(up, n, out);
}

void residual_gate_add(float* x, const float* branch, const float* gate, int rows, int H, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    const size_t work = (H & 3) == 0 ? ((size_t) rows * (H >> 2)) : n;
    launch_pdl(residual_gate_add_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               x, branch, gate, rows, H);
}

void loop_seam_entry(const float* state, const float* input_h, const float* entry_norm_w,
                     const float* entry_scale, const float* entry_beta, const float* input_mix,
                     bool first_loop, float eps, int rows, int H,
                     float* loop_input_out, float* cur_out, void* stream) {
    if (rows <= 0) return;
    launch_pdl(loop_seam_entry_k, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream,
               state, input_h, entry_norm_w, entry_scale, entry_beta, input_mix, first_loop, eps, H,
               loop_input_out, cur_out);
}

void state_update_exit(float* state, const float* cur, const float* proj, const float* proj_bias,
                       const float* base_alpha_raw, const float* exit_gate,
                       int rows, int H, void* stream) {
    const size_t n = (size_t) rows * H;
    if (n == 0) return;
    const size_t work = (H & 3) == 0 ? ((size_t) rows * (H >> 2)) : n;
    launch_pdl(state_update_exit_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               state, cur, proj, proj_bias, base_alpha_raw, exit_gate, rows, H);
}

void copy_f32(float* dst, const float* src, size_t count, void* stream) {
    if (count == 0) return;
    cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}

void gdp_conv1d_silu(const float* mixed, const float* conv_w, float* conv_state,
                     int rows, int C, float* conv_out, float* conv_snaps, void* stream) {
    if (rows <= 0) return;
    launch_pdl(gdp_conv1d_silu_k, dim3((unsigned) ((C + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               mixed, conv_w, conv_state, rows, C, conv_out, conv_snaps);
}

void gdp_recurrence(const float* conv_out, const float* ab, const float* ssm_a, const float* dt_bias,
                    float* ssm_state, int rows, int hk, int hv, int sk, int sv, int m,
                    float* gdp_out, float* state_snaps, void* stream) {
    if (rows <= 0) return;
    (void) sk; (void) sv; (void) m;
    launch_pdl(gdp_recurrence_k<64, 32, 3>, dim3((unsigned) hv), dim3(32), 0, (cudaStream_t) stream,
               conv_out, ab, ssm_a, dt_bias, ssm_state, rows, hk, hv, gdp_out, state_snaps);
}

void gated_group_rms_norm_pack(const float* gdp_out, const float* z, const float* norm_w,
                               float eps, int rows, int vd, int hk,
                               uint16_t* act_bf16, float* out_f32, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) hk);
    launch_pdl(gated_group_rms_norm_pack_k, grid, dim3(128), 0, (cudaStream_t) stream,
               gdp_out, z, norm_w, eps, vd, hk, act_bf16, out_f32);
}

void nope_gqa_write_kv(const float* k, const float* v, const int32_t* pos, int rows,
                       int n_kv, int hd, void* k_cache, void* v_cache, KvType kv_type, void* stream) {
    if (rows <= 0) return;
    launch_pdl(nope_gqa_write_kv_k, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream,
               k, v, pos, rows, n_kv * hd, k_cache, v_cache, kv_type == KvType::F8 ? 1 : 0);
}

void nope_gqa_attn(const float* q, const int32_t* pos, int rows, int n_head, int n_kv, int hd,
                   const void* k_cache, const void* v_cache, KvType kv_type,
                   uint16_t* act_bf16, float* out_f32, void* stream,
                   float* split_m, float* split_l, float* split_acc) {
    if (rows <= 0) return;
    const int kv_f8 = kv_type == KvType::F8 ? 1 : 0;
    if (hd == 128) {
        if (rows <= 4 && split_m && split_l && split_acc) {
            dim3 g1((unsigned) rows, (unsigned) n_head, (unsigned) kAttnSplits);
            dim3 g2((unsigned) rows, (unsigned) n_head);
            launch_pdl(nope_gqa_attn_splitk_k<4, kAttnSplits>, g1, dim3(128), 0, (cudaStream_t) stream,
                       q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, split_m, split_l, split_acc);
            launch_pdl(nope_gqa_attn_reduce_k<kAttnSplits>, g2, dim3(32), 0, (cudaStream_t) stream,
                       n_head, hd, split_m, split_l, split_acc, act_bf16, out_f32);
            return;
        }
        dim3 grid((unsigned) rows, (unsigned) n_head);
        if (rows <= 4) {
            launch_pdl(nope_gqa_attn_fast_k<8>, grid, dim3(256), 0, (cudaStream_t) stream,
                       q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, act_bf16, out_f32);
        } else {
            launch_pdl(nope_gqa_attn_fast_k<4>, grid, dim3(128), 0, (cudaStream_t) stream,
                       q, pos, n_head, n_kv, hd, k_cache, v_cache, kv_f8, act_bf16, out_f32);
        }
        return;
    }
    dim3 grid((unsigned) rows, (unsigned) n_head);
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
