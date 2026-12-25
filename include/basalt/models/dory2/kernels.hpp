// include/basalt/models/dory2/kernels.hpp - Blackwell (sm_120) CUDA kernels for Dory 2.0 (PDL + fused + Split-K).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::dory2 {

enum class KvType : int { F16 = 0, F8 = 1 };

inline size_t kv_elem_bytes(KvType kv) { return kv == KvType::F8 ? 1u : 2u; }
inline constexpr int kAttnSplits = 8;

/// Embed token ids [rows] from BF16 [n_vocab][H] into FP32 x [rows][H].
void embed_rows(const uint16_t* embd, const int32_t* tok_ids, int rows, int H, float* x, void* stream);

/// RMSNorm(x, norm_w, eps), optional FiLM scale/shift (y = xn * scale + shift),
/// writes packed BF16 rows into act_bf16 [rows][H] and optional FP32 rows into y_f32 [rows][H].
void norm_modulate_pack(const float* x, const float* norm_w, const float* scale, const float* shift,
                        float eps, int rows, int H, uint16_t* act_bf16, float* y_f32, void* stream);

/// Fused residual gate add + next layer RMSNorm + optional FiLM modulation + BF16 pack:
///   x += branch * (prev_gate ? prev_gate[h] : 1.0f)
///   y = RMSNorm(x, next_norm_w, eps) * (next_scale ? next_scale[h] : 1.0f) + (next_shift ? next_shift[h] : 0.0f)
/// Writes x in place, act_bf16 (if non-null), and y_f32 (if non-null) in ONE launch.
void residual_gate_norm_modulate_pack(float* x, const float* branch, const float* prev_gate,
                                      const float* next_norm_w, const float* next_scale, const float* next_shift,
                                      float eps, int rows, int H, uint16_t* act_bf16, float* y_f32, void* stream);

/// Multiply each output row y[t, r] by row_scales[r] (used after prefill::fp8::gemm for per-row FP8 weights).
void mul_row_scales(float* y, const float* row_scales, int rows, int cols, int64_t ld_y, void* stream);

/// Pack FP32 [rows][H] directly into BF16 [rows][H].
void pack_bf16(const float* x, int rows, int H, uint16_t* act_bf16, void* stream);

/// Multiply each row of a [rows][D] by gate_vec [D] and pack into BF16 [rows][D].
void mul_vec_pack(const float* a, const float* gate_vec, int rows, int D, uint16_t* act_bf16, void* stream);

/// Pack (a + b) [rows][H] into BF16 [rows][H].
void add_pack(const float* a, const float* b, int rows, int H, uint16_t* act_bf16, void* stream);

/// Fused relu(x)^2 packed into BF16 [rows][F].
void relu2_pack(const float* up, int rows, int F, uint16_t* act_bf16, void* stream);

/// Fused relu(x)^2 written as FP32 [rows][F] (for prefill FP8/FP4 quantization).
void relu2_f32(const float* up, int rows, int F, float* out, void* stream);

/// x += branch * (gate ? gate[h] : 1.0f), [rows][H].
void residual_gate_add(float* x, const float* branch, const float* gate, int rows, int H, void* stream);

/// Dory 2.0 loop seam entry:
///   loop_input = state + input_h
///   if first_loop: cur = loop_input
///   else: cur = RMSNorm(loop_input, entry_norm_w, eps) * entry_scale + entry_beta + input_mix * input_h
void loop_seam_entry(const float* state, const float* input_h, const float* entry_norm_w,
                     const float* entry_scale, const float* entry_beta, const float* input_mix,
                     bool first_loop, float eps, int rows, int H,
                     float* loop_input_out, float* cur_out, void* stream);

/// Dory 2.0 loop state update & exit:
///   beta = sigmoid(proj + proj_bias) * softplus(base_alpha_raw)
///   new_state = state + beta * (cur - state)
///   state = state + exit_gate * (new_state - state)
void state_update_exit(float* state, const float* cur, const float* proj, const float* proj_bias,
                       const float* base_alpha_raw, const float* exit_gate,
                       int rows, int H, void* stream);

/// Copy FP32 [count] dst = src.
void copy_f32(float* dst, const float* src, size_t count, void* stream);

/// Causal depthwise conv1d (kernel_dim=4) + SiLU over mixed [rows][C] (C = 11264).
void gdp_conv1d_silu(const float* mixed, const float* conv_w, float* conv_state,
                     int rows, int C, float* conv_out, float* conv_snaps, void* stream);

/// Multi-Householder Gated DeltaProduct recurrence (Dory 2.0: hv=96, hk=8, sk=64, sv=32, m=3).
void gdp_recurrence(const float* conv_out, const float* ab, const float* ssm_a, const float* dt_bias,
                    float* ssm_state, int rows, int hk, int hv, int sk, int sv, int m,
                    float* gdp_out, float* state_snaps, void* stream);

/// Gated Group RMSNorm (norm_before_gate=False):
///   y = o * silu(z); out = RMSNorm_group(y, eps) * norm_w
void gated_group_rms_norm_pack(const float* gdp_out, const float* z, const float* norm_w,
                               float eps, int rows, int vd, int hk,
                               uint16_t* act_bf16, float* out_f32, void* stream);

/// Write K [rows][n_kv * hd] and V [rows][n_kv * hd] into KV cache at positions pos[0..rows-1].
void nope_gqa_write_kv(const float* k, const float* v, const int32_t* pos, int rows,
                       int n_kv, int hd, void* k_cache, void* v_cache, KvType kv_type, void* stream);

/// Causal NoPE Grouped-Query Attention (H=24, n_kv=8, hd=128, scale = 1/sqrt(hd)).
/// When split_m/split_l/split_acc are non-null and rows <= 4, uses FlashDecoding multi-block Split-K (kAttnSplits).
void nope_gqa_attn(const float* q, const int32_t* pos, int rows, int n_head, int n_kv, int hd,
                   const void* k_cache, const void* v_cache, KvType kv_type,
                   uint16_t* act_bf16, float* out_f32, void* stream,
                   float* split_m = nullptr, float* split_l = nullptr, float* split_acc = nullptr);

/// Copy/restore GDP and conv states for speculative rollback or draft sync.
void copy_gdp_state(float* dst_ssm, const float* src_ssm, float* dst_conv, const float* src_conv,
                    size_t ssm_floats, size_t conv_floats, void* stream);

/// Add two FP32 arrays elementwise: dst = a + b.
void add_f32(float* dst, const float* a, const float* b, size_t count, void* stream);

/// Copy one FP32 snapshot from snaps[idx] to dst.
void copy_slice_f32(float* dst, const float* snaps, size_t idx, size_t slice_floats, void* stream);

}  // namespace basalt::models::dory2
