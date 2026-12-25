// src/models/dory2/session_forward.cpp - Dory 2.0 forward pass with Blackwell PDL, fused residual+norm, and Split-K attention.
#include "models/dory2/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/dory2/kernels.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::dory2 {

void Session::linear(const Mat& mat, const uint16_t* act_bf16, const float* act_f32,
                     int rows, float* y, int64_t ld_y) {
    if (rows <= kernels::wgemm::kRows) {
        kernels::wgemm::Call c;
        c.fmt = mat.fmt;
        c.K = mat.K;
        c.n = 1;
        c.epi = kernels::wgemm::Epilogue::Store;
        c.m[0].w = mat.w;
        c.m[0].rows = mat.rows;
        c.m[0].scale = mat.row_scales ? nullptr : mat.scale;
        c.m[0].row_scales = mat.row_scales;
        c.m[0].y = y;
        c.m[0].ld_y = ld_y;
        kernels::wgemm::gemm(c, act_bf16, rows, ws_, stream_);
        return;
    }

    // Prefill path (rows > 64)
    if (mat.fmt == kernels::wgemm::Format::F8 && act_f32) {
        prefill::fp8::quantize(act_f32, rows, mat.K, mat.K, pf_fp8_act_, stream_);
        prefill::fp8::gemm(mat.w, mat.rows, mat.K, mat.row_scales ? nullptr : mat.scale,
                           pf_fp8_act_, rows, y, ld_y, prefill::fp8::Epilogue::Store, stream_);
        if (mat.row_scales) {
            mul_row_scales(y, mat.row_scales, rows, (int) mat.rows, ld_y, stream_);
        }
        return;
    }
    if (mat.fmt == kernels::wgemm::Format::Nvfp4 && act_f32 && mat.scale) {
        prefill::fp4_dense::quantize(act_f32, rows, mat.K, mat.K, pf_fp4_act_, pf_fp4_gs_, stream_);
        prefill::fp4_dense::product(mat.w, mat.scale, mat.rows, mat.K, pf_fp4_act_, pf_fp4_gs_,
                                    rows, y, ld_y, false, stream_);
        return;
    }

    // Chunked BF16 / fallback (64 rows per wgemm call)
    for (int off = 0; off < rows; off += kernels::wgemm::kRows) {
        const int t = std::min(kernels::wgemm::kRows, rows - off);
        pack_bf16(act_f32 + (size_t) off * (size_t) mat.K, t, (int) mat.K, act_bf16_, stream_);
        kernels::wgemm::Call c;
        c.fmt = mat.fmt;
        c.K = mat.K;
        c.n = 1;
        c.epi = kernels::wgemm::Epilogue::Store;
        c.m[0].w = mat.w;
        c.m[0].rows = mat.rows;
        c.m[0].scale = mat.row_scales ? nullptr : mat.scale;
        c.m[0].row_scales = mat.row_scales;
        c.m[0].y = y + (size_t) off * (size_t) ld_y;
        c.m[0].ld_y = ld_y;
        kernels::wgemm::gemm(c, act_bf16_, t, ws_, stream_);
    }
}

void Session::linear3(const Mat& m0, const Mat& m1, const Mat& m2,
                      const uint16_t* act_bf16, const float* act_f32, int rows,
                      float* y0, int64_t ld0, float* y1, int64_t ld1, float* y2, int64_t ld2) {
    const bool same_fmt = (m0.fmt == m1.fmt && m0.fmt == m2.fmt);
    if (same_fmt && rows <= kernels::wgemm::kRows) {
        kernels::wgemm::Call c;
        c.fmt = m0.fmt;
        c.K = m0.K;
        c.n = 3;
        c.epi = kernels::wgemm::Epilogue::Store;
        c.m[0] = {m0.w, m0.rows, m0.row_scales ? nullptr : m0.scale, y0, ld0, nullptr, nullptr, m0.row_scales};
        c.m[1] = {m1.w, m1.rows, m1.row_scales ? nullptr : m1.scale, y1, ld1, nullptr, nullptr, m1.row_scales};
        c.m[2] = {m2.w, m2.rows, m2.row_scales ? nullptr : m2.scale, y2, ld2, nullptr, nullptr, m2.row_scales};
        kernels::wgemm::gemm(c, act_bf16, rows, ws_, stream_);
        return;
    }

    if (same_fmt && m0.fmt == kernels::wgemm::Format::F8 && act_f32) {
        prefill::fp8::quantize(act_f32, rows, m0.K, m0.K, pf_fp8_act_, stream_);
        prefill::fp8::Segment segs[3] = {
            {m0.w, m0.rows, m0.row_scales ? nullptr : m0.scale, y0, ld0},
            {m1.w, m1.rows, m1.row_scales ? nullptr : m1.scale, y1, ld1},
            {m2.w, m2.rows, m2.row_scales ? nullptr : m2.scale, y2, ld2},
        };
        prefill::fp8::gemm_segmented(segs, 3, m0.K, pf_fp8_act_, rows, prefill::fp8::Epilogue::Store, stream_);
        if (m0.row_scales) mul_row_scales(y0, m0.row_scales, rows, (int) m0.rows, ld0, stream_);
        if (m1.row_scales) mul_row_scales(y1, m1.row_scales, rows, (int) m1.rows, ld1, stream_);
        if (m2.row_scales) mul_row_scales(y2, m2.row_scales, rows, (int) m2.rows, ld2, stream_);
        return;
    }
    if (same_fmt && m0.fmt == kernels::wgemm::Format::Nvfp4 && act_f32) {
        prefill::fp4_dense::quantize(act_f32, rows, m0.K, m0.K, pf_fp4_act_, pf_fp4_gs_, stream_);
        prefill::fp4_dense::product(m0.w, m0.scale, m0.rows, m0.K, pf_fp4_act_, pf_fp4_gs_, rows, y0, ld0, false, stream_);
        prefill::fp4_dense::product(m1.w, m1.scale, m1.rows, m1.K, pf_fp4_act_, pf_fp4_gs_, rows, y1, ld1, false, stream_);
        prefill::fp4_dense::product(m2.w, m2.scale, m2.rows, m2.K, pf_fp4_act_, pf_fp4_gs_, rows, y2, ld2, false, stream_);
        return;
    }

    linear(m0, act_bf16, act_f32, rows, y0, ld0);
    linear(m1, act_bf16, act_f32, rows, y1, ld1);
    linear(m2, act_bf16, act_f32, rows, y2, ld2);
}

void Session::run_layer(int il, int num_loops, int step, bool is_draft, int rows,
                        float* hidden, bool save_snaps, int snap_slot,
                        bool pre_normed, bool defer_res_add) {
    const Geometry& g = m_.geo();
    const LayerWeights& lw = m_.layer(il);
    const bool cond = (il >= g.n_input);
    const LayerCondVectors* lc = cond ? &m_.layer_cond(num_loops, step, il) : nullptr;
    const bool small = (rows <= kernels::wgemm::kRows);

    const float* scale = lc ? lc->scale : nullptr;
    const float* shift = lc ? lc->shift : nullptr;
    const float* gate = lc ? lc->gate : nullptr;

    // 1. RMSNorm (+ FiLM modulation if conditioned) — skipped when fused into the previous layer's residual add!
    if (!pre_normed) {
        norm_modulate_pack(hidden, lw.norm, scale, shift, g.rms_eps, rows, g.n_embd,
                           small ? act_bf16_ : nullptr,
                           (cond && g.adapter_rank > 0) || !small ? y_f32_ : nullptr,
                           stream_);
    }

    // 2. Low-rank loop conditioning adapter (if layer >= n_input and rank > 0)
    if (cond && g.adapter_rank > 0) {
        if (small) {
            linear(lw.lc_down, act_bf16_, nullptr, rows, tmp_r_, g.adapter_rank);
            mul_vec_pack(tmp_r_, lc->adapter_gate, rows, g.adapter_rank, act_r_bf16_, stream_);
            linear(lw.lc_up, act_r_bf16_, nullptr, rows, tmp_h_, g.n_embd);
            add_pack(y_f32_, tmp_h_, rows, g.n_embd, act_bf16_, stream_);
        } else {
            linear(lw.lc_down, nullptr, y_f32_, rows, tmp_r_, g.adapter_rank);
            for (int off = 0; off < rows; off += kernels::wgemm::kRows) {
                const int t = std::min(kernels::wgemm::kRows, rows - off);
                mul_vec_pack(tmp_r_ + (size_t) off * (size_t) g.adapter_rank, lc->adapter_gate,
                             t, g.adapter_rank, act_r_bf16_, stream_);
                kernels::wgemm::Call c;
                c.fmt = lw.lc_up.fmt;
                c.K = lw.lc_up.K;
                c.n = 1;
                c.epi = kernels::wgemm::Epilogue::Store;
                c.m[0] = {lw.lc_up.w, lw.lc_up.rows, lw.lc_up.row_scales ? nullptr : lw.lc_up.scale,
                          tmp_h_ + (size_t) off * (size_t) g.n_embd, g.n_embd, nullptr, nullptr, lw.lc_up.row_scales};
                kernels::wgemm::gemm(c, act_r_bf16_, t, ws_, stream_);
            }
            add_f32(y_f32_, y_f32_, tmp_h_, (size_t) rows * (size_t) g.n_embd, stream_);
        }
    }

    // 3. Mixer
    const float* act_f32 = small ? nullptr : y_f32_;
    const uint16_t* act_bf = small ? act_bf16_ : nullptr;

    if (lw.kind == '-') {
        linear(lw.ffn_up, act_bf, act_f32, rows, up_, g.n_ff);
        if (small) {
            relu2_pack(up_, rows, g.n_ff, act_bf16_, stream_);
            linear(lw.ffn_down, act_bf16_, nullptr, rows, branch_, g.n_embd);
        } else {
            relu2_f32(up_, rows, g.n_ff, up_, stream_);
            linear(lw.ffn_down, nullptr, up_, rows, branch_, g.n_embd);
        }
    } else if (lw.kind == '*') {
        const int kv_slot = kv_slot_for(il, step, is_draft);
        KvCacheSlot& kv = is_draft ? kv_draft_[(size_t) kv_slot] : kv_target_[(size_t) kv_slot];
        const int32_t* pos_ptr = is_draft ? (draft_pos_d_ + snap_slot) : pos_d_;

        linear3(lw.attn_q, lw.attn_k, lw.attn_v, act_bf, act_f32, rows,
                q_, g.qd(), k_, g.kvd(), v_, g.kvd());
        nope_gqa_write_kv(k_, v_, pos_ptr, rows, g.n_kv, g.head_dim, kv.k, kv.v, kv_, stream_);
        const bool use_splitk = (rows <= 4 && attn_split_m_ && attn_split_l_ && attn_split_acc_);
        if (small) {
            nope_gqa_attn(q_, pos_ptr, rows, g.n_head, g.n_kv, g.head_dim, kv.k, kv.v, kv_,
                          act_bf16_, nullptr, stream_,
                          use_splitk ? attn_split_m_ : nullptr,
                          use_splitk ? attn_split_l_ : nullptr,
                          use_splitk ? attn_split_acc_ : nullptr);
            linear(lw.attn_o, act_bf16_, nullptr, rows, branch_, g.n_embd);
        } else {
            nope_gqa_attn(q_, pos_ptr, rows, g.n_head, g.n_kv, g.head_dim, kv.k, kv.v, kv_,
                          nullptr, y_f32_, stream_);
            linear(lw.attn_o, nullptr, y_f32_, rows, branch_, g.n_embd);
        }
    } else {
        const int gdp_slot = gdp_slot_for(il, step, is_draft);
        GdpStateSlot& gs = is_draft ? gdp_draft_[(size_t) gdp_slot] : gdp_target_[(size_t) gdp_slot];
        const int C = g.conv_dim();

        // Fused [v | k | q] directly into mixed_ [rows][C]
        linear3(lw.gdp_v, lw.gdp_k, lw.gdp_q, act_bf, act_f32, rows,
                mixed_, C,
                mixed_ + (size_t) g.m * (size_t) g.vd(), C,
                mixed_ + (size_t) g.m * (size_t) (g.vd() + g.kd()), C);
        linear(lw.gdp_z, act_bf, act_f32, rows, z_, g.vd());
        if (small) {
            linear(lw.ssm_ab, act_bf16_, nullptr, rows, ab_, (g.m + 1) * g.hv);
        } else {
            linear(lw.ssm_ab, nullptr, y_f32_, rows, ab_, (g.m + 1) * g.hv);
        }

        float* conv_snap_ptr = save_snaps ? (gs.conv_snaps + (size_t) snap_slot * g.conv_floats_per_layer()) : nullptr;
        float* ssm_snap_ptr = save_snaps ? (gs.ssm_snaps + (size_t) snap_slot * g.ssm_floats_per_layer()) : nullptr;

        gdp_conv1d_silu(mixed_, lw.conv_w, gs.conv, rows, C, conv_out_, conv_snap_ptr, stream_);
        gdp_recurrence(conv_out_, ab_, lw.ssm_a, lw.dt_bias, gs.ssm, rows,
                       g.hk, g.hv, g.sk, g.sv, g.m, gdp_out_, ssm_snap_ptr, stream_);
        if (small) {
            gated_group_rms_norm_pack(gdp_out_, z_, lw.ssm_norm, g.rms_eps, rows, g.vd(), g.hk,
                                      act_bf16_, nullptr, stream_);
            linear(lw.ssm_out, act_bf16_, nullptr, rows, branch_, g.n_embd);
        } else {
            gated_group_rms_norm_pack(gdp_out_, z_, lw.ssm_norm, g.rms_eps, rows, g.vd(), g.hk,
                                      nullptr, y_f32_, stream_);
            linear(lw.ssm_out, nullptr, y_f32_, rows, branch_, g.n_embd);
        }
    }

    // 4. Residual add (+ output gate if conditioned) — skipped when fused into the next layer's norm!
    if (!defer_res_add) {
        residual_gate_add(hidden, branch_, gate, rows, g.n_embd, stream_);
    }
}

void Session::run_forward_body_ptrs(const int32_t* tok_ptr, const int32_t* /*pos_ptr*/, int rows,
                                    int num_loops, bool is_draft, bool want_head, bool save_snaps, int snap_slot) {
    const Geometry& g = m_.geo();
    const bool small = (rows <= kernels::wgemm::kRows);
    kernels::PdlScope pdl(small, true);

    auto run_fused_block = [&](int il_start, int il_end, int step, float* hidden, bool fuse_out_norm) {
        for (int il = il_start; il < il_end; ++il) {
            const bool has_next = (il + 1 < il_end);
            const bool pre_normed = (il > il_start);
            const bool defer_res = has_next || fuse_out_norm;
            run_layer(il, num_loops, step, is_draft, rows, hidden, save_snaps, snap_slot, pre_normed, defer_res);
            if (has_next) {
                const LayerWeights& lw_cur = m_.layer(il);
                const LayerWeights& lw_nxt = m_.layer(il + 1);
                const bool cur_cond = (il >= g.n_input);
                const bool nxt_cond = (il + 1 >= g.n_input);
                const LayerCondVectors* lc_cur = cur_cond ? &m_.layer_cond(num_loops, step, il) : nullptr;
                const LayerCondVectors* lc_nxt = nxt_cond ? &m_.layer_cond(num_loops, step, il + 1) : nullptr;
                residual_gate_norm_modulate_pack(
                    hidden, branch_, lc_cur ? lc_cur->gate : nullptr,
                    lw_nxt.norm, lc_nxt ? lc_nxt->scale : nullptr, lc_nxt ? lc_nxt->shift : nullptr,
                    g.rms_eps, rows, g.n_embd,
                    small ? act_bf16_ : nullptr,
                    (nxt_cond && g.adapter_rank > 0) || !small ? y_f32_ : nullptr,
                    stream_);
            } else if (fuse_out_norm) {
                const LayerCondVectors& lc_cur = m_.layer_cond(num_loops, step, il);
                residual_gate_norm_modulate_pack(
                    hidden, branch_, lc_cur.gate,
                    m_.output_norm(), nullptr, nullptr,
                    g.rms_eps, rows, g.n_embd,
                    act_bf16_, nullptr, stream_);
            }
        }
    };

    // Token embedding
    embed_rows(m_.embedding(), tok_ptr, rows, g.n_embd, x_, stream_);

    // Input layers [0, n_input)
    run_fused_block(0, g.n_input, 0, x_, false);

    // Loop seam & recurrent block [n_input, n_input + n_recurrent) x num_loops
    // `x_` holds the loop `state`, initialized to `input_h` (output of input block).
    const size_t x_floats = (size_t) rows * (size_t) g.n_embd;
    copy_f32(input_h_, x_, x_floats, stream_);

    for (int t = 0; t < num_loops; ++t) {
        const SeamCondVectors& sc = m_.seam_cond(num_loops, t);
        loop_seam_entry(x_, input_h_, m_.entry_norm(), sc.entry_scale, sc.entry_beta, sc.input_mix,
                        (t == 0), g.rms_eps, rows, g.n_embd, loop_input_, cur_, stream_);

        run_fused_block(g.n_input, g.n_input + g.n_recurrent, t, cur_, false);

        if (small) {
            pack_bf16(loop_input_, rows, g.n_embd, act_bf16_, stream_);
            linear(m_.state_proj(), act_bf16_, nullptr, rows, tmp_h_, g.n_embd);
        } else {
            linear(m_.state_proj(), nullptr, loop_input_, rows, tmp_h_, g.n_embd);
        }
        state_update_exit(x_, cur_, tmp_h_, m_.state_proj_bias(), m_.state_alpha(), sc.exit_gate,
                          rows, g.n_embd, stream_);
    }

    // Output layers [n_input + n_recurrent, n_layers) using final loop conditioning (t = num_loops - 1)
    run_fused_block(g.n_input + g.n_recurrent, g.n_layers, num_loops - 1, x_, want_head);

    // LM Head (final RMSNorm is already fused into the last output layer's residual add!)
    if (want_head) {
        linear(m_.head(), act_bf16_, nullptr, rows, logits_, g.n_vocab);
    }
}

void Session::run_forward_body(int rows, int num_loops, bool is_draft, bool want_head, bool save_snaps) {
    const int32_t* tok_ptr = is_draft ? draft_tok_d_ : tok_d_;
    const int32_t* pos_ptr = is_draft ? draft_pos_d_ : pos_d_;
    run_forward_body_ptrs(tok_ptr, pos_ptr, rows, num_loops, is_draft, want_head, save_snaps, 0);
}

bool Session::run_forward(const int32_t* tok_ids, const int32_t* pos_ids, int rows,
                          int num_loops, bool is_draft, bool want_head, bool save_snaps,
                          bool use_graph, std::string& err, int snap_slot) {
    // Stage inputs into fixed device addresses BEFORE graph launch
    if (is_draft) {
        if (cudaMemcpyAsync(draft_tok_d_ + snap_slot, tok_ids, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(draft_pos_d_ + snap_slot, pos_ids, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "dory2: failed to copy draft inputs";
            return false;
        }
    } else {
        std::memcpy(tok_h_, tok_ids, (size_t) rows * 4);
        std::memcpy(pos_h_, pos_ids, (size_t) rows * 4);
        if (cudaMemcpyAsync(tok_d_, tok_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(pos_d_, pos_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "dory2: failed to copy target inputs";
            return false;
        }
    }

    const bool can_graph = use_graph && rows <= kernels::wgemm::kRows && snap_slot == 0;
    if (!can_graph) {
        window_cold_ = true;
        const int32_t* tok_ptr = is_draft ? (draft_tok_d_ + snap_slot) : tok_d_;
        const int32_t* pos_ptr = is_draft ? (draft_pos_d_ + snap_slot) : pos_d_;
        run_forward_body_ptrs(tok_ptr, pos_ptr, rows, num_loops, is_draft, want_head, save_snaps, snap_slot);
        return true;
    }

    const GraphKey key{rows, is_draft, save_snaps, want_head};
    GraphEntry& entry = graphs_[key];
    if (entry.graph.valid()) {
        window_cold_ = false;
        return entry.graph.launch(stream_, err);
    }
    if (!entry.warmed) {
        window_cold_ = true;
        run_forward_body(rows, num_loops, is_draft, want_head, save_snaps);
        entry.warmed = true;
        return true;
    }

    window_cold_ = true;
    if (!entry.graph.begin(stream_, err)) return false;
    run_forward_body(rows, num_loops, is_draft, want_head, save_snaps);
    if (!entry.graph.end(stream_, err)) return false;
    return entry.graph.launch(stream_, err);
}

}  // namespace basalt::models::dory2
