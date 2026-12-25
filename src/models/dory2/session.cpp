// src/models/dory2/session.cpp - Dory 2.0 session allocation, cache layout, and state reset.
#include "models/dory2/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::dory2 {
namespace {

size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

}  // namespace

Session::Session(Dory2Model& model) : m_(model) {}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.clear();
    draft_chain_graphs_.clear();
    for (void* p : dev_allocs_) cudaFree(p);
    dev_allocs_.clear();
    for (void* p : host_allocs_) cudaFreeHost(p);
    host_allocs_.clear();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void* Session::alloc_dev(size_t bytes, std::string& err) {
    void* ptr = nullptr;
    const size_t sz = std::max<size_t>(align256(bytes), 256);
    if (cudaMalloc(&ptr, sz) != cudaSuccess) {
        cudaGetLastError();
        err = "dory2 session: out of CUDA memory allocating " + std::to_string(sz) + " bytes";
        return nullptr;
    }
    dev_allocs_.push_back(ptr);
    return ptr;
}

void* Session::alloc_host_pinned(size_t bytes, std::string& err) {
    void* ptr = nullptr;
    const size_t sz = std::max<size_t>(bytes, 64);
    if (cudaMallocHost(&ptr, sz) != cudaSuccess) {
        cudaGetLastError();
        err = "dory2 session: cudaMallocHost failed for " + std::to_string(sz) + " bytes";
        return nullptr;
    }
    host_allocs_.push_back(ptr);
    return ptr;
}

void Session::build_slot_maps() {
    const Geometry& g = m_.geo();
    attn_input_slot_.assign((size_t) g.n_layers, -1);
    attn_rec_idx_.assign((size_t) g.n_layers, -1);
    attn_output_slot_.assign((size_t) g.n_layers, -1);
    gdp_input_slot_.assign((size_t) g.n_layers, -1);
    gdp_rec_idx_.assign((size_t) g.n_layers, -1);
    gdp_output_slot_.assign((size_t) g.n_layers, -1);

    int in_a = 0, rec_a = 0, out_a = 0;
    int in_g = 0, rec_g = 0, out_g = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const char k = g.kind(il);
        if (k == '*') {
            if (il < g.n_input) attn_input_slot_[(size_t) il] = in_a++;
            else if (il < g.n_input + g.n_recurrent) attn_rec_idx_[(size_t) il] = rec_a++;
            else attn_output_slot_[(size_t) il] = out_a++;
        } else if (k == 'M') {
            if (il < g.n_input) gdp_input_slot_[(size_t) il] = in_g++;
            else if (il < g.n_input + g.n_recurrent) gdp_rec_idx_[(size_t) il] = rec_g++;
            else gdp_output_slot_[(size_t) il] = out_g++;
        }
    }
    n_rec_attn_ = rec_a;
    n_rec_gdp_ = rec_g;

    const int kv_rec_mult = last_loop_kv_ ? 1 : loops_;
    n_kv_target_ = in_a + kv_rec_mult * rec_a + out_a;
    n_kv_draft_ = in_a + rec_a + out_a;
    n_gdp_target_ = in_g + loops_ * rec_g + out_g;
    n_gdp_draft_ = in_g + rec_g + out_g;

    // Shift output base indices cleanly (slot computation uses these counts directly in kv_slot_for/gdp_slot_for)
    (void) out_a;
    (void) out_g;
}

int Session::kv_slot_for(int il, int step, bool is_draft) const {
    const Geometry& g = m_.geo();
    int in_a = 0;
    for (int i = 0; i < g.n_input; ++i)
        if (g.kind(i) == '*') ++in_a;
    if (il < g.n_input) return attn_input_slot_[(size_t) il];
    if (il < g.n_input + g.n_recurrent) {
        const int r = attn_rec_idx_[(size_t) il];
        if (is_draft || last_loop_kv_) return in_a + r;
        return in_a + step * n_rec_attn_ + r;
    }
    const int rec_mult = (is_draft || last_loop_kv_) ? 1 : loops_;
    return in_a + rec_mult * n_rec_attn_ + attn_output_slot_[(size_t) il];
}

int Session::gdp_slot_for(int il, int step, bool is_draft) const {
    const Geometry& g = m_.geo();
    int in_g = 0;
    for (int i = 0; i < g.n_input; ++i)
        if (g.kind(i) == 'M') ++in_g;
    if (il < g.n_input) return gdp_input_slot_[(size_t) il];
    if (il < g.n_input + g.n_recurrent) {
        const int r = gdp_rec_idx_[(size_t) il];
        return in_g + (is_draft ? 0 : step) * n_rec_gdp_ + r;
    }
    const int rec_mult = is_draft ? 1 : loops_;
    return in_g + rec_mult * n_rec_gdp_ + gdp_output_slot_[(size_t) il];
}

bool Session::init(std::string& err) {
    const Geometry& g = m_.geo();
    loops_ = m_.loops();
    spec_ = m_.spec();
    last_loop_kv_ = m_.last_loop_kv();
    kv_ = m_.kv_type();
    ctx_ = m_.context();
    max_snaps_ = std::max(1, spec_);

    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dory2 session: cudaStreamCreateWithFlags failed";
        return false;
    }

    build_slot_maps();

    // KV caches
    const size_t kv_bytes = (size_t) ctx_ * (size_t) g.kvd() * kv_elem_bytes(kv_);
    kv_target_.resize((size_t) n_kv_target_);
    for (auto& slot : kv_target_) {
        slot.k = alloc_dev(kv_bytes, err);
        slot.v = alloc_dev(kv_bytes, err);
        if (!slot.k || !slot.v) return false;
    }
    if (spec_ >= 2) {
        kv_draft_.resize((size_t) n_kv_draft_);
        for (auto& slot : kv_draft_) {
            slot.k = alloc_dev(kv_bytes, err);
            slot.v = alloc_dev(kv_bytes, err);
            if (!slot.k || !slot.v) return false;
        }
    }

    // GDP states + speculative rollback snapshots
    const size_t ssm_bytes = g.ssm_floats_per_layer() * 4;
    const size_t conv_bytes = g.conv_floats_per_layer() * 4;
    gdp_target_.resize((size_t) n_gdp_target_);
    for (auto& slot : gdp_target_) {
        slot.ssm = static_cast<float*>(alloc_dev(ssm_bytes, err));
        slot.conv = static_cast<float*>(alloc_dev(conv_bytes, err));
        if (!slot.ssm || !slot.conv) return false;
        if (spec_ >= 2) {
            slot.ssm_snaps = static_cast<float*>(alloc_dev(ssm_bytes * (size_t) max_snaps_, err));
            slot.conv_snaps = static_cast<float*>(alloc_dev(conv_bytes * (size_t) max_snaps_, err));
            if (!slot.ssm_snaps || !slot.conv_snaps) return false;
        }
    }
    if (spec_ >= 2) {
        gdp_draft_.resize((size_t) n_gdp_draft_);
        for (auto& slot : gdp_draft_) {
            slot.ssm = static_cast<float*>(alloc_dev(ssm_bytes, err));
            slot.conv = static_cast<float*>(alloc_dev(conv_bytes, err));
            slot.ssm_snaps = static_cast<float*>(alloc_dev(ssm_bytes * (size_t) max_snaps_, err));
            slot.conv_snaps = static_cast<float*>(alloc_dev(conv_bytes * (size_t) max_snaps_, err));
            if (!slot.ssm || !slot.conv || !slot.ssm_snaps || !slot.conv_snaps) return false;
        }
    }

    // Staging & scratch buffers sized for kPrefillChunk
    const size_t C = (size_t) kPrefillChunk;
    const size_t H = (size_t) g.n_embd;
    const size_t max_act = m_.max_act_dim();
    const size_t rank = (size_t) std::max(1, g.adapter_rank);
    const size_t conv_dim = (size_t) g.conv_dim();

    tok_d_ = static_cast<int32_t*>(alloc_dev(C * 4, err));
    pos_d_ = static_cast<int32_t*>(alloc_dev(C * 4, err));
    picks_d_ = static_cast<int32_t*>(alloc_dev((size_t) kMaxWindow * 4, err));
    x_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    input_h_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    loop_input_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    cur_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    y_f32_ = static_cast<float*>(alloc_dev(C * max_act * 4, err));
    branch_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    tmp_h_ = static_cast<float*>(alloc_dev(C * H * 4, err));
    tmp_r_ = static_cast<float*>(alloc_dev(C * rank * 4, err));
    mixed_ = static_cast<float*>(alloc_dev(C * conv_dim * 4, err));
    conv_out_ = static_cast<float*>(alloc_dev(C * conv_dim * 4, err));
    gdp_out_ = static_cast<float*>(alloc_dev(C * (size_t) g.vd() * 4, err));
    ab_ = static_cast<float*>(alloc_dev(C * (size_t) ((g.m + 1) * g.hv) * 4, err));
    z_ = static_cast<float*>(alloc_dev(C * (size_t) g.vd() * 4, err));
    q_ = static_cast<float*>(alloc_dev(C * (size_t) g.qd() * 4, err));
    k_ = static_cast<float*>(alloc_dev(C * (size_t) g.kvd() * 4, err));
    v_ = static_cast<float*>(alloc_dev(C * (size_t) g.kvd() * 4, err));
    up_ = static_cast<float*>(alloc_dev(C * (size_t) g.n_ff * 4, err));
    logits_ = static_cast<float*>(alloc_dev((size_t) kMaxWindow * (size_t) g.n_vocab * 4, err));
    act_bf16_ = static_cast<uint16_t*>(alloc_dev(std::max<size_t>((size_t) kMaxWindow, 64) * max_act * 2, err));
    act_r_bf16_ = static_cast<uint16_t*>(alloc_dev(64 * rank * 2, err));

    // Prefill FP8 / FP4 activation staging
    const size_t max_pf_cols = std::max<size_t>(H, (size_t) g.n_ff);
    pf_fp8_act_ = alloc_dev(prefill::fp8::act_bytes(kPrefillChunk, (int64_t) max_pf_cols), err);
    pf_fp4_act_ = alloc_dev(prefill::fp4_dense::act_bytes(kPrefillChunk, (int64_t) max_pf_cols), err);
    pf_fp4_gs_ = static_cast<float*>(alloc_dev(C * 4, err));

    // FlashDecoding Split-K scratch for decode/small verify windows (rows <= 4, hd == 128)
    const size_t split_n = (size_t) 4 * (size_t) g.n_head * (size_t) kAttnSplits;
    attn_split_m_ = static_cast<float*>(alloc_dev(split_n * 4, err));
    attn_split_l_ = static_cast<float*>(alloc_dev(split_n * 4, err));
    attn_split_acc_ = static_cast<float*>(alloc_dev(split_n * 128 * 4, err));

    // wgemm split-K workspace (single kRows=64 group)
    size_t pf = 0, tk = 0;
    m_.wgemm_ws_need(pf, tk);
    ws_.partial_floats = std::max<size_t>(pf, 1024);
    ws_.tickets_n = std::max<size_t>(tk, 64);
    ws_.partial = static_cast<float*>(alloc_dev(ws_.partial_floats * 4, err));
    ws_.tickets = static_cast<int32_t*>(alloc_dev(ws_.tickets_n * 4, err));
    if (ws_.tickets) cudaMemsetAsync(ws_.tickets, 0, ws_.tickets_n * 4, stream_);

    // Draft staging (sized for kPrefillChunk so 1-loop draft prefill matches target chunk size)
    draft_tok_d_ = static_cast<int32_t*>(alloc_dev(C * 4, err));
    draft_pos_d_ = static_cast<int32_t*>(alloc_dev(C * 4, err));
    draft_pick_d_ = static_cast<int32_t*>(alloc_dev(4, err));
    draft_prob_d_ = static_cast<float*>(alloc_dev((size_t) kMaxWindow * 4, err));
    draft_ids_h_ = static_cast<int32_t*>(alloc_host_pinned((size_t) kMaxWindow * 4, err));
    draft_conf_h_ = static_cast<float*>(alloc_host_pinned((size_t) kMaxWindow * 4, err));

    tok_h_ = static_cast<int32_t*>(alloc_host_pinned(C * 4, err));
    pos_h_ = static_cast<int32_t*>(alloc_host_pinned(C * 4, err));
    picks_h_ = static_cast<int32_t*>(alloc_host_pinned((size_t) kMaxWindow * 4, err));

    if (!err.empty()) return false;

    draws_.init(g.n_vocab, [this](size_t bytes) -> void* {
        std::string e;
        return alloc_dev(bytes, e);
    });

    clear_all_states();
    cudaStreamSynchronize(stream_);
    basalt::log::info("dory2", "session ready (loops=%d kv_slots=%d gdp_slots=%d draft_kv=%d draft_gdp=%d spec=%d)",
                      loops_, n_kv_target_, n_gdp_target_, n_kv_draft_, n_gdp_draft_, spec_);
    return true;
}

void Session::clear_all_states() {
    const Geometry& g = m_.geo();
    const size_t ssm_bytes = g.ssm_floats_per_layer() * 4;
    const size_t conv_bytes = g.conv_floats_per_layer() * 4;
    for (auto& slot : gdp_target_) {
        cudaMemsetAsync(slot.ssm, 0, ssm_bytes, stream_);
        cudaMemsetAsync(slot.conv, 0, conv_bytes, stream_);
    }
    for (auto& slot : gdp_draft_) {
        cudaMemsetAsync(slot.ssm, 0, ssm_bytes, stream_);
        cudaMemsetAsync(slot.conv, 0, conv_bytes, stream_);
    }
    target_pos_ = 0;
    draft_pos_ = 0;
    draft_aligned_ = false;
    draft_has_pending_ = false;
    draft_pending_tok_ = -1;
    last_window_rows_ = 0;
    last_window_had_snaps_ = false;
    history_host_.clear();
}

void Session::restore_target_snap(int snap_idx) {
    const Geometry& g = m_.geo();
    const size_t sf = g.ssm_floats_per_layer();
    const size_t cf = g.conv_floats_per_layer();
    for (auto& slot : gdp_target_) {
        copy_slice_f32(slot.ssm, slot.ssm_snaps, (size_t) snap_idx, sf, stream_);
        copy_slice_f32(slot.conv, slot.conv_snaps, (size_t) snap_idx, cf, stream_);
    }
}

void Session::restore_draft_snap(int snap_idx) {
    const Geometry& g = m_.geo();
    const size_t sf = g.ssm_floats_per_layer();
    const size_t cf = g.conv_floats_per_layer();
    for (auto& slot : gdp_draft_) {
        copy_slice_f32(slot.ssm, slot.ssm_snaps, (size_t) snap_idx, sf, stream_);
        copy_slice_f32(slot.conv, slot.conv_snaps, (size_t) snap_idx, cf, stream_);
    }
}

void Session::sync_draft_from_target() {
    // Draft and target live on distinct loop depths; draft stays aligned by running 1-loop on accepted tokens.
}

}  // namespace basalt::models::dory2
