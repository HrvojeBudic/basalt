// src/models/dory2/session_decode.cpp - Dory 2.0 decode window, sampling, and self-speculative loop_draft.
#include "models/dory2/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::dory2 {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    const core::OnDevice on(m_.device());
    if (!r.tokens || r.n_tokens <= 0 || r.n_tokens > kMaxWindow) {
        return {model::Status::Error, "dory2 decode_window: invalid token count"};
    }
    if (r.pos < 0 || r.pos + r.n_tokens > ctx_) {
        return {model::Status::Error, "dory2 decode_window: position out of context bounds"};
    }

    // Rewind target GDP/conv state when callers (e.g. one-shot `basalt generate`)
    // drop rejected speculative rows by passing r.pos < target_pos_ without calling decode_kept().
    if (last_window_had_snaps_ && r.pos < target_pos_ && r.pos >= last_window_pos_) {
        const int keep = (int) (r.pos - last_window_pos_);
        if (keep >= 1 && keep <= last_window_rows_) {
            restore_target_snap(keep - 1);
            target_pos_ = r.pos;
            last_window_had_snaps_ = false;
        }
    }

    const int n = r.n_tokens;
    const bool save_snaps = (spec_ >= 2 && r.row_tokens != nullptr);
    int32_t pos_buf[kMaxWindow];
    for (int i = 0; i < n; ++i) pos_buf[i] = (int32_t) (r.pos + i);

    std::string err;
    if (!run_forward(r.tokens, pos_buf, n, loops_, false, true, save_snaps, true, err)) {
        return {model::Status::Error, err};
    }

    const Geometry& g = m_.geo();
    kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sp.greedy = true;
    sp.logit_bias = draws_.bias();
    last_sp_ = sp;
    has_last_sp_ = true;

    const int32_t* hist_ptr = nullptr;
    int hist_len = 0;
    if (r.history && r.history_len > 0 && sp.penalty_last_n > 0) {
        const size_t need = (size_t) n * (size_t) r.history_len;
        if ((int) need > hist_cap_) {
            hist_d_ = static_cast<int32_t*>(alloc_dev(need * 4, err));
            if (!hist_d_) return {model::Status::Error, err};
            hist_cap_ = (int) need;
        }
        cudaMemcpyAsync(hist_d_, r.history, need * 4, cudaMemcpyHostToDevice, stream_);
        hist_ptr = hist_d_;
        hist_len = r.history_len;
    }
    hist_len_ = hist_len;

    const bool need_picks = (r.next_token != nullptr || r.row_tokens != nullptr);
    if (need_picks) {
        if (sp.greedy || sp.temperature <= 0.0f) {
            kernels::SamplerParams gp = sp;
            gp.greedy = true;
            kernels::sample_tokens(logits_, n, g.n_vocab, hist_ptr, hist_len, gp, picks_d_, stream_);
        } else {
            const int list_len = kernels::sampler_list_len(sp.top_k, g.n_vocab);
            if (list_len > kernels::kSamplerNarrowMax) {
                if (!kernels::sampler_wide_reserve(g.n_vocab, stream_)) {
                    return {model::Status::Error, "dory2: failed to reserve wide sampler buffers"};
                }
            }
            kernels::sample_tokens(logits_, n, g.n_vocab, hist_ptr, hist_len, sp, picks_d_, stream_);
        }
        cudaMemcpyAsync(picks_h_, picks_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    }

    if (r.logits) {
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (n - 1) * (size_t) g.n_vocab,
                        (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, std::string("dory2 decode_window CUDA error: ") + cudaGetErrorString(cudaGetLastError())};
    }

    if (r.row_tokens) {
        std::memcpy(r.row_tokens, picks_h_, (size_t) n * 4);
    }
    if (r.next_token) {
        *r.next_token = picks_h_[n - 1];
    }

    last_window_pos_ = r.pos;
    std::memcpy(last_window_toks_, r.tokens, (size_t) n * 4);
    last_window_rows_ = n;
    last_window_had_snaps_ = save_snaps;
    target_pos_ = r.pos + n;
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    const core::OnDevice on(m_.device());
    if (spec_ < 2) return {model::Status::NotImplemented, "dory2: spec is off"};
    const int k = std::clamp(n, 0, spec_ - 1);
    draft_ids_.clear();
    draft_conf_.clear();
    if (k == 0) return {};

    std::string err;
    // If decode_kept() was not called after the last speculative window (e.g. one-shot generate),
    // align draft state from draft_ids_ using pos - last_window_pos_.
    if (!draft_ids_.empty() && pos > last_window_pos_ &&
        pos <= last_window_pos_ + (int64_t) draft_ids_.size() + 1) {
        const int kk = (int) (pos - last_window_pos_);
        const int d = (int) draft_ids_.size();
        if (kk <= d) {
            restore_draft_snap(kk - 1);
            draft_pos_ = pos;
            draft_has_pending_ = false;
        } else {
            restore_draft_snap(d - 1);
            draft_pos_ = pos - 1;
            draft_pending_tok_ = draft_ids_[(size_t) (d - 1)];
            draft_has_pending_ = true;
        }
        draft_ids_.clear();
        draft_conf_.clear();
    }

    // Catch up draft state if it lags behind pos (from a previously kept tail token
    // or from the un-drafted decode window immediately after prefill).
    if (draft_has_pending_ && draft_pos_ < pos) {
        const int32_t ptok = draft_pending_tok_;
        const int32_t ppos = (int32_t) draft_pos_;
        if (!run_forward(&ptok, &ppos, 1, 1, true, false, false, true, err)) {
            return {model::Status::Error, err};
        }
        draft_pos_ += 1;
        draft_has_pending_ = false;
    }
    while (draft_pos_ < pos && draft_pos_ >= last_window_pos_ &&
           (draft_pos_ - last_window_pos_) < last_window_rows_) {
        const int idx = (int) (draft_pos_ - last_window_pos_);
        const int32_t ptok = last_window_toks_[idx];
        const int32_t ppos = (int32_t) draft_pos_;
        if (!run_forward(&ptok, &ppos, 1, 1, true, false, false, true, err)) {
            return {model::Status::Error, err};
        }
        draft_pos_ += 1;
    }

    // If draft state still doesn't match `pos` (e.g. after a reset/seek), skip drafting for this turn.
    if (draft_pos_ != pos) {
        return {};
    }

    const Geometry& g = m_.geo();
    // Fast path: GPU-chained k-step 1-loop draft in ONE CapturedGraph and ONE cudaStreamSynchronize!
    if (draws_.bias() == nullptr) {
        int32_t pos_arr[kMaxWindow];
        for (int i = 0; i < k; ++i) pos_arr[i] = (int32_t) (pos + i);
        if (cudaMemcpyAsync(draft_tok_d_, &anchor, 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(draft_pos_d_, pos_arr, (size_t) k * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return {model::Status::Error, "dory2 draft_begin: failed to stage chain inputs"};
        }
        auto launch_chain = [&]() {
            for (int i = 0; i < k; ++i) {
                run_forward_body_ptrs(draft_tok_d_ + i, draft_pos_d_ + i, 1, 1, true, true, true, i);
                if (!kernels::sample_greedy_top_prob(logits_, 1, g.n_vocab, nullptr,
                                                     draft_tok_d_ + (i + 1), draft_prob_d_ + i, stream_)) {
                    kernels::SamplerParams gp;
                    gp.greedy = true;
                    kernels::sample_tokens(logits_, 1, g.n_vocab, nullptr, 0, gp, draft_tok_d_ + (i + 1), stream_);
                    kernels::row_top_prob(logits_, 1, g.n_vocab, draft_tok_d_ + (i + 1), draft_prob_d_ + i, stream_);
                }
            }
        };
        GraphEntry& entry = draft_chain_graphs_[k];
        if (entry.graph.valid()) {
            if (!entry.graph.launch(stream_, err)) return {model::Status::Error, err};
        } else if (!entry.warmed) {
            launch_chain();
            entry.warmed = true;
        } else {
            if (!entry.graph.begin(stream_, err)) return {model::Status::Error, err};
            launch_chain();
            if (!entry.graph.end(stream_, err)) return {model::Status::Error, err};
            if (!entry.graph.launch(stream_, err)) return {model::Status::Error, err};
        }
        cudaMemcpyAsync(draft_ids_h_, draft_tok_d_ + 1, (size_t) k * 4, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(draft_conf_h_, draft_prob_d_, (size_t) k * 4, cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "dory2 draft_begin chain CUDA error"};
        }
        for (int i = 0; i < k; ++i) {
            draft_ids_.push_back(draft_ids_h_[i]);
            draft_conf_.push_back(std::clamp(draft_conf_h_[i], 0.0f, 1.0f));
        }
        return {};
    }

    // Fallback path when request carries logit_bias
    int32_t cur_tok = anchor;
    for (int i = 0; i < k; ++i) {
        const int32_t p = (int32_t) (pos + i);
        if (!run_forward(&cur_tok, &p, 1, 1, true, true, true, false, err, i)) {
            return {model::Status::Error, err};
        }
        kernels::SamplerParams gp;
        gp.greedy = true;
        gp.logit_bias = draws_.bias();
        kernels::sample_tokens(logits_, 1, g.n_vocab, nullptr, 0, gp, draft_pick_d_, stream_);
        kernels::row_top_prob(logits_, 1, g.n_vocab, draft_pick_d_, draft_prob_d_, stream_);
        cudaMemcpyAsync(draft_ids_h_ + i, draft_pick_d_, 4, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(draft_conf_h_ + i, draft_prob_d_, 4, cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "dory2 draft_begin CUDA error"};
        }
        cur_tok = draft_ids_h_[i];
        draft_ids_.push_back(cur_tok);
        draft_conf_.push_back(std::clamp(draft_conf_h_[i], 0.0f, 1.0f));
    }

    // Roll draft state back to `pos` right after finishing draft predictions;
    // decode_kept will advance it once we know how many drafts the target accepted.
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = std::min<int>((int) draft_ids_.size(), max_n);
    for (int i = 0; i < n; ++i) {
        if (ids) ids[i] = draft_ids_[(size_t) i];
        if (conf) conf[i] = draft_conf_[(size_t) i];
    }
    return {};
}

model::Result Session::decode_kept(ModelSession* const*, const int* kept, int count) {
    if (count < 1 || !kept) return {};
    const int k = kept[0];
    if (k <= 0) return {};
    const core::OnDevice on(m_.device());

    // Roll back target GDP/conv state to the last accepted row (k - 1).
    if (last_window_had_snaps_ && k < last_window_rows_) {
        restore_target_snap(k - 1);
    }
    last_window_had_snaps_ = false;
    const int64_t new_pos = target_pos_ - (last_window_rows_ - k);
    target_pos_ = new_pos;

    // Align draft state to `new_pos` (having processed tokens 0..new_pos-1, so next draft_begin at new_pos is exact).
    if (spec_ >= 2 && !draft_ids_.empty()) {
        const int d = (int) draft_ids_.size();
        if (k <= d) {
            // draft_snap[0] is post-anchor (pos+0), draft_snap[j] is post-draft[j-1] (pos+j).
            // Keeping k rows [anchor, d0..d_{k-2}] means draft must be at post-(row k-1) = draft_snap[k - 1].
            restore_draft_snap(k - 1);
            draft_pos_ = new_pos;
            draft_has_pending_ = false;
        } else {
            // All d drafts accepted (k == d + 1): draft_snap[d - 1] is post-draft[d-2],
            // leaving draft[d-1] pending at new_pos - 1 to be consumed on the next draft_begin.
            restore_draft_snap(d - 1);
            draft_pos_ = new_pos - 1;
            draft_pending_tok_ = draft_ids_[(size_t) (d - 1)];
            draft_has_pending_ = true;
        }
        draft_ids_.clear();
        draft_conf_.clear();
    }
    cudaStreamSynchronize(stream_);
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    const core::OnDevice on(m_.device());
    std::string err;
    if (!draws_.set_bias(bias, stream_, err)) return {model::Status::Error, err};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    const core::OnDevice on(m_.device());
    if (!has_last_sp_ || row < 0 || row >= last_window_rows_) {
        return {model::Status::Error, "dory2 resample_row: invalid row"};
    }
    core::HeadRows hr;
    hr.logits = logits_;
    hr.stream = stream_;
    hr.history = hist_len_ > 0 ? hist_d_ : nullptr;
    hr.history_len = hist_len_;
    std::string err;
    int32_t pick = 0;
    if (!draws_.redraw(hr, row, last_sp_, allow_mask, bias, true, picks_d_, &pick, err)) {
        return {model::Status::Error, err};
    }
    token = pick;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    const core::OnDevice on(m_.device());
    if (row0 < 0 || n <= 0 || row0 + n > last_window_rows_) {
        return {model::Status::Error, "dory2 row_logprobs: row range out of bounds"};
    }
    const Geometry& g = m_.geo();
    const size_t need = kernels::row_logprobs_scratch_floats(n, g.n_vocab);
    std::string err;
    if (need > lp_scratch_floats_) {
        lp_scratch_ = static_cast<float*>(alloc_dev(need * 4, err));
        lp_out_d_ = static_cast<float*>(alloc_dev((size_t) n * kernels::kLogprobStride * 4, err));
        lp_picks_d_ = static_cast<int32_t*>(alloc_dev((size_t) n * 4, err));
        if (!err.empty()) return {model::Status::Error, err};
        lp_scratch_floats_ = need;
    }
    core::HeadRows hr;
    hr.logits = logits_;
    hr.stream = stream_;
    auto status = draws_.logprobs(hr, row0, n, picks, top, lp_scratch_, lp_out_d_, lp_picks_d_, out);
    if (status != core::HeadDraws::Logprobs::ok) {
        return {model::Status::Error, "dory2 row_logprobs failed"};
    }
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    const core::OnDevice on(m_.device());
    if (row < 0 || row >= last_window_rows_ || !out) {
        return {model::Status::Error, "dory2 copy_logits: invalid row"};
    }
    const Geometry& g = m_.geo();
    if (cudaMemcpyAsync(out, logits_ + (size_t) row * (size_t) g.n_vocab,
                        (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "dory2 copy_logits CUDA error"};
    }
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    history_host_.assign(tokens, tokens + std::max<int64_t>(0, n));
    return {};
}

}  // namespace basalt::models::dory2
