// src/models/dory2/session_prompt.cpp - Dory 2.0 batched prefill chunking.
#include "models/dory2/session_internal.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::dory2 {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    const core::OnDevice on(m_.device());
    if (!r.tokens || r.n_tokens <= 0) return {};
    if (r.pos < 0 || r.pos + r.n_tokens > ctx_) {
        return {model::Status::Error, "dory2 prefill_chunk: position out of context bounds"};
    }

    if (r.pos == 0) {
        clear_all_states();
    }

    std::vector<int32_t> pos_buf((size_t) kPrefillChunk);
    int done = 0;
    while (done < r.n_tokens) {
        const int chunk = std::min(kPrefillChunk, r.n_tokens - done);
        const int64_t base_pos = r.pos + done;
        for (int i = 0; i < chunk; ++i) pos_buf[(size_t) i] = (int32_t) (base_pos + i);

        std::string err;
        // Target K-loop prefill (no head logits needed for prompt tokens)
        if (!run_forward(r.tokens + done, pos_buf.data(), chunk, loops_, false, false, false, false, err)) {
            return {model::Status::Error, err};
        }

        // Self-speculative draft state tracks 1-loop prefill so loop_draft is ready immediately on token 1
        if (spec_ >= 2) {
            if (!run_forward(r.tokens + done, pos_buf.data(), chunk, 1, true, false, false, false, err)) {
                return {model::Status::Error, err};
            }
            draft_pos_ = base_pos + chunk;
            draft_aligned_ = true;
        }

        target_pos_ = base_pos + chunk;
        done += chunk;
        if (r.progress) r.progress(chunk);
        if (r.stop && r.stop()) break;
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, std::string("dory2 prefill_chunk CUDA error: ") + cudaGetErrorString(cudaGetLastError())};
    }
    return {};
}

}  // namespace basalt::models::dory2
