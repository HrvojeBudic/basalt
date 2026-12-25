// src/models/dory2/session_state.cpp - Dory 2.0 checkpointing, KV cell transfer, and session info.
#include "models/dory2/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"

#include <cstring>
#include <sstream>

namespace basalt::models::dory2 {

size_t Session::running_bytes() const {
    const Geometry& g = m_.geo();
    const size_t per_slot = (g.ssm_floats_per_layer() + g.conv_floats_per_layer()) * 4;
    const size_t slots = (size_t) n_gdp_target_ + (size_t) n_gdp_draft_;
    return sizeof(int64_t) * 2 + slots * per_slot;
}

model::Result Session::running_state(int64_t, bool, core::RunningState& s) {
    const Geometry& g = m_.geo();
    const size_t ssm_b = g.ssm_floats_per_layer() * 4;
    const size_t conv_b = g.conv_floats_per_layer() * 4;
    s = {};
    s.stream = stream_;
    s.head.resize(sizeof(int64_t) * 2);
    std::memcpy(s.head.data(), &target_pos_, sizeof(int64_t));
    std::memcpy(s.head.data() + sizeof(int64_t), &draft_pos_, sizeof(int64_t));
    for (const auto& slot : gdp_target_) {
        s.regions.push_back({slot.ssm, ssm_b});
        s.regions.push_back({slot.conv, conv_b});
    }
    for (const auto& slot : gdp_draft_) {
        s.regions.push_back({slot.ssm, ssm_b});
        s.regions.push_back({slot.conv, conv_b});
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (head) {
        std::memcpy(&target_pos_, head, sizeof(int64_t));
        std::memcpy(&draft_pos_, head + sizeof(int64_t), sizeof(int64_t));
    } else {
        target_pos_ = pos;
        draft_pos_ = pos;
    }
    draft_has_pending_ = false;
    draft_ids_.clear();
    draft_conf_.clear();
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    const Geometry& g = m_.geo();
    const size_t per_tok = (size_t) g.kvd() * kv_elem_bytes(kv_) * 2;
    return (size_t) (n_kv_target_ + n_kv_draft_) * (size_t) positions * per_tok;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    kv.clear();
    if (positions <= 0) return {};
    const Geometry& g = m_.geo();
    const size_t row_bytes = (size_t) g.kvd() * kv_elem_bytes(kv_);
    const size_t copy_bytes = (size_t) positions * row_bytes;
    auto save_one = [&](const KvCacheSlot& slot) -> bool {
        core::ConversationKv ck;
        ck.format = (int) kv_;
        ck.cells = positions;
        ck.heads = g.n_kv;
        ck.head_dim = g.head_dim;
        ck.page_size = 1;
        ck.k.resize_for_overwrite(copy_bytes);
        ck.v.resize_for_overwrite(copy_bytes);
        const bool ok_k = ck.k.visit(0, copy_bytes, [&](uint8_t* p, size_t n, size_t at) {
            return cudaMemcpyAsync(p, static_cast<const uint8_t*>(slot.k) + at, n,
                                   cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        });
        const bool ok_v = ck.v.visit(0, copy_bytes, [&](uint8_t* p, size_t n, size_t at) {
            return cudaMemcpyAsync(p, static_cast<const uint8_t*>(slot.v) + at, n,
                                   cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        });
        if (!ok_k || !ok_v) return false;
        kv.push_back(std::move(ck));
        return true;
    };
    for (const auto& s : kv_target_)
        if (!save_one(s)) return {model::Status::Error, "dory2 save_cells failed"};
    for (const auto& s : kv_draft_)
        if (!save_one(s)) return {model::Status::Error, "dory2 save_cells failed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "dory2 save_cells sync failed"};
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    const size_t expect = (size_t) (n_kv_target_ + n_kv_draft_);
    if (kv.size() != expect) return {model::Status::Error, "dory2 restore_cells: slot count mismatch"};
    const Geometry& g = m_.geo();
    const size_t row_bytes = (size_t) g.kvd() * kv_elem_bytes(kv_);
    const size_t copy_bytes = (size_t) positions * row_bytes;
    size_t idx = 0;
    auto load_one = [&](KvCacheSlot& slot) -> bool {
        const auto& ck = kv[idx++];
        if (ck.k.size() < copy_bytes || ck.v.size() < copy_bytes) return false;
        const bool ok_k = ck.k.visit(0, copy_bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return cudaMemcpyAsync(static_cast<uint8_t*>(slot.k) + at, p, n,
                                   cudaMemcpyHostToDevice, stream_) == cudaSuccess;
        });
        const bool ok_v = ck.v.visit(0, copy_bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return cudaMemcpyAsync(static_cast<uint8_t*>(slot.v) + at, p, n,
                                   cudaMemcpyHostToDevice, stream_) == cudaSuccess;
        });
        return ok_k && ok_v;
    };
    for (auto& s : kv_target_)
        if (!load_one(s)) return {model::Status::Error, "dory2 restore_cells failed"};
    for (auto& s : kv_draft_)
        if (!load_one(s)) return {model::Status::Error, "dory2 restore_cells failed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "dory2 restore_cells sync failed"};
    }
    return {};
}

bool Session::can_copy_cells_from(const ModelSession& from, int64_t positions) const {
    if (positions < 0 || positions > ctx_) return false;
    const auto* other = dynamic_cast<const Session*>(&from);
    return other && other->n_kv_target_ == n_kv_target_ && other->n_kv_draft_ == n_kv_draft_ && other->kv_ == kv_;
}

model::Result Session::copy_cells_from(ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions)) {
        return {model::Status::Error, "dory2 copy_cells_from: incompatible source session"};
    }
    auto& src = static_cast<Session&>(from);
    const Geometry& g = m_.geo();
    const size_t copy_bytes = (size_t) positions * (size_t) g.kvd() * kv_elem_bytes(kv_);
    for (size_t i = 0; i < kv_target_.size(); ++i) {
        cudaMemcpyAsync(kv_target_[i].k, src.kv_target_[i].k, copy_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(kv_target_[i].v, src.kv_target_[i].v, copy_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    for (size_t i = 0; i < kv_draft_.size(); ++i) {
        cudaMemcpyAsync(kv_draft_[i].k, src.kv_draft_[i].k, copy_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(kv_draft_[i].v, src.kv_draft_[i].v, copy_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    cudaStreamSynchronize(stream_);
    return {};
}

std::string Session::info_words() const {
    std::ostringstream os;
    os << "arch=dory2 loops=" << loops_
       << " kv_mode=" << (last_loop_kv_ ? "last_loop" : "per_loop")
       << " kv=" << (kv_ == KvType::F8 ? "fp8" : "fp16")
       << " spec=" << spec_
       << " quant=" << m_.geo().quant;
    return os.str();
}

}  // namespace basalt::models::dory2
