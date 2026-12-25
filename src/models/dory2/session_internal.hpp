// src/models/dory2/session_internal.hpp - Dory 2.0 inference session state, KV/GDP caches, scratch buffers, and graphs.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "models/dory2/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::dory2 {

struct KvCacheSlot {
    void* k = nullptr;
    void* v = nullptr;
};

struct GdpStateSlot {
    float* ssm = nullptr;
    float* conv = nullptr;
    float* ssm_snaps = nullptr;
    float* conv_snaps = nullptr;
};

class Session final : public model::ModelSession {
public:
    explicit Session(Dory2Model& model);
    ~Session() override;

    bool init(std::string& err);

    // Core inference
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;

    // Self-speculative loop_draft (K-loop target verified against 1-loop draft state)
    int max_window() const override { return spec_ >= 2 ? spec_ : 1; }
    bool copy_drafts() const override { return false; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;

    // Sampling & logits inspection
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;

    // Checkpointing & conversation state
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(ModelSession& from, int64_t positions) override;

    std::string info_words() const override;
    bool window_cold() const override { return window_cold_; }

private:
    void* alloc_dev(size_t bytes, std::string& err);
    void* alloc_host_pinned(size_t bytes, std::string& err);
    void build_slot_maps();
    void clear_all_states();
    void sync_draft_from_target();
    void restore_target_snap(int snap_idx);
    void restore_draft_snap(int snap_idx);

    int kv_slot_for(int il, int step, bool is_draft) const;
    int gdp_slot_for(int il, int step, bool is_draft) const;

    // Compute primitives (session_forward.cpp)
    void linear(const Mat& mat, const uint16_t* act_bf16, const float* act_f32, int rows, float* y, int64_t ld_y);
    void linear3(const Mat& m0, const Mat& m1, const Mat& m2, const uint16_t* act_bf16, const float* act_f32,
                 int rows, float* y0, int64_t ld0, float* y1, int64_t ld1, float* y2, int64_t ld2);
    void run_layer(int il, int num_loops, int step, bool is_draft, int rows,
                   float* hidden, bool save_snaps, int snap_slot, bool pre_normed, bool defer_res_add);
    void run_forward_body_ptrs(const int32_t* tok_ptr, const int32_t* pos_ptr, int rows,
                               int num_loops, bool is_draft, bool want_head, bool save_snaps, int snap_slot);
    void run_forward_body(int rows, int num_loops, bool is_draft, bool want_head, bool save_snaps);
    bool run_forward(const int32_t* tok_ids, const int32_t* pos_ids, int rows,
                     int num_loops, bool is_draft, bool want_head, bool save_snaps,
                     bool use_graph, std::string& err, int snap_slot = 0);

    Dory2Model& m_;
    cudaStream_t stream_ = nullptr;
    int loops_ = 2;
    int spec_ = 0;
    bool last_loop_kv_ = true;
    KvType kv_ = KvType::F8;
    int64_t ctx_ = 8192;
    int64_t target_pos_ = 0;
    int64_t draft_pos_ = 0;
    bool draft_aligned_ = false;
    int32_t draft_pending_tok_ = -1;
    bool draft_has_pending_ = false;
    int64_t last_window_pos_ = 0;
    int32_t last_window_toks_[kMaxWindow] = {};
    int last_window_rows_ = 0;
    bool last_window_had_snaps_ = false;
    bool window_cold_ = false;
    int max_snaps_ = 1;

    // Layer -> slot mappings
    std::vector<int> attn_input_slot_;    // [n_layers], -1 if not input attn
    std::vector<int> attn_rec_idx_;       // [n_layers], -1 if not rec attn
    std::vector<int> attn_output_slot_;   // [n_layers], -1 if not output attn
    int n_rec_attn_ = 0;
    int n_kv_target_ = 0;
    int n_kv_draft_ = 0;
    std::vector<int> kv_phys_layer_;      // slot -> physical layer (for info/cells)

    std::vector<int> gdp_input_slot_;
    std::vector<int> gdp_rec_idx_;
    std::vector<int> gdp_output_slot_;
    int n_rec_gdp_ = 0;
    int n_gdp_target_ = 0;
    int n_gdp_draft_ = 0;

    std::vector<KvCacheSlot> kv_target_;
    std::vector<KvCacheSlot> kv_draft_;
    std::vector<GdpStateSlot> gdp_target_;
    std::vector<GdpStateSlot> gdp_draft_;

    // Input/output staging on device
    int32_t* tok_d_ = nullptr;
    int32_t* pos_d_ = nullptr;
    int32_t* picks_d_ = nullptr;
    int32_t* hist_d_ = nullptr;
    int hist_cap_ = 0;
    int hist_len_ = 0;
    kernels::SamplerParams last_sp_{};
    bool has_last_sp_ = false;

    // Scratch activation buffers (sized for kPrefillChunk = 256)
    float* x_ = nullptr;            // [chunk][H]
    float* input_h_ = nullptr;      // [chunk][H]
    float* loop_input_ = nullptr;   // [chunk][H]
    float* cur_ = nullptr;          // [chunk][H]
    float* y_f32_ = nullptr;        // [chunk][max_act_dim]
    float* branch_ = nullptr;       // [chunk][H]
    float* tmp_h_ = nullptr;        // [chunk][H]
    float* tmp_r_ = nullptr;        // [chunk][max(1, rank)]
    float* mixed_ = nullptr;        // [chunk][conv_dim]
    float* conv_out_ = nullptr;     // [chunk][conv_dim]
    float* gdp_out_ = nullptr;      // [chunk][vd]
    float* ab_ = nullptr;           // [chunk][(m+1)*hv]
    float* z_ = nullptr;            // [chunk][vd]
    float* q_ = nullptr;            // [chunk][qd]
    float* k_ = nullptr;            // [chunk][kvd]
    float* v_ = nullptr;            // [chunk][kvd]
    float* up_ = nullptr;           // [chunk][n_ff]
    float* logits_ = nullptr;       // [kMaxWindow][n_vocab]
    uint16_t* act_bf16_ = nullptr;  // [kMaxWindow][max_act_dim] (and chunk for BF16 fallback)
    uint16_t* act_r_bf16_ = nullptr; // [chunk][max(1, rank)]
    void* pf_fp8_act_ = nullptr;
    void* pf_fp4_act_ = nullptr;
    float* pf_fp4_gs_ = nullptr;
    float* attn_split_m_ = nullptr;     // [4][n_head][kAttnSplits]
    float* attn_split_l_ = nullptr;     // [4][n_head][kAttnSplits]
    float* attn_split_acc_ = nullptr;   // [4][n_head][kAttnSplits][128]
    kernels::wgemm::Workspace ws_{};

    // Draft scratch
    int32_t* draft_tok_d_ = nullptr;
    int32_t* draft_pos_d_ = nullptr;
    int32_t* draft_pick_d_ = nullptr;
    float* draft_prob_d_ = nullptr;
    int32_t* draft_ids_h_ = nullptr;
    float* draft_conf_h_ = nullptr;
    std::vector<int32_t> draft_ids_;
    std::vector<float> draft_conf_;

    // Logprobs / redraw scratch
    float* lp_scratch_ = nullptr;
    float* lp_out_d_ = nullptr;
    int32_t* lp_picks_d_ = nullptr;
    size_t lp_scratch_floats_ = 0;

    // Pinned host staging
    int32_t* tok_h_ = nullptr;
    int32_t* pos_h_ = nullptr;
    int32_t* picks_h_ = nullptr;

    core::HeadDraws draws_;
    // Graph cache keyed by (rows, is_draft, save_snaps, want_head)
    struct GraphKey {
        int rows = 0;
        bool is_draft = false;
        bool save_snaps = false;
        bool want_head = true;
        bool operator<(const GraphKey& o) const {
            if (rows != o.rows) return rows < o.rows;
            if (is_draft != o.is_draft) return is_draft < o.is_draft;
            if (save_snaps != o.save_snaps) return save_snaps < o.save_snaps;
            return want_head < o.want_head;
        }
    };
    struct GraphEntry {
        bool warmed = false;
        core::CapturedGraph graph;
    };
    std::map<GraphKey, GraphEntry> graphs_;
    std::map<int, GraphEntry> draft_chain_graphs_;

    std::vector<int32_t> history_host_;
    std::vector<void*> dev_allocs_;
    std::vector<void*> host_allocs_;
};

}  // namespace basalt::models::dory2
