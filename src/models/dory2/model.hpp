// src/models/dory2/model.hpp - loaded Dory 2.0 4B model weights and precomputed loop conditioning tables.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/dory2/kernels.hpp"
#include "models/dory2/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

inline constexpr int kMaxWindow = 16;
inline constexpr int kPrefillChunk = 256;

struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;        // per-tensor FP32 scale (NVFP4 / FP8 body)
    const float* row_scales = nullptr;   // per-row FP32 scales (FP8 lm_head)
    int64_t rows = 0, K = 0;
    kernels::wgemm::Format fmt = kernels::wgemm::Format::F8;
};

struct LayerCondVectors {
    const float* scale = nullptr;         // [H] (= 1 + gamma_head(c))
    const float* shift = nullptr;         // [H] (= beta_head(c))
    const float* gate = nullptr;          // [H] (= 1 + gate_head(c))
    const float* adapter_gate = nullptr;  // [rank] (= adapter_gate(c))
};

struct SeamCondVectors {
    const float* entry_scale = nullptr;   // [H] (= 1 + entry_gamma(c))
    const float* entry_beta = nullptr;    // [H] (= entry_beta(c))
    const float* input_mix = nullptr;     // [H] (= input_mix(c))
    const float* exit_gate = nullptr;     // [H] (= (t==0 ? 1 : 0) + exit_gate(c))
};

struct LayerWeights {
    char kind = 'M';   // 'M' linear_attention, '*' full_attention, '-' mlp
    const float* norm = nullptr;

    // MLP
    Mat ffn_up, ffn_down;

    // Full attention (NoPE GQA)
    Mat attn_q, attn_k, attn_v, attn_o;

    // GDP linear attention
    Mat gdp_v, gdp_k, gdp_q, gdp_z, ssm_out;
    Mat ssm_ab;                           // BF16 [384, 3072]
    const float* ssm_a = nullptr;         // [hv] (-exp(A_log))
    const float* dt_bias = nullptr;       // [hv]
    const float* conv_w = nullptr;        // [4][cd] tap-major
    const float* ssm_norm = nullptr;      // [vd]

    // Loop conditioning adapter (physical layer >= n_input)
    Mat lc_down, lc_up;                   // BF16 [rank, H] and [H, rank]
};

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class Dory2Model final : public model::LoadedModel {
public:
    Dory2Model() = default;
    ~Dory2Model() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int il) const { return layers_[(size_t) il]; }
    const uint16_t* embedding() const { return embd_; }
    const float* output_norm() const { return output_norm_; }
    const Mat& head() const { return head_; }
    const float* entry_norm() const { return entry_norm_; }
    const float* state_alpha() const { return state_alpha_; }
    const float* state_proj_bias() const { return state_proj_bias_; }
    const Mat& state_proj() const { return state_proj_; }

    // Precomputed loop conditioning vectors indexed by [num_loops (1..4)][step (0..num_loops-1)].
    const SeamCondVectors& seam_cond(int num_loops, int step) const;
    const LayerCondVectors& layer_cond(int num_loops, int step, int il) const;

    KvType kv_type() const { return kv_; }
    int loops() const { return loops_; }
    bool last_loop_kv() const { return last_loop_kv_; }
    int spec() const { return spec_; }
    int device() const { return device_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    const kernels::wgemm::Workspace& ws_proto() const { return ws_proto_; }
    size_t max_act_dim() const { return max_act_dim_; }

    // Precomputed workspace byte counts needed for wgemm (per kRows=64 group)
    void wgemm_ws_need(size_t& partial_floats, size_t& tickets) const {
        partial_floats = ws_proto_.partial_floats;
        tickets = ws_proto_.tickets_n;
    }

private:
    bool load_mat(const std::string& name, int64_t rows, int64_t K, Mat& out,
                  core::LoadPlan& reads, int file_idx, std::string& err, bool per_row = false);
    const float* load_f32(const std::string& name, int64_t n, core::LoadPlan& reads, int file_idx, std::string& err);
    bool precompute_conditioning(std::string& err);
    void* alloc_dev(size_t bytes, std::string& err);
    std::vector<float> read_tensor_f32_host(const std::string& name, std::string& err) const;

    Pack pack_;
    model::ModelDesc desc_;
    int device_ = 0;
    int64_t ctx_ = 8192;
    int loops_ = 2;
    bool last_loop_kv_ = true;
    int spec_ = 0;
    KvType kv_ = KvType::F8;
    uint64_t weight_bytes_ = 0;

    const uint16_t* embd_ = nullptr;
    const float* output_norm_ = nullptr;
    Mat head_;
    const float* entry_norm_ = nullptr;
    const float* state_alpha_ = nullptr;
    const float* state_proj_bias_ = nullptr;
    Mat state_proj_;
    std::vector<LayerWeights> layers_;

    // Precomputed conditioning tables (1..4 loops)
    std::vector<std::vector<SeamCondVectors>> seam_tables_;
    std::vector<std::vector<std::vector<LayerCondVectors>>> layer_tables_;

    kernels::wgemm::Workspace ws_proto_;
    size_t max_act_dim_ = 12288;
    std::vector<void*> dev_allocs_;
};

}  // namespace basalt::models::dory2
