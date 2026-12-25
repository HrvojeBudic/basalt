// src/models/dory2/model.cpp - Dory 2.0 weight loading, memory planning, and exact loop conditioning table precomputation.
#include "models/dory2/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/dory2/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::dory2 {
namespace {

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

kernels::wgemm::Format fmt_of_type(int type) {
    if (type == kTypeF8) return kernels::wgemm::Format::F8;
    if (type == kTypeNvfp4Planes) return kernels::wgemm::Format::Nvfp4;
    return kernels::wgemm::Format::Bf16;
}

std::vector<float> linear_f64_to_f32(const std::vector<float>& w, const std::vector<float>& b,
                                     const std::vector<double>& x, int out_dim, int in_dim) {
    std::vector<float> y((size_t) out_dim);
    for (int r = 0; r < out_dim; ++r) {
        double acc = (double) b[(size_t) r];
        const float* wr = w.data() + (size_t) r * in_dim;
        for (int c = 0; c < in_dim; ++c) acc += (double) wr[c] * x[(size_t) c];
        y[(size_t) r] = (float) acc;
    }
    return y;
}

std::vector<double> sinusoidal_emb(double val, int dim) {
    const int half = dim / 2;
    std::vector<double> out((size_t) dim);
    const double step = -std::log(100.0) / (double) half;
    for (int i = 0; i < half; ++i) {
        const double freq = std::exp(step * (double) i);
        const double arg = val * freq * 100.0;
        out[(size_t) i] = std::cos(arg);
        out[(size_t) (i + half)] = std::sin(arg);
    }
    return out;
}

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    Pack pk;
    std::string err;
    if (!open_pack(ask.req.paths.empty() ? "" : ask.req.paths[0], pk, err)) {
        p.reason = err;
        return;
    }
    uint64_t w_bytes = 0;
    for (const auto& [name, ref] : pk.tensors) w_bytes += align256(ref.bytes);
    const int loops = std::clamp(ask.req.dory_loops, 1, 4);
    const bool last_loop = ask.req.dory_kv_mode != "per_loop";
    const int n_kv_layers = last_loop ? pk.geo.count_kind('*')
                                      : pk.geo.count_kind('*') + (loops - 1) * pk.geo.count_recurrent_attn();
    const size_t elem = (ask.kv == "fp16") ? 2u : 1u;
    const uint64_t kv_per_tok = (uint64_t) n_kv_layers * 2 * (uint64_t) pk.geo.kvd() * elem;
    const uint64_t ctx = (uint64_t) (ask.context > 0 ? ask.context : 8192);
    const uint64_t gdp_layers = (uint64_t) (pk.geo.count_kind('M') + (loops - 1) * (pk.geo.count_kind('M')));
    const uint64_t ssm_bytes = gdp_layers * pk.geo.ssm_floats_per_layer() * 4;
    if (!ask.cards.empty()) {
        model::CardMemory cm;
        cm.device = ask.cards[0].device;
        cm.visible = ask.cards[0].visible;
        cm.role = "main";
        cm.free = ask.cards[0].free;
        cm.total = ask.cards[0].total;
        cm.weights = w_bytes;
        cm.kv = kv_per_tok * ctx + ssm_bytes;
        cm.kv_per_token = kv_per_tok;
        cm.kv_full = cm.kv;
        cm.workspace = 512ull << 20;
        cm.runtime = 256ull << 20;
        p.cards.push_back(cm);
    }
}

Dory2Model::~Dory2Model() {
    for (void* p : dev_allocs_) cudaFree(p);
    dev_allocs_.clear();
}

void* Dory2Model::alloc_dev(size_t bytes, std::string& err) {
    void* ptr = nullptr;
    const size_t sz = std::max<size_t>(align256(bytes), 256);
    if (cudaMalloc(&ptr, sz) != cudaSuccess) {
        cudaGetLastError();
        err = "dory2: out of CUDA memory allocating " + std::to_string(sz) + " bytes";
        return nullptr;
    }
    dev_allocs_.push_back(ptr);
    weight_bytes_ += sz;
    return ptr;
}

const float* Dory2Model::load_f32(const std::string& name, int64_t n, core::LoadPlan& reads,
                                  int file_idx, std::string& err) {
    const TensorRef* ref = pack_.find(name);
    if (!ref || ref->type != kTypeF32 || ref->bytes != (uint64_t) n * 4) {
        err = "dory2: missing or malformed F32 tensor '" + name + "'";
        return nullptr;
    }
    void* dst = alloc_dev(ref->bytes, err);
    if (!dst) return nullptr;
    core::LoadItem it;
    it.file = file_idx;
    it.off = ref->offset;
    it.bytes = ref->bytes;
    it.dev = dst;
    it.device = device_;
    reads.add(it);
    return static_cast<const float*>(dst);
}

bool Dory2Model::load_mat(const std::string& name, int64_t rows, int64_t K, Mat& out,
                          core::LoadPlan& reads, int file_idx, std::string& err, bool per_row) {
    const TensorRef* ref = pack_.find(name);
    if (!ref) {
        err = "dory2: missing matrix tensor '" + name + "'";
        return false;
    }
    out.rows = rows;
    out.K = K;
    out.fmt = fmt_of_type(ref->type);
    out.scale = nullptr;
    out.row_scales = nullptr;

    void* dst = alloc_dev(ref->bytes, err);
    if (!dst) return false;
    core::LoadItem it;
    it.file = file_idx;
    it.off = ref->offset;
    it.bytes = ref->bytes;
    it.dev = dst;
    it.device = device_;
    reads.add(it);
    out.w = static_cast<const uint8_t*>(dst);

    if (ref->type == kTypeF8 || ref->type == kTypeNvfp4Planes) {
        const std::string sname = name.substr(0, name.size() - 7) + ".scale";
        const TensorRef* sref = pack_.find(sname);
        if (!sref || sref->type != kTypeF32) {
            err = "dory2: missing F32 scale tensor '" + sname + "'";
            return false;
        }
        const bool is_per_row = (sref->bytes == (uint64_t) rows * 4);
        if (!is_per_row && sref->bytes != 4) {
            err = "dory2: unexpected scale tensor size for '" + sname + "'";
            return false;
        }
        const float* sc = load_f32(sname, is_per_row ? rows : 1, reads, file_idx, err);
        if (!sc) return false;
        if (is_per_row) out.row_scales = sc;
        else out.scale = sc;
        (void) per_row;
    }
    return true;
}

std::vector<float> Dory2Model::read_tensor_f32_host(const std::string& name, std::string& err) const {
    const TensorRef* ref = pack_.find(name);
    if (!ref || ref->type != kTypeF32) {
        err = "dory2: missing F32 host tensor '" + name + "'";
        return {};
    }
    std::vector<float> out(ref->bytes / 4);
    core::FileRange r(pack_.file.path(), ref->offset, ref->bytes);
    if (!core::read_range_at(r, 0, out.data(), ref->bytes, err)) return {};
    return out;
}

bool Dory2Model::precompute_conditioning(std::string& err) {
    const Geometry& g = pack_.geo;
    const int C = g.cond_h;
    const int H = g.n_embd;
    const int R = g.adapter_rank;
    const int KMAX = g.max_cond_loops;

    auto up_w = read_tensor_f32_host("loop_cond.up.weight", err);
    auto up_b = read_tensor_f32_host("loop_cond.up.bias", err);
    auto dn_w = read_tensor_f32_host("loop_cond.down.weight", err);
    auto dn_b = read_tensor_f32_host("loop_cond.down.bias", err);
    auto eg_w = read_tensor_f32_host("loop_seam.entry_gamma.weight", err);
    auto eg_b = read_tensor_f32_host("loop_seam.entry_gamma.bias", err);
    auto eb_w = read_tensor_f32_host("loop_seam.entry_beta.weight", err);
    auto eb_b = read_tensor_f32_host("loop_seam.entry_beta.bias", err);
    auto ex_w = read_tensor_f32_host("loop_seam.exit_gate.weight", err);
    auto ex_b = read_tensor_f32_host("loop_seam.exit_gate.bias", err);
    std::vector<float> im_w, im_b;
    if (g.input_mixing) {
        im_w = read_tensor_f32_host("loop_seam.input_mix.weight", err);
        im_b = read_tensor_f32_host("loop_seam.input_mix.bias", err);
    }
    if (!err.empty()) return false;

    struct HostLayerLC {
        std::vector<float> gw, gb, bw, bb, tw, tb, aw, ab;
    };
    std::vector<HostLayerLC> hlc((size_t) g.n_layers);
    for (int il = g.n_input; il < g.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".lc.";
        hlc[(size_t) il].gw = read_tensor_f32_host(p + "gamma_head.weight", err);
        hlc[(size_t) il].gb = read_tensor_f32_host(p + "gamma_head.bias", err);
        hlc[(size_t) il].bw = read_tensor_f32_host(p + "beta_head.weight", err);
        hlc[(size_t) il].bb = read_tensor_f32_host(p + "beta_head.bias", err);
        hlc[(size_t) il].tw = read_tensor_f32_host(p + "gate_head.weight", err);
        hlc[(size_t) il].tb = read_tensor_f32_host(p + "gate_head.bias", err);
        if (R > 0) {
            hlc[(size_t) il].aw = read_tensor_f32_host(p + "adapter_gate.weight", err);
            hlc[(size_t) il].ab = read_tensor_f32_host(p + "adapter_gate.bias", err);
        }
        if (!err.empty()) return false;
    }

    auto upload_vec = [&](const std::vector<float>& v) -> const float* {
        void* d = alloc_dev(v.size() * 4, err);
        if (!d) return nullptr;
        if (core::device_copy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dory2: failed to upload conditioning vector";
            return nullptr;
        }
        return static_cast<const float*>(d);
    };

    seam_tables_.resize((size_t) (KMAX + 1));
    layer_tables_.resize((size_t) (KMAX + 1));

    for (int k = 1; k <= KMAX; ++k) {
        const double budget = (double) std::min(k, KMAX) / (double) KMAX;
        seam_tables_[(size_t) k].resize((size_t) k);
        layer_tables_[(size_t) k].resize((size_t) k);
        for (int t = 0; t < k; ++t) {
            const double progress = (double) (t + 1) / (double) k;
            auto e0 = sinusoidal_emb(progress, C);
            auto e1 = sinusoidal_emb(budget, C);
            std::vector<double> cat;
            cat.reserve((size_t) (2 * C));
            cat.insert(cat.end(), e0.begin(), e0.end());
            cat.insert(cat.end(), e1.begin(), e1.end());

            auto h1 = linear_f64_to_f32(up_w, up_b, cat, C, 2 * C);
            std::vector<double> h1s((size_t) C);
            for (int i = 0; i < C; ++i) {
                const double x = (double) h1[(size_t) i];
                h1s[(size_t) i] = x / (1.0 + std::exp(-x));
            }
            auto cf = linear_f64_to_f32(dn_w, dn_b, h1s, C, C);
            std::vector<double> cd(cf.begin(), cf.end());

            SeamCondVectors sv;
            auto es = linear_f64_to_f32(eg_w, eg_b, cd, H, C);
            for (float& x : es) x += 1.0f;
            auto eb = linear_f64_to_f32(eb_w, eb_b, cd, H, C);
            auto ex = linear_f64_to_f32(ex_w, ex_b, cd, H, C);
            const float prior = (t == 0) ? 1.0f : 0.0f;
            for (float& x : ex) x += prior;
            sv.entry_scale = upload_vec(es);
            sv.entry_beta = upload_vec(eb);
            sv.exit_gate = upload_vec(ex);
            if (g.input_mixing) {
                auto im = linear_f64_to_f32(im_w, im_b, cd, H, C);
                sv.input_mix = upload_vec(im);
            }
            if (!err.empty()) return false;
            seam_tables_[(size_t) k][(size_t) t] = sv;

            layer_tables_[(size_t) k][(size_t) t].resize((size_t) g.n_layers);
            for (int il = g.n_input; il < g.n_layers; ++il) {
                const auto& lc = hlc[(size_t) il];
                auto sc = linear_f64_to_f32(lc.gw, lc.gb, cd, H, C);
                for (float& x : sc) x += 1.0f;
                auto sh = linear_f64_to_f32(lc.bw, lc.bb, cd, H, C);
                auto gt = linear_f64_to_f32(lc.tw, lc.tb, cd, H, C);
                for (float& x : gt) x += 1.0f;
                LayerCondVectors lv;
                lv.scale = upload_vec(sc);
                lv.shift = upload_vec(sh);
                lv.gate = upload_vec(gt);
                if (R > 0) {
                    auto ag = linear_f64_to_f32(lc.aw, lc.ab, cd, R, C);
                    lv.adapter_gate = upload_vec(ag);
                }
                if (!err.empty()) return false;
                layer_tables_[(size_t) k][(size_t) t][(size_t) il] = lv;
            }
        }
    }
    return true;
}

const SeamCondVectors& Dory2Model::seam_cond(int num_loops, int step) const {
    const int k = std::clamp(num_loops, 1, pack_.geo.max_cond_loops);
    const int s = std::clamp(step, 0, k - 1);
    return seam_tables_[(size_t) k][(size_t) s];
}

const LayerCondVectors& Dory2Model::layer_cond(int num_loops, int step, int il) const {
    const int k = std::clamp(num_loops, 1, pack_.geo.max_cond_loops);
    const int s = std::clamp(step, 0, k - 1);
    return layer_tables_[(size_t) k][(size_t) s][(size_t) il];
}

model::Result Dory2Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                               std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (req.paths.empty() || !open_pack(req.paths[0], pack_, err)) {
        return {model::Status::Error, err.empty() ? "dory2: missing model path" : err};
    }
    device_ = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    const core::OnDevice on(device_);
    const Geometry& g = pack_.geo;
    ctx_ = req.max_context > 0 ? std::min<int64_t>(req.max_context, g.context_length) : 8192;
    loops_ = std::clamp(req.dory_loops > 0 ? req.dory_loops : g.default_loops, 1, 4);
    last_loop_kv_ = (req.dory_kv_mode != "per_loop");
    kv_ = (req.kv == "fp16") ? KvType::F16 : KvType::F8;
    spec_ = (loops_ >= 2 && req.spec >= 2) ? std::min(req.spec, kMaxWindow) : 0;

    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;

    const int file_idx = reads.file(pack_.file.path());

    // Embedding (BF16 on GPU — only 768 MiB for 4B!)
    const TensorRef* er = pack_.find("token_embd.weight");
    if (!er || er->type != kTypeBf16) return {model::Status::Error, "dory2: missing token_embd.weight"};
    void* ed = alloc_dev(er->bytes, err);
    if (!ed) return {model::Status::Error, err};
    reads.add({file_idx, er->offset, er->bytes, nullptr, -1, nullptr, ed, device_, core::Conv::Copy});
    embd_ = static_cast<const uint16_t*>(ed);

    output_norm_ = load_f32("output_norm.weight", g.n_embd, reads, file_idx, err);
    entry_norm_ = load_f32("loop_seam.entry_norm.weight", g.n_embd, reads, file_idx, err);
    state_alpha_ = load_f32("state_update.base_alpha_raw", g.n_embd, reads, file_idx, err);
    state_proj_bias_ = load_f32("state_update.proj.bias", g.n_embd, reads, file_idx, err);
    if (!err.empty()) return {model::Status::Error, err};

    if (!load_mat("output.weight", g.n_vocab, g.n_embd, head_, reads, file_idx, err,
                  pack_.find("output.weight") && pack_.find("output.weight")->type == kTypeF8))
        return {model::Status::Error, err};
    if (!load_mat("state_update.proj.weight", g.n_embd, g.n_embd, state_proj_, reads, file_idx, err))
        return {model::Status::Error, err};

    layers_.resize((size_t) g.n_layers);
    max_act_dim_ = (size_t) std::max({g.n_embd, g.n_ff, g.qd(), g.vd()});

    // Track wgemm split-K workspace across all matrix shapes used
    kernels::wgemm::plan_device(device_);
    ws_proto_ = {};
    auto track_ws = [&](const Mat& m) {
        kernels::wgemm::Call c;
        c.fmt = m.fmt;
        c.K = m.K;
        c.m[0].rows = m.rows;
        c.n = 1;
        size_t pf = 0, tk = 0;
        kernels::wgemm::workspace_need(c, pf, tk);
        ws_proto_.partial_floats = std::max(ws_proto_.partial_floats, pf);
        ws_proto_.tickets_n = std::max(ws_proto_.tickets_n, tk);
    };
    auto track_ws3 = [&](const Mat& m0, const Mat& m1, const Mat& m2) {
        kernels::wgemm::Call c;
        c.fmt = m0.fmt;
        c.K = m0.K;
        c.m[0].rows = m0.rows;
        c.m[1].rows = m1.rows;
        c.m[2].rows = m2.rows;
        c.n = 3;
        size_t pf = 0, tk = 0;
        kernels::wgemm::workspace_need(c, pf, tk);
        ws_proto_.partial_floats = std::max(ws_proto_.partial_floats, pf);
        ws_proto_.tickets_n = std::max(ws_proto_.tickets_n, tk);
    };
    track_ws(head_);
    track_ws(state_proj_);

    for (int il = 0; il < g.n_layers; ++il) {
        LayerWeights& lw = layers_[(size_t) il];
        lw.kind = g.kind(il);
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.norm = load_f32(p + "attn_norm.weight", g.n_embd, reads, file_idx, err);
        if (!lw.norm) return {model::Status::Error, err};

        if (il >= g.n_input && g.adapter_rank > 0) {
            if (!load_mat(p + "lc.down_proj.weight", g.adapter_rank, g.n_embd, lw.lc_down, reads, file_idx, err) ||
                !load_mat(p + "lc.up_proj.weight", g.n_embd, g.adapter_rank, lw.lc_up, reads, file_idx, err))
                return {model::Status::Error, err};
            track_ws(lw.lc_down);
            track_ws(lw.lc_up);
        }

        if (lw.kind == '-') {
            if (!load_mat(p + "ffn_up.weight", g.n_ff, g.n_embd, lw.ffn_up, reads, file_idx, err) ||
                !load_mat(p + "ffn_down.weight", g.n_embd, g.n_ff, lw.ffn_down, reads, file_idx, err))
                return {model::Status::Error, err};
            track_ws(lw.ffn_up);
            track_ws(lw.ffn_down);
        } else if (lw.kind == '*') {
            if (!load_mat(p + "attn_q.weight", g.qd(), g.n_embd, lw.attn_q, reads, file_idx, err) ||
                !load_mat(p + "attn_k.weight", g.kvd(), g.n_embd, lw.attn_k, reads, file_idx, err) ||
                !load_mat(p + "attn_v.weight", g.kvd(), g.n_embd, lw.attn_v, reads, file_idx, err) ||
                !load_mat(p + "attn_output.weight", g.n_embd, g.qd(), lw.attn_o, reads, file_idx, err))
                return {model::Status::Error, err};
            track_ws(lw.attn_q);
            track_ws(lw.attn_k);
            track_ws(lw.attn_o);
            track_ws3(lw.attn_q, lw.attn_k, lw.attn_v);
        } else {
            if (!load_mat(p + "gdp_v.weight", g.m * g.vd(), g.n_embd, lw.gdp_v, reads, file_idx, err) ||
                !load_mat(p + "gdp_k.weight", g.m * g.kd(), g.n_embd, lw.gdp_k, reads, file_idx, err) ||
                !load_mat(p + "gdp_q.weight", g.kd(), g.n_embd, lw.gdp_q, reads, file_idx, err) ||
                !load_mat(p + "gdp_z.weight", g.vd(), g.n_embd, lw.gdp_z, reads, file_idx, err) ||
                !load_mat(p + "ssm_out.weight", g.n_embd, g.vd(), lw.ssm_out, reads, file_idx, err) ||
                !load_mat(p + "ssm_ab.weight", (g.m + 1) * g.hv, g.n_embd, lw.ssm_ab, reads, file_idx, err))
                return {model::Status::Error, err};
            lw.ssm_a = load_f32(p + "ssm_a", g.hv, reads, file_idx, err);
            lw.dt_bias = load_f32(p + "ssm_dt.bias", g.hv, reads, file_idx, err);
            lw.conv_w = load_f32(p + "ssm_conv1d.weight", (int64_t) g.conv_k * g.conv_dim(), reads, file_idx, err);
            lw.ssm_norm = load_f32(p + "ssm_norm.weight", g.vd(), reads, file_idx, err);
            if (!err.empty()) return {model::Status::Error, err};
            track_ws(lw.gdp_v);
            track_ws(lw.gdp_k);
            track_ws(lw.gdp_q);
            track_ws(lw.gdp_z);
            track_ws(lw.ssm_out);
            track_ws(lw.ssm_ab);
            track_ws3(lw.gdp_v, lw.gdp_k, lw.gdp_q);
        }
    }

    if (!precompute_conditioning(err)) return {model::Status::Error, err};

    basalt::log::info("dory2", "planned %.2f GiB weights (quant=%s head=%s kv=%s loops=%d kv_mode=%s spec=%d ctx=%lld)",
                      (double) weight_bytes_ / (1024.0 * 1024.0 * 1024.0), g.quant.c_str(), g.head_quant.c_str(),
                      kv_ == KvType::F8 ? "fp8" : "fp16", loops_, last_loop_kv_ ? "last_loop" : "per_loop", spec_,
                      (long long) ctx_);
    return {};
}

model::Result Dory2Model::attach(const model::LoadRequest& req,
                                 std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const core::OnDevice on(device_);
    const int n_sessions = std::max(1, req.sessions);
    sessions.clear();
    for (int i = 0; i < n_sessions; ++i) {
        auto s = std::make_unique<Session>(*this);
        std::string err;
        if (!s->init(err)) return {model::Status::Error, err};
        sessions.push_back(std::move(s));
    }
    return {};
}

}  // namespace basalt::models::dory2
