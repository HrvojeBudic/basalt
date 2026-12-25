// src/models/dory2/meta.hpp - Dory 2.0 metadata validation and geometry.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::dory2 {

inline constexpr const char* kArch = "dory2";
inline constexpr int kTypeF32 = 0;
inline constexpr int kTypeBf16 = 30;
inline constexpr int kTypeF8 = 44;
inline constexpr int kTypeNvfp4Planes = 45;

struct Geometry {
    int n_layers = 0;
    int n_input = 0;
    int n_recurrent = 0;
    int n_output = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int hk = 0;
    int sk = 0;
    int hv = 0;
    int sv = 0;
    int m = 0;
    int conv_k = 0;
    int cond_h = 0;
    int max_cond_loops = 4;
    int adapter_rank = 0;
    int default_loops = 2;
    bool input_mixing = true;
    float rms_eps = 1e-5f;
    int64_t context_length = 262144;
    std::string pattern;     // length n_layers: 'M' linear_attention, '*' full_attention, '-' mlp
    std::string quant = "fp8";
    std::string head_quant = "fp8";

    int kd() const { return hk * sk; }
    int vd() const { return hv * sv; }
    int conv_dim() const { return m * vd() + (m + 1) * kd(); }
    int qd() const { return n_head * head_dim; }
    int kvd() const { return n_kv * head_dim; }
    size_t ssm_floats_per_layer() const { return (size_t) hv * sv * sk; }
    size_t conv_floats_per_layer() const { return (size_t) (conv_k - 1) * conv_dim(); }
    bool is_recurrent_layer(int il) const { return il >= n_input && il < n_input + n_recurrent; }
    bool is_conditioned(int il) const { return il >= n_input; }
    char kind(int il) const { return (il >= 0 && il < (int) pattern.size()) ? pattern[(size_t) il] : '?'; }

    int count_kind(char ch) const {
        int c = 0;
        for (char k : pattern)
            if (k == ch) ++c;
        return c;
    }
    int count_recurrent_attn() const {
        int c = 0;
        for (int i = n_input; i < n_input + n_recurrent; ++i)
            if (kind(i) == '*') ++c;
        return c;
    }
};

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', expected 'dory2'";
    for (const char* k : {"dory2.block_count", "dory2.embedding_length", "dory2.feed_forward_length",
                          "dory2.attention.head_count", "dory2.attention.head_count_kv", "dory2.attention.key_length",
                          "dory2.ssm.state_size", "dory2.ssm.group_count", "dory2.ssm.time_step_rank",
                          "dory2.ssm.value_head_dim", "dory2.ssm.conv_kernel", "dory2.ssm.householder_count",
                          "dory2.input_layer_count", "dory2.recurrent_layer_count", "dory2.output_layer_count",
                          "dory2.loop_conditioning_hidden_size", "dory2.loop_conditioning_max_loops"}) {
        const MetaValue* v = g.get(k);
        if (!v || v->u == 0) return std::string("missing or zero ") + k;
    }
    if (!g.get("dory2.layer_pattern")) return "missing dory2.layer_pattern";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    if (const MetaValue* v = g.get("dory2.block_count")) d.n_layers = (int64_t) v->u;
    if (const MetaValue* v = g.get("dory2.embedding_length")) d.n_embd = (int64_t) v->u;
    if (const MetaValue* v = g.get("dory2.context_length")) d.context_length = (int64_t) v->u;
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::dory2
