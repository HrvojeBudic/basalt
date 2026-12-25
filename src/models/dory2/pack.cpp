// src/models/dory2/pack.cpp - reads Dory 2.0 metadata and tensor table from a .basalt file.
#include "models/dory2/pack.hpp"

namespace basalt::models::dory2 {

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const core::Json& meta = p.file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != kArch) {
        err = path + ": not a dory2 pack";
        return false;
    }
    const core::Json* kv = meta.get("gguf_kv");
    const core::Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }

    auto req_i = [&](const char* key, int& out) -> bool {
        const core::Json* j = kv->get(key);
        if (!j || !j->is_number()) {
            err = path + ": missing " + key;
            return false;
        }
        out = (int) j->i64();
        return true;
    };

    Geometry& g = p.geo;
    if (!req_i("dory2.block_count", g.n_layers) ||
        !req_i("dory2.input_layer_count", g.n_input) ||
        !req_i("dory2.recurrent_layer_count", g.n_recurrent) ||
        !req_i("dory2.output_layer_count", g.n_output) ||
        !req_i("dory2.embedding_length", g.n_embd) ||
        !req_i("dory2.feed_forward_length", g.n_ff) ||
        !req_i("dory2.attention.head_count", g.n_head) ||
        !req_i("dory2.attention.head_count_kv", g.n_kv) ||
        !req_i("dory2.attention.key_length", g.head_dim) ||
        !req_i("dory2.ssm.group_count", g.hk) ||
        !req_i("dory2.ssm.state_size", g.sk) ||
        !req_i("dory2.ssm.time_step_rank", g.hv) ||
        !req_i("dory2.ssm.value_head_dim", g.sv) ||
        !req_i("dory2.ssm.householder_count", g.m) ||
        !req_i("dory2.ssm.conv_kernel", g.conv_k) ||
        !req_i("dory2.loop_conditioning_hidden_size", g.cond_h) ||
        !req_i("dory2.loop_conditioning_max_loops", g.max_cond_loops)) {
        return false;
    }
    if (const core::Json* j = kv->get("dory2.loop_adapter_rank"); j && j->is_number()) g.adapter_rank = (int) j->i64();
    if (const core::Json* j = kv->get("dory2.default_loops"); j && j->is_number()) g.default_loops = (int) j->i64();
    if (const core::Json* j = kv->get("dory2.loop_input_mixing"); j && j->type == core::Json::Type::Bool) g.input_mixing = j->b;
    if (const core::Json* j = kv->get("dory2.attention.layer_norm_rms_epsilon"); j && j->is_number()) g.rms_eps = (float) j->num();
    if (const core::Json* j = kv->get("dory2.context_length"); j && j->is_number()) g.context_length = j->i64();
    if (const core::Json* j = kv->get("dory2.layer_pattern"); j && j->is_string()) g.pattern = j->s;
    if (const core::Json* j = kv->get("dory2.quant"); j && j->is_string()) g.quant = j->s;
    if (const core::Json* j = kv->get("dory2.head_quant"); j && j->is_string()) g.head_quant = j->s;
    if (const core::Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;

    if (g.n_layers <= 0 || g.n_input + g.n_recurrent + g.n_output != g.n_layers ||
        (int) g.pattern.size() != g.n_layers || g.pattern.find_first_not_of("M*-") != std::string::npos) {
        err = path + ": invalid dory2 layer layout";
        return false;
    }
    if (g.conv_k != 4 || g.m < 1 || g.m > 4 || g.sk != 64 || g.sv != 32 || g.hv % g.hk != 0) {
        err = path + ": unsupported dory2 GDP dimensions (expected conv_k=4, sk=64, sv=32, m<=4)";
        return false;
    }
    if (g.head_dim != 128 || g.n_head % g.n_kv != 0 || g.n_embd % 256 != 0 || g.n_vocab <= 0) {
        err = path + ": unsupported dory2 attention/model dimensions";
        return false;
    }

    const core::ModelFile::Section* sec = p.file.find("gguf");
    if (!sec) {
        err = path + ": missing gguf section";
        return false;
    }
    p.tensors.clear();
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->i64() : 0;
        if (const core::Json* sh = t.get("shape"))
            for (const core::Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? t.get("bytes")->u64() : 0;
        r.offset = sec->offset + (t.get("offset") ? t.get("offset")->u64() : 0);
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace basalt::models::dory2
