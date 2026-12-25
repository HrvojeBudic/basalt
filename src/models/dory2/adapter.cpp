// src/models/dory2/adapter.cpp - registers the Dory 2.0 looped hybrid architecture with Basalt.
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/dory2/meta.hpp"
#include "models/dory2/model.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <memory>

namespace basalt::models::dory2 {
namespace {

void pretok_dory2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Dory2Model>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { dory2::plan_memory(ask, out); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"dory2", pretok_dory2}; }
    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        return f;
    }

    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}}; }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? std::min(o.spec, kMaxWindow) : 0;
        // On single-user dense/laptop GPUs, 1-loop drafts still read all 52 layers (memory-bound),
        // so plain CUDA-graphed decode (--spec 0) is faster by default; --spec 2..16 enables loop_draft.
        return 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.kv.empty()) o.kv = "fp16";
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt dory2")) return code;
        if (o.dory_loops < 1 || o.dory_loops > 4) {
            basalt::log::error("basalt dory2", "--dory-loops %d: must be 1, 2, 3, or 4", o.dory_loops);
            return 2;
        }
        if (o.dory_kv_mode != "last_loop" && o.dory_kv_mode != "per_loop") {
            basalt::log::error("basalt dory2", "--dory-kv-mode %s: last_loop or per_loop", o.dory_kv_mode.c_str());
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > kMaxWindow)) {
            basalt::log::error("basalt dory2", "--spec %d: 0 (off) to %d", o.spec, kMaxWindow);
            return 2;
        }
        if (!o.spec_given) o.spec = 0;
        if (o.spec >= 2 && o.dory_loops < 2) {
            basalt::log::warn("basalt dory2", "--spec %d off: loop_draft needs --dory-loops >= 2", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::dory2
