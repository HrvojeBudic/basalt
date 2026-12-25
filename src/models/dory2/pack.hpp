// src/models/dory2/pack.hpp - Dory 2.0 .basalt pack reader.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/dory2/meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t bytes = 0;
    uint64_t offset = 0;   // absolute byte offset inside the pack file
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::dory2
