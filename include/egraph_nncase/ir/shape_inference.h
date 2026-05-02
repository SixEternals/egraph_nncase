#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "egraph_nncase/ir/logical_ir.h"

namespace enn::ir {

struct ShapeInferenceRequest {
    OpKind op = OpKind::Input;
    std::vector<LogicalTensor> input_tensors;
    std::vector<std::int64_t> target_shape;
    int shard_axis = -1;
    int shard_parts = 0;
    int shard_id = -1;
    int pack_axis = -1;
    int pack_parts = 0;
    int unpack_axis = -1;
    int unpack_parts = 0;
    int unpack_index = 0;
    bool is_dynamic = false;
};

struct ShapeInferenceResult {
    bool success = false;
    LogicalTensor output;
    std::vector<std::string> diagnostics;
};

class ShapeInference {
public:
    ShapeInferenceResult Infer(const ShapeInferenceRequest& request) const;
};

ShapeInferenceResult InferOutputTensor(const ShapeInferenceRequest& request);

} // namespace enn::ir
