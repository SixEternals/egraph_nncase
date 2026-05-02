#include "egraph_nncase/ir/shape_inference.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <sstream>

namespace {

using enn::DTypeKind;
using enn::OpKind;
using enn::ir::LogicalTensor;
using enn::ir::ShapeInferenceRequest;
using enn::ir::ShapeInferenceResult;

bool IsKnownShape(const LogicalTensor& tensor) {
    return !tensor.shape.empty();
}

bool IsKnownDType(const LogicalTensor& tensor) {
    return tensor.dtype != DTypeKind::Unknown;
}

bool HasInvalidDimension(const std::vector<std::int64_t>& shape) {
    return std::any_of(shape.begin(), shape.end(), [](const std::int64_t dim) { return dim <= 0; });
}

std::string ShapeToString(const std::vector<std::int64_t>& shape) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

std::optional<std::size_t> TryNumElements(const std::vector<std::int64_t>& shape) {
    if (shape.empty() || HasInvalidDimension(shape)) {
        return std::nullopt;
    }
    std::size_t total = 1;
    for (const std::int64_t dim : shape) {
        const auto as_size_t = static_cast<std::size_t>(dim);
        if (total > std::numeric_limits<std::size_t>::max() / as_size_t) {
            return std::nullopt;
        }
        total *= as_size_t;
    }
    return total;
}

void Fail(ShapeInferenceResult* result, std::string message) {
    result->diagnostics.push_back(std::move(message));
    result->success = false;
}

bool RequireInputCount(const ShapeInferenceRequest& request, const std::size_t expected, ShapeInferenceResult* result) {
    if (request.input_tensors.size() == expected) {
        return true;
    }
    Fail(result,
         enn::ToString(request.op) + " shape inference expects " + std::to_string(expected) + " input tensors, got " +
             std::to_string(request.input_tensors.size()));
    return false;
}

void ValidatePartitionAttrs(const char* op_name,
                            const int axis,
                            const int parts,
                            const std::vector<std::int64_t>& shape,
                            ShapeInferenceResult* result) {
    if (axis < 0) {
        Fail(result, std::string(op_name) + " requires non-negative axis when partition metadata is present");
    }
    if (parts <= 0) {
        Fail(result, std::string(op_name) + " requires parts > 0 when partition metadata is present");
    }
    if (!result->success) {
        return;
    }
    if (shape.empty()) {
        return;
    }
    if (axis >= static_cast<int>(shape.size())) {
        Fail(result, std::string(op_name) + " axis out of range for input rank");
    }
}

void InferConsistentBinaryDType(const LogicalTensor& lhs,
                                const LogicalTensor& rhs,
                                const char* op_name,
                                ShapeInferenceResult* result) {
    if (IsKnownDType(lhs) && IsKnownDType(rhs) && lhs.dtype != rhs.dtype) {
        Fail(result, std::string(op_name) + " requires equal input dtypes");
        return;
    }
    if (IsKnownDType(lhs) && (!IsKnownDType(rhs) || lhs.dtype == rhs.dtype)) {
        result->output.dtype = lhs.dtype;
    } else if (IsKnownDType(rhs)) {
        result->output.dtype = rhs.dtype;
    }
}

ShapeInferenceResult InferImpl(const ShapeInferenceRequest& request) {
    ShapeInferenceResult result;
    result.success = true;

    switch (request.op) {
    case OpKind::Input:
        return result;
    case OpKind::MatMul: {
        if (!RequireInputCount(request, 2, &result)) {
            return result;
        }
        const auto& lhs = request.input_tensors[0];
        const auto& rhs = request.input_tensors[1];
        InferConsistentBinaryDType(lhs, rhs, "MatMul", &result);
        if (IsKnownShape(lhs) && lhs.shape.size() != 2) {
            Fail(&result, "MatMul lhs must be rank-2");
        }
        if (IsKnownShape(rhs) && rhs.shape.size() != 2) {
            Fail(&result, "MatMul rhs must be rank-2");
        }
        if (IsKnownShape(lhs) && IsKnownShape(rhs) && lhs.shape.size() == 2 && rhs.shape.size() == 2) {
            if (lhs.shape[1] != rhs.shape[0]) {
                Fail(&result,
                     "MatMul K mismatch: lhs[1]=" + std::to_string(lhs.shape[1]) +
                         ", rhs[0]=" + std::to_string(rhs.shape[0]));
            } else {
                result.output.shape = {lhs.shape[0], rhs.shape[1]};
            }
        }
        return result;
    }
    case OpKind::Add: {
        if (!RequireInputCount(request, 2, &result)) {
            return result;
        }
        const auto& lhs = request.input_tensors[0];
        const auto& rhs = request.input_tensors[1];
        InferConsistentBinaryDType(lhs, rhs, "Add", &result);
        if (IsKnownShape(lhs) && IsKnownShape(rhs)) {
            if (lhs.shape != rhs.shape) {
                Fail(&result,
                     "Add requires equal input shapes, lhs=" + ShapeToString(lhs.shape) +
                         ", rhs=" + ShapeToString(rhs.shape));
            } else {
                result.output.shape = lhs.shape;
            }
        }
        return result;
    }
    case OpKind::Exp:
    case OpKind::Reshard:
        if (!RequireInputCount(request, 1, &result)) {
            return result;
        }
        result.output = request.input_tensors[0];
        return result;
    case OpKind::Pack: {
        if (request.input_tensors.empty()) {
            Fail(&result, "Pack shape inference expects at least 1 input tensor");
            return result;
        }
        result.output = request.input_tensors.front();
        if (request.input_tensors.size() > 1) {
            if (request.pack_axis < 0) {
                Fail(&result, "Pack with multiple inputs requires non-negative pack_axis");
                return result;
            }
            if (request.pack_parts > 0 && request.pack_parts != static_cast<int>(request.input_tensors.size())) {
                Fail(&result, "Pack pack_parts must match input count when present");
                return result;
            }
            if (result.output.shape.empty()) {
                return result;
            }
            if (request.pack_axis >= static_cast<int>(result.output.shape.size())) {
                Fail(&result, "Pack axis out of range for input rank");
                return result;
            }
            const auto axis = static_cast<std::size_t>(request.pack_axis);
            result.output.shape[axis] = 0;
            for (const auto& input : request.input_tensors) {
                if (IsKnownDType(result.output) && IsKnownDType(input) && result.output.dtype != input.dtype) {
                    Fail(&result, "Pack requires equal input dtypes");
                    return result;
                }
                if (!IsKnownShape(input)) {
                    continue;
                }
                if (input.shape.size() != request.input_tensors.front().shape.size()) {
                    Fail(&result, "Pack requires equal input ranks");
                    return result;
                }
                for (std::size_t dim = 0; dim < input.shape.size(); ++dim) {
                    if (dim == axis) {
                        continue;
                    }
                    if (input.shape[dim] != request.input_tensors.front().shape[dim]) {
                        Fail(&result, "Pack requires non-concat dimensions to match");
                        return result;
                    }
                }
                result.output.shape[axis] += input.shape[axis];
            }
        }
        if (request.pack_axis >= 0 || request.pack_parts > 0) {
            ValidatePartitionAttrs("Pack", request.pack_axis, request.pack_parts, result.output.shape, &result);
        }
        return result;
    }
    case OpKind::Unpack:
        if (!RequireInputCount(request, 1, &result)) {
            return result;
        }
        result.output = request.input_tensors[0];
        if (request.unpack_axis >= 0 || request.unpack_parts > 0 || request.unpack_index != 0) {
            ValidatePartitionAttrs("Unpack", request.unpack_axis, request.unpack_parts, result.output.shape, &result);
            if (request.unpack_index < 0) {
                Fail(&result, "Unpack requires non-negative unpack_index");
            }
            if (request.unpack_parts > 0 && request.unpack_index >= request.unpack_parts) {
                Fail(&result, "Unpack requires unpack_index < unpack_parts");
            }
            if (result.success && IsKnownShape(result.output)) {
                const auto axis = static_cast<std::size_t>(request.unpack_axis);
                const auto axis_dim = result.output.shape[axis];
                const auto begin = (axis_dim * static_cast<std::int64_t>(request.unpack_index)) /
                                   static_cast<std::int64_t>(request.unpack_parts);
                const auto end = (axis_dim * static_cast<std::int64_t>(request.unpack_index + 1)) /
                                 static_cast<std::int64_t>(request.unpack_parts);
                result.output.shape[axis] = end - begin;
            }
        }
        return result;
    case OpKind::Transpose: {
        if (!RequireInputCount(request, 1, &result)) {
            return result;
        }
        const auto& input = request.input_tensors[0];
        result.output.dtype = input.dtype;
        if (IsKnownShape(input)) {
            if (input.shape.size() != 2) {
                Fail(&result, "Transpose currently expects rank-2 input");
            } else {
                result.output.shape = {input.shape[1], input.shape[0]};
            }
        }
        return result;
    }
    case OpKind::Reshape: {
        if (!RequireInputCount(request, 1, &result)) {
            return result;
        }
        const auto& input = request.input_tensors[0];
        result.output.dtype = input.dtype;
        result.output.shape = request.target_shape;
        if (request.target_shape.empty()) {
            Fail(&result, "Reshape requires non-empty target_shape");
            return result;
        }
        if (HasInvalidDimension(request.target_shape)) {
            Fail(&result, "Reshape target_shape contains non-positive dimension");
            return result;
        }
        const auto input_elements = TryNumElements(input.shape);
        const auto output_elements = TryNumElements(request.target_shape);
        if (input_elements && output_elements && *input_elements != *output_elements) {
            Fail(&result,
                 "Reshape must preserve element count, input=" + std::to_string(*input_elements) +
                     ", target=" + std::to_string(*output_elements));
        }
        return result;
    }
    case OpKind::Shard: {
        if (!RequireInputCount(request, 1, &result)) {
            return result;
        }
        const auto& input = request.input_tensors[0];
        result.output = input;
        if (request.shard_parts <= 0) {
            Fail(&result, "Shard requires shard_parts > 0");
        }
        if (request.shard_axis < 0) {
            Fail(&result, "Shard requires non-negative shard_axis");
        }
        if (request.shard_id < -1) {
            Fail(&result, "Shard requires shard_id >= 0 when present");
        }
        if (request.shard_id >= 0 && request.shard_parts > 0 && request.shard_id >= request.shard_parts) {
            Fail(&result, "Shard requires shard_id < shard_parts");
        }
        if (!result.success) {
            return result;
        }
        if (IsKnownShape(input)) {
            if (request.shard_axis >= static_cast<int>(input.shape.size())) {
                Fail(&result, "Shard axis out of range for input rank");
                return result;
            }
            if (input.shape[static_cast<std::size_t>(request.shard_axis)] <= 0) {
                Fail(&result, "Shard input dimension on shard_axis must be positive");
                return result;
            }
            const auto axis = static_cast<std::size_t>(request.shard_axis);
            const auto parts = static_cast<std::int64_t>(request.shard_parts);
            if (request.shard_id < 0) {
                result.output.shape[axis] = (input.shape[axis] + parts - 1) / parts;
                return result;
            }
            const auto shard_id = static_cast<std::int64_t>(request.shard_id);
            const auto begin = (input.shape[axis] * shard_id) / parts;
            const auto end = (input.shape[axis] * (shard_id + 1)) / parts;
            result.output.shape[axis] = end - begin;
        }
        return result;
    }
    }

    Fail(&result, "unsupported op for shape inference");
    return result;
}

} // namespace

namespace enn::ir {

ShapeInferenceResult ShapeInference::Infer(const ShapeInferenceRequest& request) const {
    return InferImpl(request);
}

ShapeInferenceResult InferOutputTensor(const ShapeInferenceRequest& request) {
    return ShapeInference().Infer(request);
}

} // namespace enn::ir
