#include "egraph_nncase/ir/ir_validator.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <sstream>

#include "egraph_nncase/ir/shape_inference.h"

namespace {

using enn::DTypeKind;
using enn::LayoutKind;
using enn::OpKind;
using enn::ir::IRValidationResult;
using enn::ir::LogicalTensor;
using enn::ir::ValidationIssue;

void PushIssue(std::vector<ValidationIssue>& issues, const int node_id, std::string check, std::string message) {
    ValidationIssue issue;
    issue.node_id = node_id;
    issue.check = std::move(check);
    issue.message = std::move(message);
    issues.push_back(std::move(issue));
}

bool IsKnownShape(const LogicalTensor& tensor) {
    return !tensor.shape.empty();
}

bool IsKnownDType(const LogicalTensor& tensor) {
    return tensor.dtype != DTypeKind::Unknown;
}

bool HasInvalidDimension(const LogicalTensor& tensor) {
    return std::any_of(tensor.shape.begin(), tensor.shape.end(), [](const std::int64_t dim) { return dim <= 0; });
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

bool IsFullyKnownTensor(const LogicalTensor& tensor) {
    return IsKnownShape(tensor) && IsKnownDType(tensor) && !HasInvalidDimension(tensor);
}

std::optional<std::size_t> TryNumElements(const LogicalTensor& tensor) {
    if (!IsKnownShape(tensor) || HasInvalidDimension(tensor)) {
        return std::nullopt;
    }
    std::size_t total = 1;
    for (const std::int64_t dim : tensor.shape) {
        const auto as_size_t = static_cast<std::size_t>(dim);
        if (total > std::numeric_limits<std::size_t>::max() / as_size_t) {
            return std::nullopt;
        }
        total *= as_size_t;
    }
    return total;
}

std::optional<std::size_t> TryTensorBytes(const LogicalTensor& tensor) {
    if (!IsFullyKnownTensor(tensor)) {
        return std::nullopt;
    }
    const auto elem_count = TryNumElements(tensor);
    if (!elem_count.has_value()) {
        return std::nullopt;
    }
    const std::size_t byte_width = enn::ByteWidth(tensor.dtype);
    if (byte_width == 0) {
        return std::nullopt;
    }
    if (elem_count.value() > std::numeric_limits<std::size_t>::max() / byte_width) {
        return std::nullopt;
    }
    return elem_count.value() * byte_width;
}

bool HasMismatchedKnownShape(const LogicalTensor& lhs, const LogicalTensor& rhs) {
    return IsKnownShape(lhs) && IsKnownShape(rhs) && lhs.shape != rhs.shape;
}

bool HasMismatchedKnownDType(const LogicalTensor& lhs, const LogicalTensor& rhs) {
    return IsKnownDType(lhs) && IsKnownDType(rhs) && lhs.dtype != rhs.dtype;
}

bool IsUnaryOp(const OpKind op) {
    switch (op) {
    case OpKind::Input:
    case OpKind::Add:
    case OpKind::MatMul:
        return false;
    case OpKind::Exp:
    case OpKind::Transpose:
    case OpKind::Reshape:
    case OpKind::Shard:
    case OpKind::Reshard:
    case OpKind::Pack:
    case OpKind::Unpack:
        return true;
    }
    return false;
}

std::vector<LogicalTensor> GatherProducerTensors(const enn::ir::LogicalGraph& graph,
                                                 const std::vector<int>& inputs) {
    std::vector<LogicalTensor> tensors;
    tensors.reserve(inputs.size());
    for (const int input_id : inputs) {
        if (graph.IsValidNodeId(input_id)) {
            tensors.push_back(graph.node(input_id).output_tensor);
        }
    }
    return tensors;
}

} // namespace

namespace enn::ir {

std::string IRValidationResult::Summary() const {
    std::ostringstream os;
    os << "IRValidationResult(success=" << (success ? "true" : "false") << ", errors=" << errors.size()
       << ", warnings=" << warnings.size() << ")";
    return os.str();
}

IRValidationResult IRValidator::Validate(const LogicalGraph& graph, const IRValidatorOptions& options) const {
    IRValidationResult result;
    const bool shape_ok = CheckShapeConsistency(graph, options, result);
    const bool sbp_ok = CheckSBPValidity(graph, result);
    const bool memory_ok = CheckMemoryFeasibility(graph, options, result);
    result.success = shape_ok && sbp_ok && memory_ok && result.errors.empty();
    return result;
}

bool IRValidator::CheckShapeConsistency(const LogicalGraph& graph,
                                        const IRValidatorOptions& options,
                                        IRValidationResult& result) const {
    bool ok = true;
    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        const auto& node = graph.node(node_id);
        if (options.require_known_shape && !IsKnownShape(node.output_tensor)) {
            PushIssue(result.errors, node_id, "shape", "output shape is required but missing");
            ok = false;
        }
        if (options.require_known_dtype && !IsKnownDType(node.output_tensor)) {
            PushIssue(result.errors, node_id, "dtype", "output dtype is required but missing");
            ok = false;
        }
        if (options.require_input_tensors_for_non_input && node.op != OpKind::Input && node.input_tensors.empty()) {
            PushIssue(result.errors, node_id, "shape", "input_tensors are required for non-input node");
            ok = false;
        }
        if (HasInvalidDimension(node.output_tensor)) {
            PushIssue(result.errors, node_id, "shape", "output tensor contains non-positive dimension");
            ok = false;
        }
        if (!node.input_tensors.empty() && node.input_tensors.size() != node.inputs.size()) {
            PushIssue(result.errors,
                      node_id,
                      "shape",
                      "input_tensors size (" + std::to_string(node.input_tensors.size()) +
                          ") mismatches input edge count (" + std::to_string(node.inputs.size()) + ")");
            ok = false;
            continue;
        }

        for (std::size_t i = 0; i < node.inputs.size(); ++i) {
            const int producer_id = node.inputs[i];
            if (!graph.IsValidNodeId(producer_id)) {
                PushIssue(result.errors, node_id, "shape", "invalid producer node id: " + std::to_string(producer_id));
                ok = false;
                continue;
            }
            const auto& producer = graph.node(producer_id);
            if (!node.input_tensors.empty()) {
                const auto& declared_input = node.input_tensors[i];
                if (HasMismatchedKnownShape(producer.output_tensor, declared_input)) {
                    PushIssue(result.errors,
                              node_id,
                              "shape",
                              "input[" + std::to_string(i) + "] shape mismatch, producer=" +
                                  ShapeToString(producer.output_tensor.shape) +
                                  ", consumer=" + ShapeToString(declared_input.shape));
                    ok = false;
                }
                if (HasMismatchedKnownDType(producer.output_tensor, declared_input)) {
                    PushIssue(result.errors,
                              node_id,
                              "dtype",
                              "input[" + std::to_string(i) + "] dtype mismatch, producer=" +
                                  ToString(producer.output_tensor.dtype) + ", consumer=" +
                                  ToString(declared_input.dtype));
                    ok = false;
                }
            }
        }

        if (node.op != OpKind::Input) {
            ShapeInferenceRequest inference_request;
            inference_request.op = node.op;
            inference_request.input_tensors = GatherProducerTensors(graph, node.inputs);
            inference_request.target_shape = node.target_shape;
            inference_request.shard_axis = node.shard_axis;
            inference_request.shard_parts = node.shard_parts;
            inference_request.shard_id = node.shard_id;
            inference_request.pack_axis = node.pack_axis;
            inference_request.pack_parts = node.pack_parts;
            inference_request.unpack_axis = node.unpack_axis;
            inference_request.unpack_parts = node.unpack_parts;
            inference_request.unpack_index = node.unpack_index;
            const auto inferred = InferOutputTensor(inference_request);
            if (!inferred.success) {
                for (const auto& diagnostic : inferred.diagnostics) {
                    PushIssue(result.errors, node_id, "shape", "shape inference failed: " + diagnostic);
                }
                ok = false;
            } else {
                if (HasMismatchedKnownShape(inferred.output, node.output_tensor)) {
                    PushIssue(result.errors,
                              node_id,
                              "shape",
                              "output shape mismatch inferred shape, inferred=" +
                                  ShapeToString(inferred.output.shape) +
                                  ", output=" + ShapeToString(node.output_tensor.shape));
                    ok = false;
                }
                if (HasMismatchedKnownDType(inferred.output, node.output_tensor)) {
                    PushIssue(result.errors,
                              node_id,
                              "dtype",
                              "output dtype mismatch inferred dtype, inferred=" +
                                  ToString(inferred.output.dtype) + ", output=" +
                                  ToString(node.output_tensor.dtype));
                    ok = false;
                }
            }
        }

        switch (node.op) {
        case OpKind::Input:
            if (!node.inputs.empty()) {
                PushIssue(result.errors, node_id, "shape", "Input node must not have inputs");
                ok = false;
            }
            break;
        case OpKind::MatMul: {
            if (node.inputs.size() != 2) {
                PushIssue(result.errors, node_id, "shape", "MatMul requires exactly 2 inputs");
                ok = false;
                break;
            }
            const auto& lhs = graph.node(node.inputs[0]).output_tensor;
            const auto& rhs = graph.node(node.inputs[1]).output_tensor;
            if (IsKnownShape(lhs) && lhs.shape.size() != 2) {
                PushIssue(result.errors, node_id, "shape", "MatMul lhs must be rank-2");
                ok = false;
            }
            if (IsKnownShape(rhs) && rhs.shape.size() != 2) {
                PushIssue(result.errors, node_id, "shape", "MatMul rhs must be rank-2");
                ok = false;
            }
            if (IsKnownShape(lhs) && IsKnownShape(rhs) && lhs.shape.size() == 2 && rhs.shape.size() == 2 &&
                lhs.shape[1] != rhs.shape[0]) {
                PushIssue(result.errors,
                          node_id,
                          "shape",
                          "MatMul K mismatch: lhs[1]=" + std::to_string(lhs.shape[1]) +
                              ", rhs[0]=" + std::to_string(rhs.shape[0]));
                ok = false;
            }
            if (IsKnownShape(node.output_tensor) && node.output_tensor.shape.size() != 2) {
                PushIssue(result.errors, node_id, "shape", "MatMul output must be rank-2");
                ok = false;
            }
            if (IsKnownShape(lhs) && IsKnownShape(rhs) && IsKnownShape(node.output_tensor) && lhs.shape.size() == 2 &&
                rhs.shape.size() == 2 && node.output_tensor.shape.size() == 2 &&
                (node.output_tensor.shape[0] != lhs.shape[0] || node.output_tensor.shape[1] != rhs.shape[1])) {
                PushIssue(result.errors,
                          node_id,
                          "shape",
                          "MatMul output shape mismatch, expect [" + std::to_string(lhs.shape[0]) + "," +
                              std::to_string(rhs.shape[1]) + "], got " + ShapeToString(node.output_tensor.shape));
                ok = false;
            }
            if (HasMismatchedKnownDType(lhs, rhs) || HasMismatchedKnownDType(lhs, node.output_tensor)) {
                PushIssue(result.errors, node_id, "dtype", "MatMul requires consistent lhs/rhs/output dtype");
                ok = false;
            }
            break;
        }
        case OpKind::Add: {
            if (node.inputs.size() != 2) {
                PushIssue(result.errors, node_id, "shape", "Add requires exactly 2 inputs");
                ok = false;
                break;
            }
            const auto& lhs = graph.node(node.inputs[0]).output_tensor;
            const auto& rhs = graph.node(node.inputs[1]).output_tensor;
            if (HasMismatchedKnownShape(lhs, rhs)) {
                PushIssue(result.errors, node_id, "shape", "Add requires equal input shapes");
                ok = false;
            }
            if (IsKnownShape(lhs) && IsKnownShape(node.output_tensor) && lhs.shape != node.output_tensor.shape) {
                PushIssue(result.errors, node_id, "shape", "Add output shape must match input shape");
                ok = false;
            }
            if (HasMismatchedKnownDType(lhs, rhs) || HasMismatchedKnownDType(lhs, node.output_tensor)) {
                PushIssue(result.errors, node_id, "dtype", "Add requires consistent input/output dtype");
                ok = false;
            }
            break;
        }
        case OpKind::Exp:
        case OpKind::Pack:
        case OpKind::Unpack:
        case OpKind::Reshard:
        case OpKind::Transpose:
        case OpKind::Reshape:
        case OpKind::Shard: {
            if (node.op == OpKind::Pack) {
                if (node.inputs.empty()) {
                    PushIssue(result.errors, node_id, "shape", "Pack requires at least 1 input");
                    ok = false;
                    break;
                }
                const auto& input = graph.node(node.inputs[0]).output_tensor;
                if (node.inputs.size() == 1 && node.pack_axis < 0 && node.pack_parts <= 0) {
                    if (HasMismatchedKnownShape(input, node.output_tensor)) {
                        PushIssue(result.errors, node_id, "shape", "Pack must preserve shape without partition metadata");
                        ok = false;
                    }
                    if (HasMismatchedKnownDType(input, node.output_tensor)) {
                        PushIssue(result.errors, node_id, "dtype", "Pack must preserve dtype");
                        ok = false;
                    }
                }
                if (node.pack_axis >= 0 || node.pack_parts > 0 || node.inputs.size() > 1) {
                    if (node.pack_parts > 0 && node.pack_parts != static_cast<int>(node.inputs.size())) {
                        PushIssue(result.errors, node_id, "shape", "Pack pack_parts must match input count when present");
                        ok = false;
                    }
                    if (node.pack_axis < 0) {
                        PushIssue(result.errors, node_id, "shape", "Pack requires non-negative pack_axis for concat");
                        ok = false;
                    }
                    if (IsKnownShape(input) && node.pack_axis >= static_cast<int>(input.shape.size())) {
                        PushIssue(result.errors, node_id, "shape", "Pack axis out of range for input rank");
                        ok = false;
                    }
                }
                break;
            }
            if (node.inputs.size() != 1) {
                PushIssue(result.errors, node_id, "shape", ToString(node.op) + " requires exactly 1 input");
                ok = false;
                break;
            }
            const auto& input = graph.node(node.inputs[0]).output_tensor;
            const bool unpack_has_partition = node.op == OpKind::Unpack &&
                                              (node.unpack_axis >= 0 || node.unpack_parts > 0 || node.unpack_index != 0);
            if (node.op == OpKind::Exp || (node.op == OpKind::Unpack && !unpack_has_partition)) {
                if (HasMismatchedKnownShape(input, node.output_tensor)) {
                    PushIssue(result.errors, node_id, "shape", ToString(node.op) + " must preserve shape");
                    ok = false;
                }
                if (HasMismatchedKnownDType(input, node.output_tensor)) {
                    PushIssue(result.errors, node_id, "dtype", ToString(node.op) + " must preserve dtype");
                    ok = false;
                }
                if (node.op == OpKind::Unpack &&
                    (node.unpack_axis >= 0 || node.unpack_parts > 0 || node.unpack_index != 0)) {
                    if (node.unpack_parts <= 0) {
                        PushIssue(result.errors, node_id, "shape", "Unpack requires unpack_parts > 0 when unpack_axis is set");
                        ok = false;
                    }
                    if (node.unpack_axis < 0) {
                        PushIssue(result.errors, node_id, "shape", "Unpack requires non-negative unpack_axis when unpack_parts is set");
                        ok = false;
                    }
                    if (node.unpack_index < 0 || (node.unpack_parts > 0 && node.unpack_index >= node.unpack_parts)) {
                        PushIssue(result.errors, node_id, "shape", "Unpack requires 0 <= unpack_index < unpack_parts");
                        ok = false;
                    }
                    if (IsKnownShape(input) && node.unpack_axis >= static_cast<int>(input.shape.size())) {
                        PushIssue(result.errors, node_id, "shape", "Unpack axis out of range for input rank");
                        ok = false;
                    }
                }
            } else if (node.op == OpKind::Transpose) {
                if (IsKnownShape(input) && input.shape.size() != 2) {
                    PushIssue(result.errors, node_id, "shape", "Transpose currently expects rank-2 input");
                    ok = false;
                }
                if (IsKnownShape(input) && IsKnownShape(node.output_tensor) && input.shape.size() == 2 &&
                    (node.output_tensor.shape.size() != 2 || node.output_tensor.shape[0] != input.shape[1] ||
                     node.output_tensor.shape[1] != input.shape[0])) {
                    PushIssue(result.errors, node_id, "shape", "Transpose output shape must be swapped input shape");
                    ok = false;
                }
            } else if (node.op == OpKind::Reshape) {
                if (node.target_shape.empty()) {
                    PushIssue(result.errors, node_id, "shape", "Reshape requires non-empty target_shape");
                    ok = false;
                }
                if (IsKnownShape(node.output_tensor) && node.output_tensor.shape != node.target_shape) {
                    PushIssue(result.errors,
                              node_id,
                              "shape",
                              "Reshape output shape mismatch target_shape, output=" +
                                  ShapeToString(node.output_tensor.shape) +
                                  ", target=" + ShapeToString(node.target_shape));
                    ok = false;
                }
                LogicalTensor target_tensor;
                target_tensor.shape = node.target_shape;
                target_tensor.dtype = input.dtype;
                const auto input_elem = TryNumElements(input);
                const auto target_elem = TryNumElements(target_tensor);
                if (input_elem.has_value() && target_elem.has_value() && input_elem.value() != target_elem.value()) {
                    PushIssue(result.errors,
                              node_id,
                              "shape",
                              "Reshape must preserve element count, input=" + std::to_string(*input_elem) +
                                  ", target=" + std::to_string(*target_elem));
                    ok = false;
                }
            } else if (node.op == OpKind::Shard) {
                if (node.shard_parts <= 0) {
                    PushIssue(result.errors, node_id, "shape", "Shard requires shard_parts > 0");
                    ok = false;
                }
                if (node.shard_axis < 0) {
                    PushIssue(result.errors, node_id, "shape", "Shard requires non-negative shard_axis");
                    ok = false;
                }
                if (node.shard_id < -1 || (node.shard_id >= 0 && node.shard_parts > 0 && node.shard_id >= node.shard_parts)) {
                    PushIssue(result.errors, node_id, "shape", "Shard requires 0 <= shard_id < shard_parts");
                    ok = false;
                }
                if (IsKnownShape(input) && node.shard_axis >= static_cast<int>(input.shape.size())) {
                    PushIssue(result.errors, node_id, "shape", "Shard axis out of range for input rank");
                    ok = false;
                }
                if (IsKnownShape(input) && IsKnownShape(node.output_tensor) && input.shape.size() == node.output_tensor.shape.size() &&
                    node.shard_axis >= 0 && node.shard_axis < static_cast<int>(input.shape.size()) && node.shard_parts > 0 &&
                    node.shard_id < node.shard_parts) {
                    const auto input_dim = input.shape[node.shard_axis];
                    std::int64_t expected = (input_dim + node.shard_parts - 1) / node.shard_parts;
                    if (node.shard_id >= 0) {
                        const auto begin = (input_dim * node.shard_id) / node.shard_parts;
                        const auto end = (input_dim * (node.shard_id + 1)) / node.shard_parts;
                        expected = end - begin;
                    }
                    if (node.output_tensor.shape[node.shard_axis] != expected) {
                        PushIssue(result.errors,
                                  node_id,
                                  "shape",
                                  "Shard output shape on axis " + std::to_string(node.shard_axis) +
                                      " should match shard_id partition, expected=" + std::to_string(expected));
                        ok = false;
                    }
                }
            } else if (node.op == OpKind::Reshard) {
                if (HasMismatchedKnownShape(input, node.output_tensor)) {
                    PushIssue(result.errors, node_id, "shape", "Reshard must preserve shape");
                    ok = false;
                }
                if (HasMismatchedKnownDType(input, node.output_tensor)) {
                    PushIssue(result.errors, node_id, "dtype", "Reshard must preserve dtype");
                    ok = false;
                }
                if (node.reshard_from_layout == LayoutKind::Any || node.reshard_to_layout == LayoutKind::Any) {
                    PushIssue(result.errors, node_id, "shape", "Reshard requires explicit from/to layout");
                    ok = false;
                } else if (node.reshard_from_layout == node.reshard_to_layout) {
                    PushIssue(result.warnings, node_id, "shape", "Reshard from/to layout are identical");
                }
            }
            break;
        }
        }
    }
    return ok;
}

bool IRValidator::CheckSBPValidity(const LogicalGraph& graph, IRValidationResult& result) const {
    bool ok = true;
    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        const auto& node = graph.node(node_id);
        const bool has_tile = node.tile_m > 0 || node.tile_n > 0 || node.tile_k > 0;
        if (has_tile && (node.tile_m <= 0 || node.tile_n <= 0 || node.tile_k <= 0)) {
            PushIssue(result.errors, node_id, "sbp", "tile_m/tile_n/tile_k must be all positive or all zero");
            ok = false;
        }
        if (node.op == OpKind::Input && node.sbp == SbpKind::Partial) {
            PushIssue(result.errors, node_id, "sbp", "Input node cannot be Partial SBP");
            ok = false;
        }
        if (node.op == OpKind::Shard && node.sbp != SbpKind::Split) {
            PushIssue(result.errors, node_id, "sbp", "Shard node requires Split SBP");
            ok = false;
        }
        if ((node.op == OpKind::MatMul || node.op == OpKind::Add) && node.sbp == SbpKind::Partial) {
            PushIssue(result.errors, node_id, "sbp", ToString(node.op) + " does not accept Partial SBP");
            ok = false;
        }
        if (node.sbp == SbpKind::Split && node.op == OpKind::Shard && node.shard_axis < 0) {
            PushIssue(result.errors, node_id, "sbp", "Shard with Split SBP requires valid shard_axis");
            ok = false;
        }
        if (IsUnaryOp(node.op) && node.inputs.size() != 1) {
            PushIssue(result.errors, node_id, "sbp", "unary op input count invalid");
            ok = false;
        }
    }
    return ok;
}

bool IRValidator::CheckMemoryFeasibility(const LogicalGraph& graph,
                                         const IRValidatorOptions& options,
                                         IRValidationResult& result) const {
    bool ok = true;
    std::size_t total_bytes = 0;
    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        const auto& node = graph.node(node_id);
        const auto tensor_bytes = TryTensorBytes(node.output_tensor);
        if (!tensor_bytes.has_value()) {
            continue;
        }
        if (tensor_bytes.value() > options.max_tensor_bytes) {
            PushIssue(result.errors,
                      node_id,
                      "memory",
                      "tensor exceeds per-node memory cap, bytes=" + std::to_string(tensor_bytes.value()) +
                          ", cap=" + std::to_string(options.max_tensor_bytes));
            ok = false;
        }
        if (total_bytes <= std::numeric_limits<std::size_t>::max() - tensor_bytes.value()) {
            total_bytes += tensor_bytes.value();
        } else {
            total_bytes = std::numeric_limits<std::size_t>::max();
        }
    }
    if (total_bytes > options.max_graph_bytes) {
        PushIssue(result.errors,
                  -1,
                  "memory",
                  "graph estimated memory exceeds cap, bytes=" + std::to_string(total_bytes) +
                      ", cap=" + std::to_string(options.max_graph_bytes));
        ok = false;
    }
    return ok;
}

} // namespace enn::ir
