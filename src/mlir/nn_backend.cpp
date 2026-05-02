#include "egraph_nncase/mlir/nn_backend.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <utility>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"

namespace {

using UnaryLowTransformFn = std::function<std::optional<enn::runtime::RuntimeTensor>(
    const enn::runtime::RuntimeTensor&, std::vector<std::string>&)>;
using BinaryLowTransformFn = std::function<std::optional<enn::runtime::RuntimeTensor>(
    const enn::runtime::RuntimeTensor&, const enn::runtime::RuntimeTensor&, std::vector<std::string>&)>;

std::size_t NumElements(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (const auto dim : shape) {
        count *= static_cast<std::size_t>(std::max<std::int64_t>(dim, 0));
    }
    return count;
}

std::optional<std::size_t> ProductShapeRange(const std::vector<std::int64_t>& shape,
                                             const std::size_t begin,
                                             const std::size_t end) {
    std::size_t product = 1;
    for (std::size_t i = begin; i < end; ++i) {
        if (shape[i] < 0) {
            return std::nullopt;
        }
        product *= static_cast<std::size_t>(shape[i]);
    }
    return product;
}

enn::LayoutKind ParseLayoutAttr(mlir::Operation* op) {
    const auto layout = op->getAttrOfType<mlir::StringAttr>("layout");
    if (!layout) {
        return enn::LayoutKind::Any;
    }
    if (layout.getValue() == "flat") {
        return enn::LayoutKind::Flat;
    }
    if (layout.getValue() == "blocked") {
        return enn::LayoutKind::Blocked;
    }
    return enn::LayoutKind::Any;
}

enn::runtime::RuntimeTensor ConvertBlockedToFlat(const enn::runtime::RuntimeTensor& input) {
    enn::runtime::RuntimeTensor out = input;
    out.layout = enn::LayoutKind::Flat;
    out.tile_shape.clear();
    if (input.layout != enn::LayoutKind::Blocked || input.data.size() != input.NumElements()) {
        return out;
    }

    const std::size_t rank = input.shape.size();
    if (rank < 2) {
        return out;
    }
    std::size_t block_rows = 2;
    std::size_t block_cols = 2;
    if (input.tile_shape.size() == rank) {
        block_rows = static_cast<std::size_t>(input.tile_shape[rank - 2]);
        block_cols = static_cast<std::size_t>(input.tile_shape[rank - 1]);
    }
    if (block_rows == 0 || block_cols == 0) {
        return out;
    }

    const std::size_t rows = static_cast<std::size_t>(input.shape[rank - 2]);
    const std::size_t cols = static_cast<std::size_t>(input.shape[rank - 1]);
    out.data.assign(input.data.size(), 0.0);
    std::size_t cursor = 0;
    for (std::size_t block_row = 0; block_row < rows; block_row += block_rows) {
        for (std::size_t block_col = 0; block_col < cols; block_col += block_cols) {
            const std::size_t row_end = std::min(rows, block_row + block_rows);
            const std::size_t col_end = std::min(cols, block_col + block_cols);
            for (std::size_t row = block_row; row < row_end; ++row) {
                for (std::size_t col = block_col; col < col_end; ++col) {
                    out.data[row * cols + col] = input.data[cursor++];
                }
            }
        }
    }
    return out;
}

enn::runtime::RuntimeTensor ConvertFlatToBlocked(const enn::runtime::RuntimeTensor& input) {
    enn::runtime::RuntimeTensor flat = input.layout == enn::LayoutKind::Blocked ? ConvertBlockedToFlat(input) : input;
    enn::runtime::RuntimeTensor out = flat;
    out.layout = enn::LayoutKind::Blocked;
    if (flat.data.size() != flat.NumElements()) {
        return out;
    }

    const std::size_t rank = flat.shape.size();
    if (rank < 2) {
        return out;
    }
    if (out.tile_shape.size() != rank) {
        out.tile_shape = {2, 2};
    }

    const std::size_t block_rows = static_cast<std::size_t>(out.tile_shape[rank - 2]);
    const std::size_t block_cols = static_cast<std::size_t>(out.tile_shape[rank - 1]);
    if (block_rows == 0 || block_cols == 0) {
        return out;
    }

    const std::size_t rows = static_cast<std::size_t>(flat.shape[rank - 2]);
    const std::size_t cols = static_cast<std::size_t>(flat.shape[rank - 1]);
    out.data.clear();
    out.data.reserve(flat.data.size());
    for (std::size_t block_row = 0; block_row < rows; block_row += block_rows) {
        for (std::size_t block_col = 0; block_col < cols; block_col += block_cols) {
            const std::size_t row_end = std::min(rows, block_row + block_rows);
            const std::size_t col_end = std::min(cols, block_col + block_cols);
            for (std::size_t row = block_row; row < row_end; ++row) {
                for (std::size_t col = block_col; col < col_end; ++col) {
                    out.data.push_back(flat.data[row * cols + col]);
                }
            }
        }
    }
    return out;
}

enn::runtime::RuntimeTensor ConvertLayout(const enn::runtime::RuntimeTensor& input, const enn::LayoutKind target_layout) {
    if (target_layout == enn::LayoutKind::Any || input.layout == target_layout) {
        return input;
    }
    if (target_layout == enn::LayoutKind::Flat) {
        return ConvertBlockedToFlat(input);
    }
    if (target_layout == enn::LayoutKind::Blocked) {
        return ConvertFlatToBlocked(input);
    }
    return input;
}

std::vector<std::int64_t> ParseBlockShapeAttr(mlir::Operation* op) {
    std::vector<std::int64_t> tile;
    if (const auto block_shape = op->getAttrOfType<mlir::ArrayAttr>("block_shape")) {
        for (const auto item : block_shape) {
            tile.push_back(mlir::cast<mlir::IntegerAttr>(item).getInt());
        }
    }
    return tile;
}

enn::runtime::RuntimeTensor ApplyDeclaredLayout(mlir::Operation* op, const enn::runtime::RuntimeTensor& input) {
    auto target = input;
    target.tile_shape = ParseBlockShapeAttr(op);
    return ConvertLayout(target, ParseLayoutAttr(op));
}

enn::runtime::RuntimeTensor MakeGeneratedInput(mlir::Operation* op) {
    enn::runtime::RuntimeTensor tensor;
    if (const auto shape = op->getAttrOfType<mlir::ArrayAttr>("shape")) {
        for (const auto item : shape) {
            tensor.shape.push_back(mlir::cast<mlir::IntegerAttr>(item).getInt());
        }
    }
    const auto dtype = op->getAttrOfType<mlir::StringAttr>("dtype");
    tensor.dtype = dtype && dtype.getValue() == "i32" ? enn::DTypeKind::Int32 : enn::DTypeKind::Float32;
    tensor.layout = ParseLayoutAttr(op);
    tensor.tile_shape = ParseBlockShapeAttr(op);
    if (tensor.layout == enn::LayoutKind::Blocked && tensor.tile_shape.empty()) {
        tensor.tile_shape = {2, 2};
    }
    tensor.data.resize(NumElements(tensor.shape), 0.0);
    for (std::size_t i = 0; i < tensor.data.size(); ++i) {
        tensor.data[i] = 1.0 + static_cast<double>(i % 17U);
    }
    return tensor;
}

bool SameMeta(const enn::runtime::RuntimeTensor& lhs, const enn::runtime::RuntimeTensor& rhs) {
    return lhs.shape == rhs.shape && lhs.dtype == rhs.dtype;
}

enn::runtime::RuntimeTensor ExecuteMatMul(const enn::runtime::RuntimeTensor& lhs, const enn::runtime::RuntimeTensor& rhs) {
    const auto flat_lhs = ConvertLayout(lhs, enn::LayoutKind::Flat);
    const auto flat_rhs = ConvertLayout(rhs, enn::LayoutKind::Flat);
    enn::runtime::RuntimeTensor output;
    output.shape = {flat_lhs.shape[0], flat_rhs.shape[1]};
    output.dtype = flat_lhs.dtype;
    output.layout = enn::LayoutKind::Flat;
    output.data.assign(static_cast<std::size_t>(flat_lhs.shape[0] * flat_rhs.shape[1]), 0.0);
    const std::size_t m = static_cast<std::size_t>(flat_lhs.shape[0]);
    const std::size_t k = static_cast<std::size_t>(flat_lhs.shape[1]);
    const std::size_t n = static_cast<std::size_t>(flat_rhs.shape[1]);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t kk = 0; kk < k; ++kk) {
                acc += flat_lhs.data[i * k + kk] * flat_rhs.data[kk * n + j];
            }
            output.data[i * n + j] = acc;
        }
    }
    return output;
}

enn::runtime::RuntimeTensor ExecuteAdd(const enn::runtime::RuntimeTensor& lhs, const enn::runtime::RuntimeTensor& rhs) {
    const auto flat_lhs = ConvertLayout(lhs, enn::LayoutKind::Flat);
    const auto flat_rhs = ConvertLayout(rhs, enn::LayoutKind::Flat);
    enn::runtime::RuntimeTensor output = flat_lhs;
    output.layout = enn::LayoutKind::Flat;
    for (std::size_t i = 0; i < output.data.size(); ++i) {
        output.data[i] += flat_rhs.data[i];
    }
    return output;
}

enn::runtime::RuntimeTensor ExecuteExp(const enn::runtime::RuntimeTensor& input) {
    enn::runtime::RuntimeTensor output = input;
    for (double& value : output.data) {
        value = std::exp(value);
    }
    return output;
}

enn::runtime::RuntimeTensor ExecuteTranspose(const enn::runtime::RuntimeTensor& input) {
    const auto flat_input = ConvertLayout(input, enn::LayoutKind::Flat);
    enn::runtime::RuntimeTensor output;
    output.shape = {flat_input.shape[1], flat_input.shape[0]};
    output.dtype = flat_input.dtype;
    output.layout = enn::LayoutKind::Flat;
    output.data.assign(flat_input.data.size(), 0.0);
    const std::size_t rows = static_cast<std::size_t>(flat_input.shape[0]);
    const std::size_t cols = static_cast<std::size_t>(flat_input.shape[1]);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            output.data[j * rows + i] = flat_input.data[i * cols + j];
        }
    }
    return output;
}

std::optional<enn::runtime::RuntimeTensor> ExecutePartitionSlice(const enn::runtime::RuntimeTensor& input,
                                                                 const std::int64_t axis,
                                                                 const std::int64_t parts,
                                                                 const std::int64_t shard_id,
                                                                 const std::string& op_name,
                                                                 std::vector<std::string>& diagnostics) {
    const auto flat_input = ConvertLayout(input, enn::LayoutKind::Flat);
    if (flat_input.shape.empty()) {
        diagnostics.push_back("fake backend failed: " + op_name + " expects rank >= 1");
        return std::nullopt;
    }

    if (axis < 0 || axis >= static_cast<std::int64_t>(flat_input.shape.size()) || parts <= 0) {
        diagnostics.push_back("fake backend failed: " + op_name + " received invalid axis or parts");
        return std::nullopt;
    }
    if (shard_id >= parts) {
        diagnostics.push_back("fake backend failed: " + op_name + " received invalid partition index");
        return std::nullopt;
    }
    if (flat_input.shape[static_cast<std::size_t>(axis)] < 0) {
        diagnostics.push_back("fake backend failed: " + op_name + " received invalid runtime shape");
        return std::nullopt;
    }

    enn::runtime::RuntimeTensor output;
    output.dtype = flat_input.dtype;
    output.layout = enn::LayoutKind::Flat;
    output.shape = flat_input.shape;
    const auto axis_dim = flat_input.shape[static_cast<std::size_t>(axis)];
    std::int64_t begin = 0;
    std::int64_t end = (axis_dim + parts - 1) / parts;
    if (shard_id >= 0) {
        begin = (axis_dim * shard_id) / parts;
        end = (axis_dim * (shard_id + 1)) / parts;
    }
    const auto chunk = end - begin;
    output.shape[static_cast<std::size_t>(axis)] = chunk;

    const auto inner_stride = ProductShapeRange(flat_input.shape, static_cast<std::size_t>(axis) + 1, flat_input.shape.size());
    const auto outer_count = ProductShapeRange(flat_input.shape, 0, static_cast<std::size_t>(axis));
    if (!inner_stride || !outer_count) {
        diagnostics.push_back("fake backend failed: " + op_name + " received invalid runtime shape");
        return std::nullopt;
    }

    const auto input_axis_span = static_cast<std::size_t>(axis_dim) * *inner_stride;
    const auto copy_count = static_cast<std::size_t>(chunk) * *inner_stride;
    if (flat_input.data.size() != *outer_count * input_axis_span) {
        diagnostics.push_back("fake backend failed: " + op_name + " input storage size does not match runtime shape");
        return std::nullopt;
    }

    output.data.resize(*outer_count * copy_count);
    const auto offset = static_cast<std::size_t>(begin) * *inner_stride;
    for (std::size_t outer = 0; outer < *outer_count; ++outer) {
        std::copy_n(flat_input.data.begin() + static_cast<std::ptrdiff_t>(outer * input_axis_span + offset),
                    copy_count,
                    output.data.begin() + static_cast<std::ptrdiff_t>(outer * copy_count));
    }
    return output;
}

std::optional<enn::runtime::RuntimeTensor> ExecuteShard(mlir::Operation* op,
                                                        const enn::runtime::RuntimeTensor& input,
                                                        std::vector<std::string>& diagnostics) {
    const auto axis_attr = op->getAttrOfType<mlir::IntegerAttr>("shard_axis");
    const auto parts_attr = op->getAttrOfType<mlir::IntegerAttr>("shard_parts");
    if (!axis_attr || !parts_attr) {
        diagnostics.push_back("fake backend failed: nn.low.shard missing shard_axis or shard_parts");
        return std::nullopt;
    }
    const auto shard_id_attr = op->getAttrOfType<mlir::IntegerAttr>("shard_id");
    const auto shard_id = shard_id_attr ? shard_id_attr.getInt() : -1;
    return ExecutePartitionSlice(input,
                                 axis_attr.getInt(),
                                 parts_attr.getInt(),
                                 shard_id,
                                 "nn.low.shard",
                                 diagnostics);
}

std::optional<enn::runtime::RuntimeTensor> ExecuteIndexedUnpack(mlir::Operation* op,
                                                                const enn::runtime::RuntimeTensor& input,
                                                                std::vector<std::string>& diagnostics) {
    const auto axis = op->getAttrOfType<mlir::IntegerAttr>("unpack_axis");
    const auto parts = op->getAttrOfType<mlir::IntegerAttr>("unpack_parts");
    const auto index = op->getAttrOfType<mlir::IntegerAttr>("unpack_index");
    if (!axis || !parts || !index) {
        diagnostics.push_back("fake backend failed: nn.low.unpack indexed split requires unpack_axis/unpack_parts/unpack_index");
        return std::nullopt;
    }
    return ExecutePartitionSlice(input,
                                 axis.getInt(),
                                 parts.getInt(),
                                 index.getInt(),
                                 "nn.low.unpack",
                                 diagnostics);
}

std::optional<enn::runtime::RuntimeTensor> ExecuteConcat(const std::vector<enn::runtime::RuntimeTensor>& inputs,
                                                         const std::int64_t axis,
                                                         std::vector<std::string>& diagnostics) {
    if (inputs.empty()) {
        diagnostics.push_back("fake backend failed: nn.low.pack expects at least 1 input");
        return std::nullopt;
    }

    std::vector<enn::runtime::RuntimeTensor> flat_inputs;
    flat_inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        flat_inputs.push_back(ConvertLayout(input, enn::LayoutKind::Flat));
    }

    const auto& first = flat_inputs.front();
    const auto rank = first.shape.size();
    if (rank == 0 || axis < 0 || axis >= static_cast<std::int64_t>(rank)) {
        diagnostics.push_back("fake backend failed: nn.low.pack pack_axis out of range");
        return std::nullopt;
    }

    enn::runtime::RuntimeTensor output;
    output.dtype = first.dtype;
    output.layout = enn::LayoutKind::Flat;
    output.shape = first.shape;
    output.shape[static_cast<std::size_t>(axis)] = 0;
    for (const auto& input : flat_inputs) {
        if (input.dtype != first.dtype || input.shape.size() != rank) {
            diagnostics.push_back("fake backend failed: nn.low.pack input metadata mismatch");
            return std::nullopt;
        }
        for (std::size_t dim = 0; dim < rank; ++dim) {
            if (dim == static_cast<std::size_t>(axis)) {
                continue;
            }
            if (input.shape[dim] != first.shape[dim]) {
                diagnostics.push_back("fake backend failed: nn.low.pack non-concat dimensions must match");
                return std::nullopt;
            }
        }
        if (input.data.size() != input.NumElements()) {
            diagnostics.push_back("fake backend failed: nn.low.pack input storage size does not match shape");
            return std::nullopt;
        }
        output.shape[static_cast<std::size_t>(axis)] += input.shape[static_cast<std::size_t>(axis)];
    }

    const auto inner_stride = ProductShapeRange(output.shape, static_cast<std::size_t>(axis) + 1, output.shape.size());
    const auto outer_count = ProductShapeRange(output.shape, 0, static_cast<std::size_t>(axis));
    if (!inner_stride || !outer_count) {
        diagnostics.push_back("fake backend failed: nn.low.pack received invalid runtime shape");
        return std::nullopt;
    }

    const auto output_axis_span = static_cast<std::size_t>(output.shape[static_cast<std::size_t>(axis)]) * *inner_stride;
    output.data.assign(*outer_count * output_axis_span, 0.0);
    std::size_t axis_offset = 0;
    for (const auto& input : flat_inputs) {
        const auto input_axis_dim = static_cast<std::size_t>(input.shape[static_cast<std::size_t>(axis)]);
        const auto input_axis_span = input_axis_dim * *inner_stride;
        const auto output_offset = axis_offset * *inner_stride;
        for (std::size_t outer = 0; outer < *outer_count; ++outer) {
            std::copy_n(input.data.begin() + static_cast<std::ptrdiff_t>(outer * input_axis_span),
                        input_axis_span,
                        output.data.begin() + static_cast<std::ptrdiff_t>(outer * output_axis_span + output_offset));
        }
        axis_offset += input_axis_dim;
    }
    return output;
}

int GetBufferId(mlir::Operation* op) {
    const auto buffer_attr = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    return buffer_attr ? static_cast<int>(buffer_attr.getInt()) : -1;
}

std::int64_t GetResultIdForValue(mlir::Value value) {
    auto* def = value.getDefiningOp();
    if (!def) {
        return -1;
    }
    const auto rid = def->getAttrOfType<mlir::IntegerAttr>("result_id");
    if (!rid) {
        return -1;
    }
    if (def->getNumResults() > 1) {
        auto op_result = mlir::dyn_cast<mlir::OpResult>(value);
        if (op_result) {
            return rid.getInt() + static_cast<std::int64_t>(op_result.getResultNumber());
        }
    }
    return rid.getInt();
}

void TrackBufferPoolPeak(enn::mlir_backend::FakeBackendResult* result) {
    if (result == nullptr) {
        return;
    }
    std::size_t total = 0;
    for (const auto& kv : result->buffer_pool) {
        total += kv.second.data.size() * sizeof(double);
    }
    if (total > result->peak_buffer_pool_bytes) {
        result->peak_buffer_pool_bytes = total;
    }
}

bool ExecutePackLowOp(mlir::Operation* op,
                      std::unordered_map<std::int64_t, enn::runtime::RuntimeTensor>& values_by_result_id,
                      std::vector<std::string>& diagnostics,
                      enn::mlir_backend::FakeBackendResult* backend_result = nullptr) {
    const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
    if (!result_id) {
        diagnostics.push_back("fake backend failed: nn.low.pack missing result_id");
        return false;
    }
    if (op->getNumOperands() < 2) {
        diagnostics.push_back("fake backend failed: nn.low.pack expects input operands and output alloc");
        return false;
    }

    std::vector<enn::runtime::RuntimeTensor> inputs;
    inputs.reserve(static_cast<std::size_t>(op->getNumOperands() - 1));
    for (unsigned i = 0; i + 1 < op->getNumOperands(); ++i) {
        const auto input_rid = GetResultIdForValue(op->getOperand(i));
        if (input_rid < 0) {
            diagnostics.push_back("fake backend failed: nn.low.pack input lacks result_id");
            return false;
        }
        const auto input_it = values_by_result_id.find(input_rid);
        if (input_it == values_by_result_id.end()) {
            diagnostics.push_back("fake backend failed: nn.low.pack input value is missing");
            return false;
        }
        inputs.push_back(input_it->second);
    }

    std::optional<enn::runtime::RuntimeTensor> output;
    if (inputs.size() == 1 && op->getAttr("pack_axis") == nullptr) {
        output = inputs.front();
    } else {
        const auto axis = op->getAttrOfType<mlir::IntegerAttr>("pack_axis");
        if (!axis) {
            diagnostics.push_back("fake backend failed: nn.low.pack with multiple inputs requires pack_axis");
            return false;
        }
        output = ExecuteConcat(inputs, axis.getInt(), diagnostics);
    }
    if (!output) {
        return false;
    }
    *output = ApplyDeclaredLayout(op, *output);
    values_by_result_id[result_id.getInt()] = *output;
    if (backend_result != nullptr) {
        const int buf_id = GetBufferId(op);
        if (buf_id >= 0) {
            backend_result->buffer_pool[buf_id] = *output;
            TrackBufferPoolPeak(backend_result);
        }
    }
    return true;
}

std::optional<enn::runtime::RuntimeTensor> ExecuteConcat(const std::vector<enn::runtime::RuntimeTensor>& inputs,
                                                         const std::int64_t axis,
                                                         std::vector<std::string>& diagnostics);

std::optional<enn::runtime::RuntimeTensor> ExecuteUnaryLowOp(
    mlir::Operation* op,
    const std::string& op_name,
    std::unordered_map<std::int64_t, enn::runtime::RuntimeTensor>& values_by_result_id,
    std::vector<std::string>& diagnostics,
    const UnaryLowTransformFn& transform,
    enn::mlir_backend::FakeBackendResult* backend_result = nullptr) {
    const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
    if (!result_id) {
        diagnostics.push_back("fake backend failed: " + op_name + " missing result_id");
        return std::nullopt;
    }
    const auto input_rid = GetResultIdForValue(op->getOperand(0));
    if (input_rid < 0) {
        diagnostics.push_back("fake backend failed: " + op_name + " input lacks result_id");
        return std::nullopt;
    }
    const auto input_it = values_by_result_id.find(input_rid);
    if (input_it == values_by_result_id.end()) {
        diagnostics.push_back("fake backend failed: " + op_name + " input value is missing");
        return std::nullopt;
    }
    auto transformed = transform(input_it->second, diagnostics);
    if (!transformed) {
        return std::nullopt;
    }
    *transformed = ApplyDeclaredLayout(op, *transformed);
    values_by_result_id[result_id.getInt()] = *transformed;
    if (backend_result != nullptr) {
        const int buf_id = GetBufferId(op);
        if (buf_id >= 0) {
            backend_result->buffer_pool[buf_id] = *transformed;
            TrackBufferPoolPeak(backend_result);
        }
    }
    return transformed;
}

std::optional<enn::runtime::RuntimeTensor> ExecuteBinaryLowOp(
    mlir::Operation* op,
    const std::string& op_name,
    std::unordered_map<std::int64_t, enn::runtime::RuntimeTensor>& values_by_result_id,
    std::vector<std::string>& diagnostics,
    const BinaryLowTransformFn& transform,
    enn::mlir_backend::FakeBackendResult* backend_result = nullptr) {
    const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
    if (!result_id) {
        diagnostics.push_back("fake backend failed: low compute op missing result_id");
        return std::nullopt;
    }
    const auto lhs_rid = GetResultIdForValue(op->getOperand(0));
    const auto rhs_rid = GetResultIdForValue(op->getOperand(1));
    if (lhs_rid < 0 || rhs_rid < 0) {
        diagnostics.push_back("fake backend failed: low compute operands must come from result-producing ops");
        return std::nullopt;
    }
    const auto lhs_it = values_by_result_id.find(lhs_rid);
    const auto rhs_it = values_by_result_id.find(rhs_rid);
    if (lhs_it == values_by_result_id.end() || rhs_it == values_by_result_id.end()) {
        diagnostics.push_back("fake backend failed: operand tensor value is missing");
        return std::nullopt;
    }
    auto transformed = transform(lhs_it->second, rhs_it->second, diagnostics);
    if (!transformed) {
        return std::nullopt;
    }
    *transformed = ApplyDeclaredLayout(op, *transformed);
    values_by_result_id[result_id.getInt()] = *transformed;
    if (backend_result != nullptr) {
        const int buf_id = GetBufferId(op);
        if (buf_id >= 0) {
            backend_result->buffer_pool[buf_id] = *transformed;
            TrackBufferPoolPeak(backend_result);
        }
    }
    return transformed;
}

} // namespace

namespace enn::mlir_backend {

FakeBackendResult RunFakeBackend(mlir::ModuleOp module,
                                 const std::unordered_map<std::string, runtime::RuntimeTensor>& inputs,
                                 const bool allow_generated_inputs) {
    FakeBackendResult result;
    auto func = module.lookupSymbol<mlir::func::FuncOp>("main");
    if (!func) {
        auto funcs = module.getOps<mlir::func::FuncOp>();
        if (funcs.begin() == funcs.end()) {
            result.diagnostics.push_back("fake backend failed: module contains no func.func");
            return result;
        }
        func = *funcs.begin();
    }

    std::unordered_map<std::int64_t, runtime::RuntimeTensor> values_by_result_id;
    std::unordered_map<std::int64_t, runtime::RuntimeTensor> alloc_buffers;
    std::ostringstream backend_text;
    backend_text << "fake-backend " << func.getName().str() << "\n";

    bool stored_output = false;
    runtime::RuntimeTensor final_output;

    for (mlir::Operation& op_ref : func.front().without_terminator()) {
        mlir::Operation* op = &op_ref;
        const auto op_name = op->getName().getStringRef().str();
        backend_text << op_name << "\n";

        if (op_name == "nn.low.alloc") {
            const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
            if (!result_id) {
                result.diagnostics.push_back("fake backend failed: nn.low.alloc missing result_id");
                return result;
            }
            runtime::RuntimeTensor tensor = MakeGeneratedInput(op);
            tensor.data.assign(tensor.data.size(), 0.0);
            const int buf_id = GetBufferId(op);
            if (buf_id >= 0) {
                result.buffer_pool[buf_id] = tensor;
                TrackBufferPoolPeak(&result);
            }
            alloc_buffers[result_id.getInt()] = tensor;
        } else if (op_name == "nn.low.load") {
            const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
            const auto name = op->getAttrOfType<mlir::StringAttr>("name");
            if (!result_id || !name) {
                result.diagnostics.push_back("fake backend failed: nn.low.load missing result_id or name");
                return result;
            }
            auto it = inputs.find(name.str());
            runtime::RuntimeTensor tensor;
            if (it != inputs.end()) {
                tensor = it->second;
            } else if (allow_generated_inputs) {
                tensor = MakeGeneratedInput(op);
            } else {
                result.diagnostics.push_back("fake backend failed: missing input tensor: " + name.str());
                return result;
            }
            tensor = ApplyDeclaredLayout(op, tensor);
            values_by_result_id[result_id.getInt()] = tensor;
            const int load_buf_id = GetBufferId(op);
            if (load_buf_id >= 0) {
                result.buffer_pool[load_buf_id] = tensor;
                TrackBufferPoolPeak(&result);
            }
        } else if (op_name == "nn.low.matmul" || op_name == "nn.low.add") {
            if (!ExecuteBinaryLowOp(
                    op, op_name, values_by_result_id, result.diagnostics,
                    [&](const runtime::RuntimeTensor& lhs,
                        const runtime::RuntimeTensor& rhs,
                        std::vector<std::string>& diagnostics) -> std::optional<runtime::RuntimeTensor> {
                        if (op_name == "nn.low.matmul") {
                            return ExecuteMatMul(lhs, rhs);
                        }
                        if (!SameMeta(lhs, rhs)) {
                            diagnostics.push_back("fake backend failed: nn.low.add operand metadata mismatch");
                            return std::nullopt;
                        }
                        return ExecuteAdd(lhs, rhs);
                    },
                    &result)) {
                return result;
            }
        } else if (op_name == "nn.low.exp") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [](const runtime::RuntimeTensor& input, std::vector<std::string>&) {
                                       return std::optional<runtime::RuntimeTensor>(ExecuteExp(input));
                                   },
                                   &result)) {
                return result;
            }
        } else if (op_name == "nn.low.reshape") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [&](const runtime::RuntimeTensor& input, std::vector<std::string>& diagnostics)
                                       -> std::optional<runtime::RuntimeTensor> {
                                       runtime::RuntimeTensor output = ConvertLayout(input, enn::LayoutKind::Flat);
                                       output.shape.clear();
                                       const auto target_shape = op->getAttrOfType<mlir::ArrayAttr>("target_shape");
                                       if (!target_shape) {
                                           diagnostics.push_back("fake backend failed: nn.low.reshape missing target_shape");
                                           return std::nullopt;
                                       }
                                       for (const auto item : target_shape) {
                                           output.shape.push_back(mlir::cast<mlir::IntegerAttr>(item).getInt());
                                       }
                                       if (output.NumElements() != input.NumElements()) {
                                           diagnostics.push_back("fake backend failed: nn.low.reshape element count mismatch");
                                           return std::nullopt;
                                       }
                                       return output;
                                   },
                                   &result)) {
                return result;
            }
        } else if (op_name == "nn.low.transpose") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [](const runtime::RuntimeTensor& input, std::vector<std::string>& diagnostics)
                                       -> std::optional<runtime::RuntimeTensor> {
                                       if (input.shape.size() != 2) {
                                           diagnostics.push_back("fake backend failed: nn.low.transpose currently supports rank-2 only");
                                           return std::nullopt;
                                       }
                                       return ExecuteTranspose(input);
                                   },
                                   &result)) {
                return result;
            }
        } else if (op_name == "nn.low.shard") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [&](const runtime::RuntimeTensor& input, std::vector<std::string>& diagnostics)
                                       -> std::optional<runtime::RuntimeTensor> {
                                       return ExecuteShard(op, input, diagnostics);
                                   },
                                   &result)) {
                return result;
            }
        } else if (op_name == "nn.low.pack") {
            if (!ExecutePackLowOp(op, values_by_result_id, result.diagnostics, &result)) {
                return result;
            }
        } else if (op_name == "nn.low.unpack") {
            const bool is_variadic = op->getAttr("unpack_axis") && op->getAttr("unpack_parts") &&
                                     !op->getAttr("unpack_index");
            if (is_variadic) {
                const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
                if (!result_id) {
                    result.diagnostics.push_back("fake backend failed: variadic nn.low.unpack missing result_id");
                    return result;
                }
                const auto input_rid = GetResultIdForValue(op->getOperand(0));
                if (input_rid < 0) {
                    result.diagnostics.push_back("fake backend failed: variadic nn.low.unpack input lacks result_id");
                    return result;
                }
                const auto input_it = values_by_result_id.find(input_rid);
                if (input_it == values_by_result_id.end()) {
                    result.diagnostics.push_back("fake backend failed: variadic nn.low.unpack input value is missing");
                    return result;
                }
                const int parts = static_cast<int>(
                    op->getAttrOfType<mlir::IntegerAttr>("unpack_parts").getInt());
                const auto axis = op->getAttrOfType<mlir::IntegerAttr>("unpack_axis");
                if (!axis) {
                    result.diagnostics.push_back("fake backend failed: variadic nn.low.unpack missing unpack_axis");
                    return result;
                }
                const int64_t ax = axis.getInt();
                const auto base_rid = result_id.getInt();
                for (int i = 0; i < parts; ++i) {
                    // Create a temporary op-like context for ExecutePartitionSlice
                    auto shard_result = ExecutePartitionSlice(
                        input_it->second, ax, parts, i, "nn.low.unpack", result.diagnostics);
                    if (!shard_result) {
                        return result;
                    }
                    *shard_result = ApplyDeclaredLayout(op, *shard_result);
                    values_by_result_id[base_rid + i] = *shard_result;
                    if (base_rid + i >= 0) {
                        const int buf_id = GetBufferId(op);
                        if (buf_id >= 0) {
                            result.buffer_pool[buf_id + i] = *shard_result;
                            TrackBufferPoolPeak(&result);
                        }
                    }
                }
            } else {
                if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                       [&](const runtime::RuntimeTensor& input,
                                           std::vector<std::string>& diagnostics) -> std::optional<runtime::RuntimeTensor> {
                                           if (op->getAttr("unpack_axis") || op->getAttr("unpack_parts") ||
                                               op->getAttr("unpack_index")) {
                                               return ExecuteIndexedUnpack(op, input, diagnostics);
                                           }
                                           return input;
                                       },
                                       &result)) {
                    return result;
                }
            }
        } else if (op_name == "nn.low.reshard") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [](const runtime::RuntimeTensor& input, std::vector<std::string>&) {
                                       return std::optional<runtime::RuntimeTensor>(input);
                                   },
                                   &result)) {
                return result;
            }
        } else if (op_name == "nn.low.tuple_get") {
            if (!ExecuteUnaryLowOp(op, op_name, values_by_result_id, result.diagnostics,
                                   [](const runtime::RuntimeTensor& input, std::vector<std::string>&) {
                                       return std::optional<runtime::RuntimeTensor>(input);
                                   },
                                   &result)) { return result; }
        } else if (op_name == "nn.low.store") {
            const auto stored_value_rid = GetResultIdForValue(op->getOperand(1));
            if (stored_value_rid < 0) {
                result.diagnostics.push_back("fake backend failed: nn.low.store value operand lacks result_id");
                return result;
            }
            const auto value_it = values_by_result_id.find(stored_value_rid);
            if (value_it == values_by_result_id.end()) {
                result.diagnostics.push_back("fake backend failed: nn.low.store value is missing");
                return result;
            }
            final_output = value_it->second;
            stored_output = true;
        } else {
            result.diagnostics.push_back("fake backend failed: unsupported low op: " + op_name);
            return result;
        }
    }

    if (!stored_output) {
        result.diagnostics.push_back("fake backend failed: no nn.low.store produced a final output");
        return result;
    }

    result.success = true;
    result.emitted_text = backend_text.str();
    result.output = std::move(final_output);
    result.diagnostics.push_back("fake backend: executed low-level program");
    return result;
}

} // namespace enn::mlir_backend
