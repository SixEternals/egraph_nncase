#include "egraph_nncase/runtime/cpu_executor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <utility>

namespace {

using enn::DTypeKind;
using enn::LayoutKind;
using enn::runtime::CpuExecutionResult;
using enn::runtime::RuntimeErrorKind;
using enn::runtime::RuntimeTensor;

std::size_t NumElements(const std::vector<std::int64_t>& shape) {
    if (shape.empty()) {
        return 0;
    }
    std::size_t total = 1;
    for (const std::int64_t dim : shape) {
        if (dim <= 0) {
            return 0;
        }
        total *= static_cast<std::size_t>(dim);
    }
    return total;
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

std::string GetAttribute(const enn::lowering::LoweredStructuredOp& op, const std::string& key) {
    for (const auto& attr : op.attributes) {
        if (attr.key == key) {
            return attr.value;
        }
    }
    return {};
}

bool HasAttribute(const enn::lowering::LoweredStructuredOp& op, const std::string& key) {
    for (const auto& attr : op.attributes) {
        if (attr.key == key) {
            return true;
        }
    }
    return false;
}

std::vector<std::int64_t> ParseShape(const std::string& text) {
    std::vector<std::int64_t> shape;
    std::string current;
    for (const char ch : text) {
        if ((ch >= '0' && ch <= '9') || ch == '-') {
            current.push_back(ch);
        } else if (!current.empty()) {
            shape.push_back(std::stoll(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        shape.push_back(std::stoll(current));
    }
    return shape;
}

DTypeKind ParseDType(const std::string& text) {
    if (text == "f32") {
        return DTypeKind::Float32;
    }
    if (text == "f16") {
        return DTypeKind::Float16;
    }
    if (text == "i32") {
        return DTypeKind::Int32;
    }
    if (text == "i64") {
        return DTypeKind::Int64;
    }
    return DTypeKind::Unknown;
}

LayoutKind ParseLayout(const std::string& text) {
    if (text == "flat") {
        return LayoutKind::Flat;
    }
    if (text == "blocked") {
        return LayoutKind::Blocked;
    }
    return LayoutKind::Any;
}

RuntimeTensor ConvertBlockedToFlat(const RuntimeTensor& input) {
    RuntimeTensor out = input;
    out.layout = LayoutKind::Flat;
    out.tile_shape.clear();
    if (input.layout != LayoutKind::Blocked || input.data.size() != input.NumElements()) {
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

RuntimeTensor ConvertFlatToBlocked(const RuntimeTensor& input) {
    RuntimeTensor flat = input.layout == LayoutKind::Blocked ? ConvertBlockedToFlat(input) : input;
    RuntimeTensor out = flat;
    out.layout = LayoutKind::Blocked;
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

RuntimeTensor ConvertLayout(const RuntimeTensor& input, const LayoutKind target_layout) {
    if (target_layout == LayoutKind::Any || input.layout == target_layout) {
        return input;
    }
    if (target_layout == LayoutKind::Flat) {
        return ConvertBlockedToFlat(input);
    }
    if (target_layout == LayoutKind::Blocked) {
        return ConvertFlatToBlocked(input);
    }
    return input;
}

void ApplyLayoutAttrsToTensor(RuntimeTensor& tensor, const enn::lowering::LoweredStructuredOp& op) {
    tensor.layout = ParseLayout(GetAttribute(op, "layout"));
    if (tensor.layout == LayoutKind::Blocked && HasAttribute(op, "block_shape")) {
        const auto shape_str = GetAttribute(op, "block_shape");
        tensor.tile_shape = ParseShape(shape_str);
    }
}

RuntimeTensor ApplyDeclaredLayout(const RuntimeTensor& input, const enn::lowering::LoweredStructuredOp& op) {
    RuntimeTensor target = input;
    if (HasAttribute(op, "block_shape")) {
        target.tile_shape = ParseShape(GetAttribute(op, "block_shape"));
    }
    return ConvertLayout(target, ParseLayout(GetAttribute(op, "layout")));
}

RuntimeTensor MakeGeneratedInput(const enn::lowering::LoweredStructuredOp& op) {
    RuntimeTensor tensor;
    tensor.shape = ParseShape(GetAttribute(op, "shape"));
    tensor.dtype = ParseDType(GetAttribute(op, "dtype"));
    tensor.layout = ParseLayout(GetAttribute(op, "layout"));
    if (tensor.layout == LayoutKind::Blocked && HasAttribute(op, "block_shape")) {
        tensor.tile_shape = ParseShape(GetAttribute(op, "block_shape"));
    } else if (tensor.layout == LayoutKind::Blocked) {
        tensor.tile_shape = {2, 2};
    }
    const std::size_t count = NumElements(tensor.shape);
    tensor.data.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        tensor.data[i] = 1.0 + static_cast<double>((i % 13) + 1);
    }
    return tensor;
}

bool HasSameMeta(const RuntimeTensor& lhs, const RuntimeTensor& rhs) {
    return lhs.shape == rhs.shape && lhs.dtype == rhs.dtype;
}

bool ExpectTensorMeta(const RuntimeTensor& tensor,
                      const enn::lowering::LoweredStructuredOp& op,
                      CpuExecutionResult* result) {
    const auto expected_shape = ParseShape(GetAttribute(op, "shape"));
    const auto expected_dtype = ParseDType(GetAttribute(op, "dtype"));
    if (!expected_shape.empty() && tensor.shape != expected_shape) {
        if (result != nullptr) {
            result->error_kind = RuntimeErrorKind::ShapeMismatch;
            result->error_message = "runtime shape mismatch for op " + GetAttribute(op, "name");
            result->diagnostics.push_back(result->error_message);
        }
        return false;
    }
    if (expected_dtype != DTypeKind::Unknown && tensor.dtype != expected_dtype) {
        if (result != nullptr) {
            result->error_kind = RuntimeErrorKind::DTypeMismatch;
            result->error_message = "runtime dtype mismatch for op " + GetAttribute(op, "name");
            result->diagnostics.push_back(result->error_message);
        }
        return false;
    }
    if (tensor.data.size() != NumElements(tensor.shape)) {
        if (result != nullptr) {
            result->error_kind = RuntimeErrorKind::ShapeMismatch;
            result->error_message = "runtime tensor storage mismatch for op " + GetAttribute(op, "name");
            result->diagnostics.push_back(result->error_message);
        }
        return false;
    }
    return true;
}

RuntimeTensor ExecuteAdd(const RuntimeTensor& lhs, const RuntimeTensor& rhs) {
    const RuntimeTensor flat_lhs = ConvertLayout(lhs, LayoutKind::Flat);
    const RuntimeTensor flat_rhs = ConvertLayout(rhs, LayoutKind::Flat);
    RuntimeTensor out;
    out.shape = flat_lhs.shape;
    out.dtype = flat_lhs.dtype;
    out.layout = LayoutKind::Flat;
    out.data.resize(flat_lhs.data.size());
    for (std::size_t i = 0; i < flat_lhs.data.size(); ++i) {
        out.data[i] = flat_lhs.data[i] + flat_rhs.data[i];
    }
    return out;
}

RuntimeTensor ExecuteExp(const RuntimeTensor& input) {
    RuntimeTensor out = input;
    for (double& value : out.data) {
        value = std::exp(value);
    }
    return out;
}

RuntimeTensor ExecuteTranspose(const RuntimeTensor& input) {
    const RuntimeTensor flat_input = ConvertLayout(input, LayoutKind::Flat);
    RuntimeTensor out;
    out.dtype = flat_input.dtype;
    out.layout = LayoutKind::Flat;
    out.shape = {flat_input.shape[1], flat_input.shape[0]};
    out.data.resize(flat_input.data.size());
    const std::size_t rows = static_cast<std::size_t>(flat_input.shape[0]);
    const std::size_t cols = static_cast<std::size_t>(flat_input.shape[1]);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out.data[c * rows + r] = flat_input.data[r * cols + c];
        }
    }
    return out;
}

RuntimeTensor ExecuteMatMul(const RuntimeTensor& lhs, const RuntimeTensor& rhs) {
    const RuntimeTensor flat_lhs = ConvertLayout(lhs, LayoutKind::Flat);
    const RuntimeTensor flat_rhs = ConvertLayout(rhs, LayoutKind::Flat);
    RuntimeTensor out;
    out.dtype = flat_lhs.dtype;
    out.layout = LayoutKind::Flat;
    out.shape = {flat_lhs.shape[0], flat_rhs.shape[1]};
    const std::size_t m = static_cast<std::size_t>(flat_lhs.shape[0]);
    const std::size_t k = static_cast<std::size_t>(flat_lhs.shape[1]);
    const std::size_t n = static_cast<std::size_t>(flat_rhs.shape[1]);
    out.data.assign(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t kk = 0; kk < k; ++kk) {
                acc += flat_lhs.data[i * k + kk] * flat_rhs.data[kk * n + j];
            }
            out.data[i * n + j] = acc;
        }
    }
    return out;
}

RuntimeTensor ExecuteReshape(const RuntimeTensor& input, const std::vector<std::int64_t>& target_shape) {
    RuntimeTensor out = ConvertLayout(input, LayoutKind::Flat);
    out.shape = target_shape;
    return out;
}

RuntimeTensor ExecuteShard(const RuntimeTensor& input, const int axis, const int parts, const int shard_id = -1) {
    const RuntimeTensor flat_input = ConvertLayout(input, LayoutKind::Flat);
    RuntimeTensor out;
    out.dtype = flat_input.dtype;
    out.layout = LayoutKind::Flat;
    out.shape = flat_input.shape;
    const std::size_t rank = flat_input.shape.size();
    if (rank == 0 || axis < 0 || axis >= static_cast<int>(rank) || parts <= 0) {
        return flat_input;
    }
    if (flat_input.shape[static_cast<std::size_t>(axis)] < 0) {
        return flat_input;
    }

    const auto axis_dim = flat_input.shape[static_cast<std::size_t>(axis)];
    std::int64_t begin = 0;
    std::int64_t end = (axis_dim + parts - 1) / parts;
    if (shard_id >= 0) {
        if (shard_id >= parts) {
            return flat_input;
        }
        begin = (axis_dim * static_cast<std::int64_t>(shard_id)) / parts;
        end = (axis_dim * static_cast<std::int64_t>(shard_id + 1)) / parts;
    }
    const std::int64_t chunk = end - begin;
    out.shape[static_cast<std::size_t>(axis)] = chunk;
    const auto inner_stride = ProductShapeRange(flat_input.shape, static_cast<std::size_t>(axis) + 1, flat_input.shape.size());
    const auto outer_count = ProductShapeRange(flat_input.shape, 0, static_cast<std::size_t>(axis));
    if (!inner_stride || !outer_count) {
        return flat_input;
    }

    const auto input_axis_span = static_cast<std::size_t>(axis_dim) * *inner_stride;
    const auto copy_count = static_cast<std::size_t>(chunk) * *inner_stride;
    if (flat_input.data.size() != *outer_count * input_axis_span) {
        return flat_input;
    }

    out.data.resize(*outer_count * copy_count);
    const auto offset = static_cast<std::size_t>(begin) * *inner_stride;
    for (std::size_t outer = 0; outer < *outer_count; ++outer) {
        std::copy_n(flat_input.data.begin() + static_cast<std::ptrdiff_t>(outer * input_axis_span + offset),
                    copy_count,
                    out.data.begin() + static_cast<std::ptrdiff_t>(outer * copy_count));
    }
    return out;
}

std::optional<RuntimeTensor> ExecuteConcat(const std::vector<RuntimeTensor>& inputs,
                                           const int axis,
                                           std::string* error_message) {
    if (inputs.empty()) {
        if (error_message != nullptr) {
            *error_message = "nn.pack expects at least 1 operand";
        }
        return std::nullopt;
    }

    std::vector<RuntimeTensor> flat_inputs;
    flat_inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        flat_inputs.push_back(ConvertLayout(input, LayoutKind::Flat));
    }

    const auto& first = flat_inputs.front();
    const auto rank = first.shape.size();
    if (rank == 0 || axis < 0 || axis >= static_cast<int>(rank)) {
        if (error_message != nullptr) {
            *error_message = "nn.pack pack_axis out of range";
        }
        return std::nullopt;
    }

    RuntimeTensor output;
    output.dtype = first.dtype;
    output.layout = LayoutKind::Flat;
    output.shape = first.shape;
    output.shape[static_cast<std::size_t>(axis)] = 0;

    for (const auto& input : flat_inputs) {
        if (input.dtype != first.dtype || input.shape.size() != rank) {
            if (error_message != nullptr) {
                *error_message = "nn.pack input metadata mismatch";
            }
            return std::nullopt;
        }
        for (std::size_t dim = 0; dim < rank; ++dim) {
            if (dim == static_cast<std::size_t>(axis)) {
                continue;
            }
            if (input.shape[dim] != first.shape[dim]) {
                if (error_message != nullptr) {
                    *error_message = "nn.pack non-concat dimensions must match";
                }
                return std::nullopt;
            }
        }
        if (input.data.size() != NumElements(input.shape)) {
            if (error_message != nullptr) {
                *error_message = "nn.pack input storage size does not match shape";
            }
            return std::nullopt;
        }
        output.shape[static_cast<std::size_t>(axis)] += input.shape[static_cast<std::size_t>(axis)];
    }

    const auto inner_stride = ProductShapeRange(output.shape, static_cast<std::size_t>(axis) + 1, output.shape.size());
    const auto outer_count = ProductShapeRange(output.shape, 0, static_cast<std::size_t>(axis));
    if (!inner_stride || !outer_count) {
        if (error_message != nullptr) {
            *error_message = "nn.pack received invalid runtime shape";
        }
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

bool Fail(RuntimeErrorKind kind, std::string message, CpuExecutionResult* result) {
    if (result != nullptr) {
        result->error_kind = kind;
        result->error_message = std::move(message);
        result->diagnostics.push_back(result->error_message);
    }
    return false;
}

bool Require(bool condition, RuntimeErrorKind kind, std::string message, CpuExecutionResult* result) {
    if (!condition && result != nullptr) {
        Fail(kind, std::move(message), result);
    }
    return condition;
}

bool HasValue(const CpuExecutionResult& result, const int value_id) {
    return result.values_by_id.find(value_id) != result.values_by_id.end();
}

const RuntimeTensor* TryGetValue(const CpuExecutionResult& result, const int value_id) {
    const auto buf_it = result.buffer_by_value_id.find(value_id);
    if (buf_it != result.buffer_by_value_id.end()) {
        const auto pool_it = result.buffer_pool.find(buf_it->second);
        if (pool_it != result.buffer_pool.end()) {
            return &pool_it->second;
        }
    }
    const auto it = result.values_by_id.find(value_id);
    if (it == result.values_by_id.end()) {
        return nullptr;
    }
    return &it->second;
}

const RuntimeTensor* TryGetBufferValue(const CpuExecutionResult& result, const int value_id) {
    const auto buf_it = result.buffer_by_value_id.find(value_id);
    if (buf_it == result.buffer_by_value_id.end()) {
        return nullptr;
    }
    const auto pool_it = result.buffer_pool.find(buf_it->second);
    if (pool_it == result.buffer_pool.end()) {
        return nullptr;
    }
    return &pool_it->second;
}

void RecordBufferPlan(const enn::lowering::LoweredStructuredOp& op, CpuExecutionResult* result) {
    if (result == nullptr || op.result_id < 0 || op.buffer_id < 0) {
        return;
    }
    result->buffer_by_value_id[op.result_id] = op.buffer_id;
}

void RecordBufferPlanForShard(const enn::lowering::LoweredStructuredOp& op, CpuExecutionResult* result, int shard_index) {
    if (result == nullptr || op.result_id < 0 || op.buffer_id < 0) {
        return;
    }
    result->buffer_by_value_id[op.result_id + shard_index] = op.buffer_id + shard_index;
}

void UpdateBufferPool(RuntimeTensor&& value, const enn::lowering::LoweredStructuredOp& op, CpuExecutionResult* result) {
    if (result == nullptr || op.result_id < 0 || op.buffer_id < 0) {
        return;
    }
    result->buffer_pool[op.buffer_id] = std::move(value);

    std::size_t total = 0;
    for (const auto& kv : result->buffer_pool) {
        total += kv.second.data.size() * sizeof(double);
    }
    if (total > result->peak_buffer_pool_bytes) {
        result->peak_buffer_pool_bytes = total;
    }
}

bool ValidateBufferPlan(const enn::lowering::LoweredStructuredOp& op, const CpuExecutionResult& current, CpuExecutionResult* result) {
    if (op.result_id < 0 || op.buffer_id < 0 || op.alias_operand_index < 0) {
        return true;
    }
    if (op.alias_operand_index >= static_cast<int>(op.operands.size())) {
        return Fail(RuntimeErrorKind::BufferPlanViolation, "buffer alias operand index out of range", result);
    }
    const int operand_id = op.operands[static_cast<std::size_t>(op.alias_operand_index)];
    const auto buffer_it = current.buffer_by_value_id.find(operand_id);
    if (buffer_it == current.buffer_by_value_id.end()) {
        return Fail(RuntimeErrorKind::BufferPlanViolation, "buffer alias source is missing", result);
    }
    if (buffer_it->second != op.buffer_id) {
        return Fail(RuntimeErrorKind::BufferPlanViolation, "buffer alias does not match source buffer", result);
    }
    return true;
}

} // namespace

namespace enn::runtime {

std::size_t RuntimeTensor::NumElements() const {
    return ::NumElements(shape);
}

CpuExecutionResult CpuExecutor::Execute(const lowering::LoweredStructuredFunction& function,
                                        const std::unordered_map<std::string, RuntimeTensor>& inputs,
                                        const CpuExecutorOptions& options) const {
    CpuExecutionResult result;
    try {
        for (const auto& op : function.ops) {
            if (op.result_id < 0) {
                continue;
            }

            RuntimeTensor value;
            if (op.mnemonic == "nn.input") {
                const auto name = GetAttribute(op, "name");
                const auto it = inputs.find(name);
                if (it != inputs.end()) {
                    value = it->second;
                } else if (options.allow_generated_inputs && !options.require_all_inputs_bound) {
                    value = MakeGeneratedInput(op);
                } else {
                    Fail(RuntimeErrorKind::MissingInput, "missing runtime input: " + name, &result);
                    return result;
                }
                if (!ExpectTensorMeta(value, op, &result)) {
                    return result;
                }
            } else if (op.mnemonic == "nn.add") {
                if (!Require(op.operands.size() == 2, RuntimeErrorKind::InvalidFunction, "nn.add expects 2 operands", &result)) {
                    return result;
                }
                const auto* lhs = TryGetValue(result, op.operands[0]);
                const auto* rhs = TryGetValue(result, op.operands[1]);
                if (!Require(lhs != nullptr && rhs != nullptr, RuntimeErrorKind::InvalidFunction, "nn.add operand value is missing", &result)) {
                    return result;
                }
                if (!Require(HasSameMeta(*lhs, *rhs), RuntimeErrorKind::ShapeMismatch, "nn.add operand metadata mismatch", &result)) {
                    return result;
                }
                value = ExecuteAdd(*lhs, *rhs);
            } else if (op.mnemonic == "nn.exp") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, "nn.exp expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, "nn.exp operand value is missing", &result)) {
                    return result;
                }
                value = ExecuteExp(*input);
            } else if (op.mnemonic == "nn.transpose") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, "nn.transpose expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, "nn.transpose operand value is missing", &result)) {
                    return result;
                }
                if (!Require(input->shape.size() == 2, RuntimeErrorKind::ShapeMismatch, "nn.transpose currently supports rank-2 only", &result)) {
                    return result;
                }
                value = ExecuteTranspose(*input);
            } else if (op.mnemonic == "nn.matmul") {
                if (!Require(op.operands.size() == 2, RuntimeErrorKind::InvalidFunction, "nn.matmul expects 2 operands", &result)) {
                    return result;
                }
                const auto* lhs = TryGetValue(result, op.operands[0]);
                const auto* rhs = TryGetValue(result, op.operands[1]);
                if (!Require(lhs != nullptr && rhs != nullptr, RuntimeErrorKind::InvalidFunction, "nn.matmul operand value is missing", &result)) {
                    return result;
                }
                if (!Require(lhs->shape.size() == 2 && rhs->shape.size() == 2, RuntimeErrorKind::ShapeMismatch, "nn.matmul expects rank-2 operands", &result)) {
                    return result;
                }
                if (!Require(lhs->shape[1] == rhs->shape[0], RuntimeErrorKind::ShapeMismatch, "nn.matmul K dimension mismatch", &result)) {
                    return result;
                }
                value = ExecuteMatMul(*lhs, *rhs);
            } else if (op.mnemonic == "nn.reshape") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, "nn.reshape expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, "nn.reshape operand value is missing", &result)) {
                    return result;
                }
                value = ExecuteReshape(*input, ParseShape(GetAttribute(op, "target_shape")));
            } else if (op.mnemonic == "nn.shard") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, "nn.shard expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, "nn.shard operand value is missing", &result)) {
                    return result;
                }
                const int axis = std::stoi(GetAttribute(op, "shard_axis"));
                const int parts = std::stoi(GetAttribute(op, "shard_parts"));
                const int shard_id = HasAttribute(op, "shard_id") ? std::stoi(GetAttribute(op, "shard_id")) : -1;
                value = ExecuteShard(*input, axis, parts, shard_id);
            } else if (op.mnemonic == "nn.pack") {
                if (!Require(!op.operands.empty(), RuntimeErrorKind::InvalidFunction, "nn.pack expects at least 1 operand", &result)) {
                    return result;
                }
                std::vector<RuntimeTensor> pack_inputs;
                pack_inputs.reserve(op.operands.size());
                for (const int operand : op.operands) {
                    const auto* input = TryGetValue(result, operand);
                    if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, "nn.pack operand value is missing", &result)) {
                        return result;
                    }
                    pack_inputs.push_back(*input);
                }
                if (pack_inputs.size() == 1 && !HasAttribute(op, "pack_axis")) {
                    value = pack_inputs.front();
                } else {
                    if (!Require(HasAttribute(op, "pack_axis"),
                                 RuntimeErrorKind::InvalidFunction,
                                 "nn.pack with multiple operands requires pack_axis",
                                 &result)) {
                        return result;
                    }
                    std::string error_message;
                    auto packed = ExecuteConcat(pack_inputs, std::stoi(GetAttribute(op, "pack_axis")), &error_message);
                    if (!Require(packed.has_value(), RuntimeErrorKind::ShapeMismatch, error_message, &result)) {
                        return result;
                    }
                    value = std::move(*packed);
                }
            } else if (op.mnemonic == "nn.unpack") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, op.mnemonic + " expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, op.mnemonic + " operand value is missing", &result)) {
                    return result;
                }
                if (op.result_count > 1) {
                    // Variadic unpack: produce N shards
                    if (!Require(HasAttribute(op, "unpack_axis") && HasAttribute(op, "unpack_parts"),
                                 RuntimeErrorKind::InvalidFunction,
                                 "variadic nn.unpack requires unpack_axis and unpack_parts",
                                 &result)) {
                        return result;
                    }
                    const int axis = std::stoi(GetAttribute(op, "unpack_axis"));
                    const int parts = std::stoi(GetAttribute(op, "unpack_parts"));
                    for (int i = 0; i < parts; ++i) {
                        RuntimeTensor shard = ExecuteShard(*input, axis, parts, i);
                        shard = ApplyDeclaredLayout(shard, op);
                        RecordBufferPlanForShard(op, &result, i);
                        result.values_by_id.emplace(op.result_id + i, std::move(shard));
                        if (op.buffer_id >= 0) {
                            result.buffer_pool[op.buffer_id + i] = result.values_by_id.at(op.result_id + i);
                            std::size_t total = 0;
                            for (const auto& kv : result.buffer_pool) { total += kv.second.data.size() * sizeof(double); }
                            if (total > result.peak_buffer_pool_bytes) { result.peak_buffer_pool_bytes = total; }
                        }
                    }
                    continue;  // skip normal single-value post-processing
                } else if (HasAttribute(op, "unpack_axis") || HasAttribute(op, "unpack_parts") || HasAttribute(op, "unpack_index")) {
                    if (!Require(HasAttribute(op, "unpack_axis") && HasAttribute(op, "unpack_parts") &&
                                     HasAttribute(op, "unpack_index"),
                                 RuntimeErrorKind::InvalidFunction,
                                 "nn.unpack indexed split requires unpack_axis, unpack_parts and unpack_index",
                                 &result)) {
                        return result;
                    }
                    value = ExecuteShard(*input,
                                         std::stoi(GetAttribute(op, "unpack_axis")),
                                         std::stoi(GetAttribute(op, "unpack_parts")),
                                         std::stoi(GetAttribute(op, "unpack_index")));
                } else {
                    value = *input;
                }
            } else if (op.mnemonic == "nn.tuple_get") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction,
                             op.mnemonic + " expects 1 operand", &result)) return result;
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction,
                             op.mnemonic + " operand value is missing", &result)) return result;
                value = *input;
            } else if (op.mnemonic == "nn.reshard") {
                if (!Require(op.operands.size() == 1, RuntimeErrorKind::InvalidFunction, op.mnemonic + " expects 1 operand", &result)) {
                    return result;
                }
                const auto* input = TryGetValue(result, op.operands[0]);
                if (!Require(input != nullptr, RuntimeErrorKind::InvalidFunction, op.mnemonic + " operand value is missing", &result)) {
                    return result;
                }
                value = *input;
            } else {
                Fail(RuntimeErrorKind::UnsupportedOp, "unsupported runtime op: " + op.mnemonic, &result);
                return result;
            }

            value = ApplyDeclaredLayout(value, op);
            if (!ExpectTensorMeta(value, op, &result)) {
                return result;
            }
            if (!ValidateBufferPlan(op, result, &result)) {
                return result;
            }
            RecordBufferPlan(op, &result);
            result.values_by_id.emplace(op.result_id, std::move(value));
            if (op.buffer_id >= 0) {
                result.buffer_pool[op.buffer_id] = result.values_by_id.at(op.result_id);
                std::size_t total = 0;
                for (const auto& kv : result.buffer_pool) {
                    total += kv.second.data.size() * sizeof(double);
                }
                if (total > result.peak_buffer_pool_bytes) {
                    result.peak_buffer_pool_bytes = total;
                }
            }
        }

        if (function.root_value_id >= 0) {
            const RuntimeTensor* root_value = TryGetValue(result, function.root_value_id);
            if (root_value == nullptr) {
                Fail(RuntimeErrorKind::RootValueMissing, "runtime root value is missing", &result);
                return result;
            }
            result.output = *root_value;
        }
        if (options.validate_output_tensor) {
            if (!options.expected_output_shape.empty() && result.output.shape != options.expected_output_shape) {
                Fail(RuntimeErrorKind::ShapeMismatch, "runtime output shape validation failed", &result);
                return result;
            }
            if (options.expected_output_dtype != DTypeKind::Unknown && result.output.dtype != options.expected_output_dtype) {
                Fail(RuntimeErrorKind::DTypeMismatch, "runtime output dtype validation failed", &result);
                return result;
            }
        }
    } catch (const std::exception& ex) {
        Fail(RuntimeErrorKind::InvalidFunction, std::string("runtime execution exception: ") + ex.what(), &result);
        return result;
    }
    result.success = true;
    result.error_kind = RuntimeErrorKind::None;
    return result;
}

} // namespace enn::runtime
