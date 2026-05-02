#include "egraph_nncase/mlir/nn_dialect.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/ExtensibleDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"

namespace {

std::vector<std::int64_t> ParseShapeArray(mlir::Attribute attr) {
    std::vector<std::int64_t> values;
    const auto array = mlir::dyn_cast_or_null<mlir::ArrayAttr>(attr);
    if (!array) {
        return values;
    }
    values.reserve(array.size());
    for (const auto item : array) {
        const auto integer = mlir::dyn_cast<mlir::IntegerAttr>(item);
        if (!integer) {
            return {};
        }
        values.push_back(integer.getInt());
    }
    return values;
}

mlir::Type DTypeAttrToElementType(mlir::MLIRContext* context, mlir::Attribute attr) {
    const auto dtype = mlir::dyn_cast_or_null<mlir::StringAttr>(attr);
    if (!dtype) {
        return {};
    }

    const auto value = dtype.getValue();
    if (value == "f16") {
        return mlir::Float16Type::get(context);
    }
    if (value == "f32") {
        return mlir::Float32Type::get(context);
    }
    if (value == "i32") {
        return mlir::IntegerType::get(context, 32);
    }
    if (value == "i64") {
        return mlir::IntegerType::get(context, 64);
    }
    return {};
}

bool HasStringAttr(mlir::Operation* op, const std::string_view name) {
    return mlir::isa_and_nonnull<mlir::StringAttr>(op->getAttr(name));
}

bool HasIntegerAttr(mlir::Operation* op, const std::string_view name) {
    return mlir::isa_and_nonnull<mlir::IntegerAttr>(op->getAttr(name));
}

bool HasArrayAttr(mlir::Operation* op, const std::string_view name) {
    return mlir::isa_and_nonnull<mlir::ArrayAttr>(op->getAttr(name));
}

std::optional<std::int64_t> GetOptionalIntegerAttr(mlir::Operation* op, const std::string_view name) {
    const auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    if (!attr) {
        return std::nullopt;
    }
    return attr.getInt();
}

mlir::LogicalResult VerifyOptionalIntegerAttrType(mlir::Operation* op, const std::string_view name) {
    if (name.empty() || op->getAttr(name) == nullptr || HasIntegerAttr(op, name)) {
        return mlir::success();
    }
    return op->emitOpError() << "'" << name << "' must be an integer attribute";
}

bool HasAnyLowTileAttr(mlir::Operation* op) {
    return HasIntegerAttr(op, "tile_m") || HasIntegerAttr(op, "tile_n") || HasIntegerAttr(op, "tile_k") ||
           mlir::isa_and_nonnull<mlir::ArrayAttr>(op->getAttr("tile"));
}

bool HasAllowedPipelineStage(const std::string_view value) {
    return value == "prologue" || value == "main" || value == "epilogue";
}

mlir::LogicalResult VerifyBufferAttrs(mlir::Operation* op, const bool allow_buffer_attrs) {
    const auto buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto alias_operand = op->getAttrOfType<mlir::IntegerAttr>("alias_operand");

    if (!allow_buffer_attrs && (buffer || alias_operand)) {
        return op->emitOpError() << "must not carry buffer planning attributes";
    }
    if (!buffer && !alias_operand) {
        return mlir::success();
    }
    if (!buffer) {
        return op->emitOpError() << "alias_operand requires integer attribute 'buffer'";
    }
    if (buffer.getInt() < 0) {
        return op->emitOpError() << "'buffer' must be non-negative";
    }
    if (!alias_operand) {
        return mlir::success();
    }
    if (alias_operand.getInt() < 0 || alias_operand.getInt() >= op->getNumOperands()) {
        return op->emitOpError() << "'alias_operand' must reference a valid operand index";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyCommonTensorOp(mlir::Operation* op) {
    static const std::array<std::string_view, 6> required = {"name", "shape", "dtype", "layout", "sbp", "domain"};
    for (const auto key : required) {
        if (!HasStringAttr(op, key) && key != std::string_view("shape")) {
            return op->emitOpError() << "requires string attribute '" << key << "'";
        }
        if (key == std::string_view("shape") && !HasArrayAttr(op, key)) {
            return op->emitOpError() << "requires array attribute 'shape'";
        }
    }
    if (!HasIntegerAttr(op, "result_id")) {
        return op->emitOpError() << "requires integer attribute 'result_id'";
    }
    if (op->getNumResults() != 1) {
        return op->emitOpError() << "expects exactly one result";
    }

    const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!ranked) {
        return op->emitOpError() << "expects ranked tensor result type";
    }

    const auto expected_shape = ParseShapeArray(op->getAttr("shape"));
    if (expected_shape.empty() && mlir::cast<mlir::ArrayAttr>(op->getAttr("shape")).size() != 0) {
        return op->emitOpError() << "shape must be an integer array";
    }
    if (llvm::ArrayRef<std::int64_t>(expected_shape) != llvm::ArrayRef(ranked.getShape())) {
        return op->emitOpError() << "result type shape must match 'shape' attribute";
    }

    const auto element_type = DTypeAttrToElementType(op->getContext(), op->getAttr("dtype"));
    if (!element_type) {
        return op->emitOpError() << "dtype must be one of f16/f32/i32/i64";
    }
    if (ranked.getElementType() != element_type) {
        return op->emitOpError() << "result type element type must match 'dtype' attribute";
    }
    if (failed(VerifyBufferAttrs(op, /*allow_buffer_attrs=*/true))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowCommonTensorOp(mlir::Operation* op) {
    static const std::array<std::string_view, 4> required = {"shape", "dtype", "layout", "domain"};
    for (const auto key : required) {
        if (!HasStringAttr(op, key) && key != std::string_view("shape")) {
            return op->emitOpError() << "requires string attribute '" << key << "'";
        }
        if (key == std::string_view("shape") && !HasArrayAttr(op, key)) {
            return op->emitOpError() << "requires array attribute 'shape'";
        }
    }
    if (!HasIntegerAttr(op, "result_id")) {
        return op->emitOpError() << "requires integer attribute 'result_id'";
    }
    if (!HasIntegerAttr(op, "buffer")) {
        return op->emitOpError() << "requires integer attribute 'buffer'";
    }
    if (op->getNumResults() != 1) {
        return op->emitOpError() << "expects exactly one result";
    }
    const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!ranked) {
        return op->emitOpError() << "expects ranked tensor result type";
    }
    const auto expected_shape = ParseShapeArray(op->getAttr("shape"));
    if (expected_shape.empty() && mlir::cast<mlir::ArrayAttr>(op->getAttr("shape")).size() != 0) {
        return op->emitOpError() << "shape must be an integer array";
    }
    if (llvm::ArrayRef<std::int64_t>(expected_shape) != llvm::ArrayRef(ranked.getShape())) {
        return op->emitOpError() << "result type shape must match 'shape' attribute";
    }
    const auto element_type = DTypeAttrToElementType(op->getContext(), op->getAttr("dtype"));
    if (!element_type) {
        return op->emitOpError() << "dtype must be one of f16/f32/i32/i64";
    }
    if (ranked.getElementType() != element_type) {
        return op->emitOpError() << "result type element type must match 'dtype' attribute";
    }
    if (failed(VerifyBufferAttrs(op, /*allow_buffer_attrs=*/true))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowComputeCommonAttrs(mlir::Operation* op,
                                                const bool allow_distribution,
                                                const bool allow_tile,
                                                const bool allow_pipeline_stage) {
    if (failed(VerifyLowCommonTensorOp(op))) {
        return mlir::failure();
    }

    const auto distribution = op->getAttrOfType<mlir::StringAttr>("distribution");
    if (distribution) {
        if (!allow_distribution) {
            return op->emitOpError() << "must not carry 'distribution' attribute";
        }
        if (distribution.getValue().empty()) {
            return op->emitOpError() << "'distribution' attribute must not be empty";
        }
    }

    const auto tile = mlir::dyn_cast_or_null<mlir::ArrayAttr>(op->getAttr("tile"));
    const bool has_tile_triplet = HasIntegerAttr(op, "tile_m") && HasIntegerAttr(op, "tile_n") && HasIntegerAttr(op, "tile_k");
    if (tile && tile.size() != 3) {
        return op->emitOpError() << "'tile' must contain 3 integers";
    }
    if (HasAnyLowTileAttr(op) && !allow_tile) {
        return op->emitOpError() << "must not carry tile metadata attributes";
    }
    if ((HasIntegerAttr(op, "tile_m") || HasIntegerAttr(op, "tile_n") || HasIntegerAttr(op, "tile_k")) && !has_tile_triplet) {
        return op->emitOpError() << "tile scalar metadata must provide tile_m, tile_n and tile_k together";
    }
    if (has_tile_triplet) {
        const auto tile_m = op->getAttrOfType<mlir::IntegerAttr>("tile_m").getInt();
        const auto tile_n = op->getAttrOfType<mlir::IntegerAttr>("tile_n").getInt();
        const auto tile_k = op->getAttrOfType<mlir::IntegerAttr>("tile_k").getInt();
        if (tile_m <= 0 || tile_n <= 0 || tile_k <= 0) {
            return op->emitOpError() << "tile_m/tile_n/tile_k must all be > 0";
        }
    }
    const auto pipeline_stage = op->getAttrOfType<mlir::StringAttr>("pipeline_stage");
    if (!pipeline_stage) {
        return mlir::success();
    }
    if (!allow_pipeline_stage) {
        return op->emitOpError() << "must not carry 'pipeline_stage' attribute";
    }
    if (!HasAllowedPipelineStage(pipeline_stage.getValue())) {
        return op->emitOpError() << "'pipeline_stage' must be one of prologue/main/epilogue";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyInputOp(mlir::Operation* op) {
    if (failed(VerifyCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 0) {
        return op->emitOpError() << "nn.input expects 0 operands";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyUnaryTensorOp(mlir::Operation* op, const bool preserve_shape, const bool require_target_shape) {
    if (failed(VerifyCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 1) {
        return op->emitOpError() << "expects 1 operand";
    }
    const auto operand = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!operand) {
        return op->emitOpError() << "expects ranked tensor operand";
    }
    if (operand.getElementType() != result.getElementType()) {
        return op->emitOpError() << "operand/result element types must match";
    }
    if (preserve_shape && operand.getShape() != result.getShape()) {
        return op->emitOpError() << "operand/result shapes must match";
    }
    if (require_target_shape) {
        if (!HasArrayAttr(op, "target_shape")) {
            return op->emitOpError() << "requires array attribute 'target_shape'";
        }
        if (ParseShapeArray(op->getAttr("target_shape")) != ParseShapeArray(op->getAttr("shape"))) {
            return op->emitOpError() << "'target_shape' must match result 'shape'";
        }
    }
    return mlir::success();
}

mlir::LogicalResult VerifyHighShardOp(mlir::Operation* op) {
    if (failed(VerifyUnaryTensorOp(op, /*preserve_shape=*/false, /*require_target_shape=*/false))) {
        return mlir::failure();
    }
    if (!HasIntegerAttr(op, "shard_axis") || !HasIntegerAttr(op, "shard_parts")) {
        return op->emitOpError() << "requires integer attributes 'shard_axis' and 'shard_parts'";
    }
    if (failed(VerifyOptionalIntegerAttrType(op, "shard_id"))) {
        return mlir::failure();
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const auto axis = op->getAttrOfType<mlir::IntegerAttr>("shard_axis").getInt();
    const auto parts = op->getAttrOfType<mlir::IntegerAttr>("shard_parts").getInt();
    const auto shard_id = GetOptionalIntegerAttr(op, "shard_id");
    if (parts <= 0) {
        return op->emitOpError() << "'shard_parts' must be > 0";
    }
    if (shard_id && (*shard_id < 0 || *shard_id >= parts)) {
        return op->emitOpError() << "'shard_id' must satisfy 0 <= shard_id < shard_parts";
    }
    if (axis < 0 || axis >= input.getRank()) {
        return op->emitOpError() << "'shard_axis' must reference a valid tensor dimension";
    }
    if (input.getRank() != result.getRank()) {
        return op->emitOpError() << "input/result tensor ranks must match";
    }
    for (std::int64_t dim = 0; dim < input.getRank(); ++dim) {
        const auto input_dim = input.getShape()[dim];
        const auto result_dim = result.getShape()[dim];
        if (input_dim < 0 || result_dim < 0) {
            return op->emitOpError() << "nn.high.shard currently requires static tensor shapes";
        }
        if (dim == axis) {
            std::int64_t expected = (input_dim + parts - 1) / parts;
            if (shard_id) {
                const auto begin = (input_dim * *shard_id) / parts;
                const auto end = (input_dim * (*shard_id + 1)) / parts;
                expected = end - begin;
            }
            if (result_dim != expected) {
                return op->emitOpError() << "shard result dimension must match shard partition contract";
            }
        } else if (result_dim != input_dim) {
            return op->emitOpError() << "shard must preserve non-sharded dimensions";
        }
    }
    return mlir::success();
}

mlir::LogicalResult VerifyOptionalPartitionAttrs(mlir::Operation* op,
                                                 const std::string_view axis_name,
                                                 const std::string_view parts_name,
                                                 const std::string_view index_name,
                                                 const bool allow_index) {
    const auto axis = GetOptionalIntegerAttr(op, axis_name);
    const auto parts = GetOptionalIntegerAttr(op, parts_name);
    const auto index = allow_index ? GetOptionalIntegerAttr(op, index_name) : std::optional<std::int64_t>{};
    if (failed(VerifyOptionalIntegerAttrType(op, axis_name)) ||
        failed(VerifyOptionalIntegerAttrType(op, parts_name)) ||
        (allow_index && failed(VerifyOptionalIntegerAttrType(op, index_name)))) {
        return mlir::failure();
    }
    if (op->getAttr(axis_name) == nullptr && op->getAttr(parts_name) == nullptr &&
        (!allow_index || op->getAttr(index_name) == nullptr)) {
        return mlir::success();
    }
    if (!axis || !parts) {
        return op->emitOpError() << "partition metadata requires both axis and parts attributes";
    }
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (*axis < 0 || *axis >= result.getRank()) {
        return op->emitOpError() << "partition axis must reference a valid tensor dimension";
    }
    if (*parts <= 0) {
        return op->emitOpError() << "partition parts must be > 0";
    }
    if (index && (*index < 0 || *index >= *parts)) {
        return op->emitOpError() << "partition index must satisfy 0 <= index < parts";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyPackTensorContract(mlir::Operation* op, const unsigned data_operand_count) {
    if (data_operand_count < 1) {
        return op->emitOpError() << "nn.pack expects at least 1 input operand";
    }
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const auto pack_axis = GetOptionalIntegerAttr(op, "pack_axis");
    const auto pack_parts = GetOptionalIntegerAttr(op, "pack_parts");
    if (failed(VerifyOptionalIntegerAttrType(op, "pack_axis")) ||
        failed(VerifyOptionalIntegerAttrType(op, "pack_parts"))) {
        return mlir::failure();
    }

    if (data_operand_count == 1 && !pack_axis && !pack_parts) {
        const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
        if (!input) {
            return op->emitOpError() << "nn.pack expects ranked tensor input operands";
        }
        if (input != result) {
            return op->emitOpError() << "single-input pack without partition metadata must preserve tensor type";
        }
        return mlir::success();
    }

    if (!pack_axis) {
        return op->emitOpError() << "multi-input pack requires integer attribute 'pack_axis'";
    }
    if (*pack_axis < 0 || *pack_axis >= result.getRank()) {
        return op->emitOpError() << "'pack_axis' must reference a valid tensor dimension";
    }
    if (pack_parts && *pack_parts != static_cast<std::int64_t>(data_operand_count)) {
        return op->emitOpError() << "'pack_parts' must match the number of pack input operands";
    }

    std::int64_t axis_sum = 0;
    for (unsigned i = 0; i < data_operand_count; ++i) {
        const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(i).getType());
        if (!input) {
            return op->emitOpError() << "nn.pack expects ranked tensor input operands";
        }
        if (input.getRank() != result.getRank()) {
            return op->emitOpError() << "pack input/result ranks must match";
        }
        if (input.getElementType() != result.getElementType()) {
            return op->emitOpError() << "pack input/result element types must match";
        }
        for (std::int64_t dim = 0; dim < input.getRank(); ++dim) {
            const auto input_dim = input.getShape()[dim];
            const auto result_dim = result.getShape()[dim];
            if (input_dim < 0 || result_dim < 0) {
                return op->emitOpError() << "nn.pack currently requires static tensor shapes";
            }
            if (dim == *pack_axis) {
                axis_sum += input_dim;
            } else if (input_dim != result_dim) {
                return op->emitOpError() << "pack inputs must match result shape outside pack_axis";
            }
        }
    }
    if (result.getShape()[static_cast<std::size_t>(*pack_axis)] != axis_sum) {
        return op->emitOpError() << "pack result dimension on pack_axis must equal the sum of input dimensions";
    }
    return mlir::success();
}

bool HasUnpackPartitionAttrs(mlir::Operation* op) {
    return op->getAttr("unpack_axis") != nullptr || op->getAttr("unpack_parts") != nullptr ||
           op->getAttr("unpack_index") != nullptr;
}

mlir::LogicalResult VerifyIndexedUnpackTensorContract(mlir::Operation* op) {
    if (failed(VerifyOptionalPartitionAttrs(op,
                                            /*axis_name=*/"unpack_axis",
                                            /*parts_name=*/"unpack_parts",
                                            /*index_name=*/"unpack_index",
                                            /*allow_index=*/true))) {
        return mlir::failure();
    }
    if (!HasUnpackPartitionAttrs(op)) {
        return mlir::success();
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!input) {
        return op->emitOpError() << "nn.unpack expects ranked tensor input";
    }
    if (input.getRank() != result.getRank()) {
        return op->emitOpError() << "unpack input/result ranks must match";
    }
    if (input.getElementType() != result.getElementType()) {
        return op->emitOpError() << "unpack input/result element types must match";
    }
    const auto axis = op->getAttrOfType<mlir::IntegerAttr>("unpack_axis").getInt();
    const auto parts = op->getAttrOfType<mlir::IntegerAttr>("unpack_parts").getInt();
    const auto index = op->getAttrOfType<mlir::IntegerAttr>("unpack_index").getInt();
    for (std::int64_t dim = 0; dim < input.getRank(); ++dim) {
        const auto input_dim = input.getShape()[dim];
        const auto result_dim = result.getShape()[dim];
        if (input_dim < 0 || result_dim < 0) {
            return op->emitOpError() << "nn.unpack currently requires static tensor shapes";
        }
        if (dim == axis) {
            const auto begin = (input_dim * index) / parts;
            const auto end = (input_dim * (index + 1)) / parts;
            if (result_dim != end - begin) {
                return op->emitOpError() << "unpack result dimension must match indexed split partition";
            }
        } else if (result_dim != input_dim) {
            return op->emitOpError() << "unpack must preserve non-split dimensions";
        }
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowTupleGetOp(mlir::Operation* op);

mlir::LogicalResult VerifyHighPackOp(mlir::Operation* op) {
    if (failed(VerifyCommonTensorOp(op))) {
        return mlir::failure();
    }
    return VerifyPackTensorContract(op, op->getNumOperands());
}

bool IsVariadicUnpackOp(mlir::Operation* op) {
    return HasUnpackPartitionAttrs(op) && op->getAttr("unpack_index") == nullptr;
}

mlir::LogicalResult VerifyHighUnpackOp(mlir::Operation* op) {
    if (IsVariadicUnpackOp(op)) {
        if (op->getNumOperands() != 1) {
            return op->emitOpError() << "variadic unpack expects exactly 1 operand";
        }
        if (op->getNumResults() < 1) {
            return op->emitOpError() << "variadic unpack expects at least 1 result";
        }
        if (!HasStringAttr(op, "name") || !HasStringAttr(op, "dtype") ||
            !HasStringAttr(op, "layout") || !HasStringAttr(op, "sbp") ||
            !HasStringAttr(op, "domain") || !HasArrayAttr(op, "shape") ||
            !HasIntegerAttr(op, "result_id")) {
            return op->emitOpError() << "variadic unpack requires name/dtype/layout/sbp/domain/shape/result_id attrs";
        }
        const auto axis = op->getAttrOfType<mlir::IntegerAttr>("unpack_axis");
        const auto parts = op->getAttrOfType<mlir::IntegerAttr>("unpack_parts");
        if (!axis || !parts || parts.getInt() <= 0) {
            return op->emitOpError() << "variadic unpack requires valid unpack_axis and unpack_parts";
        }
        const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
        if (!input || input.getRank() == 0) {
            return op->emitOpError() << "variadic unpack expects ranked tensor input";
        }
        const int64_t ax = axis.getInt();
        if (ax < 0 || ax >= input.getRank()) {
            return op->emitOpError() << "unpack_axis out of range";
        }
        for (int i = 0; i < static_cast<int>(op->getNumResults()); ++i) {
            const auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(i).getType());
            if (!result || result.getRank() != input.getRank()) {
                return op->emitOpError() << "result " << i << " must be ranked tensor with matching rank";
            }
            const int64_t in_dim = input.getShape()[ax];
            const int64_t p = parts.getInt();
            const int64_t begin = (in_dim * i) / p;
            const int64_t end = (in_dim * (i + 1)) / p;
            if (result.getShape()[ax] != end - begin) {
                return op->emitOpError() << "result " << i << " shard axis dimension mismatch";
            }
        }
        return mlir::success();
    }
    if (failed(VerifyUnaryTensorOp(op, /*preserve_shape=*/!HasUnpackPartitionAttrs(op), /*require_target_shape=*/false))) {
        return mlir::failure();
    }
    return VerifyIndexedUnpackTensorContract(op);
}

mlir::LogicalResult VerifyMatMulOp(mlir::Operation* op) {
    if (failed(VerifyCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.matmul expects 2 operands";
    }
    const auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!lhs || !rhs) {
        return op->emitOpError() << "nn.matmul expects ranked tensor operands";
    }
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2) {
        return op->emitOpError() << "nn.matmul currently requires rank-2 tensors";
    }
    if (lhs.getShape()[1] != rhs.getShape()[0]) {
        return op->emitOpError() << "lhs/rhs K dimensions must match";
    }
    if (result.getShape()[0] != lhs.getShape()[0] || result.getShape()[1] != rhs.getShape()[1]) {
        return op->emitOpError() << "result shape must be [lhs.M, rhs.N]";
    }
    if (lhs.getElementType() != rhs.getElementType() || lhs.getElementType() != result.getElementType()) {
        return op->emitOpError() << "operand/result element types must match";
    }

    const auto tile = mlir::dyn_cast_or_null<mlir::ArrayAttr>(op->getAttr("tile"));
    const bool has_tile_triplet = HasIntegerAttr(op, "tile_m") && HasIntegerAttr(op, "tile_n") && HasIntegerAttr(op, "tile_k");
    if (tile && tile.size() != 3) {
        return op->emitOpError() << "'tile' must contain 3 integers";
    }
    if ((HasIntegerAttr(op, "tile_m") || HasIntegerAttr(op, "tile_n") || HasIntegerAttr(op, "tile_k")) && !has_tile_triplet) {
        return op->emitOpError() << "tile scalar metadata must provide tile_m, tile_n and tile_k together";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyAddOp(mlir::Operation* op) {
    if (failed(VerifyCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.add expects 2 operands";
    }
    const auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!lhs || !rhs) {
        return op->emitOpError() << "nn.add expects ranked tensor operands";
    }
    if (lhs != rhs || lhs != result) {
        return op->emitOpError() << "operand/result tensor types must match";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyDistributionOp(mlir::Operation* op) {
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.distribution expects 2 operands";
    }
    if (op->getNumResults() != 0) {
        return op->emitOpError() << "nn.distribution must not produce results";
    }
    if (op->getAttr("result_id")) {
        return op->emitOpError() << "nn.distribution must not carry 'result_id'";
    }
    if (!HasStringAttr(op, "plan")) {
        return op->emitOpError() << "requires string attribute 'plan'";
    }
    if (failed(VerifyBufferAttrs(op, /*allow_buffer_attrs=*/false))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyTileLoopOp(mlir::Operation* op) {
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.tile_loop expects 2 operands";
    }
    if (op->getNumResults() != 0) {
        return op->emitOpError() << "nn.tile_loop must not produce results";
    }
    if (op->getAttr("result_id")) {
        return op->emitOpError() << "nn.tile_loop must not carry 'result_id'";
    }
    if (!HasIntegerAttr(op, "tile_m") || !HasIntegerAttr(op, "tile_n") || !HasIntegerAttr(op, "tile_k")) {
        return op->emitOpError() << "requires integer attributes 'tile_m', 'tile_n', 'tile_k'";
    }
    if (failed(VerifyBufferAttrs(op, /*allow_buffer_attrs=*/false))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowAllocOp(mlir::Operation* op) {
    if (failed(VerifyLowCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 0) {
        return op->emitOpError() << "nn.low.alloc expects 0 operands";
    }
    if (!HasStringAttr(op, "role")) {
        return op->emitOpError() << "requires string attribute 'role'";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowLoadOp(mlir::Operation* op) {
    if (failed(VerifyLowCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 1) {
        return op->emitOpError() << "nn.low.load expects 1 operand";
    }
    if (!HasStringAttr(op, "name")) {
        return op->emitOpError() << "requires string attribute 'name'";
    }
    const auto source = op->getOperand(0).getDefiningOp();
    if (!source || source->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "first operand must be produced by nn.low.alloc";
    }
    const auto source_buffer = source->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto load_buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    if (!source_buffer || !load_buffer || source_buffer.getInt() != load_buffer.getInt()) {
        return op->emitOpError() << "load buffer must match alloc buffer";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowMatMulOp(mlir::Operation* op) {
    if (op->getNumOperands() != 3) {
        return op->emitOpError() << "nn.low.matmul expects 3 operands";
    }
    const auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    const auto output_alloc = op->getOperand(2).getDefiningOp();
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!lhs || !rhs) {
        return op->emitOpError() << "nn.low.matmul expects ranked tensor value operands";
    }
    if (!output_alloc || output_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "third operand must be produced by nn.low.alloc";
    }
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2) {
        return op->emitOpError() << "nn.low.matmul currently requires rank-2 tensors";
    }
    if (lhs.getShape()[1] != rhs.getShape()[0]) {
        return op->emitOpError() << "lhs/rhs K dimensions must match";
    }
    if (result.getShape()[0] != lhs.getShape()[0] || result.getShape()[1] != rhs.getShape()[1]) {
        return op->emitOpError() << "result shape must be [lhs.M, rhs.N]";
    }
    const auto result_buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto alloc_buffer = output_alloc->getAttrOfType<mlir::IntegerAttr>("buffer");
    if (!result_buffer || !alloc_buffer || result_buffer.getInt() != alloc_buffer.getInt()) {
        return op->emitOpError() << "result buffer must match output alloc buffer";
    }
    if (failed(VerifyLowComputeCommonAttrs(op,
                                          /*allow_distribution=*/true,
                                          /*allow_tile=*/true,
                                          /*allow_pipeline_stage=*/true))) {
        return mlir::failure();
    }
    if (HasIntegerAttr(op, "tile_m")) {
        const auto tile_m = op->getAttrOfType<mlir::IntegerAttr>("tile_m").getInt();
        const auto tile_n = op->getAttrOfType<mlir::IntegerAttr>("tile_n").getInt();
        const auto tile_k = op->getAttrOfType<mlir::IntegerAttr>("tile_k").getInt();
        if (tile_m > lhs.getShape()[0] || tile_n > rhs.getShape()[1] || tile_k > lhs.getShape()[1]) {
            return op->emitOpError() << "tile_m/tile_n/tile_k must not exceed matmul M/N/K dimensions";
        }
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowAddOp(mlir::Operation* op) {
    if (op->getNumOperands() != 3) {
        return op->emitOpError() << "nn.low.add expects 3 operands";
    }
    const auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    const auto output_alloc = op->getOperand(2).getDefiningOp();
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!lhs || !rhs) {
        return op->emitOpError() << "nn.low.add expects ranked tensor value operands";
    }
    if (!output_alloc || output_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "third operand must be produced by nn.low.alloc";
    }
    if (lhs != rhs || lhs != result) {
        return op->emitOpError() << "operand/result tensor types must match";
    }
    if (failed(VerifyLowComputeCommonAttrs(op,
                                          /*allow_distribution=*/false,
                                          /*allow_tile=*/false,
                                          /*allow_pipeline_stage=*/false))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowUnaryOpWithAlloc(mlir::Operation* op,
                                              const std::string_view op_name,
                                              const bool preserve_shape,
                                              const std::optional<std::int64_t> required_rank = std::nullopt) {
    if (failed(VerifyLowCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << op_name << " expects 2 operands";
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto output_alloc = op->getOperand(1).getDefiningOp();
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!input) {
        return op->emitOpError() << op_name << " expects ranked tensor value input";
    }
    if (!output_alloc || output_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "second operand must be produced by nn.low.alloc";
    }
    const auto alloc_type = mlir::dyn_cast<mlir::RankedTensorType>(output_alloc->getResult(0).getType());
    if (!alloc_type || alloc_type != result) {
        return op->emitOpError() << "output alloc/result tensor types must match";
    }
    const auto result_buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto alloc_buffer = output_alloc->getAttrOfType<mlir::IntegerAttr>("buffer");
    if (!result_buffer || !alloc_buffer || result_buffer.getInt() != alloc_buffer.getInt()) {
        return op->emitOpError() << "result buffer must match output alloc buffer";
    }
    if (preserve_shape && input != result) {
        return op->emitOpError() << "input/result tensor types must match";
    }
    if (required_rank && (input.getRank() != *required_rank || result.getRank() != *required_rank)) {
        return op->emitOpError() << op_name << " currently requires rank-" << *required_rank << " tensors";
    }
    if (input.getElementType() != result.getElementType()) {
        return op->emitOpError() << "input/result element types must match";
    }
    const auto distribution = op->getAttrOfType<mlir::StringAttr>("distribution");
    if (distribution) {
        return op->emitOpError() << "must not carry 'distribution' attribute";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyHighTupleGetOp(mlir::Operation* op) {
    if (failed(VerifyUnaryTensorOp(op, /*preserve_shape=*/true, /*require_target_shape=*/false))) {
        return mlir::failure();
    }
    const auto idx = op->getAttrOfType<mlir::IntegerAttr>("tuple_index");
    if (!idx || idx.getInt() < 0) {
        return op->emitOpError() << "requires non-negative integer attribute 'tuple_index'";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowTupleGetOp(mlir::Operation* op) {
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.tuple_get", /*preserve_shape=*/true))) {
        return mlir::failure();
    }
    const auto idx = op->getAttrOfType<mlir::IntegerAttr>("tuple_index");
    if (!idx || idx.getInt() < 0) {
        return op->emitOpError() << "requires non-negative integer attribute 'tuple_index'";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowReshapeOp(mlir::Operation* op) {
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.reshape", /*preserve_shape=*/false))) {
        return mlir::failure();
    }
    if (!HasArrayAttr(op, "target_shape")) {
        return op->emitOpError() << "requires array attribute 'target_shape'";
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const auto target_shape = ParseShapeArray(op->getAttr("target_shape"));
    if (llvm::ArrayRef<std::int64_t>(target_shape) != llvm::ArrayRef(result.getShape())) {
        return op->emitOpError() << "'target_shape' must match result 'shape'";
    }
    std::int64_t input_elements = 1;
    for (const auto dim : input.getShape()) {
        input_elements *= dim;
    }
    std::int64_t result_elements = 1;
    for (const auto dim : result.getShape()) {
        result_elements *= dim;
    }
    if (input_elements != result_elements) {
        return op->emitOpError() << "reshape must preserve element count";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowExpOp(mlir::Operation* op) {
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.low.exp expects 2 operands";
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto output_alloc = op->getOperand(1).getDefiningOp();
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!input) {
        return op->emitOpError() << "nn.low.exp expects ranked tensor value input";
    }
    if (!output_alloc || output_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "second operand must be produced by nn.low.alloc";
    }
    const auto alloc_type = mlir::dyn_cast<mlir::RankedTensorType>(output_alloc->getResult(0).getType());
    if (!alloc_type || alloc_type != result) {
        return op->emitOpError() << "output alloc/result tensor types must match";
    }
    const auto result_buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto alloc_buffer = output_alloc->getAttrOfType<mlir::IntegerAttr>("buffer");
    if (!result_buffer || !alloc_buffer || result_buffer.getInt() != alloc_buffer.getInt()) {
        return op->emitOpError() << "result buffer must match output alloc buffer";
    }
    if (input != result) {
        return op->emitOpError() << "input/result tensor types must match";
    }
    if (input.getElementType() != result.getElementType()) {
        return op->emitOpError() << "input/result element types must match";
    }
    if (failed(VerifyLowComputeCommonAttrs(op,
                                          /*allow_distribution=*/false,
                                          /*allow_tile=*/false,
                                          /*allow_pipeline_stage=*/false))) {
        return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowTransposeOp(mlir::Operation* op) {
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.transpose", /*preserve_shape=*/false, /*required_rank=*/2))) {
        return mlir::failure();
    }
    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (result.getShape()[0] != input.getShape()[1] || result.getShape()[1] != input.getShape()[0]) {
        return op->emitOpError() << "transpose result shape must be [input.N, input.M]";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowShardOp(mlir::Operation* op) {
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.shard", /*preserve_shape=*/false))) {
        return mlir::failure();
    }

    if (!HasIntegerAttr(op, "shard_axis") || !HasIntegerAttr(op, "shard_parts")) {
        return op->emitOpError() << "requires integer attributes 'shard_axis' and 'shard_parts'";
    }
    if (failed(VerifyOptionalIntegerAttrType(op, "shard_id"))) {
        return mlir::failure();
    }

    const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const auto axis = op->getAttrOfType<mlir::IntegerAttr>("shard_axis").getInt();
    const auto parts = op->getAttrOfType<mlir::IntegerAttr>("shard_parts").getInt();
    const auto shard_id = GetOptionalIntegerAttr(op, "shard_id");
    if (input.getRank() != result.getRank()) {
        return op->emitOpError() << "input/result tensor ranks must match";
    }
    if (parts <= 0) {
        return op->emitOpError() << "'shard_parts' must be > 0";
    }
    if (axis < 0 || axis >= input.getRank()) {
        return op->emitOpError() << "'shard_axis' must reference a valid tensor dimension";
    }
    if (shard_id && (*shard_id < 0 || *shard_id >= parts)) {
        return op->emitOpError() << "'shard_id' must satisfy 0 <= shard_id < shard_parts";
    }

    for (std::int64_t dim = 0; dim < input.getRank(); ++dim) {
        const auto input_dim = input.getShape()[dim];
        const auto result_dim = result.getShape()[dim];
        if (input_dim < 0 || result_dim < 0) {
            return op->emitOpError() << "nn.low.shard currently requires static tensor shapes";
        }
        if (dim == axis) {
            std::int64_t expected = (input_dim + parts - 1) / parts;
            if (shard_id) {
                const auto begin = (input_dim * *shard_id) / parts;
                const auto end = (input_dim * (*shard_id + 1)) / parts;
                expected = end - begin;
            }
            if (result_dim != expected) {
                return op->emitOpError() << "shard result dimension must match shard partition contract";
            }
        } else if (result_dim != input_dim) {
            return op->emitOpError() << "shard must preserve non-sharded dimensions";
        }
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowReshardOp(mlir::Operation* op) {
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.reshard", /*preserve_shape=*/true))) {
        return mlir::failure();
    }
    const auto from_layout = op->getAttrOfType<mlir::StringAttr>("from_layout");
    const auto to_layout = op->getAttrOfType<mlir::StringAttr>("to_layout");
    if (!from_layout || !to_layout) {
        return op->emitOpError() << "requires string attributes 'from_layout' and 'to_layout'";
    }
    if (from_layout.getValue().empty() || to_layout.getValue().empty() ||
        from_layout.getValue() == "any" || to_layout.getValue() == "any") {
        return op->emitOpError() << "reshard requires explicit non-empty from/to layouts";
    }
    return mlir::success();
}

mlir::LogicalResult VerifyLowPackOp(mlir::Operation* op) {
    if (failed(VerifyLowCommonTensorOp(op))) {
        return mlir::failure();
    }
    if (op->getNumOperands() < 2) {
        return op->emitOpError() << "nn.low.pack expects at least 2 operands";
    }
    const auto output_alloc = op->getOperand(op->getNumOperands() - 1).getDefiningOp();
    const auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!output_alloc || output_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "last operand must be produced by nn.low.alloc";
    }
    const auto alloc_type = mlir::dyn_cast<mlir::RankedTensorType>(output_alloc->getResult(0).getType());
    if (!alloc_type || alloc_type != result) {
        return op->emitOpError() << "output alloc/result tensor types must match";
    }
    const auto result_buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
    const auto alloc_buffer = output_alloc->getAttrOfType<mlir::IntegerAttr>("buffer");
    if (!result_buffer || !alloc_buffer || result_buffer.getInt() != alloc_buffer.getInt()) {
        return op->emitOpError() << "result buffer must match output alloc buffer";
    }
    if (op->getAttrOfType<mlir::StringAttr>("distribution")) {
        return op->emitOpError() << "must not carry 'distribution' attribute";
    }
    return VerifyPackTensorContract(op, op->getNumOperands() - 1);
}

mlir::LogicalResult VerifyLowUnpackOp(mlir::Operation* op) {
    if (IsVariadicUnpackOp(op)) {
        const auto parts_attr = op->getAttrOfType<mlir::IntegerAttr>("unpack_parts");
        const int parts = parts_attr ? static_cast<int>(parts_attr.getInt()) : 0;
        if (parts <= 0) {
            return op->emitOpError() << "variadic unpack requires valid unpack_parts";
        }
        if (static_cast<int>(op->getNumOperands()) != 1 + parts) {
            return op->emitOpError() << "variadic low unpack expects 1 data + " << parts << " alloc operands";
        }
        if (static_cast<int>(op->getNumResults()) != parts) {
            return op->emitOpError() << "variadic low unpack expects " << parts << " results";
        }
        if (!HasStringAttr(op, "dtype") || !HasStringAttr(op, "layout") ||
            !HasStringAttr(op, "domain") || !HasArrayAttr(op, "shape") ||
            !HasIntegerAttr(op, "result_id")) {
            return op->emitOpError() << "variadic low unpack requires dtype/layout/domain/shape/result_id attrs";
        }
        const auto input = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
        if (!input) {
            return op->emitOpError() << "variadic low unpack expects ranked tensor input";
        }
        const auto axis_attr = op->getAttrOfType<mlir::IntegerAttr>("unpack_axis");
        if (!axis_attr) {
            return op->emitOpError() << "variadic low unpack requires unpack_axis";
        }
        const int64_t ax = axis_attr.getInt();
        if (ax < 0 || ax >= input.getRank()) {
            return op->emitOpError() << "unpack_axis out of range";
        }
        for (int i = 0; i < parts; ++i) {
            const auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(i).getType());
            if (!result || result.getRank() != input.getRank()) {
                return op->emitOpError() << "result " << i << " must be ranked tensor with matching rank";
            }
            const int64_t in_dim = input.getShape()[ax];
            const int64_t begin = (in_dim * i) / parts;
            const int64_t end = (in_dim * (i + 1)) / parts;
            if (result.getShape()[ax] != end - begin) {
                return op->emitOpError() << "result " << i << " shard axis dimension mismatch";
            }
            const auto alloc_op = op->getOperand(static_cast<unsigned>(1 + i)).getDefiningOp();
            if (!alloc_op || alloc_op->getName().getStringRef() != "nn.low.alloc") {
                return op->emitOpError() << "operand " << (1 + i) << " must be produced by nn.low.alloc";
            }
            const auto alloc_type = mlir::dyn_cast<mlir::RankedTensorType>(alloc_op->getResult(0).getType());
            if (!alloc_type || alloc_type != result) {
                return op->emitOpError() << "result " << i << " type must match its alloc";
            }
        }
        return mlir::success();
    }
    if (failed(VerifyLowUnaryOpWithAlloc(op, "nn.low.unpack", /*preserve_shape=*/!HasUnpackPartitionAttrs(op)))) {
        return mlir::failure();
    }
    return VerifyIndexedUnpackTensorContract(op);
}

mlir::LogicalResult VerifyLowStoreOp(mlir::Operation* op) {
    if (op->getNumOperands() != 2) {
        return op->emitOpError() << "nn.low.store expects 2 operands";
    }
    if (op->getNumResults() != 0) {
        return op->emitOpError() << "nn.low.store must not produce results";
    }
    if (op->getAttr("result_id")) {
        return op->emitOpError() << "nn.low.store must not carry 'result_id'";
    }
    if (failed(VerifyBufferAttrs(op, /*allow_buffer_attrs=*/false))) {
        return mlir::failure();
    }
    if (!HasStringAttr(op, "slot")) {
        return op->emitOpError() << "requires string attribute 'slot'";
    }
    const auto target_alloc = op->getOperand(0).getDefiningOp();
    const auto value = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    if (!target_alloc || target_alloc->getName().getStringRef() != "nn.low.alloc") {
        return op->emitOpError() << "first operand must be produced by nn.low.alloc";
    }
    if (!value) {
        return op->emitOpError() << "second operand must be a ranked tensor value";
    }
    const auto alloc_type = mlir::dyn_cast<mlir::RankedTensorType>(target_alloc->getResult(0).getType());
    if (!alloc_type || alloc_type != value) {
        return op->emitOpError() << "store alloc/value tensor types must match";
    }
    return mlir::success();
}

void RegisterDynamicOp(mlir::DynamicDialect* dialect,
                       const std::string& name,
                       mlir::OperationName::VerifyInvariantsFn verifier) {
    auto region_verifier = [](mlir::Operation*) { return mlir::success(); };
    dialect->registerDynamicOp(mlir::DynamicOpDefinition::get(name, dialect, std::move(verifier), std::move(region_verifier)));
}

} // namespace

namespace enn::mlir_bridge {

std::string HighOpNameForStructuredMnemonic(const std::string& structured_mnemonic) {
    if (structured_mnemonic.rfind("nn.", 0) == 0) {
        return "nn.high." + structured_mnemonic.substr(3);
    }
    return structured_mnemonic;
}

std::string LowOpNameForHighOpName(const std::string& high_op_name) {
    if (high_op_name.rfind("nn.high.", 0) == 0) {
        return "nn.low." + high_op_name.substr(8);
    }
    return high_op_name;
}

void RegisterNNDialect(mlir::MLIRContext& context) {
    auto* dialect = context.getOrLoadDynamicDialect("nn", [&](mlir::DynamicDialect* created) {
        RegisterDynamicOp(created, "high.input", VerifyInputOp);
        RegisterDynamicOp(created, "high.matmul", VerifyMatMulOp);
        RegisterDynamicOp(created, "high.exp", [](mlir::Operation* op) { return VerifyUnaryTensorOp(op, true, false); });
        RegisterDynamicOp(created, "high.add", VerifyAddOp);
        RegisterDynamicOp(created, "high.transpose", [](mlir::Operation* op) { return VerifyUnaryTensorOp(op, false, false); });
        RegisterDynamicOp(created, "high.reshape", [](mlir::Operation* op) { return VerifyUnaryTensorOp(op, false, true); });
        RegisterDynamicOp(created, "high.shard", VerifyHighShardOp);
        RegisterDynamicOp(created, "high.reshard", [](mlir::Operation* op) { return VerifyUnaryTensorOp(op, true, false); });
        RegisterDynamicOp(created, "high.pack", VerifyHighPackOp);
        RegisterDynamicOp(created, "high.unpack", VerifyHighUnpackOp);
        RegisterDynamicOp(created, "high.tuple_get", VerifyHighTupleGetOp);
        RegisterDynamicOp(created, "high.distribution", VerifyDistributionOp);
        RegisterDynamicOp(created, "high.tile_loop", VerifyTileLoopOp);
        RegisterDynamicOp(created, "low.alloc", VerifyLowAllocOp);
        RegisterDynamicOp(created, "low.load", VerifyLowLoadOp);
        RegisterDynamicOp(created, "low.matmul", VerifyLowMatMulOp);
        RegisterDynamicOp(created, "low.add", VerifyLowAddOp);
        RegisterDynamicOp(created, "low.exp", VerifyLowExpOp);
        RegisterDynamicOp(created, "low.reshape", VerifyLowReshapeOp);
        RegisterDynamicOp(created, "low.transpose", VerifyLowTransposeOp);
        RegisterDynamicOp(created, "low.shard", VerifyLowShardOp);
        RegisterDynamicOp(created, "low.reshard", VerifyLowReshardOp);
        RegisterDynamicOp(created, "low.pack", VerifyLowPackOp);
        RegisterDynamicOp(created, "low.unpack", VerifyLowUnpackOp);
        RegisterDynamicOp(created, "low.tuple_get", VerifyLowTupleGetOp);
        RegisterDynamicOp(created, "low.store", VerifyLowStoreOp);
    });
    (void)dialect;
}

bool VerifyNNModule(mlir::ModuleOp module, std::vector<std::string>* diagnostics) {
    const auto append = [&](const std::string& message) {
        if (diagnostics != nullptr) {
            diagnostics->push_back(message);
        }
    };

    bool ok = true;
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
        const auto root_attr = func->getAttrOfType<mlir::IntegerAttr>("enn.root_value");
        if (!root_attr) {
            append("nn verification failed: func.func missing 'enn.root_value'");
            ok = false;
            continue;
        }

        std::unordered_set<std::int64_t> result_ids;
        func.walk([&](mlir::Operation* op) {
            if (op == func.getOperation()) {
                return;
            }
            if (const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id")) {
                const auto inserted = result_ids.insert(result_id.getInt());
                if (!inserted.second) {
                    append("nn verification failed: duplicate 'result_id' detected in func.func");
                    ok = false;
                }
            }
        });

        if (result_ids.find(root_attr.getInt()) == result_ids.end()) {
            append("nn verification failed: 'enn.root_value' does not match any op result_id");
            ok = false;
        }
    }
    return ok;
}

} // namespace enn::mlir_bridge
