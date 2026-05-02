#include "egraph_nncase/mlir/mlir_bridge.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"

#include "egraph_nncase/mlir/nn_backend.h"
#include "egraph_nncase/mlir/nn_dialect.h"
#include "egraph_nncase/mlir/nn_passes.h"

namespace {

using enn::lowering::LoweredStructuredAttribute;
using enn::lowering::LoweredStructuredFunction;
using enn::lowering::LoweredStructuredOp;

void AddStructuredOpAttributes(mlir::Builder& builder,
                               const LoweredStructuredOp& op,
                               llvm::SmallVectorImpl<mlir::NamedAttribute>& attrs);

void AddModuleMetadata(mlir::ModuleOp module,
                       mlir::Builder& builder,
                       const enn::mlir_bridge::ModuleBuildRequest& request);

void AddFunctionMetadata(mlir::func::FuncOp func,
                         mlir::Builder& builder,
                         const enn::mlir_bridge::ModuleBuildRequest& request,
                         const LoweredStructuredFunction& function);

bool IsIntegerListLiteral(const std::string& value) {
    return value.size() >= 2 && value.front() == '[' && value.back() == ']';
}

std::vector<std::int64_t> ParseIntegerListLiteral(const std::string& value) {
    std::vector<std::int64_t> values;
    if (!IsIntegerListLiteral(value)) {
        return values;
    }

    std::size_t cursor = 1;
    while (cursor + 1 < value.size()) {
        while (cursor + 1 < value.size() && (value[cursor] == ' ' || value[cursor] == ',')) {
            ++cursor;
        }
        if (cursor + 1 >= value.size() || value[cursor] == ']') {
            break;
        }

        std::size_t consumed = 0;
        const auto parsed = std::stoll(value.substr(cursor), &consumed);
        values.push_back(static_cast<std::int64_t>(parsed));
        cursor += consumed;
    }
    return values;
}

mlir::ArrayAttr BuildIntegerArrayAttr(mlir::Builder& builder, const std::vector<std::int64_t>& values) {
    std::vector<mlir::Attribute> attrs;
    attrs.reserve(values.size());
    for (const auto value : values) {
        attrs.push_back(builder.getI64IntegerAttr(value));
    }
    return builder.getArrayAttr(attrs);
}

mlir::Attribute BuildStringListAttr(mlir::Builder& builder, const std::string& value) {
    std::vector<mlir::Attribute> attrs;
    std::size_t cursor = 0;
    while (true) {
        const std::size_t begin = value.find('"', cursor);
        if (begin == std::string::npos) {
            break;
        }
        const std::size_t end = value.find('"', begin + 1);
        if (end == std::string::npos) {
            break;
        }
        attrs.push_back(builder.getStringAttr(value.substr(begin + 1, end - begin - 1)));
        cursor = end + 1;
    }
    return builder.getArrayAttr(attrs);
}

mlir::Attribute BuildStructuredAttr(mlir::Builder& builder, const LoweredStructuredAttribute& attr) {
    if (attr.literal) {
        if (attr.key == "shape" || attr.key == "target_shape" || attr.key == "tile") {
            return BuildIntegerArrayAttr(builder, ParseIntegerListLiteral(attr.value));
        }
        if (attr.key == "inputs") {
            return BuildStringListAttr(builder, attr.value);
        }
        if (attr.key == "shard_axis" || attr.key == "shard_parts" || attr.key == "shard_id" ||
            attr.key == "pack_axis" || attr.key == "pack_parts" || attr.key == "unpack_axis" ||
            attr.key == "unpack_parts" || attr.key == "unpack_index" || attr.key == "tile_m" ||
            attr.key == "tile_n" || attr.key == "tile_k") {
            return builder.getI64IntegerAttr(std::stoll(attr.value));
        }
    }
    return builder.getStringAttr(attr.value);
}

mlir::Type DTypeStringToType(mlir::Builder& builder, const std::string& dtype) {
    if (dtype == "f16") {
        return builder.getF16Type();
    }
    if (dtype == "f32") {
        return builder.getF32Type();
    }
    if (dtype == "i32") {
        return builder.getI32Type();
    }
    if (dtype == "i64") {
        return builder.getI64Type();
    }
    return {};
}

mlir::Type BuildResultType(mlir::Builder& builder, const LoweredStructuredOp& op) {
    if (op.result_id < 0) {
        return {};
    }

    std::vector<std::int64_t> shape;
    std::string dtype;
    for (const auto& attr : op.attributes) {
        if (attr.key == "shape") {
            shape = ParseIntegerListLiteral(attr.value);
        } else if (attr.key == "dtype") {
            dtype = attr.value;
        }
    }
    const auto element_type = DTypeStringToType(builder, dtype);
    if (!element_type) {
        return {};
    }
    return mlir::RankedTensorType::get(shape, element_type);
}

mlir::Type BuildShardResultType(mlir::Builder& builder, const LoweredStructuredOp& op, int shard_index,
                                mlir::RankedTensorType input_type) {
    if (!input_type) {
        return {};
    }
    std::vector<std::int64_t> shape(input_type.getShape().begin(), input_type.getShape().end());
    std::string dtype;
    int unpack_axis = -1;
    int unpack_parts = 0;
    for (const auto& attr : op.attributes) {
        if (attr.key == "dtype") {
            dtype = attr.value;
        } else if (attr.key == "unpack_axis") {
            unpack_axis = std::stoi(attr.value);
        } else if (attr.key == "unpack_parts") {
            unpack_parts = std::stoi(attr.value);
        }
    }
    const auto element_type = DTypeStringToType(builder, dtype);
    if (!element_type) {
        return {};
    }
    if (unpack_axis >= 0 && unpack_axis < static_cast<int>(shape.size()) && unpack_parts > 0) {
        const int64_t dim = shape[static_cast<std::size_t>(unpack_axis)];
        const int64_t begin = (dim * shard_index) / unpack_parts;
        const int64_t end = (dim * (shard_index + 1)) / unpack_parts;
        shape[static_cast<std::size_t>(unpack_axis)] = end - begin;
    }
    return mlir::RankedTensorType::get(shape, element_type);
}

mlir::Operation* PopulateModule(const enn::mlir_bridge::ModuleBuildRequest& request,
                                mlir::ModuleOp module,
                                std::vector<std::string>* diagnostics) {
    mlir::Builder builder(module.getContext());
    AddModuleMetadata(module, builder, request);

    const auto function_type = builder.getFunctionType(llvm::ArrayRef<mlir::Type>{}, llvm::ArrayRef<mlir::Type>{});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), request.entry_function, function_type);
    AddFunctionMetadata(func, builder, request, *request.structured_function);

    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());
    std::unordered_map<int, mlir::Value> values_by_result_id;

    for (const auto& structured_op : request.structured_function->ops) {
        llvm::SmallVector<mlir::Value, 4> operands;
        operands.reserve(structured_op.operands.size());
        for (const auto operand_id : structured_op.operands) {
            const auto value_it = values_by_result_id.find(operand_id);
            if (value_it == values_by_result_id.end()) {
                if (diagnostics != nullptr) {
                    diagnostics->push_back("mlir bridge failed: missing operand %" + std::to_string(operand_id) +
                                           " for op " + structured_op.mnemonic);
                }
                return nullptr;
            }
            operands.push_back(value_it->second);
        }

        mlir::OperationState state(op_builder.getUnknownLoc(),
                                   enn::mlir_bridge::HighOpNameForStructuredMnemonic(structured_op.mnemonic));
        state.addOperands(operands);
        if (structured_op.result_id >= 0) {
            if (structured_op.result_count > 1) {
                auto input_type = mlir::dyn_cast<mlir::RankedTensorType>(operands[0].getType());
                for (int r = 0; r < structured_op.result_count; ++r) {
                    const auto result_type = BuildShardResultType(builder, structured_op, r, input_type);
                    if (!result_type) {
                        if (diagnostics != nullptr) {
                            diagnostics->push_back("mlir bridge failed: unsupported or missing shape/dtype for op " +
                                                   structured_op.mnemonic);
                        }
                        return nullptr;
                    }
                    state.addTypes(result_type);
                }
            } else {
                const auto result_type = BuildResultType(builder, structured_op);
                if (!result_type) {
                    if (diagnostics != nullptr) {
                        diagnostics->push_back("mlir bridge failed: unsupported or missing shape/dtype for op " +
                                               structured_op.mnemonic);
                    }
                    return nullptr;
                }
                state.addTypes(result_type);
            }
        }

        llvm::SmallVector<mlir::NamedAttribute, 8> attrs;
        AddStructuredOpAttributes(builder, structured_op, attrs);
        state.addAttributes(attrs);

        auto* created = op_builder.create(state);
        if (structured_op.result_id >= 0) {
            for (int r = 0; r < structured_op.result_count; ++r) {
                values_by_result_id.emplace(structured_op.result_id + r, created->getResult(r));
            }
        }
    }

    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);
    return func.getOperation();
}

bool VerifyCurrentModule(mlir::ModuleOp module, std::vector<std::string>* diagnostics, const std::string& failure_prefix) {
    if (!enn::mlir_bridge::VerifyNNModule(module, diagnostics)) {
        if (diagnostics != nullptr) {
            diagnostics->push_back(failure_prefix + ": nn module boundary verification failed");
        }
        return false;
    }
    if (failed(mlir::verify(module))) {
        if (diagnostics != nullptr) {
            diagnostics->push_back(failure_prefix + ": module verification failed");
        }
        return false;
    }
    return true;
}

std::string PrintModule(mlir::ModuleOp module) {
    std::string printed;
    llvm::raw_string_ostream os(printed);
    module.print(os);
    os.flush();
    return printed;
}

void AddStructuredOpAttributes(mlir::Builder& builder,
                               const LoweredStructuredOp& op,
                               llvm::SmallVectorImpl<mlir::NamedAttribute>& attrs) {
    attrs.reserve(op.attributes.size() + 3);
    for (const auto& attr : op.attributes) {
        attrs.push_back(builder.getNamedAttr(attr.key, BuildStructuredAttr(builder, attr)));
    }
    if (op.result_id >= 0) {
        attrs.push_back(builder.getNamedAttr("result_id", builder.getI64IntegerAttr(op.result_id)));
    }
    if (op.buffer_id >= 0) {
        attrs.push_back(builder.getNamedAttr("buffer", builder.getI64IntegerAttr(op.buffer_id)));
    }
    if (op.alias_operand_index >= 0) {
        attrs.push_back(builder.getNamedAttr("alias_operand", builder.getI64IntegerAttr(op.alias_operand_index)));
    }
}

void AddModuleMetadata(mlir::ModuleOp module, mlir::Builder& builder, const enn::mlir_bridge::ModuleBuildRequest& request) {
    if (!request.emit_pipeline_metadata) {
        return;
    }
    module->setAttr("enn.extracted_plan", builder.getStringAttr(request.extracted_plan));
    module->setAttr("enn.distribution_plan", builder.getStringAttr(request.distribution_plan));
    module->setAttr("enn.schedule_plan", builder.getStringAttr(request.schedule_plan));
    module->setAttr("enn.target", builder.getStringAttr(request.target_description));
}

void AddFunctionMetadata(mlir::func::FuncOp func,
                         mlir::Builder& builder,
                         const enn::mlir_bridge::ModuleBuildRequest& request,
                         const LoweredStructuredFunction& function) {
    func->setAttr("enn.entry_function", builder.getStringAttr(request.entry_function));
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(function.root_value_id));
    if (request.has_selected_solution) {
        func->setAttr("enn.selected_eclasses", builder.getI64IntegerAttr(static_cast<std::int64_t>(request.selected_eclass_count)));
    }
    if (request.logical_root >= 0) {
        func->setAttr("enn.logical_root", builder.getI64IntegerAttr(request.logical_root));
    }
}

} // namespace

namespace enn::mlir_bridge {

namespace {

void AppendCompilationStageFailure(CompilationChainResult& result, const std::string& stage, const std::string& detail) {
    result.diagnostics.push_back("compilation chain failed at " + stage + ": " + detail);
}

void MirrorCompilationDiagnostics(CompilationChainResult& result) {
    result.mlir_diagnostics = result.diagnostics;
}

} // namespace

ModuleBuildResult BuildModuleText(const ModuleBuildRequest& request) {
    ModuleBuildResult result;
    if (request.structured_function == nullptr) {
        result.diagnostics.push_back("mlir bridge failed: structured_function is null");
        return result;
    }

    try {
        mlir::MLIRContext context;
        RegisterNNDialect(context);
        context.loadDialect<mlir::func::FuncDialect>();

        std::vector<std::string> bridge_diagnostics;
        mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
            std::string text;
            llvm::raw_string_ostream os(text);
            diagnostic.print(os);
            bridge_diagnostics.push_back(os.str());
            return mlir::success();
        });

        mlir::Builder builder(&context);
        auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
        if (PopulateModule(request, module, &bridge_diagnostics) == nullptr) {
            result.diagnostics = std::move(bridge_diagnostics);
            return result;
        }
        if (!VerifyCurrentModule(module, &bridge_diagnostics, "mlir bridge failed")) {
            result.diagnostics = std::move(bridge_diagnostics);
            return result;
        }

        if (!RunNNPassPipeline(module, &bridge_diagnostics)) {
            result.diagnostics = std::move(bridge_diagnostics);
            return result;
        }
        if (!VerifyCurrentModule(module, &bridge_diagnostics, "mlir bridge failed")) {
            result.diagnostics = std::move(bridge_diagnostics);
            return result;
        }

        result.success = true;
        result.used_real_mlir = true;
        result.printed_module = PrintModule(module);
        result.diagnostics = std::move(bridge_diagnostics);
        result.diagnostics.push_back("mlir bridge: constructed module via MLIRContext/ModuleOp");
        return result;
    } catch (const std::exception& ex) {
        result.diagnostics.push_back(std::string("mlir bridge failed: exception: ") + ex.what());
        return result;
    }
}

CompilationChainResult BuildCompilationChain(const ModuleBuildRequest& request,
                                             const std::unordered_map<std::string, runtime::RuntimeTensor>& inputs,
                                             const bool allow_generated_inputs) {
    CompilationChainResult result;
    if (request.structured_function == nullptr) {
        result.diagnostics.push_back("compilation chain failed: structured_function is null");
        return result;
    }

    try {
        mlir::MLIRContext context;
        RegisterNNDialect(context);
        context.loadDialect<mlir::func::FuncDialect>();

        mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
            std::string text;
            llvm::raw_string_ostream os(text);
            diagnostic.print(os);
            result.diagnostics.push_back(os.str());
            return mlir::success();
        });

        mlir::Builder builder(&context);
        auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
        if (PopulateModule(request, module, &result.diagnostics) == nullptr) {
            AppendCompilationStageFailure(result, "build-high", "module population failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        if (!VerifyCurrentModule(module, &result.diagnostics, "compilation chain failed")) {
            AppendCompilationStageFailure(result, "high-verify", "module verification failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        if (!RunNNPassPipeline(module, &result.diagnostics)) {
            AppendCompilationStageFailure(result, "high-pass", "nn pass pipeline failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        if (!VerifyCurrentModule(module, &result.diagnostics, "compilation chain failed")) {
            AppendCompilationStageFailure(result, "high-verify", "post-pass verification failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        result.high_mlir_text = PrintModule(module);

        if (!LowerNNHighToLow(module,
                              request.enable_pipeline_stage_defaulting,
                              request.enable_pipeline_stage_derivation,
                              request.fallback_to_main_on_pipeline_stage_derivation_failure,
                              &result.diagnostics)) {
            AppendCompilationStageFailure(result, "lowering", "nn.high->nn.low legality failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        if (!VerifyCurrentModule(module, &result.diagnostics, "compilation chain failed")) {
            result.diagnostics.push_back("nn.high->nn.low legality failed: post-lowering verify failed");
            AppendCompilationStageFailure(result, "low-verify", "post-lowering verification failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }
        result.low_mlir_text = PrintModule(module);

        const auto backend = mlir_backend::RunFakeBackend(module, inputs, allow_generated_inputs);
        result.diagnostics.insert(result.diagnostics.end(), backend.diagnostics.begin(), backend.diagnostics.end());
        if (!backend.success) {
            AppendCompilationStageFailure(result, "backend", "fake backend execution failed");
            MirrorCompilationDiagnostics(result);
            return result;
        }

        result.success = true;
        result.used_real_mlir = true;
        result.used_fake_backend = true;
        result.backend_text = backend.emitted_text;
        result.backend_output = backend.output;
        MirrorCompilationDiagnostics(result);
        return result;
    } catch (const std::exception& ex) {
        result.diagnostics.push_back(std::string("compilation chain failed: exception: ") + ex.what());
        MirrorCompilationDiagnostics(result);
        return result;
    }
}

} // namespace enn::mlir_bridge
