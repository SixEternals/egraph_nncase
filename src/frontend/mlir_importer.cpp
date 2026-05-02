#include "egraph_nncase/frontend/mlir_importer.h"

#include "llvm/ADT/DenseMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "egraph_nncase/mlir/nn_dialect.h"

namespace enn::frontend {
namespace {

DTypeKind MlirTypeToDType(mlir::Type t) {
    if (auto tt = mlir::dyn_cast<mlir::RankedTensorType>(t))
        t = tt.getElementType();
    return t.isF32() ? DTypeKind::Float32 : DTypeKind::Float32;
}

int AddOpToGraph(ir::LogicalGraph* graph, OpKind op, const std::vector<int>& inputs,
                 const std::string& name, mlir::RankedTensorType out_type, LayoutKind layout) {
    ir::AddNodeRequest req;
    req.op = op;
    req.inputs = inputs;
    req.name = name;
    req.output_tensor.shape.assign(out_type.getShape().begin(), out_type.getShape().end());
    req.output_tensor.dtype = MlirTypeToDType(out_type);
    req.layout = layout;
    return graph->AddNodeEx(std::move(req)).node_id;
}

} // namespace

MlirImporter::MlirImporter() {
    enn::mlir_bridge::RegisterNNDialect(context_);
    context_.loadDialect<mlir::func::FuncDialect>();
    context_.loadDialect<mlir::arith::ArithDialect>();
    context_.loadDialect<mlir::complex::ComplexDialect>();
    context_.loadDialect<mlir::linalg::LinalgDialect>();
    context_.loadDialect<mlir::math::MathDialect>();
    context_.loadDialect<mlir::tensor::TensorDialect>();
}

MlirImportResult MlirImporter::Import(const MlirImportOptions& options) {
    MlirImportResult result;

    std::string error_messages;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& diag) {
        std::string message;
        llvm::raw_string_ostream os(message);
        diag.print(os);
        os.flush();
        if (!message.empty() && message.back() == '\n') message.pop_back();
        if (!error_messages.empty()) error_messages += "; ";
        error_messages += message;
    });

    auto module = mlir::parseSourceFile<mlir::ModuleOp>(options.source_path, &context_);
    if (!module) {
        result.diagnostics.push_back("mlir parse failed: " + error_messages);
        return result;
    }

    if (mlir::failed(mlir::verify(*module))) {
        result.diagnostics.push_back("mlir module verification failed");
        return result;
    }

    // Find the main function
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    if (!func) {
        // Try the first function
        auto funcs = module->getOps<mlir::func::FuncOp>();
        if (funcs.begin() == funcs.end()) {
            result.diagnostics.push_back("no func.func found in module");
            return result;
        }
        func = *funcs.begin();
    }

    // Build LogicalGraph from the function body
    ir::LogicalGraph graph;
    llvm::DenseMap<mlir::Value, int> value_map;

    // Add input nodes for function arguments
    for (auto arg : func.getArguments()) {
        auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType());
        if (!tensor_type) {
            result.diagnostics.push_back("function argument is not a ranked tensor");
            return result;
        }
        ir::AddNodeRequest req;
        req.op = OpKind::Input;
        req.name = "arg";
        req.output_tensor.shape.assign(tensor_type.getShape().begin(), tensor_type.getShape().end());
        req.output_tensor.dtype = tensor_type.getElementType().isF32() ? DTypeKind::Float32 :
                                   tensor_type.getElementType().isF64() ? DTypeKind::Float32 :
                                   DTypeKind::Float32;
        req.layout = LayoutKind::Flat;
        int id = graph.AddNodeEx(std::move(req)).node_id;
        value_map[arg] = id;
    }

    // Walk the function body and map ops
    for (auto& op : func.getBody().front().without_terminator()) {
        // linalg.matmul → nn.high.matmul
        if (auto matmul = mlir::dyn_cast<mlir::linalg::MatmulOp>(op)) {
            auto lhs = matmul.getInputs()[0];
            auto rhs = matmul.getInputs()[1];
            auto out = matmul.getResult(0);
            auto lhs_it = value_map.find(lhs);
            auto rhs_it = value_map.find(rhs);
            if (lhs_it == value_map.end() || rhs_it == value_map.end()) {
                result.diagnostics.push_back("matmul operand not found");
                return result;
            }
            auto out_type = mlir::dyn_cast<mlir::RankedTensorType>(out.getType());
            if (!out_type) { result.diagnostics.push_back("matmul result not ranked tensor"); return result; }
            int id = AddOpToGraph(&graph, OpKind::MatMul, {lhs_it->second, rhs_it->second},
                                  "matmul", out_type, LayoutKind::Blocked);
            value_map[out] = id;
            continue;
        }
        // linalg.add → nn.high.add
        if (auto add = mlir::dyn_cast<mlir::linalg::AddOp>(op)) {
            auto lhs = add.getInputs()[0];
            auto rhs = add.getInputs()[1];
            auto out = add.getResult(0);
            auto lhs_it = value_map.find(lhs);
            auto rhs_it = value_map.find(rhs);
            if (lhs_it == value_map.end() || rhs_it == value_map.end()) {
                result.diagnostics.push_back("add operand not found"); return result;
            }
            auto out_type = mlir::dyn_cast<mlir::RankedTensorType>(out.getType());
            if (!out_type) { result.diagnostics.push_back("add result not ranked tensor"); return result; }
            int id = AddOpToGraph(&graph, OpKind::Add, {lhs_it->second, rhs_it->second},
                                  "add", out_type, LayoutKind::Flat);
            value_map[out] = id;
            continue;
        }
        // math.exp → nn.high.exp
        if (auto exp = mlir::dyn_cast<mlir::math::ExpOp>(op)) {
            auto in = exp.getOperand();
            auto out = exp.getResult();
            auto in_it = value_map.find(in);
            if (in_it == value_map.end()) { result.diagnostics.push_back("exp operand not found"); return result; }
            auto out_type = mlir::dyn_cast<mlir::RankedTensorType>(out.getType());
            if (!out_type) { result.diagnostics.push_back("exp result not ranked tensor"); return result; }
            int id = AddOpToGraph(&graph, OpKind::Exp, {in_it->second},
                                  "exp", out_type, LayoutKind::Flat);
            value_map[out] = id;
            continue;
        }
        // linalg.transpose → nn.high.transpose
        if (auto transpose = mlir::dyn_cast<mlir::linalg::TransposeOp>(op)) {
            auto in = transpose.getInput();
            auto out = transpose.getResult()[0];
            auto in_it = value_map.find(in);
            if (in_it == value_map.end()) { result.diagnostics.push_back("transpose operand not found"); return result; }
            auto out_type = mlir::dyn_cast<mlir::RankedTensorType>(out.getType());
            if (!out_type) { result.diagnostics.push_back("transpose result not ranked tensor"); return result; }
            int id = AddOpToGraph(&graph, OpKind::Transpose, {in_it->second},
                                  "transpose", out_type, LayoutKind::Flat);
            value_map[out] = id;
            continue;
        }
        // tensor.reshape → nn.high.reshape (linalg generic with reshape pattern falls through)
        if (auto reshape = mlir::dyn_cast<mlir::tensor::ReshapeOp>(op)) {
            auto in = reshape.getSource();
            auto out = reshape.getResult();
            auto in_it = value_map.find(in);
            if (in_it == value_map.end()) { result.diagnostics.push_back("reshape operand not found"); return result; }
            auto out_type = mlir::dyn_cast<mlir::RankedTensorType>(out.getType());
            if (!out_type) { result.diagnostics.push_back("reshape result not ranked tensor"); return result; }
            int id = AddOpToGraph(&graph, OpKind::Reshape, {in_it->second},
                                  "reshape", out_type, LayoutKind::Flat);
            value_map[out] = id;
            continue;
        }
    }

    // Set root to the last produced value
    if (graph.size() > 0) {
        graph.set_root(static_cast<int>(graph.size()) - 1);
    }

    result.success = true;
    result.graph = std::move(graph);
    return result;
}

} // namespace enn::frontend
