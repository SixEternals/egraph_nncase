#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "egraph_nncase/cost/cost_model.h"
#include "egraph_nncase/distribution/auto_distribution.h"
#include "egraph_nncase/egraph/egraph_engine.h"
#include "egraph_nncase/extract/extractor.h"
#include "egraph_nncase/frontend/frontend.h"
#include "egraph_nncase/frontend/mlir_importer.h"
#include <fstream>
#include "egraph_nncase/ir/ir_validator.h"
#include "egraph_nncase/ir/shape_inference.h"
#include "egraph_nncase/lowering/lowering_pipeline.h"
#include "egraph_nncase/mlir/nn_backend.h"
#include "egraph_nncase/mlir/mlir_bridge.h"
#include "egraph_nncase/mlir/nn_dialect.h"
#include "egraph_nncase/pipeline.h"
#include "egraph_nncase/rewrite/dataflow_rewrite_engine.h"
#include "egraph_nncase/rewrite/rewrite_engine.h"
#include "egraph_nncase/runtime/cpu_executor.h"
#include "egraph_nncase/schedule/auto_schedule.h"
#include "egraph_nncase/visualize/dot_exporter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

namespace {

bool AssertTrue(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
        return false;
    }
    return true;
}

bool AssertNear(double lhs, double rhs, double eps, const std::string& message) {
    if (std::abs(lhs - rhs) > eps) {
        std::cerr << "[FAIL] " << message << " lhs=" << lhs << " rhs=" << rhs << "\n";
        return false;
    }
    return true;
}

int CeilDiv(int value, int divisor) {
    return (value + divisor - 1) / divisor;
}

bool IsSplitOnAxis(enn::SbpKind sbp, int axis, int expected_axis) {
    return sbp == enn::SbpKind::Split && axis == expected_axis;
}

enn::ir::IRValidatorOptions MakeStrictValidatorOptions() {
    enn::ir::IRValidatorOptions options;
    options.require_known_shape = true;
    options.require_known_dtype = true;
    options.require_input_tensors_for_non_input = true;
    return options;
}

int FindNodeByName(const enn::ir::LogicalGraph& graph, const std::string& name) {
    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        if (graph.node(node_id).name == name) {
            return node_id;
        }
    }
    return -1;
}

enn::schedule::ScheduleProblem MakeLocalScheduleProblem(const enn::distribution::DistributionCandidate& distribution,
                                                        const enn::distribution::HardwareConfig& hardware,
                                                        int m,
                                                        int n,
                                                        int k) {
    enn::schedule::ScheduleProblem problem;
    problem.id = "test-local-matmul";
    problem.global_m = m;
    problem.global_n = n;
    problem.global_k = k;
    problem.local_m = m;
    problem.local_n = n;
    problem.local_k = k;
    problem.num_devices = std::max(1, hardware.num_devices);

    const bool split_m = IsSplitOnAxis(distribution.strategy.lhs, distribution.strategy.lhs_axis, 0) ||
                         IsSplitOnAxis(distribution.strategy.out, distribution.strategy.out_axis, 0);
    const bool split_n = IsSplitOnAxis(distribution.strategy.rhs, distribution.strategy.rhs_axis, 1) ||
                         IsSplitOnAxis(distribution.strategy.out, distribution.strategy.out_axis, 1);
    const bool split_k = IsSplitOnAxis(distribution.strategy.lhs, distribution.strategy.lhs_axis, 1) ||
                         IsSplitOnAxis(distribution.strategy.rhs, distribution.strategy.rhs_axis, 0);

    if (split_m) {
        problem.local_m = CeilDiv(m, problem.num_devices);
    }
    if (split_n) {
        problem.local_n = CeilDiv(n, problem.num_devices);
    }
    if (split_k) {
        problem.local_k = CeilDiv(k, problem.num_devices);
    }
    return problem;
}

bool TestTransposeRewrite() {
    enn::frontend::Frontend frontend;
    const auto graph = frontend.BuildTransposeStressGraph();

    enn::egraph::EGraphEngine egraph;
    if (egraph.ImportFromLogical(graph) < 0) {
        return false;
    }
    enn::rewrite::RewriteEngine rewrite;
    rewrite.RunPhase1TransposeRules(egraph);

    const auto& root = egraph.GetClassById(egraph.Find(egraph.root()));
    bool has_input = false;
    for (const auto& node : root.nodes) {
        if (node.op == enn::OpKind::Input) {
            has_input = true;
        }
    }
    return AssertTrue(has_input, "transpose(transpose(x)) should rewrite to x");
}

bool TestMlirImporterParsesEmptyFunction() {
    // Write a minimal .mlir file
    { std::ofstream f("/tmp/empty_func.mlir"); f << "func.func @main() {\n  return\n}\n"; }
    enn::frontend::MlirImporter importer;
    enn::frontend::MlirImportOptions options;
    options.source_path = "/tmp/empty_func.mlir";
    const auto result = importer.Import(options);
    return AssertTrue(result.success, "text parser should accept empty function");
}

bool TestMlirImporterParsesLinalgMatmul() {
    enn::frontend::MlirImporter importer;
    enn::frontend::MlirImportOptions options;
    options.source_path = "/root/code1/cpp/egraph_nncase/tests/fixtures/simple_matmul.mlir";
    const auto result = importer.Import(options);
    if (!AssertTrue(result.success, "text parser should parse linalg.matmul")) {
        for (const auto& d : result.diagnostics) std::cerr << "  diag: " << d << "\n";
        return false;
    }
    const auto& g = result.graph;
    if (!AssertTrue(g.size() == 4, "graph should have 4 nodes (3 inputs + 1 matmul)")) return false;
    if (!AssertTrue(g.node(0).op == enn::OpKind::Input &&
                    g.node(1).op == enn::OpKind::Input &&
                    g.node(2).op == enn::OpKind::Input,
                    "first three nodes should be inputs")) return false;
    return AssertTrue(g.node(3).op == enn::OpKind::MatMul &&
                          g.node(3).output_tensor.shape == std::vector<std::int64_t>({2, 4}),
                      "last node should be matmul[2x4]");
}

bool TestMlirImporterParsesLinalgAdd() {
    enn::frontend::MlirImporter importer;
    enn::frontend::MlirImportOptions opt;
    opt.source_path = "/root/code1/cpp/egraph_nncase/tests/fixtures/simple_add.mlir";
    auto r = importer.Import(opt);
    if (!AssertTrue(r.success, "parse linalg.add")) return false;
    const auto& g = r.graph;
    // 3 inputs + 1 add
    if (!AssertTrue(g.size() == 4, "4 nodes")) return false;
    return AssertTrue(g.node(3).op == enn::OpKind::Add &&
                      g.node(3).output_tensor.shape == std::vector<std::int64_t>({2, 3}),
                      "add[2x3]");
}

bool TestFrontendCaseCatalog() {
    enn::frontend::Frontend frontend;
    const auto cases = frontend.ListCases();
    enn::ir::IRValidator validator;
    const auto validator_options = MakeStrictValidatorOptions();
    if (!AssertTrue(cases.size() >= 5, "frontend should expose the expected case catalog")) {
        return false;
    }

    bool has_binary_unary_transpose = false;
    bool has_layout_conflict = false;
    bool has_attention_layout_conflict = false;
    for (const auto& entry : cases) {
        if (entry.kind == enn::frontend::FrontendCaseKind::BinaryUnaryTranspose) {
            has_binary_unary_transpose = true;
        } else if (entry.kind == enn::frontend::FrontendCaseKind::LayoutConflict) {
            has_layout_conflict = true;
        } else if (entry.kind == enn::frontend::FrontendCaseKind::AttentionLikeLayoutConflict) {
            has_attention_layout_conflict = true;
        }

        const auto graph = frontend.BuildCase(entry.kind);
        if (!AssertTrue(graph.size() > 0 && graph.root() >= 0, "frontend case should build a valid logical graph")) {
            return false;
        }
        const auto validation = validator.Validate(graph, validator_options);
        if (!AssertTrue(validation.success, "frontend case should pass strict IR validation: " + entry.name)) {
            return false;
        }
    }

    if (!AssertTrue(has_binary_unary_transpose, "frontend case catalog should include binary/unary + transpose")) {
        return false;
    }
    if (!AssertTrue(has_layout_conflict, "frontend case catalog should include layout conflict")) {
        return false;
    }
    if (!AssertTrue(has_attention_layout_conflict, "frontend case catalog should include attention-like layout conflict")) {
        return false;
    }

    const auto layout_conflict = frontend.BuildLayoutConflictGraph();
    const auto layout_validation = validator.Validate(layout_conflict, validator_options);
    if (!AssertTrue(layout_validation.success, "layout conflict graph should be semantically valid")) {
        return false;
    }
    bool has_pack = false;
    bool has_unpack = false;
    bool has_add = false;
    for (const auto& node : layout_conflict.nodes()) {
        has_pack = has_pack || node.op == enn::OpKind::Pack;
        has_unpack = has_unpack || node.op == enn::OpKind::Unpack;
        has_add = has_add || node.op == enn::OpKind::Add;
    }
    if (!AssertTrue(has_pack && has_unpack && has_add,
                    "layout conflict graph should include pack/unpack and a merge op")) {
        return false;
    }

    const int residual_mix_id = FindNodeByName(layout_conflict, "ResidualMix");
    if (!AssertTrue(residual_mix_id >= 0, "layout conflict graph should contain ResidualMix")) {
        return false;
    }
    const auto& residual_mix = layout_conflict.node(residual_mix_id);
    if (!AssertTrue(residual_mix.op == enn::OpKind::Add && residual_mix.inputs.size() == 2,
                    "ResidualMix should remain a binary merge")) {
        return false;
    }
    const auto& lhs = layout_conflict.node(residual_mix.inputs[0]).output_tensor;
    const auto& rhs = layout_conflict.node(residual_mix.inputs[1]).output_tensor;
    return AssertTrue(lhs.shape == rhs.shape && lhs.shape == residual_mix.output_tensor.shape,
                      "ResidualMix should merge shape-compatible flat and blocked paths");
}

enn::ir::LogicalTensor MakeTensor(std::vector<std::int64_t> shape, enn::DTypeKind dtype) {
    enn::ir::LogicalTensor tensor;
    tensor.shape = std::move(shape);
    tensor.dtype = dtype;
    return tensor;
}

enn::runtime::RuntimeTensor MakeRuntimeTensor(std::vector<std::int64_t> shape, std::vector<double> data) {
    enn::runtime::RuntimeTensor tensor;
    tensor.shape = std::move(shape);
    tensor.dtype = enn::DTypeKind::Float32;
    tensor.data = std::move(data);
    return tensor;
}

std::string ShapeLiteral(const std::vector<std::int64_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            text += ",";
        }
        text += std::to_string(shape[i]);
    }
    text += "]";
    return text;
}

std::vector<double> MakeSequenceData(const std::size_t count) {
    std::vector<double> data;
    data.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        data.push_back(1.0 + static_cast<double>(i));
    }
    return data;
}

enn::lowering::LoweredStructuredFunction MakeMatMulAddStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_chain_test";
    function.root_value_id = 3;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.buffer_id = 0;
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", "[2,2]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.buffer_id = 1;
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", "[2,2]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp matmul;
    matmul.result_id = 2;
    matmul.mnemonic = "nn.matmul";
    matmul.operands = {0, 1};
    matmul.buffer_id = 2;
    matmul.attributes.push_back({"name", "MM"});
    matmul.attributes.push_back({"shape", "[2,2]", true});
    matmul.attributes.push_back({"dtype", "f32"});
    matmul.attributes.push_back({"layout", "flat"});
    matmul.attributes.push_back({"sbp", "broadcast"});
    matmul.attributes.push_back({"domain", "semantic"});
    matmul.attributes.push_back({"tile_m", "2", true});
    matmul.attributes.push_back({"tile_n", "2", true});
    matmul.attributes.push_back({"tile_k", "2", true});
    function.ops.push_back(std::move(matmul));

    enn::lowering::LoweredStructuredOp add;
    add.result_id = 3;
    add.mnemonic = "nn.add";
    add.operands = {2, 2};
    add.buffer_id = 3;
    add.attributes.push_back({"name", "Residual"});
    add.attributes.push_back({"shape", "[2,2]", true});
    add.attributes.push_back({"dtype", "f32"});
    add.attributes.push_back({"layout", "flat"});
    add.attributes.push_back({"sbp", "broadcast"});
    add.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(add));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeMatMulStructuredFunctionWithTile(const int tile_m,
                                                                             const int tile_n,
                                                                             const int tile_k) {
    auto function = MakeMatMulAddStructuredFunction();
    function.root_value_id = 2;
    function.ops.pop_back();
    function.ops[2].attributes.erase(
        std::remove_if(function.ops[2].attributes.begin(),
                       function.ops[2].attributes.end(),
                       [](const enn::lowering::LoweredStructuredAttribute& attr) {
                           return attr.key == "tile_m" || attr.key == "tile_n" || attr.key == "tile_k";
                       }),
        function.ops[2].attributes.end());
    function.ops[2].attributes.push_back({"tile_m", std::to_string(tile_m), true});
    function.ops[2].attributes.push_back({"tile_n", std::to_string(tile_n), true});
    function.ops[2].attributes.push_back({"tile_k", std::to_string(tile_k), true});
    return function;
}

enn::lowering::LoweredStructuredFunction MakeReshapeStructuredFunction(const std::vector<std::int64_t>& input_shape = {2, 2},
                                                                      const std::vector<std::int64_t>& output_shape = {1, 4}) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_reshape_chain_test";
    function.root_value_id = 1;

    const auto input_shape_text = ShapeLiteral(input_shape);
    const auto output_shape_text = ShapeLiteral(output_shape);

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", input_shape_text, true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp reshape;
    reshape.result_id = 1;
    reshape.mnemonic = "nn.reshape";
    reshape.operands = {0};
    reshape.buffer_id = 1;
    reshape.attributes.push_back({"name", "ReshapeX"});
    reshape.attributes.push_back({"shape", output_shape_text, true});
    reshape.attributes.push_back({"target_shape", output_shape_text, true});
    reshape.attributes.push_back({"dtype", "f32"});
    reshape.attributes.push_back({"layout", "flat"});
    reshape.attributes.push_back({"sbp", "broadcast"});
    reshape.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(reshape));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeTransposeStructuredFunction(const std::vector<std::int64_t>& input_shape = {2, 3},
                                                                        const std::vector<std::int64_t>& output_shape = {3, 2}) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_transpose_chain_test";
    function.root_value_id = 1;

    const auto input_shape_text = ShapeLiteral(input_shape);
    const auto output_shape_text = ShapeLiteral(output_shape);

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", input_shape_text, true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp transpose;
    transpose.result_id = 1;
    transpose.mnemonic = "nn.transpose";
    transpose.operands = {0};
    transpose.buffer_id = 1;
    transpose.attributes.push_back({"name", "TransposeX"});
    transpose.attributes.push_back({"shape", output_shape_text, true});
    transpose.attributes.push_back({"dtype", "f32"});
    transpose.attributes.push_back({"layout", "flat"});
    transpose.attributes.push_back({"sbp", "broadcast"});
    transpose.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(transpose));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeExpStructuredFunction(const std::vector<std::int64_t>& shape = {2, 2}) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_exp_chain_test";
    function.root_value_id = 1;

    const auto shape_text = "[" + std::to_string(shape[0]) + "," + std::to_string(shape[1]) + "]";

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", shape_text, true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp exp;
    exp.result_id = 1;
    exp.mnemonic = "nn.exp";
    exp.operands = {0};
    exp.buffer_id = 1;
    exp.attributes.push_back({"name", "ExpX"});
    exp.attributes.push_back({"shape", shape_text, true});
    exp.attributes.push_back({"dtype", "f32"});
    exp.attributes.push_back({"layout", "flat"});
    exp.attributes.push_back({"sbp", "broadcast"});
    exp.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(exp));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeShardStructuredFunction(const std::vector<std::int64_t>& input_shape = {4, 2},
                                                                     const std::vector<std::int64_t>& output_shape = {2, 2},
                                                                     const int shard_axis = 0,
                                                                     const int shard_parts = 2) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_shard_chain_test";
    function.root_value_id = 1;

    const auto input_shape_text = ShapeLiteral(input_shape);
    const auto output_shape_text = ShapeLiteral(output_shape);

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", input_shape_text, true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp shard;
    shard.result_id = 1;
    shard.mnemonic = "nn.shard";
    shard.operands = {0};
    shard.buffer_id = 1;
    shard.attributes.push_back({"name", "ShardX"});
    shard.attributes.push_back({"shape", output_shape_text, true});
    shard.attributes.push_back({"dtype", "f32"});
    shard.attributes.push_back({"layout", "flat"});
    shard.attributes.push_back({"sbp", "split"});
    shard.attributes.push_back({"domain", "distribution"});
    shard.attributes.push_back({"shard_axis", std::to_string(shard_axis), true});
    shard.attributes.push_back({"shard_parts", std::to_string(shard_parts), true});
    function.ops.push_back(std::move(shard));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeLayoutViewStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_layout_view_chain_test";
    function.root_value_id = 3;

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", "[2,2]", true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 1;
    pack.mnemonic = "nn.pack";
    pack.operands = {0};
    pack.buffer_id = 0;
    pack.alias_operand_index = 0;
    pack.attributes.push_back({"name", "PackX"});
    pack.attributes.push_back({"shape", "[2,2]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "blocked"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(pack));

    enn::lowering::LoweredStructuredOp unpack;
    unpack.result_id = 2;
    unpack.mnemonic = "nn.unpack";
    unpack.operands = {1};
    unpack.buffer_id = 0;
    unpack.alias_operand_index = 0;
    unpack.attributes.push_back({"name", "UnpackX"});
    unpack.attributes.push_back({"shape", "[2,2]", true});
    unpack.attributes.push_back({"dtype", "f32"});
    unpack.attributes.push_back({"layout", "flat"});
    unpack.attributes.push_back({"sbp", "broadcast"});
    unpack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(unpack));

    enn::lowering::LoweredStructuredOp reshard;
    reshard.result_id = 3;
    reshard.mnemonic = "nn.reshard";
    reshard.operands = {2};
    reshard.buffer_id = 0;
    reshard.alias_operand_index = 0;
    reshard.attributes.push_back({"name", "ReshardX"});
    reshard.attributes.push_back({"shape", "[2,2]", true});
    reshard.attributes.push_back({"dtype", "f32"});
    reshard.attributes.push_back({"layout", "blocked"});
    reshard.attributes.push_back({"sbp", "split"});
    reshard.attributes.push_back({"domain", "distribution"});
    reshard.attributes.push_back({"from_layout", "flat"});
    reshard.attributes.push_back({"to_layout", "blocked"});
    function.ops.push_back(std::move(reshard));

    return function;
}

enn::lowering::LoweredStructuredFunction MakePackUnpackStructuredFunction(const std::vector<std::int64_t>& shape = {3, 4}) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_pack_unpack_materialize_test";
    function.root_value_id = 2;
    const auto shape_text = ShapeLiteral(shape);

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", shape_text, true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 1;
    pack.mnemonic = "nn.pack";
    pack.operands = {0};
    pack.buffer_id = 1;
    pack.attributes.push_back({"name", "PackX"});
    pack.attributes.push_back({"shape", shape_text, true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "blocked"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(pack));

    enn::lowering::LoweredStructuredOp unpack;
    unpack.result_id = 2;
    unpack.mnemonic = "nn.unpack";
    unpack.operands = {1};
    unpack.buffer_id = 2;
    unpack.attributes.push_back({"name", "UnpackX"});
    unpack.attributes.push_back({"shape", shape_text, true});
    unpack.attributes.push_back({"dtype", "f32"});
    unpack.attributes.push_back({"layout", "flat"});
    unpack.attributes.push_back({"sbp", "broadcast"});
    unpack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(unpack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeMatMulPackUnpackStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_matmul_pack_unpack_conservation_test";
    function.root_value_id = 4;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.buffer_id = 0;
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", "[3,2]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.buffer_id = 1;
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", "[2,4]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp matmul;
    matmul.result_id = 2;
    matmul.mnemonic = "nn.matmul";
    matmul.operands = {0, 1};
    matmul.buffer_id = 2;
    matmul.attributes.push_back({"name", "MM"});
    matmul.attributes.push_back({"shape", "[3,4]", true});
    matmul.attributes.push_back({"dtype", "f32"});
    matmul.attributes.push_back({"layout", "flat"});
    matmul.attributes.push_back({"sbp", "broadcast"});
    matmul.attributes.push_back({"domain", "semantic"});
    matmul.attributes.push_back({"tile_m", "2", true});
    matmul.attributes.push_back({"tile_n", "2", true});
    matmul.attributes.push_back({"tile_k", "2", true});
    function.ops.push_back(std::move(matmul));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 3;
    pack.mnemonic = "nn.pack";
    pack.operands = {2};
    pack.buffer_id = 3;
    pack.attributes.push_back({"name", "PackMM"});
    pack.attributes.push_back({"shape", "[3,4]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "blocked"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(pack));

    enn::lowering::LoweredStructuredOp unpack;
    unpack.result_id = 4;
    unpack.mnemonic = "nn.unpack";
    unpack.operands = {3};
    unpack.buffer_id = 4;
    unpack.attributes.push_back({"name", "UnpackMM"});
    unpack.attributes.push_back({"shape", "[3,4]", true});
    unpack.attributes.push_back({"dtype", "f32"});
    unpack.attributes.push_back({"layout", "flat"});
    unpack.attributes.push_back({"sbp", "broadcast"});
    unpack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(unpack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeMultiShardPackStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_multi_shard_pack_test";
    function.root_value_id = 3;

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", "[2,5,3]", true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp shard0;
    shard0.result_id = 1;
    shard0.mnemonic = "nn.shard";
    shard0.operands = {0};
    shard0.buffer_id = 1;
    shard0.attributes.push_back({"name", "ShardX0"});
    shard0.attributes.push_back({"shape", "[2,2,3]", true});
    shard0.attributes.push_back({"dtype", "f32"});
    shard0.attributes.push_back({"layout", "flat"});
    shard0.attributes.push_back({"sbp", "split"});
    shard0.attributes.push_back({"domain", "distribution"});
    shard0.attributes.push_back({"shard_axis", "1", true});
    shard0.attributes.push_back({"shard_parts", "2", true});
    shard0.attributes.push_back({"shard_id", "0", true});
    function.ops.push_back(std::move(shard0));

    enn::lowering::LoweredStructuredOp shard1;
    shard1.result_id = 2;
    shard1.mnemonic = "nn.shard";
    shard1.operands = {0};
    shard1.buffer_id = 2;
    shard1.attributes.push_back({"name", "ShardX1"});
    shard1.attributes.push_back({"shape", "[2,3,3]", true});
    shard1.attributes.push_back({"dtype", "f32"});
    shard1.attributes.push_back({"layout", "flat"});
    shard1.attributes.push_back({"sbp", "split"});
    shard1.attributes.push_back({"domain", "distribution"});
    shard1.attributes.push_back({"shard_axis", "1", true});
    shard1.attributes.push_back({"shard_parts", "2", true});
    shard1.attributes.push_back({"shard_id", "1", true});
    function.ops.push_back(std::move(shard1));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 3;
    pack.mnemonic = "nn.pack";
    pack.operands = {1, 2};
    pack.buffer_id = 3;
    pack.attributes.push_back({"name", "PackShards"});
    pack.attributes.push_back({"shape", "[2,5,3]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "flat"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    pack.attributes.push_back({"pack_axis", "1", true});
    pack.attributes.push_back({"pack_parts", "2", true});
    function.ops.push_back(std::move(pack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeMismatchedPackStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_mismatched_pack_test";
    function.root_value_id = 2;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.buffer_id = 0;
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", "[2,2,3]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.buffer_id = 1;
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", "[3,3,3]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 2;
    pack.mnemonic = "nn.pack";
    pack.operands = {0, 1};
    pack.buffer_id = 2;
    pack.attributes.push_back({"name", "BadPack"});
    pack.attributes.push_back({"shape", "[2,5,3]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "flat"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    pack.attributes.push_back({"pack_axis", "1", true});
    pack.attributes.push_back({"pack_parts", "2", true});
    function.ops.push_back(std::move(pack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeShardComputePackStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_shard_compute_pack_test";
    function.root_value_id = 7;

    auto add_input = [&](const int result_id,
                         const int buffer_id,
                         const char* name,
                         const char* shape) {
        enn::lowering::LoweredStructuredOp input;
        input.result_id = result_id;
        input.mnemonic = "nn.input";
        input.buffer_id = buffer_id;
        input.attributes.push_back({"name", name});
        input.attributes.push_back({"shape", shape, true});
        input.attributes.push_back({"dtype", "f32"});
        input.attributes.push_back({"layout", "flat"});
        input.attributes.push_back({"sbp", "broadcast"});
        input.attributes.push_back({"domain", "semantic"});
        function.ops.push_back(std::move(input));
    };

    add_input(0, 0, "X", "[4,6]");
    add_input(1, 1, "W0", "[3,3]");
    add_input(2, 2, "W1", "[3,3]");

    enn::lowering::LoweredStructuredOp shard0;
    shard0.result_id = 3;
    shard0.mnemonic = "nn.shard";
    shard0.operands = {0};
    shard0.buffer_id = 3;
    shard0.attributes.push_back({"name", "ShardX0"});
    shard0.attributes.push_back({"shape", "[4,3]", true});
    shard0.attributes.push_back({"dtype", "f32"});
    shard0.attributes.push_back({"layout", "flat"});
    shard0.attributes.push_back({"sbp", "split"});
    shard0.attributes.push_back({"domain", "distribution"});
    shard0.attributes.push_back({"shard_axis", "1", true});
    shard0.attributes.push_back({"shard_parts", "2", true});
    shard0.attributes.push_back({"shard_id", "0", true});
    function.ops.push_back(std::move(shard0));

    enn::lowering::LoweredStructuredOp shard1;
    shard1.result_id = 4;
    shard1.mnemonic = "nn.shard";
    shard1.operands = {0};
    shard1.buffer_id = 4;
    shard1.attributes.push_back({"name", "ShardX1"});
    shard1.attributes.push_back({"shape", "[4,3]", true});
    shard1.attributes.push_back({"dtype", "f32"});
    shard1.attributes.push_back({"layout", "flat"});
    shard1.attributes.push_back({"sbp", "split"});
    shard1.attributes.push_back({"domain", "distribution"});
    shard1.attributes.push_back({"shard_axis", "1", true});
    shard1.attributes.push_back({"shard_parts", "2", true});
    shard1.attributes.push_back({"shard_id", "1", true});
    function.ops.push_back(std::move(shard1));

    enn::lowering::LoweredStructuredOp mm0;
    mm0.result_id = 5;
    mm0.mnemonic = "nn.matmul";
    mm0.operands = {3, 1};
    mm0.buffer_id = 5;
    mm0.attributes.push_back({"name", "ShardMM0"});
    mm0.attributes.push_back({"shape", "[4,3]", true});
    mm0.attributes.push_back({"dtype", "f32"});
    mm0.attributes.push_back({"layout", "flat"});
    mm0.attributes.push_back({"sbp", "broadcast"});
    mm0.attributes.push_back({"domain", "semantic"});
    mm0.attributes.push_back({"tile_m", "2", true});
    mm0.attributes.push_back({"tile_n", "2", true});
    mm0.attributes.push_back({"tile_k", "2", true});
    function.ops.push_back(std::move(mm0));

    enn::lowering::LoweredStructuredOp mm1;
    mm1.result_id = 6;
    mm1.mnemonic = "nn.matmul";
    mm1.operands = {4, 2};
    mm1.buffer_id = 6;
    mm1.attributes.push_back({"name", "ShardMM1"});
    mm1.attributes.push_back({"shape", "[4,3]", true});
    mm1.attributes.push_back({"dtype", "f32"});
    mm1.attributes.push_back({"layout", "flat"});
    mm1.attributes.push_back({"sbp", "broadcast"});
    mm1.attributes.push_back({"domain", "semantic"});
    mm1.attributes.push_back({"tile_m", "2", true});
    mm1.attributes.push_back({"tile_n", "2", true});
    mm1.attributes.push_back({"tile_k", "2", true});
    function.ops.push_back(std::move(mm1));

    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 7;
    pack.mnemonic = "nn.pack";
    pack.operands = {5, 6};
    pack.buffer_id = 7;
    pack.attributes.push_back({"name", "PackShardOutputs"});
    pack.attributes.push_back({"shape", "[4,6]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "flat"});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    pack.attributes.push_back({"pack_axis", "1", true});
    pack.attributes.push_back({"pack_parts", "2", true});
    function.ops.push_back(std::move(pack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeIndexedUnpackStructuredFunction() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_indexed_unpack_test";
    function.root_value_id = 1;

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.buffer_id = 0;
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", "[2,5,3]", true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::lowering::LoweredStructuredOp unpack;
    unpack.result_id = 1;
    unpack.mnemonic = "nn.unpack";
    unpack.operands = {0};
    unpack.buffer_id = 1;
    unpack.attributes.push_back({"name", "UnpackShard1"});
    unpack.attributes.push_back({"shape", "[2,3,3]", true});
    unpack.attributes.push_back({"dtype", "f32"});
    unpack.attributes.push_back({"layout", "flat"});
    unpack.attributes.push_back({"sbp", "split"});
    unpack.attributes.push_back({"domain", "layout"});
    unpack.attributes.push_back({"unpack_axis", "1", true});
    unpack.attributes.push_back({"unpack_parts", "2", true});
    unpack.attributes.push_back({"unpack_index", "1", true});
    function.ops.push_back(std::move(unpack));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeDistributedMatMulStructuredFunction(const std::string& plan = "lhs=S(0), rhs=B, out=S(0)") {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_distribution_chain_test";
    function.root_value_id = 2;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.buffer_id = 0;
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", "[2,2]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.buffer_id = 1;
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", "[2,2]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp distribution;
    distribution.mnemonic = "nn.distribution";
    distribution.operands = {0, 1};
    distribution.attributes.push_back({"plan", plan});
    function.ops.push_back(std::move(distribution));

    enn::lowering::LoweredStructuredOp matmul;
    matmul.result_id = 2;
    matmul.mnemonic = "nn.matmul";
    matmul.operands = {0, 1};
    matmul.buffer_id = 2;
    matmul.attributes.push_back({"name", "MM"});
    matmul.attributes.push_back({"shape", "[2,2]", true});
    matmul.attributes.push_back({"dtype", "f32"});
    matmul.attributes.push_back({"layout", "flat"});
    matmul.attributes.push_back({"sbp", "broadcast"});
    matmul.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(matmul));

    return function;
}

enn::lowering::LoweredStructuredFunction MakeMatMulStructuredFunctionWithPipelineStage(const std::string& pipeline_stage) {
    auto function = MakeMatMulStructuredFunctionWithTile(2, 2, 2);
    function.root_value_id = 2;
    function.ops[2].attributes.push_back({"pipeline_stage", pipeline_stage});
    return function;
}

enn::lowering::LoweredStructuredFunction MakeMatMulStructuredFunctionForDerivation(const std::vector<std::int64_t>& lhs_shape,
                                                                                   const std::vector<std::int64_t>& rhs_shape,
                                                                                   const int tile_m,
                                                                                   const int tile_n,
                                                                                   const int tile_k) {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "mlir_pipeline_stage_derivation_test";
    function.root_value_id = 2;

    const auto lhs_shape_text = "[" + std::to_string(lhs_shape[0]) + "," + std::to_string(lhs_shape[1]) + "]";
    const auto rhs_shape_text = "[" + std::to_string(rhs_shape[0]) + "," + std::to_string(rhs_shape[1]) + "]";
    const auto out_shape_text = "[" + std::to_string(lhs_shape[0]) + "," + std::to_string(rhs_shape[1]) + "]";

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.buffer_id = 0;
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", lhs_shape_text, true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.buffer_id = 1;
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", rhs_shape_text, true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp matmul;
    matmul.result_id = 2;
    matmul.mnemonic = "nn.matmul";
    matmul.operands = {0, 1};
    matmul.buffer_id = 2;
    matmul.attributes.push_back({"name", "MM"});
    matmul.attributes.push_back({"shape", out_shape_text, true});
    matmul.attributes.push_back({"dtype", "f32"});
    matmul.attributes.push_back({"layout", "flat"});
    matmul.attributes.push_back({"sbp", "broadcast"});
    matmul.attributes.push_back({"domain", "semantic"});
    matmul.attributes.push_back({"tile_m", std::to_string(tile_m), true});
    matmul.attributes.push_back({"tile_n", std::to_string(tile_n), true});
    matmul.attributes.push_back({"tile_k", std::to_string(tile_k), true});
    function.ops.push_back(std::move(matmul));

    return function;
}

mlir::ArrayAttr BuildI64ArrayAttr(mlir::Builder& builder, std::initializer_list<std::int64_t> values) {
    std::vector<mlir::Attribute> attrs;
    attrs.reserve(values.size());
    for (const auto value : values) {
        attrs.push_back(builder.getI64IntegerAttr(value));
    }
    return builder.getArrayAttr(attrs);
}

bool TestLogicalIRTensorAndTransforms() {
    enn::ir::LogicalGraph graph;
    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({64, 32}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({32, 16}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest mm;
    mm.op = enn::OpKind::MatMul;
    mm.inputs = {a_id, b_id};
    mm.name = "MM";
    mm.input_tensors = {MakeTensor({64, 32}, enn::DTypeKind::Float32), MakeTensor({32, 16}, enn::DTypeKind::Float32)};
    mm.output_tensor = MakeTensor({64, 16}, enn::DTypeKind::Float32);
    const int mm_id = graph.AddNodeEx(std::move(mm)).node_id;

    enn::ir::AddNodeRequest reshape;
    reshape.op = enn::OpKind::Reshape;
    reshape.inputs = {mm_id};
    reshape.name = "Reshape";
    reshape.input_tensors = {MakeTensor({64, 16}, enn::DTypeKind::Float32)};
    reshape.output_tensor = MakeTensor({32, 32}, enn::DTypeKind::Float32);
    reshape.target_shape = {32, 32};
    const int reshape_id = graph.AddNodeEx(std::move(reshape)).node_id;

    enn::ir::AddNodeRequest shard;
    shard.op = enn::OpKind::Shard;
    shard.inputs = {reshape_id};
    shard.name = "Shard";
    shard.input_tensors = {MakeTensor({32, 32}, enn::DTypeKind::Float32)};
    shard.output_tensor = MakeTensor({16, 32}, enn::DTypeKind::Float32);
    shard.shard_axis = 0;
    shard.shard_parts = 2;
    shard.sbp = enn::SbpKind::Split;
    const int shard_id = graph.AddNodeEx(std::move(shard)).node_id;

    enn::ir::AddNodeRequest reshard;
    reshard.op = enn::OpKind::Reshard;
    reshard.inputs = {shard_id};
    reshard.name = "Reshard";
    reshard.input_tensors = {MakeTensor({16, 32}, enn::DTypeKind::Float32)};
    reshard.output_tensor = MakeTensor({16, 32}, enn::DTypeKind::Float32);
    reshard.reshard_from_layout = enn::LayoutKind::Flat;
    reshard.reshard_to_layout = enn::LayoutKind::Blocked;
    const int root_id = graph.AddNodeEx(std::move(reshard)).node_id;
    graph.set_root(root_id);

    if (!AssertTrue(graph.root() == root_id, "logical graph root should point to transform tail")) {
        return false;
    }
    const auto& reshape_node = graph.node(reshape_id);
    if (!AssertTrue(reshape_node.target_shape == std::vector<std::int64_t>({32, 32}),
                    "reshape should preserve target shape attribute")) {
        return false;
    }
    const auto& reshard_node = graph.node(root_id);
    if (!AssertTrue(reshard_node.reshard_from_layout == enn::LayoutKind::Flat &&
                        reshard_node.reshard_to_layout == enn::LayoutKind::Blocked,
                    "reshard node should preserve from/to layout")) {
        return false;
    }

    enn::ir::IRValidator validator;
    const auto result = validator.Validate(graph);
    if (!AssertTrue(result.success, "validator should accept legal graph with shape/dtype and transform ops")) {
        return false;
    }

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "logicalir_test";
    request.logical_graph = &graph;
    enn::lowering::LoweringOptions options;
    options.ir_dialect = enn::lowering::LoweredIrDialect::MlirLike;
    const auto lowered = lowering.Lower(request, options);
    if (!AssertTrue(lowered.success, "lowering should accept logical graph mapping")) {
        return false;
    }
    if (!AssertTrue(!lowered.structured_function.ops.empty(),
                    "lowering should produce structured ops for logical mapping path")) {
        return false;
    }
    if (!AssertTrue(lowered.used_real_mlir && lowered.lowered_ir == lowered.mlir_text,
                    "logical graph MlirLike lowering should also use the real MLIR path")) {
        return false;
    }
    return AssertTrue(lowered.lowered_ir.find("\"nn.high.reshape\"") != std::string::npos &&
                          lowered.lowered_ir.find("\"nn.high.shard\"") != std::string::npos &&
                          lowered.lowered_ir.find("\"nn.high.reshard\"") != std::string::npos &&
                          lowered.lowered_ir.find("domain = \"semantic\"") != std::string::npos &&
                          lowered.lowered_ir.find("domain = \"distribution\"") != std::string::npos,
                      "logical graph MlirLike lowering should include transform ops and stable domain metadata");
}

bool TestShapeInferenceInfersGraphNodeMetadata() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "X";
    input.output_tensor = MakeTensor({2, 5, 3}, enn::DTypeKind::Float32);
    const int input_id = graph.AddNodeEx(std::move(input)).node_id;

    enn::ir::AddNodeRequest shard;
    shard.op = enn::OpKind::Shard;
    shard.name = "ShardX";
    shard.inputs = {input_id};
    shard.shard_axis = 1;
    shard.shard_parts = 2;
    shard.sbp = enn::SbpKind::Split;
    const auto shard_added = graph.AddNodeEx(std::move(shard));
    if (!AssertTrue(shard_added.success, "AddNodeEx should accept shard with inferable metadata")) {
        return false;
    }
    const auto& shard_node = graph.node(shard_added.node_id);
    if (!AssertTrue(shard_node.input_tensors.size() == 1 &&
                        shard_node.input_tensors[0].shape == std::vector<std::int64_t>({2, 5, 3}),
                    "shape inference should populate producer input tensor metadata")) {
        return false;
    }
    if (!AssertTrue(shard_node.output_tensor.shape == std::vector<std::int64_t>({2, 3, 3}) &&
                        shard_node.output_tensor.dtype == enn::DTypeKind::Float32,
                    "shape inference should infer rank-N shard output tensor")) {
        return false;
    }

    enn::ir::AddNodeRequest reshape;
    reshape.op = enn::OpKind::Reshape;
    reshape.name = "ReshapeShard";
    reshape.inputs = {shard_added.node_id};
    reshape.target_shape = {3, 6};
    enn::ir::AddNodeOptions add_options;
    add_options.set_as_root = true;
    const auto reshape_added = graph.AddNodeEx(std::move(reshape), add_options);
    if (!AssertTrue(reshape_added.success, "AddNodeEx should accept reshape with inferable metadata")) {
        return false;
    }
    const auto& reshape_node = graph.node(reshape_added.node_id);
    if (!AssertTrue(reshape_node.output_tensor.shape == std::vector<std::int64_t>({3, 6}) &&
                        reshape_node.output_tensor.dtype == enn::DTypeKind::Float32,
                    "shape inference should infer reshape output tensor")) {
        return false;
    }

    enn::ir::IRValidator validator;
    const auto validation = validator.Validate(graph, MakeStrictValidatorOptions());
    if (!AssertTrue(validation.success, "strict validator should accept inferred node metadata")) {
        return false;
    }

    enn::ir::ShapeInferenceRequest bad_reshape;
    bad_reshape.op = enn::OpKind::Reshape;
    bad_reshape.input_tensors = {MakeTensor({2, 3}, enn::DTypeKind::Float32)};
    bad_reshape.target_shape = {5};
    const auto bad_inference = enn::ir::InferOutputTensor(bad_reshape);
    return AssertTrue(!bad_inference.success && !bad_inference.diagnostics.empty(),
                      "shape inference should reject illegal reshape element count");
}

bool TestShapeInferenceSupportsExplicitShardIdContract() {
    enn::ir::ShapeInferenceRequest request;
    request.op = enn::OpKind::Shard;
    request.input_tensors = {MakeTensor({2, 5, 3}, enn::DTypeKind::Float32)};
    request.shard_axis = 1;
    request.shard_parts = 3;
    request.shard_id = 2;
    const auto inferred = enn::ir::InferOutputTensor(request);
    if (!AssertTrue(inferred.success, "shape inference should accept explicit shard_id in range")) {
        return false;
    }
    if (!AssertTrue(inferred.output.shape == std::vector<std::int64_t>({2, 2, 3}),
                    "shape inference should infer explicit shard_id partition size")) {
        return false;
    }

    request.shard_id = 3;
    const auto bad_inferred = enn::ir::InferOutputTensor(request);
    return AssertTrue(!bad_inferred.success && !bad_inferred.diagnostics.empty(),
                      "shape inference should reject shard_id outside shard_parts");
}

bool TestCpuExecutorOnLoweredStructuredFunction() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest mm;
    mm.op = enn::OpKind::MatMul;
    mm.inputs = {a_id, b_id};
    mm.name = "MM";
    mm.input_tensors = {MakeTensor({2, 2}, enn::DTypeKind::Float32), MakeTensor({2, 2}, enn::DTypeKind::Float32)};
    mm.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int mm_id = graph.AddNodeEx(std::move(mm)).node_id;

    enn::ir::AddNodeRequest add;
    add.op = enn::OpKind::Add;
    add.inputs = {mm_id, mm_id};
    add.name = "Residual";
    add.input_tensors = {MakeTensor({2, 2}, enn::DTypeKind::Float32), MakeTensor({2, 2}, enn::DTypeKind::Float32)};
    add.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int root_id = graph.AddNodeEx(std::move(add)).node_id;
    graph.set_root(root_id);

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "cpu_exec_test";
    request.logical_graph = &graph;
    const auto lowered = lowering.Lower(request, {});
    if (!AssertTrue(lowered.success, "lowering should succeed for cpu executor test")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));
    const auto executed = executor.Execute(lowered.structured_function, inputs);
    if (!AssertTrue(executed.success, "cpu executor should execute lowered structured function")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({2, 2}),
                    "cpu executor should produce expected output shape")) {
        return false;
    }
    if (!AssertTrue(executed.output.data.size() == 4, "cpu executor should materialize all output elements")) {
        return false;
    }
    if (!AssertNear(executed.output.data[0], 38.0, 1.0e-9, "output[0] mismatch")) {
        return false;
    }
    if (!AssertNear(executed.output.data[1], 44.0, 1.0e-9, "output[1] mismatch")) {
        return false;
    }
    if (!AssertNear(executed.output.data[2], 86.0, 1.0e-9, "output[2] mismatch")) {
        return false;
    }
    return AssertNear(executed.output.data[3], 100.0, 1.0e-9, "output[3] mismatch");
}

bool TestCpuExecutorInputBindingAndFailureSemantics() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "X";
    input.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int input_id = graph.AddNodeEx(std::move(input)).node_id;

    enn::ir::AddNodeRequest exp;
    exp.op = enn::OpKind::Exp;
    exp.inputs = {input_id};
    exp.name = "ExpX";
    exp.input_tensors = {MakeTensor({2, 2}, enn::DTypeKind::Float32)};
    exp.output_tensor = MakeTensor({2, 2}, enn::DTypeKind::Float32);
    const int root_id = graph.AddNodeEx(std::move(exp)).node_id;
    graph.set_root(root_id);

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "runtime_input_binding_test";
    request.logical_graph = &graph;
    const auto lowered = lowering.Lower(request, {});
    if (!AssertTrue(lowered.success, "lowering should succeed for runtime input binding test")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    options.validate_output_tensor = true;
    options.expected_output_shape = {2, 2};
    options.expected_output_dtype = enn::DTypeKind::Float32;

    const auto missing_input = executor.Execute(lowered.structured_function, {}, options);
    if (!AssertTrue(!missing_input.success &&
                        missing_input.error_kind == enn::runtime::RuntimeErrorKind::MissingInput,
                    "cpu executor should expose MissingInput when explicit binding is required")) {
        return false;
    }

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> bad_inputs;
    bad_inputs.emplace("X", MakeRuntimeTensor({1, 4}, {1.0, 2.0, 3.0, 4.0}));
    const auto bad_shape = executor.Execute(lowered.structured_function, bad_inputs, options);
    return AssertTrue(!bad_shape.success &&
                          bad_shape.error_kind == enn::runtime::RuntimeErrorKind::ShapeMismatch,
                      "cpu executor should expose ShapeMismatch for invalid bound input metadata");
}

bool TestCompilationChainHighLowBoundary() {
    auto function = MakeMatMulAddStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success && chain.used_real_mlir && chain.used_fake_backend,
                    "compilation chain should succeed through real MLIR and fake backend")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.input\"") != std::string::npos &&
                        chain.high_mlir_text.find("\"nn.high.matmul\"") != std::string::npos &&
                        chain.high_mlir_text.find("\"nn.high.add\"") != std::string::npos,
                    "high MLIR should preserve nn.high semantic ops")) {
        return false;
    }
    if (!AssertTrue(chain.low_mlir_text.find("\"nn.low.alloc\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.load\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.matmul\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.add\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.store\"") != std::string::npos,
                    "low MLIR should contain alloc/load/compute/store chain")) {
        return false;
    }
    return AssertTrue(chain.backend_text.find("nn.low.matmul") != std::string::npos &&
                          chain.backend_text.find("nn.low.store") != std::string::npos,
                      "fake backend trace should reflect low-level execution");
}

bool TestCompilationChainMatchesCpuExecutor() {
    auto function = MakeMatMulAddStructuredFunction();

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "compilation chain should succeed for cpu parity test")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute the same structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape &&
                        chain.backend_output.data.size() == executed.output.data.size(),
                    "fake backend output metadata should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "fake backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsReshape() {
    auto function = MakeReshapeStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_reshape_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "reshape compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.reshape\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.reshape\"") != std::string::npos,
                    "reshape chain should expose both high and low reshape ops")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute reshape structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "reshape backend output shape should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "reshape backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsTranspose() {
    auto function = MakeTransposeStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_transpose_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "transpose compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.transpose\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.transpose\"") != std::string::npos,
                    "transpose chain should expose both high and low transpose ops")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute transpose structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "transpose backend output shape should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "transpose backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsExp() {
    auto function = MakeExpStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_exp_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 2}, {0.0, 1.0, 2.0, 3.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "exp compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.exp\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.exp\"") != std::string::npos,
                    "exp chain should expose both high and low exp ops")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute exp structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "exp backend output shape should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "exp backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsShard() {
    auto function = MakeShardStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_shard_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({4, 2}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "shard compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.shard\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.shard\"") != std::string::npos,
                    "shard chain should expose both high and low shard ops")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute shard structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "shard backend output shape should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "shard backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsRankNShard() {
    const std::vector<std::int64_t> input_shape = {2, 5, 3};
    const std::vector<std::int64_t> output_shape = {2, 3, 3};
    auto function = MakeShardStructuredFunction(input_shape, output_shape, 1, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_rank_n_shard_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor(input_shape, MakeSequenceData(30)));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "rank-N shard compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.high_mlir_text.find("\"nn.high.shard\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.shard\"") != std::string::npos,
                    "rank-N shard chain should expose both high and low shard ops")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == output_shape,
                    "rank-N shard backend output shape should be [2,3,3]")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute rank-N shard structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "rank-N shard backend output shape should match cpu executor")) {
        return false;
    }
    const std::vector<double> expected = {
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
        16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
    };
    if (!AssertTrue(chain.backend_output.data.size() == expected.size() &&
                        executed.output.data.size() == expected.size(),
                    "rank-N shard output data size should match first-shard slice size")) {
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], expected[i], 1.0e-9,
                        "rank-N shard backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
        if (!AssertNear(executed.output.data[i], expected[i], 1.0e-9,
                        "rank-N shard cpu output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestCompilationChainSupportsLayoutViewOps() {
    auto function = MakeLayoutViewStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_layout_view_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "layout view compilation chain should succeed")) {
        return false;
    }
    if (!AssertTrue(chain.low_mlir_text.find("\"nn.low.pack\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.unpack\"") != std::string::npos &&
                        chain.low_mlir_text.find("\"nn.low.reshard\"") != std::string::npos,
                    "layout view chain should lower pack/unpack/reshard ops")) {
        return false;
    }

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute layout view structured function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == executed.output.shape,
                    "layout view backend output shape should match cpu executor")) {
        return false;
    }
    for (std::size_t i = 0; i < executed.output.data.size(); ++i) {
        if (!AssertNear(chain.backend_output.data[i], executed.output.data[i], 1.0e-9,
                        "layout view backend output mismatch at index " + std::to_string(i))) {
            return false;
        }
    }
    return true;
}

bool TestRuntimePackUnpackMaterializesBlockedLayout() {
    auto function = MakePackUnpackStructuredFunction();
    const std::vector<double> input_data = MakeSequenceData(12);

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({3, 4}, input_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute pack/unpack materialization function")) {
        return false;
    }

    const auto pack_it = executed.values_by_id.find(1);
    if (!AssertTrue(pack_it != executed.values_by_id.end(), "cpu executor should retain pack intermediate")) {
        return false;
    }
    const std::vector<double> expected_blocked = {
        1.0, 2.0, 5.0, 6.0,
        3.0, 4.0, 7.0, 8.0,
        9.0, 10.0,
        11.0, 12.0,
    };
    if (!AssertTrue(pack_it->second.layout == enn::LayoutKind::Blocked &&
                        pack_it->second.data == expected_blocked,
                    "pack should materialize deterministic 2x2 blocked data order")) {
        return false;
    }
    if (!AssertTrue(executed.output.layout == enn::LayoutKind::Flat &&
                        executed.output.data == input_data,
                    "unpack should restore flat row-major data order")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pack_unpack_materialize_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend chain should execute pack/unpack materialization function")) {
        return false;
    }
    return AssertTrue(chain.backend_output.shape == executed.output.shape &&
                          chain.backend_output.data == executed.output.data,
                      "fake backend pack/unpack output should match cpu executor");
}

bool TestMatMulPackUnpackPreservesNumericalValues() {
    auto function = MakeMatMulPackUnpackStructuredFunction();
    const std::vector<double> lhs_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector<double> rhs_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    const std::vector<double> expected_flat = {
        11.0, 14.0, 17.0, 20.0,
        23.0, 30.0, 37.0, 44.0,
        35.0, 46.0, 57.0, 68.0,
    };
    const std::vector<double> expected_blocked = {
        11.0, 14.0, 23.0, 30.0,
        17.0, 20.0, 37.0, 44.0,
        35.0, 46.0,
        57.0, 68.0,
    };

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({3, 2}, lhs_data));
    inputs.emplace("B", MakeRuntimeTensor({2, 4}, rhs_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute matmul + pack/unpack conservation function")) {
        return false;
    }
    const auto pack_it = executed.values_by_id.find(3);
    if (!AssertTrue(pack_it != executed.values_by_id.end(), "cpu executor should retain matmul pack intermediate")) {
        return false;
    }
    if (!AssertTrue(pack_it->second.layout == enn::LayoutKind::Blocked && pack_it->second.data == expected_blocked,
                    "pack after matmul should materialize non-trivial blocked data order")) {
        return false;
    }
    if (!AssertTrue(executed.output.layout == enn::LayoutKind::Flat &&
                        executed.output.shape == std::vector<std::int64_t>({3, 4}) &&
                        executed.output.data == expected_flat,
                    "unpack after matmul should restore expected flat matmul values")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_matmul_pack_unpack_conservation_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend chain should execute matmul + pack/unpack conservation function")) {
        return false;
    }
    if (!AssertTrue(chain.backend_output.layout == enn::LayoutKind::Flat &&
                        chain.backend_output.shape == std::vector<std::int64_t>({3, 4}) &&
                        chain.backend_output.data == expected_flat,
                    "fake backend should preserve flat matmul values across pack/unpack")) {
        return false;
    }
    return AssertTrue(chain.backend_output.data == executed.output.data,
                      "fake backend matmul + pack/unpack output should match cpu executor");
}

bool TestBlockedLayoutWithConfigurableTileShape() {
    // Verify flat → blocked(4x2) → flat roundtrip with CPU executor.
    enn::lowering::LoweredStructuredFunction function;
    function.name = "tile_shape_test";
    function.root_value_id = 2;

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.buffer_id = 0;
    input.mnemonic = "nn.input";
    input.attributes.push_back({"name", "X"});
    input.attributes.push_back({"shape", "[4,6]", true});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    // Pack with 4x2 tile
    enn::lowering::LoweredStructuredOp pack;
    pack.result_id = 1;
    pack.buffer_id = 1;
    pack.mnemonic = "nn.pack";
    pack.operands = {0};
    pack.attributes.push_back({"name", "PackX"});
    pack.attributes.push_back({"shape", "[4,6]", true});
    pack.attributes.push_back({"dtype", "f32"});
    pack.attributes.push_back({"layout", "blocked"});
    pack.attributes.push_back({"block_shape", "[4,2]", true});
    pack.attributes.push_back({"sbp", "broadcast"});
    pack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(pack));

    // Unpack with 4x2 tile
    enn::lowering::LoweredStructuredOp unpack;
    unpack.result_id = 2;
    unpack.buffer_id = 2;
    unpack.mnemonic = "nn.unpack";
    unpack.operands = {1};
    unpack.attributes.push_back({"name", "UnpackX"});
    unpack.attributes.push_back({"shape", "[4,6]", true});
    unpack.attributes.push_back({"dtype", "f32"});
    unpack.attributes.push_back({"layout", "flat"});
    unpack.attributes.push_back({"block_shape", "[4,2]", true});
    unpack.attributes.push_back({"sbp", "broadcast"});
    unpack.attributes.push_back({"domain", "layout"});
    function.ops.push_back(std::move(unpack));

    std::vector<double> input_data(24);
    for (std::size_t i = 0; i < 24; ++i) input_data[i] = static_cast<double>(i + 1);

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({4, 6}, input_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute 4x2 tile pack/unpack")) {
        return false;
    }
    if (!AssertTrue(executed.output.layout == enn::LayoutKind::Flat &&
                        executed.output.data == input_data,
                    "4x2 tile pack/unpack roundtrip should restore original data")) {
        return false;
    }

    // Verify intermediate blocked data order
    const auto pack_it = executed.values_by_id.find(1);
    if (!AssertTrue(pack_it != executed.values_by_id.end(), "should retain pack intermediate")) {
        return false;
    }
    // 4x6 matrix, blocked 4x2:
    // Block bitmaps: rows 0-3 in col block 0, rows 0-3 in col block 1, rows 0-3 in col block 2
    // Row order within each 4x2 block is preserved (since rows are contiguous in the block).
    // Block 0 (rows 0-3, cols 0-1): 1,2,7,8,13,14,19,20
    // Block 1 (rows 0-3, cols 2-3): 3,4,9,10,15,16,21,22
    // Block 2 (rows 0-3, cols 4-5): 5,6,11,12,17,18,23,24
    const std::vector<double> expected_4x2_blocked = {
        1,2, 7,8, 13,14, 19,20,
        3,4, 9,10, 15,16, 21,22,
        5,6, 11,12, 17,18, 23,24,
    };
    if (!AssertTrue(pack_it->second.layout == enn::LayoutKind::Blocked &&
                        pack_it->second.data == expected_4x2_blocked,
                    "pack should materialize 4x2 blocked data order")) {
        return false;
    }

    // Also test via MLIR chain
    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_tile_shape_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend should execute 4x2 tile pack/unpack")) {
        return false;
    }
    return AssertTrue(chain.backend_output.data == input_data,
                      "mlir chain 4x2 tile pack/unpack roundtrip should restore original data");
}

bool TestCompilationChainPreservesDistributionOnLowMatMul() {
    auto function = MakeDistributedMatMulStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_distribution_chain_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "distribution compilation chain should succeed")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("distribution = \"lhs=S(0), rhs=B, out=S(0)\"") != std::string::npos,
                      "low matmul should retain normalized distribution attribute");
}

bool TestCompilationChainDefaultsPipelineStageOnLowMatMul() {
    auto function = MakeMatMulStructuredFunctionWithTile(2, 2, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_defaulting_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "pipeline_stage defaulting chain should succeed")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = \"main\"") != std::string::npos,
                      "low matmul should default pipeline_stage to main when field is absent");
}

bool TestCompilationChainDerivesEpiloguePipelineStageOnBoundaryTile() {
    auto function = MakeMatMulStructuredFunctionForDerivation({3, 2}, {2, 5}, 2, 2, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_epilogue_derivation_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({3, 2}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 5}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "epilogue pipeline_stage derivation chain should succeed")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = \"epilogue\"") != std::string::npos,
                      "boundary tile should derive epilogue pipeline_stage");
}

bool TestCompilationChainPreservesExplicitPipelineStageOnLowMatMul() {
    auto function = MakeMatMulStructuredFunctionWithPipelineStage("prologue");

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_preserve_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "explicit pipeline_stage chain should succeed")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = \"prologue\"") != std::string::npos &&
                          chain.low_mlir_text.find("pipeline_stage = \"main\"") == std::string::npos,
                      "explicit legal pipeline_stage should override autogenerated default");
}

bool TestCompilationChainCanDisablePipelineStageDefaulting() {
    auto function = MakeMatMulStructuredFunctionWithTile(2, 2, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_disable_defaulting_test";
    request.target_description = "fake-backend";
    request.enable_pipeline_stage_defaulting = false;
    request.enable_pipeline_stage_derivation = false;
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "disabling pipeline_stage defaulting should keep chain legal")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = ") == std::string::npos,
                      "disabling both defaulting and derivation should suppress autogenerated field");
}

bool TestCompilationChainDisablingDerivationRestoresOldDefaultMain() {
    auto function = MakeMatMulStructuredFunctionForDerivation({3, 2}, {2, 5}, 2, 2, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_disable_derivation_test";
    request.target_description = "fake-backend";
    request.enable_pipeline_stage_derivation = false;
    request.enable_pipeline_stage_defaulting = true;
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({3, 2}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 5}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "disabling derivation should restore old default-main behavior")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = \"main\"") != std::string::npos &&
                          chain.low_mlir_text.find("pipeline_stage = \"epilogue\"") == std::string::npos,
                      "disabling derivation should restore old default-main behavior");
}

bool TestCompilationChainFallsBackToMainWhenDerivationInputMissing() {
    auto function = MakeDistributedMatMulStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_fallback_main_test";
    request.target_description = "fake-backend";
    request.enable_pipeline_stage_defaulting = true;
    request.enable_pipeline_stage_derivation = true;
    request.fallback_to_main_on_pipeline_stage_derivation_failure = true;
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "missing derivation input should fall back to main when enabled")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = \"main\"") != std::string::npos,
                      "missing derivation input should fall back to main");
}

bool TestCompilationChainCanSuppressPipelineStageWhenDerivationInputMissing() {
    auto function = MakeDistributedMatMulStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_pipeline_stage_no_fallback_test";
    request.target_description = "fake-backend";
    request.enable_pipeline_stage_defaulting = true;
    request.enable_pipeline_stage_derivation = true;
    request.fallback_to_main_on_pipeline_stage_derivation_failure = false;
    request.structured_function = &function;

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    inputs.emplace("B", MakeRuntimeTensor({2, 2}, {5.0, 6.0, 7.0, 8.0}));

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "missing derivation input can suppress pipeline_stage when fallback disabled")) {
        return false;
    }
    return AssertTrue(chain.low_mlir_text.find("pipeline_stage = ") == std::string::npos,
                      "missing derivation input should not write pipeline_stage when fallback is disabled");
}

bool TestFakeBackendRejectsMissingStore() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto tensor_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    mlir::OperationState alloc_a_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_a_state.addTypes(tensor_type);
    alloc_a_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(10)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("input"))
    });
    auto* alloc_a = op_builder.create(alloc_a_state);

    mlir::OperationState load_a_state(op_builder.getUnknownLoc(), "nn.low.load");
    load_a_state.addOperands(alloc_a->getResult(0));
    load_a_state.addTypes(tensor_type);
    load_a_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("name", builder.getStringAttr("A"))
    });
    auto* load_a = op_builder.create(load_a_state);

    mlir::OperationState alloc_out_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_out_state.addTypes(tensor_type);
    alloc_out_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(11)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("output"))
    });
    auto* alloc_out = op_builder.create(alloc_out_state);

    mlir::OperationState add_state(op_builder.getUnknownLoc(), "nn.low.add");
    add_state.addOperands({load_a->getResult(0), load_a->getResult(0), alloc_out->getResult(0)});
    add_state.addTypes(tensor_type);
    add_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low"))
    });
    op_builder.create(add_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    if (!AssertTrue(succeeded(mlir::verify(module)), "manually constructed low module should verify")) {
        return false;
    }
    std::vector<std::string> nn_diagnostics;
    if (!AssertTrue(enn::mlir_bridge::VerifyNNModule(module, &nn_diagnostics),
                    "manually constructed low module should also satisfy VerifyNNModule")) {
        return false;
    }

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    const auto backend = enn::mlir_backend::RunFakeBackend(module, inputs, false);
    return AssertTrue(!backend.success &&
                          std::any_of(backend.diagnostics.begin(),
                                      backend.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("no nn.low.store produced a final output") != std::string::npos;
                                      }),
                      "fake backend should reject low programs that do not store a final output");
}

bool TestFakeBackendRejectsMissingBinaryOperandValue() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto tensor_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, "input");
    auto* alloc_rhs = build_alloc(11, 1, "input");
    auto* alloc_out = build_alloc(12, 2, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, "A");
    mlir::OperationState add_state(op_builder.getUnknownLoc(), "nn.low.add");
    add_state.addOperands({load_lhs->getResult(0), alloc_rhs->getResult(0), alloc_out->getResult(0)});
    add_state.addTypes(tensor_type);
    add_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low"))
    });
    auto* add = op_builder.create(add_state);

    mlir::OperationState store_state(op_builder.getUnknownLoc(), "nn.low.store");
    store_state.addOperands({alloc_out->getResult(0), add->getResult(0)});
    store_state.addAttributes({builder.getNamedAttr("slot", builder.getStringAttr("root"))});
    op_builder.create(store_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    if (!AssertTrue(succeeded(mlir::verify(module)), "binary helper negative module should verify structurally")) {
        return false;
    }

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("A", MakeRuntimeTensor({2, 2}, {1.0, 2.0, 3.0, 4.0}));
    const auto backend = enn::mlir_backend::RunFakeBackend(module, inputs, false);
    return AssertTrue(!backend.success &&
                          std::any_of(backend.diagnostics.begin(),
                                      backend.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("operand tensor value is missing") != std::string::npos;
                                      }),
                      "binary backend helper should preserve missing operand value diagnostic");
}

bool TestCompilationChainRejectsIllegalShardAtLowVerify() {
    auto function = MakeShardStructuredFunction({4, 2}, {3, 2}, 0, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "illegal_shard_low_verify";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_shard_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("shard result dimension") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_shard_reason,
                      "illegal shard shape should fail during MLIR verification");
}

bool TestCompilationChainRejectsIllegalShardIdAtVerify() {
    auto function = MakeShardStructuredFunction({2, 5, 3}, {2, 2, 3}, 1, 3);
    function.ops[1].attributes.push_back({"shard_id", "3", true});

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "illegal_shard_id_verify";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_shard_id_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("shard_id") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_shard_id_reason,
                      "illegal shard_id should fail during high or low verification");
}

bool TestCompilationChainAcceptsExplicitShardIdShapeContractWithoutExecuting() {
    auto function = MakeShardStructuredFunction({2, 5, 3}, {2, 2, 3}, 1, 3);
    function.ops[1].attributes.push_back({"shard_id", "2", true});

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "explicit_shard_id_shape_contract";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto module = enn::mlir_bridge::BuildModuleText(request);
    return AssertTrue(module.success && module.printed_module.find("shard_id") != std::string::npos,
                      "MLIR bridge should accept and preserve explicit shard_id in the IR contract");
}

bool TestCompilationChainExecutesExplicitShardId() {
    auto function = MakeShardStructuredFunction({2, 5, 3}, {2, 2, 3}, 1, 3);
    function.ops[1].attributes.push_back({"shard_id", "2", true});
    const std::vector<double> input_data = MakeSequenceData(30);
    const std::vector<double> expected = {
        10.0, 11.0, 12.0,
        13.0, 14.0, 15.0,
        25.0, 26.0, 27.0,
        28.0, 29.0, 30.0,
    };

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 5, 3}, input_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute explicit shard_id slicing")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({2, 2, 3}) &&
                        executed.output.data == expected,
                    "cpu executor should copy the requested explicit shard_id slice")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "explicit_shard_id_execution";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend should execute explicit shard_id slicing")) {
        return false;
    }
    return AssertTrue(chain.backend_output.shape == std::vector<std::int64_t>({2, 2, 3}) &&
                          chain.backend_output.data == expected,
                      "fake backend should copy the requested explicit shard_id slice");
}

bool TestMultiShardPackRestoresOriginalTensor() {
    auto function = MakeMultiShardPackStructuredFunction();
    const std::vector<double> input_data = MakeSequenceData(30);

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 5, 3}, input_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute explicit shards followed by variadic pack")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({2, 5, 3}) &&
                        executed.output.data == input_data,
                    "variadic pack should restore the original flat tensor from explicit shards")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_multi_shard_pack_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend chain should execute explicit shards followed by variadic pack")) {
        return false;
    }
    return AssertTrue(chain.backend_output.shape == std::vector<std::int64_t>({2, 5, 3}) &&
                          chain.backend_output.data == input_data,
                      "fake backend variadic pack should restore the original flat tensor from explicit shards");
}

bool TestShardComputePackMatchesBlockDiagonalMatMul() {
    auto function = MakeShardComputePackStructuredFunction();
    const std::vector<double> input_data = MakeSequenceData(24);
    const std::vector<double> w0 = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    const std::vector<double> w1 = {
        2.0, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 2.0,
    };
    const std::vector<double> expected = {
        1.0, 2.0, 3.0, 8.0, 10.0, 12.0,
        7.0, 8.0, 9.0, 20.0, 22.0, 24.0,
        13.0, 14.0, 15.0, 32.0, 34.0, 36.0,
        19.0, 20.0, 21.0, 44.0, 46.0, 48.0,
    };

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({4, 6}, input_data));
    inputs.emplace("W0", MakeRuntimeTensor({3, 3}, w0));
    inputs.emplace("W1", MakeRuntimeTensor({3, 3}, w1));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute shard -> compute -> pack graph")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({4, 6}) &&
                        executed.output.data == expected,
                    "shard -> compute -> pack should match block-diagonal matmul reference")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_shard_compute_pack_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend should execute shard -> compute -> pack graph")) {
        return false;
    }
    return AssertTrue(chain.backend_output.shape == std::vector<std::int64_t>({4, 6}) &&
                          chain.backend_output.data == expected,
                      "fake backend shard -> compute -> pack should match block-diagonal matmul reference");
}

bool TestCompilationChainRejectsMismatchedPackInputs() {
    auto function = MakeMismatchedPackStructuredFunction();

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mismatched_pack_inputs";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_pack_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("pack inputs must match result shape outside pack_axis") != std::string::npos ||
                   message.find("non-concat dimensions") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_pack_reason,
                      "pack verifier should reject inputs with mismatched non-concat dimensions");
}

bool TestIndexedUnpackProducesShardSlice() {
    auto function = MakeIndexedUnpackStructuredFunction();
    const std::vector<double> input_data = MakeSequenceData(30);
    const std::vector<double> expected = {
        7.0, 8.0, 9.0,
        10.0, 11.0, 12.0,
        13.0, 14.0, 15.0,
        22.0, 23.0, 24.0,
        25.0, 26.0, 27.0,
        28.0, 29.0, 30.0,
    };

    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", MakeRuntimeTensor({2, 5, 3}, input_data));

    enn::runtime::CpuExecutor executor;
    enn::runtime::CpuExecutorOptions options;
    options.allow_generated_inputs = false;
    options.require_all_inputs_bound = true;
    const auto executed = executor.Execute(function, inputs, options);
    if (!AssertTrue(executed.success, "cpu executor should execute indexed unpack split")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({2, 3, 3}) &&
                        executed.output.data == expected,
                    "indexed unpack should produce the requested split slice")) {
        return false;
    }

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "mlir_indexed_unpack_test";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "fake backend should execute indexed unpack split")) {
        return false;
    }
    return AssertTrue(chain.backend_output.shape == std::vector<std::int64_t>({2, 3, 3}) &&
                          chain.backend_output.data == expected,
                      "fake backend indexed unpack should produce the requested split slice");
}

bool TestCompilationChainRejectsIllegalUnpackPartitionAttrs() {
    auto function = MakePackUnpackStructuredFunction();
    function.ops[2].attributes.push_back({"unpack_axis", "3", true});
    function.ops[2].attributes.push_back({"unpack_parts", "2", true});
    function.ops[2].attributes.push_back({"unpack_index", "0", true});

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "illegal_unpack_partition_attrs";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_unpack_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("partition axis") != std::string::npos ||
                   message.find("unpack_axis") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_unpack_reason,
                      "illegal unpack partition metadata should fail during high or low verification");
}

bool TestVariadicUnpackRoundtripViaCpuExecutor() {
    // input[2,5,3] -> variadic unpack(axis=1, parts=3) -> pack(axis=1) -> output[2,5,3]
    enn::lowering::LoweredStructuredFunction function;
    function.name = "variadic_unpack_cpu";
    function.root_value_id = 4;

    // op 0: nn.input [2,5,3]
    enn::lowering::LoweredStructuredOp input_op;
    input_op.result_id = 0;
    input_op.mnemonic = "nn.input";
    input_op.attributes.push_back({"name", "X"});
    input_op.attributes.push_back({"dtype", "f32"});
    input_op.attributes.push_back({"shape", "[2,5,3]", true});
    input_op.attributes.push_back({"layout", "flat"});
    input_op.attributes.push_back({"sbp", "all"});
    input_op.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input_op));

    // op 1: variadic unpack(axis=1, parts=3), result_count=3
    enn::lowering::LoweredStructuredOp unpack_op;
    unpack_op.result_id = 1;
    unpack_op.result_count = 3;
    unpack_op.mnemonic = "nn.unpack";
    unpack_op.operands = {0};
    unpack_op.attributes.push_back({"name", "UnpackX"});
    unpack_op.attributes.push_back({"dtype", "f32"});
    unpack_op.attributes.push_back({"shape", "[2,2,3]", true});
    unpack_op.attributes.push_back({"layout", "flat"});
    unpack_op.attributes.push_back({"sbp", "all"});
    unpack_op.attributes.push_back({"domain", "layout"});
    unpack_op.attributes.push_back({"unpack_axis", "1", true});
    unpack_op.attributes.push_back({"unpack_parts", "3", true});
    // no unpack_index → variadic
    function.ops.push_back(std::move(unpack_op));

    // op 2: pack(axis=1) concat shards 1, 2, 3
    enn::lowering::LoweredStructuredOp pack_op;
    pack_op.result_id = 4;
    pack_op.mnemonic = "nn.pack";
    pack_op.operands = {1, 2, 3};
    pack_op.attributes.push_back({"name", "PackBack"});
    pack_op.attributes.push_back({"dtype", "f32"});
    pack_op.attributes.push_back({"shape", "[2,5,3]", true});
    pack_op.attributes.push_back({"layout", "flat"});
    pack_op.attributes.push_back({"sbp", "all"});
    pack_op.attributes.push_back({"domain", "layout"});
    pack_op.attributes.push_back({"pack_axis", "1", true});
    pack_op.attributes.push_back({"pack_parts", "3", true});
    function.ops.push_back(std::move(pack_op));

    // Input data: [2,5,3] tensor
    std::vector<double> input_data(30);
    for (std::size_t i = 0; i < 30; ++i) {
        input_data[i] = static_cast<double>(i + 1);
    }
    enn::runtime::RuntimeTensor input_tensor;
    input_tensor.shape = {2, 5, 3};
    input_tensor.dtype = enn::DTypeKind::Float32;
    input_tensor.data = input_data;
    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", input_tensor);

    enn::runtime::CpuExecutor executor;
    const auto executed = executor.Execute(function, inputs);
    if (!AssertTrue(executed.success, "variadic unpack roundtrip via cpu executor should succeed")) {
        return false;
    }
    if (!AssertTrue(executed.output.shape == std::vector<std::int64_t>({2, 5, 3}),
                    "variadic unpack->pack roundtrip should recover original shape")) {
        return false;
    }
    return AssertTrue(executed.output.data == input_data,
                      "variadic unpack->pack roundtrip should recover original data");
}

bool TestVariadicUnpackRoundtripViaMlirChain() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "variadic_unpack_mlir";
    function.root_value_id = 4;

    enn::lowering::LoweredStructuredOp input_op;
    input_op.result_id = 0;
    input_op.buffer_id = 0;
    input_op.mnemonic = "nn.input";
    input_op.attributes.push_back({"name", "X"});
    input_op.attributes.push_back({"dtype", "f32"});
    input_op.attributes.push_back({"shape", "[2,5,3]", true});
    input_op.attributes.push_back({"layout", "flat"});
    input_op.attributes.push_back({"sbp", "all"});
    input_op.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input_op));

    enn::lowering::LoweredStructuredOp unpack_op;
    unpack_op.result_id = 1;
    unpack_op.result_count = 3;
    unpack_op.buffer_id = 1;
    unpack_op.mnemonic = "nn.unpack";
    unpack_op.operands = {0};
    unpack_op.attributes.push_back({"name", "UnpackX"});
    unpack_op.attributes.push_back({"dtype", "f32"});
    unpack_op.attributes.push_back({"shape", "[2,2,3]", true});
    unpack_op.attributes.push_back({"layout", "flat"});
    unpack_op.attributes.push_back({"sbp", "all"});
    unpack_op.attributes.push_back({"domain", "layout"});
    unpack_op.attributes.push_back({"unpack_axis", "1", true});
    unpack_op.attributes.push_back({"unpack_parts", "3", true});
    function.ops.push_back(std::move(unpack_op));

    enn::lowering::LoweredStructuredOp pack_op;
    pack_op.result_id = 4;
    pack_op.buffer_id = 4;
    pack_op.mnemonic = "nn.pack";
    pack_op.operands = {1, 2, 3};
    pack_op.attributes.push_back({"name", "PackBack"});
    pack_op.attributes.push_back({"dtype", "f32"});
    pack_op.attributes.push_back({"shape", "[2,5,3]", true});
    pack_op.attributes.push_back({"layout", "flat"});
    pack_op.attributes.push_back({"sbp", "all"});
    pack_op.attributes.push_back({"domain", "layout"});
    pack_op.attributes.push_back({"pack_axis", "1", true});
    pack_op.attributes.push_back({"pack_parts", "3", true});
    function.ops.push_back(std::move(pack_op));

    std::vector<double> input_data(30);
    for (std::size_t i = 0; i < 30; ++i) {
        input_data[i] = static_cast<double>(i + 1);
    }
    enn::runtime::RuntimeTensor input_tensor;
    input_tensor.shape = {2, 5, 3};
    input_tensor.dtype = enn::DTypeKind::Float32;
    input_tensor.data = input_data;
    std::unordered_map<std::string, enn::runtime::RuntimeTensor> inputs;
    inputs.emplace("X", input_tensor);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "variadic_unpack_mlir";
    request.target_description = "fake-backend";
    request.structured_function = &function;
    const auto chain = enn::mlir_bridge::BuildCompilationChain(request, inputs, false);
    if (!AssertTrue(chain.success, "variadic unpack roundtrip via mlir chain should succeed")) {
        std::cerr << "  MLIR chain diagnostics:\n";
        for (const auto& d : chain.diagnostics) {
            std::cerr << "    " << d << "\n";
        }
        return false;
    }
    if (!AssertTrue(chain.backend_output.shape == std::vector<std::int64_t>({2, 5, 3}),
                    "mlir variadic unpack->pack roundtrip should recover original shape")) {
        return false;
    }
    return AssertTrue(chain.backend_output.data == input_data,
                      "mlir variadic unpack->pack roundtrip should recover original data");
}

bool TestCompilationChainRejectsMissingReshardLayoutAtLowVerify() {
    auto function = MakeLayoutViewStructuredFunction();
    auto& attrs = function.ops[3].attributes;
    attrs.erase(std::remove_if(attrs.begin(),
                               attrs.end(),
                               [](const enn::lowering::LoweredStructuredAttribute& attr) {
                                   return attr.key == "from_layout" || attr.key == "to_layout";
                               }),
                attrs.end());

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "missing_reshard_layout_low_verify";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_legality_failure =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("nn.high->nn.low legality failed: post-lowering verify failed") != std::string::npos;
        });
    const bool has_layout_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("from_layout") != std::string::npos || message.find("to_layout") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_legality_failure && has_layout_reason,
                      "missing reshard layouts should fail during post-lowering low verification");
}

bool TestCompilationChainRejectsMissingHighAttrs() {
    auto function = MakeReshapeStructuredFunction();
    function.ops[1].buffer_id = -1;

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "missing_high_attr";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    return AssertTrue(!chain.success &&
                          std::any_of(chain.diagnostics.begin(),
                                      chain.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("nn.high->nn.low legality failed: missing attr: nn.high.reshape requires result_id and buffer") !=
                                                 std::string::npos;
                                      }),
                      "missing high attrs should fail with stable missing-attr legality diagnostic");
}

bool TestCompilationChainReportsPostLoweringVerifyFailure() {
    auto function = MakeReshapeStructuredFunction({2, 2}, {3, 1});

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "post_lowering_verify_failure";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    return AssertTrue(!chain.success &&
                          std::any_of(chain.diagnostics.begin(),
                                      chain.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("nn.high->nn.low legality failed: post-lowering verify failed") !=
                                                 std::string::npos;
                                      }),
                      "post-lowering low verify failure should surface with stable legality diagnostic");
}

bool TestCompilationChainRejectsEmptyDistributionPlan() {
    auto function = MakeDistributedMatMulStructuredFunction("");

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "empty_distribution_plan";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    return AssertTrue(!chain.success &&
                          std::any_of(chain.diagnostics.begin(),
                                      chain.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("nn.high->nn.low legality failed: post-lowering verify failed") !=
                                                 std::string::npos;
                                      }),
                      "empty distribution plan should fail during post-lowering low verification");
}

bool TestCompilationChainRejectsIllegalTileAtLowVerify() {
    auto function = MakeMatMulStructuredFunctionWithTile(3, 2, 2);

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "illegal_tile_low_verify";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    return AssertTrue(!chain.success &&
                          std::any_of(chain.diagnostics.begin(),
                                      chain.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("nn.high->nn.low legality failed: post-lowering verify failed") !=
                                                 std::string::npos;
                                      }),
                      "illegal tile should fail at post-lowering low verification");
}

bool TestCompilationChainRejectsIllegalPipelineStageAtLowVerify() {
    auto function = MakeMatMulStructuredFunctionWithPipelineStage("bad-stage");

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "illegal_pipeline_stage_low_verify";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    const bool has_legality_failure =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("nn.high->nn.low legality failed: post-lowering verify failed") != std::string::npos;
        });
    const bool has_pipeline_stage_reason =
        std::any_of(chain.diagnostics.begin(), chain.diagnostics.end(), [](const std::string& message) {
            return message.find("pipeline_stage") != std::string::npos;
        });
    return AssertTrue(!chain.success && has_legality_failure && has_pipeline_stage_reason,
                      "illegal pipeline_stage should fail during post-lowering low verification");
}

bool TestLowVerifierRejectsIllegalReshapeContract() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(1));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto input_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto output_type = mlir::RankedTensorType::get({3, 1}, builder.getF32Type());

    mlir::OperationState alloc_in_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_in_state.addTypes(input_type);
    alloc_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(10)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("input"))
    });
    auto* alloc_in = op_builder.create(alloc_in_state);

    mlir::OperationState load_in_state(op_builder.getUnknownLoc(), "nn.low.load");
    load_in_state.addOperands(alloc_in->getResult(0));
    load_in_state.addTypes(input_type);
    load_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("name", builder.getStringAttr("X"))
    });
    auto* load_in = op_builder.create(load_in_state);

    mlir::OperationState alloc_out_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_out_state.addTypes(output_type);
    alloc_out_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(11)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {3, 1})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("output"))
    });
    auto* alloc_out = op_builder.create(alloc_out_state);

    mlir::OperationState reshape_state(op_builder.getUnknownLoc(), "nn.low.reshape");
    reshape_state.addOperands({load_in->getResult(0), alloc_out->getResult(0)});
    reshape_state.addTypes(output_type);
    reshape_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {3, 1})),
        builder.getNamedAttr("target_shape", BuildI64ArrayAttr(builder, {3, 1})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low"))
    });
    op_builder.create(reshape_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("reshape must preserve element count") != std::string::npos;
                                      }),
                      "low verifier should reject reshape contracts that do not preserve element count");
}

bool TestCompilationChainReportsPostLoweringTransposeVerifyFailure() {
    auto function = MakeTransposeStructuredFunction({2, 3}, {2, 3});

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "post_lowering_transpose_verify_failure";
    request.target_description = "fake-backend";
    request.structured_function = &function;

    const auto chain = enn::mlir_bridge::BuildCompilationChain(request);
    return AssertTrue(!chain.success &&
                          std::any_of(chain.diagnostics.begin(),
                                      chain.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("nn.high->nn.low legality failed: post-lowering verify failed") !=
                                                 std::string::npos;
                                      }),
                      "post-lowering transpose verify failure should surface with stable legality diagnostic");
}

bool TestLowVerifierRejectsIllegalTransposeContract() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(1));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto input_type = mlir::RankedTensorType::get({2, 3}, builder.getF32Type());
    const auto output_type = mlir::RankedTensorType::get({2, 3}, builder.getF32Type());

    mlir::OperationState alloc_in_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_in_state.addTypes(input_type);
    alloc_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(10)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("input"))
    });
    auto* alloc_in = op_builder.create(alloc_in_state);

    mlir::OperationState load_in_state(op_builder.getUnknownLoc(), "nn.low.load");
    load_in_state.addOperands(alloc_in->getResult(0));
    load_in_state.addTypes(input_type);
    load_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("name", builder.getStringAttr("X"))
    });
    auto* load_in = op_builder.create(load_in_state);

    mlir::OperationState alloc_out_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_out_state.addTypes(output_type);
    alloc_out_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(11)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("output"))
    });
    auto* alloc_out = op_builder.create(alloc_out_state);

    mlir::OperationState transpose_state(op_builder.getUnknownLoc(), "nn.low.transpose");
    transpose_state.addOperands({load_in->getResult(0), alloc_out->getResult(0)});
    transpose_state.addTypes(output_type);
    transpose_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low"))
    });
    op_builder.create(transpose_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("transpose result shape must be [input.N, input.M]") != std::string::npos;
                                      }),
                      "low verifier should reject transpose contracts with non-transposed result shape");
}

bool TestLowVerifierRejectsIllegalExpContract() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(1));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto input_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto output_type = mlir::RankedTensorType::get({2, 3}, builder.getF32Type());

    mlir::OperationState alloc_in_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_in_state.addTypes(input_type);
    alloc_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(10)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("input"))
    });
    auto* alloc_in = op_builder.create(alloc_in_state);

    mlir::OperationState load_in_state(op_builder.getUnknownLoc(), "nn.low.load");
    load_in_state.addOperands(alloc_in->getResult(0));
    load_in_state.addTypes(input_type);
    load_in_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("name", builder.getStringAttr("X"))
    });
    auto* load_in = op_builder.create(load_in_state);

    mlir::OperationState alloc_out_state(op_builder.getUnknownLoc(), "nn.low.alloc");
    alloc_out_state.addTypes(output_type);
    alloc_out_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(11)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("role", builder.getStringAttr("output"))
    });
    auto* alloc_out = op_builder.create(alloc_out_state);

    mlir::OperationState exp_state(op_builder.getUnknownLoc(), "nn.low.exp");
    exp_state.addOperands({load_in->getResult(0), alloc_out->getResult(0)});
    exp_state.addTypes(output_type);
    exp_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(1)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 3})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low"))
    });
    op_builder.create(exp_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("input/result tensor types must match") != std::string::npos;
                                      }),
                      "low verifier should reject exp contracts with non-preserved tensor type");
}

bool TestLowVerifierRejectsDistributionOnLowAdd() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto tensor_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, "input");
    auto* alloc_rhs = build_alloc(11, 1, "input");
    auto* alloc_out = build_alloc(12, 2, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, "A");
    auto* load_rhs = build_load(alloc_rhs, 1, 1, "B");

    mlir::OperationState add_state(op_builder.getUnknownLoc(), "nn.low.add");
    add_state.addOperands({load_lhs->getResult(0), load_rhs->getResult(0), alloc_out->getResult(0)});
    add_state.addTypes(tensor_type);
    add_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("distribution", builder.getStringAttr("lhs=S(0)"))
    });
    op_builder.create(add_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("must not carry 'distribution' attribute") != std::string::npos;
                                      }),
                      "low verifier should reject distribution attribute on low add");
}

bool TestLowVerifierRejectsIllegalMatMulTile() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto lhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto rhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto out_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, lhs_type, {2, 2}, "input");
    auto* alloc_rhs = build_alloc(11, 1, rhs_type, {2, 2}, "input");
    auto* alloc_out = build_alloc(12, 2, out_type, {2, 2}, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, lhs_type, {2, 2}, "A");
    auto* load_rhs = build_load(alloc_rhs, 1, 1, rhs_type, {2, 2}, "B");

    mlir::OperationState matmul_state(op_builder.getUnknownLoc(), "nn.low.matmul");
    matmul_state.addOperands({load_lhs->getResult(0), load_rhs->getResult(0), alloc_out->getResult(0)});
    matmul_state.addTypes(out_type);
    matmul_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("tile_m", builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("tile_n", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("tile_k", builder.getI64IntegerAttr(2))
    });
    op_builder.create(matmul_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("tile_m/tile_n/tile_k must all be > 0") != std::string::npos;
                                      }),
                      "low verifier should reject non-positive matmul tile values");
}

bool TestLowVerifierAcceptsLegalPipelineStageOnLowMatMul() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto lhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto rhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto out_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, lhs_type, {2, 2}, "input");
    auto* alloc_rhs = build_alloc(11, 1, rhs_type, {2, 2}, "input");
    auto* alloc_out = build_alloc(12, 2, out_type, {2, 2}, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, lhs_type, {2, 2}, "A");
    auto* load_rhs = build_load(alloc_rhs, 1, 1, rhs_type, {2, 2}, "B");

    mlir::OperationState matmul_state(op_builder.getUnknownLoc(), "nn.low.matmul");
    matmul_state.addOperands({load_lhs->getResult(0), load_rhs->getResult(0), alloc_out->getResult(0)});
    matmul_state.addTypes(out_type);
    matmul_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("tile_m", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("tile_n", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("tile_k", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("pipeline_stage", builder.getStringAttr("main"))
    });
    op_builder.create(matmul_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(succeeded(mlir::verify(module)) && diagnostics.empty(),
                      "low verifier should accept legal pipeline_stage on low matmul");
}

bool TestLowVerifierRejectsIllegalPipelineStageValueOnLowMatMul() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto lhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto rhs_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());
    const auto out_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, lhs_type, {2, 2}, "input");
    auto* alloc_rhs = build_alloc(11, 1, rhs_type, {2, 2}, "input");
    auto* alloc_out = build_alloc(12, 2, out_type, {2, 2}, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, mlir::Type type, const std::vector<std::int64_t>& shape, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {shape[0], shape[1]})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, lhs_type, {2, 2}, "A");
    auto* load_rhs = build_load(alloc_rhs, 1, 1, rhs_type, {2, 2}, "B");

    mlir::OperationState matmul_state(op_builder.getUnknownLoc(), "nn.low.matmul");
    matmul_state.addOperands({load_lhs->getResult(0), load_rhs->getResult(0), alloc_out->getResult(0)});
    matmul_state.addTypes(out_type);
    matmul_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("tile_m", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("tile_n", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("tile_k", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("pipeline_stage", builder.getStringAttr("middle"))
    });
    op_builder.create(matmul_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("'pipeline_stage' must be one of prologue/main/epilogue") !=
                                                 std::string::npos;
                                      }),
                      "low verifier should reject illegal pipeline_stage values on low matmul");
}

bool TestLowVerifierRejectsPipelineStageOnLowAdd() {
    mlir::MLIRContext context;
    enn::mlir_bridge::RegisterNNDialect(context);
    context.loadDialect<mlir::func::FuncDialect>();

    std::vector<std::string> diagnostics;
    mlir::ScopedDiagnosticHandler diagnostic_handler(&context, [&](mlir::Diagnostic& diagnostic) {
        std::string text;
        llvm::raw_string_ostream os(text);
        diagnostic.print(os);
        diagnostics.push_back(os.str());
        return mlir::success();
    });

    mlir::Builder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    const auto function_type = builder.getFunctionType({}, {});
    auto func = mlir::func::FuncOp::create(builder.getUnknownLoc(), "main", function_type);
    func->setAttr("enn.root_value", builder.getI64IntegerAttr(2));
    auto* entry_block = func.addEntryBlock();
    mlir::OpBuilder op_builder(entry_block, entry_block->begin());

    const auto tensor_type = mlir::RankedTensorType::get({2, 2}, builder.getF32Type());

    auto build_alloc = [&](std::int64_t result_id, std::int64_t buffer, const char* role) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.alloc");
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("role", builder.getStringAttr(role))
        });
        return op_builder.create(state);
    };

    auto* alloc_lhs = build_alloc(10, 0, "input");
    auto* alloc_rhs = build_alloc(11, 1, "input");
    auto* alloc_out = build_alloc(12, 2, "output");

    auto build_load = [&](mlir::Operation* alloc, std::int64_t result_id, std::int64_t buffer, const char* name) {
        mlir::OperationState state(op_builder.getUnknownLoc(), "nn.low.load");
        state.addOperands(alloc->getResult(0));
        state.addTypes(tensor_type);
        state.addAttributes({
            builder.getNamedAttr("result_id", builder.getI64IntegerAttr(result_id)),
            builder.getNamedAttr("buffer", builder.getI64IntegerAttr(buffer)),
            builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
            builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
            builder.getNamedAttr("layout", builder.getStringAttr("flat")),
            builder.getNamedAttr("domain", builder.getStringAttr("low")),
            builder.getNamedAttr("name", builder.getStringAttr(name))
        });
        return op_builder.create(state);
    };

    auto* load_lhs = build_load(alloc_lhs, 0, 0, "A");
    auto* load_rhs = build_load(alloc_rhs, 1, 1, "B");

    mlir::OperationState add_state(op_builder.getUnknownLoc(), "nn.low.add");
    add_state.addOperands({load_lhs->getResult(0), load_rhs->getResult(0), alloc_out->getResult(0)});
    add_state.addTypes(tensor_type);
    add_state.addAttributes({
        builder.getNamedAttr("result_id", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("buffer", builder.getI64IntegerAttr(2)),
        builder.getNamedAttr("shape", BuildI64ArrayAttr(builder, {2, 2})),
        builder.getNamedAttr("dtype", builder.getStringAttr("f32")),
        builder.getNamedAttr("layout", builder.getStringAttr("flat")),
        builder.getNamedAttr("domain", builder.getStringAttr("low")),
        builder.getNamedAttr("pipeline_stage", builder.getStringAttr("main"))
    });
    op_builder.create(add_state);
    op_builder.create<mlir::func::ReturnOp>(op_builder.getUnknownLoc());
    module.push_back(func);

    return AssertTrue(failed(mlir::verify(module)) &&
                          std::any_of(diagnostics.begin(),
                                      diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("must not carry 'pipeline_stage' attribute") != std::string::npos;
                                      }),
                      "low verifier should reject pipeline_stage on low add");
}

bool TestLoweringMinimalBufferPlanning() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "X";
    input.output_tensor = MakeTensor({4, 4}, enn::DTypeKind::Float32);
    const int input_id = graph.AddNodeEx(std::move(input)).node_id;

    enn::ir::AddNodeRequest reshape;
    reshape.op = enn::OpKind::Reshape;
    reshape.inputs = {input_id};
    reshape.name = "ReshapeX";
    reshape.input_tensors = {MakeTensor({4, 4}, enn::DTypeKind::Float32)};
    reshape.output_tensor = MakeTensor({2, 8}, enn::DTypeKind::Float32);
    reshape.target_shape = {2, 8};
    const int reshape_id = graph.AddNodeEx(std::move(reshape)).node_id;

    enn::ir::AddNodeRequest unpack;
    unpack.op = enn::OpKind::Unpack;
    unpack.inputs = {reshape_id};
    unpack.name = "UnpackX";
    unpack.input_tensors = {MakeTensor({2, 8}, enn::DTypeKind::Float32)};
    unpack.output_tensor = MakeTensor({2, 8}, enn::DTypeKind::Float32);
    const int root_id = graph.AddNodeEx(std::move(unpack)).node_id;
    graph.set_root(root_id);

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "buffer_plan_test";
    request.logical_graph = &graph;

    enn::lowering::LoweringOptions options;
    options.enable_buffer_planning = true;
    const auto lowered = lowering.Lower(request, options);
    if (!AssertTrue(lowered.success, "lowering should succeed with minimal buffer planning enabled")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("buffer=") != std::string::npos,
                    "lowered IR should materialize minimal buffer assignments")) {
        return false;
    }
    if (!AssertTrue(lowered.structured_function.ops.size() >= 3, "buffer planning test graph should materialize three ops")) {
        return false;
    }

    const auto& input_op = lowered.structured_function.ops[0];
    const auto& reshape_op = lowered.structured_function.ops[1];
    const auto& unpack_op = lowered.structured_function.ops[2];
    if (!AssertTrue(input_op.buffer_id >= 0, "input op should get a concrete buffer id")) {
        return false;
    }
    if (!AssertTrue(reshape_op.buffer_id == input_op.buffer_id && reshape_op.alias_operand_index == 0,
                    "reshape should alias its operand buffer under minimal planning")) {
        return false;
    }
    return AssertTrue(unpack_op.buffer_id == reshape_op.buffer_id && unpack_op.alias_operand_index == 0,
                      "unpack should alias its operand buffer under minimal planning");
}

bool TestGreedyBufferPlanReusesNonOverlappingLifetimes() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({4, 4}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({4, 4}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest mm;
    mm.op = enn::OpKind::MatMul;
    mm.inputs = {a_id, b_id};
    mm.name = "MatMulAB";
    mm.input_tensors = {MakeTensor({4, 4}, enn::DTypeKind::Float32), MakeTensor({4, 4}, enn::DTypeKind::Float32)};
    mm.output_tensor = MakeTensor({4, 4}, enn::DTypeKind::Float32);
    const int mm_id = graph.AddNodeEx(std::move(mm)).node_id;

    enn::ir::AddNodeRequest add;
    add.op = enn::OpKind::Add;
    add.inputs = {mm_id, mm_id};
    add.name = "AddMM";
    add.input_tensors = {MakeTensor({4, 4}, enn::DTypeKind::Float32), MakeTensor({4, 4}, enn::DTypeKind::Float32)};
    add.output_tensor = MakeTensor({4, 4}, enn::DTypeKind::Float32);
    const int root_id = graph.AddNodeEx(std::move(add)).node_id;
    graph.set_root(root_id);

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "greedy_buffer_test";
    request.logical_graph = &graph;

    enn::lowering::LoweringOptions options;
    options.enable_buffer_planning = true;
    const auto lowered = lowering.Lower(request, options);
    if (!AssertTrue(lowered.success, "lowering should succeed with greedy buffer planning")) {
        return false;
    }

    if (!AssertTrue(lowered.structured_function.ops.size() >= 4, "greedy test graph should have at least 4 ops")) {
        return false;
    }

    const auto& input_a = lowered.structured_function.ops[0];
    const auto& input_b = lowered.structured_function.ops[1];
    const auto& matmul = lowered.structured_function.ops[2];
    const auto& add_op = lowered.structured_function.ops[3];

    // A and B are read by matmul (op 2), then dead. Add (op 3) should reuse one of their buffers.
    if (!AssertTrue(input_a.buffer_id != input_b.buffer_id,
                    "inputs A and B should get distinct buffer ids")) {
        return false;
    }
    if (!AssertTrue(matmul.buffer_id >= 0 && matmul.buffer_id != input_a.buffer_id &&
                        matmul.buffer_id != input_b.buffer_id,
                    "matmul should get its own buffer (inputs still live when matmul runs)")) {
        return false;
    }
    // After matmul, A and B are dead. Add should reuse one of their buffers.
    if (!AssertTrue(add_op.buffer_id == input_a.buffer_id || add_op.buffer_id == input_b.buffer_id,
                    "add op should reuse a dead input buffer")) {
        return false;
    }

    // Check that buffer plan stats appear in diagnostics
    bool found_stats = false;
    for (const auto& note : lowered.diagnostics.notes) {
        if (note.find("buffer plan [") != std::string::npos) {
            found_stats = true;
            break;
        }
    }
    return AssertTrue(found_stats, "lowering diagnostics should contain buffer plan stats");
}

bool TestGreedyBufferPlanComputesPeakBytes() {
    enn::ir::LogicalGraph graph;

    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({8, 8}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({8, 8}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest mm;
    mm.op = enn::OpKind::MatMul;
    mm.inputs = {a_id, b_id};
    mm.name = "MM";
    mm.input_tensors = {MakeTensor({8, 8}, enn::DTypeKind::Float32), MakeTensor({8, 8}, enn::DTypeKind::Float32)};
    mm.output_tensor = MakeTensor({8, 8}, enn::DTypeKind::Float32);
    const int mm_id = graph.AddNodeEx(std::move(mm)).node_id;

    graph.set_root(mm_id);

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "peak_test";
    request.logical_graph = &graph;

    enn::lowering::LoweringOptions options;
    options.enable_buffer_planning = true;
    const auto lowered = lowering.Lower(request, options);
    if (!AssertTrue(lowered.success, "lowering should succeed for peak bytes test")) {
        return false;
    }

    // 3 ops: input A, input B, matmul. All three are live simultaneously at the matmul op.
    // Each tensor is 8*8=64 elements * 8 bytes = 512 bytes. Peak = 3 * 512 = 1536.
    constexpr std::size_t expected_peak = 3 * 64 * sizeof(double);

    bool found_peak = false;
    for (const auto& note : lowered.diagnostics.notes) {
        if (note.find("buffer plan [") != std::string::npos) {
            if (!AssertTrue(note.find(std::to_string(expected_peak)) != std::string::npos ||
                                note.find(std::to_string(expected_peak + 1)) != std::string::npos ||
                                note.find(std::to_string(expected_peak - 1)) != std::string::npos,
                            "peak bytes should be approximately " + std::to_string(expected_peak))) {
                return false;
            }
            found_peak = true;
            break;
        }
    }
    return AssertTrue(found_peak, "lowering diagnostics should report peak bytes");
}

bool TestIRValidatorRejectsIllegalGraph() {
    enn::ir::LogicalGraph graph;
    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({64, 33}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({32, 16}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest mm;
    mm.op = enn::OpKind::MatMul;
    mm.inputs = {a_id, b_id};
    mm.input_tensors = {MakeTensor({64, 33}, enn::DTypeKind::Float32), MakeTensor({32, 16}, enn::DTypeKind::Float32)};
    mm.output_tensor = MakeTensor({64, 16}, enn::DTypeKind::Float32);
    mm.name = "BadMM";
    mm.sbp = enn::SbpKind::Partial;
    const int mm_id = graph.AddNodeEx(std::move(mm)).node_id;
    graph.set_root(mm_id);

    enn::ir::IRValidator validator;
    const auto result = validator.Validate(graph);
    return AssertTrue(!result.success && !result.errors.empty(), "validator should reject illegal graph");
}

bool TestIRValidatorRejectsSBPInvalidGraph() {
    enn::ir::LogicalGraph graph;
    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "X";
    input.output_tensor = MakeTensor({32, 32}, enn::DTypeKind::Float32);
    const int input_id = graph.AddNodeEx(std::move(input)).node_id;

    enn::ir::AddNodeRequest shard;
    shard.op = enn::OpKind::Shard;
    shard.name = "BadShard";
    shard.inputs = {input_id};
    shard.input_tensors = {MakeTensor({32, 32}, enn::DTypeKind::Float32)};
    shard.output_tensor = MakeTensor({16, 32}, enn::DTypeKind::Float32);
    shard.shard_axis = 0;
    shard.shard_parts = 2;
    shard.sbp = enn::SbpKind::Broadcast;
    const int shard_id = graph.AddNodeEx(std::move(shard)).node_id;
    graph.set_root(shard_id);

    enn::ir::IRValidator validator;
    const auto result = validator.Validate(graph);
    return AssertTrue(!result.success, "validator should reject invalid sbp/operator combination");
}

bool TestIRValidatorRejectsMemoryOverflow() {
    enn::ir::LogicalGraph graph;
    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "HugeTensor";
    input.output_tensor = MakeTensor({4096, 4096}, enn::DTypeKind::Float32);
    const int root_id = graph.AddNodeEx(std::move(input)).node_id;
    graph.set_root(root_id);

    enn::ir::IRValidator validator;
    enn::ir::IRValidatorOptions options;
    options.max_tensor_bytes = 1024;
    options.max_graph_bytes = 2048;
    const auto result = validator.Validate(graph, options);
    return AssertTrue(!result.success, "validator should reject tensor beyond memory cap");
}

bool TestInputTensorsConsistencyNegativeCases() {
    enn::ir::LogicalGraph graph;
    enn::ir::AddNodeRequest a;
    a.op = enn::OpKind::Input;
    a.name = "A";
    a.output_tensor = MakeTensor({16, 16}, enn::DTypeKind::Float32);
    const int a_id = graph.AddNodeEx(std::move(a)).node_id;

    enn::ir::AddNodeRequest b;
    b.op = enn::OpKind::Input;
    b.name = "B";
    b.output_tensor = MakeTensor({16, 16}, enn::DTypeKind::Float32);
    const int b_id = graph.AddNodeEx(std::move(b)).node_id;

    enn::ir::AddNodeRequest bad_count;
    bad_count.op = enn::OpKind::Add;
    bad_count.inputs = {a_id, b_id};
    bad_count.name = "BadCount";
    bad_count.input_tensors = {MakeTensor({16, 16}, enn::DTypeKind::Float32)};
    bad_count.output_tensor = MakeTensor({16, 16}, enn::DTypeKind::Float32);
    const auto bad_count_result = graph.AddNodeEx(std::move(bad_count));
    if (!AssertTrue(!bad_count_result.success, "AddNodeEx should reject input_tensors count mismatch")) {
        return false;
    }

    enn::ir::AddNodeRequest bad_shape;
    bad_shape.op = enn::OpKind::Add;
    bad_shape.inputs = {a_id, b_id};
    bad_shape.name = "BadShape";
    bad_shape.input_tensors = {MakeTensor({16, 16}, enn::DTypeKind::Float32), MakeTensor({8, 8}, enn::DTypeKind::Float32)};
    bad_shape.output_tensor = MakeTensor({16, 16}, enn::DTypeKind::Float32);
    const int bad_shape_id = graph.AddNodeEx(std::move(bad_shape)).node_id;
    graph.set_root(bad_shape_id);

    enn::ir::IRValidator validator;
    enn::ir::IRValidatorOptions options;
    options.require_input_tensors_for_non_input = true;
    const auto result = validator.Validate(graph, options);
    return AssertTrue(!result.success, "validator should reject semantic mismatch between input_tensors and producer");
}

bool TestPipelineValidatorPolicy() {
    enn::CompilerPipeline pipeline;
    enn::PipelineRunOptions options;
    options.emit_validation_errors = false;
    options.ir_validator_options.max_tensor_bytes = 1024;
    options.ir_validator_options.max_graph_bytes = 4096;
    const bool succeeded = pipeline.Run("build/artifacts", nullptr, options);
    return AssertTrue(!succeeded, "pipeline should fail early when validator policy is tightened");
}

bool TestAutoVectorizeAndExtract() {
    enn::frontend::Frontend frontend;
    const auto graph = frontend.BuildAttentionLikeSeedGraph();

    enn::egraph::EGraphEngine egraph;
    if (egraph.ImportFromLogical(graph) < 0) {
        return false;
    }

    enn::rewrite::RewriteEngine rewrite;
    rewrite.RunAutoVectorize(egraph);
    rewrite.RunFoldNopPack(egraph);

    bool has_blocked_matmul = false;
    for (const int class_id : egraph.RootClassIds()) {
        for (const auto& node : egraph.GetClassById(class_id).nodes) {
            if (node.op == enn::OpKind::MatMul && node.layout == enn::LayoutKind::Blocked) {
                has_blocked_matmul = true;
            }
        }
    }
    if (!AssertTrue(has_blocked_matmul, "auto vectorize should create blocked matmul candidates")) {
        return false;
    }

    enn::cost::CostModel cost_model;
    enn::extract::Extractor extractor;
    const auto result = extractor.ExtractBest(egraph, cost_model);
    if (!AssertTrue(result.success, "extractor should find a SAT-style feasible selection")) {
        return false;
    }
    return AssertTrue(result.plan.find("MatMul") != std::string::npos &&
                          result.plan.find("[blocked]") != std::string::npos,
                      "extractor should prefer blocked matmul path");
}

bool TestDistributionAndSchedule() {
    enn::distribution::AutoDistribution distribution;
    const auto dist = distribution.SearchMatMul(256, 256, 256, 8.0);
    if (!AssertTrue(dist.feasible, "distribution search should return feasible strategy")) {
        return false;
    }
    if (!AssertTrue(dist.memory_mb <= 8.0, "distribution result should satisfy memory cap")) {
        return false;
    }

    enn::schedule::AutoSchedule scheduler;
    const auto schedule_problem = MakeLocalScheduleProblem(dist, distribution.hardware(), 256, 256, 256);
    if (!AssertTrue(schedule_problem.local_m > 0 && schedule_problem.local_m <= schedule_problem.global_m &&
                        schedule_problem.local_n > 0 && schedule_problem.local_n <= schedule_problem.global_n &&
                        schedule_problem.local_k > 0 && schedule_problem.local_k <= schedule_problem.global_k,
                    "local schedule problem should be derived from distribution result")) {
        return false;
    }

    const auto candidates = scheduler.EnumerateMatMul(schedule_problem);
    if (!AssertTrue(!candidates.empty(), "auto schedule should enumerate tile candidates")) {
        return false;
    }
    const auto sched = scheduler.SearchMatMul(schedule_problem);
    if (!AssertTrue(sched.tile_m > 0 && sched.tile_m <= schedule_problem.local_m && sched.tile_n > 0 &&
                        sched.tile_n <= schedule_problem.local_n && sched.tile_k > 0 &&
                        sched.tile_k <= schedule_problem.local_k,
                    "auto schedule should return a legal tile")) {
        return false;
    }
    if (!AssertTrue(sched.problem_m == schedule_problem.local_m && sched.problem_n == schedule_problem.local_n &&
                        sched.problem_k == schedule_problem.local_k,
                    "schedule candidate should record local problem shape")) {
        return false;
    }

    double enumerated_best = candidates.front().total_cost;
    for (const auto& candidate : candidates) {
        enumerated_best = std::min(enumerated_best, candidate.total_cost);
    }
    if (!AssertTrue(std::abs(sched.total_cost - enumerated_best) < 1.0e-9,
                    "auto schedule should pick the lowest-cost enumerated candidate")) {
        return false;
    }

    const auto debug = scheduler.ToDebugString(sched);
    return AssertTrue(debug.find("roofline_ms=") != std::string::npos &&
                          debug.find("occupancy_penalty=") != std::string::npos &&
                          debug.find("local=") != std::string::npos && debug.find("bound=") != std::string::npos,
                      "schedule debug string should include local-shape roofline breakdown");
}

bool TestDistributionDagAndBridge() {
    struct InMemoryBridge final : enn::distribution::DistributionBridge {
        enn::distribution::DistributionGraph graph;
        std::unordered_map<std::string, enn::distribution::DistributionCandidate> annotations;

        enn::distribution::DistributionGraph BuildGraph() const override {
            return graph;
        }

        bool AnnotateNode(const std::string& node_id, const enn::distribution::DistributionCandidate& candidate) override {
            annotations[node_id] = candidate;
            return true;
        }
    };

    InMemoryBridge bridge;
    enn::distribution::DistributionNode n0;
    n0.id = "mm0";
    n0.op = enn::OpKind::MatMul;
    n0.matmul = enn::distribution::MatMulProblem{"mm0", 128, 128, 128, 4.0};
    if (!AssertTrue(bridge.graph.AddNode(n0), "dag should accept first node")) {
        return false;
    }

    enn::distribution::DistributionNode n1;
    n1.id = "mm1";
    n1.op = enn::OpKind::MatMul;
    n1.matmul = enn::distribution::MatMulProblem{"mm1", 128, 128, 128, 4.0};
    if (!AssertTrue(bridge.graph.AddNode(n1), "dag should accept second node")) {
        return false;
    }

    enn::distribution::DistributionNode n2;
    n2.id = "mm2";
    n2.op = enn::OpKind::MatMul;
    n2.matmul = enn::distribution::MatMulProblem{"mm2", 128, 128, 128, 4.0};
    if (!AssertTrue(bridge.graph.AddNode(n2), "dag should accept third node")) {
        return false;
    }

    if (!AssertTrue(bridge.graph.AddDependency("mm0", "mm1", 0), "dag should accept lhs dependency")) {
        return false;
    }
    if (!AssertTrue(bridge.graph.AddDependency("mm2", "mm1", 1), "dag should accept rhs dependency")) {
        return false;
    }
    const auto incoming = bridge.graph.IncomingEdges("mm1");
    if (!AssertTrue(incoming.size() == 2, "dag should expose two incoming edges")) {
        return false;
    }

    const auto topo = bridge.graph.TopologicalOrder();
    if (!AssertTrue(topo.size() == 3 && topo.back() == "mm1", "dag should keep topological order")) {
        return false;
    }

    enn::distribution::DistributionPassDriver driver;
    enn::distribution::SearchOptions options;
    options.beam_width = 3;
    options.keep_pareto_frontier = true;
    const auto result = driver.Run(bridge, options);
    if (!AssertTrue(result.success, "distribution pass driver should schedule dag")) {
        return false;
    }
    if (!AssertTrue(result.node_plans.size() == 3, "dag should produce node plans for all dag nodes")) {
        return false;
    }
    return AssertTrue(bridge.annotations.size() == 3, "bridge should receive annotations for all dag nodes");
}

bool TestDotExport() {
    enn::frontend::Frontend frontend;
    const auto graph = frontend.BuildAttentionLikeSeedGraph();

    enn::egraph::EGraphEngine egraph;
    if (egraph.ImportFromLogical(graph) < 0) {
        return false;
    }

    enn::rewrite::RewriteEngine rewrite;
    rewrite.RunAutoVectorize(egraph);

    enn::cost::CostModel cost_model;
    enn::extract::Extractor extractor;
    const auto result = extractor.ExtractBest(egraph, cost_model);
    if (!result.success) {
        return false;
    }

    const std::string dot_path = "build/artifacts/test_egraph.dot";
    enn::visualize::DotExporter exporter;
    if (!AssertTrue(exporter.WriteEGraph(egraph, dot_path, &result.selected_node_index), "dot file should be written")) {
        return false;
    }

    if (!AssertTrue(std::filesystem::exists(dot_path), "dot file path should exist")) {
        return false;
    }

    std::ifstream in(dot_path);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return AssertTrue(content.find("digraph EGraph") != std::string::npos, "dot output should contain graph header");
}

bool TestEGraphExtensionInterfaces() {
    enn::egraph::EGraphEngine egraph;

    enn::egraph::ENode input_a;
    input_a.op = enn::OpKind::Input;
    input_a.label = "A";
    const int class_a = egraph.AddENode(input_a);

    enn::egraph::ENode input_b;
    input_b.op = enn::OpKind::Input;
    input_b.label = "B";
    const int class_b = egraph.AddENode(input_b);

    egraph.RegisterCanonicalizer(enn::OpKind::Add, [](enn::egraph::ENode& node) {
        if (node.children.size() == 2 && node.children[0] > node.children[1]) {
            std::swap(node.children[0], node.children[1]);
        }
    });

    enn::egraph::ENode add_lhs_rhs;
    add_lhs_rhs.op = enn::OpKind::Add;
    add_lhs_rhs.children = {class_a, class_b};
    const int add_class_0 = egraph.AddENode(add_lhs_rhs);

    enn::egraph::ENode add_rhs_lhs;
    add_rhs_lhs.op = enn::OpKind::Add;
    add_rhs_lhs.children = {class_b, class_a};
    const int add_class_1 = egraph.AddENode(add_rhs_lhs);
    if (!AssertTrue(add_class_0 == add_class_1, "canonicalizer should normalize commutative add children order")) {
        return false;
    }

    const bool metadata_set = egraph.SetEClassMetadata(add_class_0, "phase", "rewrite");
    if (!AssertTrue(metadata_set, "metadata set should succeed")) {
        return false;
    }
    const auto* metadata = egraph.TryGetEClassMetadata(add_class_0);
    if (!AssertTrue(metadata != nullptr, "metadata should be queryable")) {
        return false;
    }
    const auto phase_it = metadata->attributes.find("phase");
    if (!AssertTrue(phase_it != metadata->attributes.end() && phase_it->second == "rewrite",
                    "metadata key/value should be persisted")) {
        return false;
    }

    egraph.MarkDirty(add_class_0);
    if (!AssertTrue(egraph.dirty_class_count() > 0, "mark dirty should track pending classes")) {
        return false;
    }

    enn::egraph::RebuildOptions options;
    options.max_rounds = 4;
    options.incremental = true;
    const auto rebuild = egraph.RebuildEx(options);
    if (!AssertTrue(rebuild.success, "rebuild ex should succeed")) {
        return false;
    }
    if (!AssertTrue(egraph.dirty_class_count() == 0, "rebuild should clear dirty worklist")) {
        return false;
    }

    const auto merge = egraph.MergeEx(class_a, class_b);
    if (!AssertTrue(merge.success && merge.changed, "merge ex should merge two distinct input classes")) {
        return false;
    }

    const auto rebuild_after_merge = egraph.RebuildEx(options);
    return AssertTrue(rebuild_after_merge.success, "rebuild ex should remain callable after merge");
}

bool TestEGraphDomainIsolationAndMergeGuard() {
    enn::egraph::EGraphEngine egraph;
    enn::egraph::MergePolicy policy;
    policy.allow_cross_domain_merge = false;
    policy.allow_semantic_layout_bridge = false;
    policy.allow_semantic_distribution_bridge = false;
    policy.allow_layout_distribution_bridge = false;
    egraph.SetMergePolicy(policy);

    enn::egraph::ENode a;
    a.op = enn::OpKind::Input;
    a.label = "A";
    const int class_a = egraph.AddENode(a);

    enn::egraph::ENode b;
    b.op = enn::OpKind::Input;
    b.label = "B";
    const int class_b = egraph.AddENode(b);

    enn::egraph::ENode add_semantic;
    add_semantic.op = enn::OpKind::Add;
    add_semantic.children = {class_a, class_b};
    add_semantic.domain = enn::egraph::EquivalenceDomain::Semantic;
    const int class_semantic = egraph.AddENode(add_semantic);

    enn::egraph::ENode add_layout = add_semantic;
    add_layout.domain = enn::egraph::EquivalenceDomain::Layout;
    const int class_layout = egraph.AddENode(add_layout);

    if (!AssertTrue(class_semantic != class_layout, "same op/children across domains should not be deduped")) {
        return false;
    }

    const auto merge = egraph.MergeEx(class_semantic, class_layout);
    if (!AssertTrue(!merge.success && !merge.changed, "cross-domain merge should be rejected by guard policy")) {
        return false;
    }
    return AssertTrue(egraph.merge_rejection_count() > 0, "merge rejection count should be tracked");
}

bool TestDataflowFoldTwoTransposes() {
    enn::ir::LogicalGraph graph;
    // X → Transpose → Transpose → root
    enn::ir::AddNodeRequest input;
    input.op = enn::OpKind::Input;
    input.name = "X";
    input.output_tensor = MakeTensor({2, 3}, enn::DTypeKind::Float32);
    int x_id = graph.AddNodeEx(std::move(input)).node_id;
    enn::ir::AddNodeRequest t1;
    t1.op = enn::OpKind::Transpose; t1.inputs = {x_id}; t1.name = "T1";
    t1.input_tensors = {MakeTensor({2, 3}, enn::DTypeKind::Float32)};
    t1.output_tensor = MakeTensor({3, 2}, enn::DTypeKind::Float32);
    int t1_id = graph.AddNodeEx(std::move(t1)).node_id;
    enn::ir::AddNodeRequest t2;
    t2.op = enn::OpKind::Transpose; t2.inputs = {t1_id}; t2.name = "T2";
    t2.input_tensors = {MakeTensor({3, 2}, enn::DTypeKind::Float32)};
    t2.output_tensor = MakeTensor({2, 3}, enn::DTypeKind::Float32);
    int root_id = graph.AddNodeEx(std::move(t2)).node_id;
    graph.set_root(root_id);

    enn::rewrite::DataflowRewriteEngine engine;
    engine.AddRule(enn::rewrite::MakeFoldTwoTransposesRule());
    int applied = engine.Run(&graph);
    return AssertTrue(applied >= 1, "FoldTwoTransposes should apply to transpose chain");
}

bool TestRewritePhasesAndBudgetStop() {
    enn::frontend::Frontend frontend;
    const auto graph = frontend.BuildAttentionLikeSeedGraph();
    enn::egraph::EGraphEngine egraph;
    if (!AssertTrue(egraph.ImportFromLogical(graph) >= 0, "should import graph for phased rewrite")) {
        return false;
    }

    enn::rewrite::RewriteEngine rewrite;
    enn::rewrite::SaturationOptions options;
    options.semantic_max_iters = 4;
    options.layout_max_iters = 4;
    options.distribution_max_iters = 1;
    options.max_enodes = 2;
    options.max_eclasses = 2;
    const auto result = rewrite.RunPhasedSaturation(egraph, options);

    if (!AssertTrue(result.reached_budget, "phased rewrite should stop under tiny budget")) {
        return false;
    }
    if (!AssertTrue(!result.stop_reason.empty(), "budget stop should expose stop reason")) {
        return false;
    }
    if (!AssertTrue(result.phase_stats.size() >= 1, "phased rewrite should expose phase stats")) {
        return false;
    }
    if (!AssertTrue(result.phase_stats.front().phase == enn::rewrite::RewritePhaseKind::Semantic,
                    "phase order should start from semantic")) {
        return false;
    }
    return AssertTrue(!rewrite.RegisteredRules().empty(), "rewrite rules should be registered with phase metadata");
}

bool TestGlobalExtractorBeatsLegacyOnCycleTrap() {
    enn::egraph::EGraphEngine egraph;

    enn::egraph::ENode input;
    input.op = enn::OpKind::Input;
    input.label = "X";
    const int input_class = egraph.AddENode(input);

    enn::egraph::ENode exp;
    exp.op = enn::OpKind::Exp;
    exp.children = {input_class};
    const int root_class = egraph.AddENode(exp);

    enn::egraph::ENode recursive_add;
    recursive_add.op = enn::OpKind::Add;
    recursive_add.children = {root_class, root_class};
    egraph.AddAlternative(root_class, recursive_add);
    if (!AssertTrue(egraph.SetRootChecked(root_class), "manual egraph should set valid root for extraction")) {
        return false;
    }

    enn::cost::CostModel cost_model;
    enn::extract::Extractor extractor;
    enn::extract::ExtractionOptions global_options;
    global_options.strategy = enn::extract::ExtractStrategy::GlobalMemoized;
    const auto global_result = extractor.ExtractBest(egraph, cost_model, global_options);

    const auto legacy_result = extractor.ExtractBestLegacy(egraph, cost_model);

    if (!AssertTrue(global_result.success && legacy_result.success, "both extractors should produce a candidate")) {
        return false;
    }

    const auto& root_nodes = egraph.GetClassById(egraph.Find(root_class)).nodes;
    const int global_choice = global_result.selected_node_index.at(egraph.Find(root_class));
    const int legacy_choice = legacy_result.selected_node_index.at(egraph.Find(root_class));
    if (!AssertTrue(root_nodes.at(static_cast<std::size_t>(global_choice)).op != enn::OpKind::Add,
                    "global extractor should avoid recursive self-cycle alternative")) {
        return false;
    }
    if (!AssertTrue(root_nodes.at(static_cast<std::size_t>(legacy_choice)).op == enn::OpKind::Add,
                    "legacy extractor should expose cycle-trap baseline for comparison")) {
        return false;
    }
    return AssertTrue(legacy_result.plan.find("<cycle:eclass=") != std::string::npos,
                      "legacy explain output should include cycle marker instead of crashing");
}

bool TestExtractorRootErrorContext() {
    enn::egraph::EGraphEngine egraph;
    enn::cost::CostModel cost_model;
    enn::extract::Extractor extractor;

    enn::extract::ExtractionOptions global_options;
    global_options.strategy = enn::extract::ExtractStrategy::GlobalMemoized;
    global_options.emit_plan = false;
    const auto global_result = extractor.ExtractBest(egraph, cost_model, global_options);
    if (!AssertTrue(!global_result.success, "global extractor should fail when root is unset")) {
        return false;
    }
    if (!AssertTrue(global_result.error_message.find("root is unset") != std::string::npos,
                    "global extractor should expose explicit root error context")) {
        return false;
    }

    const auto legacy_result = extractor.ExtractBestLegacy(egraph, cost_model, false);
    if (!AssertTrue(!legacy_result.success, "legacy extractor should fail when root is unset")) {
        return false;
    }
    return AssertTrue(legacy_result.error_message.find("root is unset") != std::string::npos,
                      "legacy extractor should expose explicit root error context");
}

bool TestLoweringUsesSelectedExtractGraph() {
    enn::egraph::EGraphEngine egraph;

    enn::egraph::ENode a;
    a.op = enn::OpKind::Input;
    a.label = "A";
    a.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int a_class = egraph.AddENode(a);

    enn::egraph::ENode b;
    b.op = enn::OpKind::Input;
    b.label = "B";
    b.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int b_class = egraph.AddENode(b);

    enn::egraph::ENode selected_mm;
    selected_mm.op = enn::OpKind::MatMul;
    selected_mm.label = "MM_selected";
    selected_mm.children = {a_class, b_class};
    selected_mm.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    selected_mm.layout = enn::LayoutKind::Blocked;
    selected_mm.sbp = enn::SbpKind::Split;
    const int root_class = egraph.AddENode(selected_mm);

    enn::egraph::ENode unselected_add;
    unselected_add.op = enn::OpKind::Add;
    unselected_add.label = "MM_unselected";
    unselected_add.children = {a_class, b_class};
    unselected_add.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    egraph.AddAlternative(root_class, unselected_add);
    if (!AssertTrue(egraph.SetRootChecked(root_class), "manual egraph should set valid root")) {
        return false;
    }

    const int canonical_root = egraph.Find(root_class);
    const auto& root_nodes = egraph.GetClassById(canonical_root).nodes;
    int selected_index = -1;
    for (int i = 0; i < static_cast<int>(root_nodes.size()); ++i) {
        if (root_nodes.at(static_cast<std::size_t>(i)).label == "MM_selected") {
            selected_index = i;
            break;
        }
    }
    if (!AssertTrue(selected_index >= 0, "test should find selected candidate in root eclass")) {
        return false;
    }

    std::unordered_map<int, int> selected_nodes;
    selected_nodes[egraph.Find(a_class)] = 0;
    selected_nodes[egraph.Find(b_class)] = 0;
    selected_nodes[canonical_root] = selected_index;

    enn::lowering::LoweringPipeline lowering;
    enn::lowering::LoweringRequest request;
    request.entry_function = "selected_lowering_test";
    request.selected_egraph = &egraph;
    request.selected_node_index = &selected_nodes;
    request.distribution_plan = "lhs=S(0), rhs=B, out=S(0), feasible=true";
    request.schedule_plan = "local=64x64x64, tile=16x8x4, total=0.01";

    enn::lowering::LoweringOptions options;
    options.ir_dialect = enn::lowering::LoweredIrDialect::MlirLike;
    const auto lowered = lowering.Lower(request, options);
    if (!AssertTrue(lowered.success, "lowering should succeed on selected extract graph path")) {
        return false;
    }
    if (!AssertTrue(lowered.used_real_mlir && !lowered.mlir_text.empty() && lowered.lowered_ir == lowered.mlir_text,
                    "selected lowering should use real MLIR and expose printed module text")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("MM_unselected") == std::string::npos,
                    "unselected alternatives should not enter executable lowering IR")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("MM_selected") != std::string::npos &&
                        lowered.lowered_ir.find("\"nn.high.matmul\"") != std::string::npos,
                    "selected candidate should be materialized into lowering IR")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("\"nn.high.distribution\"") != std::string::npos &&
                        lowered.lowered_ir.find("\"nn.high.tile_loop\"") == std::string::npos &&
                        lowered.lowered_ir.find("tile_m = 16") != std::string::npos &&
                        lowered.lowered_ir.find("pass_marker = \"tile-normalized\"") != std::string::npos,
                    "distribution metadata should remain visible and tile metadata should be materialized onto nn.matmul")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("func.func @selected_lowering_test") != std::string::npos &&
                        lowered.lowered_ir.find("enn.selected_eclasses") != std::string::npos &&
                        lowered.lowered_ir.find("enn.root_value") != std::string::npos,
                    "real MLIR print should retain function boundary and selected-root metadata")) {
        return false;
    }
    if (!AssertTrue(lowered.structured_function.root_value_id >= 0 &&
                        lowered.structured_function.ops.size() >= 4,
                    "structured lowering output should expose root and concrete op sequence")) {
        return false;
    }
    return AssertTrue(lowered.lowered_ir.find("split") != std::string::npos &&
                          lowered.lowered_ir.find("blocked") != std::string::npos &&
                          lowered.lowered_ir.find("tile") != std::string::npos,
                      "selected lowering should retain key semantic attributes in real MLIR output");
}

bool TestExtractionPlanDecoupledFromSolve() {
    enn::egraph::EGraphEngine egraph;

    enn::egraph::ENode input;
    input.op = enn::OpKind::Input;
    input.label = "X";
    const int input_class = egraph.AddENode(input);

    enn::egraph::ENode exp;
    exp.op = enn::OpKind::Exp;
    exp.children = {input_class};
    const int root_class = egraph.AddENode(exp);
    if (!AssertTrue(egraph.SetRootChecked(root_class), "manual egraph should set valid root")) {
        return false;
    }

    enn::cost::CostModel cost_model;
    enn::extract::Extractor extractor;

    enn::extract::ExtractionOptions no_plan_options;
    no_plan_options.strategy = enn::extract::ExtractStrategy::GlobalMemoized;
    no_plan_options.emit_plan = false;
    const auto no_plan = extractor.ExtractBest(egraph, cost_model, no_plan_options);
    if (!AssertTrue(no_plan.success, "extraction should succeed even when explain output is disabled")) {
        return false;
    }
    if (!AssertTrue(no_plan.plan.empty(), "result plan should stay empty when emit_plan=false")) {
        return false;
    }

    enn::extract::ExtractionOptions with_plan_options = no_plan_options;
    with_plan_options.emit_plan = true;
    const auto with_plan = extractor.ExtractBest(egraph, cost_model, with_plan_options);
    if (!AssertTrue(with_plan.success, "extraction with plan should also succeed")) {
        return false;
    }
    if (!AssertTrue(std::fabs(with_plan.cost - no_plan.cost) < 1e-9,
                    "plan rendering should not affect extraction objective")) {
        return false;
    }
    if (!AssertTrue(with_plan.selected_node_index == no_plan.selected_node_index,
                    "plan rendering should not affect selected nodes")) {
        return false;
    }
    return AssertTrue(!with_plan.plan.empty(), "emit_plan=true should provide explain text");
}

bool TestCommunicationWeightSensitivity() {
    enn::egraph::EGraphEngine egraph;

    enn::egraph::ENode a;
    a.op = enn::OpKind::Input;
    a.label = "A";
    a.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int a_class = egraph.AddENode(a);

    enn::egraph::ENode b;
    b.op = enn::OpKind::Input;
    b.label = "B";
    b.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int b_class = egraph.AddENode(b);

    enn::egraph::ENode direct_mm;
    direct_mm.op = enn::OpKind::MatMul;
    direct_mm.children = {a_class, b_class};
    direct_mm.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int root_class = egraph.AddENode(direct_mm);

    enn::egraph::ENode pack_a;
    pack_a.op = enn::OpKind::Pack;
    pack_a.domain = enn::egraph::EquivalenceDomain::Layout;
    pack_a.children = {a_class};
    pack_a.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int pack_a_class = egraph.AddENode(pack_a);

    enn::egraph::ENode pack_b;
    pack_b.op = enn::OpKind::Pack;
    pack_b.domain = enn::egraph::EquivalenceDomain::Layout;
    pack_b.children = {b_class};
    pack_b.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int pack_b_class = egraph.AddENode(pack_b);

    enn::egraph::ENode blocked_mm;
    blocked_mm.op = enn::OpKind::MatMul;
    blocked_mm.domain = enn::egraph::EquivalenceDomain::Layout;
    blocked_mm.layout = enn::LayoutKind::Blocked;
    blocked_mm.children = {pack_a_class, pack_b_class};
    blocked_mm.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int blocked_mm_class = egraph.AddENode(blocked_mm);

    enn::egraph::ENode unpack;
    unpack.op = enn::OpKind::Unpack;
    unpack.domain = enn::egraph::EquivalenceDomain::Layout;
    unpack.children = {blocked_mm_class};
    unpack.output_tensor = MakeTensor({64, 64}, enn::DTypeKind::Float32);
    const int unpack_class = egraph.AddENode(unpack);

    if (!AssertTrue(egraph.MergeEx(root_class, unpack_class).success, "should merge direct and boxed alternatives")) {
        return false;
    }
    egraph.Rebuild();
    if (!AssertTrue(egraph.SetRootChecked(root_class), "manual egraph should set valid root after merge/rebuild")) {
        return false;
    }

    enn::extract::Extractor extractor;
    enn::extract::ExtractionOptions options;
    options.strategy = enn::extract::ExtractStrategy::GlobalMemoized;

    enn::cost::CostModel low_comm_model({1.0, 1.0, 0.1});
    enn::cost::CostModel high_comm_model({1.0, 1.0, 6.0});
    const auto low_comm = extractor.ExtractBest(egraph, low_comm_model, options);
    const auto high_comm = extractor.ExtractBest(egraph, high_comm_model, options);
    if (!AssertTrue(low_comm.success && high_comm.success, "both weighted extraction runs should succeed")) {
        return false;
    }
    return AssertTrue(low_comm.cost < high_comm.cost,
                      "higher communication weight should make selected plan observably more expensive");
}

bool TestNNDialectVerificationRejectsInvalidIR() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "invalid_nn_mlir";
    function.root_value_id = 0;

    enn::lowering::LoweredStructuredOp input;
    input.result_id = 0;
    input.mnemonic = "nn.input";
    input.attributes.push_back({"name", "BadInput"});
    input.attributes.push_back({"dtype", "f32"});
    input.attributes.push_back({"layout", "flat"});
    input.attributes.push_back({"sbp", "broadcast"});
    input.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(input));

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "invalid_nn_mlir";
    request.target_description = "cpu";
    request.structured_function = &function;

    const auto built = enn::mlir_bridge::BuildModuleText(request);
    return AssertTrue(!built.success &&
                          std::any_of(built.diagnostics.begin(),
                                      built.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("requires array attribute 'shape'") != std::string::npos;
                                      }),
                      "nn dialect verification should reject tensor ops that omit required shape metadata");
}

bool TestNNDialectVerificationRejectsDuplicateResultIds() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "duplicate_result_id_mlir";
    function.root_value_id = 0;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.attributes.push_back({"name", "X"});
    lhs.attributes.push_back({"shape", "[2,2]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 0;
    rhs.mnemonic = "nn.input";
    rhs.attributes.push_back({"name", "Y"});
    rhs.attributes.push_back({"shape", "[2,2]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "duplicate_result_id_mlir";
    request.target_description = "cpu";
    request.structured_function = &function;

    const auto built = enn::mlir_bridge::BuildModuleText(request);
    return AssertTrue(!built.success &&
                          std::any_of(built.diagnostics.begin(),
                                      built.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("duplicate 'result_id'") != std::string::npos;
                                      }),
                      "nn module verification should reject duplicate result_id values");
}

bool TestNNDialectVerificationRejectsBufferAttrsOnResultlessOps() {
    enn::lowering::LoweredStructuredFunction function;
    function.name = "invalid_distribution_attrs";
    function.root_value_id = 1;

    enn::lowering::LoweredStructuredOp lhs;
    lhs.result_id = 0;
    lhs.mnemonic = "nn.input";
    lhs.attributes.push_back({"name", "A"});
    lhs.attributes.push_back({"shape", "[2,2]", true});
    lhs.attributes.push_back({"dtype", "f32"});
    lhs.attributes.push_back({"layout", "flat"});
    lhs.attributes.push_back({"sbp", "broadcast"});
    lhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(lhs));

    enn::lowering::LoweredStructuredOp rhs;
    rhs.result_id = 1;
    rhs.mnemonic = "nn.input";
    rhs.attributes.push_back({"name", "B"});
    rhs.attributes.push_back({"shape", "[2,2]", true});
    rhs.attributes.push_back({"dtype", "f32"});
    rhs.attributes.push_back({"layout", "flat"});
    rhs.attributes.push_back({"sbp", "broadcast"});
    rhs.attributes.push_back({"domain", "semantic"});
    function.ops.push_back(std::move(rhs));

    enn::lowering::LoweredStructuredOp distribution;
    distribution.result_id = -1;
    distribution.mnemonic = "nn.distribution";
    distribution.operands = {0, 1};
    distribution.buffer_id = 3;
    distribution.attributes.push_back({"plan", "lhs=S(0), rhs=B, out=S(0)"});
    function.ops.push_back(std::move(distribution));

    enn::mlir_bridge::ModuleBuildRequest request;
    request.entry_function = "invalid_distribution_attrs";
    request.target_description = "cpu";
    request.structured_function = &function;

    const auto built = enn::mlir_bridge::BuildModuleText(request);
    return AssertTrue(!built.success &&
                          std::any_of(built.diagnostics.begin(),
                                      built.diagnostics.end(),
                                      [](const std::string& message) {
                                          return message.find("must not carry buffer planning attributes") != std::string::npos;
                                      }),
                      "nn verifier should reject buffer planning attrs on resultless ops");
}

bool TestPipelineEndToEnd() {
    enn::CompilerPipeline pipeline;
    enn::PipelineArtifacts artifacts;
    if (!AssertTrue(pipeline.Run("build/artifacts", &artifacts), "pipeline should run end-to-end")) {
        return false;
    }
    if (!AssertTrue(std::filesystem::exists(artifacts.egraph_dot_path), "pipeline should emit full egraph dot")) {
        return false;
    }
    if (!AssertTrue(std::filesystem::exists(artifacts.selected_dot_path), "pipeline should emit selected dot")) {
        return false;
    }
    if (!AssertTrue(artifacts.used_real_mlir && !artifacts.mlir_text.empty() &&
                        artifacts.lowered_ir == artifacts.mlir_text &&
                        artifacts.mlir_text.find("func.func @main") != std::string::npos,
                    "pipeline should lower through the real MLIR bridge and keep printed module text")) {
        return false;
    }
    return AssertTrue(!artifacts.runtime_output_summary.empty() &&
                          artifacts.runtime_output_summary.find("shape=") != std::string::npos &&
                          !artifacts.runtime_output_shape.empty() &&
                          artifacts.runtime_output_dtype == enn::DTypeKind::Float32 &&
                          artifacts.runtime_num_elements > 0 && artifacts.runtime_output_validated,
                      "pipeline should execute lowered cpu function and record validated runtime outputs");
}

bool TestPipelineExplicitRuntimeInputsPolicy() {
    enn::CompilerPipeline pipeline;
    enn::PipelineRunOptions options;
    options.require_explicit_runtime_inputs = true;
    options.emit_validation_errors = false;
    const bool succeeded = pipeline.Run("build/artifacts", nullptr, options);
    return AssertTrue(!succeeded, "pipeline should fail when explicit runtime inputs are required but absent");
}

} // namespace

int main() {
    int failed = 0;
    failed += TestTransposeRewrite() ? 0 : 1;
    failed += TestMlirImporterParsesEmptyFunction() ? 0 : 1;
    failed += TestMlirImporterParsesLinalgMatmul() ? 0 : 1;
    failed += TestMlirImporterParsesLinalgAdd() ? 0 : 1;
    failed += TestFrontendCaseCatalog() ? 0 : 1;
    failed += TestLogicalIRTensorAndTransforms() ? 0 : 1;
    failed += TestShapeInferenceInfersGraphNodeMetadata() ? 0 : 1;
    failed += TestShapeInferenceSupportsExplicitShardIdContract() ? 0 : 1;
    failed += TestCpuExecutorOnLoweredStructuredFunction() ? 0 : 1;
    failed += TestCpuExecutorInputBindingAndFailureSemantics() ? 0 : 1;
    failed += TestCompilationChainHighLowBoundary() ? 0 : 1;
    failed += TestCompilationChainMatchesCpuExecutor() ? 0 : 1;
    failed += TestCompilationChainSupportsReshape() ? 0 : 1;
    failed += TestCompilationChainSupportsTranspose() ? 0 : 1;
    failed += TestCompilationChainSupportsExp() ? 0 : 1;
    failed += TestCompilationChainSupportsShard() ? 0 : 1;
    failed += TestCompilationChainSupportsRankNShard() ? 0 : 1;
    failed += TestCompilationChainSupportsLayoutViewOps() ? 0 : 1;
    failed += TestRuntimePackUnpackMaterializesBlockedLayout() ? 0 : 1;
    failed += TestMatMulPackUnpackPreservesNumericalValues() ? 0 : 1;
    failed += TestBlockedLayoutWithConfigurableTileShape() ? 0 : 1;
    failed += TestCompilationChainPreservesDistributionOnLowMatMul() ? 0 : 1;
    failed += TestCompilationChainDefaultsPipelineStageOnLowMatMul() ? 0 : 1;
    failed += TestCompilationChainDerivesEpiloguePipelineStageOnBoundaryTile() ? 0 : 1;
    failed += TestCompilationChainPreservesExplicitPipelineStageOnLowMatMul() ? 0 : 1;
    failed += TestCompilationChainCanDisablePipelineStageDefaulting() ? 0 : 1;
    failed += TestCompilationChainDisablingDerivationRestoresOldDefaultMain() ? 0 : 1;
    failed += TestCompilationChainFallsBackToMainWhenDerivationInputMissing() ? 0 : 1;
    failed += TestCompilationChainCanSuppressPipelineStageWhenDerivationInputMissing() ? 0 : 1;
    failed += TestFakeBackendRejectsMissingStore() ? 0 : 1;
    failed += TestFakeBackendRejectsMissingBinaryOperandValue() ? 0 : 1;
    failed += TestCompilationChainRejectsIllegalShardAtLowVerify() ? 0 : 1;
    failed += TestCompilationChainRejectsIllegalShardIdAtVerify() ? 0 : 1;
    failed += TestCompilationChainAcceptsExplicitShardIdShapeContractWithoutExecuting() ? 0 : 1;
    failed += TestCompilationChainExecutesExplicitShardId() ? 0 : 1;
    failed += TestMultiShardPackRestoresOriginalTensor() ? 0 : 1;
    failed += TestShardComputePackMatchesBlockDiagonalMatMul() ? 0 : 1;
    failed += TestCompilationChainRejectsMismatchedPackInputs() ? 0 : 1;
    failed += TestIndexedUnpackProducesShardSlice() ? 0 : 1;
    failed += TestCompilationChainRejectsIllegalUnpackPartitionAttrs() ? 0 : 1;
    failed += TestVariadicUnpackRoundtripViaCpuExecutor() ? 0 : 1;
    failed += TestVariadicUnpackRoundtripViaMlirChain() ? 0 : 1;
    failed += TestCompilationChainRejectsMissingReshardLayoutAtLowVerify() ? 0 : 1;
    failed += TestCompilationChainRejectsMissingHighAttrs() ? 0 : 1;
    failed += TestCompilationChainReportsPostLoweringVerifyFailure() ? 0 : 1;
    failed += TestCompilationChainRejectsEmptyDistributionPlan() ? 0 : 1;
    failed += TestCompilationChainRejectsIllegalTileAtLowVerify() ? 0 : 1;
    failed += TestCompilationChainRejectsIllegalPipelineStageAtLowVerify() ? 0 : 1;
    failed += TestLowVerifierRejectsIllegalReshapeContract() ? 0 : 1;
    failed += TestCompilationChainReportsPostLoweringTransposeVerifyFailure() ? 0 : 1;
    failed += TestLowVerifierRejectsIllegalTransposeContract() ? 0 : 1;
    failed += TestLowVerifierRejectsIllegalExpContract() ? 0 : 1;
    failed += TestLowVerifierRejectsDistributionOnLowAdd() ? 0 : 1;
    failed += TestLowVerifierRejectsIllegalMatMulTile() ? 0 : 1;
    failed += TestLowVerifierAcceptsLegalPipelineStageOnLowMatMul() ? 0 : 1;
    failed += TestLowVerifierRejectsIllegalPipelineStageValueOnLowMatMul() ? 0 : 1;
    failed += TestLowVerifierRejectsPipelineStageOnLowAdd() ? 0 : 1;
    failed += TestLoweringMinimalBufferPlanning() ? 0 : 1;
    failed += TestGreedyBufferPlanReusesNonOverlappingLifetimes() ? 0 : 1;
    failed += TestGreedyBufferPlanComputesPeakBytes() ? 0 : 1;
    failed += TestIRValidatorRejectsIllegalGraph() ? 0 : 1;
    failed += TestIRValidatorRejectsSBPInvalidGraph() ? 0 : 1;
    failed += TestIRValidatorRejectsMemoryOverflow() ? 0 : 1;
    failed += TestInputTensorsConsistencyNegativeCases() ? 0 : 1;
    failed += TestPipelineValidatorPolicy() ? 0 : 1;
    failed += TestAutoVectorizeAndExtract() ? 0 : 1;
    failed += TestDistributionAndSchedule() ? 0 : 1;
    failed += TestDistributionDagAndBridge() ? 0 : 1;
    failed += TestDotExport() ? 0 : 1;
    failed += TestEGraphExtensionInterfaces() ? 0 : 1;
    failed += TestEGraphDomainIsolationAndMergeGuard() ? 0 : 1;
    failed += TestDataflowFoldTwoTransposes() ? 0 : 1;
    failed += TestRewritePhasesAndBudgetStop() ? 0 : 1;
    failed += TestGlobalExtractorBeatsLegacyOnCycleTrap() ? 0 : 1;
    failed += TestExtractorRootErrorContext() ? 0 : 1;
    failed += TestLoweringUsesSelectedExtractGraph() ? 0 : 1;
    failed += TestExtractionPlanDecoupledFromSolve() ? 0 : 1;
    failed += TestCommunicationWeightSensitivity() ? 0 : 1;
    failed += TestNNDialectVerificationRejectsInvalidIR() ? 0 : 1;
    failed += TestNNDialectVerificationRejectsDuplicateResultIds() ? 0 : 1;
    failed += TestNNDialectVerificationRejectsBufferAttrsOnResultlessOps() ? 0 : 1;
    failed += TestPipelineEndToEnd() ? 0 : 1;
    failed += TestPipelineExplicitRuntimeInputsPolicy() ? 0 : 1;

    if (failed == 0) {
        std::cout << "[PASS] all tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] tests failed: " << failed << "\n";
    return 1;
}
