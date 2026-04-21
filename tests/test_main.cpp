#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>

#include "egraph_nncase/cost/cost_model.h"
#include "egraph_nncase/distribution/auto_distribution.h"
#include "egraph_nncase/egraph/egraph_engine.h"
#include "egraph_nncase/extract/extractor.h"
#include "egraph_nncase/frontend/frontend.h"
#include "egraph_nncase/ir/ir_validator.h"
#include "egraph_nncase/lowering/lowering_pipeline.h"
#include "egraph_nncase/pipeline.h"
#include "egraph_nncase/rewrite/rewrite_engine.h"
#include "egraph_nncase/schedule/auto_schedule.h"
#include "egraph_nncase/visualize/dot_exporter.h"

namespace {

bool AssertTrue(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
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

bool TestFrontendCaseCatalog() {
    enn::frontend::Frontend frontend;
    const auto cases = frontend.ListCases();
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
    bool has_pack = false;
    bool has_unpack = false;
    bool has_add = false;
    for (const auto& node : layout_conflict.nodes()) {
        has_pack = has_pack || node.op == enn::OpKind::Pack;
        has_unpack = has_unpack || node.op == enn::OpKind::Unpack;
        has_add = has_add || node.op == enn::OpKind::Add;
    }
    return AssertTrue(has_pack && has_unpack && has_add,
                      "layout conflict graph should include pack/unpack and a merge op");
}

enn::ir::LogicalTensor MakeTensor(std::vector<std::int64_t> shape, enn::DTypeKind dtype) {
    enn::ir::LogicalTensor tensor;
    tensor.shape = std::move(shape);
    tensor.dtype = dtype;
    return tensor;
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
    const auto lowered = lowering.Lower(request, {});
    if (!AssertTrue(lowered.success, "lowering should accept logical graph mapping")) {
        return false;
    }
    if (!AssertTrue(!lowered.structured_function.ops.empty(),
                    "lowering should produce structured ops for logical mapping path")) {
        return false;
    }
    return AssertTrue(lowered.lowered_ir.find("nn.reshape") != std::string::npos &&
                          lowered.lowered_ir.find("nn.shard") != std::string::npos &&
                          lowered.lowered_ir.find("nn.reshard") != std::string::npos &&
                          lowered.lowered_ir.find("dtype=\"f32\"") != std::string::npos,
                      "lowered IR should include transform ops and dtype mapping");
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
    if (!AssertTrue(lowered.lowered_ir.find("MM_unselected") == std::string::npos,
                    "unselected alternatives should not enter executable lowering IR")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("MM_selected") != std::string::npos &&
                        lowered.lowered_ir.find("nn.matmul") != std::string::npos,
                    "selected candidate should be materialized into lowering IR")) {
        return false;
    }
    if (!AssertTrue(lowered.lowered_ir.find("nn.exec.distribution") != std::string::npos &&
                        lowered.lowered_ir.find("nn.exec.tile_loop") != std::string::npos,
                    "distribution/schedule metadata should materialize into executable structure ops")) {
        return false;
    }
    if (!AssertTrue(lowered.structured_function.root_value_id >= 0 &&
                        lowered.structured_function.ops.size() >= 4,
                    "structured lowering output should expose root and concrete op sequence")) {
        return false;
    }
    return AssertTrue(lowered.lowered_ir.find("sbp=\"split\"") != std::string::npos &&
                          lowered.lowered_ir.find("layout=\"blocked\"") != std::string::npos,
                      "selected lowering should retain key semantic attributes");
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

bool TestPipelineEndToEnd() {
    enn::CompilerPipeline pipeline;
    enn::PipelineArtifacts artifacts;
    if (!AssertTrue(pipeline.Run("build/artifacts", &artifacts), "pipeline should run end-to-end")) {
        return false;
    }
    if (!AssertTrue(std::filesystem::exists(artifacts.egraph_dot_path), "pipeline should emit full egraph dot")) {
        return false;
    }
    return AssertTrue(std::filesystem::exists(artifacts.selected_dot_path), "pipeline should emit selected dot");
}

} // namespace

int main() {
    int failed = 0;
    failed += TestTransposeRewrite() ? 0 : 1;
    failed += TestFrontendCaseCatalog() ? 0 : 1;
    failed += TestLogicalIRTensorAndTransforms() ? 0 : 1;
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
    failed += TestRewritePhasesAndBudgetStop() ? 0 : 1;
    failed += TestGlobalExtractorBeatsLegacyOnCycleTrap() ? 0 : 1;
    failed += TestExtractorRootErrorContext() ? 0 : 1;
    failed += TestLoweringUsesSelectedExtractGraph() ? 0 : 1;
    failed += TestExtractionPlanDecoupledFromSolve() ? 0 : 1;
    failed += TestCommunicationWeightSensitivity() ? 0 : 1;
    failed += TestPipelineEndToEnd() ? 0 : 1;

    if (failed == 0) {
        std::cout << "[PASS] all tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] tests failed: " << failed << "\n";
    return 1;
}
