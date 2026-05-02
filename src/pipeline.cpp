#include "egraph_nncase/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

#include "egraph_nncase/cost/cost_model.h"
#include "egraph_nncase/distribution/auto_distribution.h"
#include "egraph_nncase/egraph/egraph_engine.h"
#include "egraph_nncase/extract/extractor.h"
#include "egraph_nncase/frontend/frontend.h"
#include "egraph_nncase/ir/ir_validator.h"
#include "egraph_nncase/lowering/lowering_pipeline.h"
#include "egraph_nncase/rewrite/rewrite_engine.h"
#include "egraph_nncase/runtime/cpu_executor.h"
#include "egraph_nncase/schedule/auto_schedule.h"
#include "egraph_nncase/visualize/dot_exporter.h"

namespace enn {

namespace {

ir::IRValidatorOptions BuildValidatorOptions(const PipelineRunOptions& run_options) {
    ir::IRValidatorOptions options = run_options.ir_validator_options;
    if (run_options.use_strict_validator_profile) {
        options.require_known_shape = true;
        options.require_known_dtype = true;
        options.require_input_tensors_for_non_input = true;
    }
    return options;
}

int CeilDiv(const int value, const int divisor) {
    return (value + divisor - 1) / divisor;
}

bool IsSplitOnAxis(const SbpKind sbp, const int axis, const int expected_axis) {
    return sbp == SbpKind::Split && axis == expected_axis;
}

std::string RuntimeSummary(const runtime::RuntimeTensor& tensor) {
    return "shape=" + [&tensor]() {
        std::string s = "[";
        for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
            if (i > 0) {
                s += ",";
            }
            s += std::to_string(tensor.shape[i]);
        }
        s += "]";
        return s;
    }() + ", dtype=" + ToString(tensor.dtype) + ", elements=" + std::to_string(tensor.NumElements());
}

std::string RuntimeShapeString(const runtime::RuntimeTensor& tensor) {
    std::string s = "[";
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
        if (i > 0) {
            s += ",";
        }
        s += std::to_string(tensor.shape[i]);
    }
    s += "]";
    return s;
}

schedule::ScheduleProblem MakeLocalScheduleProblem(const distribution::DistributionCandidate& distribution,
                                                   const distribution::HardwareConfig& hardware,
                                                   const int m,
                                                   const int n,
                                                   const int k) {
    schedule::ScheduleProblem problem;
    problem.id = "matmul-local";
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

} // namespace

bool CompilerPipeline::Run(const std::string& artifact_dir,
                           PipelineArtifacts* artifacts,
                           const PipelineRunOptions& options) const {
    frontend::Frontend frontend;
    const ir::LogicalGraph graph = frontend.BuildAttentionLikeSeedGraph();

    if (options.enable_ir_validation) {
        ir::IRValidator validator;
        const ir::IRValidationResult validation = validator.Validate(graph, BuildValidatorOptions(options));
        if (!validation.success) {
            if (options.emit_validation_errors) {
                std::cerr << "[egraph_nncase] ir validation failed: " << validation.Summary() << "\n";
                for (const auto& issue : validation.errors) {
                    std::cerr << "  - node=" << issue.node_id << " check=" << issue.check << " msg=" << issue.message
                              << "\n";
                }
            }
            return false;
        }
    }

    egraph::EGraphEngine egraph;
    if (egraph.ImportFromLogical(graph) < 0) {
        return false;
    }

    rewrite::RewriteEngine rewrite_engine;
    rewrite::SaturationOptions saturation_options;
    saturation_options.semantic_max_iters = 4;
    saturation_options.layout_max_iters = 3;
    saturation_options.distribution_max_iters = 1;
    saturation_options.max_enodes = 4000;
    saturation_options.max_eclasses = 4000;
    const auto saturation = rewrite_engine.RunPhasedSaturation(egraph, saturation_options);
    if (saturation.reached_budget) {
        std::cerr << "[egraph_nncase] rewrite stopped by budget: " << saturation.stop_reason << "\n";
    }

    cost::CostModel cost_model;
    extract::Extractor extractor;
    const extract::ExtractionResult extracted = extractor.ExtractBest(egraph, cost_model);
    if (!extracted.success) {
        if (!extracted.error_message.empty()) {
            std::cerr << "[egraph_nncase] extraction failed: " << extracted.error_message << "\n";
        }
        return false;
    }

    distribution::AutoDistribution distribution_search;
    const auto distribution = distribution_search.SearchMatMul(256, 256, 256, 8.0);
    if (!distribution.feasible) {
        return false;
    }

    schedule::AutoSchedule schedule_search;
    const auto schedule_problem = MakeLocalScheduleProblem(distribution, distribution_search.hardware(), 256, 256, 256);
    const auto schedule = schedule_search.SearchMatMul(schedule_problem);
    if (!std::isfinite(schedule.total_cost)) {
        return false;
    }

    lowering::LoweringPipeline lowering;
    lowering::LoweringRequest lowering_request;
    lowering_request.extracted_plan = extracted.plan;
    lowering_request.distribution_plan = distribution_search.ToDebugString(distribution);
    lowering_request.schedule_plan = schedule_search.ToDebugString(schedule);
    lowering_request.entry_function = "main";
    lowering_request.logical_graph = &graph;
    lowering_request.selected_egraph = &egraph;
    lowering_request.selected_node_index = &extracted.selected_node_index;

    lowering::LoweringOptions lowering_options;
    lowering_options.target = lowering::LoweringTarget::Cpu;
    lowering_options.ir_dialect = lowering::LoweredIrDialect::MlirLike;
    lowering_options.emit_pipeline_comments = true;
    lowering_options.emit_logical_mapping = true;
    lowering_options.enable_buffer_planning = true;

    const auto lowered = lowering.Lower(lowering_request, lowering_options);
    if (!lowered.success) {
        for (const auto& note : lowered.diagnostics.notes) {
            std::cerr << "[egraph_nncase] lowering failed: " << note << "\n";
        }
        return false;
    }

    std::string runtime_summary;
    runtime::RuntimeTensor runtime_output;
    bool runtime_output_validated = false;
    if (options.enable_runtime_execution) {
        runtime::CpuExecutor executor;
        runtime::CpuExecutorOptions executor_options;
        executor_options.allow_generated_inputs = !options.require_explicit_runtime_inputs;
        executor_options.require_all_inputs_bound = options.require_explicit_runtime_inputs;
        executor_options.validate_output_tensor = options.validate_runtime_output;
        executor_options.expected_output_shape = graph.node(graph.root()).output_tensor.shape;
        executor_options.expected_output_dtype = graph.node(graph.root()).output_tensor.dtype;

        const auto executed = executor.Execute(lowered.structured_function, options.runtime_inputs, executor_options);
        if (!executed.success) {
            for (const auto& note : executed.diagnostics) {
                std::cerr << "[egraph_nncase] runtime execution failed: " << note << "\n";
            }
            return false;
        }
        runtime_output = executed.output;
        runtime_summary = RuntimeSummary(executed.output);
        runtime_output_validated = options.validate_runtime_output;
    }

    std::filesystem::create_directories(artifact_dir);
    const std::string all_dot = artifact_dir + "/egraph_all.dot";
    const std::string selected_dot = artifact_dir + "/egraph_selected.dot";

    visualize::DotExporter dot_exporter;
    if (!dot_exporter.WriteEGraph(egraph, all_dot, nullptr)) {
        return false;
    }
    if (!dot_exporter.WriteEGraph(egraph, selected_dot, &extracted.selected_node_index)) {
        return false;
    }

    const char* llvm_project_root = std::getenv("ENN_LLVM_PROJECT_ROOT");
    if (llvm_project_root == nullptr) {
        llvm_project_root = "/root/llvm-project";
    }

    std::cout << "[egraph_nncase] pipeline running\n";
    std::cout << "  llvm_project_root: " << llvm_project_root << "\n";
    std::cout << "  graph: " << graph.DebugString() << "\n";
    std::cout << "  egraph: " << egraph.DebugString() << "\n";
    std::cout << "  extract: " << extracted.plan << "\n";
    std::cout << "  distribution: " << distribution_search.ToDebugString(distribution) << "\n";
    std::cout << "  schedule: " << schedule_search.ToDebugString(schedule) << "\n";
    std::cout << "  lowered: " << lowered.executable << "\n";
    if (options.enable_runtime_execution) {
        std::cout << "  runtime: " << runtime_summary << "\n";
    }
    std::cout << "  rewrite_merge_rejections: " << egraph.merge_rejection_count() << "\n";
    std::cout << "  dot(all): " << all_dot << "\n";
    std::cout << "  dot(selected): " << selected_dot << "\n";

    if (artifacts != nullptr) {
        artifacts->egraph_dot_path = all_dot;
        artifacts->selected_dot_path = selected_dot;
        artifacts->extracted_plan = extracted.plan;
        artifacts->lowered_ir = lowered.lowered_ir;
        artifacts->mlir_text = lowered.mlir_text;
        artifacts->used_real_mlir = lowered.used_real_mlir;
        artifacts->mlir_diagnostics = lowered.mlir_diagnostics;
        artifacts->runtime_output_summary = runtime_summary;
        artifacts->runtime_output_shape = RuntimeShapeString(runtime_output);
        artifacts->runtime_output_dtype = runtime_output.dtype;
        artifacts->runtime_num_elements = runtime_output.NumElements();
        artifacts->runtime_output_validated = runtime_output_validated;
    }
    return true;
}

} // namespace enn
