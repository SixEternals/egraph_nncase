#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/lowering/lowering_pipeline.h"
#include "egraph_nncase/runtime/cpu_executor.h"

namespace enn::mlir_bridge {

struct ModuleBuildRequest {
    std::string entry_function;
    std::string extracted_plan;
    std::string distribution_plan;
    std::string schedule_plan;
    std::string target_description;
    bool emit_pipeline_metadata = true;
    bool enable_pipeline_stage_defaulting = true;
    bool enable_pipeline_stage_derivation = true;
    bool fallback_to_main_on_pipeline_stage_derivation_failure = true;
    bool has_selected_solution = false;
    std::size_t selected_eclass_count = 0;
    int logical_root = -1;
    const lowering::LoweredStructuredFunction* structured_function = nullptr;
};

struct ModuleBuildResult {
    bool success = false;
    bool used_real_mlir = false;
    std::string printed_module;
    std::vector<std::string> diagnostics;
};

ModuleBuildResult BuildModuleText(const ModuleBuildRequest& request);

struct CompilationChainResult {
    bool success = false;
    bool used_real_mlir = false;
    bool used_fake_backend = false;
    std::string high_mlir_text;
    std::string low_mlir_text;
    std::string backend_text;
    runtime::RuntimeTensor backend_output;
    std::vector<std::string> diagnostics;
    std::vector<std::string> mlir_diagnostics;
};

CompilationChainResult BuildCompilationChain(const ModuleBuildRequest& request,
                                             const std::unordered_map<std::string, runtime::RuntimeTensor>& inputs = {},
                                             bool allow_generated_inputs = true);

} // namespace enn::mlir_bridge
