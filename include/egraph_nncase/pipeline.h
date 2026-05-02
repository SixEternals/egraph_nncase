#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/ir/ir_validator.h"
#include "egraph_nncase/runtime/cpu_executor.h"

namespace enn {

struct PipelineArtifacts {
    std::string egraph_dot_path;
    std::string selected_dot_path;
    std::string extracted_plan;
    std::string lowered_ir;
    std::string mlir_text;
    bool used_real_mlir = false;
    std::vector<std::string> mlir_diagnostics;
    std::string runtime_output_summary;
    std::string runtime_output_shape;
    DTypeKind runtime_output_dtype = DTypeKind::Unknown;
    std::size_t runtime_num_elements = 0;
    bool runtime_output_validated = false;
};

struct PipelineRunOptions {
    bool enable_ir_validation = true;
    bool use_strict_validator_profile = true;
    bool emit_validation_errors = true;
    bool enable_runtime_execution = true;
    bool require_explicit_runtime_inputs = false;
    bool validate_runtime_output = true;
    std::unordered_map<std::string, runtime::RuntimeTensor> runtime_inputs;
    ir::IRValidatorOptions ir_validator_options;
};

class CompilerPipeline {
public:
    bool Run(const std::string& artifact_dir = "build/artifacts",
             PipelineArtifacts* artifacts = nullptr,
             const PipelineRunOptions& options = {}) const;
};

} // namespace enn
