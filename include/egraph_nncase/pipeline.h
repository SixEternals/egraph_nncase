#pragma once

#include <string>

#include "egraph_nncase/ir/ir_validator.h"

namespace enn {

struct PipelineArtifacts {
    std::string egraph_dot_path;
    std::string selected_dot_path;
    std::string extracted_plan;
};

struct PipelineRunOptions {
    bool enable_ir_validation = true;
    bool use_strict_validator_profile = true;
    bool emit_validation_errors = true;
    ir::IRValidatorOptions ir_validator_options;
};

class CompilerPipeline {
public:
    bool Run(const std::string& artifact_dir = "build/artifacts",
             PipelineArtifacts* artifacts = nullptr,
             const PipelineRunOptions& options = {}) const;
};

} // namespace enn
