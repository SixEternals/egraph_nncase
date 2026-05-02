#pragma once

#include <string>
#include <vector>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace enn::mlir_bridge {

bool RunNNPassPipeline(mlir::ModuleOp module, std::vector<std::string>* diagnostics = nullptr);

bool LowerNNHighToLow(mlir::ModuleOp module,
                      bool enable_pipeline_stage_defaulting = true,
                      bool enable_pipeline_stage_derivation = true,
                      bool fallback_to_main_on_pipeline_stage_derivation_failure = true,
                      std::vector<std::string>* diagnostics = nullptr);

} // namespace enn::mlir_bridge
