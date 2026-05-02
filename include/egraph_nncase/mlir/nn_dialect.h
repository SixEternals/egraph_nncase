#pragma once

#include <string>
#include <vector>

namespace mlir {
class MLIRContext;
class ModuleOp;
} // namespace mlir

namespace enn::mlir_bridge {

void RegisterNNDialect(mlir::MLIRContext& context);

bool VerifyNNModule(mlir::ModuleOp module, std::vector<std::string>* diagnostics = nullptr);

std::string HighOpNameForStructuredMnemonic(const std::string& structured_mnemonic);

std::string LowOpNameForHighOpName(const std::string& high_op_name);

} // namespace enn::mlir_bridge
