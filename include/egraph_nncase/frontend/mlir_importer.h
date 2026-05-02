#pragma once

#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "egraph_nncase/ir/logical_ir.h"

namespace enn::frontend {

struct MlirImportOptions {
    std::string source_path;
};

struct MlirImportResult {
    bool success = false;
    std::vector<std::string> diagnostics;
    ir::LogicalGraph graph;
};

class MlirImporter {
public:
    MlirImporter();

    MlirImportResult Import(const MlirImportOptions& options);

private:
    mlir::MLIRContext context_;
};

} // namespace enn::frontend
