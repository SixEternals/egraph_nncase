#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/runtime/cpu_executor.h"

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace enn::mlir_backend {

struct FakeBackendResult {
    bool success = false;
    std::string emitted_text;
    runtime::RuntimeTensor output;
    std::unordered_map<int, runtime::RuntimeTensor> buffer_pool;
    std::size_t peak_buffer_pool_bytes = 0;
    std::vector<std::string> diagnostics;
};

FakeBackendResult RunFakeBackend(mlir::ModuleOp module,
                                 const std::unordered_map<std::string, runtime::RuntimeTensor>& inputs = {},
                                 bool allow_generated_inputs = true);

} // namespace enn::mlir_backend
