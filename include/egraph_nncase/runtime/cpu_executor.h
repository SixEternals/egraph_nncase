#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/common/types.h"
#include "egraph_nncase/lowering/lowering_pipeline.h"

namespace enn::runtime {

struct RuntimeTensor {
    std::vector<std::int64_t> shape;
    DTypeKind dtype = DTypeKind::Unknown;
    LayoutKind layout = LayoutKind::Flat;
    std::vector<std::int64_t> tile_shape;
    std::vector<double> data;

    std::size_t NumElements() const;
};

enum class RuntimeErrorKind {
    None,
    MissingInput,
    ShapeMismatch,
    DTypeMismatch,
    UnsupportedOp,
    InvalidFunction,
    RootValueMissing,
    BufferPlanViolation
};

struct CpuExecutorOptions {
    bool allow_generated_inputs = true;
    bool require_all_inputs_bound = false;
    bool validate_output_tensor = true;
    std::vector<std::int64_t> expected_output_shape;
    DTypeKind expected_output_dtype = DTypeKind::Unknown;
};

struct CpuExecutionResult {
    bool success = false;
    RuntimeErrorKind error_kind = RuntimeErrorKind::None;
    std::string error_message;
    RuntimeTensor output;
    std::unordered_map<int, RuntimeTensor> values_by_id;
    std::unordered_map<int, int> buffer_by_value_id;
    std::unordered_map<int, RuntimeTensor> buffer_pool;
    std::size_t peak_buffer_pool_bytes = 0;
    std::vector<std::string> diagnostics;
};

class CpuExecutor {
public:
    CpuExecutionResult Execute(const lowering::LoweredStructuredFunction& function,
                               const std::unordered_map<std::string, RuntimeTensor>& inputs = {},
                               const CpuExecutorOptions& options = {}) const;
};

} // namespace enn::runtime
