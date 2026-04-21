#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "egraph_nncase/ir/logical_ir.h"

namespace enn::ir {

struct ValidationIssue {
    int node_id = -1;
    std::string check;
    std::string message;
};

struct IRValidationResult {
    bool success = false;
    std::vector<ValidationIssue> errors;
    std::vector<ValidationIssue> warnings;

    std::string Summary() const;
};

struct IRValidatorOptions {
    std::size_t max_tensor_bytes = static_cast<std::size_t>(2) * 1024U * 1024U * 1024U;
    std::size_t max_graph_bytes = static_cast<std::size_t>(8) * 1024U * 1024U * 1024U;
    bool require_known_shape = false;
    bool require_known_dtype = false;
    bool require_input_tensors_for_non_input = false;
};

class IRValidator {
public:
    IRValidationResult Validate(const LogicalGraph& graph, const IRValidatorOptions& options = {}) const;

private:
    bool CheckShapeConsistency(const LogicalGraph& graph, const IRValidatorOptions& options, IRValidationResult& result) const;
    bool CheckSBPValidity(const LogicalGraph& graph, IRValidationResult& result) const;
    bool CheckMemoryFeasibility(const LogicalGraph& graph, const IRValidatorOptions& options, IRValidationResult& result) const;
};

} // namespace enn::ir
