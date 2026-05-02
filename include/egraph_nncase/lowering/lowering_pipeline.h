#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/egraph/egraph_engine.h"
#include "egraph_nncase/ir/logical_ir.h"

namespace enn::lowering {

enum class LoweringTarget {
    Cpu
};

enum class LoweredIrDialect {
    Pseudo,
    MlirLike
};

struct LoweringRequest {
    std::string extracted_plan;
    std::string distribution_plan;
    std::string schedule_plan;
    std::string entry_function = "main";
    const ir::LogicalGraph* logical_graph = nullptr;
    const egraph::EGraphEngine* selected_egraph = nullptr;
    const std::unordered_map<int, int>* selected_node_index = nullptr;
};

struct LoweringOptions {
    LoweringTarget target = LoweringTarget::Cpu;
    LoweredIrDialect ir_dialect = LoweredIrDialect::Pseudo;
    bool emit_pipeline_comments = true;
    bool enable_vector_lowering = false;
    bool enable_buffer_planning = false;
    bool emit_logical_mapping = true;
};

struct LoweringDiagnostics {
    std::vector<std::string> executed_stages;
    std::vector<std::string> notes;
};

struct LoweredStructuredAttribute {
    std::string key;
    std::string value;
    bool literal = false;
};

struct LoweredStructuredOp {
    int result_id = -1;
    int result_count = 1;
    std::string mnemonic;
    std::vector<int> operands;
    int buffer_id = -1;
    int alias_operand_index = -1;
    std::vector<LoweredStructuredAttribute> attributes;
};

struct LoweredStructuredFunction {
    std::string name;
    std::vector<LoweredStructuredOp> ops;
    int root_value_id = -1;
};

struct BufferLifeTime {
    int value_id = -1;
    int bytes = 0;
    int first_use = -1;
    int last_use = -1;
    int producer_op = -1;
    int alias_of = -1;
};

struct BufferPlanStats {
    int total_buffers = 0;
    std::size_t peak_bytes = 0;
    int reuse_count = 0;
    int alias_count = 0;
    std::string strategy_label;
};

struct LoweringResult {
    bool success = false;
    std::string executable;
    std::string lowered_ir;
    std::string mlir_text;
    std::string target_description;
    bool used_real_mlir = false;
    LoweringDiagnostics diagnostics;
    std::vector<std::string> mlir_diagnostics;
    LoweredStructuredFunction structured_function;
};

class LoweringPipeline {
public:
    LoweringResult Lower(const LoweringRequest& request, const LoweringOptions& options = {}) const;

    LoweringResult LowerToCpu(const std::string& extracted_plan,
                              const std::string& distribution_plan,
                              const std::string& schedule_plan) const;
};

} // namespace enn::lowering
