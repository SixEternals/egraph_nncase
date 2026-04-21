#include "egraph_nncase/lowering/lowering_pipeline.h"

#include <cstdio>
#include <functional>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {

std::string ToLoweringTargetString(const enn::lowering::LoweringTarget target) {
    switch (target) {
    case enn::lowering::LoweringTarget::Cpu:
        return "cpu";
    }
    return "unknown-target";
}

std::string BuildExecutableName(const enn::lowering::LoweringTarget target, const std::string& entry_function) {
    return ToLoweringTargetString(target) + "_executable<" + entry_function + ">";
}

std::string ShapeToString(const std::vector<std::int64_t>& shape) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

std::string TensorToString(const enn::ir::LogicalTensor& tensor) {
    return ShapeToString(tensor.shape) + ":" + enn::ToString(tensor.dtype);
}

std::string OpMnemonic(const enn::OpKind op) {
    switch (op) {
    case enn::OpKind::Input:
        return "nn.input";
    case enn::OpKind::MatMul:
        return "nn.matmul";
    case enn::OpKind::Exp:
        return "nn.exp";
    case enn::OpKind::Add:
        return "nn.add";
    case enn::OpKind::Transpose:
        return "nn.transpose";
    case enn::OpKind::Reshape:
        return "nn.reshape";
    case enn::OpKind::Shard:
        return "nn.shard";
    case enn::OpKind::Reshard:
        return "nn.reshard";
    case enn::OpKind::Pack:
        return "nn.pack";
    case enn::OpKind::Unpack:
        return "nn.unpack";
    }
    return "nn.unknown";
}

void AppendAttribute(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                     std::string key,
                     std::string value,
                     const bool literal = false) {
    enn::lowering::LoweredStructuredAttribute attr;
    attr.key = std::move(key);
    attr.value = std::move(value);
    attr.literal = literal;
    attributes->push_back(std::move(attr));
}

void AppendCommonNodeAttributes(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                                const enn::OpKind op,
                                const std::string& name,
                                const enn::LayoutKind layout,
                                const enn::SbpKind sbp,
                                const enn::ir::LogicalTensor& output_tensor,
                                const int tile_m,
                                const int tile_n,
                                const int tile_k,
                                const std::vector<std::int64_t>& target_shape,
                                const int shard_axis,
                                const int shard_parts,
                                const enn::LayoutKind reshard_from_layout,
                                const enn::LayoutKind reshard_to_layout) {
    AppendAttribute(attributes, "name", name);
    AppendAttribute(attributes, "layout", enn::ToString(layout));
    AppendAttribute(attributes, "sbp", enn::ToString(sbp));
    AppendAttribute(attributes, "dtype", enn::ToString(output_tensor.dtype));
    AppendAttribute(attributes, "shape", ShapeToString(output_tensor.shape), true);

    if (tile_m > 0) {
        AppendAttribute(attributes,
                        "tile",
                        "[" + std::to_string(tile_m) + "," + std::to_string(tile_n) + "," + std::to_string(tile_k) + "]",
                        true);
    }
    if (op == enn::OpKind::Reshape && !target_shape.empty()) {
        AppendAttribute(attributes, "target_shape", ShapeToString(target_shape), true);
    } else if (op == enn::OpKind::Shard) {
        AppendAttribute(attributes, "shard_axis", std::to_string(shard_axis), true);
        AppendAttribute(attributes, "shard_parts", std::to_string(shard_parts), true);
    } else if (op == enn::OpKind::Reshard) {
        AppendAttribute(attributes, "from_layout", enn::ToString(reshard_from_layout));
        AppendAttribute(attributes, "to_layout", enn::ToString(reshard_to_layout));
    }
}

void AppendLogicalInputTensorAttribute(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                                       const std::vector<enn::ir::LogicalTensor>& input_tensors) {
    if (input_tensors.empty()) {
        return;
    }
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < input_tensors.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << "\"" << TensorToString(input_tensors[i]) << "\"";
    }
    os << "]";
    AppendAttribute(attributes, "inputs", os.str(), true);
}

struct TileConfig {
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;
    bool valid = false;
};

TileConfig ParseTileConfig(const std::string& schedule_plan) {
    TileConfig tile;
    const std::size_t tile_pos = schedule_plan.find("tile=");
    if (tile_pos == std::string::npos) {
        return tile;
    }
    const std::size_t start = tile_pos + 5;
    int m = 0;
    int n = 0;
    int k = 0;
    if (std::sscanf(schedule_plan.c_str() + start, "%dx%dx%d", &m, &n, &k) == 3 && m > 0 && n > 0 &&
        k > 0) {
        tile.tile_m = m;
        tile.tile_n = n;
        tile.tile_k = k;
        tile.valid = true;
    }
    return tile;
}

void MaybeEmitDistributionOp(std::vector<enn::lowering::LoweredStructuredOp>* ops,
                             const std::string& distribution_plan,
                             const std::vector<int>& operands) {
    if (distribution_plan.empty()) {
        return;
    }
    enn::lowering::LoweredStructuredOp distribution;
    distribution.result_id = -1;
    distribution.mnemonic = "nn.exec.distribution";
    distribution.operands = operands;
    AppendAttribute(&distribution.attributes, "plan", distribution_plan);
    ops->push_back(std::move(distribution));
}

void MaybeEmitTileLoopOp(std::vector<enn::lowering::LoweredStructuredOp>* ops,
                         const std::string& schedule_plan,
                         const std::vector<int>& operands) {
    const TileConfig tile = ParseTileConfig(schedule_plan);
    if (!tile.valid) {
        return;
    }
    enn::lowering::LoweredStructuredOp tile_loop;
    tile_loop.result_id = -1;
    tile_loop.mnemonic = "nn.exec.tile_loop";
    tile_loop.operands = operands;
    AppendAttribute(&tile_loop.attributes, "tile_m", std::to_string(tile.tile_m), true);
    AppendAttribute(&tile_loop.attributes, "tile_n", std::to_string(tile.tile_n), true);
    AppendAttribute(&tile_loop.attributes, "tile_k", std::to_string(tile.tile_k), true);
    ops->push_back(std::move(tile_loop));
}

bool BuildStructuredFromLogicalGraph(const enn::lowering::LoweringRequest& request,
                                     const enn::lowering::LoweringOptions& options,
                                     enn::lowering::LoweredStructuredFunction* function) {
    if (!options.emit_logical_mapping || request.logical_graph == nullptr) {
        return true;
    }
    const auto& graph = *request.logical_graph;
    function->name = request.entry_function;
    function->root_value_id = graph.root();
    function->ops.clear();
    function->ops.reserve(graph.size() * 3);

    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        const auto& node = graph.node(node_id);
        const std::vector<int> operands = node.inputs;

        if (node.op == enn::OpKind::MatMul) {
            MaybeEmitDistributionOp(&function->ops, request.distribution_plan, operands);
            MaybeEmitTileLoopOp(&function->ops, request.schedule_plan, operands);
        }

        enn::lowering::LoweredStructuredOp op;
        op.result_id = node_id;
        op.mnemonic = OpMnemonic(node.op);
        op.operands = operands;
        AppendCommonNodeAttributes(&op.attributes,
                                   node.op,
                                   node.name,
                                   node.layout,
                                   node.sbp,
                                   node.output_tensor,
                                   node.tile_m,
                                   node.tile_n,
                                   node.tile_k,
                                   node.target_shape,
                                   node.shard_axis,
                                   node.shard_parts,
                                   node.reshard_from_layout,
                                   node.reshard_to_layout);
        AppendLogicalInputTensorAttribute(&op.attributes, node.input_tensors);
        function->ops.push_back(std::move(op));
    }

    return true;
}

bool BuildStructuredFromSelectedEGraph(const enn::lowering::LoweringRequest& request,
                                       enn::lowering::LoweredStructuredFunction* function,
                                       std::vector<std::string>* notes) {
    if (request.selected_egraph == nullptr || request.selected_node_index == nullptr ||
        request.selected_node_index->empty()) {
        return false;
    }

    const auto& egraph = *request.selected_egraph;
    const int root = egraph.Find(egraph.root());
    if (root < 0) {
        if (notes != nullptr) {
            notes->push_back("lowering failed: selected egraph root is invalid");
        }
        return false;
    }

    function->name = request.entry_function;
    function->ops.clear();
    function->ops.reserve(request.selected_node_index->size() * 3);

    std::unordered_map<int, int> value_by_class;
    std::unordered_set<int> visiting;
    int next_value_id = 0;

    std::function<bool(int)> emit_class = [&](const int class_id) -> bool {
        const int canonical = egraph.Find(class_id);
        if (canonical < 0) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: invalid eclass id encountered");
            }
            return false;
        }
        if (value_by_class.find(canonical) != value_by_class.end()) {
            return true;
        }
        if (visiting.find(canonical) != visiting.end()) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: cycle detected while materializing selected eclasses");
            }
            return false;
        }

        const auto selected_it = request.selected_node_index->find(canonical);
        if (selected_it == request.selected_node_index->end()) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: selected index missing for eclass=" + std::to_string(canonical));
            }
            return false;
        }
        const auto& eclass = egraph.GetClassById(canonical);
        const int node_index = selected_it->second;
        if (node_index < 0 || node_index >= static_cast<int>(eclass.nodes.size())) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: selected index out of range for eclass=" + std::to_string(canonical));
            }
            return false;
        }
        const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));

        visiting.insert(canonical);
        std::vector<int> operands;
        operands.reserve(node.children.size());
        for (const int child : node.children) {
            if (!emit_class(child)) {
                visiting.erase(canonical);
                return false;
            }
            const int canonical_child = egraph.Find(child);
            operands.push_back(value_by_class.at(canonical_child));
        }
        visiting.erase(canonical);

        if (node.op == enn::OpKind::MatMul) {
            MaybeEmitDistributionOp(&function->ops, request.distribution_plan, operands);
            MaybeEmitTileLoopOp(&function->ops, request.schedule_plan, operands);
        }

        enn::lowering::LoweredStructuredOp op;
        op.result_id = next_value_id++;
        op.mnemonic = OpMnemonic(node.op);
        op.operands = operands;
        AppendCommonNodeAttributes(&op.attributes,
                                   node.op,
                                   node.label,
                                   node.layout,
                                   node.sbp,
                                   node.output_tensor,
                                   node.tile_m,
                                   node.tile_n,
                                   node.tile_k,
                                   node.target_shape,
                                   node.shard_axis,
                                   node.shard_parts,
                                   node.reshard_from_layout,
                                   node.reshard_to_layout);
        AppendAttribute(&op.attributes, "domain", enn::egraph::ToString(node.domain));

        function->ops.push_back(std::move(op));
        value_by_class[canonical] = next_value_id - 1;
        return true;
    };

    if (!emit_class(root)) {
        return false;
    }
    function->root_value_id = value_by_class[root];
    if (notes != nullptr && request.selected_node_index->size() < egraph.eclass_count()) {
        notes->push_back("diagnostic: unselected eclasses are excluded from executable IR");
    }
    return true;
}

void EmitStructuredOpLine(std::ostringstream& ir, const enn::lowering::LoweredStructuredOp& op, const std::string& indent) {
    ir << indent;
    if (op.result_id >= 0) {
        ir << "%" << op.result_id << " = ";
    }
    ir << "\"" << op.mnemonic << "\"(";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
        if (i > 0) {
            ir << ", ";
        }
        ir << "%" << op.operands[i];
    }
    ir << ")";
    if (!op.attributes.empty()) {
        ir << " {";
        for (std::size_t i = 0; i < op.attributes.size(); ++i) {
            if (i > 0) {
                ir << ", ";
            }
            const auto& attr = op.attributes[i];
            ir << attr.key << "=";
            if (attr.literal) {
                ir << attr.value;
            } else {
                ir << "\"" << attr.value << "\"";
            }
        }
        ir << "}";
    }
    ir << "\n";
}

} // namespace

namespace enn::lowering {

LoweringResult LoweringPipeline::Lower(const LoweringRequest& request, const LoweringOptions& options) const {
    LoweringResult result;
    if (request.entry_function.empty()) {
        result.diagnostics.notes.push_back("lowering failed: entry_function must not be empty");
        return result;
    }

    result.success = true;
    result.target_description = ToLoweringTargetString(options.target);
    result.executable = BuildExecutableName(options.target, request.entry_function);

    result.diagnostics.executed_stages.push_back("import-extracted-plan");
    const bool has_selected_solution = request.selected_egraph != nullptr && request.selected_node_index != nullptr &&
                                       !request.selected_node_index->empty();
    if (has_selected_solution) {
        result.diagnostics.executed_stages.push_back("materialize-selected-extract-graph");
        if (!BuildStructuredFromSelectedEGraph(request, &result.structured_function, &result.diagnostics.notes)) {
            result.success = false;
            return result;
        }
    } else if (options.emit_logical_mapping && request.logical_graph != nullptr) {
        result.diagnostics.executed_stages.push_back("materialize-logical-graph");
        if (!BuildStructuredFromLogicalGraph(request, options, &result.structured_function)) {
            result.success = false;
            result.diagnostics.notes.push_back("lowering failed: logical graph materialization failed");
            return result;
        }
    } else {
        result.structured_function.name = request.entry_function;
        result.structured_function.root_value_id = -1;
    }
    result.diagnostics.executed_stages.push_back("materialize-distribution-plan");
    result.diagnostics.executed_stages.push_back("materialize-schedule-plan");
    if (options.enable_vector_lowering) {
        result.diagnostics.executed_stages.push_back("lower-vector-ops");
    }
    if (options.enable_buffer_planning) {
        result.diagnostics.executed_stages.push_back("plan-buffers");
    }
    result.diagnostics.executed_stages.push_back("emit-ir");

    std::ostringstream ir;
    if (options.ir_dialect == LoweredIrDialect::MlirLike) {
        ir << "module {\n";
        ir << "  func.func @" << request.entry_function << "() {\n";
        if (options.emit_pipeline_comments) {
            ir << "    // extracted: " << request.extracted_plan << "\n";
            ir << "    // distribution: " << request.distribution_plan << "\n";
            ir << "    // schedule: " << request.schedule_plan << "\n";
            ir << "    // target: " << result.target_description << "\n";
            if (has_selected_solution) {
                ir << "    // selected-eclasses: " << request.selected_node_index->size() << "\n";
            } else if (request.logical_graph != nullptr) {
                ir << "    // logical-root: %" << request.logical_graph->root() << "\n";
            }
        }
        for (const auto& op : result.structured_function.ops) {
            EmitStructuredOpLine(ir, op, "    ");
        }
        if (result.structured_function.root_value_id >= 0) {
            ir << "    // selected-root: %" << result.structured_function.root_value_id << "\n";
        }
        ir << "    return\n";
        ir << "  }\n";
        ir << "}\n";
    } else {
        ir << "func @" << request.entry_function << "() {\n";
        if (options.emit_pipeline_comments) {
            ir << "  // extracted: " << request.extracted_plan << "\n";
            ir << "  // distribution: " << request.distribution_plan << "\n";
            ir << "  // schedule: " << request.schedule_plan << "\n";
            ir << "  // target: " << result.target_description << "\n";
        }
        for (const auto& op : result.structured_function.ops) {
            EmitStructuredOpLine(ir, op, "  ");
        }
        if (result.structured_function.root_value_id >= 0) {
            ir << "  // selected-root: %" << result.structured_function.root_value_id << "\n";
        }
        ir << "  return\n";
        ir << "}\n";
    }
    result.lowered_ir = ir.str();
    return result;
}

LoweringResult LoweringPipeline::LowerToCpu(const std::string& extracted_plan,
                                            const std::string& distribution_plan,
                                            const std::string& schedule_plan) const {
    LoweringRequest request;
    request.extracted_plan = extracted_plan;
    request.distribution_plan = distribution_plan;
    request.schedule_plan = schedule_plan;
    request.entry_function = "main";

    LoweringOptions options;
    options.target = LoweringTarget::Cpu;
    options.ir_dialect = LoweredIrDialect::Pseudo;
    options.emit_pipeline_comments = true;

    return Lower(request, options);
}

} // namespace enn::lowering
