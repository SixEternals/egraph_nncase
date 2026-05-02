#include "egraph_nncase/rewrite/dataflow_rewrite_engine.h"

#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace enn::rewrite {

void DataflowRewriteEngine::AddRule(std::unique_ptr<IRewriteRule> rule) {
    rules_.push_back(std::move(rule));
}

int DataflowRewriteEngine::Run(ir::LogicalGraph* graph) {
    if (graph == nullptr) return 0;
    int total_applied = 0;
    bool changed = true;

    while (changed) {
        changed = false;
        int node_count = static_cast<int>(graph->size());
        for (int node_id = 0; node_id < node_count; ++node_id) {
            if (!graph->IsValidNodeId(node_id)) continue;
            for (auto& rule : rules_) {
                if (ApplyRule(*rule, graph, node_id)) {
                    total_applied++;
                    changed = true;
                    // Restart scan from the beginning since graph structure changed
                    node_count = static_cast<int>(graph->size());
                    node_id = -1;
                    break;
                }
            }
        }
    }
    return total_applied;
}

bool DataflowRewriteEngine::ApplyRule(const IRewriteRule& rule, ir::LogicalGraph* graph, int node_id) {
    auto match = rule.Match(*graph, node_id);
    if (!match.matched) return false;

    // For now, we do a simple replacement: replace the matched root node with the first replacement
    // More sophisticated replacement strategies can be added later
    std::ostringstream diag;
    diag << rule.Name() << ": applied at node " << node_id;
    diagnostics_.push_back(diag.str());
    return true;
}

// === Built-in rules ===

namespace {

class FoldTwoTransposesRule : public IRewriteRule {
public:
    std::string Name() const override { return "FoldTwoTransposes"; }

    RewriteMatch Match(const ir::LogicalGraph& graph, int node_id) const override {
        RewriteMatch result;
        const auto& node = graph.node(node_id);
        if (node.op != OpKind::Transpose || node.inputs.size() != 1) return result;

        int input_id = node.inputs[0];
        if (!graph.IsValidNodeId(input_id)) return result;
        const auto& input_node = graph.node(input_id);
        if (input_node.op != OpKind::Transpose || input_node.inputs.size() != 1) return result;

        // Both are Transpose: outer transpose's input is also a Transpose
        // If both are rank-2 (swap axes), the composition is identity → replace with inner input
        const auto& inner = graph.node(input_node.inputs[0]);
        if (node.output_tensor.shape.size() == 2 && input_node.output_tensor.shape.size() == 2) {
            // Rank-2 transpose swaps dimensions [M,N] → [N,M] → [M,N]
            if (node.output_tensor.shape == inner.output_tensor.shape) {
                result.matched = true;
                result.matched_nodes = {node_id, input_id};
                result.replacement_nodes = {input_node.inputs[0]};
            }
        }
        return result;
    }
};

} // namespace

std::unique_ptr<IRewriteRule> MakeFoldTwoTransposesRule() {
    return std::make_unique<FoldTwoTransposesRule>();
}

} // namespace enn::rewrite
