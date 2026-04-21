#include "egraph_nncase/extract/extractor.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

namespace enn::extract {

namespace {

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

std::string ToString(const ExtractStrategy strategy) {
    switch (strategy) {
    case ExtractStrategy::LegacyDfs:
        return "legacy-dfs";
    case ExtractStrategy::GlobalMemoized:
        return "global-memoized";
    }
    return "unknown";
}

void AccumulateCost(cost::CostBreakdown* dst, const cost::CostBreakdown& src) {
    dst->compute += src.compute;
    dst->memory += src.memory;
    dst->communication += src.communication;
    dst->total += src.total;
}

bool HasSelectedCycleFrom(const int class_id,
                          const egraph::EGraphEngine& egraph,
                          const std::unordered_map<int, int>& selected_node_index,
                          std::unordered_set<int>* visiting,
                          std::unordered_set<int>* visited,
                          int* cycle_eclass_id) {
    const int canonical = egraph.Find(class_id);
    if (canonical < 0) {
        return false;
    }
    if (visiting->find(canonical) != visiting->end()) {
        if (cycle_eclass_id != nullptr) {
            *cycle_eclass_id = canonical;
        }
        return true;
    }
    if (visited->find(canonical) != visited->end()) {
        return false;
    }

    const auto selected_it = selected_node_index.find(canonical);
    if (selected_it == selected_node_index.end()) {
        return false;
    }
    const auto& eclass = egraph.GetClassById(canonical);
    const int node_index = selected_it->second;
    if (node_index < 0 || node_index >= static_cast<int>(eclass.nodes.size())) {
        return false;
    }
    const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));

    visiting->insert(canonical);
    for (const int child : node.children) {
        if (HasSelectedCycleFrom(child, egraph, selected_node_index, visiting, visited, cycle_eclass_id)) {
            return true;
        }
    }
    visiting->erase(canonical);
    visited->insert(canonical);
    return false;
}

} // namespace

ExtractionResult Extractor::ExtractBestLegacy(const egraph::EGraphEngine& egraph,
                                              const cost::CostModel& cost_model,
                                              const bool emit_plan) const {
    ExtractionResult best;
    best.strategy = ExtractStrategy::LegacyDfs;
    const int root = egraph.Find(egraph.root());
    if (root < 0) {
        best.error_message = "extract failed: root is unset (root<0)";
        return best;
    }

    std::function<void(std::vector<int>, std::unordered_map<int, int>, double)> dfs;
    dfs = [&](std::vector<int> agenda, std::unordered_map<int, int> selected, double cost_sum) {
        if (cost_sum >= best.cost) {
            return;
        }

        while (!agenda.empty() && selected.find(agenda.back()) != selected.end()) {
            agenda.pop_back();
        }
        if (agenda.empty()) {
            best.success = true;
            best.cost = cost_sum;
            best.selected_node_index = std::move(selected);
            return;
        }

        const int class_id = egraph.Find(agenda.back());
        agenda.pop_back();
        if (class_id < 0 || selected.find(class_id) != selected.end()) {
            dfs(std::move(agenda), std::move(selected), cost_sum);
            return;
        }

        const auto& eclass = egraph.GetClassById(class_id);
        for (int node_index = 0; node_index < static_cast<int>(eclass.nodes.size()); ++node_index) {
            const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));
            auto next_selected = selected;
            auto next_agenda = agenda;
            next_selected[class_id] = node_index;
            for (const int child : node.children) {
                const int child_class = egraph.Find(child);
                if (child_class >= 0 && next_selected.find(child_class) == next_selected.end()) {
                    next_agenda.push_back(child_class);
                }
            }
            const double next_cost = cost_sum + cost_model.NodeCost(node);
            dfs(std::move(next_agenda), std::move(next_selected), next_cost);
        }
    };

    dfs({root}, {}, 0.0);
    if (best.success) {
        for (const auto& [class_id, node_index] : best.selected_node_index) {
            const auto& node = egraph.GetClassById(class_id).nodes.at(static_cast<std::size_t>(node_index));
            AccumulateCost(&best.cost_breakdown, cost_model.EvaluateNode(node));
        }
        if (emit_plan) {
            // Explain is for diagnostics only and should not affect extraction correctness.
            best.plan = Explain(egraph, best);
        }
    }
    return best;
}

ExtractionResult Extractor::ExtractBest(const egraph::EGraphEngine& egraph,
                                        const cost::CostModel& cost_model,
                                        const ExtractionOptions& options) const {
    if (options.strategy == ExtractStrategy::LegacyDfs) {
        return ExtractBestLegacy(egraph, cost_model, options.emit_plan);
    }

    ExtractionResult result;
    result.strategy = ExtractStrategy::GlobalMemoized;

    const int root = egraph.Find(egraph.root());
    if (root < 0) {
        result.error_message = "extract failed: root is unset (root<0)";
        return result;
    }

    std::unordered_map<int, double> memo_cost;
    std::unordered_map<int, int> memo_choice;
    std::unordered_set<int> visiting;

    std::function<double(int)> solve_class;
    solve_class = [&](const int class_id) -> double {
        const int canonical = egraph.Find(class_id);
        if (canonical < 0) {
            return std::numeric_limits<double>::infinity();
        }
        const auto memo_it = memo_cost.find(canonical);
        if (memo_it != memo_cost.end()) {
            return memo_it->second;
        }
        if (visiting.find(canonical) != visiting.end()) {
            // Cycle in extraction dependency, treat as infeasible branch.
            return std::numeric_limits<double>::infinity();
        }

        visiting.insert(canonical);
        const auto& eclass = egraph.GetClassById(canonical);
        double best_cost = std::numeric_limits<double>::infinity();
        int best_index = -1;

        for (int node_index = 0; node_index < static_cast<int>(eclass.nodes.size()); ++node_index) {
            const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));
            double candidate_cost = cost_model.NodeCost(node);
            bool feasible = true;
            for (const int child : node.children) {
                const double child_cost = solve_class(child);
                if (!std::isfinite(child_cost)) {
                    feasible = false;
                    break;
                }
                candidate_cost += child_cost;
            }
            if (feasible && (candidate_cost < best_cost || (candidate_cost == best_cost && node_index < best_index))) {
                best_cost = candidate_cost;
                best_index = node_index;
            }
        }

        visiting.erase(canonical);
        memo_cost[canonical] = best_cost;
        memo_choice[canonical] = best_index;
        return best_cost;
    };

    const double root_cost = solve_class(root);
    if (!std::isfinite(root_cost)) {
        result.error_message = "extract failed: root has no feasible acyclic candidate";
        return result;
    }

    std::unordered_set<int> scheduled;
    std::function<void(int)> materialize;
    materialize = [&](const int class_id) {
        const int canonical = egraph.Find(class_id);
        if (canonical < 0 || scheduled.find(canonical) != scheduled.end()) {
            return;
        }
        const auto choice_it = memo_choice.find(canonical);
        if (choice_it == memo_choice.end() || choice_it->second < 0) {
            return;
        }
        const int node_index = choice_it->second;
        result.selected_node_index[canonical] = node_index;
        const auto& node = egraph.GetClassById(canonical).nodes.at(static_cast<std::size_t>(node_index));
        AccumulateCost(&result.cost_breakdown, cost_model.EvaluateNode(node));
        scheduled.insert(canonical);
        for (const int child : node.children) {
            materialize(child);
        }
    };

    materialize(root);
    result.success = result.selected_node_index.find(root) != result.selected_node_index.end();
    result.cost = root_cost;
    if (result.success && options.enforce_global_acyclic) {
        std::unordered_set<int> visiting_stack;
        std::unordered_set<int> visited;
        int cycle_eclass_id = -1;
        if (HasSelectedCycleFrom(root, egraph, result.selected_node_index, &visiting_stack, &visited, &cycle_eclass_id)) {
            result.success = false;
            result.error_message = "extract failed: selected solution contains cycle at eclass=" +
                                   std::to_string(cycle_eclass_id);
        }
    }
    if (result.success) {
        if (options.emit_plan) {
            // Explain is for diagnostics only and should not affect extraction correctness.
            result.plan = Explain(egraph, result);
        }
    }
    return result;
}

std::string Extractor::Explain(const egraph::EGraphEngine& egraph, const ExtractionResult& result) const {
    if (!result.success) {
        return "no-plan";
    }

    constexpr int kExplainMaxDepth = 256;
    std::unordered_set<int> visiting;
    std::unordered_map<int, std::string> render_cache;

    std::function<std::string(int, int)> render;
    render = [&](int class_id, const int depth) -> std::string {
        if (kExplainMaxDepth > 0 && depth > kExplainMaxDepth) {
            return "<depth-limit:eclass=" + std::to_string(egraph.Find(class_id)) + ">";
        }

        const int canonical = egraph.Find(class_id);
        if (canonical < 0) {
            return "<invalid-eclass>";
        }
        const auto cache_it = render_cache.find(canonical);
        if (cache_it != render_cache.end()) {
            return cache_it->second;
        }
        if (visiting.find(canonical) != visiting.end()) {
            return "<cycle:eclass=" + std::to_string(canonical) + ">";
        }

        const auto selected_it = result.selected_node_index.find(canonical);
        if (selected_it == result.selected_node_index.end()) {
            return "<unselected>";
        }

        visiting.insert(canonical);
        const auto& eclass = egraph.GetClassById(canonical);
        const int node_index = selected_it->second;
        if (node_index < 0 || node_index >= static_cast<int>(eclass.nodes.size())) {
            visiting.erase(canonical);
            return "<invalid-choice>";
        }

        const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));
        std::ostringstream os;
        os << ToString(node.op);
        if (!node.label.empty()) {
            os << "(" << node.label << ")";
        }
        os << "{domain=" << egraph::ToString(node.domain) << "}";
        os << "[" << ToString(node.layout) << "]";
        if (node.sbp != SbpKind::None) {
            os << "{sbp=" << ToString(node.sbp) << "}";
        }
        if (node.tile_m > 0) {
            os << "{tile=" << node.tile_m << "x" << node.tile_n << "x" << node.tile_k << "}";
        }
        if (!node.output_tensor.shape.empty() || node.output_tensor.dtype != DTypeKind::Unknown) {
            os << "{tensor=" << ShapeToString(node.output_tensor.shape) << ":" << ToString(node.output_tensor.dtype) << "}";
        }
        if (node.op == OpKind::Reshape && !node.target_shape.empty()) {
            os << "{target=" << ShapeToString(node.target_shape) << "}";
        } else if (node.op == OpKind::Shard) {
            os << "{axis=" << node.shard_axis << ",parts=" << node.shard_parts << "}";
        } else if (node.op == OpKind::Reshard) {
            os << "{layout=" << ToString(node.reshard_from_layout) << "->" << ToString(node.reshard_to_layout) << "}";
        }
        if (!node.children.empty()) {
            os << "(";
            for (std::size_t i = 0; i < node.children.size(); ++i) {
                if (i > 0) {
                    os << ", ";
                }
                os << render(node.children[i], depth + 1);
            }
            os << ")";
        }
        visiting.erase(canonical);

        const std::string rendered = os.str();
        render_cache[canonical] = rendered;
        return rendered;
    };

    std::ostringstream summary;
    summary << render(egraph.Find(egraph.root()), 0) << " @cost=" << result.cost << " @strategy=" << ToString(result.strategy);
    summary << " @breakdown=(compute=" << result.cost_breakdown.compute << ", memory=" << result.cost_breakdown.memory
            << ", communication=" << result.cost_breakdown.communication << ")";
    if (egraph.merge_rejection_count() > 0) {
        summary << " @merge_rejections=" << egraph.merge_rejection_count();
        if (!egraph.last_merge_rejection_reason().empty()) {
            summary << " @last_reject=\"" << egraph.last_merge_rejection_reason() << "\"";
        }
    }
    return summary.str();
}

} // namespace enn::extract
