#include "egraph_nncase/distribution/auto_distribution.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace enn::distribution {

namespace {

constexpr double kBytesPerElement = 4.0;
constexpr double kBytesPerMb = 1024.0 * 1024.0;

double PositiveOrFallback(const double value, const double fallback) {
    return value > 0.0 ? value : fallback;
}

double TensorSizeMb(const int rows, const int cols) {
    if (rows <= 0 || cols <= 0) {
        return 0.0;
    }
    return static_cast<double>(rows) * static_cast<double>(cols) * kBytesPerElement / kBytesPerMb;
}

double LocalStorageScale(const SbpKind sbp, const int num_devices) {
    const double device_count = std::max(1, num_devices);
    switch (sbp) {
    case SbpKind::Split:
    case SbpKind::Partial:
        return 1.0 / device_count;
    case SbpKind::Broadcast:
    case SbpKind::None:
        return 1.0;
    }
    return 1.0;
}

double CollectiveScale(const int num_devices) {
    if (num_devices <= 1) {
        return 0.0;
    }
    return static_cast<double>(num_devices - 1) / static_cast<double>(num_devices);
}

std::vector<DistributionStrategy> DefaultStrategies() {
    return {
        {SbpKind::Split, SbpKind::Split, SbpKind::Split, 0, 1, 0, "split-split-split"},
        {SbpKind::Broadcast, SbpKind::Split, SbpKind::Partial, -1, 1, -1, "broadcast-split-partial"},
        {SbpKind::Split, SbpKind::Broadcast, SbpKind::Partial, 0, -1, -1, "split-broadcast-partial"},
        {SbpKind::Partial, SbpKind::Partial, SbpKind::Partial, -1, -1, -1, "partial-partial-partial"},
        {SbpKind::Split, SbpKind::Split, SbpKind::Partial, 0, 1, -1, "split-split-partial"},
        {SbpKind::Broadcast, SbpKind::Broadcast, SbpKind::Broadcast, -1, -1, -1, "broadcast-broadcast-broadcast"},
    };
}

bool CandidateQualityLess(const DistributionCandidate& lhs, const DistributionCandidate& rhs) {
    if (lhs.feasible != rhs.feasible) {
        return lhs.feasible > rhs.feasible;
    }
    return lhs.total_cost < rhs.total_cost;
}

double MatMulOutputMb(const DistributionNode& node) {
    if (node.op != OpKind::MatMul) {
        return 0.0;
    }
    return TensorSizeMb(node.matmul.m, node.matmul.n);
}

SbpKind OperandSbp(const DistributionCandidate& candidate, const int operand_index) {
    if (operand_index == 0) {
        return candidate.lhs;
    }
    if (operand_index == 1) {
        return candidate.rhs;
    }
    return SbpKind::None;
}

} // namespace

bool DistributionGraph::AddNode(DistributionNode node) {
    if (node.id.empty() || nodes_.find(node.id) != nodes_.end()) {
        return false;
    }

    if (node.op == OpKind::MatMul && node.matmul.id.empty()) {
        node.matmul.id = node.id;
    }

    const std::vector<DistributionInput> pending_inputs = node.inputs;
    node.inputs.clear();
    const std::string id = node.id;
    nodes_.emplace(id, std::move(node));
    outgoing_edges_.emplace(id, std::vector<DistributionEdge>{});

    for (const auto& input : pending_inputs) {
        if (!AddDependency(input.source_node_id, id, input.operand_index)) {
            for (auto& [from, out] : outgoing_edges_) {
                out.erase(std::remove_if(out.begin(), out.end(), [&](const DistributionEdge& item) {
                              return item.to == id;
                          }),
                          out.end());
            }
            nodes_.erase(id);
            outgoing_edges_.erase(id);
            return false;
        }
    }
    return true;
}

bool DistributionGraph::AddDependency(const std::string& from, const std::string& to, int to_operand_index) {
    if (from == to || nodes_.find(from) == nodes_.end() || nodes_.find(to) == nodes_.end()) {
        return false;
    }

    auto& target_node = nodes_.at(to);
    if (target_node.op == OpKind::MatMul && to_operand_index >= 2) {
        return false;
    }

    if (to_operand_index < 0) {
        int next = 0;
        for (const auto& in : target_node.inputs) {
            next = std::max(next, in.operand_index + 1);
        }
        to_operand_index = next;
    }
    if (target_node.op == OpKind::MatMul && to_operand_index >= 2) {
        return false;
    }

    for (const auto& input : target_node.inputs) {
        if (input.operand_index == to_operand_index) {
            return input.source_node_id == from;
        }
    }

    target_node.inputs.push_back(DistributionInput{from, to_operand_index});
    std::sort(target_node.inputs.begin(), target_node.inputs.end(), [](const DistributionInput& lhs,
                                                                       const DistributionInput& rhs) {
        if (lhs.operand_index == rhs.operand_index) {
            return lhs.source_node_id < rhs.source_node_id;
        }
        return lhs.operand_index < rhs.operand_index;
    });

    auto& out_edges = outgoing_edges_[from];
    const auto duplicate_it = std::find_if(out_edges.begin(), out_edges.end(), [&](const DistributionEdge& edge) {
        return edge.to == to && edge.to_operand_index == to_operand_index;
    });
    if (duplicate_it == out_edges.end()) {
        out_edges.push_back(DistributionEdge{from, to, to_operand_index});
    }
    return true;
}

bool DistributionGraph::AddEdge(DistributionEdge edge) {
    return AddDependency(edge.from, edge.to, edge.to_operand_index);
}

const DistributionNode* DistributionGraph::FindNode(const std::string& id) const {
    const auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::vector<DistributionEdge> DistributionGraph::IncomingEdges(const std::string& id) const {
    std::vector<DistributionEdge> edges;
    const auto node_it = nodes_.find(id);
    if (node_it == nodes_.end()) {
        return edges;
    }
    edges.reserve(node_it->second.inputs.size());
    for (const auto& input : node_it->second.inputs) {
        edges.push_back(DistributionEdge{input.source_node_id, id, input.operand_index});
    }
    return edges;
}

std::vector<std::string> DistributionGraph::Successors(const std::string& id) const {
    const auto it = outgoing_edges_.find(id);
    if (it == outgoing_edges_.end()) {
        return {};
    }
    std::vector<std::string> result;
    result.reserve(it->second.size());
    for (const auto& edge : it->second) {
        result.push_back(edge.to);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::string> DistributionGraph::TopologicalOrder() const {
    std::vector<std::string> order;
    if (nodes_.empty()) {
        return order;
    }

    std::unordered_map<std::string, int> indegree;
    indegree.reserve(nodes_.size());
    for (const auto& [id, node] : nodes_) {
        indegree[id] = static_cast<int>(node.inputs.size());
    }

    std::vector<std::string> ready;
    ready.reserve(nodes_.size());
    for (const auto& [id, degree] : indegree) {
        if (degree == 0) {
            ready.push_back(id);
        }
    }
    std::sort(ready.begin(), ready.end());

    while (!ready.empty()) {
        const std::string current = ready.front();
        ready.erase(ready.begin());
        order.push_back(current);

        const auto succ_it = outgoing_edges_.find(current);
        if (succ_it == outgoing_edges_.end()) {
            continue;
        }
        for (const auto& edge : succ_it->second) {
            auto& degree = indegree[edge.to];
            --degree;
            if (degree == 0) {
                ready.push_back(edge.to);
            }
        }
        std::sort(ready.begin(), ready.end());
    }

    if (order.size() != nodes_.size()) {
        return {};
    }
    return order;
}

DistributionSearcher::DistributionSearcher(HardwareConfig hardware) : hardware_(hardware) {}

double DistributionSearcher::EstimateNodeCost(const DistributionNode& node, const SearchOptions& options) const {
    if (node.op != OpKind::MatMul) {
        return 0.0;
    }
    const auto result = SearchMatMul(node.matmul, options);
    if (result.success) {
        return result.best.total_cost;
    }
    if (!result.top_candidates.empty()) {
        return result.top_candidates.front().total_cost;
    }
    return std::numeric_limits<double>::infinity();
}

bool DistributionSearcher::IsOperandCompatible(const DistributionCandidate& producer,
                                               const DistributionCandidate& consumer,
                                               const int consumer_operand_index) const {
    if (consumer_operand_index < 0) {
        const SbpKind lhs_sbp = OperandSbp(consumer, 0);
        const SbpKind rhs_sbp = OperandSbp(consumer, 1);
        return producer.out == lhs_sbp || producer.out == rhs_sbp || producer.out == SbpKind::None ||
               lhs_sbp == SbpKind::None || rhs_sbp == SbpKind::None;
    }

    const SbpKind expected = OperandSbp(consumer, consumer_operand_index);
    return producer.out == expected || producer.out == SbpKind::None || expected == SbpKind::None;
}

double DistributionSearcher::BridgePenaltyMs(const DistributionNode& producer_node,
                                             const DistributionEdge& edge,
                                             const SearchOptions& options) const {
    (void)edge;
    if (!options.enable_communication_cost) {
        return 0.0;
    }
    const double transfer_mb = MatMulOutputMb(producer_node);
    if (transfer_mb <= 0.0) {
        return 0.0;
    }
    return hardware_.network_alpha_us / 1000.0 + (hardware_.network_beta_us_per_mb * transfer_mb) / 1000.0 +
           transfer_mb * 0.02;
}

DistributionCandidate DistributionSearcher::ScoreCandidate(const MatMulProblem& problem,
                                                           const DistributionStrategy& strategy,
                                                           const bool enable_communication_cost) const {
    DistributionCandidate candidate;
    candidate.strategy = strategy;
    candidate.lhs = strategy.lhs;
    candidate.rhs = strategy.rhs;
    candidate.out = strategy.out;

    if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
        candidate.feasible = false;
        candidate.total_cost = std::numeric_limits<double>::infinity();
        candidate.rationale = "invalid-matmul-shape";
        return candidate;
    }

    const int num_devices = std::max(1, hardware_.num_devices);
    const double lhs_mb = TensorSizeMb(problem.m, problem.k);
    const double rhs_mb = TensorSizeMb(problem.k, problem.n);
    const double out_mb = TensorSizeMb(problem.m, problem.n);
    const double collective = CollectiveScale(num_devices);

    const double lhs_local_mb = lhs_mb * LocalStorageScale(strategy.lhs, num_devices);
    const double rhs_local_mb = rhs_mb * LocalStorageScale(strategy.rhs, num_devices);
    const double out_local_mb = out_mb * LocalStorageScale(strategy.out, num_devices);
    const double workspace_mb = out_local_mb * 0.10;
    candidate.memory_mb = lhs_local_mb + rhs_local_mb + out_local_mb + workspace_mb;

    double comm_mb = 0.0;
    if (strategy.lhs == SbpKind::Broadcast) {
        comm_mb += lhs_mb * collective;
    }
    if (strategy.rhs == SbpKind::Broadcast) {
        comm_mb += rhs_mb * collective;
    }
    if (strategy.out == SbpKind::Partial) {
        comm_mb += out_mb * collective;
    }
    if (strategy.out == SbpKind::Split) {
        comm_mb += out_mb * collective * 0.15;
    }
    if (strategy.lhs == SbpKind::Partial) {
        comm_mb += lhs_mb * collective * 0.50;
    }
    if (strategy.rhs == SbpKind::Partial) {
        comm_mb += rhs_mb * collective * 0.50;
    }
    candidate.communication = comm_mb;

    const double peak_flops = PositiveOrFallback(hardware_.peak_flops_gflops, 12000.0);
    const double mem_bw = PositiveOrFallback(hardware_.memory_bandwidth_gb_per_s, 300.0);
    const double net_bw = PositiveOrFallback(hardware_.network_bandwidth_gb_per_s, 50.0);
    const double alpha_us = PositiveOrFallback(hardware_.network_alpha_us, 2.0);
    const double beta_us_per_mb = PositiveOrFallback(hardware_.network_beta_us_per_mb, 3.0);

    const double compute_ops = 2.0 * static_cast<double>(problem.m) * static_cast<double>(problem.n) * static_cast<double>(problem.k);
    double compute_parallel_factor = 1.0;
    if (strategy.lhs == SbpKind::Split || strategy.rhs == SbpKind::Split || strategy.out == SbpKind::Split ||
        strategy.out == SbpKind::Partial) {
        compute_parallel_factor = static_cast<double>(num_devices);
    }
    const double compute_time_ms = (compute_ops / compute_parallel_factor) / (peak_flops * 1.0e9) * 1.0e3;
    const double memory_time_ms = (candidate.memory_mb * kBytesPerMb) / (mem_bw * 1.0e9) * 1.0e3;

    double communication_time_ms = 0.0;
    if (enable_communication_cost && comm_mb > 0.0) {
        const double transport_time_ms = (comm_mb * kBytesPerMb) / (net_bw * 1.0e9) * 1.0e3;
        const double startup_time_ms = alpha_us / 1000.0;
        const double software_time_ms = (beta_us_per_mb * comm_mb) / 1000.0;
        communication_time_ms = transport_time_ms + startup_time_ms + software_time_ms;
    }

    candidate.cost_breakdown.compute_time_ms = compute_time_ms;
    candidate.cost_breakdown.memory_time_ms = memory_time_ms;
    candidate.cost_breakdown.communication_time_ms = communication_time_ms;
    candidate.cost_breakdown.roofline_time_ms = std::max(compute_time_ms, memory_time_ms);
    candidate.cost_breakdown.total_time_ms = candidate.cost_breakdown.roofline_time_ms + communication_time_ms;
    candidate.total_cost = candidate.cost_breakdown.total_time_ms;

    candidate.feasible = problem.memory_cap_mb <= 0.0 || candidate.memory_mb <= problem.memory_cap_mb;
    candidate.rationale = strategy.tag;
    return candidate;
}

bool DistributionSearcher::Dominates(const DistributionCandidate& a, const DistributionCandidate& b) const {
    if (a.feasible && !b.feasible) {
        return true;
    }
    if (!a.feasible) {
        return false;
    }
    const bool no_worse =
        a.total_cost <= b.total_cost && a.memory_mb <= b.memory_mb && a.communication <= b.communication;
    const bool strictly_better =
        a.total_cost < b.total_cost || a.memory_mb < b.memory_mb || a.communication < b.communication;
    return no_worse && strictly_better;
}

std::vector<DistributionCandidate> DistributionSearcher::ParetoPrune(std::vector<DistributionCandidate> candidates) const {
    std::vector<DistributionCandidate> frontier;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        bool dominated = false;
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            if (i == j) {
                continue;
            }
            if (Dominates(candidates[j], candidates[i])) {
                dominated = true;
                break;
            }
        }
        if (!dominated) {
            frontier.push_back(std::move(candidates[i]));
        }
    }
    if (frontier.empty()) {
        return candidates;
    }
    return frontier;
}

std::vector<DistributionCandidate> DistributionSearcher::EnumerateMatMul(const MatMulProblem& problem) const {
    std::vector<DistributionCandidate> candidates;
    for (const auto& strategy : DefaultStrategies()) {
        candidates.push_back(ScoreCandidate(problem, strategy, true));
    }
    return candidates;
}

SearchResult DistributionSearcher::SearchMatMul(const MatMulProblem& problem, const SearchOptions& options) const {
    SearchResult result;
    result.trace.generated = EnumerateMatMul(problem);
    if (result.trace.generated.empty()) {
        result.reason = "no-candidate-generated";
        return result;
    }

    std::vector<DistributionCandidate> pool;
    pool.reserve(result.trace.generated.size());
    for (auto candidate : result.trace.generated) {
        candidate = ScoreCandidate(problem, candidate.strategy, options.enable_communication_cost);
        if (options.include_infeasible_candidates || candidate.feasible) {
            pool.push_back(std::move(candidate));
        }
    }
    if (pool.empty()) {
        pool = result.trace.generated;
    }

    if (options.keep_pareto_frontier) {
        pool = ParetoPrune(std::move(pool));
    }

    std::sort(pool.begin(), pool.end(), CandidateQualityLess);
    if (options.beam_width > 0 && pool.size() > options.beam_width) {
        pool.resize(options.beam_width);
    }

    result.trace.retained = pool;
    result.top_candidates = pool;
    if (result.top_candidates.empty()) {
        result.reason = "search-pool-empty";
        return result;
    }
    result.best = result.top_candidates.front();
    result.success = result.best.feasible || options.include_infeasible_candidates;
    if (!result.success) {
        result.reason = "no-feasible-candidate-under-memory-cap";
    }
    return result;
}

GraphSearchResult DistributionSearcher::SearchGraph(const DistributionGraph& graph, const SearchOptions& options) const {
    GraphSearchResult result;
    if (graph.size() == 0) {
        result.success = true;
        result.reason = "empty-graph";
        result.trace.notes.push_back("graph is empty");
        return result;
    }

    const auto topo = graph.TopologicalOrder();
    result.trace.topological_order = topo;
    if (topo.size() != graph.size()) {
        result.reason = "graph-has-cycle-or-missing-dependency";
        result.trace.notes.push_back("topological order failed");
        return result;
    }

    std::unordered_map<std::string, double> estimated_cost;
    estimated_cost.reserve(topo.size());
    for (const auto& id : topo) {
        const auto* node = graph.FindNode(id);
        if (node == nullptr) {
            result.reason = "graph-node-not-found";
            result.trace.notes.push_back("missing node in graph: " + id);
            return result;
        }
        estimated_cost[id] = EstimateNodeCost(*node, options);
        if (!std::isfinite(estimated_cost[id])) {
            result.reason = "node-estimation-failed@" + id;
            result.trace.notes.push_back("failed to estimate node cost: " + id);
            return result;
        }
    }

    std::unordered_map<std::string, double> upward_rank;
    upward_rank.reserve(topo.size());
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        const auto& id = *it;
        const auto* from = graph.FindNode(id);
        if (from == nullptr) {
            result.reason = "graph-node-not-found-while-ranking@" + id;
            return result;
        }
        double max_child_rank = 0.0;
        for (const auto& succ : graph.Successors(id)) {
            const auto* to = graph.FindNode(succ);
            double edge_cost = 0.0;
            if (options.enable_communication_cost && to != nullptr && from->op == OpKind::MatMul &&
                to->op == OpKind::MatMul) {
                const double transfer_mb = MatMulOutputMb(*from);
                edge_cost = hardware_.network_alpha_us / 1000.0 +
                            (hardware_.network_beta_us_per_mb * transfer_mb) / 1000.0;
            }
            max_child_rank = std::max(max_child_rank, edge_cost + upward_rank[succ]);
        }
        upward_rank[id] = estimated_cost[id] + max_child_rank;
    }
    result.trace.upward_rank = upward_rank;

    std::unordered_map<std::string, int> indegree;
    indegree.reserve(topo.size());
    for (const auto& id : topo) {
        const auto* node = graph.FindNode(id);
        indegree[id] = static_cast<int>(node == nullptr ? 0 : node->inputs.size());
    }

    std::vector<std::string> ready;
    ready.reserve(topo.size());
    for (const auto& [id, degree] : indegree) {
        if (degree == 0) {
            ready.push_back(id);
        }
    }

    std::unordered_map<std::string, DistributionCandidate> chosen;
    while (!ready.empty()) {
        std::sort(ready.begin(), ready.end(), [&](const std::string& lhs, const std::string& rhs) {
            if (upward_rank[lhs] == upward_rank[rhs]) {
                return lhs < rhs;
            }
            return upward_rank[lhs] > upward_rank[rhs];
        });

        const std::string current = ready.front();
        ready.erase(ready.begin());

        const auto* node = graph.FindNode(current);
        if (node == nullptr) {
            result.reason = "graph-node-not-found-during-scheduling";
            return result;
        }

        DistributionCandidate selected;
        if (node->op == OpKind::MatMul) {
            const auto matmul_search = SearchMatMul(node->matmul, options);
            if (!matmul_search.reason.empty()) {
                result.trace.notes.push_back("node " + current + ": " + matmul_search.reason);
            }
            selected = matmul_search.best;
            if (!matmul_search.success && !options.include_infeasible_candidates) {
                result.reason = "matmul-node-search-failed: " + current;
                return result;
            }
        } else {
            selected.feasible = true;
            selected.rationale = "non-matmul-node";
        }

        for (const auto& edge : graph.IncomingEdges(current)) {
            const auto pred_it = chosen.find(edge.from);
            if (pred_it == chosen.end()) {
                continue;
            }
            const auto* pred_node = graph.FindNode(edge.from);
            if (pred_node == nullptr) {
                result.reason = "missing-producer-node@" + edge.from;
                return result;
            }
            const bool operand_compatible = IsOperandCompatible(pred_it->second, selected, edge.to_operand_index);
            if (!operand_compatible) {
                const double transfer_mb = MatMulOutputMb(*pred_node);
                const double bridge_ms = BridgePenaltyMs(*pred_node, edge, options);
                selected.cost_breakdown.communication_time_ms += bridge_ms;
                selected.cost_breakdown.total_time_ms += bridge_ms;
                selected.total_cost = selected.cost_breakdown.total_time_ms;
                selected.communication += transfer_mb;
                selected.rationale += "|bridge(" + edge.from + "->" + current + "@operand=" +
                                      std::to_string(edge.to_operand_index) + ")";
                result.trace.notes.push_back("bridge penalty inserted for " + edge.from + " -> " + current +
                                             " operand=" + std::to_string(edge.to_operand_index));
            }
        }

        result.total_cost += selected.total_cost;
        result.node_plans.push_back(NodePlan{current, selected, upward_rank[current]});
        chosen[current] = selected;

        for (const auto& succ : graph.Successors(current)) {
            auto& degree = indegree[succ];
            --degree;
            if (degree == 0) {
                ready.push_back(succ);
            }
        }
    }

    if (result.node_plans.size() != graph.size()) {
        result.reason = "incomplete-dag-schedule";
        return result;
    }

    result.success = true;
    for (const auto& plan : result.node_plans) {
        if (!plan.candidate.feasible) {
            result.success = options.include_infeasible_candidates;
            if (!result.success) {
                result.reason = "graph-search-selected-infeasible-plan";
            }
            break;
        }
    }
    return result;
}

DistributionPassDriver::DistributionPassDriver(DistributionSearcher searcher) : searcher_(std::move(searcher)) {}

GraphSearchResult DistributionPassDriver::Run(DistributionBridge& bridge, const SearchOptions& options) const {
    DistributionGraph graph = bridge.BuildGraph();
    auto result = searcher_.SearchGraph(graph, options);
    if (!result.success) {
        return result;
    }
    for (const auto& node_plan : result.node_plans) {
        if (!bridge.AnnotateNode(node_plan.node_id, node_plan.candidate)) {
            result.success = false;
            result.reason = "bridge-annotation-failed@" + node_plan.node_id;
            result.trace.notes.push_back("bridge annotate failed at node: " + node_plan.node_id);
            return result;
        }
    }
    return result;
}

AutoDistribution::AutoDistribution() = default;

AutoDistribution::AutoDistribution(HardwareConfig hardware) : searcher_(std::move(hardware)) {}

std::vector<DistributionCandidate> AutoDistribution::EnumerateMatMul(int m, int n, int k, double memory_cap_mb) const {
    MatMulProblem problem;
    problem.id = "matmul";
    problem.m = m;
    problem.n = n;
    problem.k = k;
    problem.memory_cap_mb = memory_cap_mb;
    return searcher_.EnumerateMatMul(problem);
}

DistributionCandidate AutoDistribution::SearchMatMul(int m, int n, int k, double memory_cap_mb) const {
    return SearchMatMulDetailed(m, n, k, memory_cap_mb).best;
}

SearchResult AutoDistribution::SearchMatMulDetailed(int m, int n, int k, double memory_cap_mb, const SearchOptions& options) const {
    MatMulProblem problem;
    problem.id = "matmul";
    problem.m = m;
    problem.n = n;
    problem.k = k;
    problem.memory_cap_mb = memory_cap_mb;
    return searcher_.SearchMatMul(problem, options);
}

GraphSearchResult AutoDistribution::SearchGraph(const DistributionGraph& graph, const SearchOptions& options) const {
    return searcher_.SearchGraph(graph, options);
}

std::string AutoDistribution::ToDebugString(const DistributionCandidate& candidate) const {
    std::ostringstream os;
    os << "lhs=" << ToString(candidate.lhs) << ", rhs=" << ToString(candidate.rhs) << ", out=" << ToString(candidate.out)
       << ", mem_mb=" << candidate.memory_mb << ", comm_mb=" << candidate.communication
       << ", compute_ms=" << candidate.cost_breakdown.compute_time_ms
       << ", memory_ms=" << candidate.cost_breakdown.memory_time_ms
       << ", comm_ms=" << candidate.cost_breakdown.communication_time_ms
       << ", total_ms=" << candidate.total_cost << ", feasible=" << (candidate.feasible ? "true" : "false");
    if (!candidate.strategy.tag.empty()) {
        os << ", tag=" << candidate.strategy.tag;
    }
    return os.str();
}

} // namespace enn::distribution
