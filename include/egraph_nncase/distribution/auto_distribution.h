#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "egraph_nncase/common/types.h"

namespace enn::distribution {

struct HardwareConfig {
    double peak_flops_gflops = 12000.0;
    double memory_bandwidth_gb_per_s = 300.0;
    double network_bandwidth_gb_per_s = 50.0;
    double network_alpha_us = 2.0;
    double network_beta_us_per_mb = 3.0;
    int num_devices = 2;
};

struct MatMulProblem {
    std::string id;
    int m = 0;
    int n = 0;
    int k = 0;
    double memory_cap_mb = 0.0;
};

struct DistributionStrategy {
    SbpKind lhs = SbpKind::None;
    SbpKind rhs = SbpKind::None;
    SbpKind out = SbpKind::None;
    int lhs_axis = -1;
    int rhs_axis = -1;
    int out_axis = -1;
    std::string tag;
};

struct DistributionCostBreakdown {
    double compute_time_ms = 0.0;
    double memory_time_ms = 0.0;
    double communication_time_ms = 0.0;
    double roofline_time_ms = 0.0;
    double total_time_ms = 0.0;
};

struct DistributionCandidate {
    // Backward compatible fields.
    SbpKind lhs = SbpKind::None;
    SbpKind rhs = SbpKind::None;
    SbpKind out = SbpKind::None;
    double memory_mb = 0.0;
    double communication = 0.0;
    double total_cost = 0.0;
    bool feasible = false;

    // Extensible fields.
    DistributionStrategy strategy;
    DistributionCostBreakdown cost_breakdown;
    std::string rationale;
};

struct SearchOptions {
    std::size_t beam_width = 3;
    bool keep_pareto_frontier = true;
    bool include_infeasible_candidates = false;
    bool enable_communication_cost = true;
};

struct SearchTrace {
    std::vector<DistributionCandidate> generated;
    std::vector<DistributionCandidate> retained;
};

struct SearchResult {
    bool success = false;
    DistributionCandidate best;
    std::vector<DistributionCandidate> top_candidates;
    SearchTrace trace;
    std::string reason;
};

struct DistributionInput {
    std::string source_node_id;
    int operand_index = -1;
};

struct DistributionEdge {
    std::string from;
    std::string to;
    int to_operand_index = -1;
};

struct DistributionNode {
    std::string id;
    OpKind op = OpKind::Input;
    std::vector<DistributionInput> inputs;
    MatMulProblem matmul;
};

class DistributionGraph {
public:
    bool AddNode(DistributionNode node);
    bool AddDependency(const std::string& from, const std::string& to, int to_operand_index = -1);
    bool AddEdge(DistributionEdge edge);

    const DistributionNode* FindNode(const std::string& id) const;
    std::vector<DistributionEdge> IncomingEdges(const std::string& id) const;
    std::vector<std::string> Successors(const std::string& id) const;
    std::vector<std::string> TopologicalOrder() const;
    std::size_t size() const { return nodes_.size(); }

private:
    std::unordered_map<std::string, DistributionNode> nodes_;
    std::unordered_map<std::string, std::vector<DistributionEdge>> outgoing_edges_;
};

struct NodePlan {
    std::string node_id;
    DistributionCandidate candidate;
    double priority = 0.0;
};

struct GraphSearchResult {
    struct Trace {
        std::vector<std::string> topological_order;
        std::unordered_map<std::string, double> upward_rank;
        std::vector<std::string> notes;
    };

    bool success = false;
    std::vector<NodePlan> node_plans;
    double total_cost = 0.0;
    std::string reason;
    Trace trace;
};

class DistributionSearcher {
public:
    explicit DistributionSearcher(HardwareConfig hardware = {});

    const HardwareConfig& hardware() const { return hardware_; }
    void set_hardware(HardwareConfig hardware) { hardware_ = hardware; }

    std::vector<DistributionCandidate> EnumerateMatMul(const MatMulProblem& problem) const;
    SearchResult SearchMatMul(const MatMulProblem& problem, const SearchOptions& options = {}) const;
    GraphSearchResult SearchGraph(const DistributionGraph& graph, const SearchOptions& options = {}) const;

private:
    DistributionCandidate ScoreCandidate(const MatMulProblem& problem,
                                         const DistributionStrategy& strategy,
                                         bool enable_communication_cost) const;
    double EstimateNodeCost(const DistributionNode& node, const SearchOptions& options) const;
    bool IsOperandCompatible(const DistributionCandidate& producer,
                             const DistributionCandidate& consumer,
                             int consumer_operand_index) const;
    double BridgePenaltyMs(const DistributionNode& producer_node,
                           const DistributionEdge& edge,
                           const SearchOptions& options) const;
    bool Dominates(const DistributionCandidate& a, const DistributionCandidate& b) const;
    std::vector<DistributionCandidate> ParetoPrune(std::vector<DistributionCandidate> candidates) const;

    HardwareConfig hardware_;
};

class DistributionBridge {
public:
    virtual ~DistributionBridge() = default;
    virtual DistributionGraph BuildGraph() const = 0;
    virtual bool AnnotateNode(const std::string& node_id, const DistributionCandidate& candidate) = 0;
};

class DistributionPassDriver {
public:
    explicit DistributionPassDriver(DistributionSearcher searcher = DistributionSearcher{});
    GraphSearchResult Run(DistributionBridge& bridge, const SearchOptions& options = {}) const;

private:
    DistributionSearcher searcher_;
};

class AutoDistribution {
public:
    AutoDistribution();
    explicit AutoDistribution(HardwareConfig hardware);

    const HardwareConfig& hardware() const { return searcher_.hardware(); }

    std::vector<DistributionCandidate> EnumerateMatMul(int m, int n, int k, double memory_cap_mb) const;
    DistributionCandidate SearchMatMul(int m, int n, int k, double memory_cap_mb) const;
    SearchResult SearchMatMulDetailed(int m, int n, int k, double memory_cap_mb, const SearchOptions& options = {}) const;
    GraphSearchResult SearchGraph(const DistributionGraph& graph, const SearchOptions& options = {}) const;
    std::string ToDebugString(const DistributionCandidate& candidate) const;

private:
    DistributionSearcher searcher_;
};

} // namespace enn::distribution
