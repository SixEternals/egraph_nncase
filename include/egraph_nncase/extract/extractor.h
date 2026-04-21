#pragma once

#include <limits>
#include <string>
#include <unordered_map>

#include "egraph_nncase/cost/cost_model.h"
#include "egraph_nncase/egraph/egraph_engine.h"

namespace enn::extract {

enum class ExtractStrategy {
    LegacyDfs,
    GlobalMemoized
};

struct ExtractionOptions {
    ExtractStrategy strategy = ExtractStrategy::GlobalMemoized;
    bool emit_plan = true;
    bool enforce_global_acyclic = true;
};

struct ExtractionResult {
    bool success = false;
    double cost = std::numeric_limits<double>::infinity();
    std::unordered_map<int, int> selected_node_index;
    std::string plan;
    ExtractStrategy strategy = ExtractStrategy::GlobalMemoized;
    cost::CostBreakdown cost_breakdown;
    std::string error_message;
};

class Extractor {
public:
    ExtractionResult ExtractBest(const egraph::EGraphEngine& egraph,
                                const cost::CostModel& cost_model,
                                const ExtractionOptions& options = {}) const;
    ExtractionResult ExtractBestLegacy(const egraph::EGraphEngine& egraph,
                                       const cost::CostModel& cost_model,
                                       bool emit_plan = true) const;
    std::string Explain(const egraph::EGraphEngine& egraph, const ExtractionResult& result) const;
};

} // namespace enn::extract
