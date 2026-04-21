#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "egraph_nncase/egraph/egraph_engine.h"

namespace enn::rewrite {

enum class RewritePhaseKind {
    Semantic,
    Layout,
    Distribution
};

struct SaturationOptions {
    int semantic_max_iters = 6;
    int layout_max_iters = 4;
    int distribution_max_iters = 2;
    std::size_t max_enodes = 10000;
    std::size_t max_eclasses = 10000;
    bool stop_on_budget = true;
};

struct RewriteStats {
    int iterations = 0;
    int merges = 0;
    int alternatives_added = 0;
};

struct PhaseRewriteStats {
    RewritePhaseKind phase = RewritePhaseKind::Semantic;
    RewriteStats stats;
};

struct SaturationResult {
    bool reached_budget = false;
    std::string stop_reason;
    std::vector<PhaseRewriteStats> phase_stats;
    std::vector<std::string> growth_trace;
};

struct RewriteRuleSpec {
    std::string name;
    RewritePhaseKind phase = RewritePhaseKind::Semantic;
    int priority = 0;
};

class RewriteEngine {
public:
    const std::vector<RewriteRuleSpec>& RegisteredRules() const;
    SaturationResult RunPhasedSaturation(egraph::EGraphEngine& egraph, const SaturationOptions& options = {}) const;
    RewriteStats RunPhaseSemantic(egraph::EGraphEngine& egraph, int max_iters = 6) const;
    RewriteStats RunPhaseLayout(egraph::EGraphEngine& egraph, int max_iters = 4) const;
    RewriteStats RunPhaseDistribution(egraph::EGraphEngine& egraph, int max_iters = 2) const;

    RewriteStats RunPhase1TransposeRules(egraph::EGraphEngine& egraph, int max_iters = 6) const;
    RewriteStats RunAutoVectorize(egraph::EGraphEngine& egraph) const;
    RewriteStats RunFoldNopPack(egraph::EGraphEngine& egraph, int max_iters = 4) const;
};

} // namespace enn::rewrite
