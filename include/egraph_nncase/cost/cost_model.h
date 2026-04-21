#pragma once

#include "egraph_nncase/egraph/egraph_engine.h"

namespace enn::cost {

struct CostBreakdown {
    double total = 0.0;
    double compute = 0.0;
    double memory = 0.0;
    double communication = 0.0;
};

struct CostWeights {
    double compute = 1.0;
    double memory = 1.0;
    double communication = 1.0;
};

class CostModel {
public:
    explicit CostModel(CostWeights weights = {}) : weights_(weights) {}

    CostBreakdown EvaluateNode(const egraph::ENode& node) const;
    double NodeCost(const egraph::ENode& node) const;
    void SetWeights(CostWeights weights) { weights_ = weights; }
    const CostWeights& weights() const { return weights_; }

private:
    CostWeights weights_;
};

} // namespace enn::cost
