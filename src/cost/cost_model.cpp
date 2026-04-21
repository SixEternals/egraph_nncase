#include "egraph_nncase/cost/cost_model.h"

namespace enn::cost {

CostBreakdown CostModel::EvaluateNode(const egraph::ENode& node) const {
    CostBreakdown score;
    switch (node.op) {
    case OpKind::Input:
        score.compute = 0.0;
        score.memory = 0.0;
        break;
    case OpKind::MatMul:
        score.compute = (node.layout == LayoutKind::Blocked) ? 6.0 : 11.0;
        score.memory = (node.layout == LayoutKind::Blocked) ? 2.0 : 4.5;
        break;
    case OpKind::Exp:
        score.compute = 2.5;
        score.memory = 1.0;
        break;
    case OpKind::Add:
        score.compute = 1.0;
        score.memory = 0.5;
        break;
    case OpKind::Transpose:
        score.compute = 1.0;
        score.memory = 2.5;
        break;
    case OpKind::Reshape:
        score.compute = 0.2;
        score.memory = 0.2;
        break;
    case OpKind::Shard:
    case OpKind::Reshard:
        score.compute = 0.8;
        score.memory = 1.5;
        score.communication = 2.0;
        break;
    case OpKind::Pack:
    case OpKind::Unpack:
        score.compute = 0.4;
        score.memory = 1.2;
        score.communication = 0.6;
        break;
    }

    if (node.sbp == SbpKind::Broadcast) {
        score.communication += 1.0;
    } else if (node.sbp == SbpKind::Partial) {
        score.communication += 2.0;
    }

    if (node.tile_m > 0) {
        const double tile_bonus = (node.tile_m == 16 && node.tile_n == 16) ? -0.6 : 0.2;
        score.compute += tile_bonus;
    }

    if (node.op == OpKind::Reshard) {
        score.communication += 2.5;
    }
    if (node.domain == egraph::EquivalenceDomain::Distribution) {
        score.communication += 0.8;
    }

    score.total = score.compute * weights_.compute + score.memory * weights_.memory +
                  score.communication * weights_.communication;
    return score;
}

double CostModel::NodeCost(const egraph::ENode& node) const {
    return EvaluateNode(node).total;
}

} // namespace enn::cost
