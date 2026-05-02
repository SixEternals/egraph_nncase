#include "egraph_nncase/rewrite/rewrite_engine.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "egraph_nncase/ir/shape_inference.h"

namespace enn::rewrite {

namespace {

std::string ToString(const RewritePhaseKind phase) {
    switch (phase) {
    case RewritePhaseKind::Semantic:
        return "semantic";
    case RewritePhaseKind::Layout:
        return "layout";
    case RewritePhaseKind::Distribution:
        return "distribution";
    }
    return "unknown-phase";
}

const egraph::ENode* PickSemanticNode(const egraph::EClass& eclass) {
    for (const auto& node : eclass.nodes) {
        if (!node.output_tensor.shape.empty() || node.output_tensor.dtype != DTypeKind::Unknown) {
            return &node;
        }
    }
    if (!eclass.nodes.empty()) {
        return &eclass.nodes.front();
    }
    return nullptr;
}

ir::LogicalTensor InferTensorOrUnknown(const OpKind op,
                                       std::vector<ir::LogicalTensor> input_tensors,
                                       std::vector<std::int64_t> target_shape = {},
                                       const int shard_axis = -1,
                                       const int shard_parts = 0) {
    ir::ShapeInferenceRequest request;
    request.op = op;
    request.input_tensors = std::move(input_tensors);
    request.target_shape = std::move(target_shape);
    request.shard_axis = shard_axis;
    request.shard_parts = shard_parts;
    const auto inferred = ir::InferOutputTensor(request);
    return inferred.success ? inferred.output : ir::LogicalTensor{};
}

bool BudgetReached(const egraph::EGraphEngine& egraph, const SaturationOptions& options, std::string* reason) {
    if (egraph.enode_count() >= options.max_enodes) {
        if (reason != nullptr) {
            *reason = "enode budget reached (" + std::to_string(egraph.enode_count()) + "/" +
                      std::to_string(options.max_enodes) + ")";
        }
        return true;
    }
    if (egraph.eclass_count() >= options.max_eclasses) {
        if (reason != nullptr) {
            *reason = "eclass budget reached (" + std::to_string(egraph.eclass_count()) + "/" +
                      std::to_string(options.max_eclasses) + ")";
        }
        return true;
    }
    return false;
}

void MergeStats(RewriteStats* dst, const RewriteStats& src) {
    dst->iterations += src.iterations;
    dst->merges += src.merges;
    dst->alternatives_added += src.alternatives_added;
}

} // namespace

const std::vector<RewriteRuleSpec>& RewriteEngine::RegisteredRules() const {
    static const std::vector<RewriteRuleSpec> kRules = {
        {"transpose-cancel", RewritePhaseKind::Semantic, 10},
        {"autovectorize-pack-blocked", RewritePhaseKind::Layout, 20},
        {"fold-nop-pack", RewritePhaseKind::Layout, 30},
    };
    return kRules;
}

RewriteStats RewriteEngine::RunPhaseSemantic(egraph::EGraphEngine& egraph, const int max_iters) const {
    return RunPhase1TransposeRules(egraph, max_iters);
}

RewriteStats RewriteEngine::RunPhaseLayout(egraph::EGraphEngine& egraph, const int max_iters) const {
    RewriteStats stats;
    for (int iter = 0; iter < max_iters; ++iter) {
        MergeStats(&stats, RunAutoVectorize(egraph));
        MergeStats(&stats, RunFoldNopPack(egraph, 1));
        ++stats.iterations;
    }
    return stats;
}

RewriteStats RewriteEngine::RunPhaseDistribution(egraph::EGraphEngine& egraph, const int max_iters) const {
    RewriteStats stats;
    stats.iterations = std::max(0, max_iters);
    // Distribution phase rules are reserved for future distribution-specific rewrites.
    (void)egraph;
    return stats;
}

SaturationResult RewriteEngine::RunPhasedSaturation(egraph::EGraphEngine& egraph, const SaturationOptions& options) const {
    SaturationResult result;
    auto run_phase = [&](const RewritePhaseKind phase,
                         const int max_iters,
                         const std::function<RewriteStats(int)>& runner) -> bool {
        RewriteStats cumulative;
        for (int iter = 0; iter < max_iters; ++iter) {
            std::string reason;
            if (options.stop_on_budget && BudgetReached(egraph, options, &reason)) {
                result.reached_budget = true;
                result.stop_reason = "phase=" + ToString(phase) + ", iter=" + std::to_string(iter) + ", " + reason;
                break;
            }
            const RewriteStats one_iter = runner(1);
            MergeStats(&cumulative, one_iter);
            result.growth_trace.push_back(
                "phase=" + ToString(phase) + ",iter=" + std::to_string(iter + 1) + ",eclasses=" +
                std::to_string(egraph.eclass_count()) + ",enodes=" + std::to_string(egraph.enode_count()));
            if (one_iter.merges == 0 && one_iter.alternatives_added == 0) {
                break;
            }
        }
        result.phase_stats.push_back(PhaseRewriteStats{phase, cumulative});
        return !result.reached_budget;
    };

    if (!run_phase(RewritePhaseKind::Semantic,
                   std::max(0, options.semantic_max_iters),
                   [&](const int one_iter) { return RunPhaseSemantic(egraph, one_iter); })) {
        return result;
    }
    if (!run_phase(RewritePhaseKind::Layout,
                   std::max(0, options.layout_max_iters),
                   [&](const int one_iter) { return RunPhaseLayout(egraph, one_iter); })) {
        return result;
    }
    (void)run_phase(RewritePhaseKind::Distribution,
                    std::max(0, options.distribution_max_iters),
                    [&](const int one_iter) { return RunPhaseDistribution(egraph, one_iter); });
    return result;
}

// 做 transpose(transpose(x)) => x
RewriteStats RewriteEngine::RunPhase1TransposeRules(egraph::EGraphEngine& egraph, int max_iters) const
{
    RewriteStats stats;
    for (int iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        const std::vector<int> class_ids = egraph.RootClassIds();
        for (const int class_id : class_ids) {
            const auto class_snapshot = egraph.GetClassById(class_id).nodes;
            for (const auto& node : class_snapshot) {
                if (node.op != OpKind::Transpose || node.children.size() != 1) {
                    continue;
                }
                const int child_class_id = egraph.Find(node.children[0]);
                if (child_class_id < 0) {
                    continue;
                }
                const auto& child_class = egraph.GetClassById(child_class_id);
                for (const auto& child_node : child_class.nodes) {
                    if (child_node.op == OpKind::Transpose && child_node.children.size() == 1) {
                        const auto merge = egraph.MergeEx(class_id, child_node.children[0]);
                        if (merge.changed) {
                            changed = true;
                            ++stats.merges;
                        }
                    }
                }
            }
        }
        egraph.Rebuild();
        ++stats.iterations;
        if (!changed) {
            break;
        }
    }
    return stats;
}

RewriteStats RewriteEngine::RunAutoVectorize(egraph::EGraphEngine& egraph) const
{
    RewriteStats stats;
    const std::vector<int> class_ids = egraph.RootClassIds();
    for (const int class_id : class_ids) {
        const auto class_snapshot = egraph.GetClassById(class_id).nodes;
        bool already_has_blocked_matmul = false;
        for (const auto& node : class_snapshot) {
            if (node.op == OpKind::MatMul && node.layout == LayoutKind::Blocked) {
                already_has_blocked_matmul = true;
                break;
            }
        }
        if (already_has_blocked_matmul) {
            continue;
        }

        for (const auto& node : class_snapshot) {
            if (node.op != OpKind::MatMul || node.children.size() != 2) {
                continue;
            }

            const int lhs_root = egraph.Find(node.children[0]);
            const int rhs_root = egraph.Find(node.children[1]);
            if (lhs_root < 0 || rhs_root < 0) {
                continue;
            }
            const auto* lhs_semantic = PickSemanticNode(egraph.GetClassById(lhs_root));
            const auto* rhs_semantic = PickSemanticNode(egraph.GetClassById(rhs_root));
            if (lhs_semantic == nullptr || rhs_semantic == nullptr) {
                continue;
            }

            egraph::ENode pack_lhs;
            pack_lhs.op = OpKind::Pack;
            pack_lhs.children = { node.children[0] };
            pack_lhs.label = node.label.empty() ? "pack_lhs" : node.label + ".pack_lhs";
            pack_lhs.domain = egraph::EquivalenceDomain::Layout;
            pack_lhs.output_tensor = InferTensorOrUnknown(OpKind::Pack, {lhs_semantic->output_tensor});
            pack_lhs.layout = LayoutKind::Blocked;
            pack_lhs.sbp = lhs_semantic->sbp;

            egraph::ENode pack_rhs;
            pack_rhs.op = OpKind::Pack;
            pack_rhs.children = { node.children[1] };
            pack_rhs.label = node.label.empty() ? "pack_rhs" : node.label + ".pack_rhs";
            pack_rhs.domain = egraph::EquivalenceDomain::Layout;
            pack_rhs.output_tensor = InferTensorOrUnknown(OpKind::Pack, {rhs_semantic->output_tensor});
            pack_rhs.layout = LayoutKind::Blocked;
            pack_rhs.sbp = rhs_semantic->sbp;

            const int lhs_class = egraph.AddENode(pack_lhs);
            const int rhs_class = egraph.AddENode(pack_rhs);

            egraph::ENode blocked_matmul;
            blocked_matmul.op = OpKind::MatMul;
            blocked_matmul.children = { lhs_class, rhs_class };
            blocked_matmul.label = node.label.empty() ? "blocked_matmul" : node.label + ".blocked";
            blocked_matmul.domain = egraph::EquivalenceDomain::Layout;
            blocked_matmul.layout = LayoutKind::Blocked;
            blocked_matmul.sbp = node.sbp;
            blocked_matmul.tile_m = node.tile_m;
            blocked_matmul.tile_n = node.tile_n;
            blocked_matmul.tile_k = node.tile_k;
            blocked_matmul.output_tensor =
                (!node.output_tensor.shape.empty() || node.output_tensor.dtype != DTypeKind::Unknown)
                    ? node.output_tensor
                    : InferTensorOrUnknown(OpKind::MatMul, {pack_lhs.output_tensor, pack_rhs.output_tensor});
            const int blocked_class = egraph.AddENode(blocked_matmul);

            egraph::ENode unpack;
            unpack.op = OpKind::Unpack;
            unpack.children = { blocked_class };
            unpack.label = node.label.empty() ? "unpack_blocked" : node.label + ".unpack";
            unpack.domain = egraph::EquivalenceDomain::Layout;
            unpack.output_tensor = InferTensorOrUnknown(OpKind::Unpack, {blocked_matmul.output_tensor});
            unpack.layout = LayoutKind::Flat;
            unpack.sbp = blocked_matmul.sbp;
            const int unpack_class = egraph.AddENode(unpack);

            stats.alternatives_added += 4;
            const auto merge = egraph.MergeEx(class_id, unpack_class);
            if (merge.changed) {
                ++stats.merges;
            }
            break;
        }
    }
    egraph.Rebuild();
    return stats;
}

RewriteStats RewriteEngine::RunFoldNopPack(egraph::EGraphEngine& egraph, int max_iters) const
{
    RewriteStats stats;
    for (int iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        const std::vector<int> class_ids = egraph.RootClassIds();
        for (const int class_id : class_ids) {
            const auto class_snapshot = egraph.GetClassById(class_id).nodes;
            for (const auto& node : class_snapshot) {
                if (node.children.size() != 1) {
                    continue;
                }
                const int child_class_id = egraph.Find(node.children[0]);
                if (child_class_id < 0) {
                    continue;
                }
                const auto& child_class = egraph.GetClassById(child_class_id);

                if (node.op == OpKind::Unpack) {
                    for (const auto& child_node : child_class.nodes) {
                        if (child_node.op == OpKind::Pack && child_node.children.size() == 1) {
                            const auto merge = egraph.MergeEx(class_id, child_node.children[0]);
                            if (merge.changed) {
                                changed = true;
                                ++stats.merges;
                            }
                        }
                    }
                } else if (node.op == OpKind::Pack) {
                    for (const auto& child_node : child_class.nodes) {
                        if (child_node.op == OpKind::Unpack && child_node.children.size() == 1) {
                            const auto merge = egraph.MergeEx(class_id, child_node.children[0]);
                            if (merge.changed) {
                                changed = true;
                                ++stats.merges;
                            }
                        }
                    }
                }
            }
        }
        egraph.Rebuild();
        ++stats.iterations;
        if (!changed) {
            break;
        }
    }
    return stats;
}

} // namespace enn::rewrite
