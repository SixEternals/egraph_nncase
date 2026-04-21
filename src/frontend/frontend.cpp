#include "egraph_nncase/frontend/frontend.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace enn::frontend {

namespace {

    int64_t CeilDiv(const int64_t value, const int64_t divisor)
    {
        return (value + divisor - 1) / divisor;
    }

    ir::LogicalTensor MakeTensor(std::vector<std::int64_t> shape, const DTypeKind dtype = DTypeKind::Float32)
    {
        ir::LogicalTensor tensor;
        tensor.shape = std::move(shape);
        tensor.dtype = dtype;
        return tensor;
    }

    bool IsKnownShape(const ir::LogicalTensor& tensor)
    {
        return !tensor.shape.empty();
    }

    std::vector<ir::LogicalTensor> GatherInputTensors(const ir::LogicalGraph& graph, const std::vector<int>& inputs)
    {
        std::vector<ir::LogicalTensor> tensors;
        tensors.reserve(inputs.size());
        for (const int input_id : inputs) {
            if (graph.IsValidNodeId(input_id)) {
                tensors.push_back(graph.node(input_id).output_tensor);
            } else {
                tensors.push_back({});
            }
        }
        return tensors;
    }

    ir::LogicalTensor InferOutputTensor(const OpKind op,
        const std::vector<ir::LogicalTensor>& input_tensors,
        const std::vector<std::int64_t>& target_shape,
        const int shard_axis,
        const int shard_parts)
    {
        ir::LogicalTensor output;
        if (input_tensors.empty()) {
            return output;
        }

        switch (op) {
        case OpKind::Input:
            return output;
        case OpKind::MatMul:
            if (input_tensors.size() == 2 && IsKnownShape(input_tensors[0]) && IsKnownShape(input_tensors[1]) && input_tensors[0].shape.size() == 2 && input_tensors[1].shape.size() == 2) {
                output.shape = { input_tensors[0].shape[0], input_tensors[1].shape[1] };
            }
            if (input_tensors.size() == 2 && input_tensors[0].dtype == input_tensors[1].dtype) {
                output.dtype = input_tensors[0].dtype;
            }
            return output;
        case OpKind::Add:
            if (input_tensors.size() == 2 && IsKnownShape(input_tensors[0]) && input_tensors[0].shape == input_tensors[1].shape) {
                output.shape = input_tensors[0].shape;
            }
            if (input_tensors.size() == 2 && input_tensors[0].dtype == input_tensors[1].dtype) {
                output.dtype = input_tensors[0].dtype;
            }
            return output;
        case OpKind::Exp:
        case OpKind::Pack:
        case OpKind::Unpack:
        case OpKind::Reshard:
            return input_tensors[0];
        case OpKind::Transpose:
            output.dtype = input_tensors[0].dtype;
            if (IsKnownShape(input_tensors[0]) && input_tensors[0].shape.size() == 2) {
                output.shape = { input_tensors[0].shape[1], input_tensors[0].shape[0] };
            }
            return output;
        case OpKind::Reshape:
            output.dtype = input_tensors[0].dtype;
            output.shape = target_shape;
            return output;
        case OpKind::Shard:
            output = input_tensors[0];
            if (IsKnownShape(output) && shard_axis >= 0 && shard_axis < static_cast<int>(output.shape.size()) && shard_parts > 0) {
                output.shape[static_cast<std::size_t>(shard_axis)] = CeilDiv(output.shape[static_cast<std::size_t>(shard_axis)], shard_parts);
            }
            return output;
        }
        return output;
    }

    int AddInputWithTensor(ir::LogicalGraph& graph,
        std::string name,
        const ir::LogicalTensor& output_tensor,
        const LayoutKind layout = LayoutKind::Flat,
        const SbpKind sbp = SbpKind::None)
    {
        ir::AddNodeRequest req;
        req.op = OpKind::Input;
        req.name = std::move(name);
        req.output_tensor = output_tensor;
        req.layout = layout;
        req.sbp = sbp;
        const ir::AddNodeResult added = graph.AddNodeEx(std::move(req));
        return added.node_id;
    }

    int AddNodeWithAttrs(ir::LogicalGraph& graph,
        const OpKind op,
        std::vector<int> inputs,
        std::string name,
        const LayoutKind layout = LayoutKind::Flat,
        const SbpKind sbp = SbpKind::None,
        const std::optional<ir::LogicalTensor>& output_tensor = std::nullopt,
        std::vector<std::int64_t> target_shape = {},
        const int shard_axis = -1,
        const int shard_parts = 0,
        const LayoutKind reshard_from_layout = LayoutKind::Any,
        const LayoutKind reshard_to_layout = LayoutKind::Any)
    {
        ir::AddNodeRequest req;
        req.op = op;
        req.inputs = std::move(inputs);
        req.name = std::move(name);
        req.input_tensors = GatherInputTensors(graph, req.inputs);
        req.target_shape = std::move(target_shape);
        req.shard_axis = shard_axis;
        req.shard_parts = shard_parts;
        req.reshard_from_layout = reshard_from_layout;
        req.reshard_to_layout = reshard_to_layout;
        req.output_tensor = output_tensor.value_or(
            InferOutputTensor(op, req.input_tensors, req.target_shape, req.shard_axis, req.shard_parts));
        req.layout = layout;
        req.sbp = sbp;
        const ir::AddNodeResult added = graph.AddNodeEx(std::move(req));
        return added.node_id;
    }

} // namespace

ir::LogicalGraph Frontend::BuildAttentionLikeSeedGraph() const
{
    ir::LogicalGraph graph;
    const int q = AddInputWithTensor(graph, "Q", MakeTensor({ 128, 64 }));
    const int k = AddInputWithTensor(graph, "K", MakeTensor({ 64, 128 }));
    const int v = AddInputWithTensor(graph, "V", MakeTensor({ 128, 64 }));
    const int score = AddNodeWithAttrs(graph, OpKind::MatMul, { q, k }, "Score");
    const int softmax_like = AddNodeWithAttrs(graph, OpKind::Exp, { score }, "SoftmaxLike");
    const int out = AddNodeWithAttrs(graph, OpKind::MatMul, { softmax_like, v }, "Output");
    graph.set_root(out);
    return graph;
}

ir::LogicalGraph Frontend::BuildTransposeStressGraph() const
{
    ir::LogicalGraph graph;
    const int x = AddInputWithTensor(graph, "X", MakeTensor({ 64, 32 }));
    const int t0 = AddNodeWithAttrs(graph, OpKind::Transpose, { x }, "T0");
    const int t1 = AddNodeWithAttrs(graph, OpKind::Transpose, { t0 }, "T1");
    graph.set_root(t1);
    return graph;
}

ir::LogicalGraph Frontend::BuildBinaryUnaryTransposeGraph() const
{
    ir::LogicalGraph graph;
    const int x = AddInputWithTensor(graph, "X", MakeTensor({ 64, 32 }));
    const int y = AddInputWithTensor(graph, "Y", MakeTensor({ 32, 64 }));
    const int tx = AddNodeWithAttrs(graph, OpKind::Transpose, { x }, "T0");
    const int ex = AddNodeWithAttrs(graph, OpKind::Exp, { tx }, "Exp0");
    const int sum = AddNodeWithAttrs(graph, OpKind::Add, { ex, y }, "Add0");
    const int tsum = AddNodeWithAttrs(graph, OpKind::Transpose, { sum }, "T1");
    const int out = AddNodeWithAttrs(graph, OpKind::Exp, { tsum }, "Exp1");
    graph.set_root(out);
    return graph;
}

ir::LogicalGraph Frontend::BuildLayoutConflictGraph() const
{
    ir::LogicalGraph graph;
    const int q = AddInputWithTensor(graph, "Q", MakeTensor({ 128, 64 }));
    const int k = AddInputWithTensor(graph, "K", MakeTensor({ 64, 128 }));
    const int v = AddInputWithTensor(graph, "V", MakeTensor({ 128, 64 }));

    const int score_flat = AddNodeWithAttrs(graph, OpKind::MatMul, { q, k }, "ScoreFlat", LayoutKind::Flat);
    const int pack_score = AddNodeWithAttrs(graph, OpKind::Pack, { score_flat }, "PackScore", LayoutKind::Blocked);
    const int pack_v = AddNodeWithAttrs(graph, OpKind::Pack, { v }, "PackV", LayoutKind::Blocked);
    const int blocked_mix = AddNodeWithAttrs(graph, OpKind::MatMul, { pack_score, pack_v }, "BlockedMix", LayoutKind::Blocked);
    const int blocked_to_flat = AddNodeWithAttrs(graph, OpKind::Unpack, { blocked_mix }, "UnpackMix", LayoutKind::Flat);

    const int residual = AddNodeWithAttrs(graph, OpKind::Add, { score_flat, blocked_to_flat }, "ResidualMix", LayoutKind::Flat);
    graph.set_root(residual);
    return graph;
}

ir::LogicalGraph Frontend::BuildAttentionLikeLayoutConflictGraph() const
{
    ir::LogicalGraph graph;
    const int q = AddInputWithTensor(graph, "Q", MakeTensor({ 128, 64 }));
    const int k = AddInputWithTensor(graph, "K", MakeTensor({ 64, 128 }));
    const int v = AddInputWithTensor(graph, "V", MakeTensor({ 128, 64 }));

    const int score_flat = AddNodeWithAttrs(graph, OpKind::MatMul, { q, k }, "ScoreFlat", LayoutKind::Flat);
    const int pack_q = AddNodeWithAttrs(graph, OpKind::Pack, { q }, "PackQ", LayoutKind::Blocked);
    const int pack_k = AddNodeWithAttrs(graph, OpKind::Pack, { k }, "PackK", LayoutKind::Blocked);
    const int score_blocked = AddNodeWithAttrs(graph, OpKind::MatMul, { pack_q, pack_k }, "ScoreBlocked", LayoutKind::Blocked);
    const int score_blocked_flat = AddNodeWithAttrs(graph, OpKind::Unpack, { score_blocked }, "ScoreBlockedToFlat", LayoutKind::Flat);

    const int score_merge = AddNodeWithAttrs(graph, OpKind::Add, { score_flat, score_blocked_flat }, "ScoreMerge", LayoutKind::Flat);
    const int softmax_like = AddNodeWithAttrs(graph, OpKind::Exp, { score_merge }, "SoftmaxLike", LayoutKind::Flat);

    const int out_flat = AddNodeWithAttrs(graph, OpKind::MatMul, { softmax_like, v }, "OutputFlat", LayoutKind::Flat);
    const int pack_softmax = AddNodeWithAttrs(graph, OpKind::Pack, { softmax_like }, "PackSoftmax", LayoutKind::Blocked);
    const int pack_v = AddNodeWithAttrs(graph, OpKind::Pack, { v }, "PackV", LayoutKind::Blocked);
    const int out_blocked = AddNodeWithAttrs(graph, OpKind::MatMul, { pack_softmax, pack_v }, "OutputBlocked", LayoutKind::Blocked);
    const int out_blocked_flat = AddNodeWithAttrs(graph, OpKind::Unpack, { out_blocked }, "OutputBlockedToFlat", LayoutKind::Flat);

    const int out = AddNodeWithAttrs(graph, OpKind::Add, { out_flat, out_blocked_flat }, "OutputMerge", LayoutKind::Flat);
    graph.set_root(out);
    return graph;
}

ir::LogicalGraph Frontend::BuildCase(const FrontendCaseKind kind) const
{
    switch (kind) {
    case FrontendCaseKind::AttentionLikeSeed:
        return BuildAttentionLikeSeedGraph();
    case FrontendCaseKind::TransposeStress:
        return BuildTransposeStressGraph();
    case FrontendCaseKind::BinaryUnaryTranspose:
        return BuildBinaryUnaryTransposeGraph();
    case FrontendCaseKind::LayoutConflict:
        return BuildLayoutConflictGraph();
    case FrontendCaseKind::AttentionLikeLayoutConflict:
        return BuildAttentionLikeLayoutConflictGraph();
    }
    return BuildAttentionLikeSeedGraph();
}

std::vector<FrontendCaseEntry> Frontend::ListCases() const
{
    return {
        { FrontendCaseKind::AttentionLikeSeed, "attention-like-seed" },
        { FrontendCaseKind::TransposeStress, "transpose-stress" },
        { FrontendCaseKind::BinaryUnaryTranspose, "binary-unary-transpose" },
        { FrontendCaseKind::LayoutConflict, "layout-conflict" },
        { FrontendCaseKind::AttentionLikeLayoutConflict, "attention-like-layout-conflict" },
    };
}

} // namespace enn::frontend
