#include "egraph_nncase/ir/logical_ir.h"

#include <sstream>
#include <utility>

#include "egraph_nncase/ir/shape_inference.h"

namespace enn::ir {

namespace {

std::vector<LogicalTensor> GatherProducerTensors(const LogicalGraph& graph, const std::vector<int>& inputs) {
    std::vector<LogicalTensor> tensors;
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

void FillMissingOutputTensor(AddNodeRequest* request) {
    if (request == nullptr || request->op == OpKind::Input || request->input_tensors.empty()) {
        return;
    }

    ShapeInferenceRequest inference_request;
    inference_request.op = request->op;
    inference_request.input_tensors = request->input_tensors;
    inference_request.target_shape = request->target_shape;
    inference_request.shard_axis = request->shard_axis;
    inference_request.shard_parts = request->shard_parts;
    inference_request.shard_id = request->shard_id;
    inference_request.pack_axis = request->pack_axis;
    inference_request.pack_parts = request->pack_parts;
    inference_request.unpack_axis = request->unpack_axis;
    inference_request.unpack_parts = request->unpack_parts;
    inference_request.unpack_index = request->unpack_index;

    const auto inferred = InferOutputTensor(inference_request);
    if (!inferred.success) {
        return;
    }
    if (request->output_tensor.shape.empty() && !inferred.output.shape.empty()) {
        request->output_tensor.shape = inferred.output.shape;
    }
    if (request->output_tensor.dtype == DTypeKind::Unknown && inferred.output.dtype != DTypeKind::Unknown) {
        request->output_tensor.dtype = inferred.output.dtype;
    }
}

} // namespace

int LogicalNodeStorage::Add(LogicalNode node) {
    nodes_.push_back(std::move(node));
    return static_cast<int>(nodes_.size() - 1);
}

void LogicalNodeStorage::Reserve(const std::size_t count) {
    nodes_.reserve(count);
}

void LogicalNodeStorage::Clear() {
    nodes_.clear();
}

int LogicalGraph::AddInput(std::string name) {
    AddNodeRequest request;
    request.op = OpKind::Input;
    request.name = std::move(name);
    const AddNodeResult result = AddNodeEx(std::move(request));
    return result.node_id;
}

int LogicalGraph::AddNode(OpKind op, std::vector<int> inputs, std::string name) {
    AddNodeRequest request;
    request.op = op;
    request.inputs = std::move(inputs);
    request.name = std::move(name);
    const AddNodeResult result = AddNodeEx(std::move(request));
    return result.node_id;
}

AddNodeResult LogicalGraph::AddNodeEx(AddNodeRequest request, const AddNodeOptions& options) {
    AddNodeResult result;
    if (options.validation == NodeValidationMode::Strict && !ValidateInputIds(request.inputs)) {
        result.error_message = "invalid input node id";
        return result;
    }
    if (!request.input_tensors.empty() && request.input_tensors.size() != request.inputs.size()) {
        result.error_message = "input_tensors size must match inputs size";
        return result;
    }
    if (request.input_tensors.empty() && !request.inputs.empty()) {
        request.input_tensors = GatherProducerTensors(*this, request.inputs);
    }
    if (request.output_tensor.shape.empty() || request.output_tensor.dtype == DTypeKind::Unknown) {
        FillMissingOutputTensor(&request);
    }

    LogicalNode node;
    node.op = request.op;
    node.inputs = std::move(request.inputs);
    node.name = std::move(request.name);
    node.input_tensors = std::move(request.input_tensors);
    node.output_tensor = std::move(request.output_tensor);
    node.layout = request.layout;
    node.sbp = request.sbp;
    node.tile_m = request.tile_m;
    node.tile_n = request.tile_n;
    node.tile_k = request.tile_k;
    node.target_shape = std::move(request.target_shape);
    node.shard_axis = request.shard_axis;
    node.shard_parts = request.shard_parts;
    node.shard_id = request.shard_id;
    node.pack_axis = request.pack_axis;
    node.pack_parts = request.pack_parts;
    node.unpack_axis = request.unpack_axis;
    node.unpack_parts = request.unpack_parts;
    node.unpack_index = request.unpack_index;
    node.reshard_from_layout = request.reshard_from_layout;
    node.reshard_to_layout = request.reshard_to_layout;
    node.block_rows = request.block_rows;
    node.block_cols = request.block_cols;
    node.tuple_index = request.tuple_index;

    const int id = storage_.Add(std::move(node));
    if (options.set_as_root || (options.set_first_node_as_root && root_ < 0)) {
        root_ = id;
    }
    result.success = true;
    result.node_id = id;
    return result;
}

void LogicalGraph::Clear() {
    storage_.Clear();
    root_ = -1;
}

bool LogicalGraph::SetRootChecked(const int id) {
    if (!IsValidNodeId(id)) {
        return false;
    }
    root_ = id;
    return true;
}

bool LogicalGraph::IsValidNodeId(const int id) const {
    return id >= 0 && static_cast<std::size_t>(id) < storage_.size();
}

bool LogicalGraph::ValidateInputIds(const std::vector<int>& inputs) const {
    for (const int input_id : inputs) {
        if (!IsValidNodeId(input_id)) {
            return false;
        }
    }
    return true;
}

std::string LogicalGraph::DebugString() const {
    std::ostringstream os;
    os << "LogicalGraph(nodes=" << storage_.size() << ", root=" << root_ << ")";
    return os.str();
}

} // namespace enn::ir
