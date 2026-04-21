#include "egraph_nncase/ir/logical_ir.h"

#include <sstream>
#include <utility>

namespace enn::ir {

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
    node.reshard_from_layout = request.reshard_from_layout;
    node.reshard_to_layout = request.reshard_to_layout;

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
