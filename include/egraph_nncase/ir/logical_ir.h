#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "egraph_nncase/common/types.h"

namespace enn::ir {

struct LogicalTensor {
    std::vector<std::int64_t> shape;
    DTypeKind dtype = DTypeKind::Unknown;
};

struct LogicalNode {
    OpKind op = OpKind::Input;
    std::vector<int> inputs;
    std::string name;
    std::vector<LogicalTensor> input_tensors;
    LogicalTensor output_tensor;
    LayoutKind layout = LayoutKind::Flat;
    SbpKind sbp = SbpKind::None;
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;

    // Transform-op specific attributes.
    std::vector<std::int64_t> target_shape;
    int shard_axis = -1;
    int shard_parts = 0;
    int shard_id = -1;
    int pack_axis = -1;
    int pack_parts = 0;
    int unpack_axis = -1;
    int unpack_parts = 0;
    int unpack_index = 0;
    LayoutKind reshard_from_layout = LayoutKind::Any;
    LayoutKind reshard_to_layout = LayoutKind::Any;
    int block_rows = 0;
    int block_cols = 0;
    int tuple_index = 0;
};

class LogicalNodeStorage {
public:
    int Add(LogicalNode node);
    void Reserve(std::size_t count);
    std::size_t size() const { return nodes_.size(); }
    const LogicalNode& At(int id) const { return nodes_.at(static_cast<std::size_t>(id)); }
    LogicalNode& MutableAt(int id) { return nodes_.at(static_cast<std::size_t>(id)); }
    const std::vector<LogicalNode>& All() const { return nodes_; }
    void Clear();

private:
    std::vector<LogicalNode> nodes_;
};

enum class NodeValidationMode {
    Strict,
    AllowUnresolvedInputs
};

struct AddNodeRequest {
    OpKind op = OpKind::Input;
    std::vector<int> inputs;
    std::string name;
    std::vector<LogicalTensor> input_tensors;
    LogicalTensor output_tensor;
    LayoutKind layout = LayoutKind::Flat;
    SbpKind sbp = SbpKind::None;
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;
    std::vector<std::int64_t> target_shape;
    int shard_axis = -1;
    int shard_parts = 0;
    int shard_id = -1;
    int pack_axis = -1;
    int pack_parts = 0;
    int unpack_axis = -1;
    int unpack_parts = 0;
    int unpack_index = 0;
    LayoutKind reshard_from_layout = LayoutKind::Any;
    LayoutKind reshard_to_layout = LayoutKind::Any;
    int block_rows = 0;
    int block_cols = 0;
    int tuple_index = 0;
};

struct AddNodeOptions {
    NodeValidationMode validation = NodeValidationMode::Strict;
    bool set_as_root = false;
    bool set_first_node_as_root = true;
};

struct AddNodeResult {
    bool success = false;
    int node_id = -1;
    std::string error_message;
};

class LogicalGraph {
public:
    int AddInput(std::string name);
    int AddNode(OpKind op, std::vector<int> inputs = {}, std::string name = "");
    AddNodeResult AddNodeEx(AddNodeRequest request, const AddNodeOptions& options = {});

    void ReserveNodes(std::size_t count) { storage_.Reserve(count); }
    void Clear();

    std::size_t size() const { return storage_.size(); }
    int root() const { return root_; }
    void set_root(int id) { root_ = id; }
    bool SetRootChecked(int id);
    bool IsValidNodeId(int id) const;

    const LogicalNode& node(int id) const { return storage_.At(id); }
    const std::vector<LogicalNode>& nodes() const { return storage_.All(); }

    std::string DebugString() const;

private:
    bool ValidateInputIds(const std::vector<int>& inputs) const;

    LogicalNodeStorage storage_;
    int root_ = -1;
};

} // namespace enn::ir
