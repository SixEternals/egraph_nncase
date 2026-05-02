#include "egraph_nncase/lowering/lowering_pipeline.h"

#include <cstdio>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "egraph_nncase/mlir/mlir_bridge.h"

namespace {

std::string ToLoweringTargetString(const enn::lowering::LoweringTarget target) {
    switch (target) {
    case enn::lowering::LoweringTarget::Cpu:
        return "cpu";
    }
    return "unknown-target";
}

std::string BuildExecutableName(const enn::lowering::LoweringTarget target, const std::string& entry_function) {
    return ToLoweringTargetString(target) + "_executable<" + entry_function + ">";
}

std::string ShapeToString(const std::vector<std::int64_t>& shape) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

std::vector<std::int64_t> ParseShape(const std::string& text) {
    std::vector<std::int64_t> shape;
    std::string current;
    for (const char ch : text) {
        if ((ch >= '0' && ch <= '9') || ch == '-') {
            current.push_back(ch);
        } else if (!current.empty()) {
            shape.push_back(std::stoll(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        shape.push_back(std::stoll(current));
    }
    return shape;
}

std::size_t NumElements(const std::vector<std::int64_t>& shape) {
    if (shape.empty()) {
        return 0;
    }
    std::size_t total = 1;
    for (const std::int64_t dim : shape) {
        if (dim <= 0) {
            return 0;
        }
        total *= static_cast<std::size_t>(dim);
    }
    return total;
}

std::string GetAttribute(const enn::lowering::LoweredStructuredOp& op, const std::string& key) {
    for (const auto& attr : op.attributes) {
        if (attr.key == key) {
            return attr.value;
        }
    }
    return {};
}

std::string TensorToString(const enn::ir::LogicalTensor& tensor) {
    return ShapeToString(tensor.shape) + ":" + enn::ToString(tensor.dtype);
}

std::string OpMnemonic(const enn::OpKind op) {
    switch (op) {
    case enn::OpKind::Input:
        return "nn.input";
    case enn::OpKind::MatMul:
        return "nn.matmul";
    case enn::OpKind::Exp:
        return "nn.exp";
    case enn::OpKind::Add:
        return "nn.add";
    case enn::OpKind::Transpose:
        return "nn.transpose";
    case enn::OpKind::Reshape:
        return "nn.reshape";
    case enn::OpKind::Shard:
        return "nn.shard";
    case enn::OpKind::Reshard:
        return "nn.reshard";
    case enn::OpKind::Pack:
        return "nn.pack";
    case enn::OpKind::Unpack:
        return "nn.unpack";
    case enn::OpKind::TupleGet:
        return "nn.tuple_get";
    }
    return "nn.unknown";
}

enn::egraph::EquivalenceDomain InferLogicalDomain(const enn::OpKind op) {
    switch (op) {
    case enn::OpKind::Pack:
    case enn::OpKind::Unpack:
        return enn::egraph::EquivalenceDomain::Layout;
    case enn::OpKind::Shard:
    case enn::OpKind::Reshard:
        return enn::egraph::EquivalenceDomain::Distribution;
    case enn::OpKind::Input:
    case enn::OpKind::MatMul:
    case enn::OpKind::Exp:
    case enn::OpKind::Add:
    case enn::OpKind::TupleGet:
    case enn::OpKind::Transpose:
    case enn::OpKind::Reshape:
        return enn::egraph::EquivalenceDomain::Semantic;
    }
    return enn::egraph::EquivalenceDomain::Semantic;
}

void AppendAttribute(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                     std::string key,
                     std::string value,
                     const bool literal = false) {
    enn::lowering::LoweredStructuredAttribute attr;
    attr.key = std::move(key);
    attr.value = std::move(value);
    attr.literal = literal;
    attributes->push_back(std::move(attr));
}

void AppendCommonNodeAttributes(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                                const enn::OpKind op,
                                const std::string& name,
                                const enn::LayoutKind layout,
                                const enn::SbpKind sbp,
                                const enn::ir::LogicalTensor& output_tensor,
                                const int tile_m,
                                const int tile_n,
                                const int tile_k,
                                const std::vector<std::int64_t>& target_shape,
                                const int shard_axis,
                                const int shard_parts,
                                const int shard_id,
                                const int pack_axis,
                                const int pack_parts,
                                const int unpack_axis,
                                const int unpack_parts,
                                const int unpack_index,
                                const enn::LayoutKind reshard_from_layout,
                                const enn::LayoutKind reshard_to_layout,
                                const int block_rows,
                                const int block_cols,
                                const int tuple_index) {
    AppendAttribute(attributes, "name", name);
    AppendAttribute(attributes, "layout", enn::ToString(layout));
    AppendAttribute(attributes, "sbp", enn::ToString(sbp));
    AppendAttribute(attributes, "dtype", enn::ToString(output_tensor.dtype));
    AppendAttribute(attributes, "shape", ShapeToString(output_tensor.shape), true);

    if (tile_m > 0) {
        AppendAttribute(attributes,
                        "tile",
                        "[" + std::to_string(tile_m) + "," + std::to_string(tile_n) + "," + std::to_string(tile_k) + "]",
                        true);
    }
    if (op == enn::OpKind::Reshape && !target_shape.empty()) {
        AppendAttribute(attributes, "target_shape", ShapeToString(target_shape), true);
    } else if (op == enn::OpKind::Shard) {
        AppendAttribute(attributes, "shard_axis", std::to_string(shard_axis), true);
        AppendAttribute(attributes, "shard_parts", std::to_string(shard_parts), true);
        if (shard_id >= 0) {
            AppendAttribute(attributes, "shard_id", std::to_string(shard_id), true);
        }
    } else if (op == enn::OpKind::Pack) {
        if (pack_axis >= 0 || pack_parts > 0) {
            AppendAttribute(attributes, "pack_axis", std::to_string(pack_axis), true);
            AppendAttribute(attributes, "pack_parts", std::to_string(pack_parts), true);
        }
    } else if (op == enn::OpKind::Unpack) {
        if (unpack_axis >= 0 || unpack_parts > 0 || unpack_index != 0) {
            AppendAttribute(attributes, "unpack_axis", std::to_string(unpack_axis), true);
            AppendAttribute(attributes, "unpack_parts", std::to_string(unpack_parts), true);
            AppendAttribute(attributes, "unpack_index", std::to_string(unpack_index), true);
        }
    } else if (op == enn::OpKind::Reshard) {
        AppendAttribute(attributes, "from_layout", enn::ToString(reshard_from_layout));
        AppendAttribute(attributes, "to_layout", enn::ToString(reshard_to_layout));
    }
    if (block_rows > 0 && block_cols > 0) {
        AppendAttribute(attributes,
                        "block_shape",
                        "[" + std::to_string(block_rows) + "," + std::to_string(block_cols) + "]",
                        true);
    }
    if (op == enn::OpKind::TupleGet) {
        AppendAttribute(attributes, "tuple_index", std::to_string(tuple_index), true);
    }
}

void AppendLogicalInputTensorAttribute(std::vector<enn::lowering::LoweredStructuredAttribute>* attributes,
                                       const std::vector<enn::ir::LogicalTensor>& input_tensors) {
    if (input_tensors.empty()) {
        return;
    }
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < input_tensors.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << "\"" << TensorToString(input_tensors[i]) << "\"";
    }
    os << "]";
    AppendAttribute(attributes, "inputs", os.str(), true);
}

struct TileConfig {
    int tile_m = 0;
    int tile_n = 0;
    int tile_k = 0;
    bool valid = false;
};

TileConfig ParseTileConfig(const std::string& schedule_plan) {
    TileConfig tile;
    const std::size_t tile_pos = schedule_plan.find("tile=");
    if (tile_pos == std::string::npos) {
        return tile;
    }
    const std::size_t start = tile_pos + 5;
    int m = 0;
    int n = 0;
    int k = 0;
    if (std::sscanf(schedule_plan.c_str() + start, "%dx%dx%d", &m, &n, &k) == 3 && m > 0 && n > 0 &&
        k > 0) {
        tile.tile_m = m;
        tile.tile_n = n;
        tile.tile_k = k;
        tile.valid = true;
    }
    return tile;
}

void MaybeEmitDistributionOp(std::vector<enn::lowering::LoweredStructuredOp>* ops,
                             const std::string& distribution_plan,
                             const std::vector<int>& operands) {
    if (distribution_plan.empty()) {
        return;
    }
    enn::lowering::LoweredStructuredOp distribution;
    distribution.result_id = -1;
    distribution.mnemonic = "nn.distribution";
    distribution.operands = operands;
    AppendAttribute(&distribution.attributes, "plan", distribution_plan);
    ops->push_back(std::move(distribution));
}

void MaybeEmitTileLoopOp(std::vector<enn::lowering::LoweredStructuredOp>* ops,
                         const std::string& schedule_plan,
                         const std::vector<int>& operands) {
    const TileConfig tile = ParseTileConfig(schedule_plan);
    if (!tile.valid) {
        return;
    }
    enn::lowering::LoweredStructuredOp tile_loop;
    tile_loop.result_id = -1;
    tile_loop.mnemonic = "nn.tile_loop";
    tile_loop.operands = operands;
    AppendAttribute(&tile_loop.attributes, "tile_m", std::to_string(tile.tile_m), true);
    AppendAttribute(&tile_loop.attributes, "tile_n", std::to_string(tile.tile_n), true);
    AppendAttribute(&tile_loop.attributes, "tile_k", std::to_string(tile.tile_k), true);
    ops->push_back(std::move(tile_loop));
}

bool IsBufferAliasCandidate(const std::string& mnemonic) {
    return mnemonic == "nn.reshape" || mnemonic == "nn.pack" || mnemonic == "nn.unpack" ||
           mnemonic == "nn.reshard";
}

int ComputeTensorBytes(const enn::lowering::LoweredStructuredOp& op) {
    const std::string shape_str = GetAttribute(op, "shape");
    if (shape_str.empty()) {
        return 0;
    }
    const auto shape = ParseShape(shape_str);
    const std::size_t elements = NumElements(shape);
    if (elements == 0) {
        return 0;
    }
    // RuntimeTensor uses std::vector<double> for storage.
    return static_cast<int>(elements * sizeof(double));
}

std::vector<enn::lowering::BufferLifeTime> CollectLifeTimes(
    const enn::lowering::LoweredStructuredFunction& function) {
    std::unordered_map<int, enn::lowering::BufferLifeTime> lifetimes;

    for (int op_idx = 0; op_idx < static_cast<int>(function.ops.size()); ++op_idx) {
        const auto& op = function.ops[op_idx];
        if (op.result_id < 0) {
            continue;
        }

        for (int r = 0; r < op.result_count; ++r) {
            const int vid = op.result_id + r;
            auto& lt = lifetimes[vid];
            lt.value_id = vid;
            lt.producer_op = op_idx;
            lt.bytes = ComputeTensorBytes(op);
            if (lt.first_use < 0) {
                lt.first_use = op_idx;
            }
        }

        for (const int operand : op.operands) {
            auto it = lifetimes.find(operand);
            if (it == lifetimes.end()) {
                continue;
            }
            if (it->second.first_use < 0 || op_idx < it->second.first_use) {
                it->second.first_use = op_idx;
            }
            if (op_idx > it->second.last_use) {
                it->second.last_use = op_idx;
            }
        }
    }

    for (auto& op : function.ops) {
        if (op.result_id < 0) {
            continue;
        }
        if (IsBufferAliasCandidate(op.mnemonic) && !op.operands.empty() && op.result_count == 1) {
            auto it = lifetimes.find(op.result_id);
            if (it != lifetimes.end()) {
                it->second.alias_of = op.operands[0];
                auto& alias_it = lifetimes[op.operands[0]];
                if (alias_it.last_use < it->second.last_use) {
                    alias_it.last_use = it->second.last_use;
                }
            }
        }
    }

    const int root_id = function.root_value_id;
    if (root_id >= 0) {
        auto it = lifetimes.find(root_id);
        if (it != lifetimes.end() && it->second.last_use < 0) {
            it->second.last_use = static_cast<int>(function.ops.size());
        }
    }

    std::vector<enn::lowering::BufferLifeTime> result;
    result.reserve(lifetimes.size());
    for (auto& kv : lifetimes) {
        result.push_back(std::move(kv.second));
    }
    std::sort(result.begin(), result.end(),
              [](const enn::lowering::BufferLifeTime& a, const enn::lowering::BufferLifeTime& b) {
                  return a.first_use < b.first_use;
              });
    return result;
}

enum class BufferReuseStrategy {
    FirstFit,
    BestFit
};

struct BufferPlanResult {
    std::unordered_map<int, int> buffer_by_value;
    std::size_t peak_bytes = 0;
    int total_buffers = 0;
    int reuse_count = 0;
    int alias_count = 0;
};

BufferPlanResult RunBufferPlanner(const std::vector<enn::lowering::BufferLifeTime>& lifetimes,
                                   const BufferReuseStrategy reuse_strategy) {
    BufferPlanResult plan;
    std::unordered_map<int, int>& buffer_by_value = plan.buffer_by_value;
    std::unordered_map<int, int> buffer_last_use;
    std::unordered_map<int, int> buffer_size;
    int next_buffer_id = 0;

    struct FreeSlot {
        int buffer_id;
        int size;
        int last_use;
    };
    std::vector<FreeSlot> free_list;

    auto compute_total = [&]() -> std::size_t {
        std::size_t total = 0;
        for (const auto& kv : buffer_size) {
            total += static_cast<std::size_t>(kv.second);
        }
        return total;
    };

    auto free_dead_buffers = [&](const int current_first_use) {
        for (auto it = buffer_last_use.begin(); it != buffer_last_use.end();) {
            if (it->second < current_first_use) {
                free_list.push_back({it->first, buffer_size[it->first], it->second});
                buffer_size.erase(it->first);
                it = buffer_last_use.erase(it);
            } else {
                ++it;
            }
        }
    };

    for (const auto& lt : lifetimes) {
        if (lt.value_id < 0) {
            continue;
        }

        free_dead_buffers(lt.first_use);

        if (lt.alias_of >= 0) {
            const auto src_it = buffer_by_value.find(lt.alias_of);
            if (src_it != buffer_by_value.end()) {
                const int bid = src_it->second;
                buffer_by_value[lt.value_id] = bid;
                if (lt.last_use > buffer_last_use[bid]) {
                    buffer_last_use[bid] = lt.last_use;
                }
                plan.alias_count++;
                if (compute_total() > plan.peak_bytes) {
                    plan.peak_bytes = compute_total();
                }
                continue;
            }
        }

        int assigned = -1;
        if (reuse_strategy == BufferReuseStrategy::BestFit) {
            int best_idx = -1;
            int best_size = std::numeric_limits<int>::max();
            for (int i = 0; i < static_cast<int>(free_list.size()); ++i) {
                if (free_list[i].size >= lt.bytes && free_list[i].size < best_size) {
                    best_size = free_list[i].size;
                    best_idx = i;
                }
            }
            if (best_idx >= 0) {
                assigned = free_list[best_idx].buffer_id;
                plan.reuse_count++;
                buffer_last_use[assigned] = lt.last_use;
                buffer_size[assigned] = free_list[best_idx].size;
                free_list[best_idx] = free_list.back();
                free_list.pop_back();
            }
        } else {
            for (int i = 0; i < static_cast<int>(free_list.size()); ++i) {
                if (free_list[i].size >= lt.bytes) {
                    assigned = free_list[i].buffer_id;
                    plan.reuse_count++;
                    buffer_last_use[assigned] = lt.last_use;
                    buffer_size[assigned] = free_list[i].size;
                    free_list[i] = free_list.back();
                    free_list.pop_back();
                    break;
                }
            }
        }

        if (assigned < 0) {
            assigned = next_buffer_id++;
            buffer_last_use[assigned] = lt.last_use;
            buffer_size[assigned] = lt.bytes;
        }

        buffer_by_value[lt.value_id] = assigned;
        if (compute_total() > plan.peak_bytes) {
            plan.peak_bytes = compute_total();
        }
    }

    plan.total_buffers = next_buffer_id;
    return plan;
}

void AssignGreedyBufferPlan(enn::lowering::LoweredStructuredFunction* function,
                            enn::lowering::BufferPlanStats* out_stats = nullptr) {
    if (function == nullptr) {
        return;
    }

    const auto lifetimes = CollectLifeTimes(*function);
    if (lifetimes.empty()) {
        return;
    }

    // Strategy 1: first_use ascending + first-fit (baseline)
    auto lifetimes_fu = lifetimes;
    std::sort(lifetimes_fu.begin(), lifetimes_fu.end(),
              [](const enn::lowering::BufferLifeTime& a, const enn::lowering::BufferLifeTime& b) {
                  return a.first_use < b.first_use;
              });
    auto best = RunBufferPlanner(lifetimes_fu, BufferReuseStrategy::FirstFit);
    std::string best_label = "first_use+first_fit";

    // Strategy 2: size descending + best-fit
    auto lifetimes_sd = lifetimes;
    std::sort(lifetimes_sd.begin(), lifetimes_sd.end(),
              [](const enn::lowering::BufferLifeTime& a, const enn::lowering::BufferLifeTime& b) {
                  if (a.bytes != b.bytes) return a.bytes > b.bytes;
                  return a.first_use < b.first_use;
              });
    auto plan_sd = RunBufferPlanner(lifetimes_sd, BufferReuseStrategy::BestFit);
    if (plan_sd.peak_bytes < best.peak_bytes) {
        best = std::move(plan_sd);
        best_label = "size_desc+best_fit";
    }

    // Strategy 3: lifetime length descending + best-fit
    auto lifetimes_ld = lifetimes;
    std::sort(lifetimes_ld.begin(), lifetimes_ld.end(),
              [](const enn::lowering::BufferLifeTime& a, const enn::lowering::BufferLifeTime& b) {
                  const int la = a.last_use - a.first_use;
                  const int lb = b.last_use - b.first_use;
                  if (la != lb) return la > lb;
                  return a.first_use < b.first_use;
              });
    auto plan_ld = RunBufferPlanner(lifetimes_ld, BufferReuseStrategy::BestFit);
    if (plan_ld.peak_bytes < best.peak_bytes) {
        best = std::move(plan_ld);
        best_label = "lifetime_desc+best_fit";
    }

    // Strategy 4: first_use ascending + best-fit
    auto plan_fu_bf = RunBufferPlanner(lifetimes_fu, BufferReuseStrategy::BestFit);
    if (plan_fu_bf.peak_bytes < best.peak_bytes) {
        best = std::move(plan_fu_bf);
        best_label = "first_use+best_fit";
    }

    // Strategy 5: size*lifetime descending + best-fit
    auto lifetimes_sl = lifetimes;
    std::sort(lifetimes_sl.begin(), lifetimes_sl.end(),
              [](const enn::lowering::BufferLifeTime& a, const enn::lowering::BufferLifeTime& b) {
                  const int64_t sa = static_cast<int64_t>(a.bytes) * (a.last_use - a.first_use);
                  const int64_t sb = static_cast<int64_t>(b.bytes) * (b.last_use - b.first_use);
                  if (sa != sb) return sa > sb;
                  return a.first_use < b.first_use;
              });
    auto plan_sl = RunBufferPlanner(lifetimes_sl, BufferReuseStrategy::BestFit);
    if (plan_sl.peak_bytes < best.peak_bytes) {
        best = std::move(plan_sl);
        best_label = "size*lifetime+best_fit";
    }

    // Write the winning plan back to the function
    for (auto& op : function->ops) {
        if (op.result_id < 0) {
            continue;
        }
        const auto it = best.buffer_by_value.find(op.result_id);
        if (it == best.buffer_by_value.end()) {
            continue;
        }
        op.buffer_id = it->second;
        op.alias_operand_index = -1;
        if (op.result_count == 1 && IsBufferAliasCandidate(op.mnemonic) && !op.operands.empty()) {
            const auto operand_it = best.buffer_by_value.find(op.operands[0]);
            if (operand_it != best.buffer_by_value.end() && operand_it->second == op.buffer_id) {
                op.alias_operand_index = 0;
            }
        }
    }

    if (out_stats != nullptr) {
        out_stats->total_buffers = best.total_buffers;
        out_stats->reuse_count = best.reuse_count;
        out_stats->alias_count = best.alias_count;
        out_stats->peak_bytes = best.peak_bytes;
        out_stats->strategy_label = best_label;
    }
}

bool BuildStructuredFromLogicalGraph(const enn::lowering::LoweringRequest& request,
                                     const enn::lowering::LoweringOptions& options,
                                     enn::lowering::LoweredStructuredFunction* function) {
    if (!options.emit_logical_mapping || request.logical_graph == nullptr) {
        return true;
    }
    const auto& graph = *request.logical_graph;
    function->name = request.entry_function;
    function->root_value_id = graph.root();
    function->ops.clear();
    function->ops.reserve(graph.size() * 3);

    for (int node_id = 0; node_id < static_cast<int>(graph.size()); ++node_id) {
        const auto& node = graph.node(node_id);
        const std::vector<int> operands = node.inputs;

        if (node.op == enn::OpKind::MatMul) {
            MaybeEmitDistributionOp(&function->ops, request.distribution_plan, operands);
            MaybeEmitTileLoopOp(&function->ops, request.schedule_plan, operands);
        }

        enn::lowering::LoweredStructuredOp op;
        op.result_id = node_id;
        op.mnemonic = OpMnemonic(node.op);
        op.operands = operands;
        AppendCommonNodeAttributes(&op.attributes,
                                   node.op,
                                   node.name,
                                   node.layout,
                                   node.sbp,
                                   node.output_tensor,
                                   node.tile_m,
                                   node.tile_n,
                                   node.tile_k,
                                   node.target_shape,
                                   node.shard_axis,
                                   node.shard_parts,
                                   node.shard_id,
                                   node.pack_axis,
                                   node.pack_parts,
                                   node.unpack_axis,
                                   node.unpack_parts,
                                   node.unpack_index,
                                   node.reshard_from_layout,
                                   node.reshard_to_layout,
                                   node.block_rows,
                                   node.block_cols,
                                   node.tuple_index);
        AppendLogicalInputTensorAttribute(&op.attributes, node.input_tensors);
        AppendAttribute(&op.attributes, "domain", enn::egraph::ToString(InferLogicalDomain(node.op)));
        function->ops.push_back(std::move(op));
    }

    return true;
}

bool BuildStructuredFromSelectedEGraph(const enn::lowering::LoweringRequest& request,
                                       enn::lowering::LoweredStructuredFunction* function,
                                       std::vector<std::string>* notes) {
    if (request.selected_egraph == nullptr || request.selected_node_index == nullptr ||
        request.selected_node_index->empty()) {
        return false;
    }

    const auto& egraph = *request.selected_egraph;
    const int root = egraph.Find(egraph.root());
    if (root < 0) {
        if (notes != nullptr) {
            notes->push_back("lowering failed: selected egraph root is invalid");
        }
        return false;
    }

    function->name = request.entry_function;
    function->ops.clear();
    function->ops.reserve(request.selected_node_index->size() * 3);

    std::unordered_map<int, int> value_by_class;
    std::unordered_set<int> visiting;
    int next_value_id = 0;

    std::function<bool(int)> emit_class = [&](const int class_id) -> bool {
        const int canonical = egraph.Find(class_id);
        if (canonical < 0) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: invalid eclass id encountered");
            }
            return false;
        }
        if (value_by_class.find(canonical) != value_by_class.end()) {
            return true;
        }
        if (visiting.find(canonical) != visiting.end()) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: cycle detected while materializing selected eclasses");
            }
            return false;
        }

        const auto selected_it = request.selected_node_index->find(canonical);
        if (selected_it == request.selected_node_index->end()) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: selected index missing for eclass=" + std::to_string(canonical));
            }
            return false;
        }
        const auto& eclass = egraph.GetClassById(canonical);
        const int node_index = selected_it->second;
        if (node_index < 0 || node_index >= static_cast<int>(eclass.nodes.size())) {
            if (notes != nullptr) {
                notes->push_back("lowering failed: selected index out of range for eclass=" + std::to_string(canonical));
            }
            return false;
        }
        const auto& node = eclass.nodes.at(static_cast<std::size_t>(node_index));

        visiting.insert(canonical);
        std::vector<int> operands;
        operands.reserve(node.children.size());
        for (const int child : node.children) {
            if (!emit_class(child)) {
                visiting.erase(canonical);
                return false;
            }
            const int canonical_child = egraph.Find(child);
            operands.push_back(value_by_class.at(canonical_child));
        }
        visiting.erase(canonical);

        if (node.op == enn::OpKind::MatMul) {
            MaybeEmitDistributionOp(&function->ops, request.distribution_plan, operands);
            MaybeEmitTileLoopOp(&function->ops, request.schedule_plan, operands);
        }

        enn::lowering::LoweredStructuredOp op;
        op.result_id = next_value_id++;
        op.mnemonic = OpMnemonic(node.op);
        op.operands = operands;
        AppendCommonNodeAttributes(&op.attributes,
                                   node.op,
                                   node.label,
                                   node.layout,
                                   node.sbp,
                                   node.output_tensor,
                                   node.tile_m,
                                   node.tile_n,
                                   node.tile_k,
                                   node.target_shape,
                                   node.shard_axis,
                                   node.shard_parts,
                                   node.shard_id,
                                   node.pack_axis,
                                   node.pack_parts,
                                   node.unpack_axis,
                                   node.unpack_parts,
                                   node.unpack_index,
                                   node.reshard_from_layout,
                                   node.reshard_to_layout,
                                   node.block_rows,
                                   node.block_cols,
                                   node.tuple_index);
        AppendAttribute(&op.attributes, "domain", enn::egraph::ToString(node.domain));

        function->ops.push_back(std::move(op));
        value_by_class[canonical] = next_value_id - 1;
        return true;
    };

    if (!emit_class(root)) {
        return false;
    }
    function->root_value_id = value_by_class[root];
    if (notes != nullptr && request.selected_node_index->size() < egraph.eclass_count()) {
        notes->push_back("diagnostic: unselected eclasses are excluded from executable IR");
    }
    return true;
}

void EmitStructuredOpLine(std::ostringstream& ir, const enn::lowering::LoweredStructuredOp& op, const std::string& indent) {
    ir << indent;
    if (op.result_id >= 0 && op.result_count > 1) {
        ir << "(";
        for (int i = 0; i < op.result_count; ++i) {
            if (i > 0) {
                ir << ", ";
            }
            ir << "%" << (op.result_id + i);
        }
        ir << ") = ";
    } else if (op.result_id >= 0) {
        ir << "%" << op.result_id << " = ";
    }
    ir << "\"" << op.mnemonic << "\"(";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
        if (i > 0) {
            ir << ", ";
        }
        ir << "%" << op.operands[i];
    }
    ir << ")";
    if (!op.attributes.empty()) {
        ir << " {";
        for (std::size_t i = 0; i < op.attributes.size(); ++i) {
            if (i > 0) {
                ir << ", ";
            }
            const auto& attr = op.attributes[i];
            ir << attr.key << "=";
            if (attr.literal) {
                ir << attr.value;
            } else {
                ir << "\"" << attr.value << "\"";
            }
        }
        if (op.buffer_id >= 0) {
            if (!op.attributes.empty()) {
                ir << ", ";
            }
            if (op.result_count > 1) {
                ir << "buffers=[";
                for (int i = 0; i < op.result_count; ++i) {
                    if (i > 0) {
                        ir << ",";
                    }
                    ir << (op.buffer_id + i);
                }
                ir << "]";
            } else {
                ir << "buffer=" << op.buffer_id;
            }
            if (op.alias_operand_index >= 0) {
                ir << ", alias_operand=" << op.alias_operand_index;
            }
        }
        ir << "}";
    } else if (op.buffer_id >= 0) {
        if (op.result_count > 1) {
            ir << " {buffers=[";
            for (int i = 0; i < op.result_count; ++i) {
                if (i > 0) {
                    ir << ",";
                }
                ir << (op.buffer_id + i);
            }
            ir << "]";
        } else {
            ir << " {buffer=" << op.buffer_id;
        }
        if (op.alias_operand_index >= 0) {
            ir << ", alias_operand=" << op.alias_operand_index;
        }
        ir << "}";
    }
    ir << "\n";
}

} // namespace

namespace enn::lowering {

LoweringResult LoweringPipeline::Lower(const LoweringRequest& request, const LoweringOptions& options) const {
    LoweringResult result;
    if (request.entry_function.empty()) {
        result.diagnostics.notes.push_back("lowering failed: entry_function must not be empty");
        return result;
    }

    result.success = true;
    result.target_description = ToLoweringTargetString(options.target);
    result.executable = BuildExecutableName(options.target, request.entry_function);

    result.diagnostics.executed_stages.push_back("import-extracted-plan");
    const bool has_selected_solution = request.selected_egraph != nullptr && request.selected_node_index != nullptr &&
                                       !request.selected_node_index->empty();
    if (has_selected_solution) {
        result.diagnostics.executed_stages.push_back("materialize-selected-extract-graph");
        if (!BuildStructuredFromSelectedEGraph(request, &result.structured_function, &result.diagnostics.notes)) {
            result.success = false;
            return result;
        }
    } else if (options.emit_logical_mapping && request.logical_graph != nullptr) {
        result.diagnostics.executed_stages.push_back("materialize-logical-graph");
        if (!BuildStructuredFromLogicalGraph(request, options, &result.structured_function)) {
            result.success = false;
            result.diagnostics.notes.push_back("lowering failed: logical graph materialization failed");
            return result;
        }
    } else {
        result.structured_function.name = request.entry_function;
        result.structured_function.root_value_id = -1;
    }
    result.diagnostics.executed_stages.push_back("materialize-distribution-plan");
    result.diagnostics.executed_stages.push_back("materialize-schedule-plan");
    if (options.enable_vector_lowering) {
        result.diagnostics.executed_stages.push_back("lower-vector-ops");
    }
    if (options.enable_buffer_planning) {
        enn::lowering::BufferPlanStats stats;
        AssignGreedyBufferPlan(&result.structured_function, &stats);
        result.diagnostics.executed_stages.push_back("plan-buffers-greedy");
        result.diagnostics.notes.push_back(
            "buffer plan [" + stats.strategy_label + "]: " +
            std::to_string(stats.total_buffers) + " buffers, " +
            std::to_string(stats.peak_bytes) + " peak bytes, " +
            std::to_string(stats.reuse_count) + " reuses, " +
            std::to_string(stats.alias_count) + " aliases");
    }
    result.diagnostics.executed_stages.push_back("emit-ir");

    std::ostringstream ir;
    if (options.ir_dialect == LoweredIrDialect::MlirLike) {
        mlir_bridge::ModuleBuildRequest mlir_request;
        mlir_request.entry_function = request.entry_function;
        mlir_request.extracted_plan = request.extracted_plan;
        mlir_request.distribution_plan = request.distribution_plan;
        mlir_request.schedule_plan = request.schedule_plan;
        mlir_request.target_description = result.target_description;
        mlir_request.emit_pipeline_metadata = options.emit_pipeline_comments;
        mlir_request.has_selected_solution = has_selected_solution;
        mlir_request.selected_eclass_count = has_selected_solution ? request.selected_node_index->size() : 0;
        mlir_request.logical_root = request.logical_graph != nullptr ? request.logical_graph->root() : -1;
        mlir_request.structured_function = &result.structured_function;

        const auto mlir_result = mlir_bridge::BuildModuleText(mlir_request);
        result.mlir_diagnostics = mlir_result.diagnostics;
        result.used_real_mlir = mlir_result.used_real_mlir;
        if (!mlir_result.success) {
            result.success = false;
            if (result.mlir_diagnostics.empty()) {
                result.diagnostics.notes.push_back("lowering failed: real MLIR bridge returned no diagnostics");
            } else {
                result.diagnostics.notes.insert(result.diagnostics.notes.end(),
                                                result.mlir_diagnostics.begin(),
                                                result.mlir_diagnostics.end());
            }
            return result;
        }
        result.diagnostics.executed_stages.push_back("emit-real-mlir");
        result.mlir_text = mlir_result.printed_module;
        result.lowered_ir = result.mlir_text;
        return result;
    } else {
        ir << "func @" << request.entry_function << "() {\n";
        if (options.emit_pipeline_comments) {
            ir << "  // extracted: " << request.extracted_plan << "\n";
            ir << "  // distribution: " << request.distribution_plan << "\n";
            ir << "  // schedule: " << request.schedule_plan << "\n";
            ir << "  // target: " << result.target_description << "\n";
        }
        for (const auto& op : result.structured_function.ops) {
            EmitStructuredOpLine(ir, op, "  ");
        }
        if (result.structured_function.root_value_id >= 0) {
            ir << "  // selected-root: %" << result.structured_function.root_value_id << "\n";
        }
        ir << "  return\n";
        ir << "}\n";
    }
    result.lowered_ir = ir.str();
    result.mlir_text.clear();
    result.used_real_mlir = false;
    return result;
}

LoweringResult LoweringPipeline::LowerToCpu(const std::string& extracted_plan,
                                            const std::string& distribution_plan,
                                            const std::string& schedule_plan) const {
    LoweringRequest request;
    request.extracted_plan = extracted_plan;
    request.distribution_plan = distribution_plan;
    request.schedule_plan = schedule_plan;
    request.entry_function = "main";

    LoweringOptions options;
    options.target = LoweringTarget::Cpu;
    options.ir_dialect = LoweredIrDialect::Pseudo;
    options.emit_pipeline_comments = true;
    options.enable_buffer_planning = true;

    return Lower(request, options);
}

} // namespace enn::lowering
