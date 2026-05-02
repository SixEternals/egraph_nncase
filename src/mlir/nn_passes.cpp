#include "egraph_nncase/mlir/nn_passes.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"

#include "egraph_nncase/mlir/nn_dialect.h"

namespace enn::mlir_bridge {

namespace {

constexpr const char* kLoweringLegalityPrefix = "nn.high->nn.low legality failed: ";

void AppendLoweringFailure(std::vector<std::string>* diagnostics, const std::string& message) {
    if (diagnostics != nullptr) {
        diagnostics->push_back(std::string(kLoweringLegalityPrefix) + message);
    }
}

std::optional<std::string> DerivePipelineStageForMatMul(mlir::Operation* op) {
    const auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    const auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    const auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const auto tile_m = op->getAttrOfType<mlir::IntegerAttr>("tile_m");
    const auto tile_n = op->getAttrOfType<mlir::IntegerAttr>("tile_n");
    const auto tile_k = op->getAttrOfType<mlir::IntegerAttr>("tile_k");
    if (!lhs || !rhs || !result || !tile_m || !tile_n || !tile_k) {
        return std::nullopt;
    }
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2) {
        return std::nullopt;
    }

    const auto m = result.getShape()[0];
    const auto n = result.getShape()[1];
    const auto k = lhs.getShape()[1];
    const auto tm = tile_m.getInt();
    const auto tn = tile_n.getInt();
    const auto tk = tile_k.getInt();
    if (tm <= 0 || tn <= 0 || tk <= 0) {
        return std::nullopt;
    }

    const bool has_boundary_tile = (m % tm) != 0 || (n % tn) != 0 || (k % tk) != 0;
    return has_boundary_tile ? std::optional<std::string>("epilogue") : std::optional<std::string>("main");
}

} // namespace

bool RunNNPassPipeline(mlir::ModuleOp module, std::vector<std::string>* diagnostics) {
    bool changed = false;
    bool failed = false;
    llvm::SmallVector<mlir::Operation*, 8> erase_list;

    module.walk([&](mlir::Operation* op) {
        if (failed || op->getName().getStringRef() != "nn.high.tile_loop") {
            return;
        }

        if (op->getNumOperands() != 2) {
            if (diagnostics != nullptr) {
                diagnostics->push_back("nn pass pipeline failed: nn.tile_loop must carry 2 operands");
            }
            failed = true;
            return;
        }
        const auto tile_m = op->getAttrOfType<mlir::IntegerAttr>("tile_m");
        const auto tile_n = op->getAttrOfType<mlir::IntegerAttr>("tile_n");
        const auto tile_k = op->getAttrOfType<mlir::IntegerAttr>("tile_k");
        if (!tile_m || !tile_n || !tile_k) {
            if (diagnostics != nullptr) {
                diagnostics->push_back("nn pass pipeline failed: nn.tile_loop requires integer tile_m/tile_n/tile_k attrs");
            }
            failed = true;
            return;
        }

        mlir::Operation* target_matmul = nullptr;
        for (mlir::Operation* cursor = op->getNextNode(); cursor != nullptr; cursor = cursor->getNextNode()) {
            if (cursor->getName().getStringRef() != "nn.high.matmul") {
                continue;
            }
            if (cursor->getNumOperands() != 2) {
                continue;
            }
            if (cursor->getOperand(0) == op->getOperand(0) && cursor->getOperand(1) == op->getOperand(1)) {
                target_matmul = cursor;
                break;
            }
        }

        if (target_matmul == nullptr) {
            if (diagnostics != nullptr) {
                diagnostics->push_back("nn pass pipeline failed: could not find matching nn.matmul for nn.tile_loop");
            }
            failed = true;
            return;
        }

        if (target_matmul->getAttr("tile")) {
            const auto tile = target_matmul->getAttrOfType<mlir::ArrayAttr>("tile");
            if (!tile || tile.size() != 3) {
                if (diagnostics != nullptr) {
                    diagnostics->push_back("nn pass pipeline failed: nn.matmul tile array must contain exactly 3 integers");
                }
                failed = true;
                return;
            }
            target_matmul->setAttr("tile_m", mlir::dyn_cast<mlir::IntegerAttr>(tile[0]));
            target_matmul->setAttr("tile_n", mlir::dyn_cast<mlir::IntegerAttr>(tile[1]));
            target_matmul->setAttr("tile_k", mlir::dyn_cast<mlir::IntegerAttr>(tile[2]));
            target_matmul->removeAttr("tile");
        } else {
            target_matmul->setAttr("tile_m", tile_m);
            target_matmul->setAttr("tile_n", tile_n);
            target_matmul->setAttr("tile_k", tile_k);
        }
        target_matmul->setAttr("pass_marker", mlir::StringAttr::get(op->getContext(), "tile-normalized"));
        erase_list.push_back(op);
        changed = true;
    });

    if (failed) {
        return false;
    }
    for (auto* op : erase_list) {
        op->erase();
    }
    if (diagnostics != nullptr) {
        diagnostics->push_back(changed ? "nn pass pipeline: materialized tile metadata onto nn.matmul and removed nn.tile_loop"
                                       : "nn pass pipeline: no nn.matmul tile metadata needed normalization");
    }
    return true;
}

bool LowerNNHighToLow(mlir::ModuleOp module,
                      const bool enable_pipeline_stage_defaulting,
                      const bool enable_pipeline_stage_derivation,
                      const bool fallback_to_main_on_pipeline_stage_derivation_failure,
                      std::vector<std::string>* diagnostics) {
    bool changed = false;
    bool failed = false;

    module.walk([&](mlir::func::FuncOp func) {
        if (failed) {
            return;
        }

        mlir::Block& block = func.front();
        llvm::SmallVector<mlir::Operation*, 16> to_erase;
        std::unordered_map<std::int64_t, std::string> distribution_plan_by_result_id;
        const auto root_value_attr = func->getAttrOfType<mlir::IntegerAttr>("enn.root_value");
        const std::int64_t root_value_id = root_value_attr ? root_value_attr.getInt() : -1;
        std::int64_t next_low_result_id = 0;

        func.walk([&](mlir::Operation* nested) {
            if (const auto result_id = nested->getAttrOfType<mlir::IntegerAttr>("result_id")) {
                next_low_result_id = std::max(next_low_result_id, result_id.getInt() + 1);
            }
        });

        auto lookup_result_id = [](mlir::Value value) -> std::optional<std::int64_t> {
            auto* def = value.getDefiningOp();
            if (def == nullptr) {
                return std::nullopt;
            }
            const auto attr = def->getAttrOfType<mlir::IntegerAttr>("result_id");
            if (!attr) {
                return std::nullopt;
            }
            return attr.getInt();
        };

        auto assign_fresh_result_id = [&](mlir::NamedAttrList& attrs,
                                          mlir::OpBuilder& builder,
                                          mlir::Operation* op,
                                          const std::int64_t preferred_buffer_id) {
            attrs.set(mlir::StringAttr::get(op->getContext(), "result_id"),
                      builder.getI64IntegerAttr(next_low_result_id++));
            attrs.set(mlir::StringAttr::get(op->getContext(), "buffer"),
                      builder.getI64IntegerAttr(preferred_buffer_id));
        };

        for (mlir::Operation& op_ref : llvm::make_early_inc_range(block)) {
            mlir::Operation* op = &op_ref;
            const auto name = op->getName().getStringRef();
            mlir::OpBuilder builder(op);

            if (name == "nn.high.distribution") {
                if (op->getNumOperands() >= 1) {
                    const auto lhs_id = lookup_result_id(op->getOperand(0));
                    if (lhs_id && op->getAttrOfType<mlir::StringAttr>("plan")) {
                        distribution_plan_by_result_id[*lhs_id] = op->getAttrOfType<mlir::StringAttr>("plan").str();
                    }
                }
                to_erase.push_back(op);
                changed = true;
                continue;
            }

            if (name == "nn.high.input") {
                const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
                const auto buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
                if (!result_id || !buffer) {
                    AppendLoweringFailure(diagnostics, "missing attr: nn.high.input requires result_id and buffer");
                    failed = true;
                    return;
                }

                mlir::NamedAttrList alloc_attrs(op->getAttrs());
                assign_fresh_result_id(alloc_attrs, builder, op, buffer.getInt());
                alloc_attrs.erase(builder.getStringAttr("alias_operand"));
                alloc_attrs.set(builder.getStringAttr("role"), builder.getStringAttr("input"));
                mlir::OperationState alloc_state(op->getLoc(), "nn.low.alloc");
                alloc_state.addTypes(op->getResult(0).getType());
                alloc_state.addAttributes(alloc_attrs);
                mlir::Operation* alloc = builder.create(alloc_state);

                mlir::NamedAttrList load_attrs(op->getAttrs());
                mlir::OperationState load_state(op->getLoc(), "nn.low.load");
                load_state.addOperands(alloc->getResult(0));
                load_state.addTypes(op->getResult(0).getType());
                load_state.addAttributes(load_attrs);
                mlir::Operation* load = builder.create(load_state);

                op->getResult(0).replaceAllUsesWith(load->getResult(0));
                to_erase.push_back(op);
                changed = true;
                continue;
            }

            if (name == "nn.high.matmul" || name == "nn.high.add" || name == "nn.high.exp" || name == "nn.high.reshape" ||
                name == "nn.high.transpose" || name == "nn.high.shard" || name == "nn.high.reshard" ||
                name == "nn.high.pack" || name == "nn.high.unpack" || name == "nn.high.tuple_get") {
                const auto result_id = op->getAttrOfType<mlir::IntegerAttr>("result_id");
                const auto buffer = op->getAttrOfType<mlir::IntegerAttr>("buffer");
                if (!result_id || !buffer) {
                    AppendLoweringFailure(diagnostics, "missing attr: " + name.str() + " requires result_id and buffer");
                    failed = true;
                    return;
                }

                const bool is_variadic_unpack = name == "nn.high.unpack" &&
                    op->getAttr("unpack_axis") && op->getAttr("unpack_parts") && !op->getAttr("unpack_index");

                mlir::Operation* alloc = nullptr;
                if (!is_variadic_unpack) {
                    mlir::NamedAttrList alloc_attrs(op->getAttrs());
                    assign_fresh_result_id(alloc_attrs, builder, op, buffer.getInt());
                    alloc_attrs.erase(builder.getStringAttr("alias_operand"));
                    alloc_attrs.set(builder.getStringAttr("role"),
                                    builder.getStringAttr(result_id.getInt() == root_value_id ? "output" : "temp"));
                    mlir::OperationState alloc_state(op->getLoc(), "nn.low.alloc");
                    alloc_state.addTypes(op->getResult(0).getType());
                    alloc_state.addAttributes(alloc_attrs);
                    alloc = builder.create(alloc_state);
                }

                mlir::NamedAttrList low_attrs(op->getAttrs());
                low_attrs.erase(mlir::StringAttr::get(op->getContext(), "name"));
                low_attrs.erase(mlir::StringAttr::get(op->getContext(), "sbp"));
                if (name == "nn.high.matmul") {
                    const auto lhs_id = lookup_result_id(op->getOperand(0));
                    if (lhs_id) {
                        const auto plan_it = distribution_plan_by_result_id.find(*lhs_id);
                        if (plan_it != distribution_plan_by_result_id.end()) {
                            low_attrs.set(builder.getStringAttr("distribution"), builder.getStringAttr(plan_it->second));
                        }
                    }
                    if (!low_attrs.get(builder.getStringAttr("pipeline_stage"))) {
                        if (enable_pipeline_stage_derivation) {
                            const auto derived = DerivePipelineStageForMatMul(op);
                            if (derived) {
                                low_attrs.set(builder.getStringAttr("pipeline_stage"), builder.getStringAttr(*derived));
                            } else if (fallback_to_main_on_pipeline_stage_derivation_failure &&
                                       enable_pipeline_stage_defaulting) {
                                low_attrs.set(builder.getStringAttr("pipeline_stage"), builder.getStringAttr("main"));
                            }
                        } else if (enable_pipeline_stage_defaulting) {
                            low_attrs.set(builder.getStringAttr("pipeline_stage"), builder.getStringAttr("main"));
                        }
                    }
                }
                std::string low_name;
                llvm::SmallVector<mlir::Value, 3> low_operands;
                if (name == "nn.high.matmul") {
                    low_name = "nn.low.matmul";
                    low_operands.assign({op->getOperand(0), op->getOperand(1), alloc->getResult(0)});
                } else if (name == "nn.high.add") {
                    low_name = "nn.low.add";
                    low_operands.assign({op->getOperand(0), op->getOperand(1), alloc->getResult(0)});
                } else if (name == "nn.high.exp") {
                    low_name = "nn.low.exp";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.reshape") {
                    low_name = "nn.low.reshape";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.transpose") {
                    low_name = "nn.low.transpose";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.shard") {
                    low_name = "nn.low.shard";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.reshard") {
                    low_name = "nn.low.reshard";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.tuple_get") {
                    low_name = "nn.low.tuple_get";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                } else if (name == "nn.high.pack") {
                    low_name = "nn.low.pack";
                    low_operands.assign(op->operand_begin(), op->operand_end());
                    low_operands.push_back(alloc->getResult(0));
                } else if (name == "nn.high.unpack" &&
                           op->getAttr("unpack_axis") &&
                           op->getAttr("unpack_parts") &&
                           !op->getAttr("unpack_index")) {
                    const int parts = static_cast<int>(
                        op->getAttrOfType<mlir::IntegerAttr>("unpack_parts").getInt());
                    next_low_result_id = std::max(next_low_result_id, result_id.getInt() + parts);
                    llvm::SmallVector<mlir::Value, 5> variadic_allocs;
                    llvm::SmallVector<mlir::Type, 4> variadic_types;
                    for (int i = 0; i < parts; ++i) {
                        mlir::NamedAttrList shard_alloc_attrs(op->getAttrs());
                        shard_alloc_attrs.erase(builder.getStringAttr("alias_operand"));
                        shard_alloc_attrs.set(builder.getStringAttr("role"),
                                              builder.getStringAttr("temp"));
                        assign_fresh_result_id(shard_alloc_attrs, builder, op,
                                              buffer.getInt() + i);
                        auto shard_type = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(i).getType());
                        if (shard_type) {
                            llvm::SmallVector<mlir::Attribute, 4> shape_elems;
                            for (auto d : shard_type.getShape()) {
                                shape_elems.push_back(builder.getI64IntegerAttr(d));
                            }
                            shard_alloc_attrs.set(builder.getStringAttr("shape"),
                                                  builder.getArrayAttr(shape_elems));
                        }
                        mlir::OperationState a_state(op->getLoc(), "nn.low.alloc");
                        a_state.addTypes(op->getResult(i).getType());
                        a_state.addAttributes(shard_alloc_attrs);
                        mlir::Operation* shard_alloc = builder.create(a_state);
                        variadic_allocs.push_back(shard_alloc->getResult(0));
                        variadic_types.push_back(op->getResult(i).getType());
                    }
                    low_name = "nn.low.unpack";
                    low_operands.clear();
                    low_operands.push_back(op->getOperand(0));
                    for (auto a : variadic_allocs) {
                        low_operands.push_back(a);
                    }
                    {
                        mlir::OperationState low_state(op->getLoc(), low_name);
                        low_state.addOperands(low_operands);
                        for (auto t : variadic_types) {
                            low_state.addTypes(t);
                        }
                        low_state.addAttributes(low_attrs);
                        mlir::Operation* low_op = builder.create(low_state);

                        for (int i = 0; i < parts; ++i) {
                            op->getResult(i).replaceAllUsesWith(low_op->getResult(i));
                        }
                        if (result_id.getInt() == root_value_id) {
                            mlir::NamedAttrList store_attrs;
                            store_attrs.set(builder.getStringAttr("slot"), builder.getStringAttr("root"));
                            mlir::OperationState store_state(op->getLoc(), "nn.low.store");
                            store_state.addOperands({variadic_allocs[0], low_op->getResult(0)});
                            store_state.addAttributes(store_attrs);
                            builder.create(store_state);
                        }
                    }
                    to_erase.push_back(op);
                    changed = true;
                    continue;
                } else {
                    low_name = "nn.low.unpack";
                    low_operands.assign({op->getOperand(0), alloc->getResult(0)});
                }

                if (name != "nn.high.unpack" ||
                    !op->getAttr("unpack_axis") || !op->getAttr("unpack_parts") ||
                    op->getAttr("unpack_index")) {
                    mlir::OperationState low_state(op->getLoc(), low_name);
                    low_state.addOperands(low_operands);
                    low_state.addTypes(op->getResult(0).getType());
                    low_state.addAttributes(low_attrs);
                    mlir::Operation* low_op = builder.create(low_state);

                    op->getResult(0).replaceAllUsesWith(low_op->getResult(0));
                    if (result_id.getInt() == root_value_id) {
                        mlir::NamedAttrList store_attrs;
                        store_attrs.set(builder.getStringAttr("slot"), builder.getStringAttr("root"));
                        mlir::OperationState store_state(op->getLoc(), "nn.low.store");
                        store_state.addOperands({alloc->getResult(0), low_op->getResult(0)});
                        store_state.addAttributes(store_attrs);
                        builder.create(store_state);
                    }
                }

                to_erase.push_back(op);
                changed = true;
                continue;
            }
        }

        for (mlir::Operation* op : to_erase) {
            op->erase();
        }

        for (mlir::Operation& op_ref : block.without_terminator()) {
            const auto op_name = op_ref.getName().getStringRef();
            if (op_name.starts_with("nn.high.") && op_name != "nn.high.distribution") {
                AppendLoweringFailure(diagnostics, "unsupported op: " + op_name.str());
                failed = true;
                return;
            }
        }
    });

    if (failed) {
        return false;
    }
    if (diagnostics != nullptr) {
        diagnostics->push_back(changed ? "nn.high -> nn.low lowering: lowered high tensor ops to low alloc/load/compute/store chain"
                                       : "nn.high -> nn.low lowering: no lowerable high ops were found");
    }
    return true;
}

} // namespace enn::mlir_bridge
