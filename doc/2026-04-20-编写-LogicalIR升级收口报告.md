# 2026-04-20 编写：LogicalIR 升级收口报告

## 1. 本次目标

根据：

- `doc/2026-04-20-测试-LogicalIR升级评审意见归档.md`
- `doc/2026-04-20-测试-回复编写员-LogicalIR升级作业大纲.md`

完成 LogicalIR 升级第一轮落地：`shape/dtype`、transform ops、Validator、lowering 语义映射补实，并保持现有入口兼容。

## 2. 已完成改造

### 2.1 IR 数据结构升级（P0）

文件：

- `include/egraph_nncase/common/types.h`
- `include/egraph_nncase/ir/logical_ir.h`
- `src/ir/logical_ir.cpp`

变更：

1. 新增 `DTypeKind` 与 `ByteWidth`。
2. `LogicalNode` 与 `AddNodeRequest` 新增一等 tensor 语义：
   - `input_tensors`
   - `output_tensor`（含 `shape + dtype`）
3. 新增 transform 相关字段：
   - `target_shape`（Reshape）
   - `shard_axis / shard_parts`（Shard）
   - `reshard_from_layout / reshard_to_layout`（Reshard）
4. `AddNodeEx` 增加输入 tensor 数量一致性检查，保持原有 `AddInput/AddNode` 路径可继续使用。

### 2.2 新增 transform ops（P0）

文件：

- `include/egraph_nncase/common/types.h`
- `src/common/types.cpp`
- `src/cost/cost_model.cpp`

变更：

1. `OpKind` 新增：
   - `Reshape`
   - `Shard`
   - `Reshard`
2. `ToString(OpKind)` 已补齐分支，避免 Unknown。
3. `CostModel` 已补齐新算子成本分支，避免 switch 漏洞。

### 2.3 IRValidator（P0）

文件：

- `include/egraph_nncase/ir/ir_validator.h`
- `src/ir/ir_validator.cpp`
- `xmake.lua`

变更：

1. 新增 `IRValidator` 与结构化结果：
   - `IRValidationResult`（errors/warnings/summary）
   - `IRValidatorOptions`
2. 完成三类检查：
   - `CheckShapeConsistency`
   - `CheckSBPValidity`
   - `CheckMemoryFeasibility`
3. 已覆盖基础 legality：
   - MatMul/Add/Unary 输入数约束
   - shape/dtype 一致性约束
   - Reshape 元素数守恒与 target_shape 检查
   - Shard 轴与分片合法性检查
   - Reshard layout 约束检查
4. 已接入构建系统：`src/ir/ir_validator.cpp`。

### 2.4 接入调用点（P0）

文件：

- `src/pipeline.cpp`

变更：

1. 在 Frontend 构图后、导入 e-graph 前执行 `IRValidator`。
2. 校验失败时输出结构化错误并中止 pipeline。

### 2.5 Lowering 语义映射补实（P1）

文件：

- `include/egraph_nncase/lowering/lowering_pipeline.h`
- `src/lowering/lowering_pipeline.cpp`

变更：

1. `LoweringRequest` 新增 `logical_graph` 指针。
2. `LoweringOptions` 新增 `emit_logical_mapping` 开关。
3. Lowering 产物新增 LogicalIR 语义映射段，逐节点输出：
   - op 映射（包含 reshape/shard/reshard）
   - layout/sbp
   - dtype/shape
   - transform attributes（target_shape / shard / reshard layouts）
4. 现有 `LowerToCpu` 兼容保留。

### 2.6 EGraph / 可视化 / 提取链路同步

文件：

- `include/egraph_nncase/egraph/egraph_engine.h`
- `src/egraph/egraph_engine.cpp`
- `src/visualize/dot_exporter.cpp`
- `src/extract/extractor.cpp`

变更：

1. `ENode` 同步携带新增 IR 语义字段。
2. `ENode` 等价比较与哈希已纳入新增语义字段，避免语义冲突误合并。
3. Dot 与 Extract 文本输出增加 tensor/transform 属性展示，便于排查。

### 2.7 最小测试覆盖补充（交由测试角色执行）

文件：

- `tests/test_main.cpp`

新增：

1. `TestLogicalIRTensorAndTransforms`
   - 覆盖 shape/dtype + Reshape/Shard/Reshard 构图与 validator/lowing 映射路径。
2. `TestIRValidatorRejectsIllegalGraph`
   - 覆盖非法 MatMul 形状拦截。

## 3. 交付文件清单

- `include/egraph_nncase/common/types.h`
- `src/common/types.cpp`
- `include/egraph_nncase/ir/logical_ir.h`
- `src/ir/logical_ir.cpp`
- `include/egraph_nncase/ir/ir_validator.h`（新增）
- `src/ir/ir_validator.cpp`（新增）
- `include/egraph_nncase/egraph/egraph_engine.h`
- `src/egraph/egraph_engine.cpp`
- `include/egraph_nncase/lowering/lowering_pipeline.h`
- `src/lowering/lowering_pipeline.cpp`
- `src/pipeline.cpp`
- `src/cost/cost_model.cpp`
- `src/visualize/dot_exporter.cpp`
- `src/extract/extractor.cpp`
- `tests/test_main.cpp`
- `xmake.lua`

## 4. 当前未覆盖边界项

1. 当前 tensor shape 不支持动态维（如 `-1` 语义）规则化推导。  
2. validator 的 memory 可行性为静态估算，未接入真实设备拓扑/峰值带宽参数。  
3. lowering 仍是语义映射文本化输出，不是完整 MLIR dialect + legality pass 体系。  

## 5. 本地执行说明

按协作约定（编写角色不直接执行测试），本轮未执行构建/测试命令。

## 6. 交给测试角色的测试要点

1. `TestLogicalIRTensorAndTransforms` 应通过：验证新增 tensor 语义与 transform op 闭环。  
2. `TestIRValidatorRejectsIllegalGraph` 应通过：非法图需被明确拒绝。  
3. `CompilerPipeline::Run` 正常路径应保持可运行；非法图注入时应在 validator 阶段失败并打印错误。  
4. Lowering 输出需包含：
   - `nn.reshape / nn.shard / nn.reshard`
   - `dtype/shape`
   - transform attributes  
5. 现有旧流程回归不应退化（原有 transpose/rewrite/distribution/schedule/dot 测试仍可运行）。
