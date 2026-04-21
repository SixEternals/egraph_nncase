# 2026-04-21 编写：Lowering 层结构化落地与 extract 回填报告

## 1. 本次目标

按以下两份文档执行：

1. `doc/2026-04-21-测试-Lowering层评审意见归档.md`
2. `doc/2026-04-21-测试-回复编写员-Lowering层落地指导意见.md`

本轮目标是把 lowering 从“字符串拼接主导”推进到“结构化 IR 主导”，并把 extract 选解真正接入 lowering 主路径。

## 2. 已完成改动

### 2.1 P0：结构化 IR 构建替代字符串拼接

在 lowering 层新增结构化产物模型（并保留字符串 dump）：

- `LoweredStructuredAttribute`
- `LoweredStructuredOp`
- `LoweredStructuredFunction`

`LoweringResult` 新增 `structured_function`，作为结构化 lowering 的一等输出；`lowered_ir` 继续作为可观测文本输出。

### 2.2 P0：extract 选解作为 lowering 主输入

`LoweringRequest` 新增：

- `selected_egraph`
- `selected_node_index`

lowering 主路径优先使用 selected eclass 解进行物化；未选候选不进入主执行 IR，仅作为诊断信息处理。

同时在 `src/pipeline.cpp` 中，已将：

- `egraph`
- `extracted.selected_node_index`

回填到 lowering request，完成 pipeline 端真实接线。

### 2.3 P1：distribution/schedule 语义最小物化

在结构化 lowering 中，对 `MatMul` 路径新增最小执行结构 op：

- `nn.exec.distribution`（来自 distribution plan）
- `nn.exec.tile_loop`（从 `schedule_plan` 解析 `tile=mxnxk`）

这两项不再是纯注释文本，而是进入结构化 op 序列并参与最终 IR 生成。

## 3. 兼容策略

保留原有兼容行为：

1. `LowerToCpu` 接口不变。
2. `lowered_ir` 文本输出仍保留。
3. `emit_logical_mapping` 逻辑图路径仍可用（在未提供 selected 解时回退）。

同时新增行为：

1. 提供 selected 解时，优先走 selected lowering。
2. 结构化结果 `structured_function` 始终可供后续 pass/转换继续使用。

## 4. 测试代码补充（供测试角色执行）

`tests/test_main.cpp` 已补：

1. `TestLoweringUsesSelectedExtractGraph`
   - 验证 lowering 只物化 selected 候选；
   - 验证 unselected 候选不进入执行 IR；
   - 验证 `nn.exec.distribution` / `nn.exec.tile_loop` 已物化；
   - 验证关键语义属性（layout/sbp）保留。
2. `TestLogicalIRTensorAndTransforms` 增加结构化输出断言（`structured_function.ops` 非空）。

## 5. 变更文件

- `include/egraph_nncase/lowering/lowering_pipeline.h`
- `src/lowering/lowering_pipeline.cpp`
- `src/pipeline.cpp`
- `tests/test_main.cpp`

## 6. 给测试角色的执行要点

1. 优先看 `TestLoweringUsesSelectedExtractGraph` 是否稳定通过。  
2. 重点确认 selected/unselected 分流行为是否符合预期。  
3. 检查 lowered 文本中执行结构 op 是否出现：
   - `nn.exec.distribution`
   - `nn.exec.tile_loop`
4. 回归确认 pipeline 端到端不回退（dot/selected dot 路径保持）。

> 按协作约定：本次编写侧未执行测试命令。
