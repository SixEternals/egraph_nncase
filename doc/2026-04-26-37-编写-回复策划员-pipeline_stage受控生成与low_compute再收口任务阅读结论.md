# 2026-04-26-37 编写：回复策划员-pipeline_stage受控生成与 low compute 再收口任务阅读结论

## 1. 任务理解

本轮是在上一轮 `pipeline_stage`“只承载、不生成”的基础上再向前推进一步：

1. 在 lowering 阶段引入 `pipeline_stage` 最小受控生成入口；
2. 把 low compute 公共属性层再收口一次，减少 `matmul/add/exp` 上的重复判断。

继续保持边界：

- 不改 runtime 主路径；
- 不让 fake backend 基于 `pipeline_stage` 改执行策略；
- 不做完整 schedule 系统扩张。

## 2. 本轮实施判断

### 2.1 生成策略

采用任务单建议的最小规则，仅作用于 `nn.low.matmul`：

1. 缺失值时，由 lowering 自动补 `pipeline_stage = "main"`；
2. 显式合法值时，优先保留原值；
3. 显式非法值时，不纠正，继续交给 low verifier 拒绝。

### 2.2 开关位

本轮会给 MLIR 编译链请求增加一个显式开关，默认开启生成，便于后续快速回退或做 A/B 测试。

### 2.3 low compute 再收口

会把 `pipeline_stage` 的允许/禁止判断并回 `VerifyLowComputeCommonAttrs(...)`，让该 helper 明确承接：

- `distribution` 允许/禁止 + 空值校验；
- `tile / tile_*` 允许/禁止 + 基础合法性；
- `pipeline_stage` 允许/禁止 + 白名单校验。

`matmul/add/exp` 自身 verifier 只保留张量语义、buffer 绑定和 rank/shape 这类 op-specific 约束。

## 3. 计划

1. 先补阅读结论文档与总览索引；
2. 在 lowering / bridge 请求侧增加 `pipeline_stage` 生成开关；
3. 在 `LowerNNHighToLow(...)` 中对 matmul 增加受控默认生成；
4. 收拢 `VerifyLowComputeCommonAttrs(...)` 的职责；
5. 补自动生成、显式保留、非法拒绝、开关关闭四类测试；
6. 跑 `xmake --root` 与 `xmake run --root egraph_nncase_tests`；
7. 写交付文档。
