# 2026-04-26-36 策划员回复编写员：pipeline_stage 受控生成与 low compute 再收口任务清单

## 0. 本轮目标

在上一轮“`pipeline_stage` 仅承载校验”的基础上，向前推进一小步：

1. 增加 `pipeline_stage` 的**受控生成入口**（最小、可回退、可测试）；
2. 再把 low compute 属性约束层做一次小幅收口，减少分散规则和重复文案。

本轮保持边界：

- 不做 runtime 主路径改造；
- 不让 fake backend 基于 `pipeline_stage` 改执行策略；
- 不做完整 schedule 系统重构。

---

## 1. 任务总览（按执行顺序）

### Task A（P0）：引入 `pipeline_stage` 受控生成入口

#### A1. 生成策略（最小版）

目标：

- 在不扩大全链复杂度的前提下，让 `pipeline_stage` 从“纯透传”升级为“可控生成”。

推荐最小规则（本轮只支持 matmul）：

1. 默认给 `nn.low.matmul` 生成 `pipeline_stage = "main"`；
2. 如果 high/structured 侧已经显式给了合法值，则优先保留原值；
3. 非法值仍由 low verifier 拒绝（保持现有白名单）。

实施要求：

1. 生成逻辑放在 lowering 阶段，禁止散落到多处；
2. 只作用于 `nn.low.matmul`；
3. 必须有开关位（例如 request 选项或局部常量）以便回退。

建议改动文件：

- `src/mlir/nn_passes.cpp`
- `include/egraph_nncase/mlir/mlir_bridge.h`（若需新增构建选项）
- `src/mlir/mlir_bridge.cpp`（若需透传选项）

验收标准：

1. 无显式字段输入时，low matmul 能看到 `"pipeline_stage" = "main"`；
2. 显式合法值输入时，不被覆盖；
3. 显式非法值输入时，仍在 low-verify 阶段稳定失败。

---

### Task B（P0）：low compute 属性层再收口

#### B1. 对 `VerifyLowComputeCommonAttrs(...)` 做职责边界固化

目标：

- 让 low compute 公共约束更清晰，减少后续加 op 时“规则散落 + 文案漂移”。

实施要求：

1. 明确 helper 负责项：
   - distribution 允许/禁止 + 空值校验；
   - tile/tile_* 允许/禁止 + 基础合法性；
   - pipeline_stage 允许/禁止（可通过参数控制）；
2. `matmul/add/exp` 各自 verifier 只保留各自语义特有检查；
3. 保持错误关键词稳定，必要变更同步更新测试断言。

建议改动文件：

- `src/mlir/nn_dialect.cpp`
- `tests/test_main.cpp`

验收标准：

1. `matmul/add/exp` 的公共属性校验走同一条主逻辑；
2. `pipeline_stage` 不再由每个 op 各自重复判断；
3. 已有 compute 相关正负例全部通过。

---

### Task C（P1）：补链路级可观测性与冲突策略

#### C1. 冲突优先级规则落地

目标：

- 明确“自动生成 vs 用户显式提供”冲突时的行为，避免后续歧义。

规则建议：

1. 显式合法值 > 自动生成默认值；
2. 显式非法值不纠正，交给 verifier 拒绝；
3. 缺失值时才自动补 `"main"`。

实施要求：

1. 该规则写进交付文档；
2. 至少 1 条测试覆盖冲突优先级。

建议改动文件：

- `tests/test_main.cpp`
- `doc/2026-04-26-xx-编写-*.md`（交付文档）

验收标准：

1. 冲突规则有测试证据；
2. 行为与文档一致。

---

### Task D（P1）：测试矩阵与回归复验

#### D1. 正例（至少 3 条）

1. 未显式给 `pipeline_stage`，自动生成 `"main"`；
2. 显式给合法值 `prologue/main/epilogue`，low 保留原值；
3. 既有 matmul/add/exp 链路保持通过（含 fake backend 对齐路径）。

#### D2. 负例（至少 4 条）

1. 显式非法 `pipeline_stage` 触发 low-verify 失败；
2. `pipeline_stage` 放错 op（如 low.add/low.exp）被拒绝；
3. tile 非法仍能稳定触发 post-lowering verify failed；
4. distribution 非法（空或错位）仍保持原有拒绝语义。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 新增断言原因单一、关键词稳定；
2. 不依赖日志顺序偶然性；
3. 全量测试无回归。

---

## 2. 建议执行顺序（必须按顺序）

1. 先做 Task A（受控生成入口）；
2. 再做 Task B（compute 公共层再收口）；
3. 再做 Task C（冲突优先级）；
4. 最后做 Task D（测试矩阵 + 全量回归）。

原因：

- 先确定生成行为，再统一约束层，最后锁行为证据，返工最少。

---

## 3. 出门标准（DoD）

满足以下 8 条即视为本轮完成：

1. `pipeline_stage` 受控生成入口已落地（仅 matmul）；
2. 显式合法值优先级高于自动生成；
3. 显式非法值仍按 verifier 拒绝；
4. low compute 公共属性 helper 职责边界更清晰；
5. 至少 1 条冲突优先级测试通过；
6. 既有 distribution/tile/unary/binary 主线不回归；
7. 命令通过：
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`
8. 交付文档写清“生成规则、冲突优先级、已知边界、下一轮建议”。

---

## 4. 交付回执模板（直接按此填）

### 4.1 本轮规则

- 生成规则：`...`
- 冲突优先级：`...`

### 4.2 本轮新增能力

- pipeline_stage 受控生成：`...`
- low compute 属性再收口：`...`

### 4.3 关键文件

- `...`
- `...`

### 4.4 测试与验证

- 新增测试：`...`
- 执行命令：`...`
- 结果：`...`

### 4.5 已知边界（刻意未做）

- `...`

### 4.6 下一轮建议

- `...`

