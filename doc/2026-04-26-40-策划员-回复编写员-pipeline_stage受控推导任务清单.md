# 2026-04-26-40 策划员回复编写员：pipeline_stage 受控推导任务清单

## 0. 本轮目标

把 `pipeline_stage` 从“缺失默认补 `main`”推进为“基于已有 low schedule/tile 信息的受控推导”，并保证可回退、可测试、可定位。

---

## 1. 任务总览（按执行顺序）

### Task A（P0）：落地受控推导入口（仅 matmul）

#### A1. 在 lowering 单点实现推导器

目标：

- 仅对 `nn.high.matmul -> nn.low.matmul` 生效；
- 在无显式 `pipeline_stage` 时执行推导。

实施要求：

1. 推导器放在 `LowerNNHighToLow(...)` 同一逻辑域，避免多处散落；
2. 输入仅使用当前已稳定可得的信息（优先 tile 与 M/N/K）；
3. 推导结果限定白名单：`prologue/main/epilogue`；
4. 暂不扩到 add/exp。

建议改动文件：

- `src/mlir/nn_passes.cpp`

验收标准：

1. 无显式值时可生成阶段字段；
2. 显式值仍保留；
3. 行为不破坏现有 `distribution/tile` 透传。

---

### Task B（P0）：开关与回退策略

#### B1. 新增/扩展受控推导开关

目标：

- 让新行为可灰度、可回退。

实施要求：

1. 保留现有 `enable_pipeline_stage_defaulting` 兼容语义；
2. 新增一个受控推导开关（可命名为 `enable_pipeline_stage_derivation`）；
3. 新增“推导失败回退”策略（建议 `fallback_to_main=true`，可配置）。

建议改动文件：

- `include/egraph_nncase/mlir/mlir_bridge.h`
- `src/mlir/mlir_bridge.cpp`
- `include/egraph_nncase/mlir/nn_passes.h`
- `src/mlir/nn_passes.cpp`

验收标准：

1. 开关关闭时退回旧行为；
2. 推导失败时按策略稳定回退；
3. 参数透传链条无断点。

---

### Task C（P1）：优先级规则固化

#### C1. 固化三条规则并写成测试

规则：

1. 显式合法值 > 推导值；
2. 显式非法值不修正，交由 low verify 拒绝；
3. 仅在缺失时触发推导；推导失败按回退策略处理。

建议改动文件：

- `tests/test_main.cpp`
- `doc/2026-04-26-xx-编写-*.md`

验收标准：

1. 每条规则至少 1 条测试；
2. 断言具备字段级诊断关键词。

---

### Task D（P1）：测试矩阵补齐

#### D1. 正例（至少 3 条）

1. 缺失值触发受控推导并成功生成；
2. 显式合法值（例如 `prologue`）保留；
3. 关闭推导开关后不执行新逻辑。

#### D2. 负例（至少 4 条）

1. 显式非法值（如 `middle`）-> low verify 拒绝；
2. `pipeline_stage` 放错 op（low.add/low.exp）-> verifier 拒绝；
3. 推导输入不足时回退行为与配置一致；
4. 链路失败仍稳定定位到 `post-lowering verify failed`（当场景应失败时）。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 新增断言原因单一、可读；
2. 不依赖日志顺序；
3. 既有测试不回归。

---

## 2. 建议执行顺序（必须按顺序）

1. 先做 Task A（单点推导器）；
2. 再做 Task B（开关与回退）；
3. 再做 Task C（优先级规则测试）；
4. 最后做 Task D（矩阵与全量回归）。

---

## 3. 出门标准（DoD）

满足以下 8 条即视为本轮完成：

1. `pipeline_stage` 受控推导入口已落地（仅 matmul）；
2. 显式值优先级规则生效；
3. 非法显式值仍由 low verify 拒绝；
4. 推导开关与回退策略可用；
5. 至少 1 条链路级行为验证推导路径；
6. distribution/tile/unary/binary 主线不回归；
7. 命令通过：
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`
8. 交付文档写清“推导规则 + 回退策略 + 已知边界”。

---

## 4. 交付回执模板（直接按此填）

### 4.1 本轮规则

- 推导规则：`...`
- 回退策略：`...`
- 优先级规则：`...`

### 4.2 本轮新增能力

- 受控推导入口：`...`
- 开关与透传：`...`
- 测试矩阵：`...`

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

