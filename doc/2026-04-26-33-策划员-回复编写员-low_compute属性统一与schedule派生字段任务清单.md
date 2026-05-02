# 2026-04-26-33 策划员回复编写员：low compute 属性统一与 schedule 派生字段任务清单

## 0. 本轮目标

在现有 low unary/view 与 binary backend 骨架已收口的基础上，继续做两件最小但高价值的事：

1. 统一 low compute 属性契约（先收 verifier 语义边界）；
2. 增加一个最小 schedule 派生字段的 low 层约束（先静态可校验，不改执行策略）。

本轮继续保持：

- 不扩 runtime 主路径；
- 不做完整 schedule 执行系统；
- 不把 fake backend 变成策略驱动后端。

---

## 1. 任务总览（按执行顺序）

### Task A（P0）：统一 low compute 属性契约

#### A1. 抽 `VerifyLowComputeCommonAttrs(...)`（命名可调整）

目标：

- 把 `nn.low.matmul / nn.low.add / nn.low.exp` 这类 compute op 的通用属性校验收敛成一个 helper，减少重复约束与分叉文案。

建议收敛的公共项：

1. `result_id` / `buffer` / `shape` / `dtype` / `layout` / `domain` 的最小一致性入口；
2. `distribution` / `tile_*` 这类“可选 compute 属性”的允许范围；
3. 统一错误前缀或错误句式，避免同类问题多套文案。

实施要求：

1. helper 只做公共约束，不吞掉各 op 的语义差异检查；
2. `matmul/add/exp` 各自保留最关键语义校验；
3. 现有测试关键词尽量兼容（必要调整需同步更新断言）。

建议改动文件：

- `src/mlir/nn_dialect.cpp`
- `tests/test_main.cpp`

验收标准：

1. compute op 的公共属性检查由单点 helper 统一承接；
2. 既有 `matmul/add/exp` 正负例不回归；
3. 错误文案可稳定断言。

---

### Task B（P0）：补一个最小 schedule 派生字段低层约束

#### B1. 推荐字段：`pipeline_stage`（或 `local_tile_class`，二选一）

目标：

- 引入一个“来自 schedule 语义但不驱动执行”的最小派生字段，先用于 low verifier 契约与链路可观测性。

推荐选型（优先）：

1. `pipeline_stage`（字符串枚举，如 `prologue/main/epilogue`）；
2. 或 `local_tile_class`（字符串枚举，如 `small/medium/large`）。

实施要求：

1. 仅允许该字段出现在 `nn.low.matmul`（本轮不要铺开所有 op）；
2. 字段值必须在白名单内；
3. 对非法字段值、字段落错位置给稳定 verifier 拒绝；
4. lowering 若产生该字段，必须文档化来源；若不产生，也要给出明确“不自动生成，仅校验承载”的说明。

建议改动文件：

- `src/mlir/nn_dialect.cpp`
- `src/mlir/nn_passes.cpp`（若需在 lowering 时透传/生成）
- `tests/test_main.cpp`

验收标准：

1. 至少 1 条正例：`nn.low.matmul` 携带合法字段可通过；
2. 至少 2 条负例：
   - 字段值非法；
   - 字段落在不允许 op 上；
3. 错误信息可直接定位字段问题。

---

### Task C（P1）：链路级可观测性补强

#### C1. 编译链负例覆盖 schedule 派生字段非法场景

目标：

- 当 schedule 派生字段不合法时，链路失败稳定落在 low-verify，并继续沿用现有 legality 诊断主线。

实施要求：

1. 新增至少 1 条链路级负例，断言：
   - `nn.high->nn.low legality failed: post-lowering verify failed`
2. 如需新增具体字段错误关键词，也需同时断言字段名。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 能稳定复现 low-verify 阶段失败；
2. 失败原因与字段问题绑定清晰。

---

### Task D（P1）：测试矩阵与回归复验

#### D1. 正例（至少 2 条）

1. low compute 统一 helper 改造后，`matmul/add/exp` 主路径保持通过；
2. schedule 派生字段合法样例通过 low verifier（手工 low IR 或链路样例）。

#### D2. 负例（至少 4 条）

1. compute 公共属性缺失/非法；
2. 派生字段值非法；
3. 派生字段放错 op；
4. 链路级 low-verify 定位负例。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 新增测试断言原因单一、语义清晰；
2. 不依赖日志顺序偶然性；
3. 已有 unary/view/binary/distribution/tile 相关测试不回归。

---

## 2. 建议执行顺序（必须按顺序）

1. 先做 Task A（compute 属性统一）；
2. 再做 Task B（schedule 派生字段契约）；
3. 再做 Task C（链路级可观测）；
4. 最后做 Task D（全量矩阵 + 回归）。

原因：

- 先统一底层属性规则，再加新字段，能减少重复返工和文案漂移。

---

## 3. 出门标准（DoD）

满足以下 8 条即视为本轮完成：

1. low compute 公共属性 helper 已落地；
2. `matmul/add/exp` 复用公共契约且语义检查不丢；
3. 一个最小 schedule 派生字段契约已建立；
4. 字段正例至少 1 条、字段负例至少 2 条；
5. 至少 1 条链路级字段非法负例定位到 low-verify；
6. legality 主线诊断保持稳定；
7. 命令通过：
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`
8. 交付文档写清“字段选型理由 + 当前边界 + 下一轮建议”。

---

## 4. 交付回执模板（直接按此填）

### 4.1 本轮选型

- schedule 派生字段：`...`
- 选型理由：`...`

### 4.2 本轮新增能力

- low compute 属性统一：`...`
- 派生字段低层契约：`...`
- 链路可观测性补强：`...`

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

