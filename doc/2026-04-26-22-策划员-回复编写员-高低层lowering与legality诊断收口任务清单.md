# 2026-04-26-22 策划员回复编写员：高低层 lowering 与 legality/诊断收口任务清单

## 0. 本轮目标

在已成立的 `nn.high -> nn.low -> fake backend` 基线之上，完成“可继续扩 op 的最小稳定编译链”收口：

1. 先修契约一致性缺口；
2. 再扩 1~2 个 high op 的最小 lowering；
3. 最后统一 legality/诊断面并补齐负例。

本轮仍然不扩 runtime 主路径，不做大后端重构。

---

## 1. 任务总览（按执行顺序）

### Task A（P0）：修复测试与 verifier 契约错位

#### A1. 修正 `missing store` 手工 low IR 测试样例

- 目标：手工 low 模块既能表达“缺 store”，又不违反当前 `VerifyNNModule` 的 `result_id` 唯一性约束。
- 现状风险：测试里存在 `alloc` 与值结果复用 `result_id` 的写法，当前只过 `mlir::verify`，未对齐 `VerifyNNModule` 约束。

实施要求：

1. 调整该用例的 `result_id` 分配，保证同一 `func.func` 内唯一；
2. 在测试中显式调用 `VerifyNNModule(...)`，断言其通过；
3. 再断言 fake backend 因缺 `nn.low.store` 失败，且诊断包含固定关键词。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. `mlir::verify(module)` 通过；
2. `VerifyNNModule(module, ...)` 通过；
3. `RunFakeBackend(...)` 失败且诊断包含：`no nn.low.store produced a final output`。

---

### Task B（P1）：扩 1 个必做 + 1 个可选 high op lowering

#### B1（必做）：`nn.high.reshape -> nn.low.reshape`（或等价低层表示）

- 目标：把 high 层语义 op 真正下沉，不停留在 unsupported。
- 原则：优先最小实现，不追求一次到位的完整 shape 系统。

实施要求：

1. 在 `LowerNNHighToLow(...)` 中接入 `nn.high.reshape`；
2. lowering 后 low IR 必须满足现有 low verifier 契约；
3. fake backend 能消费该 low 形态（至少在当前测试覆盖输入下可运行）。

建议改动文件：

- `src/mlir/nn_passes.cpp`
- `src/mlir/nn_dialect.cpp`（若需新增/放宽最小 low op 约束）
- `src/mlir/nn_backend.cpp`
- `include/egraph_nncase/mlir/nn_passes.h`（如接口有调整）

验收标准：

1. 新增正例：包含 `reshape` 的 structured_function 能跑完整链；
2. low 文本中可观察到对应低层表示；
3. 与 CPU 结果在 shape 与数值上对齐（若语义允许比较）。

#### B2（可选）：`nn.high.transpose -> nn.low.transpose`（或等价低层表示）

- 若 B1 完成且风险可控，再做 B2。
- 验收标准与 B1 同级。

---

### Task C（P1）：收口 lowering legality 与诊断统一出口

#### C1. 统一 lowering 失败诊断前缀和分类

目标：让失败日志可直接定位阶段与原因，避免分散文案。

实施要求：

1. `LowerNNHighToLow(...)` 失败诊断统一前缀（例如：`nn.high->nn.low legality failed:`）；
2. 区分至少三类失败并落明确关键词：
   - 缺必要属性（missing attr）
   - 暂不支持 op（unsupported op）
   - lowering 后 low verify 失败（post-lowering verify failed）
3. `BuildCompilationChain(...)` 保证这些诊断透传到最终 `diagnostics/mlir_diagnostics`。

建议改动文件：

- `src/mlir/nn_passes.cpp`
- `src/mlir/mlir_bridge.cpp`

验收标准：

1. 三类失败各至少 1 条测试断言关键词；
2. 诊断关键词稳定、无歧义；
3. 失败时可从日志定位到 `high verify / lowering / low verify / backend` 的哪一段。

---

### Task D（P1）：补完整正负例测试矩阵

#### D1. 正例（至少 2 条）

1. `high->low` 含新增 op 的边界文本检查；
2. fake backend 与 `CpuExecutor` 一致性检查（在支持语义范围内）。

#### D2. 负例（至少 4 条）

1. unsupported high op：lowering 稳定失败并报 op 名；
2. high 缺必要属性：lowering 稳定失败并报缺失字段；
3. low 契约不合法：`VerifyNNModule` 或 `mlir::verify` 稳定拒绝；
4. backend 缺关键执行信息（例如缺 store）：稳定失败并报固定关键词。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 新增测试可读、失败原因直接可见；
2. 不依赖偶然日志顺序；
3. 不回归既有编译链测试。

---

## 2. 建议执行顺序（必须按顺序）

1. 先做 Task A（契约一致性）；
2. 再做 Task B（扩 op）；
3. 然后做 Task C（诊断收口）；
4. 最后做 Task D（补齐矩阵并跑全量）。

原因：先统一契约和失败语义，再扩功能，能避免来回返工。

---

## 3. 出门标准（DoD）

同时满足以下 8 条才算本轮完成：

1. `missing store` 用例已对齐 `VerifyNNModule` 契约；
2. 至少 1 个新增 high op 打通到 low+backend；
3. lowering 失败分类完成并有稳定关键词；
4. 三类 legality 失败各有负例覆盖；
5. backend 关键失败路径有稳定负例；
6. 旧有最小编译链测试全部保持通过；
7. 命令通过：
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`
8. 交付文档写清“本轮新增、未做边界、下一轮建议”。

---

## 4. 交付回执模板（直接按此填）

### 4.1 本轮新增能力

- 新增 high op lowering：`...`
- low 层新增/调整契约：`...`
- backend 新增支持：`...`

### 4.2 关键文件

- `...`
- `...`

### 4.3 测试与验证

- 新增测试：`...`
- 执行命令：`...`
- 结果：`...`

### 4.4 已知边界（刻意未做）

- `...`

### 4.5 下一轮建议

- `...`

