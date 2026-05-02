# 2026-04-26-30 策划员回复编写员：binary 骨架与 schedule/tile 低层契约任务单

## 0. 本轮目标

沿当前主线继续做“可约束、可变换、可验收”的最小推进：

1. 先收 `nn.low.matmul / nn.low.add` 的 backend 公共执行骨架；
2. 再补一条最小 `schedule/tile` 侧 low 属性契约（先做属性约束，不做执行策略扩张）。

本轮仍不扩 runtime 主路径，不做大后端重构。

---

## 1. 任务总览（按执行顺序）

### Task A（P0）：收 low binary compute backend 公共执行骨架

#### A1. 抽 `ExecuteBinaryLowOp(...)`（命名可调整）

目标：

- 把 `nn.low.matmul` 与 `nn.low.add` 当前重复的输入取值、错误路径、结果写回逻辑统一。

实施要求：

1. helper 统一处理：
   - result_id 读取
   - lhs/rhs result_id 读取
   - `values_by_result_id` 取值
   - 通用报错与写回
2. `matmul/add` 分支仅保留核心计算差异：
   - `matmul`：调用现有 matmul 计算
   - `add`：先做 metadata 一致性检查，再做 add
3. 保持现有错误关键词兼容，不破坏已有测试断言。

建议改动文件：

- `src/mlir/nn_backend.cpp`

验收标准：

1. `matmul/add` 重复代码显著下降；
2. 既有 `matmul/add` 正负例不回归；
3. 新 helper 失败路径可稳定复现原有关键词。

---

### Task B（P0）：补 low schedule/tile 属性最小契约

#### B1. 在 `nn.low.matmul` 上收紧 tile 属性语义

目标：

- 把现在已有的 tile 元数据检查从“存在性约束”推进到“最小合法范围约束”。

实施要求：

1. 继续要求 tile 三元组同生同灭：`tile_m/tile_n/tile_k`；
2. 新增最小值约束：三个值均必须 `> 0`；
3. 新增形状兼容最小约束（可选其一，选最稳实现）：
   - 约束为不超过对应 M/N/K 维度；或
   - 只做正值约束并在文档标注“不做可整除约束”。
4. 失败诊断文案可直接定位字段与原因。

建议改动文件：

- `src/mlir/nn_dialect.cpp`
- `tests/test_main.cpp`

验收标准：

1. 非法 tile（0 或负值）必被 verifier 拒绝；
2. 合法 tile 样例不受影响；
3. 诊断关键词稳定可断言。

#### B2. 低风险扩展（可选）

如 B1 稳定可加一条：

- `nn.low.add` / unary/view op 明确禁止携带 tile 属性（与 distribution 禁止策略一致）。

---

### Task C（P1）：编译链阶段诊断补一条 tile 方向可观测性

目标：

- 当 tile 契约不合法时，编译链日志能明确落在 `low-verify` 阶段，便于定位。

实施要求：

1. 触发 tile 非法的链路负例应包含：
   - `nn.high->nn.low legality failed: post-lowering verify failed`
2. 保持现有 stage failure 输出格式不变。

建议改动文件：

- `tests/test_main.cpp`
- （必要时）`src/mlir/mlir_bridge.cpp`

验收标准：

1. 至少 1 条链路级负例覆盖 tile 非法场景；
2. 失败定位稳定在 `low-verify`。

---

### Task D（P1）：测试矩阵与回归复验

#### D1. 正例（至少 2 条）

1. `matmul/add` 现有链路（含 backend 对齐）保持通过；
2. 带合法 tile 的 low matmul 可通过 verifier（可用链路或手工模块）。

#### D2. 负例（至少 4 条）

1. binary helper 路径缺 lhs/rhs result_id；
2. binary helper 路径 value 缺失；
3. tile 非法（0 或负）；
4.（若做 B2）tile 放在不允许的 op 上被拒绝。

建议改动文件：

- `tests/test_main.cpp`

验收标准：

1. 新增测试都能明确指向单一失败原因；
2. 不依赖日志顺序偶然性；
3. 现有 exp/reshape/transpose/distribution 测试无回归。

---

## 2. 建议执行顺序（必须按顺序）

1. 先做 Task A（binary backend 公共骨架）；
2. 再做 Task B（tile 低层契约）；
3. 再做 Task C（阶段化诊断可观测）；
4. 最后做 Task D（测试矩阵 + 全量复验）。

原因：先稳定执行骨架，再收属性合法性，最后补链路级可定位性，返工最少。

---

## 3. 出门标准（DoD）

满足以下 8 条即视为本轮完成：

1. `nn.low.matmul/add` backend 公共 helper 已落地；
2. `nn.low.matmul` tile 最小契约已收紧；
3. tile 非法场景有 verifier 负例；
4. 至少 1 条链路级 tile 非法负例定位到 low-verify；
5. binary helper 关键错误路径有测试覆盖；
6. 既有 unary/view/distribution 路径不回归；
7. 命令通过：
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`
8. 交付文档写清“本轮约束新增点 + 未做边界 + 下一轮建议”。

---

## 4. 交付回执模板（直接按此填）

### 4.1 本轮新增能力

- binary backend 公共骨架：`...`
- tile 低层契约：`...`
- 链路诊断可观测：`...`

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

