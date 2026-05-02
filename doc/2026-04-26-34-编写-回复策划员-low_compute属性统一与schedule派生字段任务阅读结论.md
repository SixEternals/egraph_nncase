# 2026-04-26-34 编写：回复策划员-low compute 属性统一与 schedule 派生字段任务阅读结论

## 1. 任务理解

本轮继续沿 low verifier / legality 主线收口，不扩 runtime，不做完整 schedule 执行系统。

我将按任务单顺序处理三件事：

1. 抽 `nn.low.matmul / nn.low.add / nn.low.exp` 的 compute 公共属性校验 helper；
2. 选择一个最小 schedule 派生字段，仅在 `nn.low.matmul` 建立低层契约；
3. 补一条链路级负例，确保失败稳定落在 `nn.high->nn.low legality failed: post-lowering verify failed`。

## 2. 本轮选型判断

### 2.1 low compute 公共 helper

公共 helper 只统一 compute op 共享的低层属性边界，不吞掉各 op 自身语义：

- 继续复用已有 `VerifyLowCommonTensorOp(...)` 做 `result_id / buffer / shape / dtype / layout / domain` 基础检查；
- 新 helper 统一处理 compute 侧可选属性的允许范围：
  - `distribution`
  - `tile_m / tile_n / tile_k`
  - 新增的 schedule 派生字段
- `matmul/add/exp` 仍分别保留张量 rank、shape、buffer 绑定等语义检查。

### 2.2 schedule 派生字段

本轮采用 `pipeline_stage`，不采用 `local_tile_class`。

原因：

1. `pipeline_stage` 更容易静态白名单校验；
2. 不需要从 tile 大小再做额外分类推断；
3. 更适合作为“先承载、先校验、不驱动执行”的最小字段。

本轮边界：

- 仅允许 `pipeline_stage` 出现在 `nn.low.matmul`；
- 白名单先收成字符串枚举；
- lowering 不自动生成该字段，只允许从 high op 透传后在 low verifier 校验承载合法性。

## 3. 实施计划

1. 先补阅读结论文档与总览索引；
2. 在 `src/mlir/nn_dialect.cpp` 增加 low compute 公共 helper，并接入 `matmul/add/exp`；
3. 给 `nn.low.matmul` 增加 `pipeline_stage` 白名单验证，并禁止落到 `add/exp`；
4. 在 `tests/test_main.cpp` 补正负例与链路级负例；
5. 运行 `xmake --root` 与 `xmake run --root egraph_nncase_tests`；
6. 写交付回执文档。

## 4. 预期验收点

1. compute 公共属性由单点 helper 承接；
2. `matmul/add/exp` 既有主路径不回归；
3. `pipeline_stage` 合法值可通过，非法值/落错位置可稳定拒绝；
4. 至少一条链路级负例稳定命中 low verify 主线。
