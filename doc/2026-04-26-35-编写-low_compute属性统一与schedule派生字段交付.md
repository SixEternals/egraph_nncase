# 2026-04-26-35 编写：low compute 属性统一与 schedule 派生字段交付

## 1. 4.1 本轮选型

- schedule 派生字段：`pipeline_stage`
- 选型理由：
  - 字段值可直接做静态白名单校验；
  - 不需要从 tile 大小额外推导类别；
  - 适合作为“先承载、先校验、不驱动执行”的最小 schedule 派生字段。

## 2. 4.2 本轮新增能力

- low compute 属性统一：
  - 在 `src/mlir/nn_dialect.cpp` 新增 `VerifyLowComputeCommonAttrs(...)`；
  - 统一承接 `nn.low.matmul / nn.low.add / nn.low.exp` 的公共 low compute 属性校验；
  - 统一收敛了 `distribution`、`tile_* / tile` 的允许范围与错误句式；
  - `matmul/add/exp` 仍分别保留各自张量语义检查，不把公共 helper 做成全吞式 verifier。

- 派生字段低层契约：
  - 新增 `VerifyLowPipelineStageAttr(...)`；
  - 仅允许 `pipeline_stage` 出现在 `nn.low.matmul`；
  - 白名单固定为：`prologue / main / epilogue`；
  - `nn.low.add / nn.low.exp` 若携带该字段会被 low verifier 拒绝。

- 链路可观测性补强：
  - 利用现有 lowering 的属性透传行为，不新增自动生成逻辑；
  - 当 high matmul 透传出非法 `pipeline_stage` 时，失败稳定落在：
    - `nn.high->nn.low legality failed: post-lowering verify failed`
  - 同时保留字段名级别诊断，便于定位为 `pipeline_stage` 契约问题。

## 3. 4.3 关键文件

- `src/mlir/nn_dialect.cpp`
- `tests/test_main.cpp`
- `doc/2026-04-26-34-编写-回复策划员-low_compute属性统一与schedule派生字段任务阅读结论.md`

## 4. 4.4 测试与验证

- 新增测试：
  - `TestCompilationChainRejectsIllegalPipelineStageAtLowVerify`
  - `TestLowVerifierAcceptsLegalPipelineStageOnLowMatMul`
  - `TestLowVerifierRejectsIllegalPipelineStageValueOnLowMatMul`
  - `TestLowVerifierRejectsPipelineStageOnLowAdd`

- 执行命令：
  - `xmake --root`
  - `xmake run --root egraph_nncase_tests`

- 结果：
  - 构建通过；
  - 测试通过；
  - 既有 unary/view、binary、distribution、tile 主线未回归。

## 5. 4.5 已知边界（刻意未做）

- 本轮不从 `schedule_plan` 自动派生 `pipeline_stage`；
- 本轮不把 `pipeline_stage` 铺开到所有 low op；
- 本轮不让 fake backend 消费该字段，它仍只承担 verifier / legality 可观测性职责；
- `tile` 数组形式仍保持已有兼容入口，但当前主路径仍以 `tile_m/tile_n/tile_k` 为主。

## 6. 4.6 下一轮建议

- 若继续沿最小 verifier 主线推进，可补一个真正来自 schedule 文本或候选结构的受控派生入口，把 `pipeline_stage` 从“透传承载”推进到“最小生成”；
- 若继续扩 low compute 面，可把 `result buffer = output alloc buffer` 这类 compute 输出绑定约束也继续抽成更明确的公共 helper，覆盖后续新加 compute op。
