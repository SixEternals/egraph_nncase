# 2026-04-26-38 编写：pipeline_stage 受控生成与 low compute 再收口交付

## 1. 4.1 本轮规则

- 生成规则：
  - 仅对 `nn.low.matmul` 生效；
  - 当 lowering 发现该 op 缺失 `pipeline_stage` 时，默认补 `pipeline_stage = "main"`；
  - 若 structured/high 侧已显式携带该字段，则保留原值，不做覆盖。

- 冲突优先级：
  - 显式合法值 > 自动生成默认值；
  - 显式非法值不纠正，继续交给 low verifier 拒绝；
  - 仅在缺失值时才自动补 `"main"`。

## 2. 4.2 本轮新增能力

- pipeline_stage 受控生成：
  - 在 lowering 阶段增加单点默认生成入口；
  - 新增请求开关，可关闭自动补值，便于回退；
  - 默认行为与显式值优先级均有链路级测试覆盖。

- low compute 属性再收口：
  - `VerifyLowComputeCommonAttrs(...)` 现在统一承接：
    - `distribution` 允许/禁止与空值校验；
    - `tile / tile_*` 允许/禁止与基础合法性；
    - `pipeline_stage` 允许/禁止与白名单校验；
  - `matmul/add/exp` verifier 只保留各自语义检查，不再各自重复判 `pipeline_stage`。

## 3. 4.3 关键文件

- `include/egraph_nncase/mlir/mlir_bridge.h`
- `include/egraph_nncase/mlir/nn_passes.h`
- `src/mlir/mlir_bridge.cpp`
- `src/mlir/nn_passes.cpp`
- `src/mlir/nn_dialect.cpp`
- `tests/test_main.cpp`

## 4. 4.4 测试与验证

- 新增测试：
  - `TestCompilationChainDefaultsPipelineStageOnLowMatMul`
  - `TestCompilationChainPreservesExplicitPipelineStageOnLowMatMul`
  - `TestCompilationChainCanDisablePipelineStageDefaulting`
  - 复用并保留上一轮：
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
  - 既有 distribution / tile / unary / binary / fake backend 主线未回归。

## 5. 4.5 已知边界（刻意未做）

- 本轮仍未从 `schedule_plan` 文本或调度候选语义中细分 `prologue/main/epilogue`；
- 默认生成策略固定为缺失即补 `"main"`，未做更细颗粒度推导；
- fake backend 仍不消费 `pipeline_stage`，该字段只承担 lowering 可观测性与 verifier 契约职责；
- 本轮只覆盖 `nn.low.matmul`，未铺开到其它 low compute op。

## 6. 4.6 下一轮建议

- 若继续沿最小 schedule 语义推进，可以把 `pipeline_stage` 的生成从“固定默认 main”升级为“基于已知 schedule/tile 信息的受控映射”；
- 若继续扩 low compute 家族，可以继续抽一层 `VerifyLowComputeOutputAllocBinding(...)`，把 `matmul/add/exp` 的 alloc/result buffer 绑定文案再统一一层。
