# 2026-04-26-42 编写：pipeline_stage 受控推导交付

## 1. 4.1 本轮规则

- 推导规则：
  - 仅对 `nn.low.matmul` 生效；
  - 当缺失显式 `pipeline_stage` 且 `tile_m/tile_n/tile_k` 与 `M/N/K` 都可得时：
    - 全部整除 -> `main`
    - 任一维存在边界块 -> `epilogue`
  - 本轮不自动推导 `prologue`，仍只接受显式承载。

- 回退策略：
  - 增加 `enable_pipeline_stage_derivation` 开关；
  - 增加 `fallback_to_main_on_pipeline_stage_derivation_failure` 开关；
  - 推导输入不足时：
    - 若回退开启且 `enable_pipeline_stage_defaulting=true`，写入 `main`
    - 若回退关闭，则不写入字段。

- 优先级规则：
  - 显式合法值 > 推导值；
  - 显式非法值不修正，交给 low verifier 拒绝；
  - 仅在缺失值时触发推导；
  - 关闭推导后，恢复上一轮“defaulting-only”旧模式。

## 2. 4.2 本轮新增能力

- 受控推导入口：
  - 在 `LowerNNHighToLow(...)` 内增加单点推导器；
  - 推导只依赖当前稳定可得的低层 matmul 形状与 tile 元信息；
  - 不散落到 runtime、backend 或其它 pass。

- 开关与透传：
  - `ModuleBuildRequest` 新增：
    - `enable_pipeline_stage_derivation`
    - `fallback_to_main_on_pipeline_stage_derivation_failure`
  - 参数已透传到 `mlir_bridge -> LowerNNHighToLow(...)`。

- 测试矩阵：
  - 覆盖了：
    - 推导 `main`
    - 推导 `epilogue`
    - 显式合法值优先
    - 显式非法值仍被拒绝
    - 关闭推导恢复旧模式
    - 推导输入不足时的回退 / 禁写

## 3. 4.3 关键文件

- `include/egraph_nncase/mlir/mlir_bridge.h`
- `include/egraph_nncase/mlir/nn_passes.h`
- `src/mlir/mlir_bridge.cpp`
- `src/mlir/nn_passes.cpp`
- `tests/test_main.cpp`

## 4. 4.4 测试与验证

- 新增测试：
  - `TestCompilationChainDerivesEpiloguePipelineStageOnBoundaryTile`
  - `TestCompilationChainDisablingDerivationRestoresOldDefaultMain`
  - `TestCompilationChainFallsBackToMainWhenDerivationInputMissing`
  - `TestCompilationChainCanSuppressPipelineStageWhenDerivationInputMissing`
  - 以及沿用并扩展上一轮：
    - `TestCompilationChainDefaultsPipelineStageOnLowMatMul`
    - `TestCompilationChainPreservesExplicitPipelineStageOnLowMatMul`
    - `TestCompilationChainCanDisablePipelineStageDefaulting`
    - `TestCompilationChainRejectsIllegalPipelineStageAtLowVerify`

- 执行命令：
  - `xmake --root`
  - `xmake run --root egraph_nncase_tests`

- 结果：
  - 构建通过；
  - 测试通过；
  - 既有 distribution / tile / unary / binary / legality / fake backend 主线未回归。

## 5. 4.5 已知边界（刻意未做）

- 本轮未从 `schedule_plan` 文本做协议解析推导；
- 本轮不自动推导 `prologue`；
- 推导仍只覆盖 `nn.low.matmul`；
- fake backend 仍不消费 `pipeline_stage`，它只承担 verifier / lowering 可观测性角色。

## 6. 4.6 下一轮建议

- 若要继续深化 schedule 语义，可在保持单点 lowering 的前提下，把 `prologue` 推导建立在更明确的上游阶段标志上，而不是从 tile 关系硬猜；
- 若后续 compute op 继续扩展，可把“derive/fallback policy”抽成更显式的 lowering helper，避免 matmul 之外再次出现分散实现。
