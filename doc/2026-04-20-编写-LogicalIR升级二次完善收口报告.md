# 2026-04-20 编写：LogicalIR 升级二次完善收口报告

## 1. 对应任务来源

本轮按以下文档执行二次完善：

- `doc/2026-04-20-测试-回复编写员-LogicalIR升级二次完善交付文档.md`

目标聚焦：

1. 提升主流程 `IRValidator` 约束强度与可配置性。  
2. 打通 rewrite 新增候选的语义字段继承/推导。  
3. 补齐 `input_tensors` 贯通使用与负例测试。  

## 2. 本轮完成内容

### 2.1 P0：Pipeline Validator 策略增强与可配置化

文件：

- `include/egraph_nncase/pipeline.h`
- `src/pipeline.cpp`
- `include/egraph_nncase/ir/ir_validator.h`
- `src/ir/ir_validator.cpp`

落地：

1. 新增 `PipelineRunOptions`：
   - `enable_ir_validation`
   - `use_strict_validator_profile`
   - `emit_validation_errors`
   - `ir_validator_options`
2. `CompilerPipeline::Run` 接入可配置策略，默认走 stricter profile。  
3. strict profile 下自动提升约束：
   - `require_known_shape = true`
   - `require_known_dtype = true`
   - `require_input_tensors_for_non_input = true`
4. 失败日志保持结构化输出（`node/check/message`）。

### 2.2 P0：Frontend 主案例补齐 tensor 语义

文件：

- `src/frontend/frontend.cpp`

落地：

1. 新增 `AddInputWithTensor` 与统一 `AddNodeWithAttrs` 推导路径。  
2. 主案例（含 `BuildAttentionLikeSeedGraph`）输入与关键节点补齐 `shape/dtype`。  
3. 非输入节点统一写入 `input_tensors`，避免主流程语义稀疏。  
4. 其他前端案例（transpose/layout conflict 等）同步接入该语义构图路径。

### 2.3 P0：Rewrite 新候选语义字段继承/推导

文件：

- `src/rewrite/rewrite_engine.cpp`

落地：

1. 为 `RunAutoVectorize` 新增语义选择与推导逻辑：  
   - 从子 eclass 选取带语义的代表节点。  
   - `Pack` 继承输入 `output_tensor/sbp`。  
   - `blocked MatMul` 优先继承原节点 `output_tensor`，缺失时按 MatMul 规则推导。  
   - `Unpack` 继承 blocked 输出语义。  
2. 新候选增加 label，便于后续观察定位。  

### 2.4 P1：input_tensors 贯通与约束负例补齐

文件：

- `src/ir/ir_validator.cpp`
- `src/lowering/lowering_pipeline.cpp`
- `tests/test_main.cpp`

落地：

1. `IRValidator` 新增 `require_input_tensors_for_non_input` 选项与规则。  
2. SBP 规则强化：
   - `Shard` 必须 `Split` SBP  
   - `MatMul/Add` 禁止 `Partial` SBP  
3. lowering 语义映射输出新增 `inputs=[shape:dtype,...]`，与 `output_tensor` 对齐展示。  
4. 新增负例测试：
   - `TestIRValidatorRejectsSBPInvalidGraph`
   - `TestIRValidatorRejectsMemoryOverflow`
   - `TestInputTensorsConsistencyNegativeCases`
   - `TestPipelineValidatorPolicy`

## 3. 改动文件清单

- `include/egraph_nncase/pipeline.h`
- `src/pipeline.cpp`
- `include/egraph_nncase/ir/ir_validator.h`
- `src/ir/ir_validator.cpp`
- `src/frontend/frontend.cpp`
- `src/rewrite/rewrite_engine.cpp`
- `src/lowering/lowering_pipeline.cpp`
- `tests/test_main.cpp`

## 4. 当前仍未覆盖的边界

1. `input_tensors` 目前主要用于校验与映射展示，尚未进入更深层 rewrite legality 统一框架。  
2. memory feasibility 仍为静态估算，不含设备拓扑/运行时 profile。  
3. dynamic shape（含符号维）规则仍未纳入本轮范围。  

## 5. 本地执行说明

按协作约定（编写角色不直接执行测试），本轮未执行构建/测试命令。

## 6. 给测试角色的验证要点

1. 主 pipeline 在默认配置下可通过（合法图）。  
2. 通过 `PipelineRunOptions` 收紧 memory cap 时，pipeline 应在 validator 前置阶段失败。  
3. rewrite 后新增候选在 extract/dot 中可观察到 tensor 语义，不再仅有 op/layout。  
4. 新增负例可稳定触发：
   - SBP 非法组合
   - memory cap 超限
   - `input_tensors` 数量/语义不一致  
5. 既有主流程（transpose/vectorize/distribution/schedule）不应退化。
