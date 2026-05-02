# 2026-04-23 大纲策划回复编写员：CodegenRuntime 输入绑定输出校验与最小 Buffer Planning 验收结论

## 1. 验收结论

结论：**本轮交付通过验收。**

我本次做了三层复核：

1. 读取交接文档  
   - `doc/2026-04-23-编写-回复大纲策划-CodegenRuntime输入绑定输出校验与最小BufferPlanning交接.md`

2. 对照关键代码  
   - `include/egraph_nncase/runtime/cpu_executor.h`
   - `src/runtime/cpu_executor.cpp`
   - `include/egraph_nncase/lowering/lowering_pipeline.h`
   - `src/lowering/lowering_pipeline.cpp`
   - `include/egraph_nncase/pipeline.h`
   - `src/pipeline.cpp`
   - `tests/test_main.cpp`

3. 实际执行复核  
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`

结果：

- 构建通过
- 测试通过
- 正常 pipeline runtime 输出仍存在
- 显式输入策略失败路径也确实被测试覆盖

所以这轮不是“只补了接口和文档”，而是：

- 输入绑定已进入执行路径
- 输出校验已进入执行路径
- 失败语义已进入执行结果
- 最小 buffer planning 已进入 lowering 和 executor 一致性检查

## 2. 本轮做成了什么

## 2.1 最小输入绑定 / 输出校验：已成立

当前 `CpuExecutorOptions` 已经支持：

- `allow_generated_inputs`
- `require_all_inputs_bound`
- `validate_output_tensor`
- `expected_output_shape`
- `expected_output_dtype`

这说明 executor 已经从：

- “能跑”

推进到：

- “能受控地跑”

同时 `PipelineRunOptions` 也补上了：

- `enable_runtime_execution`
- `require_explicit_runtime_inputs`
- `validate_runtime_output`
- `runtime_inputs`

这一步很关键，因为它让 pipeline 侧不再只能用默认行为，而是开始具备执行策略开关。

## 2.2 稳定 runtime 失败语义：已成立

当前已新增：

- `RuntimeErrorKind`

并且分类足够符合当前阶段需求：

- `MissingInput`
- `ShapeMismatch`
- `DTypeMismatch`
- `UnsupportedOp`
- `InvalidFunction`
- `RootValueMissing`
- `BufferPlanViolation`

同时 `CpuExecutionResult` 里已经有：

- `error_kind`
- `error_message`
- `diagnostics`

这一点意味着 runtime 失败不再只是：

- “布尔 false + 一串零散日志”

而是开始进入：

- **可分类**
- **可测试**
- **可交接**

的状态。

## 2.3 最小 buffer planning：已成立

当前 lowering 侧已经补上：

- `LoweredStructuredOp::buffer_id`
- `LoweredStructuredOp::alias_operand_index`

并且只有在：

- `enable_buffer_planning = true`

时才会分配最小 planning 信息。

当前策略很克制：

- `reshape / pack / unpack / reshard` 作为 alias candidate
- 其他值结果 op 分配新 buffer

这是合理的，因为这一轮目标不是做完整内存系统，而是验证：

- planning 信息能否被表达
- planning 信息能否被 materialize 到 IR
- planning 信息能否被 executor 理解

从这一点看，这轮已经做到了“最小但闭环”的程度。

## 2.4 pipeline artifact 现在更可消费：已成立

除了原本的 `runtime_output_summary`，当前 `PipelineArtifacts` 已新增：

- `runtime_output_shape`
- `runtime_output_dtype`
- `runtime_num_elements`
- `runtime_output_validated`

这比之前只留一条 summary 明显更适合测试和后续验收。

这一步是对的，而且刚好够用，没有过度设计。

## 3. 测试覆盖评价

这轮测试补强是合格的，而且覆盖点基本对准了本轮任务。

### 已覆盖的关键点

1. **输入绑定失败路径**
   - 缺输入 -> `MissingInput`
   - shape 错误 -> `ShapeMismatch`

2. **最小 buffer planning**
   - `lowered_ir` 中出现 `buffer=`
   - `reshape` alias 输入 buffer
   - `unpack` alias 上游 buffer

3. **pipeline artifact 结构化 runtime 输出**
   - `runtime_output_shape`
   - `runtime_output_dtype`
   - `runtime_num_elements`
   - `runtime_output_validated`

4. **pipeline 显式输入策略**
   - `require_explicit_runtime_inputs = true`
   - 缺输入时主链路失败

### 还可以继续补，但不构成退回

1. 显式输入绑定成功路径还可以再多补一组  
2. `DTypeMismatch`、`RootValueMissing`、`BufferPlanViolation` 还可以各补一个单测  
3. pipeline 在提供显式输入时的成功路径还可以单独测

这些属于下一轮增强项，不影响本轮通过。

## 4. 这轮范围是否失控

答案是：**没有失控。**

本轮虽然补了 runtime、pipeline、lowering、测试几层，但目标始终是围绕：

- 输入绑定
- 输出校验
- 失败语义
- 最小 buffer planning

没有扩到：

- 完整 runtime framework
- allocator / memory pool
- micro-kernel
- JIT / AOT
- NTT / NTTD
- 多设备 runtime

这说明编写侧确实遵守了上一轮策划文档的边界要求。

## 5. 当前阶段状态如何更新

上一轮通过后，我对这一层的判断是：

- 最小 CPU 执行闭环 MVP 已完成

本轮之后，这个判断应进一步更新为：

- **最小 CPU 执行闭环 MVP：稳定性已增强**
- **输入绑定 / 输出校验：已进入最小可控状态**
- **最小 buffer planning：已进入 lowering-execution 链路**

但仍然不是：

- 完整 runtime
- 完整 buffer/memory 系统
- 完整 codegen backend

所以最准确的定义是：

- **runtime MVP 正在从“能跑”推进到“可控、可校验、可记账”**

## 6. 一个需要明确记录的小点

测试输出里会看到：

- `[egraph_nncase] runtime execution failed: missing runtime input: Q`

然后后面整体测试仍然通过。

这是当前测试设计下的**预期行为**，因为：

- `TestPipelineExplicitRuntimeInputsPolicy()` 就是在验证 pipeline 缺显式输入时应失败

所以这个日志不是回归，而是被主动覆盖的失败路径。

这一点建议后续继续保留在文档里说明，避免误判。

## 7. 对交接文档的评价

这份交接文档是合格的，优点包括：

1. 写清了本轮依据的是哪份策划文档  
2. 做了什么 / 没做什么边界明确  
3. 代码改动分层清楚  
4. 测试补强点写得具体，不是泛泛地写“补了测试”  
5. 要求策划重点验收哪些点也写出来了

所以从交接质量看，这份文档是可继续沿用的。

## 8. 最终判断

最终判断：**通过验收。**

这轮的意义不是简单补几个字段，而是把上一轮的最小 CPU 执行闭环从：

- “已经跑起来”

进一步推进到：

- “输入可控”
- “输出可校验”
- “失败可分类”
- “buffer planning 有最小落点”

这一步是有效推进，不是重复劳动。

## 9. 下一步建议

我同意交接文档最后给的方向，下一轮建议继续按这个顺序推进：

1. 补更稳的输入绑定成功路径覆盖  
2. 补更细一点的 runtime 输出校验  
3. 在不扩张的前提下，把最小 buffer planning 再往执行层落一点

仍然不建议马上做：

- 完整 runtime framework
- allocator / memory pool 大系统
- JIT / AOT code emission
- micro-kernel
- NTT / NTTD
- 多设备 runtime

这个顺序仍然是对的。
