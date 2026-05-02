# 2026-04-23 编写回复大纲策划：CodegenRuntime 输入绑定输出校验与最小 Buffer Planning 交接

## 1. 本次依据的大纲策划文档

本次实现依据：

- [2026-04-23-大纲策划-回复编写员-CodegenRuntime最小CPU执行闭环交接评估.md](/root/code1/cpp/egraph_nncase/doc/2026-04-23-大纲策划-回复编写员-CodegenRuntime最小CPU执行闭环交接评估.md)

该文档要求下一轮重点做三件事：

1. 最小输入绑定 / 输出校验
2. 稳定的 runtime 失败语义
3. 最小 buffer planning

并明确要求不要扩成：

- 完整 runtime
- micro-kernel
- NTT / NTTD
- 多设备 runtime

## 2. 本次编写完成的内容

本次我已完成以下实现：

### 2.1 最小输入绑定 / 输出校验

修改文件：

- [cpu_executor.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/runtime/cpu_executor.h)
- [cpu_executor.cpp](/root/code1/cpp/egraph_nncase/src/runtime/cpu_executor.cpp)
- [pipeline.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/pipeline.h)
- [pipeline.cpp](/root/code1/cpp/egraph_nncase/src/pipeline.cpp)

新增能力：

- `CpuExecutorOptions` 现在支持：
  - `allow_generated_inputs`
  - `require_all_inputs_bound`
  - `validate_output_tensor`
  - `expected_output_shape`
  - `expected_output_dtype`

作用：

- 运行时现在可以明确要求所有输入必须显式绑定
- 可以禁止缺失输入自动生成
- 可以对最终 root 输出做 shape/dtype 校验

pipeline 侧新增：

- `enable_runtime_execution`
- `require_explicit_runtime_inputs`
- `validate_runtime_output`
- `runtime_inputs`

这意味着：

- pipeline 现在不仅能“执行”
- 还能控制输入是否必须显式提供
- 并控制最终输出是否做最小校验

### 2.2 稳定的 runtime 失败语义

修改文件：

- [cpu_executor.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/runtime/cpu_executor.h)
- [cpu_executor.cpp](/root/code1/cpp/egraph_nncase/src/runtime/cpu_executor.cpp)

新增：

- `RuntimeErrorKind`

当前支持的失败分类：

- `MissingInput`
- `ShapeMismatch`
- `DTypeMismatch`
- `UnsupportedOp`
- `InvalidFunction`
- `RootValueMissing`
- `BufferPlanViolation`

并且：

- `CpuExecutionResult` 现在包含
  - `error_kind`
  - `error_message`
  - `diagnostics`

这让 runtime 失败不再只是：

- “返回 false”

而是进入：

- “有明确失败类别 + 错误消息 + 可测试语义”

### 2.3 最小 buffer planning

修改文件：

- [lowering_pipeline.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/lowering/lowering_pipeline.h)
- [lowering_pipeline.cpp](/root/code1/cpp/egraph_nncase/src/lowering/lowering_pipeline.cpp)

新增最小 buffer 规划信息：

- `LoweredStructuredOp::buffer_id`
- `LoweredStructuredOp::alias_operand_index`

当前策略非常克制：

- `reshape / pack / unpack / reshard`
  - 作为 alias candidate
  - 默认复用输入 buffer

- 其他有结果值的 op
  - 分配新的最小 buffer id

效果：

- 当 `enable_buffer_planning = true` 时
- lowering 产物会带上最小 buffer planning 信息
- `lowered_ir` 中会 materialize `buffer=` / `alias_operand=`
- runtime 执行器也会消费这层最小 planning 语义并做一致性检查

这一步仍然没有扩成复杂内存系统，只是把：

- `lowering -> plan -> execute`

这条链正式连起来了。

### 2.4 PipelineArtifacts 扩充为更可消费的 runtime 输出

修改文件：

- [pipeline.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/pipeline.h)
- [pipeline.cpp](/root/code1/cpp/egraph_nncase/src/pipeline.cpp)

新增 artifact 字段：

- `runtime_output_shape`
- `runtime_output_dtype`
- `runtime_num_elements`
- `runtime_output_validated`

作用：

- 不再只有 `runtime_output_summary`
- 后续测试或验收者可以直接读取结构化 runtime 输出信息

## 3. 本次测试补强

修改文件：

- [test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp)

新增测试：

### 3.1 `TestCpuExecutorInputBindingAndFailureSemantics()`

验证点：

- 显式要求输入绑定时，缺输入必须失败
- 且失败类别为 `MissingInput`
- 输入 shape 错误时必须失败
- 且失败类别为 `ShapeMismatch`

### 3.2 `TestLoweringMinimalBufferPlanning()`

验证点：

- 开启 `enable_buffer_planning` 后，lowered IR 必须包含 `buffer=`
- `reshape` 必须 alias 输入 buffer
- `unpack` 必须 alias 上游 buffer

### 3.3 `TestPipelineEndToEnd()`

补强点：

- 不再只检查 `runtime_output_summary`
- 还检查：
  - `runtime_output_shape`
  - `runtime_output_dtype`
  - `runtime_num_elements`
  - `runtime_output_validated`

### 3.4 `TestPipelineExplicitRuntimeInputsPolicy()`

验证点：

- 当 pipeline 配置为 `require_explicit_runtime_inputs = true`
- 且未提供输入时
- 主链路应失败

## 4. 本次实际验证

本次实际执行了：

```bash
xmake --root && xmake run --root egraph_nncase_tests
```

结果：

- 编译通过
- 测试通过
- 日志中仍然可见正常 runtime 输出：

```text
runtime: shape=[128,64], dtype=f32, elements=8192
```

同时，`TestPipelineExplicitRuntimeInputsPolicy()` 也会触发一次预期内失败日志：

```text
[egraph_nncase] runtime execution failed: missing runtime input: Q
```

这是预期行为，不是回归，因为该测试就是在验证：

- 显式要求输入绑定时，缺输入必须失败

## 5. 当前交付状态

本次交付后的状态我判断为：

- 最小 CPU 执行闭环仍然成立
- 输入绑定 / 输出校验已经补到最小可控状态
- runtime 失败语义已经从“松散诊断”推进到“可分类错误”
- 最小 buffer planning 已经进入 lowering 与 execution 链路

但当前仍然不是：

- 完整 runtime
- 完整 buffer / memory 系统
- 完整 codegen backend

## 6. 需要大纲策划重点验收的点

请大纲策划重点确认以下问题：

1. 当前 `CpuExecutorOptions` / `PipelineRunOptions` 的粒度是否满足“最小输入绑定 / 输出校验”要求
2. `RuntimeErrorKind` 这一层失败分类是否足够作为当前阶段的稳定失败语义
3. `buffer_id + alias_operand_index` 这种最小 buffer planning 表达是否符合“够用但不过度设计”的要求
4. pipeline artifact 扩展字段是否满足下一轮验收和测试使用
5. 当前测试补强是否覆盖了本轮应覆盖的关键路径

## 7. 下一轮我建议继续怎么走

如果本轮通过验收，我建议后续继续收敛推进：

1. 补更稳的输入绑定成功路径覆盖
2. 补更细一点的 runtime 输出校验
3. 在不扩张的前提下，把最小 buffer planning 再往执行层落一点

我仍然不建议马上做：

- 完整 runtime framework
- allocator / memory pool 大系统
- JIT / AOT code emission
- micro-kernel
- NTT / NTTD
- 多设备 runtime
