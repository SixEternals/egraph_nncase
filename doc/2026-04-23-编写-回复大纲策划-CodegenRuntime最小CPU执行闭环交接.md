# 2026-04-23 编写回复大纲策划：CodegenRuntime 最小 CPU 执行闭环交接

## 1. 本次接收的大纲策划意见

本次依据大纲策划文档：

- [2026-04-23-大纲策划-回复编写员-CodegenRuntime层评估结论.md](/root/code1/cpp/egraph_nncase/doc/2026-04-23-大纲策划-回复编写员-CodegenRuntime层评估结论.md)

该文档给出的关键判断是：

- 当前 Codegen / Runtime 层方向没走偏
- CPU 路径和 lowering 闭环已经有了
- 但它还只是可验证 lowering 原型
- 还不能说 Codegen / Runtime 第一阶段已经完全做好

大纲策划建议的下一步是：

1. 先补最小 CPU executor / 最小 runtime 执行闭环
2. 不要过早做完整 runtime
3. 不要过早做 micro-kernel
4. 不要过早做 NTT / NTTD

## 2. 本次编写员完成的工作

本次我按上述意见完成了：

- 新增最小 CPU executor
- 让 executor 直接消费 `LoweredStructuredFunction`
- 将 executor 接入 pipeline
- 让 pipeline 在 lowering 之后真实执行一次 structured function
- 给 pipeline artifact 增加 runtime 输出摘要
- 补充数值级执行测试
- 补充 pipeline runtime 输出测试

本次没有做：

- 完整 runtime
- JIT / AOT
- 真正 CPU code emission
- micro-kernel
- NTT / NTTD
- 完整 buffer planning

## 3. 代码改动位置

### 3.1 新增最小 runtime 接口

新增文件：

- [cpu_executor.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/runtime/cpu_executor.h)

新增内容：

- `RuntimeTensor`
- `CpuExecutorOptions`
- `CpuExecutionResult`
- `CpuExecutor`

作用：

- 定义最小 CPU 执行入口
- 用于执行 lowering 后的 `LoweredStructuredFunction`

### 3.2 新增 CPU executor 实现

新增文件：

- [cpu_executor.cpp](/root/code1/cpp/egraph_nncase/src/runtime/cpu_executor.cpp)

当前支持的 op：

- `nn.input`
- `nn.matmul`
- `nn.exp`
- `nn.add`
- `nn.transpose`
- `nn.reshape`
- `nn.shard`
- `nn.pack`
- `nn.unpack`
- `nn.reshard`

当前策略：

- `pack / unpack / reshard` 作为 shape/dtype 保持的最小运行时映射处理
- `nn.exec.distribution / nn.exec.tile_loop` 这类 `result_id = -1` 的结构注解 op 在 executor 中跳过

### 3.3 xmake 构建接入

修改文件：

- [xmake.lua](/root/code1/cpp/egraph_nncase/xmake.lua)

改动：

- 将 `src/runtime/cpu_executor.cpp` 加入 `egraph_nncase_core`

### 3.4 pipeline 接入 runtime 执行

修改文件：

- [pipeline.cpp](/root/code1/cpp/egraph_nncase/src/pipeline.cpp)

改动：

- 在 `lowering.Lower(...)` 成功后创建 `runtime::CpuExecutor`
- 执行 `lowered.structured_function`
- 执行失败则 pipeline 返回失败
- 执行成功则生成 runtime 输出摘要
- pipeline 日志现在会输出：
  - `runtime: shape=..., dtype=..., elements=...`

### 3.5 PipelineArtifacts 增加 runtime 摘要

修改文件：

- [pipeline.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/pipeline.h)

新增字段：

- `runtime_output_summary`

用途：

- 让 pipeline 调用方可以从 artifact 中拿到 runtime 执行结果摘要

### 3.6 测试补强

修改文件：

- [test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp)

新增测试点：

1. `TestCpuExecutorOnLoweredStructuredFunction()`
   - 构造 `A/B -> MatMul -> Add`
   - 先 lowering
   - 再用 `CpuExecutor` 执行
   - 校验输出 shape
   - 校验输出数值

2. `TestPipelineEndToEnd()`
   - 增加检查 `artifacts.runtime_output_summary`
   - 确认 pipeline 不只是生成 dot，而是确实执行了 lowered structured function

## 4. 本次运行验证

本次我实际运行了：

```bash
xmake --root && xmake run --root egraph_nncase_tests
```

结果：

- 编译通过
- 全量测试通过
- 输出包含：

```text
runtime: shape=[128,64], dtype=f32, elements=8192
```

说明：

- 最小 CPU executor 已经能执行 lowering 产物
- pipeline 主链路已经从 lowering 继续推进到 runtime 执行
- 当前没有破坏已有测试

## 5. 当前交付状态

我认为本次交付后的状态是：

- `Lowering MVP` 已保持成立
- `最小 CPU 执行闭环 MVP` 已完成
- pipeline 已经真实执行一次 `LoweredStructuredFunction`
- 当前仍然不是完整 runtime
- 当前也不是完整 codegen backend

更准确地说：

- 这次交付把 Codegen / Runtime 层从“可验证 lowering 原型”推进到了“最小 CPU 执行闭环原型”

## 6. 需要大纲策划验收的点

请大纲策划重点验收以下问题：

1. 本次是否符合“先补最小 CPU executor / 最小 runtime 执行闭环”的方向
2. 本次是否仍然保持了“不扩完整 runtime、不碰 NTT/NTTD”的范围约束
3. `CpuExecutor` 直接消费 `LoweredStructuredFunction` 这个落点是否合理
4. pipeline 在 lowering 后执行一次 structured function，是否满足当前阶段的最小闭环要求
5. `runtime_output_summary` 作为当前 artifact 是否足够支撑阶段验收
6. 数值级测试是否足够证明当前最小执行闭环成立

## 7. 给大纲策划的下一步建议

如果本次验收通过，建议后续大纲继续按之前顺序推进：

1. 最小输入绑定 / 输出校验
2. 最小 buffer planning
3. 更真实的 CPU codegen/runtime 增强

仍然不建议马上做：

- 完整 runtime
- micro-kernel
- NTT / NTTD
- 多设备 runtime

## 8. 备注

本次另有一份偏总结性质的文档：

- [2026-04-23-编写-CodegenRuntime最小CPU执行闭环报告.md](/root/code1/cpp/egraph_nncase/doc/2026-04-23-编写-CodegenRuntime最小CPU执行闭环报告.md)

但本文件才是按交接格式写给大纲策划者的工作交接文档。
