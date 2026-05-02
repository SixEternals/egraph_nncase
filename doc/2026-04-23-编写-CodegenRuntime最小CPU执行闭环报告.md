# 2026-04-23 编写：Codegen / Runtime 最小 CPU 执行闭环报告

## 1. 背景

根据评估结论：

- [2026-04-23-大纲策划-回复编写员-CodegenRuntime层评估结论.md](/root/code1/cpp/egraph_nncase/doc/2026-04-23-大纲策划-回复编写员-CodegenRuntime层评估结论.md)

当前 Codegen / Runtime 层的状态是：

- CPU 路径和 lowering 闭环已经成立
- 但更像“可验证 lowering 原型”
- 还不是“真正可运行的 codegen/runtime 最小系统”

评估文档给出的下一步建议非常明确：

- 先补最小 CPU executor / 最小 runtime 执行闭环
- 不要过早做完整 runtime
- 不要过早做 micro-kernel
- 不要过早做 NTT / NTTD

本次实现就是按这个建议收敛推进的。

## 2. 本次目标

本次只解决一个问题：

- 把当前 `LoweredStructuredFunction` 从“可描述”推进到“可执行”

因此本次目标不是：

- 做完整 runtime 系统
- 做 JIT / AOT 编译器
- 做真实 CPU code emission
- 做 buffer-aware runtime
- 做 NTT / NTTD

本次目标是：

- 新增一个最小 CPU 解释执行器
- 让它直接消费 `LoweredStructuredFunction`
- 打通 `lowering -> execute -> output tensor` 的最短闭环

## 3. 本次实现内容

### 3.1 新增最小 RuntimeTensor 与 CpuExecutor 接口

新增文件：

- [cpu_executor.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/runtime/cpu_executor.h)

新增抽象：

- `RuntimeTensor`
- `CpuExecutorOptions`
- `CpuExecutionResult`
- `CpuExecutor`

这个接口的定位非常克制：

- 不引入复杂 runtime object model
- 不引入异步执行
- 不引入设备抽象
- 只围绕“执行一个 lowered structured function”展开

### 3.2 新增最小 CPU 解释执行器实现

新增文件：

- [cpu_executor.cpp](/root/code1/cpp/egraph_nncase/src/runtime/cpu_executor.cpp)

当前支持的执行语义包括：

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

其中：

- `pack/unpack/reshard` 当前按最小闭环策略作为 shape/dtype 保持的运行时恒等映射处理
- `distribution` 与 `tile_loop` 属于 lowering 注解结构 op，`result_id = -1`，在执行阶段直接跳过

这符合当前阶段定位：

- 先保证 lowering 结果能跑起来
- 再逐步把 runtime 和 codegen 做深

### 3.3 执行器直接消费 LoweredStructuredFunction

这一点是本次实现最核心的架构选择。

没有新增新的“执行专用 IR”，而是直接执行：

- `LoweredStructuredFunction`
- `LoweredStructuredOp`
- `LoweredStructuredAttribute`

这样做的好处是：

- 不引入新的中间层
- 直接验证 lowering 产物是否足够完整
- 如果执行失败，问题会直接暴露在 lowering 表示上

换句话说，这个最小 executor 同时也是对当前 lowering 设计的一次反向压力测试。

## 4. 主链路接入

### 4.1 pipeline 现在会在 lowering 后执行一次 CPU 闭环

修改位置：

- [pipeline.cpp](/root/code1/cpp/egraph_nncase/src/pipeline.cpp#L93)

主流程现在在：

1. `lowering.Lower(...)` 成功后
2. 调用 `runtime::CpuExecutor`
3. 执行 `lowered.structured_function`
4. 生成运行结果摘要

新增效果：

- pipeline 不再只是打印 `cpu_executable<main>`
- 而是会真正执行 lowered 结果
- 并输出 `runtime: shape=..., dtype=..., elements=...`

### 4.2 PipelineArtifacts 补充 runtime 输出摘要

修改位置：

- [pipeline.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/pipeline.h#L9)

新增字段：

- `runtime_output_summary`

这让 pipeline 的调用方可以拿到：

- egraph dot 产物
- selected dot 产物
- extract plan
- runtime 执行结果摘要

这一步虽然很小，但它把 Codegen / Runtime 这层从“只有日志”提升成了“有可消费 artifact”。

## 5. 测试补强

### 5.1 新增数值级执行测试

修改位置：

- [test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp#L304)

新增测试：

- `TestCpuExecutorOnLoweredStructuredFunction()`

这个测试构造了一个非常小的图：

- `A`
- `B`
- `MM = MatMul(A, B)`
- `Residual = Add(MM, MM)`

然后：

1. 先走 lowering
2. 再用 `CpuExecutor` 执行
3. 最后校验输出数值

校验结果是明确的：

- 输出 shape 必须是 `2x2`
- 输出值必须是 `38, 44, 86, 100`

这意味着当前系统第一次具备了：

- “不是只看 IR 字符串”
- “而是看 lowered 产物是否能算出正确数值”

### 5.2 Pipeline 端到端测试也升级为检查 runtime 输出

修改位置：

- [test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp#L1130) 

当前 `TestPipelineEndToEnd()` 不再只检查：

- dot 文件是否存在

还检查：

- `artifacts.runtime_output_summary` 非空
- 且包含 `shape=`

这说明 pipeline 的验收标准已经从：

- “流程跑完”

变成了：

- “流程跑完且 lowering 结果被 runtime 实际执行过”

## 6. 本次没有做的内容

为了控制范围，本次明确没有做：

- 完整 runtime API
- 张量内存池
- buffer planning
- alias / lifetime 分析
- vector lowering 实做
- 真正的 CPU code emission
- micro-kernel 接口
- NTT / NTTD

这不是缺项，而是主动收敛。

如果现在就去做这些，会把“最小 CPU 执行闭环”再次拖回成一个大而散的系统工程。

## 7. 当前阶段判断

对照评估文档，这次实现之后，Codegen / Runtime 层的状态发生了一个明确变化。

### 之前

- 有 lowering
- 有结构化表示
- 有 `cpu_executable<main>` 这类描述字符串
- 但没有真正执行

### 现在

- 有 lowering
- 有结构化表示
- 有最小 CPU executor
- pipeline 会真实执行 lowered structured function
- 测试里有数值级验证

所以当前状态已经不再只是：

- “可验证 lowering 原型”

而是推进到了：

- “最小 CPU 执行闭环原型”

这仍然不是完整 runtime，但已经跨过了最关键的一步：

- lowering 结果现在不是只会打印，而是会运行

## 8. 验证结果

本次实际执行：

```bash
xmake --root && xmake run --root egraph_nncase_tests
```

结果：

- 编译通过
- 全量测试通过
- pipeline 日志中已出现 runtime 输出，例如：

```text
runtime: shape=[128,64], dtype=f32, elements=8192
```

这说明：

- 新 executor 没有破坏现有 lowering 链
- pipeline 主链路已经真正接入运行时执行
- 当前 CPU 路径已经从“描述层”推进到“执行层”

## 9. 当前结论

本次实现完成后，我对这一层的判断是：

- 还不是完整 Codegen / Runtime 系统
- 但已经不只是 lowering 原型

更准确地说：

- **Lowering MVP 仍然成立**
- **最小 CPU executor 已补上**
- **Codegen / Runtime 第一阶段的“可运行基础代码”已经开始落地**

如果继续按当前路线推进，下一步最合适的方向仍然是：

1. 补最小输入绑定与输出校验能力
2. 补最小 buffer planning
3. 再考虑更真实的 CPU codegen 或 kernel 接口

而不是跳去做完整 runtime 或 NTT/NTTD。

## 10. 结论

本次变更的核心价值在于：

- 没有把系统继续停留在“IR 描述正确”
- 而是补上了“lowering 结果真的能执行”的最小闭环

因此，这轮可以视为对评估文档建议的直接回应：

- 没有过早扩张范围
- 但把 Codegen / Runtime 层推进到了一个更实的阶段

当前这层最准确的描述应当是：

- **最小 CPU 执行闭环已经建立**
- **完整 runtime 仍未展开**
