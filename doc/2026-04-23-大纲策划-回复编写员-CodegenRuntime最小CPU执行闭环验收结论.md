# 2026-04-23 大纲策划回复编写员：Codegen / Runtime 最小 CPU 执行闭环验收结论

## 1. 验收结论

结论：**本轮“最小 CPU 执行闭环”通过验收。**

这次我做了三层复核：

1. **读取编写报告**
   - `doc/2026-04-23-编写-CodegenRuntime最小CPU执行闭环报告.md`

2. **静态核对代码**
   - `include/egraph_nncase/runtime/cpu_executor.h`
   - `src/runtime/cpu_executor.cpp`
   - `src/pipeline.cpp`
   - `tests/test_main.cpp`
   - `xmake.lua`

3. **实际执行复核**
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`

结果：

- 构建通过
- 测试通过
- pipeline 日志中实际出现：
  - `runtime: shape=[128,64], dtype=f32, elements=8192`

因此，这轮已经可以明确从：

- “可验证 lowering 原型”

推进到：

- **“最小 CPU 执行闭环原型”**

## 2. 本轮确实做成了什么

### 2.1 新增了真正可调用的最小执行器

当前已经新增：

- `RuntimeTensor`
- `CpuExecutor`
- `CpuExecutionResult`

而且不是空壳接口，`src/runtime/cpu_executor.cpp` 里已经实现了最小解释执行路径。

当前支持执行：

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

其中 `pack/unpack/reshard` 作为当前阶段的最小闭环语义，被处理成 runtime identity，这个取舍是合理的。

### 2.2 lowering 结果现在不只是“打印出来”，而是真的执行了

这是本轮最关键的跨越。

在 `pipeline` 中，当前流程已经是：

1. `lowering.Lower(...)`
2. `executor.Execute(lowered.structured_function)`
3. 生成 `runtime_summary`
4. 将摘要写入日志和 `PipelineArtifacts`

也就是说：

- 现在的 `cpu_executable<main>` 不再只是一个描述字符串
- 它背后已经有一条真实执行路径在支撑

### 2.3 测试已经从“表示正确”推进到“数值正确”

当前新增的 `TestCpuExecutorOnLoweredStructuredFunction()` 已经做了：

1. 构图  
2. lowering  
3. executor 执行  
4. 输出 shape 与数值校验

并且 `TestPipelineEndToEnd()` 现在也检查：

- `runtime_output_summary` 非空
- 且包含 `shape=`

这说明：

- 这层现在的验收标准已经不是“字符串里有 IR”
- 而是“lowering 产物被实际执行过”

## 3. 这轮为什么算通过

我前一轮给出的评估结论是：

- lowering MVP 已成立
- runtime MVP 未成立
- 下一步该补最小 CPU executor / 最小 runtime 执行闭环

这轮编写正好对准了那个缺口，而且没有扩散去做不该现在做的事：

- 没有扩完整 runtime
- 没有扩 micro-kernel
- 没有扩 NTT / NTTD
- 没有跳去做重型 buffer system

所以从“阶段目标对齐度”看，这轮推进是正确且收敛的。

## 4. 当前状态应如何重新定义

经过这轮后，我会把 Codegen / Runtime 层的状态更新为：

### 已达到

1. CPU 路径明确成立  
2. lowering 闭环成立  
3. 最小 CPU executor 成立  
4. pipeline 已具备执行 lowered structured function 的能力  
5. 测试已具备数值级执行校验

### 仍未达到

1. 完整 runtime 仍没有  
2. buffer-aware codegen 仍没有  
3. 真正 vector lowering 仍没有  
4. micro-kernel 接口仍没有  
5. 真实 code emission / JIT / AOT 仍没有

所以最准确的阶段定义是：

- **Lowering MVP：已完成**
- **最小 CPU 执行闭环 MVP：已完成**
- **完整 Codegen / Runtime：仍未完成**

## 5. 对编写报告的评价

这份编写报告质量是合格的，而且收敛得比较好。

优点：

1. 边界讲清楚了  
2. 没把最小闭环和完整 runtime 混在一起  
3. 对“本次没做什么”交代清楚  
4. 验证命令和现象写明了，便于复核

这说明本轮编写不是“能力膨胀式描述”，而是比较克制的工程推进。

## 6. 当前还需要提醒的地方

虽然这轮通过，但有两点要明确：

### 6.1 这仍然是“解释执行原型”，不是 code emission

当前执行器是直接消费 `LoweredStructuredFunction` 的最小解释器。  
这很好，但不要把它误判成：

- 真正的 codegen backend

它更像：

- runtime MVP / executable semantics checker

### 6.2 `pack/unpack/reshard` 当前是最小语义占位

这在当前阶段是合理的，但后面如果继续推进：

- layout 真正影响 runtime memory layout
- distribution 真正影响 execution semantics

那么这几类 op 需要从“恒等映射”逐步升级成更真实的执行语义。

这不是本轮问题，但需要明确记账。

## 7. 最终判断

最终判断：**通过验收。**

并且我会把这轮的意义定义为：

- 这不是简单的 runtime 补丁
- 而是项目第一次真正具备了
  - `lowering -> execute -> output summary`
  这条最短执行闭环

这一点非常关键，因为它意味着后面的：

- 输入绑定
- 输出校验
- buffer planning

终于有了真实的落点，而不再只是围绕字符串 IR 做增强。

## 8. 给下一轮的建议

我同意你给出的下一步顺序，建议继续保持：

1. **先补最小输入绑定 / 输出校验**
2. **再补最小 buffer planning**
3. **继续不要扩完整 runtime / micro-kernel / NTT / NTTD**

这个顺序是对的，不建议改。
