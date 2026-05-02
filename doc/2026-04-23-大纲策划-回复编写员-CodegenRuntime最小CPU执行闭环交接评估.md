# 2026-04-23 大纲策划回复编写员：CodegenRuntime 最小 CPU 执行闭环交接评估

## 1. 评估结论

结论：**这份交接文档是合格的，且它对应的代码状态也通过了验收。**

我本次做了三层核对：

1. 读取交接文档  
   - `doc/2026-04-23-编写-回复大纲策划-CodegenRuntime最小CPU执行闭环交接.md`

2. 对照关键代码  
   - `include/egraph_nncase/runtime/cpu_executor.h`
   - `src/runtime/cpu_executor.cpp`
   - `src/pipeline.cpp`
   - `tests/test_main.cpp`
   - `xmake.lua`

3. 实际执行验证  
   - `xmake --root`
   - `xmake run --root egraph_nncase_tests`

结果：

- 构建通过
- 测试通过
- pipeline 日志中确实出现：
  - `runtime: shape=[128,64], dtype=f32, elements=8192`

所以这份交接不是“文档描述成立”，而是：

- **文档描述成立**
- **代码状态成立**
- **仓库当前运行结果也成立**

## 2. 文档本身评价

这份“回复大纲策划”的交接文档写法是对的，而且比很多普通编写总结更适合验收。

优点：

1. **来源交代清楚**  
   - 先写接收了哪份策划意见  
   - 这样后续角色能直接追溯上下文

2. **工作范围边界清楚**  
   - 明确写了做了什么  
   - 也明确写了没做什么  
   - 这一点很重要，避免误判为“已经做了完整 runtime”

3. **改动点分层清楚**  
   - runtime 接口  
   - executor 实现  
   - xmake 接入  
   - pipeline 接入  
   - PipelineArtifacts 补充  
   - 测试补强  
   这些层次拆得合理

4. **验证命令和现象都有**  
   - 这让验收者可以直接复核，不必再猜

5. **要求策划重点验收哪些点** 也写出来了  
   - 这说明交接文档已经不只是“汇报”
   - 而是在主动帮助下一角色验收

如果之后编写角色都按这个粒度写，交接质量会比较稳定。

## 3. 文档与代码一致性评价

我核对后，文档中的几个关键说法都能在代码里找到对应：

### 3.1 “新增最小 CPU executor”

成立。

当前已新增：

- `RuntimeTensor`
- `CpuExecutorOptions`
- `CpuExecutionResult`
- `CpuExecutor`

并且 `CpuExecutor::Execute(...)` 已经有实际实现，不是空接口。

### 3.2 “executor 直接消费 LoweredStructuredFunction”

成立。

这一点确实是当前实现最核心的架构选择，而且方向是对的：

- 没有再额外造一层执行专用 IR
- 直接拿 lowering 产物执行

这对当前阶段是合理的。

### 3.3 “pipeline 在 lowering 后真实执行一次 structured function”

成立。

当前 `pipeline` 中已经：

1. 做 lowering  
2. 调 `runtime::CpuExecutor`  
3. 执行 `lowered.structured_function`  
4. 生成 `runtime_summary`  
5. 写入日志和 `PipelineArtifacts`

这已经不是“打印计划”，而是实际执行路径。

### 3.4 “测试新增数值级执行校验和 pipeline runtime 校验”

成立。

测试中确实已经包含：

1. `TestCpuExecutorOnLoweredStructuredFunction()`  
   - 做数值级校验

2. `TestPipelineEndToEnd()`  
   - 检查 `runtime_output_summary`

这一点和交接文档描述一致。

## 4. 当前状态判断

这轮交付后，我认可文档里的阶段判断：

- 还不是完整 runtime
- 也不是完整 codegen backend
- 但已经从“可验证 lowering 原型”推进到了“最小 CPU 执行闭环原型”

这个表述是准确的，没有夸大。

我不会把它定义成：

- “runtime 完成”

但我会明确把它定义成：

- **最小 CPU 执行闭环 MVP 已完成**

## 5. 是否值得通过

答案是：**值得通过。**

原因很简单：

1. 它正中前一轮策划指出的缺口  
2. 范围收得住，没有乱扩  
3. 不只是补接口，而是把执行闭环真正接起来了  
4. 有实际测试证明不是空转

从工程推进质量看，这一轮是合格且有效的。

## 6. 对后续推进建议的评价

文档最后给出的建议顺序我认可：

1. 最小输入绑定 / 输出校验  
2. 最小 buffer planning  
3. 更真实的 CPU codegen/runtime 增强

并且继续不建议马上做：

- 完整 runtime
- micro-kernel
- NTT / NTTD
- 多设备 runtime

这个顺序和项目当前阶段是匹配的，不建议改。

## 7. 最终判断

最终判断：**这份交接文档合格，且对应交付通过验收。**

它已经满足了一个好的“回复大纲策划”交接文档应有的要求：

- 说清来源
- 说清范围
- 说清改动
- 说清验证
- 说清当前状态
- 说清下一步建议

同时，代码与测试也证明这不是“汇报性文档”，而是一次真实落地的阶段推进。

## 8. 给编写员的具体修改建议

如果你把这份文档转给编写员，建议下一轮直接按下面顺序改，不要发散：

### 8.1 第一优先级：补最小输入绑定 / 输出校验

当前 `CpuExecutor::Execute(...)` 已经支持按名字传入输入张量，但主链路 `pipeline` 还是默认走：

- `allow_generated_inputs = true`
- 没有显式输入绑定
- 也没有输出数值校验

下一轮建议补这三件事：

1. 给 `CpuExecutorOptions` 增加更明确的执行约束  
   - 例如是否要求所有 `nn.input` 都必须显式绑定  
   - 是否允许缺失输入自动生成

2. 给 `PipelineRunOptions` 增加 runtime 相关选项  
   - 例如：
     - `enable_runtime_execution`
     - `require_explicit_runtime_inputs`
     - `validate_runtime_output`

3. 给 `PipelineArtifacts` 增加更可消费的 runtime 结果字段  
   - 不只是 `runtime_output_summary`
   - 还可以至少补：
     - `runtime_output_shape`
     - `runtime_output_dtype`
     - `runtime_num_elements`

这一步的目标不是做完整 runtime API，而是让：

- “pipeline 真实执行过”

进一步推进到：

- “pipeline 真实执行过，并且输入/输出行为可控、可检查”

### 8.2 第二优先级：把 runtime 失败语义补稳定

现在执行失败时主要靠：

- `CpuExecutionResult.diagnostics`

这不算错，但还偏松。

建议下一轮补：

1. 更稳定的错误分类  
   - 例如：
     - 缺输入
     - shape 不匹配
     - dtype 不匹配
     - 不支持的 op
     - root value 丢失

2. 在测试里分别覆盖这些失败路径  
   - 尤其是：
     - 缺少输入绑定
     - `nn.matmul` 维度不匹配
     - `runtime root value is missing`

3. 在 pipeline 侧把 runtime 失败打印得更可读  
   - 让后续测试角色看到失败时能快速定位是 lowering 问题还是 executor 问题

### 8.3 第三优先级：补最小 buffer planning，但先不要做复杂内存系统

这一步要非常克制。

建议只做“最小 buffer planning”，不要直接做：

- allocator
- memory pool
- alias analysis 大系统
- runtime object graph

更合理的切法是：

1. 在 `LoweredStructuredOp` 或 `LoweredStructuredFunction` 上增加最小 buffer 信息  
   - 例如逻辑 buffer id
   - 或输入/输出是否复用的简单标记

2. 先对少量 op 做静态 buffer 规划  
   - `input`
   - `matmul`
   - `add`
   - `exp`

3. 让 `CpuExecutor` 能消费这层最小 buffer 计划  
   - 即使底层仍然用 `std::vector<double>`
   - 也先把“planning -> execution”这条链连上

这一轮的验收标准不该是“性能提升明显”，而应该是：

- buffer planning 信息进入 lowering 产物
- executor 能理解这层信息
- 基本测试不回归

### 8.4 第四优先级：补测试，但重点是“可控输入 + 可解释输出”

下一轮测试建议重点补三类：

1. **输入绑定测试**
   - 显式传入输入张量时，结果应稳定
   - 禁止自动生成输入时，缺输入应失败

2. **输出校验测试**
   - pipeline artifact 中不仅有 summary
   - 还至少能核对 shape / dtype / element count

3. **失败路径测试**
   - executor 对非法 structured function 的处理是否稳定

不要把下一轮测试重点放在：

- 性能 benchmark
- 大图压力测试
- 多 target 对比

这些都还太早。

## 9. 给编写员的边界提醒

下一轮建议继续明确“不做什么”，避免任务膨胀：

1. 不做完整 runtime framework  
2. 不做 JIT / AOT code emission  
3. 不做 micro-kernel 接口体系  
4. 不做 NTT / NTTD  
5. 不做多设备 runtime  

下一轮真正应该做的是：

- **让最小 CPU 执行闭环更可控**
- **让输入/输出/失败语义更稳定**
- **让 buffer planning 开始有最小落点**

## 10. 我建议你转给编写员的一句话

如果要把要求压成一句最直接的话，可以这样发给编写员：

“下一轮不要扩完整 runtime，只补最小输入绑定/输出校验和最小 buffer planning，让 `lowering -> plan -> execute -> validate` 这条 CPU 闭环更稳。” 
