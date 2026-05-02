# 2026-04-23 大纲策划回复编写员：Codegen / Runtime 层评估结论

## 1. 评估依据

本次评估依据：

- `doc/mlir-reproduction-goals-2026-04-17.md` 中 `3.5 Codegen / Runtime 层`
- 当前实现：
  - `include/egraph_nncase/lowering/lowering_pipeline.h`
  - `src/lowering/lowering_pipeline.cpp`
  - `src/pipeline.cpp`
  - `tests/test_main.cpp`

目标文档对这一层的阶段要求是：

1. 第一阶段不要试图完整复现论文中的 `NTT / NTTD`
2. 先做 CPU 路径
3. 先生成可运行的基础代码
4. 先保证语义正确和中间优化闭环成立
5. 后续再增强：
   - buffer-aware codegen
   - 更激进的 vector lowering
   - 小型 runtime
   - micro-kernel 接口

## 2. 结论

结论：**这层目前“方向正确，基础 lowering 闭环已成立”，但还不能算“Codegen / Runtime 第一阶段已经完全做好”。**

更准确地说：

- **CPU 路径：已具备**
- **语义正确 + 中间优化闭环：已基本具备**
- **真正“可运行的基础代码 / runtime”层面：还没有真正落地**

所以我的判断不是“这一层没做”，而是：

- **Lowering 原型已经做出来了**
- **Codegen / Runtime 第一阶段只完成了一半到三分之二**

## 3. 当前已经做好的部分

### 3.1 没有过早去做 NTT / NTTD：这点是对的

目标文档明确说：

- 第一阶段不要试图完整复现 `NTT / NTTD`

当前实现中：

- 只支持 `Cpu` target
- 没有复杂 runtime
- 没有多设备运行时
- 没有 NTT / NTTD 体系

这说明路线没有走偏，当前状态是符合阶段策略的。

### 3.2 CPU 路径：已成立

当前 `LoweringTarget` 只有：

- `Cpu`

说明至少在目标选择上，这一层已经明确走 CPU 路径，而不是过早分散到复杂后端。

这与阶段目标一致。

### 3.3 语义正确 + 优化闭环：已基本成立

从当前 `pipeline` 和 `lowering` 行为看，已经形成：

- `Frontend`
- `IRValidator`
- `EGraph`
- `Rewrite`
- `Extract`
- `Distribution`
- `Schedule`
- `Lowering`

这条闭环。

`LoweringRequest` 也已经能接住：

- `extracted_plan`
- `distribution_plan`
- `schedule_plan`
- `logical_graph`
- `selected_egraph`
- `selected_node_index`

说明 lowering 并不是一个孤立壳子，而是已经被串到了主链路里。

### 3.4 lowering 产物已经不是空壳

当前 lowering 不是简单返回一个字符串，而是已经有：

- `LoweredStructuredFunction`
- `LoweredStructuredOp`
- `LoweredStructuredAttribute`
- `lowered_ir`
- `diagnostics`

而且会在 `MatMul` 处显式 materialize：

- `nn.exec.distribution`
- `nn.exec.tile_loop`

这说明它已经具备“把上层优化结果显式带入下游表示”的能力。

这点是加分项。

### 3.5 测试已经覆盖 lowering 的关键静态行为

当前测试至少覆盖了两类 lowering 路径：

1. logical graph mapping 路径  
2. selected extract graph 路径

并检查：

- 是否生成 structured ops
- 是否包含 `nn.reshape / nn.shard / nn.reshard`
- 是否保留 `layout / sbp`
- 是否只 materialize 被选中的 e-graph 候选

从“静态 lowering 正确性”角度，这部分已经有基础保障。

## 4. 当前还没有做好的部分

### 4.1 “生成可运行的基础代码”这一条，还没有真正完成

这是当前最大的缺口。

现在 `LoweringPipeline::Lower(...)` 做到的是：

- 生成 `Pseudo` 或 `MlirLike` IR 字符串
- 生成 `structured_function`
- 返回一个类似 `cpu_executable<main>` 的描述字符串

但它并没有真正做到：

- 生成可执行 CPU 代码
- JIT / AOT 编译
- 生成可真正调用的函数体
- 执行并返回张量结果

也就是说，当前的 `executable` 更像：

- **占位式可执行描述**

而不是：

- **真正可运行的 executable/runtime artifact**

所以如果严格按目标文档里“先生成可运行的基础代码”来衡量，这一条目前还没完全达到。

### 4.2 runtime 目前基本还是空白

当前没有看到：

- 张量对象运行时
- buffer 生命周期管理
- 调度后的执行器
- kernel 调用接口
- runtime API

所以“Runtime 层”目前严格说还没有真正展开，更多还是停留在：

- lowering 描述层

这不算路线错误，但意味着：

- 当前更像 `Codegen IR 层`
- 还不像完整 `Codegen / Runtime 层`

### 4.3 `enable_vector_lowering / enable_buffer_planning` 目前只是阶段标记，不是实做能力

`LoweringOptions` 里现在有：

- `enable_vector_lowering`
- `enable_buffer_planning`

但当前实现只是：

- 在 diagnostics 里记录 stage 名

并没有真正做：

- vector transform
- buffer planning
- buffer alias / allocation
- memory layout planning

所以这两项目前是：

- **接口预留了**
- **实现还没落下去**

### 4.4 当前测试验证的是“lowering 表示正确”，不是“代码运行正确”

当前测试的重点在于：

- IR 字符串是否包含某些 op
- structured op 是否存在
- selected extract graph 是否被正确 materialize

但还没有测试：

- lowered 产物能不能真正执行
- 执行结果是否和语义一致
- runtime 上的数值正确性

因此现在能证明的是：

- **lowering 表示是通的**

还不能证明：

- **最终 codegen/runtime 执行闭环是通的**

## 5. 阶段判断

如果按目标文档的 `3.5` 来拆，我会这样打分：

### 已达到

1. 没有过早做 NTT / NTTD  
2. CPU 路径已经明确建立  
3. 中间优化闭环已经串到 lowering  
4. lowering 的结构化表示已经具备  
5. 静态语义级测试已经覆盖了一部分 lowering 行为

### 未达到

1. 还没有真正“可运行的基础代码”  
2. 还没有真正 runtime  
3. buffer-aware codegen 还没开始  
4. vector lowering 还没真正开始  
5. micro-kernel 接口还没有

所以最终判断是：

- **Codegen / Runtime 这一层的“lowering MVP”已经成立**
- **但“Codegen / Runtime 第一阶段完全做好”还不能这么说**

## 6. 我的总体评价

如果你问我“这层现在做好没”，我的回答会是：

- **Lowering 做起来了**
- **Codegen / Runtime 还没有完全做起来**

更简洁一点就是：

- **这层现在更像“可验证 lowering 原型”**
- **还不是“可运行 codegen/runtime 最小系统”**

## 7. 给编写员的下一步建议

当前不建议跳去做：

- 完整 runtime
- 多设备 runtime
- NTT / NTTD
- 重型 micro-kernel 系统

更合理的下一步是：

1. **先把“可运行的基础 CPU 代码”补出来**
   - 哪怕是最简单的解释执行式 runtime
   - 或最小的 CPU executor
   - 关键是让 lowered 产物不只是字符串，而是能跑

2. **先做最小 runtime 执行闭环**
   - 输入张量
   - 执行 `nn.matmul / nn.add / nn.exp / nn.transpose` 等基础 op
   - 输出结果

3. **之后再补 buffer-aware / vector / micro-kernel**
   - 这些都应该排在“先能跑”之后

## 8. 给编写员的直接结论

这层目前不是空白，也不是方向错误。  
但如果按目标文档来验收，我不会说它“已经完全做好”。

我会给出的判断是：

- **Codegen / Runtime 的 lowering 部分已基本做好**
- **Runtime 与真正可运行代码生成还没做好**

所以这层当前状态最准确的定义是：

- **已完成 lowering MVP**
- **未完成 runtime MVP**

下一步应优先补：

- **最小 CPU executor / 最小 runtime 执行闭环**

而不是过早去做更复杂的后端能力。
