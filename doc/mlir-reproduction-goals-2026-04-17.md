# 基于 C++ / MLIR 复现 nncase 论文的目标文档

日期：2026-04-17

关联资料：

- [nncase 论文 PDF](/root/code1/cpp/egraph_nncase/doc/nncase_end_to_end_compiler_arxiv_2512.21571v1.pdf)
- [nncase egraph 调研](/root/code1/cpp/egraph_nncase/doc/nncase-egraph-web-survey.md)

## 1. 项目总目标

我们的长期目标，不是机械地把 `nncase` 的 C# 代码逐行翻译成 C++，而是用 `C++ + MLIR` 复现论文《nncase: An End-to-End Compiler for Efficient LLM Deployment on Heterogeneous Storage Architectures》中最核心的方法论，并逐步做成一个可以继续演化的研究型编译器原型。

这个目标可以拆成两层：

- 第一层是论文复现目标。
  - 重点复现论文中的 `e-graph based optimization`、`Auto Vectorize`、`SAT extract`、`Auto Distribution`、`Auto Schedule` 这些核心思想。
  - 复现的标准不是“代码长得像 nncase”，而是“关键中间表示、关键搜索机制、关键优化路径、关键实验现象能对上论文叙述”。

- 第二层是工程落地目标。
  - 用 `MLIR` 承担 IR、lowering、代码生成和后端组织。
  - 用自定义 `e-graph` 引擎承担 equality saturation，而不是把 MLIR 原生 pattern rewrite 强行当成 e-graph。
  - 保证整个系统未来可以继续扩展成更完整的编译框架，而不是一次性的实验脚本。

## 2. 基本判断与技术立场

### 2.1 对 nncase 的判断

当前开源 `nncase` 的编译器主干主要是 C#，尤其是：

- `src/Nncase.Compiler`
- `src/Nncase.EGraph`
- `src/Nncase.Passes`

但它并不是纯 C# 工程。runtime、target runtime、native binding 和部分底层模块使用了 C++。这说明：

- `nncase` 的“优化器”和“编译流程组织”偏 C#
- `nncase` 的“运行时”和“部分底层执行支撑”偏 C++

因此，我们不能简单理解成“用 C++ 重写 nncase”，而应该理解成：

- 用 `C++/MLIR` 重建一套论文方法对应的编译器结构
- 在关键抽象上向论文靠拢
- 在实现路径上不必绑定 C# 设计

### 2.2 对 MLIR 的判断

我们选择 `MLIR`，不是因为它天然提供了 e-graph，而是因为它非常适合做：

- 自定义 IR / Dialect
- 多层 lowering
- pattern conversion
- affine / scf / linalg / vector / llvm 后端链路
- 可维护的 pass 基础设施

但 MLIR 本身并不直接等于论文中的 equality saturation 系统。论文强调的是：

- non-destructive rewriting
- e-class / e-node 结构
- saturation 后统一 extract
- cost-guided global selection

而 MLIR 常规 pattern rewrite 更像：

- destructive rewrite
- 顺序式 pass 执行
- 局部变换优先

因此我们的技术立场应当明确：

- `MLIR` 负责承载 IR 和后续 lowering
- `e-graph` 由我们自己在 C++ 中实现
- 两者通过导出 / 回填接口配合，而不是互相替代

## 3. 总体技术路线

整个系统建议分成五层。

### 3.1 Frontend 层

这一层负责输入模型或测试子图，并把它们转成我们的逻辑 IR。

初期不追求完整 ONNX 导入，原因很简单：

- ONNX 前端工作量大
- 会把大量时间耗在格式兼容和算子细节上
- 这些工作对复现论文核心方法帮助不大

所以第一阶段建议：

- 先手工构造 attention-like 子图
- 再补一批小型基准图
  - transpose 链
  - binary/unary + transpose
  - MatMul + Exp + MatMul
  - 带 layout conflict 的简单子图

等核心优化跑通后，再考虑：

- 小范围 ONNX importer
- 或者从已有 MLIR/tosa/linalg 输入开始

### 3.2 Logical IR 层

这一层表示“尚未做 layout / distribution 决策”的逻辑图。

这里建议定义一个比较克制的自定义 Dialect，例如：

- `nn.graph`

其中包含：

- `MatMul`
- `Exp`
- `Add`
- `Transpose`
- `Reshape`
- `Pack`
- `Unpack`
- `Shard` / `Reshard` / `Box` 的抽象占位

这层 IR 的职责是：

- 保持语义清晰
- 便于导出到 e-graph
- 便于后续把 extract 的结果重新回填成 MLIR

不要在这个阶段过早绑定具体硬件 intrinsic，否则会污染搜索空间。

### 3.3 E-Graph 层

这是整个项目的核心。

这一层不建议直接建在 MLIR SSA 结构内部，而应该用独立的 C++ 数据结构实现：

- `EClass`
- `ENode`
- `UnionFind`
- `Memo`
- `Rebuild`
- `Saturate`
- `Extract`

原因是论文里的核心能力恰恰来自于：

- 非破坏式等价扩张
- 一个表达式同时存在多个等价候选
- 所有候选在饱和后统一做全局选择

如果把这层硬塞进传统 SSA 原地改写流程里，会很快丢掉论文最有价值的部分。

这一层的设计要求是：

- 节点必须带类型信息
- 节点必须带 shape 信息
- 布局候选必须被显式表示
- 未来做 distribution 时，必须还能挂 SBP / placement 属性

### 3.4 Lowering 层

extract 完成后，我们再把最终选中的图回填成 MLIR，并走常规 lowering。

推荐路线：

- 先回填到我们自己的 `nn.graph`
- 再 lower 到 `linalg/tensor`
- 然后根据需要 lower 到 `scf` / `affine` / `vector`
- 最后再到 `llvm`

对 Auto Vectorize 来说，比较自然的落点是：

- `linalg.pack`
- `linalg.unpack`
- `linalg.mmt4d`
- `vector` dialect

也就是说：

- 搜索发生在 e-graph
- 确定结果后，才映射到 MLIR 标准 / 半标准方言

### 3.5 Codegen / Runtime 层

第一阶段不要试图完整复现论文中的 NTT / NTTD。

更稳的做法是：

- 先做 CPU 路径
- 先生成可运行的基础代码
- 先保证语义正确和中间优化闭环成立

等前面的核心搜索能力稳定后，再逐步增强：

- buffer-aware codegen
- 更激进的 vector lowering
- 小型 runtime
- micro-kernel 接口

## 4. 分阶段目标

### 4.1 第一阶段目标：只复现 E-Graph Based Optimization

这是当前最重要、最现实、最值得立即投入的目标。

目标内容：

- 复现论文 `3.1.1 Equality Saturation`
- 复现 transpose 相关示例
- 实现基本 e-graph
- 支持 rewrite rule 扩张
- 支持 cost-guided extract

阶段完成标准：

- 输入一个简单逻辑图
- 能构建 e-graph
- 能执行若干 rewrite 直到 saturation
- 能根据 cost 选出最优图
- 能导出最终图并验证语义正确

这一步不需要：

- 完整 MLIR 后端
- 完整 ONNX importer
- distributed search
- auto schedule

### 4.2 第二阶段目标：复现 Auto Vectorize

这一阶段是论文里最适合先做出“像论文”的部分。

目标内容：

- 实现 `MetaPackOperation`
- 实现 `FoldNopPack`
- 构造带 layout conflict 的 attention-like 子图
- 让 e-graph 同时容纳 flat layout 和 blocked layout 候选
- 通过 cost model 自动选出更优布局路径

这里的关键不是“有 Pack/Unpack”，而是：

- layout 候选要同时存在
- 决策不能靠贪心
- extract 必须能看到全链路 layout 保持带来的收益

阶段完成标准：

- 在 `MatMul -> Exp -> MatMul` 这类图中
- 能生成多个 packed / unpacked 候选
- 能消去中间冗余 pack/unpack
- 能导出最终更优的 layout 流图

### 4.3 第三阶段目标：引入 SAT / CP-SAT 抽取

前两个阶段可以先用较简单的 extract 逻辑跑通，但论文明确强调：

- extract 不是简单贪心
- extract 是约束优化问题
- cost model 与可行性约束是统一考虑的

所以第三阶段应把 extract 提升为：

- 带布尔选择变量的优化问题
- 显式约束 e-class / e-node 选择关系
- 支持根节点必选、子节点依赖、唯一性等约束

后续如果要贴近论文，可以接：

- OR-Tools CP-SAT

这个阶段完成后，我们的系统才真正从“重写原型”走向“论文式优化器原型”。

阶段完成标准：

- extract 由求解器完成，而不是手写局部最优逻辑
- cost 能进入目标函数
- feasibility constraints 能正确表达
- 对同一个 saturated e-graph，可以稳定抽出全局可行解

### 4.4 第四阶段目标：复现 Auto Distribution

这是第二个大难点，复杂度明显高于 Auto Vectorize。

目标内容：

- 引入 SBP 抽象
  - `Split`
  - `Broadcast`
  - `Partial`
- 为节点引入 placement / ND-SBP 表示
- 构建 distributed e-graph
- 能表达 reshard / boxing / communication 候选
- 在 extract 中引入通信代价与内存约束

这一阶段最关键的抽象不是通信算子本身，而是：

- “同一逻辑节点在不同 SBP 下的多个等价 distributed 版本”

这和普通图优化完全不同，必须把它作为 e-graph 的一等公民。

阶段完成标准：

- 对小图能自动生成多个 distributed strategy
- 能计算 communication cost
- 能过滤不合法的 SBP 组合
- 能用约束抽取出满足 memory limit 的策略

### 4.5 第五阶段目标：复现 Auto Schedule

这一阶段是整篇论文里工程量最大的一块，必须最后做。

目标内容：

- 引入 tile graph / tiered tile graph
- 结构空间与参数空间分离
- 外层用搜索方法处理结构
- 内层用分析模型处理参数

论文里是：

- 结构搜索：MCTS
- 参数搜索：MINLP

我们不一定第一版就完全照搬，但应尽量保持同样的分层思想。

这一阶段的建议实现策略是：

- 先做一个极小规模的 tile graph 表达
- 先支持少数算子
- 先支持 CPU 内存层级上的简单案例
- 再考虑扩展更复杂调度

阶段完成标准：

- 给定小型 fused subgraph
- 可以生成 tile-level 结构候选
- 可以比较不同 loop / fusion 方案
- 可以选出较优 schedule 并映射到 MLIR affine/scf/vector 变换

## 5. MVP 目标

整个项目的第一个真正有价值的里程碑，不应该是“能编译很多模型”，而应该是下面这个最小可行系统：

- 输入：手写 attention-like 子图
- 表示：自定义 `nn.graph` MLIR + 独立 e-graph
- 优化：支持 equality saturation
- 规则：至少支持 transpose 规则和 pack/unpack 规则
- 代价：有一个最基本的 roofline 风格 cost model
- 抽取：至少支持一种求解式 extract
- 输出：能回填为 MLIR，并 lower 到可执行 CPU 代码

这个 MVP 一旦成立，说明下面几件事已经成立：

- 我们的 IR 分层没走偏
- e-graph 引擎是可工作的
- MLIR 与 e-graph 的接口是闭环的
- 论文的最核心思想已经被我们抓住

## 6. 核心设计原则

### 6.1 不做源码翻译，做结构复现

我们不是要做：

- “C# 版 nncase 的 C++ 移植”

我们要做的是：

- “用 C++/MLIR 重新组织并复现论文中的关键编译方法”

这两个目标差别非常大。前者会把我们绑死在现有实现细节里，后者才适合研究和长期演化。

### 6.2 把 e-graph 当成独立优化引擎

这是整个项目最重要的架构原则。

我们不能让 e-graph 退化成：

- 一个普通 pass
- 一组 MLIR rewrite pattern
- 一次性图改写工具

e-graph 必须是系统里的核心优化引擎，拥有：

- 独立的数据结构
- 独立的重写循环
- 独立的 extract 逻辑
- 明确的输入输出接口

### 6.3 先做单机 CPU，再做更复杂目标

如果一开始就追求：

- 多设备
- 多后端
- 完整 runtime
- 高性能 kernel library

那项目会很快失控。

正确路径应该是：

- 先证明方法正确
- 再逐步做强后端能力

### 6.4 先把搜索闭环做通，再优化性能

研究原型最容易犯的错误是：

- 还没有形成稳定的 IR -> saturation -> extract -> lowering 闭环
- 就开始做大量性能微调

这会导致系统结构越来越乱。

我们必须优先保证：

- 表示正确
- 搜索正确
- 抽取正确
- 结果可验证

性能优化应该在闭环成立后再逐步推进。

## 7. 关键技术模块的明确目标

### 7.1 IR 模块

目标：

- 定义逻辑图表达
- 定义 layout 表达
- 为 distribution 留出属性位置
- 为 lowering 提供稳定接口

要求：

- 类型系统清晰
- shape 明确
- layout 不能只放在注释里，必须可计算

### 7.2 E-Graph 模块

目标：

- 支持 expression intern
- 支持 union / rebuild
- 支持 saturation
- 支持 typed equivalence

要求：

- 结构清晰，可测试
- 可打印调试信息
- 后续容易接 cost model 和 solver

### 7.3 Rewrite 模块

目标：

- 实现规则注册
- 实现 pattern match
- 实现规则应用与新节点加入

要求：

- 规则语义清晰
- 能区分 layout rule、algebraic rule、distribution rule
- 不能让规则直接破坏已有等价结构

### 7.4 Cost Model 模块

目标：

- 给 extract 提供可比较的成本
- 支持 compute cost
- 支持 memory traffic
- 后续扩展 communication cost

要求：

- 第一版先可用，不追求特别精确
- 但必须能体现“全链路 layout 保持”优于“反复 pack/unpack”

### 7.5 Extract 模块

目标：

- 从 saturated e-graph 中提取一个全局可行解

要求：

- 不采用简单局部贪心
- 能承载 solver 化方向
- 未来支持 memory capacity 等硬约束

### 7.6 Lowering / Codegen 模块

目标：

- 把最优图重新落回 MLIR
- 走标准 lowering 到 CPU 可执行结果

要求：

- 路径短
- 可验证
- 不要过早引入过多 runtime 复杂度

## 8. 当前不做或暂缓做的内容

为了保证项目节奏，以下内容应明确标记为“暂缓”：

- 完整 ONNX importer
- 完整 LLM end-to-end 模型编译
- 完整多设备 runtime
- 完整 NTT / NTTD 体系
- 完整论文 benchmark 复刻
- 大规模 kernel hand tuning

这些内容不是不重要，而是它们都建立在核心优化闭环已经成立的前提上。

## 9. 主要风险与规避策略

### 9.1 风险：把 MLIR pattern rewrite 误当成 e-graph

后果：

- 会丢失非破坏式搜索能力
- 很难表达论文里的 saturation 过程
- 很快退化成普通局部 pass

规避：

- 从一开始就把 e-graph 独立实现
- 明确 MLIR 只负责承载和 lowering

### 9.2 风险：过早追求完整论文覆盖

后果：

- 工程范围爆炸
- 核心问题还没解决就被外围问题淹没

规避：

- 先只做 `3.1`
- 再做 `Auto Vectorize`
- 再接 SAT extract
- 然后才考虑 distribution 和 schedule

### 9.3 风险：过早绑定具体后端

后果：

- IR 被硬件细节污染
- 搜索空间表达不稳定

规避：

- 逻辑层与后端层严格分离
- 后端选择在 extract 之后再逐步具体化

### 9.4 风险：cost model 太弱导致搜索失真

后果：

- 候选虽然多，但抽出来的图没有实际意义

规避：

- 第一版就至少纳入 compute + memory traffic
- 对最关键案例人工验证 cost 排序是否合理

## 10. 里程碑建议

### 里程碑 A：基础设施成型

完成内容：

- 工程骨架
- 自定义 MLIR dialect
- 独立 e-graph 数据结构
- 最简单图导入导出

### 里程碑 B：Equality Saturation 跑通

完成内容：

- transpose 类规则
- saturation
- 基本 extract
- 正确性验证

### 里程碑 C：Auto Vectorize 跑通

完成内容：

- `MetaPackOperation`
- `FoldNopPack`
- attention-like 子图案例
- 选出更优 layout 路径

### 里程碑 D：Solver 化 Extract 成型

完成内容：

- CP-SAT 接入
- 全局选择约束
- 成本驱动提取

### 里程碑 E：Auto Distribution 原型

完成内容：

- SBP 抽象
- distributed e-graph
- communication + memory 约束

### 里程碑 F：Auto Schedule 原型

完成内容：

- tile graph
- 结构搜索
- 参数优化
- 小规模 schedule 案例

## 11. 当前的直接执行目标

结合上面的整体规划，当前最应该立即开始的工作不是继续做文档，而是进入第一个可执行阶段。

当前直接目标应当定义为：

1. 建立一个最小 C++/MLIR 工程骨架。
2. 定义一个足够小的逻辑 Dialect，只覆盖第一阶段需要的算子。
3. 实现独立的 e-graph 核心数据结构。
4. 先用 transpose 例子复现论文 `3.1.1` 的 phase-ordering 问题与 equality saturation 解法。
5. 再加入 `Pack/Unpack` 与 `MatMul -> Exp -> MatMul` 的 Auto Vectorize 最小案例。

只有这几步真的落地，本文档才会从“目标文档”变成“执行中的路线图”。

## 12. 结束语

这个项目的关键不在于把所有内容一次做完，而在于始终守住三个核心原则：

- 先复现论文最核心的方法，再扩展外围能力
- 让 MLIR 和 e-graph 各司其职，而不是混成一层
- 每一阶段都形成一个可运行、可验证、可继续迭代的闭环

如果后续执行过程中出现范围膨胀、抽象混乱或实现路径摇摆，应当回到本文件，优先检查是否偏离了：

- “先 `3.1`，后 `3.1.2`，再 solver，最后 distribution/schedule” 这个主轴
- “e-graph 独立于 MLIR rewrite” 这个核心架构原则
