# nncase 中 egraph 相关内容汇总

检索时间：2026-04-17

检索范围：只使用 `kendryte/nncase` 官方 GitHub 仓库、Release、Pull Request、Issue 等一手来源；没有采用第三方转述。

## 1. 结论概览

`nncase` 里确实存在一套独立的 `egraph` 子模块，目录为：

- `https://github.com/kendryte/nncase/tree/master/src/Nncase.EGraph`

这套能力不是零散规则，而是完整接入编译流程的子系统，至少包括：

- 依赖注入入口：`AddEGraph()`
- egraph pattern match
- egraph rewrite
- egraph cost model
- SAT/CP-SAT extract
- dot 图打印与成本打印
- 多组单元测试与融合测试

同时，官方 Release 中可以明确看到 egraph 在多个版本中持续演进，比较直接的版本节点是：

- `v2.6.0`：`Feature/egraph fakepass`
- `v2.8.0`：`GNNE-1714:Fix/search time egraph`
- `v2.8.2`：`Feature/egraph extract constrains`

## 2. 代码入口与集成位置

### 2.1 宿主注册

官方编译宿主在 `ConfigureBuiltinModules()` 中显式注册了 `AddEGraph()`：

- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Compiler/Hosting/CompilerHostBuilderExtensions.cs`

egraph 的服务注册入口在：

- `https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/EGraphApplicationPart.cs`

对应作用：

- `AddEGraph()` 会注册 `PatternMatchModule`
- `AddEGraph()` 会注册 `TransformModule`

### 2.2 编译管线中的 egraph pass

编译器中可以直接看到 egraph pass 的接入点：

- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Compiler/Compiler.cs`

比较关键的地方有：

- `EGraphRulesPass("NeutralOptimizeTranspose")`
- `EGraphPassWithQuantize("AssignRanges")`
- 还保留了一段被注释掉的 `EGraphPass("NeutralOptimizeClamp")`

这说明 egraph 在 `nncase` 里至少被用于：

- 中性优化规则重写
- 量化相关范围分配
- 一部分曾尝试或计划中的优化 pass

### 2.3 CLI 可见的 egraph 调试能力

CLI 的 `--dump-flags` 里明确暴露了 `EGraphCost`：

- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Cli/Compile.cs`

这说明从用户接口层面，官方已经把 egraph 的 cost dump 当成可调试能力暴露出来，而不是纯内部实现。

## 3. `src/Nncase.EGraph` 目录内容

官方目录：

- `https://github.com/kendryte/nncase/tree/master/src/Nncase.EGraph`

### 3.1 根入口

- `EGraphApplicationPart.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/EGraphApplicationPart.cs`
  - 作用：注册 egraph 相关 application part。

### 3.2 CostModel

- `EGraphCostEvaluator.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/CostModel/EGraphCostEvaluator.cs`
  - 作用：遍历 eclass/enode，计算每个 enode 的代价。
- `EGraphCostModel.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/CostModel/EGraphCostModel.cs`
  - 作用：保存 cost 结果。
- `EGraphCostPrinter.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/CostModel/EGraphCostPrinter.cs`
  - 作用：将 cost 附着到 dot 图。
- `EGraphSatPrinter.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/CostModel/EGraphSatPrinter.cs`
  - 作用：把 SAT 选择结果附着到 dot 图。

### 3.3 Passes

- `EGraph.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/EGraph.cs`
  - 作用：核心 egraph 结构，包含 `Add`、`Union`、`Rebuild` 等操作。
- `EGraphExtensions.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/EGraphExtensions.cs`
  - 作用：扩展 `Extract()`，把 cost evaluator 与 extractor 串起来。
- `EGraphExtractor.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/EGraphExtractor.cs`
  - 作用：基于 OR-Tools CP-SAT 做 egraph extract，并支持外部约束 `EGraphExtractConstrains`。
- `EGraphMatchPrinter.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/EGraphMatchPrinter.cs`
  - 作用：打印 match 结果。
- `EGraphPrinter.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/EGraphPrinter.cs`
  - 作用：把 egraph 导出成 dot 图。
- `RewriteProvider.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/RewriteProvider.cs`
  - 作用：执行 egraph rewrite；内部使用 `EGraphMatcher`、`Union`、`Rebuild`、`Extract`。
- `TransformModule.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/Passes/TransformModule.cs`
  - 作用：注册 `IEGraphRewriteProvider`。

### 3.4 PatternMatch

- `EGraphMatchProvider.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/PatternMatch/EGraphMatchProvider.cs`
  - 作用：对外暴露 egraph match provider。
- `EGraphMatcher.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/PatternMatch/EGraphMatcher.cs`
  - 作用：以 enode/eclass 为基础执行 pattern match。
- `MatchContext.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/PatternMatch/MatchContext.cs`
  - 作用：维护 match scope 与中间状态。
- `PatternMatchModule.cs`
  - 链接：`https://github.com/kendryte/nncase/blob/master/src/Nncase.EGraph/PatternMatch/PatternMatchModule.cs`
  - 作用：注册 `EGraphMatchProvider`。

## 4. 从代码里能确认出的 egraph 设计点

下面这些不是猜测，而是能从官方代码直接确认的点：

- `EGraph` 维护了 `Expr -> ENodeEntry` memo、`ENode -> ENodeEntry` 映射、`EClass` 集合和 `worklist`。
- `Union()` 负责把两个 `EClass` 合并，并在后续 `Rebuild()` 中修复结构。
- `RewriteProvider` 会不断执行 pattern match，然后把新表达式加入 egraph，再做 `Union` 和 `Rebuild`，直到版本不再变化。
- `Extract()` 不是简单贪心，而是先做 cost evaluation，再走 `EGraphExtractor`。
- `EGraphExtractor` 使用 `Google.OrTools.Sat` 的 `CpModel` / `CpSolver`。
- 提取阶段支持额外约束回调 `EGraphExtractConstrains`，这和 `Feature/egraph extract constrains` 的演进是一致的。
- `EGraphExtractor` 暴露了两个环境变量控制求解：
  - `SOLVE_MAX_TIME`
  - `SOLVE_PROCESSOR_COUNT`
- 并行相关实现至少体现在两个位置：
  - `RewriteProvider.cs` 中的 `PARALLEL_MATCH`
  - `EGraphExtractor.cs` 中 CP-SAT `num_workers`

## 5. 官方测试中的 egraph 入口

这些测试文件直接命中 egraph：

- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/EGraph/UnitTestEGraph.cs`
- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/EGraph/UnitTestVrp.cs`
- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/Match/UnitTestEGraphMatch.cs`
- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/Rewrite/UnitTestEGraphRewrite.cs`
- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/Rewrite/Fusion/UnitTestEGraphFusion.cs`
- `https://github.com/kendryte/nncase/blob/master/src/Nncase.Tests/CostModel/UnitTestEGraphCostModel.cs`

从测试名能直接看出，官方至少覆盖了：

- egraph 基本结构
- egraph dump
- egraph match
- egraph rewrite
- egraph fusion
- egraph cost model
- egraph 的 VRP / SAT 相关行为

## 6. Release 中明确出现的 egraph 条目

我直接抓了官方 Release 页面，能确认到下面这些版本条目：

### 6.1 `v2.6.0`

- Release：`https://github.com/kendryte/nncase/releases/tag/v2.6.0`
- 条目：`Feature/egraph fakepass`
- 关联 PR：`https://github.com/kendryte/nncase/pull/1111`
- PR 描述：
  - `change some transform to egraph`
  - `revise some bugs for quant as to json`
  - `revise some bugs for k230 tiling`

### 6.2 `v2.8.0`

- Release：`https://github.com/kendryte/nncase/releases/tag/v2.8.0`
- 条目：`GNNE-1714:Fix/search time egraph`
- 关联 PR：`https://github.com/kendryte/nncase/pull/1155`
- PR 描述：
  - 修改 egraph search time，避免 deadlock

### 6.3 `v2.8.2`

- Release：`https://github.com/kendryte/nncase/releases/tag/v2.8.2`
- 条目：`Feature/egraph extract constrains`
- 关联 PR：`https://github.com/kendryte/nncase/pull/1175`
- PR 描述：
  - 恢复 `egraph-extract-constains`
  - 调整 `SwapBinaryArgs` 顺序

## 7. GitHub 上直接命中的 egraph 相关 PR / Issue 时间线

下面是用 GitHub 搜索 `egraph repo:kendryte/nncase` 直接拿到、且与 egraph 明确相关的条目。日期均为 GitHub 页面上的 UTC 时间。

### 2022

- `2022-12-03` PR `#716`：fix egraph dumped dot can't open bug / add conv + pad pass
  - `https://github.com/kendryte/nncase/pull/716`
- `2022-12-09` PR `#719`：Feature/rebuild ir egraph fusion
  - `https://github.com/kendryte/nncase/pull/719`
- `2022-12-26` PR `#747`：fix egraph cost print
  - `https://github.com/kendryte/nncase/pull/747`

### 2023

- `2023-01-06` PR `#760`：Feature/rebuild ir egraph extract with marker
  - `https://github.com/kendryte/nncase/pull/760`
- `2023-01-09` PR `#762`：Fix Graph extract marker with const
  - `https://github.com/kendryte/nncase/pull/762`
- `2023-01-14` PR `#778`：Add Fold Conv2D+BatchNormal
  - `https://github.com/kendryte/nncase/pull/778`
  - 内容里直接提到 `ReluToClamp`、`CombineClampMul`、`CombineClampAdd`、`FoldConv2DMulAdd`
- `2023-01-30` PR `#789`：Feature/parallel egraph match
  - `https://github.com/kendryte/nncase/pull/789`
- `2023-01-31` PR `#792`：Fix egraph marker cost evaluator
  - `https://github.com/kendryte/nncase/pull/792`
- `2023-02-07` PR `#798`：Fix EGraph Cost Accumulation
  - `https://github.com/kendryte/nncase/pull/798`
- `2023-02-24` PR `#815`：speed up unroll evaluate
  - `https://github.com/kendryte/nncase/pull/815`
  - 内容里提到新增 egraph CSE test case
- `2023-03-22` PR `#847`：Add DCE
  - `https://github.com/kendryte/nncase/pull/847`
  - 内容里提到 `Add DCE after egraph extract`
- `2023-03-23` PR `#854`：Support Fusion in Argument
  - `https://github.com/kendryte/nncase/pull/854`
  - 内容里提到 `fix egraph leaf comparer`
- `2023-05-11` PR `#921`：Fix EGraph Cost accumulate bug
  - `https://github.com/kendryte/nncase/pull/921`
- `2023-06-08` PR `#963`：Feature/egraph sat extract
  - `https://github.com/kendryte/nncase/pull/963`
- `2023-06-19` PR `#970`：Add parallel solve
  - `https://github.com/kendryte/nncase/pull/970`
  - 内容里提到并行求解和最大求解时间
- `2023-06-20` PR `#975`：fix sat extractor
  - `https://github.com/kendryte/nncase/pull/975`
- `2023-07-14` PR `#1008`：Feature/online compile
  - `https://github.com/kendryte/nncase/pull/1008`
  - 内容里提到 `online cost evaluator provider`
- `2023-08-16` Issue `#1056`：双输入 onnx 编译报错
  - `https://github.com/kendryte/nncase/issues/1056`
  - 堆栈里直接出现 `EGraphCostEvaluator`、`EGraphExtractExtensions.Extract`、`EGraphExtractPass.RunCoreAsync`
- `2023-10-26` PR `#1111`：Feature/egraph fakepass
  - `https://github.com/kendryte/nncase/pull/1111`
- `2023-12-25` PR `#1150`：adjust for processor counter
  - `https://github.com/kendryte/nncase/pull/1150`
  - 内容里提到 egraph search 使用 CPU 数量调整为总核数的一半

### 2024

- `2024-01-05` PR `#1155`：Fix/search time egraph
  - `https://github.com/kendryte/nncase/pull/1155`
- `2024-03-11` PR `#1175`：Feature/egraph extract constrains
  - `https://github.com/kendryte/nncase/pull/1175`

## 8. 检索后没有发现的内容

这次检索里，我没有在官方一手来源中找到以下类型的独立文档：

- 官方文档站里专门讲 egraph 原理的页面
- `docs/` 或 `wiki` 中单独介绍 nncase egraph 的文档
- 单独的设计文档、RFC、白皮书

换句话说，`nncase` 关于 egraph 的公开信息，主要还是散落在：

- `src/Nncase.EGraph` 代码
- 编译管线接入代码
- 测试代码
- Release
- Pull Request / Issue

## 9. 本次检索用到的核心入口

- 仓库首页：`https://github.com/kendryte/nncase`
- egraph 模块目录：`https://github.com/kendryte/nncase/tree/master/src/Nncase.EGraph`
- 编译器入口：`https://github.com/kendryte/nncase/blob/master/src/Nncase.Compiler/Compiler.cs`
- 编译宿主入口：`https://github.com/kendryte/nncase/blob/master/src/Nncase.Compiler/Hosting/CompilerHostBuilderExtensions.cs`
- CLI 入口：`https://github.com/kendryte/nncase/blob/master/src/Nncase.Cli/Compile.cs`
- Releases：`https://github.com/kendryte/nncase/releases`
- GitHub 搜索：`https://github.com/kendryte/nncase/issues?q=egraph`

## 10. 备注

如果后面你要继续做 `egraph_nncase` 方向的工作，这份文档最有用的切入顺序通常是：

1. 先读 `src/Nncase.EGraph/Passes/EGraph.cs`
2. 再读 `RewriteProvider.cs` 和 `EGraphExtractor.cs`
3. 然后对照 `Compiler.cs` 看 pass 是怎么接进主编译流程的
4. 最后结合 `UnitTestEGraph*`、`UnitTestEGraphRewrite*`、`UnitTestEGraphFusion*` 追行为
