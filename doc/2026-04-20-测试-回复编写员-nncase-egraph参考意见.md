# 2026-04-20 测试回复编写员：nncase e-graph 参考意见

## 1. 目的

结合 ` /root/code1/others_compiler/nncase ` 中 e-graph 相关实现，对当前仓库的 e-graph/extractor 问题给出可执行参考意见，重点用于修复并稳定：

1. `Extractor::Explain` 循环递归崩溃。  
2. extraction 与调试输出耦合过紧导致稳定性风险。  
3. 环路候选在抽取阶段的可行性约束不足。

## 2. 参考实现位置（nncase）

1. `src/Nncase.EGraph/Passes/EGraph.cs`  
   - EGraph 主体、Union/Rebuild/Repair/worklist。  
2. `src/Nncase.EGraph/Passes/EGraphExtractor.cs`  
   - 抽取流程、no-cycle 约束、最终构建。  
3. `src/Nncase.EGraph/Passes/EGraphExtensions.cs`  
   - Extract 前先统一类型/语义。  
4. `src/Nncase.EGraph/CostModel/EGraphCostEvaluator.cs`  
   - 成本评估与 eclass/enode 代价迭代。  
5. `src/Nncase.EGraph/CostModel/EGraphCostPrinter.cs`  
   - 仅负责可视化，不干扰核心抽取正确性。  
6. `src/Nncase.Core/Passes/EClass.cs` / `ENode.cs`  
   - EClass/ENode 基础结构、Find/canonicalize/used-by 维护。

## 3. 对当前仓库最有价值的参考点

### 3.1 抽取与展示解耦（强烈建议）

nncase 的提取主逻辑与打印逻辑是分开的：  

- 先得到可行解/最优解；  
- 再做 dot 或文本展示。  

建议：

1. 当前仓库 `Extractor::ExtractBest*` 中，`Explain(...)` 失败不得影响 `success/cost/selected_node_index`。  
2. `Explain` 仅作调试输出，异常路径应降级为占位文本而非崩溃。

---

### 3.2 抽取阶段显式处理环（不仅在 Explain 兜底）

nncase 在 SAT 模型中有 no-cycle 约束（`EliminateAllCycles`），不是把循环问题留给打印阶段。  

建议：

1. 短期：先修 `Explain` 的循环安全（防崩）。  
2. 中期：在 global extractor 里加入“环不可行”策略（已有 `visiting` 雏形，可继续强化）。  
3. legacy extractor 保留基线语义，但也要保证输出可终止。

---

### 3.3 root 必须是一等状态

nncase 的 `IEGraph.Root` 是明确状态，抽取固定从 root 开始。  

建议：

1. 保持当前 `SetRootChecked` 设计。  
2. 手工构图测试必须显式设 root，避免隐式行为。  
3. 在 extractor 入口对 `root<0` 给出明确错误上下文（而非静默失败）。

---

### 3.4 构建/解释路径使用 memo，避免重复递归

nncase 的 `SatExprBuildVisitor` 使用 `_memo`，可避免重复展开和循环路径失控。  

建议：

1. `Explain` 引入双机制：  
   - `visiting`（检测当前递归环）  
   - `render_cache`（缓存已渲染 eclass）  
2. 对循环返回显式标记：`<cycle:eclass=...>`。  
3. 可加 `depth_limit` 兜底防极深图。

## 4. 建议执行顺序（给编写员）

1. **P0**：修 `Extractor::Explain` 循环安全（visiting/cache/depth-limit）。  
2. **P0**：确保 `Explain` 失败不影响 extraction 主结果。  
3. **P1**：在 global extraction 继续强化环不可行规则（参考 nncase no-cycle 思路）。  
4. **P1**：补测试：循环图 Explain 不崩、输出含 cycle 标记、提取结果仍可判定。

## 5. 预期验收标准

1. `egraph_nncase_tests` 不再因 `Explain` 递归崩溃。  
2. 三项历史 FAIL 至少能跑完并给出真实断言结果。  
3. 对循环候选，日志/plan 中可见明确 cycle 标识。  
4. dot/domain 输出不回退。

