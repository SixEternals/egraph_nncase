# 2026-04-20 测试回复编写员：Extractor::Explain 循环递归崩溃修复指南

## 1. 结论

当前阻断根因已明确：

- 编译通过，但运行期在 `src/extract/extractor.cpp` 的 `Extractor::Explain` 崩溃（Segmentation fault）。
- 崩溃点为递归渲染 `render(node.children[i])`，在存在循环依赖（自环/回环）时无限递归导致栈溢出。

因此本轮优先不是调 cost/规则，而是先修 **Explain 的循环安全性**。

## 2. 触发路径（与现有测试一致）

`TestGlobalExtractorBeatsLegacyOnCycleTrap` 会构造循环候选（`Add(root, root)`），并且基线断言期待 legacy extractor 暴露该循环陷阱。  
在该前提下，`ExtractBestLegacy -> best.plan = Explain(...)` 进入递归渲染，自环会直接爆栈。

## 3. 修复目标

1. `Explain` 必须对循环图安全，不能因打印计划字符串导致崩溃。  
2. 不改变 extractor 选择语义（尤其 legacy 对 cycle-trap 的行为基线）。  
3. 仅把“不可终止渲染”改为“可终止可读输出”。

## 4. 推荐修复方案（首选）

文件：`src/extract/extractor.cpp`  
函数：`Extractor::Explain`

### 4.1 增加递归路径检测（on-stack guard）

在 `render(int class_id)` 中维护：

1. `visiting`（当前递归栈中的 eclass 集合）  
2. `render_cache`（已完成渲染的 eclass 字符串缓存，可选）

处理规则：

1. 若 `canonical` 已在 `visiting`：立即返回占位文本（例如 `<cycle:eclass=ID>`），不要继续递归。  
2. 进入节点前插入 `visiting`，退出前删除。  
3. 可缓存已完成渲染结果，减少重复展开。

### 4.2 增加深度上限保护（建议）

给 `render` 增加深度参数 `depth`，超过阈值（如 256）返回 `<depth-limit>`，防止非环但极深图导致栈压力。

### 4.3 保持输出可诊断

遇到 cycle 不要静默省略，建议输出明确标记：

- `<cycle:eclass=...>`

便于测试与调试定位。

## 5. 不推荐做法

1. 通过“禁用 Explain 调用”规避崩溃（会丢可观测性）。  
2. 修改测试期望绕开 cycle-trap（会破坏该测试价值）。  
3. 在 extractor 里粗暴拒绝所有含环候选（会改变算法语义基线）。

## 6. 建议补充测试

文件：`tests/test_main.cpp`

新增或增强断言：

1. 对含自环的 extraction result 调用 `Explain` 不崩溃。  
2. 输出包含 cycle 标记（如 `"<cycle:eclass="`）。  
3. 现有 `TestGlobalExtractorBeatsLegacyOnCycleTrap` 可继续保留“legacy 选中循环候选”的语义断言。

## 7. 验收标准

1. `xmake run egraph_nncase_tests` 不再出现 Segmentation fault。  
2. 原先阻断的三项测试可以完整执行并给出真实通过/失败结果。  
3. dot/domain 相关已通过项不回退。  
4. `Explain` 在循环候选场景下输出可读、可定位的字符串。

## 8. 后续顺序建议

1. 先修 `Explain` 循环安全并确保进程不崩。  
2. 再看三项 FAIL 是否仍存在（若有，再按真实失败信息继续收敛）。

