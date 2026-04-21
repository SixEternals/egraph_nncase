# 2026-04-20 编写：Extractor Explain 循环递归崩溃修复报告

## 1. 问题来源

依据：

- `doc/2026-04-20-测试-回复编写员-Extractor-Explain循环递归崩溃修复指南.md`

阻断根因为 `Extractor::Explain` 在循环候选（如 `Add(root, root)`）上无限递归，导致运行期栈溢出崩溃。

## 2. 修复内容

文件：

- `src/extract/extractor.cpp`

改动：

1. 在 `Explain` 的递归渲染中加入 **on-stack cycle guard**：  
   - `visiting` 集合记录当前递归路径。  
   - 若命中同一 eclass，立即返回占位文本：`<cycle:eclass=...>`。  
2. 增加渲染缓存：  
   - `render_cache` 缓存已完成渲染字符串，避免重复展开。  
3. 增加深度保护：  
   - `kExplainMaxDepth = 256`  
   - 超过上限返回 `<depth-limit:eclass=...>`。  

## 3. 测试断言补强

文件：

- `tests/test_main.cpp`

改动：

1. 在 `TestGlobalExtractorBeatsLegacyOnCycleTrap` 新增断言：  
   - `legacy_result.plan` 必须包含 `"<cycle:eclass="`，验证“循环可读输出而非崩溃”。

## 4. 影响说明

1. 不改变 extractor 选择策略（legacy/global 的选择逻辑保持不变）。  
2. 仅修复 Explain 的可终止性与可观测性。  
3. 循环候选场景下，输出从崩溃变为可诊断字符串。

## 5. 本地执行说明

按协作约定（编写角色不直接执行测试），本轮未执行构建/测试命令。

## 6. 给测试角色的验证要点

1. `xmake run egraph_nncase_tests` 不再出现 Explain 相关段错误。  
2. cycle-trap 用例中 `legacy_result.plan` 包含 `<cycle:eclass=`。  
3. 三项原 FAIL 可完整执行并暴露真实剩余状态。
