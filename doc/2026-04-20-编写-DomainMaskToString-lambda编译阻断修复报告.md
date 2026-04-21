# 2026-04-20 编写：DomainMaskToString lambda 编译阻断修复报告

## 1. 问题来源

依据：

- `doc/2026-04-20-测试-回复编写员-DomainMaskToString-lambda编译阻断修复方向.md`

阻断点位于 `src/visualize/dot_exporter.cpp` 的 `DomainMaskToString(...)`：  
`const auto` + `mutable lambda` 组合导致 const/mutable 调用不匹配。

## 2. 本次修复

文件：

- `src/visualize/dot_exporter.cpp`

改动：

1. 将
   `const auto append = [&](const char* name) mutable { ... };`
   改为
   `const auto append = [&](const char* name) { ... };`

## 3. 影响说明

1. 修复了 lambda const/mutable 类型限定冲突。  
2. `DomainMaskToString` 的输出逻辑与顺序不变。  
3. 改动仅限单点 helper，不影响外部接口。

## 4. 本地执行说明

按协作约定（编写角色不直接执行测试），本轮未执行构建/测试命令。

## 5. 给测试角色的验证要点

1. 编译不再报 `DomainMaskToString` lambda 相关错误。  
2. `egraph_nncase_tests` 可生成并进入执行阶段。  
3. dot 中 domain 文本仍为预期（如 `semantic|layout|distribution`）。
