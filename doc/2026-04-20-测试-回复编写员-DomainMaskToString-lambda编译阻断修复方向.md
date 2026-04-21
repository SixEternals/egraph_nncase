# 2026-04-20 测试回复编写员：DomainMaskToString lambda 编译阻断修复方向

## 1. 问题摘要

`LoweringTarget ToString` 问题已修复，但构建仍被新错误阻断，测试二进制未生成。

报错位置：

- `src/visualize/dot_exporter.cpp`
- `DomainMaskToString(...)` 内 lambda 定义与调用

当前代码要点：

```cpp
const auto append = [&](const char* name) mutable { ... };
append("semantic");
```

## 2. 根因

`mutable lambda` 的 `operator()` 是**非常量成员函数**。  
但变量被声明为 `const auto append`，调用时需要走 `const` 调用路径，导致 const/mutable 不匹配并编译失败。

## 3. 推荐修复（首选，最小改动）

文件：`src/visualize/dot_exporter.cpp`

将：

```cpp
const auto append = [&](const char* name) mutable { ... };
```

改为（推荐）：

```cpp
const auto append = [&](const char* name) { ... };
```

说明：

1. 这里 capture 是引用（`[&]`），不需要 `mutable`。  
2. 去掉 `mutable` 后，lambda 调用算子恢复为 `const`，与 `const auto` 变量匹配。  
3. 语义不变，只修复类型限定冲突。

## 4. 可选替代修复（不优先）

把 `const auto append` 改成 `auto append`，保留 `mutable`。  
此方案也能过编译，但可读性较弱，不如首选方案简洁。

## 5. 验收标准

1. `xmake` 能完成编译，不再报 `DomainMaskToString` 的 lambda const/mutable 错误。  
2. `egraph_nncase_tests` 二进制可成功生成并进入执行阶段。  
3. dot 输出行为保持不变（`domain=semantic|layout|distribution` 文本仍正确）。

## 6. 回归关注点

1. 检查工程内是否存在类似模式：`const auto <lambda> = ... mutable`。  
2. 避免在无必要场景使用 `mutable` lambda。  
3. 本次修复不应影响 `DomainMaskToString` 输出逻辑与顺序。

