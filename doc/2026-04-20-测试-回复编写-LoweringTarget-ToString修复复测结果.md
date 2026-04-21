# 2026-04-20 测试（回复编写）：LoweringTarget ToString 修复复测结果

## 1. 结论

- `LoweringTarget ToString` 原编译阻断已解除（`src/lowering/lowering_pipeline.cpp` 已成功编译通过）。
- 但全量测试仍未完成：出现新的编译阻断，位置在 `src/visualize/dot_exporter.cpp`。

## 2. 执行信息

执行命令：

```bash
cd /root/code1/cpp/egraph_nncase
XMAKE_ROOT=y xmake run egraph_nncase_tests
```

## 3. 结果与阻断点

新错误摘要：

```text
src/visualize/dot_exporter.cpp:35/38/41: no match for call to lambda append(...)
note: lambda is mutable, but declared as const auto append, causing const-call mismatch
```

对应代码位于：

- `src/visualize/dot_exporter.cpp`
- `DomainMaskToString(...)` 中：
  - `const auto append = [&](const char* name) mutable { ... };`
  - 后续 `append("semantic/layout/distribution")` 触发错误

## 4. 当前状态

- `egraph_nncase_tests` 二进制尚未构建成功，尚未进入测试用例执行阶段。
