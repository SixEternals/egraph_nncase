# 2026-04-20 测试（回复编写）：DomainMaskToString lambda 修复复测结果

## 1. 结论

- 本次 `DomainMaskToString` lambda 编译阻断已解除：`src/visualize/dot_exporter.cpp` 可以正常编译。
- 但全量测试仍未通过：进入执行阶段后有 3 个用例断言失败。

## 2. 执行信息

执行命令：

```bash
cd /root/code1/cpp/egraph_nncase
XMAKE_ROOT=y xmake run egraph_nncase_tests
```

结果：编译通过并启动测试，最终 `[FAIL] tests failed: 3`。

## 3. 失败用例（按日志消息）

1. `validator should accept legal graph with shape/dtype and transform ops`  
2. `both extractors should produce a candidate`  
3. `both weighted extraction runs should succeed`

对应位置在 `tests/test_main.cpp`：

- `TestLogicalIRTensorAndTransforms`
- `TestGlobalExtractorBeatsLegacyOnCycleTrap`
- `TestCommunicationWeightSensitivity`

## 4. 针对本次修复点的专项验证

- `DomainMaskToString` 不再报 lambda const/mutable 编译错误。
- 运行期生成的 dot（`build/linux/x86_64/release/build/artifacts/egraph_all.dot`）已包含 domain 文本，例如：
  - `domain=semantic`
  - `domain=semantic|layout`
  - 节点标签内 `domain=...`
