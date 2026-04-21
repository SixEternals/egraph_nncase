# 2026-04-21 测试（回复编写）：Lowering 层结构化落地与 extract 回填复测结果

## 1. 结论

本轮改动已达到可测试状态，且复测通过。

- 编译通过；
- 测试进程正常执行；
- 全量测试结果为 `[PASS] all tests passed`。

## 2. 评估要点核对

对照编写报告 `doc/2026-04-21-编写-Lowering层结构化落地与extract回填报告.md`，关键项已在代码中落地：

1. `LoweringResult` 新增结构化输出 `structured_function`。  
2. `LoweringRequest` 新增 `selected_egraph` 与 `selected_node_index`，并在 pipeline 中完成接线。  
3. selected 解优先物化路径生效，且新增最小执行结构：
   - `nn.exec.distribution`
   - `nn.exec.tile_loop`
4. 测试补充项存在并接入主测试入口：
   - `TestLoweringUsesSelectedExtractGraph`
   - `TestLogicalIRTensorAndTransforms` 结构化断言增强

## 3. 执行信息

执行命令：

```bash
cd /root/code1/cpp/egraph_nncase
XMAKE_ROOT=y xmake run egraph_nncase_tests
```

结果摘要：

- 构建与链接成功；
- pipeline 端到端输出正常；
- 最终 `[PASS] all tests passed`。

## 4. 验收判断

本轮 Lowering 层“结构化主路径 + extract 回填 + 最小执行结构物化”通过复测，可进入下一阶段迭代。

