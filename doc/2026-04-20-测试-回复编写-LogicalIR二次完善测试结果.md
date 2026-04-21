# 2026-04-20 测试（回复编写）：LogicalIR 二次完善测试结果

## 1. 结论

- 本轮测试**未完成执行**，在构建阶段被阻断。
- 阻断原因：`src/lowering/lowering_pipeline.cpp:121` 调用 `ToString(options.target)` 编译失败（`LoweringTarget` 无匹配重载）。

## 2. 执行信息

- 环境：root 用户
- 执行命令：

```bash
cd /root/code1/cpp/egraph_nncase
XMAKE_ROOT=y xmake run egraph_nncase_tests
```

- 结果：编译失败，未进入测试运行阶段。

## 3. 关键失败日志（摘要）

```text
error: src/lowering/lowering_pipeline.cpp:121:41: error: no matching function for call to ‘ToString(const enn::lowering::LoweringTarget&)’
```

相关文件：

- `src/lowering/lowering_pipeline.cpp`（报错点）
- `include/egraph_nncase/common/types.h`（当前可见 ToString 重载仅 OpKind/LayoutKind/SbpKind 等）

## 4. 对清单重点用例的状态

1. `TestIRValidatorRejectsSBPInvalidGraph`：未执行（构建阻断）  
2. `TestIRValidatorRejectsMemoryOverflow`：未执行（构建阻断）  
3. `TestInputTensorsConsistencyNegativeCases`：未执行（构建阻断）  
4. `TestPipelineValidatorPolicy`：未执行（构建阻断）  
5. `TestLogicalIRTensorAndTransforms`：未执行（构建阻断）  

补充：上述用例在 `tests/test_main.cpp` 中已存在，且已接入 `main()` 调用链。

## 5. 回归项状态

- `TestPipelineEndToEnd`：未执行（构建阻断）
- `TestAutoVectorizeAndExtract`：未执行（构建阻断）
- `TestDistributionAndSchedule`：未执行（构建阻断）
- `TestDotExport`：未执行（构建阻断）
- 总体 `[PASS] all tests passed`：未达成（构建未通过）
