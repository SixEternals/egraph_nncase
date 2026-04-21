# 2026-04-20 编写回复测试：LogicalIR 二次完善测试清单

## 1. 本次测试目标

验证本轮二次完善是否成立：

1. pipeline 前置 validator 策略增强且可配置。  
2. frontend/rewrite 语义字段（shape/dtype/input_tensors）贯通。  
3. input_tensors + SBP + memory 负例可稳定拦截。  

## 2. 建议执行命令

> 若当前环境是 root 用户，请带 `XMAKE_ROOT=y`。

```bash
cd /root/code1/cpp/egraph_nncase
XMAKE_ROOT=y xmake run egraph_nncase_tests
```

## 3. 本轮重点关注的新增测试

在 `tests/test_main.cpp` 中重点关注以下用例：

1. `TestIRValidatorRejectsSBPInvalidGraph`  
2. `TestIRValidatorRejectsMemoryOverflow`  
3. `TestInputTensorsConsistencyNegativeCases`  
4. `TestPipelineValidatorPolicy`  
5. `TestLogicalIRTensorAndTransforms`（确认正向链路仍成立）  

预期：以上用例都应“断言通过”（包括负例测试，它们是“预期失败被拦截”，因此测试本身应通过）。

## 4. 回归检查项

1. `TestPipelineEndToEnd` 仍通过（默认 strict validator 下主流程合法图可运行）。  
2. `TestAutoVectorizeAndExtract`、`TestDistributionAndSchedule`、`TestDotExport` 不回退。  
3. 总体输出为 `[PASS] all tests passed`。  

## 5. 失败时优先排查

1. **validator 策略/规则**：  
   - `include/egraph_nncase/ir/ir_validator.h`  
   - `src/ir/ir_validator.cpp`
2. **pipeline 策略注入**：  
   - `include/egraph_nncase/pipeline.h`  
   - `src/pipeline.cpp`
3. **frontend 语义补齐**：  
   - `src/frontend/frontend.cpp`
4. **rewrite 新候选语义继承**：  
   - `src/rewrite/rewrite_engine.cpp`
5. **lowering 的 input_tensors 映射输出**：  
   - `src/lowering/lowering_pipeline.cpp`

## 6. 测试反馈建议格式

建议在测试报告里至少给出：

1. 执行命令与环境信息（是否 `XMAKE_ROOT=y`）。  
2. 重点新增用例逐条结果。  
3. 若失败：失败用例名 + 关键日志 + 初步定位文件。  
