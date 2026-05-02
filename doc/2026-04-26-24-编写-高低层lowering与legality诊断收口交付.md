# 2026-04-26 编写：高低层 lowering 与 legality/诊断收口交付

## 1. 本轮新增能力

### 1.1 新增 high op lowering

本轮新增：

- `nn.high.reshape -> nn.low.reshape`

现在 `BuildCompilationChain(...)` 支持的最小 high-to-low 下沉集合变为：

- `nn.high.input`
- `nn.high.matmul`
- `nn.high.add`
- `nn.high.reshape`

其中 `reshape` 不再停留在 unsupported，而是会真实下沉为：

- `nn.low.alloc`
- `nn.low.reshape`
- `nn.low.store`（若为 root）

### 1.2 low 层新增/调整契约

本轮给 low 层补了：

- `nn.low.reshape`

最小 verifier 契约包括：

1. 2 个 operand：
   - 输入 tensor value
   - 输出 alloc
2. 结果 `buffer` 必须和输出 alloc 一致；
3. `target_shape` 必须存在，且与结果 `shape` 一致；
4. reshape 必须保持元素总数不变；
5. 输出 alloc/result tensor type 必须一致。

同时把 `missing store` 的手工 low IR 样例修正为：

- 显式满足 `VerifyNNModule(...)` 的 `result_id` 唯一性契约

### 1.3 backend 新增支持

本轮 fake backend 新增支持：

- `nn.low.reshape`

当前执行语义是：

1. 读取输入 tensor value；
2. 保留数据内容；
3. 仅更新输出 shape；
4. 若元素总数不匹配则稳定失败。

## 2. legality / 诊断收口

### 2.1 lowering 失败统一前缀

本轮把 `LowerNNHighToLow(...)` 的失败前缀统一为：

- `nn.high->nn.low legality failed:`

### 2.2 三类关键失败分类

当前已显式覆盖三类 lowering / legality 失败：

1. `missing attr`
   - 例如：`nn.high.reshape` 缺 `buffer`

2. `unsupported op`
   - 例如：`nn.high.exp`

3. `post-lowering verify failed`
   - 例如：high reshape 合法，但 lowering 后 low reshape 因元素总数不守恒而被 low verifier 拒绝

### 2.3 编译链阶段定位

`BuildCompilationChain(...)` 现在会在失败时补充阶段定位，例如：

- `compilation chain failed at high-verify: ...`
- `compilation chain failed at lowering: ...`
- `compilation chain failed at low-verify: ...`
- `compilation chain failed at backend: ...`

并把诊断同步保留在：

- `diagnostics`
- `mlir_diagnostics`

里，便于后续直接做断言或上层透传。

## 3. 关键文件

- [include/egraph_nncase/mlir/mlir_bridge.h](/root/code1/cpp/egraph_nncase/include/egraph_nncase/mlir/mlir_bridge.h)
- [src/mlir/mlir_bridge.cpp](/root/code1/cpp/egraph_nncase/src/mlir/mlir_bridge.cpp)
- [src/mlir/nn_dialect.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_dialect.cpp)
- [src/mlir/nn_passes.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_passes.cpp)
- [src/mlir/nn_backend.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_backend.cpp)
- [tests/test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp)

## 4. 测试与验证

### 4.1 新增测试

本轮新增/调整的重点测试包括：

1. `TestCompilationChainSupportsReshape()`
   - 验证 `nn.high.reshape -> nn.low.reshape` 正例打通
   - fake backend 与 `CpuExecutor` 数值/shape 对齐

2. `TestFakeBackendRejectsMissingStore()`
   - 手工 low IR 先通过 `mlir::verify(module)` 和 `VerifyNNModule(module, ...)`
   - 再验证 backend 因缺 `nn.low.store` 稳定失败

3. `TestCompilationChainRejectsUnsupportedHighOp()`
   - 验证 unsupported high op 报稳定关键词

4. `TestCompilationChainRejectsMissingHighAttrs()`
   - 验证 missing attr 报稳定关键词

5. `TestCompilationChainReportsPostLoweringVerifyFailure()`
   - 验证 low verify 失败路径报稳定关键词

6. `TestLowVerifierRejectsIllegalReshapeContract()`
   - 验证 low reshape 元素总数不守恒会被 verifier 拒绝

### 4.2 执行命令

本轮实际执行：

```bash
xmake --root
xmake run --root egraph_nncase_tests
```

### 4.3 结果

结果：

- 通过

说明：

- 日志中的
  - `[egraph_nncase] runtime execution failed: missing runtime input: Q`
- 仍是既有失败路径测试的预期输出，不是本轮回归。

## 5. 已知边界（刻意未做）

本轮刻意未做：

1. 不补完整 `transpose` lowering；
2. 不扩完整 low op 集；
3. 不做通用 conversion target / legality framework；
4. 不回头扩 runtime 主路径；
5. 不把 fake backend 做成完整 buffer 生命周期后端。

当前继续保持最小策略：

- 先把 `reshape` 作为下一个 low op 样板收稳；
- 再决定是否沿同一模式扩 `transpose`。

## 6. 下一轮建议

下一轮若继续推进，建议优先级为：

1. 继续补 `nn.high.transpose -> nn.low.transpose`；
2. 把 low 层 unary/view 类 op 的 verifier 模式抽成更统一的最小公共约束；
3. 继续把 compilation chain 的阶段化诊断往 pipeline 结果面透传。
