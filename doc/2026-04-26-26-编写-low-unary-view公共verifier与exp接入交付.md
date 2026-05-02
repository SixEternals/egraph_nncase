# 2026-04-26 编写：low unary/view 公共 verifier 与 exp 接入交付

## 1. 本轮新增能力

本轮按上一轮约定，先做了两件事：

1. 抽 low unary/view op 的公共 verifier 骨架；
2. 把 `nn.high.exp -> nn.low.exp` 接成真实可跑链路。

## 2. 本轮实现

### 2.1 抽了 low unary/view 公共 verifier 模式

修改文件：

- [src/mlir/nn_dialect.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_dialect.cpp)

本轮新增公共 helper：

- `VerifyLowUnaryOpWithAlloc(...)`

这层公共骨架统一处理：

1. 低层 tensor 公共属性校验；
2. 2 operand 结构：
   - 输入 value
   - 输出 alloc
3. 输出 alloc/result tensor type 一致；
4. `result buffer == output alloc buffer`；
5. 可选的 `preserve_shape` 约束；
6. 输入/输出 element type 一致。

当前已经复用到：

- `nn.low.exp`
- `nn.low.reshape`
- `nn.low.transpose`

这样 low unary/view verifier 不再各写一份同样的 alloc/buffer/type 契约。

### 2.2 新增 `nn.low.exp`

修改文件：

- [src/mlir/nn_dialect.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_dialect.cpp)

本轮新增：

- `nn.low.exp`

契约是：

1. 2 operand：输入 value + 输出 alloc；
2. 输入/输出 tensor type 必须一致；
3. 属于 preserve-shape unary compute op。

### 2.3 接入 `nn.high.exp -> nn.low.exp` lowering

修改文件：

- [src/mlir/nn_passes.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_passes.cpp)

本轮把：

- `nn.high.exp`

从之前的 unsupported，改成真实下沉：

- `nn.low.alloc`
- `nn.low.exp`
- `nn.low.store`（若为 root）

因此当前最小可下沉 high op 集继续扩为：

- `input`
- `matmul`
- `add`
- `exp`
- `reshape`
- `transpose`

### 2.4 fake backend 新增 exp 支持

修改文件：

- [src/mlir/nn_backend.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_backend.cpp)

本轮新增 backend 执行：

- `nn.low.exp`

执行语义与现有 `CpuExecutor` 保持一致：

- 对每个元素做 `std::exp`

## 3. 测试调整

修改文件：

- [tests/test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp)

### 3.1 新增正例

新增：

- `TestCompilationChainSupportsExp()`

验证：

1. high 文本可见 `nn.high.exp`
2. low 文本可见 `nn.low.exp`
3. fake backend 与 `CpuExecutor` 数值对齐

### 3.2 新增负例

新增：

- `TestLowVerifierRejectsIllegalExpContract()`

验证：

- `nn.low.exp` 若不满足 preserve-shape/type 契约，会被 verifier 拒绝

### 3.3 调整 unsupported high op 负例

由于 `exp` 已不再 unsupported，本轮把 unsupported 负例改为：

- `nn.high.shard`

从而保持“unsupported op”这类 legality 失败仍有稳定覆盖。

## 4. 实际验证

本轮实际执行：

```bash
xmake --root
xmake run --root egraph_nncase_tests
```

结果：

- 通过

说明：

- 既有 runtime 缺输入日志仍是旧失败路径测试的预期输出，不是回归。

## 5. 当前阶段结论

本轮完成后，low 层 unary/view 相关工作相比前两轮更稳定：

1. verifier 模式开始收敛成公共骨架；
2. `exp` 不再停留在 unsupported；
3. `unsupported op` 负例、`missing attr` 负例、`post-lowering verify failed` 负例仍保持完整。

## 6. 已知边界

本轮刻意未做：

1. 不抽更大范围的 low op class 层次；
2. 不补完整 unary compute 集；
3. 不扩 runtime 主路径；
4. 不做更通用的 rank-polymorphic `transpose/reshape` 系统。

## 7. 下一轮建议

下一轮如果继续沿同一模式推进，优先级建议是：

1. 继续补一个最小 unary/view 或 simple distribution-side op；
2. 把 low unary/view backend 执行公共骨架也适度收一下；
3. 再看是否需要把 legality 阶段诊断透到更上层 pipeline 汇总面。
