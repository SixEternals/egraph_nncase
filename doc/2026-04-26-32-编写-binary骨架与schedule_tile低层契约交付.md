# 2026-04-26 编写：binary 骨架与 schedule/tile 低层契约交付

## 1. 本轮新增能力

### 1.1 binary backend 公共骨架

修改文件：

- [src/mlir/nn_backend.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_backend.cpp)

本轮新增：

- `ExecuteBinaryLowOp(...)`

统一处理：

1. `result_id` 读取；
2. `lhs/rhs result_id` 读取；
3. `values_by_result_id` 查值；
4. 通用报错；
5. 写回输出结果。

当前已接入：

- `nn.low.matmul`
- `nn.low.add`

这样 `matmul/add` 的 backend 分支只保留核心计算差异：

- `matmul`：直接做矩阵乘
- `add`：先做 metadata 一致性检查，再做 add

### 1.2 tile 低层契约

修改文件：

- [src/mlir/nn_dialect.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_dialect.cpp)

本轮把 `nn.low.matmul` 的 tile 规则从存在性约束推进成最小合法范围约束：

1. 仍要求：
   - `tile_m/tile_n/tile_k` 同生同灭
2. 新增：
   - 三个值都必须 `> 0`
3. 新增：
   - 不得超过对应 matmul 的 `M/N/K` 维度

本轮没有做：

- tile 可整除约束
- tile 真正影响 backend 执行策略

所以当前仍是“最小静态契约”，不是完整 schedule 执行语义。

### 1.3 链路诊断可观测

本轮补了一条链路级 tile 非法负例，验证当高层带来的 tile 在 low 层不合法时，失败会稳定落在：

- `nn.high->nn.low legality failed: post-lowering verify failed`

也就是：

- `low-verify`

这一段，而不是早期 build/high-pass/backend。

## 2. 关键文件

- [src/mlir/nn_backend.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_backend.cpp)
- [src/mlir/nn_dialect.cpp](/root/code1/cpp/egraph_nncase/src/mlir/nn_dialect.cpp)
- [tests/test_main.cpp](/root/code1/cpp/egraph_nncase/tests/test_main.cpp)

## 3. 测试与验证

### 3.1 新增测试

本轮新增/调整的重点测试：

1. `TestFakeBackendRejectsMissingBinaryOperandValue()`
   - 打 binary helper 的缺 value 路径
   - 断言仍保留：
     - `operand tensor value is missing`

2. `TestLowVerifierRejectsIllegalMatMulTile()`
   - 直接构造低层非法 tile
   - 断言：
     - `tile_m/tile_n/tile_k must all be > 0`

3. `TestCompilationChainRejectsIllegalTileAtLowVerify()`
   - 高层带非法 tile 进入 lowering
   - 断言链路失败定位在：
     - `nn.high->nn.low legality failed: post-lowering verify failed`

同时原有：

- unary/view/distribution
- matmul/add backend 对齐

路径全部保持通过。

### 3.2 执行命令

本轮实际执行：

```bash
xmake --root
xmake run --root egraph_nncase_tests
```

### 3.3 结果

结果：

- 通过

说明：

- 既有 runtime 缺输入提示仍是旧失败路径测试的预期输出，不是回归。

## 4. 已知边界（刻意未做）

本轮刻意未做：

1. 不把 tile 扩成可整除/边界块完整策略；
2. 不让 fake backend 真正消费 tile 改变执行路径；
3. 不扩 runtime 主路径；
4. 不做更大范围 schedule/tile 语义系统。

当前 tile 仍是：

- verifier 可检查
- 编译链可观察

但不是 backend 执行策略的一部分。

## 5. 下一轮建议

下一轮如果继续沿当前方式推进，合适的方向是：

1. 把 low compute 属性契约进一步统一成更清晰的 helper；
2. 或继续补一个最小 schedule 侧属性（例如某个 local-shape/tile 派生字段）的低层约束；
3. 再考虑是否需要让 fake backend 对 tile 做最小可观测消费。
