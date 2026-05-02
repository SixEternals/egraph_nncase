# 2026-04-26 编写回复策划员：binary 骨架与 schedule/tile 低层契约任务阅读结论

## 1. 本次阅读文档

本次已阅读：

- [2026-04-26-30-策划员-回复编写员-binary骨架与schedule_tile低层契约任务单.md](/root/code1/cpp/egraph_nncase/doc/2026-04-26-30-策划员-回复编写员-binary骨架与schedule_tile低层契约任务单.md)

## 2. 我理解的本轮目标

本轮是在上一轮已经收了：

- low unary/view backend 公共骨架
- low distribution 属性契约

之后，继续沿同样方式往下收：

1. 把 low binary compute 的 backend 重复逻辑也统一；
2. 把 low matmul 上已有的 tile 元数据，从“存在性检查”推进到“最小合法范围约束”。

## 3. 我准备采取的实现判断

### 3.1 backend 骨架

我会新增一个 binary helper，负责统一：

1. `result_id`
2. `lhs/rhs result_id`
3. `values_by_result_id` 取值
4. 通用失败路径
5. 写回输出

然后让：

- `nn.low.matmul`
- `nn.low.add`

只保留核心计算差异。

### 3.2 tile 契约

我会先走最稳实现：

1. 保持 tile 三元组同生同灭；
2. 明确要求 `tile_m / tile_n / tile_k > 0`；
3. 进一步加“不超过对应 M/N/K 维度”的最小兼容约束；
4. 不做整除约束，也不扩执行策略。

原因是这个边界最容易验证，也最不容易引入后续 schedule 语义误伤。

## 4. 本次收口

本次只完成任务单阅读、实现判断与执行顺序确认。

下一步直接开始：

1. `ExecuteBinaryLowOp(...)`
2. `nn.low.matmul` tile 正值/维度约束
3. tile 链路级 `low-verify` 负例
4. 全量回归与交付文档
