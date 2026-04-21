# 2026-04-20 测试：Logical IR 升级评审意见归档

## 1. 核心结论

当前 Logical IR 状态可定义为：

> 语义已有，但尚未达到 compiler-grade IR。

是否能进入下一阶段，关键不在“还能不能跑”，而在“是否支持可优化 + 可约束 + 可回填 MLIR”。

## 2. 三个核心短板

1. 结构语义不完整：`shape/dtype` 未形成节点级一等信息。  
2. 可变换语义不足：缺 `Reshape / Shard / Reshard` 等关键变换节点。  
3. 可验证性不足：缺约束系统与一致性检查机制。

## 3. 四个关键缺口（按优先级）

### 3.1 缺口 1：Node 未绑定 shape + dtype（最高优先级）

- 问题：`LogicalNode` 没有完整 tensor 语义。  
- 影响：SBP、tile、memory model、rewrite legality 与 lowering legality 无法可靠约束。  
- 建议：引入 `LogicalTensor{shape, dtype}`，并将其作为 node 的输入/输出一等字段。

### 3.2 缺口 2：缺 transform ops（Reshape / Shard / Reshard）

- 问题：当前 IR 对分布式形变与重分片表达能力不足。  
- 影响：distribution 与 communication 代价路径无法在 IR 层准确建模。  
- 建议：最小集合先补齐：
  - `Reshape(input, target_shape)`
  - `Shard(tensor, axis, num_parts)`
  - `Reshard(from_layout -> to_layout)`

### 3.3 缺口 3：缺 IR 约束系统（Validator）

- 问题：结构可构图，不等于语义合法。  
- 影响：图可能“可连通但非法”，问题被延迟到后续阶段暴露。  
- 建议：新增 IRValidator，至少覆盖：
  - Shape consistency
  - SBP validity
  - Memory feasibility（第一版可先做静态上限检查）

### 3.4 缺口 4：MLIR 对接尚未形成语义闭环

- 问题：当前 IR->MLIR 更偏占位/文本化，不是稳定语义映射。  
- 影响：优化结果无法被下游 legality 与 codegen 路径完整验证。  
- 建议：建立真实链路：
  - `LogicalIR -> nn.graph(或等价语义方言) -> lower -> codegen`

## 4. 推荐改造顺序

1. 先补 `shape + dtype`（不做这步，后续都不稳）。  
2. 再补 `Reshape / Shard / Reshard`。  
3. 再补 `IRValidator`。  
4. 最后打通 MLIR 真实 lowering 闭环。

## 5. 关键原则

当前问题不是“算子数量不够”，而是：

> IR 还未成为“可验证 + 可变换 + 可映射”的 compiler IR。

