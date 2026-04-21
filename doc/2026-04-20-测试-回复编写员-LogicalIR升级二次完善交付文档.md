# 2026-04-20 测试回复编写员：LogicalIR 升级二次完善交付文档

## 1. 背景与结论

基于对 `doc/2026-04-20-编写-LogicalIR升级收口报告.md` 及对应代码的静态评估，本轮升级主体已完成并可通过阶段验收；但若要进入“可优化 + 可约束 + 可稳定回填”的下一阶段，仍有 3 个关键短板需要补齐。

本文件用于指导编写员做二次完善。

## 2. 本轮必须完善的关键项

### 2.1 P0：提升 IRValidator 在主流程中的有效约束强度

当前问题：

1. `pipeline` 里 `IRValidator` 使用默认宽松选项。  
2. Frontend 现有图多为旧构图路径，shape/dtype 语义不足，导致 validator 在主流程约束价值偏弱。

交付要求：

1. 为主 pipeline 明确 validator 运行策略（建议新增可配置选项，而非硬编码）。  
2. 至少对主流程使用的 Frontend 案例补齐必要的 tensor 语义（关键节点必须可校验）。  
3. 校验失败输出保持结构化并可定位到节点。

验收标准：

1. 主流程图在合法时可通过。  
2. 人工注入 shape/dtype 不一致时，能在 validator 阶段明确失败。  
3. 日志中能定位到 node/check/message。

---

### 2.2 P0：打通 rewrite 新增候选节点的语义字段继承/推导

当前问题：

`rewrite_engine` 在构造新候选（如 Pack/Unpack/blocked MatMul）时，主要写了 op/layout，未系统继承或推导 `output_tensor/transform attrs`，会导致 rewrite 后语义信息稀释。

交付要求：

1. 给 rewrite 新节点补齐语义字段写入规则（至少覆盖当前已实现 rewrite）。  
2. 明确“继承”与“推导”边界：
   - 可直接继承：dtype、部分 shape、layout/sbp 已知项  
   - 需推导：变换后 shape（如 transpose/shard 等）
3. 保证不会因字段缺失导致后续 validator/lowering 可见信息断层。

验收标准：

1. rewrite 前后，关键候选节点可观察到完整的 tensor 基本语义。  
2. extractor/dot 输出中不再大量出现“仅 op 无语义字段”的候选。  
3. 相关测试可稳定断言语义字段存在与正确性。

---

### 2.3 P1：补齐 input_tensors 贯通与约束类负例测试

当前问题：

1. 目前链路更偏 `output_tensor` 贯通，`input_tensors` 未完整利用。  
2. 新增测试以“最小正向”为主，对 SBP/内存约束的负例覆盖不足。

交付要求：

1. 明确 `input_tensors` 在关键链路中的使用策略（至少在 validator、lowering 映射、必要调试输出中一致）。  
2. 补充测试：
   - SBP 非法组合负例  
   - Memory cap 超限负例  
   - input_tensors 与 inputs 数量/语义不一致负例
3. 保持现有测试主线不回退。

验收标准：

1. `input_tensors` 不再是“仅存储几乎不消费”的字段。  
2. 非法 SBP/内存场景可被稳定拦截。  
3. 新增负例失败原因清晰，且不影响已有正向流程。

## 3. 建议修改文件范围

按实现需要调整，建议重点关注：

1. `src/pipeline.cpp`（validator 运行策略与错误输出）  
2. `src/frontend/frontend.cpp`（补必要 tensor 语义）  
3. `src/rewrite/rewrite_engine.cpp`（新增候选语义字段继承/推导）  
4. `src/ir/ir_validator.cpp`（约束规则完善）  
5. `src/lowering/lowering_pipeline.cpp`（input/output tensor 映射一致性）  
6. `src/extract/extractor.cpp` / `src/visualize/dot_exporter.cpp`（语义可观测性）  
7. `tests/test_main.cpp`（新增负例与链路断言）

## 4. 非目标（本轮不做）

1. 完整 MLIR dialect legality pass 体系重建。  
2. 大规模 importer 改造。  
3. 分布式/调度算法层面策略重写。

## 5. 交付物要求

1. 二次完善代码提交。  
2. 一份编写报告（说明每个关键项如何落地、哪些边界仍未覆盖）。  
3. 测试入口更新说明（新增/调整了哪些 case，如何验证）。

## 6. 给测试角色的回归检查清单

1. 主 pipeline 合法图通过、非法图在 validator 前置阶段失败。  
2. rewrite 产生的新候选具备可验证 tensor 语义。  
3. lowering/extract/dot 对新增语义字段展示一致。  
4. 新增负例（SBP/memory/input_tensors）可稳定触发预期失败。  
5. 既有 transpose/vectorize/distribution/schedule 主流程不退化。

