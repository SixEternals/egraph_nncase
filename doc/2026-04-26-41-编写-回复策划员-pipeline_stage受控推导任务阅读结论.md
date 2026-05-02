# 2026-04-26-41 编写：回复策划员-pipeline_stage 受控推导任务阅读结论

## 1. 任务理解

本轮目标不是扩大 `pipeline_stage` 使用面，而是把它从“缺失时补 `main`”升级为“基于已知 low tile/matmul 形状信息的受控推导”。

按任务单，本轮只处理 `nn.low.matmul`，继续守住以下边界：

1. 不改 runtime 主路径；
2. fake backend 不消费 `pipeline_stage` 改执行策略；
3. 不做完整 schedule 系统或复杂阶段语义引擎。

## 2. 本轮实现判断

### 2.1 推导规则

采用 39 大纲推荐的方案 A：tile 驱动极简映射。

最低可解释规则：

1. 若 `tile_m/tile_n/tile_k` 均存在且都能整除 matmul 的 `M/N/K`，推导 `main`；
2. 若 `tile_m/tile_n/tile_k` 均存在，但任一维不能整除对应 `M/N/K`，推导 `epilogue`；
3. 当前不自动推导 `prologue`，仍只接受显式承载。

### 2.2 优先级与回退

规则固定如下：

1. 显式合法值 > 自动推导值；
2. 显式非法值不修正，继续交给 low verifier 拒绝；
3. 仅在缺失值时才触发推导；
4. 推导输入不足时按开关策略回退为 `main` 或不写入字段。

### 2.3 开关策略

在现有 `enable_pipeline_stage_defaulting` 基础上增加：

1. `enable_pipeline_stage_derivation`
2. `fallback_to_main_on_pipeline_stage_derivation_failure`

兼容语义：

- 关闭推导开关时，恢复旧模式；
- 开启推导开关时，优先走推导；
- 推导失败后再根据回退策略决定是否写 `main`。

## 3. 实施计划

1. 先补本阅读结论文档与总览；
2. 在 `mlir_bridge` / `nn_passes` 请求链中增加推导与回退配置；
3. 在 `LowerNNHighToLow(...)` 内加入单点推导器；
4. 补链路级测试：
   - 推导 `main`
   - 推导 `epilogue`
   - 显式值优先
   - 关闭推导恢复旧模式
   - 推导输入不足的回退 / 禁写
5. 跑 `xmake --root` 与 `xmake run --root egraph_nncase_tests`；
6. 写交付文档。
