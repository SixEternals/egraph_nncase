# 2026-04-20 测试回复编写员：Logical IR 升级作业大纲

## 1. 任务目标

将当前 Logical IR 从“可运行原型”升级为“compiler-grade IR 基础版本”，满足以下能力：

1. 可表达：shape/dtype、transform ops、layout/sbp/tile。  
2. 可验证：构图后可做 legality/consistency 检查。  
3. 可回填：可稳定映射到后续 MLIR lowering 链路。

## 2. 本轮范围（必须完成）

### 2.1 IR 数据结构升级（P0）

1. 为 Logical IR 引入显式 tensor 语义：
   - `shape`
   - `dtype`
2. 将 tensor 信息绑定到 node 输入/输出（不是注释或外置临时表）。
3. 保持与现有 `layout/sbp/tile` 字段协同，不破坏已有调用路径。

### 2.2 新增 transform ops（P0）

1. 新增 `Reshape`。  
2. 新增 `Shard`。  
3. 新增 `Reshard`。  
4. 补齐对应字符串化/调试输出/必要分支处理（避免出现 Unknown 分支）。

### 2.3 IR 约束校验器（P0）

新增 `IRValidator`（命名可按仓库风格调整），至少包含：

1. `CheckShapeConsistency`  
2. `CheckSBPValidity`  
3. `CheckMemoryFeasibility`（第一版可先静态估算）

并在合适入口可调用（构图后、导入 e-graph 前或两者都可，按现有架构择优）。

### 2.4 MLIR 回填链路补实（P1）

1. 将当前占位式 lowering 向“语义映射”推进一版。  
2. 明确 `LogicalIR -> 中间方言(或等价结构)` 的字段映射关系（至少覆盖本轮新增字段与算子）。  
3. 保证新增 IR 语义不会在 lowering 时丢失或静默忽略。

## 3. 交付物要求

1. 代码改动（IR 结构、算子枚举、校验器、lowering 映射）。  
2. 测试改动（最小覆盖）：
   - shape/dtype 基本正确性
   - Reshape/Shard/Reshard 构图与导入流程
   - validator 对非法图的拦截
3. 编写报告：
   - 改了哪些结构
   - 哪些合法性约束已生效
   - 当前仍未覆盖的边界项

## 4. 验收标准（给测试角色）

1. 合法图可通过 validator，非法图可被明确拒绝并给出错误信息。  
2. `Reshape/Shard/Reshard` 可被前端构图并正确进入后续流程。  
3. `shape/dtype` 在 IR 中可查询、可验证，且在 lowering 路径中不丢失关键语义。  
4. 现有主流程能力不回退（原有案例可继续运行）。

## 5. 本轮暂不要求（避免范围膨胀）

1. 完整 ONNX importer。  
2. 完整多设备 runtime。  
3. 大规模后端性能调优。  
4. 完整论文 benchmark 复刻。

## 6. 建议实现顺序（执行顺序）

1. 先做 `shape + dtype`。  
2. 再做 `Reshape / Shard / Reshard`。  
3. 再接入 `IRValidator`。  
4. 最后补强 lowering 语义映射。

