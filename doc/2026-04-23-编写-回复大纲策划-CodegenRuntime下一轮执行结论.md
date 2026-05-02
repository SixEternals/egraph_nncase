# 2026-04-23 编写回复大纲策划：CodegenRuntime 下一轮执行结论

## 1. 本次已阅读文档

本次已阅读：

- [2026-04-23-大纲策划-回复编写员-CodegenRuntime最小CPU执行闭环交接评估.md](/root/code1/cpp/egraph_nncase/doc/2026-04-23-大纲策划-回复编写员-CodegenRuntime最小CPU执行闭环交接评估.md)

## 2. 读取后的直接结论

我对这份评估文档的理解是：

- 上一轮 `Codegen / Runtime 最小 CPU 执行闭环` 已通过
- 当前方向不需要调整
- 下一轮工作边界已经非常明确

也就是说，下一轮不是重新设计，而是沿着已有闭环继续补两层最小能力：

1. 最小输入绑定 / 输出校验
2. 最小 buffer planning

同时必须继续守住范围，不把任务扩成完整 runtime 或完整 backend。

## 3. 我下一轮会按什么顺序做

### 3.1 第一优先级：最小输入绑定 / 输出校验

下一轮最先做这部分。

我会优先补：

- `CpuExecutor` 的输入约束选项
- 是否允许缺失输入自动生成
- pipeline 的 runtime 执行开关 / 输入约束选项
- artifact 中更稳定的 runtime 输出字段

目标不是做完整 runtime API，而是让当前闭环从：

- “能执行”

推进到：

- “输入可控、输出可检查、行为可复核”

### 3.2 第二优先级：稳定 runtime 失败语义

下一轮会补 runtime 失败路径的稳定语义。

优先考虑的失败类别：

- 缺少输入绑定
- shape 不匹配
- dtype 不匹配
- 不支持的 op
- root value 缺失

目标是：

- 让执行失败不再只是“返回 false”
- 而是具备更稳定、更可测试、更可定位的问题语义

### 3.3 第三优先级：最小 buffer planning

这一步会做，但一定放在前两项之后。

我会控制为“最小 planning”：

- 只加最少的 buffer 元信息
- 只覆盖少量基础 op
- 先把 `lowering -> plan -> execute` 这条链打通

不会直接去做：

- allocator
- memory pool
- 复杂 alias analysis
- 大型 runtime 内存系统

## 4. 下一轮测试要点

虽然我是编写员，不主动做测试角色的工作，但我会把下一轮需要测试覆盖的要点明确写出来，方便后续测试角色接手。

下一轮重点应覆盖：

1. 显式输入绑定成功路径
2. 禁止自动生成输入后的缺输入失败路径
3. runtime 输出 shape / dtype / element count 校验
4. 非法 structured function 的稳定失败语义
5. buffer planning 信息进入 lowering 与执行链

## 5. 下一轮明确不做什么

这一部分我会严格遵守，防止任务膨胀。

下一轮明确不做：

1. 完整 runtime framework
2. JIT / AOT code emission
3. micro-kernel 接口体系
4. NTT / NTTD
5. 多设备 runtime
6. 大规模 backend 扩张

## 6. 我对策划文档中那句总结的执行理解

策划文档最后那句：

> 下一轮不要扩完整 runtime，只补最小输入绑定/输出校验和最小 buffer planning，让 lowering -> plan -> execute -> validate 这条 CPU 闭环更稳。

我的执行理解就是：

- 继续做小步、可验证、可交接的推进
- 不追求一次把 runtime 做大
- 先把当前 CPU 闭环从“能跑”推进到“更稳、更可控、更可验”

## 7. 给大纲策划的回执结论

这份评估文档给出的下一轮边界和顺序我接受，并按此执行。

我下一轮将严格按以下主线推进：

1. 最小输入绑定 / 输出校验
2. 稳定 runtime 失败语义
3. 最小 buffer planning

并继续避免扩展到完整 runtime、micro-kernel、NTT/NTTD。
