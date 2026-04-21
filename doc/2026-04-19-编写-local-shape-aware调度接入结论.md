# 2026-04-19 编写：local-shape-aware 调度接入结论

## 1. 本次目标

把上一轮升级后的 `schedule` 模块继续往前推进一层：

1. 让 `AutoSchedule` 不只支持 `SearchMatMul(m,n,k)`，而是显式支持 `ScheduleProblem`。
2. 让调度发生在 **local shape** 上，而不是默认总在 global shape 上。
3. 补一层基础 pruning，避免 tile 空间扩大后无约束枚举。
4. 把主流水线改成 `distribution -> local shape -> schedule`。

## 2. 本次完成内容

### 2.1 引入 `ScheduleProblem`

在 `include/egraph_nncase/schedule/auto_schedule.h` 中新增：

- `ScheduleProblem`
  - `global_m/global_n/global_k`
  - `local_m/local_n/local_k`
  - `num_devices`
  - `id`

并新增接口：

- `EnumerateMatMul(const ScheduleProblem& problem)`
- `SearchMatMul(const ScheduleProblem& problem)`

旧接口：

- `EnumerateMatMul(int m, int n, int k)`
- `SearchMatMul(int m, int n, int k)`

仍然保留，内部会自动包装成 `global == local` 的 legacy problem。

### 2.2 调度候选开始记录“它是在什么 local shape 上求出来的”

`ScheduleCandidate` 新增：

- `problem_m`
- `problem_n`
- `problem_k`

这样 `ToDebugString(...)` 现在会直接打印：

- `local=...`
- `tile=...`
- `bound=memory/compute`

便于后续验证：

- 当前 tile 是不是在 local shape 上求出来的
- 当前候选更偏 compute-bound 还是 memory-bound

### 2.3 加入基础 pruning

在 `ScheduleHardwareConfig` 中新增：

- `shared_memory_bytes_per_block`
- `max_register_tile`

在枚举阶段新增 `IsCandidatePruned(...)`，当前剪枝规则包括：

1. tile 超过 local shape 范围直接拒绝  
2. `tile_m * tile_n` 超过 `max_register_tile` 直接拒绝  
3. `A tile + B tile` 的共享内存占用超过 `shared_memory_bytes_per_block` 直接拒绝

这一步的目的不是做真实后端级精确约束，而是先把搜索空间从“全生成全打分”推进到“约束驱动枚举”。

### 2.4 调度评分彻底切到 local shape

`src/schedule/auto_schedule.cpp` 里的评分逻辑现在全部基于：

- `problem.local_m`
- `problem.local_n`
- `problem.local_k`

来计算：

- block 数
- flops
- memory bytes
- roofline time
- edge penalty

也就是说，调度器现在已经不是“知道有 local shape”，而是“真的在 local shape 上求解”。

### 2.5 主流水线接入 distribution -> local shape -> schedule

在 `src/pipeline.cpp` 中新增了本地 helper：

- 根据 `distribution` 结果里的 `SbpKind + axis`
- 结合 `num_devices`
- 推导 `ScheduleProblem.local_m/local_n/local_k`

当前推导规则是：

- `lhs split axis=0` 或 `out split axis=0` -> `local_m` 缩小
- `rhs split axis=1` 或 `out split axis=1` -> `local_n` 缩小
- `lhs split axis=1` 或 `rhs split axis=0` -> `local_k` 缩小

然后主链路改为：

1. 先做 `AutoDistribution::SearchMatMul(...)`
2. 用结果构造 `ScheduleProblem`
3. 再做 `AutoSchedule::SearchMatMul(schedule_problem)`

并补了一条保护：

- 若 pruning 后没有合法调度候选，`pipeline` 直接失败返回，而不是继续向下传空结果

### 2.6 测试与模块说明同步

更新了：

- `tests/test_main.cpp`
- `doc/1.function_module.md`

测试现在会校验：

1. local problem 是由 distribution 结果推导出来的  
2. `SearchMatMul(schedule_problem)` 返回的 tile 不超过 local shape  
3. `ScheduleCandidate` 会记录 local problem shape  
4. 选中的仍然是枚举集合中的最低成本候选  
5. debug string 含 `local=` 与 `bound=`

## 3. 未完成项 / 已知风险

1. 当前 `local shape` 推导逻辑仍写在 `pipeline.cpp` 和 `tests/test_main.cpp` 的 helper 里，还没有抽成统一复用的公共接口。
2. 当前 local shape 推导只覆盖了现有 MatMul/SBP 语义，属于系统早期近似，不是完整 tensor partition 推导框架。
3. `Partial`/`Broadcast` 对 local compute shape 的影响目前仍按“shape 不缩小”处理，后续可以再细化。
4. pruning 还是基础版本，只做了 register/shared-memory 风格约束，还没有引入更真实的 occupancy / warp / cache hierarchy 限制。
5. `schedule` 仍是单模块搜索器，还没有像 `distribution` 那样拆成更完整的 `problem + search + trace` 架构。

## 4. 改动文件清单

- `include/egraph_nncase/schedule/auto_schedule.h`
- `include/egraph_nncase/distribution/auto_distribution.h`
- `src/schedule/auto_schedule.cpp`
- `src/pipeline.cpp`
- `tests/test_main.cpp`
- `doc/1.function_module.md`

## 5. 本地自检情况

- 按当前协作约定（编写角色不直接执行测试），本轮**未执行构建/测试命令**。
- 本轮自检仅做了代码级一致性检查：
  - 新旧 schedule 接口是否兼容
  - pipeline 是否已切到 local-shape-aware 调度调用
  - 测试断言是否与新语义一致

## 6. 交给测试角色的测试要点

1. **兼容性**
   - 旧接口 `SearchMatMul(m,n,k)`、`EnumerateMatMul(m,n,k)` 仍可直接使用。

2. **local-shape-aware 行为**
   - 构造一个 `split` 策略，确认推导出的 `ScheduleProblem.local_*` 比 global 更小。
   - 调度返回的 tile 必须落在 local shape 范围内，而不是 global 范围。

3. **pruning 行为**
   - 调小 `shared_memory_bytes_per_block` 或 `max_register_tile` 后，候选数应下降。
   - 极端约束下若无合法候选，`SearchMatMul(problem)` 应返回无穷 cost，`pipeline` 应失败返回。

4. **调试可解释性**
   - `ToDebugString(...)` 应包含：
     - `local=`
     - `tile=`
     - `roofline_ms=`
     - `bound=`

5. **主链路**
   - `CompilerPipeline::Run()` 仍然可跑通，且 schedule 输出中能看到 local shape 信息。

## 7. 下一步建议（编写侧）

1. 把 local shape 推导从 `pipeline/tests` 中提取成统一 helper，避免逻辑重复。
2. 在 `schedule` 模块中加入 trace / top-k 输出，让“为什么选这个 tile”更容易验收。
3. 再往后才是更重的一步：让 `distribution + schedule` 进入联合 cost / 分层搜索，而不是只做串联。
