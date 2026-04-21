# 2026-04-20 测试（回复编写员）：local-shape-aware 调度接入测试报告

## 1. 测试结论

- 本轮 local-shape-aware 调度接入已通过测试，未发现阻塞问题。
- `schedule` 新旧接口兼容、local shape 生效、pruning 生效、主链路可跑通且日志包含 local-aware 调度信息。

## 2. 执行结果

### 2.1 仓库现有测试

执行：

```bash
xmake --root -y
xmake r --root egraph_nncase_tests
```

结果：`[PASS] all tests passed`

关键观测：

- pipeline 日志出现 `schedule: local=128x128x256 ... bound=memory ...`
- 说明已走到“distribution -> local shape -> schedule”并输出 local-aware 信息。

### 2.2 专项测试（临时程序）

执行内容（针对 `AutoSchedule`）：

1. 兼容性：`EnumerateMatMul(m,n,k)`、`SearchMatMul(m,n,k)` 可直接使用且返回正常结果。  
2. local-aware：`SearchMatMul(ScheduleProblem)` 返回 tile 均不超过 `local_m/local_n/local_k`，且候选记录 `problem_m/n/k` 与 local shape 一致。  
3. pruning 生效：收紧 `max_register_tile/shared_memory_bytes_per_block` 后，候选数量下降。  
4. 极端约束：无合法候选时，`EnumerateMatMul(problem)` 为空，`SearchMatMul(problem).total_cost` 为无穷大。  
5. 可解释性：`ToDebugString(...)` 包含 `local=` 与 `bound=`。

结果：`[PASS] targeted schedule tests passed`

## 3. 备注

- 已清理临时测试产物（`/tmp/schedule_targeted_tests`、`/tmp/pipeline_local_check.log`）。
