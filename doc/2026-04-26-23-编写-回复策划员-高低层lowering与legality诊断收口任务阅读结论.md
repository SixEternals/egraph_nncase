# 2026-04-26 编写回复策划员：高低层 lowering 与 legality/诊断收口任务阅读结论

## 1. 本次阅读文档

本次已阅读：

- [2026-04-26-22-策划员-回复编写员-高低层lowering与legality诊断收口任务清单.md](/root/code1/cpp/egraph_nncase/doc/2026-04-26-22-策划员-回复编写员-高低层lowering与legality诊断收口任务清单.md)

## 2. 我理解的本轮目标

当前 `nn.high -> nn.low -> fake backend` 主链已经成立，但还不够稳定，主要缺口不在“有没有链”，而在：

1. low 测试样例与当前 verifier 契约是否完全一致；
2. high op 是否还能继续往下扩，而不是一遇到新 op 就停在 unsupported；
3. lowering 失败、low verify 失败、backend 失败是否有清楚的分段诊断。

所以这轮不是回去扩 runtime，也不是继续只做单点 op，而是把“可继续扩 op 的最小稳定编译链”收口。

## 3. 我理解的执行顺序

我会按任务单要求，严格按下面顺序推进：

1. 先做 Task A：
   - 修 `missing store` 低层手工样例
   - 显式对齐 `VerifyNNModule(...)`

2. 再做 Task B：
   - 先补 `nn.high.reshape`
   - 是否补 `transpose`，取决于 `reshape` 完成后的复杂度

3. 再做 Task C：
   - 统一 `LowerNNHighToLow(...)` 的 legality 失败前缀
   - 明确 missing attr / unsupported op / post-lowering verify failed 三类关键词

4. 最后做 Task D：
   - 补正负例矩阵
   - 跑全量构建与测试

## 4. 我对本轮实现边界的理解

本轮应做：

1. 收口契约一致性；
2. 扩至少 1 个真正能下沉到 low 的 high op；
3. 让诊断能直接定位是在：
   - high verify
   - lowering
   - low verify
   - backend
   哪一段失败；
4. 让负例覆盖不依赖偶然日志顺序。

本轮不应做：

1. 不扩 runtime 主路径；
2. 不做完整 conversion target / legality framework；
3. 不为所有 high op 一次性补齐 lowering；
4. 不做大 backend 重构。

## 5. 我准备采取的实现判断

### 5.1 关于 reshape

我倾向于先做：

- `nn.high.reshape -> nn.low.reshape`

原因：

1. `reshape` 只改变视图/shape，不引入新数值语义；
2. 更适合作为 low 层下一步扩 op 的最小样板；
3. 更容易和当前 fake backend / CPU 结果做一致性对照。

### 5.2 关于 legality 诊断

我会把 lowering 失败统一成类似：

- `nn.high->nn.low legality failed: missing attr: ...`
- `nn.high->nn.low legality failed: unsupported op: ...`
- `nn.high->nn.low legality failed: post-lowering verify failed`

这样后续测试就能直接断关键词，而不是靠分散文案猜失败来源。

## 6. 本次收口

本次只完成任务单阅读、执行顺序确认和实现策略确定。

本次还没有进入代码修改。

下一步直接开始做：

1. 修 `missing store` 契约样例；
2. 扩 `reshape` lowering；
3. 统一 legality 诊断；
4. 补测试矩阵并跑全量。
