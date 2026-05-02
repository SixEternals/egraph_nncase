# nncase 源码阅读报告与 MLIR 复现任务清单

日期：2026-04-30

## 结论

本轮已阅读 `/root/code1/others_compiler/nncase` 的主编译链、IR、PassManager、EGraph、buffer schedule、target/codegen 插件面。后续在本项目里复现时，不照搬 nncase 的 C# 工程结构，而复现它的工程方法：

1. IR 节点必须携带可验证的 shape/dtype/layout/sbp/target 元数据。
2. Pass 分层必须清楚区分普通数据流改写、EGraph 饱和改写、extract、target dependent pass。
3. 每个 lowering 增量都要有 high IR、low IR、backend trace、数值/诊断证据。
4. target/codegen 只通过稳定接口接入，不让 target 细节污染通用 IR。
5. buffer/layout/distribution 先做显式契约和可观测属性，再逐步变成真实执行策略。

## nncase 源码索引

- 编译主链：`/root/code1/others_compiler/nncase/src/Nncase.Compiler/Compiler.cs`
  - import 后跑 output-name broadcast、shape infer、pre/post process；
  - compile 阶段依次注册 target-independent、quant、shape bucket、target-dependent、before-codegen；
  - `Gencode` 通过 `IModelBuilder.Build(Module)` 进入 codegen/link。
- Pass 管理：`/root/code1/others_compiler/nncase/src/Nncase.Passes/PassManager.cs`
  - 添加 `EGraphPass` 时自动插入 `EGraphConstructPass`；
  - 从 EGraph 回到 Function/Module pass 前自动插入 `EGraphExtractPass`；
  - pass run 时带 `RunPassContext`、analysis、dump scope。
- EGraph 构建与改写：
  - `/root/code1/others_compiler/nncase/src/Nncase.EGraph/Passes/EGraph.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.EGraph/Passes/RewriteProvider.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.EGraph/Passes/EGraphExtractor.cs`
  - 关键模式：ENode memo、EClass union/rebuild、规则并行 match、替换表达式重新 type infer、SAT/CP-SAT extract 按 cost 选解并避免 cycle。
- IR 与类型系统：
  - `/root/code1/others_compiler/nncase/src/Nncase.Core/IR/Expr.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Core/IR/Call.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Core/IR/Op.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Evaluator/TypeInference*.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Evaluator/Math/MatMul.cs`
  - 关键模式：Op 参数反射、Call 持有 target + arguments、CheckedType 延迟推导，MatMul 同时实现 evaluate/type/cost/shape/metric。
- Buffer schedule：
  - `/root/code1/others_compiler/nncase/src/Nncase.Passes/BufferSchedule/LifeTimeCollector.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Passes/BufferSchedule/BufferScheduler.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.Passes/DDrBufferSchdeulePass.cs`
  - 关键模式：先收集生命周期区间，再用 CP-SAT 的 2D no-overlap 把时间区间映射到内存区间，并为 reshape/concat/split 加外部别名约束。
- Target/codegen：
  - `/root/code1/others_compiler/nncase/src/Nncase.Core/ITarget.cs`
  - `/root/code1/others_compiler/nncase/modules/Nncase.Modules.StackVM/Targets/CPUTarget.cs`
  - `/root/code1/others_compiler/nncase/src/Nncase.CodeGen/CodeGen/ModelBuilder.cs`
  - `/root/code1/others_compiler/nncase/modules/Nncase.Modules.StackVM/CodeGen/StackVM/StackVMFunctionBuilder.cs`
  - 关键模式：target 注册 pass 和 module builder；model builder 按 module kind 分组、分配 function id、link 成 linked model。

## 本项目当前对照

- 现状主线：`nn.high -> nn.low -> fake backend`。
- 已有位置：
  - MLIR bridge：`src/mlir/mlir_bridge.cpp`
  - dynamic dialect/verifier：`src/mlir/nn_dialect.cpp`
  - high-to-low pass：`src/mlir/nn_passes.cpp`
  - fake backend：`src/mlir/nn_backend.cpp`
  - structured lowering：`src/lowering/lowering_pipeline.cpp`
  - CPU executor：`src/runtime/cpu_executor.cpp`
  - tests：`tests/test_main.cpp`
- 已支持链路：input/matmul/add/exp/reshape/transpose，带 distribution/tile/pipeline_stage 属性契约。
- 当前缺口：`nn.high.shard/reshard/pack/unpack` 已经能从 LogicalIR 进入 high MLIR，但还不能进入 low MLIR + fake backend；这正对应 nncase 里的 distribution/layout 类变换链路。

## 复现原则

- 先补契约，再补执行：每个新 low op 必须先有 verifier 和负例。
- 每次只扩一个可证明切片：high op、low op、backend、CPU parity、诊断一起闭环。
- 保持现有 dynamic dialect 方式，不引入 TableGen 或新依赖。
- 保持 fake backend 只是最小执行器，不把完整 runtime/codegen 提前塞进来。
- 布局类 op 初期按 view/copy 语义处理，真实 layout storage 策略留到 buffer schedule 之后。

## 任务清单

- [x] 阅读 nncase 主编译链、PassManager、EGraph、IR/type inference、buffer schedule、target/codegen。
- [x] 对照本项目 MLIR 当前边界，确定第一轮复现切片。
- [x] MLIR dialect 增加 `nn.low.shard/reshard/pack/unpack` verifier。
- [x] high-to-low lowering 支持 `nn.high.shard/reshard/pack/unpack` 生成 alloc/low/store 链。
- [x] fake backend 支持 low layout/distribution unary ops，并与 CPU executor 语义对齐。
- [x] 回归测试覆盖 shard、pack/unpack/reshard 正例，以及低层非法 shard/reshard 负例。
- [x] 运行 `xmake run --root egraph_nncase_tests` 并记录结果。
- [x] 追加：`nn.low.shard` 去除 rank-2 执行限制，按 row-major 轴切片支持任意 rank 的 static shape 首分片语义。
- [x] 追加：按 Kimi 反馈先抽出 `ir::ShapeInference`，统一 frontend、LogicalGraph、rewrite、validator 的输出 tensor 推导入口。
- [x] 追加：P0 首块落地 fake runtime layout materialization，`pack/unpack/reshard` 可在 flat 与 2x2 blocked 之间做可逆数据重排。
- [x] 追加：P1 数值守恒回归，覆盖 `matmul(flat) -> pack(2x2 blocked) -> unpack(flat)`，同时检查 blocked 中间数据和最终 flat 输出。
- [x] 追加：P2 最小 multi-shard IR 契约首块，显式 `shard_id`、pack/unpack 分区元数据进入 shape inference、LogicalIR、EGraph、lowering、MLIR attr/parser/verifier。
- [x] 追加：P3 首块履约，CPU executor/fake backend 支持显式 `shard_id` 的 N 维 row-major offset slice。
- [x] 追加：P3 pack concat 首块，`nn.pack` 支持多输入按 `pack_axis` 做 row-major concat，并通过 `shard(id=0)+shard(id=1)->pack` 恢复原始张量。
- [x] 追加：P3 unpack split 首块，在当前单 result structured IR 下用 indexed `unpack_axis/unpack_parts/unpack_index` 表示单个 split 输出，并覆盖 CPU/fake backend 正例。
- [x] 追加：P3 端到端子图，覆盖 `shard -> matmul -> pack`，验证结果等价于 block-diagonal 单设备 matmul 参考。
- [ ] 后续任务：把 nncase 的 buffer lifetime/no-overlap 思路收敛成项目内最小 buffer planner 任务。
- [ ] 后续任务：评估动态 shape 与非均匀 multi-shard 输出的契约，目前 MLIR verifier 仍要求 static shape。
- [ ] 后续任务：把 `nn.unpack` 从当前 indexed single-result split 扩展为真正 variadic results；这需要先扩 `LoweredStructuredOp`/MLIR bridge/backend 的 multi-result 表达能力。
- [ ] 后续任务：P0 继续深化 multi-shard 表，接入真实 buffer alias/in-place 约束。

## 本轮交付记录

- `src/mlir/nn_dialect.cpp`：新增 `nn.low.shard/reshard/pack/unpack` dynamic op verifier；`shard` 校验 axis/parts、输入输出 rank 一致、static shape 与 ceil-div 输出形状；`reshard` 要求显式 from/to layout。
- `src/mlir/nn_passes.cpp`：`nn.high.shard/reshard/pack/unpack` 进入 low alloc/compute/store 链；low alloc 不再继承 `alias_operand`，避免无 operand 的 alloc 误带 alias。
- `src/mlir/nn_backend.cpp`：fake backend 执行 `nn.low.shard`，并把 `pack/unpack/reshard` 按 layout view/copy 语义透传。
- `tests/test_main.cpp`：新增 shard 与 layout-view 正例，新增非法 shard shape 与缺失 reshard layout 负例；旧的 shard unsupported 预期已替换为支持预期。
- 验证：`xmake build --root egraph_nncase_tests` 通过；`xmake run --root egraph_nncase_tests` 通过，输出 `[PASS] all tests passed`。

## N 维 shard 追加记录

- `src/mlir/nn_dialect.cpp`：`nn.low.shard` 不再通过公共 verifier 固定 rank-2，改为 shard 自身校验输入/输出 rank 相同后逐维验证。
- `src/mlir/nn_backend.cpp`：fake backend 的 `nn.low.shard` 改为通用 N 维 row-major 拷贝：计算 `outer_count`、`inner_stride`、`copy_count`，沿 `shard_axis` 复制第 0 个 shard。
- `src/runtime/cpu_executor.cpp`：CPU executor 使用同样的 N 维首分片语义，作为 backend parity 基准。
- `tests/test_main.cpp`：structured shard fixture 支持任意 rank shape literal，新增 `{2,5,3}` 按 axis=1、parts=2 输出 `{2,3,3}` 的 rank-3 回归。

## Shape inference 与 P0 首块追加记录

- `include/egraph_nncase/ir/shape_inference.h`、`src/ir/shape_inference.cpp`：新增统一 shape inference 服务，覆盖 matmul/add/exp/transpose/reshape/shard/pack/unpack/reshard；非法 reshape 元素数、非法 shard axis/parts、matmul K mismatch 等会产出 diagnostics。
- `src/ir/logical_ir.cpp`：`LogicalGraph::AddNodeEx` 在 producer 已知时自动补齐 `input_tensors`，并在输出 shape/dtype 缺失时调用 shape inference 补齐。
- `src/frontend/frontend.cpp`：移除本地私有 `InferOutputTensor`，frontend 构图改由 LogicalGraph/ShapeInference 统一补元数据。
- `src/rewrite/rewrite_engine.cpp`：layout rewrite 生成的 pack/blocked matmul/unpack 候选改用统一 shape inference 推导 tensor。
- `src/ir/ir_validator.cpp`：validator 复用 shape inference 做输出 tensor 一致性检查，并保留原有 op-specific 诊断。
- `include/egraph_nncase/runtime/cpu_executor.h`、`src/runtime/cpu_executor.cpp`、`src/mlir/nn_backend.cpp`：`RuntimeTensor` 增加 layout；fake backend/CPU executor 支持 flat 与 2x2 blocked 的可逆数据重排。计算类 op 内部先转 flat 计算，再按 op 声明 layout 物化输出，避免 blocked 改写破坏数值。
- `tests/test_main.cpp`：新增 shape inference 自动补元数据测试；新增 `pack -> unpack` 在 `{3,4}` 上产生真实 blocked 中间数据并恢复 flat 输出的回归。

## P1/P2/P3 追加记录

- `tests/test_main.cpp`：新增 `TestMatMulPackUnpackPreservesNumericalValues`，输入 `[3,2] x [2,4]` 的 matmul 结果先 materialize 为 2x2 blocked，再 unpack 回 flat；测试同时验证 CPU executor 与 fake backend 最终输出一致，且 pack 中间顺序为 `{11,14,23,30,17,20,37,44,35,46,57,68}`。
- `include/egraph_nncase/ir/shape_inference.h`、`src/ir/shape_inference.cpp`：`ShapeInferenceRequest` 增加 `shard_id`、`pack_axis/pack_parts`、`unpack_axis/unpack_parts/unpack_index`，并预留 `is_dynamic` 标志；未带 `shard_id` 时保持旧的首分片 ceil-div 语义，显式 `shard_id` 时按静态分区公式 `begin = dim * shard_id / parts`、`end = dim * (shard_id + 1) / parts` 推导输出维度。
- `src/runtime/cpu_executor.cpp`、`src/mlir/nn_backend.cpp`：`nn.shard`/`nn.low.shard` 支持显式 `shard_id` 执行，在 N 维 row-major 存储上按 `outer_count / inner_stride / offset / copy_count` 做真实切片。
- `src/runtime/cpu_executor.cpp`、`src/mlir/nn_backend.cpp`：`nn.pack`/`nn.low.pack` 支持多输入 concat。执行时先把输入转 flat，再按 `pack_axis` 计算每个输入的 axis span，逐 outer block 拷贝到输出；最后再按 op 声明 layout materialize。
- `src/runtime/cpu_executor.cpp`、`src/mlir/nn_backend.cpp`：`nn.unpack`/`nn.low.unpack` 在当前单 result IR 下支持 indexed split，即通过 `unpack_axis/unpack_parts/unpack_index` 产出一个 shard slice。真正的 variadic results unpack 留到结构化 IR 支持 multi-result 后实现。
- `src/mlir/nn_dialect.cpp`、`src/mlir/nn_passes.cpp`：high/low pack verifier 从 unary 扩展为 variadic input contract；low lowering 会把 `nn.high.pack` 的全部输入 operands 传入 `nn.low.pack`，最后一个 low operand 仍为 output alloc。
- `src/ir/shape_inference.cpp`、`src/ir/ir_validator.cpp`：shape inference 支持多输入 pack 的 concat shape 推导，以及 indexed unpack 的 split shape 推导；validator 不再把带分区元数据的 pack/unpack 当作纯 preserve-shape view。
- `tests/test_main.cpp`：新增显式 `shard_id` slice 正例；新增 `input[2,5,3] -> shard(id=0) + shard(id=1) -> pack(axis=1) -> output[2,5,3]` 恢复原始数据的 CPU/fake backend 回归；新增 `input[4,6] -> shard -> matmul -> pack` 与 block-diagonal matmul 参考对齐的端到端回归；新增 indexed unpack 正例；新增 pack 非 concat 轴 shape mismatch verifier 负例。
- 验证：`xmake build --root egraph_nncase_tests` 通过；`xmake run --root egraph_nncase_tests` 通过，输出 `[PASS] all tests passed`。

## 随时查看命令

```bash
rg -n "class Compiler|CompileAsync|RunPassAsync" /root/code1/others_compiler/nncase/src/Nncase.Compiler
rg -n "class PassManager|EGraphConstructPass|EGraphExtractPass" /root/code1/others_compiler/nncase/src/Nncase.Passes
rg -n "class EGraph|ERewrite|Extract\\(" /root/code1/others_compiler/nncase/src/Nncase.EGraph
rg -n "class BufferScheduler|LifeTimeCollector|DDrBuffer" /root/code1/others_compiler/nncase/src/Nncase.Passes
rg -n "interface ITarget|CreateModuleBuilder|StackVMFunctionBuilder" /root/code1/others_compiler/nncase/src /root/code1/others_compiler/nncase/modules
```
