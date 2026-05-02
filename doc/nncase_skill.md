# nncase 项目架构、实践与经验

> 本文档系统性地记录了 nncase 神经网络编译器项目的架构设计、工程实践、编码规范与经验教训，可作为新人上手、技术决策参考以及 skill 执行的上下文。

---

## 1. 项目概述

**nncase** 是 Canaan Inc. 开发的开源神经网络编译器（Apache 2.0 License），目标是将 ONNX / TFLite / ncnn / Paddle / Caffe 等主流框架的深度学习模型编译为硬件优化的 **kmodel** 二进制格式，在 Kendryte 系列 AI 加速器（K210、K510、K230）上高效运行。

### 1.1 核心能力

| 能力 | 说明 |
|------|------|
| **多框架导入** | 支持 ONNX、TFLite、ncnn、Paddle、Caffe 模型导入 |
| **图优化** | 算子融合、常量折叠、代数化简、layout 优化 |
| **量化** | PTQ (KLD / NoClip 校准)、mix-precision、AdaRound / Squant 权重精调 |
| **动态 Shape** | ShapeBucket 方案分段编译 |
| **代码生成** | 基于 StackVM 的字节码，支持多后端（CPU、K210、K230、K510、Vulkan） |
| **零拷贝加载** | kmodel 可直接 mmap 加载，无需反序列化 |
| **静态内存分配** | 运行时无堆内存分配，全部预计算 buffer 大小 |

### 1.2 仓库规模与语言构成

```
C#     (~70%) — 编译器核心（IR、Pass、Import、CodeGen、量化）
C++    (~20%) — 原生运行时、计算 kernel、CLR 宿主
Python (~8%)  — 用户 API、测试框架
Other  (~2%)  — CMake、XML、TOML、JSON
```

---

## 2. 技术栈与构建体系

### 2.1 多语言工程结构

nncase 使用了**四层技术栈**，不同语言各司其职：

```
┌──────────────────────────────────────────────────┐
│ Python        │ 用户 API、测试、构建脚本          │
├──────────────────────────────────────────────────┤
│ C# / .NET 7.0  │ 编译器核心（19个项目）            │
├──────────────────────────────────────────────────┤
│ C++           │ 原生运行时、kernel、Python绑定     │
├──────────────────────────────────────────────────┤
│ FlatBuffers   │ kmodel 序列化格式                 │
└──────────────────────────────────────────────────┘
```

**关键设计决策：C# 编译器 + C++ 运行时**

- C# 编译器体现了"编译时复杂性、运行时简单性"原则。编译器需要复杂的 AST 遍历、模式匹配、EGraph 重写，这些在 C# 中比 C++ 的开发效率高得多。
- C++ 运行时只需要解释字节码并执行 kernel，代码量小、依赖少、便于交叉编译到嵌入式平台。
- Python 通过 Python.NET（pythonnet）加载 CLR 宿主 C++ 层，再用 C++/CLI 加载 C# 编译器 DLL。

### 2.2 构建流程

```
conan install (C++ 包管理)
    └→ cmake configure (CMake Presets)
        └→ cmake build (C++ 库 + pybind11 绑定)
            └→ dotnet build (C# 项目)
                └→ pip install (最终 Python wheel)
```

**跨编译工具链**（位于 `toolchains/` 目录）：

| 工具链 | 目标平台 |
|--------|----------|
| `x86_64-linux` | Linux x86_64 开发机 |
| `x86_64-windows` | Windows x86_64 |
| `aarch64-macos` | Apple Silicon Mac |
| `riscv64-unknown-elf` | RISC-V bare metal (K210/K510) |
| `riscv64-unknown-linux` | RISC-V Linux (K230 Linux) |
| `k230.linux` | K230 专用 Linux |
| `k230.rtos` | K230 RTOS |
| `k230.baremetal` | K230 bare metal |
| `k510.linux` / `k510.baremetal` | K510 环境 |

### 2.3 包管理和依赖

- **C++**: Conan 2.x + CMake
  - `nlohmann_json` — JSON 解析
  - `fmt` — 格式化字符串
  - `gsl-lite` — C++ Core Guidelines 支持库
  - `nethost` — .NET CLR 宿主运行时
  - `Halide`（可选）— Halide kernel 后端
- **C#**: NuGet + `Directory.Packages.props` 集中版本管理
  - `DryIoc` (5.3.1) — 依赖注入容器
  - `Microsoft.Extensions.Hosting` — .NET 通用主机框架
  - `System.CommandLine` — CLI 参数解析
  - `Google.Protobuf` — ONNX protobuf 解析
  - `Avalonia` — GUI Studio
  - `xUnit` — 单元测试
  - `NetFabric.Hyperlinq` — 高性能 LINQ 替代
  - `OrTools` — 内存调度优化
  - `GiGraph.Dot` — DOT 图输出（IR 可视化）
  - `System.Reactive` — 响应式扩展

### 2.4 版本号管理

从 `CMakeLists.txt` 可以看到版本号策略：

```cmake
set(NNCASE_VERSION "2.0.0")
# 通过 git describe --always --dirty 生成后缀
# 正式发布: 匹配 tag 时无后缀
# 开发构建: -<git-hash> 或 -<git-hash>-dirty
```

---

## 3. 编译器架构深度解析

### 3.1 整体管线

编译器完整管线（`Compiler.CompileAsync()` 定义）：

```
Input (ONNX/TFLite/ncnn/...)
  │
  ▼
[1. IMPORT]
  └─ OnnxImporter / TFLiteImporter / NcnnImporter
     └─ 将外部格式转换为 nncase IRModule
  │
  ▼
[2. INIT]
  └─ BroadcastOutputNamesAfterImport  ─ 广播输出名称
  └─ ShapeInferPass                  ─ 形状推导
  └─ AddPreAndPostProcess            ─ 插入前后处理节点
  └─ CompilerServices.InferenceType  ─ 最终类型检查
  │
  ▼
[3. TARGET INDEPENDENT PASSES]
  └─ NormAxisAndShape   ─ DataflowPass: 规范化轴、折叠 LayerNorm/GELU/Swish
  └─ NeutralOptimizeTranspose ─ EGraphRulesPass: 折叠 Transpose/Reshape/Pad
  └─ Target.RegisterTargetInDependentPass ─ 目标相关的独立优化
  └─ BroadcastMarker   ─ 标记 broadcast 边界
  │
  ▼
[4. TARGET INDEPENDENT QUANT PASSES]
  └─ (仅 PTQ 模式) AddRangeOfMarker → EGraphPassWithQuantize
  │
  ▼
[5. SHAPE BUCKET] (可选)
  └─ ToFusion → MergeOp → LostToFusion → MergeFusion → Rebuild → Bucket → Simplify
  │
  ▼
[6. TARGET DEPENDENT PASSES]
  └─ Target.RegisterTargetDependentPass
  │
  ▼
[7. QUANTIZE PASSES]
  └─ Target.RegisterQuantizePass
  │
  ▼
[8. TARGET DEPENDENT AFTER QUANT]
  └─ Target.RegisterTargetDependentAfterQuantPass
  │
  ▼
[9. CLEAR FIX SHAPE]
  └─ FoldFixShape + ClearRequire
  │
  ▼
[10. TARGET DEPENDENT BEFORE CODEGEN]
  └─ Target.RegisterTargetDependentBeforeCodeGen
  │
  ▼
[11. CODEGEN]
  └─ IModelBuilder.Build(Module)  → LinkedModel
  └─ LinkedModel.Serialize(stream) → kmodel (FlatBuffers)
```

### 3.2 IR 设计（Nncase.Core/IR）

IR 是编译器的核心数据结构。nncase 的 IR 设计参考了 TVM Relay IR 和 MLIR 的思想。

**核心类型层次：**

```
Expr (表达式基类)
  ├─ Var              ─ 变量/参数
  ├─ Const            ─ 常量值
  ├─ TensorConst      ─ 张量常量
  ├─ Tuple            ─ 元组
  ├─ None             ─ 空值
  ├─ Marker           ─ 标记节点
  ├─ If               ─ 条件分支
  └─ Callable (可调用表达式)
      ├─ BaseFunction ─ 函数基类
      │   ├─ Function     ─ 普通函数 (嵌套 IR)
      │   ├─ PrimFunction ─ 基本函数 (扁平 IR)
      │   └─ Fusion       ─ 融合函数 (ShapeBucket 使用)
      └─ Call         ─ 函数调用
```

**Op（算子）分类**（位于 `Nncase.Core/IR/` 下的子目录）：

| 目录 | 算子类别 | 示例 |
|------|---------|------|
| `IR/NN/` | 神经网络算子 | `Conv2D`, `Conv2DTranspose`, `ReduceWindow2D`, `Pad`, `SoftMax`, `Layernorm`, `BatchToSpace`, `SpaceToBatch` |
| `IR/Tensors/` | 张量操作 | `Reshape`, `Transpose`, `Slice`, `Concat`, `Gather`, `Cast`, `Split`, `Tile`, `Expand` |
| `IR/Math/` | 数学算子 | `Binary`, `Unary`, `Reduce`, `Compare`, `MatMul`, `Quantize`, `Dequantize`, `Clamp` |
| `IR/Imaging/` | 图像处理 | `Resize2D`, `WarpAffine` |
| `IR/Buffers/` | 缓冲区操作 | `Load`, `Store`, `MemCopy` |
| `IR/ShapeExpr/`| 形状表达式 | `ShapeOf`, `ReshapeShape` |

**算子定义的几个关键接口必须实现：**

1. **类型推导** (`ITypeInferencer`)：根据输入类型推导输出类型
2. **执行器** (`IEvaluator`)：用于常量折叠时的执行
3. **Cost 评估** (`ICostEvaluator`)：用于 EGraph 提取时的成本评估
4. **打印器** (`IIRPrinter`)：用于 IR dump 的可视化输出
5. **Shape 推导** (`IShapeEvaluator`)：形状表达式的静态推导

### 3.3 IR 遍历与生成的 Visitor 模式

nncase 使用 **T4 模板**（`.tt` 文件）自动生成 IR 的遍历器代码，避免了手写冗长的 Visitor 代码：

| 模板文件 | 生成代码 | 用途 |
|----------|---------|------|
| `ExprVisitor.g.tt` | `ExprVisitor.g.cs` | Visitor 基类（只读遍历） |
| `ExprRewriter.g.tt` | `ExprRewriter.g.cs` | Rewriter 基类（修改遍历） |
| `ExprFunctor.g.tt` | `ExprFunctor.g.cs` | Functor 基类（映射变换） |
| `ExprCloner.g.tt` | `ExprCloner.g.cs` | Cloner 基类（深拷贝） |
| `Matcher.g.tt` | `Matcher.g.cs` | 模式匹配基类 |

**模式**：每个 Expr 子类在 `.g.tt` 模板中生成对应的 `Visit*` 方法覆盖，开发者只需继承这些基类并覆盖关心的节点类型即可。

**示例写法（`ExprVisitor` 继承者）：**

```csharp
// 只重写需要处理的 Visit 方法
class MyVisitor : ExprVisitor<Unit, Unit>
{
    protected override Unit VisitCall(Call expr, Unit context)
    {
        // 处理 Call 节点
        return base.VisitCall(expr, context);
    }

    // 不需要处理的节点自动走 DefaultVisit 路径
}
```

### 3.4 编译时服务提供模式（CompilerServices + DI）

nncase 使用 **门面模式 + 依赖注入** 的组合：

```csharp
// CompilerServices 是静态门面类
public static class CompilerServices
{
    private static IServiceProvider? _serviceProvider;
    private static ICompilerServicesProvider? _provider;

    public static void Configure(IServiceProvider serviceProvider)
    {
        _serviceProvider = serviceProvider;
        _provider = serviceProvider.GetRequiredService<ICompilerServicesProvider>();
    }

    // 所有编译器功能通过静态方法暴露
    public static bool InferenceType(this Expr expr) => Provider.InferenceType(expr);
    public static IValue Evaluate(this Expr expr, ...) => Provider.Evaluate(expr, ...);
    public static Expr Rewrite(Expr expr, IEnumerable<IRewriteRule> rules, RunPassContext options) => ...;
    public static Expr ERewrite(Expr expr, ...) => ...;  // EGraph 重写
    public static void DumpIR(Expr expr, string prefix, string dumpPath, ...) => ...;
    public static bool TryMatch(Expr expr, IPattern pattern, out IMatchResult result) => ...;
    // ... 更多静态方法
}
```

**DI 容器** 使用 `DryIoc`，通过 `CompileSessionScope` 管理 scope 生命周期：

```csharp
// 每个 CompileSession 都有独立的 DI scope
using var scope = new CompileSessionScope(compileSession);
// 在 scope 内，所有 Pass / Rule / Evaluator 通过 DI 构造
var pass = ActivatorUtilities.CreateInstance<T>(compileSession, parameters);
```

### 3.5 模块化插件架构（ApplicationPart 模式）

每个程序集通过 `ApplicationPart` 模式注册自己的服务到 DI 容器：

```csharp
// Nncase.Passes 的注册
public static class PassesApplicationPart
{
    public static IRegistrator AddPasses(this IRegistrator registrator)
        => registrator.RegisterModule<PassesModule>();
}

// Nncase.EGraph 的注册
public static class EGraphApplicationPart
{
    public static IRegistrator AddEGraph(this IRegistrator registrator)
        => registrator.RegisterModule<EGraphModule>();
}
```

在应用启动时通过链式调用来组装：

```csharp
registrator
    .AddCore()
    .AddPasses()
    .AddEGraph()
    .AddEvaluator()
    .AddQuantization()
    .AddCodeGen()
    .AddImporter()
    .AddTargets()
    .AddStackVM()
    .AddK210();
```

**这种模式的价值：**
- 各模块自包含、可测试
- 新 Target 通过实现 `ITarget` 接口并注册 DI 即可接入
- 支持编译时动态加载 Target 程序集

### 3.6 Pass 体系

#### Pass 类型层次

```
IPass (接口)
│
└─ Pass<TInput, TOutput> (抽象基类)
    │
    ├─ FunctionPass : Pass<BaseFunction, BaseFunction>
    │   │  ─ 作用于单个函数范围内
    │   ├─ DataflowPass (基于 rewrite rule 的函数级 pass)
    │   ├─ PrimFuncPass : Pass<PrimFunction, PrimFunction>
    │   └─ (其他 function pass)
    │
    ├─ ModulePass : Pass<IRModule, IRModule>
    │   ─ 作用于整个模块级别
    │
    └─ EGraphPass : Pass<IEGraph, IEGraph>
        ─ 作用于 EGraph 的 pass
```

#### PassManager 工作机制

`PassManager` 负责编排 pass 的执行顺序：

1. **Pass 分组**：`ModulePass` 单独成组，`FunctionPass` / `EGraphPass` 聚合成 `FunctionPassGroup`
2. **EGraph 隐式构建/提取**：当添加 `EGraphPass` 时，PassManager 自动在前面插入 `EGraphConstructPass`（将 Expr 转为 EGraph），在最后一个 `EGraphPass` 后自动插入 `EGraphExtractPass`（从 EGraph 提取最优 Expr）
3. **逐函数运行**：`FunctionPassGroup` 对模块中的每个函数逐一运行所有 pass
4. **分析器管理**：每个 pass 可以声明需要的分析结果类型，PassManager 自动按依赖顺序计算分析

```csharp
// PassManager 内部结构
var passManager = new PassManager("MyPassManager", compileSession);

// 链式添加 pass
passManager.AddWithName<DataflowPass>("NormAxisAndShape").Configure(p => {
    p.Add<FoldLayerNormPattern1>();
    p.Add<FoldLayerNormPattern2>();
    // ... 添加更多 rule
});

passManager.AddWithName<EGraphRulesPass>("NeutralOptimizeTranspose").Configure(p => {
    p.Add<FoldConstCall>();
    p.Add<FoldTwoTransposes>();
    // ... EGraph 规则
});

// 冻结后运行
await passManager.RunAsync(module);
```

#### 关键 Pass 设计模式

**1. 规则驱动 Pass (`DataflowPass`)：**
```csharp
public class DataflowPass : FunctionPass, IRulesPass
{
    private readonly List<IRewriteRule> _rules = new();

    protected override Task<BaseFunction> RunCoreAsync(BaseFunction function, RunPassContext options)
    {
        // 使用 CompilerServices.Rewrite 进行基于 ExprRewriter 的图重写
        return Task.FromResult((BaseFunction)CompilerServices.Rewrite(function, _rules, options));
    }
}
```

**2. EGraph 规则 Pass (`EGraphRulesPass`)：**
```csharp
// 使用 EGraph（equality saturation）进行重写
// 优势：不依赖规则顺序，可探索多种等价表示，通过 cost model 选择最优
```

**3. 分析器模式 (`IAnalyzer`)：**
```csharp
// Pass 声明需要的分析
public override IReadOnlyCollection<Type> AnalysisTypes => new[] { typeof(MyAnalysisResult) };

// PassManager 自动计算并注入分析结果
```

### 3.7 EGraph 重写系统

EGraph（Equality Graph）是 nncase 中最强大的优化基础设施，借鉴了 [egg](https://egraphs-good.github.io/) 的思想。

**核心概念：**

- **EClass**：等价类，一组等价表达式的集合
- **ENode**：EGraph 中的节点，包含一个算子及其子 EClass
- **Union-Find**：EClass 之间通过 union-find 数据结构关联
- **Rebuild**：当 EClass 合并后，修复所有受影响的 ENode

**工作流程：**

1. **Construct**：将 IR 树转换为 EGraph（`EGraphConstructPass`）
2. **Apply Rules**：应用重写规则，发现等价表达式，合并 EClass（`EGraphPass`）
3. **Rebuild**：修复数据结构，传播等价信息
4. **Extract**：通过 cost model 从每个 EClass 中选择最优表达式（`EGraphExtractPass`）

**Cost Model** (`EGraphCostEvaluator`)：

Cost model 通过 `ICostEvaluateProvider` 为每种算子评估成本：

```csharp
// EGraphExtractor 选择成本最低的 ENode
public interface ICostEvaluateProvider
{
    Cost EvaluateCost(Expr expr);
    Cost EvaluateOpCost(Op op, ICostEvaluateContext context);
}
```

**为什么使用 EGraph？**

传统 Pass 管道的问题是规则顺序敏感——规则 A 可能在规则 B 后才能匹配，但 B 又依赖 A 的结果。EGraph 通过 equality saturation 同时应用所有规则，避免了 phase ordering 问题。

**应用场景：**

- Transpose、Reshape 的合并与折叠
- Pad 的合并与消除
- 算子融合（Conv2D + Add + Mul）
- Activation 函数的切换（Relu → Clamp, Relu6 → Clamp）

### 3.8 模式匹配与 Rewrite Rule

每个优化规则实现 `IRewriteRule` 接口，包含：
- 匹配模式（`IPattern`）
- 匹配后的处理逻辑（`GetReplace`）

**典型 Rule 结构：**

```csharp
// 示例：Fold Two Transposes
public class FoldTwoTransposes : IRewriteRule
{
    // 定义模式
    public IPattern Pattern { get => IsTranspose(
        "trans1",
        IsTranspose("trans2", IsWildcard("input"))
    ); }

    // 匹配后的替换逻辑
    public Expr? GetReplace(IMatchResult result, RunPassContext context)
    {
        var trans1 = (Transpose)result["trans1"];
        var trans2 = (Transpose)result["trans2"];
        var input = result["input"].As<Expr>();

        // 计算合并后的 permutation
        var newPerm = ComposePermutations(trans1.Perm, trans2.Perm);

        // 如果合并后是 identity，直接返回 input
        if (IsIdentityPerm(newPerm))
            return input;

        // 否则返回新的 Transpose
        return IR.F.Tensors.Transpose(input, newPerm);
    }
}
```

---

## 4. Target 后端插件架构

### 4.1 ITarget 接口

```csharp
public interface ITarget
{
    string Kind { get; }

    // 编译管线注册
    void RegisterTargetInDependentPass(IPassManager pm, CompileOptions opts);
    void RegisterTargetDependentPass(IPassManager pm, CompileOptions opts);
    void RegisterQuantizePass(IPassManager pm, CompileOptions opts);
    void RegisterTargetDependentAfterQuantPass(IPassManager pm, CompileOptions opts);
    void RegisterTargetDependentBeforeCodeGen(IPassManager pm, CompileOptions opts);

    // 量化
    Task<...> BindQuantMethodCosine(...);
    Task AdaRoundWeights(...);

    // 代码生成
    IModuleBuilder CreateModuleBuilder(string moduleKind, CompileOptions opts);

    // CLI 集成
    (Command Command, Func<..., ITargetCompileOptions> Parser) RegisterCommandAndParser();

    // Target 特定选项解析
    void ParseTargetDependentOptions(IConfigurationSection configure);
}
```

### 4.2 Target 目录组织

每个 Target 包含 **C# 模块** + **C++ 模块**：

```
modules/Nncase.Modules.StackVM/    -- CPU target C# 模块
  Targets/CPUTarget.cs             -- 实现 ITarget 接口
  CodeGen/StackVM/                 -- StackVM 字节码生成
    CodegenVisitor.cs              -- C# 侧 IR→StackVM 字节码生成器
    StackVMEmitter.cs              -- StackVM 字节码发射器
    StackVMFunctionBuilder.cs      -- 函数级生成器
  IR/StackVM/                      -- StackVM IR 算子定义
  Evaluator/StackVM/               -- StackVM IR 的求值和类型推导

src/Native/src/kernels/stackvm/    -- C++ 侧 StackVM kernel 实现
  reference/                       --   参考实现
  optimized/                       --   优化实现
    x86_64/                        --     x86_64 SIMD
    riscv64/                       --     RISC-V RVV

modules/Nncase.Modules.K210/       -- K210 target C# 模块
  Targets/K210Target.cs
  IR/K210/                         -- K210 特有 IR (KPUConv2D, KPUUpload, etc.)
  CodeGen/K210/                    -- K210 代码生成
  Evaluator/K210/                  -- K210 求值器

modules/k210/                      -- K210 C++ 运行时
  src/
    ir/ops/                        -- K210 特有算子 C++ 实现
    transforms/k210/               -- C++ 侧图变换
    codegen/                       -- C++ 侧代码生成
    runtime/                       -- K210 运行时
```

### 4.3 StackVM — 默认 CPU 后端

StackVM 是 nncase 核心的运行时虚拟机：

**指令集架构：**
- 基于栈的虚拟机，类似 JVM
- 指令编码在 `src/Native/src/runtime/stackvm/` 中由 `IsaGen` 工具从模板生成
- C# 侧的 `StackVMEmitter` 生成字节码
- C++ 侧的 `call_frame` + `evaluate_stack` 解释执行

**运行时执行流程：**

```
RuntimeModule::LoadFrom(kmodel)
  └→ RuntimeFunction::Invoke(inputs, outputs)
      └→ call_frame 压栈
          └→ 逐指令分发 (switch dispatch)
              ├─ 算术指令 → 直接执行
              ├─ Kernel 调用 → 查找 kernel 函数表
              │   ├─ reference kernel
              │   └─ optimized kernel (SIMD/RVV)
              ├─ 控制流 → JMP / CALL / RET
              └─ 内存操作 → LOAD / STORE
          └→ call_frame 弹栈
```

---

## 5. 量化系统

### 5.1 量化管线

```
原始浮点模型
    │
    ▼
[1. CalibrationData 收集]
  └─ 使用校准数据集运行前向传播，收集每层的数据范围
  │
    ▼
[2. 量化参数计算]
  ├─ KLD (KL 散度) — 最小化量化前后分布的 KL 散度
  └─ NoClip — 直接使用 min/max 范围
  │
    ▼
[3. Weight 精调 (可选)]
  ├─ Squant — 统计量化
  └─ AdaRound — 自适应 Rounding
  │
    ▼
[4. 混合精度量化 (可选)]
  └─ 各层可使用不同精度: uint8 / int8 / int16 / float16 / float32
  └─ 通过 QuantScheme JSON 文件配置
  │
    ▼
[5. 插入 Quantize/Dequantize 节点]
  └─ QuantizePass 将浮点 IR 转换为量化 IR
```

### 5.2 关键配置项

```python
ptq_options.quant_type        = "uint8"    # 激活量化类型
ptq_options.w_quant_type      = "int8"     # 权重量化类型
ptq_options.calibrate_method  = "Kld"      # 校准方法
ptq_options.finetune_weights_method = "UseAdaRound"  # 权重精调
ptq_options.quant_scheme      = "./QuantScheme.json" # 混合量化方案
ptq_options.quant_scheme_strict_mode = False
ptq_options.export_quant_scheme = True     # 导出量化方案（供人工调节）
ptq_options.use_mix_quant     = True       # 启用混合量化
ptq_options.samples_count     = 5          # 校准样本数
```

---

## 6. 代码生成与 kmodel 格式

### 6.1 代码生成流程

```
IRModule (优化后的 IR)
    │
    ▼
ModelBuilder.Build(IRModule)
    │
    ├─ 遍历 IR，为每个 ModuleKind 调用对应的 ModuleBuilder
    │   ├─ StackVMModuleBuilder  ─ 生成 StackVM 字节码
    │   ├─ K210ModuleBuilder     ─ 生成 K210 指令
    │   └─ ...
    │
    ▼
LinkedModel
    ├─ LinkedModule[]
    │   ├─ LinkedSection[]       ─ 代码段、数据段
    │   │   ├─ 常量数据 (权重、bias、LUT 表)
    │   │   ├─ 函数代码
    │   │   └─ 类型描述
    │   └─ LinkedFunction[]      ─ 函数入口点
    │
    ▼
LinkedModel.Serialize(stream)
    └─ 序列化为 FlatBuffers 格式 (.kmodel)
```

### 6.2 kmodel 文件结构

kmodel 采用 FlatBuffers 序列化，支持零拷贝加载：

```
┌──────────────────────┐
│ FlatBuffers Root     │ → ModelBuffer
│  ├─ sections[]       │ → 数据段 (权重、常量)
│  ├─ modules[]        │ → 模块 (StackVM, K210, ...)
│  │   ├─ sections[]   │ → 代码段、类型段
│  │   ├─ functions[]  │ → 函数偏移
│  │   └─ type_table   │ → 类型表
│  ├─ entry_function   │ → 入口函数索引
│  └─ targets          │ → 目标平台标识
└──────────────────────┘
```

**零拷贝加载**：
- `RuntimeModule::LoadFrom(buffer)` 直接 mmap kmodel 文件
- FlatBuffers 允许在原始 buffer 上直接访问数据结构，无需反序列化
- 权重重用：输入 tensor 的数据指针可直接指向 kmodel buffer 中的常量区

---

## 7. Python 用户 API 设计

### 7.1 API 层次

```
用户脚本
    │
    ▼
nncase Python 包 (python/nncase/__init__.py)
  ├─ Compiler      ─ 编译入口
  ├─ CompileOptions ─ 编译配置
  ├─ PTQTensorOptions ─ 量化配置
  ├─ ShapeBucketOptions ─ 动态 shape 配置
  ├─ Simulator     ─ kmodel 模拟器
  └─ RuntimeTensor  ─ 张量数据交换
    │
    ▼
_nncase (C++ pybind11 扩展, python/nncase/native/ffi.cpp)
    │
    ▼
libnncase.so (C++ 原生库)
    │
    ▼
Nncase.Compiler.dll (C# 编译器, 通过 CLR hosting 加载)
```

### 7.2 典型使用流程

```python
import nncase
import numpy as np

# 1. 配置编译选项
compile_options = nncase.CompileOptions()
compile_options.target = "cpu"     # 或 "k230"
compile_options.input_shape = [1, 3, 224, 224]
compile_options.input_type = "float32"
compile_options.dump_ir = True     # dump 中间 IR 用于调试

# 2. 创建编译器
compiler = nncase.Compiler(compile_options)

# 3. 导入模型
with open("model.onnx", "rb") as f:
    compiler.import_onnx(f.read(), nncase.ImportOptions())

# 4. (可选) 配置量化
ptq_options = nncase.PTQTensorOptions()
ptq_options.calibrate_method = "Kld"
ptq_options.quant_type = "uint8"
ptq_options.set_tensor_data(cali_data)  # 校准数据集
compiler.use_ptq(ptq_options)

# 5. 编译
compiler.compile()

# 6. 生成 kmodel
with open("output.kmodel", "wb") as f:
    compiler.gencode(f)

# 7. 模拟推理
sim = nncase.Simulator()
with open("output.kmodel", "rb") as f:
    sim.load_model(f.read())

sim.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(input_data))
sim.run()
result = sim.get_output_tensor(0).to_numpy()
```

### 7.3 Python 侧与 C# 侧的交互路径

```
Python: compiler.compile()
    └─ _nncase.Compiler.compile()              # pybind11 调用
        └─ nncase_compiler_compile(compiler)   # C++ 函数
            └─ compiler->compile()             # C++ 方法
                └─ [CLR Host] csharp_compiler.CompileAsync()  # C# 异步调用
```

`src/Native/src/compiler/compiler.cpp` 是整个链接的关键——它使用 `hostfxr` 托管 .NET CLR，加载 `Nncase.Compiler.dll`，并提供 C API 暴露给 pybind11。

---

## 8. 测试策略

### 8.1 测试分层

nncase 采用 **三层测试金字塔**：

```
        ┌─────────┐
        │ Python   │  端到端集成测试 (pytest)
        │ Tests    │  ─ ONNX/TFLite/ncnn 全套算子测试
        ├─────────┤  ─ 模型精度对比 (nncase vs. onnxruntime)
        │ C#       │  单元测试 (xUnit)
        │ Tests    │  ─ IR 构造/遍历测试
        ├─────────┤  ─ Pass/规则测试
        │ C++      │  ─ Importer 测试
        │ Tests    │  Kernel 测试 (Google Test)
        └─────────┘  ─ 运行时测试
```

### 8.2 Python 测试结构

```
tests/
  importer/
    onnx_/
      basic/           ─ 逐个 ONNX 算子测试
        test_abs.py
        test_add.py
        test_conv.py
        ...
      combine/         ─ 组合算子测试
    tflite_/
      basic/           ─ TFLite 算子测试
      combine/
    ncnn_/
      basic/           ─ NCNN 算子测试
  models/              ─ 完整模型端到端测试
  examples/            ─ 示例模型测试 (YOLOX, etc.)
  graph_partition/
  schedule/
  kernels/
  accuracy_test/       ─ 精度对比测试
```

### 8.3 测试工具

```python
# tests/test_utils.py 提供标准测试基类
class OnnxTestRunner:
    def onnx_test(self, onnx_model, ...):
        # 1. 用 nncase 编译 ONNX 模型
        # 2. 用 onnxruntime 运行原始模型
        # 3. 用 nncase.Simulator 运行编译后的 kmodel
        # 4. 对比两者输出
        ...
```

**关键测试原则**：
- 每个算子既要测 ONNX import → compile → run 的完整流程
- 对比 onnxruntime / tflite runtime 的输出结果
- 量化测试需要覆盖不同量化类型（uint8, int8, int16）
- ShapeBucket 需要覆盖不同段数的动态 shape

### 8.4 CI 矩阵

```
build-native:
  ├─ x86_64-linux (Ubuntu 24.04) ─ gcc-14
  ├─ x86_64-windows (Windows)    ─ MSVC
  └─ aarch64-macos (macOS 14)    ─ Apple Clang

build-compiler:
  └─ dotnet build + test + coverage (3 平台)

test-compiler:
  └─ pytest + dotnet-coverage (3 平台)
      ├─ tests/importer/onnx_/basic/
      ├─ tests/importer/onnx_/combine/
      ├─ tests/importer/tflite_/basic/
      ├─ tests/importer/tflite_/combine/
      └─ tests/importer/ncnn_/basic/

coverage:
  └─ unit.xml + integration.xml → Codecov
```

---

## 9. 重要工程实践

### 9.1 编译时错误处理

**Fail fast 原则**：编译器在发现不可恢复问题时立即抛异常，不要尝试"尽力而为"：

```csharp
var inferSucc = CompilerServices.InferenceType(module.Entry!);
if (!inferSucc)
{
    throw new InvalidOperationException("InferShape Failed For This Model!");
}
```

### 9.2 资源管理与 Dispose 模式

IR 节点使用引用计数 + `DisposeIfNoUsers` 模式管理生命周期：

```csharp
// ExprRewriter 中的死代码消除 (DCE)
private void DCE(Expr root, ExprScope exprScope)
{
    foreach (var expr in ExprMemo)
    {
        expr.Key.DisposeIfNoUsers();    // 自动回收无引用的节点
        expr.Value.DisposeIfNoUsers();
    }
}
```

### 9.3 Nullable 启用与类型安全

所有的 C# 项目都启用了 `<Nullable>enable</Nullable>`，强制在编译期避免 null 引用异常：

```csharp
// 使用 MaybeNullWhen 标注 out 参数
public static bool TryMatch(Expr expr, IPattern pattern, MatchOptions options,
    [MaybeNullWhen(false)] out IMatchResult result);
```

### 9.4 异步编程模式

编译管线全程异步（`async Task`），支持取消 token 和进度报告：

```csharp
public async Task CompileAsync(IProgress<int>? progress = null, CancellationToken token = default)
{
    await RunPassAsync(p => TargetIndependentPass(p), "TargetIndependentPass", progress, token);
    // ...
    progress?.Report(_runPassCount);
    token.ThrowIfCancellationRequested();
}
```

### 9.5 IR Dump 调试系统

nncase 的 IR Dump 系统是调试编译过程中最强大的工具：

```python
compile_options.dump_ir = True         # 启用 IR dump
compile_options.dump_asm = True        # 也 dump 汇编
compile_options.dump_dir = "tmp"       # dump 目录
```

**Dump 内容（`DumpFlags`）：**

- `PassIR`：每个 pass 前后 dump IR（包括 DOT 图）
- `Compile`：每个编译阶段后 dump module
- `CodeGen`：代码生成阶段 dump
- `EGraph`：EGraph 重写阶段 dump

**Dump 文件格式：**
- `.il` 文本格式：IR 的文本表示
- `.dot` 格式：Graphviz 可视化图
- `.cs` 格式：可重编译的 C# 代码（用于单元测试）

### 9.6 编译隔离与 Scope 模式

通过 `CompileSessionScope` 和 `DumpScope` 确保编译过程中的并发安全性：

```csharp
// 每次编译创建独立的 session
var session = new CompileSession(target, compileOptions);

// 在 scope 内执行编译
using var sessionScope = new CompileSessionScope(session);
using var dumpScope = new DumpScope(dummper, flags);
// ...
```

### 9.7 代码生成源生成器

nncase 使用 C# **Source Generator** 来自动生成一些重复性高的代码：

- `Nncase.SourceGenerator`：自动生成 IR visitor 的 `Visit*` 分发代码
- `PatternSourceGenerator`：自动生成模式匹配的 Match 分支

这比 T4 模板更现代、更易维护（设计时即时生效，无需额外编译步骤）。

---

## 10. 如何扩展 nncase

### 10.1 添加新的 IR 算子

1. **在 `Nncase.Core/IR/` 下创建算子类**：

```csharp
// 定义算子
public sealed class MyOp : Op
{
    public static readonly ParameterInfo Input = new("myOp_input", 0, "input");
    public static readonly ParameterInfo Alpha = new("myOp_alpha", 1, "alpha");

    public float AlphaValue => GetFloat(Alpha); // 从 attributes 读取

    public MyOp(DataType outputType, float alpha)
        : base(outputType, new[] { Input, Alpha })
    {
    }
}
```

2. **实现推导器** (`ITypeInferencer`)：`MyOpInferencer.cs`
3. **实现求值器** (`IEvaluator`)：`MyOpEvaluator.cs`（用于常量折叠）
4. **实现 Cost 评估器**：`MyOpCostEvaluator.cs`
5. **实现打印器**：`MyOpPrinter.cs`
6. **在 Importer 中添加映射**：`OnnxImporter.cs` / `TFLiteImporter.cs`

### 10.2 添加新的优化 Pass

1. **创建 Rule 类** 实现 `IRewriteRule`：

```csharp
public class MyFusionRule : IRewriteRule
{
    public IPattern Pattern { get => /* 定义匹配模式 */; }
    public Expr? GetReplace(IMatchResult result, RunPassContext context) => /* 返回替换 */;
}
```

2. **注册到现有 Pass** 或创建新的 DataflowPass：

```csharp
passManager.AddWithName<DataflowPass>("MyOptimizationPass").Configure(p =>
{
    p.Add<MyFusionRule>();
});
```

### 10.3 添加新的 Target 后端

1. **创建 C# 模块**：实现 `ITarget` 接口，注册 pass 管线
2. **创建 CodeGen 后端**：继承 `ModuleBuilder`、`FunctionBuilder`，生成目标指令
3. **创建 C++ 运行时**：
   - 实现 `RuntimeModule`、`RuntimeFunction`
   - 实现优化的 kernel
4. **注册到 DI**：编写 `MyTargetApplicationPart` 并注册

### 10.4 添加新模型的 Importer

1. 解析新格式的模型文件结构
2. 实现 `BaseImporter` 子类
3. 为每个支持的算子编写转换逻辑（外部 Op → nncase IR Op）
4. 在 `Importers.cs` 中添加导入入口

---

## 11. 经验教训与设计智慧

### 11.1 为什么选择 C# 写编译器

**正面经验：**

- C# 的 LINQ、模式匹配、异步编程等特性极大提高了编译器开发效率
- `DryIoc` DI 容器使得模块解耦、测试依赖注入非常方便
- T4 模板 + Source Generator 自动生成 Visitor 代码，避免手写大量样板
- `System.CommandLine` 提供了类型安全的 CLI 参数解析
- xUnit 测试框架成熟，`MemberData` / `ClassData` 等特性让参数化测试很便捷

**需要注意：**

- C# 和 C++ 之间的跨语言调用（CLR Hosting + pybind11）是最大的复杂度来源
- 需要同时维护 Conan（C++包）和 NuGet（C#包）两套包管理
- 调试跨语言问题时（Python → C++ → CLR → C#）需要多层调试器
- .NET 7.0 的向前兼容性需要考虑（新版本 API 变更）

### 11.2 Pass 管线设计的教训

1. **EGraph 不是银弹**：EGraph 的构造和提取有开销，对于简单的局部重写，用 DataflowPass（ExprRewriter）更高效
2. **Pass 顺序很重要**：ShapeInferPass 必须在优化 pass 之前运行，否则很多 shape-dependent 的规则无法匹配
3. **Pass dump 是必需品**：每个 pass 的 IR dump 使问题定位从"黑盒"变成"白盒"。建议默认开启（通过 flag 控制）
4. **规则组合爆炸**：一个 DataflowPass 中添加太多 rule 会导致匹配时间线性增长，应该按功能分 Pass

### 11.3 算子融合的层次

nncase 在实践中形成了 **三层融合** 策略：

1. **Neutral 融合**（目标无关）：
   - Layout 优化（Transpose 折叠、Reshape 消除）
   - 代数化简（LayerNorm、GELU、Swish 模式匹配）
   - 冗余消除（Nop Pad、Nop Reshape、Nop Cast）

2. **Target 融合**（目标相关）：
   - 硬件特定的算子组合（如 K210 的 KPU Conv2D）
   - Layout 转换为硬件原生 layout

3. **EGraph 融合**（全局最优）：
   - 利用 cost model 在多种等价表示中选择最优
   - 解决 pass ordering 问题

### 11.4 量化的实战经验

1. **KLD 校准通常优于 NoClip**：对于大多数 CV 模型，KL 散度校准的精度损失更小
2. **混合精度是性价比最高的优化**：部分敏感层用 float16，其他用 int8，精度损失极小但性能提升显著
3. **导出量化方案（`export_quant_scheme`）再手动调节** 是调优量化的最佳实践——先用自动校准生成基线，再根据精度瓶颈手动调整敏感层的量化参数
4. **Per-channel 量化（`export_weight_range_by_channel`）** 对卷积层效果明显，建议始终开启
5. **Weight 精调（AdaRound）** 在大模型上效果更好，小模型收益有限但耗时不可忽略

### 11.5 Shape 处理的心得

1. **Shape 推断必须与算子实现保持同步**：Importer 中初始 shape 的准确性直接影响后续所有优化
2. **动态 Shape 的处理**（ShapeBucket）增加了编译时间和 kmodel 大小，只在确实需要时开启
3. **Shape 表达式求值**（`EvaluateShapeExpr`）支持静态推导 shape 常量，在编译期尽可能确定 shape 以减少运行时开销

### 11.6 跨平台构建的经验

1. **Conan profile 文件**（`.jinja` 格式）的模板化让多平台配置可维护
2. **CI 中使用 `conan install` 的 `--build=missing`** 确保缺失包自动从源码构建
3. **NuGet 缓存在 CI 中至关重要**——不缓存的话每次构建都重新下载依赖
4. **RISC-V 交叉编译** 的 RVV 内核需要标志位 `-march=rv64gcv` 才能使用向量扩展

### 11.7 运行时设计的取舍

1. **解释执行 vs JIT**：nncase 选择了解释执行的 StackVM（而非 JIT 编译），降低了运行时复杂度，适合 MCU/RTOS 环境
2. **静态内存分配**：通过预计算所有 buffer 大小，避免了嵌入式环境中的动态内存分配和碎片化问题
3. **Kernel 注册表**：通过函数指针表实现 kernel 的模块化注册，支持运行时按 CPU 特性选择 kernel（reference → x86_64 SIMD → riscv64 RVV）

### 11.8 代码组织与命名约定

1. **项目名使用 `Nncase.` 前缀**：`Nncase.Core`, `Nncase.Passes`, `Nncase.Evaluator` — 清晰表达了分层依赖
2. **`modules/` vs `src/`**：`modules/` 存放可选的、target 相关的模块（可以按需加载），`src/` 存放核心编译器代码
3. **`ApplicationPart` + DI**：每个模块自注册的模式非常清晰，新模块只需添加一个 `Add*` 扩展方法
4. **文件组织**：每个算子单独一个文件（如 `Binary.cs`, `Conv2D.cs`, `Transpose.cs`），每个优化规则群组一个文件（如 `CombineTranspose.cs` 包含多个 Transpose 相关规则）

---

## 12. 常用命令速查

```bash
# === C++ 开发 ===
# 配置 (x86_64 Linux)
conan install . --build=missing -s build_type=Release -pr:a=toolchains/x86_64-linux.profile.jinja \
  -o "&:runtime=False" -o "&:python=True" -o "&:tests=False"
cmake --preset conan-release

# 构建
cmake --build build/Release --config Release

# === C# 开发 ===
# 编译
dotnet build -c Release

# 测试
dotnet test -c Release

# 打包
dotnet pack -c Release -p:NuspecFile=Nncase.Cli.nuspec

# 发布
dotnet publish src/Nncase.Compiler -c Release --sc false -r linux-x64

# === Python 开发 ===
# 运行测试
NNCASE_COMPILER=./src/Nncase.Compiler/bin/Release/net7.0/publish/Nncase.Compiler.dll \
  PYTHONPATH=./python:./tests \
  pytest tests/importer/onnx_/basic/ -x -v

# 运行单个测试
pytest tests/importer/onnx_/basic/test_conv.py::TestConv2D::test_conv2d -x -v

# 生成覆盖率
dotnet-coverage collect -f cobertura -o coverage.xml \
  "dotnet test -c Release --no-build"
```

---

## 13. 参考资源

- [nncase GitHub](https://github.com/kendryte/nncase)
- [Canaan Developer (K230)](https://developer.canaan-creative.com/k230/dev/zh/03_other/K230_SDK_nncase%E7%89%88%E6%9C%AC%E5%AF%B9%E5%BA%94%E5%85%B3%E7%B3%BB.html)
- [egg: EGraphs Good](https://egraphs-good.github.io/) — EGraph 理论基础
- [TVM Relay IR](https://tvm.apache.org/docs/arch/relay_intro.html) — IR 设计的参考
- [MLIR](https://mlir.llvm.org/) — 多层 IR 设计参考
- [Apache TVM](https://tvm.apache.org/) — 编译器管线设计参考
