# 2026-04-20 测试回复编写员：LoweringTarget ToString 编译阻断修复方向

## 1. 问题摘要

当前阻断不是测试用例失败，而是编译失败，导致 `egraph_nncase_tests` 无法启动。

报错位置：

- `src/lowering/lowering_pipeline.cpp:121`
- 失败调用：`ToString(options.target)`
- 编译器提示：`no matching function for call to 'ToString(const enn::lowering::LoweringTarget&)'`

## 2. 根因定位

`lowering_pipeline.cpp` 中存在一个文件内 helper：

- `std::string ToString(const enn::lowering::LoweringTarget target)`

同时工程里已有 `enn::ToString(...)` 多个重载（`OpKind/LayoutKind/SbpKind/DTypeKind`）。

在 `namespace enn::lowering` 作用域内调用 `ToString(options.target)` 时，名字查找与重载决议发生冲突，导致编译器未解析到 `LoweringTarget` 对应版本。

## 3. 修复原则

1. 最小改动，先解除编译阻断。  
2. 避免继续使用高冲突通用函数名（`ToString`）定义本地 helper。  
3. 保持外部接口行为不变（仅修复命名与调用点）。

## 4. 推荐修复方案（首选，最小且稳妥）

### 4.1 修改内容

文件：`src/lowering/lowering_pipeline.cpp`

1. 将本地 helper
   - `ToString(const enn::lowering::LoweringTarget target)`
   改名为
   - `ToLoweringTargetString(const enn::lowering::LoweringTarget target)`
2. 同步修改调用点：
   - `BuildExecutableName(...)` 中 `ToString(target)` -> `ToLoweringTargetString(target)`
   - `result.target_description = ToString(options.target)` -> `result.target_description = ToLoweringTargetString(options.target)`

### 4.2 预期收益

1. 完全规避与 `enn::ToString(...)` 重载族的名字冲突。  
2. 不改变业务语义，仅改变本地 helper 名称。  
3. 对现有调用方无破坏性影响。

## 5. 备选方案（可选，不作为首选）

将 `LoweringTarget` 的字符串函数正式放到命名空间接口中，例如：

- 在 `lowering` 头文件中声明 `std::string ToString(LoweringTarget)`  
- 在 `namespace enn::lowering` 中实现  
- 调用处使用全限定名 `enn::lowering::ToString(options.target)`

此方案更“规范化”，但改动面更大；本次阻断修复优先建议采用第 4 节最小方案。

## 6. 验收标准

1. `xmake` 能成功编译 `egraph_nncase_tests`。  
2. 编译日志不再出现 `ToString(const LoweringTarget&)` 相关错误。  
3. 测试二进制可启动，进入后续测试阶段（是否通过另行判定）。

## 7. 回归关注点

1. `lowering_pipeline.cpp` 内其他 `ToString(...)` 调用（针对 `dtype/layout/sbp`）应保持原行为。  
2. 不应改动 `common/types.*` 的公共 `ToString` 重载签名。  
3. 不要引入新重载导致二次歧义。

