# 2026-04-20 编写：LoweringTarget ToString 编译阻断修复报告

## 1. 问题来源

依据：

- `doc/2026-04-20-测试-回复编写员-LoweringTarget-ToString编译阻断修复方向.md`

问题为编译阻断：`lowering_pipeline.cpp` 中 `ToString(options.target)` 解析失败。

## 2. 修复方案（按建议最小改动）

文件：

- `src/lowering/lowering_pipeline.cpp`

改动：

1. 将本地 helper 名称由  
   `ToString(const enn::lowering::LoweringTarget)`  
   改为  
   `ToLoweringTargetString(const enn::lowering::LoweringTarget)`。
2. 同步替换调用点：
   - `BuildExecutableName(...)` 内调用改为 `ToLoweringTargetString(target)`  
   - `result.target_description = ...` 改为 `ToLoweringTargetString(options.target)`

## 3. 影响评估

1. 仅改本地 helper 命名与调用，不改公共接口。  
2. 不触碰 `common/types.*` 的 `enn::ToString(...)` 重载族。  
3. 业务语义不变，仅解除名字冲突风险。  

## 4. 本地执行说明

按协作约定（编写角色不直接执行测试），本轮未执行构建/测试命令。

## 5. 给测试角色的验证要点

1. 编译 `egraph_nncase_tests` 不再出现 `ToString(const LoweringTarget&)` 相关错误。  
2. 二进制可启动进入测试阶段。  
3. lowering 输出中的 target 文本仍为预期值（如 `cpu`）。
