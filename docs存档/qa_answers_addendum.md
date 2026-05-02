# QA Answers Addendum

这个文件补充回答 [qa_answers.md](/Users/mineralsteins/Repos/antrust/qa_answers.md) 里后来新增的 `???`。

## Q6. `vp` 是什么意思？

对应 [qa_answers.md:44](/Users/mineralsteins/Repos/antrust/qa_answers.md#L44) 和 [qa_answers.md:53](/Users/mineralsteins/Repos/antrust/qa_answers.md#L53)。

`vp` 就是：

```text
value-pattern
```

也就是：

- `v` = concrete `Value`
- `p` = `Pattern`

所以：

- `unify_vp` = unify value with pattern
- `value_match_pattern` = match value against pattern

它的语义不是“两个 value 合成一个 pattern”，而是：

```text
用一个具体值状态去满足一个模式状态
```

## Q7. `x.dst` 里可能有“无用 value”吗？是不是靠尝试匹配证明它们无关紧要？

对应 [qa_answers.md:53](/Users/mineralsteins/Repos/antrust/qa_answers.md#L53)。

短答：

- **是的，`x.dst` 里可能包含对后续 `y.src` 来说无关紧要的内容**
- **这些内容之所以能“无关”，不是靠猜，而是因为 `y.src` 在对应位置用了 hole**

### 怎么体现

看 [value_match_pattern_aux](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L99)。

如果 `y.src` 某个位置是 `Pat::Var(n)`，那系统会：

```rust
let (vh, vt) = v.pop_n(ph);
```

意思是：

```text
这一段我不要求具体内容，
只要它有正确的 degree 大小，就整块吞进去
```

所以 `x.dst` 里的某些内容，如果：

- 对后续控制流不重要
- 在 `y.src` 对应的是洞

那它们就真的可以被视为“无关紧要”。

### 但不是说它们在语义上永远无关

更准确地说，是：

```text
它们对“x 接上 y 这段组合”来说无关
```

如果以后别的 step 在这些位置上要求 concrete 前缀，那它们又会重新变得重要。

## Q8. 关于 `degree`：是不是可以理解为“完整性计数”？`degree = 2` 表示有两个完整树，`degree < 1` 表示最后一个残缺？

对应 [qa_answers.md:237](/Users/mineralsteins/Repos/antrust/qa_answers.md#L237)。

这个理解**大方向是对的**，但要稍微收紧。

### 更准确的版本

`degree` 表示：

```text
当前前缀已经闭合成了多少个完整值
```

所以：

- `degree = 2`
  - 表示前缀里已经闭合出了 2 个完整值
  - 可以把它理解成“有两个完整表达式/值”

- `degree < 1`
  - 表示当前前缀还没有闭合出一个完整值
  - 也就是最后那个结构还没补完整

### 你说的“没有共享节点”这个说法

在当前这套 prefix 编码里，可以这样理解：

- `degree` 统计的是线性前缀里能切出几个完整值
- 不是在做 DAG 共享分析

所以“没有共享节点”不是 `degree` 想表达的重点。  
更重点的是：

```text
这些前缀在栈式解析意义上已经闭合成了几个完整对象
```

### 举例

- 单个 `Int`
  - `degree = 1`
- `Cons`
  - `degree = -1`
- `Cons 0`
  - `degree = 0`
- `Cons 0 Nil`
  - `degree = 1`

所以你说：

> `degree < 1` 时，最后一个是残缺的

这个直觉是对的。

## Q9. 为什么 `compose_step` 不能直接拿 `cek2.dst` 当 composed 的 `dst`？为什么还要模拟执行？

对应 [qa_answers.md:282](/Users/mineralsteins/Repos/antrust/qa_answers.md#L282)。

不能直接拿 `y.dst`，因为 `y.dst` 是：

```text
在 y 自己的 src 上成立时的结果
```

而 composed step 的 `src` 已经不是 `y.src`，而是一个新的、更一般化的 `src_big`。
??? 所以实现方式的是 vp unify  对吗。 更一般化指的是什么，是更具体还是更模糊， 理论上 vp unify 之后应该生成一个更 模糊的 pattern

### 关键问题

`y.dst` 里面的值，很多是通过 `y.src` 的洞绑定出来的。  
当你把 `x` 和 `y` 合成后，`y` 看到的那些绑定值，必须来自：

```text
先从 src_big 跑过 x 之后得到的中间状态
```

而不是直接照搬 `y.dst`。

### 所以当前实现的做法是

见 [compose_step](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L246)。

步骤是：

1. 先算出新 `src`
2. 用 `pattern_to_value(src)` 造一个带洞的伪状态
??? 何意味，这个带洞的伪状态是什么样子的， 也就是将 x.dst 带入 y.src 后的状态把， 这哪里伪了， 理论上 x.dst 不是具体values 吗
3. 真跑 `x`
4. 再检查能不能接 `y`
5. 真跑 `y`
6. 跑完后的状态，才是 composed `dst`

### 为什么 `y.dst` 不能直接拿来用

因为那样等于假设：

```text
y.dst 完全只由 y.src 决定，
而和“x 跑完后到底给了 y 什么具体绑定”无关
```

这个假设不成立。

更直白一点：

> `y.dst` 是在“旧起点”下算出来的结果  
??? 我懂了，也就是说 y.dst 本身并不完全可以只依赖 y.src 和指令流计算出来。 还有一些关键数据被模糊了因此才能让 x.dst 带入 y.src？ 所以需要重新跑一次? 似乎比我想的泛化性能更强一些 
> composed step 需要的是“新起点经过 x 再经过 y”后的结果  
> 两者不自动相同

## Q10. 是不是所有 read 都被统一当成控制依赖或者值依赖？

对应 [qa_answers.md:361](/Users/mineralsteins/Repos/antrust/qa_answers.md#L361)。

短答：

- **当前实现里没有把 read 明确区分成“控制依赖 read”或“值依赖 read”两类**
- **它统一采用的是：只要这一步读到了，就标成 resolved**

### 具体机制

看 [memo.rs:51](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/memo.rs#L51)：

```rust
pub fn resolve(&mut self, src: Source) -> (Word, Value) {
    self.mark_resolved(src);
    ...
}
```

也就是说：

```text
只要 resolve 过，这个 slot 就会被认为是“这一步观察过的”
```

然后在 [make_step](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L263) 里：

- resolved 的位置 -> concrete 前缀
- 未 resolved 的位置 -> hole

### 所以当前语义更像：

```text
read = observed dependency
```

它不再进一步区分：

- 这是为了选分支读的
- 还是为了算结果读的

这两类在当前实现里都会进 pattern。

### 为什么这通常还能工作

因为这是一种保守策略：

- 它可能多 pin 一些“其实只是值依赖”的内容
- 但不会因为漏 pin 某个真正读过的东西而乱跳

所以你可以把它理解成：

> 当前系统把所有 read 统一都当成“这一步语义上依赖过的观测”

而不是精细地区分控制依赖和数据依赖。

### 代价

代价就是：

```text
pattern 可能比理论上最小必要依赖更具体
```
??? 但是我觉得 compose 的时候重算 y.dst 可能弥补了这一点 ，而且似乎 y.src 也并没有包括所有的 read ， 而是把一些东西模糊成了hole  对吗

也就是说复用能力可能偏保守，但安全性更容易守住。

