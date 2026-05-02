# QA Answers

这个文件逐条回答 [qa.md](/Users/mineralsteins/Repos/antrust/qa.md) 里所有 `???`。

## Q1. `unify_vp` 为什么是一边具体 `Value`，一边模糊 `Pattern`？我记得 `unify` 好像是把两个具体值变成一个模糊模式

对应 [qa.md:79](/Users/mineralsteins/Repos/antrust/qa.md#L79)。

这里要区分三件不同的事：

### 1. `value_match_pattern`

这是最普通的“具体值是否匹配模式”。

- 具体实现在 [dependency.rs:99](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L99)
- 输入：`Value` + `Pattern`
- 输出：如果匹配成功，返回洞位绑定出来的 `Vec<Value>`

它做的是：

```text
拿当前具体状态，去试着命中某条已有的 step.src
```

### 2. `unify`

- 具体实现在 [dependency.rs:14](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L14)
- 输入：`Pattern` + `Pattern`
- 输出：一个更一般化、但仍然保留 concrete 前缀的 `Pattern`

它不是“两个具体 `Value` 变成一个模糊模式”，而是：

```text
把两个 pattern 对齐，求一个能同时覆盖它们的 pattern
```

这更像 pattern 层的合流，而不是 value 层的 anti-unification。

### 3. `unify_vp`

- 具体实现在 [dependency.rs:157](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L157)
- 输入：`Cek<Value>` + `Cek<Pattern>` + 一个 pattern-substitution 容器
- 输出：更新后的 substitution
??? vp 是什么意思

它的用途不是“从头求一个新 pattern”，而是：

```text
已知 x.dst 是具体值状态，y.src 是模式状态，
求一个 substitution，让 x.src 里的洞经过替换后，
能够支持 x 接上 y
```
??? 什么意思， 也就是说 dst 中可能会多出无用的value ? 这些无用的value 可能对应 src中不同的slot ，所以尝试匹配上这样就能证明这些value 确实是无关紧要了对吧。   还有 vp 是什么意思

在 `compose_step` 里，这一步就是：

- `x.dst` 是第一段执行结束后的具体状态
- `y.src` 是第二段执行开始时要求满足的模式
- `unify_vp` 找出“x.src 里的洞需要被补成什么 pattern”

对应调用点在 [dependency.rs:248](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L248)。

所以这里“一边具体值、一边模糊 pattern”是完全合理的，因为它解决的问题本来就是：

```text
具体终点状态，能否接上一个模式化的下一段起点
```

你记忆里的“两个具体值变成一个模糊模式”更接近另一类 anti-unification 问题，但当前这份代码主线里没有单独的 `Value × Value -> Pattern` 那种函数。

## Q2. 槽位 (`E0`, `E1`, `K`) 的语义一定 stable 吗？插入新变量、后缀变量会怎样？

对应 [qa.md:112](/Users/mineralsteins/Repos/antrust/qa.md#L112)。

短答：

- **对同一个已编译程序的一次运行模型来说，slot 语义是稳定的**
- **对修改过源码或改变了编译后环境布局的程序来说，不保证稳定**

### 为什么说“同一个已编译程序”里是稳定的

当前 runtime 里的引用不是地址，而是：

- `Source::E(i)`
- `Source::K`

定义在 [reference.rs:2](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/reference.rs#L2)。

它表示的是：

```text
环境第 i 个槽位
当前 continuation 槽位
```

这些槽位是由编译后的控制表和环境操作共同决定的，不是裸内存地址，所以对同一个程序的同一套后端布局来说是稳定的。

### 插入新变量把 `E0` 推成 `E1` 会怎样

如果你改了源码、重新编译，环境布局可能变化。那旧的 learned step 不应再认为和新程序兼容。

当前实现本来就隐含了这个假设：

```text
memo 只对同一编译产物下的状态空间有效
```

它没有做“跨版本环境重映射”。

### 新增一个 `E_postfix` 能不能无视

分两种情况：

1. **同一状态空间里，两边环境长度不一样**
   - 直接不能配对
   - 检查在 [state.rs:83](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/state.rs#L83)

   ```rust
   if s1.e.len() != s2.e.len() {
       return None;
   }
   ```

   所以“多了一个 postfix 环境槽位”不会被自动忽略。

2. **两边环境长度一样，但某个槽位没被这一步读**
   - 那个槽位可以被留成洞
   - 这才是当前系统真正会“无视”的方式

### 它是否假设“下标顺序就是时间顺序”

不是时间顺序。

更准确地说，它假设：

```text
下标顺序就是当前编译后环境布局中的槽位顺序
```

这是一种“语义位置”，不是“执行时间顺序”。

## Q3. `degree` 到底怎么定义？“按 degree 切”是什么意思？一个 `Cons` 算一个 degree 吗？

对应 [qa.md:160](/Users/mineralsteins/Repos/antrust/qa.md#L160)。

### 先给最直接定义

在当前实现里：

- `Int` 的 degree 是 `1`
- 构造子 tag 的 degree 由 `Words.set_constructor_degree` 决定

见 [words.rs:38](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/words.rs#L38)。

对于 `count_zero` 编译产物，最后会设置：

- `tag_cont_done = 1`
- `tag_Nil = 1`
- `tag_Cons = -1`
- `tag_cont_1 = -1`

见 [compile-memo.txt:30](/Users/mineralsteins/Repos/antrust/rust/goldens/cases/ListCountZero/compile-memo.txt#L30)。

### 直觉解释

degree 不是“字数”，也不是“节点个数”，而是：

```text
当前前缀到底凑出了多少个完整值
```

### 为什么 `Cons` 是 `-1`

因为单独看见 `Cons` 还不完整，它后面还欠两个孩子：

```text
Cons
  head
  tail
```

所以它先把“完整值余额”拉低，等后面的 payload 补回来。

### 举例

#### `Int(7)`

- degree = 1
- 它自己就是一个完整值

#### `Nil`

- 构造子 tag degree = 1
- 只有一个 tag 就已经是完整列表值

#### `Cons 0 Nil`

它编码成大致：

```text
Cons, 0, Nil
```

prefix degree 变化大概是：

```text
Cons  -> -1
0     ->  0
Nil   ->  1
```

最后到 `1`，表示：

```text
这整个前缀正好构成了 1 个完整值
```

#### `Cons 0 (Cons 0 Nil)`

大致是：

```text
Cons, 0, Cons, 0, Nil
```

prefix degree 变化是：

```text
-1, 0, -1, 0, 1
```

最终还是 `1`。这说明：

```text
整条链表虽然有两个 Cons，但整体只算 1 个完整值
```
??? 也就是说degree 能判断一个 表达式的完整性， degree=2 的时候只意味着有两个完整的表达式树，并且这两个表达式树没有共享节点，同时degree <1 的时候意味着这个表达式(或多个表达式）中的最后一个是残缺的

所以回答你的问题：

- **一个 `Cons` 本身不算一个完整 degree**
- **两个 `Cons` 形成的整条链表，整体算 1 个完整值**

### “按 degree 切”是什么意思

看 [value.rs:183](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/value.rs#L183) 的 `split_degree` 和 [value.rs:314](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/value.rs#L314) 的 `pop_n`。

“切 degree = 1” 的意思是：

```text
从前缀编码里切出恰好 1 个完整值
```

不是切 1 个 word。

所以对一个列表值来说，`pop_n(1)` 往往会把整棵列表值一起切出来。

## Q4. `compose_step` 里的试跑能 disable 吗？是不是只是 debug 用的？

对应 [qa.md:215](/Users/mineralsteins/Repos/antrust/qa.md#L215)。

短答：

- **当前实现里没有开关**
- **它不只是 debug，用它来真正构造 composed step 的 `dst`**

看 [dependency.rs:246](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L246) 后半段：

```rust
let mut dst = pattern_to_value(&src);
dst.sc = 0;
let dst = step_through(x, &dst);
assert!(can_step_through(y, &dst));
let dst = step_through(y, &dst);
assert_eq!(dst.sc, x.sc + y.sc);
```

这里做了两件事：

1. 检查 `x` 接完以后确实还能接 `y`
2. 直接通过“跑一遍 `x` 再跑一遍 `y`”把 composed `dst` 算出来
??? 为什么要算出来， 理论上 cek1 compose cek2 的时候 cek2.dst 不可以直接拿来做 composed_cek.dst 吗， 为什么还要模拟执行呢

所以它不是单纯：

```text
debug assert
```

而是：

```text
构造 composed step 语义的一部分
```

如果你想 disable，它不是简单删掉 assert 就行，而是必须另写一套“符号化地直接推导 `dst`”的算法。

在当前代码里，这一步不能直接看成可选。

## Q5. 它是在哪里为 pattern 添加控制流依赖的？

对应 [qa.md:267](/Users/mineralsteins/Repos/antrust/qa.md#L267)。

短答：

> **不是有个单独步骤叫“给 pattern 加控制流依赖”**  
> 而是：凡是控制流判断里真的读到的 slot，都会被 `resolve()` 标成 `resolved`，然后 `make_step()` 把这些位置 concrete 化。

### 第一步：控制流代码真的去读 slot

一旦代码调用：

```rust
world.resolve(Source::E(i))
world.resolve(Source::K)
```

对应位置就被记成 `resolved = true`。

见 [memo.rs:51](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/memo.rs#L51)：

```rust
pub fn resolve(&mut self, src: Source) -> (Word, Value) {
    self.mark_resolved(src);
    ...
}
```

### 第二步：`make_step()` 把 resolved 位置做成 concrete pattern

见 [dependency.rs:263](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L263)。

逻辑是：

- 这个位置没被读过：
  - 直接 `Hole`
- 这个位置被读过：
  - 把它看到的前缀做成 `Con(...)`
  - 剩下没看的部分留洞

### 为什么这等于“加了控制流依赖”

因为很多控制流判断本来就是通过 `resolve()` 发生的。

比如在 `count_zero` 里：

- 判断列表是 `Nil` 还是 `Cons`
  - 会读 `E0`
- 判断头元素是不是 `0`
  - 会读头元素对应的槽位
- 判断 continuation 是 `done` 还是 `cont_1`
  - 会读 `K`

这些一旦被读了，就会进 learned pattern。

所以更准确地说：

> pattern 不单独区分“控制流依赖”和“值依赖”  
> 它只记录“这一步真正观察到了什么”  
> 而控制流依赖恰好是这些观察里最关键的一类
??? 也就是说是对 read 操作统一认为都是 控制依赖或者值依赖

### 总结成一句话

控制流依赖是在：

1. **执行分支判断时，通过 `resolve()` 被观测到**
2. **随后在 `make_step()` 里被固化进 `src pattern`**

所以位置在：

- 观测： [memo.rs:51](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/memo.rs#L51)
- 固化： [dependency.rs:263](/Users/mineralsteins/Repos/antrust/rust/ant-runtime/src/dependency.rs#L263)

