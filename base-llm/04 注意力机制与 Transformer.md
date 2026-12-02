# 第 4 章：注意力机制与 Transformer

> **对应 base-llm**：`docs/chapter4/10_seq2seq.md`（354 行）、`11_attention.md`（360 行）、`12_transformer.md`（1005 行）
>
> **对应 Happy-LLM**：`第二章 补充资料：自注意力机制慢讲`、`第二章 补充资料：Transformer 数学推导与工程细节`、`第二章 补充资料：encode 与 decode`
>
> **一句话**：注意力解决的是**信息瓶颈**：解码器不再只靠一个固定向量，而是每一步都能回看整个输入。Transformer 把这件事做成矩阵运算，于是可以并行、可以堆深、可以 scale。

---

## 1. 从 Seq2Seq 的瓶颈说起

### 1.1 固定上下文向量

```text
编码器：x1..xT → h1..hT → C（最后一个状态）
解码器：C → y1..yS
```

**问题**：不管输入多长，都压成一个 $C$。

**账**：$C$ 是 $H$ 维，$H=512$、bf16，就是 1 KB。要用 1 KB 装下一段 1000 词的文章，信息必然丢。

### 1.2 注意力怎么破

解码器第 $t$ 步：

$$\alpha_{t,j}=\frac{\exp(e_{t,j})}{\sum_{k}\exp(e_{t,k})},\qquad
c_t=\sum_j\alpha_{t,j}h_j.$$

$c_t$ 是**每一步重新算的**上下文，不再是固定 $C$。

| 对比 | Seq2Seq | Attention |
| --- | --- | --- |
| 上下文 | 固定一个 | 每步一个 |
| 长句 | 丢信息 | 可选择关注 |
| 对齐 | 无 | 权重可视化 |
| 计算 | $O(T)$ | $O(T^2)$ |

**代价**：从线性变平方。这就是后来 FlashAttention 要解决的问题。

---

## 2. 缩放点积注意力

### 2.1 公式

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.$$

| 符号 | 形状 | 含义 |
| --- | --- | --- |
| $Q$ | $(T_q,d_k)$ | 查询 |
| $K$ | $(T_k,d_k)$ | 键 |
| $V$ | $(T_k,d_v)$ | 值 |
| $QK^\top$ | $(T_q,T_k)$ | 相似度分数 |
| softmax | $(T_q,T_k)$ | 权重，每行和为 1 |
| 输出 | $(T_q,d_v)$ | 加权和 |

### 2.2 为什么除以 $\sqrt{d_k}$

假设 $q,k$ 的每个分量独立、均值 0、方差 1，则：

$$\mathrm{Var}(q\cdot k)=\sum_{i=1}^{d_k}\mathrm{Var}(q_ik_i)=d_k.$$

点积的标准差是 $\sqrt{d_k}$。不缩放的话，$d_k=64$ 时分数幅度约 8 倍，softmax 会饱和：

- 最大项接近 1，其余接近 0；
- 梯度接近 0，学不动。

除以 $\sqrt{d_k}$ 后方差回到 1，softmax 工作在敏感区。

**手算**：$d_k=4$、$q\cdot k=8$。

| 缩放 | 分数 | softmax（假设只有两项 8 和 0） |
| --- | --- | --- |
| 不除 | 8 | $[0.9997,0.0003]$ |
| 除 2 | 4 | $[0.982,0.018]$ |
| 除 4 | 2 | $[0.881,0.119]$ |

**读法**：不缩放时几乎变成 argmax，梯度几乎没有。

### 2.3 一个完整手算

设 $T=3$、$d_k=2$：

$$Q=\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix},\quad
K=\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix}.$$

$$QK^\top=\begin{bmatrix}1&1&0\\0&0&1\\1&1&0\end{bmatrix}.$$

除以 $\sqrt2=1.414$：

$$\begin{bmatrix}0.707&0.707&0\\0&0&0.707\\0.707&0.707&0\end{bmatrix}.$$

对第一行 softmax：$[0.5,0.5,0]$。所以第一个 query 对前两个 key 各 50%。

---

## 3. QKV：一个检索类比

| 角色 | 类比 | 在注意力里 |
| --- | --- | --- |
| Query | 我要找什么 | 当前解码状态 |
| Key | 每条信息的标签 | 输入位置的表示 |
| Value | 标签对应的内容 | 同一位置的表示 |

**注意**：在自注意力里，Q、K、V 都来自同一个序列，只是经过三个不同的线性投影。

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V.$$

参数量：

$$3d^2+3d.$$

### 3.1 多头

$$h_i=\mathrm{Attention}(QW_Q^i,KW_K^i,VW_V^i),$$
$$\mathrm{MultiHead}=\mathrm{Concat}(h_1,\dots,h_H)W_O.$$

| 项 | 取值 |
| --- | --- |
| $d_{\text{model}}$ | 512 |
| 头数 $H$ | 8 |
| 每头 $d_k$ | 64 |
| 总计算量 | 与单头 $d=512$ 相同（近似） |

**参数量**：$4d^2+4d$（Q/K/V/O 四个投影）。

**为什么不是“增加角色”**：多头是**并行多个子空间**，不是让一个头做更复杂的计算。每个头仍然是标准 QKV。

---

## 4. 位置编码

### 4.1 正弦编码

$$PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad
PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right).$$

**性质**：$PE_{pos+k}$ 可以写成 $PE_{pos}$ 的线性变换，模型能学相对位置。

| 位置 | 维度 0 | 维度 1 |
| --- | --- | --- |
| 0 | $\sin0=0$ | $\cos0=1$ |
| 1 | $\sin1=0.841$ | $\cos1=0.540$ |
| 2 | $\sin2=0.909$ | $\cos2=-0.416$ |

### 4.2 绝对 vs 相对

| 类型 | 代表 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 绝对可学习 | BERT | 简单 | 不能外推 |
| 正弦固定 | 原版 Transformer | 可外推 | 表达弱 |
| 相对 | T5、DeBERTa | 长文本好 | 实现复杂 |
| 旋转 RoPE | LLaMA、Qwen | 相对 + 可外推 | 需要实现细节 |
| ALiBi | BLOOM | 简单、可外推 | 表达受限 |

**RoPE 的核心**：把 $q,k$ 按位置旋转，使点积只依赖相对位置。详见 `第五章 补充资料` §2.2。

---

## 5. 掩码：三种，别混

| 掩码 | 作用 | 形状 |
| --- | --- | --- |
| causal | 不能看未来 | $(T,T)$ 下三角 |
| padding | 忽略 pad | $(B,1,1,T)$ |
| 两者结合 | 解码器 + 变长 | 广播 |

### 5.1 causal 的实现

```python
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
scores = scores.masked_fill(~mask, float("-inf"))
```

### 5.2 一个真实的坑：整行被 mask 会 NaN

如果某个 query 位置全是 pad，它的整行分数都是 $-\infty$：

$$\mathrm{softmax}([-\infty,\dots,-\infty])=\frac{0}{0}=\mathrm{NaN}.$$

NaN 会通过 `NaN * 0 = NaN` 污染整个输出，即使 loss 忽略了 pad 位置，梯度也可能变 NaN。

**三种修法**：

1. 用 `-1e9` 而不是 `-inf`（不严格为 0，但数值稳定）；
2. softmax 后把 pad 行置 0；
3. 保证每个 query 至少有一个非 pad 位置（例如左 padding 时特殊处理）。

base-llm 的 `MultiHeadAttention` 用的是 `float('-inf')`，**变长 batch + 全 pad 行时会出现 NaN**。这是本章代码最值得修的一处。

### 5.3 mask 的语义

| 框架/写法 | `True` 表示 | 注意 |
| --- | --- | --- |
| PyTorch `masked_fill(mask==0, -inf)` | 1/True = 保留 | base-llm 用这种 |
| HF `attention_mask` | 1 = 保留 | 与上面一致 |
| 有些实现 | 1 = 屏蔽 | 必须看文档 |

**混用是经典 bug**：mask 反了，模型效果会“莫名其妙地差”，但不报错。

---

## 6. Transformer 整体结构

### 6.1 编码器一层

```text
x → LayerNorm → MultiHead → 残差 → LayerNorm → FFN → 残差
```

### 6.2 解码器一层

```text
x → LN → Masked MultiHead → 残差
  → LN → Cross Attention → 残差
  → LN → FFN → 残差
```

### 6.3 FFN

$$\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2.$$

| 项 | 取值 |
| --- | --- |
| 中间维度 | $4d$（原版） |
| 参数量 | $8d^2$ |
| 占比 | 约 2/3 的总参数 |

**为什么 FFN 这么大**：它是“逐位置的特征变换”，承担了大部分记忆容量。MoE 就是把这一层拆成多个专家（见第 6 章）。

### 6.4 参数量手算

$d=512$、$L=6$、词表 $V=30000$：

| 组件 | 每层 | 6 层 |
| --- | --- | --- |
| 注意力 | $4d^2=1.05$M | 6.3M |
| FFN | $8d^2=2.10$M | 12.6M |
| LN | 约 $4d$ | 可忽略 |
| Embedding | $Vd=15.4$M | 15.4M |
| **合计** | — | 约 34M |

**注意**：embedding 占比很大。小模型里它甚至是最大的一块。

---

## 7. KV cache

### 7.1 为什么需要

自回归生成第 $t$ 个 token 时，前 $t-1$ 个 token 的 K、V 不变，可以缓存。

| 方式 | 每步计算 | 总计算 |
| --- | --- | --- |
| 不缓存 | $O(t^2)$ | $O(T^3)$ |
| 缓存 | $O(t)$ | $O(T^2)$ |

### 7.2 显存账

$$M=2\cdot L\cdot T\cdot d\cdot b.$$

$L=32$、$T=2048$、$d=4096$、bf16：

$$2\times32\times2048\times4096\times2=1\ \text{GiB}.$$

**每 2048 token 约 1 GiB。** 32K 上下文就是 16 GiB。

### 7.3 GQA/MQA

| 方案 | KV 头数 | 显存 | 质量 |
| --- | --- | --- | --- |
| MHA | $H$ | 基准 | 最好 |
| GQA | $G<H$ | 降 $H/G$ 倍 | 接近 |
| MQA | 1 | 降 $H$ 倍 | 略降 |

LLaMA2 70B 用 GQA（8 组），把 KV cache 降了 8 倍。详见 `第五章 补充资料` §2.3。

---

## 8. 代码核对：base-llm 的实现

### 8.1 单头版本

```python
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_size)
```

**这里用 `hidden_size` 是对的**，因为单头时 $d_k=\text{hidden\_size}$。但如果把它复制到多头里，就会变成“除以 $\sqrt{d_{\text{model}}}$”，而正确是 $\sqrt{d_k}$。

### 8.2 多头版本

```python
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
```

**这个是对的。** 两个版本放在一起，容易复制错——这是本章最常见的 bug。

### 8.3 代码链接指向错误仓库

正文的完整代码链接指向 `FutureUnreal/base-nlp` 和 `datawhalechina/base-nlp`，而本仓库是 `base-llm`。点进去会 404 或跳到另一个项目。

### 8.4 形状表

| 步骤 | 形状 |
| --- | --- |
| 输入 | `(B,T,d)` |
| Q/K/V | `(B,T,d)` |
| 分头 | `(B,H,T,d/H)` |
| 分数 | `(B,H,T,T)` |
| 权重 | `(B,H,T,T)` |
| 上下文 | `(B,H,T,d/H)` |
| 合并 | `(B,T,d)` |

**自检**：如果你的实现里出现 `(B,T,H,d)` 直接做 matmul，形状一定错。

---

## 9. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| Seq2Seq、注意力动机、QKV 直觉 | base-llm ch4 §1–§4（本章 §1–§3） |
| 注意力的逐公式推导、方差证明 | `自注意力机制慢讲` §3–§5 |
| softmax Jacobian、置换等变、多头等价性 | `Transformer 数学推导` §2–§3 |
| 正弦编码旋转证明、RoPE/ALiBi | `Transformer 数学推导` §4 |
| LayerNorm/RMSNorm、Pre/Post-LN | `Transformer 数学推导` §5–§6 |
| KV cache、prefill/decode、高效注意力 | `Transformer 数学推导` §7–§8 |
| 代码逐条对照与 bug | `Transformer 数学推导` §9 |

**建议**：base-llm 这章适合**第一遍建立形状感**；推导和工程细节回 Happy-LLM。两边都看会重复，选一边精读即可。

---

## 10. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C4-1 | ch4-12 L573 | `masked_fill(mask==0, -inf)` | 全 pad 行 softmax 变 NaN | 用 `-1e9` 或后置零 |
| C4-2 | ch4-12 L154 | “缩放防止梯度消失” | 更准确是防止 softmax 饱和 | 改表述 |
| C4-3 | ch4-12 L133 | 单头用 `hidden_size` 缩放 | 复制到多头会错 | 强调用 `head_dim` |
| C4-4 | ch4-12 L133/L644 | 代码链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |
| C4-5 | ch4-12 L323 | 位置编码只讲绝对 | 未提 RoPE 的实现细节 | 指到 Happy-LLM §4 |
| C4-6 | ch4-12 L368 | “KV cache 把 $O(T^2)$ 降到 $O(T)$” | 指每步；总生成仍是 $O(T^2)$ | 补“每步/总量”区分 |
| C4-7 | ch4-10 L328 | Seq2Seq 应用列表很长 | 未提“信息瓶颈”与注意力的因果 | 已在 §1 补 |

---

## 11. 自测

**1. 注意力解决了 Seq2Seq 的什么问题？**

固定上下文向量的信息瓶颈；解码器每步可以回看整个输入。

**2. 为什么要除以 $\sqrt{d_k}$？**

点积方差是 $d_k$，不缩放会让 softmax 饱和、梯度消失。

**3. 多头注意力的参数量？**

$4d^2+4d$（Q/K/V/O 四个投影）。

**4. 多头和“增加角色”的区别？**

多头是并行多个子空间，每个头仍是标准 QKV；不是让单头更复杂。

**5. causal mask 和 padding mask 的区别？**

causal 防看未来；padding 忽略 pad。解码器要同时用。

**6. 全 pad 行为什么会 NaN？**

整行 $-\infty$，softmax 分母为 0。

**7. KV cache 省了什么？**

不重算历史 K/V，每步从 $O(t^2)$ 降到 $O(t)$。

**8. 7B、2048 token 的 KV cache 多大？**

$2\times32\times2048\times4096\times2\approx1$ GiB。

**9. FFN 为什么占参数大头？**

中间维度 $4d$，参数量 $8d^2$，约占 2/3。

**10. 为什么 RoPE 能表达相对位置？**

旋转后的点积只依赖角度差，即相对位置。

---

## 12. 四视角补遗：数学、工程、代码、历史

> Transformer 的每个设计都有一个“不算就会错”的理由。这一节只讲这些理由。

### 12.1 数学：为什么除 $\sqrt{d_k}$

设 $q,k$ 各维独立、均值 0、方差 1，则点积

$$\mathrm{Var}\!\left(\sum_{i=1}^{d_k}q_ik_i\right)=d_k.$$

不缩放时，$d_k=64$ 的点积标准差是 8，softmax 输入跨度过大，输出接近 one-hot，梯度趋近 0。除以 $\sqrt{d_k}$ 把方差拉回 1：

$$\mathrm{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right)=1.$$

**多头参数量**（$d$ 维、$h$ 头、每头 $d/h$）：

$$W_Q,W_K,W_V,W_O\in\mathbb{R}^{d\times d}\quad\Longrightarrow\quad4d^2.$$

所以多头不是“参数变多”，而是**同一份预算切成 $h$ 个子空间**。

**复杂度**：$O(T^2d)$。$T$ 翻倍，注意力矩阵翻 4 倍。

### 12.2 工程：prefill 与 decode 是两种负载

| 阶段 | 瓶颈 | 优化 |
| --- | --- | --- |
| prefill | 算力（大矩阵乘） | FlashAttention、并行 |
| decode | 带宽（读权重 + KV） | 量化、KV cache、batch |

**KV cache 的字节账**：

$$2\times L\times T\times d_{\text{kv}}\times b.$$

32 层、4096 维、bf16、4K 上下文，单请求约 2 GB。这就是长上下文贵的根源，也是 GQA/MQA 的动机。

**mask 的三种**：padding mask（挡 pad）、causal mask（挡未来）、两者叠加。**一行全是 pad 时 softmax 的输入全是 $-\infty$，结果是 NaN**；要先判断有效长度。

### 12.3 代码：直接调官方算子

```python
import torch.nn.functional as F

out = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=True,      # 解码时
)
```

自己实现时三个常见错误：mask 用 `0/1` 而不是 `0/-inf`；缩放写成 $\sqrt{d}$ 而不是 $\sqrt{d_k}$；`is_causal=True` 时又手动传了一遍 causal mask（重复遮挡）。

### 12.4 历史：注意力的三次形态

| 年份 | 工作 | 形态 |
| --- | --- | --- |
| 2014 | Bahdanau 注意力 | 加性，RNN 编解码之间 |
| 2015 | Luong 注意力 | 乘性，更省 |
| 2017 | Transformer | 自注意力 + 多头 + 位置编码 |
| 2018 | BERT | 双向编码器 |
| 2020 | GPT-3 | 解码器 + scaling |
| 2021 | RoPE | 旋转位置编码 |
| 2022 | FlashAttention | IO 感知的精确注意力 |

**读法**：注意力先解决“信息瓶颈”，再解决“并行”，最后解决“显存 IO”。三次都不是换目标，而是换实现。

---

## 13. 速查表

| 量 | 公式 | 备注 |
| --- | --- | --- |
| 注意力 | $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$ | 缩放按 $d_k$ |
| 点积方差 | $d_k$ | 缩放依据 |
| 多头参数 | $4d^2$ | 四个投影 |
| FFN 参数 | $8d^2$ | 中间 $4d$ |
| 位置编码 | $\sin/\cos$ | 可外推 |
| causal mask | 下三角 | 防看未来 |
| padding mask | 按长度 | 防 pad |
| KV cache | $2LTdb$ | 2048 token ≈ 1 GiB |
| GQA | KV 头 $G<H$ | 省 $H/G$ 倍 |

---

## 14. 参考

1. base-llm ch4：`D:\code\base-llm\docs\chapter4`
2. Bahdanau, D. et al. Neural Machine Translation by Jointly Learning to Align and Translate. 2014. <https://arxiv.org/abs/1409.0473>
3. Vaswani, A. et al. Attention Is All You Need. 2017. <https://arxiv.org/abs/1706.03762>
4. Su, J. et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021. <https://arxiv.org/abs/2104.09864>
5. Dao, T. et al. FlashAttention. 2022. <https://arxiv.org/abs/2205.14135>
