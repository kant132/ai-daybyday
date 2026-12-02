# 第二章补充资料：Transformer 的数学推导与工程细节

> **这份资料是什么？**
>
> 第二章正文把 Transformer 的每个组件都讲到了，代码也能跑通。但正文为了可读性，省略了不少“为什么这样设计”的推导，例如：
>
> - 为什么注意力要除以 $\sqrt{d_k}$，不除会怎样？
> - 为什么自注意力本身不知道词序？位置编码为什么能表示相对位置？
> - LayerNorm 的梯度长什么样？为什么 LLM 普遍用 Pre-Norm？
> - 多头注意力的“拼接再投影”为什么等价于“多组独立投影”？
> - 残差连接为什么能缓解深层网络的退化？
> - 训练时的 warmup、label smoothing、teacher forcing 分别在解决什么问题？
>
> 这份补充资料按“背景 → 公式 → 推导 → 代码 → 工程细节”的顺序，把这些问题逐个补全。它和正文的代码（`chapter2/code/transformer.py`）一一对应。

---

## 0. 知识地图与符号约定

### 0.1 本章的知识链路

```mermaid
graph TD
    A[RNN/Seq2Seq 的瓶颈] --> B[注意力机制]
    B --> C[自注意力]
    C --> D[掩码自注意力]
    C --> E[多头注意力]
    E --> F[Encoder]
    E --> G[Decoder]
    F --> H[Encoder-Decoder]
    G --> H
    H --> I[Embedding + 位置编码]
    I --> J[完整 Transformer]
    J --> K[训练与解码]
```

### 0.2 符号约定

| 符号 | 含义 | 典型形状 |
| --- | --- | --- |
| $B$ | batch size | 标量 |
| $T$ / $n$ | 序列长度 | 标量 |
| $d$ / $d_{\text{model}}$ | 模型隐藏维度 | 标量 |
| $h$ | 注意力头数 | 标量 |
| $d_k=d_v=d/h$ | 每个头的维度 | 标量 |
| $X$ | 输入表示 | $B\times T\times d$ |
| $Q,K,V$ | 查询/键/值 | $B\times h\times T\times d_k$ |
| $A$ | 注意力权重 | $B\times h\times T\times T$ |
| $W_Q,W_K,W_V$ | 投影矩阵 | $d\times d$ |
| $W_O$ | 输出投影 | $d\times d$ |
| $W_1,W_2$ | FFN 权重 | $d\times d_{ff}$、$d_{ff}\times d$ |

> 正文代码里用的是 `n_embd`、`dim`、`n_heads`、`head_dim`，本资料用数学符号 $d,h,d_k$ 对应，读代码时注意映射。

### 0.3 一句话概括 Transformer

$$
X
\;\xrightarrow{\text{Embedding+PE}}\;
X_0
\;\xrightarrow{\times N}\;
\begin{cases}
\text{Encoder: } \mathrm{LN}\to\mathrm{SelfAttn}\to\text{Residual}\to\mathrm{LN}\to\mathrm{FFN}\to\text{Residual}\\
\text{Decoder: } \mathrm{LN}\to\mathrm{MaskedSelfAttn}\to\text{Residual}\to\mathrm{LN}\to\mathrm{CrossAttn}\to\text{Residual}\to\mathrm{LN}\to\mathrm{FFN}\to\text{Residual}
\end{cases}
\;\xrightarrow{\mathrm{LN}\to\mathrm{Linear}\to\mathrm{Softmax}}\;
P(y\mid x).
$$

---

## 1. 背景：为什么需要 Transformer

> 📖 **本节是压缩版。** RNN 的前向、BPTT 完整推导、LSTM 四个门的逐个解释、GRU、双向/深层 RNN、Seq2Seq 的 teacher forcing 与束搜索，都在配套的 [第二章前置：RNN 与 LSTM 慢讲](./第二章%20前置：RNN%20与%20LSTM%20慢讲.md) 里展开。没学过循环网络的话，建议先读那一份。

### 1.1 RNN 的数学与梯度问题

最简单的 RNN：

$$
h_t=\tanh(W_hh_{t-1}+W_xx_t+b),
$$

其中 $h_t\in\mathbb R^{d}$，$W_h\in\mathbb R^{d\times d}$。

**BPTT（时间反向传播）。** 损失对早期隐藏状态的梯度需要沿时间链式相乘：

$$
\frac{\partial h_T}{\partial h_1}
=\prod_{t=2}^{T}\frac{\partial h_t}{\partial h_{t-1}}
=\prod_{t=2}^{T}\mathrm{diag}\big(1-\tanh^2(z_t)\big)W_h,
$$

其中 $z_t=W_hh_{t-1}+W_xx_t+b$。

**问题**：

- $\tanh'(z)\in(0,1]$，每经过一层都会缩小梯度；
- 若 $W_h$ 的谱范数 $\Vert W_h\Vert_2<1$，乘积必然指数衰减 → **梯度消失**；
- 若 $\Vert W_h\Vert_2>1$ 且 tanh 未饱和到抵消增长，乘积可能指数爆炸 → **梯度爆炸**。

这里的“指数”不是形容词：若每步因子上界为 $\rho$，则 $t-k$ 步后是 $\rho^{t-k}$。$\rho=0.9$ 时 50 步只剩约 $0.5\%$，$\rho=0.5$ 时只剩 $8.9\times10^{-16}$，已经低于 fp32 精度。完整推导、范数上界和数字表见前置 §4。

因此，RNN 很难学习超过几十步的依赖。梯度爆炸可以用**梯度裁剪**缓解：

$$
g\leftarrow g\cdot\min\Big(1,\frac{c}{\Vert g\Vert}\Big),
$$

但梯度消失只能靠门控结构（LSTM/GRU）或残差连接缓解。

### 1.2 LSTM 的缓解与遗留问题

LSTM 引入门控：

$$
i_t=\sigma(W_ix_t+U_ih_{t-1}+b_i),
$$

$$
f_t=\sigma(W_fx_t+U_fh_{t-1}+b_f),
$$

$$
o_t=\sigma(W_ox_t+U_oh_{t-1}+b_o),
$$

$$
\tilde c_t=\tanh(W_cx_t+U_ch_{t-1}+b_c),
$$

$$
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,
\qquad
h_t=o_t\odot\tanh(c_t).
$$

**为什么能缓解梯度消失？** 细胞状态的梯度：

$$
\frac{\partial c_t}{\partial c_{t-1}}=f_t.
$$

如果遗忘门 $f_t\approx1$，梯度可以沿细胞状态几乎无衰减地传回去。这比 RNN 的连乘 $W_h$ 稳定得多。原因是对 $c$ 的直接路径每步只乘逐元素的 $f_t$，没有 $W_h$ 的矩阵混合，也没有 tanh 导数；完整推导见前置 §5.5。

**但 LSTM 仍然是串行的**：$h_t$ 依赖 $h_{t-1}$，无法在时间维度并行。序列越长，训练越慢，且长距离依赖仍然不完美。

### 1.3 Seq2Seq 的信息瓶颈

Seq2Seq 把输入序列编码成一个固定长度的向量 $c$，再解码：

$$
c=\mathrm{Encoder}(x_1,\dots,x_T),
$$

$$
P(y_1,\dots,y_{T'}\mid x)=\prod_{t=1}^{T'}P(y_t\mid y_{<t},c).
$$

**瓶颈**：无论输入多长，$c$ 的维度固定。长句子的信息会被压缩丢失，翻译质量随句子长度下降。机制是多个位置的信息写进同一组坐标，产生叠加干扰，而且所有解码步的梯度都要穿过同一个 $c$；展开见前置 §7.5。

**Attention 的动机**：不要把所有信息压进一个 $c$，而是让解码器在每一步**动态地**从编码器的所有隐藏状态中“取用”相关信息。这就是注意力。

### 1.4 注意力机制的起源：Bahdanau 与 Luong

**Bahdanau（加性注意力，2014）**：

$$
e_{tj}=v^\top\tanh(W_ss_{t-1}+W_hh_j),
$$

$$
\alpha_{tj}=\frac{\exp(e_{tj})}{\sum_{k=1}^{T}\exp(e_{tk})},
$$

$$
c_t=\sum_{j=1}^{T}\alpha_{tj}h_j.
$$

其中 $s_{t-1}$ 是解码器上一步状态，$h_j$ 是编码器第 $j$ 个位置的隐藏状态。$\alpha_{tj}$ 就是“解码第 $t$ 步时，应该关注输入第 $j$ 个位置多少”。

**Luong（乘性注意力，2015）** 提供了几种更简单的打分方式：

$$
e_{tj}=
\begin{cases}
s_t^\top h_j, & \text{dot},\\
s_t^\top W_a h_j, & \text{general},\\
v_a^\top\tanh\big(W_a[s_t;h_j]\big), & \text{concat}.
\end{cases}
$$

**对比**：

| 方式 | 公式 | 复杂度 | 特点 |
| --- | --- | --- | --- |
| 加性（Bahdanau） | $v^\top\tanh(W_ss+W_hh)$ | $O(d^2)$ | 表达力强，适合不同维度 |
| 点积（Luong dot） | $s^\top h$ | $O(d)$ | 最快，要求维度相同 |
| 一般（Luong general） | $s^\top W_ah$ | $O(d^2)$ | 折中 |
| 缩放点积（Transformer） | $q^\top k/\sqrt{d_k}$ | $O(d)$ | 快且稳定 |

Transformer 选择了**缩放点积**，因为它在 GPU 上可以用矩阵乘法高效实现。

### 1.5 Transformer 的贡献

《Attention Is All You Need》的核心主张：

1. **完全抛弃循环和卷积**，只保留注意力 + 前馈网络；
2. **任意两个位置之间的路径长度为 $O(1)$**，而 RNN 是 $O(T)$；
3. **序列维度可以并行**，训练效率大幅提升；
4. **多头机制**让模型同时关注不同的关系子空间。

逐条说理由：第 2 条是因为自注意力里 $y_i$ 直接由所有 $x_j$ 加权得到，$i$ 和 $j$ 之间只隔一次加权求和；RNN 里 $h_i$ 到 $h_j$ 要走过 $|i-j|$ 个循环步。第 3 条是因为没有 $h_t\leftarrow h_{t-1}$ 的依赖，$T$ 个位置可以同时算 $QK^\top$。第 4 条是因为一组注意力权重只能表达一种“看哪里”的模式，多组并行可以同时捕捉语法、指代、位置等不同关系。

代价是注意力对序列长度的复杂度是 $O(T^2)$，这也是后来长上下文研究的核心问题。

---

## 2. 注意力机制的严格推导

### 2.1 从加权平均到注意力

先看一个更一般的概念：**Nadaraya–Watson 核回归**。给定查询 $x$ 和一组键值对 $(x_i,y_i)$，输出

$$
\hat y(x)=\sum_{i=1}^{n}
\frac{K(x,x_i)}{\sum_{j=1}^{n}K(x,x_j)}y_i,
$$

其中 $K$ 是核函数。它本质上是“按相似度加权平均”。

注意力就是取

$$
K(q,k)=\exp\Big(\frac{q^\top k}{\sqrt{d_k}}\Big),
$$

于是权重

$$
\alpha_i=\frac{\exp(q^\top k_i/\sqrt{d_k})}
{\sum_j\exp(q^\top k_j/\sqrt{d_k})},
\qquad
\hat y=\sum_i\alpha_iv_i.
$$

**结论**：注意力 = 用 softmax 归一化的相似度做加权平均。它不是玄学，而是一个可微的核平滑器。

### 2.2 Q、K、V 的线性投影

在自注意力中，输入 $X\in\mathbb R^{T\times d}$ 通过三个可学习矩阵投影：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V,
$$

其中 $W_Q,W_K,W_V\in\mathbb R^{d\times d}$。

**为什么需要三个不同的投影？**

- $Q$ 表示“我在找什么”；
- $K$ 表示“我有什么标签/特征”；
- $V$ 表示“我实际携带的内容”。

如果直接用 $X$ 做点积，模型只能学习一种相似度；分开投影后，模型可以在不同的子空间里分别学习“匹配”和“内容”，表达力更强。

### 2.3 相似度、softmax 与温度

打分矩阵：

$$
S=\frac{QK^\top}{\sqrt{d_k}}\in\mathbb R^{T\times T},
\qquad
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}.
$$

注意力权重：

$$
A=\operatorname{softmax}(S),
\qquad
A_{ij}=\frac{\exp(S_{ij})}{\sum_{l=1}^{T}\exp(S_{il})}.
$$

注意 softmax 是**按行**做的：每个 query 对所有 key 的权重之和为 1。

输出：

$$
O=AV\in\mathbb R^{T\times d_v}.
$$

**温度（temperature）**：把 $S$ 除以 $T$ 再 softmax，可以控制分布的锐利程度：

$$
A_{ij}=\frac{\exp(S_{ij}/\tau)}{\sum_l\exp(S_{il}/\tau)}.
$$

- $\tau<1$：分布更尖锐，接近 argmax；
- $\tau>1$：分布更平滑，接近均匀。

标准注意力取 $\tau=\sqrt{d_k}$，这是一个“固定温度”。

### 2.4 为什么除以 $\sqrt{d_k}$：方差推导

这是 Transformer 最常被问到的细节之一。我们做一个概率假设：

> 设 $q_i,k_i$ 独立同分布，均值 0，方差 $\sigma^2$。

则点积

$$
q^\top k=\sum_{i=1}^{d_k}q_ik_i.
$$

**均值**：

$$
\mathbb E[q^\top k]=\sum_{i=1}^{d_k}\mathbb E[q_i]\mathbb E[k_i]=0.
$$

**方差**：由于各维独立，

$$
\operatorname{Var}(q^\top k)
=\sum_{i=1}^{d_k}\operatorname{Var}(q_ik_i).
$$

而

$$
\operatorname{Var}(q_ik_i)
=\mathbb E[q_i^2k_i^2]-\big(\mathbb E[q_ik_i]\big)^2
=\mathbb E[q_i^2]\mathbb E[k_i^2]
=\sigma^2\cdot\sigma^2
=\sigma^4.
$$

所以

$$
\boxed{\operatorname{Var}(q^\top k)=d_k\sigma^4}
\qquad\Longrightarrow\qquad
\text{std}=\sigma^2\sqrt{d_k}.
$$

**结论**：点积的尺度随 $\sqrt{d_k}$ 增长。$d_k$ 越大，logits 的绝对值越大，softmax 越容易饱和（接近 one-hot），梯度越小。

除以 $\sqrt{d_k}$ 后：

$$
\operatorname{Var}\Big(\frac{q^\top k}{\sqrt{d_k}}\Big)
=\frac{d_k\sigma^4}{d_k}=\sigma^4,
$$

标准差变为 $\sigma^2$，与 $d_k$ 无关。

> **数值例子**：若 $\sigma=1$，$d_k=64$，则点积的标准差约为 8；softmax 的 logits 很容易落在 $\pm20$ 以外，权重几乎变成 one-hot。除以 8 后，标准差回到 1，softmax 处于“既不饱和也不均匀”的合理区间。

**注意**：这个推导假设了零均值、独立。真实模型中 $q,k$ 不一定严格满足，但作为设计动机足够。实践中也有用 LayerNorm 或 QK-norm 来进一步稳定。

### 2.5 Softmax 的 Jacobian 与饱和

设 $p=\operatorname{softmax}(z)$，即

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

对 $z_j$ 求导：

$$
\frac{\partial p_i}{\partial z_j}
=p_i(\delta_{ij}-p_j),
$$

其中 $\delta_{ij}$ 是 Kronecker delta。写成矩阵：

$$
J=\operatorname{diag}(p)-pp^\top.
$$

**性质**：

- 每行之和为 0：$\sum_j J_{ij}=p_i-p_i\sum_jp_j=0$；
- $J$ 是对称半正定的（在 $\mathbf 1^\top$ 方向上的特征值为 0）；
- 当 $p$ 接近 one-hot 时，$J\approx0$，梯度消失。

**对损失的梯度**：若 $g=\partial L/\partial p$，则

$$
\frac{\partial L}{\partial z}
=J^\top g
=p\odot\big(g-(p^\top g)\mathbf 1\big).
$$

**直觉**：softmax 的梯度会被 $p_i$ 缩放。如果某个位置的概率已经接近 1，它对 logits 的梯度就接近 0，模型很难纠正。缩放点积正是为了避免过早进入这种饱和区。

### 2.6 矩阵形式、复杂度与显存

设 $Q\in\mathbb R^{n\times d_k}$，$K\in\mathbb R^{m\times d_k}$，$V\in\mathbb R^{m\times d_v}$。

| 步骤 | 运算 | 形状 | FLOPs（乘加） |
| --- | --- | --- | --- |
| 打分 | $QK^\top$ | $n\times m$ | $2nmd_k$ |
| 缩放 | $/\sqrt{d_k}$ | $n\times m$ | $O(nm)$ |
| Softmax | 按行 | $n\times m$ | $O(nm)$ |
| 加权 | $AV$ | $n\times d_v$ | $2nmd_v$ |
| 投影 | $QW_Q$ 等 | $n\times d$ | $8nd^2$（Q/K/V/O 合计） |

自注意力（$n=m=T$）的总计算量约为

$$
O(T^2d+Td^2).
$$

- 短序列：$Td^2$ 项（线性投影）主导；
- 长序列：$T^2d$ 项（打分/加权）主导，呈二次增长。

**显存**：注意力矩阵 $A$ 的大小是 $B\times h\times T\times T$。当 $B=8,h=32,T=8192$ 时，单是 $A$ 就有 $8\times32\times8192^2\approx1.7\times10^{10}$ 个元素，fp16 下约 34 GB。这就是长上下文的核心瓶颈，也是 FlashAttention 等工作要解决的问题（见 §11.7）。

### 2.7 注意力是“软”检索

把注意力类比成字典查询：

- **硬检索**：给定 query，精确匹配一个 key，返回对应 value；
- **软检索**：给定 query，计算与所有 key 的相似度，按相似度加权返回所有 value。

硬检索不可微，无法端到端训练；软检索可微，可以用反向传播学习 $W_Q,W_K,W_V$。这就是注意力能取代“对齐模型”成为神经网络组件的原因。

### 2.8 高效注意力：长上下文的三条路线

标准注意力的 $O(T^2)$ 复杂度是长上下文的核心瓶颈。常见改进可以分成三类。

**（1）稀疏注意力（sparse attention）**

只计算部分位置对之间的注意力：

- **滑动窗口**：每个 token 只关注前后 $w$ 个 token，复杂度 $O(Tw)$；
- **Longformer**：滑动窗口 + 少量全局 token；
- **BigBird**：滑动窗口 + 随机连接 + 全局 token，理论上可逼近全注意力。

优点：实现相对简单，保留局部性；缺点：可能丢失远距离的精确依赖。

**（2）线性注意力（linear attention）**

把 softmax 里的指数核替换为可分解的核：

$$
\mathrm{Attn}(q_i)=\frac{\sum_j\phi(q_i)^\top\phi(k_j)v_j}
{\sum_j\phi(q_i)^\top\phi(k_j)}
=\frac{\phi(q_i)^\top\sum_j\phi(k_j)v_j^\top}
{\phi(q_i)^\top\sum_j\phi(k_j)}.
$$

先计算 $\sum_j\phi(k_j)v_j^\top$ 和 $\sum_j\phi(k_j)$，再与每个 query 相乘，复杂度从 $O(T^2d)$ 降到 $O(Td^2)$。

代表工作：Performer、Linear Transformer、Linformer（低秩近似）。缺点是核近似可能损失表达力，实际效果不一定比全注意力好。

**（3）IO 感知的精确注意力**

- **FlashAttention**（Dao et al., 2022）：不改变数学结果，通过分块（tiling）和重计算（recomputation）减少 GPU 显存读写，把显存从 $O(T^2)$ 降到 $O(T)$，速度也更快；
- **PagedAttention**（vLLM）：把 KV cache 分页管理，减少显存碎片，提高吞吐。

**对比**：

| 方法 | 复杂度 | 是否精确 | 特点 |
| --- | --- | --- | --- |
| 全注意力 | $O(T^2d)$ | 是 | 质量最好，长序列贵 |
| 滑动窗口 | $O(Twd)$ | 否 | 局部性强，适合长文档 |
| 稀疏/全局 | $O(T\sqrt{T}d)$ 左右 | 否 | 需要设计连接模式 |
| 线性注意力 | $O(Td^2)$ | 否 | 理论快，质量有损 |
| FlashAttention | $O(T^2d)$ 计算，$O(T)$ 显存 | 是 | 工程优化，不改数学 |

> **现状**：大多数主流 LLM 仍然使用**全注意力 + FlashAttention + GQA + RoPE**，再配合位置插值/YaRN 做长上下文。稀疏/线性注意力是重要的研究路线，但还没有完全取代全注意力。

---

## 3. 自注意力

### 3.1 定义

自注意力（self-attention）是 $Q,K,V$ 都来自同一个输入 $X$ 的注意力：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V,
$$

$$
\operatorname{SelfAttn}(X)
=\operatorname{softmax}\Big(\frac{XW_QW_K^\top X^\top}{\sqrt{d_k}}\Big)XW_V.
$$

它计算的是**同一个序列内部**每个位置对其他位置的依赖关系。

> 正文代码里 `attention(x, x, x)` 是在投影之前的简化写法；在 `MultiHeadAttention` 中，`forward(q,k,v)` 会分别做 `wq/wk/wv` 投影，所以自注意力传入的 `q=k=v=x` 仍然会得到三组不同的 $Q,K,V$。

### 3.2 置换等变性：自注意力为什么不知道词序

设 $P\in\{0,1\}^{T\times T}$ 是置换矩阵（每行每列恰好一个 1）。把输入的行顺序打乱：

$$
X'=PX.
$$

则

$$
Q'=PXW_Q=PQ,\quad K'=PK,\quad V'=PV.
$$

打分矩阵：

$$
S'=Q'K'^\top/\sqrt{d_k}
=PQK^\top P^\top/\sqrt{d_k}
=PSP^\top.
$$

按行 softmax 与置换可交换：

$$
\operatorname{softmax}(PSP^\top)=P\operatorname{softmax}(S)P^\top.
$$

因此

$$
A'V'=PAP^\top PV=PAV.
$$

**结论**：

$$
\operatorname{SelfAttn}(PX)=P\operatorname{SelfAttn}(X).
$$

即：输入怎么排，输出就怎么排；自注意力对顺序**完全等价**，它把输入看成**集合**而不是序列。

> 想跟着数字把这一步算一遍（含"我 爱 你"与"你 爱 我"的完整矩阵），见《第二章 补充资料：自注意力机制慢讲》§3.8。

### 3.3 为什么必须加位置编码

由 3.2 可知，`我喜欢你` 和 `你喜欢我` 在纯自注意力眼中是同一个多重集，输出只是顺序不同，模型无法区分语义。因此必须在输入中加入**位置信息**：

$$
X_0=\operatorname{Embedding}(x)+\operatorname{PositionEncoding}.
$$

这就是 §5 要详细讨论的位置编码。

### 3.4 自注意力的表达力

单层自注意力能实现一些有趣的操作：

- **平均池化**：让所有 query 对所有 key 的权重相同，输出就是 value 的平均；
- **复制**：让 $W_Q,W_K$ 学成近似单位矩阵，注意力接近对角，输出近似复制输入；
- **前一个 token**：让 $q_t$ 与 $k_{t-1}$ 的点积最大，实现“看前一个词”；
- **归纳头（induction head）**：两层注意力组合，可以实现“如果前面出现过 A B，那么看到 A 就预测 B”的上下文学习模式。

但单层自注意力是**线性加权 + softmax**，表达力有限；真正的前馈非线性来自 FFN 和多层堆叠。

---

## 4. 多头注意力

### 4.1 公式

$$
\mathrm{MultiHead}(Q,K,V)
=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W_O,
$$

$$
\mathrm{head}_i
=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V),
$$

其中

$$
W_i^Q,W_i^K\in\mathbb R^{d\times d_k},
\qquad
W_i^V\in\mathbb R^{d\times d_v},
\qquad
W_O\in\mathbb R^{hd_v\times d}.
$$

通常取 $d_k=d_v=d/h$，于是 $hd_v=d$。

### 4.2 参数量

四个投影矩阵：

$$
\underbrace{3d\cdot hd_k}_{Q,K,V}
+\underbrace{hd_v\cdot d}_{O}
=4d^2
\quad(\text{with }hd_k=hd_v=d).
$$

也就是说，**多头的总参数量与单头（$d_k=d$）相同**。多头不是“增加参数”，而是“把同样的参数分成 $h$ 个子空间”。

### 4.3 “拼接再投影”为什么等价于“多组独立投影”

设

$$
W_Q=
\begin{bmatrix}
W_1^Q\\ \vdots\\ W_h^Q
\end{bmatrix}
\in\mathbb R^{d\times hd_k}.
$$

则

$$
XW_Q
=X\begin{bmatrix}W_1^Q\\ \vdots\\ W_h^Q\end{bmatrix}
=\begin{bmatrix}XW_1^Q\\ \vdots\\ XW_h^Q\end{bmatrix}.
$$

按列切分就得到每个头的 $Q_i=XW_i^Q$。对 $K,V$ 同理。因此，**先做一个大的线性层再切分**，与**每个头各做一个小的线性层**在数学上完全等价，但前者可以用一次矩阵乘法完成，GPU 效率更高。

这正是正文代码中 `wq = nn.Linear(n_embd, n_heads * head_dim)` 再 `view + transpose` 的原因。

**形状变换**：

```text
X:      (B, T, d)
XW_Q:   (B, T, h*d_k)
view:   (B, T, h, d_k)
transpose(1,2): (B, h, T, d_k)
```

### 4.4 多头的意义

- **不同的关系子空间**：一个头可能关注语法依存，另一个关注指代，另一个关注位置；
- ** ensemble 效应**：多个头的平均/拼接降低了单头噪声；
- **表达力**：每个头有独立的 $W_i^Q,W_i^K,W_i^V$，可以学习不同的相似度度量。

**头是冗余的吗？** 研究表明不少头可以被剪枝而不明显掉点（Michel et al., 2019），但也有一些“关键头”承担重要功能。多头并不是越多越好，头数是一个需要调的超参数。

### 4.5 MQA 与 GQA：为推理省显存

标准多头（MHA）每个头都有独立的 $K,V$。推理时 KV cache 的大小与头数成正比。

- **MQA（Multi-Query Attention）**：所有头共享同一组 $K,V$，只有 $Q$ 分头。KV cache 缩小 $h$ 倍，但质量可能下降。
- **GQA（Grouped-Query Attention）**：把 $h$ 个头分成 $g$ 组，每组共享一组 $K,V$。$g=h$ 退化为 MHA，$g=1$ 退化为 MQA。LLaMA-2/3 等模型常用 GQA。

这部分在第三章和第五章还会展开，这里先建立直觉：**多头影响表达力，KV 共享影响推理成本**。

---

## 5. 掩码注意力：让模型只能看过去

### 5.1 因果掩码（causal mask）

语言模型的目标是

$$
P(w_{1:T})=\prod_{t=1}^{T}P(w_t\mid w_{<t}),
$$

即预测第 $t$ 个词时只能看 $1,\dots,t-1$，不能看 $t$ 及之后。注意力本身是“全连接”的，第 $t$ 个位置会看到所有位置，所以需要**掩码**。

定义掩码矩阵：

$$
M_{ij}=
\begin{cases}
0, & j\le i,\\
-\infty, & j>i.
\end{cases}
$$

把 $M$ 加到打分矩阵上：

$$
\tilde S=S+M,
\qquad
A=\operatorname{softmax}(\tilde S).
$$

对于 $j>i$，$\tilde S_{ij}=-\infty$，所以

$$
\exp(\tilde S_{ij})=0,
$$

这些位置的注意力权重被精确地置为 0。由于每一行至少有一个 $j\le i$ 的有效位置，softmax 的分母不会为 0。

**矩阵形式**：$M$ 是一个上三角为 $-\infty$、其余为 0 的矩阵：

$$
M=
\begin{bmatrix}
0 & -\infty & -\infty & \cdots\\
0 & 0 & -\infty & \cdots\\
0 & 0 & 0 & \cdots\\
\vdots & & & \ddots
\end{bmatrix}.
$$

正文代码：

```python
mask = torch.full((1, max_seq_len, max_seq_len), float("-inf"))
mask = torch.triu(mask, diagonal=1)
```

`torch.triu(..., diagonal=1)` 保留主对角线以上的部分（不含主对角线），正好把“未来”位置置为 $-\infty$。

### 5.2 为什么这样还能并行训练

初学者常有一个疑问：既然第 $t$ 个位置不能看未来，为什么还能“一次性”输入整个序列？

关键在于：**掩码是在注意力矩阵内部做的，不同位置的计算彼此独立**。对于第 $t$ 行，softmax 只用到 $j\le t$ 的 key；第 $t+1$ 行只用到 $j\le t+1$ 的 key。所有行可以同时算，因为每行需要的数据都已经在输入矩阵里。

这就像给每个学生发同一张试卷，但用不同的“遮挡板”遮住后面的题：大家同时答题，互不影响。训练时一次前向传播就得到了所有位置的“下一个词预测”，损失再对所有位置求平均。

这正是 Transformer 相对 RNN 的核心优势：**训练时可以并行，推理时仍然自回归**。

### 5.3 Padding 掩码

一个 batch 里的句子长度不同，通常用 padding token 补齐。我们不希望模型关注 padding，所以需要第二个掩码：

$$
M^{\text{pad}}_{ij}=
\begin{cases}
-\infty, & \text{key } j \text{ is padding},\\
0, & \text{otherwise}.
\end{cases}
$$

把两个掩码相加：

$$
M=M^{\text{causal}}+M^{\text{pad}}.
$$

注意：

- 因果掩码遮“未来”，padding 掩码遮“无效位置”；
- 对于 padding 的 query 行，可能整行都是 $-\infty$，softmax 会出现 $0/0$。实现时要保证至少有一个有效 key，或者在 loss 中用 `ignore_index` 忽略 padding 位置；
- 有些实现用 `-1e4` 代替 `-inf`，以避免 fp16 下的 NaN。

### 5.4 数值稳定性：`-inf` 的坑

在 fp16 中，`-inf` 参与加法/乘法可能产生 `nan`：

- `-inf + inf = nan`；
- `0 * inf = nan`；
- 某些 GPU kernel 对 `-inf` 的处理不一致。

常见做法：

```python
# 方案 1：用 dtype 的最小值
mask_value = torch.finfo(scores.dtype).min
# 方案 2：用一个足够大的负数
mask_value = -1e4
```

`torch.finfo(torch.float16).min ≈ -65504`，加上 logits 后仍然远小于其他值，softmax 后接近 0，数值上更安全。

### 5.5 Teacher forcing 与训练目标

训练时，Decoder 的输入是**真实**的前缀 $y_{<t}$，而不是模型自己上一步的预测。这叫 **teacher forcing**。

- 输入：`<BOS> y_1 y_2 ... y_{T-1}`
- 目标：`y_1 y_2 ... y_T <EOS>`

一次前向传播，所有位置的预测同时计算，损失为

$$
L=-\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(y_t\mid y_{<t},x).
$$

**Exposure bias**：训练时看真实前缀，推理时看模型自己的预测。一旦模型早期犯错，错误会累积。缓解方法包括 scheduled sampling、强化学习、以及更大规模的数据训练。

**Label smoothing**：把 one-hot 目标改成

$$
q_i=(1-\epsilon)\mathbf{1}[i=y]+\frac{\epsilon}{V},
$$

损失变为

$$
L=-\sum_{i=1}^{V}q_i\log p_i.
$$

它防止模型过度自信，通常能提升 BLEU 和泛化。原论文使用 $\epsilon=0.1$。

---

## 6. 位置编码：把顺序信息注入注意力

### 6.1 为什么需要位置编码

由 §3.2，自注意力是置换等变的，天然不知道词序。位置编码的目标是给每个位置 $pos$ 一个向量 $p_{pos}$，使得模型能够区分不同位置，并且（理想情况下）能够泛化到训练时没见过的长度。

位置编码分两大类：

- **绝对位置编码**：每个位置一个固定/可学习的向量，加到词向量上；
- **相对位置编码**：直接建模位置差 $i-j$，通常作用在注意力打分上。

### 6.2 正弦位置编码

原论文使用固定正弦函数：

$$
PE(pos,2i)=\sin\Big(\frac{pos}{10000^{2i/d}}\Big),
$$

$$
PE(pos,2i+1)=\cos\Big(\frac{pos}{10000^{2i/d}}\Big),
$$

其中 $pos$ 是位置，$i=0,1,\dots,d/2-1$ 是维度对的索引，$d$ 是模型维度。

令

$$
\theta_i=10000^{-2i/d},
$$

则每一对维度是

$$
p_{pos}^{(i)}=
\begin{bmatrix}
\sin(pos\theta_i)\\
\cos(pos\theta_i)
\end{bmatrix}.
$$

### 6.3 旋转视角：为什么它能表示相对位置

这是理解正弦编码最漂亮的角度。

定义二维旋转矩阵：

$$
R(\phi)=
\begin{bmatrix}
\cos\phi & -\sin\phi\\
\sin\phi & \cos\phi
\end{bmatrix}.
$$

由三角恒等式：

$$
\sin((pos+k)\theta)=\sin(pos\theta)\cos(k\theta)+\cos(pos\theta)\sin(k\theta),
$$

$$
\cos((pos+k)\theta)=\cos(pos\theta)\cos(k\theta)-\sin(pos\theta)\sin(k\theta).
$$

写成矩阵：

$$
\begin{bmatrix}
\sin((pos+k)\theta)\\
\cos((pos+k)\theta)
\end{bmatrix}
=
\begin{bmatrix}
\cos(k\theta) & \sin(k\theta)\\
-\sin(k\theta) & \cos(k\theta)
\end{bmatrix}
\begin{bmatrix}
\sin(pos\theta)\\
\cos(pos\theta)
\end{bmatrix}.
$$

注意这个矩阵是 $R(-k\theta)$（因为 $\sin$ 和 $\cos$ 的顺序与标准 $(x,y)$ 相反，但结论相同）：**位置 $pos+k$ 的编码，是位置 $pos$ 的编码旋转 $k\theta$**。

因此，两个位置的内积：

$$
\langle p_m,p_n\rangle
=\sum_{i=1}^{d/2}
\big[\sin(m\theta_i)\sin(n\theta_i)+\cos(m\theta_i)\cos(n\theta_i)\big]
=\sum_{i=1}^{d/2}\cos\big((m-n)\theta_i\big).
$$

**关键结论**：

$$
\boxed{\langle p_m,p_n\rangle=\sum_{i=1}^{d/2}\cos\big((m-n)\theta_i\big)}
$$

内积只依赖**位置差** $m-n$，不依赖绝对位置 $m,n$。这就是正弦编码能表示相对位置的根本原因。

> 正文用泰勒展开 + 复数给了另一个推导。两种视角是等价的：复数 $e^{im\theta}$ 的实部/虚部就是 $(\cos m\theta,\sin m\theta)$，乘以 $e^{i(n-m)\theta}$ 就是旋转。

### 6.4 为什么频率是几何级数，base 为什么取 10000

频率

$$
\theta_i=10000^{-2i/d}
$$

对应波长

$$
\lambda_i=\frac{2\pi}{\theta_i}=2\pi\cdot10000^{2i/d}.
$$

- $i=0$：$\lambda=2\pi$，变化最快，编码局部位置；
- $i=d/2-1$：$\lambda=2\pi\cdot10000$，变化最慢，编码全局位置。

这些波长构成一个**几何级数**，类似二进制表示：低位变化快，高位变化慢。不同频率的组合让模型可以同时分辨“相邻几个词”和“句子级”的位置。

**base=10000 是实验选择**，不是理论必然。它让最慢的波长约为 $2\pi\times10000\approx62832$，覆盖常见训练长度。后续工作（如 RoPE 的 base 调整、NTK 缩放）会把 base 改大以支持更长上下文。

### 6.5 正文的泰勒展开推导：怎么理解

正文的思路是：任何函数 $f(\dots,x_m,\dots,x_n,\dots)$ 对位置是对称的（置换不变），加入位置编码后

$$
\tilde f=f(\dots,x_m+p_m,\dots,x_n+p_n,\dots).
$$

在 $p_m,p_n$ 处做泰勒展开，交叉项是

$$
p_m^\top \mathcal H p_n,
$$

其中 $\mathcal H=\partial^2f/\partial x_m\partial x_n$。希望这一项只依赖 $m-n$，即

$$
p_m^\top\mathcal H p_n=g(m-n).
$$

若 $\mathcal H=I$，则要求 $\langle p_m,p_n\rangle=g(m-n)$。把二维向量看成复数 $p_m=e^{im\theta}$，则

$$
\langle p_m,p_n\rangle=\operatorname{Re}(p_mp_n^*)=\cos((m-n)\theta),
$$

正好满足。高维时取多个频率的直和，就得到正弦编码。

**注意**：这是一个**动机性推导**，不是“唯一性证明”。它解释了“为什么这种形式很自然”，但并没有证明“只有这种形式可行”。实际中可学习位置编码、RoPE、ALiBi 也都 work。

### 6.6 相对位置编码的几条路线

**（1）Shaw et al. (2018)**：在 key 中加入相对位置向量：

$$
e_{ij}=\frac{x_iW_Q\big(x_jW_K+a_{ij}^K\big)^\top}{\sqrt{d_k}},
$$

其中 $a_{ij}^K$ 只依赖 $i-j$（通常截断到一定范围）。

**（2）Transformer-XL**：把相对位置编码分解到 attention 的每一项，支持跨段递归。

**（3）T5 相对位置偏置**：把 $i-j$ 分桶（对数间隔），每个桶一个可学习的标量 bias，加到 logits 上：

$$
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}+b_{\mathrm{bucket}(i-j)}.
$$

**（4）RoPE（旋转位置编码）**：目前最主流，LLaMA、Qwen、Gemma 等都用。

### 6.7 RoPE：用旋转编码相对位置

RoPE（Su et al., 2021）的核心思想：**不把位置向量加到词向量上，而是把 $q,k$ 旋转一个与位置成正比的角度**。

对每一对维度 $(2i,2i+1)$，定义旋转矩阵 $R_m^{(i)}$，其中 $m$ 是位置，$\theta_i=10000^{-2i/d}$。令

$$
\tilde q_m=R_m q,\qquad \tilde k_n=R_n k.
$$

则

$$
\tilde q_m^\top\tilde k_n
=q^\top R_m^\top R_n k
=q^\top R_{n-m}k.
$$

**关键**：内积只依赖相对位置 $n-m$，而且不需要在输入上加位置向量。这是 RoPE 相对正弦编码的优势：相对位置信息直接进入注意力打分，且与 $Q,K$ 的线性投影兼容。

**实现细节**：

- 旋转可以写成对 $(q_{2i},q_{2i+1})$ 的二维旋转；
- 实际实现常用“半拆分”形式（把前一半和后一半配对），数学上等价；
- 频率 $\theta_i=10000^{-2i/d}$ 与正弦编码相同；
- 通过调整 base 或频率缩放，可以扩展上下文长度（NTK-aware、YaRN 等）。

### 6.8 ALiBi：用线性偏置编码距离

ALiBi（Press et al., 2022）不关心绝对位置，直接在注意力 logits 上加一个与距离成正比的惩罚：

$$
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}-m_h\cdot(i-j),
\qquad i\ge j,
$$

其中 $m_h$ 是每个头不同的斜率（通常按几何级数设置）。距离越远，惩罚越大，模型倾向于关注近处。

**优点**：实现极简，长度外推能力好；**缺点**：表达力不如 RoPE 灵活，现代 LLM 用得更少。

### 6.9 长度外推：训练短、推理长

正弦编码理论上可以计算任意位置，但模型在训练时只见过有限长度，推理到更长时常会退化。常见缓解：

- **位置插值（PI）**：把推理位置缩放到训练范围内；
- **NTK-aware 缩放**：调整 RoPE 的频率 base；
- **YaRN**：分频段缩放 + 温度修正；
- **ALiBi**：天然对长度更鲁棒。

这也是“长上下文”研究的核心问题之一：**位置编码的形式决定了模型能否泛化到训练长度之外**。

---

## 7. 前馈神经网络（FFN）

### 7.1 公式与形状

Transformer 的 FFN 是**逐位置（position-wise）** 的两层 MLP：

$$
\mathrm{FFN}(x)=W_2\,\sigma(W_1x+b_1)+b_2,
$$

其中

$$
W_1\in\mathbb R^{d_{ff}\times d},
\qquad
W_2\in\mathbb R^{d\times d_{ff}}.
$$

它对每个位置 $t$ 独立应用，所以可以写成：

$$
\mathrm{FFN}(X)=
\begin{bmatrix}
\mathrm{FFN}(x_1)\\
\vdots\\
\mathrm{FFN}(x_T)
\end{bmatrix}.
$$

**注意**：FFN 不混合序列维度，混合序列维度的是注意力；FFN 只混合特征维度。

### 7.2 参数量与 4 倍扩展

原论文取 $d_{ff}=4d$。参数量：

$$
\underbrace{d\cdot d_{ff}}_{W_1}
+\underbrace{d_{ff}\cdot d}_{W_2}
+\underbrace{d_{ff}+d}_{\text{bias}}
\approx 2dd_{ff}.
$$

当 $d_{ff}=4d$ 时，约 $8d^2$，是注意力（$4d^2$）的两倍。所以**FFN 通常占 Transformer 参数量的 2/3 左右**。

### 7.3 激活函数：ReLU、GELU、SwiGLU

**ReLU**：

$$
\mathrm{ReLU}(x)=\max(0,x).
$$

简单、快，但原点不可导，且负半轴梯度为 0。

**GELU**（Hendrycks & Gimpel, 2016）：

$$
\mathrm{GELU}(x)=x\,\Phi(x),
$$

其中 $\Phi$ 是标准正态分布的累积分布函数。近似形式：

$$
\mathrm{GELU}(x)\approx0.5x\Big(1+\tanh\Big(\sqrt{\frac{2}{\pi}}\big(x+0.044715x^3\big)\Big)\Big).
$$

GELU 比 ReLU 更平滑，在 Transformer 中常用（BERT、GPT-2）。

**SwiGLU**（Shazeer, 2020）：

$$
\mathrm{FFN}(x)=\big(W_1x\odot\mathrm{Swish}(W_3x)\big)W_2,
$$

其中 $\mathrm{Swish}(x)=x\sigma(x)$。它引入门控，通常效果更好。为了保持参数量不变，$d_{ff}$ 会从 $4d$ 降到约 $\frac{8}{3}d$。LLaMA 系列使用 SwiGLU。

### 7.4 FFN 的角色：不只是“非线性”

一种有影响力的解释（Geva et al., 2021）把 FFN 视为**键值记忆**：

- 第一层 $W_1$ 的每一行是一个“键”，检测输入中的某种模式；
- 第二层 $W_2$ 的每一列是一个“值”，存储该模式对应的输出；
- FFN 的输出是“被激活的键所对应的值的加权和”。

在这个视角下，FFN 存储了大量事实知识（例如“巴黎是法国的首都”），注意力负责从上下文里取信息，FFN 负责把信息与参数中的知识结合。

### 7.5 稀疏 MoE（简要）

MoE（Mixture of Experts）把 FFN 换成多个“专家”，再用一个 router 选择 top-k 个专家：

$$
\mathrm{MoE}(x)=\sum_{i\in\mathrm{TopK}(g(x))}g_i(x)\,\mathrm{Expert}_i(x).
$$

好处是**参数量大但计算量小**（每个 token 只激活少数专家）。Mixtral、DeepSeek-MoE 等都采用这种结构。代价是路由训练、负载均衡和显存管理更复杂。

---

## 8. 归一化：让深层网络稳定训练

### 8.1 为什么需要归一化

深度网络里，每一层的输入都是上一层的输出。参数更新会改变每一层的输出分布，导致后面层需要不断适应新的分布。这种现象早期被称为 **internal covariate shift**（内部协变量偏移）。

> 注意：BatchNorm 原论文把“减少 internal covariate shift”作为主要解释，但后续研究（Santurkar et al., 2018）认为 BatchNorm 的有效性更多来自**平滑优化 landscape**，而不是严格消除分布偏移。这里保留背景，但不要把它当成定论。

归一化的目标：把每层输入拉回到均值 0、方差 1 附近，让优化更稳定。

### 8.2 BatchNorm

对一个 mini-batch 的每个特征维度 $j$：

$$
\mu_j=\frac{1}{m}\sum_{i=1}^{m}x_{ij},
\qquad
\sigma_j^2=\frac{1}{m}\sum_{i=1}^{m}(x_{ij}-\mu_j)^2,
$$

$$
\hat x_{ij}=\frac{x_{ij}-\mu_j}{\sqrt{\sigma_j^2+\epsilon}},
\qquad
y_{ij}=\gamma_j\hat x_{ij}+\beta_j.
$$

**训练时**用当前 batch 的统计量；**推理时**用训练过程中累积的 running mean/variance。

**为什么不适合 NLP/Transformer？**

- 序列长度可变，不同 batch 的统计量差异大；
- batch 较小时统计量不稳定；
- 训练/推理的统计量不一致，长序列外推时更明显；
- 对 RNN 这类按时间展开的结构，不同时间步的分布不同，BatchNorm 意义有限。

### 8.3 LayerNorm

LayerNorm 对**每个样本**在**特征维度**上归一化，不跨 batch：

$$
\mu=\frac{1}{d}\sum_{j=1}^{d}x_j,
\qquad
\sigma^2=\frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2,
$$

$$
\hat x_j=\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}},
\qquad
y_j=\gamma_j\hat x_j+\beta_j.
$$

**优点**：

- 不依赖 batch 大小；
- 训练和推理行为一致；
- 对变长序列友好；
- 每个 token 独立归一化，适合并行。

**参数**：$\gamma,\beta\in\mathbb R^d$，共 $2d$ 个。

> 正文代码用 `x.std(-1)`，PyTorch 的 `std` 默认是**无偏估计**（除以 $d-1$），而公式里通常用有偏估计（除以 $d$）。在 $d$ 很大时差异可以忽略，但严格实现时要注意。另外，正文写的是 `std + eps`，更常见的写法是 `sqrt(var + eps)`；两者在数值上略有差异。

### 8.4 LayerNorm 的梯度推导

设

$$
\mu=\frac1d\sum_k x_k,\qquad
\sigma^2=\frac1d\sum_k(x_k-\mu)^2,\qquad
s=\sqrt{\sigma^2+\epsilon},
$$

$$
\hat x_i=\frac{x_i-\mu}{s},\qquad
y_i=\gamma_i\hat x_i+\beta_i.
$$

先对 $\hat x_i$ 求偏导。由链式法则：

$$
\frac{\partial\hat x_i}{\partial x_j}
=\frac{1}{s}\Big(\delta_{ij}-\frac{\partial\mu}{\partial x_j}\Big)
-\frac{x_i-\mu}{s^2}\frac{\partial s}{\partial x_j}.
$$

其中

$$
\frac{\partial\mu}{\partial x_j}=\frac1d,
$$

$$
\frac{\partial s}{\partial x_j}
=\frac{1}{2s}\frac{\partial\sigma^2}{\partial x_j}
=\frac{1}{2s}\cdot\frac{2}{d}(x_j-\mu)
=\frac{x_j-\mu}{ds}.
$$

代入第二项：

$$
\frac{x_i-\mu}{s^2}\cdot\frac{x_j-\mu}{ds}
=\frac{\hat x_i\hat x_j}{ds}.
$$

因此

$$
\boxed{
\frac{\partial\hat x_i}{\partial x_j}
=\frac{1}{s}\Big(\delta_{ij}-\frac1d-\frac{\hat x_i\hat x_j}{d}\Big)
}
$$

于是

$$
\frac{\partial y_i}{\partial x_j}
=\frac{\gamma_i}{s}\Big(\delta_{ij}-\frac1d-\frac{\hat x_i\hat x_j}{d}\Big).
$$

**直觉**：

- $\delta_{ij}$：$x_j$ 直接进入 $\hat x_i$；
- $-1/d$：减去均值带来的“全局耦合”；
- $-\hat x_i\hat x_j/d$：方差归一化带来的“缩放耦合”。

这个 Jacobian 是稠密的，说明 LayerNorm 让每个输入维度都影响每个输出维度。这也解释了为什么 LayerNorm 能稳定训练，但会增加一些计算。

### 8.5 RMSNorm

RMSNorm（Zhang & Sennrich, 2019）去掉了均值中心化，只做均方根归一化：

$$
\mathrm{RMS}(x)=\sqrt{\frac1d\sum_{j=1}^{d}x_j^2+\epsilon},
$$

$$
y_j=\gamma_j\frac{x_j}{\mathrm{RMS}(x)}.
$$

**与 LayerNorm 的区别**：

- 不减均值，因此没有 $\mu$ 的计算；
- 没有 $\beta$ 偏置；
- 计算更少，通常效果相当甚至更好；
- LLaMA、Qwen 等现代 LLM 普遍使用 RMSNorm。

**为什么可以去掉均值？** 一种解释是：残差流中的均值信息并不重要，甚至可能有害；去掉中心化后，归一化只控制尺度，保留了方向。实践上 RMSNorm 更简单、更快，且在大模型上表现稳定。

### 8.6 Pre-LN 与 Post-LN

**Post-LN**（原论文图示）：

$$
x_{l+1}=\mathrm{LN}\big(x_l+F_l(x_l)\big).
$$

**Pre-LN**（原论文源码、现代 LLM）：

$$
x_{l+1}=x_l+F_l\big(\mathrm{LN}(x_l)\big).
$$

**梯度视角**：

- Pre-LN 的残差主干是恒等映射：

$$
\frac{\partial x_L}{\partial x_l}
=\prod_{k=l}^{L-1}\Big(I+\frac{\partial F_k}{\partial x_k}\frac{\partial \mathrm{LN}}{\partial x_k}\Big),
$$

展开后包含 $I$ 项，梯度可以“直通”到浅层；

- Post-LN 每一层都要经过 LN 的 Jacobian：

$$
\frac{\partial x_L}{\partial x_l}
=\prod_{k=l}^{L-1}\frac{\partial \mathrm{LN}}{\partial x_k}\Big(I+\frac{\partial F_k}{\partial x_k}\Big),
$$

LN 的缩放可能让梯度逐层衰减，深层网络更依赖 warmup。

**实践**：

- 原论文用 Post-LN + warmup；
- 现代 LLM 普遍用 Pre-LN（或 Pre-RMSNorm），训练更稳定，通常不需要精细的 warmup；
- 有研究认为 Post-LN 在调好后略优，但 Pre-LN 的稳定性更划算。

### 8.7 初始化：让方差跨层稳定

考虑线性层 $y=Wx$，$W_{ji}\sim\mathcal N(0,\sigma_w^2)$，$x_i$ 独立、均值 0、方差 $\sigma_x^2$。则

$$
\operatorname{Var}(y_j)=\sum_{i=1}^{n_{in}}\operatorname{Var}(W_{ji}x_i)
=n_{in}\sigma_w^2\sigma_x^2.
$$

为了让输出方差等于输入方差，需要

$$
\sigma_w^2=\frac{1}{n_{in}}.
$$

这就是 **LeCun 初始化**。在此基础上：

- **Xavier/Glorot**：$\operatorname{Var}(W)=\frac{2}{n_{in}+n_{out}}$，适合 tanh；
- **He/Kaiming**：$\operatorname{Var}(W)=\frac{2}{n_{in}}$，适合 ReLU；
- **GPT-2**：正态分布 $\mathcal N(0,0.02^2)$，并对残差输出乘以 $1/\sqrt{2N}$（$N$ 是层数），防止残差累积导致方差爆炸。

初始化的目标不是“随便随机”，而是**让信号在前向和反向传播中保持合理的尺度**。

---

## 9. 残差连接：让深层网络可训练

### 9.1 公式

$$
x_{l+1}=x_l+F_l(x_l).
$$

下一层的输入 = 上一层的输出 + 上一层输入经过子层变换后的结果。

### 9.2 梯度流

展开：

$$
x_L=x_l+\sum_{k=l}^{L-1}F_k(x_k).
$$

对 $x_l$ 求导：

$$
\frac{\partial x_L}{\partial x_l}
=\prod_{k=l}^{L-1}\Big(I+\frac{\partial F_k}{\partial x_k}\Big).
$$

把乘积展开：

$$
I+\sum_k J_k+\sum_{k<k'}J_kJ_{k'}+\cdots
$$

其中 $J_k=\partial F_k/\partial x_k$。

**关键**：即使所有 $J_k$ 都很小，乘积中仍然有 $I$ 项，梯度可以几乎无衰减地从第 $L$ 层传到第 $l$ 层。这极大地缓解了梯度消失。

### 9.3 退化问题（degradation）

ResNet 原论文指出：深层**普通**网络不仅会过拟合，训练误差也可能比浅层网络更高。这不是过拟合，而是**优化困难**。

残差连接让网络可以很容易地学习恒等映射（$F_l=0$），从而保证“深层网络至少不比浅层差”。这让优化变得更容易，深层网络才能真正发挥表达力。

### 9.4 残差流（residual stream）视角

现代可解释性研究把 Transformer 的残差连接看成一条**共享的残差流**：

- 每一层的注意力/FFN 从残差流中“读取”信息（通过 LN）；
- 计算后“写回”残差流（通过加法）；
- 残差流本身是一个高维向量，贯穿所有层。

这个视角有助于理解：

- 为什么 Pre-LN 更稳定：LN 只影响“读取”，不影响“写回”的恒等路径；
- 为什么层可以剪枝/跳过：残差流保留了原始信息；
- 为什么不同层的表示可以相加/替换。

---

## 10. Encoder-Decoder 整体结构

### 10.1 数据流与张量形状

以机器翻译为例，源序列长度 $T_s$，目标序列长度 $T_t$，词表大小 $V$，模型维度 $d$。

| 步骤 | 操作 | 输出形状 |
| --- | --- | --- |
| 输入 | token ids | $B\times T_s$ |
| Embedding | 查表 | $B\times T_s\times d$ |
| 位置编码 | 相加 | $B\times T_s\times d$ |
| Encoder | $N$ 层 | $B\times T_s\times d$ |
| Decoder 输入 | 右移的目标序列 | $B\times T_t$ |
| Decoder | $N$ 层 + cross-attn | $B\times T_t\times d$ |
| 输出层 | Linear | $B\times T_t\times V$ |
| Softmax | 按词表 | $B\times T_t\times V$ |

### 10.2 Encoder

每个 Encoder Layer：

$$
h=x+\mathrm{MultiHeadSelfAttention}(\mathrm{LN}(x)),
$$

$$
\mathrm{out}=h+\mathrm{FFN}(\mathrm{LN}(h)).
$$

最后再过一个 LayerNorm：

$$
\mathrm{Enc}(X)=\mathrm{LN}\big(\text{Layer}_N(\cdots\text{Layer}_1(X))\big).
$$

Encoder 的注意力**不需要 causal mask**，因为编码时可以看到完整输入。它需要 padding mask 来忽略补齐位置。

### 10.3 Decoder

每个 Decoder Layer 有三个子层：

1. **掩码自注意力**：$Q=K=V=$ 当前解码器状态，使用 causal mask，保证只能看已生成的前缀；
2. **交叉注意力（cross-attention）**：$Q$ 来自解码器，$K,V$ 来自 Encoder 输出；
3. **FFN**。

公式：

$$
h=x+\mathrm{MaskedSelfAttn}(\mathrm{LN}(x)),
$$

$$
g=h+\mathrm{CrossAttn}(\mathrm{LN}(h),\mathrm{Enc}(X)),
$$

$$
\mathrm{out}=g+\mathrm{FFN}(\mathrm{LN}(g)).
$$

### 10.4 交叉注意力：解码器如何“看”输入

交叉注意力的打分：

$$
S=QK^\top/\sqrt{d_k},
\qquad
Q=YW_Q,\quad K=ZW_K,\quad V=ZW_V,
$$

其中 $Y\in\mathbb R^{T_t\times d}$ 是解码器状态，$Z\in\mathbb R^{T_s\times d}$ 是编码器输出。

- $S\in\mathbb R^{T_t\times T_s}$：每个目标位置对每个源位置的注意力；
- 输出 $\in\mathbb R^{T_t\times d}$：每个目标位置从源序列中聚合的信息。

**与自注意力的区别**：

- 自注意力：$Q,K,V$ 同源，序列长度相同；
- 交叉注意力：$Q$ 来自解码器，$K,V$ 来自编码器，长度可以不同；
- 交叉注意力不需要 causal mask（源序列是完整可见的），但需要 padding mask。

**直觉**：解码器在生成第 $t$ 个词时，用当前状态去“查询”源句子的哪些部分最相关。这就是神经机器翻译中“对齐”的软版本。

### 10.5 输出层与权重共享

Decoder 的最终表示 $H\in\mathbb R^{T_t\times d}$ 通过线性层映射到词表：

$$
\mathrm{logits}=HW_{out}+b,
\qquad
W_{out}\in\mathbb R^{d\times V}.
$$

然后 softmax 得到概率。

**权重共享（weight tying）**：让输出层与输入 Embedding 共享参数：

$$
W_{out}=E^\top,
\qquad
E\in\mathbb R^{V\times d}.
$$

好处：

- 减少 $Vd$ 个参数（当 $V$ 很大时非常可观）；
- 输入和输出共享语义空间，通常能提升效果；
- 原论文和 GPT 系列都使用了权重共享。

### 10.6 参数量计算

**每个 Encoder Layer**：

| 组件 | 参数量 |
| --- | --- |
| $W_Q,W_K,W_V,W_O$ | $4d^2$ |
| FFN $W_1,W_2$ | $2dd_{ff}$ |
| 两个 LayerNorm | $4d$ |
| 偏置 | 约 $4d+2d_{ff}$ |

$$
P_{\text{enc layer}}\approx 4d^2+2dd_{ff}.
$$

**每个 Decoder Layer**：比 Encoder 多一个交叉注意力（$4d^2$）：

$$
P_{\text{dec layer}}\approx 8d^2+2dd_{ff}.
$$

**总参数**（$N$ 层 Encoder + $N$ 层 Decoder，权重共享）：

$$
P\approx N(4d^2+2dd_{ff})+N(8d^2+2dd_{ff})+Vd.
$$

**原论文 base 模型**：$d=512$，$d_{ff}=2048$，$N=6$，$V=37000$。

- Encoder layer：$4\cdot512^2+2\cdot512\cdot2048=1{,}048{,}576+2{,}097{,}152\approx3.15\text{M}$；
- Encoder：$6\times3.15\text{M}\approx18.9\text{M}$；
- Decoder layer：$8\cdot512^2+2\cdot512\cdot2048\approx4.20\text{M}$；
- Decoder：$6\times4.20\text{M}\approx25.2\text{M}$；
- Embedding：$37000\times512\approx18.9\text{M}$；
- 合计约 $63\text{M}$，加上偏置和 LN，约 **65M**。

**big 模型**：$d=1024$，$d_{ff}=4096$，$h=16$，$N=6$，约 **213M**。

### 10.7 计算量、显存与长上下文

**每层 FLOPs（近似，乘加算 2 次）**：

- 注意力打分 + 加权：$4T^2d$；
- Q/K/V/O 投影：$8Td^2$；
- FFN：$4Tdd_{ff}$。

$$
\mathrm{FLOPs}_{\text{layer}}\approx4T^2d+8Td^2+4Tdd_{ff}.
$$

当 $d=512,d_{ff}=2048$：

$$
4T^2d+24Td^2.
$$

- $T=512$：二次项约 $0.54$ GFLOP，线性项约 $3.2$ GFLOP，线性项主导；
- $T=8192$：二次项约 $137$ GFLOP，线性项约 $51$ GFLOP，二次项主导。

**显存瓶颈**：

- 注意力矩阵 $A$ 需要 $O(BhT^2)$ 显存；
- 激活值需要保存用于反向传播，长序列时显存爆炸；
- **FlashAttention**（Dao et al., 2022）通过分块计算和重计算，把注意力显存从 $O(T^2)$ 降到 $O(T)$，同时不改变数学结果；
- **KV cache** 在推理时缓存历史 $K,V$，避免重复计算（见 §12.6）。

### 10.8 原论文的超参数

| 超参数 | base | big |
| --- | --- | --- |
| Encoder/Decoder 层数 $N$ | 6 | 6 |
| $d_{\text{model}}$ | 512 | 1024 |
| $d_{ff}$ | 2048 | 4096 |
| 头数 $h$ | 8 | 16 |
| $d_k=d_v$ | 64 | 64 |
| Dropout | 0.1 | 0.3 |
| Label smoothing | 0.1 | 0.1 |
| 参数量 | 65M | 213M |
| 训练步数 | 100k | 300k |
| Batch | 约 25k source + 25k target tokens | 同左 |
| 优化器 | Adam($\beta_1=0.9,\beta_2=0.98,\epsilon=10^{-9}$) | 同左 |
| Warmup | 4000 steps | 4000 steps |
| 硬件 | 8×P100 | 8×P100 |
| 训练时间 | 12 小时 | 3.5 天 |

---

## 11. 训练：损失、优化器与学习率

### 11.1 损失函数

**交叉熵**：

$$
L=-\frac{1}{N}\sum_{i=1}^{N}\log P_\theta(y_i\mid y_{<i},x).
$$

**Label smoothing**：

$$
q_i=(1-\epsilon)\mathbf{1}[i=y]+\frac{\epsilon}{V},
$$

$$
L=-\sum_{i=1}^{V}q_i\log p_i.
$$

**为什么 label smoothing 有效？**

- 防止模型对训练标签过度自信；
- 改善校准（calibration）；
- 在翻译任务上通常能提升 BLEU；
- 但可能损害需要精确概率的任务（如知识蒸馏）。

### 11.2 优化器：从 SGD 到 AdamW

**SGD with momentum**：

$$
v_t=\mu v_{t-1}+g_t,
\qquad
\theta_t=\theta_{t-1}-\eta v_t.
$$

**Adam**：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},
$$

$$
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

- $m_t$ 是一阶矩（梯度的指数平均）；
- $v_t$ 是二阶矩（梯度平方的指数平均）；
- 偏差修正让训练初期的估计无偏；
- 每个参数有自适应学习率。

**AdamW**（Loshchilov & Hutter, 2019）：把权重衰减从梯度中解耦：

$$
\theta_t=\theta_{t-1}
-\eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
+\lambda\theta_{t-1}\Big).
$$

标准 Adam + L2 正则会让权重衰减被自适应学习率缩放，AdamW 则直接对参数做衰减，通常泛化更好。现代 LLM 普遍使用 AdamW。

### 11.3 学习率 schedule：Warmup + 逆平方根

原论文：

$$
\eta_t=d_{\text{model}}^{-0.5}\cdot
\min\big(t^{-0.5},\;t\cdot\mathrm{warmup}^{-1.5}\big).
$$

- 前 `warmup` 步：学习率线性上升；
- 之后：按 $t^{-0.5}$ 衰减。

**为什么需要 warmup？**

- 训练初期参数随机，梯度方向不稳定；
- Adam 的二阶矩估计在最初几步方差很大；
- 大学习率 + 不稳定的二阶矩容易导致 loss 爆炸；
- Post-LN 结构对初期的大梯度尤其敏感；
- warmup 让模型先“稳住”，再加速。

现代 LLM 常用 cosine decay 或 WSD（warmup-stable-decay）schedule，但 warmup 仍然是标配。

### 11.4 正则化

- **Dropout**：随机置零一部分激活，防止过拟合。Transformer 中有 embedding dropout、attention dropout、residual dropout、FFN dropout。
- **Weight decay**：L2 正则，AdamW 中解耦。
- **Gradient clipping**：限制梯度范数，防止爆炸。
- **Early stopping**：验证集 loss 不再下降时停止。
- **Data augmentation**：回译、词替换、句子重排等（NLP 中不如 CV 常用）。

### 11.5 混合精度训练

- **fp16**：尾数 10 位，动态范围小，容易下溢/上溢；需要 loss scaling。
- **bf16**：尾数 7 位，动态范围与 fp32 相同，通常不需要 loss scaling；现代 GPU（A100/H100）首选。
- **fp8**：更新，需要更精细的缩放策略。

混合精度可以显著减少显存和加速矩阵乘法，但要注意：

- LayerNorm/softmax 等数值敏感操作通常用 fp32；
- 梯度累积时注意缩放；
- 溢出时跳过该 step。

### 11.6 分布式训练（简要）

- **数据并行（DP）**：每个 GPU 一份模型，处理不同 batch，梯度 all-reduce；
- **张量并行（TP）**：把单个矩阵乘拆到多个 GPU（Megatron-LM）；
- **流水线并行（PP）**：把不同层放到不同 GPU，microbatch 流水；
- **ZeRO/FSDP**：分片优化器状态、梯度、参数，降低单卡显存。

这些是“训练大模型”的工程基础，第五章/第六章会结合代码展开。

---

## 12. 解码：从 logits 到文本

### 12.1 自回归生成

训练时用 teacher forcing，推理时只能一步一步生成：

$$
\hat y_t=\text{decode}\big(P_\theta(\cdot\mid y_{<t},x)\big),
$$

然后把 $\hat y_t$ 追加到前缀，继续生成，直到 `<EOS>` 或达到最大长度。

### 12.2 贪心解码（Greedy）

$$
\hat y_t=\arg\max_{w}P_\theta(w\mid y_{<t},x).
$$

- 简单、快；
- 容易陷入局部最优；
- 生成结果可能重复、乏味。

### 12.3 束搜索（Beam Search）

维护 $B$ 个候选序列（beam），每一步扩展并保留得分最高的 $B$ 个。

序列得分通常是对数概率之和：

$$
\mathrm{score}(y)=\sum_{t=1}^{T}\log P(y_t\mid y_{<t},x).
$$

**长度偏置**：长序列的对数概率和更小，模型倾向于短句。常用长度归一化：

$$
\mathrm{score}(y)=\frac{1}{T^\alpha}\sum_{t=1}^{T}\log P(y_t\mid y_{<t},x),
$$

或 GNMT 的惩罚：

$$
\mathrm{lp}(y)=\frac{(5+|y|)^\alpha}{(5+1)^\alpha}.
$$

**Beam search 适合**：机器翻译、语音识别等“有明确正确答案”的任务。
**不适合**：开放式生成（对话、故事），因为会降低多样性。

### 12.4 采样：Temperature、Top-k、Top-p

**Temperature**：

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}.
$$

- $\tau\to0$：退化为贪心；
- $\tau=1$：原始分布；
- $\tau>1$：更平，更多样，也更容易胡说。

**Top-k**：只保留概率最高的 $k$ 个 token，重新归一化：

$$
p_i'=\frac{p_i}{\sum_{j\in\mathrm{TopK}}p_j}
\quad\text{if }i\in\mathrm{TopK},\text{ else }0.
$$

**Top-p（nucleus sampling）**：保留累计概率达到 $p$ 的最小集合：

$$
\mathrm{TopP}=\min\Big\{S:\sum_{i\in S}p_i\ge p\Big\}.
$$

然后在这个集合内重新归一化。

- Top-k 固定候选数，Top-p 自适应候选数；
- 高概率区域集中时，Top-p 候选少；分布平坦时，候选多；
- 实践中常组合使用：temperature + top-p。

### 12.5 重复惩罚

生成模型容易重复。常见做法：

- **Repetition penalty**：对已出现的 token 降低 logit：

$$
z_i\leftarrow
\begin{cases}
z_i/\theta, & z_i>0,\\
z_i\cdot\theta, & z_i\le0,
\end{cases}
\quad\theta>1;
$$

- **No-repeat n-gram**：禁止生成已出现的 n-gram；
- **Frequency/presence penalty**：按出现次数/是否出现惩罚。

### 12.6 KV Cache：推理加速的核心

自回归生成时，第 $t$ 步的注意力需要前面所有位置的 $K,V$。如果每步都重算，复杂度是 $O(T^3)$。**KV cache** 把历史 $K,V$ 存起来，每步只算新 token 的 $K,V$：

- 每层缓存 $K,V$：$2\times T\times d$ 个值；
- 总缓存：$2\times L\times T\times d$ 个值（$L$ 是层数）；
- 显存：$2LTd\times\text{bytes}$。

**例子**：$L=32$，$d=4096$，$T=4096$，fp16：

$$
2\times32\times4096\times4096\times2\text{ bytes}
\approx2.1\text{ GB}.
$$

这还只是一个样本。batch 越大、上下文越长，KV cache 越吃显存。GQA/MQA 通过减少 KV 头数来压缩 cache，是长上下文推理的关键技术。

**Prefill 与 Decode**：

- **Prefill**：一次性处理整个 prompt，计算密集（矩阵乘），GPU 利用率高；
- **Decode**：逐 token 生成，访存密集（读 KV cache），GPU 利用率低；
- 这是推理优化（continuous batching、PagedAttention）的核心背景。

---

## 13. 为什么 Transformer 有效

### 13.1 路径长度与并行性

衡量一个序列模型“学习长距离依赖”的难易，可以看任意两个位置之间的**路径长度**：

| 架构 | 任意两位置的路径长度 | 每层可并行的操作数 |
| --- | --- | --- |
| RNN | $O(T)$ | $O(1)$（必须按时间串行） |
| CNN（卷积核 $k$） | $O(\log_k T)$（膨胀卷积） | $O(T)$ |
| Transformer | $O(1)$ | $O(T)$ |

Transformer 的每一层都直接连接所有位置，所以信息可以在常数步内从序列一端传到另一端。这让它更容易学习长距离依赖，也更容易并行。

### 13.2 归纳偏置（inductive bias）

归纳偏置是模型“天生相信什么”。

- **CNN**：局部性、平移等变性；
- **RNN**：时序、递归；
- **Transformer**：置换等变 + 位置编码；注意力是内容驱动的，没有内置的局部性。

Transformer 的归纳偏置**更弱**，这意味着：

- 优点：更灵活，能学习 CNN/RNN 难以表达的模式；
- 缺点：需要更多数据才能学好；小数据上不如 CNN/RNN 样本高效。

这也是为什么 Transformer 真正爆发是在“大数据 + 大算力”时代。

### 13.3 表达力：万能逼近与图灵完备

**万能逼近（universal approximation）**：Yun 等（2020）证明，在足够多的头和层、加上位置编码的条件下，Transformer 可以逼近任意连续的序列到序列函数（在紧集上，按 $L^p$ 范数）。直觉是：

- 注意力可以实现“选择/复制/平均”等操作；
- FFN 可以实现分段线性/连续函数的逼近；
- 多层堆叠可以组合出复杂函数。

**图灵完备（Turing completeness）**：Pérez 等（2021）证明，在**任意精度**和**无界步数**的理想化条件下，Transformer 可以模拟图灵机。但这个结论有重要的现实限制：

- 真实模型是有限精度、有限层数、有限上下文；
- “理论上可计算”不等于“训练后一定会”；
- 不要把理论表达力当成实际能力的保证。

### 13.4 归纳头与上下文学习

Olsson 等（2022）发现，Transformer 在训练过程中会涌现出 **归纳头（induction heads）**：

- 一个“前一个 token 头”负责把位置 $t-1$ 的信息写到位置 $t$；
- 一个“复制头”在看到重复模式时，把之前出现的下一个 token 复制到当前位置；
- 两者组合，实现“如果前面出现过 A B，那么看到 A 就预测 B”。

归纳头被认为是 **in-context learning**（上下文学习）的重要机制之一：模型不需要更新参数，就能从提示词中的示例里“学会”模式。

### 13.5 局限

1. **二次复杂度**：注意力对序列长度是 $O(T^2)$，长上下文成本高；
2. **数据饥饿**：弱归纳偏置意味着需要大量数据；
3. **长度外推**：训练短、推理长时性能下降；
4. **无递归/栈结构**：对某些需要严格递归的任务（如深层嵌套）不如专门架构；
5. **幻觉**：模型优化的是“下一个词的概率”，不是“事实正确性”；
6. **可解释性**：注意力权重不等于解释，电路级理解仍然困难。

---

## 14. 从 Transformer 到现代 LLM

原论文是 Encoder-Decoder，用于翻译；今天的 LLM 大多是 **Decoder-only**。两者的核心组件相同，但工程选择已经演化。

| 组件 | 原论文（2017） | 现代 Decoder-only LLM（如 LLaMA） |
| --- | --- | --- |
| 架构 | Encoder-Decoder | Decoder-only |
| 归一化 | Post-LN | Pre-RMSNorm |
| 激活 | ReLU | SwiGLU |
| 位置编码 | 正弦绝对编码 | RoPE |
| 注意力 | MHA | GQA / MQA |
| 线性层偏置 | 有 | 多数无 |
| Dropout | 0.1 | 大模型常设为 0 |
| 词表 | 37k | 32k–128k |
| 训练目标 | 翻译（seq2seq） | 下一个 token（causal LM） |
| 参数量 | 65M / 213M | 7B–1T+ |

### 14.1 为什么是 Decoder-only

- **目标统一**：所有任务都可以写成“给定前缀，生成续写”；
- **训练简单**：只需要下一个 token 预测，不需要编码器-解码器对齐；
- **扩展性好**：同样的结构可以平滑地扩大参数和数据；
- **上下文学习**：提示词本身就是“临时任务说明”，不需要改结构；
- **KV cache 友好**：只有自注意力，缓存结构简单。

### 14.2 现代 LLM 的关键改动

1. **Pre-RMSNorm**：训练更稳定，计算更省；
2. **SwiGLU**：更好的激活函数，通常带来稳定提升；
3. **RoPE**：相对位置编码，支持长上下文和外推；
4. **GQA/MQA**：减少 KV cache，提升推理吞吐；
5. **无偏置**：减少参数，简化计算；
6. **FlashAttention**：把注意力显存从 $O(T^2)$ 降到 $O(T)$；
7. **MoE**：在总参数很大时保持每 token 计算量可控；
8. **量化**：int8/int4/fp8，降低推理显存。

### 14.3 一个 LLaMA 风格的 Decoder Layer

$$
h=x+\mathrm{MaskedSelfAttn}(\mathrm{RMSNorm}(x)),
$$

$$
\mathrm{out}=h+\mathrm{SwiGLU}(\mathrm{RMSNorm}(h)).
$$

没有 cross-attention，没有 encoder，只有因果自注意力和 FFN。这就是今天大多数开源 LLM 的基本单元。

---

## 15. 代码与公式对照

### 15.1 组件对照表

| 代码（`chapter2/code/transformer.py`） | 数学公式 | 说明 |
| --- | --- | --- |
| `MultiHeadAttention.wq/wk/wv` | $Q=XW_Q$ 等 | 三个投影 |
| `xq.view(...).transpose(1,2)` | 拆分为 $h$ 个头 | $(B,T,d)\to(B,h,T,d_k)$ |
| `scores = xq @ xk.transpose(2,3) / sqrt(head_dim)` | $QK^\top/\sqrt{d_k}$ | 打分 |
| `scores + mask` | $\tilde S=S+M$ | 因果/padding 掩码 |
| `F.softmax(scores, dim=-1)` | $A=\mathrm{softmax}(\tilde S)$ | 按行归一化 |
| `output = scores @ xv` | $O=AV$ | 加权求和 |
| `output.transpose(1,2).contiguous().view(...)` | $\mathrm{Concat}(\mathrm{head}_i)$ | 合并头 |
| `self.wo(output)` | $OW_O$ | 输出投影 |
| `LayerNorm.forward` | $\gamma(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$ | 层归一化 |
| `MLP.forward` | $W_2\sigma(W_1x)$ | 前馈网络 |
| `EncoderLayer.forward` | $x+\mathrm{Attn}(\mathrm{LN}(x))$ 等 | Pre-LN 残差 |
| `DecoderLayer.forward` | 掩码自注意力 + 交叉注意力 + FFN | 三个子层 |
| `PositionalEncoding` | $\sin/\cos$ | 正弦位置编码 |
| `Transformer.forward` | Embedding → Encoder → Decoder → LM Head | 整体前向 |

### 15.2 张量形状速查

```text
idx:            (B, T)
tok_emb:        (B, T, d)
pos_emb:        (B, T, d)
enc_out:        (B, T_s, d)
dec_in:         (B, T_t, d)
dec_out:        (B, T_t, d)
logits:         (B, T_t, V)
loss:           scalar
```

多头注意力内部：

```text
q,k,v:          (B, T, d)
xq,xk,xv:       (B, T, h*d_k)
view:           (B, T, h, d_k)
transpose(1,2): (B, h, T, d_k)
scores:         (B, h, T, T)
output:         (B, h, T, d_k)
transpose+view: (B, T, h*d_k)
wo:             (B, T, d)
```

### 15.3 常见 bug 清单

1. **忘记除以 $\sqrt{d_k}$**
   - 现象：训练初期 loss 震荡/不降，softmax 饱和。
   - 修复：`scores = q @ k.transpose(-2,-1) / math.sqrt(d_k)`。

2. **因果掩码对角线偏移**
   - `torch.triu(mask, diagonal=1)` 遮住未来；`diagonal=0` 会把当前 token 也遮住。
   - 现象：模型完全学不会，或只能看更早的信息。

3. **掩码 dtype/device 不匹配**
   - 现象：`RuntimeError: expected scalar type` 或 mask 不生效。
   - 修复：`mask = mask.to(scores.device, dtype=scores.dtype)`。

4. **fp16 下的 `-inf`**
   - 现象：loss 变 `nan`。
   - 修复：用 `torch.finfo(dtype).min` 或 `-1e4`。

5. **`transpose` 后直接 `view`**
   - 现象：报错 “view size is not compatible” 或结果错乱。
   - 修复：先 `.contiguous()` 再 `.view()`，或直接用 `.reshape()`。

6. **多头 reshape 顺序错误**
   - 必须 `view(B, T, h, d_k)` 再 `transpose(1,2)`；不能直接 `view(B, h, T, d_k)`，因为内存布局不对。

7. **Decoder 输入没有右移**
   - 训练时输入应是 `<BOS> y_1 ... y_{T-1}`，目标是 `y_1 ... y_T`；如果直接把目标当输入，会泄漏答案。

8. **loss 没有忽略 padding**
   - 修复：`ignore_index=-1`（或 padding id），并确保标签中 padding 位置设为该值。

9. **LayerNorm 的 epsilon 位置**
   - `std + eps` 与 `sqrt(var + eps)` 不同；PyTorch 的 `std` 默认无偏。严格实现时统一用 `sqrt(var + eps)`。

10. **权重共享 shape 不对**
    - `lm_head.weight = tok_emb.weight` 要求两者都是 $(V,d)$；不要转置错。

11. **推理时忘记 `model.eval()`**
    - Dropout 仍然开启，结果随机且不稳定。

12. **位置编码 buffer 不在正确 device**
    - 用 `register_buffer`，它会随 `model.to(device)` 自动迁移。

13. **交叉注意力的 Q/K/V 来源搞反**
    - $Q$ 来自 Decoder，$K,V$ 来自 Encoder；反过来会破坏信息流。

14. **Post-LN 没有 warmup**
    - 现象：训练早期 loss 爆炸。修复：加 warmup 或改用 Pre-LN。

15. **把注意力权重当成解释**
    - 注意力权重高不代表因果重要；需要用注意力 rollout、消融等更严格的方法。

---

## 16. 常见误区

1. **“Attention Is All You Need，所以 FFN 不重要。”**
   - FFN 占参数量的约 2/3，是模型容量和知识存储的主要来源。

2. **“头越多越好。”**
   - 头数有收益递减，且增加 KV cache/计算。很多头可以剪枝。

3. **“$d_k$ 越大越好。”**
   - 点积方差随 $d_k$ 增长，必须缩放；过大的 $d_k$ 还会增加计算。

4. **“位置编码只是小细节。”**
   - 去掉位置编码，模型连词序都无法区分；位置编码的形式直接影响长上下文能力。

5. **“Transformer 没有归纳偏置。”**
   - 它有置换等变性和位置编码带来的结构；只是比 CNN/RNN 弱。

6. **“Pre-LN 一定比 Post-LN 好。”**
   - Pre-LN 更稳定，但 Post-LN 在精细调参后可能略优；工程上 Pre-LN 更省心。

7. **“注意力权重就是解释。”**
   - 注意力只是信息路由的一种方式，权重高不等于因果贡献大。

8. **“层数越深越好。”**
   - 深层网络有退化问题，需要残差、归一化、初始化配合。

9. **“KV cache 不要钱。”**
   - 长上下文下 KV cache 可能比模型权重还大；GQA/MQA/量化都是为此。

10. **“Beam search 总比采样好。”**
    - 翻译/ASR 适合 beam；开放生成用 beam 会乏味、重复。

---

## 17. 练习与自测

**推导题**

1. 设 $q_i,k_i$ 独立、均值 0、方差 $\sigma^2$，证明 $\operatorname{Var}(q^\top k)=d_k\sigma^4$。如果均值不为 0，结论如何变化？
2. 证明 softmax 的 Jacobian 为 $J=\operatorname{diag}(p)-pp^\top$，并说明为什么它每行和为 0。
3. 证明多头注意力的“拼接再投影”与“多组独立投影”等价。
4. 证明正弦位置编码的内积只依赖 $m-n$。
5. 推导 LayerNorm 的 $\partial\hat x_i/\partial x_j$，并用 PyTorch autograd 验证。
6. 推导 Pre-LN 和 Post-LN 的梯度路径，解释为什么 Pre-LN 更稳定。
7. 推导交叉熵 + label smoothing 对 logits 的梯度。

**实现题**

8. 用 NumPy 实现 scaled dot-product attention，支持 causal mask 和 padding mask，并检查形状。
9. 实现一个 `MultiHeadAttention`，要求参数量与单头 $d_k=d$ 相同。
10. 实现 RoPE，并数值验证 $\tilde q_m^\top\tilde k_n$ 只依赖 $n-m$。
11. 实现 Pre-LN 和 Post-LN 两个版本，在小数据集上比较 loss 曲线。
12. 实现 KV cache，比较有/无 cache 的生成速度。
13. 实现 greedy、beam search、top-k、top-p 四种解码，并在同一个模型上比较输出。
14. 统计一个 Transformer 的参数量，和公式 $N(4d^2+2dd_{ff})+\cdots$ 对照。
15. 用注意力权重可视化，找出“前一个 token 头”和“归纳头”。

**思考题**

16. 如果去掉 FFN，只保留注意力，模型还能拟合非线性函数吗？为什么？
17. 为什么原论文用 Post-LN，而现代 LLM 用 Pre-LN？这是理论最优还是工程权衡？
18. 位置编码应该加在输入上，还是作用在注意力打分上？两种方式的优缺点是什么？
19. 长上下文的核心瓶颈是计算、显存还是位置外推？分别有哪些解决方案？
20. “Transformer 是图灵完备的”这个结论，对实际模型能力有什么意义和误导？

---

## 18. 参考文献与延伸阅读

**核心论文**

1. Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.
2. Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR.
3. Luong, M.-T., Pham, H., Manning, C. D. (2015). Effective Approaches to Attention-based Neural Machine Translation. EMNLP.

**归一化、残差与初始化**

4. He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
5. Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450.
6. Ioffe, S., Szegedy, C. (2015). Batch Normalization. ICML.
7. Santurkar, S. et al. (2018). How Does Batch Normalization Help Optimization? NeurIPS.
8. Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS.
9. Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML.
10. Glorot, X., Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.
11. He, K. et al. (2015). Delving Deep into Rectifiers. ICCV.

**位置编码与长上下文**

12. Shaw, P., Uszkoreit, J., Vaswani, A. (2018). Self-Attention with Relative Position Representations. NAACL.
13. Dai, Z. et al. (2019). Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context. ACL.
14. Su, J. et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864.
15. Press, O., Smith, N. A., Lewis, M. (2022). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. ICLR.
16. Raffel, C. et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5). JMLR.
17. Chen, S. et al. (2023). Extending Context Window of Large Language Models via Positional Interpolation. arXiv:2306.15595.
18. Peng, B. et al. (2024). YaRN: Efficient Context Window Extension of Large Language Models. ICLR.

**FFN、激活与 MoE**

19. Hendrycks, D., Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415.
20. Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202.
21. Geva, M. et al. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP.
22. Shazeer, N. et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR.

**训练、推理与工程**

23. Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.
24. Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). ICLR.
25. Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS.
26. Pope, R. et al. (2023). Efficiently Scaling Transformer Inference. MLSys.
27. Holtzman, A. et al. (2020). The Curious Case of Neural Text Degeneration (nucleus sampling). ICLR.
28. Fan, A., Lewis, M., Dauphin, Y. (2018). Hierarchical Neural Story Generation (beam search analysis). ACL.
29. Micikevicius, P. et al. (2018). Mixed Precision Training. ICLR.

**表达力、机制与可解释性**

30. Yun, C. et al. (2020). Are Transformers Universal Approximators of Sequence-to-Sequence Functions? ICLR.
31. Pérez, J., Barceló, P., Marinkovic, J. (2021). Attention Is Turing-Complete. JMLR.
32. Olsson, C. et al. (2022). In-context Learning and Induction Heads. Anthropic.
33. Michel, P., Levy, O., Neubig, G. (2019). Are Sixteen Heads Really Better than One? NeurIPS.
34. Elhage, N. et al. (2021). A Mathematical Framework for Transformer Circuits. Anthropic.
35. Jay Mody. An Intuition for Attention. https://jaykmody.com/blog/attention-intuition/

**中文延伸**

36. 邱锡鹏.《神经网络与深度学习》. 机械工业出版社.
37. 李沐. 《动手学深度学习》. 人民邮电出版社.
38. Datawhale. Happy-LLM 项目. https://github.com/datawhalechina/happy-llm

> **下一步**：第三章会把 Transformer 的三种用法（Encoder-only、Encoder-Decoder、Decoder-only）展开成 BERT、T5、GPT 等预训练语言模型；第五章会用这套组件手搭一个 LLaMA。建议在进入第三章前，先把本章 §2.4、§6.3、§8.4 三处推导自己写一遍。



