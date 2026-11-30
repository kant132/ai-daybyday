# 第五章 补充资料：从零搭建 LLaMA2，再把它训出来

> **一句话**：这一章不是讲新概念，而是把前四章的符号**落成可以 `python xxx.py` 的代码**——用 803 行 PyTorch 复刻一个 LLaMA2 结构的 215M 小模型，自己训一个 6144 词表的 BPE tokenizer，然后在 10B 级中文语料上真跑一遍预训练和 SFT。

前三章是"读懂别人的模型"，第四章是"知道该怎么训"，第五章是"自己写一遍"。写一遍的价值在于：所有在前几章被含糊带过的地方（RoPE 到底转了什么、GQA 省的是显存还是算力、loss mask 的错位一格、padding 与 EOS 的关系）都必须给出确定答案，否则代码跑不起来。

---

## 0. 这一章要交付什么

### 0.1 三个产物

| 产物 | 文件 | 大小 | 作用 |
| --- | --- | --- | --- |
| 模型代码 | `code/k_model.py`（803 行） | — | LLaMA2 结构的完整实现 + 三种解码 |
| 分词器 | `code/tokenizer_k/` | 词表 6144 | 中文为主的 BPE，ChatML 模板 |
| 权重 | `pretrain_1024_18_6144.pth`、`sft_*.pth` | 各约 0.43 GB（bf16） | 基座模型与指令模型 |

### 0.2 三节的分工

| 节 | 做什么 | 输入 | 输出 | 这一节的真正难点 |
| --- | --- | --- | --- | --- |
| 5.1 | 写模型结构 | 超参 | 能前向、能生成的 `Transformer` | RoPE 的复数视角、GQA 的 `repeat_kv`、形状对齐 |
| 5.2 | 训 tokenizer | 原始文本 | `tokenizer.json` + 两个配置 | 字节级 BPE、特殊 token、chat template |
| 5.3 | 训模型 | token 序列 | 基座 + SFT 权重 | X/Y 错位、loss mask、梯度累积、显存 |

### 0.3 建议读法

```text
先跑通（§8 四条命令，用作者放出的权重）
   │
   ▼
再逐模块读码（§2 结构 → §3 形状 → §4 生成）
   │  每个模块手算一次形状
   ▼
再算账（§1 参数量、§7 显存与吞吐）
   │  账对不上说明理解有洞
   ▼
最后改（§13 练习：加 KV cache、改 packing、换 GQA 头数）
```

### 0.4 读码地图

| 正文小节 | 代码位置 | 本文对应 |
| --- | --- | --- |
| 5.1.1 超参 | `k_model.py` 14–44 | §1、§2.0 |
| 5.1.2 RMSNorm | `k_model.py` 46–66 | §2.1 |
| 5.1.3 RoPE / GQA | `k_model.py` 68–248 | §2.2、§2.3 |
| 5.1.4 MLP | `k_model.py` 250–273 | §2.4 |
| 5.1.5 DecoderLayer | `k_model.py` 276–307 | §2.6 |
| 5.1.6 Transformer | `k_model.py` 309–459 | §3 |
| 生成 | `k_model.py` 462–774 | §4 |
| 5.2 tokenizer | `train_tokenizer.py` | §5 |
| 5.3.3 Dataset | `dataset.py` | §6 |
| 5.3.4 预训练 | `ddp_pretrain.py` | §7 |

---

## 1. 先把账算清：215M 到底是哪些参数

正文里出现三个数：**82,594,560**（5.1.6 的测试输出）、**215.127M**（训练日志）、"**八千万参数**"（5.3 开头）。三个数都不是错的，但它们对应**两套配置**。先把这件事算明白，后面所有显存、FLOPs、时间才有依据。

### 1.1 记号

| 符号 | 含义 | 本章取值 |
| --- | --- | --- |
| $d$ | 模型维度 `dim` | 1024 |
| $L$ | 层数 `n_layers` | 18 |
| $n_h$ | 注意力头数 `n_heads` | 16 |
| $n_{kv}$ | KV 头数 `n_kv_heads` | 8 |
| $d_h$ | 每头维度 $d/n_h$ | 64 |
| $h$ | MLP 中间维度 `hidden_dim` | 2752 |
| $V$ | 词表大小 | 6144 |

### 1.2 逐组件数参数

**（1）注意力层**。四个矩阵，全部无 bias：

$$
\underbrace{d\times d}_{W_Q}
+\underbrace{d\times (n_{kv}d_h)}_{W_K}
+\underbrace{d\times (n_{kv}d_h)}_{W_V}
+\underbrace{d\times d}_{W_O}.
$$

因为 $n_{kv}d_h = 8\times64 = 512 = d/2$，所以：

$$
d^2+\frac{d^2}{2}+\frac{d^2}{2}+d^2 = 3d^2 = 3\,145\,728.
$$

**如果是普通 MHA**（$n_{kv}=n_h=16$），就是 $4d^2$。GQA 在这里省下的是 $d^2 = 1\,048\,576$ 个参数，占整层注意力参数的 25%。

**（2）MLP 层**。三个矩阵：

$$
3\,d\,h = 3\times1024\times2752 = 8\,454\,144.
$$

**（3）两个 RMSNorm**。每个只有 $d$ 个缩放参数：

$$
2d = 2048.
$$

**（4）单层合计**：

$$
3d^2+3dh+2d = 3\,145\,728+8\,454\,144+2\,048 = 11\,601\,920.
$$

**（5）整体**：

$$
N = L(3d^2+3dh+2d) + Vd + d.
$$

最后那个单独的 $d$ 是末尾的 `self.norm`；$Vd$ 是词嵌入，**并且和输出层共享**（`tok_embeddings.weight = output.weight`），所以只算一次。

代入：

$$
N = 18\times11\,601\,920 + 6\,291\,456 + 1024 = 208\,834\,560 + 6\,291\,456 + 1\,024 = 215\,127\,040.
$$

$$
\frac{215\,127\,040}{10^6} = 215.127\text{ M}.
$$

和训练日志里的 `215.127 百万` **完全对上**。这说明代码没有偷偷多算或少算参数——这类"账能对上"的核对，比读十遍代码更能确认自己理解对了。

### 1.3 那 82.59M 是哪来的

`ModelConfig` 的**默认值**是 `dim=768, n_layers=12`（5.1.6 的测试代码直接用了默认值）。重算：

$$
h = 4\times768\times\tfrac{2}{3} = 2048,
$$

$$
N = 12\times(3\times768^2+3\times768\times2048+2\times768)+6144\times768+768 = 82\,594\,560.
$$

所以：

| 数字 | 配置 | 出现在哪 |
| --- | --- | --- |
| 82.59M | $d=768, L=12$（默认值） | 5.1.6 单元测试 |
| 215.13M | $d=1024, L=18$（训练脚本显式传参） | 5.3 实际训练 |

5.3 开头写"训练一个八千万参数的 LLM"，是把测试时的数当成了训练时的数。**真正训的是 215M。**

### 1.4 参数都花在哪了

| 组件 | 参数量 | 占比 |
| --- | --- | --- |
| 18 层注意力 | 56,623,104 | 26.3% |
| 18 层 MLP | 152,174,592 | 70.7% |
| 18 层 RMSNorm | 36,864 | 0.02% |
| 词嵌入（共享） | 6,291,456 | 2.9% |
| 末尾 norm | 1,024 | 0.00% |
| 合计 | 215,127,040 | 100% |

这条比例（**MLP 约占七成**）和主流 Decoder-only 模型一致，也是"MoE 把 MLP 换成专家"能省算力的原因：要动的就是这块最大的。

### 1.5 每个 token 要多少算力

前向每个 token 的 FLOPs 约等于 $2N$（每个参数一次乘加 = 2 FLOPs）。逐项更准一些（单层、单 token，前向）：

| 项 | 公式 | 数值 |
| --- | --- | --- |
| QKV + O 投影 | $6d^2$ | 6.29 M |
| 注意力核心（$T=512$） | $4Td$ | 2.10 M |
| MLP | $6dh$ | 16.91 M |
| 单层合计 | | 25.30 M |

$$
18\times25.30\text{ M} + \underbrace{2dV}_{\text{输出头}} = 455\text{ M} + 12.6\text{ M} \approx 468\text{ M FLOPs/token}.
$$

训练要乘 3（前向 + 对输入的梯度 + 对参数的梯度），约 **1.4 GFLOP/token**。和粗略公式 $6N = 6\times215\text{ M} = 1.29$ GFLOP 基本一致。

**顺便得到一个判据**：注意力核心项 $4Td$ 与投影项 $6d^2$ 相等时

$$
T^{*} = \frac{6d^2}{4d} = 1.5d = 1536.
$$

也就是说，**上下文短于 1536 时，注意力不是算力瓶颈，投影和 MLP 才是**。这解释了为什么小模型在 512 上下文下，"优化注意力"几乎没用，"优化 MLP 和减少 padding"才有用。

### 1.6 显存四本账（沿用第四章的框架）

| 账 | 内容 | 215M 的数值 |
| --- | --- | --- |
| 权重 | bf16 参数 | $215\text{ M}\times2 = 0.43$ GB |
| 梯度 | bf16 梯度 | 0.43 GB |
| 优化器 | fp32 主权重 + Adam $m,v$ | $215\text{ M}\times12 = 2.58$ GB |
| 激活 | 与 batch、序列长度成正比 | 见下 |

模型状态合计 $215\text{ M}\times16 = 3.44$ GB。激活粗算（$B=4$, $T=512$，每层约 10 个 $BTd$ 张量）：

$$
18\times4\times512\times1024\times10\times2\text{ 字节} \approx 0.75\text{ GB}.
$$

加上 logits（$4\times512\times6144\times4$ 字节 $\approx 50$ MB）、CUDA 上下文（约 1 GB）和碎片，**7 GB 左右**——和正文"batch 为 4 只需要 7G 显存"对得上。这一条也间接验证了 16 字节/参数的账是对的。

---

## 2. 结构：LLaMA2 相对 GPT-2 换了什么

### 2.0 六处替换总表

| 组件 | GPT-2 | LLaMA2 | 换来什么 | 代价 |
| --- | --- | --- | --- | --- |
| 归一化 | LayerNorm | **RMSNorm** | 省均值计算与 bias，快约 10% | 表达力略降 |
| 位置 | 可学习绝对位置 | **RoPE** | 内积只依赖相对位移 | 实现绕、外推要调 |
| FFN 激活 | GELU | **SwiGLU** | 同参数下效果更好 | 三个矩阵，显存多一份 |
| 注意力 | MHA | **GQA**（34B/70B） | KV cache 减 4–8 倍 | 质量略降 |
| 线性层 | 有 bias | **无 bias** | 参数更少、更稳 | 无 |
| 输出层 | 独立 | **与嵌入共享** | 省 $Vd$ 参数 | 嵌入被两种梯度拉扯 |

本章的 215M 模型把六条**全部用上**（包括 GQA，虽然 LLaMA2-7B 本身没用），所以它是一个"结构上更接近 70B"的教学模型。

### 2.1 RMSNorm

#### 公式在说什么

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2+\epsilon}}\odot\gamma .
$$

分母是**均方根**（root mean square）：先把每维平方、取平均、开方。分子的 $x$ 是整个向量。所以它只做一件事：**把这个向量的长度缩放到 1 附近**，方向完全不变。

#### 和 LayerNorm 的差别

LayerNorm：

$$
\operatorname{LN}(x) = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\odot\gamma+\beta .
$$

| 项 | LayerNorm | RMSNorm |
| --- | --- | --- |
| 减均值 $\mu$ | 要 | **不要** |
| 除标准差 $\sigma$ | 要 | 除均方根 |
| 缩放 $\gamma$ | 有 | 有 |
| 平移 $\beta$ | 有 | **没有** |
| 计算量 | 两次 reduce | 一次 reduce |

**手算对比**。设 $x=[3,4]$：

| | 步骤 | 结果 |
| --- | --- | --- |
| LN | $\mu=3.5,\ \sigma=0.5$，$(x-\mu)/\sigma$ | $[-1,\ 1]$ |
| RMS | $\text{mean}(x^2)=12.5$，$\sqrt{}=3.5355$，$x/3.5355$ | $[0.849,\ 1.131]$ |

差别一眼可见：LN 把向量**压到零均值**，RMS 保留了"整体偏向正"这个信息。LLaMA 认为在 Pre-Norm 残差结构里，这个均值信息由残差通路携带，不必在 norm 里管，所以砍掉。

#### 代码里的三个细节

```python
def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def forward(self, x):
    output = self._norm(x.float()).type_as(x)
    return output * self.weight
```

1. **`x.float()`**：bf16 的尾数只有 8 位，$x^2$ 在 $|x|$ 较大时会丢精度，甚至上溢（bf16 上限约 $3.4\times10^{38}$，平方后 $10^{77}$ 就 inf 了）。先升到 fp32 算完再降回来，是标准做法。
2. **`rsqrt`**：$1/\sqrt{\cdot}$ 的硬件指令，比 `1/torch.sqrt(...)` 快且数值更稳。
3. **`eps` 放在根号内**：$\sqrt{\text{ms}+\epsilon}$ 与 $\sqrt{\text{ms}}+\epsilon$ 数值上几乎一样，但前者保证分母恒正。

#### 边界

RMSNorm **不是"更强"**，而是"在这个位置够用且更便宜"。如果输入分布严重偏移（比如某些层的激活均值远离 0），少一次中心化会让后续线性层多承担一点偏移补偿。这不是理论保证，是工程经验；换到 Post-Norm 或很深的网络，收益不一定成立。

### 2.2 RoPE：旋转位置编码

#### 它要解决什么

注意力本身是**置换等变**的：打乱 token 顺序，输出只是跟着打乱。所以位置信息必须**人为注入**。GPT-2 的做法是学一张位置嵌入表 $P\in\mathbb{R}^{T\times d}$，加到词嵌入上。问题有两个：

1. 表长固定，超过 $T$ 就没有位置可用；
2. 学到的位置是**绝对**的，模型很难从"第 3 位"和"第 5 位"推出"相距 2"。

RoPE 的目标很明确：**让注意力分数只依赖两个 token 的相对距离 $n-m$，与它们各自在哪无关。**

#### 二维情形：一次旋转

把一对维度 $(x_1,x_2)$ 看成平面上的向量，位置 $m$ 处旋转角度 $m\theta$：

$$
R(m\theta)\begin{pmatrix}x_1\\x_2\end{pmatrix}
=\begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix}
\begin{pmatrix}x_1\\x_2\end{pmatrix}.
$$

对 query 用位置 $m$、key 用位置 $n$，注意力分数是内积：

$$
\langle R(m\theta)q,\ R(n\theta)k\rangle
= q^{\top}R(m\theta)^{\top}R(n\theta)\,k .
$$

关键恒等式：**旋转矩阵的转置等于反向旋转**，$R(\alpha)^{\top}=R(-\alpha)$，且 $R(-\alpha)R(\beta)=R(\beta-\alpha)$。所以

$$
\langle R(m\theta)q,\ R(n\theta)k\rangle
= q^{\top}R\big((n-m)\theta\big)k .
$$

**右边只出现 $n-m$。** 这就是 RoPE 的全部秘密：位置信息被"转"进向量里，但内积只看相对差。

#### 手算一次

取 $\theta=1$ 弧度，$q=(1,0)$，$k=(1,0)$，$m=0$，$n=1$：

| 步骤 | 计算 | 结果 |
| --- | --- | --- |
| $R(0)q$ | 不转 | $(1,0)$ |
| $R(1)k$ | $(\cos1,\sin1)$ | $(0.5403,\ 0.8415)$ |
| 内积 | $1\times0.5403+0\times0.8415$ | $0.5403$ |

而 $\cos(1)=0.5403$。也就是说，**同一对向量在不同距离上的相似度，正好是 $\cos((n-m)\theta)$**：距离 0 时是 1，距离 $\pi/(2\theta)$ 时降到 0，距离 $\pi/\theta$ 时变成 $-1$。位置差被编码成了"相似度的相位"。

#### 多维：一组一个频率

$d_h=64$ 的头维度被分成 **32 组**，每组两维，用不同频率：

$$
\omega_i = 10000^{-2i/d_h},\qquad i=0,1,\dots,31 .
$$

| 组 $i$ | $2i/d_h$ | $\omega_i$ | 周期 $2\pi/\omega_i$（token） |
| --- | --- | --- | --- |
| 0 | 0 | 1.000 | 6.3 |
| 1 | 0.031 | 0.750 | 8.4 |
| 8 | 0.250 | 0.100 | 63 |
| 16 | 0.500 | 0.010 | 628 |
| 24 | 0.750 | 0.001 | 6.3k |
| 31 | 0.969 | $1.33\times10^{-4}$ | 47k |

读法：

- **高频组**（周期 6–60）在 512 上下文里转很多圈，负责区分**邻近** token；
- **低频组**（周期 628 以上）在 512 内连一圈都转不满，角度很小但**单调增长**，负责提供全局的粗略定位。

两者合起来，相当于给每个位置一个 32 维的"相位指纹"。位置 0 是全 1（所有 $\cos 0=1$），位置越远，高频维先乱、低频维后乱。

#### 代码逐行

```python
freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
```

`arange(0, 64, 2)` 给出 $0,2,\dots,62$，除以 64 得 $0,0.031,\dots,0.969$，取 $10000$ 的负幂——正是上表的 $\omega_i$。

```python
freqs = torch.outer(t, freqs)          # (T, 32)
freqs_cos, freqs_sin = torch.cos(freqs), torch.sin(freqs)
```

得到两张 $(T,32)$ 表：位置 $m$ 那一行就是 $(\cos m\omega_i)_i$。**只算一次，注册成 buffer**，不参与梯度。

```python
xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
```

把最后一维 64 **按相邻两维配对**切成实部/虚部：$(x_0,x_1),(x_2,x_3),\dots$。然后

```python
xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
```

正是旋转矩阵的展开。最后 `stack + flatten(3)` 把实虚部拼回去。

> **注意变体**：本代码用**相邻两维配对**（Meta 官方实现、GPT-NeoX 风格）。HuggingFace 的 `LlamaRotaryEmbedding` 用 `rotate_half`，配对的是**前后半**（第 $i$ 维配第 $i+d_h/2$ 维）。两者是同一族旋转的不同排布，**权重不能直接互换**，HF 的转换脚本里有一步 `permute` 专门处理。自己复现时混用，位置信息会错乱，而且 loss 不会报错，只是学得慢——这是最难查的一类 bug。

#### 边界

RoPE 编码的是**相对位置**，不是"理解语序"。它对"谁在谁前面"这种方向信息，只通过注意力分数随 $n-m$ 的变化间接体现。另外，超出训练长度后高频维会"转回原处"（混叠），所以**扩上下文必须改 `theta`（如 Llama 3 的 500000）或做位置插值**，不能直接把 `max_seq_len` 调大。

### 2.3 GQA：省的是显存，不是算力

#### 三种注意力

| 方案 | Q 头数 | KV 头数 | 每组 KV 服务几个 Q | 代表 |
| --- | --- | --- | --- | --- |
| MHA | 16 | 16 | 1 | GPT-2、LLaMA2-7B/13B |
| MQA | 16 | 1 | 16 | PaLM、Falcon |
| GQA | 16 | 8 | 2 | LLaMA2-34B/70B、本章 |

`repeat_kv` 就是把 8 个 KV 头**复制 2 份**变成 16 个，形状：

$$
(B,T,8,64)\ \xrightarrow{\ \text{expand+reshape}\ }\ (B,T,16,64).
$$

```python
x[:, :, :, None, :].expand(bs, slen, 8, 2, 64).reshape(bs, slen, 16, 64)
```

`expand` 不复制内存（只是改 stride），但后面 `.reshape` 会**真的物化**一份，所以这一步仍然要占显存。真正省显存的地方是**推理时的 KV cache**：缓存里只存 8 个头，不用复制。

#### KV cache 的账

每个 token、每层要缓存 K 和 V 两份：

$$
2\times n_{kv}\times d_h\times \text{字节数}.
$$

| 模型 | 配置 | 每 token 每层 | 每 token | 4k 上下文 |
| --- | --- | --- | --- | --- |
| 本章 215M（GQA 8/16） | 18 层, 8 头, 64 维 | 2 KB | 36 KB | 18 MB |
| 同模型若用 MHA | 16 头 | 4 KB | 72 KB | 36 MB |
| LLaMA2-7B（MHA） | 32 层, 32 头, 128 维 | 16 KB | 512 KB | 2 GB |
| LLaMA2-70B（GQA 8/64） | 80 层, 8 头, 128 维 | 4 KB | 320 KB | 1.3 GB |

对 7B 来说，4k 上下文的 KV cache 有 2 GB，和权重（14 GB）比不算大；但到 32k 上下文就是 16 GB，而且每生成一个 token 都要把整份 cache 读一遍——**瓶颈从算力变成显存带宽**。GQA 把这份带宽需求直接除以 4。

#### 为什么说"不省算力"

注意力核心的计算量是

$$
2\times \underbrace{T}_{\text{query}}\times \underbrace{T}_{\text{key}}\times \underbrace{d}_{\text{总头维}}\times 2 ,
$$

其中 $d = n_h d_h$ 由 **Q 的头数**决定，与 KV 头数无关。`repeat_kv` 之后 K 已经是 16 个头，矩阵乘的规模不变。所以：

> **GQA 省的是 KV cache 的显存和读取带宽，不是 FLOPs。**

#### 边界

KV 头越少，压缩越狠，质量损失越大。MQA（1 个头）在 7B 量级会明显掉点；8 个头是"省 4 倍、几乎不掉点"的经验折中。本章把 16 头压到 8 头（只省 2 倍），是教学上为了展示 `n_rep=2` 的形状变化。

### 2.4 SwiGLU：为什么 hidden_dim 是 2752 而不是 4096

#### 公式

普通 FFN：

$$
\operatorname{FFN}(x)=W_2\,\sigma(W_1x).
$$

SwiGLU 多一个"门"：

$$
\operatorname{SwiGLU}(x)=W_2\big(\operatorname{Swish}(W_1x)\odot W_3x\big),
\qquad \operatorname{Swish}(z)=z\,\sigma(z).
$$

`W3` 那条支路不做激活，直接当门控：**它决定每条通道放行多少**。

#### 2/3 这个系数的来历

普通 FFN 的参数是 $2d\cdot 4d = 8d^2$。SwiGLU 有三个矩阵，参数是 $3dh$。要让两者相等：

$$
3dh = 8d^2 \;\Longrightarrow\; h = \frac{8}{3}d = \frac{2}{3}\cdot 4d .
$$

所以代码里：

```python
hidden_dim = 4 * dim          # 4096
hidden_dim = int(2 * hidden_dim / 3)   # 2730
hidden_dim = multiple_of * ceil(hidden_dim / multiple_of)   # 2752
```

第三步把 2730 上取整到 64 的倍数（2752），因为 GPU 上矩阵维度对齐到 64/128 才有好的 tensor core 利用率。代价是参数比理论值多 $3d\times22 \approx 67$ K，可忽略。

#### 为什么这样更好

三个解释，从弱到强：

| 解释 | 说法 | 可靠性 |
| --- | --- | --- |
| 门控 | 两条支路相乘，相当于输入相关的特征选择 | 直觉，难验证 |
| 平滑 | Swish 处处可导（ReLU 在 0 处不可导） | 事实，但影响小 |
| 实测 | PaLM/LLaMA 系列在大规模上稳定优于 GELU FFN | 经验结论 |

**它不是一个有证明的优势**，是"同参数预算下实验更好"的工程选择。写论文时不能说"因为门控所以更强"。

### 2.5 残差缩放初始化

```python
for pn, p in self.named_parameters():
    if pn.endswith('w3.weight') or pn.endswith('wo.weight'):
        torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))
```

只对 **`wo`（注意力的输出投影）** 和 **`w3`（MLP 的门控支路）** 缩小初始化。为什么是这两个？

因为它们是**写回残差流**的路径。残差是

$$
x_{l+1} = x_l + F_l(x_l),
$$

$L$ 层之后，$x$ 的方差大致按 $1+L\cdot\text{Var}(F)$ 增长。如果每个 $F$ 的方差都是 1，深层残差流的数值会爆。把写回路径的初始方差除以 $2L$，让"新增项"在初期很小，残差流以恒等映射为主。GPT-2 论文里就是这么做的。

**边界**：这是初始化技巧，不是训练动力学定理。层数、学习率、归一化位置变了，最优系数也会变（有些实现用 $1/\sqrt{L}$，有些用 $1/\sqrt{2L}$）。

### 2.6 Pre-Norm 与 DecoderLayer

```python
h = x + self.attention(self.attention_norm(x), ...)
out = h + self.feed_forward(self.ffn_norm(h))
```

归一化放在**子层之前**，残差是"干净"的直通路。对比 Post-Norm（`norm(x + F(x))`）：

| | Pre-Norm | Post-Norm |
| --- | --- | --- |
| 残差通路上有无 norm | 无 | 每层都有 |
| 梯度回传 | 一路乘加，几乎不衰减 | 每层穿一次 norm 的雅可比 |
| 深层可训性 | 好，不需要 warmup 也能训 | 差，原论文必须 warmup |
| 表达力 | 略弱（norm 不在残差上） | 略强 |
| 代表 | GPT-2/3、LLaMA | 原始 Transformer、BERT |

梯度为什么更顺，可以看一条路径：从第 $L$ 层损失回传到第 1 层，Pre-Norm 有一条**只经过加法**的路径，梯度是 $\prod (I + J_{F_l})$ 展开后的恒等项，永远不会整体消失；Post-Norm 的对应路径每层都要穿一次 $\partial\,\mathrm{norm}/\partial x$，连乘容易衰减。

代价是"深度的表达力"要靠最后再补一次 norm（`self.norm`）来收口，这就是为什么 LLaMA 在最后一层之后还有一个 RMSNorm。

---

## 3. 一次前向：把形状走一遍

以 $B=1,\ T=50$（正文测试）和 $B=64,\ T=512$（训练）两种规模对照。记 $n_h=16$，$n_{kv}=8$，$d_h=64$，$V=6144$。

### 3.1 形状表

| 步骤 | 操作 | 形状（B=64, T=512） |
| --- | --- | --- |
| 输入 | `tokens` | $(64,512)$ |
| 嵌入 | `tok_embeddings` | $(64,512,1024)$ |
| Q | `wq` | $(64,512,1024)$ → view $(64,512,16,64)$ |
| K | `wk` | $(64,512,512)$ → view $(64,512,8,64)$ |
| V | `wv` | $(64,512,512)$ → view $(64,512,8,64)$ |
| RoPE | 只改 Q、K | 形状不变 |
| 复制 KV | `repeat_kv(...,2)` | $(64,512,16,64)$ |
| 换轴 | `transpose(1,2)` | $(64,16,512,64)$ |
| 分数 | $QK^{\top}/\sqrt{64}$ | $(64,16,512,512)$ |
| 加权 | $\operatorname{softmax}(S)V$ | $(64,16,512,64)$ |
| 合并头 | `transpose + view` | $(64,512,1024)$ |
| 输出投影 | `wo` | $(64,512,1024)$ |
| 末 norm | `norm` | $(64,512,1024)$ |
| logits | `output` | $(64,512,6144)$ |

### 3.2 三个容易忽略的点

**（1）分数矩阵是真正的显存大户。** $(64,16,512,512)$ 的 bf16 是

$$
64\times16\times512\times512\times2 = 537\text{ MB}.
$$

18 层如果都保留（反向要用），就是 9.7 GB。所以**必须用 Flash Attention**：它不物化这个矩阵，用分块 + 在线 softmax 边算边扔。代码里 `self.flash = hasattr(F, 'scaled_dot_product_attention')` 就是在做这个选择——这不是"优化选项"，是"能不能在单卡跑起来"的分界线。

**（2）logits 也不小。** $(64,512,6144)$ 的 fp32 是 805 MB。训练时对全部位置算 logits 是必要的（每个位置都是监督信号），但推理时只算最后一个位置（代码里的 `h[:, [-1], :]`），直接从 805 MB 降到 1.5 MB。这就是"训练和推理的显存曲线完全不同"的原因。

**（3）输出形状会随 `targets` 变化。**

```python
if targets is not None:
    logits = self.output(h)          # (B,T,V)
else:
    logits = self.output(h[:, [-1], :])   # (B,1,V)
```

这不是 bug，是省算力。但它意味着**你不能直接拿 `model(x)` 的输出去做逐位置评估**——要逐位置，得传一个假的 `targets`。正文测试里打印 `[1, 1, 6144]` 就是这个分支的结果。

### 3.3 注意力分数为什么除以 $\sqrt{d_h}$

$q\cdot k$ 的每一项是 $d_h$ 个独立乘积之和。若 $q_i,k_i$ 独立、均值 0、方差 1，则

$$
\operatorname{Var}\Big(\sum_{i=1}^{d_h}q_ik_i\Big)=d_h .
$$

标准差是 $\sqrt{64}=8$。softmax 对输入尺度极敏感：logits 的标准差是 8 时，最大值和次大值常常差十几个单位，softmax 直接退化成 one-hot，梯度几乎为 0。除以 $\sqrt{d_h}$ 把标准差拉回 1。这一条在第二章已经推过，这里只是确认代码里 `math.sqrt(self.head_dim)` 用的是 **$d_h=64$**，不是 $d=1024$——写错这个是最常见的复现失败原因之一。

---

## 4. 生成：从 logits 到文本

### 4.1 四种解码

| 策略 | 怎么做 | 特点 | 适用 |
| --- | --- | --- | --- |
| 贪心 | 每步取 argmax | 确定、易重复 | 短答案、评测 |
| 温度采样 | logits$/T$ 后 softmax 采样 | 可控多样性 | 对话、创作 |
| top-k | 只在前 $k$ 个里采样 | 砍掉长尾垃圾 | 通用 |
| top-p（核采样） | 取累积概率 $\ge p$ 的最小集合 | 自适应候选数 | 通用 |
| 束搜索 | 保留 $b$ 条路径，取总概率最高 | 更"像标准答案" | 翻译、摘要 |

### 4.2 温度到底在做什么（手算）

设某步 logits 为 $[2,1,0]$：

| $T$ | 缩放后 | softmax | 说明 |
| --- | --- | --- | --- |
| 1.0 | $[2,1,0]$ | $[0.665,\ 0.245,\ 0.090]$ | 原始分布 |
| 0.5 | $[4,2,0]$ | $[0.867,\ 0.117,\ 0.016]$ | 更尖，接近贪心 |
| 2.0 | $[1,0.5,0]$ | $[0.507,\ 0.307,\ 0.186]$ | 更平，更随机 |

注意 $T\to0$ 时不是"取最大值"，而是**极限**趋近 one-hot；代码里用 `temperature == 0.0` 特判走 argmax，是为了避免除零。

### 4.3 没有 KV cache 的代价

代码注释自己承认："效率较低的采样版本，没有使用键 k/v cache"。

每生成一个 token，都把**整条序列**重新前向一次：

| 生成长度 $T$ | 累计前向 token 数 | 相对开销 |
| --- | --- | --- |
| 128 | $1+2+\dots+128 = 8256$ | 约 $T^2/2$ |
| 512 | 131,328 | 约 $T^2/2$ |
| 2048 | 2.1 M | 约 $T^2/2$ |

有 KV cache 时，每步只前向 **1 个**新 token，累计是 $T$ 次单 token 前向。所以无 cache 是 $T(T+1)/2$ 次，有 cache 是 $T$ 次，**比值约 $T/2$**——$T=512$ 时是 256 倍。

对本章模型，设 prompt 只有 5 个 token、生成 120 个 token：无 cache 要做

$$
\sum_{i=0}^{119}(5+i) = 120\times5 + \frac{120\times119}{2} = 7{,}740
$$

次单 token 等价前向；有 cache 只要 $5+120=125$ 次，约 62 倍。这就是"小模型也觉得慢"的真正原因。

### 4.4 KV cache 怎么写（练习会用到）

```python
# 第一步：prefill，把整个 prompt 过一遍，存下每层的 K,V
# 之后每步：只输入新 token，把新的 K,V 拼到缓存末尾
k = torch.cat([cache_k, k_new], dim=2)
v = torch.cat([cache_v, v_new], dim=2)
# 注意位置：新 token 的 RoPE 角度要用它的绝对位置，不是 0
```

两个必须改的地方：

1. **RoPE 的起点**：`freqs_cos[start:start+1]`，`start` 是已生成长度；
2. **注意力掩码**：新 token 要能看到全部缓存（因果性由"只追加"天然保证），但 padding 位置仍要屏蔽。

### 4.5 左 padding 与 RoPE 的位置错位

这是本代码里最隐蔽的一个问题。`generate` 支持 `attention_mask`，会把左 padding 的行重排成"右对齐"：

```python
packed_idx[row, max_len - valid_len:] = valid_tokens
```

但 RoPE 用的是**绝对下标** $0,1,\dots,T-1$，不读 mask。于是：

| 行 | 有效长度 | 第一个真实 token 的位置 |
| --- | --- | --- |
| A | 10 | 0 |
| B | 6 | 4 |

**同一个 prompt，在 batch 里的位置会随"同批最长序列"变化**，生成结果因此不可复现。单条（batch=1）生成不受影响，所以作者的脚本没问题；一旦改成批量生成就会踩到。

正确做法是显式算 `position_ids`：

$$
\text{pos}_t = \Big(\sum_{s\le t} m_s\Big)-1 ,
$$

$m$ 是 mask。然后把 `freqs_cos` 按 `pos` 去索引，而不是按 `arange(T)`。

### 4.6 束搜索代码的两个瑕疵

| 问题 | 现象 | 修法 |
| --- | --- | --- |
| 每步对所有 beam 重新全量前向 | 慢 $b$ 倍，且没有 cache | 用 batch 维承载 beam + KV cache |
| 分数不按长度归一化 | 倾向短句（对数概率越加越负） | 除以 $(\text{len})^{\alpha}$，$\alpha\approx0.6$–$1.0$ |

第二个是束搜索的经典坑：$\log P$ 是负数累加，长序列天然分低，不做长度惩罚就会**系统性偏向早停**。

---

## 5. Tokenizer：6144 个 token 是怎么来的

### 5.1 为什么不用"按词切"

| 方案 | 优点 | 致命问题 |
| --- | --- | --- |
| 按词 | 直观、序列短 | 中文没有空格；OOV 无解；词表爆炸 |
| 按字符 | 无 OOV、词表极小 | 序列太长（英文 1 字符 1 token） |
| 子词（BPE） | 折中：常见词整块、罕见词拆开 | 需要训练 |

### 5.2 BPE 的训练循环

```text
1. 把所有文本拆成最小单位（这里是最小单位 = 字节）
2. 统计所有相邻对 (a,b) 的频次
3. 合并频次最高的一对，加入词表
4. 用新词表重新表示语料
5. 重复 2–4，直到词表达到目标大小
```

### 5.3 手算 6 次合并

语料（`_` 表示词尾）：

| 词 | 频次 |
| --- | --- |
| `low_` | 10 |
| `lower_` | 2 |
| `newest_` | 6 |
| `widest_` | 3 |

初始是字符序列。统计相邻对：

| 对 | 频次 | 对 | 频次 |
| --- | --- | --- | --- |
| `l o` | 12 | `e s` | 9 |
| `o w` | 12 | `s t` | 9 |
| `w e` | 8 | `t _` | 9 |
| `n e` | 6 | `e w` | 6 |
| `w i` | 3 | `i d` | 3 |
| `d e` | 3 | `e r` | 2 |

第一轮最高是 **12**（`l o` 和 `o w` 并列）。顺带说一句：本语料里 9 这一档有 `e s`、`s t`、`t _` **三个并列**，HF 的实现按 token id 字典序打破平局——这就是为什么"同样的语料，不同实现的合并顺序可能不同"，最终词表通常接近但不完全相同。

按频次依次合并：

| 步骤 | 合并 | 频次 | 之后的变化 |
| --- | --- | --- | --- |
| 1 | `l o` → `lo` | 12 | `low_` 变 `lo w _` |
| 2 | `lo w` → `low` | 12 | `low_` 变 `low _` |
| 3 | `low _` → `low_` | 10 | 三个 `low` 词共享前缀 |
| 4 | `e s` → `es` | 9 | `newest_` 变 `n e w es t _` |
| 5 | `es t` → `est` | 9 | `newest_` 变 `n e w est _` |
| 6 | `est _` → `est_` | 9 | `newest_` 变 `n e w est_` |

再往下就是频次 6 的一档（`n e`、`e w`、`w est_`），继续合并只会把 `newest_` 整词吃掉，教学上不必走完。

训完之后，语料被表示成：

| 词 | 切分 |
| --- | --- |
| `low_` | `[low_]` |
| `lower_` | `[low][e][r][_]` |
| `newest_` | `[n][e][w][est_]` |
| `widest_` | `[w][i][d][est_]` |

**这正是 BPE 想要的效果**：高频整词一个 token；低频词共享词缀 `est_`；`lower_` 拆成可复用的块。词表 6144 在中文上大致对应"常用字 + 常见双字词 + 标点 + 少量英文子词"。

### 5.4 ByteLevel：为什么可以宣称"永不 OOV"

```python
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
```

`initial_alphabet` 把 **256 个字节**全部塞进初始词表。任何 UTF-8 文本都能被拆成字节序列，所以**理论上没有任何字符是未知的**。中文一个汉字是 3 个字节，在小词表下可能被拆成 2–3 个 token——这是"无 OOV"的代价：**序列变长，训练变慢**。

### 5.5 NFKC 与特殊 token

| 组件 | 作用 | 例子 |
| --- | --- | --- |
| `NFKC` | Unicode 规范化 | 全角 `Ａ` → 半角 `A`；`①` → `1` |
| `<unk>` id 0 | 兜底（实际用不到） | — |
| `<s>` id 1, `</s>` id 2 | 兼容旧模板 | — |
| `im_start 标记` id 3 | 一轮开始（兼作 BOS） | — |
| `im_end 标记` id 4 | 一轮结束（兼作 EOS 和 PAD） | — |

NFKC 是双刃剑：它让"Ａ"和"A"共享 token（省词表），但也让某些全角标点的语义差别消失。中文语料里全角字符很多，这一步影响不小。

### 5.6 chat_template 是什么

```jinja
{% for message in messages %}
  {% if message['role'] == 'system' %}
    <|im_start|>system\n{{ message['content'] }}<|im_end|>\n
  ...
{% endfor %}
```

`apply_chat_template` 就是把消息列表**渲染成一段字符串**。它不做 tokenize（`tokenize=False` 时），也不加任何模型不懂的东西——它只是一段**约定好的文本格式**。

两条铁律：

1. **训练和推理必须用同一个模板。** 否则模型看到的"问题"和你发给它的"问题"格式不同，效果断崖式下跌。
2. **模板里的换行、空格都是 token。** `<|im_start|>user\n` 和 `<|im_start|>user ` 是两个不同的前缀。

### 5.7 示例输出里那两个 `False`

正文把这段当作"正确输出"：

```text
Decoded text matches original: False
Special tokens preserved: False
Decoded:  <|im_start|> user
Hello<|im_end|>
```

两个 `False` 不是"正常现象"，是**真实缺陷**：

| 现象 | 原因 | 后果 |
| --- | --- | --- |
| 特殊 token 后多一个空格 | ByteLevel 解码器在 token 边界插空格 | 训练文本与原始文本不一致 |
| 编码-解码不可逆 | 同上 | 无法做严格的 round-trip 校验 |

对训练影响有限（模型学的是"带空格的那一版"），但它意味着**你不能用 `decode(encode(x)) == x` 来验证 tokenizer**。正确的校验是：

```python
assert tokenizer.decode(tokenizer(text).input_ids) == tokenizer.decode(tokenizer(tokenizer.decode(tokenizer(text).input_ids)).input_ids)
```

也就是**幂等**，而不是**可逆**。

### 5.8 `pad_token = eos_token` 的坑

```json
"eos_token": "<|im_end|>",
"pad_token": "<|im_end|>"
```

训练时靠 `loss_mask` 把 padding 位置屏蔽掉，所以没问题。但：

| 场景 | 后果 |
| --- | --- |
| 批量生成 | 无法区分"这条结束了"和"这条是填充"，早停逻辑失效 |
| 长度统计 | 分不清真实结束位置 |
| 与 HF 生态对接 | 有些 pipeline 假设 pad ≠ eos |

规范做法是单独加一个 `<|pad|>`。本章为了省一个 token 复用了，属于可接受的简化，但要知道它的边界。

### 5.9 词表 6144 的取舍

| 词表 | 嵌入参数 | 占比（215M） | 中文压缩率 | 备注 |
| --- | --- | --- | --- | --- |
| 6144 | 6.29 M | 2.9% | 约 1.5–1.8 字/token | 本章 |
| 32000 | 32.8 M | 13% | 约 1.8–2.0 | 主流 |
| 128000 | 131 M | 38% | 约 2.2 | Llama 3 |

小词表的代价是**序列变长**（同样的文本更多 token → 更多算力），收益是**嵌入层和输出层更小**。对 215M 这种小模型，6144 是合理折中：词表再大，光嵌入就吃掉太多参数。

---

## 6. 数据管线：两个 Dataset 逐行读

### 6.1 PretrainDataset

#### 6.1.1 结构

```python
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        # 扫描文件，记录每行的起始字节偏移
        self._offsets = [0]
        with open(data_path, 'rb') as f:
            while f.readline():
                self._offsets.append(f.tell())
```

**为什么先扫偏移？** 因为 `Dataset` 要支持 `__getitem__(i)` 随机访问。JSONL 是变长的，不能按固定字节跳；扫一遍记下每行起点，之后 `seek` 就能 O(1) 定位。代价是启动慢、且每次 `__getitem__` 都要 `open` 一次文件。

#### 6.1.2 一条样本怎么构造

```python
text = f"{self.tokenizer.bos_token}{sample['text']}"
input_id = self.tokenizer(text).data['input_ids'][:self.max_length]
padding_len = self.max_length - len(input_id)
input_id += [pad] * padding_len
loss_mask = [1]*text_len + [0]*padding_len
X = input_id[:-1]
Y = input_id[1:]
loss_mask = loss_mask[1:]
```

| 量 | 含义 | 长度 |
| --- | --- | --- |
| `input_id` | BOS + 正文 + padding | 512 |
| `X` | 前 511 个 | 511 |
| `Y` | 后 511 个（右移一位） | 511 |
| `loss_mask` | 与 `Y` 对齐 | 511 |

**错位一格是语言模型的核心**：第 $t$ 个位置的输入是 $x_t$，标签是 $x_{t+1}$。所以 `Y = input_id[1:]`，且 `X` 比 `input_id` 少最后一个。`loss_mask` 也要跟着右移一位，否则第一个 padding 的保护会错位。

#### 6.1.3 三个真实缺陷

| 缺陷 | 具体表现 | 影响 |
| --- | --- | --- |
| **没有 EOS** | 只拼 BOS，末尾不加 `im_end 标记` | 模型学不到"何时停"；推理靠模板里的 `im_end 标记` 硬停 |
| **按字符切块** | `text[i:i+512]` 是 512 个**字符**，不是 token | 英文 512 字符 ≈ 128 token，浪费 75% 上下文；中文 ≈ 512 token，经常被 `[:512]` 截断 |
| **padding 到定长** | 每条都补到 512 | 短样本 80% 的算力花在 pad 上 |

第二条值得展开。假设语料中英各半：

| 语言 | 512 字符 ≈ | 有效 token | 浪费 |
| --- | --- | --- | --- |
| 中文 | 512 | 512（常被截断） | 0%，但**丢失后文** |
| 英文 | 512 | 128 | 75% |

所以"按字符切"同时造成两种损失：中文被硬切（句子断裂、丢 EOS），英文被大量 padding。

#### 6.1.4 正确做法：packing

```python
# 把所有文档 token 拼成一条长流，再按 max_length 切
stream = []
for doc in docs:
    stream.extend(tokenizer(doc).input_ids + [eos_id])
for i in range(0, len(stream) - T, T):
    yield stream[i:i+T+1]   # T+1 是为了错位出 X/Y
```

| | padding | packing |
| --- | --- | --- |
| 有效 token 占比 | 20%–100% | 100% |
| 跨文档污染 | 无 | 有（一条样本里有多篇文档） |
| 修法 | — | document mask，或接受轻微污染 |

业界普遍用 packing，因为"跨文档看到一点别的文档"比"75% 算力浪费"便宜得多。想更干净，可以加 document-level attention mask（同文档内才可见），代价是 kernel 复杂。

### 6.2 SFTDataset

#### 6.2.1 它和预训练集的唯一区别

`X`、`Y` 的构造完全一样，只有 `loss_mask` 不同。预训练是"全部算"，SFT 是"只算 assistant 的话"。

#### 6.2.2 `generate_loss_mask` 在扫什么

```python
a_sequence = tokenizer("<|im_start|>assistant\n")['input_ids']
# 在 input_ids 里找这个子串
# 找到后，从子串末尾开始，一直标到第一个 eos（<|im_end|>）为止
```

用图表示（`1` 表示算 loss）：

```text
<|im_start|> system  你是一个AI助手 <|im_end|>
<|im_start|> user    你好           <|im_end|>
<|im_start|> assistant 你好！有什么可以帮你？ <|im_end|>
0 0 0 ...            0 0 0 0        0 0
                                       ↑ 从这里开始 1 ... 1
```

细节：

| 位置 | 是否算 loss | 为什么 |
| --- | --- | --- |
| `system` / `user` 全部 | 0 | 不该学"用户说了什么" |
| `assistant 起始标记` | 0 | 这是格式标记，不是内容 |
| 回复正文 | 1 | 要学 |
| `im_end 标记` | **1** | **必须学**，否则不会停 |

最后一条最容易漏。很多实现把 EOS 也 mask 掉，结果模型永远不输出结束符，推理时必须靠 `max_new_tokens` 硬截断。

#### 6.2.3 与第四章 `-100` 写法的对照

| | 本章 | 第四章（HF 风格） |
| --- | --- | --- |
| 屏蔽方式 | 单独的 `loss_mask` 张量 | 把 `labels` 对应位置设成 `-100` |
| 损失 | `sum(loss*mask)/mask.sum()` | `CrossEntropyLoss(ignore_index=-100)` |
| 等价性 | 等价 | 等价 |
| 优点 | 不改标签，便于调试 | 与 HF 生态一致，少传一个张量 |

`k_model.py` 里两种都支持：

```python
ignore_index = self.args.pad_token_id if ... else 0
if torch.any(targets == -100):
    ignore_index = -100
```

#### 6.2.4 一个边界情况

如果 `max_length` 截断正好切在 assistant 回复中间，`generate_loss_mask` 找不到后面的 `<|im_end|>`，`j is None`，这一整轮**一个 1 都没有**。样本变成"纯输入、零监督"，等价于浪费。

修法：截断时保证至少保留一个完整的 assistant 轮次，或在找不到 EOS 时把末尾也算上。

---

## 7. 训练循环：七个容易写错的地方

### 7.1 学习率调度

```python
if it < warmup_iters:
    return lr * it / warmup_iters
decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
coeff = 0.5 * (1 + cos(pi * decay_ratio))
return min_lr + coeff * (lr - min_lr)
```

曲线形状：

```text
lr
 │      ╭─────────╮
 │     ╱           ╲
 │    ╱             ╲___
 │   ╱                  ╲___
 │  ╱                       ╲__ min_lr = lr/10
 └─┴────────────────────────────── step
    warmup         cosine decay
```

**`warmup_iters` 默认是 0**，所以实际训练**没有 warmup**，第一步就是峰值学习率 $2\times10^{-4}$。对从零训练的模型，这会在最初几百步造成 loss 抖动甚至尖峰。正文注释说"1) linear warmup"，但默认参数把它关掉了——这是"代码注释与默认值不一致"的典型。

正确做法：`warmup_iters` 设成总步数的 1%–3%，比如 54k 步就设 1000。

### 7.2 梯度累积与归一化

```python
loss = out.last_loss / accumulation_steps      # (B*T,)
loss = torch.sum(loss * loss_mask) / loss_mask.sum()
```

两个除以：

1. 除以 `accumulation_steps`：让 8 个 micro-batch 的梯度加起来等于 1 个大批次；
2. 除以 `mask.sum()`：对有效 token 取平均。

**问题**：先除 accum、再按本 micro-batch 的 token 数归一化，等价于"每个 micro-batch 权重相同"，而不是"每个 token 权重相同"。当各 micro-batch 的有效 token 数差异大时（短样本多的批次），梯度的期望会偏。

严格做法：

```python
loss_sum = torch.sum(loss * loss_mask)      # 不除
token_cnt = loss_mask.sum()
# 累积完再除总 token 数
```

差别在小 batch 时不明显，在长短句混合时能到几个百分点。

### 7.3 混合精度的两个 bug

```python
ctx = torch.cuda.amp.autocast()                        # 没传 dtype！
scaler = GradScaler(enabled=(dtype in ['float16','bfloat16']))
```

| 问题 | 说明 |
| --- | --- |
| `autocast()` 没传 dtype | 默认是 **float16**，不是命令行里的 bfloat16。`--dtype` 只影响 `scaler` 的开关和日志，没影响真正的计算精度 |
| bf16 用 GradScaler | bf16 的指数位和 fp32 一样（8 位），不会下溢，**不需要 loss scaling**。开了只是多一次乘除，不报错但无用 |
| `torch.cuda.amp` 已弃用 | 新写法是 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` |

正确写法：

```python
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
ctx = torch.amp.autocast('cuda', dtype=ptdtype)
scaler = torch.amp.GradScaler('cuda', enabled=(args.dtype == 'float16'))
```

### 7.4 裁剪与 step 的顺序

```python
scaler.scale(loss).backward()
...
scaler.unscale_(optimizer)                      # 先把梯度除回真实尺度
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
```

顺序不能错：

- **先 `unscale_` 再 clip**：否则裁的是"被放大过的梯度"，阈值 1.0 等于没裁；
- **`step` 之前必须 `unscale_`**：否则优化器拿到的是缩放过的梯度；
- 一个 `scaler.step` 之后要 `update`，否则缩放因子不变。

### 7.5 保存：只存了权重

```python
torch.save(model.state_dict(), ckp)
```

没有存 `optimizer.state_dict()`、`step`、`scaler`。后果：

| 想做的事 | 能不能做 |
| --- | --- |
| 推理 | 能 |
| 继续训练 | 能，但优化器动量清零，会有一次 loss 抖动 |
| 精确复现 | 不能 |

正式训练要存完整 checkpoint。另外 `DataParallel` 下要取 `.module.state_dict()`——代码里判断了，但 `isinstance(model, torch.nn.DataParallel)` 在 DDP 下不成立，DDP 要取 `model.module`。这也是"换 DDP 后加载失败"的常见原因。

### 7.6 DataParallel 还是 DDP

```python
if num_gpus > 1:
    model = torch.nn.DataParallel(model)
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
args.device = "cuda:0"       # 强制主卡
```

| | DataParallel | DDP |
| --- | --- | --- |
| 进程数 | 1 | 每卡 1 个 |
| 通信 | 主卡 gather/scatter 全部梯度 | all-reduce，走 NCCL |
| Python GIL | 受限于单进程 | 无 |
| 多机 | 不支持 | 支持 |
| 典型加速比（8 卡） | 2–4× | 6–7× |
| 仓库里 | `ddp_pretrain.py` 有 | 正文用的是 DP |

`ddp_pretrain.py` 存在，说明作者也知道 DDP 更好，但正文为了"代码简单"用了 DP。**这是教学取舍，不是最优实践。**

### 7.7 吞吐反推：算一下 MFU

用正文给的数反过来验证：

$$
\text{MFU} = \frac{6ND}{t\cdot n_{\text{gpu}}\cdot P_{\text{peak}}}.
$$

$N=215\text{ M}$，$D=10^{10}$ token，$t=46$ h $=165{,}600$ s，8 张 4090（bf16 峰值约 165 TFLOPS）：

$$
\text{MFU} = \frac{6\times2.15\times10^{8}\times10^{10}}{1.656\times10^{5}\times8\times1.65\times10^{14}} \approx 5.9\%.
$$

单卡 batch=4、533 小时：

$$
\text{MFU} \approx 4.1\%.
$$

两个数**互相自洽**（8 卡略高），说明正文的时间不是编的。但 **5.9% 的 MFU 极低**——A100 上正经训练能到 40%+。差距来自：

| 来源 | 影响 |
| --- | --- |
| padding 浪费 | 英文样本 75% 算力空转，扣掉后有效 MFU ≈ 20% |
| DataParallel | GIL + scatter/gather，8 卡只跑出 2–4 卡的效果 |
| Python 训练循环 | 每步都有 host 开销 |
| 无 packing / 无融合优化器 | 内存带宽吃不满 |

**结论：46 小时这个数说明瓶颈在工程，不在算力。** 换成 packing + DDP + `torch.compile`，同样的卡能把时间压到 10 小时以内。这也是"为什么同样的模型别人训得更快"的标准答案。

---

## 8. 复现路线

### 8.1 四条命令

```bash
# 1. 准备环境
pip install -r code/requirements.txt

# 2. 下数据并切块（5.3.1）
python code/deal_dataset.py

# 3. 训 tokenizer（可跳过，直接用 tokenizer_k/）
python code/train_tokenizer.py

# 4. 预训练
python code/ddp_pretrain.py \
  --data_path seq_monkey_datawhale.jsonl \
  --out_dir base_model_215M \
  --gpus 0,1,2,3,4,5,6,7

# 5. SFT
python code/ddp_sft_full.py \
  --data_path BelleGroup_sft.jsonl \
  --out_dir sft_model_215M

# 6. 生成
python code/model_sample.py
```

### 8.2 每步的产物与耗时（8×4090）

| 步骤 | 产物 | 时间 | 显存/卡 |
| --- | --- | --- | --- |
| 切数据 | `seq_monkey_datawhale.jsonl` | 1–2 h | CPU |
| 训 tokenizer | `tokenizer_k/` | 0.5–1 h | CPU |
| 预训练 | `pretrain_1024_18_6144.pth` | 46 h | 约 7 GB（batch 4） |
| SFT | `sft_*.pth` | 24 h | 约 10 GB |
| 生成 | 文本 | 秒级 | 1–2 GB |

### 8.3 常见报错

| 报错 | 原因 | 修法 |
| --- | --- | --- |
| `CUDA out of memory` | batch 太大 / 序列太长 | 降 batch、开梯度检查点、缩短 `max_seq_len` |
| `size mismatch for tok_embeddings.weight` | tokenizer 词表 ≠ `vocab_size` | 改 `ModelConfig(vocab_size=...)` |
| loss 一直是 8.7 不动 | 学习率太小 / 数据全 padding | 查 `loss_mask.sum()`，确认不是全 0 |
| loss 变 `nan` | fp16 溢出 | 换 bf16；或加 warmup、降 lr |
| 生成乱码 | tokenizer 与模型不匹配 | 确认用的是训这个模型时的 `tokenizer_k/` |
| 生成不停止 | 训练时 EOS 被 mask 掉 | 检查 `loss_mask` 是否包含 `im_end 标记` |

---

## 9. 它到底学到了什么

### 9.1 从 loss 读出信息

词表 6144，均匀分布的交叉熵是

$$
\ln 6144 = 8.72 .
$$

所以训练日志的起点应该在 8.7 附近（如果初始化正常）。几个参考点：

| loss | 困惑度 | 大致水平 |
| --- | --- | --- |
| 8.7 | 6144 | 完全随机 |
| 6.0 | 403 | 学到字频 |
| 4.5 | 90 | 学到常见词搭配 |
| 3.5 | 33 | 句子基本通顺 |
| 2.8 | 16 | 段落连贯（215M 的合理终点） |

正文的样例输出（"北京大学是中国最早建立的研究型大学之一……"，后面开始编造收费标准和重复）正是 **loss 在 2.5–3.5 之间**的典型表现：局部语法完全正确、专名正确、长程事实开始崩坏。

### 9.2 Chinchilla 账

$$
D_{\text{opt}} \approx 20N = 20\times2.15\times10^{8} = 4.3\text{ B token}.
$$

如果真跑满 10B，就是 **46 token/参数**，属于"过训练"。这在小模型上是**划算的**：训练多花一点，推理永久便宜。LLaMA 系列就是按这个逻辑故意超过 Chinchilla 最优的（第三章 §4.5 讲过）。

反过来说：**215M 模型的瓶颈不是数据量，是容量。** 再喂 10 倍数据，loss 也降不了多少；这是"小模型只能学风格，不能学知识"的算术原因。

### 9.3 三类失败模式

| 现象 | 原因 | 是不是 bug |
| --- | --- | --- |
| 重复短语 | 采样无惩罚 + 训练分布窄 | 不是，是容量与解码问题 |
| 编造事实 | 参数里存不下 / 存错了 | 不是，是容量问题 |
| 不按格式回答 | SFT 数据少或模板不一致 | **是**，查数据与模板 |

---

## 10. 正文勘误

| # | 正文说法 | 更准确的说法 | 影响 |
| --- | --- | --- | --- |
| 1 | "只有 LLaMA2-70B 使用了 GQA" | LLaMA2-**34B** 也用 GQA（64 Q 头 / 8 KV 头），70B 同样是 64/8；只有 7B、13B 是 MHA | 事实错误，影响对模型谱系的理解 |
| 2 | "旋转嵌入……可以为注意力机制提供更强的上下文信息" | RoPE 注入的是**相对位置**，不提供"上下文信息"；它的性质是注意力分数只依赖 $n-m$ | 概念错位 |
| 3 | "我们继承了 `IterableDataset` 来定义该数据集" | 代码实际继承 `Dataset`（map-style），所以才能 `len()` 和 `shuffle=True`；`IterableDataset` 不支持随机索引 | 说反了，照抄会写不出 shuffle |
| 4 | 5.3 开头"训练一个八千万参数的 LLM" | 实际配置 $d=1024,L=18$ 是 **215M**；82.59M 是 5.1.6 用**默认配置**（$d=768,L=12$）测试的结果 | 两个数都对，文字与配置错位 |
| 5 | Tokenizer 输出里 `Decoded text matches original: False`、`Special tokens preserved: False` 被当作"正确输出" | 这两个 `False` 是 ByteLevel 在特殊 token 后插空格导致的**真实缺陷**；校验应该用**幂等性**而不是**可逆性** | 把 bug 当成功，后续排错会被误导 |
| 6 | `F.cross_entropy(..., ignore_index=0)` | 0 是 `<unk>`，不是 pad；本章的 pad 是 4（`im_end 标记`）。真正屏蔽 padding 靠的是 `loss_mask`；`k_model.py` 里改成读 `pad_token_id`，但默认值仍是 0 | 概念混淆，换数据集会出错 |
| 7 | 预训练数据"按 512 切块" | 切的是 **512 个字符**再截断到 512 token，且**不追加 EOS** | 英文浪费 75% 上下文；模型学不到停止符 |
| 8 | `--dtype bfloat16` 控制训练精度 | `torch.cuda.amp.autocast()` 没传 dtype，实际用 **fp16**；bf16 也不需要 `GradScaler` | 精度配置形同虚设 |
| 9 | 多卡用 `DataParallel` + `--gpus` | DP 是单进程多卡，GIL 与 gather/scatter 开销大；仓库里另有 `ddp_pretrain.py`。46 小时只对应约 5.9% MFU | 低估了工程优化的空间 |
| 10 | `pad_token` 与 `eos_token` 都设为 `im_end 标记` | 训练靠 mask 没事，但批量生成时无法区分"结束"与"填充"，早停失效 | 边界条件错误 |
| 11 | 两份 `create_tokenizer_config` 的 `add_prefix_space` 一个 `False` 一个 `True` | 实际文件 `train_tokenizer.py` 是 `False`，与 `ByteLevel(add_prefix_space=False)` 一致；正文第二份清单写成了 `True` | 复制错版本会导致空格行为不一致 |
| 12 | `_no_split_modules = [name for name, _ in self.named_modules()]` | 这是"所有模块名"，含根模块 `""`；正确写法是 `["DecoderLayer"]` | 用 `device_map="auto"` 加载时会直接失败 |
| 13 | `generate` 支持 `attention_mask` 做左 padding | RoPE 仍按绝对下标 $0..T-1$ 取频率，同一 prompt 的位置随同批最长序列变化 | 批量生成结果不可复现 |
| 14 | 5.1.3.3 的 `Attention.forward` 没有 `attention_mask` 参数 | `code/k_model.py` 里有，并且把 causal mask 与 padding mask 做了 `&` 合并；正文版照抄会在 batch padding 时算错 | 正文与代码不一致 |

---

## 11. 常见误解

1. **"RMSNorm 是 LayerNorm 的近似。"** 不是近似，是**去掉中心化**的另一种归一化。数值上不等价。
2. **"RoPE 是给每个位置加一个向量。"** 不是加，是**旋转**。加会改变模长，旋转不改变。
3. **"GQA 能减少计算量。"** 不能。FLOPs 由 Q 头数决定，GQA 只减少 KV cache 的显存与带宽。
4. **"SwiGLU 比 GELU 更强，因为有门控。"** 同参数下实测更好，但没有"门控必然更强"的定理。
5. **"weight tying 只是省参数。"** 它还起正则作用：嵌入和输出共享表示，迫使"输入相似"和"输出相似"一致。代价是两种梯度会互相拉扯。
6. **"loss 低就说明模型好。"** 只说明它拟合了这批数据的分布。SFT 后 loss 降但人评降，是 reward hacking 的监督学习版。
7. **"batch 越大越好。"** 大 batch 降低梯度噪声，但超过临界 batch size 后收益递减，还要同步调学习率。
8. **"没有 KV cache 只是慢一点。"** 是 $O(T^2)$ 与 $O(T)$ 的差别，512 上下文差两个数量级。
9. **"词表越大越好。"** 词表大 → 序列短（省算力）但嵌入大（费参数）。小模型上 6144 比 32000 更划算。
10. **"预训练学到的知识存在某个模块里。"** 没有定位性。事实、语法、风格混在同一批权重里，这也解释了为什么"只改知识"必须继续预训练而不是微调。

---

## 12. 速查表

### 12.1 结构参数

| 项 | 值 | 备注 |
| --- | --- | --- |
| $d$ / $L$ / $n_h$ / $n_{kv}$ | 1024 / 18 / 16 / 8 | $n_{\text{rep}}=2$ |
| $d_h$ | 64 | RoPE 按 32 组转 |
| $h$ | 2752 | $=64\times\lceil 2730/64\rceil$ |
| $V$ | 6144 | 嵌入 6.29 M，共享 |
| $N$ | 215,127,040 | 账能对上 |
| 上下文 | 512 | RoPE 表也只算 512 |

### 12.2 一句话记住每个模块

| 模块 | 一句话 |
| --- | --- |
| RMSNorm | 只缩长度，不挪中心 |
| RoPE | 转到"只看相对距离" |
| GQA | Q 多 KV 少，省的是缓存带宽 |
| SwiGLU | 一条支路当门，hidden 取 $8d/3$ |
| Pre-Norm | norm 放子层前，残差直通 |
| weight tying | 输入输出共用一张表 |

### 12.3 数字速查

| 量 | 公式 | 215M 的值 |
| --- | --- | --- |
| 参数量 | $L(3d^2+3dh+2d)+Vd+d$ | 215.13 M |
| 前向 FLOPs/token | $\approx 2N$ | 0.43 GFLOP |
| 训练 FLOPs/token | $\approx 6N$ | 1.29 GFLOP |
| 模型状态显存 | $16N$ | 3.44 GB |
| KV cache/token | $2Ln_{kv}d_h\times2$ 字节 | 36 KB |
| 均匀分布 loss | $\ln V$ | 8.72 |
| Chinchilla 最优 token | $20N$ | 4.3 B |

---

## 13. 练习

**1. 参数核对。** 把 $n_{kv}$ 从 8 改成 16（退回 MHA），参数量变成多少？

答：$3d^2 \to 4d^2$，单层多 $d^2=1{,}048{,}576$，18 层多 $18{,}874{,}368$，总计 $234{,}001{,}408 \approx 234$ M，多出 8.8%。

**2. RoPE 手算。** $\theta=0.5$，$q=(1,0)$，$k=(1,0)$，$m=2$，$n=5$。注意力分数是多少？

答：$n-m=3$，分数 $=\cos(3\times0.5)=\cos1.5\approx0.0707$。

**3. KV cache。** 本章模型生成 512 个 token，KV cache 占多少显存（bf16）？

答：$36\text{ KB}\times512 = 18\text{ MB}$。换成 MHA（16 头）是 36 MB。

**4. 注意力何时成为瓶颈。** 令 $4Td = 6d^2$，解出 $T$。

答：$T=1.5d=1536$。低于它，投影与 MLP 主导。

**5. 显存估算。** 把 batch 从 4 提到 16，激活大约变几倍？总显存约多少？

答：激活与 batch 线性，变 4 倍：$0.75\to3$ GB。总显存 $3.44+3+1\text{（上下文）}\approx7.4$ GB，加上 logits 与碎片约 9–10 GB。

**6. 找 bug。** 下面这段 `loss_mask` 有什么问题？

```python
loss_mask = [1] * text_len + [0] * padding_len
X, Y = input_id[:-1], input_id[1:]
loss_mask = loss_mask[1:]
```

答：长度上 `loss_mask` 是 512，右移后 511，和 `Y` 对齐——**没错**。但如果写成 `loss_mask[:-1]`，就会把"最后一个有效 token"的保护错位一格，导致第一个 pad 位置被算进 loss。

**7. 改 packing。** 写出把 JSONL 流拼成定长样本的核心循环（伪代码）。

答：

```python
buf = []
for line in f:
    ids = tok(json.loads(line)['text']).input_ids + [eos]
    buf.extend(ids)
    while len(buf) >= T + 1:
        yield buf[:T+1]
        buf = buf[T:]
```

**8. 估算时间。** 若 MFU 从 5.9% 提到 25%，10B token 在 8×4090 上要多久？

答：$46\times5.9/25 \approx 10.9$ 小时。

---

## 14. 与前后章的衔接

| 本章内容 | 前面在哪讲过 | 本章新增的部分 |
| --- | --- | --- |
| RMSNorm 公式 | 第二章「Transformer 数学推导」§LayerNorm | 与 LN 的手算对比、`x.float()` 的数值原因 |
| RoPE | 第二章 §位置编码（只给了旋转证明） | 32 组频率表、交错 vs 前后半两种排布、外推边界 |
| GQA / KV cache | 第二章 §解码与 KV cache | `repeat_kv` 的形状变化、7B 的 512 KB/token |
| SwiGLU | 第二章 §FFN/GLU | $8d/3$ 的参数量推导 |
| loss mask | 第四章 §4.3 | 本章的"扫描 marker"实现、EOS 必须算 loss |
| 多轮对话构造 | 第四章 §4.4 | `apply_chat_template` 的具体模板 |
| 预训练显存账 | 第四章 §3.4 | 215M 的 7 GB 实测复核 |
| 分布式 | 第四章 §3.4（DP/TP/PP/ZeRO） | 本章为什么用 DP、DDP 快在哪 |

**一句话收尾**：

> 第五章把"读懂"变成了"造出来"。造的过程里，每一个含糊都会变成一个 bug：RoPE 排布错了 loss 不报错、EOS 漏了模型不会停、`autocast` 没传 dtype 精度悄悄变了、padding 没 pack 算力白烧 4 倍。**能把这些坑都指出来，才算真的读懂了一个模型结构。**
