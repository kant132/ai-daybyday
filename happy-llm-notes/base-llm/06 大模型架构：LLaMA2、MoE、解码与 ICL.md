# 第 6 章：大模型架构，LLaMA2、MoE、解码与 ICL

> **对应 base-llm**：`docs/chapter6/17_handcraft_llama2.md`、`18_MoE.md`（611 行）、`19_text_generation.md`（293 行）、`20_in_context_learning.md`（218 行）
>
> **对应 Happy-LLM**：`第五章 补充资料：从零搭建 LLaMA2`、`第四章 补充资料`（ICL/CoT）、第七章笔记（Agent）
>
> **一句话**：这一章把“理论”变成“能跑的架构”。LLaMA2 给你一个现代解码器的全貌；MoE 告诉你如何用稀疏激活换算力；解码策略决定分布怎么采样；ICL 则是“不改权重，只改上下文”。

---

## 1. 手搓 LLaMA2：六个替换

base-llm 的 `17_handcraft_llama2.md` 和 Happy-LLM 第五章高度重叠。这里只列**差异点**，详细推导看 `第五章 补充资料`。

| 组件 | 原版 Transformer | LLaMA2 | 为什么 |
| --- | --- | --- | --- |
| 归一化 | LayerNorm | RMSNorm | 去掉均值中心化，快 |
| 位置 | 正弦/可学习 | RoPE | 相对位置、可外推 |
| 注意力 | MHA | GQA | KV cache 降 8 倍 |
| FFN | ReLU | SwiGLU | 更好 |
| 归一化位置 | Post-Norm | Pre-Norm | 深层稳定 |
| 偏置 | 有 | 无 | 省参数 |

**参数量速算**（$d$ 维、$L$ 层、词表 $V$、隐藏 $h$）：

$$N\approx L\left(4d^2+3dh\right)+2Vd.$$

$d=4096$、$L=32$、$h=11008$、$V=32000$：

- 每层注意力 $4d^2=67.1$M；
- 每层 FFN $3dh=135.3$M；
- 32 层约 6.48B；
- embedding + lm_head 约 0.26B；
- 合计约 **6.74B**（LLaMA2-7B 的 6.7B 对得上）。

**读法**：FFN 占 2/3，注意力占 1/3，embedding 很小。这就是为什么 MoE 只动 FFN。

---

## 2. MoE：稀疏激活

### 2.1 一个门控 + 若干专家

$$y=\sum_{i\in\text{Top-}k}p_iE_i(x),\qquad
p_i=\frac{\exp(g_i(x))}{\sum_{j\in\text{Top-}k}\exp(g_j(x))}.$$

| 符号 | 含义 |
| --- | --- |
| $E_i$ | 第 $i$ 个专家（一个小 FFN） |
| $g_i$ | 门控打分 |
| $k$ | 每个 token 激活的专家数 |

**关键数字**：Mixtral 8×7B 总参数 47B，每 token 激活约 13B。**参数按 47B 算，算力按 13B 算。**

### 2.2 省的是 FLOPs，不是显存

| 指标 | 稠密 47B | MoE 8×7B |
| --- | --- | --- |
| 总参数 | 47B | 47B |
| 每 token 激活 | 47B | 13B |
| 权重显存 | 94 GB | 94 GB |
| FLOPs/token | 高 | 约 1/3.6 |

**最常见的误解**：以为 MoE 能让模型“变小”。它只让模型“算得快”，部署显存仍按总参数算。

### 2.3 容量与丢 token

$$\text{Capacity}=\frac{T\cdot k}{E}\times\text{CF}.$$

**手算**：$T=4096$、$k=2$、$E=8$、$\text{CF}=1.25$：

$$\frac{4096\times2}{8}\times1.25=1280.$$

总容量 $8\times1280=10240$，需求 $8192$，富余 25%。

CF=1.0 时总容量正好 8192，任何不均衡都会丢 token。**这就是 CF 常取 1.0–1.25 的原因。**

### 2.4 负载均衡损失：手算

$$\mathcal{L}_{\text{aux}}=\alpha\cdot E\cdot\sum_{i=1}^{E}f_iP_i.$$

| 符号 | 含义 |
| --- | --- |
| $f_i$ | 路由到专家 $i$ 的 token 比例 |
| $P_i$ | 专家 $i$ 的平均门控概率 |
| $\alpha$ | 权重，常用 $10^{-2}$ |

**均匀**时 $f_i=P_i=1/E$：

$$\sum_i f_iP_i=\frac{1}{E},\qquad \mathcal{L}=\alpha.$$

**坍缩**（全去专家 1）时：

$$\sum_i f_iP_i=1,\qquad \mathcal{L}=\alpha E.$$

$E=8$ 时，坍缩损失是均匀的 8 倍。这就是它把路由“推回”均匀的机制。

### 2.5 z-loss

$$\mathcal{L}_z=\frac{1}{B}\sum_b\left(\log\sum_i e^{g_i}\right)^2.$$

**作用**：把门控 logits 拉回 0 附近，防止后期过度自信导致溢出。Switch Transformer 还用了“router 用 fp32”和“初始化方差缩小 10 倍”。

### 2.6 DeepSeekMoE 的两个改动

| 改动 | 做法 | 目的 |
| --- | --- | --- |
| 细粒度专家 | 专家更多更小 | 组合更灵活 |
| 共享专家 | 固定几个对所有 token 生效 | 存通用知识 |

**直觉**：共享专家管“常识”，路由专家管“专长”，路由负担更小。

### 2.7 工程代价：all-to-all

专家分布在不同 GPU，token 要按路由发送，形成 all-to-all 通信。**MoE 的训练瓶颈通常不是算力，是通信。**

### 2.8 一个训练不起来的 MoE

正文代码只有“门控 + top-k + 加权求和”，缺：

- 容量限制（会 OOM 或丢 token 不可控）；
- aux loss（路由会坍缩）；
- z-loss（logits 会发散）。

**看到“MoE 代码实战”，先检查这三样在不在。**

---

## 3. 解码策略：改的是分布形状

### 3.1 从 logits 到 token

```text
logits → 除以温度 → top-k/top-p/min-p 截断 → softmax → 采样
```

### 3.2 温度

$$p_i=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}.$$

**手算**：logits $[2.0,1.0,0.5,0.1]$。

$T=1$：

$$\exp=[7.389,2.718,1.649,1.105],\quad \text{sum}=12.861,$$

$$p=[0.574,0.211,0.128,0.086].$$

$T=0.7$（除以 0.7 后为 $[2.857,1.429,0.714,0.143]$）：

$$\exp=[17.41,4.17,2.04,1.15],\quad \text{sum}=24.78,$$

$$p=[0.703,0.168,0.082,0.046].$$

| $T$ | 效果 |
| --- | --- |
| →0 | 退化为 argmax |
| 0.7 | 稍保守，常用 |
| 1.0 | 原始分布 |
| >1 | 更随机，容易跑题 |

### 3.3 top-k

$k=2$、$T=0.7$：只留 $[0.703,0.168]$，重新归一化：

$$p'=[0.807,0.193].$$

**问题**：$k$ 固定，但分布形状会变。有时前 3 个占 99%，有时前 50 个才占 90%。

### 3.4 top-p

对 $T=0.7$ 的分布排序 $[0.703,0.168,0.082,0.046]$，累积：

| 位置 | 概率 | 累积 |
| --- | --- | --- |
| 1 | 0.703 | 0.703 |
| 2 | 0.168 | 0.871 |
| 3 | 0.082 | 0.953 |
| 4 | 0.046 | 1.000 |

$p=0.9$ 保留前 3 个，归一化：

$$p'=[0.738,0.176,0.086].$$

**优点**：自适应。分布尖锐时少留，平坦时多留。

### 3.5 min-p

保留 $p_i\ge\tau\cdot p_{\max}$ 的 token。$\tau=0.05$ 时只保留最高概率 5% 以上的。**比 top-p 更稳**，尤其在长尾分布上，2024 后常作为默认。

### 3.6 重复惩罚

$$z_i'=\begin{cases}z_i/\theta,&i\in\text{已出现}\\z_i,&\text{否则}\end{cases}$$

$\theta>1$ 降低已出现 token 的 logit。**副作用**：太高会让模型不敢用“的”“是”这类必要重复词。

### 3.7 采样 vs 贪心 vs beam

| 方式 | 做法 | 适合 | 缺点 |
| --- | --- | --- | --- |
| 贪心 | argmax | 确定任务 | 易重复 |
| 采样 | 按分布抽 | 创作 | 不稳定 |
| beam | 保留 $b$ 条 | 翻译/摘要 | 贵、偏短 |

### 3.8 生成循环

```python
while not finished:
    logits = model(input_ids, past_key_values=cache)
    logits = logits[:, -1, :]
    logits = logits_processor(input_ids, logits)
    logits = logits_warper(input_ids, logits)
    next_token = sample(softmax(logits))
    input_ids = cat([input_ids, next_token])
```

**两个提速关键**：

1. **KV cache**：不重算历史；
2. **`logits_to_keep=1`**：只算最后一个位置的输出头。

### 3.9 KV cache 账

$$M=2LTdb.$$

7B：$L=32$、$d=4096$、$T=2048$、bf16：

$$2\times32\times2048\times4096\times2=1\ \text{GiB}.$$

**每 2048 token 约 1 GiB。** 32K 就是 16 GiB。

---

## 4. 上下文学习

### 4.1 它不是“学会”，是“激活”

ICL 不改权重，用上下文示例把模型已有能力“指”出来。

| 解释 | 直觉 |
| --- | --- |
| 感应头 | 注意力学会“匹配并复制” |
| 隐式梯度 | 前向等价于一次很小的更新 |
| 贝叶斯 | 示例更新任务先验 |

**工程含义**：预训练里没有的能力，给再多示例也没用。示例治的是“与先验冲突的规则”，不是“模型不会”。

### 4.2 示例怎么选

| 策略 | 做法 | 适合 |
| --- | --- | --- |
| 随机 | 随便取 | 基线 |
| 相似 | 检索最相似 | 分类/抽取 |
| 多样 | 覆盖类别 | 防偏置 |
| 难度排序 | 由易到难 | 推理 |
| 对抗 | 加易错样本 | 鲁棒性 |

**经验**：格式一致性比数量更重要。3 个格式统一的示例，常好过 10 个混乱的。

### 4.3 CoT：用 token 换计算步数

$$\text{成本}=(\text{prompt}+\text{CoT}+\text{answer})\times\text{单价}.$$

**手算**：prompt 500、CoT 300、answer 100，输出单价 2 元/百万：

$$\frac{300\times2+100\times2}{10^6}=0.0008\ \text{元}.$$

一百万次 800 元。**CoT 的收益必须大于这笔钱。**

| 任务 | 值得 | 不值得 |
| --- | --- | --- |
| 数学/逻辑 | 是 | — |
| 多步抽取 | 是 | — |
| 简单分类 | — | 是 |
| 事实问答 | — | 是 |

### 4.4 ToT：用 token 换搜索

```text
         根
       /  |  \
      A   B   C        ← 生成候选
      |   |   |
     评估 评估 评估     ← 打分
      |
     展开 → 评估 → 回溯
```

**成本**：分支 $b$、深度 $d$，节点约 $b^d$。

$b=3$、$d=3$：27 个节点。每节点 500 token，13,500 token，**是单次 CoT 的 27 倍**。

| 方法 | token 倍数 | 适合 |
| --- | --- | --- |
| 直接回答 | 1 | 简单任务 |
| CoT | 2–5 | 多步推理 |
| Self-consistency | 5–20 | 有唯一答案 |
| ToT | 20–100 | 搜索/回溯 |

### 4.5 最小 ToT 实现

```python
def tot(problem, breadth=3, depth=3):
    frontier = [problem]
    for _ in range(depth):
        candidates = [generate_next(s) for s in frontier for _ in range(breadth)]
        scored = [(score(c), c) for c in candidates]
        frontier = [c for _, c in sorted(scored, reverse=True)[:breadth]]
    return best(frontier)
```

**注意**：没有可靠打分，ToT 只是随机游走。`score` 可以是模型自评、规则校验或外部工具。

---

## 5. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| LLaMA2 逐组件推导、RoPE/SwiGLU/GQA 手算 | `第五章 补充资料` §2 |
| MoE 的路由、容量、aux loss | base-llm ch6-18（本章 §2） |
| 解码策略的公式与手算 | base-llm ch6-19（本章 §3） |
| ICL 的机制与 CoT/ToT | base-llm ch6-20（本章 §4） |
| Agent 的工具调用与状态机 | 第七章笔记 §3 |
| GRPO/Agentic RL | 第八章笔记 |

**建议**：LLaMA2 部分直接看 Happy-LLM，base-llm 这章的价值在 MoE、解码、ICL 三节。

---

## 6. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C6-1 | ch6-18 L486 | MoE 代码无容量/aux/z-loss | 与理论脱节，无法训练 | 补三件套 |
| C6-2 | ch6-18 L409 | Mixtral “13B 超越 GPT-3.5” | HumanEval 仍低 | 改为“接近” |
| C6-3 | ch6-18 L266 | CF 只讲 1.0/1.25 | 未讲 CF<1 的丢弃率 | 补 §2.3 |
| C6-4 | ch6-18 L298 | “高斯标准差 1.0→0.1” | 实际是初始化 scale 缩 10 倍 | 改表述 |
| C6-5 | ch6-18 L480 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |
| C6-6 | ch6-19 L86 | GenerationConfig 与模型 config 不符 | 默认值不同源 | 标注来源 |
| C6-7 | ch6-19 L122 | `expand_size=max(beams, returns)` | 新版公式不同 | 查当前实现 |
| C6-8 | ch6-19 全章 | 未提 min-p | 2024 后主流 | 补 §3.5 |
| C6-9 | ch6-19 L291 | 参考文献未被正文引用 | 悬空引用 | 补引用或删 |
| C6-10 | ch6-20 L116 | CoT 未引 Kojima 2022 | 证据链不全 | 补引用 |
| C6-11 | ch6-20 L180 | 说 ToT 可用 Python 实现 | 无伪码 | 补 §4.5 |

---

## 7. 自测

**1. MoE 省显存还是省算力？**

省算力。总参数不变，权重显存按总参数算。

**2. 8 专家、top-2、4096 token、CF=1.25，每专家容量？**

$4096\times2/8\times1.25=1280$。

**3. aux loss 均匀时等于多少？**

$\alpha$。坍缩时是 $\alpha E$。

**4. 温度改变排序吗？**

不改，只改尖锐程度。

**5. top-p=0.9 与 top-k=3 的区别？**

top-p 按累积概率自适应；top-k 固定数量。

**6. 长上下文为什么显存涨得快？**

KV cache 与序列长度线性增长，2048 token 约 1 GiB。

**7. ICL 能教新知识吗？**

很难。它主要激活已有能力；新知识靠 RAG 或继续预训练。

**8. ToT 的成本怎么估？**

节点约 $b^d$，乘以每节点 token 数。

**9. LLaMA2 为什么用 GQA？**

减少 KV 头数，KV cache 降 $H/G$ 倍，质量接近 MHA。

**10. MoE 的训练瓶颈通常是什么？**

all-to-all 通信，不是算力。

---

## 8. 四视角补遗：数学、工程、代码、历史

> 这一章横跨三件事：手搓 LLaMA2、MoE、解码与 ICL。它们的共同点是——**表面在换结构，实际都在算同一本账：参数、token、显存**。

### 8.1 数学：三本账

**LLaMA2 参数量**（$d$ 维、FFN 隐层 $h$、层数 $L$、词表 $V$）：

$$N\approx L\left(4d^2+3dh\right)+2Vd.$$

**手算**：$d=4096$、$h=11008$、$L=32$、$V=32000$，每层注意力 $4d^2=67.1\text{M}$、FFN $3dh=135.3\text{M}$，单层约 202.4M；32 层约 6.48B；再加 embedding 与 lm_head $2Vd=262\text{M}$，总计约 **6.74B**，这就是“7B”的由来。**embedding 只有一份，不随层数增长。**

**MoE 容量**：专家 $E$、每 token 选 $k$、容量因子 $c$：

$$C=\left\lceil\frac{T\cdot k}{E}\cdot c\right\rceil.$$

$T=2048$、$k=2$、$E=8$、$c=1.25$，每专家容量约 640 token。超出的 token 被丢弃（或溢出到次选专家），**这就是 MoE 训练不稳定的一个来源**。

**解码是改分布**：温度 $T$ 做 $p_i\propto p_i^{1/T}$；top-$p$ 保留累计概率质量 $p$ 的最小集合。**手算**：$[0.5,0.3,0.15,0.05]$、$T=2$ 时幂次为 $1/2$，归一化后约 $[0.38,0.29,0.21,0.12]$，分布变平；$T=0.5$ 时幂次为 2，约 $[0.69,0.25,0.06,0.01]$，变尖。

### 8.2 工程：稀疏激活省的是 FLOPs，不是显存

| 维度 | 稠密 | MoE |
| --- | --- | --- |
| 每 token 计算 | 全参数 | 只走 $k/E$ |
| 权重显存 | 全量 | **仍是全量** |
| 通信 | 少 | 需 all-to-all |
| 稳定性 | 高 | 负载均衡难 |

**常见误判**：“MoE 省显存”。不省。省的是每 token 的乘加，代价是通信、路由和更难训。**显存不够时，MoE 帮不上忙；算力不够时，它才有用。**

### 8.3 代码：generate 的五个参数

```python
out = model.generate(
    input_ids,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.1,
)
```

四个坑：`do_sample=False` 时 `temperature`/`top_p` 全部失效；`max_new_tokens` 与 `max_length` 同时设置时前者优先（按新生成数算）；没有 `eos_token_id` 会一直生成到上限；batch 内不同长度要用 left padding。

### 8.4 历史：从专家混合到上下文学习

| 年份 | 工作 | 贡献 |
| --- | --- | --- |
| 1991 | Jacobs 的 mixtures of experts | 门控 + 专家 |
| 2017 | Shazeer 的稀疏 MoE | top-k 路由进大规模网络 |
| 2020 | GShard | 分布式 MoE，容量因子 |
| 2020 | GPT-3 | in-context learning 成为范式 |
| 2021 | Switch Transformer | top-1 路由，简化 |
| 2022 | Chinchilla | 数据与参数同比例扩展 |
| 2023 | Mixtral 8x7B | 开源 MoE 落地 |
| 2024 | DeepSeekMoE | 细粒度专家 + 共享专家 |

**读法**：MoE 的数学 1991 年就有了，能落地靠的是 2020 年之后的分布式训练；ICL 的数学没有定论，能落地靠的是规模。

---

## 9. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| LLaMA2 参数 | $L(4d^2+3dh)+2Vd$ | 7B 对得上 |
| MoE 输出 | $\sum_{i\in\text{Top-}k}p_iE_i$ | top-2 常见 |
| 专家容量 | $Tk\,\text{CF}/E$ | CF 1.0–1.25 |
| aux loss | $\alpha E\sum f_iP_i$ | 均匀时 $\alpha$ |
| z-loss | $(\log\sum e^{g_i})^2$ | 稳 logits |
| 温度 | $z/T$ | 不改排序 |
| top-p | 累积截断 | 自适应 |
| min-p | $p_i\ge\tau p_{\max}$ | 常作默认 |
| KV cache | $2LTdb$ | 2048 token ≈ 1 GiB |
| CoT | 2–5 倍 token | 多步推理 |
| ToT | $b^d$ 节点 | 20–100 倍 |

---

## 10. 参考

1. base-llm ch6：`D:\code\base-llm\docs\chapter6`
2. Touvron, H. et al. LLaMA 2. 2023. <https://arxiv.org/abs/2307.09288>
3. Shazeer, N. et al. Sparsely-Gated Mixture-of-Experts. 2017. <https://arxiv.org/abs/1701.06538>
4. Fedus, W. et al. Switch Transformers. 2021. <https://arxiv.org/abs/2101.03961>
5. Jiang, A. Q. et al. Mixtral of Experts. 2024. <https://arxiv.org/abs/2401.04088>
6. Holtzman, A. et al. The Curious Case of Neural Text Degeneration. 2019. <https://arxiv.org/abs/1904.09751>
7. Wei, J. et al. Chain-of-Thought Prompting. 2022. <https://arxiv.org/abs/2201.11903>
8. Yao, S. et al. Tree of Thoughts. 2023. <https://arxiv.org/abs/2305.10601>
