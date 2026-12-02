# Base LLM 补充 07：MoE、解码策略与上下文学习

> **对应章节**：ch6 后三节（MoE、生成策略、ICL）、ch5 的 Hugging Face 生态
>
> **一句话**：MoE 省的是**算力**不是显存；解码策略是在**分布形状**上做取舍；ICL 是**用上下文换梯度**。三者共同的账本是“token 与 FLOPs 怎么花”。

---

## 1. MoE：稀疏激活

### 1.1 一个门控 + 若干专家

标准 FFN 是“每个 token 都过同一个网络”。MoE 换成：

$$y=\sum_{i\in\text{Top-}k}p_i\,E_i(x),$$

$$p_i=\frac{\exp(g_i(x))}{\sum_{j\in\text{Top-}k}\exp(g_j(x))}.$$

| 符号 | 含义 |
| --- | --- |
| $E_i$ | 第 $i$ 个专家（一个小 FFN） |
| $g_i$ | 门控打分 |
| $k$ | 每个 token 激活的专家数 |

**关键数字**：Mixtral 8×7B 总参数 47B，但每 token 只激活约 13B。**参数是 47B，算力按 13B 算。**

### 1.2 省的是 FLOPs，不是显存

| 指标 | 稠密 47B | MoE 8×7B |
| --- | --- | --- |
| 总参数 | 47B | 47B |
| 每 token 激活 | 47B | 13B |
| 权重显存 | 94 GB | 94 GB |
| 每 token FLOPs | 高 | 约 1/3.6 |

**结论**：MoE 不会让模型“变小”，只是让它“算得快”。**部署时显存还是按总参数算。** 这是最常见的误解。

### 1.3 容量与丢 token

负载不均衡时，热门专家会收到超过容量的 token。容量公式：

$$\text{Capacity}=\frac{T\cdot k}{E}\times\text{CF},$$

$T$ 是 batch 内 token 数，$E$ 是专家数，$\text{CF}$ 是容量因子。

**手算**：$T=4096$、$k=2$、$E=8$、$\text{CF}=1.25$：

$$\text{Capacity}=\frac{4096\times2}{8}\times1.25=1280.$$

总容量 $8\times1280=10240$，需求 $4096\times2=8192$，**富余 25%**。

如果 CF=1.0，总容量正好 8192，一旦某个专家超载，多出的 token 就被丢弃（或走残差直通）。**这就是“CF 通常取 1.0–1.25”的原因。**

### 1.4 负载均衡损失：手算

Switch Transformer 的辅助损失：

$$\mathcal{L}_{\text{aux}}=\alpha\cdot E\cdot\sum_{i=1}^{E}f_i\,P_i,$$

| 符号 | 含义 |
| --- | --- |
| $f_i$ | 路由到专家 $i$ 的 token 比例 |
| $P_i$ | 专家 $i$ 的平均门控概率 |
| $\alpha$ | 权重，常用 $10^{-2}$ |

**完全均匀**时 $f_i=P_i=1/E$：

$$\sum_i f_iP_i=E\cdot\frac{1}{E^2}=\frac{1}{E},\qquad \mathcal{L}=\alpha E\cdot\frac{1}{E}=\alpha.$$

**完全坍缩**（全去专家 1）时 $f_1=P_1=1$：

$$\sum_i f_iP_i=1,\qquad \mathcal{L}=\alpha E.$$

$E=8$ 时，坍缩的损失是均匀的 8 倍。**这就是它能把路由“推回”均匀的机制。**

### 1.5 z-loss 与数值稳定

门控 logits 过大会让 softmax 溢出。z-loss 惩罚 logits 的绝对幅度：

$$\mathcal{L}_z=\frac{1}{B}\sum_{b}\left(\log\sum_i e^{g_i}\right)^2.$$

**作用**：把 logits 拉回 0 附近，避免 router 在训练后期变得过度自信。Switch Transformer 还用了“router 用 fp32 计算”和“初始化方差缩小 10 倍”来稳住早期训练。

### 1.6 DeepSeekMoE 的两个改动

| 改动 | 做法 | 目的 |
| --- | --- | --- |
| 细粒度专家 | 把专家切得更小、更多 | 组合更灵活 |
| 共享专家 | 固定几个专家对所有 token 生效 | 存通用知识 |

**直觉**：共享专家负责“常识”，路由专家负责“专长”。这样路由的负担更小，负载也更均衡。

### 1.7 工程代价：all-to-all

专家分布在不同 GPU 上，token 要按路由结果发送：

```text
GPU0: token 1,3 → GPU1 的专家 2
GPU1: token 2   → GPU0 的专家 5
```

这是 **all-to-all 通信**，比 all-reduce 更难优化。**MoE 的训练瓶颈通常不是算力，是通信。**

### 1.8 一个训练不起来的 MoE

正文的代码实现只有“门控 + top-k + 加权求和”，**没有容量限制、没有 aux loss、没有 z-loss**。这只能做前向演示，不能训练：

- 没有 aux loss → 路由坍缩到少数专家；
- 没有容量 → 显存与负载不可控；
- 没有 z-loss → logits 发散。

**看到“MoE 代码实战”时，先检查这三样在不在。**

---

## 2. 解码策略：改的是分布形状

### 2.1 从 logits 到 token

```text
logits (vocab,)
  → 除以温度 T
  → top-k / top-p / min-p 截断
  → softmax
  → 采样
```

### 2.2 温度：只改尖锐度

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
| → 0 | 退化为 argmax（贪心） |
| 0.7 | 常用，稍保守 |
| 1.0 | 原始分布 |
| >1 | 更随机，容易跑题 |

### 2.3 top-k：只留前 k 个

$k=2$ 时，对上面的 $T=0.7$ 分布只留 $[0.703,0.168]$，重新归一化：

$$p'=\left[\frac{0.703}{0.871},\frac{0.168}{0.871}\right]=[0.807,0.193].$$

**问题**：$k$ 固定，但分布形状会变。有时前 3 个就占 99%，有时前 50 个才占 90%。

### 2.4 top-p（nucleus）：按累积概率截断

对 $T=0.7$ 的分布排序 $[0.703,0.168,0.082,0.046]$，累积：

| 位置 | 概率 | 累积 |
| --- | --- | --- |
| 1 | 0.703 | 0.703 |
| 2 | 0.168 | 0.871 |
| 3 | 0.082 | 0.953 |
| 4 | 0.046 | 1.000 |

$p=0.9$ 时保留前 3 个，重新归一化：

$$p'=\left[\frac{0.703}{0.953},\frac{0.168}{0.953},\frac{0.082}{0.953}\right]=[0.738,0.176,0.086].$$

**优点**：自适应。分布尖锐时自动少留，分布平坦时自动多留。

### 2.5 min-p：2024 后的实用默认

保留概率大于 $\tau\cdot p_{\max}$ 的 token：

$$\text{keep}=\{i: p_i\ge\tau\cdot\max_j p_j\}.$$

$\tau=0.05$ 时，只有概率不低于最高概率 5% 的 token 才保留。**比 top-p 更稳**，尤其在长尾分布上。

### 2.6 重复惩罚

$$z_i'=\begin{cases}z_i/\theta, & i\in\text{已出现}\\ z_i, & \text{否则}\end{cases}$$

$\theta>1$ 时降低已出现 token 的 logit。**副作用**：太高会让模型不敢用必要的重复词（比如“的”“是”），语句变得别扭。

### 2.7 采样 vs 贪心 vs beam

| 方式 | 做法 | 适合 | 缺点 |
| --- | --- | --- | --- |
| 贪心 | 取 argmax | 确定性任务 | 容易重复 |
| 采样 | 按分布抽 | 创意写作 | 不稳定 |
| beam | 保留 $b$ 条路径 | 翻译、摘要 | 贵、偏短 |

beam 的代价：每步要维护 $b$ 个序列，显存与时间约 $\times b$。

### 2.8 生成循环到底做了什么

```python
while not finished:
    logits = model(input_ids, past_key_values=cache)
    logits = logits[:, -1, :]              # 只取最后一个位置
    logits = logits_processor(input_ids, logits)
    logits = logits_warper(input_ids, logits)
    probs = softmax(logits)
    next_token = sample(probs)
    input_ids = cat([input_ids, next_token])
```

**两个提速关键**：

1. **KV cache**：不重算历史；
2. **`logits_to_keep=1`**：只算最后一个位置的输出头（大词表时省很多）。

### 2.9 KV cache 的账

$$M_{\text{KV}}=2\times L\times T\times d_{\text{model}}\times b.$$

7B：$L=32$、$d=4096$、$T=2048$、bf16（2 字节）：

$$2\times32\times2048\times4096\times2=1{,}073{,}741{,}824\ \text{B}=1\ \text{GiB}.$$

**每 2048 token 约 1 GiB。** 32K 上下文就是 16 GiB，比很多模型的权重还大。这就是长上下文贵的根本原因。

---

## 3. 上下文学习

### 3.1 它不是“学会”，是“激活”

ICL 不改权重。它做的是：**用上下文里的示例，把模型已经具备的能力“指”出来**。

三种解释：

| 解释 | 直觉 |
| --- | --- |
| 感应头 | 注意力学会“匹配并复制”模式 |
| 隐式梯度 | 前向过程等价于一次很小的权重更新 |
| 贝叶斯 | 示例更新了对任务的先验 |

**工程含义**：如果预训练里根本没有这个能力，给再多示例也没用。示例治的是“与先验冲突的规则”，不是“模型不会”。

### 3.2 示例怎么选

| 策略 | 做法 | 适合 |
| --- | --- | --- |
| 随机 | 随便取 | 基线 |
| 相似 | 检索最相似的 | 分类、抽取 |
| 多样 | 覆盖不同类别 | 防止偏置 |
| 难度排序 | 由易到难 | 推理任务 |
| 对抗 | 加入易错样本 | 提升鲁棒性 |

**经验**：示例的**格式一致性**比数量更重要。3 个格式统一的示例，常好过 10 个格式混乱的。

### 3.3 CoT：用 token 换计算步数

$$\text{成本}=(\text{prompt}+\text{CoT}+\text{answer})\times\text{单价}.$$

**手算**：prompt 500、CoT 300、answer 100，输出单价 2 元/百万：

$$\text{每次}= \frac{300\times2 + 100\times2}{10^6}=0.0008\ \text{元}.$$

一百万次就是 800 元。**CoT 的收益必须大于这笔钱。**

什么时候值得：

| 任务 | 值得 | 不值得 |
| --- | --- | --- |
| 数学、逻辑 | 是 | — |
| 多步抽取 | 是 | — |
| 简单分类 | — | 是 |
| 事实问答 | — | 是 |

### 3.4 ToT：用 token 换搜索

ToT 把生成变成树搜索：

```text
         根
       /  |  \
      A   B   C        ← 生成候选
      |   |   |
     评估 评估 评估     ← 打分
      |
     展开 → 评估 → 回溯
```

**成本**：分支 $b$、深度 $d$，节点数约 $b^d$。

$b=3$、$d=3$：$27$ 个节点。每个节点 500 token，就是 13,500 token，**是单次 CoT 的 27 倍**。

| 方法 | token 倍数 | 适合 |
| --- | --- | --- |
| 直接回答 | 1 | 简单任务 |
| CoT | 2–5 | 多步推理 |
| Self-consistency | 5–20 | 有唯一答案 |
| ToT | 20–100 | 需要搜索与回溯 |

### 3.5 一个最小的 ToT 实现

```python
def tot(problem, breadth=3, depth=3):
    frontier = [problem]
    for _ in range(depth):
        candidates = []
        for state in frontier:
            for _ in range(breadth):
                candidates.append(generate_next(state))
        scored = [(score(c), c) for c in candidates]
        frontier = [c for _, c in sorted(scored, reverse=True)[:breadth]]
    return best(frontier)
```

**注意**：`score` 可以是模型自评、规则校验或外部工具。**没有可靠打分，ToT 只是随机游走。**

---

## 4. Hugging Face 四件套

### 4.1 各管什么

| 库 | 作用 | 现在还需要吗 |
| --- | --- | --- |
| transformers | 模型与分词器 | 必须 |
| datasets | 数据加载与处理 | 必须 |
| accelerate | 分布式与混合精度 | 必须（Trainer 底层） |
| evaluate | 指标 | 可选，已进入维护模式 |
| peft | 微调 | 微调必装 |
| trl | 对齐训练 | 对齐必装 |

**关于 Evaluate**：官方已声明只做维护，新项目建议直接用 `sklearn.metrics` 或 `seqeval`。

### 4.2 AutoClass 怎么选模型

```python
from transformers import AutoConfig, AutoModel

config = AutoConfig.from_pretrained(model_id)
print(config.model_type)          # 例如 "llama"
model = AutoModel.from_pretrained(model_id)
```

`AutoModel` 读 `config.model_type`，从注册表里选对应的类。**这也是为什么自定义模型必须注册。**

### 4.3 2026 年必须会的四个参数

| 参数 | 作用 | 不写的后果 |
| --- | --- | --- |
| `torch_dtype` | 加载精度 | 默认 fp32，显存翻倍 |
| `device_map` | 分片加载 | 单卡装不下 |
| `attn_implementation` | `sdpa`/`flash_attention_2` | 慢、显存高 |
| `quantization_config` | 4/8 bit | 大模型起不来 |

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="sdpa",
)
```

### 4.4 chat template

```python
messages = [{"role": "user", "content": "你好"}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
```

**不要手拼特殊 token**。不同模型的模板不同（ChatML、Llama-2、Qwen），手拼必错。

### 4.5 Trainer 的三个坑

| 坑 | 现象 | 修正 |
| --- | --- | --- |
| `evaluation_strategy` 改名 | TypeError | 新版用 `eval_strategy` |
| 没设 `report_to` | 偷偷连 wandb | 显式设 `"none"` |
| 没设 `bf16` | 默认 fp32，慢且费显存 | 按硬件设 |

---

## 5. 勘误与补充

| 编号 | 位置 | 正文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| A1 | ch6-18 L486 | MoE 代码无容量/aux/z-loss | 与理论脱节，无法训练 | 补三件套 |
| A2 | ch6-18 L409 | Mixtral “13B 超越 GPT-3.5” | HumanEval 仍低 | 改为“接近” |
| A3 | ch6-18 L266 | CF 只讲 1.0/1.25 | 未讲 CF<1 的丢弃率 | 补 §1.3 |
| A4 | ch6-18 L298 | “高斯标准差 1.0→0.1” | 实际是初始化 scale 缩 10 倍 | 改表述 |
| A5 | ch6-18 L480 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |
| A6 | ch6-19 L86 | GenerationConfig 与模型 config 不符 | 默认值与示例不同源 | 标注来源 |
| A7 | ch6-19 L122 | `expand_size=max(beams, returns)` | 新版公式不同 | 查当前实现 |
| A8 | ch6-19 全章 | 未提 min-p | 2024 后主流 | 补 §2.5 |
| A9 | ch6-19 L291 | 参考文献未被正文引用 | 悬空引用 | 补引用或删 |
| A10 | ch6-20 L116 | CoT 未引 Kojima 2022 | 证据链不全 | 补引用 |
| A11 | ch6-20 L180 | 说 ToT 可用 Python 实现 | 无伪码 | 补 §3.5 |
| A12 | ch5-16 L248 | `eval_strategy` 无版本说明 | 旧版报错 | 注明 ≥4.41 |
| A13 | ch5-16 L16 | 把 Evaluate 列为四大核心库 | 已停止活跃开发 | 标注维护模式 |
| A14 | ch5-16 全章 | 缺 chat template/量化/attn | 2026 年不够用 | 补 §4.3–4.4 |

---

## 6. 自测

**1. MoE 省显存还是省算力？**

省算力。总参数不变，权重显存按总参数算。

**2. 8 个专家、top-2、4096 token、CF=1.25，每个专家容量多少？**

$4096\times2/8\times1.25=1280$。

**3. aux loss 在完全均匀时等于多少？**

$\alpha$。坍缩时是 $\alpha E$。

**4. 温度改变 token 的排序吗？**

不改。它只改变分布的尖锐程度。

**5. top-p=0.9 与 top-k=3 的区别？**

top-p 按累积概率自适应截断；top-k 固定数量。

**6. 为什么长上下文显存涨得快？**

KV cache 与序列长度线性增长，2048 token 约 1 GiB。

**7. ICL 能教会模型新知识吗？**

很难。它主要激活已有能力；新知识要靠 RAG 或继续预训练。

**8. ToT 的成本怎么估？**

节点数约 $b^d$，乘以每节点 token 数。

**9. `AutoModel` 怎么知道用哪个类？**

读 `config.model_type`，查注册表。

**10. 为什么不能手拼 chat 模板？**

不同模型的特殊 token 与顺序不同，手拼会错位。

---

## 7. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| MoE 输出 | $\sum_{i\in\text{Top-}k}p_iE_i$ | top-2 常见 |
| 专家容量 | $Tk\,\text{CF}/E$ | CF 1.0–1.25 |
| aux loss | $\alpha E\sum f_iP_i$ | 均匀时 $\alpha$ |
| z-loss | $(\log\sum e^{g_i})^2$ | 稳 logits |
| 温度 | $z/T$ | 不改排序 |
| top-p | 累积概率截断 | 自适应 |
| min-p | $p_i\ge\tau p_{\max}$ | 2024 后常用 |
| KV cache | $2LTd\,b$ | 2048 token 约 1 GiB |
| CoT 成本 | 输出 token × 单价 | 2–5 倍 |
| ToT 成本 | $b^d$ 节点 | 20–100 倍 |
| 加载精度 | `torch_dtype` | 默认 fp32 |

---

## 8. 参考

1. Shazeer, N. et al. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. 2017. <https://arxiv.org/abs/1701.06538>
2. Fedus, W. et al. Switch Transformers. 2021. <https://arxiv.org/abs/2101.03961>
3. Jiang, A. Q. et al. Mixtral of Experts. 2024. <https://arxiv.org/abs/2401.04088>
4. DeepSeek-AI. DeepSeekMoE. 2024. <https://arxiv.org/abs/2401.06066>
5. Holtzman, A. et al. The Curious Case of Neural Text Degeneration. 2019. <https://arxiv.org/abs/1904.09751>
6. Wei, J. et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. 2022. <https://arxiv.org/abs/2201.11903>
7. Yao, S. et al. Tree of Thoughts. 2023. <https://arxiv.org/abs/2305.10601>
8. Hugging Face transformers 文档：<https://huggingface.co/docs/transformers>
