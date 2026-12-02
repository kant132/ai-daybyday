# 第 3 章：大语言模型基础：Agent 工程师需要的那 20%

> **对应 hello-agents**：`docs/chapter3/第三章 大语言模型基础.md`（1022 行）+ `code/chapter3/`（`BPE.py` 34 行、`N_gram.py` 30 行、`Qwen.py` 59 行、`Transformer.py` 248 行、`Word_Embedding.py` 22 行）
>
> **对应 Happy-LLM**：`../happy-llm-notes/第一章 补充资料：NLP 数学基础与文本表示.md` §3 N-gram、§6 子词与分词；`第二章 补充资料：Transformer 数学推导与工程细节.md` §2 至 §6、§12 解码；`第二章 补充资料：encode 与 decode 深入理解.md` §1 Tokenizer；`第四章 补充资料：LLM 的定义、能力与三阶段训练.md` §1、§2
>
> **对应 Base LLM**：`../base-llm/01 NLP 概述与环境准备.md` §3；`02 文本表示与词向量.md` §2、§6；`04 注意力机制与 Transformer.md` §2 至 §4；`05 预训练模型与 Hugging Face.md` §5；`06 大模型架构：LLaMA2、MoE、解码与 ICL.md` §3
>
> **一句话**：Agent 工程师不需要会训模型，但必须会算 token、调采样、管上下文、约束输出、识别幻觉；这五件事决定了你的系统是“能用”还是“每天都在烧钱和修 JSON”。

---

## 1. 这一章在课程里的位置

第 3 章是全书最像“教材”的一章：从 N-gram 一路讲到 Transformer、提示工程、分词、开源模型、缩放法则与幻觉。对要训模型的人是必修，对要做 Agent 的人是**参考书**。

原因很简单：Agent 工程师的日常工作不碰权重，碰的是权重外面的那层：

| 你真正会做的事 | 需要的 LLM 知识 | 本章对应节 | 优先级 |
| --- | --- | --- | --- |
| 估算一次任务多少钱 | tokenizer、输入/输出计价 | 3.2.2 | 必须懂 |
| 让工具调用稳定 | temperature、top_p、结构化输出 | 3.2.1 | 必须懂 |
| 不让上下文爆掉 | 上下文窗口、截断、KV cache | 3.2.2、3.3 | 必须懂 |
| 判断模型是不是在编 | 幻觉分类、知识截止 | 3.3.2 | 必须懂 |
| 选模型 | 能力、成本、延迟、上下文 | 3.2.4 | 必须懂 |
| 读懂框架源码 | 注意力、位置编码、掩码 | 3.1.2 | 认得即可 |
| 自己训基座 | 缩放法则、预训练目标 | 3.3.1 | 可跳过 |

**读法建议**：

- 已经会调 API 的人，直接读 §2、§3、§4，把 §3.1 的推导当查阅；
- 没写过 Transformer 的人，至少把 §3.2 的形状表走一遍，否则你调 `max_tokens` 时不知道钱花在哪；
- 不要在本章停太久。第 4 章的状态机才是 Agent 工程的正文。

---

## 2. 概念主线：一次调用到底发生了什么

### 2.1 从文本到 token，再到一次采样

把一次聊天调用拆成流水线：

```text
文本
  -> tokenizer：切成 token，映射成 id
  -> embedding：id 变成向量
  -> Transformer：N 层注意力 + FFN，输出每个位置的隐状态
  -> LM head：最后一个位置映射到词表 logits
  -> 采样：temperature / top-k / top-p 调整分布，选一个 token
  -> detokenize：id 变回文本
  -> 重复，直到 stop 或 max_tokens
```

**模型只做一件事：给定前文，输出下一个 token 的概率分布。** 记忆、工具、循环、重试，都是模型外面的事。这句话听起来简单，但它解释了很多现象：

- 为什么模型会“忘记”很早的对话？因为上下文窗口有限，或者被截断了；
- 为什么同一个问题两次答案不同？因为采样有随机性；
- 为什么 JSON 偶尔坏？因为模型输出的是 token 序列，不是结构化对象；
- 为什么工具调用会“幻觉”出不存在的函数？因为函数名也是 token，模型可以编。

### 2.2 tokenizer：token 不是字，也不是词

BPE 的核心是“从字符开始，反复合并最高频的相邻对”。它解决的是词表大小与未登录词的矛盾：

- 按词切：词表爆炸，OOV 无解；
- 按字符切：词表小，但序列长、语义弱；
- 按子词切：常见词整块保留，罕见词拆成片段。

对 Agent 工程师，重要的不是 BPE 的合并细节，而是四个事实：

| 事实 | 工程后果 |
| --- | --- |
| 同一段文本，不同 tokenizer 的 token 数不同 | 换模型必须重新算预算 |
| 中文通常比英文更“费 token” | 中文任务成本可能高 1.5 到 2 倍 |
| 代码、JSON、URL 的 token 密度低 | 工具 schema 和结构化输出很贵 |
| 数字和标点的切法不直观 | `2+2` 与 `2 + 2` 可能 token 数不同 |

粗略估算（只用于心算，精确值必须用 tokenizer）：

| 内容 | 大约 token 数 | 备注 |
| --- | --- | --- |
| 1 个英文单词 | 1.3 | 长词会拆 |
| 1 个汉字 | 1 到 2 | 取决于模型与词表 |
| 1 行 JSON | 10 到 30 | key 名重复也收费 |
| 1 页 A4 中文 | 800 到 1500 | 字体、行距影响很大 |
| 1 张 1024×1024 图片 | 数百到上千 | 视觉 token 另算 |

### 2.3 采样：改的是分布形状

模型输出 logits $z_i$，softmax 后得到概率：

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

温度 $T$ 改写为：

$$
p_i^{(T)} = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
$$

- $T \to 0$：分布变尖，趋近贪心；
- $T = 1$：原始分布；
- $T > 1$：分布变平，长尾更容易被选中。

Top-k 只保留概率最高的 $k$ 个 token，再归一化；Top-p 保留累计概率达到 $p$ 的最小集合，再归一化。

三者一起用时，**顺序是实现相关的**。常见实现是“温度 -> top-k -> top-p”，但不同厂商、不同推理框架（vLLM、TensorRT-LLM、各家 API）可能不同。正文说“实际候选集为两者的交集”，在“先 k 后 p”的实现里成立；换成“先 p 后 k”就不一定。**不要把它当成跨厂商的硬保证。**

### 2.4 上下文窗口：不是“能装多少字”，而是“能装多少 token”

上下文窗口是输入 token 加输出 token 的上限。工程上要分成四块预算：

$$
\text{window} \ge \text{system} + \text{tools} + \text{history} + \text{retrieval} + \text{output reserve}.
$$

一个常见的 128k 模型，实际可用可能只有 100k：

- 系统提示 800；
- 工具 schema 1200；
- 历史 6000；
- RAG 片段 20000；
- 输出预留 4000；
- 安全余量 2000。

剩下的才是“当前问题”。**上下文不是免费的**：注意力计算随长度增长，首 token 延迟（TTFT）随输入长度上升，长上下文还会出现“中间遗忘”（lost in the middle）。

### 2.5 结构化输出：把自由文本关进 schema

三种手段，稳定性从低到高：

| 手段 | 原理 | 稳定性 | 成本 |
| --- | --- | --- | --- |
| Prompt 要求 JSON | 靠模型遵循 | 中 | 低 |
| JSON mode | 解码时约束为合法 JSON | 较高 | 低 |
| Function calling / schema | 工具名与参数受 schema 约束 | 高 | 中 |
| 语法约束解码 | 每个 token 按语法掩码 | 最高 | 高，依赖推理框架 |

即使有 schema，也要做三件事：

1. **解析**：`json.loads` 或厂商 SDK；
2. **校验**：类型、必填、枚举、范围；
3. **修复**：失败时把错误信息回灌给模型，重试一次；仍失败则走兜底。

### 2.6 幻觉与知识截止：模型不知道“自己不知道”

幻觉至少分三类：

| 类型 | 定义 | 例子 |
| --- | --- | --- |
| 事实性 | 与现实不符 | 编造不存在的论文 |
| 忠实性 | 与输入不符 | 摘要里加入原文没有的结论 |
| 内在 | 自相矛盾 | 同一段里前后数字冲突 |

原因不是“模型故意骗人”，而是：

- 训练数据有错、有冲突；
- 目标是“下一个 token 最可能”，不是“事实为真”；
- 没有内置的事实核查模块；
- 知识截止到训练数据的时间点。

工程上的缓解顺序应该是：**先工具/RAG，再校验，再让模型自省**。让模型“再想想”是最便宜但最不可靠的一层。

---

## 3. 机制拆解：只做“能对上形状”的核对

### 3.1 `BPE.py`：合并过程与词表大小

`BPE.py` 的语料是四个词：`hug`、`pug`、`pun`、`bun`，每个词末尾加 `</w>`。初始符号集是：

```text
{h, u, g, p, n, b, </w>}  ->  7 个
```

执行 4 次合并后，词表大小是 $7+4=11$，不是正文 3.2.2.2 说的 10。正文的“大小为 10 的词表”和代码的 `num_merges = 4` 对不上。

实际运行 `BPE.py` 的输出是：

| 轮次 | 合并对 | 合并后 |
| --- | --- | --- |
| 1 | `(u, g)` | `ug` |
| 2 | `(ug, </w>)` | `ug</w>` |
| 3 | `(u, n)` | `un` |
| 4 | `(un, </w>)` | `un</w>` |

这个顺序不是“按字母序”，而是 `max(pairs, key=pairs.get)` 在频率并列时取**字典插入顺序**的第一个。第 1 轮 `(u,g)` 与 `(u,n)` 都是 2 次，先出现的 `(u,g)` 赢；第 3 轮 `(p,u)`、`(u,n)`、`(n,</w>)` 的频次不同，`(u,n)` 以 2 次胜出。**换一个语料顺序，合并结果可能不同**，这是教学实现与工业 BPE 的一个差异（工业实现通常有确定性的 tie-break 规则）。

另一个容易误解的点：`BPE.py:33` 打印的“新词表（部分）”其实是**当前语料的分词结果**，不是词表。真正的词表应该包含所有初始字符和所有合并产生的新符号。代码没有维护这个集合，所以你不能直接拿它去 encode 新词。

### 3.2 `Transformer.py`：形状表

只看形状，`Transformer.py` 是对的。以 `batch=2`、`src_len=10`、`tgt_len=12`、`d_model=512`、`heads=8`、`vocab=5000` 为例：

| 步骤 | 张量 | 形状 |
| --- | --- | --- |
| 输入 | `src` | `(2, 10)` |
| 词嵌入 | `x` | `(2, 10, 512)` |
| 位置编码 | `x` | `(2, 10, 512)` |
| Q/K/V 投影 | `Q` | `(2, 10, 512)` |
| 分头 | `Q` | `(2, 8, 10, 64)` |
| 注意力分数 | `QK^T` | `(2, 8, 10, 10)` |
| 注意力输出 | `head_out` | `(2, 8, 10, 64)` |
| 合并头 | `out` | `(2, 10, 512)` |
| 编码器输出 | `enc` | `(2, 10, 512)` |
| 解码器输出 | `dec` | `(2, 12, 512)` |
| 最终 logits | `out` | `(2, 12, 5000)` |

掩码的形状也要对得上：

- `src_mask`：`(2, 1, 1, 10)`，广播到 `(2, 8, 12, 10)`，用于 cross-attention 屏蔽源端 padding；
- `tgt_mask`：`(2, 1, 12, 12)`，广播到 `(2, 8, 12, 12)`，同时屏蔽目标端 padding 和未来位置。

`Transformer.py:204` 到 `211` 的 `unsqueeze` 与 `tril` 组合是正确的。`Transformer.py:31` 用 `-1e9` 而不是 `torch.finfo(dtype).min`，在 fp16 下会溢出成 `-inf`；对普通 softmax 通常仍能得到 0，但如果某一行全被 mask，就会出现 `NaN`。工业实现一般用 dtype 的最小值。

还有三个“教学简化”，不影响形状，但影响你对生产的判断：

1. 注意力权重没有 dropout；
2. 用的是 Post-LN（先残差后归一化），现代 LLM 多用 Pre-LN；
3. 演示输入没有 padding（`torch.randint(1, ...)`），所以 mask 分支实际上没被测试到。

### 3.3 采样参数对工具调用的影响

工具调用是“结构化输出 + 低随机性”的组合，参数建议：

| 任务 | temperature | top_p | 理由 |
| --- | --- | --- | --- |
| 函数名/参数生成 | 0 到 0.2 | 0.1 到 0.5 | 降低胡编函数名的概率 |
| JSON 抽取 | 0 到 0.2 | 0.1 到 0.5 | 格式稳定优先 |
| 多步推理 | 0 到 0.3 | 0.5 到 0.9 | 需要一点探索，但不能发散 |
| 创意写作 | 0.7 到 1.0 | 0.9 到 1.0 | 多样性优先 |
| 代码生成 | 0 到 0.3 | 0.5 到 0.9 | 正确性优先，允许少量探索 |

**`temperature=0` 不等于确定性。** 浮点累加顺序、批处理、MoE 路由、并行 kernel 都可能让同一个输入产生不同输出。要可复现，除了温度，还要固定模型版本、关闭会引入随机性的采样、记录完整请求。

### 3.4 上下文预算的计算

给一个可复用的预算表：

| 项 | 预算 | 说明 |
| --- | --- | --- |
| 系统提示 | 800 | 角色、格式、约束 |
| 工具 schema | 1200 | 5 个工具，每个约 200 到 300 |
| 对话历史 | 6000 | 保留最近 N 轮，超了做摘要 |
| RAG 片段 | 20000 | 按相关性截断，不按字数 |
| 输出预留 | 4000 | 长答案或代码 |
| 安全余量 | 2000 | 防止 tokenizer 估算误差 |
| 合计 | 34000 | 远小于 128k，但足够大多数任务 |

**为什么不用满 128k？** 因为成本、延迟和“中间遗忘”都会随长度上升。长上下文不是免费的能力，而是昂贵的存储。

### 3.5 一个最小的“解析-校验-修复”骨架

```python
import json

REQUIRED = {"tool": str, "args": dict}

def validate(obj: dict) -> tuple[bool, str]:
    for key, typ in REQUIRED.items():
        if key not in obj:
            return False, f"missing field: {key}"
        if not isinstance(obj[key], typ):
            return False, f"field {key} must be {typ.__name__}"
    if obj["tool"] not in {"get_weather", "search"}:
        return False, f"unknown tool: {obj['tool']}"
    return True, ""

def parse_or_repair(text: str, llm_call) -> dict:
    try:
        obj = json.loads(text)
        ok, err = validate(obj)
        if ok:
            return obj
    except json.JSONDecodeError as exc:
        err = f"invalid json: {exc}"
    # 只重试一次，把错误回灌；仍失败就抛给上层走兜底
    repaired = llm_call(f"上次输出不合法：{err}。请只输出合法 JSON。")
    obj = json.loads(repaired)
    ok, err = validate(obj)
    if not ok:
        raise ValueError(err)
    return obj
```

这段代码的重点不是“修 JSON”，而是**把解析失败变成可观测、可重试的状态**，而不是让整个 Agent 崩掉。

---

## 4. 代码核对与勘误

| # | 位置 | 现象 | 后果 | 建议 |
| --- | --- | --- | --- | --- |
| 1 | `BPE.py:24` 与正文 3.2.2.2 | 正文说构建“大小为 10 的词表”，代码 `num_merges = 4`，初始 7 个符号，最终 11 个 | 按正文数词表会对不上 | 要么改 `num_merges = 3`，要么把正文改成 11 |
| 2 | `BPE.py:33` | 打印的 `list(vocab.keys())` 是语料分词结果，不是词表 | 读者误以为这就是可用的 vocabulary | 单独维护 `vocab_set`，把合并产生的新符号加进去 |
| 3 | `BPE.py:30` | `max(pairs, key=pairs.get)` 在并列时依赖字典插入顺序 | 换语料顺序，合并序列可能变 | 显式 tie-break，例如按字符串排序 |
| 4 | `Qwen.py:3` | 硬编码 `HF_ENDPOINT = "https://hf-mirror.com"` | 在无法访问该镜像的网络里直接失败；也覆盖了用户自己的 endpoint | 改成可选，优先读环境变量 |
| 5 | `Qwen.py:9` | 用的是 `Qwen/Qwen1.5-0.5B-Chat`，正文习题却推荐 Qwen3-0.6B | 模型老旧，部分新特性/模板不支持 | 锁定一个版本，或在 README 说明替代模型 |
| 6 | `Qwen.py:19` | `from_pretrained` 默认 fp32，直接 `.to(device)` | 0.5B 约 2GB 显存/内存，CPU 上很慢 | 用 `torch_dtype=torch.float16` 或 `bfloat16`，并评估设备 |
| 7 | `Qwen.py:44` | `generate` 只传 `input_ids`，没传 `attention_mask` | batch=1 时通常没事，batch>1 或 padding 时会警告/出错 | 传 `attention_mask=model_inputs.attention_mask` |
| 8 | `Qwen.py:51` | 用 `len(input_ids)` 切掉输入部分 | 有 padding 时切片错位，解码出多余 token | 按 `input_ids.shape[1]` 切，或直接 `skip_special_tokens` |
| 9 | `Transformer.py:31` | mask 用 `-1e9` | fp16 下溢出为 `-inf`；全 mask 行可能 `NaN` | 用 `torch.finfo(attn_scores.dtype).min` |
| 10 | `Transformer.py:210` | `torch.ones(..., device=src.device)` | `tgt` 与 `src` 不同设备时崩 | 用 `tgt.device` 或统一设备 |
| 11 | `Transformer.py:110` | `self.pe[:, :x.size(1)]` 假定序列不超过 `max_len` | 超过 5000 直接形状错误 | 加断言或动态扩展 |
| 12 | `Word_Embedding.py:4` 至 `9` | 四个二维向量是人为构造的，`king - man + woman` 精确等于 `queen` | 相似度 1.0000 是构造出来的，不是学到的 | 明确标注“玩具示例”，不要当词向量证据 |
| 13 | `N_gram.py:10` | 用 `P(datawhale)` 的一元概率作为句子首项 | 严格 Bigram 应使用 `<s>` 或条件概率 | 教学可接受，但要在注释里说明 |
| 14 | 正文 3.2.1（544 行） | 声称采样顺序固定为“温度 -> top-k -> top-p” | 不同推理框架顺序不同 | 以目标厂商文档为准，别跨平台假设 |
| 15 | 正文 3.2.4（885 行起） | 模型清单写到 GPT-5、Claude 4、Llama 4 | 版本与价格会快速过期 | 选型看能力/成本/上下文，不背型号 |

**两个需要现场确认的点**：

- `Qwen.py` 的 `Qwen1.5-0.5B-Chat` 在当前 Hugging Face 上是否仍可直接下载、是否需要同意协议，取决于仓库策略；
- 不同 provider 对 `temperature=0` 的处理不同，有的直接 greedy，有的仍保留极小采样。要可复现，必须用同一 provider、同一版本、同一参数做回归。

---

## 5. 工程落地与成本账

### 5.1 成本公式

一次调用的成本：

$$
C = N_{\text{in}} \cdot p_{\text{in}} + N_{\text{out}} \cdot p_{\text{out}},
$$

其中 $N$ 是 token 数，$p$ 是每 token 单价。Agent 的一次任务要做 $T$ 步，每步都要带上历史：

$$
C_{\text{task}} = \sum_{t=1}^{T} \left( N_{\text{in},t} \cdot p_{\text{in}} + N_{\text{out},t} \cdot p_{\text{out}} \right).
$$

如果历史线性增长，$N_{\text{in},t} \approx N_0 + (t-1)\Delta$，总输入是 $O(T^2)$。这就是为什么“多步 Agent”比“单次问答”贵得多。

### 5.2 一个具体的账

假设一次 RAG + 工具调用：

- 系统 800；
- 工具 schema 1200；
- 历史 6000；
- RAG 片段 20000；
- 输出 800；
- 单价：输入 2 元/百万，输出 8 元/百万。

$$
(800+1200+6000+20000)\times 2\times10^{-6}
+ 800\times 8\times10^{-6}
= 0.056 + 0.0064 = 0.0624 \text{ 元}.
$$

一天 1 万次就是 624 元。如果每步都重发 20k 的 RAG 片段，6 步就是 3.7 倍左右的输入成本。**优化顺序应该是：先减历史与检索，再换更便宜的模型，最后才考虑缓存。**

### 5.3 三个容易忽略的成本

1. **结构化输出的重试**：一次 JSON 修复就多一轮完整输入；如果修复率 5%，成本增加约 5%，但如果失败重试 3 次，最坏情况翻倍。
2. **工具返回的 token**：搜索 API 返回 3 条摘要可能 500 token，返回整页 HTML 可能 5000 token。工具层必须裁剪。
3. **长上下文的延迟**：128k 输入的 TTFT 可能是 8k 的几倍；用户感知的是等待，不是单价。

### 5.4 模型选型矩阵

| 场景 | 首选 | 备选 | 不要用 |
| --- | --- | --- | --- |
| 高频分类/路由 | 小模型、微调或规则 | 中等模型 | 大模型，浪费 |
| 工具调用 | 指令遵循强、支持 function calling | JSON mode 模型 | 不支持结构化的旧模型 |
| 长文档 | 长上下文 + RAG | 分段摘要 | 硬塞满窗口 |
| 代码生成 | 代码专长模型 | 通用大模型 | 小模型硬撑 |
| 高合规 | 可私有化、可审计 | 有日志的 API | 无法追溯的闭源服务 |

### 5.5 必须懂与可跳过

**必须懂**：

- token 计数与计价；
- temperature / top_p / max_tokens 的取舍；
- 上下文预算与截断；
- JSON schema、function calling、解析失败重试；
- 幻觉分类与知识截止。

**可跳过（用到再回查）**：

- BPE 的完整合并证明；
- 多头注意力的矩阵推导；
- 位置编码的正弦/余弦推导；
- 缩放法则的拟合细节；
- 各厂商模型版本清单。

---

## 6. 与另两套教程的分工

| 教程 | 对应内容 | 本章不重复什么 |
| --- | --- | --- |
| Happy-LLM 第一章 §3 | N-gram、马尔可夫假设、稀疏与平滑 | 不重推语言模型公式 |
| Happy-LLM 第一章 §6 | 子词、BPE、WordPiece、SentencePiece | 不重讲分词算法史 |
| Happy-LLM 第二章 §2 至 §6 | 注意力、多头、掩码、位置编码 | 不重推 Transformer |
| Happy-LLM 第二章 §12 | 从 logits 到文本的解码 | 不重讲 greedy/beam |
| Happy-LLM 第二章 encode/decode §1 | Tokenizer 的 encode/decode | 不重讲特殊 token |
| Happy-LLM 第四章 §1、§2 | LLM 定义与三阶段训练 | 不重讲预训练/SFT/RLHF |
| Base LLM 01 §3 | 四个时代 | 不重讲 NLP 史 |
| Base LLM 02 §2、§6 | 分词与 Word2Vec | 不重推词向量 |
| Base LLM 04 | 注意力与 Transformer | 不重推公式 |
| Base LLM 05 §5 | Hugging Face 四件套 | 不重讲 `from_pretrained` |
| Base LLM 06 §3 | 解码策略 | 不重推采样算法 |

**本章真正新增的是“账”和“接缝”**：token 怎么算钱、采样怎么影响工具调用、上下文怎么爆、JSON 怎么坏、幻觉怎么识别。这些在另外两套教程里讲得少。

---

## 7. 练习

### 练习 1：数一次真实请求的 token（30 分钟）

选一段 500 字中文 + 一段 30 行 JSON，用你目标模型的 tokenizer 分别计数；再按输入/输出单价算一次调用的成本。

**验收**：给出一张表，列 `内容 / 字符数 / token 数 / 单价 / 成本`；估算值与实际账单误差在 10% 以内。

### 练习 2：采样参数对 JSON 的影响（30 分钟）

同一个抽取任务，分别用 `temperature=0`、`0.7`、`1.0`，各跑 10 次，统计 JSON 合法率与字段正确率。

**验收**：给出三组合法率；解释为什么 `temperature=0` 也可能出现不一致；给出你推荐的参数。

### 练习 3：把上下文预算压到 8k（30 分钟）

拿一个长文档问答任务，把系统、工具、历史、检索、输出五块预算列出来，压缩到 8k 以内。

**验收**：压缩后仍能回答 3 个关键问题；记录哪些内容被截断、用什么策略（摘要/重排/分段）。

### 练习 4：给 `Transformer.py` 加 padding 测试（30 分钟）

构造一个带 `0` padding 的 `src` 和 `tgt`，跑一次前向，检查输出形状与 mask 行为；再把 `-1e9` 改成 `torch.finfo(...).min`，对比。

**验收**：输出形状仍为 `(batch, tgt_len, vocab)`；说明 padding 位置是否影响非 padding 位置的输出；记录 `NaN` 是否出现。

### 练习 5：写一个“幻觉三问”（25 分钟）

对一个你熟悉的领域，设计三个问题：一个事实题、一个反事实题、一个来源题。用两个不同模型各跑一次。

**验收**：给出一张对比表，列 `问题 / 模型 A / 模型 B / 是否可核验 / 失败类型`；指出哪个模型更容易“自信地编”。

### 练习 6：算一次 Agent 的 TCO（30 分钟）

假设 6 步任务、每步输入 8k、输出 300、每天 5000 次，算日成本与月成本；再算“把 RAG 从 20k 降到 8k”后的节省比例。

**验收**：给出公式、假设、结果；节省比例与你的直觉一致，并能解释差异来源。

---

## 8. 速查表

| 项 | 记住这个 | 工程动作 |
| --- | --- | --- |
| token | 计费与窗口的单位 | 用目标 tokenizer 实测 |
| BPE | 高频相邻对合并 | 不要手算，调 tokenizer |
| temperature | 改分布陡峭度 | 工具调用用 0 到 0.2 |
| top_p | 截断累计概率 | 与 top_k 二选一即可 |
| 上下文 | 输入 + 输出总预算 | 留 10% 到 20% 安全余量 |
| JSON | 模型输出不是对象 | 解析、校验、修复三步 |
| 幻觉 | 流畅不等于正确 | 工具/RAG 优先于自省 |
| 知识截止 | 模型不知道新事件 | 时效问题必须接检索 |
| 成本 | 输入与输出分开算 | 历史增长是 $O(T^2)$ |
| 延迟 | TTFT + 解码 | 长上下文先算 TTFT |

---

## 9. 参考

- 正文：`D:\code\hello-agents\docs\chapter3\第三章 大语言模型基础.md`
- 代码：`D:\code\hello-agents\code\chapter3\`
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第一章 补充资料：NLP 数学基础与文本表示.md` §3、§6
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第二章 补充资料：Transformer 数学推导与工程细节.md` §2 至 §6、§12
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第二章 补充资料：encode 与 decode 深入理解.md` §1
- Base LLM：`D:\ai-daybyday\base-llm\04 注意力机制与 Transformer.md`
- Base LLM：`D:\ai-daybyday\base-llm\06 大模型架构：LLaMA2、MoE、解码与 ICL.md` §3
- Vaswani et al., “Attention Is All You Need,” NeurIPS 2017
- Hoffmann et al., “Training Compute-Optimal Large Language Models,” 2022
