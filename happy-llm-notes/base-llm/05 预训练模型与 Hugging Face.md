# 第 5 章：预训练模型与 Hugging Face

> **对应 base-llm**：`docs/chapter5/13_Bert.md`（359 行）、`14_GPT.md`（391 行）、`15_T5.md`（280 行）、`16_HuggingFace.md`（326 行）
>
> **对应 Happy-LLM**：`第三章 补充资料：预训练范式的三条路线`
>
> **一句话**：这一章是“三条路线 + 一套工具”。BERT 是双向理解，GPT 是单向生成，T5 是万物皆文本。三者共享同一个 Transformer，差别只在**结构、可见性、训练目标**。Hugging Face 则是把这三件事工程化的四件套。

---

## 1. 三条路线的判据

判断一个预训练模型属于哪条路线，只看三个问题：

| 问题 | BERT | GPT | T5 |
| --- | --- | --- | --- |
| 用编码器还是解码器？ | 编码器 | 解码器 | 编码器 + 解码器 |
| token 能看几边？ | 双向 | 只看左边 | 编码器双向、解码器因果 |
| 训练目标是什么？ | 填空（MLM） | 预测下一个 | 片段重构 |

**一句话记忆**：

- BERT：**看懂**（表示）；
- GPT：**接着说**（生成）；
- T5：**都变成文本到文本**（统一）。

---

## 2. BERT

### 2.1 规模

| 模型 | 层数 | 隐藏维 | 头数 | 参数 |
| --- | --- | --- | --- | --- |
| Base | 12 | 768 | 12 | 约 1.1 亿 |
| Large | 24 | 1024 | 16 | 约 3.4 亿 |

**和原版 Transformer 的差别**：原版是 6 层编码器 + 6 层解码器；BERT 只取编码器，并加深加宽。

### 2.2 输入表示

$$\text{input}=\text{token emb}+\text{segment emb}+\text{position emb}.$$

| 特殊 token | 作用 |
| --- | --- |
| `[CLS]` | 句子级表示，接分类头 |
| `[SEP]` | 分隔句子 |
| `[PAD]` | 对齐长度 |
| `[MASK]` | 掩码位置 |
| `[UNK]` | 未登录词 |

**注意**：BERT 的位置编码是**可学习**的，最大长度固定（通常 512）。超过要截断或换模型。

### 2.3 MLM：15% 与 80/10/10

对每个序列随机选 15% 的 token 作为预测目标。被选中的 token 里：

| 比例 | 替换成 | 目的 |
| --- | --- | --- |
| 80% | `[MASK]` | 强制用上下文预测 |
| 10% | 随机词 | 引入噪声、逼模型看上下文 |
| 10% | 原词 | 缓解预训练/微调不一致 |

**为什么不是 100% `[MASK]`**：微调时没有 `[MASK]`，模型会学到“只有看到 `[MASK]` 才需要预测”的捷径。80/10/10 是为了让模型对真实输入也保持预测能力。

**手算**：序列 128 token，15% 是 19.2，取 19 个；其中约 15 个变 `[MASK]`、2 个随机、2 个不变。

### 2.4 NSP：一个被后续工作质疑的任务

NSP 判断句子 B 是否是 A 的下一句，50% 正例、50% 随机负例。

| 观点 | 依据 |
| --- | --- |
| 原始论文：有用 | 移除后 QNLI/MNLI 掉点 |
| RoBERTa/ALBERT：没用 | 更大数据下移除更好 |

**工程结论**：今天的 BERT 类模型大多不再用 NSP。做句对任务时，直接用 `[CLS]` + 下游微调更可靠。

### 2.5 微调

```python
from transformers import BertModel, BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

enc = tokenizer(" hello world ", return_tensors="pt")
out = model(**enc)
cls = out.last_hidden_state[:, 0]      # [CLS]
pooled = out.pooler_output             # 经过 tanh 的池化
```

| 做法 | 取什么 | 适合 |
| --- | --- | --- |
| 句子分类 | `pooler_output` 或 `[CLS]` | 情感、主题 |
| 序列标注 | `last_hidden_state` | NER、POS |
| 句向量 | mean pooling | 检索、相似度 |

**坑**：`pooler_output` 经过一个 `tanh` 的线性层，不是原始 `[CLS]`。做句向量检索时，mean pooling 通常比 pooler 更好。

---

## 3. GPT

### 3.1 三代的关键变化

| 代 | 参数 | 训练方式 | 关键点 |
| --- | --- | --- | --- |
| GPT-1 | 1.17 亿 | 预训练 + 有监督微调 | 输入变换统一任务 |
| GPT-2 | 15 亿 | 零样本 | 语言模型即多任务 |
| GPT-3 | 1750 亿 | 少样本/上下文学习 | 不更新参数，靠提示 |

**GPT-1 的输入变换**：分类在句首句尾加 `Start`/`Extract`；蕴含用 `Delim` 拼前提和假设；相似度把两个句子按两种顺序各跑一次再相加。

### 3.2 架构演进

| 变化 | GPT-1 | GPT-2/3 |
| --- | --- | --- |
| 归一化位置 | Post-Norm | Pre-Norm |
| 上下文长度 | 512 | 1024 / 2048 |
| 分词 | BPE | 字节级 BPE |
| 位置编码 | 可学习 | 可学习 |

**Pre-Norm 为什么重要**：把 LayerNorm 放到子层输入，残差路径上没有归一化，梯度可以直通，深层（96 层）才训得动。

### 3.3 GPT 与 BERT 的差异

| 维度 | BERT | GPT |
| --- | --- | --- |
| 结构 | 编码器 | 解码器 |
| 可见性 | 双向 | 因果 |
| 目标 | MLM | CLM |
| 擅长 | 理解、分类、抽取 | 生成、对话 |
| 微调 | 任务头 | 提示/指令 |

**注意**：这不是“谁更强”，是**目标不同**。做分类 BERT 类模型仍然又小又快；做生成必须因果模型。

### 3.4 一个常见误解

“GPT 就是更大的 N-gram”——只在“预测下一个 token”这一层成立。GPT 的注意力可以看全上下文，参数共享，能泛化到没见过的组合；N-gram 是查表，未见组合概率为 0。**别用 N-gram 的直觉去预测 GPT 的长度泛化能力。**

---

## 4. T5：万物皆文本

### 4.1 Text-to-Text

所有任务都写成“输入文本 → 输出文本”：

| 任务 | 输入 | 输出 |
| --- | --- | --- |
| 翻译 | `translate English to German: ...` | 德语文本 |
| 分类 | `sst2 sentence: ...` | `positive` |
| 摘要 | `summarize: ...` | 摘要 |
| 回归 | `stsb sentence1: ... sentence2: ...` | `3.8` |

**好处**：一个模型、一个 loss、一套解码。**代价**：分类任务要生成类别词，比直接接分类头慢。

### 4.2 Span Corruption

| 步骤 | 做法 |
| --- | --- |
| 破坏 | 随机选连续片段，替换成哨兵符 |
| 重构 | 解码器生成被遮片段 |

**关键数字**：遮 15% token，平均片段长度 3。

**示例**：

```text
原文：黑神话悟空是一款以中国神话为背景的动作角色扮演游戏。
输入：黑神话悟空是一款<extra_id_0>的动作<extra_id_1>游戏。
输出：<extra_id_0>以中国神话为背景<extra_id_1>角色扮演<extra_id_2>
```

**哨兵符的作用**：告诉解码器“现在该恢复哪一段”。末尾的 `<extra_id_2>` 充当结束符。

**与 BERT MLM 的区别**：

| 维度 | BERT MLM | T5 Span |
| --- | --- | --- |
| 遮什么 | 单个 token | 连续片段 |
| 输出 | 只输出被遮 token | 输出片段 + 哨兵 |
| 结构 | 编码器 | 编码器 + 解码器 |
| 难度 | 较低 | 较高（要生成多 token） |

### 4.3 相对位置分桶

T5 不用绝对位置，而是把相对距离分桶：

| 距离 | 桶 |
| --- | --- |
| 1 | 0 |
| 2 | 1 |
| 3 | 2 |
| 4–7 | 3–4 |
| 8–15 | … |
| >128 | 最后一桶 |

**直觉**：近距离精细、远距离粗粒度。32 个桶、最大距离 128 是常见配置。

---

## 5. Hugging Face 四件套

### 5.1 各管什么

| 库 | 作用 | 现状 |
| --- | --- | --- |
| transformers | 模型、分词器、pipeline | 核心 |
| datasets | 数据加载、map、流式 | 核心 |
| accelerate | 分布式、混合精度 | Trainer 底层 |
| evaluate | 指标 | **维护模式**，新项目可用 sklearn |
| peft | 微调适配器 | 微调必装 |
| trl | 对齐训练 | 对齐必装 |

### 5.2 Pipeline

```python
from transformers import pipeline

clf = pipeline("sentiment-analysis")
clf("I love this movie")
```

Pipeline = 预处理 + 推理 + 后处理。适合 demo，不适合生产（难控制 batch、超时、并发）。

### 5.3 AutoClass

```python
from transformers import AutoConfig, AutoTokenizer, AutoModel

config = AutoConfig.from_pretrained(model_id)
print(config.model_type)          # "bert" / "llama" / ...
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id)
```

`AutoModel` 读 `config.model_type`，从注册表选类。**自定义模型必须注册**，否则 AutoClass 找不到。

### 5.4 Datasets 的两个开关

```python
ds = load_dataset("rotten_tomatoes")
ds = ds.map(tokenize, batched=True, num_proc=4)
```

| 开关 | 作用 |
| --- | --- |
| `batched=True` | 一次处理一批，快 |
| `num_proc=4` | 多进程，快 |

底层是 Arrow + 内存映射，不会一次性把数据读进 RAM。

### 5.5 Trainer

```python
from transformers import Trainer, TrainingArguments

args = TrainingArguments(
    output_dir="out",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    eval_strategy="epoch",     # 新版；旧版叫 evaluation_strategy
    report_to="none",
    bf16=True,
)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev)
trainer.train()
```

| 坑 | 现象 | 修正 |
| --- | --- | --- |
| `evaluation_strategy` | 新版 TypeError | 用 `eval_strategy`（≥4.41） |
| `report_to` 未设 | 偷偷连 wandb | 显式 `"none"` |
| `bf16` 未设 | 默认 fp32，慢且费显存 | 按硬件设 |
| 没传 `compute_metrics` | 只报 loss | 自己写指标函数 |

### 5.6 2026 年必须会的四个加载参数

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="sdpa",
)
```

| 参数 | 作用 | 不写的后果 |
| --- | --- | --- |
| `torch_dtype` | 加载精度 | 默认 fp32，显存翻倍 |
| `device_map` | 分片 | 单卡装不下 |
| `attn_implementation` | `sdpa`/`flash_attention_2` | 慢、显存高 |
| `quantization_config` | 4/8 bit | 大模型起不来 |

### 5.7 chat template

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
```

**不要手拼 `<|im_start|>` 这类特殊 token**。不同模型模板不同（ChatML、Llama-2、Qwen），手拼必错。

---

## 6. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| BERT/GPT/T5 的结构与训练目标 | base-llm ch5（本章 §2–§4） |
| 三条路线的判据、ELMo 的过渡 | `预训练三条路线` §2 |
| MLM 的 15%/80/10/10 推导、NSP 争议 | `预训练三条路线` §3 |
| CLM 与 N-gram 的关系、Scaling Law 三问 | `预训练三条路线` §4 |
| T5 的 span corruption 完整例子 | `预训练三条路线` §5 |
| tokenizer 的 BPE/WordPiece 细节 | `encode 与 decode` §1–§2 |
| Hugging Face 生态与 Trainer | base-llm ch5 §5（本章 §5） |

**建议**：理论看 Happy-LLM，工具看 base-llm。两边都读会重复 60%。

---

## 7. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C5-1 | ch5-16 L248 | `eval_strategy` 未标版本 | 旧版 transformers 报 TypeError | 说明 ≥4.41，旧版用 `evaluation_strategy` |
| C5-2 | ch5-16 L16 | 把 Evaluate 列为四大核心库 | 官方已转维护模式 | 新项目用 sklearn/seqeval |
| C5-3 | ch5-16 L34 | 只说“默认模型通常是英文” | 未给实际 checkpoint | 补 `distilbert-base-uncased-finetuned-sst-2-english` |
| C5-4 | ch5-16 全章 | 缺 chat template/量化/attn | 2026 年不够用 | 补 §5.6–§5.7 |
| C5-5 | ch5-13 L245 | 句向量只演示 pooler | pooler 经 tanh，检索常不如 mean pooling | 补 §2.5 |
| C5-6 | ch5-14 L27 | GPT-2 上下文 512→1024 | 正确；但未提 GPT-3 到 2048 | 补演进表 |
| C5-7 | ch5 多处 | 代码链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |

---

## 8. 自测

**1. BERT、GPT、T5 的判据是什么？**

结构（编码器/解码器/两者）、可见性（双向/因果）、目标（MLM/CLM/span）。

**2. BERT Base 和 Large 的规模？**

12 层 768 维 12 头约 1.1 亿；24 层 1024 维 16 头约 3.4 亿。

**3. MLM 为什么要 80/10/10？**

缓解预训练有 `[MASK]`、微调没有的不一致，防止模型只对 `[MASK]` 敏感。

**4. NSP 还有用吗？**

原始 BERT 有用，RoBERTa/ALBERT 证明大数据下移除更好；今天多数不用。

**5. GPT-2 相对 GPT-1 的关键变化？**

Pre-Norm、上下文 1024、更大数据、零样本。

**6. T5 的 span corruption 遮多少？**

15% token，平均片段长度 3。

**7. T5 的相对位置怎么分桶？**

近距离细、远距离粗，32 桶、最大 128。

**8. `AutoModel` 怎么选类？**

读 `config.model_type` 查注册表。

**9. `pooler_output` 和 `[CLS]` 的区别？**

pooler 多了一个 tanh 线性层；检索时常直接用 `[CLS]` 或 mean pooling。

**10. 为什么不能手拼 chat 模板？**

特殊 token 与顺序因模型而异，手拼会错位。

---

## 9. 四视角补遗：数学、工程、代码、历史

> BERT/GPT/T5 的差别可以压缩成三行判据：**看得见谁、预测什么、怎么用**。这一节把这三行展开成可算、可跑、可追溯。

### 9.1 数学：MLM 的 15% 与 80/10/10

BERT 随机选 15% 的 token 参与预测，其中：

| 比例 | 处理 | 目的 |
| --- | --- | --- |
| 80% | 换成 `[MASK]` | 学会从上下文填 |
| 10% | 换成随机词 | 防止只认 `[MASK]` |
| 10% | 保持不变 | 让表示与下游一致 |

损失只在这 15% 上算，其余位置不贡献梯度：

$$\mathcal{L}_{\text{MLM}}=-\frac{1}{|\mathcal{M}|}\sum_{t\in\mathcal{M}}\log p_\theta(w_t\mid w_{\setminus\mathcal{M}}).$$

**手算**：序列 128 token，约 19 个被选中；batch 32，则每步约 608 个预测，而不是 4096 个。**这就是 BERT 训练比同规模自回归模型“看起来便宜”的原因**——监督信号只有 15%。

**T5 的 span corruption**：把连续片段替换成哨兵 `<extra_id_k>`，解码时输出“哨兵 + 原片段”。平均 span 长度 3、破坏 15%，本质是“去噪自编码”。

### 9.2 工程：tokenizer 与模型是绑定的

| 错配 | 现象 |
| --- | --- |
| 用 A 模型配 B 分词器 | 词表 id 错位，输出乱码 |
| 忘记 `add_special_tokens` | 分类头看不到 `[CLS]` |
| padding 侧选错 | 解码器左边 pad 才是对的 |
| 不做截断 | 超长直接报错或静默截断 |

**判据**：`tokenizer.vocab_size` 必须等于 `model.config.vocab_size`，否则 embedding 越界。

### 9.3 代码：HF 四件套的最小闭环

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "bert-base-chinese"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=4)

batch = tok(
    ["这是一句话", "这是另一句"],
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt",
)
logits = model(**batch).logits       # (2, 4)
```

四个对象的职责：`Tokenizer` 管文本到 id，`Model` 管 id 到表示，`Config` 管结构超参，`Trainer` 管循环。**换模型只换名字，不换代码**，这是 HF 生态真正的价值。

### 9.4 历史：三年定格局

| 年份 | 工作 | 关键设计 |
| --- | --- | --- |
| 2018 | ELMo | 双向 LSTM，层加权 |
| 2018 | GPT-1 | 单向解码器 + 生成式预训练 |
| 2018 | BERT | 双向编码器 + MLM + NSP |
| 2019 | GPT-2 | 更大 + zero-shot 多任务 |
| 2019 | T5 | 统一成 text-to-text |
| 2019 | RoBERTa | 去掉 NSP、动态 mask |
| 2020 | GPT-3 | 175B + in-context learning |

**读法**：三条路线不是三个模型，而是三个问题的三种答案——**要不要看双向、预测 token 还是片段、输出判别还是生成**。今天的 LLM 基本是“GPT 路线 + 更大规模 + 对齐”。

---

## 10. 速查表

| 项 | 取值 |
| --- | --- |
| BERT Base | 12/768/12，1.1 亿 |
| BERT Large | 24/1024/16，3.4 亿 |
| MLM 比例 | 15%，80/10/10 |
| NSP | 50% 正例，已被后续工作质疑 |
| GPT-3 | 1750 亿，ICL |
| T5 span | 15%，平均长度 3 |
| T5 位置 | 32 桶，最大 128 |
| AutoClass | 读 `model_type` |
| Trainer | `eval_strategy`（≥4.41） |
| 加载 | `dtype`/`device_map`/`attn_implementation` |

---

## 11. 参考

1. base-llm ch5：`D:\code\base-llm\docs\chapter5`
2. Devlin, J. et al. BERT. 2018. <https://arxiv.org/abs/1810.04805>
3. Radford, A. et al. GPT-1/2/3. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
4. Raffel, C. et al. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5). 2019. <https://arxiv.org/abs/1910.10683>
5. Liu, Y. et al. RoBERTa. 2019. <https://arxiv.org/abs/1907.11692>
6. Hugging Face 文档：<https://huggingface.co/docs/transformers>
