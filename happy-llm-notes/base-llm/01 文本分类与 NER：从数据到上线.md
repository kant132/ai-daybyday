# Base LLM 补充 01：文本分类与 NER，从数据到上线

> **对应章节**：ch7（文本分类三篇）、ch8（NER 四篇）
>
> **一句话**：这两章的价值不在模型，而在**一条完整的工程链路**：数据怎么切、mask 怎么加、变长怎么打包、指标怎么算、错误怎么归因。模型部分你大概率已经会了，真正会坑你的是这些细节。

---

## 0. 为什么值得读

文本分类和 NER 是 NLP 的“Hello World”，但生产环境里 80% 的失败不在模型结构，而在：

| 环节 | 典型错误 | 后果 |
| --- | --- | --- |
| 切分 | 长文本按字符硬切 | 关键词被切断 |
| 池化 | 对 padding 求平均 | 短句被稀释 |
| 打包 | 不 pack 直接喂 RNN | pad 污染反向路径 |
| 标签 | padding 当真实类别 | loss 被稀释 |
| 评估 | 只报 accuracy | 稀有类全错也看不出来 |
| 数据划分 | 用 test 选模型 | 指标虚高 |

Base LLM 这两章把这些环节都走了一遍，但有几处踩坑没点破。这篇补充就是来补这些的。

---

## 1. 文本分类：三条基线，三种取舍

### 1.1 任务与数据

用 20 Newsgroups 的 4 个类别做四分类：

| 项 | 值 |
| --- | --- |
| 类别 | `alt.atheism`、`soc.religion.christian`、`comp.graphics`、`sci.med` |
| 训练 | 7,142 条 |
| 测试 | 5,408 条 |
| 词表 | `min_freq=5` → 10,983 |
| 最大长度 | 128 token |
| 滑窗步长 | `int(128×0.8)=102` |

**第一个坑**：正文把这份数据叫“验证集”，实际是 `subset='test'`。**没有独立 dev 集，模型选择就已经泄题了。** 正确做法是 train / dev / test 三分，dev 用来调参和早停，test 只在最后跑一次。

### 1.2 模型一：词袋 + MLP

结构：

```text
token ids → Embedding(10983, 128)
          → MaskedAvgPool
          → Linear(128, 512) → ReLU → Linear(512, 1024) → ReLU
          → Linear(1024, 4)
```

**关键在 MaskedAvgPool**：

$$
h=\frac{\sum_{t} m_t e_t}{\sum_t m_t},
$$

$m_t\in\{0,1\}$ 是 mask。如果直接 `mean(dim=1)`，padding 的零向量会把短句的表示“拉向原点”，句子越短被稀释得越厉害。

```python
def masked_avg_pool(x, mask):
    # x: (B,T,d), mask: (B,T)
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1e-6)
```

结果：**84.69%**（第 14 个 epoch 最佳）。

### 1.3 模型二：BiLSTM

把池化换成双向 LSTM，其余不变。

```python
packed = nn.utils.rnn.pack_padded_sequence(
    x, lengths.cpu(), batch_first=True, enforce_sorted=False
)
out, _ = self.lstm(packed)
out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
```

**为什么必须 pack**：不 pack 的话，padding 位置也会参与循环计算，反向传播时梯度会沿着 pad 回传，污染真实位置。而且 LSTM 是单向递推，pad 会改变后续所有时间步的状态。

结果：**81.43%**，比词袋模型还低约 3 个点。

**这不是“LSTM 不行”**，而是：

1. 数据只有 7k 条，4 类，关键词特征很强，词袋已经够用；
2. 双向 LSTM 参数更多，小数据上更容易过拟合；
3. 正文没有固定随机种子，单次运行的差值不能当结论。

### 1.4 模型三：BERT 微调

```python
class TextClassifierBERT(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.pooler_output)
```

超参：`lr=2e-5`、`epochs=5`、`batch=32`。

结果：**90.32%**，比词袋高约 5.6 个点。

**一个容易被忽略的 bug**：正文先对整篇文本 `tokenizer.encode`，再按 128 切 chunk。这样**第 2 个 chunk 起没有 `[CLS]` 和 `[SEP]`**，但代码仍然取 `pooler_output` 做分类。pooler 是在 `[CLS]` 上训练的，没有 `[CLS]` 的片段等于让模型在分布外工作。

正确做法：每个 chunk 单独加特殊 token。

```python
chunk_ids = tokenizer(
    chunk_text,
    add_special_tokens=True,
    truncation=True,
    max_length=128,
)["input_ids"]
```

### 1.5 三者对比

| 模型 | 准确率 | 训练成本 | 适合 |
| --- | --- | --- | --- |
| 词袋 + MLP | 84.69% | 最低 | 关键词可分、数据少 |
| BiLSTM | 81.43% | 中 | 需要词序信息 |
| BERT 微调 | 90.32% | 高（1.1 亿参数） | 语义复杂、有 GPU |

**别急着上 BERT**：如果词袋已经 85%，BERT 只多 5 个点，但训练成本和推理延迟高一个量级。**先跑基线，再决定要不要为 5 个点付 10 倍成本。**

### 1.6 长文本：滑窗的算术

设文本长度 $L$、窗口 $w$、步长 $s$，块数：

$$
N=\left\lceil\frac{L-w}{s}\right\rceil+1 \quad (L>w).
$$

例：$L=1000$、$w=128$、$s=102$：

$$
N=\left\lceil\frac{872}{102}\right\rceil+1=9+1=10.
$$

三种聚合方式：

| 方式 | 做法 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 投票 | 每个 chunk 投票 | 简单、抗单块噪声 | 丢失置信度 |
| 概率平均 | 对 softmax 取平均 | 利用置信度 | 被过度自信的块主导 |
| 对数求和 | 对 logprob 求和 | 理论上更合理 | 需要校准 |

正文只实现了投票，另外两种没落地。

---

## 2. NER：标签体系决定上限

### 2.1 两种标签体系

| 体系 | 标签数 | 含义 | 优点 | 缺点 |
| --- | --- | --- | --- | --- |
| BIO | $2T+1$ | B-实体 / I-实体 / O | 简单 | 无法表达单字实体边界 |
| BMES | $4T+1$ | B/M/E/S | 边界清晰 | 标签更多 |

CMeEE-V2 有 9 类实体：

```text
dru 药物、dep 科室、dis 疾病、bod 身体部位、mic 微生物
equ 医疗设备、sym 症状、pro 医疗程序、ite 医学检验项目
```

$4\times9+1=37$ 个标签，`O=0`，`B-bod=1`，以此类推。

**第一个坑：标签必须排序后落盘。** 如果每次运行用 `set` 生成标签顺序，两次训练的 id 映射不同，checkpoint 直接失效。

### 2.2 数据处理的三个细节

**细节 1：闭区间。**

`start_idx=3`、`end_idx=10` 表示 `text[3:10]`，即 7 个字符。写成 `text[3:10]` 还是 `text[3:11]`，差一个字符，实体边界就错了。

**细节 2：全角转半角。**

正文的映射表尾部有一个不可见字符 `U+E236`（私用区），照抄会导致：

```text
ValueError: the first two maketrans arguments must have equal length
```

因为它让映射表长度变成 94 而不是 95。**复制这类表时，用 `repr()` 检查一遍。**

**细节 3：嵌套实体。**

CMeEE 里有嵌套实体（一个实体包含另一个）。BMES 是扁平标注，后写的标签会覆盖先写的。

实测：20,000 句、108,730 个实体中，**15,153 个（14%）被嵌套**，约 6.25 万字符受影响。正文只字未提。

| 方案 | 做法 | 代价 |
| --- | --- | --- |
| 只保留外层 | 覆盖内层 | 丢 14% 实体 |
| 只保留内层 | 反向覆盖 | 丢外层 |
| 多标签 | 每个位置多热 | 改模型与 loss |
| Span 抽取 | 枚举起止 | 复杂度 $O(L^2)$ |

**上线前必须统计你的数据里嵌套占比**，否则 F1 会莫名其妙上不去。

### 2.3 模型：BiGRU + 分类头

```text
token ids → Embedding(V, 256)
          → BiGRU(256, 256, num_layers=2, batch_first=True)
          → Linear(512, 256) → ReLU
          → Linear(256, 37)
```

**三个必须对齐的地方**：

1. `pack_padded_sequence` 的 `lengths` 必须在 CPU；
2. `pad_packed_sequence(..., total_length=T)` 要传 `total_length`，否则输出长度是最长样本，和标签对不上；
3. 如果加残差，`embed_dim` 必须等于 `hidden_size`，否则形状不匹配。

### 2.4 损失：不均衡怎么治

CE 默认 `ignore_index=-100`，padding 不参与 loss。但即使如此，`O` 标签仍占多数。

正文给了两种加权：

| 方式 | 做法 | 适用 |
| --- | --- | --- |
| 实体加权 | 实体 token 权重 ×10 | 实体少 |
| 硬负采样 | 50% 概率只采实体附近窗口 | 长文本、O 极多 |
| 类别加权 | 按类别频率倒数 | 类别不均衡 |
| Focal Loss | 降易分样本权重 | 极不均衡 |

**但要注意**：正文说“绝大多数 token 是 O”，实测 CMeEE-V2 的 `O` 只占 **53.9%**，实体标签占 46.1%。不均衡没有想象中极端，**加权过猛反而会让模型乱标实体**。

### 2.5 解码：从标签到实体

BMES 的规则：

```text
B-类型 → 开始一个实体
M-类型 → 继续（必须同类）
E-类型 → 结束（必须同类）
S-类型 → 单字实体
O      → 非实体
```

非法转移要处理：

| 情况 | 处理 |
| --- | --- |
| `B-LOC` 后接 `I-PER` | 截断，前面成实体 |
| `E-LOC` 后接 `M-LOC` | 丢弃后面的 M/E |
| 只有 `B` 没有 `E` | 丢弃或补到结尾 |

严格模式要求完整 BMES，宽松模式允许 `B` 直接结束。**评测时要和训练时用同一种模式**，否则 F1 对不上。

### 2.6 评估：实体级，不是 token 级

token 级 accuracy 在 NER 上几乎没有意义：`O` 占一半，全预测 `O` 也能有 50%+。

实体级指标：

$$
P=\frac{TP}{TP+FP},\qquad
R=\frac{TP}{TP+FN},\qquad
F_1=\frac{2PR}{P+R}.
$$

**手算**：标准答案 3 个实体，模型预测 4 个，其中 2 个完全正确（类型和边界都对）。

| 量 | 值 |
| --- | --- |
| TP | 2 |
| FP | 4−2=2 |
| FN | 3−2=1 |
| P | $2/4=0.5$ |
| R | $2/3=0.667$ |
| F1 | $2\times0.5\times0.667/(1.167)=0.571$ |

**micro vs macro**：

- micro：把所有类别的 TP/FP/FN 加总再算，受大类主导；
- macro：每类算 F1 再平均，稀有类权重相同。

CMeEE 里 `dep`（科室）只有 431 个，macro 会被它显著拉低。**报告指标时必须说明是哪种。**

### 2.7 上线检查表

| 检查 | 通过标准 |
| --- | --- |
| 标签映射落盘 | 有 `categories.json`，顺序固定 |
| 特殊 token | `<PAD>`、`<UNK>` 的 id 固定 |
| 数据划分 | train/dev/test 三分，test 只用一次 |
| 解码一致性 | 训练与推理用同一套 BMES 规则 |
| 指标 | 实体级 P/R/F1 + 逐类报告 |
| 错误分析 | 抽 50 条看 FP/FN 的类型 |
| 版本 | 模型、词表、标签、配置一起存 |

---

## 3. 两章共同的工程教训

| 教训 | 具体表现 | 正确做法 |
| --- | --- | --- |
| 先定 forward 输入 | 先写模型，再倒推数据 | 先定 `(input_ids, mask, labels)` 的形状 |
| mask 要贯穿全程 | 池化、loss、attention 各一次 | 三处都用同一个 mask |
| 变长必须 pack | RNN 被 pad 污染 | `pack_padded_sequence` |
| padding 不进 loss | 用 `-100` | `ignore_index=-100` |
| 评测要匹配任务 | 分类看 accuracy/F1，NER 看实体级 | 先定义“对” |
| 固定种子 | 单次运行不可比 | `seed=42` + 多种子 |
| 先跑基线 | 直接上 BERT | 词袋 → LSTM → BERT |

---

## 4. 勘误与补充

| 编号 | 位置 | 正文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| T1 | ch7-01 L157 | 正则里多一层反斜杠 | 标点被替换成字面 `\1` | 用仓库里的 `r" \1 "` |
| T2 | ch7-01 L201 | `overlap=26` 与 20% 不一致 | 数字对不上 | 统一为 `int(128×0.2)` |
| T3 | ch7-01 L616 | `torch.bincount(preds)` 未 `.cpu()` | 隐式同步、可能报错 | 先 `.cpu()` |
| T4 | ch7-01 全章 | 只报 accuracy | 类别不均衡看不出来 | 补混淆矩阵与 macro F1 |
| T5 | ch7-01 L535 | 承认未固定种子 | 三模型对比不可靠 | 多种子 + 显著性 |
| T6 | ch7-02 L64 | `dropout` 默认值与仓库不同 | 复现结果不一致 | 以仓库为准 |
| T7 | ch7-03 L69 | 先 encode 再切 chunk | 后续 chunk 无 `[CLS]` | 每块单独加特殊 token |
| T8 | ch7-03 L143 | 说可冻结部分层 | 无实现、无对照 | 补 `requires_grad=False` 实验 |
| T9 | ch8-01 L106 | BMES 示例与后文词级标签混用 | 读者混淆两套体系 | 统一用 BMES |
| T10 | ch8-02 L556 | 类名 `NerDataProcessor` 已过时 | 照抄报错 | 用 `NerDataset` |
| T11 | ch8-02 L302 | 映射表含 `U+E236` | `maketrans` 长度不等 | 删掉不可见字符 |
| T12 | ch8-02 全章 | 未提嵌套实体覆盖 | 14% 实体被静默丢弃 | 统计并选择策略 |
| T13 | ch8-03 L126 | `num_tags=37`，示例输出 10 类 | 自相矛盾 | 统一为 37 |
| T14 | ch8-03 L484 | `zero_grad` 多缩进 | `IndentationError` | 按仓库缩进 |
| T15 | ch8-03 L398 | `lr=1e-3`，仓库 `3e-4` | 结果不可复现 | 以仓库为准 |
| T16 | ch8-03 3.7 | 指标是 micro，正文未声明 | 误读为 macro | 明确口径 |
| T17 | ch8-04 L153 | 写加载 `tags.json` | 实际是 `categories.json` | 改文件名 |
| T18 | ch8-04 L480 | 默认 `weighted_ce`，仓库 `cross_entropy` | 结果不一致 | 以仓库为准 |
| T19 | ch8-04 全章 | 无任何 F1 数值 | 无法判断效果 | 补一次完整评测 |

---

## 5. 自测

**1. 为什么 `mean(dim=1)` 在变长文本上是错的？**

padding 的零向量会稀释真实 token 的均值，句子越短影响越大。要用 mask 加权平均。

**2. RNN 不 pack 会怎样？**

padding 参与递推，改变隐藏状态并污染反向梯度；`total_length` 不传还会导致输出与标签长度不一致。

**3. 实体级 F1 与 token 级 F1 差在哪？**

实体级要求边界和类型完全匹配；token 级按位置算，边界错一个字符只扣一点，且被大量 `O` 稀释。

**4. 为什么 14% 的嵌套实体是个大问题？**

扁平标注只能保留一层，被覆盖的实体永远学不到，F1 有上限却看不出来。

**5. 词袋 84.69%、BERT 90.32%，一定要上 BERT 吗？**

不一定。要看 5.6 个点值不值 10 倍训练成本与推理延迟；先算业务收益。

**6. 为什么“验证集”用 test 是错的？**

模型选择用 test，等于提前看了答案，最终指标会虚高；必须有独立 dev。

**7. BMES 解码遇到 `B-LOC` 后接 `I-PER` 怎么办？**

类型不一致，应截断：前一个实体在 `B` 处结束或丢弃，不能让跨类型合并。

**8. 加权 CE 的权重越大越好吗？**

不是。过大会让模型倾向多标实体，FP 上升；要按验证集 F1 调，不是按直觉。

---

## 6. 速查表

| 需求 | 做法 |
| --- | --- |
| 变长池化 | `(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1)` |
| RNN 打包 | `pack_padded_sequence(..., enforce_sorted=False)` |
| 解包对齐 | `pad_packed_sequence(..., total_length=T)` |
| 忽略 padding | `ignore_index=-100` |
| 长文本块数 | $\lceil (L-w)/s\rceil+1$ |
| BIO 标签数 | $2T+1$ |
| BMES 标签数 | $4T+1$ |
| 实体级 P | $TP/(TP+FP)$ |
| 实体级 R | $TP/(TP+FN)$ |
| 实体级 F1 | $2PR/(P+R)$ |
| 固定种子 | `random.seed`、`np.random.seed`、`torch.manual_seed` |

---

## 7. 参考

1. Base LLM ch7、ch8 原文：`D:\code\base-llm\docs\chapter7`、`chapter8`
2. 20 Newsgroups：<https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset>
3. CMeEE 数据集说明：<https://tianchi.aliyun.com/dataset/95414>
4. `seqeval`：<https://github.com/chakki-works/seqeval>
