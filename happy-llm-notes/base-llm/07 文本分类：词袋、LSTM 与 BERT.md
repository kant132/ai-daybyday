# 第 7 章：文本分类，词袋、LSTM 与 BERT

> **对应 base-llm**：`docs/chapter7/01_text_classification.md`（676 行）、`02_lstm_text_classification.md`（397 行）、`03_bert_text_classification.md`（311 行）
>
> **对应 Happy-LLM**：无直接对应；理论回指 `第三章 补充资料：预训练范式的三条路线` §3（BERT/MLM）
>
> **一句话**：这一章不是教你“怎么搭模型”，而是教你**同一条工程链路换三次主干**：词袋 → BiLSTM → BERT。模型代码越换越短，真正决定成败的是分词、mask、变长打包、长文本切块和指标口径。

---

## 1. 概念：文本分类到底在做什么

输入一段文本，输出一个类别。形式上是：

$$f:\ \mathcal{X}\to\{1,\dots,C\},\qquad \hat y=\arg\max_c\ p_\theta(c\mid x).$$

看起来简单，但生产里 80% 的失败不在模型结构，而在这六件事：

| 环节 | 典型错误 | 后果 |
| --- | --- | --- |
| 数据划分 | 用 test 选模型 | 指标虚高，上线掉点 |
| 分词 | 长文本按字符硬切 | 关键词被切断 |
| 池化 | 对 padding 求平均 | 短句表示被稀释 |
| 打包 | 不 pack 直接喂 RNN | pad 污染反向路径 |
| 标签 | padding 当真实类别 | loss 被稀释 |
| 评估 | 只报 accuracy | 稀有类全错也看不出 |

base-llm 用 20 Newsgroups 的 4 个类别走了一遍完整流程，本章把它的取舍和坑拆开讲。

---

## 2. 机制：三条基线，三种取舍

### 2.1 任务与数据

| 项 | 值 |
| --- | --- |
| 类别 | `alt.atheism`、`soc.religion.christian`、`comp.graphics`、`sci.med` |
| 训练 | 7,142 条 |
| 测试 | 5,408 条 |
| 词表 | `min_freq=5` → 10,983 |
| 最大长度 | 128 token |
| 滑窗步长 | $\lfloor 128\times0.8\rfloor=102$ |

**第一个坑**：正文把 `subset='test'` 的这份数据叫“验证集”。**没有独立 dev 集，模型选择就已经泄题了。** 正确做法是 train / dev / test 三分：dev 调参和早停，test 只在最后跑一次。

### 2.2 模型一：词袋 + MLP

```text
token ids → Embedding(10983, 128)
          → MaskedAvgPool
          → Linear(128, 512) → ReLU
          → Linear(512, 1024) → ReLU
          → Linear(1024, 4)
```

关键在 **MaskedAvgPool**：

$$h=\frac{\sum_{t}m_t e_t}{\sum_t m_t},\qquad m_t\in\{0,1\}.$$

如果直接 `mean(dim=1)`，padding 的零向量会把短句表示拉向原点，**句子越短被稀释得越厉害**。

```python
def masked_avg_pool(x, mask):
    # x: (B,T,d), mask: (B,T)
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1e-6)
```

结果：**84.69%**（第 14 个 epoch 最佳）。这份数据关键词特征很强，“词袋 + 线性层”本身就是很强的基线。

### 2.3 模型二：BiLSTM

把池化换成双向 LSTM，其余不变。

```python
packed = nn.utils.rnn.pack_padded_sequence(
    x, lengths.cpu(), batch_first=True, enforce_sorted=False
)
out, _ = self.lstm(packed)
out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
```

**为什么必须 pack**：不 pack 时 padding 位置也参与循环计算，反向传播会沿 pad 回传，污染真实位置；单向递推下，pad 还会改变后续所有时间步状态。

结果：**81.43%**，比词袋还低约 3 个点。这不是“LSTM 不行”，而是：

1. 数据只有 7k 条、4 类，关键词特征强，词袋已够用；
2. BiLSTM 参数更多，小数据更易过拟合；
3. 正文没有固定随机种子，单次差值不能当结论。

### 2.4 模型三：BERT 微调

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

超参：`lr=2e-5`、`epochs=5`、`batch=32`。结果：**90.32%**，比词袋高约 5.6 个点。

**一个容易被忽略的 bug**：正文先对整篇文本 `tokenizer.encode`，再按 128 切 chunk。这样**第 2 个 chunk 起没有 `[CLS]` 和 `[SEP]`**，但代码仍取 `pooler_output` 做分类。pooler 是在 `[CLS]` 上训练的，没有 `[CLS]` 的片段等于让模型在分布外工作。

```python
# 正确：每块单独加特殊 token
chunk_ids = tokenizer(
    chunk_text,
    add_special_tokens=True,
    truncation=True,
    max_length=128,
)["input_ids"]
```

### 2.5 三者对比

| 模型 | 准确率 | 训练成本 | 适合 |
| --- | --- | --- | --- |
| 词袋 + MLP | 84.69% | 最低 | 关键词可分、数据少 |
| BiLSTM | 81.43% | 中 | 需要词序信息 |
| BERT 微调 | 90.32% | 高（1.1 亿参数） | 语义复杂、有 GPU |

**别急着上 BERT**：如果词袋已经 85%，BERT 只多 5 个点，训练成本和推理延迟却高一个量级。**先跑基线，再决定要不要为 5 个点付 10 倍成本。**

---

## 3. 落地：四个容易翻车的细节

### 3.1 长文本：滑窗的算术

设文本长度 $L$、窗口 $w$、步长 $s$，块数：

$$N=\left\lceil\frac{L-w}{s}\right\rceil+1\qquad(L>w).$$

例：$L=1000$、$w=128$、$s=102$：

$$N=\left\lceil\frac{872}{102}\right\rceil+1=9+1=10.$$

三种聚合方式：

| 方式 | 做法 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 投票 | 每块投票 | 简单、抗单块噪声 | 丢置信度 |
| 概率平均 | 对 softmax 取平均 | 利用置信度 | 被过度自信的块主导 |
| 对数求和 | 对 logprob 求和 | 理论上更合理 | 需要校准 |

正文只实现了投票。生产里建议至少对比“投票”和“概率平均”，因为长文档常常只有一两块真正相关。

### 3.2 过拟合：两个低成本手段

| 手段 | 做法 | 代价 |
| --- | --- | --- |
| 随机 token 遮盖 | 训练时随机把 10%–15% token 换成 `[UNK]`/`[MASK]` | 略慢 |
| 早停 | dev loss 连续 $k$ 轮不降就停 | 需要 dev 集 |

**随机遮盖的直觉**：让模型不要只依赖某几个关键词，学会从上下文推断类别。它和 BERT 的 MLM 不是一回事：这里是在**输入侧加噪**，不是在**输出侧预测**。

### 3.3 指标：accuracy 不够

4 类如果分布不均，accuracy 会被大类主导。上线前至少报：

| 指标 | 公式 | 用途 |
| --- | --- | --- |
| accuracy | 正确数 / 总数 | 总体 |
| macro F1 | 每类 F1 再平均 | 稀有类 |
| 混淆矩阵 | $C\times C$ | 看错在哪 |

$$F_1=\frac{2PR}{P+R}.$$

**报告时必须说口径**：macro 还是 micro，加权还是不加权。

### 3.4 复现：种子与版本

```python
import random, numpy as np, torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

**单次运行不可比**。三个模型的差距如果小于 1 个点，至少跑 3 个种子看均值与方差。

---

## 4. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| 文本分类工程链路、三条基线 | base-llm ch7（本章） |
| BERT 结构、MLM、微调 | `第三章 补充资料` §3 |
| 预训练三条路线 | `第三章 补充资料` §2–§4 |
| tokenizer 与特殊 token | `第二章 补充资料：encode 与 decode` §1–§2 |
| 评测指标与置信区间 | `第七章 补充资料` §1 |

**建议**：这一章重点在“同一份数据换三次主干”的对照，理论部分直接回 Happy-LLM。

---

## 5. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C7-1 | ch7-01 全章 | 把 test 当验证集 | 模型选择泄题 | 划独立 dev |
| C7-2 | ch7-01 L157 | 正则多一层反斜杠 | 标点被替换成字面 `\1` | 用 `r" \1 "` |
| C7-3 | ch7-01 L201 | `overlap=26` 与 20% 不一致 | 数字对不上 | 统一为 $\lfloor 128\times0.2\rfloor=25$ 或 26，并在注释写清 |
| C7-4 | ch7-01 L616 | `torch.bincount(preds)` 未 `.cpu()` | 隐式同步、可能报错 | 先 `.cpu()` |
| C7-5 | ch7-01 全章 | 只报 accuracy | 类别不均衡看不出 | 补 macro F1 与混淆矩阵 |
| C7-6 | ch7-01 L535 | 承认未固定种子 | 三模型对比不可靠 | 多种子 + 均值方差 |
| C7-7 | ch7-02 L64 | dropout 默认值与仓库不同 | 结果不可复现 | 以仓库为准 |
| C7-8 | ch7-03 L69 | 先 encode 再切 chunk | 后续块无 `[CLS]` | 每块单独加特殊 token |
| C7-9 | ch7-03 L143 | 说可冻结部分层 | 无实现、无对照 | 补 `requires_grad=False` 实验 |
| C7-10 | ch7-03 全章 | 未提 `pooler_output` 与 mean pooling 的差别 | 句向量任务选错 | 分类可用 pooler，检索用 mean pooling |

---

## 6. 练习

**1. 为什么 `mean(dim=1)` 在变长文本上是错的？**

padding 的零向量会稀释真实 token 的均值，句子越短影响越大；要用 mask 加权平均。

**2. RNN 不 pack 会怎样？**

padding 参与递推，改变隐藏状态并污染反向梯度；`total_length` 不传还会让输出与标签长度不一致。

**3. 词袋 84.69%、BERT 90.32%，一定要上 BERT 吗？**

不一定。先算 5.6 个点带来的业务收益，是否值得 10 倍训练成本与推理延迟。

**4. 长文本 2000 token、窗口 128、步长 102，切几块？**

$\lceil(2000-128)/102\rceil+1=19+1=20$ 块。

**5. 为什么 BERT 的 chunk 必须单独加 `[CLS]`？**

pooler 是在 `[CLS]` 表示上训练的；没有 `[CLS]` 的块，pooler 输出分布外。

**6. 未固定种子时，两个模型差 0.5 个点能说明谁好吗？**

不能。需要多种子均值与方差，或做显著性检验。

**7. 为什么建议先跑词袋基线？**

它便宜、可解释，能告诉你“关键词是否已经足够”，避免为一两个点过度投入。

**8. macro F1 和 micro F1 什么时候差最多？**

类别极不均衡时。micro 被大类主导，macro 给每类相同权重。

---

## 7. 四视角补遗：数学、工程、代码、历史

> 分类任务的模型结构年年变，**指标口径和数据处理十年没变**。这一节把不变的部分说透。

### 7.1 数学：三个式子

**Masked mean**：

$$h=\frac{\sum_{t}m_t e_t}{\sum_t m_t},\qquad m_t\in\{0,1\}.$$

**手算**：一个 5 token 的句子，真实长度 2，$e_1,e_2$ 各维为 1。无 mask 时均值是 $2/5=0.4$；有 mask 时是 $1.0$。**短句被稀释 60%**，这正是长文本分类里“短样本学不动”的算术原因。

**宏平均 F1**：

$$F1_{\text{macro}}=\frac{1}{C}\sum_{c=1}^{C}\frac{2P_cR_c}{P_c+R_c}.$$

**Wilson 置信区间**（$n$ 个样本、准确率 $\hat p$）：

$$\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}.$$

$n=100$、$\hat p=0.9$ 时约 $[0.82,0.95]$。**只报 90.32% 而不报区间，等于隐藏了 ±6 个点的误差。**

### 7.2 工程：先基线，再模型

| 顺序 | 做什么 | 目的 |
| --- | --- | --- |
| 1 | 词袋 + 线性 | 知道任务上限在哪 |
| 2 | 错误分析 | 看错的是关键词还是语义 |
| 3 | 预训练模型 | 只为“语义”付费 |
| 4 | 蒸馏/量化 | 把成本压回可接受 |

**判断是否值得上 BERT**：把“5 个点”换算成业务收益（转化率、人工审核量），再对比 10 倍训练成本与 3 倍推理延迟。算不出来就先不上。

### 7.3 代码：三个必写对的地方

```python
# 1. 变长池化
h = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

# 2. 忽略 padding 的损失
loss = F.cross_entropy(logits, labels, ignore_index=-100)

# 3. 每块单独加特殊 token
chunk = tokenizer(text_chunk, add_special_tokens=True,
                  truncation=True, max_length=128)
```

第 3 条最容易被跳过：先 `encode` 整篇再切块，从第二块起就没有 `[CLS]`/`[SEP]`，而分类头恰恰取 `[CLS]`。

### 7.4 历史：分类器的四代

| 年份 | 方法 | 特征来源 |
| --- | --- | --- |
| 1990s | 朴素贝叶斯、SVM | 词袋 + TF-IDF |
| 2014 | fastText | 词袋 + 子词 + 线性 |
| 2014 | TextCNN | 卷积抓 n-gram |
| 2015 | 层次注意力 | 词/句两级 |
| 2018 | BERT 微调 | 上下文表示 |
| 2022– | LLM zero/few-shot | 提示词 |

**读法**：每一代都在减少“人工特征”。但**评测口径（macro F1、混淆矩阵）从头到尾没变**——所以先把评测做对，再换模型。

---

## 8. 速查表

| 需求 | 做法 |
| --- | --- |
| 变长池化 | `(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1)` |
| RNN 打包 | `pack_padded_sequence(..., enforce_sorted=False)` |
| 解包对齐 | `pad_packed_sequence(..., total_length=T)` |
| 忽略 padding | `ignore_index=-100` |
| 长文本块数 | $\lceil (L-w)/s\rceil+1$ |
| 分类指标 | accuracy + macro F1 + 混淆矩阵 |
| 固定种子 | `random`/`numpy`/`torch` 三处 |
| 分块加特殊 token | 每块单独 `tokenizer(...)` |

---

## 9. 参考

1. base-llm ch7：`D:\code\base-llm\docs\chapter7`
2. 20 Newsgroups：<https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset>
3. Devlin, J. et al. BERT. 2018. <https://arxiv.org/abs/1810.04805>
4. `scikit-learn` 分类指标：<https://scikit-learn.org/stable/modules/model_evaluation.html>
