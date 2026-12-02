# 第二章补充资料：encode 与 decode 深入理解

> **这份资料是什么？**
>
> 学 Transformer 的时候，`encode` / `decode` 这两个词会在四个完全不同的地方出现：
>
> - `tokenizer.encode("你好")` —— 文本变成 id；
> - `tokenizer.decode(ids)` —— id 变回文本；
> - `class Encoder` / `class Decoder` —— 模型里的两个大模块；
> - `prefill` / `decode` —— 推理时“先算 prompt、再逐 token 生成”的两个阶段。
>
> 它们名字一样，含义毫无关系。混在一起看，就会出现“Decoder 是不是把 id 解码成文字”“Encoder 输出是不是一个向量”“decode 和 generate 有什么区别”这类卡点。
>
> 这份资料把四层拆开讲：**文本层（tokenizer）→ 结构层（Encoder/Decoder）→ 训练层（teacher forcing）→ 推理层（prefill/decode）**。每一层都给定义、流程、公式、代码对照和常见坑，最后回到 Happy-LLM 的 `chapter2/code/transformer.py` 逐行对照。

---

## 0. 先把四个 encode/decode 分开

### 0.1 一张总表

| 说法 | 输入 | 输出 | 有没有参数 | 典型 API / 类 |
| --- | --- | --- | --- | --- |
| Tokenizer 的 encode | 字符串 | token id 列表 | 有词表、有 merge 规则 | `tokenizer.encode` |
| Tokenizer 的 decode | token id 列表 | 字符串 | 同一套词表与规则 | `tokenizer.decode` |
| Transformer 的 Encoder | 源序列表示 $X\in\mathbb R^{T_s\times d}$ | 上下文矩阵 $H\in\mathbb R^{T_s\times d}$ | 有，可训练 | `Encoder`、`BertModel` |
| Transformer 的 Decoder | 目标前缀 $Y$ + Encoder 输出 $H$ | 下一个 token 的分布 | 有，可训练 | `Decoder`、`GPTModel` |
| 推理的 prefill | 整段 prompt | KV cache + 第一个 logits | 用已训练权重 | `generate` 第一阶段 |
| 推理的 decode | 一个 token + KV cache | 下一个 token | 用已训练权重 | `generate` 循环体 |

**判断方法：看输入输出。**

- 输入字符串、输出整数 → tokenizer 的 encode；
- 输入整数、输出字符串 → tokenizer 的 decode；
- 输入矩阵、输出同长度矩阵 → Encoder；
- 输入矩阵、输出词表分布 → Decoder；
- 一次吃很多 token → prefill；一次吃一个 token → decode。

### 0.2 为什么这四个词会撞名

历史原因：

1. **信息论**里 encode 就是“把消息映射成码字”，decode 是反映射。tokenizer 沿用了这个说法。
2. **Seq2Seq** 论文（Sutskever 2014）把“读源句”的 RNN 叫 encoder，“写目标句”的 RNN 叫 decoder。Transformer 原样继承。
3. **推理系统**里，`prefill` 之后每步只处理一个 token，工程上就叫 `decode` 阶段——因为这一步在做“自回归解码”。

所以正确的心态是：**这四个词共享同一个直觉（编码 = 变成内部表示，解码 = 变回外部形式），但机制完全不同。**

### 0.3 本资料的路线图

```mermaid
graph TD
    A[原始字符串] -->|tokenizer.encode| B[token id]
    B -->|Embedding| C[向量矩阵 X]
    C -->|Encoder| D[上下文矩阵 H]
    E[目标前缀] -->|Embedding| F[向量矩阵 Y]
    F -->|Decoder 自注意力| G[目标侧表示]
    D -->|cross-attention 的 K,V| G
    G -->|lm_head + softmax| H2[下一个 token 分布]
    H2 -->|采样| I[新 token id]
    I -->|tokenizer.decode| J[输出字符串]
```

---

## 1. Tokenizer 的 encode：从字符串到 token id

### 1.1 完整流水线

`encode` 不是“查字典”这么简单，它是一条有多个可配置阶段的流水线：

```text
原始字符串 s
  │
  ├─ ① 归一化 Normalization
  │     Unicode 规范化（NFC/NFD）、大小写、去重音、空白折叠
  │
  ├─ ② 预切分 Pre-tokenization
  │     按空格 / 标点 / 正则把 s 切成“词块”
  │
  ├─ ③ 子词切分 Subword tokenization
  │     BPE / WordPiece / Unigram，把词块切成子词
  │
  ├─ ④ 查词表 Vocab lookup
  │     子词 → id；查不到 → <unk>
  │
  └─ ⑤ 加特殊符号 Special tokens
        [CLS] ... [SEP] / <s> ... </s> / <|im_start|>
  │
  ▼
input_ids: List[int]
```

HF 的 `tokenizer.encode` 内部大致就是 `normalize → pre_tokenize → model.tokenize → convert_tokens_to_ids`，再按 `add_special_tokens` 决定要不要拼上特殊符号。

### 1.2 归一化：info loss 的第一现场

常见归一化操作：

| 操作 | 例子 | 后果 |
| --- | --- | --- |
| Unicode NFC | `e` + `◌́` → `é` | 两个码点合成一个 |
| NFD | `é` → `e` + `◌́` | 一个码点拆成两个 |
| 小写化 | `Hello` → `hello` | 丢失大小写 |
| 去重音 | `café` → `cafe` | 丢失变音符号 |
| 空白折叠 | `a   b` → `a b` | 丢失空格数量 |
| 控制符删除 | 删 `\u200b`（零宽空格） | 字符消失 |

BERT 的 `BasicTokenizer` 默认做 `lowercase=True` + 去重音，所以 `BERT` 和 `bert` 会得到同一个 id。这就是“`decode(encode(x)) != x`”的第一个原因。

### 1.3 预切分：决定“词块”的边界

不同 tokenizer 的预切分规则差别很大：

- **GPT-2**：正则
  ```text
  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
  ```
  这个正则把“前面的空格”粘到词上，所以 `Ġ`（代表空格）会出现在 token 里。
- **BERT**：先按空白和标点切，再对每个词做 WordPiece。
- **SentencePiece**：**不预切分**，直接把原始文本当字符流，把空格替换成 `▁`。

预切分决定了后面子词算法能合并什么。GPT-2 的 `Ġ` 不会跨单词合并，SentencePiece 的 `▁` 可以。

### 1.4 BPE：最常用的子词算法

#### 1.4.1 训练阶段：学一张 merge 表

BPE 的输入是**字符序列**，输出是一串**合并规则**。

算法（伪代码）：

```text
vocab = 所有字符
corpus = 每个词拆成字符 + 词频
repeat V 次:
    统计所有相邻字符对 (a, b) 的出现次数（按词频加权）
    选出现次数最多的一对 (a, b)
    把这一对合并成新符号 "ab"
    记录规则: (a, b) -> "ab"
    更新 corpus 中所有出现的 a b
```

**数字例子**。语料（词频省略，都按 1 算）：

```text
low, lower, newest, widest
```

初始拆成字符：

```text
l o w
l o w e r
n e w e s t
w i d e s t
```

统计相邻对：

| 对 | 次数 |
| --- | --- |
| `l o` | 2 |
| `o w` | 2 |
| `w e` | 2 |
| `e r` | 1 |
| `n e` | 1 |
| `e w` | 1 |
| `w e`（newest 里） | 已在 `w e` 统计里 |
| `e s` | 2 |
| `s t` | 2 |
| `w i` | 1 |
| `i d` | 1 |
| `d e` | 1 |

假设最高频是 `e s`（2 次），合并：

```text
l o w
l o w e r
n e w es t
w i d es t
```

下一轮 `es t` 出现 2 次，合并成 `est`：

```text
l o w
l o w e r
n e w est
w i d est
```

继续下去，最终 `low`、`er`、`est` 等会成为完整 token。

**关键点：BPE 的训练只统计频次，不看概率、不看语义。** 高频的字符对先被合并，所以常见词更容易变成单个 token，罕见词保留更多子词。

#### 1.4.2 编码阶段：按 merge rank 贪心合并

训练得到的 merge 表有顺序（rank）。编码一个新词时：

```text
把词拆成字符
while 还有可合并的相邻对:
    在所有相邻对里，找 merge rank 最小（最早学到）的那一对
    合并它
输出最终的符号序列
```

**注意：编码时是“全局找 rank 最小的对”，不是“从左到右扫”。** 这是 BPE 编码最容易写错的地方。

例子。假设 merge 表顺序是：

```text
1. (e, s) -> es
2. (es, t) -> est
3. (l, o) -> lo
4. (lo, w) -> low
```

编码 `lowest`：

```text
初始: l o w e s t
候选对: (l,o)=3, (o,w)=4, (w,e)=∞, (e,s)=1, (s,t)=∞
rank 最小: (e,s) -> 合并
现在: l o w es t
候选对: (l,o)=3, (o,w)=4, (w,es)=∞, (es,t)=2
rank 最小: (es,t) -> 合并
现在: l o w est
候选对: (l,o)=3, (o,w)=4, (w,est)=∞
rank 最小: (l,o) -> 合并
现在: lo w est
候选对: (lo,w)=4, (w,est)=∞
rank 最小: (lo,w) -> 合并
现在: low est
候选对: (low,est)=∞
结束
输出: ["low", "est"]
```

如果按“从左到右”扫，`(l,o)` 会先合并，结果可能不同。所以实现必须每轮重扫全局。

#### 1.4.3 BPE 的复杂度

设词长为 $n$，merge 表大小为 $V$：

- 朴素实现：每轮扫一遍，$O(n)$ 轮，每轮 $O(n)$，总共 $O(n^2)$；
- 用优先队列维护相邻对的 rank：$O(n\log n)$；
- 工业实现（tiktoken、HF tokenizers）用缓存 + 预编译正则，常见词直接命中缓存。

### 1.5 WordPiece：用似然而不是频次

WordPiece 是 BERT 用的算法。和 BPE 的两个区别：

1. **合并准则不同**：BPE 选频次最高的对，WordPiece 选**使语料似然提升最大**的对：

$$
\text{score}(a,b)=\frac{\text{count}(ab)}{\text{count}(a)\cdot\text{count}(b)}.
$$

直觉：`a` 和 `b` 单独出现都很频繁，但它们粘在一起的概率如果远高于随机组合，说明 `ab` 是个真正的搭配。分母是在惩罚“本身就很常见的字符”。

2. **编码时是贪心最长匹配**，不是按 rank 合并：

```text
从词首开始
找词表里最长的、能匹配当前前缀的子串
匹配到就切出来，继续往后
匹配不到就退一个字符，直到单个字符
单个字符也不在词表 → <unk>（或 [UNK]）
```

3. **续接标记 `##`**：非词首的子词加 `##` 前缀。

例子：

```text
"unaffable"
→ ["un", "##aff", "##able"]
```

`##aff` 表示“这是接在上一个 token 后面的”，不是独立单词。decode 时要把 `##` 去掉再拼回去。

### 1.6 Unigram：概率模型 + Viterbi

Unigram（SentencePiece 的默认算法之一，ALBERT、T5、LLaMA 都用过）反过来：**先有一个大词表，再裁掉没用的**。

#### 1.6.1 语言模型

假设每个子词 $t_i$ 独立，句子概率：

$$
P(x)=\prod_{i=1}^{m}P(t_i).
$$

分词就是找使 $P(x)$ 最大的切分：

$$
x^{*}=\arg\max_{x\in\mathrm{Seg}(s)}\prod_{i=1}^{m}P(t_i).
$$

取对数，变成最短路径问题：

$$
x^{*}=\arg\max_{x}\sum_{i=1}^{m}\log P(t_i).
$$

#### 1.6.2 Viterbi 动态规划

设 $s$ 长度为 $n$，$dp[i]$ 表示“前 $i$ 个字符的最优对数概率”：

$$
dp[0]=0,\qquad
dp[j]=\max_{i<j,\ s[i:j]\in V}\Big(dp[i]+\log P(s[i:j])\Big).
$$

同时记录 `back[j] = argmax i`，最后回溯得到切分。

复杂度 $O(n\cdot L)$，$L$ 是最长子词长度。因为 $L$ 很小（几十），实际很快。

#### 1.6.3 训练：EM + 剪枝

1. 初始词表：所有字符 + 高频子串；
2. **E 步**：用当前概率跑 Viterbi，统计每个子词的出现次数；
3. **M 步**：用出现次数更新概率 $P(t)=\text{count}(t)/\sum_{t'}\text{count}(t')$；
4. **剪枝**：算每个子词的 loss 贡献，删掉贡献最小的一批（例如删掉 20%），保持词表大小；
5. 重复 2–4 直到词表达标。

所以 Unigram 的词表是“先大后小”裁出来的，不是“从小往上合”长出来的。

### 1.7 SentencePiece：把空格也当成符号

SentencePiece 的核心设计：**不预切分，直接在原始字符流上操作**。

- 空格被替换成 `▁`（U+2581）；
- `Hello world` 变成 `▁Hello▁world`；
- 这样空格本身也是一个可学习的 token，解码时再把 `▁` 还原成空格。

好处：

- 语言无关（中文、日文、泰文不需要分词器）；
- 可逆性更好（空格位置被显式编码）；
- 训练和推理用同一套规则。

坏处：

- `▁` 会污染 token 的表面形式，调试时要记得它代表空格；
- 有些 tokenizer 的 `decode` 需要 `clean_up_tokenization_spaces` 才能把多余空格去掉。

### 1.8 字节级 BPE：GPT-2 的做法

GPT-2 不用 Unicode 字符，而是用 **UTF-8 字节** 作为初始符号。

- 初始词表只有 256 个字节；
- 任何字符串都能表示成字节序列，所以**不会出现 `<unk>`**；
- 中文一个汉字通常占 3 个字节，所以一个汉字可能被切成 2–3 个 token；
- 字节级 BPE **理论上可逆**：decode 就是字节拼接 + UTF-8 解码。

代价：

- 同样长度的文本，token 数更多；
- 一个汉字可能要几个 token，中文的“每 token 字符数”比英文低。

### 1.9 特殊符号：加在哪、加几个

| 模型 | 开头 | 结尾 | 分隔 |
| --- | --- | --- | --- |
| BERT | `[CLS]` | `[SEP]` | 句对之间再插 `[SEP]` |
| GPT-2 | 无 | 无（可选 &#124;endoftext&#124;） | 无 |
| LLaMA | `<s>` | `</s>` | 无 |
| Chat 模型 | &#124;im_start&#124;user | &#124;im_end&#124; | 角色标记 |

`encode` 的 `add_special_tokens` 参数控制要不要加。**训练和推理必须一致**：如果训练时加了 `<s>`，推理时也要加，否则位置偏移、分布不匹配。

### 1.10 代码对照：HF `encode` 的参数

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("bert-base-chinese")

ids = tok.encode(
    "我爱 NLP!",
    add_special_tokens=True,      # 是否加 [CLS]/[SEP]
    truncation=True,              # 超长是否截断
    max_length=16,                # 截断/填充到多少
    padding="max_length",         # 是否 pad 到 max_length
    return_tensors="pt",          # 返回 torch.Tensor
)
print(ids)
# tensor([[ 101, 2769, 4263,  872,  ...
#           102,    0,    0,    0, ...]])
```

几个容易忽略的点：

- `padding="max_length"` 会补 `[PAD]`（id 通常是 0），**不是**补到 batch 内最长；
- `truncation=True` 必须在 `max_length` 之前生效，否则会报错；
- `return_tensors="pt"` 返回的是 $1\times L$，不是 $L$；
- 中文 BERT 的词表是按字 + 子词混的，`我` 是一个 token，`NLP` 可能被切成 `N`、`##L`、`##P`。

---

## 2. Tokenizer 的 decode：从 id 回到字符串

### 2.1 流水线

```text
token id 列表
  │
  ├─ ① id → token 字符串（查词表逆映射）
  │
  ├─ ② 去掉特殊符号（可选 skip_special_tokens）
  │
  ├─ ③ 合并子词
  │     WordPiece: 去掉 "##"
  │     BPE(GPT-2): 把 "Ġ" 还原成空格
  │     SentencePiece: 把 "▁" 还原成空格
  │
  ├─ ④ 字节解码（byte-level BPE）
  │     字节序列 → UTF-8 字符串
  │
  └─ ⑤ 清理（clean_up_tokenization_spaces）
        " ," → ","、" ." → "."、多余空格折叠
  │
  ▼
字符串
```

### 2.2 三种“合并规则”对照

| 方案 | 词首标记 | 续接标记 | decode 动作 |
| --- | --- | --- | --- |
| WordPiece (BERT) | 无 | `##` 前缀 | 去掉 `##` 再拼 |
| BPE (GPT-2) | `Ġ` 代表前导空格 | 无 | `Ġ` → 空格 |
| SentencePiece | `▁` 代表空格 | 无 | `▁` → 空格 |

注意方向：

- WordPiece 标记的是“**这个词不是开头**”（续接）；
- GPT-2 / SentencePiece 标记的是“**这里有个空格**”（边界）。

一个是“负向标记”，一个是“正向标记”，所以 decode 逻辑不能互换。

### 2.3 为什么 `decode(encode(x))` 不一定是 $x$

#### 2.3.1 归一化丢信息

```python
tok.encode("Hello")   # 假设 lowercase=True
tok.encode("hello")   # 和上面完全相同
tok.decode(...)       # 只能得到 "hello"
```

大小写、重音、空白数量都可能被抹掉。

#### 2.3.2 `<unk>` 把不同词压成同一个 id

```text
"𠮷"  → [UNK]
"𠮷野家" → [UNK, 野, 家]
```

decode 回来是 `[UNK]`，原来的字没了。**只要用了 `<unk>`，就一定有信息损失。**

#### 2.3.3 特殊符号

- `encode` 默认加 `[CLS]/[SEP]`；
- `decode` 默认**也会把它们打出来**，除非 `skip_special_tokens=True`；
- 所以 `decode(encode(x))` 可能变成 `"[CLS] x [SEP]"`。

#### 2.3.4 空格与标点的清理

`clean_up_tokenization_spaces=True`（老版本默认）会把：

```text
"Hello , world ."  →  "Hello, world."
```

也就是说，decode 的结果可能比原文“更干净”，也可能把有意的空格吃掉。

#### 2.3.5 Unicode 规范化形式不同

原文是 NFD（`e` + 组合重音），encode 时归一化成 NFC（`é`），decode 回来是 NFC。**字符看起来一样，码点不同**，字符串比较会失败。

#### 2.3.6 结论：可逆性有层级

| 方案 | 可逆性 | 原因 |
| --- | --- | --- |
| 字节级 BPE（GPT-2） | **字节级可逆** | 任何字符串 → 字节 → 无 unk |
| 字符级 + 无归一化 | 基本可逆 | 除非有 unk |
| WordPiece + 小写化 | **不可逆** | 大小写、重音丢失 |
| SentencePiece + 归一化 | 通常不可逆 | NFKC 会改字符 |
| 任何带 `<unk>` 的方案 | **不可逆** | 多对一映射 |

所以工程上不要假设 `decode(encode(x)) == x`。要做**严格往返**（例如代码、JSON、diff），必须用 byte-level tokenizer，并且关掉归一化。

### 2.4 代码对照与常见坑

```python
ids = tok.encode("我爱 NLP!", add_special_tokens=False)
text = tok.decode(ids, skip_special_tokens=True)
```

#### 坑 1：把标量传给 decode

```python
pred = torch.argmax(logits, dim=-1)      # shape (B, T)
tok.decode(pred.item())                  # 传 int！
```

不同版本行为不一致：有的报错，有的把整数当字符串逐字符处理。稳妥写法：

```python
tok.decode(pred[0].tolist(), skip_special_tokens=True)
```

#### 坑 2：batch decode

```python
tok.batch_decode(pred, skip_special_tokens=True)
```

要求输入是 `List[List[int]]`。传 `Tensor` 有时能跑，有时报错，显式 `.tolist()` 最安全。

#### 坑 3：`skip_special_tokens` 的副作用

开了会跳过 `[PAD]`、`[CLS]`、`<s>`、`<|im_end|>` 等。如果你在做**结构解析**（比如要保留对话角色标记），就不能开。

#### 坑 4：`clean_up_tokenization_spaces`

- 新版 transformers 默认 `False`；
- 老版本默认 `True`；
- 同一份代码在不同版本上输出可能差一个空格。**涉及字符串精确匹配的评测要显式设成 `False`。**

#### 坑 5：中文一个 token 不等于一个汉字

```python
len(tok.encode("你好世界"))   # 可能 4，也可能 6
```

不同 tokenizer 差别很大。**算上下文长度、算价格、算吞吐，一律用 token 数，不要用字符数。**

### 2.5 token 计数与上下文窗口

上下文窗口 $L_{\max}$ 是 **token 数**上限，不是字符数。粗略换算：

| 语言 | 每 token 字符数（GPT-2 级） | 每 token 字符数（LLaMA 级） |
| --- | --- | --- |
| 英文 | ≈ 4 | ≈ 4 |
| 中文 | ≈ 1.3 | ≈ 1.5–1.8 |
| 代码 | ≈ 3 | ≈ 3 |

所以 8k token 大约：

- 英文 ≈ 32k 字符 ≈ 5000 词；
- 中文 ≈ 10k–12k 字。

这只是量级估计，具体以 tokenizer 实测为准。

---

## 3. Encoder：把源序列变成一排上下文向量

### 3.1 定义与形状

输入是 embedding + 位置编码后的矩阵：

$$
X\in\mathbb R^{T_s\times d},
$$

其中 $T_s$ 是源序列长度，$d$ 是模型维度。

Encoder 输出：

$$
H=\mathrm{Encoder}(X)\in\mathbb R^{T_s\times d}.
$$

**两个关键事实：**

1. **序列长度不变**：进来 $T_s$ 个位置，出去还是 $T_s$ 个位置；
2. **每个位置都变成“看过整句”的表示**：第 $i$ 行 $H_i$ 融合了全句信息。

这和 RNN Seq2Seq 的瓶颈完全不同：RNN 把所有信息压进最后一个隐状态 $h_{T_s}\in\mathbb R^{d}$，而 Transformer Encoder 保留 $T_s$ 个向量，信息不被压扁。

### 3.2 单层公式

Happy-LLM 的代码用的是 **Pre-LN**（LayerNorm 在子层之前）：

$$
\tilde H=\mathrm{LN}(H),\qquad
A=\mathrm{MHA}(\tilde H,\tilde H,\tilde H),\qquad
H'=H+A,
$$

$$
\tilde H'=\mathrm{LN}(H'),\qquad
F=\mathrm{FFN}(\tilde H'),\qquad
H''=H'+F.
$$

原版 Transformer 用 **Post-LN**（LayerNorm 在残差之后）：

$$
H'=\mathrm{LN}\big(H+\mathrm{MHA}(H,H,H)\big),\qquad
H''=\mathrm{LN}\big(H'+\mathrm{FFN}(H')\big).
$$

两者数学上都是“子层 + 残差 + 归一化”，区别只在归一化的位置：

- Pre-LN：梯度主干是恒等路径，深层更好训，但表达力略弱，需要最后补一个 LN；
- Post-LN：原版做法，需要 warmup，深层容易不稳定。

现代 LLM 几乎都用 Pre-LN 或 RMSNorm 变体。

### 3.3 堆叠 $N$ 层

$$
H^{(0)}=X,\qquad
H^{(\ell)}=\mathrm{EncoderLayer}\big(H^{(\ell-1)}\big),\quad \ell=1,\dots,N.
$$

最后一层再过一次 LayerNorm（Pre-LN 需要）：

$$
H=\mathrm{LN}\big(H^{(N)}\big).
$$

**感受野**：一层自注意力的每个位置能看全句，所以理论上**一层就够**。堆多层不是为了扩大感受野，而是为了：

- 多层非线性变换，表达更复杂的特征；
- 不同层学到不同抽象级别（底层词法、中层句法、高层语义）。

### 3.4 没有 causal mask，但有 padding mask

Encoder 的自注意力是**双向**的：

$$
\mathrm{scores}=\frac{QK^\top}{\sqrt{d_k}},\qquad
A=\mathrm{softmax}(\mathrm{scores}).
$$

第 $i$ 个位置可以看所有 $j$，包括 $j>i$。这是 Encoder 和 Decoder 的本质区别。

但 batch 里句子长短不一，短句要 pad。**padding 位置不能参与注意力**，所以要加 padding mask：

$$
M^{\text{pad}}_{ij}=
\begin{cases}
0, & j \text{ 是真实 token},\\
-\infty, & j \text{ 是 padding}.
\end{cases}
$$

$$
A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M^{\text{pad}}\right).
$$

注意 mask 加在 **key 侧**（被看的那个位置），不是 query 侧。因为“这个位置不该被看到”，而不是“这个位置不该看别人”。

### 3.5 Encoder 输出不是一个向量

这是最常见的误解之一。

| 模型 | Encoder 输出 | 形状 |
| --- | --- | --- |
| RNN Seq2Seq | 最后一个隐状态 $h_T$ | $d$ |
| Transformer Encoder | 每个位置的表示 $H$ | $T_s\times d$ |
| BERT（Encoder-only） | 每个位置的表示 + `[CLS]` 向量 | $T_s\times d$ |

`[CLS]` 向量是**额外**的池化结果，不是 Encoder 的全部输出。做句子分类时取 `[CLS]`，做序列标注时用全部位置，做 cross-attention 时用全部位置。

### 3.6 双向性的代价：不能直接做生成

Encoder 能看右边，所以：

- 它**不能**用来做自回归生成：生成第 $t$ 个词时，右边还没有；
- 它适合**理解类**任务：分类、NER、抽取、检索、rerank；
- 它要生成，必须配一个 Decoder，或者改成 causal 结构。

### 3.7 代码对照

Happy-LLM 的 `Encoder` 非常短：

```python
class Encoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(args) for _ in range(args.n_layer)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

`EncoderLayer`：

```python
class EncoderLayer(nn.Module):
    def forward(self, x):
        x = self.attention_norm(x)          # Pre-LN
        h = x + self.attention.forward(x, x, x)   # 自注意力 + 残差
        out = h + self.feed_forward.forward(self.fnn_norm(h))
        return out
```

对应公式：

$$
\tilde H=\mathrm{LN}(H),\quad
H'=H+\mathrm{MHA}(\tilde H,\tilde H,\tilde H),\quad
H''=H'+\mathrm{FFN}(\mathrm{LN}(H')).
$$

`is_causal=False` 表示不加因果掩码——这正是 Encoder 该有的行为。

---

## 4. Decoder：带因果掩码的生成器

### 4.1 目标

Decoder 要建模：

$$
P(y_t\mid y_{<t},X),
$$

其中 $X$ 是源序列，$y_{<t}$ 是已经生成的目标前缀。

注意条件里有两个部分：

- $y_{<t}$：目标侧的历史；
- $X$：源句信息。

对应 Decoder 的两个注意力子层：

- **掩码自注意力**处理 $y_{<t}$；
- **交叉注意力**处理 $X$。

### 4.2 三个子层

#### 4.2.1 掩码自注意力

$$
\tilde Y=\mathrm{LN}(Y),\qquad
S=\mathrm{MaskedMHA}(\tilde Y,\tilde Y,\tilde Y),\qquad
Y'=Y+S.
$$

$Q=K=V=$ 当前 Decoder 状态，但加因果掩码：

$$
M^{\text{causal}}_{ij}=
\begin{cases}
0, & j\le i,\\
-\infty, & j>i.
\end{cases}
$$

$$
A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M^{\text{causal}}\right).
$$

第 $i$ 个位置只能看 $j\le i$。这保证训练时不会偷看未来。

#### 4.2.2 交叉注意力

$$
\tilde Y'=\mathrm{LN}(Y'),\qquad
C=\mathrm{MHA}(\tilde Y',H,H),\qquad
Y''=Y'+C.
$$

三个输入不是同一个东西：

- $Q$ 来自 Decoder（$\tilde Y'$）；
- $K,V$ 来自 Encoder 输出 $H$。

形状：

$$
Y\in\mathbb R^{T_t\times d},\qquad
H\in\mathbb R^{T_s\times d},
$$

$$
Q\in\mathbb R^{T_t\times d_k},\qquad
K,V\in\mathbb R^{T_s\times d_k},
$$

$$
QK^\top\in\mathbb R^{T_t\times T_s}.
$$

**注意力矩阵是 $T_t\times T_s$**：目标长度 × 源长度。这正是“软对齐”——解码第 $t$ 个词时，看源句哪些位置最相关。

翻译例子：

```text
源: 我 爱 自然 语言 处理
目标(生成中): I love natural language
```

生成 `love` 时，cross-attention 的权重可能集中在 `爱` 上；生成 `natural` 时集中在 `自然` 上。这就是注意力可视化里常见的对齐矩阵。

#### 4.2.3 前馈网络

$$
\tilde Y''=\mathrm{LN}(Y''),\qquad
F=\mathrm{FFN}(\tilde Y''),\qquad
Y'''=Y''+F.
$$

#### 4.2.4 输出层

最后一层再过 LN，然后线性映射到词表：

$$
\mathrm{logits}=Y^{(N)}W_{\text{out}}^\top,\qquad
W_{\text{out}}\in\mathbb R^{V\times d},
$$

$$
P(y_t\mid y_{<t},X)=\mathrm{softmax}(\mathrm{logits}_t).
$$

很多实现让输出层和输入 embedding **共享权重**（weight tying），省参数、效果通常更好。

### 4.3 三个 mask 的对比

| mask | 加在哪 | 形状 | 作用 |
| --- | --- | --- | --- |
| causal mask | Decoder 自注意力 | $T_t\times T_t$ | 防止看未来 |
| padding mask | Encoder 自注意力、Decoder 自注意力、cross-attention | $1\times 1\times T_s$ 或 $T_t\times T_s$ | 屏蔽 pad |
| 无 mask | Encoder 自注意力（双向） | — | 全句可见 |

**cross-attention 不加 causal mask**：源句是完整已知的，不需要防未来。但**要加 padding mask**，否则会注意到 pad。

### 4.4 训练：一次前向算完整个目标序列

标准 Seq2Seq 训练：

- Encoder 输入：源句 $x_1,\dots,x_{T_s}$；
- Decoder 输入：右移的目标句

$$
y_0=\langle bos\rangle,\ y_1,\dots,y_{T_t-1};
$$

- 训练目标：

$$
y_1,\dots,y_{T_t}.
$$

损失：

$$
L=-\sum_{t=1}^{T_t}\log P_\theta(y_t\mid y_{<t},X).
$$

虽然 Decoder 是自回归结构，但训练时**一次前向就能算完整个目标序列**：

1. 输入已经是“正确答案的前缀”（右移一位）；
2. causal mask 保证第 $t$ 个位置只能看 $<t$ 的位置；
3. 每个位置的损失可以并行算。

这叫 **teacher forcing**。

#### 4.4.1 为什么右移一位

```text
Decoder 输入: <bos> 我  爱  你
Decoder 目标:  我   爱  你  <eos>
```

第 $t$ 个位置的输入是 $y_{t-1}$，目标是 $y_t$。这样模型学的是“给定前 $t-1$ 个词，预测第 $t$ 个词”。

如果输入和目标一样，模型会学会“直接复制输入”，loss 秒降，但完全没有生成能力。右移是必须的。

#### 4.4.2 Exposure bias

训练时看的是**真实前缀**，推理时看的是**模型自己生成的前缀**。分布不一致：

- 训练时前缀永远正确；
- 推理时前面一旦错了，后面就进入训练时没见过的状态。

缓解手段：scheduled sampling、beam search、RL 微调、更大的模型。但没有银弹。

### 4.5 推理：prefill + decode + KV cache

生成时没有“正确答案前缀”，只能一个一个来。

#### 4.5.1 prefill

把 prompt 一次性喂给 Decoder：

- 计算 Encoder 输出 $H$（如果是 Encoder-Decoder，只算一次）；
- 计算 Decoder 前缀的 $K,V$；
- 得到第一个 token 的 logits。

这一步处理整段 prompt，矩阵很大，**通常是 compute-bound**（算力瓶颈）。

#### 4.5.2 decode 循环

```text
y_1 = sample(logits)
for t = 2..T:
    把 y_{t-1} 喂进去
    用 KV cache 算当前步
    得到 y_t
    遇到 <eos> 或达到 max_length 就停
```

每步只处理一个 token，**通常是 memory-bound**（显存带宽瓶颈），因为要反复读 KV cache。

#### 4.5.3 KV cache 缓存了什么

Decoder 自注意力第 $t$ 步：

- 只需新算 $q_t,k_t,v_t$；
- 历史 $K_{1:t-1},V_{1:t-1}$ 从 cache 取；
- 拼成 $K_{1:t},V_{1:t}$，算 $q_tK_{1:t}^\top$。

Cross-attention：

- $K_{\text{enc}},V_{\text{enc}}$ 来自固定的 Encoder 输出，**一开始算好并缓存**；
- 每步只新算 $q_t$。

复杂度对比（每步）：

| 方式 | self-attention | cross-attention |
| --- | --- | --- |
| 无 cache | $O(T_t^2 d)$ | $O(T_t T_s d)$ |
| 有 cache | $O(T_t d)$ | $O(T_s d)$ |

没有 cache 时，每步都要重算整个前缀，生成 $T$ 个 token 是 $O(T^3)$ 级别；有 cache 后是 $O(T^2)$ 级别（每步 $O(T)$）。

#### 4.5.4 首 token 延迟 vs 每 token 延迟

- **TTFT**（time to first token）：由 prefill 决定，prompt 越长越慢；
- **TPOT**（time per output token）：由 decode 决定，受 KV cache 大小、显存带宽影响。

这是两个不同的优化目标。长 prompt + 短输出，优化 prefill；短 prompt + 长输出，优化 decode。

### 4.6 Decoder-only 模型：没有 Encoder 的“Decoder”

GPT / LLaMA 只有 Decoder 结构：

- 没有 cross-attention；
- 只有掩码自注意力 + FFN；
- 源句和目标句拼成一条序列，全靠 causal mask 区分。

GPT 的训练目标就是 next-token prediction：

$$
L=-\sum_{t}\log P_\theta(x_t\mid x_{<t}).
$$

推理时：

- prefill：整段 prompt 一次前向；
- decode：逐 token 生成。

所以 **Decoder-only 的“decode”既是结构名，也是推理阶段名**，两者恰好重合，更容易混。

---

## 5. 三种架构：Encoder/Decoder 不是必须成对出现

| 架构 | 代表 | 注意力 | 训练目标 | 适合 |
| --- | --- | --- | --- | --- |
| Encoder-only | BERT、RoBERTa、DeBERTa | 双向 self-attention | masked LM / 对比学习 | 理解、分类、检索、NER |
| Decoder-only | GPT、LLaMA、Qwen | causal self-attention | next-token | 生成、对话、推理 |
| Encoder-Decoder | 原版 Transformer、T5、BART | Encoder 双向 + Decoder 因果 + cross-attention | seq2seq / denoising | 翻译、摘要、结构化转换 |

> 这三种架构后来分别长成了 BERT、GPT、T5 三条预训练路线，各自的训练目标为什么必须不同，见《第三章 补充资料：预训练范式的三条路线》§2、§3–§5。

### 5.1 为什么 Decoder-only 成了主流

1. **训练目标统一**：任何文本都能变成 next-token 任务，不需要标注对齐；
2. **zero-shot 泛化好**：prompt 就是“源句”，生成就是“目标句”；
3. **工程简单**：一套结构、一份 KV cache 逻辑；
4. **scaling 表现好**：同样的参数量，Decoder-only 在生成任务上更自然。

Encoder-Decoder 仍然在翻译、语音、OCR 等“输入输出模态不同”的场景有优势，因为 cross-attention 提供了显式的对齐通道。

### 5.2 Prefix LM：介于两者之间

Prefix LM（如 GLM、UL2 的部分模式）：

- 前半段（prefix）用**双向**注意力；
- 后半段（target）用**因果**注意力；
- 一个模型同时具备理解和生成能力。

实现上就是给 causal mask 加一个“prefix 区域全可见”的例外。理解这一点，就能理解“Encoder 和 Decoder 的差别本质上是 mask 的差别”。

---

## 6. 回到 Happy-LLM 的 `transformer.py`

### 6.1 结构对照

| 代码 | 数学 | 说明 |
| --- | --- | --- |
| `MultiHeadAttention` | $\mathrm{MHA}$ | 支持 `is_causal` 开关 |
| `EncoderLayer` | 3.2 节公式 | Pre-LN，双向 |
| `Encoder` | $N$ 层堆叠 | 长度不变 |
| `DecoderLayer` | 4.2 节公式 | 三个子层 |
| `Decoder` | $N$ 层堆叠 + cross-attention | $Q$ 来自 Decoder，$K,V$ 来自 Encoder |
| `Transformer.forward` | 端到端 | 见 6.2–6.6 的问题 |

### 6.2 问题 1：cross-attention 用 $Q$ 的长度 reshape $K,V$

```python
bsz, seqlen, _ = q.shape
xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
```

这里 `q` 是 Decoder 的查询，长度 $T_t$；`xk` 是 Encoder 输出，长度 $T_s$。用 $T_t$ 去 reshape $T_s$ 的矩阵，**只在 $T_t=T_s$ 时成立**。

标准 cross-attention 必须允许 $T_t\ne T_s$。正确写法：

```python
bsz, tgt_len, _ = q.shape
src_len = k.shape[1]
xk = k.view(bsz, src_len, self.n_heads, self.head_dim)
xv = v.view(bsz, src_len, self.n_heads, self.head_dim)
```

### 6.3 问题 2：Encoder 和 Decoder 共用同一个输入

```python
enc_out = self.transformer.encoder(x)
x = self.transformer.decoder(x, enc_out)
```

标准 Seq2Seq 里：

- Encoder 输入是**源句**；
- Decoder 输入是**右移的目标句**；
- 两者不同。

这里用同一个 `x`，后果：

1. cross-attention 能直接看到源句里“当前位置的答案”；
2. Decoder 可以通过 cross-attention 抄答案；
3. 训练 loss 异常低，但模型没有真正的翻译/生成能力。

正确写法：

```python
enc_out = encoder(src_ids)                       # 源句
dec_logits = decoder(tgt_ids[:, :-1], enc_out)   # 右移目标
loss = F.cross_entropy(
    dec_logits.reshape(-1, vocab_size),
    tgt_ids[:, 1:].reshape(-1),
    ignore_index=pad_id,
)
```

### 6.4 问题 3：没有 padding mask

代码里 `padding='max_length'`，但 `MultiHeadAttention` 只加了 causal mask，没有 `key_padding_mask`。padding token 也会参与注意力。

真实训练要按 `attention_mask` 把 padding 位置的分数置为 $-\infty$：

```python
scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
```

注意 mask 的维度要能广播到 $B\times h\times T_t\times T_s$。

### 6.5 问题 4：`decode` 传了标量

```python
predicted_ids = torch.argmax(logits, dim=-1).item()
output = tokenizer.decode(predicted_ids)
```

`.item()` 得到 Python `int`。不同 tokenizer 版本行为不一致：可能报错，也可能把整数当字符串逐字符拆开。

稳妥写法：

```python
predicted_ids = torch.argmax(logits, dim=-1)          # (B, 1)
output = tokenizer.decode(
    predicted_ids[0].tolist(),
    skip_special_tokens=True,
)
```

### 6.6 问题 5：推理只取最后一个位置

```python
logits = self.lm_head(x[:, [-1], :])
```

这适合“生成下一个 token”。如果想给整个序列打分或算 loss，要对所有位置取 logits：

```python
logits = self.lm_head(x)   # (B, T, V)
```

### 6.7 修正后的最小可运行版本

```python
class Seq2SeqTransformer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder = Encoder(args)     # 双向
        self.decoder = Decoder(args)     # 因果 + cross-attention
        self.lm_head = nn.Linear(args.dim, args.vocab_size, bias=False)

    def forward(self, src_ids, tgt_ids, src_mask=None, tgt_mask=None):
        # src_ids: (B, T_s), tgt_ids: (B, T_t-1)
        enc_out = self.encoder(src_ids, src_mask)          # (B, T_s, d)
        dec_out = self.decoder(tgt_ids, enc_out, src_mask, tgt_mask)
        return self.lm_head(dec_out)                       # (B, T_t-1, V)

    @torch.no_grad()
    def generate(self, src_ids, bos_id, eos_id, max_len=64):
        enc_out = self.encoder(src_ids)
        ys = torch.full((src_ids.size(0), 1), bos_id, dtype=torch.long)
        for _ in range(max_len):
            logits = self.lm_head(self.decoder(ys, enc_out))[:, -1]
            nxt = logits.argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return ys
```

---

## 7. 常见误区清单

1. **`tokenizer.encode` 不是 `model.encode`。** 前者返回 token id，后者（如 Sentence-Transformers）返回句向量。
2. **Encoder 输出不是一个向量。** Transformer Encoder 输出是 $T_s\times d$ 矩阵；RNN Seq2Seq 才压成一个 $c$。
3. **Decoder 的 cross-attention 不是 self-attention。** $Q$ 来自 Decoder，$K,V$ 来自 Encoder，长度可以不同。
4. **causal mask 只加在 Decoder 自注意力上。** Encoder 自注意力和 cross-attention 不加 causal mask，但要加 padding mask。
5. **Decoder-only 模型没有 Encoder。** GPT/LLaMA 的“decode”就是因果自注意力逐 token 生成，不存在 cross-attention。
6. **`decode(encode(x))` 不是恒等变换。** 归一化、`<unk>`、特殊符号、空格清理都会让它们不相等。
7. **训练和推理的输入不一样。** 训练用真实前缀（teacher forcing），推理用模型自己生成的前缀。
8. **BPE 编码不是从左到右贪心。** 是每轮全局选 merge rank 最小的对。
9. **WordPiece 和 BPE 的合并准则不同。** 前者用似然比，后者用频次。
10. **`▁` 和 `Ġ` 都代表空格，`##` 代表续接。** 三者方向不同，decode 逻辑不能互换。
11. **上下文长度按 token 算，不按字符算。** 中文一个字往往不止一个 token。
12. **prefill 和 decode 是推理阶段，不是模型结构。** 它们和 Encoder/Decoder 模块是两套概念。

---

## 8. 一页纸速查

### 8.1 四层 encode/decode

| 层 | encode | decode |
| --- | --- | --- |
| 文本层 | 字符串 → token id | token id → 字符串 |
| 结构层 | 源序列 → 上下文矩阵 $H$ | 目标前缀 + $H$ → 下一个 token 分布 |
| 训练层 | Encoder 读源句 | Decoder 读右移目标（teacher forcing） |
| 推理层 | prefill（整段 prompt） | 逐 token 生成（KV cache） |

### 8.2 形状速查

| 量 | 形状 |
| --- | --- |
| 源序列 $X$ | $B\times T_s\times d$ |
| Encoder 输出 $H$ | $B\times T_s\times d$ |
| 目标序列 $Y$ | $B\times T_t\times d$ |
| 自注意力分数 | $B\times h\times T_t\times T_t$ |
| Cross-attention 分数 | $B\times h\times T_t\times T_s$ |
| logits | $B\times T_t\times V$ |
| KV cache（每层） | $2\times B\times h\times T\times d_k$ |

### 8.3 公式速查

**Encoder 单层（Pre-LN）：**

$$
H'=H+\mathrm{MHA}(\mathrm{LN}(H)),\qquad
H''=H'+\mathrm{FFN}(\mathrm{LN}(H')).
$$

**Decoder 单层（Pre-LN）：**

$$
Y'=Y+\mathrm{MaskedMHA}(\mathrm{LN}(Y)),
$$

$$
Y''=Y'+\mathrm{MHA}(\mathrm{LN}(Y'),H,H),
$$

$$
Y'''=Y''+\mathrm{FFN}(\mathrm{LN}(Y'')).
$$

**训练损失：**

$$
L=-\sum_{t=1}^{T_t}\log P_\theta(y_t\mid y_{<t},X).
$$

**Unigram 分词：**

$$
x^{*}=\arg\max_{x}\sum_{i=1}^{m}\log P(t_i).
$$

**WordPiece 合并分数：**

$$
\text{score}(a,b)=\frac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}.
$$

---

## 9. 练习（答案直接给出）

### 练习 1

`tokenizer.encode("Hello")` 和 `tokenizer.encode("hello")` 在 BERT 上返回相同 id，为什么？

**答案**：BERT 的 `BasicTokenizer` 默认 `lowercase=True`，会先把文本小写化。所以两个字符串在归一化后变成同一个字符串。

### 练习 2

BPE 编码 `lowest`，merge 表顺序是 `(e,s)=1, (es,t)=2, (l,o)=3, (lo,w)=4`，输出是什么？

**答案**：`["low", "est"]`。过程见 1.4.2。

### 练习 3

为什么 cross-attention 的分数矩阵是 $T_t\times T_s$，不是 $T_t\times T_t$？

**答案**：$Q$ 来自 Decoder，长度 $T_t$；$K$ 来自 Encoder，长度 $T_s$。$QK^\top$ 的形状由两个长度决定。

### 练习 4

训练时 Decoder 输入为什么要右移一位？

**答案**：要让第 $t$ 个位置的输入是 $y_{t-1}$、目标是 $y_t$，模型才学“给定前缀预测下一个词”。不右移会退化成复制输入。

### 练习 5

KV cache 缓存的是 $Q$、$K$、$V$ 中的哪些？为什么？

**答案**：缓存历史 $K,V$，不缓存 $Q$。因为第 $t$ 步只需要当前 $q_t$ 和历史 $K,V$ 做点积；历史 $q$ 已经用过，后续不再需要。

### 练习 6

为什么 byte-level BPE 不会产生 `<unk>`？

**答案**：初始词表包含全部 256 个字节，任何 UTF-8 字符串都能拆成字节序列，所以每个字节都能查到 id。

### 练习 7

`decode(encode(x)) != x` 的三个典型原因？

**答案**：归一化丢信息（大小写/重音/空白）、`<unk>` 多对一、特殊符号被加入或跳过。另外还有空格清理和 Unicode 规范化形式不同。

### 练习 8

Encoder 输出长度为什么等于输入长度？

**答案**：Encoder 每层都是“逐位置”变换 + 自注意力，自注意力不改变序列长度，FFN 也是逐位置作用，所以 $T_s$ 不变。

---

## 10. 与其它笔记的衔接

- **Tokenizer 的细节**（BPE 训练、WordPiece、Unigram、SentencePiece 的对比与实现）见《第一章 补充资料：NLP 数学基础与文本表示》§5。
- **Seq2Seq、teacher forcing、beam search 的背景**见《第二章 前置：RNN 与 LSTM 慢讲》§9。
- **注意力的完整推导、mask、位置编码、KV cache 的工程细节**见《第二章 补充资料：Transformer 数学推导与工程细节》§2–§5、§12。
- **本文的定位**：把“encode/decode 到底指哪件事”一次讲清，并把四层串成一条完整的链路。

---

## 一句话总结

> **Tokenizer 的 encode/decode 是“文本 ↔ id”的映射；Encoder/Decoder 是“源序列 ↔ 目标序列”的结构；teacher forcing 是训练时并行喂答案；prefill/decode 是推理时先算 prompt、再逐 token 生成。四件事共享名字，不共享机制。**
