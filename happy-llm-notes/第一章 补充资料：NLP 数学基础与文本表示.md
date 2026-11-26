# 第一章补充资料：NLP 的数学基础、经典模型与文本表示

> **这份资料是什么？**
>
> 第一章正文是一张“地图”，用较短的篇幅串起了 NLP 的定义、发展史、常见任务和文本表示的演进。它的优点是脉络清晰，缺点是很多结论只给了“是什么”，没有给“为什么”和“怎么算”。
>
> 这份补充资料沿着正文的线索，把下面几件事补完整：
>
> 1. **背景**：NLP 的三种研究范式、关键历史节点、以及语言为什么难处理；
> 2. **数学**：概率论、信息论、线性代数、极大似然、困惑度等后续章节反复用到的工具；
> 3. **推导**：N-gram、TF-IDF、SVD/LSA、Word2Vec、负采样、HMM、CRF、BLEU 等公式的来龙去脉；
> 4. **工程**：分词/子词算法、评价指标、常见坑与练习。
>
> 阅读建议：第一遍可以只读每节的“直觉”和“结论”，第二遍再啃公式。所有公式都可以在 docsify 的 KaTeX 中直接渲染。
>
> ⚠️ **数学基础比较生疏？先读配套的 [`第一章 公式慢讲：把数学补回来再推一遍`](./第一章%20公式慢讲：把数学补回来再推一遍.md)。** 它从 $\sum$、$\log$、链式法则、条件概率讲起，把本文的公式逐个拆开推导，配数字例子。读完慢讲版再回来，本文会好读很多。

---

## 0. 本章知识地图

| 正文小节 | 正文讲了什么 | 本补充资料补什么 | 关键数学 |
| --- | --- | --- | --- |
| 1.1 什么是 NLP | 定义、学科交叉 | 三种研究范式、语言的核心困难 | — |
| 1.2 发展历程 | 时间线 | 每个阶段“为什么被取代” | — |
| 1.3 NLP 任务 | 任务清单 | 任务的形式化定义、评价方式 | 序列标注、生成任务 |
| 1.4.1 词向量 | VSM、TF-IDF | TF-IDF 的推导与 BM25、余弦相似度 | 向量空间、余弦 |
| 1.4.2 语言模型 | N-gram | 链式法则、MLE、平滑、困惑度 | 条件概率、交叉熵 |
| 1.4.3 Word2Vec | CBOW/Skip-Gram | 目标函数、梯度、负采样、PMI | 极大似然、logistic |
| 1.4.4 ELMo | 动态词向量 | 静态 vs 动态、ELMo 的加权公式 | 双向 LSTM |

一个更直观的脉络是：

```mermaid
graph LR
    A[规则/符号主义] --> B[统计学习]
    B --> C[神经语言模型]
    C --> D[预训练语言模型]
    D --> E[大语言模型]
    A1[词典、语法规则] --> A
    B1[N-gram、HMM、CRF、SVM] --> B
    C1[Word2Vec、RNN/LSTM] --> C
    D1[ELMo、BERT、GPT] --> D
    E1[Transformer + 海量数据] --> E
```

---

## 1. 背景补充：NLP 从哪里来，为什么难

### 1.1 三种研究范式

NLP 的历史不是一条直线，而是三种范式的反复拉锯。

**（1）符号主义 / 理性主义（1950s–1980s）**

- 代表人物：Noam Chomsky、John McCarthy 等。
- 核心假设：语言能力是规则系统，只要能写出足够完整的语法和语义规则，机器就能理解语言。
- 典型工作：生成语法、逻辑主义语义学、专家系统。
- 优点：可解释、样本效率高（不需要大数据）。
- 缺点：规则写不完；语言的歧义、例外、口语现象太多；规则之间会冲突。

**（2）经验主义 / 统计方法（1980s–2010s）**

- 代表人物：Fred Jelinek、IBM Watson 团队等。
- 核心假设：不要手写规则，从数据中估计概率分布。
- 典型工作：IBM 机器翻译模型、N-gram 语言模型、HMM、CRF、最大熵、SVM。
- 优点：能利用数据，鲁棒性更好，概率框架统一。
- 缺点：依赖人工特征工程；数据稀疏；难以建模长距离依赖。

**（3）连接主义 / 表示学习（2010s 至今）**

- 代表人物：Yoshua Bengio、Geoffrey Hinton、Yann LeCun 等。
- 核心假设：把词、句、文档映射到稠密向量，让神经网络端到端地学习表示和任务。
- 典型工作：NNLM、Word2Vec、Seq2Seq、Attention、Transformer、BERT、GPT。
- 优点：自动学习特征；可迁移；规模越大效果越好。
- 缺点：数据与算力需求大；可解释性差；仍然会继承数据中的偏差。

> **一句话总结**：符号主义擅长“精确但脆弱”，统计方法擅长“鲁棒但依赖特征”，表示学习擅长“端到端但吃数据”。今天的 LLM 是三者某种程度的合流：大规模数据（经验主义）+ 神经网络（连接主义）+ 提示词/工具调用中的结构化规则（符号主义）。

### 1.2 关键历史节点

| 时间 | 事件 | 意义 |
| --- | --- | --- |
| 1949 | Weaver 提出机器翻译备忘录 | 把翻译视为解码问题 |
| 1950 | Turing 提出图灵测试 | 用对话判断机器智能 |
| 1954 | Georgetown 实验 | 规则式机器翻译的早期演示 |
| 1957 | Chomsky《Syntactic Structures》 | 生成语法，影响深远 |
| 1966 | ALPAC 报告 | 机器翻译进入低谷 |
| 1966 | ELIZA | 最早的聊天机器人之一 |
| 1970s | SHRDLU | 限定领域的自然语言理解 |
| 1980s | IBM 统计机器翻译 | 统计方法崛起 |
| 1990s | HMM、最大熵、SVM | 统计 NLP 的黄金期 |
| 2003 | Bengio 等提出 NNLM | 神经语言模型的开端 |
| 2013 | Word2Vec | 词向量普及 |
| 2014 | Seq2Seq + Attention | 神经机器翻译突破 |
| 2015 | ResNet | 残差连接影响 Transformer |
| 2017 | Transformer | 注意力成为核心架构 |
| 2018 | ELMo、BERT、GPT | 预训练语言模型时代 |
| 2020 | GPT-3 | 少样本/上下文学习 |
| 2022 | ChatGPT | 对齐后的对话模型 |
| 2023 至今 | GPT-4、LLaMA、DeepSeek 等 | 开源与闭源共同推进 |

### 1.3 语言为什么难处理

NLP 的困难可以归纳为五类：

1. **歧义（ambiguity）**
   - 词义歧义：`bank` 可以是“银行”，也可以是“河岸”。
   - 句法歧义：`咬死了猎人的狗` 可以理解为“狗咬死了猎人”，也可以理解为“（某人）咬死了猎人的狗”。
   - 指代歧义：`小明告诉小王他迟到了` 中的“他”指谁？
   - 语用歧义：`你能把窗户打开吗？` 表面是问能力，实际是请求。

2. **组合性（compositionality）**
   - 句子的意思由词义和结构共同决定，不是词的简单相加。
   - `not bad` 不等于 `not` + `bad`。

3. **长尾与稀疏（long tail / sparsity）**
   - 语言服从 Zipf 定律：少数词高频，绝大多数词低频。
   - 这直接导致 N-gram 的参数空间爆炸和数据稀疏。

4. **上下文依赖（context dependence）**
   - 同一个词在不同上下文中的含义不同。
   - 这正是 ELMo、BERT 等动态词向量要解决的问题。

5. **世界知识与推理（world knowledge / reasoning）**
   - `杯子放在桌子上，我推了桌子，杯子会怎样？`
   - 理解这句话需要物理常识，而不仅是语言知识。

### 1.4 分布式假设：词向量的哲学基础

Word2Vec、GloVe、BERT 的底层假设都可以追溯到 **分布式假设（distributional hypothesis）**：

> **Firth (1957)**：*You shall know a word by the company it keeps.*
>
> **Harris (1954)**：上下文相似的词，其意义也相似。

形式化地说，如果两个词 $w_i,w_j$ 的上下文分布 $P(c\mid w_i)$ 和 $P(c\mid w_j)$ 很接近，那么它们的语义向量也应该很接近。这个假设把“语义”转化成了“可统计的上下文分布”，是分布式表示的理论起点。

---

## 2. 数学预备：后面反复用到的工具

这一节不是“数学课”，而是把第一章和后续章节会反复出现的符号、公式集中交代清楚。已经熟悉的读者可以快速跳过。

### 2.1 概率论基础

**随机变量与分布。** 离散随机变量 $X$ 取值 $x$ 的概率记为 $P(X=x)$，简写 $p(x)$。满足

$$
p(x)\ge 0,\qquad \sum_x p(x)=1.
$$

连续情形把求和换成积分，把概率质量函数换成概率密度函数。

**联合、边缘、条件概率。**

$$
p(x,y)=p(x\mid y)p(y)=p(y\mid x)p(x),
$$

$$
p(x)=\sum_y p(x,y),\qquad
p(x\mid y)=\frac{p(x,y)}{p(y)}\quad(p(y)>0).
$$

**贝叶斯公式。**

$$
p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)}
=\frac{p(x\mid y)p(y)}{\sum_{y'}p(x\mid y')p(y')}.
$$

**链式法则。** 对任意序列 $x_1,\dots,x_T$：

$$
p(x_1,x_2,\dots,x_T)
=p(x_1)\prod_{t=2}^{T}p(x_t\mid x_1,\dots,x_{t-1}).
$$

这条公式是语言模型的基石：**句子的概率 = 每个词在给定前文时的条件概率之积**。

**独立性。** 若 $p(x,y)=p(x)p(y)$，称 $X,Y$ 独立；等价地 $p(x\mid y)=p(x)$。

**期望与方差。**

$$
\mathbb E[X]=\sum_x x\,p(x),\qquad
\operatorname{Var}(X)=\mathbb E[(X-\mathbb E X)^2]=\mathbb E[X^2]-(\mathbb E X)^2.
$$

对独立随机变量，方差可加：

$$
\operatorname{Var}\Big(\sum_i X_i\Big)=\sum_i\operatorname{Var}(X_i).
$$

> 这条性质在第二章推导“为什么除以 $\sqrt{d_k}$”时会直接用到。

### 2.2 极大似然估计（MLE）

给定独立同分布的数据 $\mathcal D=\{x_1,\dots,x_N\}$ 和参数化模型 $p_\theta(x)$，对数似然为

$$
\ell(\theta)=\sum_{i=1}^{N}\log p_\theta(x_i).
$$

极大似然估计就是

$$
\hat\theta_{\mathrm{MLE}}=\arg\max_\theta \ell(\theta).
$$

**例：分类分布的 MLE。** 设 $x\in\{1,\dots,V\}$，$p_\theta(x=w)=\theta_w$，且 $\sum_w\theta_w=1$。用拉格朗日乘子：

$$
\mathcal L=\sum_{w=1}^{V} n_w\log\theta_w+\lambda\Big(1-\sum_{w=1}^{V}\theta_w\Big),
$$

其中 $n_w$ 是 $w$ 出现的次数。求导：

$$
\frac{\partial\mathcal L}{\partial\theta_w}=\frac{n_w}{\theta_w}-\lambda=0
\;\Longrightarrow\;\theta_w=\frac{n_w}{\lambda}.
$$

代入约束 $\sum_w\theta_w=1$ 得 $\lambda=N$，于是

$$
\boxed{\hat\theta_w=\frac{n_w}{N}}.
$$

**直觉**：MLE 在分类分布下就是“数频数”。N-gram 的最大似然估计本质上也是这个结论。

### 2.3 信息论：熵、交叉熵、KL 散度、困惑度

**熵（entropy）** 衡量一个分布的不确定性：

$$
H(X)=-\sum_x p(x)\log p(x).
$$

- 底数为 2 时单位是 bit，底数为 $e$ 时单位是 nat。
- 均匀分布 $p(x)=1/V$ 的熵最大：$H=\log V$。
- 确定性分布（某个 $p(x)=1$）的熵为 0。

**联合熵与条件熵。**

$$
H(X,Y)=-\sum_{x,y}p(x,y)\log p(x,y),
$$

$$
H(X\mid Y)=H(X,Y)-H(Y).
$$

**互信息（mutual information）** 衡量两个变量共享的信息量：

$$
I(X;Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X).
$$

对称形式：

$$
I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.
$$

**KL 散度（相对熵）** 衡量两个分布的差异：

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_x p(x)\log\frac{p(x)}{q(x)}.
$$

它满足 $D_{\mathrm{KL}}(p\Vert q)\ge 0$，且当且仅当 $p=q$ 时为 0；但它**不对称**，所以不是距离。

> **证明 $D_{\mathrm{KL}}\ge 0$（Jensen 不等式）**：
>
> $$
> -D_{\mathrm{KL}}(p\Vert q)=\sum_x p(x)\log\frac{q(x)}{p(x)}
> \le \log\sum_x p(x)\frac{q(x)}{p(x)}
> =\log\sum_x q(x)=\log 1=0.
> $$
>
> 这里用了 $\log$ 的凹性（Jensen 不等式）。

**交叉熵（cross-entropy）**：

$$
H(p,q)=-\sum_x p(x)\log q(x).
$$

三者关系：

$$
\boxed{H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)}.
$$

当真实分布 $p$ 固定时，最小化交叉熵等价于最小化 KL 散度，也就是让模型分布 $q$ 逼近真实分布 $p$。这就是为什么分类任务和语言模型都用交叉熵损失。

**困惑度（perplexity, PPL）。** 对长度为 $N$ 的测试序列，

$$
\mathrm{PPL}=\exp\Big(-\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(w_i\mid w_{<i})\Big)
=\exp\big(H(p,q)\big).
$$

- 如果模型对每个词都给出 $1/V$ 的均匀概率，则 $\mathrm{PPL}=V$。
- PPL 可以理解为“模型平均在多少个词之间犹豫”。
- PPL 越低通常越好，但**只有在同一个词表和同一套分词下才可比**。

### 2.4 线性代数：向量、矩阵、SVD

**内积与余弦相似度。**

$$
\langle u,v\rangle=u^\top v=\sum_i u_iv_i,
\qquad
\cos(u,v)=\frac{u^\top v}{\Vert u\Vert\,\Vert v\Vert}.
$$

余弦相似度只关心方向，不关心长度，适合比较文本向量的“主题相似性”。

**矩阵乘法 shapes。** 若 $A\in\mathbb R^{m\times n}$，$B\in\mathbb R^{n\times p}$，则 $AB\in\mathbb R^{m\times p}$，第 $(i,j)$ 个元素是 $A$ 的第 $i$ 行与 $B$ 的第 $j$ 列的内积。第二章的注意力计算会反复用到这个形状规则。

**奇异值分解（SVD）。** 对任意实矩阵 $X\in\mathbb R^{m\times n}$，存在

$$
X=U\Sigma V^\top,
$$

其中 $U\in\mathbb R^{m\times m}$、$V\in\mathbb R^{n\times n}$ 是正交矩阵，$\Sigma\in\mathbb R^{m\times n}$ 是对角矩阵，对角元 $\sigma_1\ge\sigma_2\ge\cdots\ge0$ 称为奇异值。

**Eckart–Young 定理。** 截断 SVD

$$
X_k=\sum_{i=1}^{k}\sigma_i u_i v_i^\top
$$

是 rank-$k$ 矩阵中在 Frobenius 范数下对 $X$ 的最优逼近：

$$
\Vert X-X_k\Vert_F^2=\sum_{i=k+1}^{\min(m,n)}\sigma_i^2.
$$

这条定理是 LSA（潜在语义分析）和“共现矩阵 + SVD = 词向量”的理论依据。

### 2.5 优化与反向传播

**梯度下降。**

$$
\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t),
$$

其中 $\eta$ 是学习率。

**随机梯度下降（SGD）。** 每次用一个小批量（mini-batch）估计梯度：

$$
g_t=\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}\nabla_\theta \ell_i(\theta_t).
$$

**反向传播**就是链式法则在计算图上的高效实现。对一个标量损失 $L$ 和中间变量 $z=f(x)$：

$$
\frac{\partial L}{\partial x}
=\frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial x}.
$$

矩阵情形下，若 $z=Wx$，则

$$
\frac{\partial L}{\partial x}=W^\top\frac{\partial L}{\partial z},
\qquad
\frac{\partial L}{\partial W}=\frac{\partial L}{\partial z}x^\top.
$$

> 记住这两个公式，第二章手推注意力和 LayerNorm 的梯度时够用了。

---

## 3. 语言模型：从 N-gram 到神经语言模型

### 3.1 语言模型的定义

语言模型（Language Model, LM）的目标是给一个词序列 $w_{1:T}=(w_1,\dots,w_T)$ 分配一个概率 $P(w_{1:T})$。有了它，就可以：

- 计算某个句子出现的可能性；
- 给定前文，预测下一个词 $P(w_t\mid w_{<t})$；
- 用于机器翻译、语音识别、拼写纠错、文本生成等。

由链式法则：

$$
P(w_{1:T})=\prod_{t=1}^{T}P(w_t\mid w_{<t}),
\qquad w_{<t}=(w_1,\dots,w_{t-1}).
$$

所以语言模型的核心就是建模条件分布 $P(w_t\mid w_{<t})$。不同的语言模型，区别只在于**如何参数化这个条件分布**。

### 3.2 N-gram 与马尔可夫假设

直接建模 $P(w_t\mid w_1,\dots,w_{t-1})$ 的参数空间太大：前文长度不固定，历史组合爆炸。N-gram 引入 **$(n-1)$ 阶马尔可夫假设**：

$$
P(w_t\mid w_{<t})\approx P(w_t\mid w_{t-n+1},\dots,w_{t-1}).
$$

也就是说，只依赖最近的 $n-1$ 个词。于是

$$
P(w_{1:T})\approx\prod_{t=1}^{T}P(w_t\mid w_{t-n+1:t-1}).
$$

- $n=1$：unigram，$P(w_t)$，词与词独立；
- $n=2$：bigram，$P(w_t\mid w_{t-1})$；
- $n=3$：trigram，$P(w_t\mid w_{t-2},w_{t-1})$；
- 以此类推。

**例子**：对句子 `The quick brown fox`，trigram 模型计算

$$
P(\text{The})P(\text{quick}\mid\text{The})P(\text{brown}\mid\text{The,quick})P(\text{fox}\mid\text{quick,brown}).
$$

### 3.3 最大似然估计与参数爆炸

N-gram 的条件概率用计数估计：

$$
\hat P_{\mathrm{MLE}}(w_t\mid h)=\frac{c(h,w_t)}{c(h)},
$$

其中 $h=w_{t-n+1:t-1}$ 是历史，$c(\cdot)$ 是语料中的出现次数。这正符合 2.2 节分类分布 MLE 的结论。

**参数空间有多大？** 对 $n$-gram，历史 $h$ 有大约 $V^{n-1}$ 种可能，每种历史需要一个长度为 $V$ 的条件分布，所以参数量约为

$$
(V-1)V^{n-1}\approx V^{n}.
$$

取 $V=50000$：

| $n$ | 近似参数量 | 直观感受 |
| --- | --- | --- |
| 1 | $5\times10^4$ | 一个词频表 |
| 2 | $2.5\times10^9$ | 几十亿 |
| 3 | $1.25\times10^{14}$ | 百万亿 |
| 5 | $3.1\times10^{23}$ | 天文数字 |

而且绝大多数 $n$-gram 在语料中根本没出现过，MLE 会给它们概率 0。这就是**数据稀疏（data sparsity）**。

### 3.4 平滑：给没见过的组合一点概率

平滑（smoothing）的核心思想是：从高频事件那里“借”一点概率给未登录事件。

**加一平滑（Laplace / add-one）。**

$$
P_{\mathrm{add1}}(w_t\mid h)=\frac{c(h,w_t)+1}{c(h)+V}.
$$

**加 $k$ 平滑（Lidstone）。**

$$
P_{\mathrm{add}k}(w_t\mid h)=\frac{c(h,w_t)+k}{c(h)+kV}.
$$

**绝对折扣（absolute discounting）。** 把每个非零计数减去一个常数 $D$（通常 $0.5\le D\le1$），把省下的概率分给未登录词：

$$
P_{\mathrm{abs}}(w\mid h)=\frac{\max(c(h,w)-D,0)}{c(h)}
+\lambda(h)P_{\mathrm{backoff}}(w).
$$

**插值（interpolation）。** 把不同阶的模型加权混合：

$$
P_{\mathrm{interp}}(w_t\mid w_{t-2},w_{t-1})
=\lambda_3P_{\mathrm{ML}}(w_t\mid w_{t-2},w_{t-1})
+\lambda_2P_{\mathrm{ML}}(w_t\mid w_{t-1})
+\lambda_1P_{\mathrm{ML}}(w_t),
$$

其中 $\lambda_i\ge0$，$\sum_i\lambda_i=1$。$\lambda_i$ 可以在验证集上用 EM 或网格搜索学习。

**回退（backoff）。** 如果高阶 $n$-gram 没出现过，就退到低阶：

$$
P_{\mathrm{bo}}(w_t\mid h)=
\begin{cases}
P_{\mathrm{ML}}(w_t\mid h), & c(h,w_t)>0,\\
\alpha(h)P_{\mathrm{bo}}(w_t\mid h'), & c(h,w_t)=0,
\end{cases}
$$

其中 $h'$ 是去掉最早一个词的历史，$\alpha(h)$ 是归一化因子。

**Kneser–Ney 平滑。** 这是 N-gram 时代最强的平滑方法之一。它的关键洞察是：一个词作为“新上下文”出现的能力，比它本身的频次更重要。对 bigram：

$$
P_{\mathrm{KN}}(w_t\mid w_{t-1})
=\frac{\max(c(w_{t-1},w_t)-D,0)}{c(w_{t-1})}
+\lambda(w_{t-1})P_{\mathrm{KN}}(w_t),
$$

其中

$$
\lambda(w_{t-1})=\frac{D}{c(w_{t-1})}N_{1+}(w_{t-1},\cdot),
$$

$$
P_{\mathrm{KN}}(w)=\frac{N_{1+}(\cdot,w)}{\sum_{w'}N_{1+}(\cdot,w')}.
$$

这里 $N_{1+}(\cdot,w)$ 是“前面至少出现过一种不同词、且后面是 $w$”的**延续计数（continuation count）**，而不是 $w$ 的原始频次。

> **直觉**：`San Francisco` 很常见，但 `Francisco` 几乎只跟在 `San` 后面，所以它作为“独立词”的分布应该很低。Kneser–Ney 用延续计数来刻画这一点。

### 3.5 困惑度：语言模型的“考试分数”

给定测试集 $w_{1:T}$，模型的对数似然为

$$
\ell=\sum_{t=1}^{T}\log P(w_t\mid w_{<t}).
$$

平均负对数似然（交叉熵，单位 nat）为

$$
H=-\frac{1}{T}\ell.
$$

困惑度定义为

$$
\mathrm{PPL}=\exp(H)=\exp\Big(-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t\mid w_{<t})\Big).
$$

**例子**：

- 若模型对每个词都给出 $1/10000$ 的概率，则 $H=\log 10000$，$\mathrm{PPL}=10000$。
- 若平均每个词的概率是 $0.001$，则 $H\approx6.9$ nat，$\mathrm{PPL}\approx1000$。

**性质与陷阱**：

1. PPL 可以理解为“模型在每一步平均在多少个候选词之间犹豫”。
2. PPL 与词表大小强相关，**不同分词/词表的 PPL 不可直接比较**。
3. PPL 只衡量“对真实文本的拟合”，不衡量生成质量、事实性、安全性。
4. 在字符级模型上 PPL 通常更低，但这不代表模型更好。

### 3.6 N-gram 的局限

1. **参数爆炸**：$V^n$ 增长，无法承受。
2. **数据稀疏**：大量 $n$-gram 未出现，平滑只能缓解。
3. **长距离依赖**：只看最近 $n-1$ 个词，无法建模段落级、篇章级关系。
4. **没有泛化**：`猫在沙发上` 和 `狗在沙发上` 在 N-gram 眼中是完全不同的上下文，无法共享统计强度。
5. **无法表示语义相似性**：词与词之间是离散符号，没有“距离”。

### 3.7 神经语言模型：NNLM

Bengio 等人在 2003 年提出的 **NNLM（Neural Network Language Model）** 是 Word2Vec 的直接前身。它的结构是：

1. 把前 $n-1$ 个词映射为稠密词向量：

$$
x=[e(w_{t-n+1});\dots;e(w_{t-1})]\in\mathbb R^{(n-1)d}.
$$

2. 通过一个隐藏层：

$$
h=\tanh(d+Hx),
$$

其中 $H\in\mathbb R^{h\times(n-1)d}$，$d$ 是偏置。

3. 输出层：

$$
y=b+Wx+Uh,
$$

其中 $U\in\mathbb R^{V\times h}$，$W\in\mathbb R^{V\times(n-1)d}$ 是可选的车线连接（direct connection），$b\in\mathbb R^V$。

4. 归一化：

$$
P(w_t=w\mid h)=\frac{\exp(y_w)}{\sum_{w'=1}^{V}\exp(y_{w'})}.
$$

**为什么它重要？**

- 词向量是**可学习的稠密表示**，相似词可以共享统计强度；
- 参数不再随 $n$ 指数爆炸，而是由 $d,h$ 控制；
- 它把“语言模型”从计数问题变成了**表示学习 + 函数逼近**问题；
- 训练目标仍是交叉熵/负对数似然，和今天的 LLM 一脉相承。

**代价**：输出层的 softmax 需要遍历整个词表，计算量 $O(V)$。这正是 Word2Vec 的负采样和层次 softmax 要解决的问题。

---

## 4. 文本表示 I：离散表示

### 4.1 One-hot 与词袋模型

**One-hot**：设词表大小为 $V$，第 $i$ 个词的表示为

$$
e_i=(0,\dots,0,1,0,\dots,0)\in\{0,1\}^V,
$$

只有第 $i$ 位为 1。缺点是维度高、稀疏、任意两个不同词的余弦相似度都是 0，无法表达语义相似性。

**词袋模型（Bag of Words, BoW）**：把文档表示为词频向量

$$
x_d=(c(w_1,d),c(w_2,d),\dots,c(w_V,d)),
$$

其中 $c(w,d)$ 是词 $w$ 在文档 $d$ 中的出现次数。BoW 忽略了词序，只保留“出现了哪些词、各多少次”。

**二元词袋（bigram BoW）** 可以把相邻词对也作为特征，部分恢复词序信息，但维度会进一步膨胀。

### 4.2 TF-IDF：让“有区分度的词”权重更大

BoW 的一个问题是：`的`、`是`、`the` 这类高频词几乎出现在所有文档里，区分度很低；而 `Transformer`、`光合作用` 这类词虽然频率低，却能很好地标识文档主题。

**词频（Term Frequency, TF）** 衡量词在文档中的重要性。常见变体：

$$
\mathrm{tf}(t,d)=c(t,d),
$$

$$
\mathrm{tf}(t,d)=1+\log c(t,d),
$$

$$
\mathrm{tf}(t,d)=\frac{c(t,d)}{\sum_{t'}c(t',d)}.
$$

**逆文档频率（Inverse Document Frequency, IDF）** 衡量词在整个语料中的稀有程度：

$$
\mathrm{idf}(t)=\log\frac{N}{\mathrm{df}(t)},
$$

其中 $N$ 是文档总数，$\mathrm{df}(t)$ 是包含词 $t$ 的文档数。实际实现常用平滑版本：

$$
\mathrm{idf}(t)=\log\frac{1+N}{1+\mathrm{df}(t)}+1.
$$

**TF-IDF 权重**：

$$
w(t,d)=\mathrm{tf}(t,d)\cdot\mathrm{idf}(t).
$$

**直觉**：

- 一个词在文档中出现越多，越重要（TF 大）；
- 一个词在越多文档中出现，越不具区分度（IDF 小）；
- 两者相乘，自动压制停用词、突出主题词。

**概率视角**：$\mathrm{idf}(t)=-\log\frac{\mathrm{df}(t)}{N}$ 可以看作“词 $t$ 出现的自信息”。TF-IDF 近似于“词频 × 自信息”，即**在文档内频繁、在语料中罕见**的词获得高权重。

### 4.3 余弦相似度

把文档表示为 TF-IDF 向量 $d_i,d_j\in\mathbb R^V$，相似度为

$$
\cos(d_i,d_j)=\frac{d_i^\top d_j}{\Vert d_i\Vert_2\Vert d_j\Vert_2}
=\frac{\sum_{t}w(t,d_i)w(t,d_j)}
{\sqrt{\sum_t w(t,d_i)^2}\sqrt{\sum_t w(t,d_j)^2}}.
$$

余弦相似度的取值范围是 $[-1,1]$（TF-IDF 非负时为 $[0,1]$）。它只关心向量的方向，对文档长度不敏感。

**例子**：设两个文档的 TF-IDF 向量为

$$
d_1=(0.8,0.2,0),\qquad d_2=(0.7,0.1,0.2).
$$

则

$$
\cos(d_1,d_2)=\frac{0.8\times0.7+0.2\times0.1+0}{\sqrt{0.68}\sqrt{0.54}}
\approx\frac{0.58}{0.606}\approx0.957.
$$

### 4.4 BM25：检索中的经典改进

BM25 是 TF-IDF 的概率化改进，至今仍是搜索引擎的强基线。对查询 $q$ 和文档 $d$：

$$
\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\big(1-b+b\frac{|d|}{\mathrm{avgdl}}\big)},
$$

其中 $f(t,d)$ 是词频，$|d|$ 是文档长度，$\mathrm{avgdl}$ 是平均文档长度，$k_1$ 控制词频饱和，$b$ 控制长度归一化。常用 $\mathrm{IDF}(t)=\log\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}$。

**与 TF-IDF 的区别**：

- TF 饱和：词频从 1 增到 2 影响很大，从 100 增到 101 几乎没影响；
- 长度归一化：长文档不会仅仅因为词多而占便宜；
- 有概率论解释（ Robertson–Spärck Jones 模型）。

### 4.5 LSA：用 SVD 挖掘潜在语义

**潜在语义分析（Latent Semantic Analysis, LSA）** 也叫 LSI。它把词-文档矩阵 $X\in\mathbb R^{V\times N}$ 做截断 SVD：

$$
X\approx X_k=U_k\Sigma_kV_k^\top,
$$

其中 $U_k\in\mathbb R^{V\times k}$，$\Sigma_k\in\mathbb R^{k\times k}$，$V_k\in\mathbb R^{N\times k}$。

- 词向量可以取 $U_k\Sigma_k^{1/2}$ 的行；
- 文档向量可以取 $V_k\Sigma_k^{1/2}$ 的行；
- 在 $k$ 维潜在空间中计算余弦相似度，可以捕捉“同义但不同词”的关系。

**为什么有效？** 截断 SVD 把原始稀疏矩阵投影到低维子空间，噪声和小方差方向被丢弃，留下主要的语义共现模式。Eckart–Young 定理保证这是 Frobenius 范数下的最优 rank-$k$ 逼近。

**局限**：

- 仍然是线性模型，无法捕捉复杂的非线性语义；
- SVD 计算成本高，且新文档需要重新投影；
- 潜在维度难以解释。

### 4.6 离散表示的共同局限

1. **稀疏高维**：$V$ 可能是几十万，向量绝大多数元素为 0。
2. **词序丢失**：BoW/TF-IDF 把文档看成词的无序集合。
3. **无语义泛化**：`猫` 和 `狗` 的 one-hot 向量正交，模型无法知道它们都是宠物。
4. **上下文无关**：同一个词在任何句子中都是同一个向量。

这些局限直接催生了下一节的分布式表示。

---

## 5. 文本表示 II：分布式表示与词向量

### 5.1 共现矩阵：把“上下文”变成统计量

分布式假设说：词义由上下文决定。最直接的做法是构造**词-上下文共现矩阵** $M\in\mathbb R^{V\times C}$，其中 $M_{ij}$ 是词 $w_i$ 与上下文 $c_j$ 在某个窗口内共现的次数。

- 上下文可以是周围的词、词性、依存关系等；
- 窗口大小通常取 2–10；
- 可以按距离加权，例如距离 $d$ 的权重为 $1/d$。

共现矩阵仍然很大且稀疏，但它的每一行已经包含了“这个词和哪些词一起出现”的信息。

### 5.2 PMI 与 PPMI

直接用共现次数会被高频词主导。我们希望衡量“共现得比随机更频繁多少”，这就是**点互信息（Pointwise Mutual Information, PMI）**：

$$
\mathrm{PMI}(w,c)=\log\frac{P(w,c)}{P(w)P(c)}.
$$

- 若 $w,c$ 独立，$P(w,c)=P(w)P(c)$，PMI $=0$；
- 若共现频繁，PMI $>0$；
- 若共现少于随机，PMI $<0$。

用计数估计：

$$
\mathrm{PMI}(w,c)=\log\frac{\#(w,c)\cdot|D|}{\#(w)\#(c)},
$$

其中 $|D|$ 是总词数（或总窗口数）。

**PPMI（Positive PMI）** 把负值截断为 0：

$$
\mathrm{PPMI}(w,c)=\max(\mathrm{PMI}(w,c),0).
$$

负 PMI 在有限语料中噪声很大，截断后通常效果更好。

**上下文分布平滑（context distribution smoothing）**：把上下文概率替换为 $P_\alpha(c)\propto\#(c)^\alpha$，常取 $\alpha=0.75$，可以进一步稳定 PMI。

### 5.3 共现矩阵 + SVD = 词向量

对 PPMI 矩阵 $M$ 做截断 SVD：

$$
M\approx U_k\Sigma_kV_k^\top.
$$

取

$$
W=U_k\Sigma_k^{p},\qquad C=V_k\Sigma_k^{1-p},
$$

$p=0.5$ 时两边对称。$W$ 的每一行就是词向量。

**与 Word2Vec 的联系（Levy & Goldberg, 2014）**：Skip-Gram with Negative Sampling（SGNS）实际上隐式地分解了一个**平移后的 PMI 矩阵**：

$$
v_w^\top u_c\approx \mathrm{PMI}(w,c)-\log k,
$$

其中 $k$ 是负样本数量。也就是说，Word2Vec 并不是什么“魔法”，它和“PPMI + SVD”在数学上有很深的联系；差别在于 SGNS 用随机梯度优化，能更好地处理大规模稀疏数据，且对高频词有下采样等工程技巧。

### 5.4 Word2Vec：Skip-Gram 的目标函数

给定语料 $w_1,\dots,w_T$，Skip-Gram 用中心词 $w_t$ 预测窗口内的上下文词 $w_{t+j}$，$j\in[-m,m]\setminus\{0\}$。目标函数是

$$
\mathcal L=\frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-m\le j\le m\\ j\ne0}}
\log P(w_{t+j}\mid w_t).
$$

用两个词向量：中心词向量 $u_c$（input vector）和上下文词向量 $v_o$（output vector）。条件概率用 softmax：

$$
P(o\mid c)=\frac{\exp(v_o^\top u_c)}{\sum_{w=1}^{V}\exp(v_w^\top u_c)}.
$$

**为什么是点积？** 点积衡量两个向量的相似度；训练目标让“真实上下文词”的 $v_o^\top u_c$ 变大，让其他词的变小。最终，语义相似的词会有相似的中心词向量，因为它们在相似上下文中出现。

> **注意**：这里的“变大/变小”是**相对排序**，不是“正样本必须 >0、负样本必须 <0”。全 softmax 的梯度只把正样本的 logit 往上推、负样本往下推；最终符号取决于共现统计、词频和向量范数。把“相似 ⇔ 点积 >0”当成定义，是常见的过度简化；详见[公式慢讲 §3.2](./第一章%20公式慢讲：把数学补回来再推一遍.md#32-点积衡量相似度)的“常见误解”。

**全 softmax 的梯度。** 对单个样本 $(c,o)$，损失

$$
L=-\log P(o\mid c).
$$

令 $s_j=v_j^\top u_c$，$p_j=P(j\mid c)$。则

$$
\frac{\partial L}{\partial s_j}=p_j-\mathbf{1}[j=o],
$$

$$
\frac{\partial L}{\partial v_j}=(p_j-\mathbf{1}[j=o])u_c,
$$

$$
\frac{\partial L}{\partial u_c}
=\sum_{j=1}^{V}p_jv_j-v_o
=\mathbb E_{j\sim P(\cdot\mid c)}[v_j]-v_o.
$$

**直觉**：梯度是“模型期望的上下文向量”减去“真实上下文向量”。训练就是把期望拉向真实值。

**计算瓶颈**：分母要对整个词表求和，每个词 $O(V)$。当 $V=10^5$ 甚至 $10^6$ 时，这不可接受。于是有了两种近似：负采样和层次 softmax。

### 5.5 负采样（Negative Sampling）

负采样把“多分类”转化为“二分类”：真实上下文是正样本，随机抽取的 $K$ 个词是负样本。

对每个正样本 $(c,o)$，目标变为

$$
L=-\log\sigma(v_o^\top u_c)
-\sum_{k=1}^{K}\log\sigma(-v_{w_k}^\top u_c),
$$

其中 $\sigma(x)=\frac{1}{1+e^{-x}}$，$w_k\sim P_n(w)$ 是负样本。

**负样本分布**：$P_n(w)\propto U(w)^{3/4}$，其中 $U(w)$ 是词的 unigram 频率。指数 $3/4$ 的作用是**压低高频词、提升低频词**的被采样概率，避免负样本全是 `the`、`的` 这类词。

**梯度。** 利用 $\sigma'(x)=\sigma(x)(1-\sigma(x))$：

$$
\frac{\partial L}{\partial u_c}
=\big(\sigma(v_o^\top u_c)-1\big)v_o
+\sum_{k=1}^{K}\sigma(v_{w_k}^\top u_c)v_{w_k}.
$$

**为什么有效？**

- 计算量从 $O(V)$ 降到 $O(K)$，$K$ 通常取 5–20；
- 它近似了 noise contrastive estimation（NCE）；
- 负样本提供了“不要把这些词当成上下文”的监督信号；
- 当 $K$ 很大时，其梯度趋近于全 softmax 的梯度。

### 5.6 层次 Softmax（Hierarchical Softmax）

层次 softmax 用一棵二叉树（通常是 Huffman 树）组织词表。每个词对应一条从根到叶的路径，路径上的每个节点做一个二分类：

$$
P(w\mid u_c)=\prod_{j=1}^{L(w)-1}
\sigma\big(\mathbf{1}[\text{left}] \cdot v_{n_j}^\top u_c\big),
$$

其中 $L(w)$ 是路径长度，$n_j$ 是路径上的节点。

- 计算复杂度从 $O(V)$ 降到 $O(\log V)$；
- Huffman 树让高频词路径更短，进一步加速；
- 但实现比负采样复杂，且对低频词更友好。

### 5.7 CBOW：用上下文预测中心词

CBOW（Continuous Bag of Words）与 Skip-Gram 方向相反：给定窗口内的上下文词，预测中心词。

$$
P(w_t\mid w_{t-m:t+m})
=\mathrm{softmax}\Big(v_{w_t}^\top\frac{1}{2m}\sum_{\substack{-m\le j\le m\\j\ne0}}u_{w_{t+j}}\Big).
$$

- 对上下文向量取平均（或求和），再预测中心词；
- 训练速度通常比 Skip-Gram 快；
- 对高频词效果好，小数据集上更稳；
- Skip-Gram 对低频词和语义细节更好，大语料上通常更优。

### 5.8 GloVe：全局共现的加权最小二乘

GloVe（Global Vectors）直接用全局共现矩阵，目标函数是

$$
J=\sum_{i,j=1}^{V}f(X_{ij})
\big(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij}\big)^2,
$$

其中 $X_{ij}$ 是词 $i$ 与上下文 $j$ 的共现次数，$f$ 是权重函数：

$$
f(x)=
\begin{cases}
(x/x_{\max})^{3/4}, & x<x_{\max},\\
1, & x\ge x_{\max}.
\end{cases}
$$

**直觉**：

- 希望 $w_i^\top\tilde w_j$ 拟合 $\log X_{ij}$；
- 高频共现更重要，但用 $f(x)$ 抑制极端高频；
- 低频共现信息少，权重也小；
- 与 PMI 的联系：$\log X_{ij}\approx \log P_{ij}+\log|D|$，而 $\mathrm{PMI}=\log P_{ij}-\log P_i-\log P_j$，所以 GloVe 本质上也在分解 PMI，只是多了偏置项。

### 5.9 词向量的性质、评价与偏差

**线性类比。** 词向量一个著名现象是：

$$
v_{\text{king}}-v_{\text{man}}+v_{\text{woman}}\approx v_{\text{queen}}.
$$

这说明向量空间中的某些方向编码了“性别”“时态”“国别”等语义关系。

**评价方式**：

- **内在评价（intrinsic）**：词相似度（与人工打分的 Spearman 相关）、类比任务准确率；
- **外在评价（extrinsic）**：把词向量作为特征，放到 NER、分类、翻译等下游任务中看效果。

**偏差（bias）。** 词向量会继承语料中的社会偏见。例如 `man` 与 `programmer`、`woman` 与 `homemaker` 的距离可能更近。Bolukbasi 等（2016）提出了去偏方法，但这是一个持续的研究问题。

### 5.10 从静态词向量到动态词向量：ELMo

Word2Vec/GloVe 的词向量是**静态**的：无论上下文是什么，`bank` 都是同一个向量。但 `bank` 在“河岸”和“银行”中的意思不同。

**ELMo（Embeddings from Language Models）** 用双向 LSTM 语言模型生成**上下文相关**的词向量：

1. 在大语料上预训练一个前向 LSTM 和一个后向 LSTM；
2. 对每个 token，取每一层的隐藏状态 $h_{k,j}^{LM}$（$j$ 是层号）；
3. 用可学习的权重把所有层加权求和：

$$
\mathrm{ELMo}_k=\gamma\sum_{j=0}^{L}s_j h_{k,j}^{LM},
$$

其中 $s_j$ 经过 softmax 归一化，$\gamma$ 是缩放因子；
4. 把 ELMo 向量作为额外特征拼接到下游任务的输入中。

**意义**：

- 首次把“预训练 + 微调”的思想大规模引入词表示；
- 同一个词在不同句子中可以得到不同向量；
- 证明了深层上下文表示的价值，为 BERT/GPT 铺路。

**局限**：

- LSTM 是串行的，训练慢；
- 前向和后向 LSTM 独立训练，不是真正的“双向联合”；
- 下游任务需要把 ELMo 作为特征拼接，微调不够彻底。

---

## 6. 子词与分词：从词表到 token

### 6.1 为什么需要子词

词级词表有三个问题：

1. **OOV（未登录词）**：测试时遇到训练集没见过的词，模型只能返回 `<UNK>`；
2. **词表爆炸**：自然语言的长尾极长，词表可能到几百万；
3. **形态变化**：`happy/happiness/unhappy` 在词级是三个完全不同的符号，无法共享词根信息。

字符级词表可以彻底避免 OOV，但序列会变得很长，且单个字符语义太弱。**子词（subword）** 是折中：常用词保持完整，罕见词拆成更小的片段。

### 6.2 BPE（Byte Pair Encoding）

BPE 最初是一种数据压缩算法，Sennrich 等（2016）把它引入 NMT。算法如下：

1. 把语料中的每个词拆成字符序列，并在词尾加上结束符（如 `</w>`）；
2. 统计所有相邻字符对的频次（按词频加权）；
3. 把频次最高的字符对合并成一个新的子词；
4. 重复步骤 2–3，直到词表达到目标大小。

**例子。** 语料（词: 频次）：

```text
low: 5, lower: 2, lowest: 1, newer: 1
```

初始词表：`l, o, w, e, r, s, t, n`。第一轮统计相邻对：

| 对 | 加权频次 |
| --- | --- |
| (l, o) | 5 + 2 + 1 = 8 |
| (o, w) | 8 |
| (w, e) | 2 + 1 + 1 = 4 |
| (e, r) | 2 + 1 = 3 |
| (e, s) | 1 |
| (s, t) | 1 |
| (n, e) | 1 |
| (e, w) | 1 |

合并频次最高的 `(l,o)` 为 `lo`。语料变为 `lo w, lo w e r, lo w e s t, n e w e r`。下一轮 `(lo,w)` 频次为 8，合并为 `low`。再下一轮 `(low,e)` 与 `(e,r)` 频次都为 3，按确定性规则选一个合并。最终 `low`、`lower`、`lowest` 会被拆成 `low`、`low e r`、`low e s t` 之类的子词。

**工程细节**：

- 实际实现会预分词（按空格/标点），再在词内做 BPE；
- 合并顺序（merge ranks）会被保存，推理时按同样顺序应用；
- 现代实现（如 GPT-2）在 **byte** 级别做 BPE，保证任何 Unicode 字符串都能编码，彻底消除 OOV；
- 词表大小是超参数，常见 32k–128k。

**BPE 的本质**：一种贪心的、基于频率的“压缩”过程。它不保证全局最优分词，但简单、可逆、效果好。

### 6.3 WordPiece

WordPiece 是 BERT 使用的子词算法。它与 BPE 很像，但合并准则不同：BPE 选**频次最高**的对，WordPiece 选**似然提升最大**的对。

对候选 pair $(a,b)$，WordPiece 的分数常写为

$$
\mathrm{score}(a,b)=\frac{f(a,b)}{f(a)f(b)},
$$

等价于 $\log f(a,b)-\log f(a)-\log f(b)$，即一种 PMI 形式的“共现超出随机”的度量。它更偏好“经常一起出现、但各自不一定最高频”的 pair。

BERT 的词表用 `##` 表示“非词首子词”，例如 `playing` 可能被切成 `play` + `##ing`。

### 6.4 Unigram 语言模型

Unigram 子词（Kudo, 2018）反过来：先有一个较大的候选词表，然后用概率模型删减。

假设一个词 $x$ 被切分为 $s_1,\dots,s_k$，其概率为

$$
P(x)=\prod_{i=1}^{k}P(s_i).
$$

所有可能切分的概率之和就是 $P(x)$。训练用 EM：

- **E 步**：给定当前子词概率，用前向-后向算法计算每种切分的后验概率，以及每个子词的期望出现次数；
- **M 步**：更新

$$
P(s)=\frac{\mathbb E[c(s)]}{\sum_{s'}\mathbb E[c(s')]};
$$

- **剪枝**：计算删除每个子词后训练似然的下降量，删掉影响最小的子词，直到词表达到目标大小。

**推理**（给定词表后找最优切分）用 Viterbi：

$$
\delta[i]=\max_{0\le j<i}\big(\delta[j]+\log P(x_{j:i})\big),
$$

其中 $x_{j:i}$ 是子串。时间复杂度 $O(n^2)$，$n$ 是词长。

### 6.5 SentencePiece

SentencePiece（Kudo & Richardson, 2018）是一个**语言无关**的分词工具：

- 直接把原始文本（Unicode）作为输入，不依赖预分词；
- 把空格编码为特殊符号 `▁`（U+2581），从而可逆地还原空格；
- 支持 BPE 和 Unigram 两种算法；
- 被 T5、LLaMA、Gemma 等模型广泛使用。

**优点**：

- 对中文、日文、泰文等没有空格的语言同样适用；
- 分词-去分词可逆；
- 不需要语言特定的分词器。

### 6.6 中文分词

中文没有天然的词边界，因此“分词”本身就是一个任务。

**主要方法**：

1. **基于词典**：正向/逆向最大匹配、双向最大匹配。简单快速，但依赖词典，难处理歧义和新词。
2. **基于统计/序列标注**：把分词视为给每个字打 `B/M/E/S` 标签，用 HMM、CRF、BiLSTM-CRF 等模型。
3. **基于子词**：直接在字符或字节上跑 BPE/Unigram，不追求语言学意义上的“词”。

**歧义例子**：

```text
研究 / 生命 / 起源      vs   研究生 / 命 / 起源
南京市 / 长江大桥        vs   南京 / 市长 / 江大桥
```

**评价**：词级精确率、召回率、F1；OOV 召回率。不同标注标准（如 PKU、MSR）不可直接比较。

> **LLM 时代的一个反直觉事实**：模型并不一定需要“正确的语言学分词”。GPT/LLaMA 的 tokenizer 往往把词切成看似奇怪的片段，但只要训练数据足够大，模型仍能学到有效表示。分词更多是**工程约束**（词表大小、序列长度、压缩率），而不是语言学真理。

### 6.7 分词对 LLM 的影响

- **序列长度**：分词越碎，同样文本的 token 数越多，推理越慢、成本越高；
- **词表大小**：词表越大，embedding 和输出层参数越多；
- **多语言**：以英语为中心的 BPE 词表会把中文/阿拉伯语切得很碎，导致这些语言的 token 效率低；
- **数字与代码**：数字切分方式会影响算术能力，代码中的缩进和符号也需要合理处理。

### 6.8 文本预处理管线

真实 NLP 系统的第一道工序通常不是“分词”，而是一条预处理管线。顺序很重要，因为后一步依赖前一步的结果。

**（1）文本清洗**

- 去除 HTML 标签、脚本、广告；
- 统一编码（UTF-8），处理乱码；
- 去除重复文档、模板化文本；
- 语言识别（language ID），过滤不需要的语言；
- 质量过滤：长度、符号比例、困惑度、分类器打分。

**（2）Unicode 规范化**

- NFC：组合字符规范化；
- NFKC：兼容字符规范化（全角转半角、连字展开等）；
- 大小写折叠（case folding）：`Apple` → `apple`；
- 数字、URL、邮箱、日期的统一替换（视任务而定）。

**（3）句子切分（sentence segmentation）**

- 按标点切分，但要处理缩写（`Dr.`、`U.S.`）、小数点、引号；
- 中文按 `。！？` 等切分，注意省略号和引号；
- 长文档可以先切段，再切句。

**（4）分词**

- 英文：词级 + 子词（BPE/WordPiece）；
- 中文：词级、字级或子词；
- 代码：按标识符/符号切分，或直接用 byte-level BPE。

**（5）可选：停用词、词干、词形还原**

- **停用词（stopwords）**：去掉 `the`、`的` 等高频词。注意：情感分析、否定检测中停用词可能很重要，不要无脑去。
- **词干提取（stemming）**：Porter、Snowball，把 `running` → `run`，规则粗糙但快。
- **词形还原（lemmatization）**：用词典/词性把 `ran` → `run`，更准确但更慢。

**（6）LLM 时代的取舍**

现代 LLM 通常采用**最小预处理**：

- 保留大小写、标点、表情、空格（它们携带信息）；
- 用 byte-level BPE 处理任意 Unicode；
- 不做停用词/词干化，让模型自己学；
- 重点转向**数据质量过滤、去重、去污染**。

> **一句话**：预处理不是“越干净越好”，而是“保留对任务有用的信息，去掉噪声”。不同任务的最优管线不同。

---

## 7. 序列标注的经典模型：HMM、MEMM、CRF

序列标注是 NLP 的一类核心任务：给定输入序列 $x=(x_1,\dots,x_T)$，输出等长的标签序列 $y=(y_1,\dots,y_T)$，其中 $y_t\in\mathcal Y$。中文分词、词性标注、NER、组块分析都可以归入这一类。

### 7.1 问题定义

我们希望建模条件分布 $P(y\mid x)$，或者联合分布 $P(x,y)$。评价时通常用**实体级**或**词级**的 P/R/F1。

### 7.2 隐马尔可夫模型（HMM）

HMM 是一个生成模型，假设：

1. 标签序列是一阶马尔可夫链：$P(y_t\mid y_{1:t-1})=P(y_t\mid y_{t-1})$；
2. 观测只依赖当前标签：$P(x_t\mid y_{1:T},x_{1:T})=P(x_t\mid y_t)$。

于是联合概率分解为

$$
P(x,y)=P(y_1)\prod_{t=2}^{T}P(y_t\mid y_{t-1})\prod_{t=1}^{T}P(x_t\mid y_t).
$$

参数：

- 初始概率 $\pi_i=P(y_1=i)$；
- 转移概率 $a_{ij}=P(y_t=j\mid y_{t-1}=i)$；
- 发射概率 $b_j(x_t)=P(x_t\mid y_t=j)$。

**前向算法。** 定义

$$
\alpha_t(j)=P(x_{1:t},y_t=j).
$$

递推：

$$
\alpha_t(j)=b_j(x_t)\sum_{i=1}^{|\mathcal Y|}\alpha_{t-1}(i)a_{ij},
\qquad
\alpha_1(j)=\pi_jb_j(x_1).
$$

最终

$$
P(x)=\sum_{j=1}^{|\mathcal Y|}\alpha_T(j).
$$

复杂度 $O(T|\mathcal Y|^2)$。

**后向算法。** 定义

$$
\beta_t(i)=P(x_{t+1:T}\mid y_t=i).
$$

递推：

$$
\beta_t(i)=\sum_{j=1}^{|\mathcal Y|}a_{ij}b_j(x_{t+1})\beta_{t+1}(j),
\qquad
\beta_T(i)=1.
$$

于是

$$
P(x)=\sum_i\alpha_t(i)\beta_t(i),
\qquad
P(y_t=i\mid x)=\frac{\alpha_t(i)\beta_t(i)}{P(x)}.
$$

**Viterbi 解码。** 定义

$$
\delta_t(j)=\max_{y_{1:t-1}}P(y_{1:t-1},y_t=j,x_{1:t}).
$$

递推：

$$
\delta_t(j)=b_j(x_t)\max_{i}\big[\delta_{t-1}(i)a_{ij}\big],
$$

并记录回指针 $\psi_t(j)=\arg\max_i[\delta_{t-1}(i)a_{ij}]$。最后回溯得到最优路径。

**Baum–Welch（EM）。** E 步计算

$$
\gamma_t(i)=P(y_t=i\mid x)=\frac{\alpha_t(i)\beta_t(i)}{P(x)},
$$

$$
\xi_t(i,j)=P(y_t=i,y_{t+1}=j\mid x)
=\frac{\alpha_t(i)a_{ij}b_j(x_{t+1})\beta_{t+1}(j)}{P(x)}.
$$

M 步更新：

$$
\hat\pi_i=\gamma_1(i),\qquad
\hat a_{ij}=\frac{\sum_{t=1}^{T-1}\xi_t(i,j)}{\sum_{t=1}^{T-1}\gamma_t(i)},
$$

$$
\hat b_j(v)=\frac{\sum_{t:x_t=v}\gamma_t(j)}{\sum_{t=1}^{T}\gamma_t(j)}.
$$

**HMM 的局限**：

- 强独立性假设，无法使用重叠特征（如前后缀、词形、上下文窗口）；
- 生成模型 $P(x\mid y)$ 对观测建模，浪费容量；
- 发射概率在高维/连续特征上不好建模。

### 7.3 MEMM 与标签偏置（label bias）

**最大熵马尔可夫模型（MEMM）** 直接建模条件概率：

$$
P(y\mid x)=\prod_{t=1}^{T}P(y_t\mid y_{t-1},x_t),
$$

每个因子是一个局部 softmax：

$$
P(y_t=j\mid y_{t-1}=i,x_t)
=\frac{\exp\big(\sum_k\lambda_k f_k(i,j,x_t)\big)}
{\sum_{j'}\exp\big(\sum_k\lambda_k f_k(i,j',x_t)\big)}.
$$

它可以使用任意重叠特征，判别式训练，通常比 HMM 好。但它有一个著名缺陷：**标签偏置（label bias）**。

**直觉**：每个状态的出边概率被局部归一化为 1。如果某个状态只有很少的出边，它会把全部概率质量“保留”在这些出边上，即使观测并不支持；而一个有很多出边的状态会把概率分散。结果，模型倾向于选择“出边少”的路径，而不是真正概率最高的路径。这种偏差来自**局部归一化**。

### 7.4 条件随机场（CRF）

CRF（Lafferty et al., 2001）用**全局归一化**解决 label bias。线性链 CRF 定义：

$$
P(y\mid x)=\frac{1}{Z(x)}
\exp\Big(\sum_{t=1}^{T}\sum_{k=1}^{K}\lambda_k f_k(y_{t-1},y_t,x,t)\Big),
$$

其中 $f_k$ 是特征函数，$\lambda_k$ 是权重，

$$
Z(x)=\sum_{y'\in\mathcal Y^T}
\exp\Big(\sum_{t=1}^{T}\sum_{k=1}^{K}\lambda_k f_k(y'_{t-1},y'_t,x,t)\Big).
$$

**与 HMM 的关系**：若特征只包含转移和发射指示函数，CRF 退化为 HMM 的判别式版本。但 CRF 允许任意重叠特征，且不需要对 $x$ 建模。

**负对数似然与梯度。** 对真实标签 $y^*$：

$$
L=-\log P(y^*\mid x).
$$

可以证明

$$
\frac{\partial L}{\partial\lambda_k}
=\sum_{t=1}^{T}f_k(y^*_{t-1},y^*_t,x,t)
-\sum_{t=1}^{T}\mathbb E_{y\sim P(\cdot\mid x)}
\big[f_k(y_{t-1},y_t,x,t)\big].
$$

**直觉**：梯度 = 真实标签下的特征计数 − 模型期望下的特征计数。训练就是让模型期望匹配数据分布。

**计算**：$Z(x)$ 和边缘期望用前向-后向算法，复杂度 $O(T|\mathcal Y|^2)$；解码用 Viterbi。

**优点**：

- 全局归一化，无 label bias；
- 可以使用丰富的重叠特征；
- 判别式模型，直接优化条件概率。

**缺点**：

- 训练慢（需要前向-后向）；
- 特征仍需人工设计；
- 对长序列和大的标签集计算量大。

### 7.5 神经网络序列标注

现代做法通常是用神经网络编码 $x$，再接一个分类层或 CRF 层。

**BiLSTM-CRF**（Huang et al., 2015）：

1. 用 BiLSTM 得到每个位置的上下文表示 $h_t$；
2. 计算发射分数 $s_t(j)=w_j^\top h_t+b_j$；
3. 加入转移矩阵 $T_{i,j}$；
4. 用 CRF 损失训练：

$$
P(y\mid x)=\frac{\exp\big(\sum_t s_t(y_t)+\sum_t T_{y_{t-1},y_t}\big)}{Z(x)}.
$$

5. 用 Viterbi 解码。

**BERT-CRF** 把 BiLSTM 换成 Transformer 编码器，效果通常更好。也有不少任务发现，直接用 token 级 softmax 就足够，CRF 的增益有限。

### 7.6 序列标注的评价

**Token 级**：每个位置的标签是否预测正确，算 accuracy/P/R/F1。

**实体级**：一个实体只有**边界和类型都正确**才算正确。NER 通常用实体级 F1：

$$
P=\frac{N_{\text{correct}}}{N_{\text{pred}}},\qquad
R=\frac{N_{\text{correct}}}{N_{\text{gold}}},\qquad
F_1=\frac{2PR}{P+R}.
$$

**标注体系**：

- BIO：`B-PER`（实体开始）、`I-PER`（实体内部）、`O`（非实体）；
- BIOES：增加 `E`（结束）、`S`（单字实体），边界信息更明确。

**例子**：

```text
真实：B-PER I-PER O B-LOC I-LOC
预测：B-PER I-PER O B-LOC O
```

第二个实体边界错误，实体级 F1 只算对第一个。

### 7.7 其他经典 NLP 任务

除了分词和序列标注，传统 NLP 还有几类重要任务。它们不一定直接用于 LLM，但理解它们有助于建立完整的 NLP 知识结构。

**（1）句法分析（parsing）**

- **成分句法分析（constituency parsing）**：把句子解析成短语结构树（NP、VP、PP 等）。经典算法有 CKY、Earley、Chart Parsing，语法形式是 CFG/PCFG。
- **依存句法分析（dependency parsing）**：给每个词找中心词（head）和依存关系（如主谓、动宾）。方法有基于转移的（arc-standard、arc-eager）和基于图的（Eisner、MST）。
- **评测**：成分树用 F1（标注括号）；依存树用 UAS（无标签依存准确率）、LAS（带标签依存准确率）。

**（2）语义角色标注（SRL）**

给定谓词，找出它的论元及其角色：

```text
[小明]AGENT  [昨天]TIME  [在图书馆]LOCATION  [读了]PREDICATE  [一本书]PATIENT
```

常用 FrameNet、PropBank 标注体系。传统方法用特征工程 + CRF/结构化 SVM，神经方法用 BiLSTM/Transformer + BIO 标注。

**（3）指代消解（coreference resolution）**

找出文本中指向同一实体的提及（mention）：

```text
[小明] 说他 [自己] 会来。   →  “自己”指代“小明”
```

子任务包括 mention detection、mention clustering、代词消解。评测用 CoNLL F1（MUC、B³、CEAF 的平均）。Winograd Schema 是经典的常识指代挑战。

**（4）词义消歧（WSD）**

给定上下文，判断多义词的具体义项：

```text
“银行”在“河岸” vs “金融机构”中的义项不同。
```

经典方法：Lesk（用词典释义重叠）、朴素贝叶斯、SVM；现代方法：上下文词向量 + 分类器。Senseval/SemEval 是常用评测。

**（5）篇章分析（discourse analysis）**

- 篇章结构：修辞结构理论（RST）、篇章依存树；
- 连贯性（coherence）：句子之间的逻辑关系（因果、转折、并列）；
- 指代与省略：跨句子的实体追踪。

**（6）信息抽取（information extraction）**

- 命名实体识别（NER）；
- 关系抽取（RE）：实体之间的语义关系；
- 事件抽取（event extraction）：事件类型、触发词、论元；
- 知识图谱构建：把抽取结果组织成图。

**与 LLM 的关系**：

- LLM 可以用 zero-shot/few-shot 做上述任务，但结构化输出、边界精确性、长文档一致性仍然是难点；
- 传统任务的标注体系和评价指标仍然是理解 LLM 输出的基础；
- 很多“LLM 能力评测”本质上就是这些经典任务 + 更难的数据。

---

## 8. 任务与评价指标

### 8.1 分类任务

**混淆矩阵**：

|  | 预测正 | 预测负 |
| --- | --- | --- |
| 真实正 | TP | FN |
| 真实负 | FP | TN |

**指标**：

$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},
$$

$$
P=\frac{TP}{TP+FP},\qquad
R=\frac{TP}{TP+FN},\qquad
F_1=\frac{2PR}{P+R}.
$$

**多分类的平均方式**：

- **Macro**：先算每个类别的 P/R/F1，再算术平均，平等对待每个类别；
- **Micro**：把所有类别的 TP/FP/FN 汇总后算 P/R/F1，受大类影响；
- **Weighted**：按类别样本数加权平均。

**ROC-AUC**：以 FPR 为横轴、TPR 为纵轴，曲线下面积。AUC 对类别不平衡不敏感，但在极端不平衡时 PR-AUC 更有信息量。

### 8.2 生成任务

**BLEU**（Papineni et al., 2002）衡量机器翻译与参考译文的 n-gram 重合：

$$
p_n=\frac{\sum_{g\in\hat y}\min\big(c(g,\hat y),c(g,y^*)\big)}
{\sum_{g\in\hat y}c(g,\hat y)},
$$

其中 $g$ 是 n-gram，$c(g,\cdot)$ 是计数。短句惩罚（brevity penalty）：

$$
\mathrm{BP}=
\begin{cases}
1, & |\hat y|>|y^*|,\\
\exp(1-|y^*|/|\hat y|), & |\hat y|\le|y^*|,
\end{cases}
$$

$$
\mathrm{BLEU}=\mathrm{BP}\cdot\exp\Big(\sum_{n=1}^{N}w_n\log p_n\Big),
$$

通常 $N=4$，$w_n=1/4$。

**BLEU 的局限**：

- 只看表面 n-gram，不理解语义；
- 对同义词、语序变化不友好；
- 参考译文数量少时方差大；
- 高分不等于翻译好。

**ROUGE** 主要用于摘要：

- ROUGE-N：n-gram 召回率；
- ROUGE-L：最长公共子序列（LCS）的 P/R/F1；
- ROUGE-W：加权 LCS。

**METEOR**：基于对齐的 P/R 调和平均，并加入碎片惩罚，比 BLEU 更贴近人工判断。

**chrF**：字符级 n-gram F-score，对形态丰富的语言更友好。

**BERTScore**：用预训练模型计算候选与参考的 token 向量余弦相似度，再做贪心匹配，能捕捉语义相似性。

**困惑度**：见 3.5 节，主要用于语言模型，不直接衡量生成质量。

### 8.3 问答与检索

**问答（QA）**：

- **EM（Exact Match）**：归一化后预测答案与标准答案完全一致；
- **F1**：预测答案与标准答案的 token 级 P/R/F1。

**检索**：

- **Recall@k**：前 $k$ 个结果中是否包含相关文档；
- **MRR（Mean Reciprocal Rank）**：

$$
\mathrm{MRR}=\frac{1}{|Q|}\sum_{q=1}^{|Q|}\frac{1}{\mathrm{rank}_q};
$$

- **NDCG@k**：

$$
\mathrm{DCG@k}=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)},
\qquad
\mathrm{NDCG@k}=\frac{\mathrm{DCG@k}}{\mathrm{IDCG@k}}.
$$

### 8.4 统计显著性

生成任务的指标方差很大，比较两个模型时不能只看小数点后一位。常用：

- **Bootstrap**：从测试集有放回抽样，重复计算指标，得到置信区间；
- **Paired bootstrap**：对两个模型的输出做配对重采样，估计差值分布；
- **Approximate randomization**：随机交换两个模型在同一输入上的输出，检验差异是否显著。

### 8.5 LLM 时代的评价

传统指标（P/R/F1、BLEU、ROUGE）仍然有用，但不足以评价 LLM。LLM 的评价通常是多维度的。

**（1）能力基准（benchmark）**

| 基准 | 考察什么 | 形式 |
| --- | --- | --- |
| MMLU | 多学科知识 | 多选题 |
| GSM8K / MATH | 数学推理 | 应用题/竞赛题 |
| HumanEval / MBPP | 代码生成 | 函数补全 + 单元测试 |
| HellaSwag / ARC | 常识推理 | 选择题 |
| TruthfulQA | 真实性 | 问答 |
| MT-Bench / AlpacaEval | 对话质量 | LLM/人 pairwise 评分 |
| Chatbot Arena | 综合偏好 | 人类 pairwise Elo |

**（2）人类评价**

- **Pairwise preference**：给两个回答，问哪个更好；
- **Likert 量表**：1–5 分打相关性、流畅性、有用性；
- **Elo 排名**：把 pairwise 结果转成等级分；
- 成本高、主观性强，但仍然是“金标准”。

**（3）LLM-as-judge**

用强模型（如 GPT-4）给弱模型的输出打分。优点是可扩展，缺点是：

- **位置偏差**：偏好第一个/最后一个回答；
- **长度偏差**：偏好更长的回答；
- **自我偏好**：偏好同源模型的输出；
- **提示敏感**：judge prompt 的措辞会改变结果。

缓解：交换位置、控制长度、多 judge 投票、与人类评分做校准。

**（4）数据污染（contamination）**

如果测试集出现在训练数据中，分数会虚高。检测方法：

- n-gram 重叠；
- 训练数据中搜索测试样本；
- canary string；
- 比较“见过”和“没见过”的变体。

**（5）评价的维度**

- **准确性**：事实、推理、代码是否正确；
- **鲁棒性**：扰动、对抗、分布外输入；
- **公平性**：不同群体的表现差异；
- **安全性**：有害内容、越狱、隐私；
- **效率**：延迟、吞吐、成本；
- **可解释性**：能否给出依据。

> **结论**：没有单一指标能代表“模型好”。评价要结合任务、数据、成本和风险，最好同时报告自动指标、人类评价和失败案例。

---

## 9. 从统计 NLP 到 LLM 的演进逻辑

| 阶段 | 代表表示 | 代表模型 | 优势 | 局限 |
| --- | --- | --- | --- | --- |
| 规则 | 符号/规则 | 专家系统 | 可解释、少数据 | 写不完、脆弱 |
| 统计 | one-hot / 计数 | N-gram、HMM、CRF | 概率化、可训练 | 稀疏、特征工程 |
| 神经 | 稠密词向量 | Word2Vec、RNN、LSTM | 泛化、端到端 | 串行、长依赖 |
| 预训练 | 上下文向量 | ELMo、BERT、GPT | 迁移、少样本 | 规模受限 |
| LLM | Transformer + 海量数据 | GPT-3/4、LLaMA | 通用、涌现 | 成本、幻觉、对齐 |

**为什么预训练 + Transformer 赢了？**

1. **表示可迁移**：预训练学到的语言知识可以迁移到下游任务；
2. **并行计算**：Transformer 摆脱了 RNN 的串行依赖，能吃下更多数据；
3. **规模定律（scaling laws）**：参数、数据、算力同时增加时，损失平滑下降；
4. **自监督目标**：下一个词预测不需要人工标注，互联网文本就是无限训练信号；
5. **上下文学习**：大模型可以通过提示词完成新任务，无需更新参数。

**没有改变的东西**：

- 分词仍然是第一道工序；
- 评价仍然困难；
- 数据质量、偏差、长尾仍然是核心问题；
- 语言模型仍然是“条件概率建模”，只是函数逼近器更强了。

---

## 10. 常见误区

1. **“词向量维度越高越好。”**
   - 维度是超参数。太低欠拟合，太高过拟合且存储/计算成本高。常见 100–300 维（Word2Vec），LLM 的隐藏维度则大得多，但那是另一回事。

2. **“困惑度越低，模型一定越好。”**
   - PPL 依赖词表和分词；不同 tokenizer 的 PPL 不可比。PPL 也不衡量事实性、安全性、指令遵循。

3. **“BLEU 高就是翻译好。”**
   - BLEU 只看 n-gram 重合，同义改写会得低分，机械照搬参考片段可能得高分。

4. **“分词是中性的预处理。”**
   - 分词决定了模型看到的 token 序列，直接影响序列长度、词表效率和多语言公平性。

5. **“ELMo/BERT 彻底解决了一词多义。”**
   - 它们缓解了问题，但上下文表示仍然是有限的；歧义消解还依赖世界知识和推理。

6. **“N-gram 已经死了。”**
   - N-gram 仍是语音识别、拼写纠错、检索、数据去重中的强基线；很多 LLM 的 n-gram 去重、投机解码也会用到 n-gram。

7. **“TF-IDF 只是老古董。”**
   - BM25/TF-IDF 仍是稀疏检索的核心，和稠密检索互补；RAG 系统里经常两者混用。

---

## 11. 练习与自测

**基础题**

1. 用链式法则写出 $P(w_1,w_2,w_3,w_4)$ 的分解，并说明 bigram 模型做了哪些假设。
2. 设 $V=1000$，语料中 $c(\text{the})=10000$，$c(\text{the cat})=100$，$c(\text{cat})=500$。分别用 MLE 和加一平滑计算 $P(\text{cat}\mid\text{the})$。
3. 证明 $H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)$。
4. 计算两个 TF-IDF 向量的余弦相似度，并解释为什么长度不影响结果。

**推导题**

5. 推导 Skip-Gram 全 softmax 下 $\partial L/\partial u_c$ 的表达式，并解释其“期望减观测”的含义。
6. 推导负采样目标对 $u_c$ 的梯度。
7. 写出 HMM 的前向递推，并证明 $\alpha_t(j)=b_j(x_t)\sum_i\alpha_{t-1}(i)a_{ij}$。
8. 证明线性链 CRF 的梯度为“真实特征计数 − 模型期望特征计数”。

**实现题**

9. 用 Python 实现 BPE 的训练（统计 pair、合并）和推理（按 merge ranks 切分）。
10. 用 NumPy 实现 HMM 的前向、Viterbi 和 Baum–Welch。
11. 用 PyTorch 实现一个 BiLSTM-CRF，并在一个小的 NER 数据集上训练。
12. 实现 TF-IDF + 余弦相似度的文档检索，并与 BM25 比较。

**思考题**

13. 为什么 `bank` 的静态词向量无法同时表示“银行”和“河岸”？ELMo 是如何缓解的？还有什么问题？
14. 中文分词的标准不唯一，这对 NER、检索和 LLM 训练分别有什么影响？
15. 如果让你为一种低资源语言设计 tokenizer，你会考虑哪些因素？

---

## 12. 参考文献与延伸阅读

**教材与综述**

1. Daniel Jurafsky, James H. Martin. *Speech and Language Processing* (3rd ed. draft). 在线免费，覆盖 NLP 全景。
2. Christopher D. Manning, Hinrich Schütze. *Foundations of Statistical Natural Language Processing*. MIT Press, 1999.
3. 赵京胜, 宋梦雪, 高祥, 等. 自然语言处理中的文本表示研究. 软件学报, 2022.

**语言模型与词向量**

4. Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A Neural Probabilistic Language Model. JMLR.
5. Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781.
6. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS.
7. Levy, O., Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. NeurIPS.
8. Pennington, J., Socher, R., Manning, C. (2014). GloVe: Global Vectors for Word Representation. EMNLP.
9. Peters, M. et al. (2018). Deep Contextualized Word Representations. NAACL.
10. Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.

**经典模型与算法**

11. Salton, G., Wong, A., Yang, C. S. (1975). A Vector Space Model for Automatic Indexing. CACM.
12. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR.
13. Rabiner, L. R. (1989). A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition. Proceedings of the IEEE.
14. Lafferty, J., McCallum, A., Pereira, F. (2001). Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data. ICML.
15. Huang, Z., Xu, W., Yu, K. (2015). Bidirectional LSTM-CRF Models for Sequence Tagging. arXiv:1508.01991.

**分词与评价**

16. Sennrich, R., Haddow, B., Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. ACL.
17. Kudo, T. (2018). Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates. ACL.
18. Kudo, T., Richardson, J. (2018). SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing. EMNLP Demo.
19. Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL.
20. Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out.
21. Zhang, T. et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.

**背景与偏差**

22. Firth, J. R. (1957). A Synopsis of Linguistic Theory 1930–1955.
23. Harris, Z. (1954). Distributional Structure. Word.
24. Zipf, G. K. (1949). Human Behavior and the Principle of Least Effort.
25. Bolukbasi, T. et al. (2016). Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings. NeurIPS.
26. Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.

> **下一步**：读完这份补充资料后，建议直接进入第二章。第二章会把本章末尾提到的“注意力”展开成完整的 Transformer，并给出配套的数学推导与代码对照。



