# 第 15 章：多模态基础，ViT 与 CLIP

> **对应 base-llm**：`docs/chapter19/01_multimodal_definition.md`（161 行）、`02_ViT_CLIP.md`（285 行）
>
> **对应 Happy-LLM**：无直接对应；视觉侧是纯增量
>
> **一句话**：多模态的第一步不是“融合”，而是**把图像变成 token**。ViT 用 patch 序列替换卷积，CLIP 用对比学习把图像和文本拉到同一个空间。这两件事决定了后面所有多模态模型的成本与能力上限。

---

## 1. 概念：模态、对齐与五个挑战

### 1.1 从模态到多模态

| 术语 | 含义 |
| --- | --- |
| 模态 | 信息的载体：文本、图像、音频、视频 |
| 多模态 | 同时处理两种以上模态 |
| 对齐 | 让不同模态的表示落在可比较的空间 |
| 融合 | 把多模态信息合成一个表示或输出 |

**最常见的误解**：多模态不是“把图片转成文字再喂给 LLM”。真正的多模态是**在表示层交互**，文字化只是其中一种有损压缩。

### 1.2 五个挑战

| 挑战 | 表现 | 工程影响 |
| --- | --- | --- |
| 表示 | 图像是连续高维，文本是离散序列 | 需要投影或离散化 |
| 对齐 | 图文对噪声大、一对多 | 对比学习需要大 batch |
| 融合 | 早期/晚期/交叉注意力 | 结构与成本不同 |
| 翻译 | 跨模态生成 | 需要解码器 |
| 共学习 | 多任务互相干扰 | 训练策略复杂 |

### 1.3 一张 token 预算表

一张 336×336 的图，patch 14，是 $24\times24=576$ 个 token。**这相当于 576 个汉字**。多图、多帧视频会迅速吃掉上下文。

| 模态 | 采样 | token 量级 |
| --- | --- | --- |
| 文本 | — | 3–5 token/秒 |
| 图像 | 单帧 | 256–1024 |
| 音频 | 12.5–25 Hz | 12.5–25/秒 |
| 视频 | 1 fps | 256–1024/秒 |

---

## 2. 机制：ViT 把图像变成序列

### 2.1 patch 化

设图像 $H\times W$、patch 大小 $P$：

$$N=\frac{HW}{P^2}.$$

| 输入 | patch | $N$ | 加 CLS 后 |
| --- | --- | --- | --- |
| 224×224 | 16 | 196 | 197 |
| 336×336 | 14 | 576 | 577 |
| 448×448 | 14 | 1024 | 1025 |

每个 patch 展平后过一个线性层，得到 $d$ 维向量，再加位置编码：

$$z_0=\left[x_{\text{cls}};\,x_p^1E;\,\dots;\,x_p^NE\right]+E_{\text{pos}}.$$

| 符号 | 含义 |
| --- | --- |
| $x_p^i$ | 第 $i$ 个 patch 展平后的向量 |
| $E$ | 投影矩阵，$\mathbb{R}^{P^2C\times d}$ |
| $E_{\text{pos}}$ | 位置编码 |
| $x_{\text{cls}}$ | 分类 token |

然后就是标准 Transformer：$z_\ell=\mathrm{Transformer}(z_{\ell-1})$。分类头取 CLS：

$$y=\mathrm{LN}(z_L^0).$$

### 2.2 为什么 ViT 的注意力贵

$$\text{FLOPs}\approx4N^2d+8Nd^2.$$

第一项随 $N^2$ 增长，而 $N$ 随面积增长，所以**分辨率的总成本接近四次方**。

**手算**：$N=196$、$d=768$：

$$4\times196^2\times768\approx1.18\times10^8.$$

换成 448×448（$N=1024$）：

$$4\times1024^2\times768\approx3.2\times10^9,$$

**27 倍**。这就是高分辨率 ViT 贵的原因，也是后来用窗口注意力、卷积 stem 或 token 压缩的动机。

### 2.3 位置编码的插值

预训练在 224（196 patch），推理用 384（576 patch）时，位置编码数量对不上。做法是**双线性插值**：

```python
pos = F.interpolate(
    pos_embed.reshape(1, 14, 14, -1).permute(0, 3, 1, 2),
    size=(24, 24), mode="bilinear", align_corners=False,
).permute(0, 2, 3, 1).reshape(1, 576, -1)
```

**副作用**：插值后的位置编码不再是训练时见过的分布，分辨率变化会掉点，需要少量微调。

---

## 3. 机制：CLIP 的对比学习

### 3.1 双塔结构

```text
图像 → ViT → 投影 → 归一化 → v_i  ┐
                                    ├→ 余弦相似度矩阵 → 对称 CE
文本 → Transformer → 投影 → 归一化 → t_j ┘
```

$$s_{ij}=\tau\,\frac{v_i^\top t_j}{\lVert v_i\rVert\,\lVert t_j\rVert},$$

$\tau$ 是可学习的温度倒数（logit scale）。CLIP 初始化 $\tau=\log(1/0.07)\approx2.66$，即温度 0.07。

### 3.2 InfoNCE 推导

一个 batch 有 $B$ 对图文。对第 $i$ 张图，正确文本是 $t_i$，其余 $B-1$ 个是负样本。把匹配当成 $B$ 分类：

$$p_{i\to j}=\frac{\exp(s_{ij})}{\sum_{k=1}^{B}\exp(s_{ik})}.$$

$$\mathcal{L}_{\text{img}}=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i\to i}.$$

文本侧对称：

$$\mathcal{L}_{\text{txt}}=-\frac{1}{B}\sum_{j=1}^{B}\log\frac{\exp(s_{jj})}{\sum_{k=1}^{B}\exp(s_{kj})}.$$

$$\mathcal{L}=\frac{1}{2}\left(\mathcal{L}_{\text{img}}+\mathcal{L}_{\text{txt}}\right).$$

**为什么叫 InfoNCE**：它优化的是“正确配对与负样本之间的互信息下界”。直观理解：**把正样本拉近，把 batch 内其它样本推远**。

### 3.3 温度的作用

| $\tau$ 小（温度低） | $\tau$ 大（温度高） |
| --- | --- |
| 分布尖锐，只关注最难负样本 | 分布平滑，所有负样本都参与 |
| 容易过拟合噪声 | 学习信号弱 |

**手算**：三个相似度 $[2,1,0]$，温度 $T=1$：

$$\mathrm{softmax}=[0.665,0.245,0.090].$$

$T=0.5$ 相当于相似度乘 2，即 $[4,2,0]$：

$$[0.867,0.117,0.016].$$

$T=2$ 相当于相似度除 2：

$$[0.506,0.307,0.186].$$

**结论**：温度只改分布尖锐程度，不改排序。

### 3.4 batch 大小为什么关键

负样本只来自 batch 内。$B=4$ 时，每个正样本只有 3 个负样本，任务太简单，学不到细粒度。

| batch | 负样本数 | 效果 |
| --- | --- | --- |
| 4 | 3 | 几乎学不动 |
| 256 | 255 | 可用 |
| 32768 | 32767 | CLIP 原论文 |

**这就是 CLIP 要用超大 batch + 分布式的原因**：负样本就是“对比信号”，样本越多信号越强。

### 3.5 假负例

如果 batch 里两张图都是“狗”，但文本分别是“一只狗”和“一只小狗”，它们互为负样本，会把相似表示推远。这叫**假负例**。缓解：去重、标签感知 mask、更大更多样的数据。

### 3.6 零样本推理

CLIP 的零样本分类做法：

1. 为每个类别构造文本模板，例如 `a photo of a {class}`；
2. 编码所有模板，取平均得到类别向量；
3. 编码图像，算余弦相似度；
4. 取最大。

**80 模板 ensemble** 是 CLIP 原论文的技巧，能显著提升零样本准确率。正文没有强调这一点，容易低估 CLIP 的实际效果。

---

## 4. 落地：代码与工程要点

### 4.1 一个最小 CLIP 前向

```python
import torch
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

inputs = proc(text=["a photo of a cat", "a photo of a dog"],
              images=image, return_tensors="pt", padding=True)
out = model(**inputs)
logits_per_image = out.logits_per_image   # (1, 2)
probs = logits_per_image.softmax(dim=-1)
```

### 4.2 三个工程坑

| 坑 | 现象 | 修正 |
| --- | --- | --- |
| `logit_scale` 未加入优化器 | 温度学不到 | 确认参数在 `model.parameters()` 里 |
| 只做前向不做 backward | 名为训练实为演示 | 明确标注，或补完整训练循环 |
| batch 太小 | 负样本不足，学不动 | 增大 batch 或梯度累积 |

### 4.3 选型

| 需求 | 选 | 理由 |
| --- | --- | --- |
| 零样本分类 | CLIP | 成熟、快 |
| 图文检索 | CLIP/SigLIP | 双塔、可预计算 |
| 细粒度识别 | 微调 ViT | CLIP 对细节不敏感 |
| 文档/图表 | 专用模型 | CLIP 训练分布偏自然图像 |

---

## 5. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| 多模态定义、任务图谱、五挑战 | base-llm ch19-01（本章 §1） |
| ViT 结构、patch、位置插值 | base-llm ch19-02（本章 §2） |
| CLIP 对比学习、零样本 | base-llm ch19-02（本章 §3） |
| BLIP-2、LLaVA、Omni | 本目录第 16 章 |

---

## 6. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C15-1 | ch19-01 L99 | “融合用 Cross-Attention（如 LLaVA）” | LLaVA 是拼接，不是交叉注意力 | 改为“拼接”；交叉注意力是 Flamingo |
| C15-2 | ch19-02 全节 | 无 InfoNCE 公式 | 只有口述 | 补本章 §3.2 |
| C15-3 | ch19-02 L244 | batch=4、单词当 caption | 假负例严重 | 增大 batch、去重 |
| C15-4 | ch19-02 源码 | 标题称“训练”，代码无 backward | 名不副实 | 改称前向演示 |
| C15-5 | ch19-02 L62 | `logit_scale` 初始化后不更新 | 温度学不到 | 加入优化器参数 |
| C15-6 | ch19-02 L108 | 未提 80 模板 ensemble | 推理效果被低估 | 补 prompt ensemble |
| C15-7 | ch19 多处 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |

---

## 7. 练习

**1. 224×224、patch 16，多少 token？**

$224^2/16^2=196$，加 CLS 是 197。

**2. 为什么 ViT 高分辨率特别贵？**

注意力计算量随 token 数平方增长，token 数随面积增长，合计接近四次方。

**3. CLIP 的负样本从哪来？**

同一 batch 内的其它图文对。batch 越大，对比信号越强。

**4. 温度 0.07 意味着什么？**

相似度被放大 $1/0.07\approx14.3$ 倍，softmax 更尖锐，更关注最难负样本。

**5. 为什么 CLIP 需要大 batch？**

负样本只来自 batch 内；小 batch 任务太简单，学不到细粒度。

**6. 假负例是什么？**

batch 内语义相同但被当作负样本的图文对，会把相似表示推远。

**7. 位置编码插值后会怎样？**

分布变化，分辨率切换会掉点，需要少量微调。

**8. 零样本分类怎么构造类别向量？**

用多个文本模板编码后取平均，再与图像算余弦相似度。

---

## 8. 四视角补遗：数学、工程、代码、历史

> 多模态的两条底层算术：**token 数随面积走，注意力成本随 token 数平方走**。记住这两条，选型就不会离谱。

### 8.1 数学：三个公式

**patch 数**：

$$N=\frac{HW}{P^2},\qquad N_{\text{seq}}=N+1.$$

336×336、patch 14 → $24\times24=576$，加 CLS 是 577。

**注意力 FLOPs**：

$$\text{FLOPs}\approx4N^2d+8Nd^2.$$

$N$ 从 196 到 1024，第一项从 $1.2\times10^8$ 涨到 $3.2\times10^9$，约 27 倍。

**InfoNCE**：

$$\mathcal{L}=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s_{ii})}{\sum_{j}\exp(s_{ij})},\qquad s_{ij}=\tau\,v_i^\top t_j.$$

**手算温度**：相似度 $[2,1,0]$，$T=1$ 时 softmax 是 $[0.665,0.245,0.090]$；$T=0.5$ 时是 $[0.867,0.117,0.016]$。**温度只改尖锐度，不改排序。**

### 8.2 工程：分辨率、batch、假负例

| 变量 | 调大 | 代价 |
| --- | --- | --- |
| 分辨率 | token 变多、细节更好 | 注意力平方增长 |
| batch | 负样本多、对比更强 | 显存线性增长 |
| 温度 | 更平滑 | 信号变弱 |

**假负例**：batch 内语义相同的图文对被当成负样本，会把相似表示推远。缓解靠去重、标签感知 mask、更大更多样的数据。

### 8.3 代码：CLIP 前向与位置插值

```python
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

inputs = proc(text=texts, images=image, return_tensors="pt", padding=True)
out = model(**inputs)
probs = out.logits_per_image.softmax(dim=-1)
```

```python
pos = F.interpolate(
    pos_embed.reshape(1, 14, 14, -1).permute(0, 3, 1, 2),
    size=(24, 24), mode="bilinear", align_corners=False,
).permute(0, 2, 3, 1).reshape(1, 576, -1)
```

**检查 `logit_scale` 是否在 `model.parameters()` 里**：不在的话温度永远停在初始值，训练等于白跑。

### 8.4 历史：视觉 backbone 的迁移

| 年份 | 工作 | 关键点 |
| --- | --- | --- |
| 2012 | AlexNet | 卷积 + GPU 训练 |
| 2014 | VGG | 小卷积堆深 |
| 2015 | ResNet | 残差解决退化 |
| 2020 | ViT | patch + Transformer |
| 2021 | CLIP | 图文对比，零样本 |
| 2023 | SigLIP | sigmoid 损失，去全局 softmax |
| 2023 | DINOv2 | 自监督通用视觉特征 |

**读法**：ViT 不是“Transformer 打败了 CNN”，而是“数据够多时，归纳偏置可以少一点”。CLIP 的贡献也不是结构，而是**用自然语言监督把分类变成检索**。

---

## 9. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| patch 数 | $HW/P^2$ | 224/16 → 196 |
| ViT 注意力 | $O(N^2d)$ | 分辨率接近四次方成本 |
| CLIP 相似度 | $\tau\,v^\top t$ | 先归一化 |
| CLIP 温度 | 0.07 | $\tau=\log(1/0.07)$ |
| InfoNCE | 对称 CE | batch 内负样本 |
| 零样本 | 模板平均 | 80 模板更强 |
| 图像 token | 256–1024 | 一张图 |

---

## 10. 参考

1. Dosovitskiy, A. et al. An Image is Worth 16x16 Words. 2020. <https://arxiv.org/abs/2010.11929>
2. Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision. 2021. <https://arxiv.org/abs/2103.00020>
3. Zhai, X. et al. Sigmoid Loss for Language Image Pre-Training (SigLIP). 2023. <https://arxiv.org/abs/2303.15343>
