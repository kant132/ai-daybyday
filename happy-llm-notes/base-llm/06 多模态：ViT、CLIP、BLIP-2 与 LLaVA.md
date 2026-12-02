# Base LLM 补充 06：多模态，ViT、CLIP、BLIP-2、LLaVA 与 Omni

> **对应章节**：ch19（多模态概述、ViT/CLIP）、ch20（BLIP-2/LLaVA、原生统一、简化版 Omni）
>
> **一句话**：多模态的所有工程问题，最后都归结为**一个 token 预算问题**。图像怎么变成 token、变多少个、放在序列哪里、要不要压缩——这四个决定直接决定成本、延迟和能力上限。

---

## 1. 三种融合路线

| 路线 | 代表 | 做法 | 优点 | 缺点 |
| --- | --- | --- | --- | --- |
| 连接式 | BLIP-2、LLaVA | 冻结视觉塔 + 轻适配器 + LLM | 便宜、可复用 | 视觉信息有损 |
| 早期融合 | Chameleon | 图像离散成 token，和文本同一词表 | 原生统一 | 训练贵、分词器难 |
| 紧耦合 | Flamingo、Qwen-Omni | 交叉注意力 + 门控 | 表达强 | 结构复杂 |

**先记住一个数**：一张 336×336 的图，用 patch 14 切，是 $24\times24=576$ 个 token。**这相当于 576 个汉字**。多图、多帧视频，token 数会迅速吃掉上下文。

---

## 2. ViT：把图像变成序列

### 2.1 patch 化

设图像 $H\times W$、patch 大小 $P$，patch 数：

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

自注意力的计算量：

$$\text{FLOPs}\approx 4N^2d + 8Nd^2.$$

$N$ 是 token 数。**第一项随 $N^2$ 增长**，这是图像分辨率贵的根源。

**手算**：$N=196$、$d=768$：

$$4\times196^2\times768\approx1.18\times10^8.$$

换成 448×448（$N=1024$）：

$$4\times1024^2\times768\approx3.2\times10^9,$$

**27 倍**。这就是高分辨率 ViT 贵的原因，也是为什么后来的模型用窗口注意力、卷积 stem 或 token 压缩。

### 2.3 位置编码的插值

预训练在 224（196 patch），推理用 384（576 patch）时，位置编码数量对不上。做法是**双线性插值**：把 $14\times14$ 的位置网格插值到 $24\times24$。

```python
pos = F.interpolate(
    pos_embed.reshape(1, 14, 14, -1).permute(0, 3, 1, 2),
    size=(24, 24), mode="bilinear", align_corners=False,
).permute(0, 2, 3, 1).reshape(1, 576, -1)
```

**副作用**：插值后的位置编码不再是训练时见过的分布，分辨率变化会掉点，需要少量微调。

---

## 3. CLIP：对比学习的最小闭环

### 3.1 双塔结构

```text
图像 → ViT → 投影 → 归一化 → v_i  ┐
                                    ├→ 余弦相似度矩阵 → 对称 CE
文本 → Transformer → 投影 → 归一化 → t_j ┘
```

相似度：

$$s_{ij}=\tau\,\frac{v_i^\top t_j}{\lVert v_i\rVert\,\lVert t_j\rVert},$$

$\tau$ 是可学习的温度倒数（logit scale）。CLIP 初始化 $\tau=\log(1/0.07)\approx2.66$，即温度 0.07。

### 3.2 InfoNCE 推导

一个 batch 有 $B$ 对图文。对第 $i$ 张图，正确文本是 $t_i$，其余 $B-1$ 个是负样本。把匹配当成 $B$ 分类：

$$p_{i\to j}=\frac{\exp(s_{ij})}{\sum_{k=1}^{B}\exp(s_{ik})}.$$

损失：

$$\mathcal{L}_{\text{img}}=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i\to i}.$$

文本侧对称：

$$\mathcal{L}_{\text{txt}}=-\frac{1}{B}\sum_{j=1}^{B}\log\frac{\exp(s_{jj})}{\sum_{k=1}^{B}\exp(s_{kj})}.$$

总损失：

$$\mathcal{L}=\frac{1}{2}\left(\mathcal{L}_{\text{img}}+\mathcal{L}_{\text{txt}}\right).$$

**为什么叫 InfoNCE**：它优化的是“正确配对与负样本之间的互信息下界”。直观理解：**把正样本拉近，把 batch 内其它样本推远**。

### 3.3 温度的作用

| $\tau$ 小（温度低） | $\tau$ 大（温度高） |
| --- | --- |
| 分布尖锐，只关注最难负样本 | 分布平滑，所有负样本都参与 |
| 容易过拟合噪声 | 学习信号弱 |

**手算**：三个相似度 $[2,1,0]$，温度 $T=1$：

$$\mathrm{softmax}=\left[\frac{e^2}{e^2+e^1+e^0},\frac{e^1}{\cdot},\frac{e^0}{\cdot}\right]=[0.665,0.245,0.090].$$

$T=0.5$ 时相当于相似度乘 2，即 $[4,2,0]$：

$$[0.867,0.117,0.016].$$

$T=2$ 时相似度除 2：

$$[0.506,0.307,0.186].$$

**结论**：温度只改分布的“尖锐程度”，不改排序。

### 3.4 batch 大小为什么关键

负样本只来自 batch 内。$B=4$ 时，每个正样本只有 3 个负样本，任务太简单，学不到细粒度。

| batch | 负样本数 | 效果 |
| --- | --- | --- |
| 4 | 3 | 几乎学不动 |
| 256 | 255 | 可用 |
| 32768 | 32767 | CLIP 原论文 |

**这就是为什么 CLIP 要用超大 batch + 分布式**：负样本就是“对比信号”，样本越多信号越强。

### 3.5 假负例

如果 batch 里两张图都是“狗”，但文本分别是“一只狗”和“一只小狗”，它们互为负样本，会把相似的表示推远。这叫**假负例**。

缓解：

- 去重；
- 用标签感知的 mask；
- 用更大、更多样的数据稀释。

---

## 4. BLIP-2：用 Q-Former 做信息瓶颈

### 4.1 结构

```text
冻结图像编码器 → Q-Former（32 个 query）→ 线性层 → 冻结 LLM
```

Q-Former 内部：

1. 32 个可学习 query 通过自注意力互相交互；
2. 通过交叉注意力从图像特征里取信息；
3. 输出 32 个向量，作为“视觉摘要”（约 188M 参数）。

**关键**：不管图像多大，输出永远是 **32 个 token**。这是硬性信息瓶颈。

### 4.2 两阶段训练

| 阶段 | 冻结 | 训练 | 目标 |
| --- | --- | --- | --- |
| 一 | 图像塔 + LLM | Q-Former | 图文对比 + 匹配 + 生成 |
| 二 | 图像塔 + Q-Former | 线性层 + LLM | 图文生成 |

**第二阶段的重要结论**：论文发现**一个线性层就够**，不需要复杂的适配器。这直接启发了 LLaVA 的单层投影。

### 4.3 token 预算对比

| 模型 | 视觉 token 数 | 说明 |
| --- | --- | --- |
| BLIP-2 | 32 | Q-Former 压缩 |
| LLaVA-1.5 | 576 | ViT-L/14-336，全量 patch |
| Qwen-VL | 256–1280 | 动态分辨率 |
| Chameleon | 1024 | 512×512 离散码 |

**32 vs 576，差 18 倍。** 这直接影响：

- 上下文能放几张图；
- KV cache 大小；
- prefill 时间。

---

## 5. LLaVA：把视觉 token 拼进序列

### 5.1 一句话结构

```text
图像 → CLIP ViT → 特征 (576, 1024)
     → 线性投影 (1024 → 4096)
     → 576 个视觉 token
     → 拼在文本 token 前面
     → 冻结 LLM 生成
```

**注意**：这里**没有交叉注意力**。LLaVA 是“把视觉 token 当作文本 token 拼进去”，属于早期/连接式融合。用交叉注意力的是 Flamingo 和 BLIP-2 的第一阶段。

### 5.2 两阶段训练

| 阶段 | 训练什么 | 数据 | 目的 |
| --- | --- | --- | --- |
| 一 | 只训投影层 | 595K 图文对 | 对齐视觉与语言空间 |
| 二 | 投影 + LLM | 158K 指令数据 | 学会回答问题 |

第二阶段的数据构成：

| 类型 | 数量 | 作用 |
| --- | --- | --- |
| 对话 | 58K | 多轮问答 |
| 详细描述 | 23K | 长文本生成 |
| 复杂推理 | 77K | 需要推理的问答 |

### 5.3 KV cache 的账

576 个视觉 token，在 32 层、4096 维、bf16 下，KV cache 约：

$$2\times32\times576\times4096\times2\ \text{B}\approx288\ \text{MiB}.$$

**每张图**。放 4 张图就是 1.1 GiB，还没算文本。这就是“多图对话”显存爆炸的原因。

### 5.4 一个容易忽略的细节

LLaVA 的视觉 token 拼在**最前面**，所以：

- 位置编码是连续的，视觉 token 占 0–575；
- 文本从 576 开始；
- 如果做多轮，视觉 token 每轮都要重复吗？**不重复，但 KV cache 要保留**。

这也是为什么多轮多图场景下，KV cache 管理比模型本身更关键。

---

## 6. 原生统一：Chameleon 与 Omni

### 6.1 Chameleon：全部离散化

思路：把图像用 VQ 编码成离散 token，和文本共享一个词表。

- 512×512 图像 → 1024 个 token（每 token 8 bit 码本）；
- 词表 65,536，其中 8,192 给图像码；
- 训练 4.4T 多模态 token；
- 关键技巧：QK-Norm、z-loss 稳定训练。

**代价**：离散化有信息损失，图像生成质量不如扩散模型；训练极贵。

### 6.2 Qwen-Omni：流式与解耦

| 组件 | 作用 |
| --- | --- |
| Thinker | 理解（文本 + 视觉 + 音频） |
| Talker | 生成语音 token |
| Code2wav | 波形合成 |

延迟指标：

| 指标 | 含义 | 量级 |
| --- | --- | --- |
| 首包延迟 | 用户说完到第一个响应 | 200–500 ms |
| 端到端 | 完整回复 | 秒级 |

**关键认知**：低延迟靠**流式 + 解耦**，不是靠模型小。把“理解”和“发声”拆成两个模型，才能边说边想。

### 6.3 token 预算的统一视角

| 模态 | 采样率 | token/秒 |
| --- | --- | --- |
| 文本 | — | 约 3–5 |
| 图像 | 单帧 | 256–1024 |
| 音频 | 12.5–25 Hz | 12.5–25 |
| 视频 | 1 fps | 256–1024 每秒 |

**视频是最贵的**：1 分钟 1 fps、每帧 576 token，就是 34,560 token。这就是为什么视频模型都要做时序压缩。

---

## 7. 训练与推理的工程要点

### 7.1 冻结策略

| 策略 | 可训参数 | 效果 | 成本 |
| --- | --- | --- | --- |
| 只训投影 | 极小 | 对齐 | 最低 |
| 投影 + LLM | 大 | 会答题 | 高 |
| 全量 | 全部 | 上限最高 | 最高 |

**常见误区**：以为“端到端联合反传”一定更好。实际上多数开源实现**冻结 LLM**，只训投影 + 视觉末层。原因是：

1. 视觉 token 只占序列一小部分，全参更新收益有限；
2. 全参更新容易破坏语言能力；
3. 显存与时间成本翻倍。

### 7.2 门控初始化的陷阱

Flamingo 用 $\tanh$ 门控：

$$h'=h+\tanh(\alpha)\cdot f(v).$$

$\alpha=0$ 时 $\tanh(0)=0$，视觉分支完全关闭。**问题是梯度也为 0**，视觉分支永远学不动。

解决办法：初始化时把门控设成非零（例如 1.0），或者用可学习的 bias 打破对称。**照抄“零初始化”会训不动。**

### 7.3 位置编码与 KV cache

多模态推理常见 bug：

| bug | 现象 | 原因 |
| --- | --- | --- |
| RoPE offset 错 | 第二轮回答错乱 | 视觉 token 与文本 token 的位置没对齐 |
| mask 错 | 看到未来 token | causal mask 用了全 1 |
| cache 错 | 越生成越乱 | prefill 与 decode 的 offset 不一致 |

**排查顺序**：先用单轮、单图、短文本验证；再加多轮；再加多图。

---

## 8. 选型：你要哪一种

| 需求 | 选 | 理由 |
| --- | --- | --- |
| 图文问答、成本敏感 | LLaVA 类 | 成熟、开源多、单层投影 |
| 极低 token 预算 | BLIP-2 类 | 32 token 瓶颈 |
| 图像生成 + 理解统一 | Chameleon 类 | 共享词表 |
| 实时语音对话 | Omni 类 | 流式、解耦 |
| 视频理解 | 带时序压缩的模型 | 帧数太多 |

**给 Agent 工程师的建议**：先用 API 的多模态能力验证需求，再考虑自部署。自部署的主要成本不是模型，是**视觉 token 带来的 KV cache 与 prefill 时间**。

---

## 9. 勘误与补充

| 编号 | 位置 | 正文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| M1 | ch19-01 L99 | “融合用 Cross-Attention（如 LLaVA）” | LLaVA 是拼接，不是交叉注意力 | 改为“拼接”；交叉注意力是 Flamingo |
| M2 | ch19-02 全节 | 无 InfoNCE 公式 | 只有口述 | 补 §3.2 |
| M3 | ch19-02 L244 | batch=4、单词当 caption | 假负例严重 | 增大 batch、去重 |
| M4 | ch19-02 源码 | 标题称“训练”，代码无 backward | 名不副实 | 改称前向演示 |
| M5 | ch19-02 L62 | `logit_scale` 初始化后不更新 | 温度学不到 | 加入优化器参数 |
| M6 | ch19-02 L108 | 未提 80 模板 ensemble | 推理效果被低估 | 补 prompt ensemble |
| M7 | ch20-01 L9 | “8.7%”写成“8.7 个百分点” | 口径错误 | 区分相对/绝对 |
| M8 | ch20-01 全节 | 无 token 预算数字 | 无法估算成本 | 补 §4.3 |
| M9 | ch20-01 L76 | 未说明阶段二 LLM 全参更新 | 与“低成本”叙事冲突 | 注明 |
| M10 | ch20-02 L85 | 同段“4.4T”与“约 10T” | 自相矛盾 | 统一为 4.4T |
| M11 | ch20-02 L55 | “GPT-4o 彻底摒弃编码器” | 无公开依据 | 改为“未见公开细节” |
| M12 | ch20-02 L191 | 音频“32 层 Encoder + 8 层 Decoder” | 表述可疑、无引用 | 核对原文 |
| M13 | ch20-02 L179 | 232 ms 与表 234/547 ms 混用 | 口径不同 | 标注冷启动/稳态 |
| M14 | ch20-03 L797 | “729→64 token” | 实际 196 patch、配置 49 | 按模型核对 |
| M15 | ch20-03 L553 | 称解冻 LLM 骨干 | 代码冻结、`lr_llm=0` | 以代码为准 |
| M16 | ch20-03 L857 | `tanh(0)=0` 导致纯文本起点 | 代码强制 `img_gate=1` | 补打破死锁 |
| M17 | ch20-03 L1219 | 称图文特征离线固化 | 实际在线提特征 | 按代码为准 |
| M18 | ch20-03 L1033 | attention 伪码断裂 | 无法运行 | 用仓库实现 |
| M19 | ch20-03 rope | 无 offset 参数 | prefill/decode 错位 | 加 position offset |
| M20 | ch19/ch20 多处 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |

---

## 10. 自测

**1. 224×224、patch 16，多少 token？**

$224^2/16^2=196$，加 CLS 是 197。

**2. 为什么 ViT 高分辨率特别贵？**

注意力计算量随 token 数平方增长，token 数随面积增长，合计四次方。

**3. CLIP 的负样本从哪来？**

同一 batch 内的其它图文对。所以 batch 越大，对比信号越强。

**4. 温度 0.07 意味着什么？**

相似度被放大 $1/0.07\approx14.3$ 倍，softmax 更尖锐，更关注最难负样本。

**5. BLIP-2 的 32 个 query 有什么好处和坏处？**

好处是 token 预算固定、便宜；坏处是信息瓶颈，细节丢失。

**6. LLaVA 为什么不用交叉注意力？**

它把视觉 token 拼进文本序列，复用 LLM 的自注意力；结构更简单，也更容易复用现有 LLM。

**7. 576 个视觉 token 的 KV cache 有多大？**

32 层、4096 维、bf16，约 288 MiB/图。

**8. 多模态推理第二轮出错，先查什么？**

RoPE offset 与 KV cache 的位置对齐。

**9. 为什么视频模型一定要做时序压缩？**

1 分钟 1 fps、每帧 576 token 就是 3.4 万 token，上下文和算力都扛不住。

**10. 门控初始化为 0 会怎样？**

$\tanh(0)=0$，视觉分支输出为 0，梯度也为 0，永远学不动。

---

## 11. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| patch 数 | $HW/P^2$ | 224/16 → 196 |
| ViT 注意力 | $O(N^2d)$ | 分辨率是四次方成本 |
| CLIP 相似度 | $\tau\,v^\top t$ | 先归一化 |
| CLIP 温度 | 0.07 | $\tau=\log(1/0.07)$ |
| InfoNCE | 对称 CE | batch 内负样本 |
| BLIP-2 token | 32 | Q-Former |
| LLaVA token | 576 | ViT-L/14-336 |
| 视觉 KV cache | $2LNTd$ | 576 token 约 288 MiB |
| Chameleon 图像 | 1024 token | 512×512 |
| 音频 token | 12.5–25 Hz | 8× 下采样 |
| 门控 | $h+\tanh(\alpha)f(v)$ | $\alpha$ 不能为 0 |

---

## 12. 参考

1. Dosovitskiy, A. et al. An Image is Worth 16x16 Words. 2020. <https://arxiv.org/abs/2010.11929>
2. Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision. 2021. <https://arxiv.org/abs/2103.00020>
3. Li, J. et al. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. 2023. <https://arxiv.org/abs/2301.12597>
4. Liu, H. et al. Visual Instruction Tuning (LLaVA). 2023. <https://arxiv.org/abs/2304.08485>
5. Chameleon Team. Chameleon: Mixed-Modal Early-Fusion Foundation Models. 2024. <https://arxiv.org/abs/2405.09818>
6. Alayrac, J.-B. et al. Flamingo: a Visual Language Model for Few-Shot Learning. 2022. <https://arxiv.org/abs/2204.14198>
