# 第 9 章：参数高效微调，PEFT 与 LoRA

> **对应 base-llm**：`docs/chapter11/01_PEFT.md`（158 行）、`02_lora.md`（377 行）、`03_peft_lora.md`（393 行）、`04_qwen2.5_qlora.md`（607 行）
>
> **对应 Happy-LLM**：`第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学` §8（本征维度、秩、合并、QLoRA）
>
> **一句话**：全量微调贵在**优化器状态**，不在参数本身。LoRA 用低秩增量把可训练参数压到 0.1%–1%，QLoRA 再把冻结的基座压到 4 bit。两步合起来让 7B 在单张 24G 卡上可训——但代价是**你放弃了大部分容量**，得知道什么时候够、什么时候不够。

---

## 1. 概念：为什么要 PEFT

### 1.1 先把成本账算清楚

混合精度 + Adam 训练，每参数约 16 字节：

| 项 | 字节 | 7B 模型 |
| --- | --- | --- |
| bf16 权重 | 2 | 14 GB |
| bf16 梯度 | 2 | 14 GB |
| fp32 主权重 | 4 | 28 GB |
| Adam 一阶动量 $m$ | 4 | 28 GB |
| Adam 二阶动量 $v$ | 4 | 28 GB |
| **合计** | **16** | **112 GB** |

还没算激活。所以 7B 全量微调至少需要 4 张 80G，或者用 ZeRO。**可训练参数只占 2/16，剩下 14 字节是为了“更新”而存在的。** 这就是 PEFT 的切入点。

### 1.2 三条路线

| 路线 | 代表 | 改什么 | 可训比例 | 推理开销 |
| --- | --- | --- | --- | --- |
| 加模块 | Adapter、LoRA | 层间/权重旁插小模块 | 0.1%–5% | Adapter 有，LoRA 可合并为零 |
| 加提示 | Prompt/P-Tuning v2 | 前缀向量 | 0.01%–3% | 占上下文 |
| 改权重 | BitFit、IA³ | 只训 bias 或缩放 | <0.1% | 无 |

**LoRA 之所以成为默认**：训练完可以 `merge_and_unload()`，把 $BA$ 加回 $W_0$，推理**零额外延迟**。这是 Adapter 和 Prompt 都做不到的。

---

## 2. 机制：LoRA 的数学

### 2.1 低秩假设

对线性层 $W_0\in\mathbb{R}^{d\times k}$，全量微调学的是 $\Delta W$，参数量 $dk$。LoRA 假设：

$$\Delta W=BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll\min(d,k).$$

前向：

$$h=W_0x+\frac{\alpha}{r}BAx.$$

| 符号 | 含义 | 典型值 |
| --- | --- | --- |
| $r$ | 秩，决定容量 | 8、16、64 |
| $\alpha$ | 缩放常数 | $2r$（即 $\alpha/r=2$） |
| $B$ | 升维矩阵 | 初始化为 0 |
| $A$ | 降维矩阵 | 高斯初始化 |

### 2.2 参数量手算

以 $d=k=4096$、$r=8$ 为例：

$$N_{\text{LoRA}}=r(d+k)=8\times(4096+4096)=65{,}536.$$

全量是 $4096^2=16{,}777{,}216$，比例：

$$\frac{65{,}536}{16{,}777{,}216}=0.39\%.$$

**注意这是“单层”比例。** 整个 7B 模型如果只对 $q,v$ 加 LoRA，实际可训比例约 **0.08%**；如果对所有线性层加，约 **0.5%–1%**。正文里“0.1%–3%”和“<1%”两个数字说的是不同配置，不矛盾，但必须说清。

### 2.3 为什么缩放是 $\alpha/r$

如果直接写 $BAx$，改 $r$ 会改变增量量级：$r$ 越大，$BA$ 元素越多，累加后方差越大。乘以 $\alpha/r$ 后，有效学习率与 $r$ 解耦，**换 $r$ 不用重新调 lr**。这是工程约定，不是理论必然。

### 2.4 为什么 $B$ 初始化为 0

训练开始时 $\Delta W=BA=0$，模型输出与基座**完全一致**，叫“零扰动启动”：

- 好处：不会一上来就破坏预训练能力；
- 代价：$B=0$ 时 $A$ 的梯度也为 0（因为 $\partial L/\partial A=B^\top(\cdot)$），第一步只有 $B$ 在动。

所以常见写法是 $A$ 高斯、$B$ 零。反过来在数学上等价，只是梯度路径不同。

### 2.5 该加在哪些层

这是最容易照抄错的地方。**结论不是“只加注意力”，而是“分散加到多个矩阵，比单个矩阵堆大 rank 更划算”。**

原论文消融（GPT-3 175B，相同参数预算）：

| 配置 | WikiSQL |
| --- | --- |
| 只 $W_q$，$r=8$ | 70.4 |
| 只 $W_q,W_v$，$r=4$ | 70.0 |
| $W_q,W_k,W_v,W_o$，$r=2$ | 70.4 |
| 全部（含 FFN），$r=1$ | 73.7 |

**铺开到更多矩阵更好**；但“只加 $q,v$”也常用，因为它最省、最稳，适合风格微调。

实践中按模型结构选：

| 模型 | 常见 target |
| --- | --- |
| LLaMA/Qwen | `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj` |
| GPT-2 | `c_attn`、`c_proj`、`c_fc` |
| Pythia | `query_key_value`、`dense`、`dense_h_to_4h`、`dense_4h_to_h` |
| BERT | `query`、`key`、`value`、`dense` |

**坑**：peft 的 `target_modules` 是**按名字后缀精确匹配**的。写 `dense` 只会命中名字以 `dense` 结尾的层，不会命中 `dense_h_to_4h`。这就是为什么正文说“加了 FFN”，实际只训了 attention 的 `dense`，可训比例只有 0.28%。

### 2.6 AdaLoRA：把 rank 花在刀刃上

固定 rank 的问题是所有层给同样的 $r$，但有些层根本不需要。AdaLoRA 把 $\Delta W$ 写成 SVD 形式：

$$\Delta W=P\Lambda Q^\top,$$

$P\in\mathbb{R}^{d\times r}$、$Q\in\mathbb{R}^{k\times r}$ 正交，$\Lambda=\mathrm{diag}(\lambda_1,\dots,\lambda_r)$。每个三元组的重要性分数：

$$S_{k,i}=\left|\lambda_i\right|\cdot\left(\lVert P_{:,i}\rVert_2^2+\lVert Q_{:,i}\rVert_2^2\right).$$

按 $S$ 排序，把预算分给重要的三元组，不重要的置零。总量遵循三次方预算曲线：

$$b^{(t)}=b^{(0)}+(b^{(T)}-b^{(0)})\left(1-\frac{t}{T}\right)^3.$$

**读法**：训练初期探索大 rank，后期快速收缩。三次方让前期几乎不收缩、后期收得很快。

**工程代价**：多了一次 SVD 式参数化，训练变慢；重要性估计本身有噪声。**除非你明确知道某些层冗余，普通微调不必上 AdaLoRA。**

### 2.7 QLoRA：把基座压到 4 bit

| 技术 | 解决什么 | 省多少 |
| --- | --- | --- |
| NF4 | 4-bit 权重表示 | 权重从 2 字节降到 0.5 字节 |
| 双量化 | 再压 scale 本身 | 每参数再省约 0.37 bit |
| 分页优化器 | 显存峰值 OOM | 峰值时换出到 CPU |

**NF4 为什么不是普通 INT4**：普通 INT4 均匀布点，但神经网络权重近似正态分布，均匀量化会把大量概率质量堆在中间几个格子，两端浪费。NF4 按**分位数**布点，让每个格子承载相同概率质量 $1/16$：

$$q_i=\frac{1}{2}\left(Q_X\!\left(\frac{i}{2^k+1}\right)+Q_X\!\left(\frac{i+1}{2^k+1}\right)\right),\quad i=0,\dots,2^k-1.$$

$Q_X$ 是标准正态分位函数；$k=4$ 时用 17 个分位点切出 16 个格子，代表值取相邻分位点中点。**直觉**：中间密、两边疏。

**双量化的字节账**：第一层每 64 个权重共享一个 fp32 scale，即 $32/64=0.5$ bit；第二层每 256 个 scale 再共享一个 fp32 常数，且每个 scale 量化成 8 bit：

$$\frac{8}{64}+\frac{32}{64\times256}=0.125+0.00195=0.127\ \text{bit}.$$

合计 $4+0.127=4.127$ bit/param，7B：

$$\frac{7\times10^9\times4.127}{8}\approx3.61\ \text{GB}.$$

对比全量微调的 112 GB，**只是它的 3%**。这就是单卡 24G 能微调 7B 的原因。

---

## 3. 落地：peft 与 Qwen2.5 QLoRA

### 3.1 peft 最小骨架

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

输出应类似：

```text
trainable params: 8,388,608 || all params: 7,250,000,000 || trainable%: 0.1157
```

**如果比例是 0.08%，说明只命中了 $q,v$；如果 1% 以上，说明 embedding 或 lm_head 也被算进去了。** 先看这个数，再开训。

### 3.2 保存、加载与合并

```python
model.save_pretrained("lora-out")      # 只存 adapter，几 MB 到几十 MB
```

```python
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(base_id)
model = PeftModel.from_pretrained(base, "lora-out")
model = model.merge_and_unload()       # 合并，推理零开销
```

**合并前先确认**：合并后不能再拆回去做多 adapter 服务。生产环境如果要多租户，保留未合并版本。

### 3.3 Qwen2.5 QLoRA 的关键配置

```python
from transformers import BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

| 参数 | 作用 | 常见错误 |
| --- | --- | --- |
| `load_in_4bit` | 基座 4-bit | 与全量训练混用 |
| `quant_type="nf4"` | 正态分位量化 | 用 `fp4`，掉点更多 |
| `double_quant` | 压 scale | 省得不多但几乎无损 |
| `compute_dtype` | 计算精度 | 用 fp16 容易 NaN |

**训练前必须调用**：

```python
from peft import prepare_model_for_kbit_training
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
```

`prepare_model_for_kbit_training` 会把 LayerNorm 转 fp32、打开梯度检查点；`use_cache=False` 避免与检查点冲突。

### 3.4 数据与 collator

```python
def collate_fn(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id
    )
    attention_mask = input_ids.ne(pad_id).long()
    labels = input_ids.clone()
    labels[labels == pad_id] = -100
    return {"input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels}
```

**坑 1：collator 忘了 `attention_mask`。** 没有 mask，padding 位置会参与注意力，短样本被 pad 稀释。这个 bug 不报错，只让效果莫名其妙地差。

**坑 2：lr 太高。** 7B LoRA 常规是 $1\times10^{-4}$ 到 $2\times10^{-4}$；正文用 $1\times10^{-3}$，配 183 条数据、4 个 epoch，**必然背题**。判断方法：训练 loss 降到 0.1 以下、验证 loss 上升，就是过拟合。

**坑 3：target_modules 与模型不匹配。** 先打印再决定：

```python
for name, _ in model.named_modules():
    if "proj" in name or "dense" in name:
        print(name)
```

**坑 4：模板不一致。** 训练用 ChatML，推理用 Alpaca，模型会输出格式错乱。训练和推理必须同一个 `template`。

**坑 5：把 LoRA 当“学知识”。** LoRA 改的是“怎么做”（风格、格式、任务模式），很难注入“知道什么”（事实）。要注入知识，用 RAG 或继续预训练。

---

## 4. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| PEFT 技术谱系、Adapter/Prefix/P-Tuning | base-llm ch11-01（本章 §1） |
| LoRA 公式、AdaLoRA、QLoRA | base-llm ch11-02（本章 §2） |
| peft 库用法、Qwen2.5 实战 | base-llm ch11-03、04（本章 §3） |
| 本征维度与本征秩、秩的三视角、合并后仍满秩 | `第六章 补充资料` §8 |
| LoRA 显存账与 SFT 训练工程 | `第六章 补充资料` §7–§8 |

**建议**：公式看本章 §2 和 Happy-LLM §8，工程看本章 §3。

---

## 5. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C9-1 | ch11-01 L26/L142 | 可训 <1% 与 P-Tuning 0.1%–3% | 两个口径混用 | 说明是不同方法、不同配置 |
| C9-2 | ch11-01 L78 | “超过 100 亿即追平” | 论文是 11B 单点 | 改为“11B 量级可追平” |
| C9-3 | ch11-01 L9 | 全量微调“数百 GB” | 低估千亿模型（TB 级） | 按 16 字节/参数算 |
| C9-4 | ch11-02 L61 | “仅注意力最优” | 与自身表格矛盾 | 改为“分散多矩阵更优” |
| C9-5 | ch11-02 L118 | “r=1 有竞争力” | 只对部分配置成立 | 注明配置 |
| C9-6 | ch11-02 L49 | 省 10,000× | 未标 175B/r=4 | 补条件 |
| C9-7 | ch11-02 L348 | 双量化 0.127 bit | 漏二级 block=256 | 补公式 |
| C9-8 | ch11-03 L75/L85 | 说勿用 8bit，代码又用 | 表述矛盾 | 说明是“别作顶层参数” |
| C9-9 | ch11-03 L140 | “0.10.0 起替代” | 实际 v0.4 就有 | 改版本号 |
| C9-10 | ch11-03 L170 | 称命中 FFN | 实际只命中 attention | 按后缀匹配规则核对 |
| C9-11 | ch11-03 L279 | `evaluation_strategy` | 新版改名 | 用 `eval_strategy` |
| C9-12 | ch11-04 L67 | 要求 target 含 FFN | 代码只取 `q_proj,v_proj` | 统一配置 |
| C9-13 | ch11-04 L439 | 称用 PagedAdamW | 代码是 `adamw_torch` | 改文档或代码 |
| C9-14 | ch11-04 collator | 无 `attention_mask` | pad 参与注意力 | 补 mask |
| C9-15 | ch11-04 L525 | lr 1e-3、4 epoch | 183 条数据必过拟合 | 降到 1e-4–2e-4 |
| C9-16 | ch11 多处 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |

---

## 6. 练习

**1. 7B 全量微调为什么需要 112 GB？**

16 字节/参数 = bf16 权重 2 + 梯度 2 + fp32 主权重 4 + Adam $m,v$ 各 4。

**2. LoRA 的 $r=16$、$d=k=4096$，单层多少参数？**

$16\times(4096+4096)=131{,}072$，是全量 16.7M 的 0.78%。

**3. 为什么 $\alpha/r$ 这个缩放存在？**

让有效增量与 $r$ 解耦，换 rank 不用重调学习率。

**4. NF4 与 INT4 的区别？**

NF4 按正态分位数布点，每格概率质量相同；INT4 均匀布点，对正态权重浪费动态范围。

**5. 双量化省了多少？**

从 0.5 bit/param 降到 0.127 bit/param，7B 约省 0.3 GB。

**6. 为什么 QLoRA 只能用 LoRA，不能全量？**

基座是 NF4，梯度无法在 4-bit 上稳定更新；LoRA 参数保持 BF16，才有可训练的高精度路径。

**7. target_modules 写 `dense` 会命中 `dense_h_to_4h` 吗？**

不会。peft 按名字后缀精确匹配，`dense_h_to_4h` 不以 `dense` 结尾。

**8. 训练 loss 降到 0.05、验证 loss 上升，说明什么？**

过拟合。降 lr、减 epoch、加 dropout 或增数据。

**9. LoRA 为什么适合多租户部署？**

adapter 很小，可以共享一份基座，按请求路由不同 adapter；合并后则失去这个能力。

**10. 合并 LoRA 后还能继续训练多个 adapter 吗？**

不能。合并后的权重是单一模型，adapter 已被吸收；要多租户需保留未合并版本。

---

## 7. 四视角补遗：数学、工程、代码、历史

> LoRA 的公式只有一行，难的是“加在哪、加多大、什么时候合并”。这一节把这三问补上。

### 7.1 数学：三行账

**全量训练字节数**：

$$M_{\text{train}}=N\left(2+2+4+4+4\right)=16N.$$

**LoRA 单层参数**：

$$N_{\text{LoRA}}=r(d+k).$$

**手算**：$d=k=4096$、$r=16$，$16\times8192=131{,}072$；全量 $4096^2=16{,}777{,}216$，比例 $0.78\%$。

**缩放的作用**：

$$\Delta W=\frac{\alpha}{r}BA.$$

$\alpha=2r$ 时系数为 2；换成 $r=32$、$\alpha=64$ 时系数仍是 2，**有效学习率不变**。这就是“换 rank 不用重调 lr”的由来。

**NF4 的分位点**：把标准正态分成 16 个等概率区间，代表值取中点。双量化再压 scale：

$$b_{\text{eff}}=4+\frac{8}{64}+\frac{32}{64\times256}=4.127\ \text{bit}.$$

### 7.2 工程：三个选择

| 选择 | 省 | 代价 |
| --- | --- | --- |
| 只加 $q,v$ | 参数最少、最稳 | 容量小，风格微调够用 |
| 加全部线性层 | 表达强 | 参数约 1%，显存与时间上升 |
| 合并权重 | 推理零开销 | 失去多 adapter 能力 |

**多租户的正确姿势**：保留一份基座 + 多个 adapter，按请求路由；**不要**为每个客户合并一份 7B。

### 7.3 代码：先打印再训练

```python
model.print_trainable_parameters()
# trainable params: 8,388,608 || all params: 7,250,000,000 || trainable%: 0.1157
```

```python
from peft import prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
```

**三个数字判读**：`0.08%` 左右通常只命中了 $q,v$；`0.3%–0.6%` 是加了 FFN；`>2%` 说明 embedding 或 `lm_head` 被算进去了。先看这个数，再决定要不要开训。

### 7.4 历史：五年四步

| 年份 | 工作 | 关键点 |
| --- | --- | --- |
| 2019 | Houlsby Adapter | 层间插小模块，有推理开销 |
| 2021 | Prefix/P-Tuning | 只训前缀向量，占上下文 |
| 2021 | LoRA | 低秩增量，可合并 |
| 2022 | IA³ | 只学缩放向量 |
| 2023 | QLoRA | NF4 + 双量化 + 分页优化器 |
| 2024 | DoRA | 权重分解为幅度与方向 |

**读法**：PEFT 的演化方向是“可训参数越来越少，推理开销越来越小”。LoRA 之所以成为默认，是因为它同时满足这两条，还能合并。

---

## 8. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| 全量字节 | 16 B/param | bf16 + Adam |
| LoRA 参数 | $r(d+k)$ | 单层 |
| LoRA 前向 | $W_0x+\frac{\alpha}{r}BAx$ | $\alpha=2r$ 常见 |
| 初始化 | $A\sim\mathcal{N}$，$B=0$ | 零扰动 |
| NF4 格点 | 正态分位中点 | 16 格 |
| 双量化 | $8/64+32/(64\times256)$ | 0.127 bit |
| QLoRA 7B | 约 3.6 GB 基座 | 加激活 8–14 GB |
| LoRA lr | $1\text{e-}4$ 到 $2\text{e-}4$ | 7B |
| 合并 | `merge_and_unload()` | 推理零开销 |

---

## 9. 参考

1. Hu, E. et al. LoRA: Low-Rank Adaptation of Large Language Models. 2021. <https://arxiv.org/abs/2106.09685>
2. Zhang, Q. et al. AdaLoRA. 2023. <https://arxiv.org/abs/2303.10512>
3. Dettmers, T. et al. QLoRA. 2023. <https://arxiv.org/abs/2305.14314>
4. peft 文档：<https://huggingface.co/docs/peft>
