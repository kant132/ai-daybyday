# Base LLM 补充 02：PEFT、LoRA 与 QLoRA，从公式到 LLaMA-Factory

> **对应章节**：ch11（PEFT、LoRA、peft 实战、Qwen2.5 QLoRA）、ch12（RLHF、LLaMA-Factory）
>
> **一句话**：全量微调贵在**优化器状态**，不在参数本身。LoRA 用低秩增量把可训练参数压到 0.1%–1%，QLoRA 再把冻结的基座压到 4 bit。这两步合起来，让 7B 模型能在单张 24G 卡上微调——但代价是**你放弃了大部分容量**，得知道什么时候够、什么时候不够。

---

## 0. 先把成本账算清楚

### 0.1 全量微调到底贵在哪

混合精度 + Adam 训练，每参数 16 字节：

| 项 | 字节 | 7B 模型 |
| --- | --- | --- |
| bf16 权重 | 2 | 14 GB |
| bf16 梯度 | 2 | 14 GB |
| fp32 主权重 | 4 | 28 GB |
| Adam 一阶动量 $m$ | 4 | 28 GB |
| Adam 二阶动量 $v$ | 4 | 28 GB |
| **合计** | **16** | **112 GB** |

还没算激活。所以 7B 全量微调至少需要 4 张 80G，或者用 ZeRO。**注意：可训练参数只占 2/16，剩下 14 字节是为了“更新”而存在的。** 这就是 PEFT 的切入点。

### 0.2 PEFT 的三条路线

| 路线 | 代表 | 改什么 | 可训比例 | 推理开销 |
| --- | --- | --- | --- | --- |
| 加模块 | Adapter、LoRA | 在层间/权重旁插小模块 | 0.1%–5% | Adapter 有，LoRA 可合并为零 |
| 加提示 | Prompt/P-Tuning v2 | 前缀向量 | 0.01%–3% | 占上下文 |
| 改权重 | BitFit、IA³ | 只训 bias 或缩放 | <0.1% | 无 |

**LoRA 之所以成为默认**：训练完可以 `merge_and_unload()`，把 $BA$ 加回 $W_0$，推理**零额外延迟**。这是 Adapter 和 Prompt 都做不到的。

---

## 1. LoRA 的数学

### 1.1 低秩假设

对一个线性层 $W_0\in\mathbb{R}^{d\times k}$，全量微调学的是 $\Delta W$，参数量 $dk$。LoRA 假设：

$$\Delta W = BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll\min(d,k).$$

前向：

$$h = W_0x + \frac{\alpha}{r}BAx.$$

| 符号 | 含义 | 典型值 |
| --- | --- | --- |
| $r$ | 秩，决定容量 | 8、16、64 |
| $\alpha$ | 缩放常数 | $2r$（即 $\alpha/r=2$） |
| $B$ | 降维后的升维矩阵 | 初始化为 0 |
| $A$ | 降维矩阵 | 高斯初始化 |

### 1.2 参数量：手算

以 $d=k=4096$、$r=8$ 为例：

$$N_{\text{LoRA}} = r(d+k) = 8\times(4096+4096)=65{,}536.$$

全量是 $4096^2=16{,}777{,}216$。比例：

$$\frac{65{,}536}{16{,}777{,}216}=0.39\%.$$

**注意这个 0.39% 是“单层”比例。** 整个 7B 模型如果只对 $q,v$ 两层加 LoRA，实际可训比例约 **0.08%**；如果对所有线性层加，约 **0.5%–1%**。正文里“0.1%–3%”和“<1%”两个数字说的是不同配置，不矛盾，但必须说清。

### 1.3 为什么缩放是 $\alpha/r$

如果直接写 $BAx$，改 $r$ 会改变增量的量级：$r$ 越大，$BA$ 的元素越多，累加后方差越大。乘以 $\alpha/r$ 后，有效学习率与 $r$ 解耦，**换 $r$ 不用重新调 lr**。这是纯工程约定，不是理论必然。

### 1.4 为什么 $B$ 初始化为 0

训练开始时 $\Delta W=BA=0$，模型输出与基座**完全一致**。这叫“零扰动启动”：

- 好处：不会一上来就把预训练能力破坏掉；
- 代价：$B=0$ 时 $A$ 的梯度也为 0（因为 $\partial L/\partial A = B^\top(\cdot)$），第一步只有 $B$ 在动。

所以常见写法是 $A$ 高斯、$B$ 零。反过来（$A=0,B$ 高斯）在数学上等价，只是梯度路径不同。

### 1.5 该加在哪些层

这是最容易照抄错的地方。**结论不是“只加注意力”，而是“分散加到多个矩阵，比单个矩阵堆大 rank 更划算”。**

原论文的消融（GPT-3 175B）：

| 配置 | 可训参数 | WikiSQL |
| --- | --- | --- |
| 只 $W_q$，$r=8$ | 0.35M | 70.4 |
| 只 $W_q,W_v$，$r=4$ | 0.35M | 70.0 |
| $W_q,W_k,W_v,W_o$，$r=2$ | 0.35M | 70.4 |
| 全部（含 FFN），$r=1$ | 0.35M | 73.7 |

**在相同参数预算下，铺开到更多矩阵更好。** 但“只加 $q,v$”也常用，因为它最省、最稳，适合风格微调。

实践中按模型结构选：

| 模型 | 常见 target |
| --- | --- |
| LLaMA/Qwen | `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj` |
| GPT-2 | `c_attn`、`c_proj`、`c_fc` |
| Pythia | `query_key_value`、`dense`、`dense_h_to_4h`、`dense_4h_to_h` |
| BERT | `query`、`key`、`value`、`dense` |

**坑**：peft 的 `target_modules` 是**按名字后缀精确匹配**的。写 `dense` 只会命中名字以 `dense` 结尾的层，不会命中 `dense_h_to_4h`。这就是为什么正文说“加了 FFN”，实际只训了 attention 的 `dense`，可训比例只有 0.28%。

### 1.6 分布式 LoRA

如果多个 adapter 要同时服务，有两种做法：

| 方式 | 做法 | 成本 |
| --- | --- | --- |
| 多副本 | 每个 adapter 一份基座 | 显存 × N |
| 批内路由 | 按请求选 adapter，共享基座 | 需要 kernel 支持 |
| 合并 | 每个 adapter 合并成独立权重 | 存储 × N |

vLLM 的 multi-LoRA 走的是第二种，把 adapter 当“额外的一层矩阵”在 kernel 里加。**这也是为什么部署时更愿意保留未合并的 adapter。**

---

## 2. AdaLoRA：把 rank 花在刀刃上

固定 rank 的问题：所有层给同样的 $r$，但有些层根本不需要。AdaLoRA 把 $\Delta W$ 写成 SVD 形式：

$$\Delta W = P\Lambda Q^\top,$$

$P\in\mathbb{R}^{d\times r}$、$Q\in\mathbb{R}^{k\times r}$ 正交，$\Lambda=\mathrm{diag}(\lambda_1,\dots,\lambda_r)$。

每个三元组的重要性分数：

$$S_{k,i}=\left|\lambda_i\right|\cdot\left(\lVert P_{:,i}\rVert_2^2+\lVert Q_{:,i}\rVert_2^2\right).$$

按 $S$ 排序，把预算分给重要的三元组，不重要的置零。总量遵循三次方预算曲线：

$$b^{(t)}=b^{(0)}+(b^{(T)}-b^{(0)})\left(1-\frac{t}{T}\right)^3.$$

**读法**：训练初期探索大 rank，后期快速收缩。三次方让前期几乎不收缩、后期收得很快。

**工程代价**：多了一次 SVD 式的参数化，训练变慢；而且重要性估计本身有噪声。**除非你明确知道某些层冗余，普通微调不必上 AdaLoRA。**

---

## 3. QLoRA：把基座压到 4 bit

### 3.1 三件套

| 技术 | 解决什么 | 省多少 |
| --- | --- | --- |
| NF4 | 4-bit 权重表示 | 权重从 2 字节降到 0.5 字节 |
| 双量化 | 再压 scale 本身 | 每参数再省约 0.37 bit |
| 分页优化器 | 显存峰值 OOM | 峰值时换出到 CPU |

### 3.2 NF4 为什么不是普通 INT4

普通 INT4 是均匀量化，每个区间宽度相同。但神经网络权重近似正态分布，**均匀量化会把大量概率质量堆在中间几个格子，两端浪费**。

NF4（4-bit NormalFloat）按**分位数**布点，让每个格子承载相同的概率质量 $1/16$：

$$q_i=\frac{1}{2}\left(Q_X\!\left(\frac{i}{2^k+1}\right)+Q_X\!\left(\frac{i+1}{2^k+1}\right)\right),\quad i=0,\dots,2^k-1.$$

- $Q_X$ 是标准正态的分位函数；
- $k=4$ 时，用 17 个分位点切出 16 个格子；
- 每个格子的代表值取相邻分位点的中点。

**直觉**：中间密、两边疏。因为中间权重大概多，需要更细的分辨率；极端值少，粗一点没关系。

### 3.3 双量化的字节账

第一层：每 64 个权重共享一个 fp32 scale → 每参数 $32/64=0.5$ bit。

第二层：每 256 个 scale 再共享一个 fp32 常数，且每个 scale 本身量化成 8 bit → 每参数

$$\frac{8}{64}+\frac{32}{64\times256}=0.125+0.00195=0.127\ \text{bit}.$$

合计：$4+0.127=4.127$ bit/param。7B 模型：

$$\frac{7\times10^9\times4.127}{8}\approx3.61\ \text{GB}.$$

对比全量微调的 112 GB，**只是它的 3%**。这就是单卡 24G 能微调 7B 的原因。

### 3.4 QLoRA 的显存分解

| 项 | 7B 约值 | 说明 |
| --- | --- | --- |
| NF4 基座 | 3.6 GB | 冻结 |
| LoRA 参数 | 0.05–0.2 GB | $r=16$ |
| LoRA 梯度 | 同参数 | 很小 |
| 优化器状态 | 4× 参数 | 只针对 LoRA |
| 激活 | 2–8 GB | 随 batch 与序列长度 |
| **合计** | **8–14 GB** | 24G 卡可跑 |

**注意**：激活是变量。序列 2048、batch 4 时，激活可能比基座还大。真正 OOM 时先降序列长度。

---

## 4. RLHF 与 DPO：为什么 DPO 更省

### 4.1 RLHF 的目标

$$\max_{\pi}\ \mathbb{E}_{x,\,y\sim\pi}\left[r(x,y)\right]-\beta\,\mathrm{KL}\!\left(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\right).$$

| 符号 | 含义 |
| --- | --- |
| $r$ | 奖励模型打分 |
| $\pi_{\text{ref}}$ | 参考模型（SFT 后的基座） |
| $\beta$ | KL 惩罚强度，越大越保守 |

第一项让模型拿高分，第二项防止它跑偏到“刷分”的分布外区域。

### 4.2 从最优解到 DPO

这个目标有解析最优解：

$$\pi^{*}(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).$$

反解出奖励：

$$r(x,y)=\beta\log\frac{\pi^{*}(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$

Bradley-Terry 模型说人类偏好概率是：

$$P(y_w\succ y_l\mid x)=\sigma\!\left(r(x,y_w)-r(x,y_l)\right).$$

代入后 $Z(x)$ 相消，得到：

$$P(y_w\succ y_l\mid x)=\sigma\!\left(\beta\log\frac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right).$$

损失：

$$\mathcal{L}_{\text{DPO}}=-\log\sigma\!\left(\beta\left[\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)}-\log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}\right]\right).$$

**关键洞察**：奖励模型被消掉了。你只需要 policy 和 ref 两个模型，直接对偏好对做二分类。

### 4.3 手算一个样本

设 $\beta=0.1$，chosen 的 log ratio 是 $0.20$，rejected 是 $-0.10$。

$$\text{margin}=0.1\times(0.20-(-0.10))=0.03.$$

$$\sigma(0.03)=\frac{1}{1+e^{-0.03}}=0.5075.$$

$$\mathcal{L}=-\log 0.5075=0.678.$$

如果 margin 是 $2.0$：

$$\sigma(2)=0.881,\qquad \mathcal{L}=-\log 0.881=0.127.$$

**读法**：margin 为 0 时 loss 是 $0.693$（即 $\log 2$），模型完全没学会区分；margin 越大 loss 越小。

### 4.4 DPO 的四个工程事实

| 事实 | 含义 |
| --- | --- |
| 需要 ref 模型 | 显存约 ×2（ref 可以量化或共享） |
| $\beta$ 默认 0.1 | 小 β 更激进，大 β 更保守 |
| 只看相对差 | chosen 和 rejected 的绝对概率可以同时下降 |
| 容易变长 | 模型发现“长答案 logprob 更负”，于是学会写长 |

**likelihood displacement**：DPO 只约束“chosen 比 rejected 高”，不约束“chosen 本身要高”。训练久了，两个概率都掉，但差值还在扩大。监控时要同时看 chosen 的绝对 logprob。

### 4.5 RLHF、DPO、GRPO 对比

| 方法 | 需要奖励模型 | 需要 ref | 采样 | 适合 |
| --- | --- | --- | --- | --- |
| PPO | 是 | 是 | 在线 | 有稳定 RM、追求上限 |
| DPO | 否 | 是 | 离线 | 有偏好对、快速迭代 |
| GRPO | 规则/模型 | 是 | 在线 | 可验证奖励（数学、代码） |
| KTO | 否 | 是 | 离线 | 只有好坏标签，没有配对 |

DPO 的隐藏成本是**数据**：你需要 (prompt, chosen, rejected) 三元组。没有现成偏好数据时，用强模型生成 + 人工/模型筛选，成本可能高于训练本身。

---

## 5. 实战：peft 与 LLaMA-Factory

### 5.1 peft 最小骨架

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

输出应该类似：

```text
trainable params: 8,388,608 || all params: 7,250,000,000 || trainable%: 0.1157
```

**如果这个比例是 0.08%，说明只命中了 $q,v$；如果是 1% 以上，说明连 embedding 或 lm_head 也被算进去了。** 先看这个数，再开训。

### 5.2 保存与加载

```python
model.save_pretrained("lora-out")      # 只存 adapter，几 MB 到几十 MB
```

加载：

```python
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(base_id)
model = PeftModel.from_pretrained(base, "lora-out")
model = model.merge_and_unload()       # 合并，推理零开销
```

**合并前先确认**：合并后的模型不能再拆回去做多 adapter 服务。生产环境如果要多租户，保留未合并版本。

### 5.3 LLaMA-Factory 的 DPO 配置

正文用 WebUI 截图，没给可复现的 yaml。补一份：

```yaml
stage: dpo
model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct
dataset: dpo_zh_demo
template: qwen
finetuning_type: lora
lora_rank: 8
lora_alpha: 16
lora_target: all

pref_beta: 0.1
pref_loss: sigmoid

per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 5.0e-5
num_train_epochs: 3.0
bf16: true
cutoff_len: 2048
output_dir: saves/qwen2.5-0.5b-dpo
```

启动：

```bash
llamafactory-cli train dpo.yaml
```

| 参数 | 作用 | 常见错误 |
| --- | --- | --- |
| `stage: dpo` | 选 DPO 训练器 | 写成 `sft` 会当普通监督训练 |
| `pref_beta` | KL 强度 | 漏写则用默认，效果不可控 |
| `template` | 对话模板 | 与推理时不一致会掉点 |
| `lora_target: all` | 所有线性层 | 写具体名字可能匹配不到 |
| `bf16` | 数值格式 | Qwen2.5 用 fp16 + bnb 容易 NaN |

**关于“CPU 也能跑 DPO”**：不成立。`bnb` 的 4-bit 需要 CUDA kernel，纯 CPU 路径不支持；`accelerate` 的 4-bit 也没有 CPU 实现。0.5B 用 fp32 在 CPU 上“能跑通流程”，但不是正文那种 4-bit 配置。

---

## 6. 六个必踩的坑

**坑 1：collator 忘了 `attention_mask`。**

```python
# 错：只有 input_ids 和 labels
return {"input_ids": ids, "labels": labels}

# 对：
return {"input_ids": ids, "attention_mask": mask, "labels": labels}
```

没有 mask，padding 位置会参与注意力，短样本被 pad 稀释。这个 bug 不会报错，只会让效果莫名其妙地差。

**坑 2：lr 太高。**

7B LoRA 常规是 $1\times10^{-4}$ 到 $2\times10^{-4}$；正文用 $1\times10^{-3}$，配 183 条数据、4 个 epoch，**必然背题**。判断方法：训练 loss 降到 0.1 以下、验证集 loss 上升，就是过拟合。

**坑 3：target_modules 与模型不匹配。**

不同模型的层名不同。先打印：

```python
for name, _ in model.named_modules():
    if "proj" in name or "dense" in name:
        print(name)
```

再决定写什么。

**坑 4：模板不一致。**

训练用 ChatML，推理用 Alpaca，模型会输出格式错乱。**训练和推理必须用同一个 `template`。**

**坑 5：忘了 `model.config.use_cache = False`。**

训练时开着 KV cache 会与梯度检查点冲突，报错或显存暴涨。推理时再打开。

**坑 6：把 LoRA 当“学知识”。**

LoRA 改的是“怎么做”（风格、格式、任务模式），很难注入“知道什么”（事实）。要注入知识，用 RAG 或继续预训练。

---

## 7. 勘误与补充

| 编号 | 位置 | 正文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| P1 | ch11-01 L26 / L142 | 可训 <1% / P-Tuning 0.1%–3% | 两个口径混用 | 说明是不同方法、不同配置 |
| P2 | ch11-01 L78 | “超过 100 亿即追平” | 论文是 11B 单点 | 改为“11B 量级可追平” |
| P3 | ch11-01 L9 | 全量微调“数百 GB” | 低估千亿模型（TB 级） | 按 16 字节/参数算 |
| P4 | ch11-02 L61 | “仅注意力最优” | 与自身表格矛盾 | 改为“分散多矩阵更优” |
| P5 | ch11-02 L118 | “r=1 有竞争力” | 只对部分配置成立 | 注明配置 |
| P6 | ch11-02 L49 | 省 10,000× | 未标 175B/r=4 | 补条件 |
| P7 | ch11-02 L348 | 双量化 0.127 bit | 漏二级 block=256 | 补公式 |
| P8 | ch11-03 L75/L85 | 说勿用 8bit，代码又用 | 表述矛盾 | 说明是“别作顶层参数” |
| P9 | ch11-03 L140 | “0.10.0 起替代” | 实际 v0.4 就有 | 改版本号 |
| P10 | ch11-03 L170 | 称命中 FFN | 实际只命中 attention | 按后缀匹配规则核对 |
| P11 | ch11-03 L279 | `evaluation_strategy` | 新版改名 | 用 `eval_strategy` |
| P12 | ch11-04 L67 | 要求 target 含 FFN | 代码只取 `q_proj,v_proj` | 统一配置 |
| P13 | ch11-04 L439 | 称用 PagedAdamW | 代码是 `adamw_torch` | 改文档或代码 |
| P14 | ch11-04 collator | 无 `attention_mask` | pad 参与注意力 | 补 mask |
| P15 | ch11-04 L525 | lr 1e-3、4 epoch | 183 条数据必过拟合 | 降到 1e-4–2e-4 |
| P16 | ch12-02 L5 | “CPU 跑通 DPO” | bnb 4-bit 不支持 CPU | 删掉或标注仅流程 |
| P17 | ch12-02 全章 | 无 `pref_beta` 等 | 关键超参缺失 | 用 §5.3 |
| P18 | ch11 多处 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |
| P19 | ch12-01 L178 | KL 项缺 $\sum_t$ | 序列级 log ratio 不等于逐 token KL | 补求和 |
| P20 | ch11-04 L573 | 对过拟合轻描淡写 | 缺早停与验证 | 加 dev 监控 |

---

## 8. 自测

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

**6. DPO 为什么不需要奖励模型？**

BT 模型下的最优策略有解析解，奖励可写成 policy 与 ref 的 log ratio，代入后 $Z(x)$ 相消。

**7. DPO 的 $\beta$ 调大调小分别什么效果？**

大 β 更保守（贴近 ref），小 β 更激进（更追求偏好差）。

**8. 为什么 QLoRA 只能用 LoRA，不能全量？**

基座是 NF4，梯度无法在 4-bit 上稳定更新；LoRA 参数保持 BF16，才有可训练的高精度路径。

**9. target_modules 写 `dense` 会命中 `dense_h_to_4h` 吗？**

不会。peft 按名字后缀精确匹配，`dense_h_to_4h` 不以 `dense` 结尾。

**10. 训练 loss 降到 0.05、验证 loss 上升，说明什么？**

过拟合。降 lr、减 epoch、加 dropout 或增数据。

---

## 9. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| 全量字节 | 16 B/param | bf16 + Adam |
| LoRA 参数 | $r(d+k)$ | 单层 |
| LoRA 前向 | $W_0x+\frac{\alpha}{r}BAx$ | $\alpha=2r$ 常见 |
| 初始化 | $A\sim\mathcal{N}$，$B=0$ | 零扰动 |
| NF4 格点 | 正态分位中点 | 16 格 |
| 双量化 | $8/64+32/(64\times256)$ | 0.127 bit |
| QLoRA 7B | 约 3.6 GB 基座 | 加激活 8–14 GB |
| DPO 损失 | $-\log\sigma(\beta[\Delta_w-\Delta_l])$ | $\Delta=\log\frac{\pi}{\pi_{\text{ref}}}$ |
| $\beta$ 默认 | 0.1 | 越大越保守 |
| LoRA lr | $1\text{e-}4$ 到 $2\text{e-}4$ | 7B |
| DPO lr | $5\text{e-}5$ 量级 | 比 SFT 更低 |

---

## 10. 参考

1. Hu, E. et al. LoRA: Low-Rank Adaptation of Large Language Models. 2021. <https://arxiv.org/abs/2106.09685>
2. Zhang, Q. et al. AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning. 2023. <https://arxiv.org/abs/2303.10512>
3. Dettmers, T. et al. QLoRA: Efficient Finetuning of Quantized LLMs. 2023. <https://arxiv.org/abs/2305.14314>
4. Rafailov, R. et al. Direct Preference Optimization. 2023. <https://arxiv.org/abs/2305.18290>
5. Ouyang, L. et al. Training language models to follow instructions with human feedback. 2022. <https://arxiv.org/abs/2203.02155>
6. peft 文档：<https://huggingface.co/docs/peft>
7. LLaMA-Factory：<https://github.com/hiyouga/LLaMA-Factory>
