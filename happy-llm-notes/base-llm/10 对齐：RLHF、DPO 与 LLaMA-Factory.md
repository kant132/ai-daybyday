# 第 10 章：对齐，RLHF、DPO 与 LLaMA-Factory

> **对应 base-llm**：`docs/chapter12/01_RLHF.md`（302 行）、`02_llama_factory.md`（224 行）
>
> **对应 Happy-LLM**：`第四章 补充资料：LLM 的定义、能力与三阶段训练` §5（RLHF 与 DPO 完整推导）
>
> **一句话**：预训练教模型“会说话”，SFT 教它“照着答”，对齐教它“答得让人满意”。RLHF 用奖励模型 + PPO，DPO 用偏好对直接优化。DPO 省掉奖励模型，但省不掉**数据**和**参考模型**——这两个才是真正的成本。

---

## 1. 概念：为什么需要对齐

### 1.1 三个阶段

| 阶段 | 目标 | 数据 | 产出 |
| --- | --- | --- | --- |
| 预训练 | 学语言与世界知识 | 海量无标注文本 | 基座模型 |
| SFT | 学会按指令回答 | 指令-回答对 | 指令模型 |
| 对齐 | 让回答更符合人类偏好 | 偏好对 / 奖励信号 | 对齐模型 |

**关键区分**：SFT 教“格式与任务”，对齐教“在多个都合理的回答里选哪个”。前者是模仿，后者是偏好。

### 1.2 对齐要解决的四类问题

| 问题 | 表现 | 对齐手段 |
| --- | --- | --- |
| 有害内容 | 暴力、违法、歧视 | 拒绝、改写 |
| 幻觉 | 自信地编 | 不确定性表达、引用 |
| 指令遵循 | 答非所问 | 偏好数据覆盖 |
| 风格 | 太长、太机械 | 偏好排序 |

---

## 2. 机制：从 RLHF 到 DPO

### 2.1 RLHF 的目标

$$\max_{\pi}\ \mathbb{E}_{x,\,y\sim\pi}\left[r(x,y)\right]-\beta\,\mathrm{KL}\!\left(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\right).$$

| 符号 | 含义 |
| --- | --- |
| $r$ | 奖励模型打分 |
| $\pi_{\text{ref}}$ | 参考模型（SFT 后的基座） |
| $\beta$ | KL 惩罚强度，越大越保守 |

第一项让模型拿高分，第二项防止它跑偏到“刷分”的分布外区域。

### 2.2 奖励模型

用 Bradley-Terry 模型把“偏好”变成概率：

$$P(y_w\succ y_l\mid x)=\sigma\!\left(r(x,y_w)-r(x,y_l)\right).$$

训练损失：

$$\mathcal{L}_{\text{RM}}=-\mathbb{E}_{(x,y_w,y_l)}\log\sigma\!\left(r(x,y_w)-r(x,y_l)\right).$$

**奖励模型的输入是“prompt + 回答”，输出一个标量。** 它可以是另一个 LLM 加一个回归头，也可以是同模型不同 checkpoint。

### 2.3 PPO 的四模型

| 模型 | 作用 | 是否更新 |
| --- | --- | --- |
| Policy | 生成回答 | 是 |
| Reference | 算 KL | 否 |
| Reward | 打分 | 否 |
| Value/Critic | 估基线 | 是 |

**显存账**：四个 7B 模型，bf16 权重就是 56 GB，加优化器与激活，80G 单卡很紧。这是 PPO 工程复杂度的主要来源。

### 2.4 从最优解到 DPO

RLHF 目标有解析最优解：

$$\pi^{*}(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).$$

反解奖励：

$$r(x,y)=\beta\log\frac{\pi^{*}(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$

代入 Bradley-Terry，$Z(x)$ 相消：

$$P(y_w\succ y_l\mid x)=\sigma\!\left(\beta\log\frac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right).$$

损失：

$$\mathcal{L}_{\text{DPO}}=-\log\sigma\!\left(\beta\left[\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)}-\log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}\right]\right).$$

**关键洞察**：奖励模型被消掉了。你只需要 policy 和 ref 两个模型，直接对偏好对做二分类。

### 2.5 手算一个 DPO 样本

设 $\beta=0.1$，chosen 的 log ratio 是 $0.20$，rejected 是 $-0.10$。

$$\text{margin}=0.1\times(0.20-(-0.10))=0.03,$$

$$\sigma(0.03)=\frac{1}{1+e^{-0.03}}=0.5075,$$

$$\mathcal{L}=-\log0.5075=0.678.$$

如果 margin 是 $2.0$：$\sigma(2)=0.881$，$\mathcal{L}=0.127$。

**读法**：margin 为 0 时 loss 是 $0.693$（即 $\log2$），模型完全没学会区分；margin 越大 loss 越小。

### 2.6 DPO 的四个工程事实

| 事实 | 含义 |
| --- | --- |
| 需要 ref 模型 | 显存约 ×2（ref 可量化或共享） |
| $\beta$ 默认 0.1 | 小 β 更激进，大 β 更保守 |
| 只看相对差 | chosen 和 rejected 的绝对概率可以同时下降 |
| 容易变长 | 模型发现“长答案 logprob 更负”，于是学会写长 |

**likelihood displacement**：DPO 只约束“chosen 比 rejected 高”，不约束“chosen 本身要高”。训练久了两个概率都掉，但差值还在扩大。监控时要同时看 chosen 的绝对 logprob。

### 2.7 RLHF、DPO、GRPO 对比

| 方法 | 需要奖励模型 | 需要 ref | 采样 | 适合 |
| --- | --- | --- | --- | --- |
| PPO | 是 | 是 | 在线 | 有稳定 RM、追求上限 |
| DPO | 否 | 是 | 离线 | 有偏好对、快速迭代 |
| GRPO | 规则/模型 | 是 | 在线 | 可验证奖励（数学、代码） |
| KTO | 否 | 是 | 离线 | 只有好坏标签，没有配对 |

DPO 的隐藏成本是**数据**：你需要 `(prompt, chosen, rejected)` 三元组。没有现成偏好数据时，用强模型生成 + 人工/模型筛选，成本可能高于训练本身。

---

## 3. 落地：LLaMA-Factory 做 DPO

### 3.1 一份可复现的 yaml

正文用 WebUI 截图，没给可复现的配置文件。补一份最小可用：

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

### 3.2 数据格式

LLaMA-Factory 的 DPO 数据通常是 jsonl：

```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}], "chosen": "...", "rejected": "..."}
```

三个字段缺一不可。`chosen` 与 `rejected` 必须是**同一 prompt 下的两个回答**，否则比较没有意义。

### 3.3 训练后怎么验证

| 检查 | 怎么做 | 通过标准 |
| --- | --- | --- |
| 格式 | 用同一 `template` 推理 | 不出现模板泄漏 |
| 偏好 | 在留出偏好对上看准确率 | 明显高于 0.5 |
| 长度 | 统计 chosen/rejected 长度 | 没有异常变长 |
| 能力回退 | 跑 30 题通用评测 | 掉点 < 2 |
| 绝对 logprob | 监控 chosen 的 logprob | 没有持续下降 |

**关于“CPU 也能跑 DPO”**：不成立。`bnb` 的 4-bit 需要 CUDA kernel，纯 CPU 路径不支持；`accelerate` 的 4-bit 也没有 CPU 实现。0.5B 用 fp32 在 CPU 上“能跑通流程”，但不是正文那种 4-bit 配置。

### 3.4 数据从哪来

| 来源 | 做法 | 成本 |
| --- | --- | --- |
| 人工标注 | 标注员二选一 | 高，质量最好 |
| 强模型生成 | GPT-4 类生成两版，再选 | 中 |
| 规则构造 | 正确 vs 错误答案 | 低，但分布窄 |
| 线上日志 | 用户点赞/点踩 | 免费，但噪声大 |

**最低要求**：chosen 和 rejected 的差异要**可学习**。如果两者只是措辞不同、质量一样，DPO 学不到东西，还会把模型带偏。

---

## 4. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| RLHF 三阶段、RM、PPO、DPO 完整推导 | `第四章 补充资料` §5 |
| 对齐税、PPO-ptx、其他对齐方法 | `第四章 补充资料` §5 |
| LLaMA-Factory 操作、DPO 配置 | base-llm ch12（本章 §3） |
| GRPO 与可验证奖励 | `第八章 补充资料` |
| 安全对齐与红队 | `第七章 补充资料` §3 + 本目录第 14 章 |

**建议**：推导看 Happy-LLM，配置和踩坑看本章。

---

## 5. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C10-1 | ch12-01 L178 | KL 项缺 $\sum_t$ | 序列级 log ratio 不等于逐 token KL | 补求和 |
| C10-2 | ch12-02 L5 | “CPU 跑通 DPO” | bnb 4-bit 不支持 CPU | 删掉或标注仅流程 |
| C10-3 | ch12-02 全章 | 无 `pref_beta` 等 | 关键超参缺失 | 用本章 §3.1 |
| C10-4 | ch12-02 全章 | 只有 WebUI 截图 | 不可复现 | 补 yaml 与命令 |
| C10-5 | ch12-02 全章 | 无数据格式说明 | 读者不知道 jsonl 怎么写 | 补 §3.2 |
| C10-6 | ch12 多处 | 链接指向 `base-nlp` | 仓库名错误 | 指向 `base-llm` |

---

## 6. 练习

**1. SFT 与对齐的区别？**

SFT 教“照着答”（模仿），对齐教“在多个合理回答里选哪个”（偏好）。

**2. DPO 为什么不需要奖励模型？**

BT 模型下的最优策略有解析解，奖励可写成 policy 与 ref 的 log ratio，代入后 $Z(x)$ 相消。

**3. DPO 的 $\beta$ 调大调小分别什么效果？**

大 β 更保守（贴近 ref），小 β 更激进（更追求偏好差）。

**4. margin 为 0 时 DPO loss 是多少？**

$-\log\sigma(0)=-\log0.5=\log2\approx0.693$。

**5. DPO 的隐藏成本是什么？**

偏好数据。没有现成 `(prompt, chosen, rejected)` 时，构造成本可能高于训练。

**6. 为什么 DPO 容易让回答变长？**

长回答的 logprob 更负，模型通过拉长来扩大 chosen 与 rejected 的差；需要长度监控。

**7. likelihood displacement 是什么？**

chosen 与 rejected 的绝对概率同时下降，但差值仍扩大；只看相对差会漏掉。

**8. 为什么训练和推理必须用同一个 template？**

特殊 token 与顺序不同，模型会看到分布外格式，输出错乱。

---

## 7. 四视角补遗：数学、工程、代码、历史

> 对齐的数学只有一条主线：**把偏好变成一个可微的差**。RLHF 绕了三圈，DPO 一步到位。

### 7.1 数学：从目标到损失

**RLHF 的目标**：

$$\max_{\pi}\ \mathbb{E}_{x,y\sim\pi}\left[r(x,y)\right]-\beta\,\mathrm{KL}\!\left(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\right).$$

它有闭式最优解：

$$\pi^{*}(y\mid x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).$$

**反解奖励**并代入 Bradley-Terry，$Z(x)$ 相消，得到 DPO：

$$\mathcal{L}_{\text{DPO}}=-\log\sigma\!\left(\beta\left[\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)}-\log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}\right]\right).$$

**手算**：$\beta=0.1$，chosen 的 log ratio 是 $-0.5$，rejected 是 $-0.7$，margin $=0.1\times0.2=0.02$，$\sigma(0.02)=0.505$，loss $=0.683$。**margin 为 0 时 loss 恒为 $\log2\approx0.693$。**

**一个容易被忽略的事实**：DPO 只约束差值。chosen 与 rejected 的绝对概率可以一起下降，这叫 likelihood displacement。

### 7.2 工程：成本在数据和显存

| 项 | PPO | DPO |
| --- | --- | --- |
| 同时驻留模型 | 4 个 | 2 个 |
| 需要奖励模型 | 是 | 否 |
| 需要在线采样 | 是 | 否 |
| 主要成本 | 采样 + 训练 | **偏好数据** |

**显存手算**：4 个 7B、bf16，光权重 56 GB；加优化器与激活，80G 单卡很紧。DPO 两个 7B 是 28 GB，加 LoRA 才勉强单卡。

### 7.3 代码：两个必须对齐的字段

```yaml
stage: dpo
pref_beta: 0.1
pref_loss: sigmoid
template: qwen
finetuning_type: lora
```

```python
# trl 的等价写法
trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    beta=0.1,
    train_dataset=ds,
    tokenizer=tok,
)
```

**两个隐形坑**：`ref_model=None` 时 trl 会复制一份策略模型当参考，显存直接翻倍；`template` 与推理不一致时，模型看到的特殊 token 顺序变了，效果断崖。

### 7.4 历史：八年三代

| 年份 | 工作 | 关键点 |
| --- | --- | --- |
| 2017 | Christiano 等 | 人类偏好 + 奖励学习 |
| 2022 | InstructGPT | SFT + RM + PPO 三阶段定型 |
| 2023 | DPO | 去掉奖励模型，闭式推导 |
| 2022 | Constitutional AI | 用规则替代部分人工标注 |
| 2024 | KTO | 只要“好/坏”标签，不需配对 |
| 2024 | GRPO | 组内基线，去掉 critic |
| 2025 | DeepSeek-R1 | 可验证奖励 + 强化推理 |

**读法**：方向一直是“减少人工、减少模型、减少在线采样”。但**没有一种方法能绕过“高质量偏好数据”**——省掉的都是算力，不是标注。

---

## 8. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| RLHF 目标 | $\mathbb{E}[r]-\beta\mathrm{KL}$ | 奖励 + 约束 |
| BT 模型 | $\sigma(r_w-r_l)$ | 偏好概率 |
| DPO 损失 | $-\log\sigma(\beta[\Delta_w-\Delta_l])$ | $\Delta=\log\frac{\pi}{\pi_{\text{ref}}}$ |
| $\beta$ 默认 | 0.1 | 越大越保守 |
| DPO lr | $5\text{e-}5$ 量级 | 比 SFT 更低 |
| PPO 模型数 | 4 | policy/ref/reward/value |
| 数据格式 | prompt + chosen + rejected | 缺一不可 |

---

## 9. 参考

1. Rafailov, R. et al. Direct Preference Optimization. 2023. <https://arxiv.org/abs/2305.18290>
2. Ouyang, L. et al. Training language models to follow instructions with human feedback. 2022. <https://arxiv.org/abs/2203.02155>
3. Christiano, P. et al. Deep reinforcement learning from human preferences. 2017. <https://arxiv.org/abs/1706.03741>
4. LLaMA-Factory：<https://github.com/hiyouga/LLaMA-Factory>
