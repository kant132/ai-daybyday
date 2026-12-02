# 第 11 章 Agentic RL：SFT、LoRA 与 GRPO 的显存与数据账

> **对应 hello-agents**：`docs/chapter11/第十一章 Agentic-RL.md`（2688 行）+ `code/chapter11/00`–`08`、`config.json`、`accelerate_configs/`
>
> **对应 Happy-LLM**：`../happy-llm-notes/第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学.md` §2（GRPO 的 advantage 与退化组）、§3（KL 与 OPD）、§5（多轮工具与 observation mask）
>
> **对应 Base LLM**：`../base-llm/09 参数高效微调：PEFT 与 LoRA.md` §2–§3（秩、alpha、target modules、可训练参数量）、`../base-llm/11 量化与 DeepSpeed：显存账与工程取舍.md` §5（ZeRO 与显存四本账）
>
> **一句话**：这一章真正难的不是把 `RLTrainingTool` 跑起来，而是知道每一条样本、每一个 rollout、每一层 LoRA 到底吃掉了多少 token 和多少显存。

## 1. 这一章在课程里的位置

第 9、10 章解决的是“智能体怎么搭起来”：提示词、工具、记忆、规划、多智能体协作。到了第 11 章，课程第一次把视角从“调用模型”转到“训练模型”：不再满足于给一个现成 LLM 写提示词，而是用 SFT 让它学会输出格式和推理套路，再用 GRPO 让它通过试错优化策略。第 12 章紧接着回答“怎么判断训练有没有变好”，所以第 11 章是整门课从“应用”走向“训练与评估”的转折点。

这一章的内容可以压缩成一条流水线：

```text
GSM8K 原始数据
    ├── SFT 格式：prompt + 完整解答  ──► SFT（LoRA）──► SFT 模型
    └── RL 格式：prompt + 最终答案   ──► GRPO（LoRA）──► GRPO 模型
                                              │
                                              └──► 评估：准确率、平均奖励、长度、格式
```

正文把概念讲得很完整，但对“数据够不够、显存够不够”的计算留了很多空白。这份笔记就补这些空白：把 0.6B 模型、8 条 rollout、512 个新 token 这组常见配置拆成可复算的算式，再指出代码里那些“看起来能跑、其实没跑”的地方。先给一张章节地图：

| 正文位置 | 主题 | 读完后应该能做出的判断 |
|---|---|---|
| 11.1 | Agentic RL 全景与四层架构 | 知道 SFT、RM、RL、评估各自解决什么问题 |
| 11.2 | GSM8K、SFT/RL 格式、三种奖励 | 能判断一个任务适不适合用可验证奖励 |
| 11.3 | SFT、LoRA、训练参数、评估 | 能算出 LoRA 参数量和大致显存 |
| 11.4 | PPO 到 GRPO、rollout、KL | 能解释 group relative 为什么省掉 Value Model |
| 11.5 | 评估指标与错误分析 | 不把“准确率”当成唯一指标 |
| 11.6 | 端到端流水线、调参、分布式、部署 | 能把单卡脚本改成可复现的实验 |

## 2. 读完这一章你应该能回答的问题

1. SFT 数据和 RL 数据到底差在哪？为什么 RL 数据不需要“标准解题过程”？
2. 准确率奖励、长度惩罚、步骤奖励分别在诱导模型学什么？它们组合后为什么容易 reward hacking？
3. LoRA 的参数量为什么是 $r(d+k)$，而不是 $d \times k$？Qwen3-0.6B 上 $r=16$ 到底是多少参数？
4. 为什么说“8GB 显存跑 0.6B 的 SFT”是有条件的？条件是什么？
5. GRPO 的 group size 从 4 加到 8，训练成本增加多少？收益在什么难度区间最明显？
6. 正文的 GRPO 公式里，比率到底应该用 $\pi_\theta/\pi_{\text{old}}$ 还是 $\pi_\theta/\pi_{\text{ref}}$？

## 3. 正文速读：一条从数据到策略的流水线

### 3.1 三种数据格式，三种监督信号

正文 11.2.1 把 GSM8K 拆成三种形态。它们的区别不只是字段名，而是“模型能看到多少答案”：

| 格式 | 关键字段 | 模型可见的监督 | 典型用途 | 每条样本的大致 token |
|---|---|---|---|---|
| 原始格式 | `question`、`answer` | 人类可读的完整解答 | 检查数据、写提示词 | 150–300 |
| SFT 格式 | `prompt`、`completion` | prompt 之后的每一个 completion token | 监督微调 | 200–400 |
| RL 格式 | `prompt`、`ground_truth` | 只有最终答案，过程要自己采样 | GRPO/PPO | prompt 约 100–200 |

SFT 的损失是标准的 token 级交叉熵：

$$
\mathcal{L}_{\text{SFT}}(\theta)
= -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i}
\log \pi_\theta\left(y_{i,t}\mid x_i, y_{i,<t}\right)
$$

其中 $x_i$ 是 prompt，$y_i$ 是 completion，$T_i$ 是 completion 的 token 数。它要求 completion 的每一个 token 都是“标准答案”，所以 SFT 数据的质量直接决定模型模仿的天花板。RL 格式只给 $x_i$ 和 $a_i^*$，模型自己采样 $y_i \sim \pi_\theta(\cdot\mid x_i)$，再用 $r(y_i,a_i^*)$ 打分。它不需要“标准过程”，但需要一个可靠的验证器：SFT 是“一条样本一次监督”，GRPO 是“一条 prompt 多次采样”。

### 3.2 奖励函数：把“好”写成一个数

正文给了三种内置奖励。把公式抄下来不难，难的是知道它们的量纲和边界。

准确率奖励：

$$
r_{\text{acc}}(a,a^*) =
\begin{cases}
1, & a = a^* \\
0, & a \neq a^*
\end{cases}
$$

长度惩罚：

$$
r_{\text{len}}(a,a^*,l)
= r_{\text{acc}}(a,a^*) - \alpha \cdot \max\left(0, l-l_{\text{target}}\right)
$$

步骤奖励：

$$
r_{\text{step}}(a,a^*,s)
= r_{\text{acc}}(a,a^*) + \beta \cdot s
$$

组合奖励：

$$
r = r_{\text{acc}}
- \alpha \cdot \max\left(0, l-l_{\text{target}}\right)
+ \beta \cdot s
$$

正文默认 $\alpha=0.001$、$\beta=0.1$。用正文自己的例子：目标长度 200，实际 500，准确率 1，则长度项为 $1-0.001\times300=0.7$。这个数值看起来很温和，但它暴露了一个关键点：长度惩罚和步骤奖励都建立在“答案已经正确”的基础上。如果准确率是 0，长度惩罚仍然是 0，步骤奖励也不会生效。这种设计避免了“为了短而写错”，但也意味着训练初期几乎没有梯度信号。

更麻烦的是 reward hacking。步骤奖励按“检测到的步骤数”给分，模型很快会学会写“Step 1: … Step 2: …”来堆步数；长度惩罚按字符或 token 计，模型可能学会压缩关键推理。正文 11.2.2 已经提醒“需要仔细调整权重”，但没有给出一个可操作的检查方法。一个实用做法是：每次评估都同时记录准确率、平均长度、平均步骤数和“步骤数-准确率”的相关系数。如果准确率不涨、步骤数猛涨，基本就是奖励被钻了空子。

### 3.3 SFT 与 LoRA：只训练一个低秩补丁

全量微调更新的是 $W$ 本身。LoRA 假设更新量可以分解成两个小矩阵：

$$
W' = W + \Delta W, \qquad \Delta W = \frac{\alpha}{r}BA
$$

其中 $W\in\mathbb{R}^{d\times k}$，$B\in\mathbb{R}^{d\times r}$，$A\in\mathbb{R}^{r\times k}$，$r\ll\min(d,k)$。可训练参数量是：

$$
\#\text{LoRA} = r(d+k)
$$

正文 11.3.2 用 $d=k=4096$、$r=8$ 举例：原矩阵 $4096\times4096=16{,}777{,}216$ 个参数，LoRA 是 $8\times(4096+4096)=65{,}536$ 个参数，减少了 256 倍。这个例子本身没错，但它用的是 7B 级别的隐藏维度；Qwen3-0.6B 的 $d$ 只有 1024，直接套这个数字会得到完全不同的结论。第 5 节会按 0.6B 的真实维度重算。

LoRA 的显存优势来自三件事：不需要保存全量梯度，不需要为全量参数保存 AdamW 的一阶、二阶矩，优化器状态只覆盖 LoRA 参数。但它不会免费降低激活显存，也不会自动降低 logits 的显存。后面算账时要把这两块单独列出来。

### 3.4 GRPO：用组内相对奖励替代 Value Model

PPO 需要 Value Model 估计 $V(s)$，再用 $A(s,a)=Q(s,a)-V(s)$ 算优势。GRPO 把同一个问题采样出的 $G$ 个答案看成一个组，用组内均值代替基线：

$$
\hat{A}_i = r_i - \bar{r}_{\text{group}},
\qquad
\bar{r}_{\text{group}} = \frac{1}{G}\sum_{j=1}^{G} r_j
$$

标准 GRPO 还会除以组内标准差：

$$
\hat{A}_i = \frac{r_i-\bar{r}_{\text{group}}}{\sigma_{\text{group}}+\epsilon}
$$

除以标准差可以让不同难度的题目有相近的梯度尺度，但也可能在组内奖励几乎全相等时放大噪声。正文用的是不除标准差的版本，工程上要明确自己用的是哪一种。

正文 11.4.1 写出的目标是：

$$
J_{\text{GRPO}}(\theta)
= \mathbb{E}\left[
\frac{\pi_\theta(a\mid s)}{\pi_{\text{ref}}(a\mid s)}
\left(r(s,a)-\bar{r}_{\text{group}}\right)
\right]
- \beta D_{KL}\left(\pi_\theta \,\middle\Vert\, \pi_{\text{ref}}\right)
$$

这里有一个概念性错误：PPO/GRPO 的比率项应该是“当前策略 / 采样时的旧策略”，即 $\pi_\theta/\pi_{\text{old}}$；$\pi_{\text{ref}}$ 只出现在 KL 惩罚里。$\pi_{\text{old}}$ 是生成这批 rollout 时的策略，$\pi_{\text{ref}}$ 是训练开始时的参考策略（通常是 SFT 模型）。两者在第一次更新时相同，但之后会分叉。把比率写成 $\pi_\theta/\pi_{\text{ref}}$，等于把“相对旧策略的更新幅度”换成了“相对参考模型的偏移”，再叠加一个 KL，目标就重复约束了同一个东西，clip 的语义也不再成立。

GRPO 的一个完整训练步可以写成：

```text
for each prompt x in batch:
    rollouts = sample(policy, x, G, max_new_tokens)
    rewards = reward_fn(rollouts, ground_truth)
    advantages = (rewards - mean(rewards)) / (std(rewards) + eps)
    update policy with clipped ratio and KL to reference
```

这里的成本结构非常清楚：$G$ 条 rollout 是线性增长的，生成长度也是线性增长的，只有“组内比较”是免费的。

### 3.5 评估：不要只看准确率

正文 11.5.1 把指标分成三类：

| 类别 | 指标 | 公式或口径 | 主要用途 |
|---|---|---|---|
| 准确性 | Accuracy | 正确题数 / 总题数 | 最直观的能力指标 |
| 准确性 | Accuracy@K | 至少一个正确的题数 / 总题数 | 衡量多次采样的潜力 |
| 准确性 | 数值误差 | $\frac{1}{N}\sum_i \lvert y_i-\hat{y}_i\rvert$ | 区分“接近正确”和“完全错误” |
| 效率 | 平均长度 | $\frac{1}{N}\sum_i \lvert y_i\rvert$ | 推理成本 |
| 效率 | 平均步骤数 | $\frac{1}{N}\sum_i s_i$ | 推理是否冗余 |
| 质量 | 格式正确率 | 格式正确数 / 总答案数 | 输出是否可被下游解析 |

对 Agentic RL 来说，准确率和格式正确率必须一起看。一个模型可能把答案写对，但格式坏了，下游工具解析不了；也可能格式完美，但答案全错。正文 11.5.4 的改进方向之所以强调错误分析，就是因为单一指标无法区分这两种失败。

## 4. 代码与实验：把示例跑成可观测的数字

### 4.1 `RLTrainingTool` 的四个 action

正文 11.1.4 说得很清楚，统一入口是 `RLTrainingTool`，支持四种操作：

| action | 关键参数 | 返回的核心字段 | 常见误用 |
|---|---|---|---|
| `load_dataset` | `format`、`max_samples`、`split` | `dataset_size`、`format`、`sample_keys` | 把字段写成 `format_type` |
| `train` | `algorithm`、`model_name`、`max_samples`、`num_epochs`、`batch_size`、`use_lora` | `model_path`、`num_samples`、`num_epochs`、`final_loss` | 把 `output_dir` 当成 `model_path` |
| `create_reward` | `reward_type`、`max_length`、`penalty_weight`、`step_bonus` | `reward_type`、`description` | 以为它真的创建了一个可调用的函数对象 |
| `evaluate` | `model_path`、`max_samples`、`metrics`、`k` | `accuracy`、`average_reward`、`num_samples` | 训练后不评估，直接看 loss |

### 4.2 最小闭环

如果只想确认环境和数据没问题，建议按下面的顺序跑，而不是一上来就跑全量：

```bash
# 1. 只加载 5 条 SFT 数据和 5 条 RL 数据，确认字段
python 01_dataset_loading.py

# 2. 10 条样本、1 个 epoch 的 SFT，确认显存和保存路径
python 00_quick_test.py

# 3. 10 条样本、1 个 epoch 的 GRPO，确认 rollout 能跑通
python 05_grpo_training.py

# 4. 用 10 条测试样本评估，确认指标字段
python 07_model_evaluation.py
```

这里有一个现实问题：`00_quick_test.py` 和 `05_grpo_training.py` 都需要 GPU；如果本机没有 CUDA，先把 `max_samples` 降到 2、`max_new_tokens` 降到 64，确认代码路径能走通，再上卡。不要在没有观测的情况下直接跑 7473 条全量数据。

### 4.3 `config.json` 和 `accelerate_configs` 的读法

`config.json` 是端到端流水线的默认配置，不是“最佳配置”：

| 字段 | 值 | 含义 | 读的时候要注意 |
|---|---|---|---|
| `model.base_model` | `Qwen/Qwen3-0.6B` | 基座模型 | 0.6B 是“能在消费级卡上做实验”的规模 |
| `data.max_samples` | `100` | 流水线只取 100 条 | 和正文“全量 7473 条”不是一个实验 |
| `sft.num_epochs` | `2` | SFT 轮数 | 正文完整示例用 3 |
| `sft.batch_size` | `4` | 每卡 batch | 没写梯度累积 |
| `grpo.batch_size` | `2` | GRPO 每卡 batch | 注释说必须能被 `num_generations` 整除 |
| `eval.max_samples` | `20` | 评估样本数 | 20 条的置信区间很宽 |
| `monitoring.use_tensorboard` | `true` | 默认开 TensorBoard | 输出目录在 `output_dir` 下 |

`accelerate_configs` 里三份配置的区别，不是“越高级越好”，而是“显存换通信”：

| 配置 | 分布式类型 | 分片内容 | 适用场景 | 代价 |
|---|---|---|---|---|
| `multi_gpu_ddp.yaml` | `MULTI_GPU` | 不分片，每卡完整模型 | 单机 2–8 卡、模型能放进单卡 | 显存不降 |
| `deepspeed_zero2.yaml` | `DEEPSPEED` | 优化器状态 + 梯度 | 1B–7B、单卡放不下优化器 | 通信开销增加 |
| `deepspeed_zero3.yaml` | `DEEPSPEED` | 参数 + 梯度 + 优化器 | 大于 7B、需要 CPU offload | 通信和 CPU 带宽成为瓶颈 |

一个容易忽略的点：ZeRO-3 配置里同时开了 `offload_optimizer_device: cpu` 和 `offload_param_device: cpu`，这不是“更快”，而是“用 CPU 内存换显存”。如果 CPU 内存不够或者 PCIe 带宽低，训练会明显变慢，甚至比单卡还慢。另外，训练时至少盯住 loss、reward、KL、grad norm、tokens/s 五条曲线；任何一条缺失，实验都不可复现。

## 5. 五个必须自己算的账

下面的计算都以 Qwen3-0.6B 为例，并明确写出假设。不同实现、不同序列长度、不同优化器会得到不同结果，但算式可以复用。

### 5.1 先固定模型规格

Qwen3-0.6B 的常用规格如下（以模型卡和配置为准）：

| 符号 | 含义 | 取值 |
|---|---|---|
| $N$ | 参数量 | $0.6\times10^9$ |
| $L$ | 层数 | 28 |
| $d$ | 隐藏维度 | 1024 |
| $h$ | 注意力头数 | 16 |
| $h_{kv}$ | KV 头数 | 8 |
| $d_h$ | 每头维度 | 128 |
| $V$ | 词表大小 | 151936 |

注意 $q$ 投影的输出维度是 $h\times d_h=2048$，而 $k$、$v$ 的输出维度是 $h_{kv}\times d_h=1024$。这组数字决定了后面所有 LoRA 参数和 KV cache 的计算。

### 5.2 SFT 的 token 账

假设：

- 训练集 7473 条；
- 每条样本平均 256 个 token（prompt + completion，含特殊 token）；
- 训练 3 个 epoch；
- 每卡 batch size 为 8；
- 不做 sequence packing。

总训练 token：

$$
T_{\text{SFT}} = 7473 \times 256 \times 3
= 5{,}739{,}264 \approx 5.74\text{M}
$$

每个 epoch 的优化步数（单卡）：

$$
S_{\text{epoch}} = \left\lceil \frac{7473}{8} \right\rceil = 935
$$

三个 epoch 约 2805 步。如果开梯度累积 4，则优化器更新次数约为 701 次，但前向、反向的 token 数不变。

作为对比，如果平均序列长度是 512，总 token 翻倍到 11.5M，训练时间也大致翻倍。所以“30–60 分钟”这个说法，必须先问“序列多长”。

### 5.3 LoRA 参数量：按 0.6B 的真实维度重算

对单个线性层 $W\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$，LoRA 参数量是：

$$
\#\text{LoRA}_{\text{layer}} = r\left(d_{\text{in}}+d_{\text{out}}\right)
$$

Qwen3-0.6B 的注意力四个投影：

| 模块 | 输入维度 | 输出维度 | 单层 LoRA 参数 |
|---|---|---|---|
| `q_proj` | 1024 | 2048 | $3072r$ |
| `k_proj` | 1024 | 1024 | $2048r$ |
| `v_proj` | 1024 | 1024 | $2048r$ |
| `o_proj` | 2048 | 1024 | $3072r$ |
| 合计 |  |  | $10240r$ |

乘以 28 层：

| 秩 $r$ | 单层参数 | 全模型参数 | 占 0.6B 的比例 |
|---|---|---|---|
| 8 | 81,920 | 2,293,760 | 0.382% |
| 16 | 163,840 | 4,587,520 | 0.765% |
| 32 | 327,680 | 9,175,040 | 1.529% |

如果把 MLP 的 `gate_proj`、`up_proj`、`down_proj` 也加进来，参数量会再增加。以 Qwen3-0.6B 的中间维度 3072 估算，三个 MLP 投影每层约 $r(1024+3072)+r(3072+1024)+r(3072+1024)=12288r$，是注意力部分的 1.2 倍。也就是说，`all-linear` 的 LoRA 参数量大约是“只做 q,k,v,o”的 2.2 倍。

### 5.4 SFT 显存：把每一项拆开

以 BF16 混合精度、LoRA $r=16$、batch size 8、序列长度 512、开启 gradient checkpointing 为例：

| 项目 | 算式 | 结果 |
|---|---|---|
| 基座权重 | $0.6\times10^9\times2$ 字节 | 1.20 GB |
| LoRA 参数 | $4.59\times10^6\times2$ 字节 | 0.009 GB |
| LoRA 梯度 | 同参数，BF16 | 0.009 GB |
| AdamW 一阶矩 | $4.59\times10^6\times4$ 字节 | 0.018 GB |
| AdamW 二阶矩 | $4.59\times10^6\times4$ 字节 | 0.018 GB |
| 激活（含 checkpointing） | 约 $2$–$4$ GB，随实现变化 | 2–4 GB |
| logits | $8\times512\times151936\times2$ 字节 | 1.24 GB |
| CUDA 上下文与碎片 | 经验值 | 0.5–1 GB |

合计约 5–7 GB。这个结果说明：

- 8GB 卡可以跑，但前提是序列不超过 512、batch 不超过 8、开启 checkpointing，并且框架不会额外复制一份模型。
- 如果不做 checkpointing，激活会迅速把显存推高；如果 logits 用 FP32 物化，会再多 1.2 GB。
- 如果换成全量微调，参数、梯度、FP32 主权重、AdamW 两个矩加起来就是 $1.2+1.2+2.4+4.8=9.6$ GB，还没算激活和 logits。正文说“FP16 约 12GB、FP32 约 24GB”，量级是合理的。

所以 `03_lora_configuration.py` 里“LoRA 4GB、全量 14GB”不是一定错，而是缺少前提：4GB 对应的是小 batch、短序列、checkpointing；14GB 对应的是某一种混合精度和激活规模。把前提写出来，数字才有意义。

### 5.5 GRPO 的 rollout 账

假设：

- 训练集 7473 条 prompt；
- 每条 prompt 采样 $G=8$ 条回答；
- 每条回答最多 512 个新 token；
- prompt 平均 200 个 token；
- 训练 3 个 epoch。

每个 epoch 的生成 token：

$$
T_{\text{gen}} = 7473 \times 8 \times 512
= 30{,}609{,}408 \approx 30.6\text{M}
$$

三个 epoch 约 91.8M 生成 token。再加上 prefill：

$$
T_{\text{prefill}} = 7473 \times 8 \times 200
= 11{,}956{,}800 \approx 12.0\text{M}
$$

每个 prompt 的模型 token 数约 $200+8\times512=4296$，是 SFT 单条样本 256 token 的 16.8 倍。换句话说，同样一条数据，GRPO 的模型计算量大约是 SFT 的 17 倍；这还没算奖励函数、工具调用和环境交互。

### 5.6 GRPO 的显存账：KV cache 是大头

GRPO 生成时要缓存每个 token 的 K、V。每层每个 token 的 KV 字节数：

$$
\text{KV}_{\text{token}}
= 2 \times L \times h_{kv} \times d_h \times b
$$

其中 $b$ 是每个元素的字节数，BF16 为 2：

$$
2 \times 28 \times 8 \times 128 \times 2
= 114{,}688\text{ 字节} \approx 112\text{ KB/token}
$$

如果同时保留 $G=8$ 条、每条 512 token，则一个 prompt 的 KV cache 是：

$$
8 \times 512 \times 112\text{ KB}
= 458{,}752\text{ KB} \approx 448\text{ MB}
$$

如果 batch 里有 2 条 prompt，就是约 0.9 GB；batch 4 就是约 1.8 GB。再加上策略模型、参考模型、LoRA 参数、激活和 logits，8GB 卡会非常紧张，16GB 卡才比较从容。正文 11.4.3 提醒“GRPO 显存比 SFT 高”，原因就在这里：它不是多了一个优化器状态，而是多了一整块自回归生成的 KV cache。

### 5.7 时间账：用 FLOPs 做数量级估算

训练一个 token 的前向 + 反向大约需要 $6N$ 次浮点运算，生成一个 token 的前向大约需要 $2N$ 次。用这个粗算：

SFT：

$$
F_{\text{SFT}} \approx 6 \times 0.6\times10^9 \times 5.74\times10^6
= 2.07\times10^{16}\text{ FLOPs}
$$

GRPO（生成 + 对 rollout 做训练，按 3 个 epoch 的总 token 计）：

$$
F_{\text{GRPO}}
\approx 2N\left(T_{\text{gen}}^{\text{total}}+T_{\text{prefill}}^{\text{total}}\right)
+ 6N T_{\text{gen}}^{\text{total}}
\approx 4.8\times10^{17}\text{ FLOPs}
$$

这里 $T_{\text{gen}}^{\text{total}}=91.8\text{M}$、$T_{\text{prefill}}^{\text{total}}=35.9\text{M}$，生成部分约 $1.5\times10^{17}$，对 rollout 做一次训练约 $3.3\times10^{17}$。两者相差约 23 倍。若有效算力是 10 TFLOPS，SFT 约 2070 秒（35 分钟），GRPO 约 48,000 秒（13.4 小时）；若有效算力是 20 TFLOPS，则分别约 17 分钟和 6.7 小时。这个估算不含数据加载、通信、奖励计算和采样开销，所以真实时间只会更长。

### 5.8 0.6B / 8 条 / 512 token 的一组 sanity check

把上面的假设固定下来，得到一组可以拿去对照实验的数字：

| 项目 | 假设 | 算式 | 结果 |
|---|---|---|---|
| SFT 总 token | 7473 条、256 token、3 epoch | $7473\times256\times3$ | 5.74M |
| SFT 优化步数 | batch 8、单卡 | $7473\times3/8$ | 约 2805 步 |
| LoRA 参数 | $r=16$、q,k,v,o | $10240\times16\times28$ | 4.59M |
| SFT 显存 | BF16、batch 8、512 token、checkpointing | 分项相加 | 5–7 GB |
| GRPO 生成 token | 7473 prompt、G=8、512 token、3 epoch | $7473\times8\times512\times3$ | 91.8M |
| GRPO 单 prompt KV | G=8、512 token | $8\times512\times112$ KB | 448 MB |
| GRPO 显存 | batch 2、策略+参考+KV | 分项相加 | 8–12 GB |
| SFT 时间 | 10 TFLOPS 有效算力 | $2.07\times10^{16}/10^{13}$ | 约 35 分钟 |
| GRPO 时间 | 10 TFLOPS 有效算力 | $4.8\times10^{17}/10^{13}$ | 约 13.4 小时 |

这组数字最重要的用途不是“精确预测”，而是排除不合理的预期：如果你只有一张 8GB 卡，却计划“全量 7473 条、G=8、512 token、3 epoch 的 GRPO 一晚上跑完”，那大概率会失望。合理的做法是先降 `max_samples`，再降 `G`，最后降 `max_new_tokens`。

## 6. 代码勘误

这一节只列能定位到具体文件的问题。行号以仓库当前版本为准；如果后续提交改了行号，以代码内容为准。

| 编号 | 位置 | 问题 | 建议 |
|---|---|---|---|
| E1 | `code/chapter11/00_quick_test.py:12`、`03_lora_configuration.py:11`、`06_complete_pipeline.py:15`、`08_distributed_training.py:25` | `sys.path` 指向不存在的 `../HelloAgents` | 改为已安装包，或指向真实的框架目录 |
| E2 | `code/chapter11/00_quick_test.py:42` | 数据加载字段写成 `format_type` | 统一为正文使用的 `format` |
| E3 | `code/chapter11/00_quick_test.py:68`、`:99` | LoRA 字段写成 `lora_r` | 统一为正文的 `lora_rank` |
| E4 | `code/chapter11/03_lora_configuration.py:79`、`:84`、`:89` | LoRA 参数量写成约 16K/32K/65K | 按 0.6B 维度重算为 2.29M/4.59M/9.18M |
| E5 | `code/chapter11/03_lora_configuration.py:129`、`:136` | 4GB/14GB 没写精度、batch、序列长度 | 补假设，或直接引用第 5 节的分项表 |
| E6 | `code/chapter11/04_sft_training.py:45`、`:98`、`:142`、`:239`、`:284` | `tool.run` 全被注释，脚本只打印配置 | 加 `--execute` 开关，至少保留一条可跑路径 |
| E7 | `code/chapter11/06_complete_pipeline.py:97`、`:98` | 读取 `output_dir`、`status` | 与正文的 `model_path`、`num_samples` 统一 |
| E8 | `code/chapter11/07_model_evaluation.py:41`、`:75`、`:111`、`:162`、`:208` | 评估调用全被注释 | 恢复调用，或明确标注“仅配置示例” |
| E9 | `code/chapter11/08_distributed_training.py:9`、`:12`、`:15`、`:18` | 文档字符串指向 `07_distributed_training.py` | 改成 `08_distributed_training.py` |
| E10 | `code/chapter11/08_distributed_training.py:83` | 每个进程都直接调用 `rl_tool.run`，脚本没有 `Accelerator` | 在训练封装里初始化 Accelerate，或不要在文档里承诺“代码不变” |
| E11 | `docs/chapter11/第十一章 Agentic-RL.md:1170` | GRPO 比率写成 $\pi_\theta/\pi_{\text{ref}}$ | 改为 $\pi_\theta/\pi_{\text{old}}$，参考模型只进 KL |
| E12 | `docs/chapter11/第十一章 Agentic-RL.md:2418` | 把 sqrt 缩放称为“线性缩放” | 改为“平方根缩放”，或把公式改成线性 |

### E1：路径是空操作，不是“加上了框架”

`00_quick_test.py` 第 12 行：

```python
project_root = Path(__file__).parent.parent / "HelloAgents"
sys.path.insert(0, str(project_root))
```

文件在 `code/chapter11/`，`parent` 是 `chapter11`，`parent.parent` 是 `code`，所以它找的是 `code/HelloAgents`。仓库里没有这个目录，`sys.path.insert` 会把一个不存在的路径插进去，导入时被忽略。真正让 `from hello_agents...` 成功的是 `pip install` 或环境里已有的包，不是这三行。

如果确实想从源码导入，路径应该是仓库根目录下的 `HelloAgents/`，也就是再往上一层；更稳妥的做法是删掉这段，明确要求先 `pip install -e ".[rl]"`。否则学习者会误以为“路径已经配好了”，出问题时很难定位。

### E2/E3：字段名不一致，最容易被静默忽略

第 42 行用 `"format_type": "sft"`，而正文 11.2.1 和 `01_dataset_loading.py:36` 用的是 `"format": "sft"`。如果 `RLTrainingTool` 对未知字段不报错，而是走默认值，那么你看到的“加载成功”可能并不是你以为的格式。第 68 行和第 99 行同理：`lora_r` 与 `lora_rank` 只要有一个不被识别，LoRA 就会用默认秩，实验对比直接失效。

修法不是“在文档里加一句注意”，而是让工具对未知字段做严格校验，或者在示例里统一字段名。工程上，配置字典最好用一个 `dataclass` 或 `pydantic` 模型接住，拼错就报错。

### E4：16K/32K/65K 是“一个矩阵”，不是“整个模型”

`03_lora_configuration.py` 第 79、84、89 行写：

```text
r=8  -> ~16K
r=16 -> ~32K
r=32 -> ~65K
```

这三个数正好等于 $2\times1024\times r$：一个 1024×1024 线性层、输入输出各 1024 的 LoRA 参数量。它既不是 Qwen3-0.6B 某一层的全部注意力 LoRA，也不是全模型。按第 5.3 节：

- $r=8$：全模型 2.29M；
- $r=16$：全模型 4.59M；
- $r=32$：全模型 9.18M。

误差不是 4 倍，而是约 140 倍。这个错误会直接误导“LoRA 只占多少显存”的判断：4.59M 个 BF16 参数只有 9.2MB，而 32K 个参数只有 64KB，两者在显存账里都不是大头，但参数量的意义完全不同。

### E5：4GB/14GB 缺的是前提，不是小数

`03_lora_configuration.py` 第 129、136 行写“LoRA 约 4GB、全量约 14GB（0.5B 模型）”。正文 11.3.2 写“全量 FP16 约 12GB、FP32 约 24GB”。两组数字并不必然矛盾，因为它们对应的精度、batch、序列长度和是否 checkpointing 不同。问题是脚本没有写这些前提，读者会以为“0.5B 全量就是 14GB”。

把第 5.4 节的分项表贴出来，读者才能自己代入：权重 1.2GB、全量梯度 1.2GB、FP32 主权重 2.4GB、AdamW 两个矩 4.8GB，这已经 9.6GB；剩下的 2–10GB 取决于激活和 logits。这样即使数字不同，也能解释为什么不同。

### E6/E8：被注释掉的训练和评估，不是“可运行示例”

`04_sft_training.py` 的五处 `tool.run` 全部被注释（第 45、98、142、239、284 行），脚本真正执行的是 `print`。它能“跑通”，但不会训练出任何模型。`07_model_evaluation.py` 更彻底：评估调用和指标打印都被注释（第 41、75、111、162、208 行），运行完只会看到配置。

这类示例的风险在于，学习者会以为“示例跑完了 = 流程跑通了”。建议至少保留一条最小路径，例如：

```python
if os.environ.get("RUN_TRAINING") == "1":
    result = tool.run(config)
    print(json.loads(result))
else:
    print("dry-run：设置 RUN_TRAINING=1 才会真正训练")
```

评估脚本同理。否则第 12 章的评估章节会接到一个“没有指标”的模型。

### E7：返回字段必须有一份契约

`06_complete_pipeline.py:97` 读 `result_data['output_dir']`，`:98` 读 `['status']`；正文 11.3.3 读 `result['model_path']`、`['num_samples']`、`['num_epochs']`、`['final_loss']`。两套字段只要有一套不存在，流水线就会在 `KeyError` 处停下。

工程上应该定义一个返回 schema，例如：

```python
{
    "status": "success",
    "model_path": "...",
    "output_dir": "...",
    "num_samples": 100,
    "num_epochs": 3,
    "final_loss": 0.42
}
```

然后在工具层做一次 `assert`。不要指望调用方记住每个 action 返回什么。

### E9/E10：分布式不是“多开几个进程”

`08_distributed_training.py` 的文档字符串四次指向 `07_distributed_training.py`，但文件实际叫 `08_distributed_training.py`；照抄命令会直接找不到文件。

更严重的是第 83 行：每个进程都执行 `rl_tool.run(config)`，脚本里没有 `Accelerator()`、没有 `accelerator.prepare()`、没有 `is_main_process` 保护。`accelerate launch` 确实会拉起多个进程，但如果 `RLTrainingTool` 内部没有使用 Accelerate 的进程组，这多个进程就是多次独立训练，共享同一个 `output_dir`，互相覆盖检查点。文档说“训练代码完全不变”，前提是工具内部已经接好了 Accelerate；从脚本本身看不出这一点。

正确做法是：在训练封装内部初始化 `Accelerator`，用 `accelerator.prepare(model, optimizer, dataloader)`，只在 `accelerator.is_main_process` 时写日志和最终模型；或者明确告诉读者“这个脚本只是演示，真正的分布式逻辑在库里”。

### E11：GRPO 的比率项写错了对象

正文第 1170 行的公式用 $\pi_\theta/\pi_{\text{ref}}$。标准 GRPO 的目标是：

$$
J(\theta)
= \mathbb{E}\left[
\min\left(
\frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)}\hat{A},
\text{clip}\left(\frac{\pi_\theta}{\pi_{\text{old}}},1-\epsilon,1+\epsilon\right)\hat{A}
\right)
\right]
- \beta D_{KL}\left(\pi_\theta \,\middle\Vert\, \pi_{\text{ref}}\right)
$$

$\pi_{\text{old}}$ 是采样这批 rollout 的策略，$\pi_{\text{ref}}$ 是固定的参考策略。第一次更新时两者相同，之后 $\pi_{\text{old}}$ 会随着训练更新，而 $\pi_{\text{ref}}$ 不变。把比率写成 $\pi_{\text{ref}}$ 会让 clip 失去“限制单步更新”的意义，也会让 KL 的约束对象和比率的约束对象混在一起。正文后面的文字说“使用组内相对奖励代替优势函数”，这部分是对的；错的只是比率的分母。

### E12：sqrt 不是线性

正文第 2418 行写“使用线性缩放规则”，公式却是：

$$
lr_{\text{new}} = lr_{\text{base}} \times \sqrt{\frac{B_{\text{new}}}{B_{\text{base}}}}
$$

这是平方根缩放，不是线性缩放。线性缩放是 $lr_{\text{new}}=lr_{\text{base}}\times B_{\text{new}}/B_{\text{base}}$。示例里 $5\times10^{-5}\times\sqrt{64/16}=1\times10^{-4}$ 算对了，但名字错了。这个区别在 batch 从 16 加到 64 时很明显：线性会给 $2\times10^{-4}$，平方根只给 $1\times10^{-4}$。

## 7. 把这一章用到自己的项目里

### 7.1 先判断“要不要 RL”

| 你的情况 | 更合适的选择 | 原因 |
|---|---|---|
| 只有几百条“问题 + 标准答案” | 先做 SFT 或提示词工程 | GRPO 需要大量 rollout，数据少时信号不足 |
| 有几千条“问题 + 可自动验证的答案” | SFT 打底，再 GRPO | 可验证奖励是 GRPO 的前提 |
| 答案无法自动验证（开放式写作） | LLM Judge 或人工偏好 | 需要奖励模型，成本和偏差都要额外处理 |
| 任务需要调用工具、多步交互 | Agentic RL + 环境奖励 | 奖励不只来自最终答案，还来自工具使用是否正确 |
| 只有一张 8GB 卡 | LoRA + 小样本 + 短序列 | 先验证流程，再谈全量 |

### 7.2 数据准备的最低标准

- SFT：每条样本的 completion 必须完整、格式统一，且 prompt 与 completion 的拼接符合模型对话模板。
- RL：每条样本必须有可程序化验证的 `ground_truth`；验证器要能处理数值等价、单位、格式差异。
- 两者都要做去重和泄漏检查；先统计 token 长度分布，再决定 `max_length`，不要用默认值硬套。

### 7.3 奖励函数的设计检查表

1. 奖励是否只在答案正确时给过程分？如果不是，模型会学会“写很多步骤但答案错”。
2. 奖励是否有上界？无上界的步骤奖励会让模型无限堆步骤。
3. 奖励是否可被“格式化”欺骗？例如只检查 `Final Answer:` 是否存在，模型会只写标记不写推理。
4. 奖励的方差是否足够？如果一组 8 条 rollout 全是 0 或全是 1，优势全为 0，这一步没有学习信号。
5. 奖励是否和最终评估指标一致？训练奖励涨、评估准确率不涨，通常是奖励设计问题。

显存不足时，按 `max_new_tokens`、`num_generations`、`batch_size`、gradient checkpointing、模型大小、CPU offload 的顺序降级；CPU offload 通常会把速度拖慢一个数量级。

## 8. 练习

### 练习 1：统计 GSM8K 的 token 分布

目标：不训练，只确认数据形态。

步骤：

1. 用 `load_dataset` 加载 SFT 和 RL 两种格式各 100 条。
2. 用模型的 tokenizer 统计 prompt、completion 的 token 数。
3. 画出直方图，记录 P50、P90、P99。

验收标准：能给出一张表，说明 256 和 512 两个 `max_length` 分别覆盖多少比例的样本；如果 P99 超过 512，说明截断会损失多少。

### 练习 2：手算并验证 LoRA 参数量

目标：把第 5.3 节的表变成可执行代码。

步骤：

1. 用 `transformers` 加载 Qwen3-0.6B 的配置，读取 `hidden_size`、`num_attention_heads`、`num_key_value_heads`、`head_dim`。
2. 对 `q_proj`、`k_proj`、`v_proj`、`o_proj` 分别计算 $r(d_{\text{in}}+d_{\text{out}})$。
3. 乘以层数，和 `peft` 实际打印的 trainable parameters 对比。

验收标准：手算结果与 `peft` 输出的误差小于 1%；能解释 `q_proj` 和 `k_proj` 的输出维度为什么不同。

### 练习 3：做一次 10 条样本的 SFT dry-run

目标：确认显存、保存路径和返回字段。

步骤：

1. 把 `max_samples` 设为 10，`num_epochs` 设为 1，`batch_size` 设为 1 或 2。
2. 记录 `torch.cuda.max_memory_allocated()`。
3. 检查 `output_dir` 下是否真的出现了 adapter 文件。
4. 打印返回 JSON 的所有 key。

验收标准：能说出峰值显存、训练耗时、返回字段；如果 `tool.run` 被注释，先改成可执行路径再跑。

### 练习 4：设计一个防 reward hacking 的奖励

目标：把“好”写成一个不容易被钻空子的数。

步骤：

1. 选一个你熟悉的任务（数学、代码、信息抽取均可）。
2. 写一个组合奖励：正确性 + 格式 + 长度/步骤约束。
3. 手工构造 5 条“看起来能骗分”的输出（例如只有格式没有内容、堆步骤、超长）。
4. 用你的奖励函数给这 5 条打分，检查是否被欺骗。

验收标准：5 条对抗样本中至少 4 条得分低于“正确答案 + 正常格式”；能说明每条样本触发的是哪个奖励项。

## 9. 参考

1. Hello-Agents 第 11 章《Agentic RL》，本仓库 `docs/chapter11/第十一章 Agentic-RL.md`。
2. Hello-Agents 第 11 章示例代码，本仓库 `code/chapter11/`。
3. Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
4. Shao, Z., et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.（GRPO 的原始论文）
5. Schulman, J., et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347.
6. TRL 文档：SFTTrainer、GRPOTrainer、PEFT 集成与分布式训练。
7. Hugging Face Accelerate 文档：`accelerate launch`、DeepSpeed 配置与 ZeRO 阶段。
8. Qwen3-0.6B 模型卡与 `config.json`，用于核对隐藏维度、头数和 KV 头数。
9. GSM8K 数据集与论文，用于核对训练集、测试集规模和答案格式。
10. 本仓库《实践指南：环境、密钥与最小可跑闭环》，用于环境变量、密钥和最小闭环的约定。
