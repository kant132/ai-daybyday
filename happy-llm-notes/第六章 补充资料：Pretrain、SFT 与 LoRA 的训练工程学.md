# 第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学

> **一句话**：第六章把"自己写一遍"换成"用工业框架跑一遍"。模型还是那个 CLM，真正的变化只有三件事：**数据怎么组织、loss 在哪些 token 上算、参数以什么方式更新**。把这三件事算清楚，Pretrain、SFT、LoRA 就不再是三套玄学，而是同一个目标函数的三种工程配置。

第五章是"从零手写"，第六章是"接入生态"。手写让你知道每个矩阵的形状；接框架让你知道工业界真正在调什么。这两件事缺一不可：只手写，容易把玩具当工业；只调库，容易把超参当原理。

---

## 0. 先回答你贴的那段话

你贴的是正文 6.2.1 的开头。先把结论放在前面：**大方向正确，但"核心差异"被说窄了，而且有两处绝对化。**

| 原句 | 判断 | 更准确的说法 |
| --- | --- | --- |
| "Pretrain 和 SFT 均使用 CLM 建模" | 对 | 对 decoder-only LLM，两者都是自回归 next-token 预测，损失函数是同一个交叉熵。 |
| "核心差异在于，Pretrain 使用海量无监督文本……SFT 使用构建成对的指令对数据" | 只说了数据轴 | 数据分布只是第一层。还有监督跨度（全序列还是只算回复）、初始化（随机还是预训练权重）、超参（LR、epoch、warmup）、评估方式。 |
| "Pretrain 会对全部 text 进行 loss 计算" | 基本对，但不精确 | 精确说是"每个 block 的 $T-1$ 个位置"，第一个 token 没有上下文，最后一个位置的 logits 不参与 loss。padding 位置也不该算。 |
| "SFT 仅对输出进行 loss 计算，不计算指令部分的 loss" | 对"这份代码"，不是定义 | 这是 **completion-only loss** 的选择。SFT 也可以全序列算 loss；Pretrain 也可以只算部分。差别是目标函数，不是名字。 |
| "SFT 部分仅需要修改数据处理环节，其余部分和 Pretrain 是完全一致的实现逻辑" | 过强 | Trainer 主循环确实一样，但 collator（变长 padding）、LR/epoch、评估、mask 校验都要改。说"主循环一致"可以，说"完全一致"会误导。 |
| "使模型能够遵循用户指令，根据用户指令进行规划、行动和输出" | 愿望，不是 SFT 的保证 | SFT 主要教格式、风格、指令跟随和基本推理模板；"规划/行动/工具调用"通常还要轨迹数据、RL 或 agent 训练。 |

一句话判据：

> **Pretrain 最大化整段文本的联合概率 $\log P(x)$；SFT 通常最大化给定 prompt 时 response 的条件概率 $\log P(y\mid x)$。两者共用同一个 next-token 交叉熵，差别只在"哪些位置进入损失"和"数据从哪里来"。**

如果只能记一句：**SFT = 带 mask 的 CLM + 预训练初始化 + 指令数据。**

### 0.1 这一章的三条主线

| 主线 | 正文小节 | 代码 | 这一节的真正难点 |
| --- | --- | --- | --- |
| Pretrain | 6.1 | `pretrain.py`、`pretrain.sh` | 数据 packing、Trainer/DeepSpeed 的显存账、块边界 |
| SFT | 6.2 | `finetune.py`、`finetune.sh` | chat template、loss mask、padding/截断、EOS |
| PEFT | 6.3 | `peft` 示例 | 低秩更新的形状、参数量、合并、QLoRA |
| 偏好对齐 | 6.4 | 指向 WIP 文档 | 本章只给路线，推导见第四章笔记 |

### 0.2 与第五章的分工

| 维度 | 第五章（手写） | 第六章（框架） |
| --- | --- | --- |
| 模型 | 自己写 `k_model.py` | `AutoModelForCausalLM` |
| 训练循环 | 自己写 `for step in range(...)` | `Trainer.train()` |
| 分布式 | DDP | DeepSpeed ZeRO-2 |
| 数据 | `Dataset` + `DataLoader` | `datasets.map` + `Trainer` |
| 价值 | 知道每个 shape | 知道工业默认值和坑 |

### 0.3 记号

| 符号 | 含义 | 本章取值 |
| --- | --- | --- |
| $x$ | 完整 token 序列 | 长度 $T$ |
| $p$ | prompt / 指令部分 | 长度 $T_p$ |
| $r$ | response / 回复部分 | 长度 $T_r$，$T=T_p+T_r$ |
| $m_t$ | 位置 $t$ 的 loss mask | 0 或 1 |
| $d$ | 模型隐藏维度 | Qwen2.5-1.5B 取 1536 |
| $L$ | Transformer 层数 | 28 |
| $V$ | 词表大小 | 151936 |
| $N$ | 参数量 | 约 1.544B |

---

## 1. 把"核心差异"说准：五个轴，不是一个轴

### 1.1 五个差异轴

| 轴 | Pretrain | SFT | 改变了目标函数吗 |
| --- | --- | --- | --- |
| 数据分布 | 网页、书籍、代码等通用文本 | 指令-回复、多轮对话、领域示范 | 否，只改变分布 |
| 监督跨度 | 整段文本（除首 token） | 通常只算 assistant 回复 | **是**，联合 → 条件 |
| 初始化 | 随机，或从已有权重继续 | 预训练好的基座 | 否，只改变起点 |
| 超参 | 大 LR、长训练、warmup 占比小 | 小 LR、1–3 epoch、warmup 占比大 | 否 |
| 评估 | 困惑度、下游任务 | 任务成功率、胜率、格式合规 | 否 |

把这张表和正文那句话对照：正文只讲了第一行和第三行的一部分（数据 + "只算输出"），漏掉了初始化、超参和评估。**"核心差异"不是一个点，而是一组工程选择。**

### 1.2 数学上到底差在哪：联合 vs 条件

设一条样本是 prompt $x$ 接 response $y$，拼成 $z=(x,y)$。

**Pretrain（全序列）**：

$$
\mathcal{L}_{\text{pre}}
= -\frac{1}{T-1}\sum_{t=2}^{T}\log p_\theta(z_t\mid z_{<t}).
$$

由链式法则：

$$
\log P_\theta(z)
= \underbrace{\log P_\theta(x)}_{\text{prompt 的建模}}
+ \underbrace{\log P_\theta(y\mid x)}_{\text{response 的建模}}.
$$

**SFT（completion-only）**：

$$
\mathcal{L}_{\text{sft}}
= -\frac{1}{T_r}\sum_{t\in R}\log p_\theta(z_t\mid z_{<t}),
\quad R=\{T_p+1,\dots,T\}.
$$

它只保留第二项：

$$
\log P_\theta(y\mid x)
= \sum_{t\in R}\log p_\theta(y_t\mid x,y_{<t}).
$$

所以两者不是"两个不同的损失函数"，而是**同一个交叉熵在两组不同位置上的求和**。这也是为什么正文说"SFT 只需改数据处理"——从 `Trainer` 的角度看确实如此；但从目标函数的角度看，你换掉的是"要建模什么"。

### 1.3 三个反例：别把这句话当定义

**反例一：SFT 也可以全序列算 loss。** 一些工作把 prompt 和 response 一起算，理由是想让模型也学习用户问题的分布，或者数据里 prompt 本身就包含需要记忆的知识。这时 SFT 的损失和 Pretrain 在形式上完全一样，只是数据换成了指令对。

**反例二：Pretrain 也可以只算部分 token。** 比如对长文档只监督后半段、对代码只监督注释之外的部分、对多语言数据按语言加权。只要 mask 不是全 1，它就不再是"全部 text"。

**反例三：SFT 数据不一定是"指令对"。** 翻译、摘要、风格迁移、工具调用轨迹、多轮客服对话，都可以是 SFT 数据。它们的共同点是"有输入、有希望模型生成的目标"，而不是"必须是一问一答"。

所以更稳的判据是：

> **看监督信号落在哪些 token 上，而不是看数据集叫什么名字。**

### 1.4 一个容易被忽略的推论：mask 会改变有效学习率

全序列损失对每个 token 的权重是 $1/(T-1)$；completion-only 对每个回复 token 的权重是 $1/T_r$。两者之比：

$$
\frac{1/T_r}{1/(T-1)} = \frac{T-1}{T_r}.
$$

如果回复只占整段的 10%，那么每个回复 token 的梯度权重会被放大 **约 10 倍**。这意味着：

- 从全序列切到 completion-only，**不能只改 mask 不改 LR**；否则回复上的有效步长会突然变大。
- 反过来，SFT 的 LR 通常比 Pretrain 小（$10^{-5}$ 量级 vs $10^{-4}$ 量级），一部分原因就是 mask 已经把回复 token 的权重放大了。
- 这也是"不同代码库的 SFT loss 不能直接比大小"的原因：分母不同，loss 的尺度就不同。

下一节把这件事算成一个具体数字。

---

## 2. loss mask 的第一性原理

### 2.1 CLM 的 shift：为什么第一个 label 被丢掉

给定序列 $z_1,\dots,z_T$，模型在每个位置输出对下一个 token 的分布。训练时把 logits 和 labels 错开一位：

$$
\text{logits}[:, :-1] \quad\text{对}\quad \text{labels}[:, 1:].
$$

也就是：位置 $t$ 的 logit 预测 $z_{t+1}$。因此：

- 位置 1 的 label（$z_1$）没有"前一个位置"来预测它，被丢掉；
- 位置 $T$ 的 logit 没有对应的下一个 token，被丢掉；
- 一条长度 $T$ 的序列贡献 $T-1$ 个监督位置。

写成公式：

$$
\mathcal{L}
= -\frac{1}{T-1}\sum_{t=2}^{T}\log p_\theta(z_t\mid z_{<t}).
$$

注意这里的 $p_\theta(z_t\mid z_{<t})$ 已经包含了 causal mask：位置 $t$ 只能看到 $<t$。

### 2.2 加 mask 后的精确形式

$$
\mathcal{L}_{\text{mask}}
= -\frac{1}{\sum_{t=2}^{T} m_t}
\sum_{t=2}^{T} m_t\log p_\theta(z_t\mid z_{<t}),
\quad m_t\in\{0,1\}.
$$

三个等价视角：

| 视角 | 怎么说 | 容易推出的结论 |
| --- | --- | --- |
| 梯度视角 | 把 $m_t=0$ 的位置梯度置零 | prompt 不直接产生 next-token 梯度，但仍通过 attention 影响回复 |
| 样本加权视角 | 每个被监督 token 权重 $1/\sum m_t$ | mask 改变了有效学习率 |
| 概率视角 | 最大化 $\log P(y\mid x)$，而不是 $\log P(x,y)$ | 目标从联合分布变成条件分布 |

### 2.3 手算：mask 前后 loss 差多少

假设一条样本有 10 个回复 token，模型对正确 token 的预测概率分别是：

$$
0.9,\ 0.8,\ 0.7,\ 0.6,\ 0.5,\ 0.4,\ 0.3,\ 0.2,\ 0.1,\ 0.05.
$$

逐项算 $-\ln p$：

| token | $p$ | $-\ln p$ |
| --- | --- | --- |
| 1 | 0.90 | 0.105 |
| 2 | 0.80 | 0.223 |
| 3 | 0.70 | 0.357 |
| 4 | 0.60 | 0.511 |
| 5 | 0.50 | 0.693 |
| 6 | 0.40 | 0.916 |
| 7 | 0.30 | 1.204 |
| 8 | 0.20 | 1.609 |
| 9 | 0.10 | 2.303 |
| 10 | 0.05 | 2.996 |

求和：

$$
10.917,\qquad \mathcal{L}_{\text{sft}}=\frac{10.917}{10}=1.092.
$$

现在假设 prompt 有 9 个 token，模型对它们非常自信，每个 $p=0.99$，即每个 $-\ln p=0.01005$。如果**不 mask**，把 19 个位置一起平均：

$$
\mathcal{L}_{\text{full}}
=\frac{10.917+9\times0.01005}{19}
=\frac{11.007}{19}
=0.579.
$$

同一个模型、同一批数据，**只因为分母从 10 变成 19，报告的 loss 就从 1.092 掉到 0.579**。这就是为什么：

- 不能拿 SFT 的 loss 和 Pretrain 的 loss 比；
- 不能拿两个 mask 实现不同的代码库的 loss 比；
- 早停、选 checkpoint 时，最好用**固定的验证集 + 任务指标**，而不是只看训练 loss。

### 2.4 mask 掉 prompt，不等于"不学指令"

这是最常见的误解。拆开看：

1. **前向仍然看 prompt。** 回复位置的 hidden state 通过 attention 读取了 prompt 的每一层表示；prompt 的 token 仍然是条件。
2. **梯度仍然会流到 prompt 的表示。** 虽然 prompt 位置的 next-token 预测不被监督，但回复 loss 对 prompt hidden state 的偏导不为零，所以模型仍在学习"怎样表示指令"。
3. **只是不再直接要求模型预测用户会说什么。** 对指令跟随来说，用户的话是给定条件，不是要生成的目标；把它从损失里去掉，和推理时的用法一致。

反过来，**全序列 loss 也不是错**。它让模型同时建模用户分布，可能带来更好的鲁棒性，但也会把大量容量花在"预测用户提问"上。如果 prompt 很长、回复很短，不 mask 会让 prompt 主导梯度。手算：prompt 1500 token、回复 200 token，prompt 占 $1500/1700=88.2\%$ 的监督位置。这时模型主要在学"怎么说话像用户"，而不是"怎么回答"。

### 2.5 一个边界：mask 不是免费的

completion-only 有三个代价：

| 代价 | 原因 | 缓解 |
| --- | --- | --- |
| 有效学习率变大 | 分母从 $T$ 变成 $T_r$ | 降低 LR，或按 token 数重加权 |
| 短回复被过度重视 | 每个样本的回复长度不同 | 按 token 数归一化，或按长度分桶 |
| 模型可能不会"接话" | 只学回复，不学用户轮次的生成 | 多轮数据里保留角色标记的监督，或混入少量全序列 loss |

第三条在多轮对话里尤其明显：如果所有 assistant 轮都 mask 掉角色头，模型可能不擅长从 `<|im_start|>` 开始生成完整的一轮。多数推理框架会帮你补上 `<|im_start|>assistant\n`，所以实践上没问题；但如果你要做"模型自己决定何时开口"的 agent，就要重新考虑。

---

## 3. 把 SFT 样本拆到 token 级

这一节把正文 `finetune.py` 的 `preprocess` 逐行拆开。看懂这段，SFT 就没有黑箱了。

### 3.1 Qwen 的 chat template 骨架

Qwen2.5 的对话格式：

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>human
{用户输入}<|im_end|>
<|im_start|>assistant
{模型回复}<|im_end|>
```

对应 token（表中用 `im_start`/`im_end` 代指带竖线的完整特殊 token，避免破坏 Markdown 表格）：

| 片段 | token | 数量 |
| --- | --- | --- |
| `im_start` | 151644 | 1 |
| `system` | 普通 BPE | $k$（Qwen 里通常是 1） |
| `\n` | 198 | 1 |
| 系统提示词 | 普通 BPE | $m$ |
| `im_end` | 151645 | 1 |
| `\n` | 198 | 1 |

所以 system 段总长：

$$
1+k+1+m+1+1 = k+m+4.
$$

代码里的 `len(system) - 3` 中的 3，就是 `<|im_start|>`、`<|im_end|>`、`\n` 各一个 token。**它不是魔法数，是这三个固定 token 的长度。**

### 3.2 `preprocess` 逐行对照

下面用 `IM_START` 代指 `<|im_start|>`，`IM_END` 代指 `<|im_end|>`，避免表格里的竖线把单元格切开。

| 代码 | 作用 | 要注意什么 |
| --- | --- | --- |
| `im_start = tokenizer(IM_START).input_ids` | 取特殊 token id | 应为 1 个 token |
| `im_end = tokenizer(IM_END).input_ids` | 取回合结束 id | 应为 1 个 token |
| `IGNORE_TOKEN_ID = tokenizer.pad_token_id` | 掩码值 | **应为 -100**，见 E1 |
| `_system = tokenizer('system').input_ids + nl_tokens` | `system\n` | 长度 $k+1$ |
| `system = im_start + _system + msg + im_end + nl` | 完整 system 段 | 长度 $k+m+4$ |
| `target += im_start + [IGNORE]*(len(system)-3) + im_end + nl` | system 不算 loss | 掩码 $k+m+1$ 个位置 |
| `_input_id = tokenizer(role) + nl + value + im_end + nl` | 一轮对话 | 长度 $L+1+r+2$ |
| human 的 `_target` | 人类轮不算 loss | 掩码 role、`\n`、value |
| assistant 的 `_target` | 只算回复 | 掩码 role 和 `\n`，保留 value |
| `input_id += [pad]*(max_len-len)` | 右侧补 pad | 超长时长度为负，不补 |
| `target += [IGNORE]*(max_len-len)` | 标签补忽略 | 同上 |
| `input_ids.append(input_id[:max_len])` | 截断 | 可能切在半轮中间 |
| `attention_mask=input_ids.ne(pad_id)` | 1/0 掩码 | pad 与 eos 相同会误伤 |

### 3.3 长度恒等式：为什么 assert 能过

设一轮里：

- role token 数 $L$（`<|im_start|>human` 或 `<|im_start|>assistant`，通常 $L=2$）；
- 换行 1 个；
- value token 数 $r$；
- `<|im_end|>` 1 个；
- 结尾换行 1 个。

则：

$$
\text{len}(\text{\_input\_id}) = L+1+r+2 = L+r+3.
$$

**human 轮**：

$$
\text{target}=1+(L+r+3-3)+1+1 = L+r+3.
$$

**assistant 轮**：

$$
\text{target}=1+L+(L+r+3-L-3)+1+1 = L+r+3.
$$

两边相等，所以 `assert len(input_id) == len(target)` 能过。注意这不是"代码碰巧对"，而是**掩码数量刚好等于被替换的长度**。但这也意味着：一旦 tokenizer 把 `<|im_end|>` 切成两个 token，或者把 `\n` 切成 `\r\n` 两个 token，恒等式就破了，`assert` 会立刻报错。这是好事——它至少不会静默错位。

### 3.4 一条 20 token 的完整对照表

为了让表能读，下面用符号代替 token（`A` 是 `<|im_start|>` 的简写，`E` 是 `<|im_end|>` 的简写；表格里同样不写竖线）：

| 符号 | 含义 |
| --- | --- |
| `A` | im_start 开始符 |
| `S` | `system` |
| `U` | `human` |
| `R` | `assistant` |
| `N` | `\n` |
| `E` | im_end 结束符 |
| `h` | 系统提示词（示例里取 1 个 token） |
| `你,好` | 用户输入 |
| `答,案` | 模型回复 |
| `P` | 不监督（本文用 -100 表示；正文代码用 pad_id） |

| 位置 | input | label | 是否监督 | 说明 |
| --- | --- | --- | --- | --- |
| 0 | A | A | 否（shift 丢弃） | 序列开头 |
| 1 | S | P | 否 | system 角色 |
| 2 | N | P | 否 | `system` 后的换行 |
| 3 | h | P | 否 | 系统提示词（1 个 token） |
| 4 | E | E | 是 | 学会结束 system |
| 5 | N | N | 是 | 学会换行 |
| 6 | A | A | 是 | 学会开始人类轮 |
| 7 | U | P | 否 | human 角色 |
| 8 | N | P | 否 | 换行 |
| 9 | 你 | P | 否 | 用户输入 |
| 10 | 好 | P | 否 | 用户输入 |
| 11 | E | E | 是 | 学会结束人类轮 |
| 12 | N | N | 是 | 换行 |
| 13 | A | A | 是 | 学会开始 assistant 轮 |
| 14 | R | P | 否 | assistant 角色被掩码 |
| 15 | N | P | 否 | 换行被掩码 |
| 16 | 答 | 答 | 是 | 回复第一个 token |
| 17 | 案 | 案 | 是 | 回复第二个 token |
| 18 | E | E | 是 | 学会结束回复 |
| 19 | N | N | 是 | 换行 |

数一下监督位置：4、5、6、11、12、13、16、17、18、19，共 10 个。总长 20，第一个被 shift 丢掉，剩 19 个候选，其中 9 个被掩码（1、2、3、7、8、9、10、14、15），所以 $19-9=10$。对上了。

从这张表能看出几个容易忽略的点：

1. **`E` 和 `N` 是监督的。** 模型要学会在用户说完后输出 `<|im_end|>`，在回复结束后也输出 `<|im_end|>`。如果只监督"答、案"两个 token，模型可能不会停。
2. **assistant 的角色头 `R` 被掩码。** 模型不需要学"assistant"这个词，因为推理模板已经写好了。这是有意的取舍，不是 bug。
3. **`A` 在每个回合开头是监督的。** 所以模型学会了"换行之后应该出现 `<|im_start|>`"，这对多轮续写很重要。
4. **system 段整体不监督。** 推理时 system 也是给定的，所以合理。

### 3.5 多轮对话：为什么每一轮 assistant 都要算

多轮样本拼成一条长序列后，第 $k$ 轮 assistant 的损失是：

$$
-\sum_{t\in R_k}\log p_\theta(y_t^{(k)}\mid x^{(1)},y^{(1)},\dots,x^{(k)}).
$$

它 condition 在前面所有轮上，这正是多轮对话想要的：模型要学会"接着上文回答"，而不是"只看最后一句话回答"。

如果你把每一轮拆成独立样本、只保留当前 user，会丢掉两样东西：

- **指代**：第 3 轮的"它"指第 1 轮提到的实体；
- **状态**：用户在前几轮已经说过的偏好、约束、已完成的步骤。

所以多轮数据要么整段拼接（本文做法），要么用带对话状态的样本构造；不要简单拆成单轮。

### 3.6 system 要不要算 loss

两种做法都合理，取决于目标：

| 做法 | 适合 | 代价 |
| --- | --- | --- |
| mask system | 推理时 system 固定由模板提供 | 模型不会主动生成 system 提示 |
| 监督 system | 希望模型能自己写 system prompt、或做角色扮演 | 系统提示的分布会进入损失，可能过拟合模板 |

本文选择 mask，和 Qwen 官方脚本一致。对大多数业务 SFT，这就够了。

### 3.7 截断、padding、attention_mask 三件套

**（1）padding 放右边。** 训练时 causal attention 只看左边，右边的 pad 不会影响回复位置的表示。生成时才需要左 padding，因为要从最后一个位置继续。

**（2）padding 的 label 必须是 -100。** 这是 PyTorch `CrossEntropyLoss(ignore_index=-100)` 的默认约定。如果填 pad_id（比如 151643），它是一个合法的词表 id，损失会把它当成"正确类别"，模型会被训练去预测 pad。

**（3）`attention_mask` 要盖住 pad。** 否则 pad 会作为 key 被注意力读到。本文代码用 `input_ids.ne(pad_id)`，在 Qwen 上能用，但有两个隐患：

- 如果 `pad_id == eos_id`（LLaMA 系常见），文本里真正的 EOS 也会被 mask 掉；
- 如果 pad_id 是 `<|endoftext|>`，而文本里真的出现这个 token，也会被误判。

更稳的写法是单独维护一个 `attention_mask`，在构造时显式写 1/0，而不是靠 id 反推。

**（4）截断要小心。** 本文直接 `input_id[:max_len]`，如果第 2048 个 token 落在回复中间：

- 回复没有 `<|im_end|>`，模型学到"话说一半就结束"；
- 后面的轮次被静默丢掉；
- 如果截断点落在 `<|im_start|>` 和 `<|im_end|>` 之间，标签对齐仍然成立，但语义已经断了。

更稳的策略：

| 策略 | 做法 | 适用 |
| --- | --- | --- |
| 丢弃超长 | 超过 max_len 的样本直接跳过，并记录比例 | 数据量足够 |
| 保留最近轮 | 从前面截断，保留最后一轮完整对话 | 多轮客服 |
| 按轮截断 | 以轮为单位删，不切在轮中间 | 需要保留格式 |
| 分段 | 超长对话拆成多个样本，共享前文摘要 | 长对话 |

### 3.8 一个自检脚本：把监督位置 decode 出来

训练前跑一遍，能省很多调试时间：

```python
def audit_one(input_ids, labels, tokenizer, n=40):
    assert len(input_ids) == len(labels)
    rows = []
    for i in range(min(n, len(input_ids))):
        y = labels[i]
        if y == -100:
            rows.append((i, tokenizer.decode([input_ids[i]]), "IGNORE"))
        else:
            rows.append((i, tokenizer.decode([input_ids[i]]),
                         tokenizer.decode([y])))
    for i, x, y in rows:
        print(f"{i:3d}  in={x!r:24s}  label={y!r}")

# 关键检查：把所有非 -100 的 label 拼起来，应该约等于
# "system 的 im_end + 每轮回复 + im_end"，而不包含 human 的正文
```

更严格的做法是：把 `labels != -100` 的位置取出来，decode 成字符串，人工看一眼。如果里面出现了用户的问题原文，说明 mask 漏了；如果回复被截断，说明 `max_len` 太小。

---

## 4. 正文的十八个坑：从"能跑"到"算对"

这一节不是挑刺，而是把"能跑通"和"训练目标正确"之间的差距摊开。下面每一条都给：现象、原因、修法。

### E1（最重要）`IGNORE_TOKEN_ID = tokenizer.pad_token_id`

**现象**：训练不报错，loss 正常下降，但模型在推理时容易在句尾重复、停不下来，或者对 padding 位置产生奇怪的预测。

**原因**：Qwen2.5-1.5B 的 `pad_token_id` 是 **151643**（`<|endoftext|>`），它是一个合法的词表 id，不是 `-100`。PyTorch 的 `CrossEntropyLoss` 只把 `-100` 当作"忽略"，其他值都会被当成正确类别。于是：

- padding 位置的 label 是 151643，模型被要求在这些位置预测 `<|endoftext|>`；
- 这些位置的 query 被 `attention_mask=0` 挡住，hidden state 没有意义，但 loss 仍然在推它们；
- 每条样本的监督位置数固定是 2047（2048 减去 shift 丢掉的第一个），分母不再反映真实回复长度。

**修法**：

```python
IGNORE_TOKEN_ID = -100
```

并且在构造完 `targets` 后，把 padding 位置显式设为 -100。注意不要用 `targets[targets == pad_id] = -100` 去反推，因为文本里可能真的有 `<|endoftext|>`；应该在补 padding 的那一行直接写 -100。

**为什么正文会这么写**：Qwen 官方旧版脚本里 `IGNORE_TOKEN_ID = tokenizer.pad_token_id`，而 Qwen 的 pad 恰好是 `<|endoftext|>`，很多人直接抄了。它在 Qwen 的官方 SFT 里也可能"看起来能跑"，但语义上是错的。正文自己也写了"目前主流 LLM IGNORE_TOKEN_ID 一般设置为 -100"，代码和文字自相矛盾。

### E2 padding 位置仍然进入 loss，分母恒为 2048

这是 E1 的直接后果，但值得单独说，因为它会掩盖另一个问题。

| 情况 | 每条样本的监督位置数 | 后果 |
| --- | --- | --- |
| E1 未修 | 2047（固定） | 分母恒定，短回复被 padding 稀释；padding 位置产生噪声梯度 |
| E1 已修 | 回复 token 数（可变） | 分母反映真实监督量，但暴露出"梯度累积按 micro-batch 平均"的问题 |

也就是说：**修了 E1，才会看到 E2 的第二层。** 很多人修完 -100 发现 loss 曲线变了、训练不稳定，以为是 -100 的锅，其实是分母从"固定 2048"变成了"每条样本不同"，梯度累积的归一化假设不再成立。详见 §6.3。

### E3 只读前 10000 条，而且 `readlines()` 先把整个文件读进内存

```python
with open(data_args.train_files) as f:
    lst = [json.loads(line) for line in f.readlines()[:10000]]
```

两个问题：

1. **静默截断**。BelleGroup 的 `train_3.5M_CN.json` 有约 350 万条，这里只取 1 万条，等于丢掉了 99.7% 的数据。日志里只打印 `训练样本总数:10000`，不会提醒你"这不是全量"。
2. **`readlines()` 不是流式**。它先把整个文件读成一个 list，再切片。文件有几个 GB 时，内存峰值和"读全量"一样。想省内存应该用 `itertools.islice`。

**修法**：

```python
from itertools import islice
with open(data_args.train_files) as f:
    lst = [json.loads(line) for line in islice(f, 10000)]
```

如果就是要全量，去掉切片，并用 `datasets` 或流式 Dataset，不要一次性 list。

### E4 `--block_size` 在 SFT 里失效

`finetune.py` 解析了 `data_args.block_size`，但真正用的是：

```python
train_dataset = SupervisedDataset(lst, tokenizer=tokenizer, max_len=2048)
```

硬编码 2048。`finetune.sh` 里的 `--block_size 2048` 只是碰巧和硬编码一致，改小或改大都不会生效。

**修法**：

```python
max_len = data_args.block_size or 2048
train_dataset = SupervisedDataset(lst, tokenizer=tokenizer, max_len=max_len)
```

### E5 `CUDA_VISIBLE_DEVICES=0,1` 没有导出

`pretrain.sh` 和 `finetune.sh` 的第一行都是：

```bash
CUDA_VISIBLE_DEVICES=0,1

deepspeed ...
```

在 bash 里，**单独一行 `VAR=value` 只设置当前 shell 的变量，不会 export 给子进程**。`deepspeed` 是子进程，它看不到这个变量，于是会使用所有可见 GPU，而不是你指定的 0、1。多卡机器上这会导致"我明明指定了两张卡，怎么八张都在跑"。

**修法**：

```bash
export CUDA_VISIBLE_DEVICES=0,1
```

或者直接写在命令前面：

```bash
CUDA_VISIBLE_DEVICES=0,1 deepspeed ...
```

### E6 `torch_dtype` 是死参数

`ModelArguments` 里有：

```python
torch_dtype: Optional[str] = field(default=None, ...)
```

但 `from_pretrained` 的调用里没有传它：

```python
model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
```

所以 `--torch_dtype bfloat16` 不生效。模型按 `from_pretrained` 的默认 dtype 加载（通常是 fp32，除非你显式 `torch_dtype="auto"` 并让 config 的 `torch_dtype` 生效），显存会比预期高。

**修法**：

```python
import torch
dtype = getattr(torch, model_args.torch_dtype) if model_args.torch_dtype else None
model = AutoModelForCausalLM.from_pretrained(
    model_args.model_name_or_path,
    torch_dtype=dtype,
    trust_remote_code=True,
)
```

或者统一用 `torch_dtype="auto"`，让 config 决定。

### E7 `IterableWrapper` 把 map-style Dataset 变成了 iterable，等于关掉 shuffle

```python
train_dataset = IterableWrapper(train_dataset)
```

`Trainer` 看到 `IterableDataset` 时，不会创建 `RandomSampler`，而是按数据源顺序迭代。也就是说：

- 每个 epoch 的顺序一样；
- 如果文件按任务/来源排序，模型会连续看到同一类样本，梯度有系统性偏差；
- `--seed` 对数据顺序没有影响。

**修法**：直接传 `train_dataset`，不要包 `IterableWrapper`。如果数据确实要流式读，自己在 Dataset 里做 shuffle buffer，或者用 `datasets` 的 `shuffle()`。

### E8 base 与 instruct 的 EOS 不是同一个 token

这是本章最隐蔽的坑之一。Qwen2.5-1.5B 的两个 tokenizer（表中 `endoftext` 指 `<|endoftext|>`，`im_end` 指 `<|im_end|>`）：

| 模型 | `eos_token` | `eos_token_id` | `pad_token` |
| --- | --- | --- | --- |
| Qwen2.5-1.5B（base） | `endoftext` | 151643 | `endoftext` |
| Qwen2.5-1.5B-Instruct | `im_end` | 151645 | `endoftext` |

正文用 base 模型做 SFT，训练目标是让模型输出 `<|im_end|>`（151645）。但 base 的 `tokenizer.eos_token_id` 是 151643。推理时如果直接：

```python
model.generate(**inputs, eos_token_id=tokenizer.eos_token_id)
```

模型会在 151643 停，而不是在 151645 停。它可能一直生成到 max_new_tokens，看起来像"停不下来"。

**修法**（任选）：

```python
model.generate(**inputs, eos_token_id=[151645, 151643])
```

或者：

```python
tokenizer.eos_token = "<|im_end|>"
tokenizer.eos_token_id = 151645
```

或者直接用 Instruct 版做基座（它的 eos 就是 im_end）。这也解释了为什么很多人"用 base 自己 SFT 完，效果不如官方 Instruct"——不一定是模型没训好，可能是停止符没对上。

### E9 6.3.5 用 `AutoModel` 加载因果语言模型

```python
from transformers import AutoTokenizer, AutoModel
model = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True)
```

`AutoModel` 返回的是**裸模型**（例如 `Qwen2Model`），没有 `lm_head`，`forward` 也不接受 `labels`。后面 `Trainer` 传 `labels` 时会报 `unexpected keyword argument 'labels'`，或者根本不算 loss。

**修法**：

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
```

### E10 `W_0` 应为 `W_o`，`d/k` 说反了

正文 6.3.3：

> LoRA 技术主要应用在注意力模块的四个权重矩阵：$W_q$、$W_k$、$W_v$、$W_0$

最后一个应该是 $W_o$（output projection），不是 $W_0$（预训练权重）。

同一节：

> 对于预训练的权重参数矩阵 $W_0\in R^{d\times k}$（$d$ 为上一层输出维度，$k$ 为下一层输入维度）

这里反了。对线性层 $y=Wx$，$W\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$：

- 行数 $d$ 是**本层输出维度**；
- 列数 $k$ 是**本层输入维度**。

"上一层输出维度"等于本层输入维度，所以正文把 $d$ 和 $k$ 都说成了输入侧，和 $W_0\in R^{d\times k}$ 对不上。正确说法：

> $d$ 为本层输出维度，$k$ 为本层输入维度；LoRA 用 $B\in\mathbb{R}^{d\times r}$、$A\in\mathbb{R}^{r\times k}$，使 $\Delta W=BA$ 的秩不超过 $r$。

### E11 LoRA 段落的三处概念问题

| 原文 | 问题 | 更准确的说法 |
| --- | --- | --- |
| "LoRA 事实上就是一种改进的 Adapt Tuning 方法" | 机制不同：Adapter 加层，LoRA 加低秩旁路且可合并 | 两者同属 PEFT，但 LoRA 不是 Adapter 的变体；它是对 $\Delta W$ 的重参数化 |
| "同时调整 $W_q$ 和 $W_v$ 会产生最佳结果" | 论文原话是"best performance overall"，但在同等参数预算下，四个全调在 MNLI 上略高 | $W_q+W_v$ 是性价比最高的选择；预算相同时，全调四个可持平或略好；$r=1$ 就可能有竞争力 |
| "不推荐使用 LoRA 进行模型预训练或后训练" | 和本节自己推荐的 DPO/KTO + LoRA 矛盾 | 不推荐的是**继续预训练/知识注入**；SFT、DPO、KTO 用 LoRA 非常常见 |

第三条尤其要注意：如果 LoRA 不能做后训练，那 6.3.5 整节和"DPO、KTO 加入 LoRA"的建议就自我否定了。作者想说的应该是"LoRA 难以注入新知识"，而不是"不能做后训练"。

### E12 "Trainer 一键支持 TP/PP"是过度宣传

正文 6.1.1：

> 通过简单配置训练参数，即可实现数据并行、模型并行、流水线并行的混合并行训练

更准确地说：

- `Trainer` 原生支持 DDP、FSDP、DeepSpeed ZeRO；
- DeepSpeed 配置里可以写 tensor/pipeline parallel，但 `Trainer` 的集成主要是 ZeRO，**没有真正的 pipeline 调度**；
- Megatron-LM 不是 `Trainer` 的后端；
- 百亿参数在 8×A100 80GB 上"能跑"是合理的（见 §7），但"轻松"是营销词。

### E13 `ds_config_zero.json` 文件名笔误

正文 6.1.5 写"此处加载了 `ds_config_zero.json`"，实际文件是 `ds_config_zero2.json`，脚本里也是后者。小问题，但会让读者找不到文件。

### E14 `logger.info` 的位置参数会触发 logging error

`pretrain.py` 里有：

```python
logger.info('训练集特征：', column_names)
```

`logger.info(msg, *args)` 会把 `column_names` 当成 `%` 格式化的参数。msg 里没有 `%s`，于是 `'...' % (['text'],)` 抛 `TypeError: not all arguments converted during string formatting`。logging 默认会捕获并打印一段 `--- Logging error ---`，训练通常继续，但日志里会多出吓人的堆栈。

**修法**：

```python
logger.info(f'训练集特征：{column_names}')
```

### E15 配方问题：`lr=1e-4`、`3 epochs`、`warmup=200`，但只有 237 步

这三个数单独看都正常，放在一起就病态了。先把步数算出来（见 §7.6）：

- 10,000 条样本；
- 2 卡 × 每卡 16 × 梯度累积 4 = 全局 batch 128；
- 每 epoch $10000/128\approx 79$ 步；
- 3 epoch 共约 237 步；
- warmup 200 步，占总步数的 **84.4%**。

也就是说，学习率几乎整场都在爬坡，只在最后 37 步达到峰值，然后训练结束。模型相当于"还没热身完就下课"。

更合理的配置：

| 参数 | 正文 | 建议 | 理由 |
| --- | --- | --- | --- |
| 学习率 | 1e-4 | 1e-5 – 5e-5（全参） | 1.5B 全参 SFT，1e-4 偏大，容易遗忘/发散 |
| epoch | 3 | 1–2，先看验证集 | 1 万条 × 3 轮很容易过拟合 |
| warmup | 200 步 | 总步数的 3%–10% | 237 步的话约 7–24 步 |
| 数据量 | 1 万条 | 全量或按任务分层采样 | 1 万条不足以覆盖 BelleGroup 的多样性 |

如果确实要用 1e-4，至少把 warmup 降到 20 步左右，并加验证集早停。

### E16 `group_texts` 没有文档分隔符，尾部被丢

详见 §5。这里先记一笔：`result["labels"] = result["input_ids"].copy()` 是对的，但 `chain(*examples[k])` 直接把多篇文档首尾相接，中间没有 EOS/BOS。模型会学到"上一篇的结尾接下一篇的开头"这个虚假转移。

### E17 6.4 的 WIP 文档编号错位

`6.4[WIP] 偏好对齐.md` 里最后一节标题是 `## 7.2.2 奖励模型训练`，但文件属于第六章。这是从其他章节草稿复制过来的残留。内容也在"奖励模型训练"处截断，属于 WIP。阅读时以第四章笔记里的 RLHF/DPO 推导为准。

---

## 5. 预训练侧：packing、EOS 与块边界

### 5.1 正文 `group_texts` 做了什么

```python
def group_texts(examples):
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    if total_length >= block_size:
        total_length = (total_length // block_size) * block_size
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result
```

它把一批样本的所有 token 首尾相接，再按 2048 切块。优点是**利用率 100%**：除了最后一点尾巴，没有 padding 浪费。缺点是三个。

### 5.2 三个问题

**（1）没有 EOS/BOS，文档边界被抹平。**

假设两篇文档：

```text
文档 A：... 今天天气很好。
文档 B：新华社北京 12 月 1 日电 ...
```

拼接后模型看到的是：

```text
... 今天天气很好。新华社北京 12 月 1 日电 ...
```

它会被训练成"在 A 的结尾预测 B 的开头"。这个转移在真实语言里几乎不存在，是人工制造的噪声。更糟的是，模型没有学到"文档结束时应该输出 EOS"，所以推理时不会自然停。

**（2）尾部被丢弃。**

`total_length = (total_length // block_size) * block_size` 把不足一块的尾巴扔掉。对大数据集这是千分之几的损失，可以接受；但如果你在小数据集上调试，可能丢掉很大比例。更稳的做法是显式记录丢弃的 token 数。

**（3）短 batch 会产出短块。**

如果某个 batch 拼接后的总长度小于 `block_size`，`total_length` 不会被向下取整，`range(0, total_length, block_size)` 会产出一个长度小于 2048 的块。`default_data_collator` 要求同一 batch 内形状一致，混合长度会报错。正常大数据不会触发，但小样本调试时会。

### 5.3 三种 packing 方案

| 方案 | 做法 | 利用率 | 边界污染 | 实现复杂度 | 适合 |
| --- | --- | --- | --- | --- | --- |
| 直接拼接（正文） | 文档首尾相接，按块切 | 接近 100% | 有，且无 EOS | 低 | 大数据、只关心语言建模 |
| 加 EOS 再拼接 | 每篇文档末尾加 EOS，再切块 | 接近 100% | 有，但 EOS 给了边界信号 | 低 | 大多数预训练 |
| 块对角 mask | 每条样本独立，attention 不跨样本 | 接近 100% | 无 | 高（需要 varlen kernel） | 高质量训练、长文档 |
| 逐样本 padding | 不拼接，pad 到 max_len | 低（长尾时很浪费） | 无 | 最低 | 小数据、调试 |

工程上最常见的是第二种：**加 EOS 再拼接**。它不解决 attention 跨文档的问题，但至少让模型知道"这里应该停"，推理时能停。要彻底解决跨文档污染，需要块对角 attention mask（Megatron 的 `reset_attention_mask`、FlashAttention 的 varlen 接口）。

### 5.4 手算：边界污染有多大

假设平均每篇文档 700 token，块长 2048：

$$
\frac{2048}{700}\approx 2.93
$$

每个块大约有 3 篇文档、3 个边界。边界位置占全部位置的比例：

$$
\frac{1}{700}\approx 0.143\%.
$$

看起来很小，但要注意两点：

- 这是**系统性偏差**，不是随机噪声；模型每步都会在边界处学到错误转移；
- 真正致命的不是比例，而是**没有 EOS**：模型不知道"什么时候该停"，生成长文本时会一直续写。

所以加 EOS 的收益主要不在"降低 0.14% 的噪声"，而在"给模型一个停止信号"。

### 5.5 一个带 EOS 的修正版

```python
def group_texts_with_eos(examples, tokenizer, block_size):
    eos = tokenizer.eos_token_id
    # 每篇文档末尾补 EOS，再拼接
    concatenated = []
    for doc in examples["input_ids"]:
        concatenated.extend(doc)
        concatenated.append(eos)
    # 只保留完整的块，尾巴显式丢弃
    n_blocks = len(concatenated) // block_size
    blocks = [concatenated[i * block_size:(i + 1) * block_size]
              for i in range(n_blocks)]
    return {
        "input_ids": blocks,
        "labels": [b.copy() for b in blocks],
        "attention_mask": [[1] * len(b) for b in blocks],
    }
```

如果你用的是 Qwen base，`eos_token_id` 是 151643（`<|endoftext|>`），正好适合做文档分隔符。如果你用的是 Instruct tokenizer，`eos` 是 `<|im_end|>`，用它做文档分隔也可以，但要和对话格式区分开——更稳的是显式加 `<|endoftext|>`。

### 5.6 "对全部 text 算 loss"的精确说法

一条长度 $T$ 的块，实际参与 loss 的是 $T-1$ 个位置：

- 位置 1 的 token 没有前文，不能作为目标；
- 位置 $T$ 的 logit 没有下一个 token，不参与；
- 如果块内有 padding，padding 位置也不该参与。

所以"对全部 text 算 loss"更精确的表述是：

> **对每个块中除首 token 外的所有非 padding 位置算 next-token 交叉熵。**

这句话也解释了为什么预训练的 loss 通常比 SFT 高：它要预测所有词，包括那些本身就不确定的词；SFT 只预测回复，而回复往往更模板化、更可预测。**loss 的绝对值没有可比性，除非分母和监督位置完全一致。**

---

## 6. Trainer 到底替你做了什么

### 6.1 训练循环伪代码

`Trainer.train()` 的核心逻辑可以压缩成：

```python
for epoch in range(num_train_epochs):
    for step, batch in enumerate(train_dataloader):
        with autocast(dtype=torch.bfloat16):
            outputs = model(**batch)
            loss = outputs.loss          # 已经是 mean over supervised tokens

        loss = loss / gradient_accumulation_steps
        loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
```

几个容易被忽略的点：

- **loss 已经归一化过**。HF 的 causal LM loss 默认是 `mean`，分母是当前 micro-batch 内非 -100 的 token 数。
- **梯度累积是"平均"，不是"求和"**。`loss / grad_accum` 让多个 micro-batch 的梯度平均，模拟大 batch。
- **梯度裁剪在 optimizer.step 之前**，裁剪的是累积后的梯度。
- **scheduler 按 optimizer step 走**，不是按 micro-batch 走。

### 6.2 collator：四种常见选择

| collator | 做什么 | 适合 | 坑 |
| --- | --- | --- | --- |
| `default_data_collator` | 直接 stack，不 pad | 已定长 / 已手动 pad | 变长会报错 |
| `DataCollatorWithPadding` | 按 batch 最长 pad `input_ids` 和 `attention_mask` | 变长输入 | 不会自动把 labels 的 pad 设成 -100 |
| `DataCollatorForSeq2Seq` | pad `input_ids`/`labels`，`label_pad_token_id=-100` | encoder-decoder、自定义 labels | 需要传 tokenizer |
| `DataCollatorForLanguageModeling(mlm=False)` | 生成 `labels=input_ids`，pad 设 -100 | 纯 CLM | 不适合已经有自定义 labels 的 SFT |

本文的 SFT 在 Dataset 里就 pad 到 2048，所以 `default_data_collator` 能跑；但这是"预 padding"，不是"动态 padding"，会浪费大量算力。见 §6.3 的手算。

### 6.3 梯度累积的归一化陷阱

假设两个 micro-batch：

- A：两条样本，监督 token 数 100 和 10，合计 110；
- B：两条样本，监督 token 数 100 和 100，合计 200。

HF 的 loss：

$$
L_A=\frac{1}{110}\sum_{t\in A}\ell_t,\qquad
L_B=\frac{1}{200}\sum_{t\in B}\ell_t.
$$

梯度累积两步后：

$$
L=\frac{L_A+L_B}{2}.
$$

于是 A 里的一个 token 权重是 $1/(2\times110)$，B 里一个 token 权重是 $1/(2\times200)$。**A 的 token 权重是 B 的 1.82 倍。** 如果 A 里正好是短回复，短回复就被过度重视了。

这不是 HF 的 bug，而是"按 micro-batch 平均"的固有近似。修法有三种：

| 方法 | 做法 | 代价 |
| --- | --- | --- |
| 按总 token 数归一化 | 自定义 `compute_loss`，用 `reduction="sum"`，最后除以全局 token 数 | 需要改 Trainer |
| 长度分桶 | 把长度接近的样本放同一个 batch | 实现简单，仍有残余偏差 |
| 固定监督长度 | 每条样本都 pad/截断到相同回复长度 | 浪费算力，但归一化简单 |

新版 transformers 提供了 `num_items_in_batch` 之类的机制来处理部分场景，但最稳的还是自己明确"分母是什么"。

### 6.4 梯度检查点：省多少显存，慢多少

**原理**：前向时不保存中间激活，只保存每层的输入；反向时重新算一遍前向。用时间换显存。

**省多少**：粗略估算，一层 Transformer 的激活大约包含 attention 的 Q/K/V、softmax、MLP 中间层等十几个张量。以 Qwen2.5-1.5B、batch 16、序列 2048、bf16 为例，单层输入大小：

$$
28\times2048\times16\times1536\times2\text{ B}
\approx 2.82\text{ GB}.
$$

如果不做 checkpointing，中间张量可能是这个数的 8–12 倍，即 20–30 GB；做了之后只保留层输入，约 2.8 GB。**省下 20 GB 左右，代价是反向多一次前向，训练慢约 30%。**

**边界**：梯度检查点不省参数、梯度和优化器状态的显存；它只省激活。所以如果你的瓶颈是 Adam 状态（全参训练常见），checkpointing 只能救一部分。

### 6.5 日志、checkpoint、resume

正文的 `get_last_checkpoint` + `resume_from_checkpoint` 是标准做法，逻辑是对的：

```python
last_checkpoint = get_last_checkpoint(training_args.output_dir)
...
trainer.train(resume_from_checkpoint=checkpoint)
```

几个实践建议：

| 项 | 建议 |
| --- | --- |
| `save_steps` | 按时间而不是按步数估：一次保存要几十秒到几分钟 |
| `save_total_limit` | 至少保留 2 个，防止最新 checkpoint 写坏 |
| `logging_steps` | 5–20；太密会被 I/O 拖慢 |
| `resume` | 确认 optimizer/scheduler 状态也恢复了，不只是权重 |
| `seed` | 固定种子，但要知道 DataLoader 的 worker 也会影响顺序 |

### 6.6 一个最小可复现的 SFT 骨架

把上面的坑都避开，核心代码大概是这样：

```python
IGNORE = -100

def build_example(messages, tokenizer, max_len):
    input_ids, labels = [], []
    for turn in messages:
        role = turn["role"]
        text = turn["content"]
        prefix = f"<|im_start|>{role}\n"
        suffix = "<|im_end|>\n"
        p_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        t_ids = tokenizer(text, add_special_tokens=False).input_ids
        s_ids = tokenizer(suffix, add_special_tokens=False).input_ids
        input_ids += p_ids + t_ids + s_ids
        if role == "assistant":
            labels += [IGNORE] * len(p_ids) + t_ids + s_ids
        else:
            labels += [IGNORE] * (len(p_ids) + len(t_ids) + len(s_ids))
    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    pad = max_len - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * pad
    labels += [IGNORE] * pad
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor([1] * (max_len - pad) + [0] * pad),
    }
```

这段和正文的区别只有三处：

1. `IGNORE = -100`，不是 pad_id；
2. `attention_mask` 显式构造，不靠 id 反推；
3. tokenize 片段时 `add_special_tokens=False`，避免在对话中间插入 BOS/EOS。

第 3 点很重要：正文的 `tokenizer(sentence["value"])` 默认会加特殊 token。Qwen 的 `add_bos_token=False`，所以碰巧没事；换成 LLaMA 系 tokenizer，就会在每个片段前插一个 BOS，序列里出现一堆不该有的 `<s>`。

---

## 7. 显存账本：1.5B 全参、LoRA、QLoRA

### 7.1 Qwen2.5-1.5B 到底有多少参数

配置（来自 `config.json`）：

| 项 | 值 |
| --- | --- |
| `hidden_size` | 1536 |
| `num_hidden_layers` | 28 |
| `num_attention_heads` | 12 |
| `num_key_value_heads` | 2 |
| `head_dim` | $1536/12=128$ |
| `intermediate_size` | 8960 |
| `vocab_size` | 151936 |
| `tie_word_embeddings` | true |
| `attention_bias` | true（Qwen2 默认） |

逐项数：

| 组件 | 形状 | 参数量 |
| --- | --- | --- |
| 词嵌入 | $151936\times1536$ | 233,373,696 |
| 每层 $W_q$ | $1536\times1536+1536$ | 2,360,832 |
| 每层 $W_k$ | $1536\times256+256$ | 393,472 |
| 每层 $W_v$ | $1536\times256+256$ | 393,472 |
| 每层 $W_o$ | $1536\times1536$ | 2,359,296 |
| 每层 `gate_proj` | $1536\times8960$ | 13,762,560 |
| 每层 `up_proj` | $1536\times8960$ | 13,762,560 |
| 每层 `down_proj` | $8960\times1536$ | 13,762,560 |
| 每层两个 RMSNorm | $2\times1536$ | 3,072 |
| **每层合计** | — | **46,797,824** |

28 层：

$$
28\times46{,}797{,}824=1{,}310{,}339{,}072.
$$

加词嵌入和最终 norm：

$$
1{,}310{,}339{,}072+233{,}373{,}696+1{,}536
=1{,}543{,}714{,}304.
$$

约 **1.544B**，和模型卡上的 1.5B 对得上。注意 `tie_word_embeddings=true`，所以 `lm_head` 和词嵌入共享，不重复计算。

### 7.2 全参训练的四本账

设参数量 $N=1.544\times10^9$。

| 项 | 精度 | 公式 | 大小 |
| --- | --- | --- | --- |
| 模型权重 | bf16 | $2N$ | 3.09 GB |
| 梯度 | bf16 | $2N$ | 3.09 GB |
| fp32 主权重 | fp32 | $4N$ | 6.17 GB |
| Adam $m$ | fp32 | $4N$ | 6.17 GB |
| Adam $v$ | fp32 | $4N$ | 6.17 GB |
| **合计** | — | $16N$ | **24.70 GB** |

这是"不做任何并行、不存激活"的静态内存。实际还要加：

- 激活：取决于 batch、序列长度、是否 checkpoint；
- 通信 buffer：DeepSpeed/ZeRO 的 bucket；
- 碎片：PyTorch 的 caching allocator 会留余量。

所以 24.7 GB 只是下限。单卡 24 GB 连权重+优化器都放不下，必须分片或换 LoRA/QLoRA。

### 7.3 ZeRO-0/1/2/3 在 2 卡上的账

设卡数 $K=2$。ZeRO 的核心是把"模型状态"切片：

| 阶段 | 切什么 | 每卡权重 | 每卡梯度 | 每卡优化器 | 合计 |
| --- | --- | --- | --- | --- | --- |
| ZeRO-0 | 不切 | 3.09 | 3.09 | 18.52 | 24.70 |
| ZeRO-1 | 优化器 | 3.09 | 3.09 | 9.26 | 15.44 |
| ZeRO-2 | 优化器 + 梯度 | 3.09 | 1.54 | 9.26 | 13.89 |
| ZeRO-3 | 优化器 + 梯度 + 权重 | 1.54 | 1.54 | 9.26 | 12.34 |

（单位 GB。优化器 = fp32 主权重 6.17 + Adam $m$ 6.17 + Adam $v$ 6.17 = 18.52。）

几个结论：

- **ZeRO-1 到 ZeRO-2 只省 1.54 GB**（梯度那一份），但通信模式更复杂；
- **ZeRO-2 到 ZeRO-3 再省 1.54 GB**（权重那一份），但每次前向都要 all-gather 权重，通信量更大；
- 在 2 卡、1.5B 这个规模，ZeRO-2 是性价比最高的：省掉最大的优化器状态，又不用每层 all-gather 权重。

正文选 ZeRO-2，方向是对的。`ds_config_zero2.json` 里 `offload_optimizer.device="none"`，表示不把优化器卸载到 CPU；如果显存还是不够，可以改成 `"cpu"`，用 PCIe 带宽换显存。

### 7.4 激活与梯度检查点

上面的账没有算激活。粗略估算，batch 16、序列 2048、bf16、28 层：

- 不做 checkpointing：20–30 GB；
- 做 checkpointing：约 3 GB；
- 省下 20 GB 左右，训练慢约 30%。

所以"1.5B 全参 + 2×24GB"能不能跑，取决于：

$$
13.89\text{（ZeRO-2 状态）}+3\text{（checkpoint 激活）}+\text{碎片}
\approx 17\text{–}20\text{ GB}.
$$

理论上能塞进 24 GB，但很紧。实际还要看 DeepSpeed bucket、CUDA context、临时 buffer。**如果 OOM，先降 micro-batch，再考虑 offload，最后才上 ZeRO-3。**

### 7.5 有效 batch、token/step、warmup 的换算

**Pretrain（`pretrain.sh`）**：

- 2 卡 × 每卡 16 × 梯度累积 4 = 128 条序列/step；
- 每条 2048 token；
- 每 step $128\times2048=262{,}144$ token；
- warmup 200 步 = $200\times262{,}144=52.4$M token。

如果语料是 1 亿 token：

$$
\frac{10^8}{262{,}144}\approx382\text{ step},
$$

warmup 占 $200/382=52.4\%$，偏长。如果语料是 10 亿 token，约 3,815 步，warmup 占 5.2%，合理。**所以"warmup 200 步"不能脱离数据量讨论。**

**SFT（`finetune.sh`）**：

- 同样的 128 条/step；
- 但只读 10,000 条；
- 每 epoch $10000/128\approx79$ 步；
- 3 epoch 共 237 步；
- warmup 200 步 = 84.4%。

这就是 E15 说的病态配置。**SFT 的 warmup 应该按总步数比例设，不是照抄预训练。**

### 7.6 padding 浪费了多少算力

SFT 把每条样本都 pad 到 2048。假设平均样本长度 300 token：

$$
\text{浪费比例}=1-\frac{300}{2048}=85.4\%.
$$

如果平均 500 token，浪费 75.6%。这意味着：

- 85% 的 attention/MLP 计算花在 pad 上；
- 显存被 pad 占满，batch 上不去；
- 训练时间被拉长。

动态 padding（按 batch 内最长样本 pad）能把浪费降到 30%–50%。如果再做长度分桶，还能更低。正文用预 padding 是为了代码简单，但工业上一般不这么做。

### 7.7 `CUDA_VISIBLE_DEVICES` 的问题

见 E5。再强调一次：`VAR=value` 单独一行不导出；要么 `export`，要么写在命令前面。这个坑在多卡机器上会直接改变并行度，进而改变有效 batch 和显存。

### 7.8 "8 卡 A100 支持百亿参数"靠不靠谱

用同样的账算 10B 参数、8 卡 A100 80GB：

| 项 | 全量 | ZeRO-2 每卡 |
| --- | --- | --- |
| 权重 bf16 | 20 GB | 20 GB |
| 梯度 bf16 | 20 GB | 2.5 GB |
| fp32 主权重 + Adam | 120 GB | 15 GB |
| 合计 | 160 GB | 37.5 GB |

加激活（checkpointing 后约 10–20 GB），每卡 50–57 GB，80 GB 的 A100 能放下。所以"能跑"是合理的。但要注意：

- 这是 ZeRO-2 的数据并行 + 状态分片，不是 tensor/pipeline 并行；
- 序列更长、batch 更大时，激活会吃掉余量；
- "轻松"不成立，调参和容错仍然麻烦。

---

## 8. LoRA：从本征维度到工程

### 8.1 论文到底说了什么

LoRA 的动机来自两篇论文：

1. **Aghajanyan et al., 2020**（`arXiv:2012.13255`）：预训练模型存在一个很低维的"本征维度"（intrinsic dimension）。摘要里给了一个很具体的数字：**只优化 200 个可训练参数，随机投影回全参数空间，就能在 MRPC 上达到全参微调 90% 的性能**。论文还发现：预训练会降低本征维度；在固定预训练步数下，更大的模型往往有更低的本征维度。
2. **Hu et al., 2021**（`arXiv:2106.09685`）：LoRA 假设**权重更新 $\Delta W$ 也有低秩结构**，于是把 $\Delta W$ 分解成 $BA$，只训练 $A$、$B$，冻结 $W_0$。

这两个"低"不是同一个东西：

| 概念 | 论文 | 说的是什么 | 不是什么 |
| --- | --- | --- | --- |
| 本征维度 $d_{90}$ | Aghajanyan 2020 | 存在一个 $d$ 维子空间，在其中有 90% 全参性能 | 不是某个矩阵的秩 |
| 本征秩 $r$ | LoRA 2021 | $\Delta W$ 的秩可以很小 | 不是整个模型的本征维度 |

正文 6.3.2 把两者都写成"本征秩"，这是概念合并。理解上问题不大，但写论文/做汇报时要分开。

#### 8.1.1 本征维度到底在说什么

正文那句定义是：

> 当对某个子空间参数进行优化时，能够达到全参性能的 90%，这个子空间参数矩阵的秩就叫本征秩。

它对应论文的精确形式：

$$
\theta^{(D)}=\theta_0^{(D)}+\theta^{(d)}M,
\qquad M\in\mathbb{R}^{D\times d}\ \text{冻结},\quad \theta^{(d)}\in\mathbb{R}^{d}\ \text{可训练}.
$$

| 符号 | 含义 | 在 LoRA 场景里的类比 |
| --- | --- | --- |
| $\theta_0^{(D)}$ | 预训练权重，冻结 | $W_0$ |
| $D$ | 全参数空间维数 | $1.544\times10^9$ |
| $M$ | 固定的随机投影，不训练 | 没有直接对应物 |
| $\theta^{(d)}$ | 唯一可训练的部分，$d$ 个数 | $A$、$B$ 里的参数 |
| $d_{90}$ | 使相对性能达到 90% 的最小 $d$ | 类似"够用的 $r$" |

可训练参数张成的集合是：

$$
\{\theta_0+Mv:\ v\in\mathbb{R}^{d}\},
$$

一个**仿射 $d$ 维子空间**。所谓"在子空间里优化"，就是只允许模型在这个轨道上滑动。

论文在 MRPC 上只优化 200 个参数就达到 90%，即 $d_{90}\le200$：

$$
\frac{200}{1.544\times10^9}\approx1.3\times10^{-7}.
$$

也就是说，**一千三百万分之一个参数空间**就够拿到 90% 的效果。这个数字之所以反直觉，是因为那 200 个方向是**随机抽的**，不是挑出来的。

读这句话要留四个心眼：

| 容易读错 | 正确理解 |
| --- | --- |
| "90% 性能" = 准确率 90% | 是**相对全参微调**的比例，不是绝对指标 |
| "子空间的秩" | 子空间有**维数**；矩阵才有**秩**。两者只在 $BA$ 这种分解下才对应 |
| 90% 是普适阈值 | 它只是 MRPC 上的一个实验点，换任务/换阈值，$d$ 就变 |
| "数据映射到高维所以参数少" | 因果反了：是**参数空间大、有效更新方向少**，不是数据维度高 |

一个类比：15 亿个旋钮的调音台，做"判断两句话同义"只需要动 200 个**随机选好**的旋钮，就能达到全拧一遍的 90%。

类比边界：旋钮近似线性、独立、可加；真实 loss 曲面非线性、参数强耦合。所以"低维子空间"只是**局部线性近似**，换任务、换层、换尺度，子空间和 $d_{90}$ 都会变。

### 8.2 LoRA 的公式、初始化与合并

论文的形状约定：

$$
W_0\in\mathbb{R}^{d\times k},\quad
B\in\mathbb{R}^{d\times r},\quad
A\in\mathbb{R}^{r\times k},\quad
r\ll\min(d,k).
$$

前向：

$$
h=W_0x+\Delta Wx=W_0x+BAx.
$$

实际实现还会乘一个缩放因子：

$$
h=W_0x+\frac{\alpha}{r}BAx.
$$

其中：

- $A$ 用随机高斯初始化；
- $B$ 用零初始化，所以训练开始时 $\Delta W=0$，模型和基座完全一致；
- $\alpha$ 是常数，论文建议把 $\alpha$ 设成你第一次尝试的 $r$，之后不再调；
- 缩放 $\alpha/r$ 的目的是：换 $r$ 时不用重新调 LR。

**合并**：推理时可以算

$$
W=W_0+\frac{\alpha}{r}BA,
$$

然后像普通线性层一样用，**没有额外推理延迟**。这也是 LoRA 和 Adapter 的关键区别：Adapter 多了层，合并不掉；LoRA 可以。

但要注意一个反直觉的事实：

> **合并后的 $W$ 通常是满秩的。**

满秩矩阵加上秩 $\le r$ 的 $BA$，一般仍是满秩：

$$
\operatorname{rank}\left(W_0+\frac{\alpha}{r}BA\right)=\min(d,k)\quad(\text{几乎必然}).
$$

所以"LoRA 让权重变低秩"是错的：低秩的是**训练期的增量**，不是**部署期的权重**。这也解释了为什么合并几乎不损失表达力，但会让数值上稍微损失一点精度（bf16 相加有舍入）。

**为什么这是"参数化"而不是"正则化"。**

两种让更新变低秩的做法完全不同：

| 做法 | 怎么写 | 效果 |
| --- | --- | --- |
| 正则化（软约束） | $\min L(W_0+\Delta W)+\lambda\lVert\Delta W\rVert_*$ | 更新**倾向**低秩，但仍可满秩；要调 $\lambda$ |
| 参数化（硬约束） | $\Delta W=BA$，只优化 $A,B$ | 更新**永远**秩 $\le r$；没有 $\lambda$ |

LoRA 选的是第二种。这个区别带来三个直接后果：

1. **可训练变量从 $dk$ 降到 $r(d+k)$**：`q_proj` 是 $2{,}359{,}296\to24{,}576$，少 96 倍；
2. **秩约束是构造性的**，不需要监控、不需要惩罚项；
3. **起点严格等于基座**（$B=0$），不会一上来就把预训练能力打坏。

**双线性：$B=0$ 为什么不会把梯度锁死。**

记 $s=\alpha/r$、$g=\partial L/\partial h$，则

$$
\frac{\partial L}{\partial B}=s\,g\,(Ax)^\top,
\qquad
\frac{\partial L}{\partial A}=s\,B^\top g\,x^\top.
$$

代入 $B=0$：

- $\partial L/\partial B=s\,g\,(Ax)^\top$：只要 $Ax\ne0$ 就**非零**，$B$ 第一步就能动；
- $\partial L/\partial A=s\cdot0\cdot g x^\top=0$：$A$ 第一步不动，但 $B$ 更新后就不再是零，第二步 $A$ 也动起来。

所以真正的规则是：**不能两个因子都初始化为零**，否则两个梯度同时为零，$\Delta W$ 永远停在 0。$B=0$、$A$ 随机只是"让起点等于基座"的一种选法；反过来 $A=0$、$B$ 随机也成立。

优化时 Adam 只作用在 $A$、$B$ 上：$W_0$ 的 `requires_grad=False`，没有它的梯度，也没有它的一阶/二阶矩。这是 LoRA 省显存的真正来源。

### 8.3 秩、秩-1 与 SVD：低秩为什么够用

#### 8.3.1 秩是什么：三种等价说法

对 $M\in\mathbb{R}^{d\times k}$：

$$
\operatorname{rank}(M)=\dim(\operatorname{Col}M)=\#\{\sigma_i\ne0\},
\qquad
\operatorname{rank}(M)+\dim\ker(M)=k.
$$

| 视角 | 说法 | 直观 |
| --- | --- | --- |
| 代数 | 线性无关的列的最大个数 | 有多少列"不能被其他列拼出来" |
| 几何 | 像空间的维数 | 输出能张成多高维的东西 |
| 信息 | 输出里独立自由度的个数 | 秩 1 = 只有 1 个自由度 |

手算两个 $2\times2$：

$$
M_1=\begin{pmatrix}1&2\\2&4\end{pmatrix},\qquad \det M_1=0.
$$

第二列是第一列的 2 倍，所以 $\operatorname{rank}(M_1)=1$。它对任意输入的输出是：

$$
M_1x=(x_1+2x_2)\begin{pmatrix}1\\2\end{pmatrix},
$$

永远落在 $\operatorname{span}\{(1,2)^\top\}$ 这条线上。**输入是二维的，输出只有一维自由度。**

$$
M_2=\begin{pmatrix}1&2\\3&4\end{pmatrix},\qquad \det M_2=-2\ne0\ \Longrightarrow\ \operatorname{rank}(M_2)=2.
$$

#### 8.3.2 SVD 与最优低秩近似

任何矩阵都能写成：

$$
M=U\Sigma V^\top,\qquad \Sigma=\operatorname{diag}(\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(d,k)}\ge0).
$$

$\operatorname{rank}(M)$ 就是非零 $\sigma_i$ 的个数。截断到前 $r$ 个：

$$
M_r=U_{:,:r}\Sigma_{:r,:r}V_{:,:r}^\top.
$$

**Eckart–Young 定理**：在所有秩 $\le r$ 的矩阵中，$M_r$ 的 Frobenius 误差最小：

$$
\lVert M-M_r\rVert_F=\sqrt{\sum_{i>r}\sigma_i^2}.
$$

所以"低秩近似好不好"完全取决于**奇异值衰减得多快**。LoRA 论文报告：GPT-3 175B 上 $\Delta W$ 的谱比 $W_0$ 本身衰减快得多，top 奇异值集中在少数方向。这就是"更新的秩可以很小"的经验依据，也是它和"权重本身低秩"的区别。

#### 8.3.3 秩-1 矩阵 = 一个线性神经元

秩-1 矩阵可以写成外积：

$$
M=uv^\top,\qquad u\in\mathbb{R}^d,\ v\in\mathbb{R}^k.
$$

取

$$
u=\begin{pmatrix}1\\2\\3\end{pmatrix},\qquad v=\begin{pmatrix}2\\-1\end{pmatrix},
$$

则

$$
M=uv^\top=
\begin{pmatrix}
2 & -1\\
4 & -2\\
6 & -3
\end{pmatrix}.
$$

它的作用：

$$
Mx=(v^\top x)\,u.
$$

代入 $x=(1,1)$：$v^\top x=1$，输出 $u$；代入 $x=(1,2)$：$v^\top x=0$，输出 $\mathbf{0}$。

| 结构 | 秩-1 矩阵的情形 |
| --- | --- |
| 像空间 | $\operatorname{span}(u)$，一维 |
| 零空间 | $v^{\perp}$，维数 $k-1$ |
| 唯一非零奇异值 | $\sigma_1=\lVert u\rVert_2\lVert v\rVert_2$ |
| Frobenius 范数 | 等于 $\sigma_1$ |
| 行列式（$d\ge2$ 的方阵） | 0 |

两个容易忽略的性质：

1. **秩-1 矩阵的集合不是线性空间。** 两个秩-1 矩阵相加一般是秩 2，所以"低秩"是**流形约束**，不是子空间约束；
2. **$r$ 个秩-1 之和的秩不超过 $r$**，这正是 LoRA 的构造。

从"神经元"看：

$$
y=Mx=u\,(v^\top x),
$$

先做一次投影得到标量，再沿固定方向放大。这就是**一个没有激活函数的神经元**：$v$ 是输入权重，$u$ 是输出权重。所以：

> **LoRA 的 $r=8$，等于给每个被适配的矩阵并联 8 个线性神经元。**

论文说"$r=1$ 在 $q,v$ 上就有竞争力"，翻译过来就是：加一个线性神经元就够用了。

#### 8.3.4 $\Delta W=BA$ 的几何与自由度

由

$$
\operatorname{rank}(XY)\le\min\big(\operatorname{rank}X,\operatorname{rank}Y\big),
$$

得 $\operatorname{rank}(BA)\le r$。几何上：

$$
\Delta Wx=B(Ax)\in\operatorname{span}(B),
$$

即**更新只改输出空间里的 $r$ 个方向**，其余 $d-r$ 个方向完全不动。

$r=1$ 的例子（$d=3,\ k=2$）：

$$
B=\begin{pmatrix}1\\0\\2\end{pmatrix},\quad
A=\begin{pmatrix}0.5&1.5\end{pmatrix}
\ \Longrightarrow\
\Delta W=\begin{pmatrix}0.5&1.5\\0&0\\1.0&3.0\end{pmatrix}.
$$

两列分别是 $(0.5,0,1)^\top$ 和 $(1.5,0,3)^\top$，都平行于 $(1,0,2)^\top$，秩 1。对任意输入：

$$
\Delta W x=(0.5x_1+1.5x_2)\begin{pmatrix}1\\0\\2\end{pmatrix},
$$

**两维输入、三维输出，但输出永远只在一条线上移动。** $A$ 决定"每个输入维度贡献多少"，$B$ 决定"往哪个方向贡献"。

还有一处容易忽略的冗余：对任意可逆 $G$，

$$
BA=(BG)(G^{-1}A),
$$

同一个 $\Delta W$ 有无穷多种写法。所以真实自由度是

$$
r(d+k)-r^2=r(d+k-r),
$$

比 $r(d+k)$ 略小。这也解释了为什么实践中需要 weight decay 或调 $\alpha/r$：否则 $A$ 和 $B$ 会朝"一个变大、一个变小"的方向漂移，数值不稳定。

#### 8.3.5 单样本梯度是秩-1

对线性层 $y=Wx$，损失对权重的梯度是：

$$
\frac{\partial L}{\partial W}
=\underbrace{\frac{\partial L}{\partial y}}_{g\in\mathbb{R}^d}x^\top
=g\,x^\top.
$$

**一个样本、一步的梯度，恰好是秩-1 矩阵。** 一个 batch 的梯度是 $B$ 个秩-1 之和，秩最多为 $B$。

这给"低秩假设"一个自然直觉：每次更新只在少数方向上推一把；如果许多样本推的方向高度重合，累积更新就低秩。LoRA 相当于直接假设"重合度很高"，只保留 $r$ 个主方向。

**边界**：这只说明"单步梯度秩低"，不证明"整个训练过程的累积更新秩低"。后者是实验观察，不是定理。

#### 8.3.6 什么时候低秩不够

| 场景 | 原因 | 表现 |
| --- | --- | --- |
| 注入大量新事实 | 每个事实可能需要独立方向 | 记住了又忘、混淆 |
| 改变输出分布（风格、价值观） | 需要大范围重写映射 | 学得"像"但不像本人 |
| 任务本身高维 | 本征维度接近 $d$ | 加大 $r$ 也逼近全参 |
| 层间差异大 | 统一 $r$ 一刀切 | 有的层欠拟合、有的层浪费 |

反过来，格式、语气、任务适配、风格迁移这类"更新集中在少数方向"的任务，LoRA 非常有效。

### 8.4 参数量：公式、实际、以及 GQA 的偏差

论文给的公式：

$$
\Theta=2\times L_{\text{LoRA}}\times d_{\text{model}}\times r,
$$

其中 $L_{\text{LoRA}}$ 是"应用 LoRA 的权重矩阵总数"（要把层数乘进去）。这个公式假设每个被适配的矩阵都是 $d_{\text{model}}\times d_{\text{model}}$。

对 Qwen2.5-1.5B，这个假设不成立：

- $W_v$ 是 $1536\times256$（GQA，2 个 KV 头）；
- MLP 的 `gate/up/down` 是 $1536\times8960$ 或 $8960\times1536$，不是方阵。

于是公式会估偏。逐项算：

| 配置 | 每层矩阵 | 每层参数量 | 28 层合计 | 占比 | 公式估算 |
| --- | --- | --- | --- | --- | --- |
| $q,v$，$r=8$ | 2 | $8\times(1536+1536)+8\times(1536+256)=38{,}912$ | 1,089,536 | 0.071% | 1,376,256 |
| 全部线性，$r=8$ | 7 | 329,728 | 9,232,384 | 0.598% | 4,816,896 |

解释：

- $q$：$A$ 是 $8\times1536$，$B$ 是 $1536\times8$，共 $2\times1536\times8=24{,}576$；
- $v$：$A$ 是 $8\times1536$，$B$ 是 $256\times8$，共 $12{,}288+2{,}048=14{,}336$；
- `gate`：$8\times1536+8960\times8=12{,}288+71{,}680=83{,}968$；
- 三个 MLP 矩阵各 83,968。

所以：

> **"LoRA 只占 0.07%"这种说法，只在 $q,v$ 上成立；全线性 LoRA 约 0.6%，是前者的 8.5 倍。**

这也解释了为什么很多 LoRA 配置看起来参数量很小，但训练效果差异很大：你适配了哪些矩阵，比 $r$ 是 8 还是 16 更重要。

### 8.5 显存对比：全参、LoRA、QLoRA

| 方案 | 基座权重 | 可训练参数 | 梯度 | 优化器 | 静态合计 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| 全参 | 3.09 GB | 1.544B | 3.09 GB | 18.52 GB | 24.70 GB | 还要加激活 |
| LoRA $q,v$，$r=8$ | 3.09 GB | 1.09M | 4.4 MB | 8.7 MB | 约 3.10 GB | 激活占主导 |
| LoRA 全线性，$r=8$ | 3.09 GB | 9.23M | 36.9 MB | 73.8 MB | 约 3.20 GB | 激活占主导 |
| QLoRA NF4，$r=8$ | 0.77 GB | 1.09M | 4.4 MB | 8.7 MB | 约 0.79 GB | 4-bit 基座 |

几个容易误解的点：

1. **LoRA 省的是梯度和优化器状态，不是基座权重。** 基座仍然是 3.09 GB（bf16）。所以"LoRA 一定省很多显存"只在全参优化器状态很大的时候成立；如果你已经用 ZeRO-2 把全参状态压到 13.89 GB，LoRA 的优势就没有账面上那么夸张。
2. **LoRA 的激活仍然存在。** batch 16、序列 2048 时，激活可能比 LoRA 参数本身大两个数量级。想再省，要降 batch、用梯度检查点、或上 QLoRA。
3. **QLoRA 省的是基座权重。** NF4 把 1.544B 参数压到约 0.77 GB（0.5 字节/参数），再叠加 LoRA。QLoRA 论文的核心贡献就是让 65B 模型能在 48GB 卡上微调。

### 8.6 正文 LoRA 段落的九处不准确

| 位置 | 原文 | 问题 | 修正 |
| --- | --- | --- | --- |
| 6.3.1 | "Adapt Tuning" | 拼写/术语 | Adapter Tuning |
| 6.3.1 | "LoRA 事实上就是一种改进的 Adapt Tuning 方法" | 机制不同 | LoRA 是 $\Delta W$ 的低秩重参数化，不加层、可合并 |
| 6.3.1 | "越高的微调质量，模型可用序列长度就越低" | 表述混乱 | 前缀越长，占用上下文越多；性能对前缀长度非单调，超过一定长度会下降 |
| 6.3.2 | "本征秩"混用 | 本征维度 ≠ 本征秩 | 见 §8.1 |
| 6.3.3 | $W_0$、$W_q,W_k,W_v,W_0$ | 最后一个应为 $W_o$ | output projection |
| 6.3.3 | "$d$ 为上一层输出维度，$k$ 为下一层输入维度" | 行列说反 | $d$ 本层输出，$k$ 本层输入 |
| 6.3.3 | $h=W_0x+BAx$ | 漏了 $\alpha/r$ | 实现里是 $W_0x+\frac{\alpha}{r}BAx$ |
| 6.3.3 | $\Theta=2Ld_{\text{model}}r$ | 假设方阵 | GQA/MLP 会偏，见 §8.4 |
| 6.3.5 | "不推荐使用 LoRA 进行模型预训练或后训练" | 与本节 DPO/KTO 建议矛盾 | 不推荐的是知识注入/继续预训练 |

### 8.7 QLoRA：正文没讲，但 readme 提了

`docs/chapter6/readme.md` 和正文 6.4.3 都提到 QLoRA，但 6.3 没有展开。补一个最小版。

QLoRA 的三个关键设计：

| 设计 | 做什么 | 解决什么 |
| --- | --- | --- |
| NF4 | 把权重按正态分布的分位数量化到 4 bit | 4-bit 下比均匀量化更保真 |
| 双量化 | 对量化常数再量化一次 | 每个参数再省约 0.37 bit |
| Paged optimizer | 用 NVIDIA 统一内存做分页 | 避免长序列/大 batch 的显存尖峰 OOM |

代码骨架：

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, quantization_config=bnb, device_map="auto"
)
model = prepare_model_for_kbit_training(model)

cfg = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
```

注意：

- `prepare_model_for_kbit_training` 会把 LayerNorm 等不需要量化的部分设为 fp32/bf16，并冻结基座；
- `bnb_4bit_compute_dtype` 影响矩阵乘的计算精度，不影响存储；
- QLoRA 训练完后，LoRA 权重可以合并回 4-bit 基座吗？通常先反量化到 bf16 再合并，或者保留 adapter 分开加载；
- QLoRA 不是"4-bit 推理"，它是"4-bit 存储 + 低秩训练"。

### 8.8 什么时候不该用 LoRA

| 场景 | 建议 | 原因 |
| --- | --- | --- |
| 注入新知识/新事实 | 继续预训练、RAG、全参 | 低秩更新容量有限，难以稳定记住大量新事实 |
| 大幅改变行为分布（风格、价值观） | 全参 SFT 或更大 $r$ + 更多数据 | LoRA 可能学得"像"，但不够稳 |
| 多任务、多租户 | LoRA 很合适 | 共享基座，切换 adapter |
| 单任务、算力充足 | 全参可能略好 | 但差距通常小于数据质量带来的差距 |
| 显存极紧 | QLoRA | 4-bit 基座 + LoRA |

一句话：**LoRA 擅长"改行为/改格式/适配任务"，不擅长"灌知识"。**

---

## 9. 训练工程的可复现清单

### 9.1 跑之前先算的八个数

| 数 | 公式 | 在哪用 |
| --- | --- | --- |
| 参数量 $N$ | 逐组件求和 | 决定显存和下载时间 |
| 权重显存 | $2N$（bf16） | 单卡能不能放下 |
| 全参状态 | $16N$ | 要不要 ZeRO/LoRA |
| 激活 | 与 $B\times T\times d\times L$ 成正比 | 要不要 checkpointing |
| 全局 batch | 卡数 × 每卡 batch × 累积 | 影响 LR 和步数 |
| token/step | 全局 batch × 序列长度 | 影响训练时长 |
| 总步数 | 数据量 / 全局 batch × epoch | 影响 scheduler |
| warmup 比例 | warmup 步 / 总步数 | 3%–10% 才正常 |

### 9.2 常见 crash 对照表

| 现象 | 可能原因 | 排查 |
| --- | --- | --- |
| `CUDA out of memory` | batch 太大、没 checkpoint、ZeRO 配置不对 | 降 micro-batch、开 checkpoint、看 §7 |
| loss 变 NaN | LR 太大、fp16 溢出、数据有坏样本 | 换 bf16、降 LR、过滤空样本 |
| loss 不降 | mask 全 0、标签错位、LR 太小 | decode 监督位置、检查 assert |
| `assert len(input_id) == len(target)` 失败 | tokenizer 把特殊 token 切碎 | 打印每个特殊 token 的长度 |
| `KeyError: 'from'` | 数据角色字段不匹配 | 检查 `roles` 映射 |
| `pad_token_id is None` | 基座 tokenizer 没设 pad | `tokenizer.pad_token = tokenizer.eos_token` |
| `unexpected keyword argument 'labels'` | 用了 `AutoModel` | 换 `AutoModelForCausalLM` |
| 生成不停止 | eos 不匹配 | 见 E8 |
| 数据加载很慢 | `readlines()`、`num_proc` 太大/太小 | 换流式、调 worker |
| DeepSpeed 启动报 batch size 不匹配 | `ds_config` 里 `train_batch_size` 写死，和 Trainer 的全局 batch 不一致 | 全用 `auto`，或按 卡数×micro×累积 算对 |

### 9.3 loss 曲线怎么读

| 曲线 | 正常 | 异常 | 可能原因 |
| --- | --- | --- | --- |
| Pretrain loss | 从 ~10 降到 2–3 | 突然飙升 | LR 太大、数据重复、fp16 溢出 |
| SFT loss | 从 ~2 降到 0.5–1.5 | 很快到 0 | 过拟合、数据太少、mask 错 |
| grad norm | 稳定在 0.1–10 | 持续增大/爆炸 | LR、长序列、坏样本 |
| eval loss | 先降后升 | 一直升 | 过拟合、数据分布不匹配 |

注意：**SFT loss 的绝对值取决于 mask 和分母**。同样是"loss 0.8"，completion-only 和全序列可能差一倍。不要跨实现比。

### 9.4 SFT 的评估：loss 不是指标

SFT 之后真正要看的是：

| 维度 | 指标 | 怎么测 |
| --- | --- | --- |
| 指令跟随 | 任务成功率、格式合规率 | 留出集，人工/规则评分 |
| 有用性 | 胜率（vs 基座/SFT 前） | 成对比较 |
| 安全性 | 有害输出率、拒答率 | 红队集 |
| 稳定性 | 长度分布、重复率 | 统计生成结果 |
| 遗忘 | 通用能力回归 | 混入通用 benchmark |
| 幻觉 | 事实错误率 | 带标准答案的 QA |

训练 loss 只告诉你"拟合得怎么样"，不告诉你"回答得好不好"。

### 9.5 数据质量与灾难性遗忘

SFT 数据的三条硬规则：

1. **去重**：完全重复和近重复都会让模型过拟合到模板。用 MinHash/SimHash 做近重复检测。
2. **去污染**：如果评测集和训练集有 n-gram 重叠，分数会虚高。至少做 13-gram 重叠检查。
3. **格式一致**：同一个任务，system/user/assistant 的模板要统一；否则模型学到的是"格式噪声"。

灾难性遗忘的缓解：

| 方法 | 做法 | 代价 |
| --- | --- | --- |
| 混入预训练数据 | SFT 数据 + 5%–20% 通用语料 | 需要额外数据 |
| LoRA | 冻结基座，只更新低秩 | 知识注入弱 |
| 早停 | 1–2 epoch，验证集选模型 | 需要验证集 |
| 低 LR | $10^{-5}$ 量级 | 训练慢 |
| 正则 | KL 约束到基座（DPO 里常见） | 实现复杂 |

---

## 10. 勘误表（汇总）

| 编号 | 位置 | 问题 | 修法 |
| --- | --- | --- | --- |
| E1 | `finetune.py` 97 行 | `IGNORE_TOKEN_ID = pad_token_id`，pad 是合法 id | 改成 `-100` |
| E2 | `finetune.py` 141–144 行 | padding 位置进入 loss，分母恒为 2048 | padding label 设 -100，按真实 token 数归一化 |
| E3 | `finetune.py` 241 行 | `readlines()[:10000]` 静默截断且全量读入 | `islice` 流式，或明确用全量 |
| E4 | `finetune.py` 247 行 | `max_len=2048` 硬编码，`--block_size` 失效 | 用 `data_args.block_size` |
| E5 | `pretrain.sh`、`finetune.sh` 首行 | `CUDA_VISIBLE_DEVICES` 未 export | `export` 或写在命令前 |
| E6 | `pretrain.py`、`finetune.py` | `torch_dtype` 解析但未传 | 显式传 `torch_dtype` |
| E7 | `Trainer(train_dataset=IterableWrapper(...))` | 关掉 shuffle，改变 sampler 语义 | 直接传 Dataset |
| E8 | 6.2.2 / 推理 | base eos=151643，SFT 训的是 im_end=151645 | `eos_token_id=[151645,151643]` |
| E9 | 6.3.5 | `AutoModel` 无 lm_head，不能算 CLM loss | `AutoModelForCausalLM` |
| E10 | 6.3.3 | $W_0$ 应为 $W_o$；$d/k$ 说反 | 见 §8.6 |
| E11 | 6.3.1、6.3.3、6.3.5 | "改进的 Adapter"、"q/v 最佳"、"不推荐后训练" | 见 §8.6 |
| E12 | 6.1.1 | "Trainer 一键 TP/PP"过度宣传 | 改为 DDP/FSDP/ZeRO；PP 需外部框架 |
| E13 | 6.1.5 | `ds_config_zero.json` 文件名笔误 | `ds_config_zero2.json` |
| E14 | `pretrain.py` | `logger.info(msg, list)` 触发 logging error | f-string |
| E15 | `finetune.sh` | LR 1e-4、3 epoch、warmup 200/237 | 见 §7.5 与 E15 |
| E16 | `group_texts` | 无 EOS/BOS，尾部丢弃，短 batch 边界 | 加 EOS、显式丢弃、保证块长 |
| E17 | `6.4[WIP]` | 标题 `7.2.2` 编号错位，内容截断 | 修正编号，补完或标注 WIP |
| E18 | `readme.md`、6.4.3 | 提了 QLoRA 但正文没讲 | 补 §8.7 或删掉提及 |

---

## 11. 十二条常见误解

1. **"Pretrain 和 SFT 的损失函数不同。"** 同一个 next-token 交叉熵，差别在数据、mask、初始化、超参。
2. **"SFT 只算回复，所以模型不学指令。"** prompt 仍然在 attention 里，回复 loss 的梯度会流回 prompt 表示。
3. **"SFT loss 越低越好。"** loss 的尺度取决于分母；跨实现不可比，跨 checkpoint 也要看验证集。
4. **"SFT 数据越多越好。"** 1 万条高质量、去重、格式一致的数据，常常胜过 100 万条噪声数据。
5. **"SFT 能让模型学会新知识。"** 主要学格式、风格、指令跟随；新知识靠继续预训练、RAG 或更大规模数据。
6. **"LoRA 不能做 SFT。"** 能，而且很常见；它弱在知识注入，不强在"不能后训练"。
7. **"LoRA 一定省很多显存。"** 省梯度和优化器状态，不省基座权重；全参 + ZeRO-2 时差距会缩小。
8. **"LoRA 没有推理延迟。"** 合并后没有；不合并时多一次低秩矩阵乘，延迟很小但非零。
9. **"LoRA 的 r 越大越好。"** 论文里 $r=1$ 在 $q,v$ 上就有竞争力；$r$ 要和 $\alpha/r$、任务难度一起看。
10. **"QLoRA 就是 4-bit 推理。"** QLoRA 是 4-bit 存储 + 低秩训练 + 双量化 + paged optimizer。
11. **"ZeRO-2 就是模型并行。"** 它是数据并行 + 状态分片，不做 tensor/pipeline 切分。
12. **"padding 的 label 随便填。"** 必须是 -100；填 pad_id 会让模型把 padding 当成正确类别。

---

## 12. 速查表

| 量 | 公式 / 做法 | Qwen2.5-1.5B 的数 |
| --- | --- | --- |
| 参数量 | 逐组件求和 | 1,543,714,304（约 1.544B） |
| bf16 权重 | $2N$ | 3.09 GB |
| 全参状态 | $16N$ | 24.70 GB |
| ZeRO-2，2 卡 | $2N+2N/K+12N/K$ | 13.89 GB |
| LoRA $q,v$，$r=8$ | $28\times(2\times1536\times8+8\times(1536+256))$ | 1,089,536（0.071%） |
| LoRA 全线性，$r=8$ | 28 层 × 7 矩阵 | 9,232,384（0.598%） |
| QLoRA NF4 基座 | $0.5N$ | 0.77 GB |
| SFT 步数 | 数据量 / 全局 batch × epoch | 237（1 万条，3 轮） |
| warmup 比例 | warmup / 总步数 | 200/237 = 84.4% |
| Pretrain token/step | 2×16×4×2048 | 262,144 |
| Padding 浪费 | $1-300/2048$ | 85.4% |
| LoRA 论文 checkpoint | $r=4$，仅 $q,v$ | 350GB → 35MB |
| 本征维度 | 200 参数 | MRPC 90% 全参性能 |
| 秩 | 像空间维数 = 非零奇异值个数 | 满秩为 $\min(d,k)$ |
| 秩-1 矩阵 | $M=uv^\top$，一个线性神经元 | $r=8$ 即并联 8 个神经元 |
| 秩-1 矩阵的像/核 | $\operatorname{span}(u)$ / $v^{\perp}$ | 核维数 $k-1$ |
| 单样本梯度 | $g\,x^\top$，秩 1 | batch $B$ 则秩 $\le B$ |
| $BA$ 的自由度 | $r(d+k-r)$ | 比 $r(d+k)$ 少 $r^2$ |

---

## 13. 练习（8 道，带答案）

### 练习 1：数监督位置

用 §3.4 的 20 token 例子，回答：

1. 当前实现有多少个监督位置？
2. 如果把 human 轮也监督，增加几个？
3. 如果把 system 也监督，增加几个？

**答案**：

1. 10 个（位置 4、5、6、11、12、13、16、17、18、19）。
2. 增加 4 个（位置 7、8、9、10），变成 14 个。注意位置 0 仍然被 shift 丢掉。
3. 增加 3 个（位置 1、2、3），变成 17 个。位置 0 的 label 仍然不参与。

### 练习 2：修 E1 之后 loss 为什么变了

把 `IGNORE_TOKEN_ID` 从 `pad_token_id` 改成 `-100`，训练 loss 从 0.6 涨到 1.2。这正常吗？为什么？

**答案**：正常。原来分母是每条样本 2047（几乎全是 padding 也被算进去），现在分母是真实回复 token 数（可能只有几百）。分母变小，平均 loss 变大。同时，每个回复 token 的梯度权重变大，相当于有效学习率变大。应该相应降低 LR，或按 token 数做归一化，而不是把 loss 的绝对值当成退化。

### 练习 3：算 SFT 步数与 warmup

数据 10,000 条，2 卡，每卡 batch 16，梯度累积 4，3 epoch，warmup 200。求每 epoch 步数、总步数、warmup 占比。给出一个更合理的 warmup。

**答案**：

- 全局 batch $=2\times16\times4=128$；
- 每 epoch $10000/128\approx78.1$，向上取整 79 步；
- 3 epoch $=237$ 步；
- warmup 占比 $200/237=84.4\%$。

建议 warmup 取总步数的 5%–10%，即 12–24 步；如果保留 200，至少要把数据量或 epoch 提上去，让总步数到几千。

### 练习 4：LoRA 参数量

Qwen2.5-1.5B，$d=1536$，28 层，GQA 的 $v$ 输出维度 256，MLP 中间维度 8960。求：

1. 只对 $q,v$ 做 $r=8$ 的 LoRA，参数量是多少？
2. 对全部 7 个线性层做 $r=8$，参数量是多少？
3. 论文公式 $2Ld_{\text{model}}r$ 估出来是多少？为什么不准？

**答案**：

1. 每层 $q$：$2\times1536\times8=24{,}576$；$v$：$8\times1536+256\times8=14{,}336$；合计 38,912；28 层 $=1{,}089{,}536$。
2. 每层再加 $k$ 14,336、$o$ 24,576、三个 MLP 各 83,968，合计 329,728；28 层 $=9{,}232{,}384$。
3. $q,v$ 用 $L=56$：$2\times56\times1536\times8=1{,}376{,}256$，比实际大 26%；全线性用 $L=196$：$2\times196\times1536\times8=4{,}816{,}896$，比实际小 48%。原因是公式假设所有矩阵都是 $1536\times1536$，而 $v$ 是 $1536\times256$、MLP 是 $1536\times8960$。

### 练习 5：ZeRO-2 能不能装下

1.5B 全参，bf16，Adam，2 卡 24GB，ZeRO-2，batch 16，序列 2048，开梯度检查点。算静态状态和激活，判断能不能跑。

**答案**：

- 全参状态 $16N=24.70$ GB；
- ZeRO-2 每卡 $2N+2N/2+12N/2=3.09+1.54+9.26=13.89$ GB；
- 梯度检查点后激活约 3 GB；
- 合计约 17 GB，加 CUDA context、bucket、碎片，约 18–20 GB。

24 GB 理论上能跑，但很紧。实际建议：micro-batch 降到 8，或开 offload，或上 ZeRO-3。不开 checkpoint 时激活 20–30 GB，必然 OOM。

### 练习 6：给 `group_texts` 加 EOS

写一个版本：每篇文档末尾加 EOS，按 2048 切块，丢弃不足一块的尾巴。

**答案**：

```python
def group_texts_with_eos(examples, eos_id, block_size=2048):
    flat = []
    for doc in examples["input_ids"]:
        flat.extend(doc)
        flat.append(eos_id)
    n = len(flat) // block_size
    blocks = [flat[i * block_size:(i + 1) * block_size] for i in range(n)]
    return {
        "input_ids": blocks,
        "labels": [b.copy() for b in blocks],
        "attention_mask": [[1] * block_size for _ in blocks],
    }
```

检查点：

- `eos_id` 要用模型真正的文档结束符（Qwen base 是 151643）；
- 尾巴被丢弃，最好记录 `len(flat) - n * block_size`；
- 如果 `n=0`，返回空列表，不要产出一个短块。

### 练习 7：生成停不下来

你用 Qwen2.5-1.5B base 做 SFT，训练目标是 `<|im_end|>`。推理时 `model.generate` 一直生成到 `max_new_tokens`。为什么？怎么修？

**答案**：base 的 `tokenizer.eos_token_id` 是 151643（`<|endoftext|>`），不是 151645（`<|im_end|>`）。`generate` 默认只在 151643 停，而 SFT 模型学的是输出 151645，所以不会停。修法：传 `eos_token_id=[151645, 151643]`，或把 tokenizer 的 eos 改成 `<|im_end|>`，或直接用 Instruct 版基座。

### 练习 8：设计一个 mask 消融

想验证"completion-only loss 是否比全序列 loss 更好"，怎么设计？要控制哪些变量？

**答案**：

- 数据、模型、训练步数、batch、优化器完全一致；
- 唯一变量：`labels` 是否 mask 掉 prompt；
- 因为两种 loss 的分母不同，不能直接比 loss；要么把 LR 调到使回复 token 的有效步长一致，要么用 token 级加权把两种损失归一到同一尺度；
- 评估用留出指令集的任务成功率/胜率/格式合规，不用训练 loss；
- 至少跑 3 个种子，报告均值和方法差；
- 额外记录：回复长度分布、重复率、拒答率，防止"赢了指标、输了体验"。

---

## 14. 参考资料与延伸阅读

1. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685. 本文的 $r=1$、$q/v$ 最佳、35MB checkpoint、Adapter 延迟 +20.7% 等数字都来自这里。
2. Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*, arXiv:2012.13255. 200 参数/90%/MRPC 的数字来自摘要。
3. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, arXiv:2305.14314. NF4、双量化、paged optimizer。
4. Ouyang et al., *Training language models to follow instructions with human feedback*, arXiv:2203.02155. InstructGPT 的 SFT/RM/PPO 流程。
5. Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, arXiv:1910.02054. ZeRO-1/2/3 的原始定义。
6. Hugging Face Transformers 文档：`Trainer`、`TrainingArguments`、`DataCollatorForSeq2Seq`、`AutoModelForCausalLM`。
7. Hugging Face PEFT 文档：`LoraConfig`、`get_peft_model`、`merge_and_unload`。
8. Qwen2.5-1.5B 模型卡与 `tokenizer_config.json`、`config.json`、`generation_config.json`：本文的 151643/151644/151645 和 1.544B 参数量都按这些文件核对。
9. BelleGroup 指令数据集：正文 SFT 数据来源。
10. 本仓库第四章笔记《LLM 的定义、能力与三阶段训练》：RLHF、PPO、DPO 的完整推导，本文不再重复。

---

## 附：一句话总结

- **Pretrain**：在全量文本上做 next-token 预测，学语言和世界知识。
- **SFT**：在指令数据上做带 mask 的 next-token 预测，学"怎么回答"。
- **LoRA**：把 $\Delta W$ 压成低秩 $BA$，用少量参数改行为，不改基座。
- **QLoRA**：再把基座压成 4-bit，让 1.5B/7B/65B 在小卡上也能微调。
- **所有坑的根源**：分母是什么、mask 落在哪、EOS 是哪个、显存账有没有算激活。


