# 第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学

> **一句话**：第八章表面讲了四个东西——GRPO、OPD、Search-R1、ReTool——实际上只讲了一条数据流：**当前策略生成轨迹 → 环境或 Teacher 给出反馈 → 把反馈变成 token 级 advantage → 用带概率比的策略梯度更新 → 刷新采样器**。四个小节的差别只在“反馈从哪里来”和“轨迹有多长”。

第四章讲的是“让回答更符合偏好”：奖励模型、PPO、DPO。第八章讲的是“让模型在环境里学会行动”：答案对不对、工具该不该调、搜索结果怎么用、代码报错后怎么改。前者优化的是**人类偏好**，后者优化的是**可验证结果**。这是两次目标函数的变化，不是同一套东西换个名字。

第六章的 LoRA、显存账、loss mask 在第八章会反复出现。尤其是 mask：SFT 里 mask 掉 prompt，是因为“用户的话不是模型要学的”；RL 里 mask 掉 observation，是因为“搜索引擎和代码解释器的输出不是模型的动作”。**同一个工程手段，两个不同的数学理由。**

---

## 0. 先定位：四个小节，一条数据流

| 小节 | 算法 | 轨迹形态 | 反馈来源 | advantage 粒度 | 更新 loss | 额外模型 |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 | GRPO | 单轮 completion | 规则判题器给 0/1 | 组内中心化，整条共享 | importance sampling 或 PPO | 无 Value Model |
| 8.2 | OPD | 单轮 completion | Teacher 的逐 token logprob | 逐 token，$-\beta d_t$ | importance sampling | Teacher 前向 |
| 8.3 | Search-R1 | 多轮 search | 最终答案 exact match | 组内中心化，整条共享 | importance sampling | 搜索后端 |
| 8.4 | ReTool | 多轮 code | 最终答案数学等价 | 组内中心化，整条共享 | PPO clipping | 代码沙箱 |

四个模块共享的五个不变量：

1. **rollout 必须来自当前策略**，每一步更新前刷新 sampler；
2. **old logprob 必须来自采样时的那一次前向**，更新后不能重算；
3. **只有模型生成的 token 才有 advantage**，prompt 与环境 observation 的 advantage 为 0；
4. **组内均值要等整组轨迹结束再算**，不能拆成 micro-batch 各算各的；
5. **一个 logical batch 只调用一次 `optim_step()`**，micro-batch 只累计梯度。

### 0.1 与第四章、第六章的分工

| 章节 | 优化对象 | 反馈 | 典型算法 | 这一章留下的问题 |
| --- | --- | --- | --- | --- |
| 第四章 | 人类偏好 | 奖励模型 / 成对比较 | PPO、DPO、RLHF | Value Model、KL、对齐税 |
| 第六章 | 下一个 token | 交叉熵 | Pretrain、SFT、LoRA | mask、显存、低秩更新 |
| 第八章 | 可验证结果 / 环境回报 | 判题器、Teacher、工具 | GRPO、OPD、Search-R1、ReTool | 组基线、observation mask、多轮信用分配 |

### 0.2 记号

| 符号 | 含义 | 本章典型值 |
| --- | --- | --- |
| $x$ | prompt | 一道题、一段对话前缀 |
| $y$ | completion / 回答 | 长度 $T$ |
| $\tau$ | 轨迹 | 单轮回答或多轮交互 |
| $\pi_\theta$ | 当前策略 | 正在训练的模型 |
| $\pi_{\theta_{\mathrm{old}}}$ | 采样时的旧策略 | 产生 rollout 的模型 |
| $\pi_{\mathrm{ref}}$ | 参考策略 | 通常是 SFT 初始模型 |
| $\pi_T$ | Teacher | OPD 中固定的大模型 |
| $r_i$ | 第 $i$ 条轨迹的奖励 | 0/1、$+1/-1$、$-0.1$ |
| $A_i$ | 第 $i$ 条轨迹的 advantage | 组内中心化后的标量 |
| $A_t$ | 第 $t$ 个 token 的 advantage | OPD 中逐 token |
| $\rho_t$ | 新旧策略概率比 | $\pi_\theta/\pi_{\theta_{\mathrm{old}}}$ |
| $G$ | group size | 4、8 |
| $\beta$ | KL / 蒸馏系数 | OPD 默认 1.0 |
| $\epsilon$ | PPO clip 宽度 | 0.2，或非对称 0.2/0.28 |

### 0.3 这一章最容易被忽略的三件事

**第一，GRPO 不是一个 loss。** GRPO 只回答“advantage 怎么来”：同一道题采样一组，用组内相对奖励代替 Value Model。至于这个 advantage 怎么变成梯度，仍然是 importance sampling 或 PPO。正文 8.1.4 最后一段其实已经说清楚了，但读者很容易把“GRPO”当成一个整体算法名。

**第二，mask 是算法的一部分，不是实现细节。** 多轮轨迹里，observation 的 token 如果进了 loss，模型就会被训练去预测搜索引擎返回的文本。文本层面看起来“训练正常”，梯度却完全错了。

**第三，sampler 刷新是算法的一部分，不是工程洁癖。** old logprob 一旦不是当前策略产生的，概率比就失去意义；PPO 的 clip 只是限制它，不是修复它。

---

## 1. 把语言模型写成 MDP

### 1.1 状态、动作、轨迹

自回归模型接收 prompt $x$，依次生成 $y=(y_1,\ldots,y_T)$：

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}).
$$

把它放进强化学习框架：

| RL 概念 | LLM 中的含义 |
| --- | --- |
| 状态 $s_t$ | prompt 与已经生成的 token，即 $(x,y_{<t})$ |
| 动作 $a_t$ | 下一个 token $y_t$ |
| 策略 $\pi_\theta(a_t\mid s_t)$ | 模型对下一个 token 的分布 |
| 转移 | 确定性追加：$s_{t+1}=(s_t,a_t)$ |
| 轨迹 $\tau$ | 一段完整回答，或包含工具调用的多轮交互 |
| 环境 | 判题器、搜索引擎、代码解释器 |
| 奖励 $R(\tau)$ | 答案正确性、格式、工具执行结果 |

这里的状态不是“最后一个 token”，而是**整个前缀**。原因是因果注意力：第 $t$ 步的输出依赖前面所有 token，而不只是 $y_{t-1}$。说它是 MDP，是因为“给定完整前缀，下一步分布就确定了”；说它是“部分可观测”，是因为模型内部还有隐状态，但对策略来说前缀已经足够。

### 1.2 为什么这不是标准 RL

| 维度 | 经典 RL（Atari、MuJoCo） | LLM RL |
| --- | --- | --- |
| 动作空间 | 几个到几十个 | 词表 $10^4$–$10^5$ |
| episode 长度 | 几百到几千步 | 几百到几千 token |
| 奖励 | 每步密集 | 通常末端一个标量 |
| 环境 | 物理仿真、游戏 | 判题器、搜索、代码 |
| 模型规模 | 小网络 | 4B–27B |
| 采样成本 | 低 | 高，且要 KV cache |
| 可验证性 | 通常不可验证 | 数学、代码可验证 |

这些差异带来三个直接后果：

1. **Value Model 太贵。** 一个和策略同规模的 Value Model，意味着权重、梯度、优化器状态、前向反向全都翻倍；在 4B 以上模型上，这不是“加一个小头”的代价。
2. **组基线更划算。** 同一道题采样 $G$ 条，用组内均值当 baseline，不需要 Value Model；代价是方差更高、组内比较更粗。
3. **奖励通常稀疏。** 最终答案只有一个 0/1，模型需要自己判断“哪一步 token 导致了成功或失败”，这就是 credit assignment。

### 1.3 回报、价值与 advantage

定义回报 $R(\tau)$、状态价值 $V(s)$、动作价值 $Q(s,a)$：

$$
V(s)=\mathbb E_{\tau\sim\pi}\left[R(\tau)\mid s_0=s\right],
\qquad
Q(s,a)=\mathbb E_{\tau\sim\pi}\left[R(\tau)\mid s_0=s,a_0=a\right].
$$

advantage 是“这个动作比平均水平好多少”：

$$
A(s,a)=Q(s,a)-V(s).
$$

在 LLM 里有两个层次：

| 层次 | 定义 | 用在哪 |
| --- | --- | --- |
| 轨迹级 | $A(\tau)=R(\tau)-b$ | GRPO、Search-R1、ReTool |
| token 级 | $A_t=Q(s_t,a_t)-V(s_t)$ | PPO + GAE、OPD 的逐 token 信号 |

正文的 GRPO 把**整条轨迹的 advantage 复制给每个 completion token**；OPD 则给**每个 token 一个独立的 advantage**。这两者的方差、偏差和 credit assignment 能力完全不同。

### 1.4 一个 3-token 的手算

设 prompt 为 $x$，completion 为 $y=(y_1,y_2,y_3)$，奖励 $R=1$。则

$$
\pi_\theta(y\mid x)=p_1p_2p_3,
\qquad
\log\pi_\theta(y\mid x)=\log p_1+\log p_2+\log p_3.
$$

REINFORCE 梯度：

$$
\nabla_\theta J
=\mathbb E\left[R\,\nabla_\theta\log\pi_\theta(y\mid x)\right]
=\mathbb E\left[1\cdot(\nabla\log p_1+\nabla\log p_2+\nabla\log p_3)\right].
$$

问题在于：如果 $y_2$ 是一个错误的中间步骤，它也会被同样的正梯度鼓励。**奖励只知道整条轨迹对了，不知道是哪一步对的。** 这就是 credit assignment 噪声。

三种缓解方式：

| 方式 | 做法 | 代价 |
| --- | --- | --- |
| 组基线 | 同题多条，减去组均值 | 要采样 $G$ 倍 |
| token 级信号 | Teacher logprob、过程奖励 | 要额外模型或标注 |
| 多轮 mask | 只让模型的动作进 loss | 要实现 token 对齐 |

---

## 2. 策略梯度：从 REINFORCE 到 PPO

### 2.1 目标函数与 log-derivative trick

目标是最大化期望回报：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\left[R(\tau)\right].
$$

对 $\theta$ 求梯度：

$$
\nabla_\theta J
=\nabla_\theta\sum_\tau \pi_\theta(\tau)R(\tau)
=\sum_\tau \nabla_\theta\pi_\theta(\tau)R(\tau).
$$

用 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta$：

$$
\nabla_\theta J
=\sum_\tau \pi_\theta(\tau)R(\tau)\nabla_\theta\log\pi_\theta(\tau)
=\mathbb E_{\tau\sim\pi_\theta}\left[R(\tau)\nabla_\theta\log\pi_\theta(\tau)\right].
$$

这就是 REINFORCE。它只要求能采样、能算 logprob，不要求环境可微。

### 2.2 baseline 为什么有用

对任意只依赖状态、不依赖动作的 $b(s)$：

$$
\mathbb E_{a\sim\pi_\theta}\left[b(s)\nabla_\theta\log\pi_\theta(a\mid s)\right]
=b(s)\sum_a \nabla_\theta\pi_\theta(a\mid s)
=b(s)\nabla_\theta 1
=0.
$$

所以从回报里减去 $b(s)$ 不改变期望梯度，却能降低方差：

$$
\nabla_\theta J
=\mathbb E\left[(R-b(s))\nabla_\theta\log\pi_\theta(a\mid s)\right].
$$

最理想的是 $b(s)=V(s)$，此时 $R-V(s)$ 就是优势。Value Model 就是在学这个 $b(s)$。GRPO 则用“同题组内均值”当 $b$，不去学一个网络。

### 2.3 为什么需要 importance sampling

rollout 由旧策略 $\pi_{\theta_{\mathrm{old}}}$ 产生，更新发生在当前策略 $\pi_\theta$。如果直接用旧数据估计新策略的期望，需要纠正分布：

$$
\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
=\mathbb E_{\tau\sim\pi_{\theta_{\mathrm{old}}}}\left[\frac{\pi_\theta(\tau)}{\pi_{\theta_{\mathrm{old}}}(\tau)}R(\tau)\right].
$$

定义概率比：

$$
\rho(\theta)=\frac{\pi_\theta(\tau)}{\pi_{\theta_{\mathrm{old}}}(\tau)}.
$$

最直接的目标：

$$
J_{\mathrm{IS}}(\theta)=\mathbb E_{\tau\sim\pi_{\theta_{\mathrm{old}}}}\left[\rho(\theta)R(\tau)\right].
$$

逐 token 写：

$$
\rho_t(\theta)=\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{<t})}
=\exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right).
$$

**这里有一个容易被忽略的细节。** 对整条轨迹，精确的 importance ratio 是**所有 token ratio 的乘积**：

$$
\rho(\tau)=\prod_{t=1}^{T}\rho_t.
$$

而正文的 $J_{\mathrm{IS}}=\mathbb E[\rho_{i,t}A_i]$ 用的是**单个 token 的 ratio**，配**整条轨迹的 advantage**。这不是精确的序列 importance sampling，而是一个 surrogate：当 $\rho_t\approx1$（on-policy、只更新一步）时，两者近似相等；当策略移动很远或对同一批数据更新多轮时，偏差会变大。PPO 的 clip 也是在这个 surrogate 上做限制。

### 2.4 PPO clip 的逐段手算

PPO 的目标：

$$
J_{\mathrm{PPO}}(\theta)
=\mathbb E_{i,t}\left[\min\left(\rho_{i,t}A_i,\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right].
$$

取 $\epsilon=0.2$，即 clip 到 $[0.8,1.2]$。分别看 $A=+1$ 与 $A=-1$：

| $\rho$ | $\operatorname{clip}(\rho)$ | $A=+1$ 的目标 | 梯度是否流动 | $A=-1$ 的目标 | 梯度是否流动 |
| --- | --- | --- | --- | --- | --- |
| 0.7 | 0.8 | 0.7 | 是 | $-0.8$ | 否 |
| 0.9 | 0.9 | 0.9 | 是 | $-0.9$ | 是 |
| 1.0 | 1.0 | 1.0 | 是 | $-1.0$ | 是 |
| 1.1 | 1.1 | 1.1 | 是 | $-1.1$ | 是 |
| 1.3 | 1.2 | 1.2 | 否 | $-1.3$ | 是 |

读法：

- **$A>0$**：希望提高这个 token 的概率。$\rho$ 超过 $1+\epsilon$ 后，目标被钉在 $1.2A$，梯度为 0，防止一次更新把概率推得太高；$\rho$ 低于 $1-\epsilon$ 时**不**被裁剪，仍然鼓励提高。
- **$A<0$**：希望降低这个 token 的概率。$\rho$ 低于 $1-\epsilon$ 后，目标被钉在 $0.8A$，梯度为 0，防止过度降低；$\rho$ 高于 $1+\epsilon$ 时**不**被裁剪，仍然鼓励降低。

所以“clip 到 $[0.8,1.2]$”不等于“两边都裁剪”。**哪一侧生效，取决于 $A$ 的符号。** 这一点在 ReTool 的非对称 clip（0.8/1.28）里尤其容易读错。

### 2.5 GAE 与 Value Model

PPO 通常用 GAE 估计 token 级 advantage：

$$
\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),
\qquad
A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
$$

LLM 里通常 $\gamma=1$，奖励只在末端：

- $\lambda=0$：$A_t=r_t-V(s_t)$，单步 TD，偏差大、方差小；
- $\lambda=1$：$A_t=R(\tau)-V(s_t)$，蒙特卡洛，偏差小、方差大。

Value Model 的代价：

| 成本 | 说明 |
| --- | --- |
| 显存 | 与策略同规模的权重、梯度、优化器状态 |
| 训练 | 要和策略一起更新，或者先训好 |
| 同步 | rollout 引擎、策略、Value 三套权重要一致 |
| 误差 | Value 估计不准会把偏差传进策略 |

GRPO 的动机就是把这四项全部省掉，用组内均值当 baseline。代价是：组内比较只告诉模型“这组里谁更好”，不告诉它“绝对有多好”；组内全对或全错时没有信号。

### 2.6 KL 与参考模型

PPO/GRPO 通常还会加一个 KL 约束，防止策略偏离参考模型太远：

$$
\mathcal L_{\mathrm{KL}}
=\beta\,\mathbb E_{a_t\sim\pi_\theta}\left[\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{ref}}(a_t\mid s_t)\right].
$$

它可以写成奖励惩罚：

$$
r_t'=r_t-\beta\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{ref}}(a_t\mid s_t)\right).
$$

三个作用：

1. **防漂移**：不让模型为了奖励把语言能力改坏；
2. **防 reward hacking**：不给模型钻规则漏洞的过大空间；
3. **保多样性**：避免策略过早塌缩到少数高奖励模式。

正文的 GRPO demo **没有** reference model，也没有 KL。这是教学简化，不是 GRPO 的完整定义。DeepSeekMath 的 GRPO 目标里是有 KL 的。做正式实验时，要么加 KL，要么至少监控与初始模型的 KL 和通用能力。

---

### 2.7 逐句精读：PPO 的 Value Model 那句话

原文：

> PPO 通常使用一个 Value Model 估计状态价值 $V_\phi(s_t)$，再结合回报计算 advantage。大模型场景中的 Value Model 往往与策略模型规模接近，它会带来额外的显存、训练和同步成本。价值估计误差也会进一步传递到策略更新。

#### 2.7.1 三句话的判断

| 原句 | 判断 | 需要补的边界 |
| --- | --- | --- |
| PPO 通常用 Value Model 估计 $V_\phi(s_t)$，再结合回报算 advantage | 基本对 | PPO 不是必须有 Value Model；baseline 也可以来自蒙特卡洛、ReMax、RLOO、GRPO |
| Value Model 往往与策略模型规模接近，带来显存、训练、同步成本 | 对，可量化 | 还有“策略一变、价值就过期”的分布漂移 |
| 价值估计误差会传递到策略更新 | 方向对，机制看 $\lambda$ | 纯 baseline 误差不使期望梯度有偏；只有 bootstrap 才产生系统偏差 |

#### 2.7.2 $V_\phi(s_t)$ 是什么

$$
V^{\pi}(s_t)=\mathbb E_{\tau\sim\pi}\left[R(\tau)\mid s_t\right].
$$

**它不是“答对的概率”，也不是“当前 token 的概率”，而是“从当前前缀出发，期望拿多少最终奖励”。**

如果奖励只在末端给一次，那么 $V(s_T)=0$，末端 TD 误差就是 $R$。

#### 2.7.3 GAE 手算

$$
\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),
\qquad
A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^{l}\delta_{t+l}.
$$

设 3 个 token，中间奖励为 0，末端 $R=1$，$V(s_0)=0.5$，$V(s_1)=0.6$，$V(s_2)=0.8$，$V(s_3)=0$，$\gamma=1$。

| 量 | 值 |
| --- | --- |
| $\delta_0$ | $0.6-0.5=0.1$ |
| $\delta_1$ | $0.8-0.6=0.2$ |
| $\delta_2$ | $1-0.8=0.2$ |
| $A$（$\lambda=0$） | $[0.1,0.2,0.2]$ |
| $A$（$\lambda=0.5$） | $[0.25,0.3,0.2]$ |
| $A$（$\lambda=1$） | $[0.5,0.4,0.2]$ |

验证 $\lambda=1$：$A_t=R-V(s_t)$，对得上。**$V$ 越高，说明越接近成功，同样的最终奖励下“惊喜”越小。**

#### 2.7.4 误差怎么传：$\lambda$ 决定

| $V$ 的用法 | 误差是否使期望梯度有偏 | 原因 |
| --- | --- | --- |
| 纯 baseline，配蒙特卡洛回报（$\lambda=1$） | 否 | $V(s_t)$ 只依赖状态，减去它不改变期望 |
| GAE，$\lambda<1$ | 是 | $V(s_{t+1})$ 依赖当前动作，误差进入 bootstrap 目标 |
| 截断/超时当终止 | 是 | 把“未来还有回报”当成 0 |

**符号翻转的手算**：真实 $V=[0.5,0.6,0.8]$，学到的 $V'=[0.5,0.2,0.8]$（只低估 $s_1$）。

| 量 | 真值 | 用 $V'$ |
| --- | --- | --- |
| $A_0$（$\lambda=0$） | $0.1$ | $-0.3$ |
| $A_0$（$\lambda=1$） | $0.5$ | $0.5$ |

$\lambda=0$ 时第一个 token 的 advantage 直接翻符号；$\lambda=1$ 时中间误差被望远镜求和消掉，只剩方差变化。

#### 2.7.5 成本账（4B）

| 项目 | 公式 | 4B 全参 |
| --- | --- | --- |
| 策略 | $16N$ | 64 GB |
| 价值 | $16N$ | 64 GB |
| 参考（只前向） | $2N$ | 8 GB |
| 合计（无奖励模型） | — | 136 GB |

LoRA 下，价值模型若单独一份基座约 8.66 GB；若与策略共享基座只加 adapter，约 0.66 GB。**省的是优化器状态，不是基座权重。**

#### 2.7.6 六个卡点

| # | 卡点 | 正确理解 |
| --- | --- | --- |
| 1 | PPO 必须有 Value Model | 不是；baseline 可以来自组均值、留一均值、蒙特卡洛 |
| 2 | $V(s)$ 是答对概率 | 是期望回报，不是正确率 |
| 3 | baseline 误差一定有偏 | 纯 baseline 无偏，只增方差 |
| 4 | $\lambda$ 只是实现细节 | 它决定误差是偏差还是方差 |
| 5 | $V$ 可以一次训好 | $V^{\pi}$ 随策略变化而过期 |
| 6 | 价值模型越小越省 | 容量不足会系统性低估长程回报 |

---

## 3. GRPO：组内比较的数学

### 3.1 算法流程

对每道题 $x$：

1. 从旧策略 $\pi_{\theta_{\mathrm{old}}}$ 采样 $G$ 条回答 $\{y_1,\ldots,y_G\}$；
2. 判题器给出奖励 $r_1,\ldots,r_G$；
3. 计算组内 advantage $A_i$；
4. 把每条回答的 token、old logprob、$A_i$ 打包成训练样本；
5. 用 importance sampling 或 PPO 更新；
6. 刷新 sampler，进入下一题/下一步。

用公式写：

$$
\{y_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),
\qquad
r_i=R(x,y_i),
\qquad
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)+\varepsilon}.
$$

正文的代码默认用更简单的：

$$
A_i=r_i-\bar r,
\qquad
\bar r=\frac1G\sum_{j=1}^{G}r_j.
$$

两种写法共享同一个思想：**同题内部比较，消掉题目难度这个共同项。**

### 3.2 四种奖励模式的手算

取 $G=4$，二值奖励。

**（1）$[1,0,0,1]$**

均值 $0.5$，总体标准差 $0.5$。

| 样本 | $r_i$ | 均值中心化 | 标准差归一化 |
| --- | --- | --- | --- |
| 1 | 1 | $0.5$ | $1$ |
| 2 | 0 | $-0.5$ | $-1$ |
| 3 | 0 | $-0.5$ | $-1$ |
| 4 | 1 | $0.5$ | $1$ |

**（2）$[1,0,0,0]$**

均值 $0.25$，标准差 $\sqrt{0.25\times0.75}=0.433$。

| 样本 | $r_i$ | 均值中心化 | 标准差归一化 |
| --- | --- | --- | --- |
| 1 | 1 | $0.75$ | $1.732$ |
| 2 | 0 | $-0.25$ | $-0.577$ |
| 3 | 0 | $-0.25$ | $-0.577$ |
| 4 | 0 | $-0.25$ | $-0.577$ |

**（3）$[1,1,1,0]$**

均值 $0.75$，标准差 $0.433$。

| 样本 | $r_i$ | 均值中心化 | 标准差归一化 |
| --- | --- | --- | --- |
| 1 | 1 | $0.25$ | $0.577$ |
| 2 | 1 | $0.25$ | $0.577$ |
| 3 | 1 | $0.25$ | $0.577$ |
| 4 | 0 | $-0.75$ | $-1.732$ |

**（4）全对或全错**

均值等于每个 $r_i$，分子为 0，所有 advantage 为 0。这就是**退化组**。

一个直觉：标准差归一化会把“罕见结果”放大。$[1,0,0,0]$ 里那个唯一的正确样本拿到 $+1.732$，三个错误样本只拿到 $-0.577$；到 $[1,1,1,0]$ 就反过来。均值中心化则把幅度限制在 $[0,1]$ 内。

### 3.3 二值奖励下的闭式

设组内正确数为 $c$，$p=c/G$。总体标准差：

$$
\operatorname{std}=\sqrt{p(1-p)}.
$$

正确样本的归一化 advantage：

$$
A_{\text{correct}}
=\frac{1-p}{\sqrt{p(1-p)}}
=\sqrt{\frac{1-p}{p}}.
$$

错误样本：

$$
A_{\text{wrong}}
=\frac{0-p}{\sqrt{p(1-p)}}
=-\sqrt{\frac{p}{1-p}}.
$$

两者之差：

$$
A_{\text{correct}}-A_{\text{wrong}}
=\frac{1}{\sqrt{p(1-p)}}.
$$

| $p$ | 正确 advantage | 错误 advantage | 差值 |
| --- | --- | --- | --- |
| 0.1 | $3.000$ | $-0.333$ | $3.333$ |
| 0.25 | $1.732$ | $-0.577$ | $2.309$ |
| 0.5 | $1.000$ | $-1.000$ | $2.000$ |
| 0.75 | $0.577$ | $-1.732$ | $2.309$ |
| 0.9 | $0.333$ | $-3.000$ | $3.333$ |

这张表说明了两件事：

**第一，标准差归一化让“接近全对”或“接近全错”的组产生更大的梯度。** $p=0.1$ 时，一个正确样本的 advantage 是 $p=0.5$ 时的 3 倍。支持者认为这让模型更关注“难但可学”的样本；反对者认为这让“偶然成功”被过度放大。

**第二，均值中心化没有这个问题。** 正确样本的 advantage 是 $1-p$，错误样本是 $-p$，幅度最大为 1。它更稳，但对“罕见正确”的鼓励也弱。

> **Dr. GRPO 的批评**：标准差归一化会引入难度偏置——低方差组（几乎全对或几乎全错）被放大，高方差组（一半对一半错）被相对压低。它还会和“按回答长度归一化”一起造成长度偏置。Dr. GRPO 的做法是去掉 std 归一化，并用 token 级归一化代替按回答长度归一化。你不需要照搬，但要知道：**std 不是“更正确”，只是一个不同的加权选择。**

### 3.4 组内 baseline 的偏差与尺度

一个常见疑问：组内均值里包含了当前样本自己，这样的 baseline 不会有偏吗？

设 $y_i$ 独立同分布，$f(y_i)=\nabla_\theta\log\pi_\theta(y_i)$，$\bar r=\frac1G\sum_j r_j$。则

$$
A_i=r_i-\bar r
=\left(1-\frac1G\right)r_i-\frac1G\sum_{j\ne i}r_j.
$$

对 $j\ne i$，$r_j$ 与 $y_i$ 独立，且 $\mathbb E[f(y_i)]=0$，所以交叉项期望为 0：

$$
\mathbb E[A_i f(y_i)]
=\left(1-\frac1G\right)\mathbb E[r_i f(y_i)]
=\left(1-\frac1G\right)\nabla J.
$$

再对 $i$ 取平均：

$$
\frac1G\sum_{i=1}^{G}\mathbb E[A_i f(y_i)]
=\left(1-\frac1G\right)\nabla J.
$$

结论：

- **方向没有偏**，只是整体缩小了 $(1-1/G)$；
- $G=4$ 时缩放 $0.75$，$G=8$ 时 $0.875$，$G=16$ 时 $0.9375$；
- 换 group size 时，有效学习率会跟着变；要么把学习率按 $(1-1/G)$ 校正，要么固定 $G$ 做对比。

如果用的是**留一均值** $\bar r_{-i}=\frac1{G-1}\sum_{j\ne i}r_j$，baseline 与 $y_i$ 独立，估计是无偏的：

$$
\mathbb E[A_i f(y_i)]=\nabla J.
$$

但大多数实现为了简单，直接用包含自己的组均值。差异只是一个常数因子，不影响方向；**前提是组内样本同分布、只更新一步**。如果同一批数据更新多轮，或者各样本的采样温度不同，这个推导就不成立。

### 3.5 退化组：概率与浪费

二值奖励下，整组全对或全错的概率：

$$
P_{\text{degenerate}}=p^{G}+(1-p)^{G}.
$$

| $p$ | $G=4$ | $G=8$ | $G=16$ |
| --- | --- | --- | --- |
| 0.5 | $0.125$ | $0.0078$ | $0.000031$ |
| 0.25 | $0.320$ | $0.100$ | $0.0100$ |
| 0.1 | $0.656$ | $0.430$ | $0.185$ |

读法：

- $p=0.5$、$G=8$ 时，只有 $0.78\%$ 的组退化，几乎不浪费；
- $p=0.1$、$G=4$ 时，$65.6\%$ 的组退化，三分之二的采样没有梯度；
- 增大 $G$ 能显著降低退化率，但采样成本线性增加。

如果每个 step 有 $B$ 道题，期望的有效组数：

$$
\mathbb E[\text{有效组}]=B\left(1-p^{G}-(1-p)^{G}\right).
$$

例如 $B=4$、$G=4$、$p=0.25$：

$$
4\times(1-0.320)=2.72.
$$

也就是平均只有 2.7 道题真正产生梯度。这解释了为什么“题目太难”时训练看起来在跑、loss 也有记录，但模型几乎不学。

**退化组不是 bug，是信息不足。** 处理方式：

| 做法 | 效果 | 风险 |
| --- | --- | --- |
| 跳过退化组 | 省算力，不产生错误梯度 | 有效 batch 变小 |
| 动态采样（DAPO） | 补采直到组内有对有错 | 采样成本上升 |
| 调整题目难度 | 让 $p$ 落在 $0.2$–$0.8$ | 需要难度估计 |
| 加格式惩罚 | 打破全 0 的退化 | 可能奖励“格式对但内容错” |
| 增大 group size | 降低退化率 | 成本线性增加 |

### 3.6 token 级 loss 与长度偏置

同一个 advantage，放在不同的 loss 归一化下，梯度权重不同。设两条回答：

- 回答 A：10 个 token，$A=1$；
- 回答 B：100 个 token，$A=1$。

**按回答平均**（每条回答权重相同）：

$$
\mathcal L=\frac12\left(\frac1{10}\sum_{t\in A}\ell_t+\frac1{100}\sum_{t\in B}\ell_t\right).
$$

回答 A 的每个 token 权重 $1/20$，回答 B 的每个 token 权重 $1/200$。短回答的 token 被放大 10 倍。

**按 token 平均**（每个 token 权重相同）：

$$
\mathcal L=\frac1{110}\sum_{t\in A\cup B}\ell_t.
$$

长短回答的每个 token 权重相同。但长回答贡献了 100 个 token，总梯度更大。

两种都不是“错”，而是不同的归纳偏置：

| 归一化 | 偏向 | 结果 |
| --- | --- | --- |
| 按回答平均 | 短回答 | 可能抑制长推理 |
| 按 token 平均 | 长回答 | 可能鼓励冗长 |
| 固定分母（如最大长度） | 中性 | Dr. GRPO 推荐 |

正文的代码把 advantage 逐 token 写入，具体 reduction 由 PyTRIO 的 loss 决定。做对比实验时，必须确认 reduction 是哪种；否则“换了算法”可能只是“换了归一化”。

### 3.7 GRPO 与 PPO 的关系

| 问题 | PPO | GRPO |
| --- | --- | --- |
| baseline 来源 | Value Model $V_\phi$ | 组内均值 |
| advantage | GAE，token 级 | 组内中心化，轨迹级 |
| loss | clipped importance sampling | clipped IS 或普通 IS |
| 额外模型 | Value Model | 无 |
| 显存 | 策略 + Value + 参考 + 奖励 | 策略 + 参考（可省） |
| 方差 | 较低 | 较高 |
| 偏差 | Value 估计偏差 | 组基线尺度偏差 |
| 适合 | 密集奖励、长程 | 可验证结果、单轮到多轮 |

一句话：

> **GRPO = 用组内均值替代 Value Model 的 PPO 风格策略梯度。** 它省的是 baseline 的成本，不是 loss 的成本。

---

### 3.8 逐句精读：策略梯度公式与 GRPO

原文：

> 一次模型生成通常称为一次 rollout。训练的目标，是提高高奖励轨迹中动作出现的概率，同时降低低奖励轨迹中动作出现的概率。最直观的策略梯度形式为：
>
> $$\nabla_\theta J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\left[A(\tau)\nabla_\theta\log\pi_\theta(\tau)\right].$$

#### 3.8.1 这条公式在说什么

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
=\sum_\tau\pi_\theta(\tau)R(\tau).
$$

对 $\theta$ 求导，用 $\nabla\pi_\theta=\pi_\theta\nabla\log\pi_\theta$：

$$
\nabla J
=\sum_\tau\pi_\theta(\tau)R(\tau)\nabla\log\pi_\theta(\tau)
=\mathbb E\left[R(\tau)\nabla\log\pi_\theta(\tau)\right].
$$

再把 $R$ 换成 $R-b=A$（baseline 不改变期望），就得到正文的公式。

自回归展开：

$$
\log\pi_\theta(\tau)=\sum_t\log\pi_\theta(a_t\mid s_t)
\quad\Longrightarrow\quad
\nabla J=\mathbb E\left[\sum_t A(\tau)\nabla\log\pi_\theta(a_t\mid s_t)\right].
$$

**这一步是整章工程的根**：轨迹级 advantage 是一个标量，被复制到每个 token 上。

#### 3.8.2 那句话对不对

| 原文 | 对不对 | 边界 |
| --- | --- | --- |
| 提高高奖励轨迹中动作的概率 | 方向对 | 严格说是提高期望回报；轨迹里的错误中间步骤也会被一起提高 |
| 同时降低低奖励轨迹中动作的概率 | 有条件对 | 只有负 advantage 才会“降”；裸 REINFORCE 在奖励全为正时只升不降 |
| 动作出现的概率 | 对 | 动作就是 token；轨迹概率是各 token 概率的乘积 |
| 训练的目标 | 简化 | 目标是 $\mathbb E[R]$；概率升降只是手段 |

**最关键的一条**：如果奖励全为正且没有 baseline，所有采样动作都只升不降，只是升多升少不同。真正的“降低”来自负 advantage 和 softmax 归一化。

**第二个关键点**：高奖励轨迹里的动作不等于好动作。整条轨迹共享一个 advantage，信用分配是粗的。

#### 3.8.3 GRPO 到底是什么

| 词 | 含义 |
| --- | --- |
| Group | 同一道题采样一组 $G$ 条 |
| Relative | 减组内均值（可选除标准差） |
| Policy Optimization | 仍是策略梯度/PPO 类目标，不是新 loss |

四步：

1. 采样 $\{y_1,\ldots,y_G\}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x)$；
2. 判题器给 $r_1,\ldots,r_G$；
3. 组内标准化 $A_i=(r_i-\bar r)/(\mathrm{std}+\varepsilon)$；
4. 送进 PPO clip 或 importance sampling。

**它不是什么**：

| 误解 | 事实 |
| --- | --- |
| 一种新 loss | 只定义 advantage；loss 仍是 IS/PPO |
| 不需要参考模型 | 论文目标有 KL；demo 省了 |
| advantage 是逐 token 的 | 本章是轨迹级，复制给每个 token |
| 不需要 baseline | 组均值就是 baseline |
| 一定稳定 | 仍要 on-policy、old logprob、clip；退化组照样没信号 |

#### 3.8.4 三句话

1. 公式就是“回报（或优势）乘对数概率梯度”；展开后逐 token 求和。
2. “降低低奖励动作”要靠 baseline 或负 advantage，裸 REINFORCE 不会自动降。
3. GRPO 省的是 Value Model，不是 loss；它只改 advantage 的来源，不改策略梯度的骨架。

---

## 4. OPD：把 reward 换成 Teacher 的逐 token 概率

### 4.1 离线蒸馏与 on-policy 蒸馏

设 Teacher 为 $\pi_T$，Student 为 $\pi_\theta$。

**离线蒸馏**固定一个数据集 $\mathcal D$：

$$
\mathcal L_{\mathrm{offline}}
=\mathbb E_{s\sim\mathcal D}\left[D\left(\pi_T(\cdot\mid s),\pi_\theta(\cdot\mid s)\right)\right].
$$

问题是：$\mathcal D$ 的状态分布是 Teacher 的，不是 Student 的。Student 在真实生成时一旦走错一步，就进入一个 Teacher 数据里没有的状态，后续指导就断了。这和 SFT 的 exposure bias 是同一类问题。

**On-policy 蒸馏**把状态采样换成当前 Student：

$$
y\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),
$$

然后让 Teacher 在同一条 $y$ 上逐 token 打分：

$$
\log\pi_T(y_t\mid x,y_{<t}).
$$

三步循环：

1. Student rollout；
2. Teacher 对同一条轨迹算 logprob；
3. 用概率差构造逐 token 信号，更新 Student。

| 维度 | 离线蒸馏 | OPD |
| --- | --- | --- |
| 状态来源 | 固定数据 / Teacher | 当前 Student |
| 反馈 | Teacher 分布 | Teacher 逐 token logprob |
| 数据需求 | 需要轨迹 | prompt-only 即可 |
| 成本 | 一次生成 | 每步 Teacher 前向 |
| 主要风险 | 分布外状态 | Teacher 不兼容、能力差距 |

### 4.2 Forward KL 与 Reverse KL

两个方向：

$$
D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)
=\mathbb E_{y\sim\pi_T}\left[\log\pi_T-\log\pi_\theta\right],
$$

$$
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)
=\mathbb E_{y\sim\pi_\theta}\left[\log\pi_\theta-\log\pi_T\right].
$$

第一个是 forward KL（Teacher 在前），第二个是 reverse KL（Student 在前）。正文用的是第二个。

**手算。** 设词表三个 token：

$$
\pi_\theta=(0.6,0.3,0.1),
\qquad
\pi_T=(0.2,0.5,0.3).
$$

Reverse KL：

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)
&=0.6\log\frac{0.6}{0.2}
+0.3\log\frac{0.3}{0.5}
+0.1\log\frac{0.1}{0.3}\\
&=0.6\times1.0986
+0.3\times(-0.5108)
+0.1\times(-1.0986)\\
&=0.6592-0.1532-0.1099\\
&=0.3961.
\end{aligned}
$$

Forward KL：

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)
&=0.2\log\frac{0.2}{0.6}
+0.5\log\frac{0.5}{0.3}
+0.3\log\frac{0.3}{0.1}\\
&=0.2\times(-1.0986)
+0.5\times0.5108
+0.3\times1.0986\\
&=-0.2197+0.2554+0.3296\\
&=0.3653.
\end{aligned}
$$

两者不相等（$0.3961\ne0.3653$），这就是 KL 的不对称性。

**逐 token 看差异：**

| token | $\pi_\theta$ | $\pi_T$ | reverse 贡献 | forward 贡献 |
| --- | --- | --- | --- | --- |
| 1 | 0.6 | 0.2 | $+0.6592$ | $-0.2197$ |
| 2 | 0.3 | 0.5 | $-0.1532$ | $+0.2554$ |
| 3 | 0.1 | 0.3 | $-0.1099$ | $+0.3296$ |

Reverse KL 的大头是 token 1：Student 给了 0.6，Teacher 只给 0.2，Student 在这上面“过度自信”，被重罚。Forward KL 的大头是 token 3：Teacher 给了 0.3，Student 只给 0.1，Teacher 认为重要但 Student 没覆盖，被重罚。

**一个极端的双峰例子。** Teacher 是 $(0.5,0.5)$，Student 是 $(1,0)$：

$$
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)=1\cdot\log\frac{1}{0.5}=0.6931,
$$

$$
D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)
=0.5\log\frac{0.5}{1}+0.5\log\frac{0.5}{0}
=\infty.
$$

Reverse KL 允许 Student 只保留一个峰（mode-seeking），Forward KL 强制 Student 覆盖 Teacher 的所有峰（mass-covering）。这就是正文说“reverse KL 具有较强 mode-seeking 特性”的数学来源。

| 散度 | 行为 | 适合 | 风险 |
| --- | --- | --- | --- |
| Forward KL | 覆盖所有峰 | 保留多样性 | Student 被迫学它不擅长的区域 |
| Reverse KL | 选择一个峰 | 把 Teacher 的高置信行为压进小模型 | 模式坍塌、丢失多样性 |

### 4.3 从 KL 到 advantage：完整推导

$$
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)
=\sum_y \pi_\theta(y)\left[\log\pi_\theta(y)-\log\pi_T(y)\right].
$$

对 $\theta$ 求梯度：

$$
\nabla D
=\sum_y \nabla\pi_\theta(y)\left[\log\pi_\theta-\log\pi_T\right]
+\sum_y \pi_\theta(y)\nabla\log\pi_\theta(y).
$$

第二项：

$$
\sum_y \pi_\theta(y)\nabla\log\pi_\theta(y)
=\sum_y \nabla\pi_\theta(y)
=\nabla\sum_y\pi_\theta(y)
=\nabla1=0.
$$

所以

$$
\nabla D
=\mathbb E_{y\sim\pi_\theta}\left[\left(\log\pi_\theta-\log\pi_T\right)\nabla\log\pi_\theta\right].
$$

定义逐 token 差：

$$
d_t=\log\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{<t})
-\log\pi_T(y_t\mid x,y_{<t}).
$$

取

$$
A_t=-\beta d_t,
$$

则策略梯度上升 $A_t$ 等价于最小化 $\beta D$：

$$
\mathbb E[A_t\nabla\log\pi_\theta]
=-\beta\nabla D.
$$

**一个漂亮的性质：** 在 $\theta=\theta_{\mathrm{old}}$ 时，

$$
\mathbb E_{y\sim\pi_\theta}[A_t]
=-\beta\,\mathbb E[\log\pi_\theta-\log\pi_T]
=-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T).
$$

用上面的三 token 例子验证：$0.6\times(-1.0986)+0.3\times0.5108+0.1\times1.0986=-0.3961$，正好是负的 reverse KL。

**实现上的两个细节：**

1. $d_t$ 里的 $\log\pi_{\theta_{\mathrm{old}}}$ 必须**停止梯度**。它是采样时的常数，不是当前参数；否则会对 $\log\pi_\theta$ 多求一次导，符号和大小都错。
2. 如果对同一批 rollout 更新多轮，$d_t$ 会过期；需要 importance ratio 修正，或者每轮重新采样。

### 4.4 一个 2-token 的梯度手算

设 Student 和 Teacher 都是二分类：

$$
\pi_\theta=(0.6,0.4),
\qquad
\pi_T=(0.3,0.7).
$$

采样到 token 1：

$$
d_1=\log\frac{0.6}{0.3}=0.6931,
\qquad
A_1=-0.6931.
$$

对 logits $z$ 的梯度：$\nabla_z\log\pi_\theta(1)=e_1-\pi_\theta=(0.4,-0.4)$。更新：

$$
z\leftarrow z+\eta A_1(e_1-\pi_\theta)
=z+\eta(-0.6931)(0.4,-0.4)
=z+(-0.2773\eta,\ +0.2773\eta).
$$

$z_1$ 下降、$z_2$ 上升，Student 从 $(0.6,0.4)$ 向 Teacher 的 $(0.3,0.7)$ 移动。

采样到 token 2：

$$
d_2=\log\frac{0.4}{0.7}=-0.5596,
\qquad
A_2=+0.5596.
$$

$\nabla_z\log\pi_\theta(2)=e_2-\pi_\theta=(-0.6,0.6)$。更新：

$$
z\leftarrow z+\eta(0.5596)(-0.6,0.6)
=z+(-0.3358\eta,\ +0.3358\eta).
$$

同样向 Teacher 移动。两种采样都给 $z_1$ 负、$z_2$ 正，只是幅度不同。这不是巧合：reverse KL 的梯度在所有采样下都指向“降低 Student 相对 Teacher 的过度自信”。

### 4.5 为什么逐 token 信号更稠密

| 信号 | 每条回答的标量数 | 方差 | 偏差 | 需要什么 |
| --- | --- | --- | --- | --- |
| 结果奖励 | 1 | 高 | 无（但信用分配粗） | 标准答案/判题器 |
| OPD | $T$ | 较低 | Teacher 偏差 | Teacher 前向 |
| 过程奖励 | $T$ 或若干段 | 中 | 过程标注偏差 | 过程标注/奖励模型 |

结果奖励把同一个 $A$ 复制给 500 个 token；OPD 给每个 token 一个 $d_t$。稠密信号的好处是**方差低、收敛快**；坏处是**Teacher 错了学生就跟着错**，而且 Teacher 的 tokenizer/风格/能力必须兼容。

### 4.6 Teacher–Student 对齐的五个检查

| 检查 | 怎么做 | 失败症状 |
| --- | --- | --- |
| tokenizer 一致 | 在一批文本上比较两边的 `encode`，不只测一句话 | logprob 长度对，但语义错位 |
| chat template | 只用 Student tokenizer 渲染一次，Teacher 评价同一串 id | 两边看到的上下文不同 |
| logprob 偏移 | 用短序列确认返回的是“当前 token”还是“下一个 token” | 整体错一位，KL 看起来很大 |
| 特殊 token | 检查 Qwen 的 `im_start`、`im_end` 特殊标记与 thinking token | 模板 token 被当成普通文本 |
| 上下文长度 | Teacher 的最大长度 ≥ Student 的 prompt+completion | 尾部长回答没有 Teacher 信号 |

**logprob 偏移的具体做法：**

构造 `ids = [A, B, C]`，调用 `compute_logprobs`：

- 如果返回长度是 3，且第 0 个是 `None` 或 0，通常是“当前 token”约定：`logprob[i] = log p(ids[i] | ids[:i])`；
- 如果返回长度是 2，通常是“下一个 token”约定：`logprob[i] = log p(ids[i+1] | ids[:i+1])`。

两种约定下，completion 的切片不同：

| 约定 | completion logprob 的起点 |
| --- | --- |
| 当前 token | `len(prompt_ids)` |
| 下一个 token | `len(prompt_ids) - 1` |

正文代码切的是 `len(prompt_ids)`，并检查长度等于 completion 长度；这隐含假设“当前 token”约定。换 SDK 时，必须先做这个短序列测试。

### 4.7 OPD 的五个超参

| 超参 | 正文默认 | 作用 | 调大/调小的后果 |
| --- | --- | --- | --- |
| `kl_penalty_coef` $\beta$ | 1.0 | 蒸馏强度 | 太大：Student 被 Teacher 拽走，丢失自身能力；太小：几乎不学 |
| `group_size` | 2 | 同一 prompt 的状态覆盖 | 太大：成本线性增加；不提供 baseline |
| `temperature` | 1.0 | Student 采样随机性 | 太高：采样到低概率 token，Teacher 信号噪声大；太低：状态覆盖不足 |
| `learning_rate` | $4\times10^{-5}$ | 更新步长 | 太大：ratio 偏离 1，KL 震荡；太小：学得慢 |
| `sampler_refresh_steps` | 1 | 多久刷新一次 Student | 大于 1：变成 off-policy，$d_t$ 过期 |

一个常见误区：**OPD 的 group_size 不是 GRPO 的 group_size。** GRPO 用组内均值做 baseline；OPD 不做组内中心化，group_size 只是多采几条轨迹、多覆盖一些 Student 状态。两条轨迹的 advantage 各自独立，不互相比较。

### 4.8 OPD 的失败模式

| 现象 | 可能原因 | 排查 |
| --- | --- | --- |
| reverse KL 下降但任务正确率不升 | Teacher 风格学到了，但答案不对 | 看 held-out 任务指标，不只看 KL |
| reverse KL 震荡 | 学习率太大、$\beta$ 太大、ratio 偏离 | 降 LR、降 $\beta$、每步刷新 |
| Student 输出变得很像 Teacher 但变短/变单一 | reverse KL 模式坍塌 | 降 $\beta$、加熵正则、换 forward KL 试试 |
| KL 很小但 loss 很大 | token 对齐错位，KL 是“假小” | 做短序列偏移测试 |
| Teacher 对某些 token 返回 `None` | 特殊 token/上下文超长 | 检查 tokenizer、截断 completion |
| 训练前期正常，后期突然崩 | Teacher 与 Student 能力差距过大 | 换小一点的 Teacher、课程式蒸馏 |

---

## 5. Search-R1：多轮轨迹、observation mask 与信用分配

### 5.1 从固定 RAG 到搜索智能体

| 环节 | 固定 RAG | Search-R1 |
| --- | --- | --- |
| 是否检索 | 外部流程决定 | 模型根据当前状态决定 |
| 检索词 | 预设或单次生成 | 可根据 observation 多次改写 |
| 检索轮数 | 通常固定 | 策略决定，受最大次数约束 |
| 训练对象 | 回答模型或检索器 | 搜索动作与最终回答的统一策略 |
| 奖励 | 监督答案 loss | 完整轨迹的结果奖励 |

轨迹：

$$
\tau=(x,a_1,o_1,a_2,o_2,\ldots,a_T),
$$

其中 $a_t$ 是搜索调用或最终回答，$o_t$ 是搜索环境返回的 observation。模型只有在整条轨迹结束后才拿到结果奖励。

一个两跳例子：

```text
User: What country was the author of The Little Prince born in?

Assistant -> search("The Little Prince author")
Tool: Antoine de Saint-Exupéry ...

Assistant -> search("Antoine de Saint-Exupéry birthplace country")
Tool: He was born in Lyon, France ...

Assistant: Answer: France
```

第二次搜索词依赖第一次 observation，所以不可能在 rollout 开始前一次性确定。训练代码必须维护环境状态，并在每个 assistant turn 后解析动作。

### 5.2 协议：文本标签与原生 function calling

| 维度 | 论文的 `<search>` 标签 | 本章的原生 tool call |
| --- | --- | --- |
| 动作表示 | 文本标签 | JSON/function call |
| 解析 | 正则 | 模板/JSON |
| 模型要求 | 任意模型 | 需要模型支持工具调用 |
| 训练语义 | Assistant token 是可训练动作 | 同左 |
| 风险 | 标签格式泄漏 | 模板版本不兼容 |

**协议不是算法。** 只要“Assistant 生成的 token 是动作，环境返回的 token 是 observation”这条边界不变，换成什么格式都不影响策略梯度的数学。但协议会影响**解析失败率**和**动作空间**，所以不能随便换。

正文的严格解析有三条规则：

1. 一轮只能出现一次完整工具调用；
2. 工具调用后不能再夹带最终答案；
3. query 不能为空，不能包含 `<` 或 `>`。

不满足就标记为 `invalid`，结束轨迹并拿格式惩罚。代码不为“残缺的工具调用”做猜测性修复，因为那会让动作空间变得不确定。

### 5.3 多轮 rollout 状态机

核心循环：

```text
roots = 每个问题一条初始轨迹
第一轮：每条 root 采样 group_size 个分支
while 还有未结束轨迹:
    对每条未结束轨迹采样 1 个分支
    解析 assistant 输出
    如果是合法 tool call:
        并发执行搜索
        把 observation 接回轨迹
    否则:
        结束轨迹
整组结束后：算 reward、组内 advantage、构造 Datum
```

第一轮共享同一个 prompt，所以可以一次 `num_samples=group_size` 采样出多个分支；一旦分支执行了不同搜索，后续 prompt 就不同了，只能每条轨迹单独采样 1 个。

**预算参数（正文默认）：**

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `max_search_calls` | 4 | 每条轨迹最多搜索几次 |
| `max_assistant_turns` | 6 | 最多几轮 Assistant 消息 |
| `max_assistant_tokens` | 1024 | 单轮生成上限 |
| `max_tool_response_tokens` | 1024 | 单次 observation 上限 |
| `max_trajectory_tokens` | 8192 | 整条上下文上限 |
| `search_concurrency` | Wikipedia 3 | 并发搜索数 |

**一个容易忽略的算术：这些上限不能同时用满。**

$$
6\times1024+4\times1024=10240>8192.
$$

也就是说，如果每轮都生成 1024 个 token、每次搜索都返回 1024 个 token，整条轨迹会在用完所有单轮预算之前先撞上 8192 的全局上限。实际运行时：

- `make_request` 用 `min(1024, 8192 - len(prompt))` 动态缩小本轮生成长度；
- `fit_tool_content` 在拼接 observation 后检查总长度，超了就停止加入后续证据；
- 如果连一条证据都放不下，轨迹直接结束。

所以“最大 6 轮、4 次搜索”是**上界**，不是保证。评测时如果只看这两个参数，不看全局 token 上限，会误以为模型有更多预算。

### 5.4 Observation mask：为什么、怎么做

一条多轮轨迹的 token 区域：

| 区域 | 是否在上下文 | old logprob | advantage | 是否训练 |
| --- | --- | --- | --- | --- |
| 初始 prompt（system、工具定义、问题） | 是 | 0 | 0 | 否 |
| Assistant 推理 | 是 | 采样 logprob | $A$ | 是 |
| Assistant 搜索调用 | 是 | 采样 logprob | $A$ | 是 |
| 搜索结果 observation | 是 | 0 | 0 | 否 |
| Assistant 最终回答 | 是 | 采样 logprob | $A$ | 是 |

**为什么 observation 不能进 loss：**

策略梯度的求和只对**策略自己采样的动作**：

$$
\nabla J=\mathbb E\left[\sum_{t\in\text{actions}}A_t\nabla\log\pi_\theta(a_t\mid s_t)\right].
$$

搜索结果是环境生成的，不是 $\pi_\theta$ 采样的；它没有 score function，也不应该被鼓励或抑制。如果把它加进 loss：

1. 模型被训练去**预测搜索引擎返回的文本**，浪费容量；
2. observation 通常比 assistant 文本长，会主导梯度；
3. 同一个轨迹 advantage 被复制到 observation 上，相当于把“环境说了什么”当成“模型做了什么”，信用分配完全错位。

这和第六章 SFT 的 completion-only mask 是同一个工程手段：**只对模型生成的 token 算 loss。** 但理由不同：SFT 是“不想学用户的话”，RL 是“环境输出不是动作”。

**9-token 手算。** 设：

```text
full = [p1, p2, a1, a2, o1, o2, a3, f1, f2]
```

其中 `p` 是 prompt，`a` 是 assistant，`o` 是 observation，`f` 是最终回答。逐 token 标记：

| 位置 | token | old logprob | advantage | 说明 |
| --- | --- | --- | --- | --- |
| 0 | p1 | 0 | 0 | prompt |
| 1 | p2 | 0 | 0 | prompt |
| 2 | a1 | $l_{a1}$ | $A$ | assistant |
| 3 | a2 | $l_{a2}$ | $A$ | assistant |
| 4 | o1 | 0 | 0 | observation |
| 5 | o2 | 0 | 0 | observation |
| 6 | a3 | $l_{a3}$ | $A$ | assistant |
| 7 | f1 | $l_{f1}$ | $A$ | 最终回答 |
| 8 | f2 | $l_{f2}$ | $A$ | 最终回答 |

右移一位后：

```text
input        = [p1, p2, a1, a2, o1, o2, a3, f1]
target       = [p2, a1, a2, o1, o2, a3, f1, f2]
old_logprob  = [0,  l_a1, l_a2, 0,  0,  l_a3, l_f1, l_f2]
advantage    = [0,  A,   A,    0,  0,  A,    A,    A]
```

读法：

- 位置 0 的输入 `p1` 预测 `p2`，但 advantage 为 0，不训练；
- 位置 1 的输入 `p2` 预测 `a1`，advantage 为 $A$，训练；
- 位置 3 的输入 `a2` 预测 `o1`，advantage 为 0，不训练；
- 位置 5 的输入 `o2` 预测 `a3`，advantage 为 $A$，训练。

**模型不是不“看” observation，而是不被要求“复述” observation。** observation 仍然在上下文里，后续 assistant token 可以对它做条件建模。

### 5.5 Reward 设计与退化

正文的短答案奖励：

$$
R(\tau)=
\begin{cases}
1, & \text{格式正确且答案精确匹配},\\
0, & \text{格式正确但答案错误},\\
-0.1, & \text{最终格式无效}.
\end{cases}
$$

组内中心化：

$$
A_i=R(\tau_i)-\frac1G\sum_{j=1}^{G}R(\tau_j).
$$

**例 1：$[1,0,0,-0.1]$**

均值 $0.225$。

| 轨迹 | 奖励 | advantage |
| --- | --- | --- |
| 正确 | 1 | $0.775$ |
| 错误但格式对 | 0 | $-0.225$ |
| 错误但格式对 | 0 | $-0.225$ |
| 格式无效 | $-0.1$ | $-0.325$ |

**例 2：$[0,0,0,-0.1]$**

均值 $-0.025$。

| 轨迹 | 奖励 | advantage |
| --- | --- | --- |
| 错误但格式对 | 0 | $+0.025$ |
| 错误但格式对 | 0 | $+0.025$ |
| 错误但格式对 | 0 | $+0.025$ |
| 格式无效 | $-0.1$ | $-0.075$ |

注意：三个**错误**回答拿到的是**正** advantage。这不是 bug，而是相对优势的本质：组内没有正确样本时，模型只能学“哪种错误更不坏”。如果格式无效是最差的，模型会先学格式；等格式学会了，三个 0 加一个 $-0.1$ 变成四个 0，组退化，不再有梯度。

**这带来一个动态：格式学习先于正确性学习。** 如果奖励设计不好，模型可能长期停在“格式对但答案错”的局部最优；这时需要提高题目难度、增加采样、或引入部分奖励。

**例 3：全对或全错**

四个 1 或四个 0，均值等于每个奖励，所有 advantage 为 0，整组跳过。

**没有效率惩罚的后果：** 奖励只看最终答案，不看搜了几次。模型可能学会“多搜几次总有一次对”，尤其是在预算允许的情况下。预算上限是唯一的成本控制；如果搜索成本重要，应该加一个小惩罚：

$$
R'(\tau)=R(\tau)-c\cdot n_{\text{search}},
$$

但 $c$ 要小，否则模型会不敢搜索。

### 5.6 Reward hacking 的六个具体入口

| 入口 | 怎么发生 | 缓解 |
| --- | --- | --- |
| 多个 `\boxed{}` | 正则取最后一个，模型可以多写几个候选 | 要求恰好一个，或取第一个 |
| 答案归一化漏洞 | `1/2` 与 `0.5`、`42` 与 `42.0` 判不相等 | 用 `math_verify` 或数值比较 |
| 搜索泄漏 | query 里直接包含答案，搜索结果返回它 | 检查 query 与答案重叠、用只读语料 |
| 代码读文件 | 代码打开训练集/答案文件，打印答案 | 沙箱不挂载数据集、只读文件系统 |
| 代码读环境变量 | 训练脚本把答案放在环境变量里 | 清空环境变量、最小权限 |
| 格式奖励压过正确性 | 格式对但答案错也拿高分 | 格式只做 tie-breaker，正确性主导 |

规则奖励不是“没有 reward hacking”，只是 hack 的方式更具体。**每次设计 reward，都要先想“模型最省力的作弊路径是什么”。**

### 5.7 Token 连续性：为什么不能 decode 再 encode

多轮训练最容易出的错：把 Assistant 文本 decode 成字符串，重新套 chat template，再 encode。这样得到的 token 和采样时的 token 可能不同：

- tokenizer 会清理空格、规范 Unicode；
- chat template 会自动补 `<|im_end|>`；
- 工具调用文本可能被模板重新格式化；
- BPE 合并可能因为前后文变化而不同。

一旦 token 不同，old logprob 就对不上 target token，概率比失去意义。**文本层面看起来完全正常，梯度却是错的。**

正文的三个不变量：

1. `canonical_prompt` 必须是 `empty_assistant_end` 的前缀；
2. `canonical_assistant_end` 必须是 `canonical_next_prompt` 的前缀；
3. 下一轮的 `prompt_tokens` 必须以已有 `full_tokens` 为前缀。

任何一个不成立，就拒绝构造 Datum。

**结束符的处理。** 采样可能已经包含 `<|im_end|>`，也可能没有；chat template 可能再补一个。代码用“后缀–前缀重叠”避免重复：

```text
completion_tokens      = [a1, a2, eos]
assistant_closing      = [eos]
overlap                = 1
append                 = []
```

```text
completion_tokens      = [a1, a2]
assistant_closing      = [eos]
overlap                = 0
append                 = [eos]
```

这个细节决定 EOS 的 advantage 是 $A$ 还是 0：

- 如果 EOS 是采样出来的，它是模型的动作，应该带 $A$；
- 如果 EOS 是模板补的，它不是模型的动作，advantage 应为 0。

代码的 overlap 逻辑自动区分这两种情况。**不要图省事，统一把 EOS 设成 0 或统一设成 $A$。**

### 5.8 Micro-batch 与全局均值

多轮轨迹长度差异很大，直接 pad 到一个 batch 会浪费大量 token。代码按长度装箱，把 Datum 分到多个 micro-batch，然后按样本占比缩放 advantage：

$$
\sum_k\frac{n_k}{N}\operatorname{mean}(\mathcal L_k)
=\operatorname{mean}(\mathcal L_{\text{global}}).
$$

其中 $n_k$ 是第 $k$ 个 micro-batch 的轨迹数，$N$ 是完整 rollout 的轨迹数。

**这个等式成立的前提是：PyTRIO 的 `forward_backward` 对样本取平均，而不是对 token 取平均。** 如果它是对 token 取平均，正确的权重应该是“该 micro-batch 的 loss token 数 / 全局 loss token 数”，而不是轨迹数占比。

代码里定义了 `datum_loss_token_count`，但 `weight_micro_batch_for_global_mean` 用的是 `len(micro_batch)/total_samples`。这说明作者假设的是样本级平均。换框架时，必须核对 reduction；否则长短轨迹的权重会错。

**手算。** 两个 micro-batch：

- 第 1 批：1 条轨迹，loss $0.2$；
- 第 2 批：3 条轨迹，loss $0.4$；
- $N=4$。

样本级全局均值：

$$
\frac{1\times0.2+3\times0.4}{4}=0.35.
$$

按 $n_k/N$ 加权：

$$
0.25\times0.2+0.75\times0.4=0.35.
$$

如果第 1 批轨迹长 1000 token、第 2 批各 100 token，token 级全局均值会完全不同；这时按样本数加权就错了。

### 5.9 评测协议

Search-R1 的评测必须固定：

| 项 | 为什么要固定 |
| --- | --- |
| 题集 | 换题就不可比 |
| 搜索后端 | Wikipedia/DeepSeek/知乎结果不同 |
| 搜索预算 | 多搜一次可能就多对一题 |
| sampling 参数 | temperature、top-p 影响探索 |
| 答案判定器 | 归一化规则不同，分数不同 |
| 时间窗口 | 在线网页会变 |

至少报告：

| 指标 | 含义 |
| --- | --- |
| exact match | 最终答案正确率 |
| 有效格式比例 | 能抽出 `Answer:` 的比例 |
| 平均搜索次数 | 工具使用频率 |
| 零搜索比例 | 有多少题直接回答 |
| 搜索失败率/超时率 | 环境可靠性 |
| observation 截断率 | 证据放不下的比例 |
| 平均轨迹长度 | 成本 |
| 退化组比例 | 训练信号浪费 |
| rollout/搜索/训练耗时 | 系统瓶颈 |

**统计显著性。** 如果题集只有 30 道，比例指标的 95% 置信区间大约是：

$$
\pm1.96\sqrt{\frac{p(1-p)}{30}}.
$$

$p=0.5$ 时是 $\pm0.179$。也就是说，$0.50$ 和 $0.60$ 可能只是噪声。想区分 5 个点的差异，至少需要几百道题，或者用配对检验。

---

## 6. ReTool：代码解释器、cold start 与 PPO

### 6.1 代码作为动作，stdout 作为 observation

一次典型轨迹：

```text
User: 计算满足条件的整数解数量。

Assistant -> code_interpreter("count = ...\nprint(count)")
Tool: 37

Assistant: 根据枚举结果，答案为 \boxed{37}
```

代码报错时，模型还可以利用 traceback 自我修正：

```text
Assistant -> code_interpreter("print(sum(values))")
Tool: NameError: name 'values' is not defined

Assistant -> code_interpreter("values = [...]\nprint(sum(values))")
Tool: 128

Assistant: \boxed{128}
```

从 RL 看：

| 概念 | ReTool |
| --- | --- |
| 动作 | 生成代码、生成最终答案 |
| 环境 | Python 解释器 |
| observation | stdout、stderr、timeout |
| 奖励 | 最终答案是否正确 |
| 轨迹 | 多轮“生成—执行—观察” |

与 Search-R1 的结构几乎一样，只是把 `search(query)` 换成 `code_interpreter(code)`。

| 维度 | Search | Code |
| --- | --- | --- |
| 动作 | 查询词 | 代码 |
| observation | 文档 | stdout/stderr |
| 失败 | 网络、超时 | 语法、运行时、超时 |
| 确定性 | 低 | 高（同代码同环境） |
| 安全 | API | 任意代码执行 |
| 成本 | API 延迟 | CPU 时间 |

### 6.2 Cold start：为什么需要 SFT

如果基础模型完全不会输出合法工具调用，所有轨迹都拿 $-1$，组内 advantage 全为 0，RL 没有信号。

设单条轨迹产生合法工具调用的概率为 $q$，一组 $G$ 条里至少一条合法的概率：

$$
P_{\text{valid}}=1-(1-q)^{G}.
$$

| $q$ | $G=4$ | $G=8$ | $G=16$ |
| --- | --- | --- | --- |
| 0.01 | $0.039$ | $0.077$ | $0.148$ |
| 0.05 | $0.185$ | $0.337$ | $0.560$ |
| 0.10 | $0.344$ | $0.570$ | $0.815$ |
| 0.30 | $0.760$ | $0.942$ | $0.997$ |
| 0.50 | $0.938$ | $0.996$ | $1.000$ |

如果 $q=0.05$、$G=8$，只有 $33.7\%$ 的组至少有一条合法调用；其余 $66.3\%$ 的组直接退化。即使合法，也不一定答对，所以真正有正确信号的组更少。

这就是 cold-start SFT 的作用：**把 $q$ 从“几乎为 0”提到“可训练”的水平**，让 RL 有东西可比较。RL 再教“什么时候调、怎么调、调完怎么用”。

正文的代码直接用已经具备原生 function calling 的 Qwen3.5，跳过了 cold-start。这是教学简化，不是原论文的完整流程。换成一个不会工具调用的 base model，必须先做 SFT 或 few-shot 引导。

### 6.3 Interpreter feedback mask

ReTool 论文把“代码执行结果不进 loss”称为 interpreter feedback mask。它和 Search-R1 的 observation mask 是同一个东西：

| token 区域 | 在上下文 | old logprob | advantage |
| --- | --- | --- | --- |
| 初始 prompt | 是 | 0 | 0 |
| Assistant 推理 | 是 | 采样 logprob | $A$ |
| 代码调用 | 是 | 采样 logprob | $A$ |
| stdout/stderr/timeout | 是 | 0 | 0 |
| 最终答案 | 是 | 采样 logprob | $A$ |

**为什么不能训练模型预测 stdout：**

1. 解释器输出不是策略的动作；
2. 训练它等于让模型学会“复述自己刚运行的结果”，这不是任务目标；
3. 代码输出可能很长，会主导 loss；
4. 同一个轨迹 advantage 被复制到输出上，信用分配错位。

**一个 4 步轨迹的 mask 手算：**

```text
full = [p1, p2, a1, a2, o1, o2, a3, f1, f2]
```

与 5.4 节相同：

| 位置 | token | old logprob | advantage | 训练 |
| --- | --- | --- | --- | --- |
| 0 | p1 | 0 | 0 | 否 |
| 1 | p2 | 0 | 0 | 否 |
| 2 | a1 | $l_{a1}$ | $A$ | 是 |
| 3 | a2 | $l_{a2}$ | $A$ | 是 |
| 4 | o1 | 0 | 0 | 否 |
| 5 | o2 | 0 | 0 | 否 |
| 6 | a3 | $l_{a3}$ | $A$ | 是 |
| 7 | f1 | $l_{f1}$ | $A$ | 是 |
| 8 | f2 | $l_{f2}$ | $A$ | 是 |

右移后，只有 `target` 为 assistant/最终答案的位置带非零 advantage。模型仍然能看到 stdout，但不被要求预测 stdout。

### 6.4 PPO with group-centered advantage

正文的 ReTool 是混合体：

- advantage 用 GRPO 的组内中心化；
- loss 用 PPO 的 clip；
- clip 用非对称的 $[0.8,1.28]$。

$$
A_i=R(\tau_i)-\bar R,
$$

$$
\mathcal L
=-\mathbb E\left[\min\left(\rho A,\operatorname{clip}(\rho,0.8,1.28)A\right)\right].
$$

**为什么是 1.28 而不是 1.2？** 这是 DAPO 的 clip-higher：把上界从 $1+\epsilon$ 放宽到 $1+\epsilon_{\text{high}}$，让正 advantage 的 token 有更大空间提高概率，缓解熵塌缩。下界仍然是 0.8，防止概率被过度压低。

**“低于 0.8 或高于 1.28 就限制更新”这句话不精确。** 哪一侧生效取决于 $A$ 的符号：

| 条件 | $A>0$ | $A<0$ |
| --- | --- | --- |
| $\rho<0.8$ | 不裁剪，继续鼓励提高 | 裁剪，停止降低 |
| $0.8\le\rho\le1.28$ | 正常 | 正常 |
| $\rho>1.28$ | 裁剪，停止提高 | 不裁剪，继续鼓励降低 |

所以 clip 区间是 $[0.8,1.28]$，但“被限制”的总是**与 advantage 方向相同的那一侧**：正 advantage 限制上侧，负 advantage 限制下侧。

**一个手算。** 设 $A=+1$：

| $\rho$ | clip | 目标 | 梯度 |
| --- | --- | --- | --- |
| 0.7 | 0.8 | 0.7 | 有 |
| 1.0 | 1.0 | 1.0 | 有 |
| 1.4 | 1.28 | 1.28 | 无 |

设 $A=-1$：

| $\rho$ | clip | 目标 | 梯度 |
| --- | --- | --- | --- |
| 0.7 | 0.8 | $-0.8$ | 无 |
| 1.0 | 1.0 | $-1.0$ | 有 |
| 1.4 | 1.28 | $-1.4$ | 有 |

**clip 什么时候真的生效？** 如果每个 rollout 只更新一次、sampler 与 trainer 权重一致，$\rho\approx1$，clip 几乎不触发。它主要在以下情况起作用：

- 同一批数据更新多轮；
- 采样引擎与训练引擎数值差异大；
- 学习率太大；
- 分布式权重同步延迟。

所以不要把“加了 PPO clip”当成“训练一定稳定”；on-policy 刷新和 old logprob 对齐才是根。

### 6.5 代码沙箱的安全边界

正文的 `sandbox.py` 是本地 subprocess，加了这些限制：

- 参数列表启动 Python，不经过 shell；
- 每次调用独立进程；
- wall-clock timeout 与 CPU 时间上限；
- 超时后 `killpg` 终止整个进程组；
- 限制 BLAS 线程数；
- stdout/stderr 写临时文件，只读回有限尾部；
- 限制并发数；
- 清理可能破坏 chat template 的特殊标记。

它们能防什么、不能防什么：

| 威胁 | 是否防住 | 说明 |
| --- | --- | --- |
| 死循环 | 是 | timeout + killpg |
| 输出洪水 | 部分 | 临时文件 + 截断尾部 |
| CPU 占满 | 是 | CPU 时间上限 |
| 内存爆炸 | 部分 | 取决于是否设了内存 rlimit |
| 读文件 | 否 | 继承运行账号的文件权限 |
| 读环境变量 | 否 | 继承 `os.environ` |
| 访问网络 | 否 | 默认没有断网 |
| fork bomb | 部分 | 进程组 kill，但可能先耗尽 |
| 提权/逃逸 | 否 | 依赖宿主与内核 |

> **“independent execution”只表示每次调用不共享 Python 变量，不表示宿主机级隔离。**

正式训练必须：

1. 一次性容器或低权限虚拟机；
2. 只读文件系统，最小可见目录；
3. 默认断网；
4. 清空无关环境变量与云凭证；
5. CPU、内存、进程数、磁盘、时间硬限制；
6. 保存代码、退出码、资源指标，便于审计。

### 6.6 评测：text-only 与 ReTool

| 指标 | 含义 |
| --- | --- |
| Average@N | 全部 $N$ 条候选的平均正确率 |
| Pass@N | 至少一条候选答对的问题比例 |
| format_rate | 能抽出合法 `\boxed{}` 的比例 |
| mean_code_calls | 平均代码调用次数 |
| mean_turns | 平均 assistant 轮数 |
| execution_success | 代码执行成功率 |
| timeout_rate | 超时比例 |
| latency | 执行延迟 |

**两个命名的坑：**

1. **Pass@N 不是无偏 pass@k。** 这里 $N$ 条候选全部用于判定“至少一条对”，它是经验的 pass@N；标准的 pass@k 估计器要求从 $n>k$ 条样本里无偏估计，公式是 $1-\binom{n-c}{k}/\binom{n}{k}$。当 $n=k$ 时，它退化成“有没有一条对”。
2. **Average@N 不是 pass@1。** 它是在 temperature 1.0 下采样 $N$ 条的平均正确率，估计的是“随机采一条”的期望；和 greedy pass@1 不是一回事。

**30 道 AIME 的统计问题。** 如果 pass@12 从 0.5 提到 0.6，看起来是 10 个点；但 $n=30$ 时：

$$
\operatorname{SE}=\sqrt{\frac{0.5\times0.5}{30}}=0.0913,
$$

95% 置信区间约 $\pm0.179$。0.5 和 0.6 的区间大幅重叠，不能仅凭这 30 道题下结论。要么扩题集，要么用同一批题的配对检验（McNemar），并报告逐题胜负。

**成本手算。** 30 道题 $\times$ 12 条候选 $=360$ 次生成；如果每次平均调用 2 次代码，就是 720 次执行。每次 0.5 秒、8 并发，约 45 秒；如果每次都撞 30 秒超时，最坏 720×30/8=2700 秒，约 45 分钟。**超时是评测成本的主要尾部风险。**

### 6.7 一个完整的 4 步手算

题目：统计满足条件的整数个数。组内 4 条轨迹，奖励 $[+1,-1,-1,-1]$。

均值：

$$
\bar R=\frac{1-1-1-1}{4}=-0.5.
$$

advantage：

| 轨迹 | 奖励 | advantage |
| --- | --- | --- |
| 1 | $+1$ | $+1.5$ |
| 2 | $-1$ | $-0.5$ |
| 3 | $-1$ | $-0.5$ |
| 4 | $-1$ | $-0.5$ |

轨迹 1 的 token：

```text
[p1, p2, a1, a2, o1, o2, a3, f1, f2]
```

mask 后：

```text
old_logprob = [0, 0, l_a1, l_a2, 0, 0, l_a3, l_f1, l_f2]
advantage   = [0, 0, 1.5, 1.5, 0, 0, 1.5, 1.5, 1.5]
```

右移后，assistant/最终答案位置的 advantage 是 $1.5$，observation 是 0。PPO 的概率比 $\rho_t$ 由当前策略与采样时策略的 logprob 差算出；如果 $\rho_t\in[0.8,1.28]$，正常更新；如果正 advantage 的 $\rho_t>1.28$，停止提高。

轨迹 2–4 的 advantage 是 $-0.5$，它们的 assistant token 被抑制。**注意：整条轨迹共享同一个 advantage，包括那些其实写得不错的中间推理。** 这是结果奖励的代价，也是为什么多轮 Agentic RL 需要更细的过程信号。

---

## 7. 四个模块的统一视角

### 7.1 一张总表

| 模块 | 轨迹 | 反馈 | advantage | loss | mask | 额外模型 | 主要风险 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRPO | 单轮 | 判题器 | 组内中心化，整条 | IS/PPO | prompt | 无 | 退化组、reward hacking |
| OPD | 单轮 | Teacher logprob | 逐 token $-\beta d_t$ | IS | prompt | Teacher | Teacher 不兼容、模式坍塌 |
| Search-R1 | 多轮 | exact match | 组内中心化，整条 | IS | observation | 搜索后端 | 检索噪声、信用分配粗 |
| ReTool | 多轮 | 数学等价 | 组内中心化，整条 | PPO | feedback | 代码沙箱 | 安全、执行失败 |

### 7.2 变的是什么，不变的是什么

**不变：**

1. rollout 来自当前策略；
2. old logprob 来自采样时；
3. 只有模型动作有 advantage；
4. 组内均值等整组结束再算；
5. 一个 logical batch 一次 `optim_step`。

**变：**

| 维度 | 变化 |
| --- | --- |
| 反馈来源 | 判题器 → Teacher → 搜索 → 代码 |
| 轨迹长度 | 1 轮到 6 轮 |
| 动作空间 | token → token + 工具调用 |
| 奖励 | 0/1 → $+1/-1$ → 三档 |
| loss | IS → PPO clip |
| mask | prompt → observation → feedback |

### 7.3 五个设计问题（扩展版）

正文最后给了五个问题。这里各加一句“怎么验证”：

| 问题 | 怎么验证 |
| --- | --- |
| Agent 能执行哪些动作，环境返回什么 observation？ | 画出状态机；枚举所有终止条件 |
| 轨迹在什么条件下结束，预算如何限制？ | 算最坏 token/调用数；确认全局上限 |
| reward 能否稳定反映最终目标？ | 离线检查 100 条“回答—抽取—奖励” |
| 哪些 token 是策略动作，哪些必须 mask？ | 逐 token 列表；用 9-token 例子对一遍 |
| rollout、old logprob、advantage、当前权重是否对齐？ | 前缀检查；短序列 logprob 偏移测试 |

再加一个：

| 问题 | 怎么验证 |
| --- | --- |
| 评测协议是否与训练一致？ | 固定题集、后端、预算、采样参数、判定器、时间窗口 |

### 7.4 什么时候用哪个

| 场景 | 推荐 | 原因 |
| --- | --- | --- |
| 单轮数学/代码，有标准答案 | GRPO | 便宜，不需要 Value Model |
| 小模型学大模型的推理风格 | OPD | 逐 token 稠密信号，prompt-only |
| 需要外部知识、多跳检索 | Search-R1 | 工具调用 + 结果奖励 |
| 需要精确计算、枚举、符号操作 | ReTool | 代码执行 + 结果奖励 |
| 偏好、安全、风格 | PPO/DPO/RLHF（第四章） | 没有可验证奖励 |
| 长程、多工具、稀疏奖励 | PPO + GAE，或 GRPO + 过程奖励 | 组基线太粗，信用分配不够 |

---

## 8. 显存与成本：RL 比 SFT 贵在哪

### 8.1 四本账（RL 版）

SFT 的账是：权重、梯度、优化器状态、激活。RL 还要加：

| 组件 | 作用 | 显存 |
| --- | --- | --- |
| 策略 | 训练 | $16N$（全参）或 adapter |
| Value Model | PPO 的 baseline | $16N$ |
| 参考模型 | KL 约束 | $2N$（只前向） |
| 奖励模型 | 偏好奖励 | 通常小于 $N$ |
| Teacher | OPD 蒸馏 | $2N_T$（只前向） |
| rollout KV cache | 采样 | 与序列长度、并发数成正比 |

### 8.2 一个 4B 模型的估算

假设：$N=4\times10^9$，$d=2560$，$L=32$，每层 7 个线性矩阵，LoRA $r=32$，bf16 权重。

| 项 | 公式 | 数值 |
| --- | --- | --- |
| bf16 权重 | $2N$ | $8.0$ GB |
| 全参状态（权重+梯度+Adam） | $16N$ | $64.0$ GB |
| LoRA 参数量 | $7\times L\times r\times 2d$ | $36.7$ M |
| LoRA bf16 | $2\times36.7$M | $73$ MB |
| LoRA 优化器状态 | $16\times36.7$M | $587$ MB |
| LoRA 总状态 | 约 | $0.66$ GB |

三种配置：

| 配置 | 策略 | 参考 | 合计 | 80GB 单卡 |
| --- | --- | --- | --- | --- |
| 全参 PPO + Value | $64$ | $8+8$ | $80$+ | 紧，需多卡 |
| 全参 GRPO | $64$ | $8$ | $72$+ | 紧，激活另算 |
| LoRA GRPO | $8.66$ | $8$ | $16.7$+ | 宽裕 |

**结论：LoRA 省的是优化器状态和梯度，不是基座权重。** 4B 基座仍然要 8 GB；如果 rollout 引擎和训练引擎各放一份，就是 16 GB。

### 8.3 KV cache：长上下文 RL 的真正大头

假设 4B 模型：$L=32$，KV 头数 $n_{kv}=8$，head_dim $=128$，bf16。

每个 token 的 KV cache：

$$
2\times L\times n_{kv}\times d_{\text{head}}\times2
=2\times32\times8\times128\times2
=131072\text{ bytes}
=128\text{ KiB}.
$$

一条 8192 token 的轨迹：

$$
128\text{ KiB}\times8192=1\text{ GiB}.
$$

64 条并发轨迹：

$$
64\text{ GiB}.
$$

如果 GQA 只有 4 个 KV 头，减半到 32 GiB；如果模型更大、层数更多，还会涨。**这还没算权重和激活。** 所以长上下文 RL 的瓶颈往往不是参数，而是 KV cache 和 rollout 并发。

### 8.4 每个 step 的 token 账

| 模块 | 题数 | group | 单条上限 | 最坏 completion token | 备注 |
| --- | --- | --- | --- | --- | --- |
| GRPO | 4 | 4 | 1024 | $16{,}384$ | 单轮 |
| OPD | 2 | 2 | 512 | $2{,}048$ | 加 Teacher 前向 |
| Search-R1 | 8 | 8 | 8192 | $524{,}288$ | 多轮，实际远低 |
| ReTool | 8 | 8 | 8192 | $524{,}288$ | 多轮，实际远低 |

Search-R1 的最坏情况是 64 条轨迹 × 8192 token = 52 万 token；如果每条平均 2000 token，就是 12.8 万。**最坏和平均差 4 倍**，预算要按最坏准备，成本要按平均估算。

搜索调用：

$$
8\times8\times4=256
$$

次最坏；平均 2 次就是 128 次。Wikipedia 并发 3，单次 1 秒，约 43 秒；DeepSeek 并发 16，约 8 秒。

### 8.5 为什么 RL 的样本效率低

| 维度 | SFT | RL |
| --- | --- | --- |
| 数据复用 | 3 epoch 常见 | 通常 1 次更新/rollout |
| 每 token 成本 | 前向+反向 | rollout + 环境 + 前向+反向 |
| 额外模型 | 无 | 参考/Value/Teacher |
| 奖励 | 现成标签 | 判题器/搜索/代码 |
| 失败成本 | 低 | 高（退化组、超时） |

一个粗略的倍数：SFT 一步是“前向+反向”；GRPO 一步是“采样 $G$ 条 + 前向+反向”，大约是 $G$ 倍；多轮 Agentic RL 再加环境等待和多次 prefill，可能是 10–50 倍。**这就是为什么 Chapter 8 的四个 demo 都强调“最小试跑”和预算控制。**

---

## 9. 正文勘误表（20 条）

| 编号 | 位置 | 原文/代码 | 问题 | 修正 | 影响 |
| --- | --- | --- | --- | --- | --- |
| E1 | 8.1.1 | “最直观的策略梯度形式”只写了轨迹级 $A(\tau)\nabla\log\pi_\theta(\tau)$ | LLM 是 token 级 MDP，完整形式是 $\sum_t A_t\nabla\log\pi_\theta(a_t\mid s_t)$ | 轨迹级是 $A_t=A(\tau)$ 的特例 | 读者可能以为只能做轨迹级 advantage |
| E2 | 8.1.2 | “问题本身的难度被组内基线抵消” | 均值被减掉了，但梯度尺度仍随 $p$ 变；std 归一化还会放大极端 $p$ | 说“baseline 抵消了共同项”，不要说“难度完全消失” | 不同难度配比的实验不可直接比 |
| E3 | 8.1.2 | 正文说经典 GRPO 用均值+标准差，代码默认只用均值 | 文本与代码不一致；默认 loss 还是 `importance_sampling`，没有 clip 和 KL | 明确“demo 是简化 GRPO” | 不能把 demo 结果当成论文 GRPO 复现 |
| E4 | 8.1.3 | `extract_boxed` 用 `\\boxed\{([^}]+)\}` | 嵌套括号如 `\boxed{\frac{1}{2}}` 会截断；`1/2` 与 `0.5` 不相等 | 用括号深度解析 + `math_verify` | 假阴性，奖励噪声 |
| E5 | 8.1.3 | `normalize_answer` 只去逗号和句点 | 不处理 `$`、`\dfrac`、Unicode 负号、单位、分数/小数 | 统一数值解析，或明确只支持整数 | 同一答案被判错 |
| E6 | 8.1.3 | 规则奖励“简单、便宜、可重复” | 没有提“多个 `\boxed{}` 时取最后一个”的套利 | 要求恰好一个，或取第一个 | 模型可以多写候选对冲 |
| E7 | 8.1.4 | $J_{\mathrm{IS}}=\mathbb E[\rho_{i,t}A_i]$ 称为“最直接的 importance sampling” | 序列级精确 ratio 是各 token ratio 的乘积；逐 token ratio 配轨迹 advantage 是 surrogate | 说明 on-policy、单步更新时近似成立 | 多轮更新或策略移动大时有偏 |
| E8 | 8.1.5 | prompt 区间 `target_tokens`、`logprobs`、`advantages` 用 0 占位 | 0 是合法 token id；mask 依赖 advantage 恰好为 0 | 用显式 loss mask 或 `-100` 更稳 | 加辅助 loss/KL/熵时 prompt 会被训练 |
| E9 | 8.1.5 | 同步版“提交前向反向与优化后显式等待” | 代码先提交 `optim_step`，再等 `forward_backward`；正确性依赖服务端队列顺序 | 若 API 不保证顺序，先等 fwd/bwd 再 optim | 可能用旧梯度更新 |
| E10 | 8.2.2 | $d_t=\log\pi_{\theta_{\mathrm{old}}}-\log\pi_T$ | 没有说明“每条 rollout 只更新一次”；多轮更新时 $d_t$ 过期 | 明确 one-step 假设；多轮要 ratio 修正 | 多 epoch OPD 有偏 |
| E11 | 8.2.2 | $A_t=-\beta d_t$ | 符号依赖 loss 是“上升 $A_t$”；若框架是“最小化 $-A_t$”，容易双重取负 | 用 2-token 例子验证符号 | 更新方向反了，KL 上升 |
| E12 | 8.2.3 | “Teacher 和 Student 共享可兼容的 tokenizer” | “兼容”太弱；token 级对齐要求同一字符串的 id 完全一致 | 用一批文本 + 特殊 token 验证；必要时做对齐映射 | 概率比较的是不同字符串 |
| E13 | 8.2.4 | OPD 的 `group_size` | 读者容易以为它像 GRPO 一样提供 baseline | 它只增加状态覆盖，不做组内中心化 | 误以为 group 越大方差越低 |
| E14 | 8.3.3 | “第一轮共享完全相同的 prompt” | 只有 tokenizer/chat template 确定性时成立；`num_samples` 也不是所有采样器都支持 | 校验首轮 prompt id 完全相同 | 组比较失效 |
| E15 | 8.3.5 | 搜索调用和最终回答共享轨迹级 advantage | 信用分配太粗：正确可能是运气，错误可能罚了好查询 | 过程奖励、turn 级 advantage、反事实 baseline | 高方差、虚假工具策略 |
| E16 | 8.3.5 | observation 的 old logprob 和 advantage 设为 0 | old logprob=0 不等于 mask；ratio 仍会算成 $\exp(\log\pi_\theta-0)$ | 用显式 mask；至少确保 advantage 精确为 0 | 换 loss 后可能暗中训练 observation |
| E17 | 8.3.6 | 按轨迹数占比 $n_k/N$ 缩放 micro-batch loss | 只有框架按样本平均时成立；按 token 平均时应按 loss token 数占比 | 核对 PyTRIO 的 reduction | 长短轨迹权重错 |
| E18 | 8.4.4 | “低于 0.8 或高于 1.28 时 PPO 会限制对应更新” | 哪一侧生效取决于 $A$ 的符号，不是两边都限制 | 正 advantage 限制上侧，负 advantage 限制下侧 | 调试 clip 时预期错误 |
| E19 | 8.4.8 | “Pass@N：至少一条候选答对的比例” | 这是经验 pass@N，不是无偏 pass@k；$N=k$ 时退化 | 明确 $N$ 与 $k$；报告 pass@1 和 pass@k | 与论文数字不可直接比 |
| E20 | 8.4.8 | “固定 30 道 AIME 2025” | 30 题太少；$p=0.5$ 时 95% CI 约 $\pm0.18$ | 扩题集或用配对检验、报告 CI | 10 个点的差异可能是噪声 |

补充三条“不是错，但要知道”：

| 编号 | 位置 | 说法 | 边界 |
| --- | --- | --- | --- |
| N1 | 8.1.6 | “四个示例预算控制在 200 元以内” | 是量级估计，取决于 API 单价、重试、搜索次数、Teacher 大小 |
| N2 | 8.3.2 | Wikipedia 后端“返回证据” | `exintro=1` 只取导语，`exchars=1200` 再截断；多跳问题可能证据不足 |
| N3 | 8.4.2 | “每次代码调用不保留状态” | 这是设计选择，不是安全隔离；模型必须每次重新定义变量 |

---

## 10. 十二条常见误解

| # | 误解 | 为什么不对 | 正确说法 |
| --- | --- | --- | --- |
| 1 | GRPO 是一种新的 loss | GRPO 只定义 advantage 怎么来 | loss 仍是 IS 或 PPO；GRPO 是 advantage estimator |
| 2 | GRPO 不需要 reference model | 论文的 GRPO 目标有 KL；demo 省了 | 省 KL 是简化，不是定义 |
| 3 | 组内全错就没关系 | 有格式惩罚时，错误答案可能拿到正 advantage | 相对优势会奖励“较不坏”的错误 |
| 4 | std 归一化总是更好 | 它放大低方差组，引入难度偏置 | 均值中心化更稳；std 是加权选择 |
| 5 | GRPO 的 advantage 是逐 token 的 | 正文的 GRPO 是轨迹级，复制给每个 token | 逐 token 的是 OPD / PPO+GAE |
| 6 | observation mask 是可选的 | 不加就会训练模型预测环境文本 | 它是算法正确性的一部分 |
| 7 | old logprob 可以更新后重算 | 更新后旧策略已经不存在 | 必须用采样时返回的 logprob |
| 8 | PPO clip 两边都裁 | 只有与 advantage 同向的一侧生效 | 正 advantage 裁上侧，负 advantage 裁下侧 |
| 9 | OPD 就是普通蒸馏 | 普通蒸馏用固定状态；OPD 用 Student 自己走的状态 | 关键在 on-policy 状态分布 |
| 10 | forward KL 和 reverse KL 可以互换 | 一个 mass-covering，一个 mode-seeking | 失败模式完全不同 |
| 11 | Teacher 越大越好 | 能力差距、tokenizer、风格都可能不兼容 | 要选“在 Student 轨迹上可学”的 Teacher |
| 12 | 只靠结果奖励就能学会工具调用 | 合法调用率太低时，组内全错，没有信号 | 需要 cold start 或 few-shot 引导 |

再加三条工程误解：

| # | 误解 | 正确说法 |
| --- | --- | --- |
| 13 | “本地 subprocess 就是沙箱” | 它只限制资源，不隔离文件、网络、环境变量 |
| 14 | “Pass@N 就是 pass@k” | 经验值 vs 无偏估计；$N=k$ 时退化 |
| 15 | “30 道题能区分模型” | 置信区间太宽；要扩题或配对检验 |

---

## 11. 速查表

| 量 | 公式 / 做法 | 本章数值 |
| --- | --- | --- |
| 轨迹概率 | $\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t})$ | — |
| 策略梯度 | $\mathbb E[\sum_t A_t\nabla\log\pi_\theta(a_t\mid s_t)]$ | — |
| 概率比 | $\rho_t=\exp(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}})$ | 理想值 1 |
| PPO 目标 | $\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)$ | $\epsilon=0.2$ |
| ReTool clip | $[0.8,1.28]$ | DAPO clip-higher |
| GRPO 均值中心化 | $A_i=r_i-\bar r$ | 代码默认 |
| GRPO std 归一化 | $A_i=(r_i-\bar r)/(\operatorname{std}+\varepsilon)$ | 论文常用 |
| 二值正确 advantage | $\sqrt{(1-p)/p}$ | $p=0.1$ 时 3.0 |
| 二值错误 advantage | $-\sqrt{p/(1-p)}$ | $p=0.1$ 时 $-0.333$ |
| 退化概率 | $p^G+(1-p)^G$ | $p=0.25,G=4$ 时 0.320 |
| 有效组数 | $B(1-p^G-(1-p)^G)$ | $B=4,p=0.25,G=4$ 时 2.72 |
| 组基线尺度 | $(1-1/G)\nabla J$ | $G=4$ 时 0.75 |
| 合法工具率 | $1-(1-q)^G$ | $q=0.05,G=8$ 时 0.337 |
| reverse KL | $\mathbb E_{\pi_\theta}[\log\pi_\theta-\log\pi_T]$ | 三 token 例 0.3961 |
| forward KL | $\mathbb E_{\pi_T}[\log\pi_T-\log\pi_\theta]$ | 三 token 例 0.3653 |
| OPD advantage | $A_t=-\beta(\log\pi_{\theta_{\mathrm{old}}}-\log\pi_T)$ | $\beta=1.0$ |
| 每 token KV cache | $2L n_{kv}d_{\text{head}}\times2$ bytes | 128 KiB |
| 8192 token KV | $128\text{ KiB}\times8192$ | 1 GiB |
| 64 条并发 KV | $64\times1\text{ GiB}$ | 64 GiB |
| 4B bf16 权重 | $2N$ | 8 GB |
| 4B 全参状态 | $16N$ | 64 GB |
| 4B LoRA 参数 | $7Lr(2d)$ | 36.7 M |
| 4B LoRA 状态 | 约 | 0.66 GB |
| GRPO 每步 token | $4\times4\times1024$ | 16,384 |
| OPD 每步 token | $2\times2\times512$ | 2,048 |
| Search/ReTool 最坏 token | $8\times8\times8192$ | 524,288 |
| 30 题 95% CI | $\pm1.96\sqrt{p(1-p)/30}$ | $p=0.5$ 时 $\pm0.179$ |

---

## 12. 练习（10 道，带答案）

### 练习 1：GRPO 的两种 advantage

奖励 $[1,0,0,1]$，分别算均值中心化和总体标准差归一化。

**答案：**

均值 $0.5$，总体标准差 $0.5$。

| 样本 | 均值中心化 | 标准差归一化 |
| --- | --- | --- |
| 1 | $0.5$ | $1$ |
| 2 | $-0.5$ | $-1$ |
| 3 | $-0.5$ | $-1$ |
| 4 | $0.5$ | $1$ |

如果标准差用样本标准差（分母 $G-1$），则是 $0.577$，归一化后为 $[0.866,-0.866,-0.866,0.866]$。

### 练习 2：退化组与有效组

$p=0.25$，$G=8$，$B=8$。算退化概率和期望有效组数。

**答案：**

$$
P_{\text{deg}}=0.25^8+0.75^8=0.0000153+0.100113=0.100128.
$$

有效组：

$$
8\times(1-0.100128)=7.199\approx7.2.
$$

约 $10\%$ 的组浪费。

### 练习 3：PPO clip

$\epsilon=0.2$，$A=+1$ 和 $A=-1$，$\rho=0.7$ 与 $\rho=1.3$。分别算目标值，判断梯度是否流动。

**答案：**

$A=+1$：

- $\rho=0.7$：$\min(0.7,0.8)=0.7$，梯度流动；
- $\rho=1.3$：$\min(1.3,1.2)=1.2$，梯度为 0。

$A=-1$：

- $\rho=0.7$：$\min(-0.7,-0.8)=-0.8$，梯度为 0；
- $\rho=1.3$：$\min(-1.3,-1.2)=-1.3$，梯度流动。

### 练习 4：forward KL 与 reverse KL

$\pi_\theta=(0.6,0.3,0.1)$，$\pi_T=(0.2,0.5,0.3)$。算两个 KL，并解释差异。

**答案：**

Reverse KL：

$$
0.6\log3+0.3\log0.6+0.1\log\frac13=0.3961.
$$

Forward KL：

$$
0.2\log\frac13+0.5\log\frac53+0.3\log3=0.3653.
$$

Reverse KL 更重罚“Student 过度自信但 Teacher 不认同”的 token；Forward KL 更重罚“Teacher 认为重要但 Student 没覆盖”的 token。

### 练习 5：9-token 的 mask

`full=[p1,p2,a1,a2,o1,o2,a3,f1,f2]`，写右移后的 input、target、old_logprob、advantage。

**答案：**

```text
input       = [p1, p2, a1, a2, o1, o2, a3, f1]
target      = [p2, a1, a2, o1, o2, a3, f1, f2]
old_logprob = [0, l_a1, l_a2, 0, 0, l_a3, l_f1, l_f2]
advantage   = [0, A, A, 0, 0, A, A, A]
```

只有 target 为 assistant/最终答案的位置带非零 advantage；observation 仍然在上下文里。

### 练习 6：Search-R1 的预算

默认 `max_assistant_turns=6`、`max_assistant_tokens=1024`、`max_search_calls=4`、`max_tool_response_tokens=1024`、`max_trajectory_tokens=8192`。单轮和 observation 都用满时，总 token 是多少？全局上限会怎样？

**答案：**

$$
6\times1024+4\times1024=10240>8192.
$$

全局上限先触发。实际生成长度会被 `min(1024, 8192-len(prompt))` 缩小，observation 也会被 `fit_tool_content` 截断；所以“6 轮 4 搜”是上界，不是保证。

### 练习 7：cold start 的必要性

$q=0.05$，$G=8$。算至少一条合法工具调用的概率；如果 $q=0.3$ 呢？

**答案：**

$$
1-(1-0.05)^8=1-0.6634=0.3366,
$$

$$
1-(1-0.3)^8=1-0.0576=0.9424.
$$

$q=0.05$ 时约三分之二的组没有合法调用，RL 几乎没有信号；$q=0.3$ 时 94% 的组有信号。这就是 cold start 的作用。

### 练习 8：30 道 AIME 的置信区间

$p=0.6$，$n=30$。算 95% 置信区间；能否声称比 $p=0.5$ 好？

**答案：**

$$
\operatorname{SE}=\sqrt{0.6\times0.4/30}=0.0894,
$$

$$
1.96\times0.0894=0.175.
$$

区间约 $[0.425,0.775]$。$0.5$ 在区间内，不能仅凭 30 道题声称显著更好；需要扩题或配对检验。

### 练习 9：显存估算

4B 模型，bf16，全参 GRPO 与 LoRA GRPO（$r=32$，7 个线性层，$d=2560$，$L=32$）。估算策略状态和总显存（不含激活/KV）。

**答案：**

全参：

$$
2N=8\text{ GB},\qquad 16N=64\text{ GB}.
$$

GRPO 还要参考模型 $2N=8$ GB：

$$
64+8=72\text{ GB}.
$$

LoRA 参数量：

$$
7\times32\times32\times2\times2560=36.7\text{ M}.
$$

LoRA 状态：

$$
2\times36.7\text{ M}=73\text{ MB},\qquad
16\times36.7\text{ M}=587\text{ MB}.
$$

总：

$$
8+0.66+8=16.7\text{ GB}.
$$

不含激活和 KV；长上下文时 KV 可能占几十 GB。

### 练习 10：设计一个 reward

任务：模型调用计算器求复合利率。列出三个 reward hacking 入口和缓解。

**答案示例：**

| 入口 | 缓解 |
| --- | --- |
| 模型直接抄题面里的数字，不调用工具 | 要求必须有一次工具调用，或检查调用日志 |
| 计算器返回错误但答案碰巧对 | 用多组随机参数，检查过程 |
| 模型把答案藏在代码注释/打印里绕过格式 | 严格格式检查 + 答案解析 |
| 模型调用计算器但传错参数，靠猜 | 过程奖励或参数校验 |
| 模型反复调用直到碰对 | 限制调用次数，或对调用次数加小惩罚 |

---

## 13. 参考

1. Shao, Z. et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. <https://arxiv.org/abs/2402.03300>
2. Schulman, J. et al. Proximal Policy Optimization Algorithms. 2017. <https://arxiv.org/abs/1707.06347>
3. Agarwal, R. et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. 2023. <https://arxiv.org/abs/2306.13649>
4. Jin, B. et al. Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning. 2025. <https://arxiv.org/abs/2503.09516>
5. Feng, J. et al. ReTool: Reinforcement Learning for Strategic Tool Use in LLMs. 2025. <https://arxiv.org/abs/2504.11536>
6. Yu, Q. et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. 2025. <https://arxiv.org/abs/2503.14476>
7. Liu, Z. et al. Understanding R1-Zero-Like Training: A Critical Perspective. 2025. <https://arxiv.org/abs/2503.20783>
8. PyTRIO. Loss Function Guide. <https://docs.pytrio.com/docs/guide/loss_fn>
9. PyTRIO. Search-R1 Example. <https://docs.pytrio.com/docs/example/search-r1>
10. Agentic-RL Lab. <https://github.com/KMnO4-zx/agentic-rl-lab>

---

> **如果只记三句话：**
>
> 1. **GRPO 省的是 Value Model，不是 loss；它的本质是“组内均值 baseline + PPO 风格策略梯度”。**
> 2. **多轮 Agentic RL 的核心不是工具，而是 mask：只有模型生成的 token 才有 advantage，observation 只进上下文、不进 loss。**
> 3. **on-policy 的 old logprob 和 sampler 刷新是算法正确性的一部分；clip 只是保险，不是修复。**




