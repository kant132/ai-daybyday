# 第 11 章：量化与 DeepSpeed，显存账与工程取舍

> **对应 base-llm**：`docs/chapter13/01_quantization.md`（581 行）、`02_deepspeed.md`（384 行）
>
> **对应 Happy-LLM**：`第六章 补充资料` §7（显存四本账、ZeRO、LoRA/QLoRA 显存）
>
> **一句话**：量化省的是**显存带宽**，DeepSpeed 省的是**显存容量**。前者决定“跑得快不快、单卡放不放得下”，后者决定“多卡能不能训”。两者共享同一本账：**每参数多少字节**。

---

## 1. 概念：两个问题，两套手段

| 问题 | 手段 | 优化对象 | 典型收益 | 代价 |
| --- | --- | --- | --- | --- |
| 推理慢 / 单卡放不下 | 量化（GPTQ/AWQ/BNB/FP8） | 权重与激活位宽 | 显存 2–4 倍，解码 2–5 倍 | 精度损失、校准成本 |
| 训练放不下 | DeepSpeed ZeRO | 优化器状态、梯度、参数 | 每卡显存降 4–60 倍 | 通信、工程复杂度 |
| 长序列训练 OOM | 激活重计算、序列并行 | 激活 | 数倍 | 重算时间 |

**最常见的方向错误**：拿量化去解决“训练放不下”。量化主要服务推理；QLoRA 是例外（把基座量化后用于训练），但省的是基座权重，不是优化器状态。

---

## 2. 机制一：量化的第一性原理

### 2.1 一本最简的显存账

$$M_{\text{权重}}\approx N\times b,$$

$N$ 是参数量，$b$ 是每参数字节数。

| 精度 | 每参数字节 | 7B 权重 | 70B 权重 |
| --- | --- | --- | --- |
| FP32 | 4 | 28 GB | 280 GB |
| FP16/BF16 | 2 | 14 GB | 140 GB |
| INT8 | 1 | 7 GB | 70 GB |
| INT4 | 0.5 | 3.5 GB | 35 GB |

**但 0.5 是理论值。** 4-bit 量化要存分组缩放因子：

$$b_{\text{eff}}=0.5+\frac{2+2}{g},$$

$g$ 是 group size（常见 128），分子是 fp16 的 scale 和 zero。$g=128$ 时：

$$b_{\text{eff}}=0.5+0.03125=0.531,$$

7B 实际约 **3.72 GB**，比 3.5 GB 高约 6%。只存 scale 的对称量化约 0.516，即 3.61 GB。

> **结论**：正文说“INT4 约 3.5 GB”是理论下界；工程估算用 **0.53–0.56 B/param**，70B 约 37–39 GB。

### 2.2 量化为什么省带宽

自回归解码每生成一个 token，都要把**全部权重读一遍**。这是 memory-bound，不是 compute-bound。

**手算**：7B、FP16、A100 80G（HBM 约 2 TB/s）：

$$t_{\text{读权重}}=\frac{14\ \text{GB}}{2000\ \text{GB/s}}=7\ \text{ms}.$$

单请求理论约 $1/0.007\approx143$ token/s。换成 INT4（3.5 GB）：

$$t=\frac{3.5}{2000}=1.75\ \text{ms}\quad\Longrightarrow\quad\approx570\ \text{token/s}.$$

**这就是“量化能加速 3–5 倍”的来源**：不是算得更快，是搬得更少。实际会被 kernel 效率、KV cache、batch 摊薄，通常拿到 2–3 倍。

**反过来**：prefill 是 compute-bound，量化收益小；batch 很大时权重读取被摊薄，瓶颈转到 KV cache 和算力，量化收益也会下降。

### 2.3 三种粒度

| 粒度 | 做法 | 精度 | 开销 | 何时用 |
| --- | --- | --- | --- | --- |
| per-tensor | 整个张量一组 scale | 最差 | 最小 | 不推荐 |
| per-channel | 每个输出通道一组 | 中 | 小 | INT8 常用 |
| per-group | 每 $g$ 个权重一组 | 最好 | $4/g$ 字节 | INT4 默认，$g=128$ |

**group size 的取舍**：$g$ 小 → 精度好、元数据多、kernel 慢；$g$ 大 → 省元数据、精度差。128 是经验甜点。

### 2.4 对称与非对称

- **对称**：$q=\mathrm{round}(w/s)$，只有 scale，零点固定为 0；
- **非对称**：$q=\mathrm{round}(w/s)+z$，多一个 zero point。

权重通常近似零均值，对称够用；激活（尤其 ReLU 后）分布偏斜，非对称更好。**W4A16 里权重用对称、group=128 是主流。**

### 2.5 离群值：量化真正的敌人

LLM 激活里有少量**极大值**（可达均值的几十倍）。按统一 scale 量化，这些值会把动态范围拉爆，其它值全被压成 0。

| 现象 | 后果 | 对策 |
| --- | --- | --- |
| 激活离群 | per-tensor INT8 掉点严重 | per-channel、LLM.int8 混合精度 |
| 权重通道显著 | 量化后个别通道误差大 | AWQ 保护 1% 显著通道 |
| 层间敏感度不同 | 统一位宽浪费 | 混合精度、敏感层保留 8-bit |

正文引用：6.7B 模型里离群值约占 0.1%，阈值约 6.0；AWQ 保留约 1% 显著权重，PPL 从 43.2 降到 13.0。**这些数字说明“保护少数通道”比“整体调参”更有效。**

---

## 3. 机制二：四条技术路线

### 3.1 GPTQ：逐层二阶误差补偿

**目标**：量化后的输出尽量接近原输出，而不是权重尽量接近。

$$\min_{\hat W}\ \lVert WX-\hat WX\rVert_2^2.$$

逐列量化，每量化一列，就用 Hessian 逆把误差“补偿”到还没量化的列上：

$$\delta_F=-\frac{w_q-Q(w_q)}{[H_F^{-1}]_{qq}}\,(H_F^{-1})_{:,q},$$

$H_F=2XX^\top$ 是校准集上的 Hessian。

| 项 | 含义 |
| --- | --- |
| $w_q-Q(w_q)$ | 当前列的量化误差 |
| $[H_F^{-1}]_{qq}$ | 该列对输出误差的敏感度 |
| $(H_F^{-1})_{:,q}$ | 误差应分摊到哪些列 |

**工程要点**：需要校准集（正文 128 条、`max_seq_length=2048`）；一次性逐层，几十分钟到几小时；对校准数据分布敏感；产出 checkpoint，部署要有对应 kernel。

### 3.2 AWQ：激活感知的权重保护

**观察**：权重的重要性不由权重本身决定，而由**它对应的激活有多大**决定。给每个通道乘一个缩放 $s$，量化后再除回去：

$$\hat W=Q\big(W\cdot\mathrm{diag}(s)\big)\cdot\mathrm{diag}(s)^{-1}.$$

缩放不改变数学等价性，但改变量化误差分布：把大激活通道“放大”后量化，相对误差更小。$s$ 通过网格搜索：

$$s=s_X^{\alpha},\qquad \alpha^{*}=\arg\min_{\alpha}\ \lVert Q(Ws)\,s^{-1}X-WX\rVert.$$

| 对比 | GPTQ | AWQ |
| --- | --- | --- |
| 依据 | 二阶误差（Hessian） | 激活幅度 |
| 是否需要反向传播 | 否 | 否 |
| 校准成本 | 中 | 低 |
| 对离群值 | 间接 | 直接保护 |
| 典型场景 | 通用 | 部署默认、vLLM 支持好 |

### 3.3 BNB：训练侧的 NF4

QLoRA 用的不是 GPTQ，而是 bitsandbytes 的 **NF4**：按正态分位数设计量化点，使每个区间承载相同概率质量。

| 技术 | 作用 |
| --- | --- |
| NF4 | 4-bit 权重，正态分位量化 |
| 双量化 | scale 再量化一次，平均再省约 0.37 bit |
| 分页优化器 | 显存峰值时把优化器状态换到 CPU |

**注意**：NF4 是为**权重**设计的，激活仍是 BF16。它适合 LoRA 训练，不是通用推理量化方案。

### 3.4 FP8：2026 年的现实选项

| 方案 | 位宽 | 硬件 | 精度 | 场景 |
| --- | --- | --- | --- | --- |
| W4A16 | 4/16 | 通用 | 中 | 单卡部署、显存紧 |
| W8A8 FP8 | 8/8 | H100/H200/4090 | 高 | 数据中心默认 |
| W8A8 INT8 | 8/8 | 通用 | 高 | 老卡 |
| W4A8 | 4/8 | 需 kernel | 中 | 兼顾带宽与算力 |

**FP8 的两个格式**：E4M3（范围小、精度高，权重/激活常用）、E5M2（范围大、精度低，梯度常用）。

**为什么正文没写 FP8**：它的三条路线（GPTQ/AWQ/BNB）是 2023–2024 的答案；2025 之后 `llm-compressor` 的主线已经是 FP8，vLLM 对 compressed-tensors 的 FP8 支持也最完整。**学的时候要知道这张图不完整。**

### 3.5 一张选型表

| 你的约束 | 选 | 理由 |
| --- | --- | --- |
| 单卡 24G 跑 7B | AWQ/GPTQ W4A16 | 显存减半，vLLM 支持好 |
| 要训练 | QLoRA（NF4） | 只量化基座，梯度仍高精度 |
| H100 集群、要吞吐 | FP8 W8A8 | 原生算力，精度损失小 |
| 边缘设备、CPU | GGUF Q4_K_M | llama.cpp 生态 |
| 极致压缩 | AWQ + g64 | 精度优先，接受慢 |

---

## 4. 落地：llm-compressor 做 W4A16

### 4.1 四步骨架

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
)
oneshot(
    model=model,
    dataset=calib_dataset,
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=128,
)
model.save_pretrained("qwen2.5-1.5b-w4a16")
tokenizer.save_pretrained("qwen2.5-1.5b-w4a16")
```

| 参数 | 正文取值 | 作用 |
| --- | --- | --- |
| `targets` | `"Linear"` | 量化所有线性层 |
| `scheme` | `W4A16` | 权重 4-bit、激活 16-bit |
| `ignore` | `lm_head` | 输出层不量化，保 logits 精度 |
| `max_seq_length` | 2048 | 校准序列长度 |
| `num_calibration_samples` | 128 | 校准样本数 |

产出的 config 里能看到 `group_size: 128`、`num_bits: 4`。

### 4.2 三个必须知道的坑

**坑 1：校准集决定上限。** 用通用语料校准，代码/数学任务可能掉点；用业务数据校准，通用能力可能掉。校准集要覆盖真实输入分布。

**坑 2：`lm_head` 不量化是有原因的。** 它直接决定 logits，量化误差会被 softmax 放大；而且它参数量小，省不了多少。

**坑 3：量化后不要用裸 `transformers.generate` 测吞吐。** 4-bit 权重在 transformers 里没有高效 kernel，`CompressedLinear` 往往比 FP16 还慢。正确路径是 vLLM：

```bash
vllm serve ./qwen2.5-1.5b-w4a16 \
  --quantization compressed-tensors \
  --dtype bfloat16 \
  --max-model-len 4096
```

正文用 `from_pretrained` + `generate` 验证“能不能跑”，这只能证明**数值正确**，不能证明**性能收益**。

### 4.3 验证清单

| 检查 | 怎么做 | 通过标准 |
| --- | --- | --- |
| 数值 | 同一 prompt 对比 FP16 与量化输出 | 语义一致，不是逐字一致 |
| PPL | 留出集算困惑度 | 涨幅 < 5% |
| 任务 | 跑你的 30 题小评测 | 掉点 < 2 |
| 显存 | `nvidia-smi` | 接近 0.53 B/param |
| 吞吐 | vLLM benchmark | 明显高于 FP16 |

---

## 5. 机制三：DeepSpeed 把 16 字节拆开

### 5.1 那本 16 字节的账

| 项 | 字节 | 说明 |
| --- | --- | --- |
| 权重（bf16） | 2 | 前向用 |
| 梯度（bf16） | 2 | 反向用 |
| fp32 主权重 | 4 | 更新用 |
| Adam $m$ | 4 | 一阶动量 |
| Adam $v$ | 4 | 二阶动量 |
| 合计 | **16** | 还没算激活 |

7B：

$$7\times10^9\times16\ \text{B}=112\ \text{GB}.$$

单卡 80G 放不下，必须切分。

### 5.2 ZeRO 三阶段在分什么

设数据并行度为 $D$：

| 阶段 | 每卡显存 | 7B、$D=64$ | 通信量 |
| --- | --- | --- | --- |
| 基线 DP | $2+2+12=16$ | 112 GB | — |
| ZeRO-1 | $2+2+\dfrac{12}{D}$ | 29.3 GB | $2\Psi$ |
| ZeRO-2 | $2+\dfrac{2+12}{D}$ | 15.5 GB | $2\Psi$ |
| ZeRO-3 | $\dfrac{16}{D}$ | 1.75 GB | $3\Psi$ |

$\Psi$ 是参数量。**ZeRO-3 的通信量是 1.5 倍**，这是“省显存换带宽”的代价。

**手算 ZeRO-2、7B、8 卡**：

$$2+\frac{14}{8}=3.75\ \text{B/param}\quad\Longrightarrow\quad7\times10^9\times3.75=26.25\ \text{GB}.$$

8 张 40G 卡可以训 7B 全参；单卡 80G 反而不够。

### 5.3 三个阶段怎么选

| 场景 | 选 | 理由 |
| --- | --- | --- |
| 单卡能放下 | 不用 | ZeRO 只增加通信 |
| 多卡、模型 < 10B | ZeRO-2 | 省优化器与梯度，通信低 |
| 模型远大于单卡 | ZeRO-3 | 参数也切 |
| 卡少、内存大 | Offload | 用 CPU 内存换显存 |
| 超大规模 | ZeRO-3 + offload + NVMe | Infinity |

### 5.4 Offload 的账

把优化器状态放到 CPU，PCIe 上每步要搬：

$$2M+2M=4M,$$

$M$ 是优化器状态大小。7B 的 $M\approx84$ GB，每步搬 336 GB；PCIe 4.0 x16 约 25 GB/s，**光传输就 13 秒**。所以 offload 是“能训”而不是“训得快”。

### 5.5 正文缺的那份配置

```json
{
  "bf16": {"enabled": true},
  "train_batch_size": "auto",
  "gradient_accumulation_steps": "auto",
  "zero_optimization": {
    "stage": 2,
    "allgather_bucket_size": 500000000,
    "reduce_bucket_size": 500000000,
    "overlap_comm": true,
    "contiguous_gradients": true
  }
}
```

```bash
deepspeed --num_gpus=8 train.py --deepspeed ds_config.json
```

用 Hugging Face Trainer 时，`train_batch_size: "auto"` 需要配合 `accelerate`；否则写死具体数字。

### 5.6 一个被忽略的瓶颈：激活

正文只提了一句激活显存。实际长序列训练里，**激活经常比权重更先爆**：

$$M_{\text{激活}}\propto B\times T\times L\times d.$$

$T$ 翻倍，激活翻倍；$B$ 翻倍，再翻倍。对策：

| 手段 | 省多少 | 代价 |
| --- | --- | --- |
| 梯度检查点 | 激活降到 $\sqrt{L}$ 量级 | 重算，慢 20–30% |
| 序列并行 | 按 $T$ 切 | 通信 |
| FlashAttention | 不存 $T\times T$ 矩阵 | 需要合适硬件 |

**排查 OOM 的顺序**：先降 batch，再降序列，再开检查点，最后才上 ZeRO-3。

### 5.7 2026 年的现实：FSDP2

DeepSpeed 不是唯一答案。PyTorch 原生 **FSDP2**（`fully_shard`）已经是多数团队的首选：

| 维度 | DeepSpeed ZeRO | FSDP2 |
| --- | --- | --- |
| 维护方 | Microsoft | PyTorch 官方 |
| 配置 | JSON | Python API |
| 生态 | HF Trainer 集成好 | 原生、torch.compile 友好 |
| 适用 | 成熟流水线 | 新项目 |

**建议**：新项目先看 FSDP2；已有 DeepSpeed 流水线不必迁移。

---

## 6. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| 显存四本账、16 字节逐项推导 | `第六章 补充资料` §7 |
| ZeRO-1/2/3 公式与 7B 实算 | `第六章 补充资料` §7 |
| 量化原理、GPTQ/AWQ/BNB/FP8 | base-llm ch13-01（本章 §2–§4） |
| DeepSpeed 配置与 offload | base-llm ch13-02（本章 §5） |
| QLoRA 的三件套 | 本目录第 9 章 §2.7 |

---

## 7. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C11-1 | ch13 L54 | INT4 约 0.5 B/param，7B 3.5 GB | 忽略 scale/zero | 用 0.53–0.56，7B 约 3.7 GB |
| C11-2 | ch13 L289 | 链接指向 `base-nlp` | 仓库名不对 | 指向 `base-llm` |
| C11-3 | ch13 L418 | 用 `transformers.generate` 验证 | 无高效 kernel，测不出收益 | 用 vLLM + compressed-tensors |
| C11-4 | ch13 L299 | 称“vLLM 友好” | 没给部署命令 | 补 `vllm serve --quantization compressed-tensors` |
| C11-5 | ch13 全章 | 只讲 GPTQ/AWQ/BNB | 缺 FP8 | 数据中心场景优先 FP8 |
| C11-6 | ch13 L131–249 | PPL 表 | 无来源，INT3/INT4 口径混用 | 引用时标明模型、位宽、校准集 |
| C11-7 | ch13 notebook | 标题写 7B，`base_model_id` 是 1.5B | 复现困惑 | 统一成 1.5B |
| C11-8 | ch13 notebook | `device` 变量定义后未用 | 死代码 | 删掉或真正传给 `oneshot` |
| C11-9 | ch13 L126 | “ZeRO-2 省 8–16 倍” | 与自身公式矛盾，DP=64 时约 7.3 倍 | 改成“最高约 8 倍” |
| C11-10 | ch13 L116 | “优化器状态占 75%” | 只在 16 B 分解下成立 | 补前提 |
| C11-11 | ch13 全章 | 无 `ds_config.json`、无启动命令 | 无法落地 | 用本章 §5.5 |
| C11-12 | ch13 L280 | ZeRO-Infinity 的 32T 数字 | 2021 年硬件设定 | 标注年份与硬件 |
| C11-13 | ch13 L74 | 激活只一句带过 | 长序列的真实瓶颈 | 补本章 §5.6 |

---

## 8. 练习

**1. 7B 模型 INT4、group=128，权重占多少？**

$7\times10^9\times0.531\approx3.72$ GB。

**2. 为什么量化能加速解码，却几乎不加速 prefill？**

解码是 memory-bound，瓶颈在读权重；prefill 是 compute-bound，瓶颈在算矩阵乘。

**3. GPTQ 和 AWQ 的核心区别？**

GPTQ 用二阶误差补偿逐列量化；AWQ 用激活幅度找显著通道并做缩放保护。

**4. QLoRA 为什么能训练？**

只把冻结的基座量化成 NF4，LoRA 参数和梯度仍是 BF16，优化器状态只针对少量 adapter。

**5. 7B、8 卡、ZeRO-2，每卡权重+梯度+优化器多少？**

$3.75\times7\approx26.3$ GB，还没算激活。

**6. ZeRO-3 为什么通信量是 1.5 倍？**

前向、反向各要 all-gather 一次参数，反向还要 reduce-scatter 梯度，合计约 $3\Psi$，而 ZeRO-1/2 约 $2\Psi$。

**7. 什么情况下不该用 DeepSpeed？**

单卡能放下、或模型小到 LoRA 就能解决；此时 ZeRO 只增加通信和调试成本。

**8. 量化后 PPL 涨了 8%，怎么办？**

先换校准集（贴近业务），再试 group=64、保护敏感层，最后才考虑换方案。

**9. 为什么 `lm_head` 通常不量化？**

它直接决定 logits，误差会被 softmax 放大；参数量小，省不了多少。

**10. 排查 OOM 的正确顺序？**

降 batch → 降序列 → 梯度检查点 → ZeRO-3/offload。

---

## 9. 四视角补遗：数学、工程、代码、历史

> 这一章的所有结论都能落回两个数：**每参数几字节**、**每 token 读多少字节**。

### 9.1 数学：两条下界

**权重显存**（$b_{\text{eff}}$ 以 bit 计）：

$$M=\frac{N\times b_{\text{eff}}}{8},\qquad b_{\text{eff}}=4+\frac{4}{g}\ \text{(W4A16)}.$$

$g=128$ 时 $b_{\text{eff}}=4.031$ bit $=0.504$ 字节，7B 约 **3.53 GB**；加上分组 zero 等元数据，工程估算用 0.53–0.56 B/param。

**解码带宽下界**：

$$t_{\text{token}}\ge\frac{M}{\text{BW}}.$$

**手算**：7B、INT4、3.5 GB，HBM 2 TB/s：

$$t=\frac{3.5}{2000}\approx1.75\ \text{ms}\quad\Longrightarrow\quad\le570\ \text{token/s}.$$

**这就是“量化加速”的物理来源**：它减少的是搬运量，不是运算量。

**ZeRO 的分项**：设数据并行度 $D$，

$$M_{\text{ZeRO-2}}=2+\frac{14}{D}\ \text{B/param}.$$

7B、$D=8$：$3.75\times7\approx26.3$ GB/卡。

### 9.2 工程：省显存和提吞吐是两件事

| 目标 | 手段 | 不要用 |
| --- | --- | --- |
| 单卡放得下 | AWQ/GPTQ W4A16 | GPTQ 去解决训练 OOM |
| 训练放得下 | ZeRO / FSDP | 量化基座去省优化器 |
| 吞吐更高 | FP8 + 批处理 | 只降位宽不看 kernel |
| 长序列 | 检查点 + 序列并行 | 只加卡 |

**校准集决定上限**：通用语料校准，代码/数学会掉；业务语料校准，通用会掉。**没有免费的统一校准集。**

### 9.3 代码：三条命令

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

oneshot(model=model, dataset=calib, recipe=GPTQModifier(
    targets="Linear", scheme="W4A16", ignore=["lm_head"]),
    max_seq_length=2048, num_calibration_samples=128)
```

```bash
vllm serve ./qwen-w4a16 --quantization compressed-tensors --dtype bfloat16
```

```bash
deepspeed --num_gpus=8 train.py --deepspeed ds_config.json
```

**验证顺序**：数值（同 prompt 语义一致）→ PPL（涨幅 <5%）→ 任务（掉点 <2）→ 显存（接近 0.53 B/param）→ 吞吐（vLLM benchmark）。

### 9.4 历史：十年两条线

| 年份 | 工作 | 线 |
| --- | --- | --- |
| 2015 | Han 等 | 剪枝 + 量化 + 霍夫曼编码 |
| 2019 | ZeRO | 切优化器状态 |
| 2020 | ZeRO-Offload | 借 CPU 内存 |
| 2022 | GPTQ | 二阶误差补偿 |
| 2022 | SmoothQuant | 激活离群值前移 |
| 2023 | AWQ | 激活感知的权重保护 |
| 2023 | FP8 格式 | H100 原生支持 |
| 2024 | FSDP2 | PyTorch 原生分片 |

**读法**：量化线解决“推理放不下/跑不快”，并行线解决“训练放不下”。两条线在 QLoRA 处交叉，但目标不同——**QLoRA 是训练技术，不是部署技术**。

---

## 10. 速查表

| 量 | 公式/取值 | 备注 |
| --- | --- | --- |
| 权重显存 | $N\times b$ | b 是每参数字节 |
| INT4 有效字节 | $0.5+4/g$ | g=128 → 0.531 |
| 解码下限 | $Nb/\text{带宽}$ | 7B FP16 约 7 ms/token |
| GPTQ 目标 | $\lVert WX-\hat WX\rVert^2$ | 输出误差 |
| AWQ 缩放 | $Q(Ws)s^{-1}$ | 保护大激活通道 |
| NF4 | 正态分位 4-bit | QLoRA 基座 |
| 训练字节 | $2+2+12=16$ | bf16 + Adam |
| ZeRO-1 | $2+2+12/D$ | 只切优化器 |
| ZeRO-2 | $2+14/D$ | 再切梯度 |
| ZeRO-3 | $16/D$ | 参数也切，通信 $3\Psi$ |
| 激活 | $\propto BTLd$ | 长序列先爆 |

---

## 11. 参考

1. Frantar, E. et al. GPTQ. 2022. <https://arxiv.org/abs/2210.17323>
2. Lin, J. et al. AWQ. 2023. <https://arxiv.org/abs/2306.00978>
3. Dettmers, T. et al. QLoRA. 2023. <https://arxiv.org/abs/2305.14314>
4. Rajbhandari, S. et al. ZeRO. 2019. <https://arxiv.org/abs/1910.02054>
5. Ren, Y. et al. ZeRO-Offload. 2021. <https://arxiv.org/abs/2101.06840>
6. llm-compressor：<https://github.com/vllm-project/llm-compressor>
