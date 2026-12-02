# Happy-LLM 第 1–8 章补充资料

这里是 Happy-LLM 教程第一至八章的学习笔记，**独立存放**，不写入 `D:\code\happy-llm` 仓库，也不属于 `sec_audit` 的审计产物。

> 如果你是工作多年的本科生、时间碎片化，先读 [`第 1–8 章串行学习路线`](./第%201–8%20章串行学习路线：给工作多年的本科生.md)，它给出依赖顺序、取舍和八周计划；本目录的其余文件是按章展开的细节。
>
> 如果你做 Agent、不想把 PyTorch 学成框架作者，读 [`PyTorch 代码学习`](./PyTorch%20代码学习：从张量到能改训练脚本（Agent%20工程师版）.md)，配合 [`pytorch-lab/`](./pytorch-lab/README.md) 的三个 notebook，15 小时到“能读能改”。

## 文件

| 文件 | 对应正文 | 内容 |
| --- | --- | --- |
| `第一章 公式慢讲：把数学补回来再推一遍.md` | 第一章（前置） | 最小数学工具箱（求和、对数、导数、点积、条件概率、熵），再把第一章每个公式逐个拆开推导，配数字例子、常见卡点、一页纸公式卡、15 道带答案练习 |
| `第一章 补充资料：NLP 数学基础与文本表示.md` | 第一章 | 三种研究范式与历史、概率/信息论/线代/优化预备、N-gram/平滑/困惑度、TF-IDF/BM25/SVD、Word2Vec/负采样/PMI/GloVe/ELMo、BPE/WordPiece/Unigram/SentencePiece、HMM/MEMM/CRF、预处理管线、评价指标与 LLM benchmark |
| `第二章 前置：RNN 与 LSTM 慢讲.md` | 第二章（前置） | 序列建模为什么需要 RNN、RNN 前向与 BPTT 完整推导、梯度消失/爆炸的范数证明与数字对比、LSTM 四个门与细胞状态梯度、GRU、双向/深层 RNN、Seq2Seq/teacher forcing/束搜索、Bahdanau 注意力动机、12 道带答案练习、13 条关键结论速查表 |
| `第二章 补充资料：自注意力机制慢讲.md` | 第二章 | 自注意力到底解决什么问题（词袋/RNN/CNN 三条旧路线的病）、五条硬需求、从加权平均到 softmax 的逐步推导、为什么点积/softmax/$\sqrt{d_k}$/QKV、符号总表与形状追踪、一个可手算的三词完整例子（含 softmax 逐行计算与置换实验）、多头、八大问题与解法、哲学边界（软检索、表示即上下文、学习拓扑、权重不是解释、凸包与 FFN）、10 条误解、速查表、8 道练习 |
| `第二章 补充资料：Transformer 数学推导与工程细节.md` | 第二章 | 注意力完整推导、缩放点积方差证明、softmax Jacobian、置换等变、多头等价性、因果/padding mask、正弦编码旋转证明、RoPE/ALiBi、FFN/GLU、LayerNorm 梯度、RMSNorm、Pre/Post-LN、残差梯度、参数量/FLOPs、训练/解码/KV cache、高效注意力、代码对照与 bug 清单 |
| `第二章 补充资料：encode 与 decode 深入理解.md` | 第二章 | 先分清四层 encode/decode（tokenizer / Encoder-Decoder / teacher forcing / prefill-decode）；tokenizer 的归一化、预切分、BPE/WordPiece/Unigram/SentencePiece/字节级 BPE 与 decode 可逆性；Encoder 双向表示、Decoder 三子层与 cross-attention、mask 对比、KV cache、三种架构、Happy-LLM 代码逐条 bug 与修正版、12 条误区、速查表、8 道练习 |
| `第三章 补充资料：预训练范式的三条路线.md` | 第三章 | ELMo 的双向 LM 与层加权、为什么它不是 Transformer；结构→可见性→目标的匹配判据；BERT 的继承/删减、堆叠与参数解剖、MLM 15% 与 80/10/10、NSP 为何被删、四种微调头、BERT 系变体；GPT 的 CLM（链式法则、与 N-gram 同源、teacher forcing、causal mask、解码策略、手算例子、CLM/MLM 对照）、三代模型与 Scaling Law 三问（$C\approx6ND$ 推导与 GPT-3 验算、Kaplan 的 1.7 倍为何不是定律、Chinchilla 的 20 倍为何被误读、LLaMA 的 inference-aware over-training）、LLaMA 的工程替换；T5 的 text-to-text、span corruption（含完整例子）、为什么必须两边都有；三条路线总表、演化与现状、正文与论文的 6 处差异、12 条误解、速查表、8 道练习；**§1.6 预训练为什么有效：一个哲学视角**（第三人称五个说明：归纳/本体/语义/认识/压缩；第一人称现象学：意向性、视域、生活世界与沉淀、解释学循环与前见、上手与断链、身体、主体间性、四个"不"；概念-机制-边界总表、三个反方与"同构非同一"辩护、使用须知、三句话总结） |
| `第四章 补充资料：LLM 的定义、能力与三阶段训练.md` | 第四章 | LLM 的三种定义与七维 PLM 对照；涌现的定义、度量与“指标假象”争议；ICL/指令遵循/CoT 的机制与边界；多语言/长文本/多模态/幻觉四类特点；三阶段训练的目标函数、成本与顺序约束；**Pretrain** 的 CLM 术语卡（三字母、手算例子、与 MLM/Seq2Seq 对照）、规模表、显存四本账、16 字节逐项推导、DP/TP/PP/3D、ZeRO-1/2/3 公式与 7B 实算、激活重计算、offload、通信量、数据配比与清洗、训练稳定性；**SFT** 的模板、loss mask 推导、指令数据来源（人工/Self-Instruct/合成/日志）、覆盖范围的八个维度与覆盖矩阵、多轮对话三种构造与因果注意力证明、数据配比、灾难性遗忘；**RLHF** 的 Bradley-Terry 与 RM 损失、PPO 正确目标与正文公式勘误、KL 散度的定义与手算、forward/reverse 方向、四模型分工与数据流、初始化与显存账、一次 PPO 步的手算、**DPO 完整推导（含 Z(x) 抵消）**、一条可执行的对齐流水线（SFT 七步 / RM 六步 / PPO 六步 / DPO 五步 / 安全五步、超参、框架、评估与十条检查）、RLHF/DPO 对照、其他对齐方法（含 GRPO/RLVR）；对齐税与 PPO-ptx；23 条正文勘误、14 条误解、速查表、10 道练习 |
| `第五章 补充资料：从零搭建 LLaMA2 与预训练 215M.md` | 第五章 | 215M 参数量的逐组件手算（$3d^2+3dh+2d$ 与 82.59M/215M 两套配置的辨析）、FLOPs 与 $T^{*}=1.5d$ 判据、显存四本账复核；**结构**六处替换（RMSNorm 与 LN 手算对比、RoPE 的旋转推导与 32 组频率表、交错/前后半两种排布、GQA 的 KV cache 账与“省的是带宽不是算力”、SwiGLU 的 $8d/3$ 由来、残差缩放初始化、Pre/Post-Norm 梯度路径）；一次前向的完整形状表；生成的温度手算、无 KV cache 的 $O(T^2)$ 代价、左 padding 与 RoPE 位置错位；**Tokenizer** 的 BPE 六次合并手算、ByteLevel 为何永不 OOV、chat_template、两个 `False` 的真实含义、pad=eos 的坑；**数据**的 offset 索引、X/Y 错位、按字符切块的三个缺陷、packing、SFT marker 扫描与 EOS 必须算 loss；**训练**的 warmup=0、梯度累积归一化、autocast dtype bug、MFU 反推 5.9%；复现路线、loss→困惑度对照、14 条勘误、10 条误解、速查表、8 道带答案练习 |
| `第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学.md` | 第六章 | 先逐句判断“Pretrain 与 SFT 的核心差异”这句话，给出五个差异轴与“联合 vs 条件”的数学表述；**loss mask** 的三种视角、mask 前后 loss 手算（1.092 → 0.579）、有效学习率放大 $T/T_r$；把 Qwen chat template 拆到 token 级（20 token 对照表、`-3`/`-2` 魔数的长度恒等式、多轮/截断/padding）；正文 SFT 代码 18 条勘误（`IGNORE=pad_id`、padding 进 loss、只读 1 万条、`block_size` 失效、`CUDA_VISIBLE_DEVICES` 未 export、`torch_dtype` 死参数、`IterableWrapper` 关 shuffle、base/instruct 的 EOS 不一致、`AutoModel` 无 lm_head 等）；预训练 packing 的三种方案与 EOS 边界；Trainer 的训练循环、四种 collator、梯度累积归一化陷阱、梯度检查点账；**1.544B 参数逐项手算 + 全参/ZeRO-2/LoRA/QLoRA 显存账**；LoRA 的本征维度（仿射子空间形式、$d_{90}=200$、90% 是相对性能）与本征秩辨析、秩的三视角与 $2\times2$ 手算、SVD 截断与 Eckart–Young、秩-1=一个线性神经元（$r=8$ 即 8 个神经元）、单样本梯度是秩-1、合并后权重仍满秩、参数化 vs 正则化、$\alpha/r$、GQA 下的参数量偏差、论文 Table 5/6 的 q/v 与 r=1、正文 9 处不准确、QLoRA 三件套；SFT 步数/warmup 病态配置（200/237=84.4%）、padding 浪费 85.4%、复现清单、12 条误解、速查表、8 道带答案练习 |
| `第七章 补充资料：评测、RAG 与 Agent 的工程学.md` | 第七章 | 把“用模型”拆成评测、RAG、Agent 三件事。**评测**的四层（能力/任务/系统/业务）、数据集地图（MMLU/GSM8K/MATH/GPQA/C-Eval 等）、pass@k 无偏估计与手算、Elo/Bradley-Terry、30 题置信区间与 Wilson 区间、数据污染的六种检测、榜单七坑、TTFT/TPOT/成本；**RAG** 的流水线与四条路线对比、切分块数与重叠算术（$L=10k,c=600,o=150$ → 22 块）、余弦手算、混合检索 RRF、ANN、cross-encoder 重排、nDCG 手算、上下文预算、分层评测（Recall@k/faithfulness）、八种失败模式、生产化五件事、Tiny-RAG 代码十处问题；**Agent** 的四能力与四类型、function calling 状态机、ReAct、Tiny-Agent 逐行（`SYSREM_PROMPT` 拼写、`eval` 注入、`tool_calls` 未保存、只处理一轮、无异常/超时）、工具设计八原则、安全边界八风险、trace 与评测指标；三者统一视角、12 条误解、速查表、练习 |
| `第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学.md` | 第八章 | 把四个小节还原成一条数据流：rollout → 反馈 → token 级 advantage → 带概率比的策略梯度 → 刷新采样器。**GRPO** 的组内均值/std 两种 advantage、二值奖励闭式与退化组概率表、组基线 $(1-1/G)$ 尺度、长度偏置与 Dr. GRPO；**OPD** 的 forward/reverse KL 手算（0.3961 vs 0.3653）、mode-seeking 的来源、逐 token advantage 推导与 2-token 梯度手算、Teacher 对齐五项检查；**Search-R1** 的多轮状态机、预算不等式的冲突（$6\times1024+4\times1024>8192$）、observation mask 的 9-token 表、token 连续性三条不变量、EOS 的 overlap 处理、micro-batch 按 $n_k/N$ 加权的成立条件；**ReTool** 的 cold start 概率、interpreter feedback mask、DAPO clip-higher（$[0.8,1.28]$）哪侧生效、沙箱安全边界；4B 的 LoRA/全参显存账、KV cache 128 KiB/token、四个模块的 token 预算；§2.7 逐句精读 PPO 的 Value Model（GAE 手算、$\lambda$ 与偏差/方差、4B 成本）、§3.8 逐句精读策略梯度公式与 GRPO；20 条勘误、15 条误解、速查表、10 道带答案练习 |
| `第 1–8 章串行学习路线：给工作多年的本科生.md` | 全书（总纲） | 三个原则（先直觉后公式、先能跑后较真、先判断后实现）、全局依赖图、两条阅读顺序（造模型 / 用模型）、八章“带走三件事 + 必须读 + 可跳过 + 工程动作 + 自测”、八周计划、10 小时面试冲刺、数学补丁清单、工程补丁清单、跨章 20 题、七条路线错误 |
| `PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）.md` | 工具（跨章） | 先正面回答“做 Agent 要不要学 PyTorch”：四层能力模型（应用编排 / 模型接入 / 训练 / 系统）与投入产出表；Windows 上 uv/conda/venv 三种安装、Jupyter 内核注册、八个安装坑；**张量**的 shape/dtype/device、LLM 形状语义、broadcasting 四例、gather 取 logprob；**autograd** 计算图、链式法则手算、`no_grad`/`inference_mode`/`detach` 区别、梯度累加；**`nn.Module`** 参数量手算、`train/eval`、`state_dict`；**数据** padding/`-100`/`collate_fn`/Windows `num_workers`；**训练循环** 20 行骨架、过拟合单 batch、loss 曲线诊断、warmup+cosine、AMP、checkpoint；显存四本账与 OOM 排查；手写 attention 并与 `scaled_dot_product_attention` 对拍；五个断言 + 报错速查；与 Agent 的七个连接点（logprob、采样、读源码）；20 小时计划、10 道练习、速查表、10 条误解 |
| `pytorch-lab/`（目录） | 工具（配套实验） | 三个免联网、免 GPU 的 notebook：`01_tensor_autograd`、`02_nn_module_train_loop`（字符级 LM，先过拟合单 batch）、`03_attention`（与官方实现对拍）；`env_check.py` 环境自检；`requirements.txt`；安装与排错说明 |
| `base-llm/`（目录） | Base LLM 教程 | 16 份逐章笔记 + 一张课程地图：从 NLP 概述、文本表示、RNN、Transformer、BERT/GPT/T5，到分类、NER、PEFT/LoRA、RLHF/DPO、量化/DeepSpeed、部署、CI、安全、多模态；每份含概念、机制、落地、四视角补遗（数学/工程/代码/历史）、勘误与练习 |
| [`../hello-agents/`](../hello-agents/README.md)（目录） | Hello-Agents 教程 | 16 份逐章工程笔记 + 课程地图 + 实践指南：从 Agent 定义、ReAct/Reflection，到自建 HelloAgents 框架、记忆/RAG、上下文工程、MCP/A2A/ANP、Agentic RL、评估，再到三个综合项目与毕业设计 |

## Base LLM 补充（16 份，逐章）

[Base LLM](https://github.com/datawhalechina/base-llm) 是 Datawhale 的《从 NLP 到 LLM 的算法全栈教程》。它和 Happy-LLM 约 40% 重叠、60% 互补：重叠的是 NLP → Transformer → BERT/GPT 这条理论主线，互补的是工程落地（分类/NER、微调、量化、部署、CI）与前沿（MoE、多模态、安全）。理论看 Happy-LLM，工程看 Base LLM。

> 文件名前缀是本目录的阅读序号，括号里是 base-llm 的目录编号。base-llm 不是连续编号：只有 ch1–8、ch11–16、ch19–20，没有 ch9/10/17/18。

| 文件 | base-llm | 核心增量 |
| --- | --- | --- |
| [`base-llm/README.md`](../base-llm/README.md) | 全课程 | 两套教程对照、16 章选读表、三条路径、Base LLM 自身 8 条全局勘误 |
| [`01 NLP 概述与环境准备`](../base-llm/01%20NLP%20概述与环境准备.md) | ch1 | 四层次与四时代、任务地图、uv/conda 对比、六个环境坑 |
| [`02 文本表示与词向量`](../base-llm/02%20文本表示与词向量.md) | ch2 | 四级表示、分词与子词、TF-IDF 手算、CBOW/Skip-gram 推导、Gensim 参数 |
| [`03 循环神经网络`](../base-llm/03%20循环神经网络.md) | ch3 | RNN 参数量、BPTT 连乘、梯度消失数值表、LSTM 加法路径、pack |
| [`04 注意力机制与 Transformer`](../base-llm/04%20注意力机制与%20Transformer.md) | ch4 | 信息瓶颈、$\sqrt{d_k}$ 方差、多头、三种 mask、全 pad NaN、KV cache 账 |
| [`05 预训练模型与 Hugging Face`](../base-llm/05%20预训练模型与%20Hugging%20Face.md) | ch5 | BERT/GPT/T5 判据、MLM 80/10/10、span corruption、HF 四件套、chat template |
| [`06 大模型架构：LLaMA2、MoE、解码与 ICL`](../base-llm/06%20大模型架构：LLaMA2、MoE、解码与%20ICL.md) | ch6 | LLaMA2 参数账、MoE 容量与 aux loss、解码手算、CoT/ToT 成本 |
| [`07 文本分类：词袋、LSTM 与 BERT`](../base-llm/07%20文本分类：词袋、LSTM%20与%20BERT.md) | ch7 | 三条基线取舍、mask 池化、长文本块数、BERT chunk 缺 `[CLS]` |
| [`08 命名实体识别：标注、模型与评估`](../base-llm/08%20命名实体识别：标注、模型与评估.md) | ch8 | BMES/BIO、嵌套实体 14%、BiGRU、实体级 P/R/F1 手算 |
| [`09 参数高效微调：PEFT 与 LoRA`](../base-llm/09%20参数高效微调：PEFT%20与%20LoRA.md) | ch11 | 16 字节账、LoRA 参数量、$\alpha/r$、target_modules 陷阱、NF4/双量化 |
| [`10 对齐：RLHF、DPO 与 LLaMA-Factory`](../base-llm/10%20对齐：RLHF、DPO%20与%20LLaMA-Factory.md) | ch12 | RLHF 四模型、DPO 推导与手算、likelihood displacement、可复现 yaml |
| [`11 量化与 DeepSpeed：显存账与工程取舍`](../base-llm/11%20量化与%20DeepSpeed：显存账与工程取舍.md) | ch13 | INT4 有效字节、GPTQ/AWQ/NF4/FP8、ZeRO 三阶段、offload、激活瓶颈 |
| [`12 模型部署：FastAPI、云服务器与 Docker`](../base-llm/12%20模型部署：FastAPI、云服务器与%20Docker.md) | ch14 | 事件循环阻塞、HTTPException 被吞、并发账、SSE、镜像层缓存、systemd |
| [`13 CI-CD：Git 与 Jenkins`](../base-llm/13%20CI-CD：Git%20与%20Jenkins.md) | ch15 | Git 最小流程、流水线顺序、凭据、回滚、构建与运行分离 |
| [`14 大模型安全：威胁建模与护栏`](../base-llm/14%20大模型安全：威胁建模与护栏.md) | ch16 | 指令与数据同通道、OWASP 十项、权限矩阵、token 预算、ASR/FPR |
| [`15 多模态基础：ViT 与 CLIP`](../base-llm/15%20多模态基础：ViT%20与%20CLIP.md) | ch19 | patch 数与平方代价、InfoNCE、温度手算、大 batch、零样本模板 |
| [`16 多模态生成：BLIP-2、LLaVA 与 Omni`](../base-llm/16%20多模态生成：BLIP-2、LLaVA%20与%20Omni.md) | ch20 | Q-Former 32 token、LLaVA 576 token 与 KV cache、Chameleon/Omni、门控陷阱 |

## Hello-Agents 补充（16 份，逐章）

[Hello-Agents](https://github.com/datawhalechina/hello-agents) 是 Datawhale 的《从零开始构建智能体》，16 章、五部分。它和 Happy-LLM、Base LLM 不抢地盘：这里讲模型怎么训，Base LLM 讲 NLP 任务怎么落地，Hello-Agents 讲模型外面那层 Agent 系统怎么搭。

- 课程地图与逐章索引：[`../hello-agents/README.md`](../hello-agents/README.md)
- 环境、密钥与五条最小可跑闭环：[`实践指南`](<../hello-agents/实践指南：环境、密钥与最小可跑闭环.md>)
- 重点章：第 4 章（三种范式）、第 7 章（自建框架）、第 8 章（记忆与 RAG）、第 9 章（上下文工程）、第 12 章（评估）

## 阅读顺序

> 时间紧：先读 [`第 1–8 章串行学习路线`](./第%201–8%20章串行学习路线：给工作多年的本科生.md)，它给出依赖顺序、取舍和八周计划；下面的图是“全读版”。

```text
第一章 公式慢讲（补数学 + 逐公式推导）
        │  读完 §0–§5 有了工具
        ▼
第一章 补充资料（背景 + 模型谱系 + 工程细节）
        │  读完 N-gram / 词向量 / HMM/CRF
        ▼
第二章前置：RNN 与 LSTM 慢讲（循环网络背景 + BPTT + 门控）
        │  读完 RNN/LSTM/Seq2Seq
        ▼
第二章 补充：自注意力机制慢讲（问题 → 需求 → 公式 → 手算 → 哲学）
        │  手算过一遍，再去看严谨推导
        ▼
第二章 补充资料（把向量、矩阵、softmax、链式法则用到注意力上）
        │  理解完结构，最后拆概念
        ▼
第二章 补充资料：encode 与 decode（四个同名概念 + tokenizer 细节 + 代码逐条对照）
        │  结构清楚了，进入预训练时代
        ▼
第三章 补充资料：预训练范式的三条路线（ELMo → BERT / GPT / T5）
        │  模型有了，进入“怎么训一个 LLM”
        ▼
第四章 补充资料：LLM 的定义、能力与三阶段训练（Pretrain → SFT → RLHF）
        │  知道怎么训了，自己写一遍
        ▼
第五章 补充资料：从零搭建 LLaMA2 与预训练 215M（结构 → tokenizer → 数据 → 训练）
        │  手写一遍，知道每个 shape 了
        ▼
第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学（框架 → mask → 显存 → PEFT）
        │  训练工程齐了，先学“怎么用模型”
        ▼
第七章 补充资料：评测、RAG 与 Agent 的工程学（量好坏 → 接知识 → 调工具）
        │  会用之后，再学“怎么让模型自己学”
        ▼
第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学（组基线 → 蒸馏 → 多轮工具 → mask）
```

- **工作多年、时间碎片化**：先读「第 1–8 章串行学习路线」§1–§3，按八周计划挑章；每章只看“带走三件事”，再决定要不要深入。
- **数学生疏**：先读公式慢讲 §0–§5，再读 §6，最后才看另外几份。
- **只想补背景**：直接读第一章补充资料 §1–§2。
- **没学过 RNN/LSTM**：先读「第二章前置」§1–§8，再看第二章补充资料。
- **看不懂注意力公式**：先读「自注意力慢讲」§1–§3，跟着 §3 手算一遍，再回来看严谨推导。
- **要推 Transformer**：先确保看得懂点积、矩阵形状、softmax 和链式法则（慢讲版 §2–§3、§6.10），再读第二章补充资料 §2。
- **被 encode/decode 绕晕**：直接读「encode 与 decode」§0 那张总表，再按需跳到 §1–§2（tokenizer）或 §3–§5（Encoder-Decoder）。
- **读第三章觉得跳**：先读「预训练三条路线」§2 的判据，再看 §3–§5 三个模型，最后读 §6 总表。
- **想搞清 1.7 倍 / 20 倍 / 3.5T 这几个数字**：读「预训练三条路线」§4.5 的三问框架——先算 $6ND$，再看 Kaplan 与 Chinchilla 怎么分算力，最后看 LLaMA 为什么故意不按最优来。
- **读第四章觉得跳**：先读「LLM 与三阶段训练」§2.1 那张“三阶段各给什么”的表，再按需进入 §3（分布式与数据）、§4（SFT 的 mask）、§5（RLHF 与 DPO）。
- **读第六章觉得跳**：先读「训练工程学」§1.2 的“联合 vs 条件”两行公式，再看 §3.4 的 20 token 对照表，最后看 §7 的显存账；如果只想改代码，直接跳到 §4 的 E1–E9。
- **读第七章想直接上手**：评测看 §1.3（pass@k、CI）、§1.5（污染）、§1.6（榜单七坑）；RAG 看 §2.3–§2.9（流水线、切分、检索、失败模式）；Agent 看 §3.3–§3.7（状态机、代码坑、工具设计、安全）。
- **想搞懂"秩""本征维度"到底在说什么**：读「训练工程学」§8.1.1（本征维度 = 一个仿射 $d$ 维子空间）与 §8.3（秩的三视角、SVD 截断、秩-1 矩阵 = 一个线性神经元、单样本梯度秩-1）。
- **想动手复现一个小模型**：先读「从零搭建 LLaMA2」§1 把 215M 的账算对，再按 §2 逐模块对代码，最后看 §7 的七个坑和 §8 的四条命令。
- **读第八章觉得跳**：先读「GRPO、OPD 与 Agentic RL」§0 的四个模块总表，再看 §3.2 的四种奖励手算与 §5.4 的 observation mask，最后读 §9 勘误表；如果只想知道“demo 和论文差在哪”，直接跳到 §9 的 E3、E7、E8、E16、E17。
- **想从哲学上想清楚"预训练为什么有效"**：先读「预训练三条路线」§1.6.1（归纳/本体/语义/认识/压缩五个说明），再读 §1.6.2（现象学：视域、生活世界、解释学循环），最后用 §1.6.3 的总表自查每个类比对应的失效条件。

## 怎么预览

两种方式都支持公式：

**1. Obsidian**（推荐，`D:\ai-daybyday` 本身是 vault）

直接用 Obsidian 打开 `D:\ai-daybyday`，在左侧文件树里点开 `happy-llm-notes/` 即可。Obsidian 原生支持 KaTeX。

**2. docsify**（本目录自带 `index.html`）

```powershell
npx -y docsify-cli serve "D:\ai-daybyday\happy-llm-notes" --port 3000
```

然后打开 <http://localhost:3000>。侧边栏由 `_sidebar.md` 提供。

> 公式慢讲里保留了 `P(\text{猫}\mid\text{我 喜欢})` 这类短中文词。KaTeX 没有中文字形，浏览器会用系统字体回退显示；如果你的 docsify 把 KaTeX 设成 `strict: "error"`，需要改成 `false`。

## 可选：并入 Happy-LLM 仓库

如果以后想把它们放到原仓库章节旁边，手动复制即可（复制不会改内容）：

```powershell
$src = "D:\ai-daybyday\happy-llm-notes"
$dst = "D:\code\happy-llm\docs"

Copy-Item "$src\第一章 公式慢讲：把数学补回来再推一遍.md" "$dst\chapter1\" -Force
Copy-Item "$src\第一章 补充资料：NLP 数学基础与文本表示.md" "$dst\chapter1\" -Force
Copy-Item "$src\第二章 前置：RNN 与 LSTM 慢讲.md" "$dst\chapter2\" -Force
Copy-Item "$src\第二章 补充资料：自注意力机制慢讲.md" "$dst\chapter2\" -Force
Copy-Item "$src\第二章 补充资料：Transformer 数学推导与工程细节.md" "$dst\chapter2\" -Force
Copy-Item "$src\第二章 补充资料：encode 与 decode 深入理解.md" "$dst\chapter2\" -Force
Copy-Item "$src\第三章 补充资料：预训练范式的三条路线.md" "$dst\chapter3\" -Force
Copy-Item "$src\第四章 补充资料：LLM 的定义、能力与三阶段训练.md" "$dst\chapter4\" -Force
Copy-Item "$src\第五章 补充资料：从零搭建 LLaMA2 与预训练 215M.md" "$dst\chapter5\" -Force
Copy-Item "$src\第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学.md" "$dst\chapter6\" -Force
Copy-Item "$src\第七章 补充资料：评测、RAG 与 Agent 的工程学.md" "$dst\chapter7\" -Force
Copy-Item "$src\第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学.md" "$dst\chapter8\" -Force
Copy-Item "$src\PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）.md" "$dst\" -Force
New-Item -ItemType Directory -Force "$dst\pytorch-lab" | Out-Null
Copy-Item "$src\pytorch-lab\*" "$dst\pytorch-lab\" -Recurse -Force
```

并在 `docs/_sidebar.md` 里加：

```markdown
  - [第一章 NLP 基础概念](./chapter1/第一章%20NLP基础概念.md)
    - [第一章 公式慢讲](./chapter1/第一章%20公式慢讲：把数学补回来再推一遍.md)
    - [第一章 补充资料](./chapter1/第一章%20补充资料：NLP%20数学基础与文本表示.md)
  - [第二章 Transformer 架构](./chapter2/第二章%20Transformer架构.md)
    - [第二章前置：RNN 与 LSTM](./chapter2/第二章%20前置：RNN%20与%20LSTM%20慢讲.md)
    - [第二章 补充：自注意力慢讲](./chapter2/第二章%20补充资料：自注意力机制慢讲.md)
    - [第二章 补充资料](./chapter2/第二章%20补充资料：Transformer%20数学推导与工程细节.md)
    - [第二章 补充：encode 与 decode](./chapter2/第二章%20补充资料：encode%20与%20decode%20深入理解.md)
  - [第三章 预训练语言模型](./chapter3/第三章%20预训练语言模型.md)
    - [第三章 补充：预训练三条路线](./chapter3/第三章%20补充资料：预训练范式的三条路线.md)
  - [第四章 大语言模型](./chapter4/第四章%20大语言模型.md)
    - [第四章 补充：LLM 与三阶段训练](./chapter4/第四章%20补充资料：LLM%20的定义、能力与三阶段训练.md)
  - [第五章 动手搭建大模型](./chapter5/第五章%20动手搭建大模型.md)
    - [第五章 补充：从零搭建 LLaMA2](./chapter5/第五章%20补充资料：从零搭建%20LLaMA2%20与预训练%20215M.md)
  - [第六章 大模型训练流程实践](./chapter6/第六章%20大模型训练流程实践.md)
    - [第六章 补充：Pretrain、SFT 与 LoRA](./chapter6/第六章%20补充资料：Pretrain、SFT%20与%20LoRA%20的训练工程学.md)
  - [第七章 大模型应用](./chapter7/第七章%20大模型应用.md)
    - [第七章 补充：评测、RAG 与 Agent](./chapter7/第七章%20补充资料：评测、RAG%20与%20Agent%20的工程学.md)
  - [第八章 大模型强化学习](./chapter8/第八章%20大模型强化学习.md)
    - [第八章 补充：GRPO、OPD 与 Agentic RL](./chapter8/第八章%20补充资料：GRPO、OPD%20与%20Agentic%20RL%20的训练工程学.md)
```

> 目前的默认选择是**不并入**：`D:\code\happy-llm` 保持和上游一致，上面这段只是备用方案。
> 上一轮并入的改动已撤销，`git status` 为干净状态。

## 说明

- 这十四份是**学习补充**，不是 Happy-LLM 官方正文；引用时请注明来源与日期。
- 推导以标准 NLP/Transformer 教材与论文为准；若与原仓库后续版本冲突，以原仓库正文和代码为准。
- 目录改名或拆分时，记得同步更新本 README、`_sidebar.md` 和慢讲版 §11 的互链。
