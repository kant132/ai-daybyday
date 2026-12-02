# ai-daybyday

Happy-LLM 教程第一至八章的学习笔记、数学补充资料，以及面向 Agent 工程师的 PyTorch 最小实践、Base LLM 与 Hello-Agents 两套教程的逐章工程笔记。正文以中文写成，公式用 KaTeX，适合在 Obsidian、docsify 或 GitHub 上阅读。

> 工作多年、时间碎片化？先读 [第 1–8 章串行学习路线](happy-llm-notes/第%201–8%20章串行学习路线：给工作多年的本科生.md)，它给出依赖顺序、取舍和八周计划。
>
> 主要做 Agent、不想把 PyTorch 学成框架作者？读 [PyTorch 代码学习](<happy-llm-notes/PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）.md>)，配合 [pytorch-lab](happy-llm-notes/pytorch-lab/README.md) 的三个 notebook。

## 笔记入口

- [笔记总览](happy-llm-notes/README.md)
- [第 1–8 章串行学习路线：给工作多年的本科生](<happy-llm-notes/第 1–8 章串行学习路线：给工作多年的本科生.md>)
- [第一章 公式慢讲：把数学补回来再推一遍](<happy-llm-notes/第一章 公式慢讲：把数学补回来再推一遍.md>)
- [第一章 补充资料：NLP 数学基础与文本表示](<happy-llm-notes/第一章 补充资料：NLP 数学基础与文本表示.md>)
- [第二章 前置：RNN 与 LSTM 慢讲](<happy-llm-notes/第二章 前置：RNN 与 LSTM 慢讲.md>)
- [第二章 补充资料：自注意力机制慢讲](<happy-llm-notes/第二章 补充资料：自注意力机制慢讲.md>)
- [第二章 补充资料：Transformer 数学推导与工程细节](<happy-llm-notes/第二章 补充资料：Transformer 数学推导与工程细节.md>)
- [第二章 补充资料：encode 与 decode 深入理解](<happy-llm-notes/第二章 补充资料：encode 与 decode 深入理解.md>)
- [第三章 补充资料：预训练范式的三条路线](<happy-llm-notes/第三章 补充资料：预训练范式的三条路线.md>)
- [第四章 补充资料：LLM 的定义、能力与三阶段训练](<happy-llm-notes/第四章 补充资料：LLM 的定义、能力与三阶段训练.md>)
- [第五章 补充资料：从零搭建 LLaMA2 与预训练 215M](<happy-llm-notes/第五章 补充资料：从零搭建 LLaMA2 与预训练 215M.md>)
- [第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学](<happy-llm-notes/第六章 补充资料：Pretrain、SFT 与 LoRA 的训练工程学.md>)
- [第七章 补充资料：评测、RAG 与 Agent 的工程学](<happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md>)
- [第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学](<happy-llm-notes/第八章 补充资料：GRPO、OPD 与 Agentic RL 的训练工程学.md>)
- [PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）](<happy-llm-notes/PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）.md>)
- [pytorch-lab：三个能跑的小实验](happy-llm-notes/pytorch-lab/README.md)
- [Base LLM 补充：课程地图与 16 份逐章工程笔记](base-llm/README.md)
- [Hello-Agents 补充：课程地图与 16 份逐章工程笔记](hello-agents/README.md)
- [Hello-Agents 实践指南：环境、密钥与最小可跑闭环](<hello-agents/实践指南：环境、密钥与最小可跑闭环.md>)

## 内容说明

| 文档 | 对应章节 | 重点 |
| --- | --- | --- |
| 第一章 公式慢讲 | 第一章（前置） | 最小数学工具箱、逐公式推导、常见卡点、公式卡、练习 |
| 第一章 补充资料 | 第一章 | NLP 背景、N-gram、TF-IDF/BM25、Word2Vec/GloVe、BPE、HMM/CRF、评价指标 |
| 第二章 前置：RNN 与 LSTM 慢讲 | 第二章（前置） | RNN 前向、BPTT、梯度消失/爆炸、LSTM/GRU、Seq2Seq、注意力动机 |
| 第二章 补充资料：自注意力慢讲 | 第二章 | 问题动机、五条需求、逐公式推导、三词手算例子、置换实验、多头、哲学边界、八大问题与解法 |
| 第二章 补充资料 | 第二章 | 注意力、位置编码、LayerNorm、残差、训练/解码、KV cache、代码对照 |
| 第二章 补充资料：encode 与 decode | 第二章 | 四层 encode/decode 辨析、tokenizer 流水线与子词算法、Encoder-Decoder 结构与 mask、KV cache、代码 bug 与修正 |
| 第三章 补充资料：预训练三条路线 | 第三章 | ELMo、BERT/MLM、GPT/CLM（链式法则、mask、解码、与 N-gram 同源）、Scaling Law 三问（6ND、Kaplan vs Chinchilla、inference-aware）、T5/span corruption、三条路线对照、演化与现状、正文勘误、练习；§1.6 从哲学看预训练为何有效（归纳/本体/语义/认识/压缩 + 现象学：视域、生活世界、解释学循环、身体） |
| 第四章 补充资料：LLM 与三阶段训练 | 第四章 | LLM 定义与能力、涌现争议、三阶段训练全景；Pretrain 的显存账与 ZeRO、数据工程与稳定性；SFT 的模板与 loss mask、多轮构造；RLHF 的 RM/PPO、DPO 完整推导、对齐税；23 条勘误、14 条误解、10 道练习 |
| 第五章 补充资料：从零搭建 LLaMA2 | 第五章 | 215M 参数账逐组件手算、FLOPs 与显存复核；RMSNorm/RoPE/SwiGLU/GQA 的推导与手算、一次前向形状表、温度与无 KV cache 的代价；BPE 合并手算、chat_template、两个 `False` 的含义；offset 索引与 X/Y 错位、按字符切块的缺陷、packing、SFT mask 与 EOS；warmup/梯度累积/autocast/MFU 七个坑；复现命令、loss→困惑度、14 条勘误、8 道练习 |
| 第六章 补充资料：Pretrain、SFT 与 LoRA | 第六章 | “核心差异”逐句判断与五个差异轴；联合 vs 条件的数学；loss mask 三视角、mask 前后 loss 手算、有效学习率放大；20 token 的 SFT 对照表与魔数长度恒等式；正文代码 18 条勘误（pad_id 当 ignore、padding 进 loss、只读 1 万条、`CUDA_VISIBLE_DEVICES` 未 export、base/instruct EOS 不一致等）；packing 三方案；Trainer/collator/梯度累积/检查点；1.544B 参数与 ZeRO-2/LoRA/QLoRA 显存账；LoRA 本征维度的仿射子空间形式、本征维度与本征秩辨析、秩的三视角与 SVD 截断、秩-1=一个线性神经元、单样本梯度秩-1、合并后仍满秩、参数化 vs 正则化、$\alpha/r$、GQA 参数量偏差、论文 q/v 与 r=1、QLoRA 三件套；SFT 237 步与 warmup 84.4%、padding 浪费 85.4%；12 条误解、速查表、8 道练习 |
| 第七章 补充资料：评测、RAG 与 Agent | 第七章 | 评测四层、数据集地图、pass@k 无偏估计与手算、Elo/BT、30 题 CI、数据污染六检、榜单七坑、TTFT/TPOT/成本；RAG 流水线、切分块数算术、余弦手算、混合检索 RRF、ANN、重排、nDCG、上下文预算、分层评测、八种失败模式、生产化五件事、Tiny-RAG 十处问题；Agent 四能力/四类型、function calling 状态机、ReAct、Tiny-Agent 逐行（`SYSREM_PROMPT`、`eval` 注入、`tool_calls`、单轮、无异常/超时）、工具设计八原则、安全八风险、trace 指标；三者统一视角、12 条误解、速查表、练习 |
| 第八章 补充资料：GRPO、OPD 与 Agentic RL | 第八章 | 四小节还原成一条数据流（rollout → 反馈 → token 级 advantage → 概率比更新 → 刷新采样器）；GRPO 的组内均值/std 两种 advantage、二值闭式与退化组概率、$(1-1/G)$ 尺度、长度偏置与 Dr. GRPO；OPD 的 forward/reverse KL 手算、mode-seeking、逐 token $A_t=-\beta d_t$ 推导与 2-token 梯度手算、Teacher 对齐五查；Search-R1 多轮状态机、预算冲突、observation mask 9-token 表、token 连续性、EOS overlap、micro-batch 加权条件；ReTool cold start、interpreter feedback mask、DAPO clip-higher、沙箱边界；4B LoRA/全参显存、KV cache 账、四个模块 token 预算；§2.7 PPO Value Model 精读、§3.8 策略梯度与 GRPO 精读；20 条勘误、15 条误解、速查表、10 道练习 |
| 第 1–8 章串行学习路线 | 全书（总纲） | 三个原则、全局依赖图、两条阅读顺序、八章“带走三件事 + 必须读 + 可跳过 + 工程动作 + 自测”、八周计划、10 小时冲刺、数学/工程补丁清单、跨章 20 题、七条路线错误 |
| PyTorch 代码学习 | 工具（跨章） | 先回答“做 Agent 要不要学 PyTorch”（四层能力模型 + 投入产出表）；Windows 三种安装与八个坑；张量 shape/dtype/device、broadcasting、gather 取 logprob；autograd 计算图与链式法则；`nn.Module` 与参数量；Dataset/padding/`-100`/collate；20 行训练循环、过拟合单 batch、loss 诊断、warmup、AMP、checkpoint；显存四本账与 OOM 排查；手写 attention 对拍；五个断言 + 报错速查；与 Agent 的七个连接点；20 小时计划、10 道练习 |
| pytorch-lab | 工具（配套实验） | 三个免联网、免 GPU 的 notebook（张量与 autograd、字符级 LM 训练循环、手写 attention 对拍）+ 环境自检脚本 + 安装排错说明 |
| Base LLM 课程地图 | 全课程 | 两套教程定位对照、16 章选读表、三条学习路径、逐章笔记索引（每份含数学/工程/代码/历史四视角补遗）、Base LLM 自身 8 条全局勘误（死链、章号跳号、代码与正文不一致） |
| Base LLM 01 | ch1 | NLP 四层次与四时代、任务地图、uv/conda 对比、六个环境坑 |
| Base LLM 02 | ch2 | 四级文本表示、分词与子词、TF-IDF 与 CBOW/Skip-gram 手算、负采样、Gensim 参数 |
| Base LLM 03 | ch3 | RNN 参数量、BPTT 连乘、梯度消失数值表、LSTM 加法路径、GRU、pack |
| Base LLM 04 | ch4 | Seq2Seq 信息瓶颈、$\sqrt{d_k}$ 方差、多头、三种 mask、全 pad NaN、KV cache 账 |
| Base LLM 05 | ch5 | BERT/GPT/T5 判据、MLM 80/10/10、span corruption、HF 四件套、2026 加载参数 |
| Base LLM 06 | ch6 | LLaMA2 参数账、MoE 容量与 aux loss 手算、解码四件套、CoT/ToT 成本 |
| Base LLM 07 | ch7 | 词袋/BiLSTM/BERT 三条基线取舍、mask 池化、RNN pack、长文本切块、指标口径 |
| Base LLM 08 | ch8 | BIO/BMES、嵌套实体 14%、BiGRU 与 CRF、加权 CE、实体级 P/R/F1 手算 |
| Base LLM 09 | ch11 | 全量 16 字节账、LoRA 参数量、$\alpha/r$、target_modules 陷阱、AdaLoRA、NF4/双量化 |
| Base LLM 10 | ch12 | RLHF 四模型、DPO 完整推导与手算、likelihood displacement、LLaMA-Factory 可复现 yaml |
| Base LLM 11 | ch13 | 量化省带宽、INT4 有效字节、GPTQ/AWQ/NF4/FP8、ZeRO 三阶段、offload 与激活、FSDP2 |
| Base LLM 12 | ch14 | `async def` 阻塞、`HTTPException` 被吞、`lifespan`、并发与 worker 账、SSE、镜像层缓存、systemd |
| Base LLM 13 | ch15 | Git 最小流程、Jenkins 流水线、凭据与主机校验、回滚、构建与运行分离 |
| Base LLM 14 | ch16 | 指令与数据同通道、OWASP 十项、权限矩阵、路径校验、token 预算、ASR/FPR 与三倍法则 |
| Base LLM 15 | ch19 | patch 数与平方代价、InfoNCE 推导、温度手算、大 batch、零样本模板 |
| Base LLM 16 | ch20 | Q-Former 32 token、LLaVA 576 token 与 KV cache、Chameleon/Omni、门控陷阱 |

## Hello-Agents 补充（16 份，逐章）

[Hello-Agents](https://github.com/datawhalechina/hello-agents) 是 Datawhale 的《从零开始构建智能体》。它和上面两套不抢地盘：Happy-LLM 讲模型怎么训，Base LLM 讲 NLP 任务怎么落地，Hello-Agents 讲模型外面那层 Agent 系统怎么搭。逐章笔记只写增量——正文没算的成本、代码与正文不一致、生产环境的失败模式。

| 文档 | 对应章节 | 重点 |
| --- | --- | --- |
| [Hello-Agents 课程地图](hello-agents/README.md) | 全课程 | 三套教程分工、16 章难度表、三条阅读路径、10 条全局勘误 |
| [实践指南：环境、密钥与最小可跑闭环](<hello-agents/实践指南：环境、密钥与最小可跑闭环.md>) | 全书 | 版本矩阵、`.env` 模板、五条最小闭环、报错速查、成本估算 |
| [Hello-Agents 01–04](<hello-agents/01 初识智能体：从“调用模型”到“闭环决策”.md>) | ch1–ch4 | 定义与闭环、发展史、LLM 必备 20%、ReAct/Plan-and-Solve/Reflection 三种状态机 |
| [Hello-Agents 05–07](<hello-agents/05 低代码平台：Coze、Dify、FastGPT、n8n 的取舍.md>) | ch5–ch7 | 四平台取舍、四种编排模型、HelloAgents 接口与工具系统 |
| [Hello-Agents 08–10](<hello-agents/08 记忆与检索：四类记忆与 RAG 的工程账.md>) | ch8–ch10 | 四类记忆与 RAG 账、上下文预算、MCP/A2A/ANP 边界 |
| [Hello-Agents 11–12](<hello-agents/11 Agentic RL：SFT、LoRA 与 GRPO 的显存与数据账.md>) | ch11–ch12 | SFT/LoRA/GRPO 的显存与数据账、BFCL/GAIA/Judge/胜率 |
| [Hello-Agents 13–16](<hello-agents/13 智能旅行助手：多智能体 + MCP 的全栈项目.md>) | ch13–ch16 | 三个综合项目的架构与坑、毕业设计的范围控制与工程化 |

## 本地预览

Obsidian：直接用 Obsidian 打开仓库根目录即可，`.obsidian` 配置已保留。

docsify：

```powershell
npx -y docsify-cli serve ".\happy-llm-notes" --port 3000
```

然后打开 <http://localhost:3000>。

## 说明

这些是学习补充材料，不是 Happy-LLM 官方正文。推导以标准 NLP/Transformer 教材与论文为准；若与原仓库后续版本冲突，以原仓库正文和代码为准。
