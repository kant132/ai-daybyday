# Base LLM 补充资料：课程地图与取舍

> **一句话**：Base LLM 是 Datawhale 的《从 NLP 到 LLM 的算法全栈教程》，20 章、六大部分。它和 Happy-LLM 大约 **40% 重叠、60% 互补**：重叠的是 NLP → Transformer → BERT/GPT/T5 这条理论主线，互补的是**工程落地**（文本分类、NER、量化、部署、CI）与**前沿**（MoE、多模态、安全）。
>
> 这份目录不重复讲理论，只做三件事：告诉你**哪章读、哪章跳**；把**增量**写成七份补充；把 base-llm 自身的问题列成勘误。

---

## 1. 两套教程的定位差异

| 维度 | Happy-LLM | Base LLM |
| --- | --- | --- |
| 起点 | 直接讲 LLM，默认你会 NLP | 从 NLP 历史讲起，补全前置 |
| 主线 | 原理 → 手写 LLaMA2 → 训练/对齐 | 理论 → 实战项目 → 微调量化 → 部署 |
| 终点 | 能理解并复现一个 LLM | 能做一个可上线的模型服务 |
| 数学密度 | 高，公式带推导 | 低，偏图解与直觉 |
| 代码风格 | 单文件教学脚本 | 项目结构 + 框架调用（peft/trl/FastAPI） |
| 强项 | 机制解释、显存账、勘误 | 工程链路完整、覆盖面广 |
| 弱项 | 缺部署、缺多模态、缺 NER | 推导浅、部分代码过时、链接有死链 |

**怎么配合用**：

- 机制不懂 → 回 Happy-LLM 笔记；
- 不知道怎么落地 → 看 Base LLM 对应章 + 本目录的补充；
- 两边说法冲突 → 以论文和本目录的勘误为准。

---

## 2. 全课程对照表

| Base LLM | 主题 | 对应已有笔记 | 重复度 | 建议 |
| --- | --- | --- | --- | --- |
| ch1 | NLP 简介、环境准备 | 第一章补充 §1 | 高 | 快读，只取“发展脉络” |
| ch2 | 分词、词向量、Word2Vec、Gensim | 第一章补充 §3–§4 | 高 | 跳推导，做一次 Gensim 实验 |
| ch3 | RNN、LSTM/GRU | 第二章前置 | 高 | 已会就跳 |
| ch4 | Seq2Seq、注意力、Transformer | 第二章三份 | 高 | 跳，除非要复习 |
| ch5 | BERT、GPT、T5、Hugging Face | 第三章 | 中高 | 前三节跳；**§16 HF 生态要读** |
| ch6 | 手搓 Llama2、MoE、生成策略、ICL | 第五章 + 本目录 07 | 中 | 手搓部分跳；**MoE/解码/ICL 读补充 07** |
| ch7 | 文本分类（简单/LSTM/BERT） | 无 | 低 | **读补充 01** |
| ch8 | NER 全流程（数据/模型/评估） | 无 | 低 | **读补充 01**，重点在数据与评估 |
| ch11 | PEFT、LoRA、peft 实战、Qwen QLoRA | 第六章 | 中 | **读补充 02**，重点 AdaLoRA/QLoRA/工程坑 |
| ch12 | RLHF、LLaMA-Factory DPO | 第四、八章 | 中 | **读补充 02** 的 DPO 实战部分 |
| ch13 | 量化（GPTQ/AWQ/BNB）、DeepSpeed | 第六章（部分） | 中低 | **读补充 03** |
| ch14 | FastAPI、云服务器、Docker Compose | 无 | 低 | **读补充 04** |
| ch15 | Git、Jenkins CI/CD | 无 | 低 | **读补充 04** 的 CI 部分 |
| ch16 | 安全总览、威胁建模 | 无 | 低 | **读补充 05** |
| ch19 | 多模态概述、ViT/CLIP | 无 | 低 | **读补充 06** |
| ch20 | BLIP-2/LLaVA、原生统一、Omni | 无 | 低 | **读补充 06** |
| Extra | MiniMax API 调用 | 第七章（Agent） | 低 | 按需，属于 API 编排 |

**一句话选读**：

- 只做 Agent、时间少：ch16（安全）+ ch14（部署）+ 补充 05、04；
- 想做领域落地：ch7、ch8 + 补充 01；
- 想自己微调：ch11、ch12、ch13 + 补充 02、03；
- 想补前沿：ch19、ch20 + 补充 06；
- 想补理论：ch1–ch6，但优先看 Happy-LLM 对应笔记。

---

## 3. 三条学习路径

### 路径 A：补基础（约 30 小时）

```text
ch1 快读
 → ch2 分词/词向量（做一次 Gensim）
 → ch3 RNN/LSTM（只读直觉与梯度问题）
 → ch4 Transformer（对照 Happy-LLM 第二章）
 → ch5 BERT/GPT/T5 + HF 生态
 → ch6 手搓 Llama2（对照 Happy-LLM 第五章）
```

适合：没系统学过 NLP、看 Happy-LLM 觉得跳的人。

### 路径 B：补工程（约 25 小时）

```text
ch7 文本分类 → ch8 NER
 → ch11 PEFT/LoRA → ch12 DPO
 → ch13 量化 + DeepSpeed
 → ch14 FastAPI/Docker → ch15 Jenkins
```

适合：会调 API、但要独立做一个“能上线的小模型服务”的人。

### 路径 C：补前沿（约 15 小时）

```text
ch16 安全 → ch19 ViT/CLIP → ch20 BLIP-2/LLaVA/Omni
```

适合：做 Agent 产品，需要理解多模态输入与安全边界的人。

### 给你的推荐（Agent 方向）

```text
补充 05 安全（2h）
 → 补充 04 部署（3h）
 → 补充 01 的 NER 评估部分（2h）
 → 补充 07 的解码与 ICL（3h）
 → 补充 06 的 CLIP/LLaVA（4h）
 → 其余按兴趣
```

理由：Agent 的日常是“接模型、控风险、做评测”，不是训模型。安全与部署的 ROI 最高。

---

## 4. 本目录的七份补充

| 文件 | 覆盖 | 核心增量 |
| --- | --- | --- |
| `01 文本分类与 NER：从数据到上线.md` | ch7、ch8 | 三套分类基线、BIO 标注、CRF、micro/macro F1、错误分析与上线检查 |
| `02 PEFT、LoRA 与 QLoRA：从公式到 LLaMA-Factory.md` | ch11、ch12 | 低秩的数学、AdaLoRA、NF4/双量化、peft 配置、DPO 与 LLaMA-Factory 的工程坑 |
| `03 量化与 DeepSpeed：显存账与工程取舍.md` | ch13 | GPTQ/AWQ/BNB 的取舍、group_size、校准集、ZeRO 三阶段与 offload 的账 |
| `04 部署：FastAPI、Docker 与 CI.md` | ch14、ch15 | 并发模型、流式输出、健康检查、镜像瘦身、Compose、Jenkins 流水线 |
| `05 大模型安全：威胁建模与护栏.md` | ch16 | 威胁面、提示注入、越权、数据外泄、红队与评测指标 |
| `06 多模态：ViT、CLIP、BLIP-2、LLaVA 与 Omni.md` | ch19、ch20 | patch 化、InfoNCE、Q-Former、投影层、token 预算、训练三阶段 |
| `07 MoE、解码策略与上下文学习.md` | ch6 后三节 + ch5 HF | 路由与负载均衡、top-k/top-p/beam、CoT/ToT、HF 四件套 |

---

## 5. Base LLM 自身的问题（勘误）

这些问题不影响理解，但会影响你“照着跑”。列在这里，省得你以为是自己的错。

| 编号 | 位置 | 问题 | 影响 | 修正 |
| --- | --- | --- | --- | --- |
| B1 | `docs/README.md` 第 152–153 行 | 链接写成 `./docs/chapter16/...` | 从 `docs/` 出发变成 `docs/docs/...`，404 | 去掉多余的 `docs/` |
| B2 | `docs/README.md` 第 165 行 | 指向 `02_unified_architecture.md` | 实际文件是 `02_native_unified.md` | 改文件名 |
| B3 | `docs/README.md` 第 134 行 | 指向 `01_rlhf.md` | 实际是 `01_RLHF.md`，Windows 能开、Linux 404 | 统一大小写 |
| B4 | `docs/README.md` 第 169 行 | Extra-chapter 链接写成 `[x](文字)(url)` | Markdown 语法错误，不渲染 | 改成 `[文字](url)` |
| B5 | 全局 | 章号跳跃：ch1–8、11–16、19–20 | 会以为漏了 ch9/10/17/18 | 是合并章节后的编号，不是缺页 |
| B6 | 全局 | 部分依赖未锁版本 | `peft`/`trl`/`transformers` 升级后 API 变了 | 按各章“环境准备”装，不要用最新版硬跑 |
| B7 | 理论篇 | 公式多为结论，少推导 | 容易“看懂了但推不出” | 回 Happy-LLM 对应笔记补推导 |
| B8 | 代码 | 教学脚本与仓库代码偶有不一致 | 复制正文代码跑不通 | 以 `code/C*/` 下的源码为准 |

> **B5 的解释**：这套课把“理论篇”和“实战篇”各自从第 1 章重新编号，所以目录里的“第二部分第 1 章”对应 `chapter7`。看目录时以**文件夹编号**为准，不要以“第几章”为准。

---

## 6. 最小环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 理论篇 + 分类/NER
python -m pip install torch transformers datasets accelerate evaluate scikit-learn

# 微调篇
python -m pip install peft trl bitsandbytes

# 部署篇
python -m pip install fastapi uvicorn[standard] pydantic
```

| 章 | 额外依赖 | 备注 |
| --- | --- | --- |
| ch2 | `gensim` | Word2Vec 实验 |
| ch8 | `seqeval` | NER 的实体级 F1 |
| ch11 | `peft`、`bitsandbytes` | QLoRA 需要 CUDA |
| ch13 | `llmcompressor`、`autoawq` | 量化需要 GPU，CPU 只能跑通流程 |
| ch14 | `fastapi`、`uvicorn` | 部署不需要 GPU |
| ch20 | `transformers`、`pillow` | 多模态推理建议 16G 以上显存 |

**不要做的事**：不要在一个环境里同时装 `tensorflow` 和旧版 `torch`；不要在 Windows 上装 `flash-attn`；不要用 `pip install -U` 无脑升级 `transformers`，`peft`/`trl` 的版本要配套。

---

## 7. 时间预算

| 目标 | 章节 | 时间 |
| --- | --- | --- |
| 只补工程链路 | ch7、ch8、ch14 | 10–12 h |
| 能独立微调 | ch11、ch12、ch13 | 15–20 h |
| 能讲清多模态 | ch19、ch20 | 8–10 h |
| 全课程通读 | 全部 | 50–70 h |
| 只读本目录补充 | 七份 | 12–15 h |

---

## 8. 与 Happy-LLM 笔记的衔接

| 你在读 Base LLM | 先看这份 Happy-LLM 笔记 |
| --- | --- |
| ch2 词向量 | `第一章 补充资料` §4 |
| ch3 RNN | `第二章 前置：RNN 与 LSTM 慢讲` |
| ch4 Transformer | `第二章 补充资料：自注意力机制慢讲` + `Transformer 数学推导` |
| ch5 BERT/GPT/T5 | `第三章 补充资料：预训练范式的三条路线` |
| ch6 手搓 Llama2 | `第五章 补充资料：从零搭建 LLaMA2` |
| ch11 LoRA | `第六章 补充资料` §8 |
| ch12 RLHF/DPO | `第四章 补充资料` §5 |
| ch13 显存 | `第六章 补充资料` §7 |
| ch16 安全 | `第七章 补充资料` §3（Agent 安全） |
| 代码写不出来 | `PyTorch 代码学习` + `pytorch-lab/` |

---

## 9. 一句话总结

> **Base LLM 补的是“从 NLP 到上线”的完整链路，Happy-LLM 补的是“机制与账”。**
>
> 你不需要两套都从头读：**理论看 Happy-LLM，工程看 Base LLM，两边冲突看本目录的勘误。**
