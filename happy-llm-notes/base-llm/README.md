# Base LLM 补充资料：课程地图与逐章笔记

> **一句话**：Base LLM 是 Datawhale 的《从 NLP 到 LLM 的算法全栈教程》，16 个章节目录、六大部分。它和 Happy-LLM 大约 **40% 重叠、60% 互补**：重叠的是 NLP → Transformer → BERT/GPT/T5 这条理论主线，互补的是**工程落地**（分类、NER、微调、量化、部署、CI）与**前沿**（MoE、多模态、安全）。
>
> 这里不重复讲理论。**一章一份笔记**，每份都写清三件事：base-llm 讲了什么、Happy-LLM 对应哪份、增量与勘误在哪。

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
- 不知道怎么落地 → 看 Base LLM 对应章 + 本目录的逐章笔记；
- 两边说法冲突 → 以论文和本目录的勘误为准。

---

## 2. 逐章笔记对照表

> 文件名前缀是**本目录的阅读序号**（01–16），括号里是 **base-llm 的目录编号**。base-llm 没有 ch9/10/17/18，是合并章节后的编号，不是缺页。
>
> 每份笔记末尾都有一节“**四视角补遗**”：数学（可验算的式子）、工程（取舍与成本）、代码（能跑的最小片段）、历史（它替代了谁）。赶时间时可以只读这一节。

| 本目录 | base-llm | 主题 | 对应 Happy-LLM | 重复度 | 建议 |
| --- | --- | --- | --- | --- | --- |
| [01 NLP 概述与环境准备](./01%20NLP%20概述与环境准备.md) | ch1 | NLP 四层次、发展史、任务地图、环境 | 第一章补充 §1 | 高 | 30 分钟建地图 |
| [02 文本表示与词向量](./02%20文本表示与词向量.md) | ch2 | 分词、one-hot、TF-IDF、Word2Vec、Gensim | 第一章补充 §3–§4 | 高 | 跳推导，跑一次 Gensim |
| [03 循环神经网络](./03%20循环神经网络.md) | ch3 | RNN、BPTT、LSTM/GRU、BiRNN | 第二章前置 | 高 | 会了就跳，重点看 pack |
| [04 注意力机制与 Transformer](./04%20注意力机制与%20Transformer.md) | ch4 | Seq2Seq、注意力、多头、mask、KV cache | 第二章三份 | 高 | 建立形状感即可 |
| [05 预训练模型与 Hugging Face](./05%20预训练模型与%20Hugging%20Face.md) | ch5 | BERT/GPT/T5、HF 四件套、Trainer | 第三章补充 | 中高 | 前三节跳；HF 生态要读 |
| [06 大模型架构：LLaMA2、MoE、解码与 ICL](./06%20大模型架构：LLaMA2、MoE、解码与%20ICL.md) | ch6 | 手搓 LLaMA2、MoE、解码、ICL | 第五章补充 | 中 | 手搓跳；MoE/解码/ICL 读 |
| [07 文本分类：词袋、LSTM 与 BERT](./07%20文本分类：词袋、LSTM%20与%20BERT.md) | ch7 | 三条基线、mask 池化、长文本切块 | 无 | 低 | 必读，重点在工程细节 |
| [08 命名实体识别：标注、模型与评估](./08%20命名实体识别：标注、模型与评估.md) | ch8 | BMES、嵌套实体、BiGRU、实体级 F1 | 无 | 低 | 必读，重点在标签与评估 |
| [09 参数高效微调：PEFT 与 LoRA](./09%20参数高效微调：PEFT%20与%20LoRA.md) | ch11 | Adapter/Prefix/P-Tuning、LoRA、AdaLoRA、QLoRA | 第六章补充 §8 | 中 | 读，重点 target_modules |
| [10 对齐：RLHF、DPO 与 LLaMA-Factory](./10%20对齐：RLHF、DPO%20与%20LLaMA-Factory.md) | ch12 | RLHF 三阶段、DPO、LLaMA-Factory | 第四章补充 §5 | 中 | 推导回 Happy-LLM，配置看这篇 |
| [11 量化与 DeepSpeed：显存账与工程取舍](./11%20量化与%20DeepSpeed：显存账与工程取舍.md) | ch13 | GPTQ/AWQ/NF4/FP8、ZeRO、offload | 第六章补充 §7 | 中低 | 必读，两本账 |
| [12 模型部署：FastAPI、云服务器与 Docker](./12%20模型部署：FastAPI、云服务器与%20Docker.md) | ch14 | FastAPI、并发、systemd、Docker | 无 | 低 | 必读，服务化 |
| [13 CI-CD：Git 与 Jenkins](./13%20CI-CD：Git%20与%20Jenkins.md) | ch15 | Git、Jenkins、凭据、回滚 | 无 | 低 | 读，重点构建/运行分离 |
| [14 大模型安全：威胁建模与护栏](./14%20大模型安全：威胁建模与护栏.md) | ch16 | OWASP、注入、权限、预算、红队 | 第七章补充 §3 | 低 | 必读，Agent 方向 ROI 最高 |
| [15 多模态基础：ViT 与 CLIP](./15%20多模态基础：ViT%20与%20CLIP.md) | ch19 | 多模态定义、ViT、InfoNCE、零样本 | 无 | 低 | 读，建立 token 预算感 |
| [16 多模态生成：BLIP-2、LLaVA 与 Omni](./16%20多模态生成：BLIP-2、LLaVA%20与%20Omni.md) | ch20 | Q-Former、投影层、Chameleon、Omni | 无 | 低 | 读，注意正文与代码不一致 |

**一句话选读**：

- 只做 Agent、时间少：14（安全）+ 12（部署）+ 10（DPO）+ 06 的解码/ICL；
- 想做领域落地：07（分类）+ 08（NER）+ 09（LoRA）；
- 想自己微调：09 + 10 + 11；
- 想补前沿：15 + 16；
- 想补理论：01–06，但优先看 Happy-LLM 对应笔记。

---

## 3. 三条学习路径

### 路径 A：补基础（约 30 小时）

```text
01 NLP 概述（30 min）
 → 02 文本表示（做一次 Gensim）
 → 03 RNN/LSTM（只读直觉与梯度问题）
 → 04 Transformer（对照 Happy-LLM 第二章）
 → 05 BERT/GPT/T5 + HF 生态
 → 06 手搓 LLaMA2（对照 Happy-LLM 第五章）
```

适合：没系统学过 NLP、看 Happy-LLM 觉得跳的人。

### 路径 B：补工程（约 25 小时）

```text
07 文本分类 → 08 NER
 → 09 PEFT/LoRA → 10 DPO
 → 11 量化 + DeepSpeed
 → 12 FastAPI/Docker → 13 Jenkins
```

适合：会调 API、但要独立做一个“能上线的小模型服务”的人。

### 路径 C：补前沿（约 15 小时）

```text
14 安全 → 15 ViT/CLIP → 16 BLIP-2/LLaVA/Omni
```

适合：做 Agent 产品，需要理解多模态输入与安全边界的人。

### 给你的推荐（Agent 方向）

```text
14 安全（2h）
 → 12 部署（3h）
 → 08 的 NER 评估部分（2h）
 → 06 的解码与 ICL（3h）
 → 15 的 CLIP + 16 的 LLaVA（4h）
 → 其余按兴趣
```

理由：Agent 的日常是“接模型、控风险、做评测”，不是训模型。安全与部署的 ROI 最高。

---

## 4. Base LLM 自身的问题（勘误）

这些问题不影响理解，但会影响你“照着跑”。列在这里，省得你以为是自己的错。

| 编号 | 位置 | 问题 | 影响 | 修正 |
| --- | --- | --- | --- | --- |
| B1 | `docs/README.md` 第 152–153 行 | 链接写成 `./docs/chapter16/...` | 从 `docs/` 出发变成 `docs/docs/...`，404 | 去掉多余的 `docs/` |
| B2 | `docs/README.md` 第 165 行 | 指向 `02_unified_architecture.md` | 实际文件是 `02_native_unified.md` | 改文件名 |
| B3 | `docs/README.md` 第 134 行 | 指向 `01_rlhf.md` | 实际是 `01_RLHF.md`，Windows 能开、Linux 404 | 统一大小写 |
| B4 | `docs/README.md` 第 169 行 | Extra-chapter 链接把方括号与圆括号写错位 | Markdown 语法错误，不渲染 | 改成标准的“方括号文字 + 圆括号地址” |
| B5 | 全局 | 章号跳跃：ch1–8、11–16、19–20 | 会以为漏了 ch9/10/17/18 | 是合并章节后的编号，不是缺页 |
| B6 | 全局 | 部分依赖未锁版本 | `peft`/`trl`/`transformers` 升级后 API 变了 | 按各章“环境准备”装，不要用最新版硬跑 |
| B7 | 理论篇 | 公式多为结论，少推导 | 容易“看懂了但推不出” | 回 Happy-LLM 对应笔记补推导 |
| B8 | 代码 | 教学脚本与仓库代码偶有不一致 | 复制正文代码跑不通 | 以 `code/C*/` 下的源码为准 |

> **B5 的解释**：这套课把“理论篇”和“实战篇”各自从第 1 章重新编号，所以目录里的“第二部分第 1 章”对应 `chapter7`。看目录时以**文件夹编号**为准，不要以“第几章”为准。

每章的具体勘误放在该章笔记的“勘误”一节，例如：

| 章节 | 代表性问题 |
| --- | --- |
| ch4 Transformer | 全 pad 行 softmax 变 NaN；单头/多头缩放混用 |
| ch7 分类 | 把 test 当验证集；BERT chunk 缺 `[CLS]` |
| ch8 NER | 映射表含不可见字符；14% 嵌套实体被覆盖 |
| ch11 LoRA | `target_modules` 后缀匹配，称命中 FFN 实际没有 |
| ch12 DPO | “CPU 跑 4-bit DPO”不成立 |
| ch13 量化 | INT4 忽略 scale；用 `generate` 测不出量化收益 |
| ch14 部署 | Dockerfile 只复制 `pyproject.toml` 就装包 |
| ch16 安全 | 唯一防御代码是 `rm -rf`，且不可移植 |
| ch20 多模态 | 正文称解冻 LLM，代码冻结且 `lr_llm=0` |

---

## 5. 最小环境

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

## 6. 时间预算

| 目标 | 章节 | 时间 |
| --- | --- | --- |
| 只补工程链路 | 07、08、12 | 10–12 h |
| 能独立微调 | 09、10、11 | 15–20 h |
| 能讲清多模态 | 15、16 | 8–10 h |
| 全课程通读 | 16 份 | 50–70 h |
| 只读工程与前沿 | 07–16 | 20–25 h |

---

## 7. 与 Happy-LLM 笔记的衔接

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
| ch16 安全 | `第七章 补充资料` §3 |
| 代码写不出来 | `PyTorch 代码学习` + `pytorch-lab/` |

---

## 8. 一句话总结

> **Base LLM 补的是“从 NLP 到上线”的完整链路，Happy-LLM 补的是“机制与账”。**
>
> 你不需要两套都从头读：**理论看 Happy-LLM，工程看 Base LLM，逐章笔记负责把两边的差异说清。**
