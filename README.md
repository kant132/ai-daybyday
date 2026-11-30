# ai-daybyday

Happy-LLM 教程第一至四章的学习笔记与数学补充资料。正文以中文写成，公式用 KaTeX，适合在 Obsidian、docsify 或 GitHub 上阅读。

## 笔记入口

- [笔记总览](happy-llm-notes/README.md)
- [第一章 公式慢讲：把数学补回来再推一遍](<happy-llm-notes/第一章 公式慢讲：把数学补回来再推一遍.md>)
- [第一章 补充资料：NLP 数学基础与文本表示](<happy-llm-notes/第一章 补充资料：NLP 数学基础与文本表示.md>)
- [第二章 前置：RNN 与 LSTM 慢讲](<happy-llm-notes/第二章 前置：RNN 与 LSTM 慢讲.md>)
- [第二章 补充资料：自注意力机制慢讲](<happy-llm-notes/第二章 补充资料：自注意力机制慢讲.md>)
- [第二章 补充资料：Transformer 数学推导与工程细节](<happy-llm-notes/第二章 补充资料：Transformer 数学推导与工程细节.md>)
- [第二章 补充资料：encode 与 decode 深入理解](<happy-llm-notes/第二章 补充资料：encode 与 decode 深入理解.md>)
- [第三章 补充资料：预训练范式的三条路线](<happy-llm-notes/第三章 补充资料：预训练范式的三条路线.md>)
- [第四章 补充资料：LLM 的定义、能力与三阶段训练](<happy-llm-notes/第四章 补充资料：LLM 的定义、能力与三阶段训练.md>)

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
| 第四章 补充资料：LLM 与三阶段训练 | 第四章 | LLM 定义与能力、涌现争议、三阶段训练全景；Pretrain 的显存账与 ZeRO、数据工程与稳定性；SFT 的模板与 loss mask、多轮构造；RLHF 的 RM/PPO、DPO 完整推导、对齐税；15 条勘误、14 条误解、10 道练习 |

## 本地预览

Obsidian：直接用 Obsidian 打开仓库根目录即可，`.obsidian` 配置已保留。

docsify：

```powershell
npx -y docsify-cli serve ".\happy-llm-notes" --port 3000
```

然后打开 <http://localhost:3000>。

## 说明

这些是学习补充材料，不是 Happy-LLM 官方正文。推导以标准 NLP/Transformer 教材与论文为准；若与原仓库后续版本冲突，以原仓库正文和代码为准。
