# 第 12 章 性能评估：BFCL、GAIA、LLM Judge 与胜率

> **对应 hello-agents**：`docs/chapter12/第十二章 智能体性能评估.md`（2743 行）+ `code/chapter12/01`–`09`、`data_generation/`、`template_output/`
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §1（评测四层、pass@k、置信区间、数据污染、榜单七坑）
>
> **对应 Base LLM**：无直接对应；最接近的是 `../base-llm/07 文本分类：词袋、LSTM 与 BERT.md` §3（指标口径）与 `../base-llm/10 对齐：RLHF、DPO 与 LLaMA-Factory.md` §2（偏好与胜率）
>
> **一句话**：评估不是给模型打分，而是给自己造一把尺子；尺子本身有刻度误差、有偏差，也可能量错对象。

## 1. 这一章在课程里的位置

第 11 章把模型从“会聊天”训练到“会按格式推理”，但训练 loss 下降不代表能力提升。第 12 章回答的是：怎么用一个可复现的实验，判断模型到底有没有变好。它把评估分成三层：

| 层次 | 基准 | 评估对象 | 核心指标 |
|---|---|---|---|
| 工具调用 | BFCL | 函数名、参数、调用次数、相关性 | AST 匹配准确率、参数准确率、F1 |
| 通用能力 | GAIA | 多步推理、网页浏览、文件处理 | 准精确匹配率、分级准确率 |
| 数据质量 | AIME + LLM Judge + Win Rate | 生成题目的正确性、清晰度、难度 | 平均分、通过率、胜率 |

这三层不是随便选的：BFCL 的答案可以结构化验证，GAIA 的答案可以归一化后精确匹配，AIME 生成质量没有唯一答案，所以需要 LLM Judge 和成对比较。换句话说，评估方法是被“答案形态”逼出来的，不是越复杂越好。

这一章也是整门课最容易被低估的一章。很多人会花几天调模型，却只花十分钟看评估：跑 5 条样本、看到 100%、收工。第 3 节会说明，5/5 的 95% 置信区间下界只有 56.6%，它离“100% 的能力”还很远。

## 2. 读完这一章你应该能回答的问题

1. BFCL 的 AST 匹配到底匹配什么？函数名对、参数错，算不算正确？
2. 为什么 BFCL 用 AST，而 GAIA 用准精确匹配？两种方法的盲区分别在哪？
3. GAIA 的 466、165、301 是什么关系？为什么示例里只出现 165？
4. LLM Judge 的位置偏差、长度偏差、同模型自评偏差，分别怎么发现、怎么校准？
5. Win Rate 45% 和 50% 的差距显著吗？置信区间怎么算、样本量要多大？
6. 为什么“5/5 全对”不能写成“准确率 100%”？
7. 一份可复现的评估报告，最少要记录哪些字段？

## 3. BFCL：函数调用不是文本相似度

### 3.1 四个类别分别在考什么

BFCL 把函数调用拆成四个类别。它们不是难度等级，而是四种不同的失败模式：

| 类别 | 任务形态 | 主要考什么 | 典型失败 |
|---|---|---|---|
| `simple_python` | 给一个函数和一句问题 | 单函数、单调用、参数类型 | 函数名对，参数名或值错 |
| `multiple` | 给多个候选函数 | 选对函数 | 选错函数、参数串台 |
| `parallel` | 一句话要调多个函数 | 调用数量、每个调用都正确 | 少调、多调、顺序依赖错 |
| `irrelevance` | 问题不需要调用函数 | 知道“不该调” | 强行调用、幻觉参数 |

正文 12.1.2 说 BFCL 有 1120+ 样本，12.2.2 又说 `simple_python` 有 400 条。这两个数字不矛盾：1120+ 是章节口径的全集，400 是其中一个子集。读的时候要分清“基准总量”和“当前类别样本量”，否则会把 400 当成全部，也会把 5 条抽样当成 400 条的结论。

### 3.2 AST 匹配：匹配的是结构，不是字符串

BFCL 的核心不是“模型输出像不像标准答案”，而是“把输出解析成函数调用后，结构是否等价”。正文 12.2.3 给的条件是：

- 函数名必须完全一致；
- 参数字典的键集合必须一致，顺序可以不同；
- 每个参数的值在语义上等价；
- 多个调用时，调用数量一致，每个调用都能配对，调用顺序可以不同。

用公式写：

$$
\text{AST\_Match}(P,G) =
\begin{cases}
1, & \text{AST}(P)\equiv\text{AST}(G) \\
0, & \text{otherwise}
\end{cases}
$$

这里的 $\equiv$ 不是字符串相等，而是语法树同构。它带来的直接后果是：

| 预测 | 标准答案 | 判定 | 原因 |
|---|---|---|---|
| `f(a=1,b=2)` | `f(b=2,a=1)` | 正确 | 参数顺序无关 |
| `f(x=2+3)` | `f(x=5)` | 取决于实现 | 需要常量折叠才等价 |
| `f(s="hello")` | `f(s='hello')` | 正确 | 字符串字面量等价 |
| `f(a=1)` | `f(a=1,b=2)` | 错误 | 缺少参数 |
| `f(a=1)` | `g(a=1)` | 错误 | 函数名不同 |
| `f(a=1),f(b=2)` | `f(b=2),f(a=1)` | 正确 | 多调用集合匹配 |

第三行是关键：很多教程说“AST 能识别 `2+3` 等价于 `5`”，但真正的实现如果只做 `repr(v)` 再 `ast.parse`，并不会做常量折叠。第 6 节的 E6 会展开这一点。

### 3.3 指标：准确率之外还有参数准确率

BFCL 不只有 accuracy。常用的几个指标：

$$
\text{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\text{AST\_Match}(P_i,G_i)
$$

$$
\text{Parameter Accuracy} = \frac{\text{匹配正确的参数个数}}{\text{标准答案的参数总个数}}
$$

$$
\text{Precision} = \frac{TP}{TP+FP},\qquad
\text{Recall} = \frac{TP}{TP+FN}
$$

$$
F_1 = \frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}
$$

$$
\text{Error Rate} = 1-\text{Accuracy}
$$

为什么要同时看 accuracy 和 parameter accuracy？因为“函数名对、参数错”在 accuracy 里是 0，但在 parameter accuracy 里可能是 0.8。前者告诉你“这条样本错了”，后者告诉你“错在参数，不在函数选择”。如果只报 accuracy，你无法判断该优化提示词、函数描述，还是参数 schema。

加权准确率也要小心：

$$
\text{Weighted Accuracy}
= \frac{\sum_{c=1}^{C} w_c\cdot\text{Accuracy}_c}
{\sum_{c=1}^{C} w_c}
$$

正文 12.2.3 的例子假设三个类别权重相等，所以直接取平均。真实基准里各类别样本数不同，按样本数加权和按类别等权是两种不同的口径，报告里必须写清楚。

### 3.4 5/5 不是 100%

这是评估章节最应该记住的一张表。假设观测到 $k$ 次成功、$n$ 次试验，用 Wilson 区间估计真实成功率 $p$ 的 95% 置信区间：

$$
\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}
$$

其中 $\hat p=k/n$，$z=1.96$。代入几组常见数字：

| 观测 | 点估计 | 95% Wilson 区间 | 读法 |
|---|---|---|---|
| 3/5 | 60.0% | 23.1%–88.3% | 5 条样本几乎说明不了什么 |
| 5/5 | 100.0% | 56.6%–100.0% | “全对”的下界只有 56.6% |
| 9/10 | 90.0% | 59.6%–98.2% | 仍然很宽 |
| 50/100 | 50.0% | 40.4%–59.6% | 100 条才能把误差压到约 10 个点 |
| 450/1000 | 45.0% | 41.9%–48.1% | 千条级别才能讨论 3 个点的差异 |

所以示例代码里的 `max_samples=5` 只能用来“确认管道通不通”，不能用来“证明模型强不强”。写报告时要么给出区间，要么明确写“小样本快速验证，不作能力结论”。

### 3.5 BFCL 的实现陷阱

BFCL 评估链有三个坑：数据版本（v1–v4 的类别名、文件格式、评分脚本都不同，报告里要写 `bfcl-eval` 版本或 commit）；结果目录（官方从 `result/<model>/...` 读、从 `score/<model>/...` 写，目录名不一致就找不到）；`--partial-eval` 只评估结果文件里出现的样本，分母变小，适合调试，不适合和排行榜直接比较。

## 4. GAIA：开放世界任务的准精确匹配

### 4.1 466、165、301 是什么关系

GAIA 一共有 466 个问题，分成 validation 和 test 两个 split。常见口径是：

| Split | 样本数 | Level 1 | Level 2 | Level 3 | 用途 |
|---|---|---|---|---|---|
| validation | 165 | 53 | 62 | 50 | 本地调试、看趋势 |
| test | 301 | 约 98 | 约 103 | 约 100 | 官方排行榜，答案不公开 |
| 合计 | 466 |  |  |  | 章节说的“466 个问题” |

正文 12.3.2 的示例输出“总样本数 165、Level 1=53、Level 2=62、Level 3=50”，说的是 validation split，不是全集。这不是错误，但报告里必须写 split，否则“165 条”和“466 条”会被混为一谈。

### 4.2 三个级别分别难在哪

| 级别 | 大致步骤 | 需要的能力 | 典型任务 |
|---|---|---|---|
| Level 1 | 0–2 步 | 单次搜索、单文件读取、简单计算 | 查一个事实、读一个表格 |
| Level 2 | 3–5 步 | 多源检索、跨文件比较、组合推理 | 对比多个网页、汇总多个附件 |
| Level 3 | 5 步以上 | 长链路规划、工具组合、容错 | 复杂调研、跨格式数据处理 |

级别不是“模型大小”的代理指标。一个 0.6B 模型在 Level 1 上可能靠检索拿到不错的分数，但在 Level 3 上会因为规划能力不足而接近 0。评估报告应该分级报，而不是只报一个总分。

### 4.3 准精确匹配：先把答案变成同一种写法

GAIA 的答案形态很杂：数字、字符串、列表、日期、单位。准精确匹配（Quasi Exact Match）的做法是“先归一化，再精确比较”：

$$
\text{Quasi\_Exact\_Match}(A_{\text{pred}},A_{\text{true}}) =
\begin{cases}
1, & \mathcal{N}(A_{\text{pred}})=\mathcal{N}(A_{\text{true}}) \\
0, & \text{otherwise}
\end{cases}
$$

其中 $\mathcal{N}$ 是归一化函数。正文 12.3.2 给的规则是：

| 类型 | 规则 | 示例 |
|---|---|---|
| 数字 | 去掉千分位逗号、货币符号、百分号 | `$1,234.56` → `1234.56` |
| 字符串 | 转小写、去冠词、去多余空格、去末尾标点 | `The United States.` → `united states` |
| 列表 | 按逗号切分、逐项归一化、按字母排序、重新拼接 | `Paris, London, Berlin` → `berlin,london,paris` |

这套规则能解决大部分格式差异，但有三个盲区：

1. **语义等价**：`42` 和 `forty-two`、`US` 和 `United States`，归一化后仍然不同。
2. **单位换算**：`1 km` 和 `1000 m`，规则里没有单位换算。
3. **列表顺序**：GAIA 的列表有时顺序有意义，但规则统一按字母排序，可能把“步骤顺序”误判为等价。

所以准精确匹配适合“答案短、格式相对固定”的任务；开放式答案仍然需要 LLM Judge 或人工复核。

### 4.4 指标：精确匹配率、分级准确率、下降率

精确匹配率：

$$
\text{Exact Match Rate}
= \frac{1}{N}\sum_{i=1}^{N}
\text{Quasi\_Exact\_Match}(A_{\text{pred},i},A_{\text{true},i})
$$

分级准确率：

$$
\text{Accuracy}_\ell
= \frac{1}{|D_\ell|}
\sum_{i\in D_\ell}
\text{Quasi\_Exact\_Match}(A_{\text{pred},i},A_{\text{true},i})
$$

难度递进下降率：

$$
\text{Drop Rate}_{\ell\to\ell+1}
= \frac{\text{Accuracy}_\ell-\text{Accuracy}_{\ell+1}}
{\text{Accuracy}_\ell}
$$

这个公式在 $\text{Accuracy}_\ell=0$ 时会除以零。工程实现里要么加平滑，要么在分母为 0 时直接报“无法计算”，不要让它变成 `inf` 或 `NaN` 混进报告。

### 4.5 HuggingFace 受限数据集

GAIA 是 gated dataset：先在 HuggingFace 页面接受条款，设置 `HF_TOKEN`，用 `snapshot_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset")` 下载，再读 `2023/<split>/metadata.jsonl`，并把 `file_name` 指向的附件一起传给智能体。正文 12.3.5 的 `repo_id` 没有赋值，实际使用要补；`local_dir_use_symlinks=False` 在新版 `huggingface_hub` 已废弃，只影响 warning。

## 5. LLM Judge 与 Win Rate：把“好不好”变成可比较的数

### 5.1 LLM Judge 的四个维度和三个汇总指标

正文 12.4.4 让评委从四个维度打分（1–5）：

| 维度 | 看什么 | 常见争议 |
|---|---|---|
| 正确性 | 数学逻辑、答案是否准确 | 评委自己算错 |
| 清晰度 | 表述是否清楚、是否易懂 | 偏好短句或长文 |
| 难度匹配 | 是否符合 AIME 中高难度 | 难度是主观的 |
| 完整性 | 步骤是否完整 | 步骤多不等于完整 |

汇总指标：

$$
\text{Average Score}
= \frac{1}{N}\sum_{i=1}^{N}\frac{1}{4}\sum_{d=1}^{4}S_{i,d}
$$

$$
\text{Pass Rate}
= \frac{\left|\{i:\text{Score}_i\ge 3.5\}\right|}{N}
$$

$$
\text{Excellent Rate}
= \frac{\left|\{i:\text{Score}_i\ge 4.5\}\right|}{N}
$$

这三个指标的分母都是 $N$，但阈值是人为选的。3.5 和 4.5 不是“客观标准”，只是把连续分数切成分段。报告里要同时给平均分和分布，否则“通过率 85%”可能掩盖“大部分是 3.5 分、很少 5 分”的事实。

### 5.2 四种偏差，必须主动测

LLM Judge 不是中立的尺子。最常见的偏差有四类：

1. **位置偏差**：把 A 放在前面时评委倾向选 A。测法是把 A/B 交换位置再评一次，统计“两次选择一致”的比例。
2. **长度偏差**：评委倾向给更长的答案更高分，即使内容相同。测法是固定内容、只改变长度，或者计算分数与 token 数的相关系数。
3. **同模型自评偏差**：用 GPT-4o 评 GPT-4o 的输出，会高估自己熟悉的风格。第 12.4 节的示例里，生成模型和评委都写 `gpt-4o`，这个偏差是内置的。
4. **评分标准漂移**：同一个评委在不同批次里对“4 分”的理解会变。测法是把一批锚点样本混进每个批次，看锚点分数是否稳定。

一个实用的校准流程：

```text
人工标 30–50 条  ->  算评委与人的一致率  ->  算 Cohen's kappa
    ->  交换 A/B 位置重跑  ->  算位置一致率
    ->  按长度分层看平均分  ->  算长度相关性
    ->  固定锚点样本，跨批次复跑
```

Cohen's kappa 的定义：

$$
\kappa = \frac{p_o-p_e}{1-p_e}
$$

其中 $p_o$ 是观测一致率，$p_e$ 是随机一致的期望。举例：100 条样本，评委和人在 80 条上一致，$p_o=0.8$；两类标签各占一半，$p_e=0.5$，则：

$$
\kappa = \frac{0.8-0.5}{1-0.5}=0.6
$$

0.6 通常被解释为“中等偏好的一致性”，还不足以直接替代人工。若 $p_o=0.9$、$p_e=0.5$，$\kappa=0.8$，才算比较可靠。

### 5.3 Win Rate：成对比较的三种结果

Win Rate 不让评委打绝对分，而是让它在“生成题目 A”和“真题 B”之间选一个：

$$
\text{Win Rate}=\frac{W}{N},\qquad
\text{Loss Rate}=\frac{L}{N},\qquad
\text{Tie Rate}=\frac{T}{N}
$$

其中 $N=W+L+T$，三者相加为 1。这里有两个必须写清楚的口径：

- 分母用 $N$ 还是 $W+L$？如果用 $W/(W+L)$，平局被排除，胜率会更高；如果用 $W/N$，平局会拉低胜率。
- 平局算不算“不显著”？平局多说明评委分不出差异，不能简单当成 50% 胜率。

正文 12.4.5 的示例是 9 胜、8 负、3 平，$N=20$，胜率 45%。这个数字看起来“接近 50%”，但 20 次比较的 95% Wilson 区间大约是：

$$
[25.8\%,\,65.8\%]
$$

区间包含 50%，所以“45% 与 50% 有差距”这个结论在统计上站不住。若只看胜负、排除平局，$9/17=52.9\%$，Wilson 区间约 $[31.0\%,\,73.8\%]$，同样包含 50%。换句话说：这组数据既不能证明生成题目更差，也不能证明更好。

### 5.4 样本量：想测 5 个点，需要多少条

用正态近似估算比例估计的样本量：

$$
n \approx \frac{z^2\hat p(1-\hat p)}{e^2}
$$

取 $\hat p=0.5$、$z=1.96$：

| 想检测的误差 $e$ | 需要的样本量 $n$ | 读法 |
|---|---|---|
| 10 个百分点 | 96 | 百条级别 |
| 5 个百分点 | 384 | 四百条级别 |
| 3 个百分点 | 1068 | 千条级别 |
| 1 个百分点 | 9604 | 万条级别 |

这就是为什么“20 次对比”只能看方向，不能下强结论。也是为什么 BFCL 的 400 条 `simple_python` 比 5 条抽样可信得多：不是因为 400 条一定代表所有能力，而是因为它的随机误差小一个数量级。

### 5.5 评估成本也要算

一次 LLM Judge 调用的 token 大致是：

$$
T_{\text{judge}} \approx T_{\text{system}}+T_{\text{problem}}+T_{\text{answer}}+T_{\text{solution}}+T_{\text{output}}
$$

假设一条题目 500 token、解答 300 token、系统提示 200 token、输出 100 token，则单次约 1100 token。30 条题目约 33k token；1000 条约 1.1M token。Win Rate 每次比较要放两条题目，单次约 1800–2500 token，20 次约 40k–50k token。把“评估成本”写进报告，才能解释为什么不能每改一版都跑全量。

## 6. 代码勘误

行号以仓库当前版本为准。这一节的顺序按“会不会直接导致错误结论”排列。

| 编号 | 位置 | 问题 | 建议 |
|---|---|---|---|
| E1 | `code/chapter12/README.md:25` | 安装版本写 `0.2.3` | 与正文 `docs/chapter12/...:150` 的 `0.2.7` 统一 |
| E2 | `code/chapter12/README.md:16`、`:17` | 08/09 对应章节号错位 | 08 对应 12.4.4，09 对应 12.4.5 |
| E3 | `docs/chapter12/...:346` | 安装命令写 `pip install bfcl` | 官方包是 `bfcl-eval`，`bfcl` 是另一个项目 |
| E4 | `docs/chapter12/...:350` | 用 `--model-result-path` | 当前 CLI 用 `--model` + `--result-dir` 或 `BFCL_PROJECT_ROOT` |
| E5 | `docs/chapter12/...:879` | `run(self, parameters)` | 与 12.2.5 的 `run(agent=..., category=...)` 不一致 |
| E6 | `docs/chapter12/...:857` | `_args_to_ast` 只做 `repr(v)` | 无法实现正文说的 `2+3` 等价 `5` |
| E7 | `docs/chapter12/...:792` | `re.search(r'\{.*\}')` 贪婪匹配 | 多个 JSON 对象会解析失败 |
| E8 | `docs/chapter12/...:1639` | 先按逗号切列表，再去千分位 | `1,000` 永远不会变成 `1000` |
| E9 | `code/chapter12/04_run_bfcl_evaluation.py:254` | 默认模型名写死 `Qwen/Qwen3-8B` | 与 `HelloAgentsLLM()` 实际模型脱节 |
| E10 | `code/chapter12/04_run_bfcl_evaluation.py:148` | 把 `/` 换成 `_` 建结果目录 | 与官方 `--model Qwen/Qwen3-8B` 的目录约定要对齐 |
| E11 | `code/chapter12/03_bfcl_custom_evaluation.py:19` | 相对路径 `./temp_gorilla` | 从仓库根目录运行会找不到数据 |
| E12 | `code/chapter12/07_data_generation_complete_flow.py:24`、`:26` | 路径指向不存在的 `../HelloAgents`，且以包方式导入 | 改为已安装包，或从 `data_generation` 目录运行 |
| E13 | `code/chapter12/08_data_generation_llm_judge.py:20`、`:42`、`:67` | 路径不存在、模型写死、读 `feedback` | 统一环境变量、模型和返回字段 |
| E14 | `code/chapter12/09_data_generation_win_rate.py:49`、`:55`、`:65` | `AIDataset()` 默认加载生成数据，构造与调用签名和正文不一致 | 对照 12.4.5 的 `evaluate_win_rate` 接口 |
| E15 | `code/chapter12/data_generation/aime_generator.py:203` | 正则把 `\frac` 当合法转义，静默损坏 LaTeX | 改为先扫描未转义反斜杠，或让模型输出双反斜杠 |
| E16 | `code/chapter12/data_generation/run_complete_evaluation.py:26` | `from aime_generator import ...` 只在脚本目录可导入 | 改成相对导入或包内导入 |

### E1/E2：README 和正文不是同一版

`code/chapter12/README.md` 第 25 行写：

```bash
pip install hello-agents[evaluation]==0.2.3
```

正文第 150 行写的是 `0.2.7`。评估模块的类名、返回字段、CLI 参数在不同版本之间改过；按 README 装 0.2.3，再照正文跑 0.2.7 的代码，很容易遇到 `ImportError` 或字段缺失。报告里应记录实际安装版本，而不是只写“hello-agents”。

README 的章节映射也错位了：第 16 行把 `08_data_generation_llm_judge.py` 标成 12.4.3，第 17 行把 `09_data_generation_win_rate.py` 标成 12.4.4。正文里 12.4.3 是题目生成器，12.4.4 才是 LLM Judge，12.4.5 才是 Win Rate。按 README 找代码会找错一节。

### E3/E4：BFCL 的安装和 CLI 都写错了

正文第 346 行写 `pip install bfcl`。官方的包名是 `bfcl-eval`，PyPI 上的 `bfcl` 是另一个无关项目；官方 README 专门提醒过这一点。装错包后，命令行里可能根本没有 `bfcl`，或者版本不匹配。

正文第 350 行用：

```bash
bfcl evaluate --model-result-path ./results.json --test-category simple_python
```

但同一章第 495 行、以及当前官方 CLI 用的是：

```bash
bfcl evaluate --model Qwen/Qwen3-8B --test-category simple_python --partial-eval
```

官方 CLI 从 `result/<model>/` 读结果，不是从一个 `--model-result-path` 文件读。两个写法至少有一个是过时的；以 `bfcl evaluate --help` 和实际安装版本为准。这个错误会直接导致“评估跑不起来”，不是小问题。

### E5：Tool 的 `run` 签名前后不一致

正文 12.2.5 定义：

```python
def run(self, parameters: Dict[str, Any]) -> str:
```

但同一节的调用示例是：

```python
results = bfcl_tool.run(agent=agent, category="simple_python", max_samples=5)
```

一个要求传一个字典，一个要求传关键字参数。如果实现真的是 `run(self, parameters)`，上面的调用会报 `TypeError`；如果实现支持关键字参数，那么定义就是错的。文档里必须选一种，并在所有示例里保持一致。

### E6：AST 并没有做常量折叠

正文第 242 行说 `f(x=2+3)` 等价于 `f(x=5)`，第 840 行也把“识别等价表达式”列为 AST 匹配的优势。但第 857 行的实现是：

```python
code = f"func({', '.join(f'{k}={repr(v)}' for k, v in args.items())})"
tree = ast.parse(code)
```

`repr(v)` 只把 Python 值变成字面量。JSON 里的 `2+3` 只能是字符串 `"2+3"`，`repr` 后是 `'2+3'`，和 `5` 的 AST 不同；如果模型输出的是字符串 `"5"`，`repr` 后是 `'5'`，也和数字 `5` 不同。也就是说，这段代码能处理“参数顺序不同”“字符串引号不同”，但处理不了“表达式等价”和“字符串数字与数字等价”。

更麻烦的是字典和列表：`repr({"a":1,"b":2})` 与 `repr({"b":2,"a":1})` 的键顺序不同，`ast.dump` 也不同；但语义上它们应该等价。要真正实现正文承诺的等价性，需要：

1. 对字符串做类型推断（能转数字就转数字）；
2. 对表达式做 `ast.parse` + 常量折叠（`ast.literal_eval` 或自定义 evaluator）；
3. 对字典按键排序，对列表按需排序；
4. 对多调用做集合匹配，而不是列表顺序匹配。

否则“AST 匹配”只是“带语法解析的字符串匹配”，并没有比字符串匹配聪明多少。

### E7：贪婪正则会吞掉多个 JSON 对象

第 792 行：

```python
json_match = re.search(r'\{.*\}', response, re.DOTALL)
```

`.*` 是贪婪的。如果模型输出：

```text
{"name": "f", "arguments": {"a": 1}}
{"name": "g", "arguments": {"b": 2}}
```

正则从第一个 `{` 匹配到最后一个 `}`，拿到的是两个对象拼在一起的字符串，`json.loads` 直接失败。即使外层是数组 `[{...},{...}]`，正则也会丢掉方括号，只留下 `{...},{...}`，同样不是合法 JSON。

修法不是把 `.*` 改成 `.*?` 就完事，而是：

1. 优先解析整个响应；
2. 用 `json.JSONDecoder().raw_decode` 从每个 `{` 位置尝试解码；
3. 支持 JSON 数组和 JSONL；
4. 最后才回退到代码块解析。

### E8：GAIA 的数字归一化被列表分支截胡

正文第 1639 行的逻辑是：

```python
if ',' in answer:
    parts = [self._normalize_single_answer(p.strip()) for p in answer.split(',')]
    parts.sort()
    return ','.join(parts)
else:
    return self._normalize_single_answer(answer)
```

它先判断“有没有逗号”，有就按列表切。于是 `"1,000"` 被切成 `["1", "000"]`，排序后拼回 `"1,000"`，第 1661 行的 `re.sub(r'(\d),(\d)', ...)` 根本没有机会执行。正文第 1053 行说 `1,000` 会归一化成 `1000`，实现和说明不一致。

修法是把“数字千分位”与“列表分隔符”分开判断：先尝试整体解析为数字（去掉货币符号、百分号、千分位），失败后再按列表处理；或者要求列表用分号分隔。否则 `1,234.56`、`1,000,000` 这类答案会被误判为列表。

### E9/E10：模型名和目录名对不上

`04_run_bfcl_evaluation.py` 第 86 行用 `HelloAgentsLLM()` 从环境变量创建模型，第 254 行却把 `--model-name` 的默认值写死为 `Qwen/Qwen3-8B`。这意味着：

- 你实际用的是 `Qwen3-0.6B`，导出的结果却被标成 `Qwen3-8B`；
- 排行榜上的分数和你的模型没有关系；
- 换模型时如果忘了传 `--model-name`，报告会静默错标。

第 148 行还把模型名里的 `/` 换成 `_` 来建目录，而官方 CLI 用 `--model Qwen/Qwen3-8B` 定位结果。两边只要一边做 sanitize、一边不做，`bfcl evaluate` 就会找不到 `result/Qwen/Qwen3-8B/...`。修法是：模型名只从环境变量或显式参数来，目录名用官方 CLI 的规则，不要自己发明。

### E11/E12：路径问题会让脚本“看起来能跑”

`03_bfcl_custom_evaluation.py:19` 用 `./temp_gorilla/...`，这是相对当前工作目录的路径；从仓库根目录运行，它会找 `仓库根/temp_gorilla`，而不是 `code/chapter12/temp_gorilla`。`04` 用的是 `project_root / "temp_gorilla"`，两者行为不同。

`07_data_generation_complete_flow.py:24` 把 `../HelloAgents` 插入 `sys.path`，但仓库的 `code/` 下没有这个目录；第 26 行又从 `data_generation.run_complete_evaluation` 导入，而 `run_complete_evaluation.py:26` 用的是 `from aime_generator import AIMEGenerator`。以包方式导入时，`aime_generator` 不是顶层模块，会报 `ModuleNotFoundError`。要么把导入改成 `from .aime_generator import ...`，要么明确要求从 `data_generation/` 目录运行。

### E13：LLM Judge 示例的模型和字段都写死

`08_data_generation_llm_judge.py:42` 写 `HelloAgentsLLM(model_name="gpt-4o")`，完全忽略环境变量；第 67 行读 `result['feedback']`，而正文 12.4.4 的评分提示词要求输出 `comments`。如果 `LLMJudge` 严格按提示词返回，`feedback` 这个键不存在，脚本会在打印评语时 `KeyError`。

这类错误在评估代码里特别危险：你可能以为“评估跑完了”，其实只跑完了前几条，后面被异常吞掉。建议在评估循环里显式校验返回字段，并把失败样本单独记下来，而不是让整个 batch 中断。

### E14：Win Rate 的接口和正文不是一套

正文 12.4.5 的写法是：

```python
evaluator = WinRateEvaluator(llm=self.llm, judge_model=params.get("judge_model", "gpt-4o"))
results = evaluator.evaluate_win_rate(gen_problems, ref_problems, num_comparisons=...)
```

`09_data_generation_win_rate.py` 的写法是：

```python
dataset = AIDataset()
reference_problems = dataset.load()
evaluator = WinRateEvaluator(llm=llm, reference_problems=reference_problems)
results = evaluator.evaluate(generated_problems=generated_problems, num_comparisons=20)
```

三个不一致：

1. `AIDataset()` 的默认 `dataset_type` 是 `generated`，不是 `real`；注释说“加载 AIME 真题”，实际会走生成数据分支，`data_path` 为 `None` 时可能直接报错。
2. `WinRateEvaluator` 的构造参数是 `reference_problems`，正文是 `judge_model`。
3. 方法名是 `evaluate`，正文是 `evaluate_win_rate`。

这不是“风格差异”，而是会导致脚本跑不起来的接口漂移。评估代码尤其要锁版本，否则报告无法复现。

### E15：LaTeX 修复正则会把 `\frac` 变成控制字符

`aime_generator.py:203`（正文第 2080 行同样）用：

```python
fixed_json_str = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', json_str)
```

它的意图是“把未转义的反斜杠变成双反斜杠”。但负向前瞻里包含了 `f`、`n`、`t`、`b`、`r`、`u`，这些在 JSON 里都是合法转义。于是：

| 原始 LaTeX | JSON 解析结果 | 后果 |
|---|---|---|
| `\frac{1}{2}` | 换页符 + `rac{1}{2}` | 公式静默损坏 |
| `\theta` | 制表符 + `heta` | 变量名丢失 |
| `\beta` | 退格符 + `eta` | 文本出现控制字符 |
| `\rho` | 回车 + `ho` | 排版错乱 |
| `\nabla` | 换行 + `abla` | 公式断行 |

它不会抛异常，所以最难发现：数据“生成成功”了，但 LaTeX 已经被破坏。正确做法是先让模型输出双反斜杠，或者在解析前用更精确的扫描器区分“JSON 合法转义”和“LaTeX 命令”，并对 `\f`、`\n`、`\t`、`\b`、`\r` 开头的命令做特殊处理。

### E16：包内导入和脚本导入只能二选一

`run_complete_evaluation.py:26` 写 `from aime_generator import AIMEGenerator`。直接运行 `python data_generation/run_complete_evaluation.py` 时，脚本目录在 `sys.path[0]`，这行能工作；但 `07_data_generation_complete_flow.py` 以 `data_generation.run_complete_evaluation` 导入时，`aime_generator` 不在顶层，导入失败。

修法有两种：

- 统一用相对导入：`from .aime_generator import AIMEGenerator`，并要求以模块方式运行；
- 统一用绝对导入：`from data_generation.aime_generator import AIMEGenerator`，并在仓库根目录运行。

不要同时支持“脚本运行”和“包导入”而只写一种导入，否则总有一边是坏的。

## 7. 把评估接进自己的项目

### 7.1 先选能力，再选基准

| 你想回答的问题 | 优先用的评估 | 不要用 |
|---|---|---|
| 函数调用对不对 | BFCL 的 AST/可执行匹配 | 字符串完全相等 |
| 开放世界任务能不能做完 | GAIA 的分级准确率 | 单一总分 |
| 生成题目质量好不好 | LLM Judge + Win Rate + 人工抽检 | 只看平均分 |
| 新版本有没有退化 | 固定回归集 + 置信区间 | 每次换一批样本 |
| 评委靠不靠谱 | 人工标注 + kappa + 位置交换 | 只看评委自评 |

### 7.2 一份评估报告的最小字段

| 字段 | 为什么必须写 |
|---|---|
| 模型名与版本 | 同名模型不同 checkpoint 结果不同 |
| 数据集与 split | 165 和 466 不能混 |
| 样本量 | 5 条和 400 条的结论强度不同 |
| 随机种子与温度 | 生成式评估必须可复现 |
| 评委模型与提示词版本 | LLM Judge 的分数依赖提示词 |
| 指标定义与分母 | 胜率用 $W/N$ 还是 $W/(W+L)$ |
| 置信区间 | 点估计会误导 |
| 成本 | token、调用次数、人工小时 |
| 失败样本 | 比总分更能指导下一步 |

### 7.3 回归评估的阈值

不要设“准确率必须 100%”，那只会让团队学会绕过评估。更合理的做法是：

- 用最近一个稳定版本做基线；
- 记录基线的均值和标准差；
- 新版本低于基线 2 个标准差才告警；
- 同时看分级指标，防止“总分不变、Level 3 崩了”；
- 对 LLM Judge 的分数，先做校准再设阈值。

## 8. 练习

### 练习 1：构造 10 条“函数名对、参数错”的 BFCL 样本

目标：理解 accuracy 和 parameter accuracy 的差别。

步骤：

1. 写 10 条简单函数调用，函数名都正确，其中 5 条参数名错、3 条参数值错、2 条完全正确。
2. 用字符串完全相等算一遍 accuracy。
3. 用参数级匹配算一遍 parameter accuracy。
4. 对比两个数字，解释差距来自哪里。

验收标准：能说出“accuracy 把哪些错误合并成了 0”，并给出一个只看 parameter accuracy 会误判的例子。

### 练习 2：找 5 个准精确匹配的失败案例

目标：理解归一化规则的边界。

步骤：

1. 准备 20 组答案，覆盖数字、字符串、列表、单位、日期。
2. 按正文规则实现 `_normalize_answer`。
3. 找出至少 5 组“人认为等价、归一化后不等”或“人认为不等、归一化后相等”的案例。

验收标准：每个失败案例都能指出是哪一条规则导致的；至少有一个是 `1,000` 被当成列表的案例。

### 练习 3：算三个置信区间

目标：不再被“100% 准确率”骗。

步骤：

1. 用 Wilson 公式计算 3/5、5/5、45/100 的 95% 区间。
2. 用正态近似再算一遍，比较两者差异。
3. 对 45/100 判断“是否显著低于 50%”。

验收标准：能手算 5/5 的下界约 56.6%；能解释为什么 45/100 的区间包含 50%，因此不能下“显著更差”的结论。

### 练习 4：做一次 20 条 LLM Judge 校准

目标：把“评委靠不靠谱”变成数字。

步骤：

1. 人工给 20 条答案打 1–5 分。
2. 让同一个评委模型评一遍，再交换 A/B 顺序评一遍。
3. 算评委与人的一致率、Cohen's kappa、位置一致率。
4. 按答案长度分成短、中、长三组，看平均分是否随长度上升。

验收标准：给出一张表，至少包含一致率、kappa、位置一致率和长度分组均值；能指出评委最明显的偏差是哪一种。

## 9. 参考

1. Hello-Agents 第 12 章《智能体性能评估》，本仓库 `docs/chapter12/第十二章 智能体性能评估.md`。
2. Hello-Agents 第 12 章示例代码，本仓库 `code/chapter12/`。
3. Patil, S. G., et al. Gorilla: Large Language Model Connected with Massive APIs. arXiv:2305.15334.
4. BFCL 官方仓库与 `bfcl-eval` 文档：数据格式、`bfcl generate`、`bfcl evaluate`、`--partial-eval`。
5. Mialon, G., et al. GAIA: a benchmark for General AI Assistants. arXiv:2311.12983.
6. GAIA 数据集页面与 HuggingFace gated dataset 访问说明。
7. Zheng, L., et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.（位置偏差、长度偏差、同模型自评偏差）
8. Cohen, J. A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement, 1960.（kappa）
9. Wilson, E. B. Probable Inference, the Law of Succession, and Statistical Inference. JASA, 1927.（Wilson 区间）
10. 本仓库《实践指南：环境、密钥与最小可跑闭环》，用于环境变量、密钥和最小闭环的约定。
