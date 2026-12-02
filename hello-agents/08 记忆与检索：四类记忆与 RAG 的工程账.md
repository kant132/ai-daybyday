# 第 8 章：记忆与检索——四类记忆与 RAG 的工程账

> **对应 hello-agents**：`docs/chapter8/第八章 记忆与检索.md`（2079 行）+ `code/chapter8/01`–`11`；框架实现以 `hello-agents 0.2.9` 为准
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §2（RAG 流水线、切分、检索、失败模式）、§1（评测口径）
>
> **对应 Base LLM**：`../base-llm/02 文本表示与词向量.md` §4（词向量与相似度）、`../base-llm/04 注意力机制与 Transformer.md` §7（上下文与 KV cache 成本）
>
> **一句话**：记忆解决“系统下次还能不能认出这件事”，RAG 解决“模型不知道的东西去哪里查”。两者共用 embedding 和向量库，但生命周期、写入责任和失败模式完全不同；把它们都叫“记忆”是本章最大的概念债。

---

## 1. 这一章在课程里的位置

第 7 章把 Agent 拆成 LLM、工具、注册表、生命周期；第 8 章开始给它加**跨轮次、跨会话的状态**。这个状态不是“多存一点文本”，而是三个新问题：

| 问题 | 没记忆时 | 有记忆后 |
| --- | --- | --- |
| 同一用户第二次来 | 从零开始 | 要认出“他是谁、上次做到哪” |
| 知识超出训练集 | 只能幻觉或拒答 | 要检索、引用、标注来源 |
| 上下文窗口不够 | 直接截断 | 要决定“留什么、丢什么、怎么压缩” |

所以本章处在一个夹层：**向下依赖第 7 章的工具契约，向上给第 9 章提供候选上下文**。

```text
ch7 框架（Tool / Registry / Agent）
        ↓ 提供 memory_tool、rag_tool
ch8 记忆与检索（状态与外部知识）
        ↓ 提供 candidates + score
ch9 上下文工程（预算、装配、压缩）
        ↓ 提供最终 prompt
ch12 评估（命中率、答案正确率、成本）
```

一个常见误解是“记忆做完了，上下文问题就解决了”。实际相反：**记忆系统只负责把候选找出来，是否塞进 prompt、塞多少、按什么顺序塞，是第 9 章的事**。本章的 `MemoryTool.search` 和 `RAGTool.search` 返回的是字符串，不是“已经可用的上下文”。

---

## 2. 概念主线：四种记忆不是四个类，而是四种生命周期

正文把记忆分成工作、情景、语义、感知四类。初读容易把它理解成四个并列的类；从工程角度看，它们其实是**四个不同的“存储介质 + 保留策略 + 检索方式”组合**。

| 类型 | 回答的问题 | 介质 | 写入时机 | 读取时机 | 淘汰方式 |
| --- | --- | --- | --- | --- | --- |
| 工作记忆 | 当前这轮在聊什么 | 进程内存 | 每轮对话 | 每轮 | TTL + 容量 + token 上限 |
| 情景记忆 | 某天发生了什么 | SQLite + 向量库 | 事件完成时 | 按时间/会话/语义 | 时间衰减 + 重要性 |
| 语义记忆 | 世界上的事实/概念 | 图数据库 + 向量库 | 抽取实体关系后 | 语义 + 图关系 | 冲突合并、低置信删除 |
| 感知记忆 | 图/音频里有什么 | 按模态分集合的向量库 | 文件入库时 | 同模态/跨模态 | 按模态 TTL 或容量 |

### 2.1 工作记忆：不是“短期记忆”，是“当前栈”

工作记忆的关键不是“存得少”，而是**它的生命周期和一次任务绑定**。任务结束，它就应该被清掉；进程重启，它本来就应该消失。把它持久化到磁盘，反而会让下一次会话带着上一次的临时变量。

正文的实现里，工作记忆是纯内存列表，带 TTL 和容量上限。这个选择是对的：**工作记忆负责“当前任务的临时状态”，不负责“用户是谁”**。用户身份、长期偏好应该进情景或语义记忆。

### 2.2 情景记忆：事件日志，不是聊天记录

情景记忆存的是“在什么时间、什么会话、发生了什么”。它和聊天记录的区别是：

- 聊天记录是原始流水，按顺序追加；
- 情景记忆是**已经切分的事件**，带 `session_id`、`timestamp`、`importance`，可以按时间范围过滤，也可以按语义检索。

这也解释了它为什么需要 SQLite + 向量库两套存储：**结构化过滤**（时间、会话、用户）走 SQL，**语义相似**走向量。只用向量库会丢失“只要上周的”这种约束；只用 SQL 又无法处理“意思相近但用词不同”。

### 2.3 语义记忆：知识图谱是可选加重，不是必需

正文用 Neo4j + Qdrant 做语义记忆，容易让人以为“语义记忆必须上图数据库”。实际不是。语义记忆的核心是**把非结构化文本抽成可复用的事实**，图只是让“实体—关系—实体”可查询。如果你的场景只是“记住用户说过喜欢 Python”，一条带标签的向量记录就够了；只有当你需要“A 的上级的上级是谁”这类多跳问题时，图才划算。

图数据库的代价很硬：实体抽取要 LLM 或 NLP 模型，关系清洗要规则，图 schema 会随业务变化。**没有多跳查询需求时，不要为了“架构完整”上 Neo4j。**

### 2.4 感知记忆：按模态分库，不要混在一个向量空间

感知记忆处理图、音频、文本。正文的做法是按模态建独立 collection，每个模态用自己的编码器。这是工程上最稳的选择：CLIP 的图像向量和文本 embedding 的维度、语义空间都不一致，混在一个 collection 里做相似度，结果不可解释。

跨模态检索（用文字搜图）需要专门的对比学习模型，不是“把两个向量都归一化再点积”就能解决的。正文提到“统一向量空间”，但在实现上仍是按模态编码；读的时候要把**能力描述**和**已实现能力**分开。

### 2.5 RAG 不是记忆：它是“只读的外部知识”

| 维度 | 记忆 | RAG |
| --- | --- | --- |
| 数据来源 | Agent 自己产生 | 外部文档/知识库 |
| 写入者 | Agent/工具 | 入库 pipeline |
| 生命周期 | 随会话/事件变化 | 随文档版本变化 |
| 主要失败 | 记错、记重、忘不掉 | 切错、召回不到、引用错 |
| 更新代价 | 低 | 高（要重切、重嵌入） |
| 是否要“忘” | 要 | 通常不要，要版本化 |

把 RAG 当记忆会导致两个错误：一是每次对话都往知识库里写“用户说……”，污染检索；二是以为“检索到了”就等于“记住了”，下次还要再检。

---

## 3. 机制拆解

### 3.1 写入路径：先决定“这条信息属于谁”

一条信息进来，先问三个问题：

1. **它只对当前任务有效吗？** 是 → 工作记忆。
2. **它描述一次发生过的交互吗？** 是 → 情景记忆，必须带 `session_id` 和时间。
3. **它描述一个可复用的事实/偏好/概念吗？** 是 → 语义记忆，必要时抽实体。
4. **它是文件/图/音频吗？** 是 → 感知记忆，先落原始文件，再编码。

这个判断不应该完全交给 LLM。工程上更稳的做法是**工具入口分流**：`MemoryTool.add` 显式接收 `memory_type`，调用方根据业务语义决定；LLM 只负责填内容，不负责选类型。否则模型会把“用户今天说想吃火锅”写成语义记忆，第二天还在推荐火锅。

### 3.2 检索评分：三个公式，三种偏差

正文给出三套评分：

工作记忆：

$$s_{\text{work}}=\bigl(0.7\,s_{\text{tfidf}}+0.3\,s_{\text{kw}}\bigr)\cdot d(t)\cdot(0.8+0.4\,i)$$

情景记忆：

$$s_{\text{epi}}=\bigl(0.8\,s_{\text{vec}}+0.2\,r(t)\bigr)\cdot(0.8+0.4\,i)$$

语义记忆：

$$s_{\text{sem}}=\bigl(0.7\,s_{\text{vec}}+0.3\,s_{\text{graph}}\bigr)\cdot(0.8+0.4\,i)$$

其中 $i\in[0,1]$ 是重要性，$d(t)$、$r(t)$ 是时间衰减/近因性。

三个公式有两个共同问题：

**第一，分数没有归一化。** $0.8+0.4i$ 的范围是 $[0.8,1.2]$，所以最终分数可以大于 1。这本身不是错，但**不能跨类型比较**。工作记忆的 0.9 和情景记忆的 1.1 不代表后者更相关，只代表两套量纲不同。如果第 9 章把不同来源的包放在一起排序，必须先做归一化或分层排序。

**第二，时间衰减的尺度是拍脑袋的。** 正文用 24 小时作为衰减尺度，但“记住用户上周的偏好”和“记住五分钟前的工具结果”需要完全不同的半衰期。工程上应该把半衰期做成配置，而不是写死。

一个可操作的修法是：

$$s'=\frac{s-s_{\min}}{s_{\max}-s_{\min}},\qquad s_{\max}=\max_{x\in C}s(x)$$

在**同一次检索的候选集 $C$** 内做 min-max 归一化，再跨来源合并。不要用全局常数，因为候选集每次都在变。

### 3.3 遗忘：三种策略要分开用

正文提到基于重要性、基于时间、基于容量三种遗忘策略。它们的适用对象不同：

| 策略 | 适合 | 不适合 | 典型参数 |
| --- | --- | --- | --- |
| 重要性阈值 | 语义记忆 | 工作记忆（还没判断重要性） | $i<0.3$ 且 30 天未访问 |
| 时间衰减 | 情景记忆 | 法规/合同等长期事实 | 半衰期 7–30 天 |
| 容量淘汰 | 工作记忆 | 情景记忆（会丢证据） | 10 条 / 2000 token |

**容量淘汰一定要有“保护位”。** 最低优先级淘汰会把刚写入、还没被访问过的新记忆先删掉，因为它的访问次数是 0。正确做法是给新记忆一个冷启动保护期，或者按“新近性 + 重要性 + 访问频率”的综合分淘汰。

### 3.4 RAG 的五段流水线

```text
文档 → MarkItDown 转 Markdown → 按标题/段落切 → 按 token 合并
     → embedding → 向量库 → top-k 召回 → rerank → 拼 prompt
```

每一段都有独立的失败模式：

| 阶段 | 失败模式 | 症状 | 排查 |
| --- | --- | --- | --- |
| 转换 | PDF 表格/公式丢失 | 检索到空段落 | 看 Markdown 中间产物 |
| 切分 | 标题与正文被切断 | 召回片段缺上下文 | 打印 chunk 的 heading_path |
| 嵌入 | 维度不一致/模型换版 | 相似度全低或报错 | 记录模型名与维度 |
| 召回 | top-k 太小/过滤太严 | 答案在库里但检不到 | 先去掉 where 再试 |
| 生成 | 引用错/超上下文 | 答案对但来源假 | 要求输出 chunk_id |

正文的 Markdown 结构感知切分是这一章最值得抄的部分：先按 `#` 标题分层，再按空行切段落，最后按 token 合并。它比“固定 500 字切一刀”更能保持语义边界。但要注意：**标题本身要写进 chunk 的元数据，不要只留在正文里**，否则检索时模型看不到“这一段属于哪一节”。

### 3.5 四类记忆的落位表

| 记忆类型 | 放哪里 | 怎么查 | 什么时候删 |
| --- | --- | --- | --- |
| 工作记忆 | 进程内列表/Redis，键为 `session_id` | 当前会话内按关键词/TF-IDF，取最近 $k$ 条 | 任务结束、TTL 到期、超过容量 |
| 情景记忆 | SQLite 存事件行，Qdrant 存向量 | 先按 `user_id`/时间/Session 过滤，再向量召回 | 超过保留期、重要性低于阈值、用户删除 |
| 语义记忆 | 图库存实体关系，向量库存文本 | 向量召回 + 图多跳扩展，合并排序 | 事实被新版本覆盖、置信度低、来源撤销 |
| 感知记忆 | 原文件存对象存储，向量按模态分 collection | 同模态编码后检索；跨模态用对齐模型 | 原文件删除、模态级 TTL、容量淘汰 |
| RAG 知识 | 文档库 + 向量库，按 `namespace` 隔离 | 向量召回 + 元数据过滤 + rerank | 文档下架、版本替换（不要原地删） |

这张表最重要的列是最后一列。**没有删除策略的记忆系统，半年后一定变成噪声库**；而噪声库的检索效果会比没有记忆更差，因为它会把不相关的旧事塞进 prompt。

---

## 4. 代码核对与勘误

以下以仓库代码和 `hello-agents 0.2.9` 的实际实现为准。正文与代码冲突时，两边都列，并给出判断。

### 4.1 容量与 TTL 的默认值对不上

正文写工作记忆“默认 50 条、60 分钟”：

- `docs/chapter8/第八章 记忆与检索.md:716`：`容量有限（默认50条）`
- `docs/chapter8/第八章 记忆与检索.md:723`：`self.max_age_minutes = config.working_memory_ttl or 60`

0.2.9 的实际默认值是 10 条、2000 token、120 分钟：

- `hello_agents/memory/base.py:39`：`working_memory_capacity: int = 10`
- `hello_agents/memory/base.py:40`：`working_memory_tokens: int = 2000`
- `hello_agents/memory/base.py:41`：`working_memory_ttl_minutes: int = 120`
- `hello_agents/memory/types/working.py:33`：读取的是 `working_memory_ttl_minutes`

**判断**：以 0.2.9 为准。正文的 50/60 是旧版或示意值。更严重的是字段名也不一致：正文写 `config.working_memory_ttl`，实际字段是 `working_memory_ttl_minutes`。如果读者照正文写配置，`working_memory_ttl` 会被 Pydantic 忽略或报错，TTL 仍然是 120 分钟。

**修法**：显式传 `MemoryConfig(working_memory_capacity=..., working_memory_ttl_minutes=...)`，并在启动日志里打印实际生效值。

### 4.2 `MemoryTool` 没有 `execute`，`run("stats")` 会崩

正文多处用 `memory_tool.execute("search", ...)` 或 `run("add", ...)` 这种“位置参数”写法。0.2.9 的 `MemoryTool` 只有一个入口：

- `hello_agents/tools/builtin/memory_tool.py:53`：`def run(self, parameters: Dict[str, Any]) -> str`
- `hello_agents/tools/base.py` 中没有 `execute` 方法

仓库代码里也有同样的错误：

- `code/chapter8/03_WorkingMemory_Implementation.py:254`：`final_stats = self.memory_tool.run("stats")`

`run` 内部第一行是 `parameters.get("action")`，传字符串会触发 `AttributeError: 'str' object has no attribute 'get'`。这不是“结果不对”，是直接崩。

**判断**：以 0.2.9 的 `run(dict)` 为准。正文的 `execute(...)` 是早期 API 或不存在的接口。

**修法**：统一写成 `run({"action": "stats"})`；如果要在自己的代码里兼容旧写法，包一层适配器，不要在业务代码里散落两种调用。

### 4.3 `MemoryTool.run` 会丢掉大部分元数据

这是本章最隐蔽的坑。正文 8.4.2 说“通过 `session_id` 隔离每个用户的 PDF 知识库”，代码也传了：

- `code/chapter8/11_Q&A_Assistant.py:80-82`：`event_type="document_loaded"`、`session_id=self.session_id`

但 0.2.9 的 `MemoryTool.run` 在 `add` 分支只转发五个字段：

- `hello_agents/tools/builtin/memory_tool.py:69-74`：`content`、`memory_type`、`importance`、`file_path`、`modality`

`session_id`、`event_type`、`concept`、`topic` 等键**不会进入 `MemoryItem.metadata`**。`_add_memory` 内部会自己生成一个 `session_id`（`memory_tool.py:165-176`），也就是说：**调用方传的会话 ID 被静默替换成工具自己的会话 ID**。

**影响**：正文里所有“按 session 检索”“按 event_type 过滤”的例子，在 0.2.9 上都不成立。情景记忆会混在一起，跨用户隔离失效。

**修法**：要么在 `MemoryTool` 外层自己维护 `user_id/session_id` 过滤，要么给框架提 PR，把 `metadata` 作为显式参数透传。不要相信“传了就会存”。

### 4.4 `RAGTool` 的 `rag_namespace` 在 `run` 里被忽略

正文 8.4.2 的核心卖点是“每个用户一个 namespace”：

- `docs/chapter8/第八章 记忆与检索.md:1710`：`self.rag_tool = RAGTool(rag_namespace=f"pdf_{user_id}")`
- `docs/chapter8/第八章 记忆与检索.md:1728`：声称通过 `rag_namespace` 实现隔离

但 0.2.9 的 `RAGTool.run` 在 `add_document`/`ask`/`search` 分支里用的是：

- `hello_agents/tools/builtin/rag_tool.py:129`：`namespace=parameters.get("namespace", "default")`
- `hello_agents/tools/builtin/rag_tool.py:149`：`namespace=parameters.get("namespace", "default")`

它**没有回退到 `self.rag_namespace`**。也就是说，构造时传的 `rag_namespace` 只影响初始化时创建的那个 pipeline，`run` 调用如果不显式带 `namespace`，仍然落到 `"default"`。

仓库代码正好踩了这个坑：

- `code/chapter8/11_Q&A_Assistant.py:37`：构造时传了 `rag_namespace=f"pdf_{user_id}"`
- `code/chapter8/11_Q&A_Assistant.py:66-71`、`120-126`：调用 `run` 时没有传 `namespace`

**判断**：以 0.2.9 代码为准。正文的“构造即隔离”是错的。

**修法**：每次 `run` 都显式传 `namespace`；或者继承 `RAGTool` 覆盖 `run`，把默认值改成 `self.rag_namespace`。

### 4.5 `enable_mqe` / `enable_hyde` 是无效参数

正文 8.3.5 用两个开关控制 MQE 和 HyDE，仓库代码也传了：

- `code/chapter8/11_Q&A_Assistant.py:128-129`：`enable_mqe`、`enable_hyde`

但 0.2.9 的 `RAGTool.run` 只读 `enable_advanced_search`：

- `hello_agents/tools/builtin/rag_tool.py:357-388`：`enable_advanced_search` 为真时直接写死 `enable_mqe=True, enable_hyde=True`

`parameters.get("enable_mqe")` 和 `parameters.get("enable_hyde")` 从未被读取。**传了也不会报错，只是静默失效**。这比报错更危险，因为调用方以为自己关掉了 HyDE，实际还在多调一次 LLM。

**修法**：要么只传 `enable_advanced_search`，要么改框架让两个开关真正透传。上线前用日志确认实际走了哪条分支。

### 4.6 `RAGTool` 返回字符串，正文却按字典取 `success`

正文 8.4.2 写：

- `docs/chapter8/第八章 记忆与检索.md:1761`：`if result.get("success", False):`

0.2.9 的 `RAGTool.run` 各分支返回的都是格式化字符串（例如 `_add_text` 返回 `f"✅ ..."`、`_search` 返回 `"\n".join(...)`），不是 `dict`。对字符串调用 `.get` 会触发 `AttributeError`。

仓库代码 11 号脚本反而写对了：

- `code/chapter8/11_Q&A_Assistant.py:75-77`：注释明确写“RAG工具返回的是字符串消息”，然后直接标记成功

但它走到了另一个极端：**不管 `run` 返回的是“❌ 添加失败”还是“✅ 成功”，都记 `success: True`**。这是“类型对了，语义错了”。

**修法**：定义明确的返回契约。短期可以在字符串前缀上做判断（`startswith("✅")`），长期应该让工具返回结构化结果，或在 `RAGTool` 外包一层适配器。

### 4.7 分块默认值是 800/100，不是正文的 1000/200

正文多处写 `chunk_size=1000, chunk_overlap=200`：

- `docs/chapter8/第八章 记忆与检索.md:1755-1756`
- `docs/chapter8/第八章 记忆与检索.md:1793-1794`

0.2.9 的默认值是：

- `hello_agents/tools/builtin/rag_tool.py:130-131`：`chunk_size=800`、`chunk_overlap=100`

仓库 11 号脚本显式传了 1000/200，所以它跑的是正文值；但 04 号脚本传的是 800/100，两个示例的行为不一致。**同样的文档，chunk 数会差 15% 左右**，召回和成本都会变。

**修法**：把 chunk 参数写进配置文件，记录到索引元数据；换参数必须重建索引，不要在同一 collection 里混用。

### 4.8 384 维的示例和 DashScope 的 1024 维对不上

正文环境变量写：

- `docs/chapter8/第八章 记忆与检索.md:181`：`QDRANT_VECTOR_SIZE=384`

但同一篇正文的日志又打印 1024 维：

- `docs/chapter8/第八章 记忆与检索.md:262`：`向量维度: 1024`

代码里用 `get_dimension(384)` 取“默认值”，实际会问嵌入器要真实维度：

- `docs/chapter8/第八章 记忆与检索.md:1462`：`dimension = get_dimension(384)`
- `hello_agents/memory/embedding.py:300-303`：`get_dimension(default=384)` 优先返回嵌入器的 `dimension`

DashScope `text-embedding-v3` 返回 1024 维。如果 Qdrant collection 预先按 384 建好，写入 1024 维会报维度不匹配；如果代码做了 pad/truncate（正文 1501-1506 行确实这么做了），则会把 1024 维硬截成 384 维，**静默丢信息**，检索质量下降但不会报错。

**修法**：collection 的维度必须由“实际嵌入模型”决定，不能写死。启动时先 `embed("ping")` 拿维度，再建 collection；换模型必须新建 collection 并全量重建。

### 4.9 中文 token 计数被严重低估

工作记忆的 token 上限用的是：

- `hello_agents/memory/types/working.py:55`：`self.current_tokens += len(memory_item.content.split())`

`split()` 按空白分词。中文句子没有空格，`"今天北京天气很好"` 会被算成 **1 个 token**，实际 cl100k 大约 7–9 个 token。结果是 `working_memory_tokens=2000` 对中文几乎永远不会触发，工作记忆会一直涨到容量上限 10 条才停。

**影响**：如果每条中文记忆很长（比如整段工具输出），10 条就可能几万 token，下一轮全部塞进 prompt 会直接超预算。

**修法**：用 `tiktoken` 或模型自带 tokenizer 计数；没有 tokenizer 时，中文按“字符数 × 0.6–1.0”估算，不要用 `split()`。

### 4.10 勘误优先级

| 优先级 | 问题 | 影响面 | 建议 |
| --- | --- | --- | --- |
| P0 | `MemoryTool` 无 `execute` / `run("stats")` | 示例直接崩 | 先改成 `run(dict)` |
| P0 | `session_id` 被丢弃 | 多用户隔离失效 | 外层自己过滤 |
| P1 | `rag_namespace` 不回退 | 知识库串库 | 每次显式传 namespace |
| P1 | 维度 384 vs 1024 | 静默降质 | 启动时探测维度 |
| P2 | MQE/HyDE 开关无效 | 成本/效果与预期不符 | 只传 advanced_search |
| P2 | 返回类型字符串 | 错误处理失效 | 包适配器 |

---

## 5. 工程落地与成本账

### 5.1 假设

下面所有数字都基于一组明示假设，换场景请替换：

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| $D$ | 文档总 token 数 | 100,000 |
| $S$ | chunk_size（token） | 800 |
| $O$ | chunk_overlap（token） | 100 |
| $d$ | 向量维度 | 1024 |
| $k$ | 召回 top-k | 5 |
| $B$ | embedding batch size | 64 |
| $p_e$ | embedding 单价 | 0.0007 元/千 token |
| $p_{in}$ | 生成模型输入单价 | 0.002 元/千 token |
| $p_{out}$ | 生成模型输出单价 | 0.008 元/千 token |

单价只是算例，不是报价；换成你的 provider 后重算。

### 5.2 切多少块

有重叠的切块数：

$$N=1+\left\lceil\frac{D-S}{S-O}\right\rceil\quad(D>S)$$

代入 $D=100{,}000$、$S=800$、$O=100$：

$$N=1+\left\lceil\frac{99{,}900}{700}\right\rceil=1+143=144$$

如果按正文的 $S=1000$、$O=200$：

$$N=1+\left\lceil\frac{99{,}000}{800}\right\rceil=1+124=125$$

**结论**：chunk 从 800/100 改成 1000/200，块数少 13%，但每块更长、重叠占比更高。块数不是越少越好：块太大，检索精度下降；块太小，上下文被切断。经验起点是 500–1000 token、重叠 10%–15%，然后用真实问题集评估。

### 5.3 嵌入成本

总嵌入 token 数（含重叠）：

$$T_e\approx N\cdot S=D\cdot\frac{S}{S-O}$$

代入：

$$T_e\approx100{,}000\times\frac{800}{700}\approx114{,}286$$

嵌入费用：

$$C_e=T_e\cdot\frac{p_e}{1000}\approx114.286\times0.0007\approx0.080\text{ 元}$$

调用次数：

$$n_{\text{batch}}=\left\lceil\frac{N}{B}\right\rceil=\left\lceil\frac{144}{64}\right\rceil=3$$

**注意**：这是首次建库成本。换 embedding 模型、改 chunk 参数、文档更新，都要重算。**RAG 的成本大头通常不是嵌入，而是每次查询的生成 token**，见 5.5。

### 5.4 向量内存

float32 下原始向量：

$$M_{\text{raw}}=N\cdot d\cdot4\ \text{bytes}$$

$$M_{\text{raw}}=144\times1024\times4=589{,}824\ \text{B}\approx0.59\ \text{MB}$$

加上 HNSW 图结构、payload、索引开销，按 1.5–2 倍估：

$$M_{\text{index}}\approx0.9\text{–}1.2\ \text{MB}$$

**这个量级很小**，说明“100k token 的知识库”根本不占内存。真正占内存的是百万级 chunk：

$$1{,}000{,}000\times1024\times4\approx4.1\ \text{GB}$$

再加索引，约 6–8 GB。这时才需要认真选 Qdrant 的量化/分片策略。

### 5.5 每次查询的 prompt 成本

召回 $k$ 块，拼进 prompt 的检索内容约：

$$T_{\text{ctx}}\approx k\cdot S=5\times800=4{,}000\ \text{token}$$

加上系统提示、对话历史 $T_h$、用户问题 $T_q$，输入总 token：

$$T_{\text{in}}=T_{\text{sys}}+T_h+T_{\text{ctx}}+T_q$$

若 $T_{\text{sys}}=500$、$T_h=1{,}500$、$T_q=50$：

$$T_{\text{in}}=500+1{,}500+4{,}000+50=6{,}050$$

单次生成成本（设输出 $T_{\text{out}}=300$）：

$$C_{\text{query}}=T_{\text{in}}\cdot\frac{p_{in}}{1000}+T_{\text{out}}\cdot\frac{p_{out}}{1000}$$

$$C_{\text{query}}=6.05\times0.002+0.3\times0.008\approx0.0121+0.0024=0.0145\text{ 元}$$

1000 次查询约 **14.5 元**。如果 $k$ 从 5 提到 10，检索上下文翻倍到 8,000 token，单次约 0.0225 元，1000 次约 22.5 元。**top-k 是最敏感的成本旋钮**。

### 5.6 rerank 的成本

交叉编码器 rerank 的复杂度近似：

$$C_{\text{rerank}}\propto N_{\text{cand}}\cdot L^2\cdot d_{\text{model}}$$

其中 $N_{\text{cand}}$ 是候选数（常见 20–100），$L$ 是 query+doc 长度。它比向量点积贵一到两个数量级，但只对候选集做，不对全库做。

工程判断：

- 候选集 $N_{\text{cand}}\le 50$：rerank 很划算，通常能把 top-5 准确率拉高几个点；
- 候选集上千：先做向量召回或 BM25 粗排，再 rerank；
- 延迟敏感（<200 ms）：考虑用小模型或直接跳过 rerank。

### 5.7 记忆的持续成本

工作记忆每轮都要进 prompt。若每轮平均 $T_w=2{,}000$ token，20 轮对话的累计输入：

$$T_{\text{total}}=\sum_{t=1}^{20}(T_{\text{sys}}+T_w+T_{h,t}+T_q)$$

如果历史不截断、每轮增长 300 token：

$$T_{\text{total}}=20\times(500+2{,}000+50)+\sum_{t=1}^{20}300t=51{,}000+63{,}000=114{,}000$$

按 $p_{in}=0.002$ 元/千 token，约 **0.23 元/会话**。看起来不多，但乘 10 万会话就是 2.3 万元。**长对话的成本是平方级的**，第 9 章的预算控制不是优化，是止损。

### 5.8 上线前检查清单

- [ ] 每条记忆写入时，`user_id`/`session_id` 真的落库了吗？查一条验证。
- [ ] 检索时是否先做结构化过滤，再做向量召回？
- [ ] top-k、chunk_size、embedding 模型名是否记录在索引元数据里？
- [ ] 删除/更新文档时，旧向量是否真的删了？
- [ ] 中文 token 计数是否用了 tokenizer，而不是 `split()`？
- [ ] 检索结果为空时，Agent 是否会说“不知道”，而不是硬编？
- [ ] 是否有“记忆命中率/引用正确率”的离线评估集？

---
## 6. 与另两套教程的分工

| 问题 | Happy-LLM | Base LLM | Hello-Agents / 本章 |
| --- | --- | --- | --- |
| embedding 怎么训 | 对比学习、句向量训练 | 用现成模型做分类/NER | 直接调 API 或 sentence-transformers |
| 向量相似度数学 | 余弦、点积、归一化 | 特征工程里少量 | 只用结论，不重复推导 |
| 检索评估 | 召回率、MRR、NDCG | 任务指标（F1/Accuracy） | 端到端答案正确率 + 引用正确率 |
| 成本 | 训练显存/数据 | 推理延迟/吞吐 | 建库 + 每次查询 token |
| 本章增量 | — | — | 四类记忆的生命周期、RAG 流水线账、框架 API 勘误 |

如果你还没搞懂“为什么余弦相似度要归一化”“为什么 HNSW 是近似检索”，回 `base-llm` 的向量检索笔记；本章不重复。这里只算“这套系统一个月烧多少钱、错在哪里”。

---
## 7. 练习

以下练习都能在本机 30 分钟内完成，不依赖外部付费服务；需要 embedding 的地方用 TF-IDF 兜底。

### 练习 1：验证工作记忆的真实上限

**目标**：确认 0.2.9 的容量/TTL/token 三个限制哪个先触发。

**步骤**：

1. 用 `MemoryConfig(working_memory_capacity=3, working_memory_tokens=50, working_memory_ttl_minutes=1)` 建工作记忆。
2. 连续写入 5 条中文，每条 40 个字。
3. 打印 `stats()` 的 `current_tokens`、`capacity_usage`、`token_usage`。
4. 等 70 秒，再 `search` 一次，看是否被 TTL 清掉。

**验收**：能说出“第几条开始被淘汰、由哪个限制触发”，并解释为什么中文的 `current_tokens` 明显偏小。

### 练习 2：给 `MemoryTool` 写一个元数据适配器

**目标**：解决 4.3 的 `session_id` 丢失。

**步骤**：

1. 包一个 `SafeMemory` 类，内部持有 `MemoryTool` 和一个 `dict[session_id, list[memory_id]]`。
2. `add` 时把 `session_id` 记在外部索引里；`search` 后按索引过滤。
3. 写两条不同 session 的记忆，确认互不干扰。

**验收**：`search(session_id="A")` 不返回 B 的内容；打印外部索引，能看到 memory_id 与 session 的映射。

### 练习 3：算一次你自己的 RAG 账

**目标**：把第 5 节的公式换成你的文档。

**步骤**：

1. 选一个 20–50 页的 PDF，用 `pypdf` 或 MarkItDown 统计字符数，按 1 token ≈ 1.5 中文字符估算 $D$。
2. 分别算 $S=500,O=50$ 和 $S=1000,O=200$ 的 $N$、$T_e$、嵌入费用。
3. 用 $k=3$ 和 $k=8$ 各算一次单次查询成本。

**验收**：交一张表，列出两种配置的块数、建库成本、单次查询成本，并说明你选哪组、为什么。

### 练习 4：复现 namespace 串库

**目标**：亲眼看到 4.4 的问题。

**步骤**：

1. 建两个 `RAGTool`，分别传 `rag_namespace="alice"`、`rag_namespace="bob"`。
2. 都调用 `run({"action":"add_text","content":"..."})`，不传 `namespace`。
3. 用 `run({"action":"stats"})` 看两个实例的统计，或用 `search` 看能否搜到对方的内容。

**验收**：能指出“构造参数没有生效”的具体表现；然后改成每次传 `namespace`，确认隔离恢复。

### 练习 5：设计一张记忆落位表

**目标**：把“什么时候用什么记忆”变成可执行的规则。

**步骤**：

1. 选一个你熟悉的场景（客服、学习助手、代码维护）。
2. 列出 10 条典型信息，逐条填：类型、介质、键、保留期、删除条件。
3. 找出其中 2 条“放错类型”会导致的故障。

**验收**：表格覆盖 10 条信息，且每条都有明确的删除条件；能说出一个“因为没删导致检索变差”的具体例子。

---

## 8. 速查表

| 你要做的事 | 用什么 | 关键参数 | 坑 |
| --- | --- | --- | --- |
| 记住当前任务 | 工作记忆 | capacity、tokens、TTL | 中文 token 用 `split()` 会低估 |
| 记住一次交互 | 情景记忆 | session_id、timestamp、importance | 元数据可能被工具丢掉 |
| 记住事实/偏好 | 语义记忆 | 实体、关系、置信度 | 没多跳需求别上图库 |
| 记住图片/音频 | 感知记忆 | modality、collection | 不要和文本混一个向量空间 |
| 查外部文档 | RAG | chunk_size、overlap、top-k | namespace 要每次显式传 |
| 提高召回 | MQE/HyDE | enable_advanced_search | 两个细开关在 0.2.9 无效 |
| 控制成本 | top-k + 历史截断 | $k$、$T_h$ | 长对话成本是平方级 |

**三个公式**：

$$N=1+\left\lceil\frac{D-S}{S-O}\right\rceil,\qquad
T_e\approx D\cdot\frac{S}{S-O},\qquad
M_{\text{raw}}=N\cdot d\cdot4$$

**三个默认值（0.2.9）**：

- 工作记忆：10 条 / 2000 token / 120 分钟
- RAG chunk：800 / 100
- RAG 返回：字符串，不是 dict

---

## 9. 参考资料

1. 正文：`D:\code\hello-agents\docs\chapter8\第八章 记忆与检索.md`
2. 代码：`D:\code\hello-agents\code\chapter8\`
3. 框架源码（0.2.9）：
   - `hello_agents/memory/base.py`
   - `hello_agents/memory/types/working.py`
   - `hello_agents/memory/manager.py`
   - `hello_agents/tools/builtin/memory_tool.py`
   - `hello_agents/tools/builtin/rag_tool.py`
4. 向量检索数学：回看 `base-llm` 的向量/检索笔记；本章不重复余弦、HNSW 推导。
5. RAG 原始论文：Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020.
6. MarkItDown：`https://github.com/microsoft/markitdown`
7. Qdrant 文档：`https://qdrant.tech/documentation/`

> 版本提醒：本章的 API 结论以 `hello-agents 0.2.9` 为准。正文锁定 0.2.0，字段名、默认值、返回类型都可能不同；跑之前先 `pip show hello-agents`。
