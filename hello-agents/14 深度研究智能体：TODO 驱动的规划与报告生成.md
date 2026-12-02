# 第 14 章：深度研究智能体——TODO 驱动的规划与报告生成

> **对应 hello-agents**：`docs/chapter14/第十四章 自动化深度研究智能体.md`（2152 行）+ `code/chapter14/helloagents-deepresearch/`（FastAPI 后端、Vue 3 前端、SSE）
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §2.3 RAG 流水线、§2.6 检索瓶颈、§2.8 检索与生成分开评测、§3.8 可观测性
>
> **对应 Base LLM**：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1 同步阻塞、§2.5 并发上限、§2.6 流式输出
>
> **一句话**：深度研究的本质不是“让模型写长文”，而是**把一次无法检查的长推理，拆成若干条有查询、有来源、有状态、可单独失败的短任务**；TODO 是检查点，报告只是这些检查点的汇总。

---

## 1. 这一章在课程里的位置

第 13 章是固定流水线：景点、天气、酒店、规划，顺序写死。第 14 章换成**运行时才决定的任务列表**：先让规划 Agent 把主题拆成 3–5 个 TODO，再逐个检索、总结，最后汇总成报告。

```text
ch9  上下文工程：预算、装配、压缩
ch10 通信协议：工具调用与 MCP
ch12 评估：怎么判断报告好坏
ch13 固定工作流：四个角色串行
ch14 TODO 驱动：任务列表由模型生成，执行可并行
ch15 实时系统：把 LLM 放进游戏循环
```

它解决的是第 13 章没有解决的一个问题：**用户的问题不是固定的**。旅行计划的字段可以预先定义，研究主题却可能从“多模态模型”跳到“Datawhale 的组织结构”。固定流水线无法覆盖，必须让系统先规划。

但“规划”不是免费的。它引入了四个新问题：

| 问题 | 第 13 章 | 第 14 章 |
| --- | --- | --- |
| 任务数量 | 固定 3 个搜索 | 模型决定 3–5 个，可能更多 |
| 任务依赖 | 固定汇合到规划 | 任务之间默认独立，可并行 |
| 失败粒度 | 整条流水线一起 fallback | 单个 TODO 可跳过，报告继续 |
| 结果检查 | 一个 `TripPlan` schema | 每个 TODO 的 summary + sources |

所以这一章的核心不是“报告写得多漂亮”，而是**任务状态机**：每个 TODO 从 `pending` 到 `completed` 或 `skipped` 或 `failed`，报告必须知道哪些任务没完成、为什么没完成。

---

## 2. 概念主线：TODO 是把长推理拆成可检查的短任务

### 2.1 长推理为什么不可检查

让模型直接写一篇 5000 字报告，有三个无法定位的问题：

- 它查了什么？不知道。
- 它引用的来源是真的吗？不知道。
- 它哪一段失败了？不知道。

TODO 机制把这三个问题变成三个可观察对象：

| 长推理的问题 | TODO 的对应机制 | 在哪里可检查 |
| --- | --- | --- |
| 不知道模型关注什么 | 每个 TODO 有 `title`、`intent`、`query` | `TodoItem` 字段、SSE 的 `todo_list` 事件 |
| 不知道信息从哪来 | 每个 TODO 有 `sources_summary` | 任务完成事件、最终报告 |
| 不知道哪一步失败 | 每个 TODO 有 `status` 和 `notices` | `task_status` 事件、日志 |
| 不知道要花多少 | 每个 TODO 至少一次搜索 + 一次总结 | 调用计数、token 统计 |

一句话：**TODO 是“推理的检查点”，不是“待办清单 UI”**。它的价值在于把“模型想了什么”变成“系统做了什么”。

### 2.2 三个角色：规划器、执行器、报告生成器

| 角色 | 代码位置 | 输入 | 输出 | 失败时 |
| --- | --- | --- | --- | --- |
| 规划器 | `services/planner.py` | 研究主题、当前日期 | `list[TodoItem]` | 生成一个兜底任务 |
| 执行器 | `agent.py:_execute_task` | 单个 `TodoItem` | `summary`、`sources_summary` | 标记 `skipped` 或 `failed` |
| 报告生成器 | `services/reporter.py` | 所有 TODO 的 summary 与 sources | Markdown 报告 | 返回“报告生成失败” |

三者的职责边界很清楚：

- 规划器**不检索**，只决定“查什么”；
- 执行器**不决定任务**，只负责“把这一条查完、总结好”；
- 报告生成器**不检索**，只负责“把已完成的任务组织成文”。

这条边界一旦被打破，系统就会退化成“一个 Agent 从头做到尾”，TODO 也就失去了检查点的意义。

### 2.3 状态机

`TodoItem.status` 在代码里实际出现的值：

| 状态 | 何时进入 | 谁会读 | 备注 |
| --- | --- | --- | --- |
| `pending` | 规划完成，初始值 | 前端、报告 | `TodoItem` 默认值 |
| `in_progress` | `_execute_task` 开始 | SSE、日志 | 流式模式下由 worker 发出 |
| `completed` | 搜索与总结都成功 | 报告、前端 | `summary` 非空 |
| `skipped` | 搜索无结果 | 报告、前端 | 不阻断其他任务 |
| `failed` | worker 抛异常 | 前端、日志 | 只在流式模式显式发出 |

注意 `run()` 同步路径没有 per-task 的 `try/except`：`_execute_task` 抛异常会直接冒到 `run()`，整个研究中断。`run_stream()` 的 worker 有 `try/except`，会标 `failed` 并继续。这是两条路径的重要差异，正文没有强调。

规划器被要求“任务之间互补、避免重复”，但代码没有建立任务依赖图，默认假设每个 TODO 都是独立检索问题。风险是：如果模型生成的两个任务其实查同一件事，系统会重复搜索、重复总结，成本翻倍。规划提示词里写了“避免重复”，却没有代码级去重。这是“提示词约束”，不是“系统约束”。

---

## 3. 机制拆解

### 3.1 规划：从主题到 3–5 条 TODO

规划提示词要求：

- 结合主题梳理 3–5 个关键任务；
- 每个任务有明确意图和检索查询；
- 任务之间避免重复；
- 创建或更新任务时必须调用 `note` 工具。

代码调用 `PlanningService.plan_todo_list`，把 Agent 的输出解析成 `TodoItem`。解析逻辑支持 JSON 代码块、纯 JSON、带解释的 JSON；失败时返回空列表，再由 `create_fallback_task` 生成一条“基础背景梳理”。

这里有两个工程判断：

1. **任务数量没有硬上限**。提示词说 3–5，但如果模型返回 10 条，代码会全部执行。并发线程数等于任务数，成本也线性增长。
2. **任务质量没有校验**。`title`、`intent`、`query` 都是字符串，代码只检查非空；不检查 query 是否与主题相关、是否与另一个 query 重复。

一个更稳的规划器应该做：

```python
tasks = parse_tasks(response)
tasks = dedupe_by_query(tasks, threshold=0.85)
tasks = tasks[:MAX_TASKS]
assert all(t.query.strip() for t in tasks)
```

### 3.2 执行：搜索、去重、拼上下文、总结

单个 TODO 的执行链是：

```text
dispatch_search(query)
  -> SearchTool.run(input, backend, mode, fetch_full_page, max_results, max_tokens_per_source)
  -> deduplicate_and_format_sources(results)
  -> format_sources(results)  # 给报告的来源概览
  -> summarizer.summarize_task(context)
  -> task.summary / task.sources_summary / task.status
```

`utils.py` 的去重是按 **URL 精确匹配**：

```python
unique_sources: dict[str, Dict[str, Any]] = {}
for source in sources_list:
    url = source.get("url")
    if not url:
        continue
    if url not in unique_sources:
        unique_sources[url] = source
```

这能去掉完全相同的链接，但不能处理：

- 同一篇文章的 `http` 与 `https`；
- 带 `utm_*` 参数的同一 URL；
- 转载站的不同域名；
- 同一内容的不同标题。

所以“去重”只是最低限度，不能把它当成“来源可信”的保证。

### 3.3 并发：每个 TODO 一个线程

`run_stream` 的核心并发模型：

```python
for task in state.todo_items:
    thread = Thread(target=worker, args=(task, step), daemon=True)
    threads.append(thread)
    thread.start()

while finished_workers < active_workers:
    event = event_queue.get()
    if event.get("type") == "__task_done__":
        finished_workers += 1
        continue
    yield event
```

共享状态用 `Lock` 保护：

```python
with self._state_lock:
    state.web_research_results.append(context)
    state.sources_gathered.append(sources_summary)
    state.research_loop_count += 1
```

这个模型能工作，但有三个隐患：

1. **线程数无上限**：5 个任务就 5 个线程，每个线程内部还可能再开搜索请求。遇到 429 时没有退避。
2. **共享 LLM 客户端**：`self.llm` 被所有 worker 共享，底层 HTTP 连接池是否线程安全取决于客户端实现；注释没有说明。
3. **生成器提前关闭**：客户端断开时，`finally` 会 `join()` 所有线程，可能把请求线程卡住，直到慢任务结束。

更稳的做法是用 `ThreadPoolExecutor(max_workers=3)` 或 `asyncio.Semaphore`，并把每个任务的超时、重试、限流写进执行器。

### 3.4 来源引用：有来源，但没有“编号到 URL”的映射

这是本章最值得单独讲的设计缺陷。

当前系统存的是：

```python
task.sources_summary = format_sources(search_result)
```

而 `format_sources` 返回的是：

```text
* 标题 : https://example.com/a
* 标题 : https://example.com/b
```

没有编号。报告提示词要求“保留所有来源引用”，模型可能写出 `[1]`、`[2]`，但这些编号**没有和任何 URL 建立结构化映射**。结果有三种：

- 编号只是装饰，读者无法点开；
- 编号顺序与来源列表不一致；
- 模型编造一个不存在的 `[5]`。

正确的做法是让来源在进入总结前就带 ID：

```json
{
  "sources": [
    {"id": "S1", "title": "...", "url": "...", "accessed_at": "2026-12-02"},
    {"id": "S2", "title": "...", "url": "...", "accessed_at": "2026-12-02"}
  ]
}
```

总结提示词只允许引用 `S1`、`S2`，报告生成后再做一次后处理：

1. 用正则提取所有 `[S\d+]`；
2. 检查每个 ID 是否在来源表里；
3. 不存在的 ID 标红或删除；
4. 把 `[S1]` 渲染成可点击的链接。

这一步不需要模型，纯代码就能做，成本极低，收益极大。

### 3.5 Token 预算：4 字符/token 对中文是低估

`utils.py` 的截断逻辑：

```python
char_limit = max_tokens_per_source * CHARS_PER_TOKEN
if len(raw_content) > char_limit:
    raw_content = f"{raw_content[:char_limit]}... [truncated]"
```

其中 `CHARS_PER_TOKEN = 4`，`MAX_TOKENS_PER_SOURCE = 2000`，所以每个来源最多保留 8000 字符。

对英文，4 字符/token 是常见近似；对中文，1 个汉字经常就是 1 个 token，甚至更多。也就是说：

- 2000 token 的中文预算，实际可能只对应 2000–3000 字符；
- 代码允许 8000 字符，真实 token 可能是 4000–8000；
- 五个来源就是 2–4 万 token，远超预期。

更严重的是，这个截断只作用于 `raw_content`，不作用于 `content`（搜索摘要）。如果搜索后端返回的 `content` 本身很长，它不会被截断。

建议把预算改成“按 tokenizer 计算”，并给每个部分分配配额：

| 部分 | 建议预算 | 说明 |
| --- | --- | --- |
| 系统提示 | 500 token | 固定 |
| 任务信息 | 300 token | title、intent、query |
| 单个来源 | 1200 token | 按 tokenizer 截断 |
| 来源数量 | 最多 5 个 | 超出按相关性排序 |
| 总结输出 | 800 token | 限制模型输出 |
| 报告输入 | 12000 token | 所有任务 summary 的总和 |

### 3.6 SSE：实际事件类型与前端读取

后端 `POST /research/stream` 返回 `text/event-stream`，每个事件格式：

```text
data: {"type": "task_status", "task_id": 1, "status": "in_progress", ...}

```

主要事件类型：

| 事件 | 何时发出 | 前端用途 |
| --- | --- | --- |
| `status` | 初始化、搜索提示 | 显示进度文案 |
| `todo_list` | 规划完成 | 渲染任务卡片 |
| `task_status` | 任务开始、完成、跳过、失败 | 更新卡片状态 |
| `sources` | 单个任务来源就绪 | 显示来源列表 |
| `task_summary_chunk` | 总结流式输出 | 逐字显示 |
| `final_report` | 报告生成完成 | 渲染 Markdown |
| `done` | 全部结束 | 关闭连接 |
| `error` | 后端异常 | 显示错误 |

前端不能用 `EventSource`，因为 `EventSource` 只支持 GET，而接口是 POST。实际代码用 `fetch` + `ReadableStream` 读取，按 `\n\n` 切事件。正文第 1954 行的 `new EventSource('/api/research?topic=...')` 既方法不对，路径也不对。

---

## 4. 代码核对与勘误

| 编号 | 位置 | 正文或代码的写法 | 实际行为 | 影响 |
| --- | --- | --- | --- | --- |
| E1 | `docs/chapter14/第十四章 自动化深度研究智能体.md:839` | “三个 Agent 顺序协作、无并发” | `agent.py:238` 为每个 TODO 起线程并行 | 时延与成本模型都错 |
| E2 | `docs/chapter14/...:1854` | “POST 请求到 `/api/research`” | 实际是 `POST /research/stream` | 照抄 404 |
| E3 | `docs/chapter14/...:1954` | `new EventSource('/api/research?topic=...')` | EventSource 只能 GET，接口是 POST | 前端连不上 |
| E4 | `docs/chapter14/...:1388` | `_format_sources` 代码被“### 报告结构设计”截断 | 函数没有写完 | 读者无法复现来源格式化 |
| E5 | `docs/chapter14/...:1086` | `**工具调用流程<strong>：` 等强调符号损坏 | Markdown 渲染错乱 | 影响阅读，不是逻辑错误 |
| E6 | `backend/src/config.py:19` | `max_web_research_loops` 描述为研究迭代次数 | 只在 `search.py:41` 作为 `loop_count` 传入，没有循环 | 配置项名不副实 |
| E7 | `backend/src/utils.py:8` | `CHARS_PER_TOKEN = 4` | 中文 token 被低估，2000 token 上限可能放进 4000+ | 上下文超限或费用超预算 |
| E8 | `backend/src/models.py:35` | `Annotated[list, operator.add]` | 普通 dataclass，不是 LangGraph reducer | 看似自动合并，实际靠手写 append |

### 4.1 E1：到底哪里并发

正文说“三个 Agent 顺序协作、无并发”。这句话对**单个任务内部**是对的：搜索 → 总结 → 报告是顺序的。但对**任务之间**是错的：

```python
for task in state.todo_items:
    thread = Thread(target=worker, args=(task, step), daemon=True)
    thread.start()
```

五个 TODO 会同时开始。报告要等所有线程 `join()` 后才生成，但搜索和总结是并行的；这直接影响墙钟时间、限流概率和失败隔离，也说明“无并发”的说法只对单个任务内部成立。

### 4.2 E2–E3：SSE 的协议错位

正文同时出现三套说法：

- 第 41 行：`/research/stream`；
- 第 1854 行：POST `/api/research`；
- 第 1954 行：`EventSource('/api/research?topic=...')`。

实际后端只有一个流式接口：

```python
@app.post("/research/stream")
def stream_research(payload: ResearchRequest) -> StreamingResponse:
```

`EventSource` 规范只发 GET，不能带 JSON body；如果后端只接受 POST，浏览器会收到 405。正确写法是：

```typescript
const response = await fetch(`${baseURL}/research/stream`, {
  method: "POST",
  headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
  body: JSON.stringify({ topic })
});
const reader = response.body.getReader();
```

然后手动按 `\n\n` 切分事件。这段代码在 `frontend/src/services/api.ts` 里已经实现，正文应直接引用它。

### 4.3 E4：被截断的 `_format_sources`

正文第 1388 行前后：

```python
def _format_sources(self, search_results: List[dict]) -> str:
    """格式化搜索结果
    将搜索结果格式化为易读的文本，包含：
    - 序号
    - 标题

### 报告结构设计
```

代码块在这里被一级标题打断，函数体没有写完。读者照抄会得到 `IndentationError`。实际实现是 `utils.py:73` 的 `format_sources`，返回 bullet list，没有序号。这也解释了 E4 与引用编号问题的关系：**正文想讲“序号”，代码根本没有序号**。

### 4.4 E6：`max_web_research_loops` 是个“装饰性配置”

`config.py` 把它描述为“Number of research iterations to perform”，默认 3。但在 `agent.py` 里，每个 TODO 只执行一次 `dispatch_search`，`loop_count` 只是传给搜索工具，可能用于选择结果页或去重，不是“循环研究三轮”。

如果产品需要“多轮深挖”，应该显式实现：

```python
for round in range(config.max_web_research_loops):
    new_tasks = planner.refine(state)
    execute(new_tasks)
    if converged(state):
        break
```

当前没有这段逻辑，配置项会误导使用者以为“调大就更深入”。

### 4.5 E7：中文 token 账

这一条值得单独算。假设一篇中文文章 8000 字：

- 按 4 字符/token：2000 token；
- 按常见中文 tokenizer 约 1.5 字符/token：约 5300 token；
- 如果是 1 字符/token：8000 token。

代码的上限是 8000 字符，所以最坏情况一个来源就 8000 token，五个来源 4 万 token。再加上总结输出和报告输入，很容易超过 32k 上下文。解法不是“把 4 改成 2”这么简单，而是**用实际 tokenizer 计数**，并在超限时按段落截断，而不是按字符硬切。

### 4.6 E8：`Annotated` 不是 reducer

`SummaryState` 是普通 `@dataclass`，不是 LangGraph 的 `StateGraph` 状态。`Annotated[list, operator.add]` 在 dataclass 里只是一个类型注解，不会自动把两次赋值合并；真正保护并发写的是 `self._state_lock`，不是 `operator.add`。

---

## 5. 工程落地与成本账

### 5.1 一次研究的 token 账

按 5 个 TODO、每个 5 个来源、每个来源 2000 token 估算：

| 部分 | 计算 | token |
| --- | --- | --- |
| 单个任务上下文 | 5 × 2000 | 10000 |
| 单个任务总结输出 | 约 800 | 800 |
| 5 个任务输入 | 5 × 10000 | 50000 |
| 5 个任务输出 | 5 × 800 | 4000 |
| 报告输入 | 5 个 summary + 来源概览 | 约 8000 |
| 报告输出 | 约 2500 | 2500 |
| 合计 | 约 | 64500 |

如果每个任务真的跑 3 轮（配置项暗示的语义），输入会接近 15 万 token。按输入 0.5 元/百万、输出 1.5 元/百万：

$$
0.15 \times 0.5 + 0.01 \times 1.5 \approx 0.09 \text{ 元}
$$

看起来不贵，但这是**一次成功**。搜索 API 的成本另算：Tavily 按次计费，DuckDuckGo 免费但限流；5 个任务 × 5 个结果 × 5 次抓全文，可能是几十次 HTTP 请求。

### 5.2 并发的真实瓶颈

| 资源 | 限制 | 当前代码 | 建议 |
| --- | --- | --- | --- |
| LLM RPM | 提供商配额 | 5 个线程同时打 | `Semaphore(3)` + 指数退避 |
| 搜索 API | 免费额度、QPS | 每个任务一次搜索 | 缓存相同 query |
| 抓全文 | 目标站点反爬、超时 | `fetch_full_page=True` 默认开 | 只对前 2 个结果抓全文 |
| 线程 | 进程资源 | 任务数即线程数 | `ThreadPoolExecutor(max_workers=3)` |
| 上下文 | 模型窗口 | 按字符截断 | 按 tokenizer 预算 |

并发不是越快越好。LLM 和搜索 API 都有 RPM 限制，5 个线程同时发，最容易出现 429。429 之后当前代码没有重试，worker 直接标 `failed`，报告里就少一块。

### 5.3 报告长度与截断

报告生成器把所有任务的 summary 拼进一个 prompt。任务越多，prompt 越长，模型越容易“中间丢失”。三种控制手段：

- **分层总结**：先每 3 个任务合成一个中间摘要，再合成总报告；
- **预算分配**：给每个任务固定字数，超出截断；
- **输出限制**：设置 `max_tokens`，避免模型无限写。

当前代码没有设置输出上限，也没有分层，报告长度完全由模型决定。对演示够用，对生产不够。

### 5.4 `ddgs` 与 Tavily 两条搜索路径

| 维度 | DuckDuckGo（ddgs） | Tavily |
| --- | --- | --- |
| 密钥 | 不需要 | 需要 `TAVILY_API_KEY` |
| 成本 | 免费 | 按次计费 |
| 稳定性 | 受反爬和限流影响 | 商业化，较稳定 |
| 返回内容 | 标题、链接、摘要 | 摘要、`raw_content`、`answer` |
| 适合场景 | 本地开发、教学 | 生产、需要全文 |
| 失败表现 | 空结果或限流文本 | 401/429/超时 |

代码里 `SearchTool(backend="hybrid")` 是全局单例，`dispatch_search` 每次传入 `backend=search_api`。默认 `.env.example` 是 `duckduckgo`，所以本地零密钥能跑；但 `fetch_full_page=True` 时，DuckDuckGo 路径未必有 `raw_content`，`utils.py` 会得到空字符串，截断逻辑等于没生效。Tavily 路径更可能返回 `raw_content`，但成本和密钥门槛更高。

---

## 6. 与另两套教程的分工

| 教程 | 本章对应的内容 | 本章不重复什么 |
| --- | --- | --- |
| Happy-LLM 第七章 §2.3 | RAG 五段流水线：切分、嵌入、检索、生成、评测 | 不再解释向量检索原理 |
| Happy-LLM 第七章 §2.6 | 检索是瓶颈，召回不等于正确 | 不再推导相似度 |
| Happy-LLM 第七章 §2.8 | 检索和生成要分开量 | 不再列评测指标 |
| Happy-LLM 第七章 §3.8 | Agent 的可观测性：日志、追踪、成本 | 不再讲 tracing 框架 |
| Base LLM 第 12 章 §2.6 | SSE、TTFT、TPOT | 不再写流式协议 |
| 本章 | TODO 状态机、并发模型、引用映射、token 预算 | 不重复 RAG 基础 |

一句话：**Happy-LLM 讲“怎么检索到”，本章讲“检索到的内容怎么变成可检查的任务和可引用的报告”**。

---

## 7. 练习

### 练习 1：用 curl 跑通 SSE（10 分钟）

目标：不打开前端，直接看事件流。

步骤：

1. 启动后端，执行 `curl -N -X POST http://localhost:8000/research/stream -H "Content-Type: application/json" -d '{"topic":"多模态模型"}'`。
2. 记录前 20 行事件，标出 `todo_list`、`task_status`、`final_report`。
3. 把 `-N` 去掉再跑一次，观察 buffering 差异。

验收：能看到至少 5 种事件类型；知道每个事件的 `type` 和 `task_id` 含义；能解释为什么不能用 `EventSource`。

### 练习 2：并发 1 与并发 5 的对比（20 分钟）

目标：验证正文“无并发”说法。

步骤：

1. 把 `run_stream` 的线程启动改成 `ThreadPoolExecutor(max_workers=1)`。
2. 跑同一个主题，记录总时间。
3. 改回 `max_workers=5`，再跑一次。
4. 记录两次的 token 和 429 次数。

验收：并发 5 明显更快；如果出现 429，记录错误并说明为什么需要退避；能画出时间线。

### 练习 3：引用审计脚本（20 分钟）

目标：找出报告里不存在的引用编号。

步骤：

1. 从 `sources_summary` 里提取所有 URL，建立 `1..N` 的映射。
2. 用正则扫描报告里的 `[数字]`。
3. 输出不存在的编号和上下文。
4. 手动构造一个含 `[99]` 的报告，确认脚本能抓到。

验收：脚本能 reproducible 地跑；至少抓到一个人工注入的假引用；输出包含行号和前后 20 字。

### 练习 4：中文 token 预算（20 分钟）

目标：证明 4 字符/token 不适用于中文。

步骤：

1. 找一篇 3000 字中文文章。
2. 用 `tiktoken`（或你使用的模型 tokenizer）统计 token。
3. 计算 `tokens / chars`，与 0.25 对比。
4. 按 2000 token 预算，算出应该截断多少字符。

验收：得到实际的 chars/token 比值；能说出当前 8000 字符上限会超多少；给出一个按 tokenizer 截断的函数。

---

## 8. 速查表

| 概念 | 一句话 | 在本章哪里 |
| --- | --- | --- |
| TODO | 把长推理拆成可检查的短任务 | `TodoItem`、`PlanningService` |
| 状态机 | `pending` → `in_progress` → `completed` 或 `skipped` 或 `failed` | `_execute_task` |
| 并发 | 每个 TODO 一个线程，报告等全部 join | `run_stream` |
| 来源 | 有 URL 列表，但没有编号到 URL 的映射 | `format_sources` |
| 引用 | `[1]` 可能编造，必须后处理校验 | 报告生成器 |
| 预算 | 4 字符/token 对中文是低估 | `utils.py:8` |
| SSE | POST + fetch reader，不是 EventSource | `main.py:149` |
| 搜索 | ddgs 免费但限流，Tavily 稳定但收费 | `search.py`、`.env.example` |

---

## 9. 参考资料

- 正文：`docs/chapter14/第十四章 自动化深度研究智能体.md`
- 编排器：`code/chapter14/helloagents-deepresearch/backend/src/agent.py`
- 规划器：`code/chapter14/helloagents-deepresearch/backend/src/services/planner.py`
- 总结器：`code/chapter14/helloagents-deepresearch/backend/src/services/summarizer.py`
- 报告器：`code/chapter14/helloagents-deepresearch/backend/src/services/reporter.py`
- 搜索与去重：`code/chapter14/helloagents-deepresearch/backend/src/services/search.py`、`utils.py`
- 状态模型：`code/chapter14/helloagents-deepresearch/backend/src/models.py`
- 流式接口：`code/chapter14/helloagents-deepresearch/backend/src/main.py`
- Happy-LLM：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §2.3、§2.6、§2.8、§3.8
- Base LLM：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1、§2.5、§2.6
