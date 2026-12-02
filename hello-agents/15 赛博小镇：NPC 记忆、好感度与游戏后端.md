# 第 15 章：赛博小镇——NPC 记忆、好感度与游戏后端

> **对应 hello-agents**：`docs/chapter15/第十五章 构建赛博小镇.md`（1899 行）+ `code/chapter15/Helloagents-AI-Town/`（FastAPI 后端、Godot 4.5 前端、SQLite 记忆）
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §1.7 工程指标、§3.7 安全边界、§3.8 评测与可观测性
>
> **对应 Base LLM**：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1 同步阻塞、§2.5 并发上限、§2.6 流式输出
>
> **一句话**：这一章把 LLM 放进一个**有帧率、有多个玩家、有长期状态**的游戏循环里；难点不是让 NPC 说一句像人的话，而是让它在 30 秒、30 次对话、3 个玩家之后仍然是同一个角色，并且不把后端拖死。

---

## 1. 这一章在课程里的位置

第 13、14 章都是“请求—响应”型系统：用户等一会儿，拿一个结果。第 15 章换成**持续运行的游戏世界**：

```text
ch8  记忆：工作记忆、情景记忆、重要性、衰减
ch4  Agent：人设提示词、工具、对话循环
ch13 后端：FastAPI、长请求、外部 API
ch14 流式：SSE、并发、任务状态
ch15 游戏：帧率、轮询、多玩家、长期关系状态
```

这一章的技术栈也最杂：

| 层 | 技术 | 本章职责 |
| --- | --- | --- |
| 游戏客户端 | Godot 4.5、GDScript | 渲染、移动、交互、对话 UI |
| 后端 | FastAPI、Pydantic | 对话、NPC 状态、好感度、记忆 |
| 智能体 | HelloAgents `SimpleAgent` | 人设、回复生成 |
| 记忆 | `MemoryManager` + SQLite | 工作记忆、情景记忆 |
| 状态 | 内存字典 + 定时任务 | 好感度、NPC 背景对话 |

这里有一个和前面两章不同的约束：**玩家在等回复时，游戏不能卡**。所以“后端多快”不只是体验问题，而是“帧率会不会掉”的问题。Godot 的 HTTP 请求是异步节点，渲染线程不会阻塞；但只要后端被一个同步 LLM 调用占住，所有玩家的请求都会排队，表现出来就是“NPC 集体失联”。

---

## 2. 概念主线：人设、记忆、关系是三份状态

### 2.1 三份状态，生命周期不同

| 状态 | 存在哪里 | 生命周期 | 谁写 | 谁读 |
| --- | --- | --- | --- | --- |
| 人设 | `NPC_ROLES` 常量 + system prompt | 整个进程 | 开发者 | 每次对话 |
| 记忆 | `MemoryManager` + SQLite | 跨会话 | 对话结束后 | 检索时 |
| 好感度 | `RelationshipManager.affinity_scores` | 进程内 | 每轮对话后 | 生成回复前 |
| 背景对话 | `NPCStateManager.current_dialogues` | 30 秒 | 批量生成器 | 前端轮询 |

这四份状态的生命周期完全不同，却共同决定“NPC 此刻是谁”。工程上最忌讳把它们混成一个“大 context”：

- 人设是**稳定约束**，不应该被记忆改写；
- 记忆是**事件记录**，应该可检索、可遗忘；
- 好感度是**数值状态**，应该有明确的增减规则和边界；
- 背景对话是**缓存**，应该可丢弃、可重建。

### 2.2 人设一致性不是“写一段好 prompt”

代码里的 `create_system_prompt` 把 `NPC_ROLES` 的字段拼成一段人设：

```text
你是张三，一名Python工程师。
性格：技术宅，喜欢讨论算法和框架。
专业：多智能体系统、HelloAgents框架、Python开发。
说话风格：简洁专业，喜欢用技术术语，偶尔吐槽bug。
爱好：看技术博客、刷LeetCode、研究新框架。
```

这段 prompt 能保证“第一句话像张三”，但不能保证“第十句话还是张三”。破坏一致性的因素有：

1. **好感度修饰词覆盖人设**：低好感度时追加“冷淡疏离”，高好感度时追加“非常热情”，可能把“技术宅”变成“话痨”。
2. **记忆污染**：玩家说“你其实是李四”，这条消息被存进记忆，下次检索出来，模型可能真的改口。
3. **跨玩家串味**：`MemoryManager` 按 NPC 建库，检索时没有按 `player_id` 过滤，A 玩家的事可能被 B 玩家问出来。
4. **长对话漂移**：`SimpleAgent` 的历史如果没有清理，几十轮后 system prompt 的权重被稀释。

第 4 条需要现场确认：`agents.py:222` 调用 `agent.run(enhanced_message)` 后没有 `clear_history()`，而第 14 章的 Agent 在每次任务后都会清理。若当前版本的 `SimpleAgent` 默认保留历史，那么同一个 NPC 的所有玩家共享同一条对话历史，这会是比“记忆串味”更严重的问题。

### 2.3 好感度是一个状态机，不是“一个分数”

最低限度的状态机：

```text
        对话事件 Δ
s_t ───────────────> s_{t+1} = clamp(s_t + Δ, 0, 100)
 │                         │
 │                         ├── >= 80  挚友
 │                         ├── >= 60  亲密
 │                         ├── >= 40  友好
 │                         ├── >= 20  熟悉
 │                         └── < 20   陌生
 │
 └── 长期不互动：s_{t+1} = max(0, s_t - δ)
```

代码实现了“加 Δ + 截断”，没有实现“衰减”。衰减不是可有可无的：没有衰减，玩家刷几句“你好”就能把好感度刷满，关系等级失去意义。

### 2.4 数值设计：增量、衰减、上限、边界

一个可用的设计表：

| 事件 | Δ | 冷却 | 单日上限 | 说明 |
| --- | --- | --- | --- | --- |
| 首次问候 | +3 | 每个 NPC 一次 | +3 | 鼓励开始对话 |
| 普通闲聊 | +1 | 30 秒 | +10 | 防止刷分 |
| 真诚赞美 | +3 | 5 分钟 | +15 | 要结合上下文，不能只看关键词 |
| 请教问题 | +5 | 10 分钟 | +15 | 体现互动质量 |
| 批评 | -5 | 5 分钟 | -20 | 不要一次扣光 |
| 侮辱 | -10 | 1 小时 | -30 | 要有明确边界 |
| 连续骚扰 | -5 | 每次 | -50 | 需要频率检测 |
| 7 天未互动 | -2 | 每天 | -14 | 衰减 |

代码当前的规则来自提示词：

- 赞美、感谢、请教：+3 到 +8；
- 友好问候、正常交流：+1 到 +3；
- 中性：0；
- 批评、质疑：-3 到 -8；
- 侮辱、攻击：-8 到 -15；
- 输出格式又写 `change_amount` 在 -15 到 +10 之间。

这套规则有三个问题：

1. **上限自相矛盾**：规则里有 +8，格式却说最大 +10，示例里又出现 +5、+6、+8。
2. **没有冷却和日上限**：同一句话重复说，模型可能每次都判 +5。
3. **Δ 没有二次校验**：`_parse_analysis` 用 `(-?\d+)` 提取任意整数，`analyze_and_update_affinity` 只对最终分数 `clamp`，不对 Δ 做范围限制。模型返回 -100，分数会直接从 50 掉到 0。

---

## 3. 机制拆解

### 3.1 对话主链路

`NPCManager.chat` 的顺序是：

```text
读取好感度 -> 生成好感度上下文
  -> 检索记忆（top 5）
  -> 拼 enhanced_message
  -> agent.run(enhanced_message)
  -> 分析并更新好感度（第二次 LLM 调用）
  -> 保存玩家消息和 NPC 回复到记忆
```

一条玩家消息至少触发**两次 LLM 调用**：一次生成回复，一次分析情感。如果模型慢，玩家要等两倍时间；如果第二次失败，回复已经生成，但好感度不变。

### 3.2 记忆：10 条工作记忆 = 5 轮对话

`MemoryConfig` 的关键参数：

```python
working_memory_capacity=10,
working_memory_tokens=2000,
max_capacity=100,
importance_threshold=0.3,
decay_factor=0.95
```

每轮对话保存两条记忆（玩家一条、NPC 一条），所以 `capacity=10` 实际只覆盖**最近 5 轮**。这还没算检索时只取 top 5，真正进入 prompt 的可能只有 2–3 轮。

`retrieve_memories` 的参数是：

```python
query=message,
memory_types=["working", "episodic"],
limit=5,
min_importance=0.3
```

没有 `player_id` 过滤。虽然保存时 metadata 里写了 `player_id`，检索时没用上。这意味着：

- 同一个 NPC 的记忆库是所有玩家共享的；
- A 玩家说“我喜欢猫”，B 玩家问“我喜欢什么”，可能检索到 A 的记忆；
- 好感度是按 `player_id` 分开的，记忆却不是，两者不一致。

修法很简单：在 `retrieve_memories` 里加 `player_id` 过滤，或者在检索后按 metadata 过滤。成本很低，收益很大。

### 3.3 好感度：两次调用与一个 JSON

`analyze_and_update_affinity` 的流程：

```python
response = self.analyzer_agent.run(prompt)
analysis = self._parse_analysis(response)
if analysis["should_change"]:
    new_affinity = current_affinity + analysis["change_amount"]
    new_affinity = max(0.0, min(100.0, new_affinity))
    self.set_affinity(npc_name, new_affinity, player_id)
```

`_parse_analysis` 先尝试 `json.loads`，失败后找首尾大括号，再失败用正则提取 `should_change`、`change_amount`、`reason`、`sentiment`。这条链路能容错，但也会把“模型胡说”解析成一个合法数字。

一个更稳的写法：

```python
delta = int(analysis.get("change_amount", 0))
delta = max(-15, min(10, delta))
if abs(delta) > 0 and not analysis.get("reason"):
    delta = 0
```

先限制 Δ，再限制最终分数；不要让一次解析错误把 50 分打到 0。

### 3.4 批量生成：一次调用生成三个 NPC

`NPCBatchGenerator` 要求模型返回：

```json
{
  "dialogues": {
    "张三": "……",
    "李四": "……",
    "王五": "……"
  }
}
```

一次调用生成三个 NPC 的背景对话，成本约为三次独立调用的三分之一，延迟也低。代价是：

- 三个 NPC 的对话在同一个上下文里生成，可能互相“串台词”；
- 输出是 JSON，任何一个字段格式错，整批解析失败；
- 失败时回退到预设对话，玩家看到的是静态文案。

`NPCStateManager` 每 30 秒调用一次 `generate_batch_dialogues()`。这个调用是**同步**的，而 `_update_npc_states` 是 `async def`：

```python
async def _update_npc_states(self):
    new_dialogues = self.batch_generator.generate_batch_dialogues()
```

这意味着每 30 秒，事件循环会被阻塞一次，时长等于一次 LLM 调用。玩家如果正好在这几秒发消息，会感觉“所有人都卡了一下”。

### 3.5 异步与帧率：客户端不卡，服务端会卡

Godot 侧：

```gdscript
var error = http_chat.request(
    Config.API_CHAT,
    headers,
    HTTPClient.METHOD_POST,
    json_string
)
```

`HTTPRequest` 是异步节点，请求发出后游戏继续渲染，所以**帧率不会因为网络等待而下降**。这是对的。但有三处不足：

1. **没有超时**：请求发出后，如果后端不返回，`request_completed` 永远不触发，UI 一直显示“等待回复...”。
2. **没有禁用输入**：正文说“等待响应时会禁用输入框”，实际 `send_message` 只清空输入框，没有禁用 `send_button` 或 `player_input`。玩家可以连续点击，复用同一个 `HTTPRequest` 节点，Godot 会返回 `ERR_BUSY`。
3. **没有请求 ID**：如果玩家在 A 的对话里发了一句，又切到 B，A 的回复回来时 `npc_name != current_npc_name`，会被直接丢弃。

服务端侧：

```python
@app.post("/chat", response_model=ChatResponse)
async def chat_with_npc(request: ChatRequest):
    response_text = npc_mgr.chat(request.npc_name, request.message)
```

`async def` 里调用同步的 `npc_mgr.chat`，而 `chat` 内部是两次阻塞 LLM 调用。事件循环被占住，其他玩家的 `/chat`、`/npcs/status` 都要排队。Base LLM 第 12 章 §2.1 讲的就是这个坑：**要么把路由改成 `def`，让 FastAPI 丢线程池；要么在 `async def` 里用 `run_in_threadpool`**。

### 3.6 WebSocket 与重连

当前只有 HTTP 轮询：`/chat` 发消息，`/npcs/status` 每 30 秒拉背景对话，`/npcs` 启动时拉列表。没有 WebSocket，所以“NPC 实时走动、多玩家同步”都做不到。如果要加，必须配三件事：心跳（15 秒 ping）、指数退避重连（1/2/4/8 秒，上限 30 秒）、重连后拉一次全量快照。Godot 的 `WebSocketPeer` 能做，但比 `HTTPRequest` 复杂；教学项目先用 HTTP 是合理取舍，文档要写清“这是轮询，不是实时”。

---

## 4. 代码核对与勘误

| 编号 | 位置 | 正文或代码的写法 | 实际行为 | 影响 |
| --- | --- | --- | --- | --- |
| E1 | `docs/chapter15/第十五章 构建赛博小镇.md:489` | “所有 NPC 初始都是陌生” | `relationship_manager.py:119` 初始 50 分，属于“友好” | 玩家一上来就被当朋友，人设失真 |
| E2 | `docs/chapter15/...:584` | 等级边界用 `<= 20`、`<= 40`、`<= 60`、`<= 80` | 代码用 `>= 80`、`>= 60`、`>= 40`、`>= 20` | 20、40、60、80 四个点归属相反 |
| E3 | `docs/chapter15/...:1742` | “等待响应时会禁用输入框” | `dialogue_ui.gd:145` 只清空输入，没有禁用 | 可重复发送，触发 ERR_BUSY |
| E4 | `docs/chapter15/...:425` | `POST /dialogue`，字段 `npc_id`、`player_message` | 实际 `POST /chat`，字段 `npc_name`、`message` | 照抄 404 或 422 |
| E5 | `docs/chapter15/...:197` | `WorkingMemory(capacity=10, ttl_minutes=120)` | 代码是 `MemoryConfig(working_memory_capacity=10, working_memory_tokens=2000, ...)` | 参数名和语义都不一致 |
| E6 | `backend/main.py:104` | `async def` 里直接调 `npc_mgr.chat` | 两次同步 LLM 调用阻塞事件循环 | 一个玩家对话，所有玩家卡住 |
| E7 | `backend/state_manager.py:86` | `async def _update_npc_states` 里调同步批量生成 | 每 30 秒阻塞一次事件循环 | 定时任务变成全局卡顿 |
| E8 | `backend/relationship_manager.py:34` | 好感度只存在内存字典 | 进程重启后全部回到 50 | 关系进度丢失，无法做长线 |
| E9 | `helloagents-ai-town/scripts/api_client.gd:45` | `http_chat.request(...)` 无超时、无请求 ID | 后端不返回时 UI 永远等待 | 玩家无法恢复，只能重启 |

### 4.1 E1：初始 50 分与“陌生”矛盾

正文第 489 行说“玩家刚进入游戏时，所有 NPC 对玩家都是陌生的态度”，但代码：

```python
self.affinity_scores[npc_name][player_id] = 50.0
```

而 `get_affinity_level` 的 40–59 分是“友好”。所以玩家第一次说话，NPC 已经是“友好”态度，不是“陌生”。

这不是小问题，因为它决定了**第一句台词**。如果产品要“陌生”，初始值应该是 0–19；如果要“中性”，可以用 30；50 意味着“已经是朋友”。三个选择对应三套文案，不能混。

### 4.2 E2：边界点归属相反

正文的等级函数：

```python
if score <= 20: return "陌生"
elif score <= 40: return "熟悉"
elif score <= 60: return "友好"
elif score <= 80: return "亲密"
else: return "挚友"
```

代码：

```python
if affinity >= 80: return "挚友"
elif affinity >= 60: return "亲密"
elif affinity >= 40: return "友好"
elif affinity >= 20: return "熟悉"
else: return "陌生"
```

在 20 分：正文判“陌生”，代码判“熟悉”；40 分：正文“熟悉”，代码“友好”；60 分：正文“友好”，代码“亲密”；80 分：正文“亲密”，代码“挚友”。四个边界全部错位一档。

这类错误在测试里很好抓：给 0、19、20、39、40、59、60、79、80、100 十个点，断言等级。当前代码没有这样的测试。

### 4.3 E3：没有禁用输入

`send_message` 的实际行为：

```gdscript
dialogue_text.append_text("[color=gray]等待回复...[/color]\n")
if api_client:
    api_client.send_chat(current_npc_name, message)
```

没有 `send_button.disabled = true`，也没有 `player_input.editable = false`。玩家可以在等待期间继续点“发送”，`http_chat` 还在处理上一个请求，Godot 会返回 `ERR_BUSY`，代码只打印“发送对话请求失败”，UI 却已经追加了一条“等待回复...”。

修法：

- 发送前 `send_button.disabled = true`；
- 收到回复或错误后恢复；
- 给每个请求一个 `request_id`，只处理当前请求的响应；
- 设置 10–15 秒超时，超时后恢复按钮并提示。

### 4.4 E4：接口名与字段都不对

正文的 `/dialogue` 和 `DialogueRequest` 在代码里不存在。实际是：

```python
class ChatRequest(BaseModel):
    npc_name: str
    message: str
```

响应是 `ChatResponse(npc_name, npc_title, message, success, timestamp)`，没有 `affinity_score` 和 `affinity_level`。如果前端按正文实现，会同时遇到 404 和字段缺失。

### 4.5 E5：记忆参数不是正文写的那套

正文写 `WorkingMemory(capacity=10, ttl_minutes=120)`，代码用 `MemoryConfig`：

```python
working_memory_capacity=10,
working_memory_tokens=2000,
max_capacity=100,
importance_threshold=0.3,
decay_factor=0.95
```

`ttl_minutes` 在代码里没有出现。正文的写法可能来自旧版本或另一个框架；读的时候以代码为准。

### 4.6 E8–E9：状态与网络都没有兜底

`RelationshipManager.__init__` 只创建了一个空字典：

```python
self.affinity_scores: Dict[str, Dict[str, float]] = {}
```

没有 `save`、没有 `load`、没有 SQLite 表。进程一重启，所有玩家和 NPC 的关系回到 50。记忆有 `memory.db`，好感度却没有，这是明显的状态管理缺口。

最小修法：每轮更新后写一条 `(npc_name, player_id, score, updated_at)` 到 SQLite；启动时加载。不需要 ORM，一张表就够。

E9 是另一个缺口：`api_client.gd:45` 的请求没有设置 `timeout`，后端一旦卡住，UI 就永远停在“等待回复...”，玩家只能重启。

---

## 5. 工程落地与成本账

### 5.1 一轮对话的调用账

| 阶段 | 调用 | 输入 token | 输出 token | 延迟 |
| --- | --- | --- | --- | --- |
| 生成回复 | 1 次 LLM | 1200 | 300 | 2–4 s |
| 情感分析 | 1 次 LLM | 500 | 50 | 1–2 s |
| 记忆检索 | 本地向量/关键词 | 0 | 0 | 10–50 ms |
| 记忆写入 | SQLite | 0 | 0 | 5–20 ms |
| 合计 | 2 次 LLM | 1700 | 350 | 3–6 s |

如果玩家每 10 秒发一句，单个玩家一小时 360 句，约 61 万输入 token、12.6 万输出 token。按输入 0.5 元/百万、输出 1.5 元/百万：

$$
0.61 \times 0.5 + 0.126 \times 1.5 \approx 0.49 \text{ 元/玩家/小时}
$$

这还没算背景对话。三个 NPC 每 30 秒一次批量生成，一小时 120 次，每次约 800 输入、300 输出：

$$
120 \times (0.0008 \times 0.5 + 0.0003 \times 1.5) \approx 0.10 \text{ 元/小时}
$$

所以一个玩家一小时的 LLM 成本大约 0.6 元。十个玩家同时在线，一小时 6 元；一天 8 小时就是 48 元。教学演示可以接受，公开运营必须做缓存、限流和分级模型。

### 5.2 并发的真实上限

| 资源 | 限制 | 当前代码 | 建议 |
| --- | --- | --- | --- |
| 事件循环 | 单线程 | 同步 LLM 调用阻塞 | `run_in_threadpool` 或改 `def` |
| LLM RPM | 提供商配额 | 每个玩家两次调用 | 全局 `Semaphore` + 队列 |
| SQLite | 写锁 | 每轮两次写入 | 单写者或 WAL |
| 内存 | 每 NPC 一个 Agent | 玩家多了历史膨胀 | 每玩家会话隔离 + 清理 |
| 前端 | 30 秒轮询 | 所有客户端同时拉 | 加随机抖动 |

最关键的是第一行。FastAPI 的 `async def` 不是“自动并发”，它只是“可以在 await 时切换”。如果函数里没有 `await`，而是同步网络调用，事件循环就被占住。一个玩家对话 4 秒，十个玩家同时来，第十个要等 40 秒。

### 5.3 记忆与关系的存储设计

| 数据 | 当前 | 问题 | 建议 |
| --- | --- | --- | --- |
| 对话记忆 | 每 NPC 一个 SQLite | 不按玩家隔离 | 加 `player_id` 过滤 |
| 好感度 | 进程内字典 | 重启丢失 | SQLite 表 + 启动加载 |
| 背景对话 | 进程内字典 | 重启丢失，可接受 | 缓存，不持久化 |
| NPC 人设 | 代码常量 | 改人设要重启 | 配置化，支持热更新 |

记忆库的增长也要算：每轮 2 条，100 轮 200 条，`max_capacity=100` 会淘汰旧记忆；但如果按 NPC 共享，100 条要分给所有玩家，每个人能留下的更少。

### 5.4 帧率与延迟的边界

Godot 目标 60 FPS，每帧 16.7 ms。HTTP 请求不占渲染线程，网络延迟不会直接掉帧；真正要监控的是服务端 P95 延迟，以及 `_process` 里的大 JSON 解析、节点创建和一次性 `append_text`。建议埋点 `chat_request_duration_ms`、`affinity_analysis_duration_ms`、`batch_generation_duration_ms`、`memory_retrieval_duration_ms`，这四个指标能回答“玩家为什么觉得 NPC 反应慢”。

---

## 6. 与另两套教程的分工

| 教程 | 本章对应的内容 | 本章不重复什么 |
| --- | --- | --- |
| Happy-LLM 第七章 §1.7 | 工程指标：延迟、吞吐、成本 | 不再列评测指标全集 |
| Happy-LLM 第七章 §3.7 | Agent 安全边界：提示注入、权限 | 不再展开威胁建模 |
| Happy-LLM 第七章 §3.8 | 可观测性：日志、追踪 | 不再讲 tracing 框架 |
| Base LLM 第 12 章 §2.1 | 同步调用阻塞事件循环 | 不再推导 FastAPI 并发 |
| Base LLM 第 12 章 §2.5 | 并发上限与排队 | 不再算线程池公式 |
| 本章 | 人设一致性、记忆隔离、好感度状态机、游戏通信 | 不重复模型原理 |

一句话：**Happy-LLM 讲“Agent 怎么记事”，本章讲“记的事会不会串味、关系数值会不会崩、后端会不会被一句话拖死”**。

---

## 7. 练习

### 练习 1：给好感度补边界测试（15 分钟）

目标：把 E2 的四个错位点抓出来。

步骤：

1. 写一个参数化测试，输入 0、19、20、39、40、59、60、79、80、100。
2. 断言 `get_affinity_level` 的返回值。
3. 对照正文的 `<=` 版本，列出差异。
4. 修一处，让两边一致。

验收：测试覆盖十个点；至少抓到四个边界差异；修完后全部通过。

### 练习 2：给好感度加持久化（25 分钟）

目标：重启后关系不丢。

步骤：

1. 建一张 SQLite 表 `affinity(npc_name, player_id, score, updated_at)`。
2. `set_affinity` 后写库；启动时加载。
3. 用两个玩家各说一句话，重启服务，查分数。
4. 加一个 `GET /affinities` 验证。

验收：重启后分数不变；两个玩家的分数独立；写入失败有日志，不静默吞掉。

### 练习 3：复现事件循环阻塞（20 分钟）

目标：证明 `async def` 里同步调用会拖垮全局。

步骤：

1. 在 `npc_mgr.chat` 里加 `time.sleep(3)` 模拟 LLM。
2. 同时发三个 `/chat` 请求，记录第三个的完成时间。
3. 把路由改成 `def`，或包一层 `run_in_threadpool`，再测一次。
4. 对比两次的 P95。

验收：改前第三个请求约等 9 秒，改后接近 3 秒；能用事件循环解释差异。

### 练习 4：修 Godot 的等待状态（20 分钟）

目标：让玩家在超时后能恢复。

步骤：

1. 发送时禁用 `send_button` 和 `player_input`。
2. 设置 `http_chat.timeout = 12`。
3. 在 `_on_chat_request_completed` 和 `_on_chat_error` 里恢复。
4. 把后端 sleep 15 秒，观察 UI 是否恢复。

验收：等待时按钮不可点；12 秒后恢复并提示；不会出现永久“等待回复...”。

### 练习 5：验证记忆隔离（20 分钟）

目标：证明不同玩家的记忆会串。

步骤：

1. 玩家 A 说“我最喜欢猫”，玩家 B 说“我最喜欢狗”。
2. 玩家 B 问“我喜欢什么”，记录回复。
3. 在 `retrieve_memories` 后按 `metadata["player_id"]` 过滤。
4. 再问一次，确认只出现 B 的记忆。

验收：修前 B 可能说出“猫”；修后只出现“狗”；测试可重复。

---

## 8. 速查表

| 概念 | 一句话 | 在本章哪里 |
| --- | --- | --- |
| 人设 | 稳定约束，不该被记忆改写 | `NPC_ROLES`、`create_system_prompt` |
| 记忆 | 每轮两条，10 条只够 5 轮 | `agents.py:147` |
| 隔离 | 记忆检索必须按 `player_id` 过滤 | `agents.py:204` |
| 好感度 | `s' = clamp(s + Δ, 0, 100)` | `relationship_manager.py:175` |
| 边界 | 20、40、60、80 四个点最容易错 | `get_affinity_level` |
| 持久化 | 好感度只在内存，重启归零 | `affinity_scores` 字典 |
| 异步 | `async def` 里不要跑同步 LLM | `main.py:104` |
| 超时 | Godot 请求不设超时会永远等 | `api_client.gd:45` |
| 批量 | 一次生成三个 NPC，30 秒一轮 | `batch_generator.py` |

---

## 9. 参考资料

- 正文：`docs/chapter15/第十五章 构建赛博小镇.md`
- 后端入口：`code/chapter15/Helloagents-AI-Town/backend/main.py`
- NPC 与记忆：`code/chapter15/Helloagents-AI-Town/backend/agents.py`
- 好感度：`code/chapter15/Helloagents-AI-Town/backend/relationship_manager.py`
- 批量生成：`code/chapter15/Helloagents-AI-Town/backend/batch_generator.py`
- 状态管理：`code/chapter15/Helloagents-AI-Town/backend/state_manager.py`
- Godot 客户端：`code/chapter15/Helloagents-AI-Town/helloagents-ai-town/scripts/api_client.gd`
- 对话 UI：`code/chapter15/Helloagents-AI-Town/helloagents-ai-town/scripts/dialogue_ui.gd`
- Happy-LLM：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §1.7、§3.7、§3.8
- Base LLM：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1、§2.5、§2.6
