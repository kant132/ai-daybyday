# 第 13 章：智能旅行助手——多智能体 + MCP 的全栈项目

> **对应 hello-agents**：`docs/chapter13/第十三章 智能旅行助手.md`（1581 行）+ `code/chapter13/helloagents-trip-planner/`（FastAPI 后端、Vue 3 前端、高德 MCP）
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3 最小闭环、§3.6 工具设计、§3.7 安全边界
>
> **对应 Base LLM**：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1 `async def` 里跑同步推理、§2.5 并发上限、§2.6 流式输出
>
> **一句话**：这一章真正要学的不是“四个 Agent 怎么聊天”，而是**怎样把一次长耗时、会失败、按调用计费的规划任务，拆成职责清楚、交接可验、失败可解释的流水线**；代码做到了“能跑”，但离“能交付”还差一层契约和一层并发。

---

## 1. 这一章在课程里的位置

第 12 章讲评估，回答“怎么知道系统变好了”；第 13 章第一次把前面所有零件装进一个**有前端、有后端、有外部 API、有密钥**的完整项目。它不是一个更大的 demo，而是从“单文件脚本”跨到“系统”的那一步：

```text
ch7  HelloAgents：SimpleAgent / ToolRegistry / 生命周期
ch8  记忆：本章几乎不用，旅行计划不需要跨会话记忆
ch10 MCP：把高德地图包装成工具
ch12 评估：本章只留下一个 health 接口，没有真正的评测
ch13 全栈：请求 -> 多角色检索 -> 结构化计划 -> 前端展示
```

这一章给后面两章提供了三个可复用的骨架：

| 能力 | 第 13 章的做法 | 后面谁继续用 |
| --- | --- | --- |
| 角色拆分 | 景点、天气、酒店、规划四个 Agent | 第 14 章改成规划、执行、报告 |
| 外部工具 | 高德 MCP，一次启动、多 Agent 共享 | 第 14 章换成搜索工具 |
| 长请求接口 | `POST /api/trip/plan` 同步返回 | 第 14 章改成 SSE 流式 |

先给结论：**第 13 章是“工作流”，不是“多智能体协商”**。四个 Agent 之间没有消息总线、没有投票、没有互相 critique；它们只是四个带不同提示词和工具的 LLM 节点，由 `plan_trip` 这个 Python 函数按固定顺序调用。把它叫多智能体没有问题，但读的时候要知道它的能力边界：**编排逻辑在代码里，不在模型里**。

---

## 2. 概念主线：职责边界与交接契约

### 2.1 三个逻辑角色，四个实际 Agent

正文常把系统讲成“规划、搜索、汇总”三角色。落到代码，搜索角色被拆成了三个 Agent，因为它们的**失败域**不同：

| 逻辑角色 | 实际 Agent | 输入 | 输出 | 主要失败 |
| --- | --- | --- | --- | --- |
| 搜索 | 景点搜索 | 城市、偏好 | 景点文本 | 关键词太窄、高德无结果、配额耗尽 |
| 搜索 | 天气查询 | 城市 | 天气文本 | 城市名不识别、天气接口超时 |
| 搜索 | 酒店推荐 | 城市、住宿偏好 | 酒店文本 | 酒店关键词被泛化、价格缺失 |
| 汇总 | 行程规划 | 三段文本 + 原始请求 | `TripPlan` JSON | JSON 截断、日期错位、经纬度编造 |

“按失败域拆”比“按智能拆”更有工程意义。景点、天气、酒店三者互不依赖，本该并行；规划必须等三者都完成，是天然的汇合点。这就是一张有向无环图：

```text
TripRequest
   ├── 景点搜索 ──┐
   ├── 天气查询 ──┼──> 行程规划 ──> TripPlan
   └── 酒店推荐 ──┘
```

代码实际执行的是这条图的**一条串行拓扑序**：景点 → 天气 → 酒店 → 规划。正确，但慢。

### 2.2 交接契约不是“一段字符串”

系统里有两个层次的契约：

1. **入口契约**：`TripRequest` 用 Pydantic 定义，`travel_days` 限制在 1–30，字段类型明确。
2. **出口契约**：`TripPlan` 用 Pydantic 定义，`days` 是必填列表，`budget` 可选，`weather_info` 可为空。

中间的 Agent 交接却是**纯字符串**。这意味着：

| 交接点 | 实际传递 | 能验证什么 | 不能验证什么 |
| --- | --- | --- | --- |
| 搜索 Agent → 规划 Agent | 一段自然语言 | 非空、长度 | 是否真的来自工具、是否编造 |
| 规划 Agent → `_parse_response` | 一段可能带 Markdown 的文本 | 能否提取 JSON | 字段语义、日期一致性 |
| `_parse_response` → `TripPlan` | Python dict | Pydantic 类型 | 经纬度是否在城市内、预算是否加总正确 |

一个成熟的交接契约至少应包含：

```json
{
  "role": "attraction_search",
  "status": "ok",
  "city": "北京",
  "query": "历史文化",
  "items": [
    {"name": "故宫博物院", "address": "东城区景山前街4号", "lng": 116.397, "lat": 39.918, "source": "amap"}
  ],
  "error": null,
  "elapsed_ms": 1830
}
```

这样规划 Agent 才能区分“真的没有景点”和“工具挂了”。当前代码把两者都变成一段空字符串或错误文本，规划 Agent 只能猜。

### 2.3 串行与并行的时延账

设单次 LLM 调用为 $t_L$，单次 MCP 工具调用为 $t_M$，规划调用为 $t_P$。当前实现的墙钟时间近似：

$$
T_{\text{serial}} = 3(t_L + t_M) + t_P
$$

如果三个搜索并行：

$$
T_{\text{parallel}} = \max(t_L + t_M,\; t_L + t_M,\; t_L + t_M) + t_P = t_L + t_M + t_P
$$

代入一组保守值：$t_L = 2.5$ 秒，$t_M = 1.5$ 秒，$t_P = 4$ 秒。

| 方案 | 计算 | 墙钟时间 | 用户感受 |
| --- | --- | --- | --- |
| 串行 | 3 × 4 + 4 | 16 秒 | 转圈很久，容易以为卡死 |
| 并行 | 4 + 4 | 8 秒 | 仍慢，但可接受 |

如果每个搜索 Agent 还要多一轮“工具结果 → 自然语言”的 LLM 调用，串行会变成 $3 \times (2t_L + t_M) + t_P \approx 23.5$ 秒。这就是为什么正文的“多智能体协作”在真实网络下经常要等半分钟。

### 2.4 失败是怎样传递的

当前代码的失败处理是“折叠”：

| 失败点 | 代码行为 | 上游看到什么 | 最终后果 |
| --- | --- | --- | --- |
| 高德 MCP 超时 | `except` 打印后返回空串 | 规划 Agent 收到“景点信息为空” | 可能编造景点 |
| 高德返回空结果 | Agent 仍可能生成一段解释 | 一段自然语言 | 无法区分“无结果”与“失败” |
| 规划 JSON 截断 | `_parse_response` 捕获异常 | 调用 `_create_fallback_plan` | 返回假计划，接口仍 `success=true` |
| `TripPlan` 字段缺失 | Pydantic 抛错 | 同样进入 fallback | 用户不知道数据是假的 |
| 前端超时 | axios 120 秒后报错 | 后端可能仍在跑 | 用户重试，重复计费 |

最危险的是最后两行：**系统把“降级”包装成了“成功”**。工程上至少要在响应里加 `degraded: true`、`degraded_reason`，并在前端明确显示“这是备用行程，景点为示例数据”。

---

## 3. 机制拆解

### 3.1 启动：一个 MCP 进程，三个 Agent 共享

初始化在 `MultiAgentTripPlanner.__init__` 里完成：

```python
self.amap_tool = MCPTool(
    name="amap",
    description="高德地图服务",
    server_command=["uvx", "amap-mcp-server"],
    env={"AMAP_MAPS_API_KEY": settings.amap_api_key},
    auto_expand=True
)
```

三个搜索 Agent 都 `add_tool(self.amap_tool)`，共享同一个 MCPTool 实例。这样做的好处是只启动一个 MCP 子进程，工具列表只拉一次；代价是：

- 三个 Agent 的调用在同一个 MCP 连接上排队，并发能力受 MCP server 限制；
- 任何一个 Agent 触发工具异常，可能影响共享实例的状态；
- `auto_expand=True` 会在启动时把 `maps_*` 工具展开成独立工具，启动时间和日志都会变长；
- `uvx` 意味着运行时要从 PyPI 拉包，离线或网络差时启动直接失败。

`env` 里的变量名是 `AMAP_MAPS_API_KEY`，不是 `AMAP_API_KEY`。这不是随便起的：`amap-mcp-server` 读的是前者，后端配置类里的字段 `amap_api_key` 只是应用自己的命名。两者必须在部署时对齐，否则 MCP 进程拿不到 key，工具调用会返回鉴权错误。

### 3.2 提示词：工具调用被写死在查询里

景点查询的构造是这一章最值得警惕的代码：

```python
query = (
    f"请使用amap_maps_text_search工具搜索{request.city}的{keywords}相关景点。\n"
    f"[TOOL_CALL:amap_maps_text_search:keywords={keywords},city={request.city}]"
)
```

这段代码把 `[TOOL_CALL:...]` 直接拼进用户消息。表面上看，Agent“决定”调用工具；实际上是**开发者替它决定了**。模型只负责把工具返回的内容转成自然语言，或者在格式不对时胡说。

这会带来三个问题：

1. **偏好只取第一个**：`keywords = request.preferences[0]`，用户选“历史文化 + 美食”时，美食被丢掉。
2. **没有转义**：城市名或关键词里出现逗号、方括号时，工具调用格式会被破坏。
3. **没有重试**：工具失败后 Agent 可能生成“未找到”，但不会换关键词再试。

真正的工具调用应该由模型根据 `tools` schema 生成结构化参数，代码只做校验和执行；如果受限于模型能力必须用文本协议，至少要把参数做 JSON 编码，并在解析失败时回退到默认关键词。

### 3.3 解析与兜底：Pydantic 只校验类型，不校验语义

`_parse_response` 支持三种提取方式：` ```json ` 代码块、普通代码块、首尾大括号。解析成功后直接 `TripPlan(**data)`。这层校验只能保证：

- `days` 是列表；
- `date` 是字符串；
- `location` 里有 `longitude` 和 `latitude` 两个浮点数。

它不能保证：

- `end_date` 是否晚于 `start_date`；
- `travel_days` 是否等于 `days` 的长度；
- 景点经纬度是否落在请求城市；
- `budget.total` 是否等于各分项之和；
- 同一天是否安排了 2–3 个景点、三餐是否齐全。

所以“Pydantic 校验通过”不等于“计划合理”。要做质量门，应该在 `TripPlan` 上加 `model_validator`，把跨字段规则写进去；或者在 `plan_trip` 返回前跑一个 `validate_plan` 函数，把不合规的字段降级并记录原因。

兜底函数 `_create_fallback_plan` 更直接：

```python
location=Location(
    longitude=116.4 + i * 0.01 + j * 0.005,
    latitude=39.9 + i * 0.01 + j * 0.005
)
```

无论用户请求的是上海、广州还是乌鲁木齐，备用景点都会落在北京天安门附近。这不是“兜底”，这是**用看似合理的数据掩盖失败**。如果必须保留 fallback，至少应该：

- 用请求城市的中心坐标，而不是硬编码北京；
- 景点名标注“示例”，不要伪装成真实 POI；
- 在响应里返回 `degraded=true` 和原因；
- 前端用明显样式提示用户。

### 3.4 接口与前端：同步返回 + sessionStorage

后端只有一个核心接口：

```python
@router.post("/plan", response_model=TripPlanResponse)
async def plan_trip(request: TripRequest):
    agent = get_trip_planner_agent()
    trip_plan = agent.plan_trip(request)
    return TripPlanResponse(success=True, message="旅行计划生成成功", data=trip_plan)
```

`async def` 里调用同步的 `plan_trip`，而 `plan_trip` 内部是阻塞的网络请求和 LLM 调用。FastAPI 的事件循环会被这个请求占住，其他请求（包括 `/health`）只能等。Base LLM 第 12 章 §2.1 已经把这个问题讲透：**要么用 `def` 让 FastAPI 丢到线程池，要么显式 `run_in_threadpool`，不要在 `async def` 里做同步 IO**。

前端拿到响应后，把计划塞进 `sessionStorage`，再跳到结果页：

```typescript
sessionStorage.setItem('tripPlan', JSON.stringify(response.data))
router.push('/result')
```

这样做的结果是：刷新结果页还能恢复，但**换标签页、复制链接、从历史记录重新打开都会丢**。正文示例里的 `router.push({ name: 'result', state: { tripPlan } })` 既不是当前代码的写法，也不能解决刷新丢失。更稳的做法是后端生成 `plan_id`，前端用 `/result/:planId` 重新拉取。

### 3.5 并发：不是“能不能”，是“要不要”

三个搜索 Agent 完全独立，理论上可以并发。但当前代码没有并发，原因可能有三：

- 共享一个 `MCPTool` 实例，作者不确定它是否线程安全；
- 共享一个 `HelloAgentsLLM` 实例，担心历史或连接竞争；
- 串行更容易调试，日志顺序清楚。

这不是错的取舍，但要算账：串行让每个用户多等 8–15 秒，在高峰期会把并发请求堆在事件循环里。正确做法是给每个搜索 Agent 独立的工具实例或连接池，用 `asyncio.gather` 或线程池并发，再用 `Semaphore` 限制同时打高德的数量。

---

## 4. 代码核对与勘误

下面每一条都能在仓库里复核。正文行号以当前 `docs/chapter13/第十三章 智能旅行助手.md` 为准。

| 编号 | 位置 | 正文或代码的写法 | 实际行为 | 影响 |
| --- | --- | --- | --- | --- |
| E1 | `backend/app/api/routes/trip.py:78` | `agent.agent.name` | `MultiAgentTripPlanner` 没有 `.agent` 属性 | `/api/trip/health` 抛 `AttributeError`，返回 503 |
| E2 | `backend/app/agents/trip_planner_agent.py:291` | 查询里硬编码 `[TOOL_CALL:...]` | 工具调用由模板决定，不是模型决策 | 偏好只取第一个，参数无转义，失败无重试 |
| E3 | `backend/app/services/amap_service.py:87` | `TODO` 后 `return []` | POI 搜索永远空结果 | `/api/poi/search` 返回 `success=true` 但无数据 |
| E4 | `backend/app/services/amap_service.py:116` | `TODO` 后 `return []` | 天气查询永远空结果 | 规划 Agent 收不到天气，可能自行编造 |
| E5 | `backend/app/services/amap_service.py:182` | `TODO` 后 `return {}` | 路线规划永远空字典 | 前端无法展示路线，错误被吞掉 |
| E6 | `backend/app/services/amap_service.py:213` | `TODO` 后 `return None` | 地理编码永远失败 | 地址无法转坐标 |
| E7 | `docs/chapter13/第十三章 智能旅行助手.md:568` | `SimpleAgent(name="景点搜索"prompt=...)` | 缺少逗号，是语法错误 | 照抄无法运行 |
| E8 | `docs/chapter13/第十三章 智能旅行助手.md:1122` | `router.push({ name: 'result', state: ... })` | 实际路由名是 `Result`，且用 sessionStorage | 照抄跳转失败或丢数据 |
| E9 | `docs/chapter13/第十三章 智能旅行助手.md:700` | `command`、`args`、`AMAP_API_KEY` | 实际是 `server_command`、`AMAP_MAPS_API_KEY` | MCP 启动或鉴权失败 |
| E10 | `backend/requirements.txt:2` | `hello-agents[protocols]` | 第 10 章用的是 `hello-agents[protocol]` | 安装 extra 名称不一致，可能装不上 |

### 4.1 E1：健康检查为什么会 503

`MultiAgentTripPlanner` 的字段是 `attraction_agent`、`weather_agent`、`hotel_agent`、`planner_agent`，没有 `agent`。所以：

```python
"agent_name": agent.agent.name,
"tools_count": len(agent.agent.list_tools())
```

第一行就会抛异常，被 `except` 捕获后转成 503。健康检查本来是最应该稳定的接口，结果它自己先挂了。修法有两种：

```python
"agent_name": agent.planner_agent.name,
"tools_count": len(agent.attraction_agent.list_tools()),
```

或者给 `MultiAgentTripPlanner` 加一个 `health()` 方法，返回各 Agent 的工具数和 MCP 是否可用。后者更适合生产，因为健康检查应该覆盖依赖，而不只是返回一个名字。

### 4.2 E2：所谓“Agent 自主决策”其实是模板

看 `_build_attraction_query` 的注释：“直接包含工具调用”。作者知道自己在做什么，但正文把它描述成 Agent 根据用户偏好选择工具，这就夸大了。真实能力是：

- 模型可以把工具返回的 JSON 转成自然语言；
- 模型可以在工具失败时编一个“没有找到”；
- 模型不能自己换关键词、自己重试、自己判断配额。

这不是否定这个实现。教学项目里用文本协议降低门槛是合理的；但读的时候要把它归到“**模板化工作流**”，而不是“自主 Agent”。

### 4.3 E3–E6：服务层是“半成品”

`amap_service.py` 里四个方法在打印结果后直接 `TODO` 返回空值。更关键的是，`trip_planner_agent.py` **根本没有用这个服务层**，它自己创建了一个 `MCPTool`。也就是说：

- 服务层是给 `/api/poi`、`/api/map` 这些路由用的；
- 主流程走的是另一条路；
- 两条路的鉴权、错误处理、解析逻辑不一致。

这类“看起来有服务层，实际主流程绕过”的结构，是教学项目里最常见的架构债。读代码时不要只看目录结构，要跟一遍调用链。

### 4.4 E7–E9：正文示例与代码的三处漂移

- 第 568 行的 `SimpleAgent(name="景点搜索"prompt=...)` 少了逗号，是硬语法错误；
- 第 1122 行用 `name: 'result'`，而 `frontend/src/main.ts:19` 注册的是 `name: 'Result'`，Vue Router 区分大小写；
- 第 700 行用 `command`、`args`、`AMAP_API_KEY`，实际 `MCPTool` 用 `server_command`，环境变量是 `AMAP_MAPS_API_KEY`。

这三处都属于“照抄跑不起来”的问题。正文更新后应同步修，或者在每段代码前标注“以代码仓为准”。

### 4.5 E10：`protocols` 与 `protocol`

`backend/requirements.txt:2` 写的是：

```text
hello-agents[protocols]>=0.2.4,<=0.2.9
```

而第 10 章的安装命令用的是 `hello-agents[protocol]`。两个 extra 名只有一个是对的。PyPI 的 extras 名称由包的 `pyproject.toml` 决定，写错时 pip 会警告“does not provide the extra”并继续安装，但 MCP 依赖可能没装，运行时才报 `ModuleNotFoundError`。这类错误不会在安装阶段硬失败，特别隐蔽。

**需现场确认**：当前 `hello-agents` 0.2.9 的 `pyproject.toml` 里到底提供 `protocol` 还是 `protocols`，以及是否两者都保留。无论答案是什么，两章不一致本身是可以复核的文档缺陷。

### 4.6 还有一处：fallback 的北京坐标

`trip_planner_agent.py:393` 用 `116.4`、`39.9` 作为基准，无论请求城市是什么。这个不是正文与代码不一致，而是代码本身的降级缺陷。建议在笔记里单独标出来，因为它会让“演示看起来成功”，但数据完全错误。

---

## 5. 工程落地与成本账

### 5.1 一次规划的调用账

按最保守的路径估算：三个搜索 Agent 各两轮 LLM（决定调用 + 总结结果），规划 Agent 一轮。

| 阶段 | LLM 调用 | 输入 token | 输出 token | 延迟 |
| --- | --- | --- | --- | --- |
| 景点搜索 | 2 | 1500 | 500 | 2.5 s + 1.5 s |
| 天气查询 | 2 | 1200 | 300 | 2.5 s + 1.5 s |
| 酒店推荐 | 2 | 1500 | 500 | 2.5 s + 1.5 s |
| 行程规划 | 1 | 4000 | 2000 | 4 s |
| 合计 | 7 | 8200 | 3300 | 约 16 s |

如果模型单价是输入 0.5 元/百万 token、输出 1.5 元/百万 token，一次规划约：

$$
0.0082 \times 0.5 + 0.0033 \times 1.5 \approx 0.009 \text{ 元}
$$

看起来便宜，但这是**一次成功**的成本。加上重试、用户重复点击、失败后重新生成，实际成本按 2–3 倍算。若日活 1000、每人 2 次规划，一天约 20–60 元，一个月 600–1800 元。真正的大头不是 token，而是高德配额和工程时间。

### 5.2 高德 MCP 的配额与鉴权

高德开放平台的 key 有类型之分：Web 服务、Web 端、Android、iOS。MCP server 用的是 **Web 服务** key，且要开通“搜索 POI”“天气查询”“路径规划”等对应服务。常见坑：

- key 类型不对：浏览器 key 调服务端接口会被拒；
- 未开通服务：返回 `INVALID_USER_SCODE` 或权限错误；
- QPS 超限：并发一高就返回错误，但当前代码会把错误吞成空结果；
- 日配额：教学账号额度小，演示当天可能用完。

工程上应做：

1. **缓存**：按 `(city, keywords, citylimit)` 缓存 POI 结果 10–30 分钟，天气缓存 10 分钟。
2. **超时**：MCP 调用设 8–10 秒超时，不要让请求无限等。
3. **重试**：只对超时和 5xx 重试，最多 2 次，指数退避；鉴权错误不重试。
4. **熔断**：连续 5 次失败后短路 60 秒，直接返回降级结果。
5. **可观测**：记录每次调用的 `tool_name`、耗时、是否命中缓存、错误码。

### 5.3 接口形态：同步 120 秒是危险的

前端 axios 设置了 `timeout: 120000`。这意味着：

- 后端只要超过 120 秒，前端就报错；
- 但后端线程/事件循环可能还在跑，继续消耗 token 和高德配额；
- 用户看到失败后重试，可能同时跑两个规划。

更好的形态是“提交任务 + 轮询/流式”：

```text
POST /api/trip/jobs        -> {job_id}
GET  /api/trip/jobs/{id}   -> {status, progress, result}
GET  /api/trip/jobs/{id}/events (SSE)
```

这样前端可以显示“正在搜索景点”“正在生成计划”，也能在超时后安全重试。第 14 章会用 SSE 做类似的事，可以对照。

### 5.4 部署检查表

| 项目 | 最低要求 | 本章代码现状 |
| --- | --- | --- |
| 依赖锁定 | 固定 `hello-agents` 与 `amap-mcp-server` 版本 | 只有范围约束，MCP 用 `uvx` 拉最新 |
| 密钥 | `.env.example` 写清楚变量名 | 正文与代码变量名不一致 |
| 启动 | 一条命令起后端和前端 | 需要分别装依赖、分别启动 |
| 健康检查 | 覆盖 LLM、MCP、配置 | 当前会 503 |
| 日志 | 请求 id、阶段耗时、错误码 | 只有 print |
| 降级 | 明确标记、前端可见 | fallback 伪装成功 |

---

## 6. 与另两套教程的分工

| 教程 | 本章对应的内容 | 本章不重复什么 |
| --- | --- | --- |
| Happy-LLM 第七章 §3.3 | function calling 的最小闭环：模型输出工具名和参数，运行时执行并回填 | 不再解释“什么是工具调用” |
| Happy-LLM 第七章 §3.6 | 工具描述、参数 schema、错误返回比 prompt 更重要 | 不再列工具描述模板 |
| Happy-LLM 第七章 §3.7 | Agent 的安全边界：密钥、权限、注入 | 不再展开威胁建模 |
| Base LLM 第 12 章 §2.1 | `async def` 里跑同步推理会阻塞事件循环 | 不再推导 FastAPI 并发模型 |
| Base LLM 第 12 章 §2.6 | 流式输出的 TTFT 与 TPOT | 不再写 SSE 协议细节 |
| 本章 | 多角色交接契约、串行与并行时延、MCP 配额、降级可解释 | 不重复模型原理 |

一句话：**Happy-LLM 教你“工具调用长什么样”，Base LLM 教你“服务怎么不阻塞”，本章教你“多个角色怎么交接、失败怎么不让用户误解”**。

---

## 7. 练习

### 练习 1：修好健康检查（10 分钟）

目标：让 `/api/trip/health` 返回 200，并包含每个 Agent 的工具数。

步骤：

1. 启动后端，`curl http://localhost:8000/api/trip/health`，记录 503 和 traceback。
2. 把 `agent.agent.name` 改成 `agent.planner_agent.name`。
3. 增加 `attraction_tools`、`weather_tools`、`hotel_tools` 三个字段。
4. 再 curl 一次。

验收：HTTP 200；`agent_name` 非空；三个工具数字段都存在；不依赖真实 LLM key 也能返回。

### 练习 2：测一次串行与并行的差距（20 分钟）

目标：用假 LLM 和假 MCP 复现时延账。

步骤：

1. 写一个 `fake_search(delay=1.5)`，`time.sleep` 后返回固定文本。
2. 串行调用三次，记录总时间。
3. 用 `ThreadPoolExecutor(max_workers=3)` 并行调用三次，记录总时间。
4. 把结果填进一张三行的表。

验收：并行时间接近单次延迟，而不是三倍；能解释为什么真实系统不能无脑并发（共享 MCP、配额、限流）。

### 练习 3：给交接契约加负向测试（20 分钟）

目标：证明“解析成功”不等于“计划合理”。

步骤：

1. 构造四个 `planner_response`：缺 `days`、`end_date` 早于 `start_date`、`days` 长度与 `travel_days` 不符、经纬度全为 0。
2. 分别调用 `_parse_response`，记录是否进入 fallback。
3. 给 `TripPlan` 加一个 `model_validator`，至少拦住前三种。

验收：四个用例都有明确结果；至少两个从“静默通过”变成“明确报错或降级”；测试可重复运行。

### 练习 4：给 MCP 调用加超时与熔断（25 分钟）

目标：让高德挂掉时，接口在 10 秒内返回可解释的降级结果。

步骤：

1. 把 `amap_tool.run` 包一层 `try/except`，加 8 秒超时（线程或信号）。
2. 连续失败 3 次后打开熔断，60 秒内直接返回 `degraded`。
3. 在响应里加 `degraded` 和 `degraded_reason`。
4. 用错误 key 跑一次，确认不会等满 120 秒。

验收：错误 key 下 10 秒内返回；响应含 `degraded=true`；日志有错误码和耗时；恢复 key 后熔断能自动关闭。

### 练习 5：算一遍真实成本（15 分钟）

目标：把 token 账变成一张可复核的表。

步骤：

1. 用 `tiktoken` 或模型自带 tokenizer 统计一次请求的输入/输出 token。
2. 按你实际使用的模型价格，算一次规划成本。
3. 假设日活 1000、每人 2 次、重试率 30%，算月成本。
4. 对比“串行 + 无缓存”和“并行 + 缓存”两种方案。

验收：表里每个数字都有来源（tokenizer 输出或价目表）；月成本误差不超过 20%；能指出最值得优化的一项。

---

## 8. 速查表

| 概念 | 一句话 | 在本章哪里 |
| --- | --- | --- |
| 职责边界 | 按失败域拆角色，不按“智能”拆 | 景点、天气、酒店、规划四个 Agent |
| 交接契约 | 角色之间传结构化结果，不传“一段话” | 当前是字符串，建议改 JSON |
| 串行时延 | $3(t_L+t_M)+t_P$ | `plan_trip` 的顺序调用 |
| 并行时延 | $t_L+t_M+t_P$ | 三个搜索本可 `gather` |
| MCP 鉴权 | key 类型、环境变量名、开通服务 | `AMAP_MAPS_API_KEY` |
| 降级 | 失败要可见，不要伪装成功 | `_create_fallback_plan` |
| 阻塞 | `async def` 里不要跑同步 IO | `trip.py:20` 调 `plan_trip` |
| 前端状态 | sessionStorage 只适合临时演示 | `Home.vue:299`、`Result.vue:330` |

---

## 9. 参考资料

- 正文：`docs/chapter13/第十三章 智能旅行助手.md`
- 后端入口：`code/chapter13/helloagents-trip-planner/backend/app/api/main.py`
- 多 Agent 实现：`code/chapter13/helloagents-trip-planner/backend/app/agents/trip_planner_agent.py`
- 数据模型：`code/chapter13/helloagents-trip-planner/backend/app/models/schemas.py`
- 高德服务：`code/chapter13/helloagents-trip-planner/backend/app/services/amap_service.py`
- 前端路由：`code/chapter13/helloagents-trip-planner/frontend/src/main.ts`
- 前端请求：`code/chapter13/helloagents-trip-planner/frontend/src/services/api.ts`
- Happy-LLM：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3、§3.6、§3.7
- Base LLM：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2.1、§2.5、§2.6
