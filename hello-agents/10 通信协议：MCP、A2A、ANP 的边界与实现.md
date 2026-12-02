# 第 10 章：通信协议——MCP、A2A、ANP 的边界与实现

> **对应 hello-agents**：`docs/chapter10/第十章 智能体通信协议.md`（2446 行）+ `code/chapter10/01`–`14`、`weather-mcp-server/`
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3（function calling 状态机）、§3.6（工具设计）、§3.7（安全边界）
>
> **对应 Base LLM**：`../base-llm/12 模型部署：FastAPI、云服务器与 Docker.md` §2（HTTP、流式、并发与超时）、`../base-llm/14 大模型安全：威胁建模与护栏.md` §3（权限与鉴权）
>
> **一句话**：MCP 解决“智能体怎么用工具”，A2A 解决“智能体怎么找另一个智能体干活”，ANP 解决“开放网络里怎么发现和路由”。三者是**三层**，不是三个竞品；混着用会同时得到三套认证、三套错误处理和三套成本。

---

## 1. 这一章在课程里的位置

第 8、9 章都在单进程内：记忆、检索、上下文拼装。第 10 章把边界推到进程外：

```text
ch7 框架（Tool / Registry / Agent）
        ↓
ch8 记忆/RAG（单 Agent 的状态与知识）
        ↓
ch9 上下文工程（单 Agent 的预算）
        ↓
ch10 通信协议（跨进程、跨服务、跨组织）
        ↓
ch13–ch15 项目（多智能体 + MCP 的真实系统）
```

这一章的直接产出不是“会调三个 API”，而是**能判断什么时候不该用某个协议**。最小判据：

| 你的问题 | 先考虑 | 不要用 |
| --- | --- | --- |
| 让 Agent 读文件、查数据库、调 SaaS | MCP | A2A/ANP（对方不是 Agent） |
| 两个 Agent 互相委派任务、要进度和产物 | A2A | MCP（对方不是工具） |
| 开放网络里按能力发现服务、跨组织路由 | ANP | MCP/A2A（没有目录和身份层） |

---

## 2. 概念主线：三层协议，三种“谁调用谁”

### 2.1 三层对照

| 维度 | MCP | A2A | ANP |
| --- | --- | --- | --- |
| 解决的问题 | 智能体访问工具/资源/提示词 | 智能体之间委派任务、交换产物 | 开放网络的服务发现、身份、路由 |
| 谁调用谁 | Host/Client 调 Server 的工具 | Client Agent 调 Remote Agent | 任意节点按目录发现并调用 |
| 传输 | stdio、Streamable HTTP、SSE、内存 | HTTP + JSON-RPC/SSE | HTTP/JSON-LD、DID 通信 |
| 认证 | 进程继承；HTTP 靠网关/OAuth | OAuth2、mTLS（规范层） | DID 签名（规范层） |
| 成熟度 | 高，生态最广 | 中，SDK 在收敛 | 低，白皮书/早期实现 |
| 本章代码的真实形态 | FastMCP 封装 | Flask RPC | 内存字典 |

这张表最重要的一列是“本章代码的真实形态”。正文讲的是协议理念，仓库跑的是**简化实现**；不把这两层分开，就会把“规范里应该有”当成“代码里已经能用”。

### 2.2 为什么不是“一个协议通吃”

三个协议解决的是不同的**信任边界**：

- MCP：你信任工具服务器，但不想让模型直接执行任意代码；边界在“工具契约”。
- A2A：你信任另一个 Agent 的能力，但不信任它的内部状态；边界在“任务和产物”。
- ANP：你不认识对方，需要先发现、再验身份、再决定是否调用；边界在“身份和目录”。

信任边界不同，认证、超时、重试、审计的粒度就不同。用一个协议硬套，最后一定会在某个边界上缺东西。

### 2.3 协议栈的实际位置

```text
应用层：Agent 编排、任务分解、结果合并
协议层：A2A（Agent↔Agent） / ANP（网络发现与路由）
工具层：MCP（Agent↔Tool）
传输层：stdio / HTTP / SSE / DIDComm
```

MCP 不是“低配 A2A”，A2A 也不是“多 Agent 版 MCP”。**MCP 的服务器通常不是 Agent，A2A 的对方通常不是工具**。把工具包装成 Agent 再走 A2A，会多一层 LLM 调用和一层序列化，除了“统一”没有收益。

---

## 3. 机制拆解

### 3.1 MCP：工具契约 + 传输解耦

MCP 的核心是 JSON-RPC 2.0 上的三个原语：

| 原语 | 作用 | 典型方法 |
| --- | --- | --- |
| Tools | 可调用的函数 | `tools/list`、`tools/call` |
| Resources | 可读的数据 | `resources/list`、`resources/read` |
| Prompts | 可复用的提示模板 | `prompts/list`、`prompts/get` |

一次调用的生命周期：

```text
Client → initialize（协议版本、能力）
Server → initialize result（server info、capabilities）
Client → tools/list
Server → [tool schema...]
Client → tools/call {name, arguments}
Server → content / isError
Client → shutdown
```

**关键设计是“传输解耦”**：同一套 JSON-RPC 消息可以跑在 stdio、HTTP、SSE 上。协议不关心消息怎么到，只关心消息长什么样。

| 传输 | 启动方式 | 适用 | 代价 |
| --- | --- | --- | --- |
| stdio | 父进程 spawn 子进程 | 本地工具、开发调试 | 每次连接一个进程；启动慢 |
| Streamable HTTP | 连 URL，通常 `/mcp` | 远程服务、多客户端 | 要处理会话、鉴权、超时 |
| SSE | 长连接 | 旧版/流式 | 逐步被 Streamable HTTP 取代 |
| 内存 | 直接传 FastMCP 实例 | 单测、内置工具 | 不能跨进程 |

### 3.2 MCP 工具展开：一个服务器变成 N 个工具

`MCPTool` 默认 `auto_expand=True`，会把服务器返回的每个工具包装成独立 `Tool`，名字加前缀：

```text
MCPTool(name="fs", server_command=[...])
  → fs_read_file
  → fs_write_file
  → fs_list_directory
```

这样做的好处是 Agent 的工具选择更直接；代价是**工具 schema 会全部进 prompt**。一个文件系统服务器 14 个工具，每个 schema 100–300 token，就是 1.4k–4.2k token 的固定开销。多接几个服务器，上下文很快被 schema 吃满。

### 3.3 A2A：任务、消息、产物

A2A 的规范概念比 MCP 重：

| 概念 | 含义 | 类比 |
| --- | --- | --- |
| Agent Card | 描述 Agent 的能力、端点、认证方式 | 名片/服务目录条目 |
| Task | 一次委派的工作单元 | 工单 |
| Message | 任务中的对话消息 | 评论 |
| Artifact | 任务的产出 | 附件/报告 |
| Task State | submitted/working/completed/failed/canceled | 工单状态 |

一个典型流程：

```text
Client → 获取 Agent Card
Client → 创建 Task（带消息）
Remote → working
Remote → 流式返回进度/消息
Remote → completed + Artifact
Client → 取 Artifact
```

**A2A 的重点不是“发消息”，而是“任务有状态、有产物、可查询”。** 如果只是同步问一句答一句，HTTP POST 就够了，不需要 A2A。

### 3.4 ANP：发现、身份、路由

ANP 的目标是开放网络，所以它比前两者多两个东西：

1. **发现**：Agent 把描述放在标准端点（如 `.well-known/agent-descriptions`），目录服务爬取建索引；
2. **身份**：用 DID 标识 Agent，请求带签名，对方解析 DID 拿公钥验签。

```text
Agent A → 发现服务：谁能做“中文 OCR”？
发现服务 → 返回候选列表（endpoint + DID + 能力）
Agent A → 用私钥签名请求 → Agent B
Agent B → 解析 DID → 验签 → 执行 → 返回
```

这套设计的价值在“无中心信任”：不需要一个平台给所有 Agent 发账号。代价是 DID 解析、密钥管理、签名规范都要自己接。

### 3.5 本章天气服务器：HTTP 传输的完整闭环

仓库的 `weather-mcp-server/server.py` 是本章唯一一个真正可部署的 MCP 服务器：

```python
weather_server = MCPServer(name="weather-server", ...)
weather_server.add_tool(get_weather)
weather_server.add_tool(list_supported_cities)
weather_server.add_tool(get_server_info)

port = int(os.getenv("PORT", 8081))
host = os.getenv("HOST", "0.0.0.0")
weather_server.run(transport="http", host=host, port=port)
```

关键事实：

| 项 | 值 | 证据 |
| --- | --- | --- |
| 传输 | HTTP | `server.py:81`、`88` |
| 默认端口 | 8081 | `server.py:77` |
| 监听地址 | 0.0.0.0 | `server.py:78` |
| 端点 | `http://host:port/mcp` | `server.py:84` |
| 客户端 | `MCPClient("http://127.0.0.1:8081/mcp")` | FastMCP 默认路径 |

启动后应该用 HTTP 客户端连，不要用 `MCPTool(server_command=["python", "server.py"])`。后者会按 stdio 启动，但服务器在等 HTTP 请求，双方握手对不上。

### 3.6 选型决策树

```text
对方是工具/数据库/文件系统？
  ├─ 是 → MCP
  └─ 否 → 对方是另一个 Agent？
        ├─ 是 → 需要任务状态/产物/进度？
        │      ├─ 是 → A2A
        │      └─ 否 → 普通 HTTP RPC 就够
        └─ 否 → 需要在开放网络发现陌生服务？
               ├─ 是 → ANP
               └─ 否 → 直接写死 endpoint
```

**不要为了“架构先进”上 ANP。** 没有跨组织发现需求时，ANP 的 DID 和目录只会增加运维负担。

---

## 4. 代码核对与勘误

### 4.1 正文的天气服务器是 stdio，仓库的是 HTTP

正文 10.5.1 的服务器代码最后是：

- `docs/chapter10/第十章 智能体通信协议.md:1981-1982`：`weather_server.run()`，无参数，默认 stdio

正文的测试脚本也按 stdio 连：

- `docs/chapter10/第十章 智能体通信协议.md:2004`：`MCPClient(["python", server_script])`

但仓库的 `weather-mcp-server/server.py` 已经改成 HTTP：

- `code/chapter10/weather-mcp-server/server.py:88`：`weather_server.run(transport="http", host=host, port=port)`

**影响**：照正文的测试脚本去连仓库的 `server.py`，客户端会 spawn 一个 stdio 子进程，而子进程启动的是 HTTP 服务器，stdin/stdout 上没有 MCP 握手消息，表现为超时/无响应。

README 也还是旧的：

- `code/chapter10/weather-mcp-server/README.md:30-38`：Claude Desktop 的 `command: python` stdio 配置
- `code/chapter10/weather-mcp-server/README.md:47-49`：`MCPTool(server_command=["python", "server.py"])`

这两段在 HTTP 版本上都跑不通。

**判断**：以 `server.py:88` 为准，它是为 Smithery 的 HTTP 运行时改的；正文和 README 是旧版。

**修法**：

```python
from hello_agents.protocols import MCPClient
client = MCPClient("http://127.0.0.1:8081/mcp")
```

或者保留 stdio 版本，另存为 `server_stdio.py`，不要让同一个文件同时承担两种传输。

### 4.2 正文说 A2A 是 P2P 网状，代码是 Flask 客户端/服务器

正文：

- `docs/chapter10/第十章 智能体通信协议.md:1122`：A2A 采用点对点（P2P）架构（网状拓扑）

0.2.9 的实现：

- `hello_agents/protocols/a2a/implementation.py:22-23`：`A2AServer` 的 docstring 写“使用 Flask 提供 HTTP API”
- `hello_agents/protocols/a2a/implementation.py:59-60`：`run` 启动 Flask
- `hello_agents/protocols/a2a/implementation.py:177-230`：`A2AClient` 用 `requests.post` 调 `/execute/<skill>` 和 `/ask`

这是**中心化的 HTTP RPC**，不是 P2P：

- 没有 Agent 之间的直接连接；
- 没有节点发现；
- 没有 Task/Artifact 生命周期；
- 没有 A2A 规范的 Agent Card 交换。

`A2AServer` 只是“把函数挂到 Flask 路由上”，`A2AClient` 只是“按名字 POST 一个技能”。

**判断**：正文讲的是 A2A 规范理念，代码是教学用 RPC 模拟。两者要分开读。

**影响**：如果你按正文设计“网状拓扑”，会发现代码里没有路由、没有重试、没有故障转移。所有 Agent 都必须知道对方的 URL，新增 Agent 要改客户端配置。

### 4.3 正文说 ANP 用 DID 和 `.well-known`，代码是内存字典

正文：

- `docs/chapter10/第十章 智能体通信协议.md:1688`：发现服务爬取 `.well-known/agent-descriptions`
- `docs/chapter10/第十章 智能体通信协议.md:1690`：用私钥签名，对方解析 DID 验签
- `docs/chapter10/第十章 智能体通信协议.md:1694`：DID 构建去中心化信任

0.2.9 的实现：

- `hello_agents/protocols/anp/implementation.py:61-66`：`ANPDiscovery` 内部就是 `self._services: Dict[str, ServiceInfo] = {}`
- `hello_agents/protocols/anp/implementation.py:68-83`：`register_service` 往字典里写
- `hello_agents/protocols/anp/implementation.py:96-140`：`discover_services` 遍历字典过滤

没有网络、没有 `.well-known`、没有 DID、没有签名、没有目录服务。`ANPNetwork` 也是内存里的节点表。

**判断**：这是“概念性实现”，框架源码自己也在 docstring 里写了（`hello_agents/tools/builtin/protocol_tools.py:631-634`）。正文的 DID 部分是规范介绍，不是本章代码的能力。

**影响**：两个进程各自 `ANPDiscovery()`，互相看不到对方的注册。所谓“服务发现”只在单进程内有效。

### 4.4 `MCPTool.run` 每次调用都新起一个 stdio 服务器

- `hello_agents/tools/builtin/protocol_tools.py:381`：`async with MCPClient(client_source, ...) as client:`

`MCPTool.__init__` 时 `_discover_tools()` 已经启动过一次服务器；之后每次 `run({"action":"call_tool"})` 又新建一个 `MCPClient`，`async with` 进入时再 spawn 一次。

**影响**：

- 每次工具调用都有进程启动 + import 开销（Python 服务器常见 0.3–1s）；
- 服务器里的内存状态不会跨调用保留；
- 高频调用时 CPU/内存抖动明显。

**修法**：长生命周期场景用 HTTP 传输，或自己持有 `MCPClient` 连接，不要每次 `run` 都重建。

### 4.5 A2A 调用失败时返回 error 字典，正文直接取 `result` 会得到 None

正文：

- `docs/chapter10/第十章 智能体通信协议.md:1362`：`response = client.execute_skill(...)`
- `docs/chapter10/第十章 智能体通信协议.md:1363`：`print(f"收到响应：{response.get('result')}")`

0.2.9 的 `execute_skill` 在异常时返回：

- `hello_agents/protocols/a2a/implementation.py:211-230`：`{"error": "...", "status": "error"}`

此时 `response.get("result")` 是 `None`，程序不崩，但打印“收到响应：None”，调用方误以为成功。

**修法**：先检查 `status == "error"` 或 `"error" in response`；生产代码不要用 `get("result")` 静默兜底。

### 4.6 Docker 健康检查永远返回成功

- `code/chapter10/weather-mcp-server/Dockerfile:28-29`：
  `HEALTHCHECK ... CMD python -c "import sys; sys.exit(0)"`

这个命令只启动 Python 然后退出 0，**不检查端口、不检查 MCP 握手、不检查上游 wttr.in**。服务器崩了，容器仍然显示 healthy。

**修法**：健康检查至少做一次 HTTP 请求：

```text
python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8081/mcp', timeout=2)"
```

更严谨的做法是发一个 MCP `initialize` 请求，确认协议层可用。

### 4.7 天气服务器监听 0.0.0.0 且没有认证

- `code/chapter10/weather-mcp-server/server.py:78`：`host = os.getenv("HOST", "0.0.0.0")`
- `code/chapter10/weather-mcp-server/server.py:88`：`run(transport="http", host=host, port=port)`

MCP 服务器默认没有认证。绑定 `0.0.0.0` 意味着同网络任何人都能调用 `get_weather`，也能看到 `list_supported_cities`。如果以后加了“读内部数据库”的工具，这就是一个未授权 API。

**修法**：默认绑 `127.0.0.1`；对外部署时放在反向代理后，加 OAuth/JWT；至少加 IP allowlist 和速率限制。

### 4.8 `npx -y` 直接执行下载的包，没有版本锁定

正文推荐社区服务器：

- `docs/chapter10/第十章 智能体通信协议.md:1031-1048`：Awesome MCP Servers、官方 servers
- `docs/chapter10/第十章 智能体通信协议.md:929`：`npx -y @modelcontextprotocol/server-github`

`npx -y` 会自动下载最新版并执行，没有锁版本、没有完整性校验。供应链攻击的入口就是这里。

**修法**：锁定版本（`@scope/pkg@1.2.3`），在隔离环境运行，限制网络和文件权限；不要把生产密钥传给社区服务器。

### 4.9 `smithery.yaml` 的运行时字段与正文说明不一致

正文配置说明写：

- `docs/chapter10/第十章 智能体通信协议.md:2195-2196`：`runtime` 是 `python/node`，`entrypoint` 是入口文件

仓库的 `smithery.yaml` 实际是：

- `code/chapter10/weather-mcp-server/smithery.yaml:16`：`runtime: container`
- 没有 `entrypoint`，用 `build.dockerfile` + `startCommand.type: http`

**判断**：以仓库文件为准。正文的字段说明是另一版 Smithery 配置，照抄会校验失败。

### 4.10 勘误优先级

| 优先级 | 问题 | 影响 | 建议 |
| --- | --- | --- | --- |
| P0 | 正文/README 用 stdio 连 HTTP 服务器 | 完全跑不通 | 统一用 `MCPClient(url/mcp)` |
| P0 | 天气服务器 0.0.0.0 无认证 | 未授权访问 | 绑 127.0.0.1 + 网关鉴权 |
| P1 | A2A 被描述成 P2P | 架构判断错误 | 认清是 Flask RPC |
| P1 | ANP 被描述成 DID 网络 | 能力误判 | 认清是内存字典 |
| P1 | `MCPTool.run` 每次 spawn | 延迟/状态丢失 | 长连接或 HTTP |
| P2 | A2A 错误静默成 None | 误判成功 | 检查 `status/error` |
| P2 | 健康检查空转 | 故障不报警 | 真正探活 `/mcp` |

---

## 5. 工程落地与成本账

### 5.1 假设

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| $T_{\text{base}}$ | 系统提示 + 用户问题 | 1,000 token |
| $T_{\text{schema}}$ | 每个工具的 schema | 200 token |
| $n_t$ | 展开后的工具数 | 20 |
| $t_{\text{spawn}}$ | stdio 服务器启动 | 0.6 s |
| $t_{\text{exec}}$ | 单次工具执行 | 0.2 s |
| $N$ | 工具调用次数 | 100 |
| $p_{in}$ | 输入单价 | 0.002 元/千 token |
| $p_{out}$ | 输出单价 | 0.008 元/千 token |

### 5.2 工具 schema 的固定开销

$$T_{\text{schema}}=n_t\cdot200=20\times200=4{,}000\ \text{token}$$

每轮输入：

$$T_{\text{in}}=T_{\text{base}}+T_{\text{schema}}=1{,}000+4{,}000=5{,}000\ \text{token}$$

如果对话 10 轮，仅 schema 就占：

$$10\times4{,}000=40{,}000\ \text{token}\Rightarrow0.08\ \text{元}$$

看起来不多，但这是**每轮都付**的固定税。接 3 个 MCP 服务器、40 个工具，就是 8,000 token/轮，直接把上下文预算吃掉一半。

**工程判断**：按任务动态挂载工具，不要把所有服务器常驻。MCP 的 `tools/list` 可以在需要时再查，但 Agent 的 schema 一旦注册就会进 prompt。

### 5.3 stdio 的启动成本

每次 `run` 都 spawn 一个服务器：

$$T_{\text{total}}=N(t_{\text{spawn}}+t_{\text{exec}})=100\times(0.6+0.2)=80\ \text{s}$$

如果改成 HTTP 长连接，把 $t_{\text{spawn}}$ 摊到一次：

$$T_{\text{http}}=t_{\text{spawn}}+N\cdot t_{\text{exec}}=0.6+100\times0.2=20.6\ \text{s}$$

差 **4 倍**。这还没算 Python import、依赖加载、内存分配。

### 5.4 A2A 的串行成本

三个 Agent 串行协作（研究 → 撰写 → 编辑），每个 Agent 一次 LLM 调用约 2s，网络 0.1s：

$$T_{\text{a2a}}=3\times(2+0.1)=6.3\ \text{s}$$

如果每个 Agent 的 prompt 是 3,000 token、输出 500 token，单次协作成本：

$$C_{\text{a2a}}=3\times(3\times0.002+0.5\times0.008)=3\times(0.006+0.004)=0.03\ \text{元}$$

比单 Agent 贵，因为**每个 Agent 都要重新读一遍上下文**。A2A 的收益是分工和专业提示，不是省钱。

### 5.5 ANP 的发现成本

本章代码的 `ANPDiscovery` 是内存字典：

$$T_{\text{discover}}=O(N_{\text{services}})$$

$N=10$ 时是微秒级，可以忽略。真实 ANP 网络要走 `.well-known` 抓取、DID 解析、签名验证，成本取决于网络和缓存；这部分本章代码没有实现，不能拿内存字典的性能去估。

### 5.6 可靠性与重试

设单次成功率为 $r$，重试 $m$ 次后的成功率：

$$R=1-(1-r)^{m+1}$$

若 $r=0.9$（失败率 10%）、$m=2$：

$$R=1-0.1^3=0.999$$

若 $r=0.1$、$m=2$：

$$R=1-0.9^3=0.271$$

可见单次成功率低时，重试也救不回来。**重试不是万能药，先把 $r$ 提上去。**

对本章的天气服务器，失败主要来自 wttr.in 超时/限流；应该在服务器内部加缓存和降级，而不是让 Agent 重试。

### 5.7 上线前检查清单

- [ ] MCP 服务器是 stdio 还是 HTTP？客户端传输和 URL 是否匹配？
- [ ] HTTP 端点是否带 `/mcp`？
- [ ] 服务器是否绑在 `0.0.0.0`？有没有认证/限流？
- [ ] 工具 schema 有多少 token？是否每轮都全量注册？
- [ ] stdio 是否每次调用都 spawn？能不能复用连接？
- [ ] A2A 的错误返回是否检查 `status/error`？
- [ ] ANP 的“发现”是否只在单进程内有效？
- [ ] 社区 MCP 包是否锁版本？是否在隔离环境运行？
- [ ] 健康检查是否真的探活，而不是 `exit(0)`？

---

## 6. 与另两套教程的分工

| 问题 | Happy-LLM | Base LLM | Hello-Agents / 本章 |
| --- | --- | --- | --- |
| 函数调用怎么训练 | 指令微调、tool-use 数据 | API 调用、JSON schema | MCP 把工具契约标准化 |
| 多 Agent 怎么编排 | 不涉及 | 不涉及 | A2A 的任务/产物模型 |
| 服务发现/身份 | 不涉及 | 微服务注册中心 | ANP 的 DID/目录 |
| 传输与安全 | 不涉及 | HTTP/RPC、鉴权 | MCP 传输、A2A 认证、ANP 签名 |
| 本章增量 | — | — | 三层边界、真实实现与规范的差距、成本 |

本章不推导 JSON-RPC，也不实现 DID 密码学。它回答的是：**这三种协议各自该放在架构的哪一层，什么时候不该用**。

---

## 7. 练习

### 练习 1：用 HTTP 连一次天气服务器

启动 `weather-mcp-server/server.py`，用 `MCPClient("http://127.0.0.1:8081/mcp")` 连，列工具并调用 `get_weather`。**验收**：能打印 3 个工具名和北京天气；再故意把 URL 改成 `http://127.0.0.1:8081`（不带 `/mcp`），记录报错，解释原因。

### 练习 2：量一次 stdio vs HTTP 的延迟

同一个工具，分别用 `MCPTool(server_command=[...])` 和 `MCPClient(url)` 调 10 次，记录总耗时。**验收**：交一张对比表，说明差值主要来自进程启动还是网络；解释为什么 `MCPTool` 每次 `run` 都会重新 spawn。

### 练习 3：复现 A2A 的错误静默

起一个 `A2AServer`，只注册 `research` 技能；客户端调 `execute_skill("write", ...)`。**验收**：打印完整响应，指出 `status`/`error` 字段；说明为什么正文的 `response.get("result")` 会得到 `None`。

### 练习 4：证明 ANP 不是跨进程发现

在两个独立 Python 进程里各建一个 `ANPDiscovery`，进程 A 注册服务，进程 B `discover_services`。**验收**：B 返回空；解释“内存字典”和“网络目录”的区别；如果要跨进程，最少需要补什么（HTTP 端点、共享存储、DID 解析）。

### 练习 5：算一次工具 schema 的账

选 3 个 MCP 服务器，统计各自工具数和描述长度，按每工具 200 token 估算总 schema；再算 20 轮对话的固定开销和费用。**验收**：交一张表，列出服务器、工具数、schema token、20 轮成本；给出“哪些工具应该按需挂载”的结论。

### 练习 6：给天气服务器加最小鉴权

在 `server.py` 前加一个反向代理或 FastMCP 中间件，要求 `Authorization: Bearer <token>`；未授权返回 401。**验收**：不带 token 的请求被拒，带 token 的请求成功；说明为什么“绑 0.0.0.0 且无鉴权”不能上公网。

---

## 8. 速查表

| 你要做的事 | 用什么 | 关键参数 | 坑 |
| --- | --- | --- | --- |
| 让 Agent 用工具 | MCP | `server_command` 或 URL | stdio/HTTP 必须匹配 |
| 远程 MCP | `MCPClient` | URL 带 `/mcp` | 不带路径会 404/握手失败 |
| 多个 MCP 服务器 | `MCPTool(name=...)` | 唯一前缀 | 名字冲突会覆盖工具 |
| Agent 间委派 | A2A | `agent_url`、skill | 实际是 Flask RPC，不是 P2P |
| 开放网络发现 | ANP | `service_type`、DID | 本章是内存字典 |
| 控制 schema 成本 | 按需挂载 | 工具数 × 200 token | 全量注册每轮都付费 |
| 控制延迟 | HTTP 长连接 | 复用 client | stdio 每次 spawn |
| 安全 | 网关鉴权 + 隔离 | 127.0.0.1、token | 0.0.0.0 无认证 = 裸奔 |

**三个判断**：

1. 对方是工具 → MCP；对方是 Agent → A2A；对方是陌生人 → ANP。
2. 需要任务状态/产物 → A2A；只需要一次 RPC → 普通 HTTP。
3. 没有跨组织发现需求 → 不要上 ANP。

**三个默认值（0.2.9 / 仓库）**：

- 天气服务器：HTTP、`PORT=8081`、端点 `/mcp`
- `MCPTool.auto_expand=True`，工具名前缀 `{name}_`
- `A2AServer.run` 默认 `host=0.0.0.0`、`port=5000`

---

## 9. 参考资料

1. 正文：`D:\code\hello-agents\docs\chapter10\第十章 智能体通信协议.md`
2. 代码：`D:\code\hello-agents\code\chapter10\`
3. 天气服务器：`D:\code\hello-agents\code\chapter10\weather-mcp-server\`
4. 框架源码（0.2.9）：`hello_agents/protocols/mcp/`、`hello_agents/protocols/a2a/`、`hello_agents/protocols/anp/`、`hello_agents/tools/builtin/protocol_tools.py`
5. MCP 规范：`https://modelcontextprotocol.io`
6. A2A 规范：`https://a2a-protocol.org/latest/`
7. ANP 白皮书：Chang et al., *Agent Network Protocol Technical White Paper*, arXiv:2508.00007, 2025.
8. Smithery：`https://smithery.ai/`

> 版本提醒：本章结论以 `hello-agents 0.2.9` 和仓库当前代码为准。正文锁定 0.2.2，天气服务器的传输方式、README 的启动命令、A2A/ANP 的实现深度都可能不同；跑之前先 `pip show hello-agents`，再看一眼 `server.py` 的最后一行。
