# 第 7 章：自建框架：HelloAgents 的接口、范式与工具系统

> **对应 hello-agents**：`docs/chapter7/第七章 构建你的Agent框架.md`（2200 行）+ `code/chapter7/*.py`（12 个脚本 + `.env.example`）
> **对应 Happy-LLM**：`第七章 补充资料：评测、RAG 与 Agent 的工程学` 的 §3.3「function calling 状态机」、§3.4「ReAct」、§3.6「工具设计」、§3.8「可观测性」
> **对应 Base LLM**：无直接对应（最接近的是 `12 模型部署` 的客户端与超时部分，但本章不涉及服务端）
> **一句话**：这一章真正教的不是「写一个框架」，而是「定一组接口」；框架源码不在仓库里，你看到的是接口的用法和重写点，不是实现。

---

## 1. 这一章在课程里的位置

第 4 章手写了 ReAct、Plan-and-Solve、Reflection；第 5 章把编排搬进平台；第 6 章借了四个框架；第 7 章把框架本身拆开，自己定义 LLM 客户端、消息、配置、Agent 基类、范式和工具注册表。

它是全书的枢纽，原因不在篇幅，而在**依赖方向**：

```text
ch1–ch4   学会「一个 Agent 怎么跑」
ch5–ch6   知道「别人怎么封装」
ch7       定义「自己的接口」
   ↓
ch8  记忆/RAG      → 作为 Tool 接进来
ch9  上下文工程    → 改 Message / ContextBuilder
ch10 协议 MCP/A2A  → 扩 Tool 与 Agent 通信
ch11 Agentic RL    → 用 Agent 产数据
ch12 评估          → 用统一接口跑批
ch13–15 项目       → 全部基于这套接口
```

所以第 7 章的质量，决定了后面八章是「在框架上扩展」还是「每次重造轮子」。

### 1.1 先澄清一个事实：源码不在仓库里

`code/chapter7/` 只有 12 个脚本，没有 `hello_agents/` 包。真正的框架实现要通过：

```bash
pip install "hello-agents==0.1.1"
```

安装得到。代码目录里的 `my_simple_agent.py`、`my_react_agent.py` 等，全部是**继承 + 重写**，不是从零实现。这意味着：

| 你想做的事 | 实际路径 | 限制 |
| --- | --- | --- |
| 体验接口 | `pip install` + 跑 `test_*.py` | 依赖版本要对 |
| 按正文重写 | 继承 `SimpleAgent` / `ReActAgent`，重写 `run` | 看不到基类的解析逻辑 |
| 改框架源码 | clone `jjyaoao/helloagents`，`pip install -e .` | 正文没有教 |
| 只读实现 | 读 pip 包里的 `site-packages/hello_agents` | 正文没给导航 |

这是本章最重要的阅读前提：**正文说「从零构建」，但读者实际在做「按接口重写子类」**。如果你真的想从零写，必须自己补上基类里那些没被展示的函数（尤其是 ReAct 的 `_parse_output`、`_parse_action`、`_parse_action_input`）。

### 1.2 三种读法

- **体验式**（约 1 小时）：装包，跑 `my_main.py`、`test_simple_agent.py`，先看接口。
- **重写式**（约 1 天）：照着 7.4 自己写 `MySimpleAgent`、`MyReActAgent`，用测试验证。
- **改造式**（约 1 周）：clone 源码边读边改，这时正文的「设计理念」才有意义。

别把体验式当成「学会了框架」：它只证明包能 import，不证明你理解解析与终止。

---

## 2. 概念主线：六层，一条依赖链

### 2.1 分层

正文 7.1.3 给了一张目录树。按依赖方向重画只有一条链：

```text
1 客户端 ← 2 配置 ← 3 消息 ← 4 Agent 基类 ← 5 工具 ← 6 范式
```

依赖只能向下，不能反向：第 6 层可以调第 5 层，第 5 层不能调第 6 层；第 4 层只依赖第 1–3 层，不知道具体是哪个范式。这个约束如果破了，后面加 Memory、RAG、MCP 就会变成改所有类。

| 层 | 职责 | 本章对应 | 失败后的表现 |
| --- | --- | --- | --- |
| 客户端 | 统一模型调用、provider、凭据 | 7.2 | 401/404、流式中断、base_url 拼错 |
| 配置 | 集中默认值与环境变量 | 7.3.2 | 两套配置源不一致 |
| 消息 | 统一 role/content/metadata | 7.3.1 | 历史拼错、tool 消息丢失 |
| Agent 基类 | 定义 `run` 与历史管理 | 7.3.3 | 子类各写各的，无法组合 |
| 工具 | 注册、描述、执行、schema | 7.5 | 模型调错工具、参数类型错 |
| 范式 | 循环、终止、提示词 | 7.4 | 死循环、提前结束、解析崩溃 |

### 2.2 一次调用的数据流

```text
agent.run(input)
  → 构造 messages（system + history + user）
  → llm.invoke(messages) 或 llm.think(messages)
  → 解析输出（文本标记 / function call）
  → 若调用工具：registry.execute_tool(name, args)
  → 把 observation 拼回 messages
  → 循环或返回
  → add_message(user/assistant)
```

这条链路里，**只有两个地方会真正出错**：模型输出不符合预期格式，以及工具执行抛异常。框架的所有抽象，本质上都在把这两个错误变成可处理的返回值。

### 2.3 「万物皆为工具」的收益与代价

正文 7.1.2 的设计理念是：除了 Agent，一切皆为 Tool。Memory、RAG、MCP 都做成工具。收益很直接：

- 学习成本低：只需要理解「Agent 调工具」一个概念；
- 组合自由：工具可以换、可以链式调用、可以并行；
- 扩展简单：加能力 = 加工具，不改 Agent 基类。

代价也同样直接：

- **工具没有统一的生命周期**。Memory 需要「写入/检索/淘汰」，RAG 需要「索引/召回」，MCP 需要「握手/列工具/调用」，它们被压成同一个 `run(parameters)` 接口，语义会丢。
- **注册表变成两种东西**。`Tool` 对象和裸函数分别存在 `_tools` 和 `_functions` 两个字典里，执行路径和 schema 生成都不一样（见 3.6）。
- **权限与配额无处安放**。工具是扁平注册的，没有分组、没有租户、没有速率限制；生产环境要自己在 `execute_tool` 外面包一层。

这不是说设计错了，而是说它**为教学优化**：用最少的概念跑通闭环。生产化时，你一定会把「工具」再拆成「能力 + 策略 + 审计」。

---

## 3. 机制拆解：接口、生命周期与协议

### 3.1 HelloAgentsLLM：provider 探测与凭据解析

这是本章最值得细看的一段，因为它是所有后续章节的入口。正文给了两个方法：`_auto_detect_provider` 和 `_resolve_credentials`。

探测优先级（从高到低）：① 特定 provider 的 key（`MODELSCOPE_API_KEY`、`OPENAI_API_KEY`、`ZHIPU_API_KEY`）；② `base_url` 特征（ModelsCOPE/智谱域名，localhost 的 `:11434`/`:8000`）；③ key 前缀（`ms-`）；④ 兜底 `auto`。

这里有个容易踩的坑：**环境变量高于 base_url**。全局设了 `OPENAI_API_KEY=sk-xxx`，同时 `LLM_BASE_URL=http://localhost:11434/v1`，探测结果不是 `ollama` 而是 `openai`；随后 `_resolve_credentials` 把 `sk-xxx` 发到本地地址。Ollama 不校验 key，所以你会「跑通」，换成会校验的本地网关就 401；更糟的是你以为在本地，请求其实被路由到了别处。正文习题 3（`第七章:2173`）问了这个组合却没给答案：**会选 openai，这个优先级在混合环境里不合理**。更稳的规则是「显式 `provider` > base_url 特征 > 特定 key > 通用 key」。

| provider | key 来源（按优先级） | 默认 base_url | 常见坑 |
| --- | --- | --- | --- |
| openai | 参数 → `OPENAI_API_KEY` → `LLM_API_KEY` | `https://api.openai.com/v1` | 与本地 base_url 混用时串 key |
| modelscope | 参数 → `MODELSCOPE_API_KEY` → `LLM_API_KEY` | `https://api-inference.modelscope.cn/v1/` | 末尾斜杠，拼出双斜杠 |
| zhipu | 参数 → `ZHIPU_API_KEY` → `LLM_API_KEY` | `https://open.bigmodel.cn/api/paas/v4` | 路径版本不是 `/v1` |
| ollama | 任意非空 | `http://localhost:11434/v1` | 模型名要与 `ollama run` 一致 |
| vllm | 任意非空 | `http://localhost:8000/v1` | 模型名要与启动参数一致 |
| auto | `LLM_API_KEY` | `LLM_BASE_URL` | 识别不出时静默走通用配置 |

「auto」不是万能识别，它只是「没识别出来时的兜底」。正文 `.env.example` 说「只需配置 4 个通用变量，框架会自动识别」，这句话要打个折：只有当 `LLM_BASE_URL` 命中上面的特征域名/端口时，识别才成立；否则就是 `auto`。

### 3.2 Message 与 Config：两套配置源的隐患

`Message` 的设计是标准的「对内丰富、对外兼容」：

```python
class Message(BaseModel):
    content: str
    role: Literal["user", "assistant", "system", "tool"]
    timestamp: datetime = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self):
        return {"role": self.role, "content": self.content}
```

三个细节：

1. `to_dict()` 丢掉了 `timestamp` 和 `metadata`。如果后面要做审计或工具调用回放，这两个字段在发给模型时就没了；这是有意的（OpenAI 协议不认），但要注意别在上层依赖它们。
2. `role` 用 `Literal` 限制为四种，和 OpenAI 对齐；但 OpenAI 的 tool 消息还需要 `tool_call_id`，`Message` 没有这个字段。所以 `FunctionCallAgent` 不能只靠 `Message`，必须自己拼 dict。
3. `timestamp: datetime = None` 的类型标注应该是 `Optional[datetime]`。Pydantic v2 默认不校验默认值，所以能跑；但 `model_validate` 一个没有 timestamp 的 dict 时，会得到 `None`，与类型不符。

`Config` 则是第二套配置源：`Config.from_env()` 只读 `TEMPERATURE` 等变量，不读 `LLM_MODEL_ID`；`Agent` 持有 `Config`，`llm` 却从 `LLM_*` 自己读。结果是「配置看起来集中了，实际各读各的」：`default_model` 永远是 `gpt-3.5-turbo`，改 `Config.temperature` 也不影响已实例化的 LLM。生产化要么让 `Config` 成为唯一来源，要么删掉它，别留一个会误导人的中间层。

### 3.3 Agent 基类：契约很薄，责任很大

正文的基类只有四件事：

```python
class Agent(ABC):
    def __init__(self, name, llm, system_prompt=None, config=None):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: list[Message] = []

    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str: ...

    def add_message(self, message): ...
    def clear_history(self): ...
    def get_history(self): ...
```

这个契约的优点是极简：任何范式只要实现 `run` 就能接进来。缺点是**太薄**，薄到无法约束子类行为：

- 没有 `stream` 的抽象方法，所以流式只能靠子类自己加 `stream_run`；
- 没有 `reset` / `close`，长任务无法释放资源；
- 没有 `on_step` / `on_tool` 回调，可观测性只能靠 print；
- `_history` 是普通 list，多线程共用一个 Agent 会串历史。

这也解释了为什么第 8–9 章要加 `ContextBuilder`、`NoteTool`：基类没有上下文字段，只能在范式层各自处理。

### 3.4 五种范式的生命周期

正文 7.4 有五个小节，但小结（`第七章:2153`）只说了「四种经典范式」。实际是五种，生命周期差别很大：

| 范式 | LLM 调用次数 | 循环 | 状态 | 终止条件 | 工具协议 | 典型失败 |
| --- | --- | --- | --- | --- | --- | --- |
| SimpleAgent | 1（无工具）或 1–3（有工具） | 工具轮 | `_history` | 无工具调用 | 文本标记 `[TOOL_CALL:...]` | 标记格式错，直接当答案 |
| ReActAgent | 最多 `max_steps`（默认 5） | Thought/Action/Observation | `current_history` | `Finish[...]` 或步数耗尽 | `tool[input]` | 解析失败后原地打转 |
| ReflectionAgent | 1 + 2×轮数 | 生成→反思→改进 | 上一版内容 + 反馈 | 「无需改进」或轮数 | 无 | 反思不收敛，越改越差 |
| PlanAndSolveAgent | 1 + N | 规划→逐步执行 | 计划列表 + 历史步骤 | 计划执行完 | 无 | 计划不是合法 Python 列表 |
| FunctionCallAgent | 1 + 工具轮 | tool_calls 循环 | messages（含 tool_call_id） | 模型不再请求工具 | OpenAI tools schema | 模型/网关不支持 tools |

这张表比正文的叙述更有用，因为它把「成本」和「失败模式」放在了一起。选范式时，先看任务需不需要工具、需不需要反思、需不需要计划，再看失败模式你能不能兜住。

### 3.5 ReAct 的状态机：为什么 Thought 必须进历史

正文 7.4.2 的循环是：

```text
while step < max_steps:
    prompt = template.format(tools, question, history)
    response = llm.invoke(prompt)
    thought, action = parse(response)
    if action.startswith("Finish"): return answer
    if action:
        observation = registry.execute_tool(...)
        history.append("Action: ...")
        history.append("Observation: ...")
```

注意 `thought` 被解析出来后**没有进入 `history`**。这意味着下一步模型看到的只有「我做了什么、结果是什么」，看不到「我为什么这么做」。对简单任务影响不大，对多步推理是致命的：模型会重复同一个错误动作，因为它忘记了自己上一轮的判断依据。

更糟的是解析失败的分支：

```python
thought, action = self._parse_output(response_text)
if action and action.startswith("Finish"): ...
if action:
    ...
# action 为 None 时，什么都不做，进入下一轮
```

如果模型输出格式不对，`action` 是 `None`，循环不追加任何历史，下一轮的 prompt 与上一轮**完全相同**。模型大概率会再错一次，直到 `max_steps` 耗尽。这不是「重试」，是「原地打转」。

一个最小的修复：

```python
if not action:
    self.current_history.append(f"Observation: 输出格式错误，请严格按 Thought/Action 格式重写。")
    continue
self.current_history.append(f"Thought: {thought}")
self.current_history.append(f"Action: {action}")
```

这三行会显著降低「5 步全废」的概率。设系统提示与工具描述 $P=1000$、每步新增 $m=300$，5 步的输入约为

$$
C = \sum_{t=0}^{4}(P + t m) = 5P + m\frac{4\times5}{2} = 8000 \text{ token}
$$

解析失败重跑一次就翻倍；失败后还继续跑满 5 步，则是纯浪费。

### 3.6 工具系统：注册表是两种东西拼起来的

正文 7.5.1 的 `ToolRegistry` 有两个字典：`self._tools: dict[str, Tool]` 与 `self._functions: dict[str, dict[str, Any]]`。对应 `register_tool(tool_obj)` 和 `register_function(name, description, func)` 两种入口。

这带来了三条不一致：

1. **执行路径不一致**。`_execute_tool_call` 对 `calculator` 直接 `registry.execute_tool(name, parameters)`，对其他工具则 `tool.run(param_dict)`（`my_simple_agent.py:152-161`）。前者走 registry，后者绕过 registry 的参数校验和错误包装。
2. **schema 生成不一致**。`to_openai_schema()` 依赖 `self.get_parameters()`，只有 `Tool` 对象有；裸函数没有参数定义，无法生成 schema。`FunctionCallAgent` 只能用 `Tool` 对象。
3. **发现机制不一致**。`get_tools_description()` 同时列 `_tools` 和 `_functions`，但 `list_tools()` 返回什么、`unregister()` 删哪个字典，正文没有统一。

一个更干净的设计是：**只保留一种注册入口**，裸函数用装饰器包成 `Tool`：

```python
@tool(name="my_calculator", description="...")
def my_calculate(expression: str) -> str: ...
```

装饰器负责推断参数类型、生成 `ToolParameter`、注册到唯一字典。这样执行、schema、发现三条路径就一致了。

工具调用的协议也有三种，正文没有对比：

| 协议 | 写法 | 优点 | 缺点 | 用在哪 |
| --- | --- | --- | --- | --- |
| 文本标记 | `[TOOL_CALL:name:args]` | 任何模型都能用，不依赖 API | 解析脆、参数无类型、易注入 | MySimpleAgent |
| ReAct 文本 | `tool[input]` | 可读、可解释 | 同上，且只能单工具 | MyReActAgent |
| 原生 function call | `tools=[schema]` + `tool_calls` | 类型安全、支持多工具、模型负责参数 | 依赖模型/网关支持 | FunctionCallAgent |

正文 7.4.5 说原生方式「具备更强的鲁棒性」，这是对的；但它没有说清楚代价：**不支持 tools 的模型/网关直接不能用**。如果你的 provider 是某个只兼容 chat/completions 基本字段的中转，`tools` 参数会被忽略或报 400。这时文本标记反而是唯一能跑的路。

### 3.7 扩展点：继承还是组合

正文 7.2 演示了继承（`MyLLM(HelloAgentsLLM)`），7.4 演示了继承（`MySimpleAgent(SimpleAgent)`），7.5 演示了组合（`SearchTool` 持有 `TavilyClient`）。两种方式的分界应该是：

| 你想改的东西 | 用继承 | 用组合 |
| --- | --- | --- |
| 换 provider / 换模型 | 是（重写 `__init__`） | 也可以（持有一个 client） |
| 加一种范式 | 是（继承 `Agent`） | 不适用 |
| 加一个工具 | 否 | 是（实现 `Tool` 或注册函数） |
| 换记忆/检索策略 | 否 | 是（做成 Tool 注入） |
| 加日志/埋点 | 谨慎（会绑死基类） | 是（装饰器/代理） |

继承的风险在 `MyLLM` 里体现得很清楚：它重写了 `__init__`，但没有重写 `think`、`invoke`、`stream_invoke`，所以完全依赖父类的内部字段（`self._client`、`self.model`、`self.temperature`）。一旦父类改了字段名，子类静默失效。组合则只需要实现一个 `invoke` 协议，耦合面更小。

---

## 4. 代码核对与勘误

本章的版本矛盾最多，因为它同时承担「教学」和「可安装包」两个角色。下面按可复核性排序。

### 4.1 版本自相矛盾：0.1.1 与 0.2.8

`第七章:101` 要求 `pip install "hello-agents==0.1.1"`；`:1285` 又说 `FunctionCallAgent` 是 0.2.8 之后引入；`:1669` 的多源搜索还要求 `[search]==0.1.1`。后果：按 7.1 装 0.1.1，读到 7.4.5 就 `ImportError`；按 7.4.5 升到 0.2.8+，再装 `[search]==0.1.1` 会被 pip 降回 0.1.1；0.1.1 的 `SimpleAgent` 是否支持 `tool_registry`，正文也没给兼容矩阵。

**判断**：以实际用到的类为准，统一装 `>=0.2.9`；`[search]` 这类 extra 不要带版本号，或者先 `pip index versions hello-agents` 查一次。

### 4.2 习题里的三个 API 名称都对不上正文

习题（`第七章:2179-2192`）分别声称：`Agent` 有 `_execute` 抽象方法、`Config` 用了单例模式、`BaseTool` 有 `execute` 抽象方法。逐条核对正文：

| 习题说法 | 正文实际 | 位置 |
| --- | --- | --- |
| `Agent.run` + `Agent._execute` | 只有 `run` 是 `@abstractmethod` | `第七章:2179` vs 7.3.3 |
| `Config` 是单例 | 普通 `BaseModel`，每次 `from_env()` 都是新对象 | `第七章:2180` vs 7.3.2 |
| `BaseTool.execute` | 类名是 `Tool`，抽象方法是 `run` | `第七章:2192` vs 7.5.1 |

三条都按「正文代码」答题，不要按习题的措辞答；否则会写出本章根本没实现的接口。

### 4.3 两个测试文件 import 了不存在的模块

- `test_plan_solve_agent.py:4`：`from my_plan_solve_agent import MyPlanAndSolveAgent`。
- `test_reflection_agent.py:4`：`from my_reflection_agent import MyReflectionAgent`。
- 实际 `code/chapter7/` 里没有 `my_plan_solve_agent.py`，也没有 `my_reflection_agent.py`。

正文 7.4.3、7.4.4 说「你可以尝试根据第四章的代码构建」「可以自行设计实现」，所以这是**故意留白**。但测试文件是可直接运行的入口，读者会先跑测试再读正文，于是第一步就 `ModuleNotFoundError`。

**处理**：把这两个测试标成「需先实现」，或者在仓库里补两个最小实现。否则「12 个脚本」里有两个是死入口。

### 4.4 `register_function` 的参数顺序被写反

- `test_react_agent.py:24`：`register_function("calculate", "执行数学计算，支持基本的四则运算", calculate)` —— 正确。
- `test_react_agent.py:104`：`register_function("calculate", calculate, "数学计算工具")` —— 把函数当成了 description，把字符串当成了 func。
- 后果：注册表里 `func` 是字符串，真正调用时 `func(...)` 会 `TypeError: 'str' object is not callable`；而 `description` 是一个函数对象，打印出来是一串 `<function ...>`。

**处理**：改成 `register_function("calculate", "数学计算工具", calculate)`。

### 4.5 `from hello_agents import calculate` 大概率不存在，且被静默吞掉

- `test_react_agent.py:23`、`:31` 分别尝试 `from hello_agents import calculate` 和 `from hello_agents import search`。
- 这两个名字不在本章展示的顶层导出里（本章用的是 `CalculatorTool`、`SearchTool`）；外层 `try/except ImportError` 会把失败吞掉，只打印「未找到，跳过注册」。
- 后果：测试继续跑，但 `ToolRegistry` 里 0 个工具；ReAct 每一步都调不到工具，最后返回「抱歉，我无法在限定步数内完成」。**测试「通过」了，但什么都没验证。**

**处理**：改用 `CalculatorTool` / `SearchTool`，或直接 `register_function` 注册本地函数；测试里断言「工具数 > 0」。

### 4.6 `calculator` 与 `my_calculator` 的名字不一致

- `my_simple_agent.py:152` 特判 `if tool_name == 'calculator'`。
- `my_calculator_tool.py:57` 注册的名字是 `my_calculator`。
- 后果：用自定义计算器时走不到特判分支，进入 `else`，参数被包成 `{'input': "sqrt(16) + 2 * 3"}`；而函数工具期望的是字符串参数，`execute_tool` 很可能报参数错误。

**处理**：要么统一名字，要么删掉特判，让 `Tool.run` 自己解析参数。

### 4.7 `to_openai_schema` 放错了类

- `第七章:1467` 的 `to_openai_schema` 出现在 `ToolRegistry` 的方法之后，缩进是 8 空格，看起来像 `ToolRegistry` 的方法。
- 但它内部用的是 `self.get_parameters()`、`self.name`、`self.description`，这些是 `Tool` 的成员；`ToolRegistry` 没有这些字段。
- 后果：如果读者把它粘贴进 `ToolRegistry`，调用时 `AttributeError: 'ToolRegistry' object has no attribute 'get_parameters'`。

**处理**：它应该是 `Tool.to_openai_schema(self)`；正文应把代码块放回 `Tool` 类里。

### 4.8 `Message.timestamp` 的类型与默认值不一致

- `第七章:485`：`timestamp: datetime = None`。
- 类型是非 Optional 的 `datetime`，默认却是 `None`。Pydantic v2 默认不校验默认值，所以构造时能过；但静态检查和 `model_validate` 会出问题。

**处理**：改成 `timestamp: Optional[datetime] = None`，或 `Field(default_factory=datetime.now)`。

### 4.9 `Config.to_dict` 用了 Pydantic v1 的 API

- `第七章:547`：`return self.dict()`。
- Pydantic v2 里 `dict()` 已弃用，推荐 `model_dump()`；如果未来升到 v3，会直接移除。

**处理**：改成 `self.model_dump()`；同时检查 `hello-agents` 依赖的 pydantic 版本。

### 4.10 「四种范式」与实际五个小节不一致

- `第七章:2153`：「我们再次实现了四种经典的Agent范式」，随后列了 Simple、ReAct、Reflection、PlanAndSolve。
- 但 7.4 有五个小节，7.4.5 是 `FunctionCallAgent`；它同样是 Agent 范式，只是引入版本更晚。
- 影响：读者会以为 FunctionCallAgent 是「附加功能」，不是范式；课程地图也会漏掉一条主线。

**处理**：写成「四类基础范式 + 一类原生工具调用范式」，或直接说五种。

### 4.11 ReAct 的历史丢了 Thought，解析失败会原地打转

- `my_react_agent.py:93-94` 只 append `Action` 和 `Observation`，`thought` 被丢弃。
- `my_react_agent.py:90-94` 在 `action` 为 `None` 时没有 `else`，下一轮 prompt 与上一轮完全相同。

**处理**：见 3.5 的三行修复；这是本章最值得动手改的一处。

### 4.12 `MyLLM` 的默认模型与 base_url 细节

- `my_llm.py:23` 的 base_url 末尾带 `/`，而 OpenAI SDK 拼接 `/chat/completions` 时可能产生 `//chat/completions`；多数服务能容忍，少数网关会 404。
- `my_llm.py:30` 默认模型是 `Qwen/Qwen2.5-VL-72B-Instruct`，一个视觉语言模型；纯文本对话用它既贵又没必要，而且 ModelScope 的推理服务不一定上架了这个 ID。

**处理**：base_url 去掉末尾斜杠；默认模型改成与服务端一致的文本模型，或强制要求显式传 `model`。

### 4.13 `.env.example` 没有 `MODELSCOPE_API_KEY`

- `code/chapter7/.env.example:10-22` 只列了 `LLM_MODEL_ID`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_TIMEOUT`。
- 但 `my_main.py:9` 用 `provider="modelscope"`，`my_llm.py:22` 要求 `MODELSCOPE_API_KEY`。
- 后果：按 `.env.example` 配好，跑 `my_main.py` 会抛 `ValueError: ModelScope API key not found`。

**处理**：在 `.env.example` 补 `MODELSCOPE_API_KEY`，或在 `my_main.py` 里改用 `LLM_API_KEY`。

### 4.14 开头示例「现在可以使用工具了」是假的

- `第七章:140-146`：创建了 `CalculatorTool`，但 `agent.add_tool(calculator)` 被注释掉，注释说「需要实现7.4.1的MySimpleAgent进行调用」；紧接着却写「现在可以使用工具了」，并调用 `agent.run("请帮我计算 2 + 3 * 4")`。
- 实际：`SimpleAgent` 没拿到 registry，这一句只会让模型「口算」，不会调用工具。模型可能算对，所以读者不会发现。

**处理**：删掉「现在可以使用工具了」，或改成「下面这行只会触发普通对话，工具调用见 7.4.1」。

### 勘误汇总

| # | 位置 | 问题 | 影响 | 处理 |
| --- | --- | --- | --- | --- |
| 1 | 正文 101 / 1285 / 1669 | 0.1.1 与 0.2.8 矛盾 | 后半章跑不通 | 统一 `>=0.2.9` |
| 2 | 正文 2179 | `_execute` 不存在 | 习题答错 | 以 `run` 为准 |
| 3 | 正文 2180 | Config 不是单例 | 概念错误 | 明确无单例 |
| 4 | 正文 2192 | `BaseTool.execute` 不存在 | import 失败 | 用 `Tool.run` |
| 5 | test_plan_solve 4；test_reflection 4 | 模块缺失 | 测试入口报错 | 补实现或标注 |
| 6 | test_react_agent 104 | 参数顺序反了 | 调用时崩 | 调整顺序 |
| 7 | test_react_agent 23 / 31 | 顶层函数大概率不存在 | 0 工具空跑 | 用 Tool 类 |
| 8 | my_simple_agent 152 | calculator 名字不匹配 | 走错分支 | 统一名字 |
| 9 | 正文 1467 | schema 方法放错类 | AttributeError | 放回 Tool |
| 10 | 正文 485 | timestamp 类型不符 | 静态检查报错 | 改 Optional |
| 11 | 正文 547 | pydantic v1 API | 未来失效 | `model_dump` |
| 12 | 正文 2153 | 四种 vs 五种 | 课程地图缺失 | 写五种 |
| 13 | my_react_agent 93 | Thought 丢失 | 重复犯错 | 写入 history |
| 14 | my_llm 23 / 30 | base_url 斜杠、VL 默认模型 | 404 / 贵 | 修正默认值 |
| 15 | .env.example 10 | 缺 MODELSCOPE_API_KEY | 启动失败 | 补齐 |
| 16 | 正文 140-146 | 工具调用示例是假的 | 误判能力 | 删误导句 |

---

## 5. 工程落地与成本账

### 5.1 每类范式的 token 账

设系统提示与工具描述为 $P$，第 $t$ 步新增历史为 $m_t$，步数为 $T$。五类范式的输入规模：

| 范式 | 输入近似 | 特点 |
| --- | --- | --- |
| SimpleAgent | $P + m$ | 线性，最便宜 |
| ReActAgent | $\sum_{t=1}^{T}(P + \sum_{i<t} m_i)$ | 二次增长，工具越多越贵 |
| ReflectionAgent | $2R(P + m)$ | 反思轮数 $R$ 直接翻倍 |
| PlanAndSolveAgent | $P_p + \sum_{i=1}^{N}(P_e + H_i)$ | 规划一次，执行 N 次 |
| FunctionCallAgent | $\sum_{t=1}^{T}(P + H_t + S)$ | 多一份 schema $S$，但省了解析重试 |

代入 $P=1000$、$m=300$、$T=5$：ReAct 约 8000 token；Reflection 若 $R=2$，约 $2\times2\times1300=5200$ token，但输出更多；PlanAndSolve 若 $N=4$，约 $1000+4\times(1000+300)=6200$ token。

**结论**：Reflection 不一定比 ReAct 贵，但它的方差更大（反思不收敛时会一直改）；FunctionCall 的 schema 看似增加固定成本，却能减少「解析失败重跑」的尾部成本。

### 5.2 provider 自动探测的工程建议

自动探测适合 demo，不适合生产：显式传 `provider`；启动时打印 `provider` / `base_url` / `model` 三元组并写日志；对 localhost 做一次 `/models` 探活；别把 `OPENAI_API_KEY` 和本地 base_url 放同一环境；每个 provider 独立超时，本地模型通常更慢。

### 5.3 并发与状态安全

`Agent` 的 `_history` 是实例上的 list，`ToolRegistry` 的 `_tools` / `_functions` 是共享可变字典。这意味着：

- **同一个 Agent 实例不能被多线程同时 `run`**，历史会交错；
- **ToolRegistry 可以在启动时注册，运行时只读**；如果运行时要动态加工具，需要加锁或 copy-on-write；
- **LLM 客户端的 `_client` 是否线程安全**取决于底层 `openai` SDK；通常可以共享，但不要共享流式迭代器。

最简单的生产约束：一个请求一个 Agent 实例；Registry 在应用启动时构建，之后只读。

### 5.4 版本与 extras 矩阵

| 用途 | 安装 | 说明 |
| --- | --- | --- |
| 基础（ch1–ch7） | `hello-agents>=0.2.9` | 含 Simple/ReAct/Reflection/Plan/FunctionCall |
| 搜索工具 | `hello-agents[search]` | 不要带 `==0.1.1`，否则降级 |
| 记忆/RAG（ch8） | `hello-agents[all]` | 向量库、文档解析 |
| 协议（ch10） | `hello-agents[protocol]` | 注意有的章节写 `protocols` |
| 评估（ch12） | `hello-agents[evaluation]` | BFCL/GAIA 依赖 |

装之前先查：`python -c "import importlib.metadata as m; print(m.requires('hello-agents'))"`。这比背 extra 名字可靠。

### 5.5 测试策略：用 FakeLLM 把网络摘掉

`test_*.py` 全部依赖真实 LLM，跑一次要钱、要网、还不稳定。最小改造是写一个 `FakeLLM`，把 `responses` 变成迭代器，`invoke` 顺序返回：

```python
class FakeLLM:
    provider = model = "fake"; temperature = 0; max_tokens = None
    def __init__(self, responses): self.responses = iter(responses)
    def invoke(self, messages, **kwargs): return next(self.responses)
    def think(self, messages, **kwargs): yield from self.invoke(messages, **kwargs)

agent = MyReActAgent(name="t", llm=FakeLLM([
    "Thought: 需要计算\nAction: my_calculator[2 + 3 * 4]",
    "Thought: 已有结果\nAction: Finish[14]",
]), tool_registry=registry)
assert agent.run("2 + 3 * 4") == "14"
```

这样 1 秒内就能验证解析、工具调用、历史拼接、终止条件；真实 LLM 只用于最后的冒烟。

### 5.6 工具安全

`my_calculate` 用 `ast` 白名单，比 `eval` 安全，但仍有三个洞：

1. 没有限制表达式长度和嵌套深度，`2**2**2**...` 可以打满 CPU；
2. 没有处理 `ast.USub`，所以 `-5 + 3` 返回「计算失败」；
3. 裸 `except` 把 `KeyboardInterrupt` 也吞了，调试时很痛苦。

生产工具至少要：超时、输入长度上限、异常分类（参数错/执行错/超时）、审计日志。别把「教学工具」直接搬到线上。

---

## 6. 与另两套教程的分工

| 问题 | Happy-LLM | Base LLM | 本章 |
| --- | --- | --- | --- |
| function calling 的协议与状态机 | 第七章补充资料 §3.3 | — | `FunctionCallAgent` 的封装 |
| ReAct 的循环与解析 | 第七章补充资料 §3.4 | — | 框架化的 `ReActAgent` |
| 工具设计与参数 schema | 第七章补充资料 §3.6 | — | `Tool` / `ToolParameter` / `ToolRegistry` |
| 可观测性与评测 | 第七章补充资料 §3.8 | — | 本章只留了 print，生产要自己补 |
| 模型服务与超时 | — | 第 12 章 | `HelloAgentsLLM` 的客户端参数 |

一句话：**Happy-LLM 告诉你「为什么这样设计」，本章告诉你「接口长什么样」；两者之间缺的那层「实现」，需要你 clone 源码补。**

---

## 7. 练习

### 练习 1：用 FakeLLM 跑通 ReAct（25 分钟）

**目标**：把网络依赖摘掉，验证循环本身。

**步骤**：

1. 写一个 `FakeLLM`，按顺序返回两条预设文本：一条工具调用、一条 `Finish`；
2. 注册一个 `my_calculator` 函数工具；
3. 跑 `MyReActAgent.run("2 + 3 * 4")`，断言返回 `14`；
4. 打印 `current_history`，确认 Action/Observation 都在。

**验收**：不联网、1 秒内跑完；`current_history` 至少 2 条；返回值和预期一致。

### 练习 2：修复 Thought 丢失与解析死循环（30 分钟）

**目标**：亲手改 3.5 指出的两个缺陷。

**步骤**：

1. 在 `my_react_agent.py` 里把 `Thought: {thought}` 追加进 `current_history`；
2. 给 `action is None` 加 `else`，追加一条「格式错误，请重写」的 Observation；
3. 用 FakeLLM 构造「第一次格式错、第二次正确」的序列；
4. 断言：总步数 ≤ 3，最终能 `Finish`。

**验收**：修复前跑满 `max_steps`，修复后 2 步结束；能说出多花的 token 与省下的 token。

### 练习 3：给 ToolRegistry 加 schema 快照测试（30 分钟）

**目标**：把「工具描述」变成可回归的契约。

**步骤**：

1. 注册一个带 `city`、`unit` 两个参数的 `WeatherTool`；
2. 调 `to_openai_schema()`，把结果存成 JSON 快照；
3. 改一次参数描述，跑测试，确认快照失败；
4. 把快照纳入 Git。

**验收**：schema 的 `required` 只含 `city`；改描述会触发 diff；能解释为什么 `default` 要写进 description。

### 练习 4：验证 provider 探测优先级（20 分钟）

**目标**：复现 3.1 的串 key 风险。

**步骤**：

1. 在进程内设置 `OPENAI_API_KEY=sk-test`、`LLM_BASE_URL=http://localhost:11434/v1`；
2. 实例化 `HelloAgentsLLM()`，打印 `provider`、`base_url`；
3. 再显式传 `provider="ollama"`，对比结果；
4. 记录两种情况下 key 会被发到哪。

**验收**：能复现「provider=openai 但 base_url 是本地」；能说出修复顺序。

### 练习 5：用装饰器统一工具注册（30 分钟）

**目标**：消除 `_tools` / `_functions` 两套路径。

**步骤**：

1. 写一个 `@tool(name, description)` 装饰器，从函数签名推断 `ToolParameter`；
2. 装饰器返回一个 `Tool` 子类实例，内部调用原函数；
3. 注册到 `ToolRegistry` 的唯一字典；
4. 用它替换 `register_function`，跑一次 ReAct。

**验收**：`get_tools_description()`、`to_openai_schema()`、`execute_tool()` 三条路径都能工作；不再需要 `_functions`。

### 练习 6：算一次范式的月成本（20 分钟）

**目标**：把 5.1 的公式落到数字。

**步骤**：每天 1000 次任务，ReAct 平均 5 步，$P=1000$，$m=300$，输出 300 token/次；按 2 元/百万输入、8 元/百万输出，先算单次与月成本，再换成 SimpleAgent 算节省比例。

**验收**：结果能用公式复核；能说出「步数从 5 降到 3」对成本的影响是非线性的。

---

## 8. 速查表

### 8.1 类与职责

| 类 / 模块 | 职责 | 关键方法 | 常见失败 |
| --- | --- | --- | --- |
| `HelloAgentsLLM` | 统一模型调用、provider、凭据 | `invoke`、`think`、`stream_invoke` | 401/404、base_url 拼错 |
| `Message` | 统一消息格式 | `to_dict` | tool 消息缺 `tool_call_id` |
| `Config` | 默认配置 | `from_env`、`to_dict` | 与 LLM 的 env 不一致 |
| `Agent` | 基类契约 | `run`、`add_message`、`get_history` | 历史线程不安全 |
| `SimpleAgent` | 基础对话 + 可选工具 | `run`、`add_tool` | 文本标记解析失败 |
| `ReActAgent` | 推理-行动循环 | `run`、`_parse_output` | Thought 丢失、原地打转 |
| `ReflectionAgent` | 生成-反思-改进 | `run` | 反思不收敛 |
| `PlanAndSolveAgent` | 规划-执行 | `run` | 计划不是合法列表 |
| `FunctionCallAgent` | 原生工具调用 | `run`、`_invoke_with_tools` | 模型不支持 tools |
| `Tool` | 工具抽象 | `run`、`get_parameters` | 参数类型不匹配 |
| `ToolRegistry` | 注册与执行 | `register_tool`、`execute_tool` | 两套字典不一致 |

### 8.2 provider 环境变量

| provider | 首选变量 | 默认地址 | 备注 |
| --- | --- | --- | --- |
| openai | `OPENAI_API_KEY` | `https://api.openai.com/v1` | 会回退到 `LLM_*` |
| modelscope | `MODELSCOPE_API_KEY` | `https://api-inference.modelscope.cn/v1/` | 注意末尾斜杠 |
| zhipu | `ZHIPU_API_KEY` | `https://open.bigmodel.cn/api/paas/v4` | 不是 `/v1` |
| ollama | 任意 | `http://localhost:11434/v1` | 模型名要对齐 |
| vllm | 任意 | `http://localhost:8000/v1` | 模型名要对齐 |

### 8.3 报错对照

| 报错 | 根因 | 处理 |
| --- | --- | --- |
| `ImportError: FunctionCallAgent` | 版本 < 0.2.8 | 升到 `>=0.2.9` |
| `ValueError: ModelScope API key not found` | 没配 `MODELSCOPE_API_KEY` | 补 `.env` |
| `AttributeError: 'ToolRegistry' object has no attribute 'get_parameters'` | schema 方法放错类 | 放回 `Tool` |
| `TypeError: 'str' object is not callable` | `register_function` 参数顺序反了 | 改顺序 |
| `ModuleNotFoundError: my_reflection_agent` | 仓库没给实现 | 自己补 |
| 5 步后返回「抱歉」 | 工具没注册或解析失败 | 打印 `current_history` |

---

## 9. 参考

- 正文：`D:\code\hello-agents\docs\chapter7\第七章 构建你的Agent框架.md`（重点 7.1.2、7.2.3、7.3、7.4、7.5.1、7.5.4）
- 代码：`D:\code\hello-agents\code\chapter7\`（`my_llm.py`、`my_simple_agent.py`、`my_react_agent.py`、`my_calculator_tool.py`、`my_advanced_search.py`、`test_*.py`、`.env.example`）
- 框架源码（需单独 clone）：<https://github.com/jjyaoao/helloagents>
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3、§3.4、§3.6、§3.8
- OpenAI function calling：<https://platform.openai.com/docs/guides/function-calling>
- Pydantic v2 迁移：<https://docs.pydantic.dev/latest/migration/>
