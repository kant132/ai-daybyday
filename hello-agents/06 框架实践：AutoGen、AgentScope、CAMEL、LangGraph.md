# 第 6 章：框架实践：AutoGen、AgentScope、CAMEL、LangGraph

> **对应 hello-agents**：`docs/chapter6/第六章 框架开发实践.md`（1357 行）+ `code/chapter6/AutoGenDemo`、`AgentScopeDemo`、`CAMEL`、`Langgraph`
> **对应 Happy-LLM**：`第七章 补充资料：评测、RAG 与 Agent 的工程学` 的 §3.3「function calling 状态机」、§3.4「ReAct」、§3.8「评测与可观测性」
> **对应 Base LLM**：`12 模型部署：FastAPI、云服务器与 Docker.md`（并发与超时），其余无直接对应
> **一句话**：四个框架的差别不在功能清单，而在「控制流写在哪、状态存在哪」；选框架就是选一种失败时你能看见的调试界面。

---

## 1. 这一章在课程里的位置

第 4 章手写了三个范式，第 5 章把编排搬到了平台配置里，第 6 章又把编排收回代码，但这次不是自己写 `while`，而是借四个成熟框架的抽象。第 7 章则连框架的抽象也要拆开，自己定接口。

```text
ch4  自己写循环           → 知道 Agent 内部长什么样
ch5  平台托管循环         → 知道编排可以外化成配置
ch6  框架托管循环         → 知道不同抽象各自把什么藏起来了
ch7  自己定循环的接口     → 知道抽象的成本在哪
```

所以本章的正确读法不是「学四个 API」，而是**用四个框架做同一件事，观察它们把复杂度放在了哪里**。本章的四个案例恰好是四种典型场景：

| 案例 | 场景类型 | 框架 | 代码入口 |
| --- | --- | --- | --- |
| 软件开发团队 | 固定顺序的多角色协作 | AutoGen | `code/chapter6/AutoGenDemo/autogen_software_team.py` |
| 三国狼人杀 | 并发、广播、结构化输出 | AgentScope | `code/chapter6/AgentScopeDemo/main_cn.py` |
| 拖延症电子书 | 双人深度创作 | CAMEL | `code/chapter6/CAMEL/DigitalBookWriting.py` |
| 三步问答助手 | 线性 + 可回退的流程 | LangGraph | `code/chapter6/Langgraph/Dialogue_System.py` |

四个案例都不是「非它不可」。它们的价值是让你在同一个问题上，看到四种控制流的写法。

---

## 2. 概念主线：控制流与状态，只有这两种东西

### 2.1 一个统一的形式化

任何一个多智能体系统，都可以写成四元组：

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, T, \pi)
$$

- $\mathcal{S}$：状态空间（对话历史、共享变量、图状态）；
- $\mathcal{A}$：可执行动作（调 LLM、调工具、发言、投票）；
- $T: \mathcal{S} \times \mathcal{A} \to \mathcal{S}$：状态转移；
- $\pi: \mathcal{S} \to \mathcal{A}$：下一步动作的选择策略。

四个框架的差异，可以精确地落到两个问题上：

1. **$T$ 是显式写的，还是从对话里涌现的？**
2. **$\mathcal{S}$ 存在哪里，谁能读、谁能改、能不能恢复？**

| 框架 | $T$ 在哪 | $\mathcal{S}$ 在哪 | 一句话 |
| --- | --- | --- | --- |
| AutoGen | 发言顺序 + 终止条件 | 群聊消息列表 | 用「谁下一个说」代替状态机 |
| AgentScope | pipeline + MsgHub | 每个 Agent 的 memory + 消息总线 | 用「消息」代替函数调用 |
| CAMEL | 双人对话的 prompt 约束 | 两人对话历史 | 用「角色」代替流程 |
| LangGraph | 图的边 + 条件函数 | 显式 TypedDict + checkpointer | 用「图」代替隐式循环 |

这张表是本章的骨架。后面每一节，都是在填这张表的细节。

### 2.2 「涌现」与「显式」不是褒贬

正文 6.6 把权衡总结为「涌现式协作」与「显式控制」。这个二分很有用，但容易被误读成「AutoGen 灵活、LangGraph 死板」。更准确的说法是：

- **涌现**：你只定义局部规则（角色、发言顺序、终止词），全局行为由 LLM 在多轮对话中自己走出来。优点是能处理你没预料到的分支；缺点是你无法证明它不会走偏。
- **显式**：你把每个状态和转移都写出来。优点是可审计、可恢复、可测试；缺点是你必须提前想到所有分支。

这不是技术优劣，而是**责任归属**：出问题时，你是想「改 prompt 让它别这样」，还是想「在图上加一条边」？

### 2.3 四种编排模型的一句话本质

- **AutoGen = 带调度器的群聊**。`RoundRobinGroupChat` 是一个 round-robin 调度器，终止条件是消息上的谓词。控制流是「顺序 + 终止」。
- **AgentScope = 消息驱动的 actor 系统**。Agent 之间不直接调用，而是通过 `MsgHub` 广播/点对点发消息；`pipeline` 决定并发还是顺序。控制流是「消息拓扑」。
- **CAMEL = 被 prompt 锁住的双人对话**。没有调度器，只有两个角色和一段 inception prompt；`step()` 一次推进一轮。控制流是「对话协议」。
- **LangGraph = 显式状态机**。节点是函数，边是转移，状态是共享的 TypedDict；条件边负责分支与循环。控制流就是图本身。

---

## 3. 机制拆解：四种控制流怎么写

### 3.1 AutoGen：把流程写成「谁下一个说」

先看代码的骨架（`autogen_software_team.py`）：

```python
team_chat = RoundRobinGroupChat(
    participants=[product_manager, engineer, code_reviewer, user_proxy],
    termination_condition=TextMentionTermination("TERMINATE"),
    max_turns=20,
)
result = await Console(team_chat.run_stream(task=task))
```

四个角色，按列表顺序轮流发言；任何人说出 `TERMINATE` 就停；最多 20 轮。没有 `if/else`，没有状态变量，流程完全由「顺序 + 终止词」表达。

**它为什么能工作**：每个角色的 system message 里都写了「说完这句就交给下一个人」，例如产品经理结尾固定说「请工程师开始实现」，工程师说「请代码审查员检查」。这是一种**用自然语言实现的转移函数**。LLM 只要照做，流程就往前走。

**它的代价**：

1. **转移不可靠**。模型可能不说那句交接词，或者说了但又被下一轮覆盖；流程不会报错，只会「继续聊」。
2. **终止依赖模型服从**。`TextMentionTermination("TERMINATE")` 要求 `UserProxy` 真的输出这个词。正文的运行日志（`第六章:345`）显示 `Enter your response: TERMINATE`，说明这一版是**人工在终端输入**的；无人值守时 `UserProxyAgent` 会读 stdin，直接卡住或 `EOFError`。
3. **token 二次增长**。第 $t$ 轮要把前 $t-1$ 轮全部带上：

$$
C_T = \sum_{t=1}^{T}\left(P + t\bar{m}\right) = TP + \frac{T(T+1)}{2}\bar{m}
$$

其中 $P$ 是系统提示，$\bar{m}$ 是每轮平均消息长度。20 轮、每轮 500 token、系统提示 800 token，输入约 $20\times800 + 210\times500 = 121000$ token。**对话框架的贵，主要贵在这里，不是模型单价。**

**适合谁**：流程固定、角色边界清晰、能接受「对话式调试」的团队。原型阶段非常快，生产阶段要补三样东西：确定性的终止条件、输入代理、对话摘要/裁剪。

### 3.2 AgentScope：把调用写成「消息」

AgentScope 的代码骨架（`main_cn.py`）用的是 1.0 的 API：

```python
async with MsgHub(
    self.werewolves,
    enable_auto_broadcast=True,
    announcement=await self.moderator.announce("狼人们，请讨论今晚的击杀目标。"),
) as hub:
    for _ in range(MAX_DISCUSSION_ROUND):
        for wolf in self.werewolves:
            await wolf(structured_model=DiscussionModelCN)

    hub.set_auto_broadcast(False)
    kill_votes = await fanout_pipeline(
        self.werewolves,
        msg=await self.moderator.announce("请选择击杀目标"),
        structured_model=WerewolfKillModelCN,
        enable_gather=False,
    )
```

三个关键机制：

1. **`MsgHub` 是广播域**。进入上下文时，hub 内的 Agent 会自动收到彼此的消息；退出时自动清理。狼人夜聊就是「开一个只含狼人的临时频道」。
2. **`fanout_pipeline` 是并发原语**。把同一条消息发给多个 Agent，收集各自的结构化输出。投票阶段用它模拟「同时投票」。
3. **`structured_model` 是输出契约**。传一个 Pydantic 模型，Agent 的返回会带 `metadata`，代码按字段取值，而不是解析自然语言。

**它为什么能工作**：Agent 之间不直接调用，所有交互都变成消息；消息可以被路由、记录、持久化。这带来两个工程好处：位置透明（本地/远程一样）和可观测（每条消息都可追踪）。

**它的代价**：

1. **异步无处不在**。`await wolf(...)`、`async with MsgHub(...)`、`await fanout_pipeline(...)`，任何一处漏 `await` 都会得到「看起来像结果、其实是协程」的对象。
2. **顺序假设容易被打破**。`enable_gather=False` 时，返回结果的顺序是否与 `self.werewolves` 对齐，直接决定票记给谁。代码用 `enumerate(kill_votes)` 按下标映射（`main_cn.py:148`），这是一个**未声明的顺序契约**，需要现场确认 1.0.2 的实现。
3. **结构化输出不是万能的**。模型仍可能不按 schema 返回；代码里到处是 `if vote_msg is None or not hasattr(...)` 的防御，说明这个失败模式很常见。

**适合谁**：需要并发、广播、长期运行、分布式部署的多智能体系统；不介意 async 心智负担的团队。

### 3.3 CAMEL：把流程写进「角色协议」

CAMEL 的代码最短（`DigitalBookWriting.py`，63 行）：

```python
role_play_session = RolePlaying(
    assistant_role_name="心理学家",
    user_role_name="作家",
    task_prompt=task_prompt,
    model=model,
)

input_msg = role_play_session.init_chat()
while n < chat_turn_limit:
    assistant_response, user_response = role_play_session.step(input_msg)
    ...
    input_msg = assistant_response.msg
```

没有调度器、没有图、没有消息总线。只有两个角色和一段 **inception prompt**。这段 prompt 干四件事：

1. 告诉 AI 用户「你是谁」；
2. 告诉它「对方是谁」；
3. 告诉双方「共同目标是什么」；
4. 规定沟通协议：一次只提一个步骤、完成前不要追问、用 `<CAMEL_TASK_DONE>` 标记结束。

**它为什么能工作**：把「流程控制」翻译成了「角色行为规范」。作家负责提需求，心理学家负责给内容；只要双方守规矩，对话就会自然推进。这是四种框架里**代码最少、提示词最重**的一种。

**它的代价**：

1. **协议靠模型自觉**。模型可能一次提三个需求、跳过确认、或者提前宣布完成。没有硬约束。
2. **规模上不去**。双人对话很优雅，三人以上就要引入仲裁者，CAMEL 的原生抽象不提供。
3. **任务规格可能被偷偷改写**。`RolePlaying` 默认 `with_task_specify=True`，会先让 LLM 把 `task_prompt` 重写一遍；正文示例写 `with_task_specify=False`，但仓库代码没传这个参数（见勘误 6）。

**适合谁**：双专家深度协作、创作、研究型任务；不适合需要严格流程或强审计的场景。

### 3.4 LangGraph：把流程画成图

LangGraph 的骨架（`Dialogue_System.py`）：

```python
class SearchState(TypedDict):
    messages: Annotated[list, add_messages]
    user_query: str
    search_query: str
    search_results: str
    final_answer: str
    step: str

workflow = StateGraph(SearchState)
workflow.add_node("understand", understand_query_node)
workflow.add_node("search", tavily_search_node)
workflow.add_node("answer", generate_answer_node)
workflow.add_edge(START, "understand")
workflow.add_edge("understand", "search")
workflow.add_edge("search", "answer")
workflow.add_edge("answer", END)
app = workflow.compile(checkpointer=InMemorySaver())
```

四个概念：

1. **State**：一个 `TypedDict`，所有节点共享；`add_messages` 是 reducer，决定新消息怎么合并进列表。
2. **Node**：一个 `(state) -> partial_state` 的函数。注意是**部分更新**，不是返回整个状态。
3. **Edge**：普通边是固定转移；条件边用一个函数返回下一个节点的名字，实现分支与循环。
4. **Checkpointer**：每个 super-step 后保存状态；配合 `thread_id` 可以恢复、回放、人工介入。

**它为什么能工作**：控制流是显式的。你可以指着图说「这里会回到 planner」「这里失败会走 fallback」。这对审计、测试、上线评审极其友好。

**它的代价**：

1. **样板代码多**。一个三步流程要写状态类、三个节点、四条边、编译、checkpointer；简单任务会显得笨重。
2. **状态设计容易错**。节点返回整状态还是部分状态、reducer 会不会重复追加、`step` 字段谁来更新，都需要约定。
3. **图不等于省 token**。`add_messages` 仍然把历史累积进 `messages`；如果每个 LLM 节点都读全量历史，成本还是二次增长。图帮你控制**流程**，不自动帮你控制**上下文**。

**适合谁**：流程可枚举、需要审计/恢复/人工审核的生产系统；尤其是金融、合规、长任务。

### 3.5 四种模型对照表

| 维度 | AutoGen | AgentScope | CAMEL | LangGraph |
| --- | --- | --- | --- | --- |
| 控制流 | 发言顺序 + 终止谓词 | 消息拓扑 + pipeline | 双人对话协议 | 图的边 + 条件函数 |
| 状态在哪 | 群聊消息列表 | Agent memory + MsgHub | 两人对话历史 | 显式 TypedDict + checkpointer |
| 失败恢复 | 基本没有，只靠 max_turns | try/except + 默认结构化输出 | 基本没有，靠轮次上限 | checkpoint 恢复、重放、人工介入 |
| 可观测性 | Console 流式打印 | Studio、消息日志 | 终端打印 | stream 事件、LangSmith |
| 适合谁 | 固定角色的协作原型 | 高并发/分布式多智能体 | 双专家创作 | 可审计的生产流程 |
| 代码量（本章案例） | 193 行 | 383 行 + 5 个模块 | 63 行 | 259 行 |
| 主要调试对象 | 对话历史 | 消息顺序与结构化输出 | 提示词 | 状态与边 |

### 3.6 一个反直觉的结论

四种框架里，**只有 LangGraph 把「状态」变成了可检查的对象**。另外三个的状态都藏在对话或消息里，出问题时你只能读一长串自然语言。

这就是为什么本章的对照表里，「可观测性」这一列差距最大。它不是 UI 好坏，而是**你能不能在不重跑的情况下，指出第几步的哪个字段错了**。

---

## 4. 代码核对与勘误

### 4.1 AgentScope 正文是 0.x API，代码是 1.0.2

- 正文 `第六章:452` 说角色基于 `AgentBase`，`:455` 的示例是 `from agentscope.agents import AgentBase`，`:496` 又说角色基于 `DialogAgent`。
- 代码 `AgentScopeDemo/main_cn.py:11` 用的是 `from agentscope.agent import ReActAgent`（单数 `agent`），`requirements.txt:1` 锁 `agentscope==1.0.2`。
- 判断：AgentScope 1.0 是一次大重构，0.x 的 `agents` 模块、`DialogAgent`、`AgentBase.reply()` 那套接口在 1.0 里已换掉。照正文抄会直接 `ModuleNotFoundError` 或 `ImportError`。
- 处理：以代码为准，读 1.0 的 `agentscope.agent` / `agentscope.pipeline` / `agentscope.message`；正文 6.3.1 的代码块只能当「概念示意」，不能当可运行代码。

### 4.2 「结构化输出自动约束游戏规则」是过度声称

- 正文 `第六章:563` 说：「女巫智能体无法同时对同一目标使用解药和毒药，预言家每晚只能查验一名玩家，这些约束都通过数据模型的字段定义和验证逻辑自动执行。」
- 实际 `structured_output_cn.py:44-62` 的 `WitchActionModelCN` 只有 `use_antidote: bool`、`use_poison: bool`、`target_name: Optional[str]`，**没有任何 validator**；`main_cn.py:212-222` 里两个 `if` 是并列的，同一天晚上可以既用解药又用毒药。
- 判断：模型只约束了「字段类型」，没有约束「游戏规则」。预言家的「只能查一人」是因为 `target` 是单值 `Literal`，这条成立；女巫这条不成立。
- 处理：规则校验要写在代码里（例如 `if use_antidote and use_poison: reject`），不能指望 Pydantic 的字段类型。

### 4.3 AutoGen 的依赖清单里有两个「假包」

- `AutoGenDemo/requirements.txt:9-10` 写了 `asyncio` 和 `dotenv`。
- `asyncio` 是 Python 标准库，不需要安装；PyPI 上的同名包是废弃的 backport，安装后可能直接报「不要直接安装」。
- `dotenv` 不是 `python-dotenv`。代码 `autogen_software_team.py:8` 用的是 `from dotenv import load_dotenv`，正确依赖是 `python-dotenv`。
- 处理：删掉 `asyncio`，把 `dotenv` 改成 `python-dotenv`。

### 4.4 AutoGen README 引用了不存在的文件

- `AutoGenDemo/README.md:8` 列出 `llm_client.py - HelloAgentsLLM 客户端实现`。
- 实际目录只有 `autogen_software_team.py`、`output.py`、`README.md`、`requirements.txt`、`.env copy`，没有 `llm_client.py`。
- 影响：读者按 README 找「如何接自定义 LLM」会扑空；代码里也没有使用 `HelloAgentsLLM`，而是直接 `OpenAIChatCompletionClient`。
- 处理：README 删掉这一行，或在代码里补一个真实的客户端封装。

### 4.5 AutoGen 的 `UserProxyAgent` 会卡住无人值守运行

- 正文 `第六章:345` 的示例输出是 `Enter your response: TERMINATE`，这是终端交互。
- `autogen_software_team.py:105-114` 创建 `UserProxyAgent` 时没有传 `input_func`，默认从 stdin 读。
- 影响：CI、服务端、notebook 里运行会阻塞，或者抛 `EOFError`；`result` 永远等不到。
- 处理：显式传 `input_func=lambda _: "TERMINATE"`（或按测试结果返回），或者换成一个固定回复的 `AssistantAgent`；同时把终止条件改成 `TextMentionTermination | MaxMessageTermination`。

### 4.6 CAMEL 正文说「不重写任务」，代码却默认重写

- 正文 `第六章:809` 明确写 `with_task_specify=False`，注释是「在本例中，我们直接使用给定的task_prompt」。
- 实际 `CAMEL/DigitalBookWriting.py:36-41` 没有传这个参数，`RolePlaying` 默认 `with_task_specify=True`。
- 证据：正文自己的输出（`第六章:880-882`）里，「具体任务描述」已经变成一段带章节结构的新文本，和原始 `task_prompt` 不同——这正是 task specify 在起作用。
- 影响：读者以为在控制任务，实际任务被 LLM 改写了；成本和结果都会偏。
- 处理：要与正文一致，就在代码里补 `with_task_specify=False`；要保留重写，就删掉正文那句注释并说明多了一次 LLM 调用。

### 4.7 CAMEL 的完成标志检查，正文与代码不一致

- 正文 `第六章:840` 检查 `user_response` 和 `assistant_response` 两边是否含 `<CAMEL_TASK_DONE>`。
- 代码 `DigitalBookWriting.py:57` 只检查 `user_response.msg.content`。
- 影响：如果心理学家（assistant）先宣布完成，循环不会停，会继续跑到 30 轮，浪费 token。
- 处理：按正文改成两边都检查，或统一由一个 controller 判定。

### 4.8 CAMEL 的环境变量名与全书不一致

- `DigitalBookWriting.py:12` 读 `LLM_MODEL`，而全书其他章节和 `code/chapter7/.env.example` 用的是 `LLM_MODEL_ID`。
- 影响：按实践指南配好 `.env` 后，`LLM_MODEL` 是 `None`，`ModelFactory.create(model_type=None)` 会报错或落到默认模型。
- 处理：改成 `LLM_MODEL_ID`，或在 `.env` 里同时提供两个名字。

### 4.9 LangGraph 锁的是 alpha 版

- `Langgraph/requirements.txt:1` 是 `langgraph==1.0.0a3`，`:2` 是 `langchain_openai==0.3.33`。
- `1.0.0a3` 是预发布版，不是 `pip install langgraph` 会拿到的稳定版；它与 `langchain-core` 的版本约束也可能和 `langchain_openai` 冲突。
- 影响：`pip install -r requirements.txt` 可能解析失败，或者装出一个只有作者环境能复现的组合。
- 处理：改用当前稳定版，或用 `uv lock` 固定完整解析结果；不要只锁顶层两个包。

### 4.10 LangGraph 的「持续交互」没有跨轮记忆

- `Dialogue_System.py:223-224` 每问一个问题就 `session_count += 1`，`thread_id` 变成 `search-session-1`、`-2`、`-3`。
- `InMemorySaver` 按 `thread_id` 存状态，新 thread 就是新会话。
- 影响：正文 `第六章:1270` 说「他是一个可以持续交互的助手，你也可以继续向他发问」，但每个问题之间不共享上下文；上一轮的 `messages` 不会带到下一轮。
- 处理：如果要多轮记忆，`thread_id` 固定（例如用户 ID），并在每轮只追加新的 `HumanMessage`；如果不想串味，就明确说「每次独立问答」。

### 4.11 LangGraph 节点的返回类型标注是错的

- `Dialogue_System.py:42`、`:80`、`:132` 都把节点标注为 `-> SearchState`，但函数实际返回的是只含几个键的 `dict`（如 `:73-78`）。
- 运行时 LangGraph 接受部分更新，所以不报错；但 mypy/pyright 会报「缺少字段」，也会误导读者以为要返回完整状态。
- 处理：标注改成 `-> dict` 或 `-> Partial[SearchState]`，与框架语义一致。

### 4.12 AgentScope 的并发顺序是隐式契约（需现场确认）

- `main_cn.py:139-144` 用 `fanout_pipeline(..., enable_gather=False)` 收集击杀票，`:148` 用 `enumerate(kill_votes)` 按下标映射回 `self.werewolves`。
- 如果 `enable_gather=False` 的返回顺序不保证与输入一致，票就会记到错误的狼人头上；如果返回的是协程而不是 `Msg`，`vote_msg.metadata` 会直接失败（代码只挡了 `None`）。
- 判断：这依赖 AgentScope 1.0.2 的具体实现，正文没有说明。**需现场确认**：打印 `type(kill_votes[0])` 和 `kill_votes[i].name`，确认顺序与类型。
- 处理：最稳的写法是让每个 Agent 在结构化输出里带上 `voter` 字段，按名字映射，而不是按下标。

### 4.13 `enable_thinking=True` 与 `qwen-max` 的能力匹配（需现场确认）

- `main_cn.py:63-67` 用 `DashScopeChatModel(model_name="qwen-max", enable_thinking=True)`。
- 思考模式通常是 Qwen3 系列的能力；`qwen-max` 是否接受这个参数、接受后是否真的开启，取决于 DashScope 当前版本。**需现场确认**，不要把它当成所有 Qwen 模型都支持。
- 处理：换成明确支持 thinking 的模型，或在模型不支持时去掉该参数并加 try/except。

### 勘误汇总

| # | 位置 | 问题 | 影响 | 处理 |
| --- | --- | --- | --- | --- |
| 1 | 正文 452 / 496；代码 main_cn 11 | AgentScope 0.x 与 1.0 API 混用 | 照抄跑不通 | 以 1.0 代码为准 |
| 2 | 正文 563；structured_output 44 | 声称模型约束女巫规则 | 规则可被绕过 | 校验写进代码 |
| 3 | AutoGen requirements 9-10 | `asyncio`、`dotenv` 是假依赖 | 安装失败/读不到 env | 改 `python-dotenv` |
| 4 | AutoGen README 8 | 引用不存在的 `llm_client.py` | 读者扑空 | 删除或补齐 |
| 5 | 正文 345；代码 105 | UserProxy 读 stdin | 无人值守卡住 | 传 `input_func` |
| 6 | 正文 809；代码 36 | `with_task_specify` 不一致 | 任务被改写 | 显式传参 |
| 7 | 正文 840；代码 57 | 完成标志只查一边 | 多跑轮次 | 两边都查 |
| 8 | 代码 12 | `LLM_MODEL` 与全书不一致 | 模型为 None | 改 `LLM_MODEL_ID` |
| 9 | LangGraph requirements 1 | 锁 alpha 版 | 解析失败/不可复现 | 用稳定版 + lock |
| 10 | 代码 224 | 每题新 thread | 无跨轮记忆 | 固定 thread_id |
| 11 | 代码 42/80/132 | 返回类型标注错误 | 类型检查误导 | 改 `dict` |
| 12 | 代码 148 | fanout 顺序隐式假设 | 票可能记错人 | 输出带 voter |
| 13 | 代码 66 | thinking 与模型能力未确认 | 可能报错 | 现场验证 |

---

## 5. 工程落地与成本账

### 5.1 版本与依赖矩阵

| 框架 | 代码锁的版本 | 隐式依赖 | 主要坑 |
| --- | --- | --- | --- |
| AutoGen | 未锁（正文说 0.7.4） | `python-dotenv`、`openai` | 0.7 与 0.4 的 API 不同；`UserProxy` 交互 |
| AgentScope | `agentscope==1.0.2` | `dashscope`、`pydantic` | 1.0 与 0.x 不兼容；async 顺序 |
| CAMEL | `camel-ai==0.2.75` | `colorama`、`python-dotenv` | requirements 未声明 colorama/dotenv |
| LangGraph | `langgraph==1.0.0a3` | `langchain-core`、`tavily-python` | alpha 版；state/reducer 语义 |

一个实用建议：**每个框架一个虚拟环境**。这四个框架的依赖树没有交集，混装必然出现「装 A 降了 B」的问题；实践指南里的「一章一环境」在这里尤其适用。

### 5.2 失败恢复：四种框架的差距

| 能力 | AutoGen | AgentScope | CAMEL | LangGraph |
| --- | --- | --- | --- | --- |
| 断点恢复 | 无 | 消息持久化（需配置） | 无 | checkpointer |
| 单步重试 | 无 | try/except 包住调用 | 无 | 节点级 retry policy |
| 人工介入 | UserProxy | 可在 pipeline 中插入 | 无 | `interrupt` + 恢复 |
| 回放 | 重跑对话 | 重放消息 | 重跑 | 从 checkpoint 重放 |

这张表决定「出事时你要重跑多少」。对话型框架的回放成本 = 重新烧一遍 token；LangGraph 可以从上一个 checkpoint 继续，这是它在生产环境最大的优势。

### 5.3 可观测性：看什么

- **AutoGen**：`Console` 打印每个 `TextMessage`，够调试角色交接，但不够定位工具参数。
- **AgentScope**：`MsgHub` 的消息天然可记录；Studio 能看拓扑，但需要额外部署。
- **CAMEL**：只有 `print_text_animated`；要做事后分析，得自己包一层 logger。
- **LangGraph**：`astream` 能拿到每个节点的输出；配合 LangSmith 可以看完整 trace。

最低要求：不管用哪个，都在 LLM 调用外面包一层，记录 `trace_id`、`agent_name`、`step`、`prompt_tokens`、`completion_tokens`、`tool_name`、`error_type`。框架自带的 UI 是加分项，不是替代品。

### 5.4 成本：对话型与图型都会二次增长

一个常见误解是「用 LangGraph 就省 token」。不会。省 token 的是**上下文裁剪**，不是控制流。两种框架的输入 token 都近似：

$$
C_{in} \approx \sum_{t=1}^{T}\left(P + H_t\right)
$$

其中 $H_t$ 是第 $t$ 步带上的历史。如果 $H_t$ 随 $t$ 线性增长，总和就是 $O(T^2)$。要压成本，只有三条路：

1. 只带最近 $k$ 轮（滑动窗口）；
2. 把历史压成摘要（summary memory）；
3. 把中间结果写到外部状态，LLM 只读需要的字段（LangGraph 的强项）。

第 3 条是图结构真正的成本优势：**状态在外部，节点只取自己需要的部分**，而不是把整段对话反复塞进 prompt。

### 5.5 选型的三个问题

1. 流程能不能提前画出来？能 → LangGraph；不能 → AutoGen/CAMEL。
2. 要不要并发/广播/分布式？要 → AgentScope。
3. 是不是双人深度协作？是 → CAMEL；否则别用。

再加一条现实约束：**团队能不能维护 async**。AgentScope 的能力最强，但 async 调试成本也最高；如果团队没有 async 经验，LangGraph 的同步节点更容易上手。

---

## 6. 与另两套教程的分工

| 问题 | Happy-LLM | Base LLM | 本章 |
| --- | --- | --- | --- |
| function calling 的状态机怎么写 | 第七章补充资料 §3.3 | — | 四个框架各自封装了它 |
| ReAct 的 Thought/Action 循环 | 第七章补充资料 §3.4 | — | LangGraph 用图重写，AutoGen 用对话重写 |
| 工具设计原则 | 第七章补充资料 §3.6 | — | 各框架的 tool 注册方式 |
| 评测与可观测性 | 第七章补充资料 §3.8 | — | 框架自带的 trace 能力 |
| 并发与服务化 | — | 第 12 章 | AgentScope 的分布式、LangGraph 的部署 |

一句话：**Happy-LLM 给你 Agent 的最小闭环，本章给你四种把它工程化的方式；Base LLM 的部署章节负责「怎么让服务扛住」，本章不重复。**

---

## 7. 练习

### 练习 1：把 AutoGen 团队改成无人值守（30 分钟）

**目标**：亲手踩一次 `UserProxyAgent` 的 stdin 坑。

**步骤**：

1. 复制 `autogen_software_team.py`，给 `UserProxyAgent` 传 `input_func=lambda _: "TERMINATE"`；
2. 把终止条件改成 `TextMentionTermination("TERMINATE") | MaxMessageTermination(12)`；
3. 跑一次，记录总轮次与总 token（用 `Console` 的输出估算）。

**验收**：进程不阻塞，能在 12 轮内结束；能说出「固定回复」和「人工输入」对流程的影响。

### 练习 2：给 LangGraph 加一个反思循环（30 分钟）

**目标**：理解条件边与状态更新。

**步骤**：

1. 在 `Dialogue_System.py` 里加一个 `review` 节点，判断 `final_answer` 是否少于 300 字；
2. 加条件边：不合格 → 回 `search`，合格 → `END`；
3. 给 `step` 加一个 `retry_count` 字段，最多重试 2 次；
4. 跑一个短问题，观察图走了几次。

**验收**：能打印每次 `review` 的判断结果；重试不超过 2 次；图不会无限循环。

### 练习 3：复现 CAMEL 的任务改写差异（20 分钟）

**目标**：验证 `with_task_specify` 的真实作用。

**步骤**：

1. 用同一个 `task_prompt` 跑两次：一次默认，一次 `with_task_specify=False`；
2. 打印两次的 `role_play_session.task_prompt`；
3. 比较字数与结构差异。

**验收**：能指出哪一次被改写、改写后多了哪些章节；能解释多出来的那次 LLM 调用。

### 练习 4：数一次 AgentScope 的票（30 分钟）

**目标**：验证 `fanout_pipeline` 的顺序契约。

**步骤**：

1. 在 `main_cn.py:148` 前打印 `[(m.name, m.metadata) for m in kill_votes]`；
2. 对比 `[w.name for w in self.werewolves]`；
3. 跑 3 局，记录顺序是否一致、是否有 `None`；
4. 把映射改成按 `metadata["voter"]` 取，而不是按下标。

**验收**：能给出「顺序是否稳定」的结论；改动后票不会再记错人。

### 练习 5：给四个框架各写一张「失败卡片」（25 分钟）

**目标**：把「调试体验」变成可比较的东西。

**步骤**：

1. 每个框架制造一个相同故障：工具返回空字符串；
2. 记录：报错信息、能否定位到节点、能否只重跑该步、恢复需要多久；
3. 填一张 4 行 × 4 列的表。

**验收**：能说出哪个框架的恢复成本最低，以及为什么。

---

## 8. 速查表

### 8.1 框架速查

| 框架 | 一句话 | 核心 API | 状态 | 最适合 |
| --- | --- | --- | --- | --- |
| AutoGen | 带调度器的群聊 | `RoundRobinGroupChat`、`AssistantAgent` | 消息列表 | 固定角色协作原型 |
| AgentScope | 消息驱动 actor | `MsgHub`、`fanout_pipeline`、`ReActAgent` | memory + 总线 | 并发/分布式多智能体 |
| CAMEL | 双人角色扮演 | `RolePlaying`、`step` | 对话历史 | 双专家创作 |
| LangGraph | 显式状态机 | `StateGraph`、`add_conditional_edges` | TypedDict + checkpointer | 可审计生产流程 |

### 8.2 选型口诀

```text
能画图 → LangGraph
要并发 → AgentScope
双人创作 → CAMEL
快速群聊 → AutoGen
```

### 8.3 上线前五问

1. 控制流是显式的吗？出事能不能指出第几步？
2. 状态能不能恢复？恢复要不要重烧 token？
3. 终止条件是硬约束还是靠模型自觉？
4. 依赖锁死了吗？alpha 版敢上生产吗？
5. 一次任务的 token 是线性还是二次增长？

---

## 9. 参考

- 正文：`D:\code\hello-agents\docs\chapter6\第六章 框架开发实践.md`（重点 6.1.2、6.2.1、6.3.1、6.4.1、6.5.1、6.6）
- 代码：
  - `D:\code\hello-agents\code\chapter6\AutoGenDemo\autogen_software_team.py`
  - `D:\code\hello-agents\code\chapter6\AgentScopeDemo\main_cn.py`
  - `D:\code\hello-agents\code\chapter6\CAMEL\DigitalBookWriting.py`
  - `D:\code\hello-agents\code\chapter6\Langgraph\Dialogue_System.py`
- AutoGen 文档：<https://microsoft.github.io/autogen/>
- AgentScope 文档：<https://doc.agentscope.io/>
- CAMEL 文档：<https://docs.camel-ai.org/>
- LangGraph 文档：<https://langchain-ai.github.io/langgraph/>
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3、§3.4、§3.6、§3.8
- Base LLM：`D:\ai-daybyday\base-llm\12 模型部署：FastAPI、云服务器与 Docker.md`
