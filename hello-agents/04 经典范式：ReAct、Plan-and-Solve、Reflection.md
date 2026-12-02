# 第 4 章：经典范式：ReAct、Plan-and-Solve、Reflection

> **对应 hello-agents**：`docs/chapter4/第四章 智能体经典范式构建.md`（1311 行）+ `code/chapter4/`（`llm_client.py` 73 行、`tools.py` 110 行、`ReAct.py` 99 行、`Plan_and_solve.py` 125 行、`Reflection.py` 163 行）
>
> **对应 Happy-LLM**：`../happy-llm-notes/第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3.3 最小闭环、§3.4 ReAct、§3.6 工具设计
>
> **对应 Base LLM**：无直接对应；最接近的是 `../base-llm/06 大模型架构：LLaMA2、MoE、解码与 ICL.md` §3 解码策略（只解释采样，不解释 Agent 循环）
>
> **一句话**：三种范式的差别不在 prompt 写得多漂亮，而在**状态机**：ReAct 是带环境反馈的闭环，Plan-and-Solve 是开环计划加顺序执行，Reflection 是套在生成外面的双层纠错循环；选错状态机，再强的模型也救不回来。

---

## 1. 这一章在课程里的位置

第 4 章是第二部分的起点，也是全书的分水岭之一：

```text
ch1 定义 -> ch3 LLM -> ch4 手写三种范式 -> ch5 低代码 -> ch6 框架 -> ch7 自建框架
```

它的作用不是教你“三个 prompt 模板”，而是让你在没有框架的情况下，亲手处理四件框架会替你做的事：

1. **解析**模型输出；
2. **分发**工具调用；
3. **维护**历史状态；
4. **限制**步数与失败。

这四件事在 ch7 会被 HelloAgents 抽象掉。如果你没手写过，读 ch7 只会看到“又一个框架”；手写过之后，你才能判断它的抽象漏了什么。

| 文件 | 角色 | 关键行数 | 读法 |
| --- | --- | --- | --- |
| `llm_client.py` | OpenAI 兼容客户端，流式返回 | 73 | 先看 `think` 的异常处理 |
| `tools.py` | SerpApi 搜索 + 工具注册表 | 110 | 看工具描述与分发 |
| `ReAct.py` | 闭环状态机 | 99 | 逐行读，重点在解析 |
| `Plan_and_solve.py` | 两阶段开环 | 125 | 看计划解析与最终答案 |
| `Reflection.py` | 执行-反思-优化 | 163 | 看终止条件与记忆 |

**先给结论**：这三份代码都是“教学最小实现”，能演示范式，但不能直接上线。它们的共同问题是：解析靠正则、失败靠 `break`、预算靠 `max_steps`、质量靠模型自觉。下面的“勘误”和“成本账”就是把这些缺口逐条摊开。

---

## 2. 概念主线：三种状态机

### 2.1 ReAct：状态是轨迹，动作是工具调用

ReAct 的状态可以写成：

$$
s_t = (q, a_1, o_1, \ldots, a_{t-1}, o_{t-1}),
\qquad
(th_t, a_t) = \pi(s_t),
\qquad
o_t = T(a_t).
$$

- **状态**：原始问题 + 行动/观察轨迹；
- **动作**：`Search[...]`、`Finish[...]`；
- **反馈**：真实工具返回的 `Observation`；
- **终止**：`Finish` 或 `max_steps`；
- **成本**：每步一次 LLM 调用，历史线性增长，总输入 $O(T^2)$。

ReAct 的核心不是“Thought”，而是**观察会改变下一步的决策**。如果工具返回是假的、被截断的、或者根本没进历史，ReAct 就退化成“带格式的 CoT”。

### 2.2 Plan-and-Solve：状态是计划，执行是开环

Plan-and-Solve 把一次任务拆成两个阶段：

$$
P = \pi_{\text{plan}}(q), \qquad
s_i = \pi_{\text{solve}}(q, P, s_1,\ldots,s_{i-1}).
$$

- **状态**：原始问题 + 计划 $P$ + 已完成步骤；
- **动作**：只执行当前步骤，不选择工具；
- **反馈**：没有环境反馈，只有上一步的文本结果；
- **终止**：计划执行完；
- **成本**：1 次规划 + $n$ 次执行，历史也线性增长，但没有工具往返。

关键差别：**计划一旦生成，就是开环的**。第 2 步发现第 1 步错了，代码不会回头改计划；错误会沿着历史一路传下去。正文把它比作“建筑师先画蓝图再施工”，但现实中的建筑师会改图，这段代码不会。

### 2.3 Reflection：状态是记忆，动作是“评”和“改”

Reflection 是三层结构：

```text
执行（生成初稿）
  -> 反思（评审初稿，产出反馈）
  -> 优化（按反馈改稿）
  -> 再反思 ...
```

形式化：

$$
F_i = \pi_{\text{reflect}}(\text{task}, O_i),
\qquad
O_{i+1} = \pi_{\text{refine}}(\text{task}, O_i, F_i).
$$

- **状态**：任务 + 记忆（每轮代码与反馈）；
- **动作**：生成、评审、改写；
- **反馈**：模型自己的评审，不是环境；
- **终止**：反馈包含“无需改进”或达到 `max_iterations`；
- **成本**：初始 1 次 + 每轮 2 次，$k$ 轮就是 $1+2k$ 次调用。

Reflection 的最大风险是**没有外部验证**：代码是否真的能跑、答案是否真的正确，它不知道。它只能让“看起来更好”的版本胜出，这在代码任务上尤其危险。

### 2.4 三种状态机对照

| 维度 | ReAct | Plan-and-Solve | Reflection |
| --- | --- | --- | --- |
| 状态 | 问题 + 行动/观察轨迹 | 问题 + 计划 + 已完成步骤 | 任务 + 代码/反馈记忆 |
| 决策粒度 | 每步选工具 | 一次性定计划 | 每轮评质量 |
| 反馈来源 | 外部工具 | 上一步文本 | 模型自评 |
| 是否闭环 | 是 | 否（开环） | 是（但闭环在“评审”） |
| 终止条件 | `Finish` 或步数 | 计划耗尽 | “无需改进”或轮数 |
| 主要失败 | 解析、工具、绕圈 | 坏计划、错误传播 | 假收敛、自评偏差 |
| 调用次数 | $T$ | $1+n$ | $1+2k$ |
| 适用 | 实时信息、工具依赖 | 结构稳定、可分解 | 质量优先、可离线 |

### 2.5 什么时候选哪个

| 任务特征 | 首选 | 理由 | 不选另一个的原因 |
| --- | --- | --- | --- |
| 需要查实时信息 | ReAct | 观察能修正下一步 | Plan 的计划基于旧知识 |
| 工具结果会改变路径 | ReAct | 闭环反馈 | 开环计划无法回头 |
| 步骤稳定、可预先分解 | Plan-and-Solve | 一次规划，执行便宜 | ReAct 每步都要重新想 |
| 数学应用题、报告大纲 | Plan-and-Solve | 结构清晰，步骤可检查 | ReAct 容易在细节里绕圈 |
| 代码质量要求高 | Reflection | 可迭代改进 | 单次生成质量不稳 |
| 代码必须正确 | Reflection + 执行测试 | 用测试替代“自评” | 纯 Reflection 只看文本 |
| 低延迟、低预算 | 直接调用或 Workflow | 不进入多步循环 | 三种范式都太慢 |
| 高风险、强合规 | Workflow + 规则 + 人工 | 可审计、可回滚 | Agent 的自由度是风险 |
| 长程开放任务 | ReAct + 计划 + 记忆 | 既要反馈又要全局 | 单一范式不够 |
| 多角色协作 | 多智能体编排 | 分工与协议 | 单 Agent 状态机会爆 |

**一句话选择法**：**路径会不会因为工具结果而改变？** 会，选 ReAct；不会但步骤多，选 Plan；已经能生成但质量不够，选 Reflection。

---

## 3. 机制拆解：逐行读三份代码

### 3.1 `ReAct.py` 的循环

`ReAct.py` 的主循环只有 40 行左右，结构是：

```text
history = []
for step in 1..max_steps:
    prompt = template(tools, question, history)
    raw = LLM(prompt)
    thought, action = parse_output(raw)
    if action starts with Finish:
        return parse_finish(action)
    name, arg = parse_action(action)
    observation = tool(name, arg)
    history += [Action, Observation]
return None
```

四个细节决定了它的行为：

1. **`max_steps=5`**（`ReAct.py:27`）：这是模型调用次数上限，不是工具调用次数。解析失败也占一次。
2. **`history` 只存 Action 和 Observation**（`ReAct.py:69` 至 `70`）：Thought 不进入历史。正文说 History 包含交互历史，但代码只保留“做了什么、看到什么”，不保留“为什么”。
3. **提示词只有 user 角色**（`ReAct.py:45`）：没有 system message。系统提示与用户问题被拼成一段，模型对“指令”和“数据”的边界感更弱。
4. **工具调用没有异常处理**（`ReAct.py:66`）：`tool_function(tool_input)` 抛异常就终止整个 `run`。`tools.py` 的 `search` 自己捕获了异常，但换一个工具就不一定。

### 3.2 解析器：三个正则的边界

`ReAct.py` 的解析分三层：

| 函数 | 正则 | 作用 | 失败表现 |
| --- | --- | --- | --- |
| `_parse_output` | `Thought:\s*(.*?)` 加前瞻：换行后的 `Action:` 或结尾 | 取 Thought | Thought 为 None，但 action 可能还在 |
| `_parse_output` | `Action:\s*(.*?)$` | 取 Action | Action 为 None，直接 `break` |
| `_parse_action` | `(\w+)\[(.*)\]` | 取工具名与输入 | 返回 `(None, None)`，追加错误观察 |
| `_parse_action_input` | `\w+\[(.*)\]` | 取 Finish 内容 | 返回空字符串，静默成功 |

这里有两个隐含假设：

- 工具名只含 `\w`（字母、数字、下划线），不能有点、横线、空格；
- 输入里不含 `]`，否则贪婪的 `(.*)` 会吞到最后一个 `]`。

对 `Search[华为最新手机]` 没问题；对 `Search[价格[元]]`、`web.search[...]`、`Search[a] and Search[b]` 就会解析错。

### 3.3 一次 ReAct 轨迹

以正文的“华为最新手机”为例：

```text
第 1 步
Thought: 需要搜索最新型号与卖点。
Action: Search[华为最新手机型号及主要卖点]
Observation: [1] ... [2] ... [3] ...

第 2 步
Thought: 搜索结果提到 Mate 70 与 Pura 80 Pro+，可以总结了。
Action: Finish[根据搜索结果，...]
```

注意第 2 步的 Thought 其实没有被写回历史。如果任务需要 4 到 5 步，模型每一步都要重新从 Action/Observation 里推断“我之前为什么这么做”，这会增加重复推理和绕圈的概率。**这是代码与 ReAct 论文的一个实质差异**：论文的轨迹包含 Thought，代码只保留了行动与观察。

### 3.4 `Plan_and_solve.py` 的两阶段

规划阶段（`Plan_and_solve.py:36` 至 `54`）：

1. 提示词要求用 Python 代码围栏包裹一个 Python 列表；
2. 按 python 围栏切分，取第一段围栏内的文本；
3. 用 `ast.literal_eval` 转成列表；
4. 只检查 `isinstance(plan, list)`，不检查元素类型。

执行阶段（`Plan_and_solve.py:81` 至 `99`）：

1. 维护一个字符串 `history`；
2. 每步把 `question`、`plan`、`history`、`current_step` 拼进提示词；
3. 模型只输出当前步骤答案；
4. `history` 追加“步骤 + 结果”；
5. 循环结束后，`final_answer` 是**最后一步的响应**。

第三点是设计选择：它假设“计划的最后一步就是最终答案”。如果计划最后一步是“总结前面的结果”，没问题；如果最后一步是“检查格式”，最终答案就变成了检查结论。**代码没有“汇总”步骤，也没有验证计划是否覆盖了原问题。**

### 3.5 `Reflection.py` 的嵌套循环

`Reflection.py` 的结构：

```text
memory = []
code = execute(task)              # 初始
memory.add(code)
for i in 1..max_iterations:
    feedback = reflect(task, last_code)
    memory.add(feedback)
    if "无需改进" in feedback:
        break
    code = refine(task, last_code, feedback)
    memory.add(code)
return last_code
```

三个关键点：

1. **记忆是必要的**：`Memory` 保存每轮代码与反馈，`get_last_execution` 取最新代码；
2. **终止是字符串匹配**：`"无需改进" in feedback`（`Reflection.py:124`）；
3. **没有执行验证**：生成的代码从未被运行，评审员只看文本。

第 3 点是 Reflection 在代码任务上的最大陷阱。一个“看起来用了筛法”的实现可能有边界 bug；评审员不会运行它，只会说“时间复杂度更好了”。**没有测试的 Reflection，本质上是“让另一个 LLM 给第一个 LLM 打分”。**

### 3.6 三种范式的失败模式

| 范式 | 失败模式 | 触发条件 | 观测信号 | 兜底 |
| --- | --- | --- | --- | --- |
| ReAct | 解析失败 | 模型不按格式 | `action is None` | 追加格式提醒，重试 |
| ReAct | 工具绕圈 | 搜索结果不理想 | 重复同一 Action | 历史去重，换查询 |
| ReAct | 上下文爆掉 | 步数多、观察长 | token 超限 | 截断观察，摘要历史 |
| ReAct | 工具异常 | 网络/参数错误 | 异常栈 | 捕获为 Observation |
| Plan | 计划不可执行 | 规划太粗/太细 | 步骤依赖缺失 | 重规划或人工改计划 |
| Plan | 错误传播 | 某步算错 | 后续结果偏差 | 每步校验，失败重规划 |
| Plan | 最终答案错位 | 最后一步不是总结 | 答案与问题不匹配 | 增加汇总步骤 |
| Reflection | 假收敛 | 评审说“无需改进” | 代码仍有 bug | 用测试/静态检查替代 |
| Reflection | 自评偏差 | 同一模型自评 | 越改越自信 | 换模型评审，或外部信号 |
| Reflection | 成本失控 | 轮数多、代码长 | 调用数与 token 上升 | 硬上限 + 早停 |

---

## 4. 代码核对与勘误

下面按“会不会真的把人坑到”排序。行号以当前仓库为准。

| # | 位置 | 现象 | 后果 | 建议 |
| --- | --- | --- | --- | --- |
| 1 | `ReAct.py:79` | `Action:\s*(.*?)$` 带 `re.DOTALL`，`$` 匹配到字符串末尾 | Action 会把后面的解释、第二个 Action、甚至 `Observation:` 一起吞掉 | 只取第一行，或用 JSON/函数调用 |
| 2 | `ReAct.py:54` 与 `88` 至 `90` | 用 `action.startswith("Finish")` 判断，却用 `\w+\[(.*)\]` 提取 | `Finish: 答案`、`Finish [答案]`、`finish[...]` 会得到空字符串或走工具分支 | 统一成 `Finish[...]` 的严格解析，失败则重试 |
| 3 | `ReAct.py:62` | 无效 Action 时只追加 `Observation: 无效的Action格式`，不追加原始 Action | 下一轮 History 里只有观察、没有动作，模型无法理解上下文 | 同时追加 `Action: ...`，保留因果链 |
| 4 | `ReAct.py:85` | `(\w+)\[(.*)\]` 贪婪且工具名限制为 `\w+` | 输入含 `]` 时截断错误；工具名带点/横线时匹配不到 | 用非贪婪 + 括号配对；工具名走白名单 |
| 5 | `ReAct.py:34` | `self.history` 只存 Action/Observation，不存 Thought | 多步任务中模型丢失“为什么这么做”，容易重复推理 | 把 Thought 一并写入，或至少存摘要 |
| 6 | `ReAct.py:66` | 工具调用没有 `try/except` | 任何工具异常都会终止整个 Agent | 捕获异常并转成 Observation |
| 7 | `Plan_and_solve.py:45` | 只认小写 `python` 这一种代码围栏 | 模型改用大写 `Python`、不加围栏、或前后有解释时 `IndexError`，计划为空，任务终止 | 用正则提取代码块，失败时让模型重输出 |
| 8 | `Plan_and_solve.py:96` | `final_answer = response_text` 取最后一步 | 最后一步不是总结时，最终答案错位；最后一步为空时返回空 | 增加“汇总”步骤，或让执行器输出结构化结果 |
| 9 | `Reflection.py:124` | 终止条件是子串 `"无需改进" in feedback` | “并非无需改进”“不需要改进”都会误判；英文只匹配一种说法 | 用结构化 verdict，例如 `{"done": true}` |
| 10 | `Reflection.py:109` | `initial_code` 可能是空字符串（LLM 失败时 `think` 返回 `None`，被 `or ""` 吞掉） | 空代码进入记忆，后续反思与优化都在空文本上进行 | 空响应直接重试或终止，不要写入记忆 |
| 11 | `llm_client.py:53` 至 `55` | 捕获所有异常后返回 `None` | 调用方无法区分“网络错、限流、内容过滤、密钥错”，也无法重试 | 抛出自定义异常，保留状态码与请求 id |
| 12 | `.env copy:1` 与 `llm_client.py:7` | `load_dotenv()` 读的是 `.env`，仓库给的是 `.env copy` | 直接运行报“模型ID、API密钥和服务地址必须被提供” | 复制/改名为 `.env` |
| 13 | 正文 4.2.3（478 行） | `re.match(r"Finish\[(.*)\]", action).group(1)` 没有判空 | 与 `FirstAgentTest.py` 同样的 `AttributeError` | 代码里的 `_parse_action_input` 已改成判空，但正文没同步 |
| 14 | 正文 4.3.3（772 行） | `final_answer = response_text` 依赖循环内变量 | 计划为空时 `UnboundLocalError`；配套代码用 `final_answer = ""` 规避了 | 以代码为准，正文补初始化 |

**两个需要现场确认的点**：

- `tools.py:32` 的 `answer_box_list` 在不同 SerpApi 返回里可能是字符串列表，也可能是对象列表；如果是对象，`"\n".join(...)` 会 `TypeError`，被 `tools.py:48` 的宽泛 `except` 吞成“搜索时发生错误”。需要拿真实响应确认。
- `ReAct.py:79` 的 `$` 在 Python 的 `re` 里默认匹配“字符串末尾或末尾换行前”。如果模型在 Action 后加了一个空行，`strip()` 通常能处理；但如果有第二个段落，就会被吞。需要拿你的模型实际输出跑一遍。

---

## 5. 工程落地与成本账

### 5.1 调用次数

| 范式 | 调用次数 | 说明 |
| --- | --- | --- |
| ReAct | $T$ | 每步一次；解析失败也占一步 |
| Plan-and-Solve | $1+n$ | 1 次规划 + $n$ 次执行 |
| Reflection | $1+2k$ | 初始 1 次 + 每轮反思/优化各 1 次 |

典型值：ReAct 3 到 6 次，Plan 4 到 8 次，Reflection 5 到 7 次（$k=2$ 到 $3$）。

### 5.2 token 账

**ReAct**：第 $t$ 步输入约为

$$
N_{\text{in},t} = N_{\text{base}} + (t-1)(N_{\text{action}} + N_{\text{obs}}).
$$

总输入：

$$
\sum_{t=1}^{T} N_{\text{in},t}
= T N_{\text{base}} + \frac{T(T-1)}{2}(N_{\text{action}} + N_{\text{obs}}).
$$

取 $N_{\text{base}}=800$、$N_{\text{action}}=150$、$N_{\text{obs}}=500$、$T=5$：

$$
5\times800 + 10\times650 = 4000 + 6500 = 10500 \text{ token}.
$$

输出 $5\times150=750$。按输入 2 元/百万、输出 8 元/百万：

$$
10500\times2\times10^{-6} + 750\times8\times10^{-6}
= 0.021 + 0.006 = 0.027 \text{ 元}.
$$

**Plan-and-Solve**：规划一次约 900 输入 / 300 输出；执行第 $i$ 步输入约 $800 + 300 + (i-1)\times450$。$n=5$ 时总输入约

$$
900 + 5\times1100 + 450\times\frac{5\times4}{2}
= 900 + 5500 + 4500 = 10900 \text{ token}.
$$

和 ReAct 接近，但**没有工具往返的延迟**，适合纯推理。

**Reflection**：设代码 400 token、反馈 200 token。初始约 200 输入 / 400 输出；每轮反思约 600 输入 / 200 输出；每轮优化约 800 输入 / 400 输出。$k=2$：

$$
(200+600+800+600+800) = 3000 \text{ 输入},\qquad
(400+200+400+200+400)=1600 \text{ 输出}.
$$

成本约 $0.006+0.0128=0.019$ 元。**代码越长，反思越贵**；如果每轮都把完整代码塞进去，成本随代码长度线性增长。

### 5.3 延迟账

串行调用是主要延迟来源：

| 范式 | 模型调用 | 工具调用 | 典型总延迟 |
| --- | --- | --- | --- |
| ReAct | 3 到 6 次 | 2 到 5 次 | 8 到 20 秒 |
| Plan | 4 到 8 次 | 0 到 2 次 | 8 到 16 秒 |
| Reflection | 5 到 7 次 | 0 | 10 到 20 秒 |

如果每次模型调用 2 秒、工具 1 秒，ReAct 5 步就是 15 秒左右。用户不会因为“范式先进”而容忍 20 秒，所以生产上常见的是：**先流式输出思考，再后台补工具**。

### 5.4 生产加固清单

| 问题 | 加固手段 |
| --- | --- |
| 解析脆弱 | JSON schema / function calling；解析失败重试一次 |
| 工具异常 | 每个工具包 `try/except`，超时、重试、熔断 |
| 死循环 | `max_steps` + 重复 Action 检测 + token 预算 |
| 上下文爆 | 观察裁剪、历史摘要、RAG 重排 |
| 质量不稳 | 评测集、人工抽检、回归测试 |
| 成本失控 | 输入/输出分别计费，按任务设上限 |
| 安全 | 工具白名单、危险操作人工确认、沙箱 |
| 可观测 | 每步记录 prompt、raw、parsed、observation、耗时、token |

### 5.5 什么时候不要用 Agent

- 路径完全可枚举：用 Workflow，别让模型“自由发挥”；
- 高风险、强合规：规则 + 人工，Agent 只做辅助；
- 低延迟：单次调用或缓存，别进多步循环；
- 没有评测：先建评测集，再谈范式；
- 没有工具：Plan/Reflection 可以，ReAct 没有意义。

---

## 6. 与另两套教程的分工

| 教程 | 对应内容 | 本章不重复什么 |
| --- | --- | --- |
| Happy-LLM 第七章 §3.3 | function calling 的最小状态机 | 不重讲“什么是工具调用” |
| Happy-LLM 第七章 §3.4 | ReAct 的推理与行动 | 不重讲 ReAct 的学术动机 |
| Happy-LLM 第七章 §3.6 | 工具描述、权限、安全 | 不重列工具设计原则 |
| Base LLM 06 §3 | 解码与采样 | 不重推 temperature/top_p |
| Base LLM 04 | 注意力与 Transformer | 不重推模型结构 |
| Hello-Agents 第 7 章 | 用框架重写这三种范式 | 不展开框架抽象 |
| Hello-Agents 第 12 章 | 如何评估这些范式 | 不展开评测指标 |

一句话：**Happy-LLM 告诉你 Agent 的最小闭环长什么样，本章告诉你三种闭环的代码、失败模式和成本；第 7 章再告诉你框架怎么把它们抽象掉。**

---

## 7. 练习

### 练习 1：用假工具跑通 ReAct（30 分钟）

把 `tools.py` 的 SerpApi 换成一个本地函数，根据关键词返回固定摘要；保留 `ReActAgent` 不变。跑 3 个问题，记录每步的 Action 与 Observation。

**验收**：3 个问题都能在 5 步内结束；日志里能看到至少一次“根据 Observation 改变下一步”的行为。

### 练习 2：让解析器兼容 6 种格式（30 分钟）

让 `ReAct.py` 能处理：

- `Finish[答案]`
- `Finish: 答案`
- `Finish [答案]`
- `finish[答案]`
- 工具名带点（如 `web.search[...]`）
- 输入含 `]`（如 `Search[价格[元]]`）

**验收**：6 个用例全部通过；失败时给出可读错误，不抛未捕获异常。

### 练习 3：给 Plan-and-Solve 加动态重规划（30 分钟）

在执行器里加入“步骤失败”检测：如果某步输出包含“无法完成”或为空，就让规划器基于当前历史重新生成剩余计划。

**验收**：构造一个第二步必然失败的任务，系统能重规划并最终完成；日志里能看到新旧计划对比。

### 练习 4：用测试替代“无需改进”（30 分钟）

给 Reflection 加一个执行器：把生成的代码写到临时文件，跑 3 个单元测试；只有测试全过才停止，否则把失败信息作为反馈。

**验收**：构造一个“看起来对但边界错”的代码，纯 Reflection 会收敛，带测试的版本不会；记录两者轮数与成本。

### 练习 5：三种范式的成本对比（30 分钟）

用同一个问题（例如“查某城市天气并推荐景点”）分别用 ReAct、Plan、Reflection 跑一次，记录调用次数、token、延迟、答案质量。

**验收**：给出一张表，列 `范式 / 调用次数 / 输入 token / 输出 token / 延迟 / 人工评分`；说明哪个范式在该任务上性价比最高。

### 练习 6：设计一个混合架构（30 分钟）

为“电商退款客服”设计状态机：哪些步骤用规则、哪些用 ReAct、哪些用 Reflection、哪里必须人工。

**验收**：画出状态图；标出每个状态的输入/输出/失败分支；说明为什么不能只用一种范式。

---

## 8. 速查表

| 项 | ReAct | Plan-and-Solve | Reflection |
| --- | --- | --- | --- |
| 一句话 | 边想边做 | 先计划再执行 | 做完再评再改 |
| 状态 | 轨迹 | 计划 + 进度 | 记忆 |
| 反馈 | 工具 | 上一步结果 | 自评 |
| 终止 | Finish / 步数 | 计划耗尽 | 无需改进 / 轮数 |
| 调用数 | $T$ | $1+n$ | $1+2k$ |
| 最适合 | 实时、工具 | 结构化推理 | 质量优先 |
| 最大风险 | 解析/绕圈 | 坏计划/传播 | 假收敛 |
| 关键代码 | `ReAct.py:37` | `Plan_and_solve.py:86` | `Reflection.py:113` |
| 生产替代 | function calling | 工作流 + 规划节点 | 测试 + 评审 |

---

## 9. 参考

- 正文：`D:\code\hello-agents\docs\chapter4\第四章 智能体经典范式构建.md`
- 代码：`D:\code\hello-agents\code\chapter4\`
- Happy-LLM：`D:\ai-daybyday\happy-llm-notes\第七章 补充资料：评测、RAG 与 Agent 的工程学.md` §3
- Base LLM：`D:\ai-daybyday\base-llm\06 大模型架构：LLaMA2、MoE、解码与 ICL.md` §3
- Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR 2023
- Wang et al., “Plan-and-Solve Prompting,” 2023
- Shinn et al., “Reflexion: Language Agents with Verbal Reinforcement Learning,” NeurIPS 2023
