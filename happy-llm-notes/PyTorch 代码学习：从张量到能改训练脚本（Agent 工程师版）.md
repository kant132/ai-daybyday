# PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）

> **一句话**：做 Agent 不需要你会写 PyTorch 框架，但需要你能**读懂并小改**一个训练/微调脚本。这份文档把 PyTorch 压缩到“够用”的最小集：张量、autograd、`nn.Module`、数据、训练循环、显存、调试，最后落到“Agent 工作里到底哪几处会碰到它”。
>
> 配套可运行实验在 [`pytorch-lab/`](./pytorch-lab/README.md)：三个 notebook + 一个环境自检脚本。本文讲“为什么”，notebook 让你“手上有感觉”。

---

## 0. 先正面回答：做 Agent，学 PyTorch 是不是没必要？

### 0.1 分四层看，你在哪一层

| 层 | 你在做什么 | 典型工具 | 需要 PyTorch 吗 |
| --- | --- | --- | --- |
| L1 应用编排 | prompt、工具、状态机、多 Agent | LangGraph、MCP、OpenAI SDK | **几乎不需要** |
| L2 模型接入 | 本地推理、微调、评测、RAG | transformers、vLLM、PEFT | **需要“读得懂”** |
| L3 训练 | SFT、DPO、GRPO、蒸馏 | TRL、verl、自己写的 trainer | **需要“改得动”** |
| L4 系统 | kernel、并行、量化、推理引擎 | CUDA、Triton、FlashAttention | 需要“写得出来”（多数人不必） |

**结论先说**：

- 如果你**只做 L1**（纯 API 编排、工具调用、工作流），PyTorch 确实可以先不学，学了短期也用不上。
- 但只要你的工作里出现下面任意一条，就必须到 **L2**：
  - 要判断“这个模型能不能塞进 24G 卡”；
  - 要解释“为什么微调后模型开始复读”；
  - 要自己算 `logprob`、改 `temperature`、加 `loss mask`；
  - 要读 `transformers` 的 `forward` 返回值；
  - 要做 Agentic RL（第八章那种）。
- 到 L3 才需要“改得动”，这是本文件的目标。
- L4 不建议作为学习目标，除非你要去做推理引擎。

### 0.2 一个反直觉的事实

**PyTorch 本身不是难点。** 语法就那么多：张量、自动求导、`nn.Module`、`DataLoader`、一个训练循环。真正难的是：

1. 模型结构（attention、RoPE、MoE）；
2. 数据与 mask（哪个 token 算 loss）；
3. 工程账（显存、吞吐、精度）；
4. 评测（怎么知道改好了）。

这四件事在这套笔记的第 2、5、6、7 章里。PyTorch 只是把它们**写成代码的语法**。

所以“学 PyTorch”更准确的说法是：**学怎么读一个训练脚本，并在正确的位置改一行。** 这件事 15–20 小时足够，不需要三个月。

### 0.3 投入产出表

| 学习深度 | 时间 | 你能做什么 | 值不值 |
| --- | --- | --- | --- |
| 不学 | 0 | 调 API、写 prompt、编排工具 | 只做 L1 可以 |
| L0 读懂 | 6–8 h | 看懂 shape、loss、训练循环；知道 OOM 大概为什么 | **强烈建议** |
| L1 能改 | 10–12 h | 改 loss/mask、换 head、写 Dataset、加日志 | **建议** |
| L2 能训 | 30–60 h | 自己跑 LoRA/SFT、调 AMP、多卡 | 按需 |
| L3 能优化 | 数百 h | 写 kernel、做并行、量化 | 除非职业方向 |

**给你的建议**：花 15 小时到 L1，然后停。剩下的时间投到 Agent 的评测、工具设计、状态机上，ROI 高得多。

### 0.4 什么情况下“真的不用学”

诚实地说，有三种人可以先跳过：

1. 你的角色是**产品/方案**，只负责定义 Agent 行为和验收标准；
2. 你的团队有专门的**模型工程师**，你只消费他们的 HTTP 接口；
3. 你短期内只做**提示词 + 工具编排**，且不打算碰微调与本地推理。

但即使这三种，也建议把 §3（张量 shape）和 §7（训练循环）读一遍——因为**排障时所有人都会问你“这个报错是什么意思”**。

---

## 1. 学习目标：把“会 PyTorch”翻译成可检验的动作

不要用“我学完了教程”当目标，用下面这些动作当目标。

| 编号 | 动作 | 对应章节 | 检验方式 |
| --- | --- | --- | --- |
| G1 | 看到 `(B,T,d)` 能说出每个维度是什么 | §3 | 给 5 个 shape 让你标注 |
| G2 | 能手算一次 broadcasting 的结果 shape | §3 | 5 道题全对 |
| G3 | 能解释 `loss.backward()` 之后梯度存在哪 | §4 | 画出计算图 |
| G4 | 能写出 `logprob` 的 gather 三行 | §4、§11 | 不看文档写出来 |
| G5 | 能读懂一个 `nn.Module` 的参数量 | §5 | 手算 3 层 MLP |
| G6 | 能写一个带 mask 的 loss | §6 | 让 padding 不影响 loss |
| G7 | 能写 20 行训练循环并让它收敛 | §7 | loss 从 4.6 降到 0.1 |
| G8 | 能用 5 个断言定位 90% 的 bug | §10 | 故意造 5 个 bug 修好 |
| G9 | 能估算一个模型的显存 | §8 | 误差小于 20% |

**检验标准**：G1–G9 全部能做到，就算“够用”。做不到 G9 不影响你做 Agent，但会让你在选卡时被忽悠。

---

## 2. 环境安装：Windows + Notebook 一步到位

### 2.1 先做三个检查

在 PowerShell 里：

```powershell
python --version          # 建议 3.10 - 3.12
where python              # 确认只有一个，或记住你要用的那个
nvidia-smi                # 有 GPU 才需要；没有就跳过
```

**关于 CUDA**：你**不需要**单独安装 CUDA Toolkit。`pip install torch` 装的是自带 CUDA runtime 的 wheel。`nvidia-smi` 右上角显示的 `CUDA Version` 是驱动支持的最高版本，不是你装的版本。

### 2.2 方案 A：uv（最快，推荐）

```powershell
# 安装 uv（二选一）
winget install --id=astral-sh.uv -e
# 或者：python -m pip install uv

# 建一个 3.11 的虚拟环境（3.11 的 wheel 最全）
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# 装 PyTorch
# 有 NVIDIA 显卡：默认 PyPI 版本通常已带 CUDA
uv pip install torch
# 纯 CPU（体积小、够学语法）：
# uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# 装 notebook 三件套
uv pip install jupyterlab ipykernel
```

如果 PowerShell 禁止执行脚本：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2.3 方案 B：conda

```powershell
conda create -n pt python=3.11 -y
conda activate pt

# 有 GPU：去 pytorch.org 复制对应命令，例如
# conda install pytorch pytorch-cuda=12.4 -c pytorch -c nvidia
# 纯 CPU：
conda install pytorch cpuonly -c pytorch

conda install jupyterlab ipykernel -y
```

### 2.4 方案 C：venv + pip（最通用）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install jupyterlab ipykernel
```

**重要**：用 `python -m pip` 而不是裸 `pip`，避免装到另一个 Python 里。

### 2.5 把虚拟环境注册成 Jupyter 内核

```powershell
python -m ipykernel install --user --name pt --display-name "Python (pt)"
```

之后打开 JupyterLab，右上角选 `Python (pt)`。**选错内核是“明明装了 torch，notebook 里却 ImportError”的第一大原因。**

### 2.6 启动

```powershell
jupyter lab
```

浏览器会自动打开 `http://localhost:8888`。进入 `happy-llm-notes/pytorch-lab/`，打开 `01_tensor_autograd.ipynb`。

VS Code 用户也可以：装 `Python` + `Jupyter` 扩展，直接打开 `.ipynb`，右上角选内核，效果一样。

### 2.7 验证脚本

把这个存成 `env_check.py` 运行，或者直接在 notebook 第一格跑：

```python
import sys, platform
print("python :", sys.version.split()[0])
print("platform:", platform.platform())

import torch
print("torch  :", torch.__version__)
print("cuda   :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu    :", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    free, total = torch.cuda.mem_get_info()
    print(f"vram   : {free/2**30:.1f} / {total/2**30:.1f} GiB free")

x = torch.randn(2, 3)
print("matmul :", (x @ x.T).shape)
print("autograd:", torch.autograd.grad((x ** 2).sum(), x)[0].shape)
```

期望输出里有 `torch : 2.x.x`，`matmul : torch.Size([2, 2])`。CUDA 为 `False` 不影响学习。

### 2.8 安装的八个坑

| # | 现象 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | notebook 里 `ModuleNotFoundError: torch` | 内核不是当前 venv | 重跑 §2.5，选对内核 |
| 2 | `pip` 装完还是导入失败 | 装到了另一个 Python | 统一用 `python -m pip` |
| 3 | `torch.cuda.is_available()` 是 False | 装成了 CPU 版，或驱动太旧 | 看 `torch.__version__` 是否带 `+cu`；升级驱动 |
| 4 | 下载卡住/超时 | 直连 PyTorch 源慢 | CPU 版可加清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`；CUDA 版必须用官方源 |
| 5 | `numpy` 版本冲突 | torch 旧版不兼容 numpy 2.x | `python -m pip install "numpy<2"` |
| 6 | 路径带中文/空格导致奇怪报错 | 部分库对编码敏感 | 项目放纯英文路径 |
| 7 | `DataLoader(num_workers>0)` 在 Windows 卡死 | Windows 用 spawn 启动子进程 | 训练代码必须放在 `if __name__ == "__main__":` 下 |
| 8 | Jupyter 端口被占 | 上次没关 | `jupyter lab --port 8889` |

**不要装的东西**（学习阶段）：`torchvision`、`torchaudio`、`deepspeed`、`flash-attn`。它们会引入编译依赖，把环境搞坏。

---

## 3. 张量：所有 bug 的根源都在 shape

### 3.1 三件套：shape、dtype、device

一个张量有三个属性，**报错 90% 出在这三个上**。

```python
import torch

x = torch.randn(2, 3)          # shape=(2,3), dtype=float32, device=cpu
print(x.shape, x.dtype, x.device)
```

| 属性 | 常见值 | 什么时候出错 |
| --- | --- | --- |
| shape | `(B,T,d)`、`(B,T)` | 矩阵乘维度不匹配、广播失败 |
| dtype | `float32`、`float16`、`bfloat16`、`int64` | `float` 和 `long` 混用；half 与 float 相加 |
| device | `cpu`、`cuda:0` | 模型在 GPU、数据在 CPU |

**习惯**：每个函数进来先打印或断言一次这三个属性，比读报错快。

```python
def check(name, t):
    assert torch.isfinite(t).all(), f"{name} has nan/inf"
    print(f"{name:12s} shape={tuple(t.shape)} dtype={t.dtype} device={t.device}")
```

### 3.2 LLM 里 shape 的通用语义

| 符号 | 含义 | 典型值 |
| --- | --- | --- |
| $B$ | batch size | 1–64 |
| $T$ | 序列长度（token 数） | 128–8192 |
| $d$ | 隐藏维度 | 768–8192 |
| $V$ | 词表大小 | 32k–150k |
| $H$ | 注意力头数 | 8–64 |
| $d_h$ | 每头维度，$d_h=d/H$ | 64–128 |

看到 `(B,T,d)` 就知道是“每个位置一个向量”；看到 `(B,T,V)` 就知道是“每个位置对词表的打分（logits）”；看到 `(B,H,T,T)` 就知道是“每个头一张注意力矩阵”。

**这一条能解释一半的“这个 tensor 是干嘛的”问题。**

### 3.3 创建与变换

```python
torch.zeros(2, 3)
torch.ones(2, 3)
torch.arange(6).reshape(2, 3)
torch.randn(2, 3)              # 标准正态
torch.empty(2, 3)              # 未初始化，最快但内容是垃圾
torch.tensor([[1, 2], [3, 4]]) # 从 Python 列表
torch.tensor([1, 2], dtype=torch.long)
```

| 操作 | 作用 | 是否复制 |
| --- | --- | --- |
| `reshape` | 改形状，必要时复制 | 可能 |
| `view` | 改形状，要求内存连续 | 否 |
| `permute` | 换维度顺序，不复制 | 否（结果不连续） |
| `transpose` | 交换两维，不复制 | 否（结果不连续） |
| `contiguous` | 把内存排成连续 | 是 |
| `squeeze/unsqueeze` | 删/加长度为 1 的维 | 否 |

**坑**：`permute`/`transpose` 之后直接 `view` 会报 “view size is not compatible”。先 `.contiguous()` 再 `view`。

### 3.4 broadcasting：三条规则

1. 从**最右边**对齐维度；
2. 缺少的维度当作 1；
3. 每个维度要么相等，要么其中一个是 1，否则报错。

**手算 1**：`(2,3,4) + (4,)`

对齐后是 `(2,3,4)` 与 `(1,1,4)`，逐维兼容，结果 `(2,3,4)`。

**手算 2**：`(2,3,4) * (3,1)`

对齐后是 `(2,3,4)` 与 `(1,3,1)`，逐维兼容，结果 `(2,3,4)`。

**手算 3**：`(2,3,4) * (2,4)`

对齐后是 `(2,3,4)` 与 `(1,2,4)`，倒数第二维 `3` 与 `2` 不兼容，**报错**。

**手算 4**：`(8,1,6,1) + (7,1,5)`

对齐：`(8,1,6,1)` 与 `(1,7,1,5)` → `(8,7,6,5)`。

> **工程意义**：attention 里的 mask 就是靠广播加进去的。`scores (B,H,T,T)` 加 `mask (T,T)`，mask 自动扩展到每个 batch、每个头。

### 3.5 索引、掩码、gather

```python
x = torch.arange(12).reshape(3, 4)

x[0]              # 第 0 行
x[:, 1]           # 第 1 列
x[x > 5]          # 布尔索引，返回一维
x.masked_fill(x > 5, -1)   # 满足条件的位置填 -1
```

**`gather` 是 LLM 里最重要的索引操作**：从 `(B,T,V)` 的 logits 里，取出每个位置“真实 token”的那一列。

```python
logits = torch.randn(2, 3, 10)      # (B,T,V)
target = torch.tensor([[1, 2, 3], [4, 5, 6]])  # (B,T)

picked = logits.gather(-1, target.unsqueeze(-1))  # (B,T,1)
picked = picked.squeeze(-1)                       # (B,T)
```

**记忆法**：`gather(dim, index)` 的 `index` 形状必须和输出形状一致；`unsqueeze(-1)` 是为了让 `(B,T)` 变成 `(B,T,1)` 以匹配“取一列”。

### 3.6 dtype 的坑

| 操作 | 结果 | 注意 |
| --- | --- | --- |
| `int + float` | float | 隐式转换 |
| `float16 + float32` | float32 | 会升精度，变慢 |
| `long` 当索引 | 必须 `int64` | 用 `int32` 会报错 |
| `bool` 当 mask | 常用 | `masked_fill` 要 bool |

**交叉熵的 target 必须是 `long`**，这是新手最常见的报错之一。

### 3.7 张量部分练习

1. `(4,1,8)` 与 `(3,1)` 相加，结果 shape？
2. `(B,T,d)` 做 `transpose(1,2)` 后 shape？能否直接 `view(B,d,T)`？
3. 从 `(2,5,100)` 里按 `target (2,5)` 取值的代码？
4. `torch.arange(5)` 的 dtype 是什么？当索引要不要转？

**答案**：

1. `(4,3,8)`。
2. `(B,d,T)`；不能直接 `view`，要先 `.contiguous()`。
3. `logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)`。
4. `int64`；不用转，正好是索引类型。但 `torch.arange(5, dtype=torch.float32)` 就不能当索引。

---

## 4. autograd：一行 `backward()` 背后发生了什么

### 4.1 最小例子

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)      # tensor(4.)
```

**手算**：$y=x^2$，$\mathrm dy/\mathrm dx=2x=4$。代码对上了。

### 4.2 计算图

```
x (leaf, requires_grad=True)
  │  pow(2)
  ▼
y (non-leaf, grad_fn=PowBackward)
```

- **leaf**：用户创建的、`requires_grad=True` 的张量，梯度存在 `.grad`；
- **non-leaf**：运算结果，梯度**不保留**，除非 `retain_graph=True` 或 `y.retain_grad()`；
- `backward()` 从输出往回走，每个节点调用自己的 `grad_fn`。

### 4.3 链式法则手算 + 代码对照

设 $u=3x+1$，$f=u^2$，$x=1$。

$$
\frac{\mathrm df}{\mathrm dx}
=\frac{\mathrm df}{\mathrm du}\cdot\frac{\mathrm du}{\mathrm dx}
=2u\cdot3=2\times4\times3=24.
$$

```python
x = torch.tensor(1.0, requires_grad=True)
u = 3 * x + 1
f = u ** 2
f.backward()
print(x.grad)   # tensor(24.)
```

**这就是反向传播的全部**：局部导数相乘，沿图累加。模型里只是节点多了几百万个。

### 4.4 三个“关掉梯度”的东西，别混

| 写法 | 是否建图 | 是否算梯度 | 典型用途 |
| --- | --- | --- | --- |
| `with torch.no_grad():` | 否 | 否 | 推理、评测 |
| `with torch.inference_mode():` | 否（更彻底） | 否 | 纯推理，更快 |
| `t.detach()` | 切断这个张量 | 后续不回溯到它 | 构造 target、取数值 |
| `t.item()` | 转 Python 数 | 断开 | 打日志 |

**规则**：推理用 `inference_mode`，中途要拿数值用 `detach`，打日志用 `item`。

### 4.5 梯度累积与清零

```python
optimizer.zero_grad(set_to_none=True)   # 清空
loss.backward()                          # 累加梯度
optimizer.step()                         # 更新参数
```

**关键理解**：`backward()` 是**累加**，不是覆盖。所以：

- 忘了 `zero_grad` → 梯度越积越大 → loss 爆炸；
- 想做梯度累积（显存不够时）→ 故意不清零，累 $k$ 次再 `step`。

```python
for i, batch in enumerate(loader):
    loss = model(batch) / accum_steps    # 除以 k，保持尺度
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

**为什么要除以 $k$**：不除的话，等效学习率放大 $k$ 倍。

### 4.6 五个 autograd 坑

| # | 现象 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | `x.grad` 是 None | `x` 不是 leaf，或 `requires_grad=False` | 对 leaf 求导，或 `retain_grad()` |
| 2 | `RuntimeError: Trying to backward through the graph a second time` | 图已被释放 | `retain_graph=True`（谨慎）或重构 |
| 3 | 原地操作报错 | `x += 1` 破坏了反向所需的值 | 改成 `x = x + 1` |
| 4 | 梯度是 nan | lr 太大、除零、log(0) | 查 §10 |
| 5 | 显存越跑越大 | 张量被意外保留在图上 | `with no_grad` 包住评测 |

### 4.7 autograd 练习

1. $f=(2x-1)^3$，$x=1$，手算 $f'(1)$ 并用代码验证。
2. 为什么 `loss.item()` 安全，`loss` 直接存进列表不安全？
3. 梯度累积 4 步，loss 要不要除以 4？

**答案**：

1. $f'=3(2x-1)^2\cdot2=3\times1\times2=6$。
2. `item()` 取出 Python 浮点数，断开计算图；直接存 tensor 会让整个图（和显存）被引用，直到列表释放。
3. 要，否则等效学习率放大 4 倍。

---

## 5. `nn.Module`：参数住的地方

### 5.1 最小模块

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))
```

**三条规矩**：

1. 子模块必须在 `__init__` 里赋值成属性，才会被注册；
2. 不要在 `forward` 里 `nn.Linear(...)`——每次调用都会新建参数，优化器看不到；
3. 用 `super().__init__()`，否则注册失败。

### 5.2 参数量手算

`nn.Linear(d_in, d_out)` 的参数是 $d_{in}\times d_{out}+d_{out}$（权重 + 偏置）。

三层 MLP：$784\to128\to10$。

$$
(784\times128+128)+(128\times10+10)
=100{,}480+1{,}290
=101{,}770.
$$

```python
sum(p.numel() for p in model.parameters())
```

**为什么要会这个**：显存、学习率、LoRA 的 $r$ 全部依赖参数量。

### 5.3 `train()` 与 `eval()` 到底改了什么

只影响两类层：

| 层 | train 模式 | eval 模式 |
| --- | --- | --- |
| Dropout | 随机置零 | 不置零 |
| BatchNorm | 用 batch 统计量并更新 | 用滑动统计量 |

Transformer 用的是 LayerNorm/RMSNorm，**不受影响**，但 Dropout 受影响。所以评测前必须 `model.eval()`，否则结果每次都不一样。

### 5.4 保存与加载

```python
torch.save(model.state_dict(), "ckpt.pt")
model.load_state_dict(torch.load("ckpt.pt", map_location="cpu"))
```

- 存 `state_dict`（只有参数），**不要** `torch.save(model)`（ pickle 整个类，换代码就崩）；
- `map_location="cpu"` 避免“在 GPU 存的、在 CPU 加载”报错；
- `strict=False` 会静默忽略缺失的 key，**慎用**。

### 5.5 参数初始化

默认初始化对深层网络不一定好。LLM 常用：

```python
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
```

**注意**：加载预训练权重后**不要**再初始化，否则等于白训。

---

## 6. 数据：Dataset、DataLoader 与 mask

### 6.1 三件套

```python
from torch.utils.data import Dataset, DataLoader

class CharDataset(Dataset):
    def __init__(self, text, block_size):
        self.data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        x = self.data[i : i + self.block_size]
        y = self.data[i + 1 : i + self.block_size + 1]
        return x, y

loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
```

**语言模型的 $x$ 与 $y$ 只差一位**：`x` 是“看到的前缀”，`y` 是“下一个 token”。这是所有 CLM 训练的起点。

### 6.2 变长序列：padding 与 mask

一个 batch 里句子长度不同，必须补齐。补齐会带来两个问题：

1. padding 位置不该算 loss；
2. padding 位置不该被注意力看到。

```python
# 假设 pad_id = 0
input_ids = torch.tensor([[5, 6, 7, 0, 0],
                          [8, 9, 0, 0, 0]])
attention_mask = (input_ids != 0).long()
labels = input_ids.clone()
labels[labels == 0] = -100        # CrossEntropyLoss 默认忽略 -100
```

| 张量 | 作用 | 谁用 |
| --- | --- | --- |
| `input_ids` | token 编号 | embedding |
| `attention_mask` | 哪些位置是真实 token | attention |
| `labels` | 监督目标，pad 处为 -100 | loss |

**`-100` 不是魔法**：`nn.CrossEntropyLoss(ignore_index=-100)` 是默认值。你也可以设成别的，但要一致。

### 6.3 `collate_fn`：自己拼 batch

默认 collate 只能处理等长张量。变长要自己写：

```python
def collate_fn(batch):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    x_pad = torch.zeros(len(xs), max_len, dtype=torch.long)
    y_pad = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        x_pad[i, :len(x)] = x
        y_pad[i, :len(y)] = y
    return x_pad, y_pad
```

### 6.4 Windows 上的 `num_workers`

```python
if __name__ == "__main__":
    loader = DataLoader(..., num_workers=2)
```

**没有这个 guard，Windows 会无限创建子进程直到卡死。** 这是 Windows 学 PyTorch 最经典的坑。

### 6.5 数据部分练习

1. `block_size=8`，文本 100 个字符，`__len__` 是多少？
2. 为什么 `labels` 的 pad 位置要设成 -100 而不是 0？
3. `num_workers=4` 一定更快吗？

**答案**：

1. $100-8=92$。
2. 设成 0 会让模型学习“预测 pad”，污染 loss；-100 让 loss 直接跳过。
3. 不一定。数据在内存里、预处理很轻时，多进程反而有开销；I/O 重或预处理重才有收益。

---

## 7. 训练循环：20 行骨架与它的七个变体

### 7.1 标准骨架

```python
model.train()
for epoch in range(epochs):
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)                       # (B,T,V)
        loss = F.cross_entropy(
            logits.view(-1, vocab_size),
            y.view(-1),
            ignore_index=-100,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
```

**顺序不能乱**：`zero_grad → forward → loss → backward → clip → step`。

### 7.2 第一步永远是“过拟合一个小 batch”

在跑全量之前，拿 1–4 条样本，训练 200 步，看 loss 能不能降到接近 0。

- 降不下去 → 模型/loss/优化器有 bug；
- 降下去但验证集不降 → 过拟合，正常，去加数据/正则。

**这一步能省掉 80% 的无效训练。**

### 7.3 loss 曲线怎么读

| 现象 | 可能原因 | 先查 |
| --- | --- | --- |
| loss 不动 | lr 太小、梯度为 0、数据没标签 | 打印 grad norm |
| loss 变 nan | lr 太大、log(0)、除零 | 降 lr、加 eps |
| loss 震荡 | batch 太小、lr 太大 | 加 batch、warmup |
| train 降 val 升 | 过拟合 | 加数据、dropout、早停 |
| 一开始就很低 | 数据泄漏或标签错位 | 查 x/y 是否差一位 |

### 7.4 学习率：warmup + cosine

```python
from torch.optim.lr_scheduler import LambdaLR
import math

def lr_lambda(step):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = LambdaLR(optimizer, lr_lambda)
```

**为什么 warmup**：训练初期参数随机，梯度方向噪声大，大 lr 容易把模型推坏。先小后大再衰减是通用做法。

### 7.5 混合精度

```python
scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

with torch.autocast("cuda", dtype=torch.bfloat16):
    logits = model(x)
    loss = F.cross_entropy(...)

scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
```

| 精度 | 范围 | 需要 GradScaler | 建议 |
| --- | --- | --- | --- |
| fp32 | 大 | 否 | 调试基准 |
| fp16 | 小，易溢出 | 是 | 老卡 |
| bf16 | 大 | 否 | Ampere 及以上首选 |

**A100/4090/3090 优先 bf16**，省掉 scaler 的一堆坑。

### 7.6 checkpoint：存什么

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "step": step,
    "rng": torch.get_rng_state(),
}, "ckpt.pt")
```

只存 `model` 只能推理，不能续训。续训要优化器状态（Adam 的 $m,v$）。

### 7.7 训练循环的七个变体

| 需求 | 改哪里 |
| --- | --- |
| 梯度累积 | loss 除以 $k$，每 $k$ 步 step |
| 梯度裁剪 | `clip_grad_norm_` 在 step 前 |
| 多卡 | `DistributedDataParallel` 包模型 |
| 冻结部分参数 | `p.requires_grad = False` |
| 只训 LoRA | 只把 adapter 参数传给 optimizer |
| 评测 | `model.eval()` + `torch.inference_mode()` |
| 早停 | 监控 val loss， patience 步没降就停 |

---

## 8. 设备、显存与 OOM

### 8.1 设备管理

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
x = x.to(device)
```

**规则**：模型和数据必须在同一个 device。报错 `Expected all tensors to be on the same device` 就是这里。

### 8.2 显存四本账（复用第六章）

训练时显存大致是：

$$
M \approx \underbrace{2N}_{\text{权重}}
+\underbrace{2N}_{\text{梯度}}
+\underbrace{12N}_{\text{Adam 状态}}
+\underbrace{M_{\text{激活}}}_{\text{随 batch}\times\text{seq 增长}}.
$$

bf16 下，全参训练约 $16N$ 字节。7B 模型约 112 GB，单卡放不下，所以要 LoRA/ZeRO。

### 8.3 查显存的正确姿势

```python
print(torch.cuda.memory_allocated() / 2**30, "GiB allocated")
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak")
```

`nvidia-smi` 显示的是**进程占用**，包含缓存；`memory_allocated` 是**张量实际占用**。两个数不一样是正常的。

### 8.4 OOM 排查顺序

1. 降 `batch_size`（最有效）；
2. 降 `seq_len`；
3. 开梯度累积补回等效 batch；
4. 开 AMP；
5. 冻结部分层 / 用 LoRA；
6. `torch.cuda.empty_cache()`（只回收缓存，不解决泄漏）；
7. 检查有没有张量被意外保留在计算图上。

**`empty_cache()` 不是万能药**。如果每次 step 后显存都涨，那是泄漏，不是碎片。

### 8.5 显存练习

7B 模型，bf16，全参训练，Adam。权重、梯度、优化器状态各多少？

**答案**：

- 权重 $2N=14$ GB；
- 梯度 $2N=14$ GB；
- Adam $m,v$ 各 fp32，共 $8N=56$ GB，加上 fp32 主权重 $4N=28$ GB，共 84 GB；
- 合计约 112 GB，还没算激活。

---

## 9. 手写一次 attention：把第二章落到代码

### 9.1 十行版本

```python
import torch, math
import torch.nn.functional as F

def attention(q, k, v, mask=None):
    # q,k,v: (B, H, T, d_h)
    d_h = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_h)   # (B,H,T,T)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)                 # (B,H,T,T)
    return weights @ v                                  # (B,H,T,d_h)
```

### 9.2 形状追踪

| 步骤 | 形状 |
| --- | --- |
| 输入 `q,k,v` | `(B,H,T,d_h)` |
| `k.transpose(-2,-1)` | `(B,H,d_h,T)` |
| `q @ k^T` | `(B,H,T,T)` |
| 除以 $\sqrt{d_h}$ | 不变 |
| mask + softmax | `(B,H,T,T)` |
| `weights @ v` | `(B,H,T,d_h)` |

### 9.3 causal mask

```python
T = 5
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
print(mask)
```

```
tensor([[False,  True,  True,  True,  True],
        [False, False,  True,  True,  True],
        [False, False, False,  True,  True],
        [False, False, False, False,  True],
        [False, False, False, False, False]])
```

`True` 的位置被填 `-inf`，softmax 后变 0。**第 $t$ 个 token 只能看到 $\le t$ 的位置。**

### 9.4 和官方实现对照

```python
out1 = attention(q, k, v, mask)
out2 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print((out1 - out2).abs().max())   # 应接近 0
```

**能对上，说明你真的懂了。** 对不上，通常是 mask 方向或缩放位置错了。

### 9.5 多头：先拆再拼

```python
B, T, d = 2, 5, 32
H = 4
d_h = d // H

x = torch.randn(B, T, d)
qkv = nn.Linear(d, 3 * d)(x)                  # (B,T,3d)
q, k, v = qkv.chunk(3, dim=-1)                # 各 (B,T,d)

def split_heads(t):
    return t.view(B, T, H, d_h).transpose(1, 2)  # (B,H,T,d_h)

q, k, v = map(split_heads, (q, k, v))
out = attention(q, k, v, mask)                # (B,H,T,d_h)
out = out.transpose(1, 2).contiguous().view(B, T, d)
```

**注意 `contiguous()`**：`transpose` 后内存不连续，直接 `view` 会报错。

---

## 10. 调试手册：五个断言解决大部分问题

### 10.1 五个断言

```python
def sanity(name, t, shape=None, dtype=None, device=None):
    if shape is not None:
        assert tuple(t.shape) == tuple(shape), f"{name}: {tuple(t.shape)} != {shape}"
    if dtype is not None:
        assert t.dtype == dtype, f"{name}: {t.dtype} != {dtype}"
    if device is not None:
        assert t.device.type == device, f"{name}: {t.device} != {device}"
    assert torch.isfinite(t).all(), f"{name}: nan/inf"
```

在 `forward` 的关键位置插几行，比读 200 行 traceback 快。

### 10.2 常见报错速查

| 报错 | 原因 | 解决 |
| --- | --- | --- |
| `mat1 and mat2 shapes cannot be multiplied` | 最后一维不匹配 | 打印两边 shape |
| `Expected all tensors to be on the same device` | 模型/数据设备不同 | 统一 `.to(device)` |
| `expected scalar type Long but found Float` | 索引/标签 dtype 错 | `.long()` |
| `a leaf Variable that requires grad is being used in an in-place operation` | 对 leaf 原地改 | 改成非原地 |
| `Trying to backward through the graph a second time` | 图已释放 | 重构或 `retain_graph` |
| `CUDA out of memory` | 显存不够 | §8.4 |
| `view size is not compatible` | 张量不连续 | `.contiguous().view()` |
| `Target size must be the same as input size` | loss 的 shape 没摊平 | `.view(-1)` |
| `DataLoader worker exited unexpectedly` | Windows 多进程 | `__main__` guard 或 `num_workers=0` |
| loss 是 `nan` | lr 太大 / log(0) / 除零 | 降 lr、加 eps、查输入 |

### 10.3 三个高级工具

| 工具 | 用途 | 一行用法 |
| --- | --- | --- |
| `torch.autograd.gradcheck` | 验证自定义函数的梯度 | `gradcheck(f, (x.double(),))` |
| `register_forward_hook` | 看中间层输出 | `layer.register_forward_hook(fn)` |
| `torch.profiler` | 找性能瓶颈 | `with torch.profiler.profile(...)` |

**优先级**：先断言，再 hook，最后 profiler。多数 bug 不需要 profiler。

---

## 11. 和 Agent 工作的连接点

这一节回答“我到底哪里会用到”。

### 11.1 读 `transformers` 的输出

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

inputs = tok("你好", return_tensors="pt")
out = model(**inputs)
print(out.logits.shape)    # (1, T, V)
```

**会用到的字段**：`logits (B,T,V)`、`past_key_values`（KV cache）、`hidden_states`（可选）。

### 11.2 自己算 logprob（Agentic RL 的核心）

```python
def token_logprobs(logits, labels):
    # logits: (B,T,V), labels: (B,T)
    logp = torch.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return picked          # (B,T)
```

**为什么 Agent 会用到**：GRPO/PPO 的 importance ratio $\rho=\exp(\log\pi_\theta-\log\pi_{\text{old}})$ 就是两个 logprob 相减。第八章所有公式都建立在这三行上。

### 11.3 采样：temperature、top-k、top-p

```python
def sample(logits, temperature=1.0, top_p=0.9):
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative - sorted_probs > top_p      # 保留到累计超过 p 之前
    sorted_probs[mask] = 0.0
    probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)
```

**理解这三行，你就能解释**：为什么 `temperature=0` 时输出固定、为什么 top-p 比 top-k 更自适应、为什么“采样参数不一致”会让评测分数差很多（第七章）。

### 11.4 你不需要自己写 torch 的场景

| 场景 | 用什么 |
| --- | --- |
| 调用闭源模型 | SDK |
| 本地推理 | vLLM / llama.cpp / Ollama |
| 微调 | PEFT + TRL |
| RAG | 向量库 + embedding API |
| Agent 编排 | LangGraph / 自写状态机 |

**只有这些情况才需要自己写 torch**：

1. 自定义 loss（带 mask 的 SFT、蒸馏、DPO 的变体）；
2. 自定义 reward（Agentic RL）；
3. 手写 LoRA / 改模型结构；
4. 读框架源码排错。

### 11.5 一张对照表：Agent 工作 → 需要的 PyTorch 知识

| 你要做的事 | 需要的知识 | 本文对应 |
| --- | --- | --- |
| 判断模型能不能跑 | 参数量、显存公式 | §5.2、§8 |
| 解释微调没效果 | loss mask、dtype、lr | §6.2、§7.3 |
| 自己算 importance ratio | logprob、gather | §4.5、§11.2 |
| 调采样参数 | softmax、temperature、top-p | §11.3 |
| 读 transformers 源码 | shape、Module、forward | §3、§5 |
| 改 reward 函数 | 张量运算、mask | §3.5、§6.2 |
| 排查 OOM | 显存四本账 | §8.2 |

---

## 12. 20 小时计划

| 时段 | 内容 | 产出 |
| --- | --- | --- |
| 0–1 h | §2 装环境，跑通 `env_check.py` | notebook 能打开 |
| 1–4 h | §3 张量 + notebook 01 前半 | 5 道 shape 题全对 |
| 4–6 h | §4 autograd + notebook 01 后半 | 手算梯度与代码对上 |
| 6–9 h | §5 `nn.Module` + §6 数据 | 写出带 mask 的 Dataset |
| 9–13 h | §7 训练循环 + notebook 02 | 字符级模型 loss 降到 1 以下 |
| 13–15 h | §8 显存 + §10 调试 | 故意造 5 个 bug 并修好 |
| 15–18 h | §9 attention + notebook 03 | 与官方实现误差小于 1e-5 |
| 18–20 h | §11 连接点 | 自己算一次 logprob 与采样 |

**如果只有 5 小时**：§3.2（shape 语义）→ §4.2（计算图）→ §7.1（训练循环）→ §10.2（报错表）。这四块覆盖 80% 的日常阅读需求。

---

## 13. 练习（带答案）

**练习 1**：`x = torch.randn(4, 1, 8)`，`y = torch.randn(3, 8)`，`(x + y).shape`？

**答案**：`(4, 3, 8)`。`y` 对齐成 `(1, 3, 8)`。

**练习 2**：`nn.Linear(512, 2048, bias=False)` 有多少参数？

**答案**：$512\times2048=1{,}048{,}576$。

**练习 3**：写一行代码，把 `labels` 里的 `pad_id=0` 替换成 `-100`。

**答案**：`labels = labels.masked_fill(labels == 0, -100)`。

**练习 4**：`logits (2,6,1000)`，`target (2,6)`，求每个位置目标 token 的 logprob。

**答案**：

```python
logp = torch.log_softmax(logits, dim=-1)
picked = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)   # (2,6)
```

**练习 5**：为什么评测时必须 `model.eval()`？

**答案**：关掉 Dropout、让 BatchNorm 用滑动统计量，否则每次结果不同。

**练习 6**：训练 loss 一直不动，列出三个最可能的原因。

**答案**：lr 太小；梯度没回传（参数没注册/被 detach）；标签错位或全是 ignore_index。

**练习 7**：7B 模型做 LoRA（$r=16$，只训 q/v），显存大概多少？

**答案**：基座 bf16 约 14 GB + 少量 adapter 与优化器状态，推理/训练在 24 GB 卡上可行；具体取决于 batch 与 seq。

**练习 8**：`q (2,4,8,16)`，`k (2,4,8,16)`，`q @ k.transpose(-2,-1)` 的 shape？

**答案**：`(2,4,8,8)`。

**练习 9**：`torch.arange(6).view(2,3).t()` 之后能直接 `.view(6)` 吗？

**答案**：不能，`t()` 后不连续，要先 `.contiguous()`。

**练习 10**：梯度累积 8 步，学习率要不要改？

**答案**：不用改，但 loss 要除以 8，保持梯度尺度一致。

---

## 14. 速查表

| 需求 | 代码 |
| --- | --- |
| 建张量 | `torch.randn(B,T,d)` |
| 查属性 | `t.shape, t.dtype, t.device` |
| 换形状 | `t.reshape(...)`，不连续用 `t.contiguous().view(...)` |
| 换维序 | `t.transpose(1,2)` / `t.permute(0,2,1,3)` |
| 取目标 logprob | `log_softmax(logits,-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)` |
| 掩码 | `t.masked_fill(mask, value)` |
| 求梯度 | `loss.backward()`；清空 `opt.zero_grad(set_to_none=True)` |
| 关梯度 | `with torch.inference_mode():` |
| 冻结参数 | `p.requires_grad = False` |
| 裁剪梯度 | `clip_grad_norm_(model.parameters(), 1.0)` |
| 混合精度 | `with torch.autocast("cuda", dtype=torch.bfloat16):` |
| 存模型 | `torch.save(model.state_dict(), p)` |
| 读模型 | `model.load_state_dict(torch.load(p, map_location="cpu"))` |
| 查显存 | `torch.cuda.max_memory_allocated()/2**30` |
| 转 CPU 数值 | `t.detach().cpu().item()` |
| 固定随机 | `torch.manual_seed(0)` |

---

## 15. 十个常见误解

| # | 误解 | 正确说法 |
| --- | --- | --- |
| 1 | 学 PyTorch 就是学写模型 | 多数时候是读别人的模型、改一行 |
| 2 | 必须装 CUDA Toolkit | wheel 自带 runtime，装驱动即可 |
| 3 | `view` 和 `reshape` 一样 | `view` 要求连续，`reshape` 会自动复制 |
| 4 | `backward()` 会覆盖梯度 | 是累加，必须 `zero_grad` |
| 5 | `model.eval()` 会关梯度 | 不会，它只切 Dropout/BN |
| 6 | `empty_cache()` 能解决 OOM | 只回收缓存，泄漏要靠查引用 |
| 7 | bf16 一定要 GradScaler | 不需要，只有 fp16 需要 |
| 8 | 参数量大 = 显存大 | 还要看优化器状态和激活 |
| 9 | 训练 loss 低就是好 | 要看验证集和任务指标 |
| 10 | Agent 工作完全用不到 torch | 微调、logprob、排障都会碰到 |

---

## 16. 参考

1. PyTorch 官方教程：<https://pytorch.org/tutorials/>
2. PyTorch 安装选择器：<https://pytorch.org/get-started/locally/>
3. `torch.autograd` 文档：<https://pytorch.org/docs/stable/autograd.html>
4. `torch.nn.functional.scaled_dot_product_attention`：<https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>
5. Karpathy, *Neural Networks: Zero to Hero*：<https://karpathy.ai/zero-to-hero.html>
6. Hugging Face `transformers` 文档：<https://huggingface.co/docs/transformers>

---

## 17. 和本套笔记的衔接

| 你刚读完 | 下一步 |
| --- | --- |
| 本文 §9 attention | 回到 `第二章 补充资料：自注意力机制慢讲`，看数学推导 |
| 本文 §7 训练循环 | 读 `第五章 补充资料` 的 215M 手算与训练坑 |
| 本文 §6 mask | 读 `第六章 补充资料` 的 loss mask 与显存账 |
| 本文 §11.2 logprob | 读 `第八章 补充资料` 的 GRPO importance ratio |
| 本文 §8 显存 | 读 `第七章 补充资料` 的 TTFT/TPOT 与成本 |
