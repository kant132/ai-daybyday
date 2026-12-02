# pytorch-lab：三个能跑的小实验

配套文档：[`PyTorch 代码学习：从张量到能改训练脚本（Agent 工程师版）`](../PyTorch%20代码学习：从张量到能改训练脚本（Agent%20工程师版）.md)

| 文件 | 对应章节 | 内容 | CPU 运行时间 |
| --- | --- | --- | --- |
| `01_tensor_autograd.ipynb` | §3、§4 | shape / dtype / device、broadcasting、gather、autograd、梯度累加 | < 5 秒 |
| `02_nn_module_train_loop.ipynb` | §5、§6、§7 | Dataset、DataLoader、`nn.Module`、过拟合单 batch、完整训练循环、保存加载 | < 5 秒 |
| `03_attention.ipynb` | §9 | 手写 scaled dot-product attention、causal mask、多头、与官方实现对拍 | < 5 秒 |
| `env_check.py` | §2 | 环境自检：Python、torch、CUDA、显存、autograd | < 5 秒 |

三个 notebook 都**不需要联网、不需要 GPU、不需要下载模型**。目的是让你把 shape 和训练循环跑熟，而不是复现论文。

---

## 一、安装（Windows）

### 方案 A：uv（最快）

```powershell
winget install --id=astral-sh.uv -e

cd "D:\ai-daybyday\happy-llm-notes\pytorch-lab"
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install jupyterlab ipykernel

python -m ipykernel install --user --name pt --display-name "Python (pt)"
jupyter lab
```

> 有 NVIDIA 显卡、想跑 GPU 版：把第二条换成 `uv pip install torch`（默认 PyPI 版本自带 CUDA）。

### 方案 B：conda

```powershell
conda create -n pt python=3.11 -y
conda activate pt
conda install pytorch cpuonly -c pytorch
conda install jupyterlab ipykernel -y
python -m ipykernel install --user --name pt --display-name "Python (pt)"
jupyter lab
```

### 方案 C：venv + pip

```powershell
cd "D:\ai-daybyday\happy-llm-notes\pytorch-lab"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch jupyterlab ipykernel
python -m ipykernel install --user --name pt --display-name "Python (pt)"
jupyter lab
```

### 装完先自检

```powershell
python env_check.py
```

期望看到：

```text
torch  : 2.x.x
cuda   : False        # 没有 GPU 就是 False，不影响
matmul : torch.Size([2, 2])
```

---

## 二、怎么打开

### JupyterLab

```powershell
jupyter lab
```

浏览器打开后，进入本目录，双击 `.ipynb`。右上角内核选 **Python (pt)**。

### VS Code

1. 装扩展 `Python` 和 `Jupyter`；
2. 打开 `.ipynb`；
3. 右上角 `Select Kernel` → 选你刚建的 `.venv` 或 `pt` 环境。

### 命令行执行（验证用）

```powershell
jupyter nbconvert --to notebook --execute 01_tensor_autograd.ipynb --output _out.ipynb
```

三个都跑一遍，能全部执行完就说明环境没问题。

---

## 三、每个 notebook 该看什么

### `01_tensor_autograd.ipynb`

重点不是“跑通”，而是**改数字再跑**：

- 把 §3 的 `(2,3,4)` 改成 `(2,1,4)`，预测结果 shape；
- 把 `target` 改一个值，看 `gather` 的结果跟着变；
- 把 `x = 2.0` 改成 `x = -3.0`，验证梯度是 $2x=-6$；
- 删掉一次 `x.grad = None`，看梯度是不是翻倍。

### `02_nn_module_train_loop.ipynb`

按顺序做三件事：

1. **先过拟合 8 条样本**，loss 必须降到 0.1 以下。降不下去就别往下走；
2. 再跑全量，看 8 个 epoch 的 loss 曲线；
3. 最后生成一段文本，确认模型学到的是“分支。深度学习”这种模式。

故意破坏它，观察现象：

| 操作 | 预期现象 |
| --- | --- |
| 删 `opt.zero_grad()` | loss 先降后炸 |
| 删 `loss.backward()` | loss 完全不动 |
| lr 改成 1.0 | loss 变 nan 或震荡 |
| 把 `y` 改成 `x` 的第一列 | loss 降不下去（标签错位） |

### `03_attention.ipynb`

核心是**对拍**：你的实现与 `F.scaled_dot_product_attention` 的最大误差要小于 `1e-6`。

对不上时按顺序查：

1. 有没有除以 `sqrt(d_h)`；
2. mask 是不是 `triu(diagonal=1)`；
3. softmax 的 `dim` 是不是 `-1`；
4. `k` 有没有转置。

---

## 四、常见问题

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| `ModuleNotFoundError: torch` | 内核不是当前环境 | 重跑 `ipykernel install`，在右上角换内核 |
| `jupyter` 不是内部命令 | 没激活环境 | 先 `Activate.ps1`，或用 `python -m jupyter lab` |
| notebook 里 `cuda: False` | 装的是 CPU 版 | 学习够用；要 GPU 就卸了重装 CUDA 版 |
| 02 跑得很慢 | `num_workers` 或数据太大 | 本实验默认 `num_workers=0`，CPU 上几秒就该跑完；超过一分钟多半是环境问题 |
| 生成的是乱码 | 训练不够 / lr 太小 | 多跑几个 epoch，或把 lr 调到 `3e-3` |
| Windows 多进程报错 | 没加 `__main__` guard | 本目录的 notebook 不受影响；写成 `.py` 时要注意 |

---

## 五、学完之后

回到主文档 §11，把这三件事各做一遍：

1. 用 `transformers` 加载一个 0.5B 模型，打印 `logits.shape`；
2. 用 `log_softmax + gather` 算一条样本的 token logprob；
3. 手写一次 top-p 采样，和 `model.generate` 的结果对比分布。

做到这三步，PyTorch 对你就不再是黑盒了。
