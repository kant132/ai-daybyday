# 第 12 章：模型部署，FastAPI、云服务器与 Docker

> **对应 base-llm**：`docs/chapter14/01_fastapi.md`（444 行）、`02_uv_linux.md`（401 行）、`03_docker_deploy.md`（281 行）
>
> **对应 Happy-LLM**：无直接对应；服务化与并发部分可对照 `第七章 补充资料` §1（TTFT/TPOT/成本）
>
> **一句话**：把模型变成服务，难点不在“跑起来”，而在**并发、超时、内存、可观测性**。这一章只讲四件事：请求怎么进、模型怎么放、镜像怎么瘦、发布怎么可回滚。

---

## 1. 概念：一个模型服务的最小生命周期

```text
启动 → 加载权重（一次）→ 就绪探针 → 接流量 → 推理 → 返回/流式
                    ↑                              ↓
                    └──── 健康检查 / 指标 / 日志 ────┘
```

四个必须回答的问题：

| 问题 | 错误答案 | 正确答案 |
| --- | --- | --- |
| 权重何时加载 | 每个请求加载 | 启动时一次，放 `app.state` |
| 推理放哪 | `async def` 里直接调 | 线程池或独立进程 |
| 超时怎么设 | 不设，靠客户端 | 服务端 + 网关双层 |
| 怎么判断活着 | 端口能连 | 有 `/health` 且检查模型 |

---

## 2. 机制：FastAPI 的三个必踩坑

### 2.1 坑一：`async def` 里跑同步推理

FastAPI 的 `async def` 跑在事件循环里。你在里面调一个 CPU/GPU 推理函数，**整个进程的其它请求全部排队**。

```python
# 错：阻塞事件循环
@app.post("/predict")
async def predict(req: Req):
    return model(req.text)

# 对一：改成普通 def，FastAPI 自动丢线程池
@app.post("/predict")
def predict(req: Req):
    return model(req.text)

# 对二：显式线程池
from starlette.concurrency import run_in_threadpool

@app.post("/predict")
async def predict(req: Req):
    return await run_in_threadpool(model, req.text)
```

**为什么致命**：事件循环是单线程的。一个 2 秒的推理会把同一 worker 内所有请求卡 2 秒，并发直接退化为 1。

### 2.2 坑二：`except Exception` 吞掉 `HTTPException`

```python
# 错
try:
    ...
except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))
```

`HTTPException` 继承自 `Exception`。内层如果抛了 `HTTPException(400)`，外层会把它当普通异常再包成 500。

```python
# 对
try:
    ...
except HTTPException:
    raise
except Exception:
    logger.exception("predict failed")
    raise HTTPException(status_code=500, detail="internal error")
```

顺带：**不要把 `str(e)` 回传给客户端**，那会把路径、SQL、内部结构泄漏出去。

### 2.3 坑三：`on_event` 已弃用

```python
# 旧写法，0.93 起弃用
@app.on_event("startup")
async def load():
    app.state.model = load_model()
```

```python
# 新写法
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield
    app.state.model = None

app = FastAPI(lifespan=lifespan)
```

`lifespan` 的好处是**关闭逻辑有地方写**。模型、连接池、后台任务都能在这里清。

### 2.4 一个完整骨架

```python
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("ner")
model = None


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=512)


class PredictResponse(BaseModel):
    entities: list[dict]
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = load_model()
    logger.info("model loaded")
    yield
    model = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="model not ready")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    try:
        return await run_in_threadpool(model, req.text)
    except HTTPException:
        raise
    except Exception:
        logger.exception("predict failed")
        raise HTTPException(status_code=500, detail="internal error")
```

**Pydantic 的三个作用**：请求校验、响应校验、自动生成 OpenAPI 文档。`min_length=1` 让空文本在进模型前就被拦成 422。

### 2.5 并发到底能到多少

设 worker 数 $W$、每 worker 线程数 $T$、单请求耗时 $L$（秒）：

$$QPS\approx\frac{W\cdot T}{L}.$$

**手算**：4 worker × 8 线程 ÷ 0.2 秒 = 160 QPS。但这是理想值，实际受 CPU 核数限制：**线程数超过核数，只是在抢 GIL 和 CPU**。

| 场景 | 配置 |
| --- | --- |
| 纯 CPU、模型小 | worker = 核数，线程 = 1–2 |
| 纯 CPU、模型大 | worker = 核数/2，开 MKL 线程 |
| GPU 推理 | worker = 1–2，靠批处理提吞吐 |
| IO 密集 | worker 少、线程多 |

**注意**：**每个 worker 都会独立加载一份模型。** 4 个 worker 就是 4 份权重。7B FP16 是 14 GB，4 份 56 GB，2 GB 的云主机直接 OOM。这才是“2 核 2G 跑 3 个 worker”必崩的原因——不是算不过来，是内存装不下。

### 2.6 流式输出：TTFT 与 TPOT

| 指标 | 含义 | 优化手段 |
| --- | --- | --- |
| TTFT | 首 token 延迟 | 缩短 prompt、前缀缓存、减少排队 |
| TPOT | 每 token 时间 | 量化、batch、更快的 kernel |

```python
from fastapi.responses import StreamingResponse

@app.post("/stream")
async def stream(req: PredictRequest):
    async def gen():
        async for tok in model.astream(req.text):
            yield f"data: {tok}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

**流式的坑**：

1. 网关必须关缓冲，否则 token 攒够一个 buffer 才吐；
2. 客户端断开要能感知，否则 GPU 继续算；
3. 流式下无法用 `response_model` 做校验；
4. 错误发生在流开始后，HTTP 状态码已经发出去了，只能发一个错误事件。

---

## 3. 落地：云服务器、systemd 与 Docker

### 3.1 uv 与依赖源：一个会炸的细节

正文用阿里云镜像 + PyTorch CPU 源，写着“先阿里云、找不到再去 pytorch-cpu”。但 uv 默认的 `index-strategy` 是 `first-index`：**第一个源里有这个包，就不会去第二个源找。**

而阿里云镜像里**有** `torch==2.2.1`——不过是 CUDA 版本，带几个 GB 的 `nvidia-*` 依赖。结果你以为装的是 CPU 版，实际拉了 CUDA wheel，镜像从几百 MB 变成 2 GB+，2 GB 内存的机器直接 OOM。

正确写法是给 PyTorch 单独指定源：

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cpu" }
```

`explicit = true` 表示这个源只用于显式指定的包，不参与其它包的解析。

验证：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU 版应输出 `2.x.x+cpu` 且 `False`。如果看到 `+cu121`，说明装错了。

### 3.2 systemd：把进程交给系统管

```ini
[Unit]
Description=NER API
After=network.target

[Service]
Type=simple
User=app
WorkingDirectory=/opt/ner
Environment="UV_HTTP_TIMEOUT=300"
ExecStart=/opt/ner/.venv/bin/gunicorn \
  -w 2 -k uvicorn.workers.UvicornWorker \
  -b 127.0.0.1:8000 main:app
Restart=always
RestartSec=5
MemoryMax=4G

[Install]
WantedBy=multi-user.target
```

| 配置 | 为什么必须 |
| --- | --- |
| `ExecStart` 用绝对路径 | 系统环境没有你的 venv |
| `Restart=always` | 崩溃自动拉起 |
| `MemoryMax` | 防止 OOM 拖垮整机 |
| `Environment` | 固化超时等变量 |
| `User=app` | 不要用 root 跑服务 |

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ner
sudo systemctl status ner
journalctl -u ner -f
```

**关于 worker 数**：正文说“UvicornWorker 用 CPU 核数 + 1，Gunicorn 通用 2N + 1”。对**同步阻塞**的 Gunicorn worker 大致成立；对 Uvicorn（异步）worker，**worker 数应接近核数，甚至更少**，因为每个 worker 还要加载一份模型。照抄 2N+1 在 2 核机器上开 5 个进程，光模型就占满内存。

### 3.3 Docker：镜像为什么越做越大

Docker 的规则是：**某一层变了，它之后的所有层都失效。** 所以顺序必须是“变化慢的在前”：

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# 1. 只复制依赖声明，装依赖
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv pip install --system --no-cache .

# 2. 再复制代码
COPY . .

USER appuser
CMD ["gunicorn", "-w", "2", "-k", "uvicorn.workers.UvicornWorker", \
     "-b", "0.0.0.0:8000", "main:app"]
```

**正文的写法有一个硬伤**：只 `COPY pyproject.toml` 就执行 `uv pip install .`。这时项目目录里没有包代码，也没有 `[build-system]`，构建会失败或装成空包。正确做法二选一：

```dockerfile
# 方案 A：先只装依赖
RUN uv pip install --system -r pyproject.toml

# 方案 B：装项目但跳过自身
RUN uv sync --no-install-project
```

**另一个硬伤**：不复制 `uv.lock`。这样每次构建都重新解析版本，**不可复现**。锁文件必须进镜像。

### 3.4 必须有的 `.dockerignore`

```text
.venv/
__pycache__/
*.pyc
.git/
models/
data/
*.pt
*.bin
```

没有它，`COPY . .` 会把本地 `.venv`（几百 MB 到几 GB）、模型权重、缓存全打进去。更糟的是 `.venv` 可能覆盖容器内的 site-packages。

### 3.5 镜像瘦身

| 手段 | 省多少 | 代价 |
| --- | --- | --- |
| `-slim` 基础镜像 | 500 MB+ | 需自己装编译工具 |
| 多阶段构建 | 编译依赖不进最终镜像 | 写起来复杂 |
| `--no-cache` | pip 缓存 | 无 |
| 合并 RUN | 减少层数 | 可读性下降 |
| 权重挂载而非打包 | 几 GB | 需要卷管理 |

**关键认知**：**容器化解决的是环境一致性，不解决权重分发。** 把 7B 权重打进镜像是最常见的反模式——镜像几个 GB，推拉极慢，而且每次换模型都要重建。

### 3.6 资源限制与健康检查

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 8G
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 5s
      retries: 3
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
```

**`restart: always` 不等于可运维**。它只保证进程重启，不保证日志不撑爆磁盘、服务真的就绪、内存不拖垮主机。

---

## 4. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| FastAPI 语法、路由、Pydantic | base-llm ch14-01（本章 §2） |
| 云服务器、uv、systemd、Docker | base-llm ch14-02、03（本章 §3） |
| TTFT/TPOT、流式、成本 | `第七章 补充资料` §1 |
| Agent 服务编排与工具调用 | `第七章 补充资料` §3 |

---

## 5. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C12-1 | ch14-01 L341 | `@app.on_event("startup")` | 已弃用 | 用 `lifespan` |
| C12-2 | ch14-01 L354 | `except Exception` 包住全部 | 吞掉 `HTTPException`，400 变 500 | 先 `except HTTPException: raise` |
| C12-3 | ch14-01 L362 | `async def` 里同步推理 | 阻塞事件循环 | 改 `def` 或线程池 |
| C12-4 | ch14-01 L376 | 回传 `str(e)` | 信息泄漏 | 记日志，回通用错误 |
| C12-5 | ch14-01 L286 | 目录树含 `src/models/` | 仓库实际不存在 | 补文件或改文档 |
| C12-6 | ch14-01 checkpoints | 只有 `config.json` | 无 `best_model.pth`，启动必崩 | 提供权重或下载脚本 |
| C12-7 | ch14-02 L259 | 提示符显示 `(ner_deployment)` | `uv venv` 默认是 `.venv` | 改描述 |
| C12-8 | ch14-02 L174 | “先阿里云再 pytorch-cpu” | `first-index` 会命中 CUDA 版 | 用 `explicit = true` |
| C12-9 | ch14-02 L293 | worker 数按 2N+1 | 每 worker 一份模型，易 OOM | 按内存与核数取小 |
| C12-10 | ch14-02 systemd | 无 `Environment`、无 `MemoryMax` | 超时与内存不可控 | 补本章 §3.2 |
| C12-11 | ch14-02 全章 | 只有 HTTP:8000 | 与放行 443 矛盾 | 补 Nginx/HTTPS |
| C12-12 | ch14-03 L132 | `uv pip install .` 只复制 pyproject | 无包代码，构建失败 | 改 `-r` 或 `--no-install-project` |
| C12-13 | ch14-03 L134 | `COPY . .` 无 `.dockerignore` | 打包 `.venv`、权重 | 补 `.dockerignore` |
| C12-14 | ch14-03 L166 | `restart: always` 可替代 systemd | 缺日志轮转、健康检查 | 补 `healthcheck` 与日志上限 |
| C12-15 | ch14-03 Dockerfile | 未复制 `uv.lock` | 版本漂移 | 复制锁文件 |

---

## 6. 练习

**1. 为什么 `async def` 里跑同步推理会让并发退化为 1？**

事件循环是单线程，同步调用会占住线程，其它协程无法调度。

**2. `HTTPException` 为什么会被 `except Exception` 捕获？**

它继承自 `Exception`。必须先单独 `except HTTPException: raise`。

**3. 4 个 worker、每个加载 14 GB 模型，需要多少内存？**

至少 56 GB，还要加激活与运行时开销。

**4. Docker 层缓存为什么要求“依赖在前、代码在后”？**

代码改动频繁，若放在依赖之前，每次改代码都会让依赖层缓存失效。

**5. `COPY pyproject.toml` 后直接 `uv pip install .` 为什么会失败？**

没有包代码与 `[build-system]`，构建不出可安装的包。

**6. 为什么权重不该打进镜像？**

镜像会变成几 GB，推拉慢；换模型要重建；且无法复用缓存。

**7. `restart: always` 为什么不够？**

它只管重启，不管日志、健康状态、内存上限。

**8. TTFT 和 TPOT 分别优化什么？**

TTFT 优化首字延迟；TPOT 优化吞吐。

---

## 7. 四视角补遗：数学、工程、代码、历史

> 部署的“数学”只有排队论那几条，但它决定了你该开几个 worker、要不要限流。

### 7.1 数学：三个式子

**吞吐**：

$$QPS\approx\frac{W\cdot T}{L},$$

$W$ 是 worker 数、$T$ 是每 worker 并发、$L$ 是单请求耗时（秒）。

**手算**：2 worker × 4 并发 ÷ 0.2 秒 = 40 QPS。若单请求 2 秒，只有 4 QPS——**这就是同步推理为什么必须先解决阻塞**。

**Little 定律**：

$$L_{\text{system}}=\lambda\cdot W_{\text{time}},$$

系统内请求数 = 到达率 × 平均停留时间。想扛 100 QPS、每请求 200 ms，系统内必须能同时容纳 20 个。

**排队延迟**：利用率 $\rho=\lambda/(c\mu)$ 接近 1 时，等待时间按 $1/(1-\rho)$ 爆炸。**70% 利用率是常见的安全线**，不是 100%。

### 7.2 工程：内存比算力先崩

| 配置 | 模型内存 | 风险 |
| --- | --- | --- |
| 1 worker、1 份模型 | 14 GB（7B fp16） | 安全 |
| 4 worker、4 份模型 | 56 GB | 2G 主机必崩 |
| GPU + 动态批处理 | 1 份 + KV cache | 批太大 OOM |

**结论**：worker 数不是越多越好。**先算内存，再算核数。**

### 7.3 代码：三个必写

```python
@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield
    app.state.model = None
```

```python
@app.post("/predict")
def predict(req: Req):          # 普通 def → 线程池
    return model(req.text)
```

```python
return StreamingResponse(gen(), media_type="text/event-stream")
```

**三个对应坑**：`async def` 里同步调用阻塞事件循环；`except Exception` 吞掉 `HTTPException`；`on_event` 已弃用。

### 7.4 历史：从 CGI 到容器

| 年份 | 技术 | 解决什么 |
| --- | --- | --- |
| 1993 | CGI | 动态网页 |
| 2003 | WSGI | Python Web 标准接口 |
| 2013 | Docker | 环境一致性 |
| 2014 | Kubernetes | 编排与弹性 |
| 2016 | ASGI | 异步与 WebSocket |
| 2019 | FastAPI | 类型 + 自动文档 |
| 2024 | uv | 依赖解析与安装提速 |

**读法**：每一层都在解决上一层的“部署耦合”。但**容器解决环境，不解决权重分发**——模型该挂载就挂载。

---

## 8. 速查表

| 需求 | 做法 |
| --- | --- |
| 只加载一次 | `lifespan` + `app.state` |
| 不阻塞事件循环 | `def` 或 `run_in_threadpool` |
| 保留 4xx | `except HTTPException: raise` |
| 请求校验 | Pydantic `Field(min_length=1)` |
| 就绪探针 | `/health` 检查模型非空 |
| 流式 | `StreamingResponse` + `text/event-stream` |
| 依赖层缓存 | 先复制 `pyproject.toml` + `uv.lock` |
| 只装依赖 | `uv pip install -r pyproject.toml` |
| 自定义索引 | `[[tool.uv.index]]` + `explicit = true` |
| 日志上限 | `max-size: 10m`、`max-file: 3` |
| 服务托管 | systemd 绝对路径 + `Restart` |

---

## 9. 参考

1. FastAPI 文档：<https://fastapi.tiangolo.com/>
2. Starlette 并发：<https://www.starlette.io/concurrency/>
3. uv 索引配置：<https://docs.astral.sh/uv/configuration/indexes/>
4. Docker 多阶段构建：<https://docs.docker.com/build/building/multi-stage/>
5. systemd 服务：<https://www.freedesktop.org/software/systemd/man/systemd.service.html>
