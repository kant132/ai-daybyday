# Base LLM 补充 04：部署，FastAPI、Docker 与 CI

> **对应章节**：ch14（FastAPI、云服务器、Docker Compose）、ch15（Git、Jenkins）
>
> **一句话**：把模型变成服务，难点不在“跑起来”，而在**并发、超时、内存、可观测性**。这一篇只讲四件事：请求怎么进、模型怎么放、镜像怎么瘦、发布怎么可回滚。前两件决定服务能不能用，后两件决定出事时能不能救。

---

## 0. 一个模型服务的最小生命周期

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

## 1. FastAPI：三个必踩的坑

### 1.1 坑一：`async def` 里跑同步推理

FastAPI 的 `async def` 跑在事件循环里。你在里面调一个 CPU/GPU 推理函数，**整个进程的其它请求全部排队**。

```python
# 错：阻塞事件循环
@app.post("/predict")
async def predict(req: Req):
    return model(req.text)          # 同步、几十毫秒到几秒

# 对一：改成普通 def，FastAPI 会自动丢线程池
@app.post("/predict")
def predict(req: Req):
    return model(req.text)

# 对二：显式线程池
from starlette.concurrency import run_in_threadpool

@app.post("/predict")
async def predict(req: Req):
    return await run_in_threadpool(model, req.text)
```

**为什么这很致命**：事件循环是单线程的。一个 2 秒的推理会把同一 worker 内所有请求卡 2 秒，并发直接退化为 1。

### 1.2 坑二：`except Exception` 吞掉 `HTTPException`

```python
# 错
try:
    ...
except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))
```

`HTTPException` 继承自 `Exception`。内层如果抛了 `HTTPException(400)`，外层会把它当普通异常再包成 500。用户看到的是 500，日志里也丢了原始状态码。

```python
# 对
from fastapi import HTTPException

try:
    ...
except HTTPException:
    raise
except Exception as e:
    logger.exception("predict failed")
    raise HTTPException(status_code=500, detail="internal error")
```

顺带：**不要把 `str(e)` 回传给客户端**。那会把路径、SQL、内部结构泄漏出去。

### 1.3 坑三：`on_event` 已弃用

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
    # 关闭时释放
    app.state.model = None

app = FastAPI(lifespan=lifespan)
```

`lifespan` 的好处是**关闭逻辑有地方写**。模型、连接池、后台任务都能在这里清。

### 1.4 完整的服务骨架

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
    model = load_model()          # 只在这里加载一次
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
        result = await run_in_threadpool(model, req.text)
    except HTTPException:
        raise
    except Exception:
        logger.exception("predict failed")
        raise HTTPException(status_code=500, detail="internal error")
    return result
```

**Pydantic 的三个作用**：请求校验、响应校验、自动生成 OpenAPI 文档。`min_length=1` 让空文本在进模型前就被拦成 422，不用自己写 if。

### 1.5 并发到底能到多少

设 worker 数 $W$、每 worker 线程数 $T$、单请求耗时 $L$（秒），理论吞吐：

$$QPS \approx \frac{W\cdot T}{L}.$$

**手算**：4 worker × 8 线程 ÷ 0.2 秒 = 160 QPS。但这是理想值，实际受 CPU 核数限制：**线程数超过核数，只是在抢 GIL 和 CPU**。

对 CPU 推理，经验值：

| 场景 | 配置 |
| --- | --- |
| 纯 CPU、模型小 | worker = 核数，线程 = 1–2 |
| 纯 CPU、模型大 | worker = 核数/2，开 MKL 线程 |
| GPU 推理 | worker = 1–2，靠批处理提吞吐 |
| IO 密集 | worker 少、线程多 |

**注意**：**每个 worker 都会独立加载一份模型。** 4 个 worker 就是 4 份权重。7B FP16 是 14 GB，4 份 56 GB，2 GB 的云主机直接 OOM。这才是“2 核 2G 跑 3 个 worker”必崩的原因——不是算不过来，是内存装不下。

### 1.6 流式输出：TTFT 与 TPOT

Agent 场景几乎都要流式。两个关键指标：

| 指标 | 含义 | 优化手段 |
| --- | --- | --- |
| TTFT | 首 token 延迟 | 缩短 prompt、前缀缓存、减少排队 |
| TPOT | 每 token 时间 | 量化、batch、更快的 kernel |

用 SSE 实现：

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

## 2. Docker：镜像为什么越做越大

### 2.1 层缓存的前提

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

### 2.2 必须有的 `.dockerignore`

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

### 2.3 镜像瘦身

| 手段 | 省多少 | 代价 |
| --- | --- | --- |
| `-slim` 基础镜像 | 500 MB+ | 需自己装编译工具 |
| 多阶段构建 | 编译依赖不进最终镜像 | 写起来复杂 |
| `--no-cache` | pip 缓存 | 无 |
| 合并 RUN | 减少层数 | 可读性下降 |
| 权重挂载而非打包 | 几 GB | 需要卷管理 |

**关键认知**：**容器化解决的是环境一致性，不解决权重分发。** 把 7B 权重打进镜像是最常见的反模式——镜像几个 GB，推拉极慢，而且每次换模型都要重建。

### 2.4 资源限制与健康检查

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

**`restart: always` 不等于可运维**。它只保证进程重启，不保证：

- 日志不撑爆磁盘（需要 `max-size`）；
- 服务真的就绪（需要 `healthcheck`）；
- 内存不拖垮主机（需要 `limits`）。

---

## 3. uv 与依赖源：一个会炸的细节

正文用阿里云镜像 + PyTorch CPU 源，写着“先阿里云、找不到再去 pytorch-cpu”。但 uv 默认的 `index-strategy` 是 `first-index`：**第一个源里有这个包，就不会去第二个源找。**

而阿里云镜像里**有** `torch==2.2.1`——不过是 CUDA 版本，带几个 GB 的 `nvidia-*` 依赖。结果：

1. 你以为装的是 CPU 版；
2. 实际拉了 CUDA wheel；
3. 镜像从几百 MB 变成 2 GB+；
4. 2 GB 内存的机器直接 OOM。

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

**验证方法**：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU 版应输出 `2.x.x+cpu` 且 `False`。如果看到 `+cu121`，说明装错了。

---

## 4. systemd：把进程交给系统管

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

**常用命令**：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ner
sudo systemctl status ner
journalctl -u ner -f
```

**关于 worker 数**：正文说“UvicornWorker 用 CPU 核数 + 1，Gunicorn 通用 2N + 1”。对**同步阻塞**的 Gunicorn worker 大致成立；对 Uvicorn（异步）worker，**worker 数应接近核数，甚至更少**，因为每个 worker 还要加载一份模型。照抄 2N+1 在 2 核机器上开 5 个进程，光模型就占满内存。

---

## 5. CI/CD：Jenkins 到底在做什么

### 5.1 一条最小流水线

```groovy
pipeline {
    agent any
    stages {
        stage('Checkout') {
            steps { checkout scm }
        }
        stage('Test') {
            steps {
                sh 'python -m pytest -q'
            }
        }
        stage('Build') {
            steps {
                sh 'docker build -t ner-api:$BUILD_NUMBER .'
                sh 'docker save ner-api:$BUILD_NUMBER | gzip > ner-api.tgz'
            }
        }
        stage('Deploy') {
            steps {
                sshagent(['ner-deploy-ssh']) {
                    sh '''
                      scp ner-api.tgz deploy@host:/tmp/
                      ssh deploy@host '
                        docker load < /tmp/ner-api.tgz &&
                        docker compose up -d'
                    '''
                }
            }
        }
    }
}
```

**关键在顺序**：测试 → 构建 → 部署。正文的写法是远端 `git pull && docker compose up --build`，等于**把构建放到了生产机**，Jenkins 只当 SSH 跳板。后果：

- 构建失败时，旧容器已经被停掉；
- 生产机需要编译环境；
- 无法回滚到上一个镜像。

**构建与运行必须分离。**

### 5.2 凭据与主机校验

```groovy
sshagent(['ner-deploy-ssh']) { ... }
```

私钥放 Jenkins 凭据，不要写进仓库。**不要用 `StrictHostKeyChecking=no`**——那等于关闭中间人防护。正确做法是提前写入 `known_hosts`：

```bash
ssh-keyscan -H host >> ~/.ssh/known_hosts
```

### 5.3 回滚

```bash
# 部署时打标签
docker tag ner-api:$BUILD_NUMBER ner-api:current
docker tag ner-api:$BUILD_NUMBER ner-api:previous   # 部署前执行

# 回滚
docker tag ner-api:previous ner-api:current
docker compose up -d
```

**没有回滚的 CD 不是 CD，是“一次性赌博”。**

### 5.4 Webhook 的代价

`/github-webhook/` 比轮询实时，但要求：

- Jenkins 端口对公网可达；
- 配 HTTPS 与鉴权；
- 配 secret token 防伪造。

如果 Jenkins 在内网，用轮询（`H/5 * * * *`）更省事，代价是最多 5 分钟延迟。

---

## 6. 上线检查表

| 类别 | 检查项 | 通过标准 |
| --- | --- | --- |
| 启动 | 权重只加载一次 | `lifespan` 里加载 |
| 就绪 | `/health` 检查模型 | 未加载返回 503 |
| 并发 | 同步推理不阻塞事件循环 | 用 `def` 或线程池 |
| 超时 | 服务端有超时 | 网关 + 应用双层 |
| 内存 | worker 数 × 模型大小 < 上限 | 留 30% 余量 |
| 日志 | 有轮转、有 request id | 单文件上限 |
| 镜像 | 有 `.dockerignore`、有锁文件 | 构建可复现 |
| 健康 | 有 `healthcheck` | 30s 间隔 |
| 发布 | 有版本标签、有回滚 | 一条命令回退 |
| 安全 | 非 root、无明文密钥 | 凭据管理 |

---

## 7. 勘误与补充

| 编号 | 位置 | 正文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| D1 | ch14-01 L341 | `@app.on_event("startup")` | 已弃用 | 用 `lifespan` |
| D2 | ch14-01 L354 | `except Exception` 包住全部 | 吞掉 `HTTPException`，400 变 500 | 先 `except HTTPException: raise` |
| D3 | ch14-01 L362 | `async def` 里同步推理 | 阻塞事件循环 | 改 `def` 或线程池 |
| D4 | ch14-01 L376 | 回传 `str(e)` | 信息泄漏 | 记日志，回通用错误 |
| D5 | ch14-01 L286 | 目录树含 `src/models/` | 仓库实际不存在 | 补文件或改文档 |
| D6 | ch14-01 checkpoints | 只有 `config.json` | 无 `best_model.pth`，启动必崩 | 提供权重或下载脚本 |
| D7 | ch14-02 L259 | 提示符显示 `(ner_deployment)` | `uv venv` 默认是 `.venv` | 改描述 |
| D8 | ch14-02 L174 | “先阿里云再 pytorch-cpu” | `first-index` 会命中 CUDA 版 | 用 `explicit = true` |
| D9 | ch14-02 L293 | worker 数按 2N+1 | 每 worker 一份模型，易 OOM | 按内存与核数取小 |
| D10 | ch14-02 systemd | 无 `Environment`、无 `MemoryMax` | 超时与内存不可控 | 补 §4 |
| D11 | ch14-02 全章 | 只有 HTTP:8000 | 与放行 443 矛盾 | 补 Nginx/HTTPS |
| D12 | ch14-03 L132 | `uv pip install .` 只复制 pyproject | 无包代码，构建失败 | 改 `-r` 或 `--no-install-project` |
| D13 | ch14-03 L134 | `COPY . .` 无 `.dockerignore` | 打包 `.venv`、权重 | 补 `.dockerignore` |
| D14 | ch14-03 L166 | `restart: always` 可替代 systemd | 缺日志轮转、健康检查 | 补 `healthcheck` 与日志上限 |
| D15 | ch14-03 Dockerfile | 未复制 `uv.lock` | 版本漂移 | 复制锁文件 |
| D16 | ch15-02 L33 | “2024 年后要求 JDK 17” | 时间点不准 | 2.463 起要求 17 |
| D17 | ch15-02 L388 | Jenkinsfile 无测试阶段 | 名为 CI 实为部署脚本 | 加 Test/Build |
| D18 | ch15-02 L427 | `StrictHostKeyChecking=no` | 中间人风险 | 预写 known_hosts |
| D19 | ch15-02 L435 | 远端 `sudo docker compose` | 非 root 无 NOPASSWD 会挂 | 配 sudoers 或改用 docker 组 |
| D20 | ch15-02 L200 | 改端口后 `daemon-reload` | 该文件不由 systemd 直接读 | 直接 `restart` |

---

## 8. 自测

**1. 为什么 `async def` 里跑同步推理会让并发退化为 1？**

事件循环是单线程，同步调用会占住线程，其它协程无法调度。

**2. `HTTPException` 为什么会被 `except Exception` 捕获？**

它继承自 `Exception`。必须先单独 `except HTTPException: raise`。

**3. 4 个 worker、每个加载 14 GB 模型，需要多少内存？**

至少 56 GB，还要加激活与运行时开销。2 GB 机器必然 OOM。

**4. Docker 层缓存为什么要求“依赖在前、代码在后”？**

代码改动频繁，若放在依赖之前，每次改代码都会让依赖层缓存失效。

**5. `copy pyproject.toml` 后直接 `uv pip install .` 为什么会失败？**

没有包代码与 `[build-system]`，构建不出可安装的包。

**6. 为什么权重不该打进镜像？**

镜像会变成几 GB，推拉慢；换模型要重建；且无法复用缓存。

**7. `restart: always` 为什么不够？**

它只管重启，不管日志、健康状态、内存上限。

**8. 为什么要把构建放在 CI 而不是生产机？**

构建失败时可保留旧版本、可回滚，且生产机不需要编译环境。

**9. `StrictHostKeyChecking=no` 的风险是什么？**

不校验主机指纹，攻击者可冒充目标主机窃取凭据或注入命令。

**10. TTFT 和 TPOT 分别优化什么？**

TTFT 优化首字延迟（prompt 长度、排队、前缀缓存）；TPOT 优化吞吐（量化、batch、kernel）。

---

## 9. 速查表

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
| 内存上限 | `deploy.resources.limits.memory` |
| 服务托管 | systemd 绝对路径 + `Restart` |
| 构建部署分离 | CI 构建镜像，生产只 `docker load` |

---

## 10. 参考

1. FastAPI 文档：<https://fastapi.tiangolo.com/>
2. Starlette 并发：<https://www.starlette.io/concurrency/>
3. uv 索引配置：<https://docs.astral.sh/uv/configuration/indexes/>
4. Docker 多阶段构建：<https://docs.docker.com/build/building/multi-stage/>
5. Jenkins Pipeline：<https://www.jenkins.io/doc/book/pipeline/>
6. systemd 服务：<https://www.freedesktop.org/software/systemd/man/systemd.service.html>
