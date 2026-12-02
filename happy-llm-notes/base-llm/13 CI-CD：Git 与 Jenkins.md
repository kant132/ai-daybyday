# 第 13 章：CI/CD，Git 与 Jenkins

> **对应 base-llm**：`docs/chapter15/01_Git.md`（1050 行）、`02_Jenkins.md`（556 行）
>
> **对应 Happy-LLM**：无直接对应；这是纯工程章节
>
> **一句话**：CI/CD 的目标不是“自动部署”，而是**让每次发布可重复、可验证、可回滚**。Git 管代码版本，Jenkins 管流水线；真正决定成败的是“构建与运行分离”和“回滚能不能一条命令完成”。

---

## 1. 概念：DevOps 与 CI/CD

| 缩写 | 含义 | 解决的问题 |
| --- | --- | --- |
| CI | 持续集成 | 每次提交都自动测试、构建 |
| CD | 持续交付/部署 | 构建产物可随时发布 |
| DevOps | 开发与运维一体 | 缩短反馈环、减少手工 |

```text
提交 → 拉取 → 安装依赖 → 测试 → 构建镜像 → 推送 → 部署 → 健康检查
  ↑                                                          ↓
  └──────────────── 失败则停止并告警 ────────────────────────┘
```

**四个必须自动化的事**：测试、构建、部署、回滚。只做“部署自动化”不叫 CI/CD，那叫“自动出事”。

---

## 2. 机制：Git 的最小工作流

### 2.1 三个区

```text
工作区 --git add--> 暂存区 --git commit--> 本地仓库 --git push--> 远端
```

| 命令 | 作用 |
| --- | --- |
| `git status` | 看当前状态 |
| `git diff` | 看未暂存改动 |
| `git add -A` | 全部加入暂存 |
| `git commit -m "..."` | 提交 |
| `git push origin main` | 推送 |
| `git log --oneline` | 看历史 |
| `git revert <sha>` | 生成一个反向提交 |

### 2.2 分支与合并

| 策略 | 做法 | 适合 |
| --- | --- | --- |
| 主干开发 | 直接提交 main | 小团队、强测试 |
| 功能分支 | `feature/x` 合并回 main | 大多数团队 |
| Git Flow | develop/release/hotfix | 发布周期长 |

**最小纪律**：main 永远可部署；功能在分支上开发；合并前跑测试。

### 2.3 冲突处理

```bash
git pull --rebase origin main
# 解决冲突后
git add <file>
git rebase --continue
```

**不要**在冲突未解决时 `git push --force` 到共享分支——会覆盖别人的提交。

### 2.4 一个容易忽略的点：提交信息

英文、动词开头、说清“为什么”：

```text
add retry to model download
fix NaN when all tokens are padded
```

提交信息是给未来的自己和 CI 日志看的，不是给编译器看的。

---

## 3. 机制：Jenkins 流水线

### 3.1 一条最小流水线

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

### 3.2 凭据与主机校验

```groovy
sshagent(['ner-deploy-ssh']) { ... }
```

私钥放 Jenkins 凭据，不要写进仓库。**不要用 `StrictHostKeyChecking=no`**——那等于关闭中间人防护。正确做法是提前写入 `known_hosts`：

```bash
ssh-keyscan -H host >> ~/.ssh/known_hosts
```

### 3.3 回滚

```bash
# 部署时打标签
docker tag ner-api:$BUILD_NUMBER ner-api:current
docker tag ner-api:$BUILD_NUMBER ner-api:previous   # 部署前执行

# 回滚
docker tag ner-api:previous ner-api:current
docker compose up -d
```

**没有回滚的 CD 不是 CD，是“一次性赌博”。**

### 3.4 Webhook 的代价

`/github-webhook/` 比轮询实时，但要求：

- Jenkins 端口对公网可达；
- 配 HTTPS 与鉴权；
- 配 secret token 防伪造。

如果 Jenkins 在内网，用轮询（`H/5 * * * *`）更省事，代价是最多 5 分钟延迟。

### 3.5 安装与 JDK

| 项 | 说明 |
| --- | --- |
| JDK | Jenkins 2.463 起要求 JDK 17 |
| 插件 | Git、Pipeline、SSH Agent、Docker Pipeline |
| 首次密码 | `/var/lib/jenkins/secrets/initialAdminPassword` |
| 端口 | 默认 8080，建议反代到 443 |

**不要**把 Jenkins 直接暴露在公网 8080；至少加反向代理、HTTPS 和登录鉴权。

---

## 4. 落地：一条可用的发布流程

### 4.1 目录约定

```text
repo/
  app/            # 服务代码
  tests/          # 测试
  Dockerfile
  docker-compose.yml
  Jenkinsfile
  pyproject.toml
  uv.lock
```

### 4.2 上线检查表

| 类别 | 检查项 | 通过标准 |
| --- | --- | --- |
| 测试 | 合并前跑单测 | 全绿 |
| 构建 | CI 构建镜像 | 产物带版本号 |
| 依赖 | 锁文件进构建 | 可复现 |
| 部署 | 只拉镜像不编译 | 生产机无编译环境 |
| 健康 | 部署后探活 | `/health` 返回 200 |
| 回滚 | 保留上一版镜像 | 一条命令回退 |
| 日志 | 有轮转 | 单文件上限 |
| 安全 | 凭据集中管理 | 仓库无明文密钥 |

### 4.3 与第 12 章的衔接

第 12 章讲“服务怎么跑”，本章讲“服务怎么发”。两者合起来才是一条完整链路：

```text
代码 → CI 测试 → 构建镜像 → 推送 → 生产拉取 → 启动 → 健康检查 → 回滚
```

缺少任何一环，都会在某个凌晨变成事故。

---

## 5. 与 Happy-LLM 的分工

| 内容 | 看哪边 |
| --- | --- |
| Git 命令、分支、冲突 | base-llm ch15-01（本章 §2） |
| Jenkins 安装、流水线、凭据 | base-llm ch15-02（本章 §3） |
| 服务本身怎么写 | 本目录第 12 章 |
| 监控与成本 | `第七章 补充资料` §1 |

---

## 6. 勘误与补充

| 编号 | 位置 | 原文说法/做法 | 问题 | 修正 |
| --- | --- | --- | --- | --- |
| C13-1 | ch15-02 L33 | “2024 年后要求 JDK 17” | 时间点不准 | 2.463 起要求 17 |
| C13-2 | ch15-02 L388 | Jenkinsfile 无测试阶段 | 名为 CI 实为部署脚本 | 加 Test/Build |
| C13-3 | ch15-02 L427 | `StrictHostKeyChecking=no` | 中间人风险 | 预写 known_hosts |
| C13-4 | ch15-02 L435 | 远端 `sudo docker compose` | 非 root 无 NOPASSWD 会挂 | 配 sudoers 或改用 docker 组 |
| C13-5 | ch15-02 L200 | 改端口后 `daemon-reload` | 该文件不由 systemd 直接读 | 直接 `restart` |
| C13-6 | ch15-02 全章 | 远端 `git pull && up --build` | 构建在生产机，无法回滚 | 构建与运行分离 |
| C13-7 | ch15-01 全章 | Git 内容偏长 | 与 CI/CD 主题比例失衡 | 只保留常用命令，其余查文档 |

---

## 7. 练习

**1. CI 和 CD 的区别？**

CI 是每次提交自动测试与构建；CD 是让构建产物可随时发布/自动发布。

**2. 为什么构建要放在 CI 而不是生产机？**

构建失败时可保留旧版本、可回滚；生产机不需要编译环境。

**3. 为什么不能用 `StrictHostKeyChecking=no`？**

不校验主机指纹，攻击者可冒充目标主机窃取凭据或注入命令。

**4. 没有回滚的 CD 有什么问题？**

一次失败就可能长期不可用；回滚是发布的必要组成部分。

**5. `git pull --rebase` 的作用？**

把本地提交接到远端最新提交之后，保持线性历史。

**6. 为什么锁文件要进构建？**

保证每次构建解析出相同依赖版本，避免“昨天能跑今天不能跑”。

**7. Webhook 和轮询怎么选？**

公网可达、能配 HTTPS 与鉴权 → Webhook；内网 → 轮询，接受延迟。

**8. 部署后第一件事做什么？**

健康检查；确认 `/health` 返回 200 且模型已加载。

---

## 8. 四视角补遗：数学、工程、代码、历史

> CI/CD 的“数学”是概率：发布次数越多，至少挂一次的概率越接近 1。工程的全部意义是把每次失败变得**便宜且可回滚**。

### 8.1 数学：三组数

**至少失败一次的概率**：单次失败率 $p$、发布 $n$ 次，

$$P_{\text{至少挂一次}}=1-(1-p)^n.$$

$p=2\%$、每月发 20 次，约 **33%** 的月份会出一次事故。**降低 $p$ 和降低 $n$ 都有效**，但更有效的是缩短恢复时间。

**DORA 四指标**：

| 指标 | 含义 | 好的方向 |
| --- | --- | --- |
| 部署频率 | 多久发一次 | 高 |
| 变更前置时间 | 提交到上线 | 低 |
| 变更失败率 | 发布导致故障的比例 | 低 |
| 恢复时长 MTTR | 故障到恢复 | 低 |

**MTTR 的组成**：发现 + 定位 + 修复 + 验证。**回滚把“修复”换成“切换”，通常能从小时级降到分钟级。**

### 8.2 工程：发布是一条可逆的链

| 环节 | 不可逆的做法 | 可逆的做法 |
| --- | --- | --- |
| 构建 | 在生产机编译 | CI 出镜像 |
| 部署 | 覆盖旧容器 | 新旧并存，切流量 |
| 数据 | 直接改表 | 双写/迁移脚本 |
| 回滚 | 重新 git pull | 切回上一个镜像 tag |

**最小可用原则**：任何一步失败，都能用一条命令回到上一版。

### 8.3 代码：三段就够

```groovy
stage('Test')  { steps { sh 'python -m pytest -q' } }
stage('Build') { steps { sh 'docker build -t api:$BUILD_NUMBER .' } }
stage('Deploy'){ steps { sh './deploy.sh $BUILD_NUMBER' } }
```

```bash
# deploy.sh 的核心：先打 tag，再切
docker tag api:$1 api:previous 2>/dev/null || true
docker tag api:$1 api:current
docker compose up -d
```

```bash
ssh-keyscan -H host >> ~/.ssh/known_hosts   # 不要 StrictHostKeyChecking=no
```

### 8.4 历史：从版本控制到流水线

| 年份 | 技术 | 变化 |
| --- | --- | --- |
| 1990 | CVS | 集中式版本控制 |
| 2000 | Subversion | 原子提交 |
| 2005 | Git | 分布式、分支便宜 |
| 2005 | Hudson | 持续集成服务器 |
| 2011 | Jenkins | Hudson 分支，插件生态 |
| 2019 | GitHub Actions | 流水线即配置 |
| 2021– | GitOps | 集群状态以 Git 为准 |

**读法**：工具一直在换，**“小步提交 + 自动验证 + 可回滚”这三条从 2005 年到现在没变**。

---

## 9. 速查表

| 需求 | 做法 |
| --- | --- |
| 看状态 | `git status` |
| 提交 | `git add -A && git commit -m "..."` |
| 同步 | `git pull --rebase origin main` |
| 回滚提交 | `git revert <sha>` |
| 流水线顺序 | Test → Build → Deploy |
| 凭据 | Jenkins Credentials + `sshagent` |
| 主机校验 | `ssh-keyscan` 写 `known_hosts` |
| 回滚镜像 | `docker tag previous current` |
| 健康检查 | 部署后探 `/health` |

---

## 10. 参考

1. Pro Git：<https://git-scm.com/book/zh/v2>
2. Jenkins Pipeline：<https://www.jenkins.io/doc/book/pipeline/>
3. Docker 多阶段构建：<https://docs.docker.com/build/building/multi-stage/>
4. OpenSSH 安全：<https://www.ssh.com/academy/ssh/known-hosts>
