# messageinfra · 个人信息雷达

`messageinfra` 是一个自托管的**个人信息雷达**：自动从约 14 个信息源采集内容 → 经过多阶段 LLM 流水线（过滤 / 分类 / 分析 / 整合 / 个性化）→ 生成**个性化中文简报**。

它内置定时调度器、Web 仪表盘、命令行工具（CLI）和 MCP server，既能作为常驻服务运行，也能作为 Python 库嵌入到你自己的 agent 里。流水线由 [arcana](https://pypi.org/project/arcana-agent/)（`arcana-agent>=1.0.0`）驱动。

> 重要：流水线依赖 LLM provider。**不配置 `MESSAGEINFRA_API_KEY`（或对应的 provider key），流水线无法工作**——抓取仍可进行，但过滤 / 分析 / 简报阶段会被跳过或回退到占位结果。

---

## 1. 项目简介

- **多源采集**：约 14 个源适配器 + 9 个主题的精选 RSS 源，零配置按主题拉取。
- **多阶段 LLM 流水线**：本地预过滤 → 过滤 → （分类 ∥ 摘要+可信度 ∥ 整合，三路并行）→ 个性化简报。
- **安全预警**：简报自动附带 `security_alerts` 信号——确定性筛选「高紧急度 + 低可信度」的安全相关内容（附可信度评分与 red flags），方便快速判断未经证实的安全传闻。
- **Web3 学习雷达**：`web3` 主题采集公链 / 钱包 / 安全漏洞 / 新开源技术，独立页面 `/web3` 分类展示；公链与钱包条目详细呈现并标明来源。
- **深度分析**：对任意条目一键生成 LLM 深度解读（背景、技术点、证据评估、个性化启发；论文走问题/方法/结果/局限结构），结果缓存复用。
- **个性化**：按 `profile.yaml` 里的多维兴趣（话题 / 权重 / 偏好类型 / 深度 / 时间衰减 / 偏好源）打分，生成贴合你的简报。
- **持久化**：SQLite + FTS5 全文检索，存储已处理条目、趋势缓存、每日简报。
- **多种使用方式**：HTTP API、Web 仪表盘、CLI、MCP server、Python 库。
- **定时调度**：调度器按固定间隔自动抓取并处理，预热缓存供仪表盘秒开。

---

## 2. 架构概览

```
源 (~14 个适配器)
  RSS(精选 9 主题) · Hacker News · arXiv · Semantic Scholar · GitHub
  Reddit · Lobsters · DEV.to · NewsAPI* · Tavily* · Serper* · AlphaVantage* · DuckDuckGo
        │  (* 需 API key，缺 key 自动跳过)
        ▼
┌─────────────────────────── Pipeline ───────────────────────────┐
│ 0. Prefilter (本地，免 LLM)  去重 + 关键词相关性预筛             │
│ 1. Filter                    打分 / 阈值过滤                     │
│ 2. ┌ Classify  ┐                                                │
│    ┤ Summarizer + Credibility ├  ← 三路并行                      │
│    └ Integrate ┘             聚类相关条目                        │
│ 3. Personalize               按 profile 打分 + 生成中文简报      │
└──────────────────────────────────────────────────────────────────┘
        ▼
存储 (SQLite + FTS5：条目 / 趋势缓存 / 每日简报)
        ▼
对外接口：FastAPI HTTP API · Web 仪表盘 (/dashboard) · CLI · MCP server
        ▲
调度器 (Scheduler)：定时抓取+处理，预热 digest/trends 缓存
```

主要模块：
- `pipeline.py` — 流水线与异步任务管理（`AsyncTaskManager`）。
- `agents.py` — 各阶段 agent 的 system prompt。
- `sources/registry.py` — 源注册表，按主题零配置组装源。
- `scheduler.py` — 定时调度与缓存预热。
- `storage.py` — SQLite/FTS5 存储。
- `trend.py` — 趋势与新兴话题分析。
- `server.py` / `cli.py` / `mcp_server.py` — 三种对外接口。

---

## 3. 快速开始（本地）

```bash
# 1. 安装（含 server 依赖）
pip install -e ".[server]"

# 2. 准备环境变量
cp .env.example .env
# 编辑 .env，至少填入 LLM provider key（默认 provider 为 deepseek）：
#   MESSAGEINFRA_PROVIDER=deepseek
#   MESSAGEINFRA_API_KEY=你的-deepseek-key

# 3. 启动服务（默认监听 9990 端口）
uvicorn messageinfra.server:app --host 0.0.0.0 --port 9990

# 4. 打开仪表盘
open http://localhost:9990/dashboard
```

注意：

- **不填 API key 流水线无法工作**。`MESSAGEINFRA_API_KEY` 为空时会读取当前 provider 对应的专用 key（如 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`）；对应 key 也为空则分析与简报阶段无法运行。
- 各源 API key（NewsAPI / Tavily / Serper / AlphaVantage）全部可选，**未配置的源会被自动跳过**，其余免费源照常工作。
- 首次启动调度器会在约 5 秒后预热一次缓存；启用 DeepSeek 避峰策略后，高峰期启动会把首轮自动抓取延期到安全窗口。第一次有数据的简报需等首轮抓取完成（也可用 CLI `messageinfra fetch` 或 `POST /api/v1/fetch` 手动触发，但手动任务不避峰）。

---

## 4. Docker 部署

```bash
docker compose up -d --build
```

- 端口仅绑定到本机回环：`127.0.0.1:9990:9990`（不对外暴露，需要公网访问请自行加反代）。
- SQLite 数据持久化在 named volume `messageinfra-data`（容器内 `/data/messageinfra.db`）。
- `profile.yaml` 以只读方式挂载到 `/app/profile.yaml`；`dashboard/index.html` 挂载到容器内静态目录。
- `.env` 通过 `env_file` 注入；compose 内置 `MESSAGEINFRA_DB`、`MESSAGEINFRA_TOPICS`、`MESSAGEINFRA_INTERVAL_MINUTES`、`MESSAGEINFRA_PROFILE` 等默认值。

重建规则：

- **改了 Python 代码** → 需要重新构建镜像：`docker compose up -d --build`。
- **只改 `dashboard/index.html`** → 它是挂载进容器的，**无需重建**，刷新浏览器即可。

---

## 5. 配置

所有配置通过 `.env`（或环境变量）提供。下表列出 `.env.example` 中真实存在的变量：

| 变量 | 作用 | 默认 / 说明 |
|---|---|---|
| `MESSAGEINFRA_PROVIDER` | LLM provider 名称 | `deepseek`（支持 `deepseek` / `openai` / `anthropic` / `minimax` 等 arcana 内置 provider） |
| `MESSAGEINFRA_MODEL` | provider 模型名 | DeepSeek 留空时使用 `deepseek-v4-flash`；其他 provider 留空时使用各自默认值 |
| `MESSAGEINFRA_API_KEY` | 主 provider 的 API key | **必填**（流水线核心） |
| `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | provider 专用 key | `MESSAGEINFRA_API_KEY` 为空时只读取当前 provider 对应的 key；不代表运行时自动故障转移 |
| `MESSAGEINFRA_PROVIDER_OPENAI` / `MESSAGEINFRA_PROVIDER_ANTHROPIC` / `MESSAGEINFRA_PROVIDER_DEEPSEEK` | 额外 provider key | 显式注册运行时 fallback；只要注册了 DeepSeek fallback，自动避峰策略也会生效 |
| `NEWSAPI_API_KEY` | NewsAPI 源 | 可选，免费 100 req/day（newsapi.org） |
| `TAVILY_API_KEY` | Tavily AI 搜索源 | 可选，免费 1000 req/month（tavily.com） |
| `SERPER_API_KEY` | Serper Google 搜索源 | 可选，免费 2500 req/month（serper.dev） |
| `ALPHAVANTAGE_API_KEY` | Alpha Vantage 财经新闻源 | 可选，免费 25 req/day（alphavantage.co） |
| `SEMANTICSCHOLAR_API_KEY` | Semantic Scholar 论文源（搜索 + 相关推荐） | 可选，无 key 也能用但共享配额极低；申请 https://www.semanticscholar.org/product/api#api-key-form |
| `MESSAGEINFRA_SERVER_KEY` | HTTP API 鉴权 Bearer token | 为空 = **鉴权关闭**；设置后受保护端点需 `Authorization: Bearer <key>` |
| `MESSAGEINFRA_AUTH_OPTIONAL` | 抑制“未设鉴权”的启动告警 | 设为 `1` / `true` 仅在 dev 下消除 warning |
| `MESSAGEINFRA_CORS_ORIGINS` | 允许的 CORS 来源（逗号分隔） | 默认 `http://localhost:9990,http://127.0.0.1:9990` |
| `MESSAGEINFRA_TOPICS` | 调度器抓取的主题（逗号分隔） | 默认 `ai,tech,agent_safety` |
| `MESSAGEINFRA_INTERVAL_MINUTES` | 调度器抓取间隔（分钟） | 默认 `720`（12 小时；Docker 默认同 720） |
| `MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY` | 自动调度是否避开 DeepSeek 高峰价 | `Config()` 默认关闭；仓库示例和 Docker 部署默认开启；DeepSeek 为 primary 或已注册 fallback 时生效 |
| `MESSAGEINFRA_DEEPSEEK_PEAK_WINDOWS` | DeepSeek 高峰窗口 | 默认 `09:00-12:00,14:00-18:00` |
| `MESSAGEINFRA_DEEPSEEK_PEAK_GUARD_MINUTES` | 高峰前停止启动自动任务的缓冲 | 默认 `15` 分钟，降低多阶段流水线跨入高峰的概率 |
| `MESSAGEINFRA_DEEPSEEK_PEAK_RESUME_BUFFER_MINUTES` | 高峰结束后的恢复缓冲 | 默认 `5` 分钟 |
| `MESSAGEINFRA_PROFILE` | 用户 profile YAML 路径 | 可选，留空则自动探测 `profile.yaml` 等 |
| `MESSAGEINFRA_DB` | SQLite 数据库路径 | 默认 `messageinfra.db`（Docker 内为 `/data/messageinfra.db`） |

鉴权说明：默认 **鉴权关闭**（任何人可访问 API）。只有设置了 `MESSAGEINFRA_SERVER_KEY` 后才会开启 Bearer 校验。默认 `docker-compose` 只绑定 `127.0.0.1` 尚可，但**只要服务可能被 localhost 之外访问（改端口映射 / 加反代 / 暴露公网），就必须设置该 key**——否则 `/fetch`、`/archive`、`/profile`、`/feedback` 等写端点对任意可达者开放（启动时未设会打印告警）。

可选主题（`MESSAGEINFRA_TOPICS` 可选值，由源注册表内置）：`ai`、`agent_safety`、`tech`、`finance`、`crypto`、`china`、`opensource`、`world`、`science`、`web3`、`world_model`、`agent_identity`。

DeepSeek 账户通知称峰谷定价“预计 7 月中旬开始”，尚未给出精确生效日；高峰期所有计费项为平时 2 倍，非高峰没有额外折扣。仓库先行启用保护，但不硬编码生效日期。策略只约束后台自动轮次：自动任务在固定北京时间半开区间 `[08:45, 12:05)` 和 `[13:45, 18:05)` 不会启动，并在状态接口 `/api/v1/scheduler` 中返回 `next_run_at` 与 `deferred_reason`。官方计价高峰本身按 `[09:00, 12:00)` 和 `[14:00, 18:00)` 判断。手动 `/fetch`、同步/异步 `/process`、CLI、MCP 和直接库调用仍会立即执行；仪表盘会在高峰手动抓取前确认，手动 fetch 的 HTTP/CLI/MCP 入口也会返回或显示计价警告。其他直接处理入口由调用方自行控制执行时段。

DeepSeek 官方还计划在北京时间 2026-07-24 23:59 停用 `deepseek-chat` 和 `deepseek-reasoner` 别名；环境配置入口默认改用成本较低的 `deepseek-v4-flash`。切换到 OpenAI 或 Anthropic 时，应同步设置适用于该 provider 的 `MESSAGEINFRA_MODEL`，或将其留空。

---

## 6. 个性化（profile.yaml）

个性化阶段读取 `profile.yaml`。核心是 `interests` 列表，每个兴趣维度支持以下字段：

| 字段 | 说明 |
|---|---|
| `topic` | 话题名（必填） |
| `weight` | 权重 0.0–1.0（默认 0.5） |
| `preferred_types` | 偏好的信息类型，如 `[paper, blog, code, news, release, discussion]` |
| `depth` | 深度：`overview` / `balanced` / `deep` |
| `time_decay` | 时效衰减：`fast` / `normal` / `slow` |
| `preferred_sources` | 偏好来源列表，如 `[arXiv, Hacker News, GitHub]` |
| `note` | 自由备注，会作为额外语境喂给个性化 agent |

示例（节选自仓库 `profile.yaml`）：

```yaml
name: Ty
interests:
  - topic: AI agents
    weight: 1.0
    preferred_types: [paper, blog, discussion, code]
    depth: deep
    time_decay: normal
    preferred_sources: [arXiv, Hacker News, GitHub]
    note: 关注 agent 架构、tool use、ReAct 模式
min_credibility: 0.3
custom_instructions: |
  重点关注可落地的技术方案，跳过营销软文。
```

修改方式：
1. 直接编辑 `profile.yaml`（修改后调度器/服务会重新加载）。
2. 在仪表盘上编辑。
3. 通过 API：`PUT /api/v1/profile/interests`，请求体 `{"interests": [ {...}, ... ]}`。

---

## 7. CLI 用法

安装后提供 `messageinfra` 命令（`pip install -e .` 即注册 console script）。CLI 是 HTTP API 的轻客户端：

- 服务地址读自 `MESSAGEINFRA_URL`（默认 `http://localhost:9990`，也可用 `--url` 覆盖）。
- 若服务端设了 `MESSAGEINFRA_SERVER_KEY`，CLI 会读取同名环境变量作为 Bearer token。

```bash
messageinfra status                 # 服务 + 调度器状态
messageinfra briefing               # 查看最新简报
messageinfra digest --hours 24 --limit 20   # 信息摘要（默认 24h / 20 条）
messageinfra trends --hours 168     # 趋势分析（默认 168h = 7 天）
messageinfra search "AI agents" --limit 20  # 全文搜索
messageinfra analyze <item_id>      # 对条目生成深度分析（缓存；--fresh 重算）
messageinfra fetch                  # 手动触发一次抓取+处理

# 指定远程服务
messageinfra --url http://my-host:9990 status
```

---

## 8. MCP 用法

MCP server 把信息雷达暴露给支持 Model Context Protocol 的 AI 客户端。它同样是 HTTP API 的封装，读取 `MESSAGEINFRA_URL` 和 `MESSAGEINFRA_SERVER_KEY`。

提供 **6 个工具**：

| 工具 | 用途 |
|---|---|
| `get_briefing` | 获取最新 AI 生成简报 |
| `get_digest` | 指定时间窗的信息摘要（参数 `hours`，默认 24） |
| `get_trends` | 趋势分析（参数 `hours`，默认 168） |
| `search_items` | 搜索条目（`query` 必填，可选 `limit` / `source`） |
| `get_status` | 服务与调度器状态 |
| `trigger_fetch` | 手动触发一次抓取+处理 |

安装与启动：

```bash
pip install -e ".[mcp]"
python -m messageinfra.mcp_server
```

> 注意：MCP server 需要安装 `.[mcp]` 额外依赖，且**目前没有独立的 console script**，只能通过 `python -m messageinfra.mcp_server` 启动。运行前请确保 HTTP 服务已在 `MESSAGEINFRA_URL` 监听。

MCP 客户端配置示例（如 Claude Desktop 的 `mcpServers` 段）：

```json
{
  "mcpServers": {
    "messageinfra": {
      "command": "python",
      "args": ["-m", "messageinfra.mcp_server"],
      "env": {
        "MESSAGEINFRA_URL": "http://localhost:9990",
        "MESSAGEINFRA_SERVER_KEY": "你的-server-key（若启用鉴权）"
      }
    }
  }
}
```

---

## 9. HTTP API

服务默认监听 `9990`。根路径 `/` 重定向到 `/dashboard`。除 `/`、`/dashboard`、`/static/*`、`/api/v1/health` 外，其余端点在设置了 `MESSAGEINFRA_SERVER_KEY` 时需要 Bearer 鉴权。

| 方法 & 路径 | 用途 |
|---|---|
| `GET /` | 重定向到 `/dashboard` |
| `GET /dashboard` | Web 仪表盘 HTML |
| `GET /web3` | Web3 学习页面 HTML（公链/钱包/漏洞/新技术分类） |
| `GET /static/{filename}` | 静态资源（如 echarts.min.js） |
| `GET /api/v1/health` | 健康检查（无需鉴权） |
| `POST /api/v1/process` | 同步处理一批条目，返回结果 |
| `POST /api/v1/process/async` | 异步提交，返回 `task_id` |
| `GET /api/v1/tasks/{task_id}` | 轮询异步任务结果 |
| `GET /api/v1/scheduler` | 调度器状态 |
| `GET /api/v1/digest` | 近期摘要（`hours` / `sort` / `limit` / `fresh`） |
| `GET /api/v1/briefing` | 最新生成的简报 |
| `GET /api/v1/web3` | Web3 分类总览（`hours` 默认 168，按 vuln/chain/wallet/tech 分组） |
| `GET /api/v1/daily-digest` | 指定日期的每日简报（`date`，默认今天） |
| `POST /api/v1/daily-digest/refresh` | 手动重算今日每日简报并写回存储（需调度器运行中，未运行返回 503） |
| `GET /api/v1/trends` | 趋势分析（`hours`，默认 168；`fresh`） |
| `GET /api/v1/search` | 全文搜索（`q` 必填 ≥2 字符，`limit`，`source`） |
| `POST /api/v1/item/{id}/analyze` | 条目深度分析（LLM 按需生成 + 缓存；`fresh=true` 重算） |
| `POST /api/v1/fetch` | 手动触发抓取+处理（同步，需调度器运行中） |
| `POST /api/v1/fetch/async` | 异步提交抓取任务，立即返回 `task_id`（任务冲突返回 409） |
| `GET /api/v1/fetch/status/{task_id}` | 轮询异步抓取任务状态（`running`/`completed`/`error` + 当前阶段） |
| `GET /api/v1/archives` | 列出归档文件 |
| `POST /api/v1/archive` | 手动归档旧条目（`retention_days`，默认 30） |
| `GET /api/v1/profile` | 读取当前用户 profile |
| `PUT /api/v1/profile/interests` | 更新兴趣列表（写回 profile.yaml） |

---

## 10. 库用法

作为 Python 库直接调用（适合嵌入自己的 agent）：

```python
import asyncio
import messageinfra


async def main():
    # 一次性处理一批条目
    items = [
        messageinfra.InfoItem(source="rss", title="...", content="...", url="https://...")
    ]
    result = await messageinfra.process(items)   # 自动读 .env / 环境变量

    for r in result.results:
        if r.filter_result.passed:
            print(r.original.title)

    # 或：从预配置源抓取并处理（一步到位）
    result = await messageinfra.fetch_and_process(topics=["ai", "tech"])
    print(result.stats)


asyncio.run(main())
```

`process(items, config=None, profile=None, **kwargs)` 与 `fetch_and_process(topics=None, config=None, profile=None, **kwargs)` 均为协程，返回 `ProcessResponse`。

---

## 11. 开发与测试

```bash
pip install -e ".[dev]"      # 安装开发依赖（pytest / pytest-asyncio / respx / fastapi / httpx）
python -m pytest tests/ -q   # 运行全部测试（当前 689 个用例通过）
python -m pytest tests/test_pipeline.py -v   # 跑单个测试文件
```

测试中 arcana 被 `tests/conftest.py` 注入的轻量 stub 替换，因此**无需真实 LLM key 即可跑测试**。
