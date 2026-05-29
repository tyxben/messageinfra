# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**messageinfra** is an information filtering, analysis, and integration agent service. It processes information items through a local Prefilter (dedup + keyword scoring, free) followed by a 5-LLM-stage pipeline driven by 6 agents: Filter → (Classify ∥ Analyze[split into Summarizer + Credibility] ∥ Integrate run in parallel) → Personalize (generates the personalized Chinese briefing). All agents are powered by the arcana framework.

## Build & Test Commands

```bash
pip install -e ".[dev]"        # Install with dev deps
python -m pytest tests/ -v     # Run all 689 tests
python -m pytest tests/test_pipeline.py -v  # Run single test file
```

To run the HTTP server: `uvicorn messageinfra.server:app` (requires `pip install -e ".[server]"`)

## Architecture

### Pipeline (pipeline.py)
Local Prefilter + 5 LLM stages. Pre-computed metadata (HTML stripping, content hashing, freshness) is included in prompts AND tools are available for agents to use during ReAct reasoning:

0. **Prefilter** (local, free, no LLM) → dedup + keyword relevance scoring against profile, before LLM truncation
1. **Filter** → score relevance, pass/fail
2. **Classify** → topics, urgency, info type — runs in parallel with Analyze + Integrate
3. **Analyze** → two agents: **Summarizer** (entities, sentiment, intent, summary) + **Credibility** (truthfulness score/level); merged per item
4. **Integrate** → cluster related items, unified summaries
5. **Personalize** → final stage, sees full context from all prior stages; produces per-item recommendations AND a `BriefingOverview` (the personalized Chinese briefing)

Budget is checked between stages via `runtime.budget_remaining_usd`. Context from filter stage is passed to downstream agents via `context=`.

### Arcana Usage (arcana-agent v0.4.0)
- `runtime.run(goal, system=PROMPT, response_format=Model)` — system prompt separate from goal
- `result.parsed` for typed structured output; `result.output` for raw string
- Check `result.success` and `result.parsed is not None` before using
- `response_format` and tools coexist — agents can use tools during structured output runs
- `runtime.budget_remaining_usd` / `runtime.tokens_remaining` for mid-run budget queries
- Tools use `Tool(fn=..., when_to_use=...)` class (not decorator) for import-time decoupling — see `tools.py:build_tools()`

### Two Usage Modes
1. **Library**: `await messageinfra.process(items)` — for Python agents (openclaw)
2. **HTTP Service**: FastAPI at `/api/v1/process` (sync) and `/api/v1/process/async` (task ID + polling)

There are also: a **CLI** (`messageinfra` console script, `src/cli.py`), an **MCP server** (`src/mcp_server.py`, 6 tools: get_briefing, get_digest, get_status, get_trends, search_items, trigger_fetch), an **ECharts dashboard** at `/dashboard`, a **background scheduler** (`scheduler.py`: timed fetch + daily 9am summary + cache precompute), and **Docker deployment** (`Dockerfile` / `docker-compose.yml`).

### Storage (storage.py)
SQLite via aiosqlite. `save_batch()` uses `executemany` for atomic batch inserts. `recent_items()` capped at 1000.

### Sources (sources/)
Pluggable adapters implementing `Source.fetch() -> list[InfoItem]`. ~14 adapters included (RSS, REST, HackerNews, Reddit, GitHub, arxiv, Semantic Scholar, Lobsters, Dev.to, NewsAPI, Serper, Tavily, Alpha Vantage, etc.). HTTP clients are assigned to `self._client` to prevent leaks.

### Testing
689 tests. arcana is stubbed in `tests/conftest.py` via a lightweight module injected into `sys.modules`. `FakeRunResult(parsed=..., success=True)` mimics `RunResult`. Budget property `budget_remaining_usd = None` must be set on manually-created `AsyncMock()` runtimes.

## Working Rules

- **根据需求开 agent team**：接到任务时，先分析需求拆分成可并行的部分，然后开 agent team 同时处理（开发 + 测试 + review 并行，多个独立模块并行编写）。不要串行做完所有事再测试。
