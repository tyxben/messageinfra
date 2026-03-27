# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**messageinfra** is an information filtering, analysis, and integration agent service. It processes information items through a 4-stage pipeline (Filter → Classify → Analyze → Integrate) using LLM agents powered by the arcana framework.

## Build & Test Commands

```bash
pip install -e ".[dev]"        # Install with dev deps
python -m pytest tests/ -v     # Run all 206 tests
python -m pytest tests/test_pipeline.py -v  # Run single test file
```

To run the HTTP server: `uvicorn messageinfra.server:app` (requires `pip install -e ".[server]"`)

## Architecture

### Pipeline (pipeline.py)
4-stage processing. Pre-computed metadata (HTML stripping, content hashing, freshness) is included in prompts AND tools are available for agents to use during ReAct reasoning:

1. **Filter** → score relevance, dedup via content hash, pass/fail
2. **Classify** → topics, urgency, info type (runs parallel with Analyze)
3. **Analyze** → entities, sentiment, intent, summary
4. **Integrate** → cluster related items, unified summaries

Budget is checked between stages via `runtime.budget_remaining_usd`. Context from filter stage is passed to downstream agents via `context=`.

### Arcana Usage (v0.1.0b10+)
- `runtime.run(goal, system=PROMPT, response_format=Model)` — system prompt separate from goal
- `result.parsed` for typed structured output; `result.output` for raw string
- Check `result.success` and `result.parsed is not None` before using
- `response_format` and tools coexist — agents can use tools during structured output runs
- `runtime.budget_remaining_usd` / `runtime.tokens_remaining` for mid-run budget queries
- Tools use `Tool(fn=..., when_to_use=...)` class (not decorator) for import-time decoupling — see `tools.py:build_tools()`

### Two Usage Modes
1. **Library**: `await messageinfra.process(items)` — for Python agents (openclaw)
2. **HTTP Service**: FastAPI at `/api/v1/process` (sync) and `/api/v1/process/async` (task ID + polling)

### Storage (storage.py)
SQLite via aiosqlite. `save_batch()` uses `executemany` for atomic batch inserts. `recent_items()` capped at 1000.

### Sources (sources/)
Pluggable adapters implementing `Source.fetch() -> list[InfoItem]`. RSS and REST included. HTTP clients are assigned to `self._client` to prevent leaks.

### Testing
206+ tests. arcana is stubbed in `tests/conftest.py` via a lightweight module injected into `sys.modules`. `FakeRunResult(parsed=..., success=True)` mimics `RunResult`. Budget property `budget_remaining_usd = None` must be set on manually-created `AsyncMock()` runtimes.

## Working Rules

- **根据需求开 agent team**：接到任务时，先分析需求拆分成可并行的部分，然后开 agent team 同时处理（开发 + 测试 + review 并行，多个独立模块并行编写）。不要串行做完所有事再测试。
