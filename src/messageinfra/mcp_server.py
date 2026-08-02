"""messageinfra MCP server — expose the information radar to AI agents."""

from __future__ import annotations

import json
import os

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

server = Server("messageinfra")

BASE_URL = os.environ.get("MESSAGEINFRA_URL", "http://localhost:9990")
API_KEY = os.environ.get("MESSAGEINFRA_SERVER_KEY", "")


def _headers() -> dict:
    if API_KEY:
        return {"Authorization": f"Bearer {API_KEY}"}
    return {}


async def _get(path: str, params: dict | None = None) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{BASE_URL}{path}", params=params, headers=_headers())
        resp.raise_for_status()
        return resp.json()


async def _post(path: str) -> dict:
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{BASE_URL}{path}", headers=_headers())
        resp.raise_for_status()
        return resp.json()


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_briefing",
            description="获取最新的 AI 生成信息简报，包含执行摘要、关键趋势和行动建议。适合了解当前信息全貌。",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        Tool(
            name="get_digest",
            description="获取指定时间窗口内的信息摘要，包含所有通过筛选的信息条目、话题统计和趋势数据。",
            inputSchema={
                "type": "object",
                "properties": {
                    "hours": {
                        "type": "integer",
                        "description": "时间窗口（小时），默认 24",
                        "default": 24,
                    },
                },
            },
        ),
        Tool(
            name="get_trends",
            description="获取趋势分析：热门话题、新兴话题、来源分布、紧急度统计。适合发现信息动态和趋势变化。",
            inputSchema={
                "type": "object",
                "properties": {
                    "hours": {
                        "type": "integer",
                        "description": "分析窗口（小时），默认 168（7天）",
                        "default": 168,
                    },
                },
            },
        ),
        Tool(
            name="search_items",
            description="搜索已存储的信息条目。支持按关键词搜索标题和摘要，可选按来源过滤。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "limit": {
                        "type": "integer",
                        "description": "返回数量，默认 20",
                        "default": 20,
                    },
                    "source": {"type": "string", "description": "按来源过滤（可选）"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_status",
            description="获取信息雷达服务状态：健康状态、存储条目数、调度器运行状态、配置的主题和抓取间隔。",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        Tool(
            name="trigger_fetch",
            description="手动触发一次信息抓取和处理。会从所有配置的信息源抓取最新内容并通过 AI pipeline 处理。",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        if name == "get_briefing":
            data = await _get("/api/v1/briefing")
            if not data.get("available"):
                return [TextContent(type="text", text=data.get("message", "暂无简报，等待首次生成。"))]
            parts = [f"# 信息简报\n\n{data.get('executive_summary', '')}"]
            alerts = data.get("security_alerts", [])
            if alerts:
                lines = []
                for a in alerts:
                    line = (
                        f"- {a.get('title', '无标题')}"
                        f"（可信度 {a.get('credibility_score', 0):.0%}，{a.get('credibility_level', 'unknown')}）"
                    )
                    if a.get("url"):
                        line += f" {a['url']}"
                    flags = a.get("red_flags", [])
                    if flags:
                        line += "\n  ⚑ " + "；".join(flags)
                    lines.append(line)
                parts.append("\n## 安全预警（高紧急但未经证实，请快速判断）\n" + "\n".join(lines))
            trends = data.get("key_trends", [])
            if trends:
                parts.append("\n## 关键趋势\n" + "\n".join(f"- {t}" for t in trends))
            actions = data.get("action_items", [])
            if actions:
                parts.append("\n## 行动建议\n" + "\n".join(f"- {a}" for a in actions))
            if data.get("generated_at"):
                parts.append(
                    f"\n---\n生成时间: {data['generated_at']}"
                    f" | 基于 {data.get('items_count', 0)} 条信息"
                )
            return [TextContent(type="text", text="\n".join(parts))]

        elif name == "get_digest":
            hours = arguments.get("hours", 24)
            data = await _get("/api/v1/digest", {"hours": hours})
            items = data.get("items", [])
            parts = [
                f"# 信息摘要 (过去 {hours} 小时)\n\n"
                f"共 {data.get('total_items', 0)} 条信息\n"
            ]
            for item in items[:30]:
                urg = item.get("urgency", "low")
                title = item.get("title", "无标题")
                src = item.get("source", "?")
                summary = item.get("summary", "")
                topics = ", ".join(item.get("topics", [])[:3])
                parts.append(f"### [{urg.upper()}] {title}\n- 来源: {src}")
                if summary:
                    parts.append(f"- 摘要: {summary}")
                if topics:
                    parts.append(f"- 标签: {topics}")
                parts.append("")
            return [TextContent(type="text", text="\n".join(parts))]

        elif name == "get_trends":
            hours = arguments.get("hours", 168)
            data = await _get("/api/v1/trends", {"hours": hours})
            parts = [f"# 趋势分析 (过去 {data.get('period_hours', hours)} 小时)\n"]
            parts.append(
                f"总条目: {data.get('total_items', 0)}"
                f" | 高紧急: {data.get('high_urgency_count', 0)}"
                f" | 低可信: {data.get('low_credibility_count', 0)}\n"
            )
            top = data.get("top_topics", [])
            if top:
                parts.append(
                    "## 热门话题\n"
                    "| 话题 | 数量 | 趋势 | 紧急度 |\n"
                    "|------|------|------|--------|"
                )
                for t in top[:10]:
                    d = {"rising": "↑", "declining": "↓", "stable": "→"}.get(
                        t.get("direction", ""), "→"
                    )
                    parts.append(
                        f"| {t['topic']} | {t['count']} | {d}"
                        f" | {t.get('avg_urgency', 0):.2f} |"
                    )
            emerging = data.get("emerging", [])
            if emerging:
                parts.append("\n## 新兴话题")
                for e in emerging[:5]:
                    gr = e.get("growth_rate")
                    if gr == float("inf"):
                        gr_str = "新话题"
                    else:
                        gr_str = f"+{gr:.0f}%"
                    parts.append(
                        f"- **{e['topic']}** {gr_str} ({e['current_count']} 条)"
                    )
            sb = data.get("source_breakdown", {})
            if sb:
                parts.append("\n## 来源分布")
                for src, cnt in sorted(sb.items(), key=lambda x: -x[1]):
                    parts.append(f"- {src}: {cnt}")
            return [TextContent(type="text", text="\n".join(parts))]

        elif name == "search_items":
            query = arguments.get("query", "")
            limit = arguments.get("limit", 20)
            source = arguments.get("source")
            params: dict = {"q": query, "limit": limit}
            if source:
                params["source"] = source
            data = await _get("/api/v1/search", params)
            items = data.get("items", [])
            if not items:
                return [
                    TextContent(type="text", text=f'搜索 "{query}" 没有找到结果。')
                ]
            parts = [f'# 搜索结果: "{query}" ({data.get("total", 0)} 条)\n']
            for item in items:
                title = item.get("title", "无标题")
                src = item.get("source", "?")
                summary = item.get("summary", "")
                parts.append(
                    f"### {title}\n"
                    f"- 来源: {src} | 紧急度: {item.get('urgency', 'low')}"
                )
                if summary:
                    parts.append(f"- {summary}")
                parts.append("")
            return [TextContent(type="text", text="\n".join(parts))]

        elif name == "get_status":
            health = await _get("/api/v1/health")
            sched = await _get("/api/v1/scheduler")
            scheduler_state = "运行中" if sched.get("is_running") else "已停止"
            text = (
                f"# 信息雷达状态\n\n"
                f"- 服务状态: {health.get('status', '?')}\n"
                f"- 版本: {health.get('version', '?')}\n"
                f"- 存储: {health.get('storage', '?')}"
                f" ({health.get('item_count', 0)} 条)\n"
                f"- 调度器: {scheduler_state}\n"
                f"- 完成轮次: {sched.get('run_count', 0)}\n"
                f"- 上次运行: {sched.get('last_run_at', '未运行')}\n"
                f"- 主题: {', '.join(sched.get('topics', []))}\n"
                f"- 间隔: {sched.get('interval_minutes', '?')} 分钟"
            )
            return [TextContent(type="text", text=text)]

        elif name == "trigger_fetch":
            data = await _post("/api/v1/fetch")
            pricing_note = (
                "\n- ⚠️ DeepSeek 高峰计价：本次手动任务可能按 2 倍价格计费"
                if data.get("pricing_warning")
                else ""
            )
            return [
                TextContent(
                    type="text",
                    text=(
                        f"抓取完成！\n"
                        f"- 处理: {data.get('total', 0)} 条\n"
                        f"- 通过筛选: {data.get('filtered_in', 0)} 条\n"
                        f"- 耗时: {data.get('processing_time_ms', 0)}ms"
                        f"{pricing_note}"
                    ),
                )
            ]

        else:
            return [TextContent(type="text", text=f"未知工具: {name}")]

    except httpx.ConnectError:
        return [
            TextContent(
                type="text",
                text=f"无法连接到信息雷达服务 ({BASE_URL})，请确认服务已启动。",
            )
        ]
    except Exception as e:
        return [TextContent(type="text", text=f"调用失败: {e}")]


async def _run():
    async with stdio_server() as (read_stream, write_stream):
        init_options = server.create_initialization_options()
        await server.run(read_stream, write_stream, init_options)


def main():
    import asyncio

    asyncio.run(_run())


if __name__ == "__main__":
    main()
