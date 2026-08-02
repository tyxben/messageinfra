"""messageinfra CLI — query the information radar from the terminal."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import httpx


def _base_url() -> str:
    return os.environ.get("MESSAGEINFRA_URL", "http://localhost:9990")


def _get(path: str, params: dict | None = None) -> dict:
    url = f"{_base_url()}{path}"
    key = os.environ.get("MESSAGEINFRA_SERVER_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        resp = httpx.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        print(f"错误: 无法连接到 {_base_url()}，确认服务已启动", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"错误: {e.response.status_code} — {e.response.text}", file=sys.stderr)
        sys.exit(1)


def _post(path: str, timeout: float = 120) -> dict:
    url = f"{_base_url()}{path}"
    key = os.environ.get("MESSAGEINFRA_SERVER_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        resp = httpx.post(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        print(f"错误: 无法连接到 {_base_url()}，确认服务已启动", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"错误: {e.response.status_code} — {e.response.text}", file=sys.stderr)
        sys.exit(1)


def cmd_status(_args):
    """Show service and scheduler status."""
    health = _get("/api/v1/health")
    sched = _get("/api/v1/scheduler")
    print(f"状态: {health['status']}  |  版本: {health.get('version', '?')}")
    print(f"存储: {health.get('storage', '?')}  |  总条目: {health.get('item_count', 0)}")
    print()
    print(f"调度器: {'运行中' if sched['is_running'] else '已停止'}")
    print(f"已完成轮次: {sched['run_count']}")
    if sched.get('last_run_at'):
        print(f"上次运行: {sched['last_run_at']}")
    print(f"主题: {', '.join(sched['topics'])}")
    print(f"间隔: {sched['interval_minutes']} 分钟")


def cmd_briefing(_args):
    """Show the latest briefing."""
    data = _get("/api/v1/briefing")
    if not data.get("available"):
        print(data.get("message", "暂无简报"))
        return
    print("=" * 60)
    print("📝 今日简报")
    print("=" * 60)
    print()
    print(data.get("executive_summary", ""))
    print()

    alerts = data.get("security_alerts", [])
    if alerts:
        print("🚨 安全预警（高紧急但未经证实，请快速判断）")
        print("-" * 40)
        for i, a in enumerate(alerts, 1):
            print(f"\n  {i}. {a.get('title', '无标题')}")
            if a.get('url'):
                print(f"     🔗 {a['url']}")
            if a.get('source'):
                print(f"     来源: {a['source']}")
            score = a.get('credibility_score', 0)
            level = a.get('credibility_level', 'unknown')
            print(f"     可信度: {score:.0%} ({level})")
            for flag in a.get('red_flags', []):
                print(f"     ⚑ {flag}")
        print()

    must_read = data.get("must_read", [])
    if must_read:
        print("📌 必读 (" + str(len(must_read)) + " 条)")
        print("-" * 40)
        for i, mr in enumerate(must_read, 1):
            print(f"\n  {i}. {mr.get('title', '无标题')}")
            if mr.get('url'):
                print(f"     🔗 {mr['url']}")
            if mr.get('source'):
                print(f"     来源: {mr['source']}")
            if mr.get('why'):
                print(f"     💡 {mr['why']}")
        print()

    insights = data.get("topic_insights", [])
    if insights:
        print("🔬 深度分析")
        print("-" * 40)
        for ins in insights:
            print(f"\n  【{ins.get('topic', '?')}】({ins.get('items_count', 0)} 条相关)")
            if ins.get('summary'):
                print(f"  {ins['summary']}")
            if ins.get('implications'):
                print(f"  → 对你的影响: {ins['implications']}")
        print()

    trends = data.get("key_trends", [])
    if trends:
        print("📈 关键趋势:")
        for t in trends:
            print(f"  • {t}")
        print()

    actions = data.get("action_items", [])
    if actions:
        print("🎯 行动建议:")
        for a in actions:
            print(f"  • {a}")
        print()

    skip = data.get("skip_summary", "")
    if skip:
        print(f"⏭️  可跳过: {skip}")
        print()

    if data.get("generated_at"):
        print(f"生成时间: {data['generated_at']}  |  基于 {data.get('items_count', 0)} 条信息")


def cmd_digest(args):
    """Show recent digest."""
    data = _get("/api/v1/digest", {"hours": args.hours})
    print(f"📊 过去 {data['hours']} 小时摘要  |  共 {data['total_items']} 条")
    print("-" * 60)
    items = data.get("items", [])
    if not items:
        print("暂无数据")
        return
    # Show top items
    for item in items[:args.limit]:
        urg = item.get("urgency", "low")
        urg_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(urg, "⚪")
        title = item.get("title", "无标题")
        src = item.get("source", "?")
        summary = item.get("summary", "")
        topics = ", ".join(item.get("topics", [])[:3])
        print(f"\n{urg_icon} [{src}] {title}")
        if summary:
            print(f"  {summary[:120]}")
        if topics:
            print(f"  标签: {topics}")

    # Show trend summary
    trends = data.get("trends", {})
    top_topics = trends.get("top_topics", [])
    if top_topics:
        print(f"\n{'=' * 60}")
        print("🔥 热门话题:")
        for t in top_topics[:5]:
            direction = {"rising": "↑", "declining": "↓", "stable": "→"}.get(t.get("direction", ""), "→")
            print(f"  {direction} {t['topic']} ({t['count']})")


def cmd_trends(args):
    """Show trend analysis."""
    data = _get("/api/v1/trends", {"hours": args.hours})
    print(f"📈 趋势分析 (过去 {data['period_hours']} 小时)  |  共 {data['total_items']} 条")
    print("-" * 60)

    top = data.get("top_topics", [])
    if top:
        print("\n热门话题:")
        for t in top[:10]:
            d = {"rising": "↑", "declining": "↓", "stable": "→"}.get(t.get("direction", ""), "→")
            print(f"  {d} {t['topic']:20s} {t['count']:4d} 条  (紧急度: {t.get('avg_urgency', 0):.1f})")

    emerging = data.get("emerging", [])
    if emerging:
        print("\n🚀 新兴话题:")
        for e in emerging[:5]:
            gr = "🆕" if e.get("growth_rate") == float("inf") else f"+{e['growth_rate']:.0f}%"
            print(f"  {e['topic']:20s} {gr:>8s}  ({e['current_count']} 条)")

    sb = data.get("source_breakdown", {})
    if sb:
        print("\n📊 来源分布:")
        for src, cnt in sorted(sb.items(), key=lambda x: -x[1]):
            print(f"  {src:20s} {cnt:4d}")

    print(f"\n⚠ 高紧急度: {data.get('high_urgency_count', 0)}")
    print(f"⚠ 低可信度: {data.get('low_credibility_count', 0)}")


def cmd_search(args):
    """Search stored items."""
    data = _get("/api/v1/search", {"q": args.query, "limit": args.limit})
    print(f"🔍 搜索 \"{data['query']}\"  |  找到 {data['total']} 条")
    print("-" * 60)
    for item in data.get("items", []):
        urg = item.get("urgency", "low")
        urg_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(urg, "⚪")
        print(f"\n{urg_icon} [{item.get('source', '?')}] {item.get('title', '无标题')}")
        if item.get("summary"):
            print(f"  {item['summary'][:120]}")


_FETCH_STAGE_LABELS = {"fetch": "抓取信息源", "process": "流水线处理", "store": "入库", "idle": "空闲"}


def cmd_fetch(_args):
    """Trigger a manual fetch cycle (async submit + poll until done)."""
    print("⏳ 正在提交抓取任务...")
    data = _post("/api/v1/fetch/async")
    task_id = data["task_id"]
    if data.get("pricing_warning"):
        print("⚠️ 本次手动任务在 DeepSeek 高峰计价时段执行，可能按 2 倍价格计费")
    print(f"任务 {task_id} 已提交（Ctrl+C 只中断等待，任务在服务端继续）")
    last_stage = None
    try:
        while True:
            time.sleep(3)
            status = _get(f"/api/v1/fetch/status/{task_id}")
            state = status.get("status")
            if state == "running":
                stage = status.get("stage", "")
                if stage != last_stage:
                    print(f"  … {_FETCH_STAGE_LABELS.get(stage, stage)}")
                    last_stage = stage
                continue
            if state == "completed":
                stats = status.get("stats") or {}
                print(
                    f"✅ 完成: 处理 {stats.get('total', 0)} 条, "
                    f"通过 {stats.get('filtered_in', 0)} 条, "
                    f"耗时 {stats.get('processing_time_ms', 0)}ms"
                )
                return
            print(f"❌ 抓取失败: {status.get('error', '未知错误')}", file=sys.stderr)
            sys.exit(1)
    except KeyboardInterrupt:
        print(f"\n已停止等待；任务 {task_id} 仍在服务端运行")


def cmd_analyze(args):
    """Generate (or show cached) deep analysis for an item."""
    item_id = args.item_id.strip()
    path = f"/api/v1/item/{item_id}/analyze"
    if getattr(args, "fresh", False):
        path += "?fresh=true"
    print("⏳ 深度分析中（首次约 1 分钟）...")
    data = _post(path, timeout=180)
    print()
    print(data.get("analysis", ""))
    print()
    meta = "缓存结果" if data.get("cached") else "新生成"
    print(f"— {meta} · 生成于 {data.get('generated_at', '?')}")


def main():
    parser = argparse.ArgumentParser(
        prog="messageinfra",
        description="信息雷达 CLI — 查询和管理你的信息流",
    )
    parser.add_argument("--url", help="服务地址 (默认 http://localhost:9990)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="查看服务状态")
    sub.add_parser("briefing", help="查看今日简报")

    p_digest = sub.add_parser("digest", help="查看信息摘要")
    p_digest.add_argument("--hours", type=int, default=24, help="时间窗口 (小时, 默认 24)")
    p_digest.add_argument("--limit", type=int, default=20, help="显示条数 (默认 20)")

    p_trends = sub.add_parser("trends", help="查看趋势分析")
    p_trends.add_argument("--hours", type=int, default=168, help="时间窗口 (小时, 默认 168)")

    p_search = sub.add_parser("search", help="搜索信息")
    p_search.add_argument("query", help="搜索关键词")
    p_search.add_argument("--limit", type=int, default=20, help="结果数量 (默认 20)")

    sub.add_parser("fetch", help="手动触发一次抓取")

    p_analyze = sub.add_parser("analyze", help="对指定条目生成深度分析")
    p_analyze.add_argument("item_id", help="条目 ID")
    p_analyze.add_argument("--fresh", action="store_true", help="忽略缓存重新分析")

    args = parser.parse_args()

    if args.url:
        os.environ["MESSAGEINFRA_URL"] = args.url

    if not args.command:
        parser.print_help()
        sys.exit(0)

    cmds = {
        "status": cmd_status,
        "briefing": cmd_briefing,
        "digest": cmd_digest,
        "trends": cmd_trends,
        "search": cmd_search,
        "fetch": cmd_fetch,
        "analyze": cmd_analyze,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
