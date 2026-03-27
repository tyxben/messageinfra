"""messageinfra — Information filtering, analysis, and integration agent service."""

from .config import Config
from .models import (
    Analysis,
    Classification,
    Credibility,
    EmergingTopic,
    Entity,
    FilterResult,
    InfoItem,
    IntegrationResult,
    Prediction,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    TopicTrend,
    TrendReport,
)
from .pipeline import AsyncTaskManager, Pipeline
from .scheduler import Scheduler
from .sources.registry import SourceRegistry
from .storage import Storage
from .trend import TrendAnalyzer

__all__ = [
    "Analysis",
    "AsyncTaskManager",
    "Classification",
    "Config",
    "Credibility",
    "EmergingTopic",
    "Entity",
    "FilterResult",
    "InfoItem",
    "IntegrationResult",
    "Pipeline",
    "Prediction",
    "ProcessedItem",
    "ProcessRequest",
    "ProcessResponse",
    "ProcessStats",
    "Scheduler",
    "SourceRegistry",
    "Storage",
    "TopicTrend",
    "TrendAnalyzer",
    "TrendReport",
    "fetch_and_process",
    "process",
]

__version__ = "0.1.0"


async def process(
    items: list[InfoItem],
    config: Config | None = None,
    **kwargs,
) -> ProcessResponse:
    """Quick one-shot processing of information items.

    Usage:
        import messageinfra

        items = [messageinfra.InfoItem(source="rss", content="...")]
        result = await messageinfra.process(items)
    """
    cfg = config or Config.from_env()
    pipeline = Pipeline(cfg)
    request = ProcessRequest(items=items, **kwargs)
    return await pipeline.process(request)


async def fetch_and_process(
    topics: list[str] | None = None,
    config: Config | None = None,
    **kwargs,
) -> ProcessResponse:
    """Fetch from pre-configured sources and process in one call.

    Usage:
        import messageinfra

        # Fetch AI + tech news and process
        result = await messageinfra.fetch_and_process(topics=["ai", "tech"])

        for r in result.results:
            if r.filter_result.passed:
                print(f"{r.original.title}")
                print(f"  可信度: {r.analysis.credibility.level} ({r.analysis.credibility.score})")
                print(f"  摘要: {r.analysis.summary_short}")
    """
    cfg = config or Config.from_env()
    registry = SourceRegistry()

    # Fetch from sources
    topics = topics or ["tech", "ai"]
    sources = registry.by_topics(topics)

    all_items: list[InfoItem] = []
    for source in sources:
        try:
            items = await source.fetch()
            all_items.extend(items)
        except Exception:
            pass  # Skip failed sources
        finally:
            await source.close()

    if not all_items:
        return ProcessResponse(status="completed", stats=ProcessStats(total=0))

    pipeline = Pipeline(cfg)
    request = ProcessRequest(items=all_items, **kwargs)
    return await pipeline.process(request)
