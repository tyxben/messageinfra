"""Cross-cutting edge case tests — unicode, huge content, concurrency, config."""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from messageinfra.config import Config, ProviderConfig, StorageConfig, BudgetConfig
from messageinfra.models import (
    AnalyzeOutput,
    ClassifyOutput,
    CredibilityAssessOutput,
    FilterItemOutput,
    FilterOutput,
    FilterResult,
    InfoItem,
    IntegrateOutput,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    SummarizeOutput,
)
from messageinfra.pipeline import AsyncTaskManager, Pipeline
from messageinfra.storage import Storage

from .conftest import (
    FakeRunResult,
    add_batch_mock,
    build_mock_runtime,
    make_analyze_output,
    make_classify_output,
    make_filter_output,
    make_integrate_output,
    make_item,
    make_processed_item,
)


# ---------------------------------------------------------------------------
# Unicode / Special characters
# ---------------------------------------------------------------------------


class TestUnicodeEdgeCases:
    def test_info_item_cjk_content(self):
        item = InfoItem(source="cn", content="\u4eca\u5929\u5929\u6c14\u5f88\u597d", title="\u65b0\u95fb")
        assert item.content_hash
        assert len(item.content_hash) == 32

    def test_info_item_emoji_content(self):
        item = InfoItem(source="e", content="\U0001f680\U0001f30d\U0001f525 Rocket launch!")
        assert item.content == "\U0001f680\U0001f30d\U0001f525 Rocket launch!"

    def test_info_item_rtl_content(self):
        item = InfoItem(source="ar", content="\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645")
        assert item.content_hash

    def test_info_item_mixed_scripts(self):
        item = InfoItem(
            source="mix",
            content="English \u65e5\u672c\u8a9e \ud55c\uad6d\uc5b4 \u0420\u0443\u0441\u0441\u043a\u0438\u0439",
        )
        assert len(item.content_hash) == 32

    async def test_storage_unicode_round_trip(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="\U0001f600 \u4f60\u597d \u00e9\u00e0\u00fc")
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_storage_memory_unicode(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("greeting", "\u0421\u043b\u0430\u0432\u0430 \u0423\u043a\u0440\u0430\u0457\u043d\u0456!")
            val = await store.memory_get("greeting")
            assert "\u0421\u043b\u0430\u0432\u0430" in val


# ---------------------------------------------------------------------------
# Huge content
# ---------------------------------------------------------------------------


class TestHugeContent:
    def test_info_item_large_content(self):
        big = "A" * 1_000_000
        item = InfoItem(source="big", content=big)
        # Content is truncated to 50,000 chars max
        assert len(item.content) == 50_000
        assert item.content_hash

    def test_info_item_content_within_limit(self):
        content = "A" * 50_000
        item = InfoItem(source="ok", content=content)
        assert len(item.content) == 50_000

    def test_info_item_content_just_under_limit(self):
        content = "A" * 49_999
        item = InfoItem(source="ok", content=content)
        assert len(item.content) == 49_999

    async def test_pipeline_large_content(self):
        big = "word " * 50_000
        items = [make_item(content=big)]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        cfg = Config()
        p = Pipeline(cfg)
        p._runtime = runtime
        resp = await p.process(ProcessRequest(items=items))
        assert resp.stats.total == 1

    async def test_storage_large_content(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            big = "B" * 500_000
            item = make_processed_item(content=big)
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1


# ---------------------------------------------------------------------------
# Concurrent tasks
# ---------------------------------------------------------------------------


class TestConcurrentTasks:
    async def test_multiple_concurrent_submits(self):
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        cfg = Config()
        p = Pipeline(cfg)
        p._runtime = runtime
        tm = AsyncTaskManager(p)

        task_ids = []
        for i in range(5):
            tid = tm.submit(ProcessRequest(items=[make_item(content=f"task {i}")]))
            task_ids.append(tid)

        # All task IDs should be unique
        assert len(set(task_ids)) == 5

        # Wait for all to complete
        await asyncio.sleep(0.3)

        for tid in task_ids:
            result = tm.poll(tid)
            assert result is not None
            assert result.status == "completed"

    async def test_submit_poll_interleave(self):
        """Submit tasks and poll before all are done."""
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        call_idx = 0

        async def _varying_delay(*args, **kwargs):
            nonlocal call_idx
            call_idx += 1
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                return FakeRunResult(parsed=make_filter_output(1, passed=True))
            if fmt is ClassifyOutput:
                await asyncio.sleep(0.05)
                return FakeRunResult(parsed=make_classify_output(1))
            if fmt is SummarizeOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is CredibilityAssessOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is IntegrateOutput:
                return FakeRunResult(parsed=make_integrate_output(1))
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_varying_delay)
        add_batch_mock(runtime, _varying_delay)
        p = Pipeline(Config())
        p._runtime = runtime
        tm = AsyncTaskManager(p)

        t1 = tm.submit(ProcessRequest(items=[make_item(content="first")]))
        t2 = tm.submit(ProcessRequest(items=[make_item(content="second")]))

        # Wait for completion
        await asyncio.sleep(0.5)

        r1 = tm.poll(t1)
        r2 = tm.poll(t2)
        assert r1 is not None
        assert r2 is not None


# ---------------------------------------------------------------------------
# All items filtered out scenario
# ---------------------------------------------------------------------------


class TestAllFilteredOut:
    async def test_all_items_below_threshold(self):
        """When every item is below the filter threshold, no classify/analyze/integrate runs."""
        items = [make_item(content=f"low quality {i}") for i in range(3)]
        fo = FilterOutput(
            items=[
                FilterItemOutput(index=i, passed=False, score=0.1, reason="low relevance")
                for i in range(3)
            ]
        )
        runtime = build_mock_runtime(filter_output=fo)
        p = Pipeline(Config())
        p._runtime = runtime
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.filtered_in == 0
        assert resp.stats.filtered_out == 3
        for r in resp.results:
            assert r.classification is None
            assert r.analysis is None
            assert r.integration is None

        # runtime.run_batch should be called exactly once (for filter only);
        # runtime.run is not called because filter uses run_batch
        assert runtime.run_batch.call_count == 1

    async def test_mixed_filter_results(self):
        """Some pass, some fail. Only passed items get classified."""
        items = [make_item(content=f"item {i}") for i in range(4)]
        fo = FilterOutput(
            items=[
                FilterItemOutput(index=0, passed=True, score=0.8, reason="good"),
                FilterItemOutput(index=1, passed=False, score=0.1, reason="bad"),
                FilterItemOutput(index=2, passed=True, score=0.7, reason="ok"),
                FilterItemOutput(index=3, passed=False, score=0.2, reason="bad"),
            ]
        )
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        # Track which chunk the filter is processing
        filter_call_idx = 0

        async def _dispatch(*args, **kwargs):
            nonlocal filter_call_idx
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                # Batched: chunk 0 has items 0-2 (indices 0,1,2), chunk 1 has item 3
                chunk_idx = filter_call_idx
                filter_call_idx += 1
                if chunk_idx == 0:
                    return FakeRunResult(parsed=FilterOutput(items=[
                        FilterItemOutput(index=0, passed=True, score=0.8, reason="good"),
                        FilterItemOutput(index=1, passed=False, score=0.1, reason="bad"),
                        FilterItemOutput(index=2, passed=True, score=0.7, reason="ok"),
                    ]))
                else:
                    return FakeRunResult(parsed=FilterOutput(items=[
                        FilterItemOutput(index=0, passed=False, score=0.2, reason="bad"),
                    ]))
            if fmt is ClassifyOutput:
                return FakeRunResult(parsed=make_classify_output(2))
            if fmt is SummarizeOutput:
                return FakeRunResult(parsed=make_analyze_output(2))
            if fmt is CredibilityAssessOutput:
                return FakeRunResult(parsed=make_analyze_output(2))
            if fmt is IntegrateOutput:
                return FakeRunResult(parsed=make_integrate_output(2))
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_dispatch)
        add_batch_mock(runtime, _dispatch)
        p = Pipeline(Config())
        p._runtime = runtime
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.filtered_in == 2
        assert resp.stats.filtered_out == 2
        assert resp.results[0].classification is not None  # passed
        assert resp.results[1].classification is None  # failed
        assert resp.results[2].classification is not None  # passed
        assert resp.results[3].classification is None  # failed


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self):
        cfg = Config()
        assert cfg.filter_threshold == 0.3
        assert cfg.max_batch_size == 50
        assert cfg.timeout_seconds == 30
        assert cfg.deepseek_offpeak_only is False
        assert cfg.deepseek_peak_windows == "09:00-12:00,14:00-18:00"
        assert cfg.deepseek_peak_guard_minutes == 15
        assert cfg.deepseek_peak_resume_buffer_minutes == 5

    def test_provider_config_defaults(self):
        pc = ProviderConfig()
        assert pc.name == "deepseek"
        assert pc.api_key == ""
        assert pc.fallbacks == ["openai", "anthropic"]

    def test_storage_config_defaults(self):
        sc = StorageConfig()
        assert sc.db_path == "messageinfra.db"
        assert sc.max_items == 100_000

    def test_budget_config_defaults(self):
        bc = BudgetConfig()
        assert bc.max_cost_usd == 1.00
        assert bc.max_tokens == 500_000

    def test_from_env_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
            assert cfg.provider.name == "deepseek"
            assert cfg.provider.api_key == ""
            assert cfg.provider.model == "deepseek-v4-flash"

    def test_from_env_with_vars(self):
        env = {
            "MESSAGEINFRA_API_KEY": "sk-test",
            "MESSAGEINFRA_PROVIDER": "openai",
            "MESSAGEINFRA_MODEL": "gpt-test",
            "MESSAGEINFRA_DB": "/tmp/test.db",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
            assert cfg.provider.name == "openai"
            assert cfg.provider.api_key == "sk-test"
            assert cfg.provider.model == "gpt-test"
            assert cfg.storage.db_path == "/tmp/test.db"

    def test_from_env_extra_providers(self):
        env = {
            "MESSAGEINFRA_PROVIDER_OPENAI": "sk-openai",
            "MESSAGEINFRA_PROVIDER_ANTHROPIC": "sk-anth",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
            assert cfg.extra_providers.get("openai") == "sk-openai"
            assert cfg.extra_providers.get("anthropic") == "sk-anth"

    def test_from_env_with_overrides(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env", max_batch_size=10)
            assert cfg.max_batch_size == 10

    def test_from_env_archive_settings(self):
        env = {
            "MESSAGEINFRA_ARCHIVE_RETENTION_DAYS": "7",
            "MESSAGEINFRA_ARCHIVE_DIR": "/data/archives",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
            assert cfg.archive_retention_days == 7
            assert cfg.archive_dir == "/data/archives"

    def test_from_env_archive_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
            assert cfg.archive_retention_days == 30
            assert cfg.archive_dir == "archives"

    def test_from_env_archive_explicit_override_wins(self):
        env = {"MESSAGEINFRA_ARCHIVE_RETENTION_DAYS": "7"}
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env", archive_retention_days=14)
            assert cfg.archive_retention_days == 14

    @pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
    def test_from_env_enables_deepseek_offpeak_policy(self, value):
        with patch.dict(
            os.environ,
            {"MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY": value},
            clear=True,
        ):
            cfg = Config.from_env(env_file="/nonexistent/.env")
        assert cfg.deepseek_offpeak_only is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "off"])
    def test_from_env_disables_deepseek_offpeak_policy(self, value):
        with patch.dict(
            os.environ,
            {"MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY": value},
            clear=True,
        ):
            cfg = Config.from_env(env_file="/nonexistent/.env")
        assert cfg.deepseek_offpeak_only is False

    def test_from_env_rejects_invalid_deepseek_offpeak_policy(self):
        with patch.dict(
            os.environ,
            {"MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY": "sometimes"},
            clear=True,
        ):
            with pytest.raises(ValueError, match="must be a boolean"):
                Config.from_env(env_file="/nonexistent/.env")

    def test_from_env_reads_deepseek_peak_settings(self):
        env = {
            "MESSAGEINFRA_DEEPSEEK_PEAK_WINDOWS": "10:00-11:00",
            "MESSAGEINFRA_DEEPSEEK_PEAK_GUARD_MINUTES": "20",
            "MESSAGEINFRA_DEEPSEEK_PEAK_RESUME_BUFFER_MINUTES": "7",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
        assert cfg.deepseek_peak_windows == "10:00-11:00"
        assert cfg.deepseek_peak_guard_minutes == 20
        assert cfg.deepseek_peak_resume_buffer_minutes == 7

    def test_from_env_uses_only_matching_provider_key(self):
        env = {
            "MESSAGEINFRA_PROVIDER": "openai",
            "DEEPSEEK_API_KEY": "wrong-provider-key",
            "OPENAI_API_KEY": "openai-key",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
        assert cfg.provider.api_key == "openai-key"
        assert cfg.provider.model == ""

    def test_from_env_does_not_misassign_another_provider_key(self):
        env = {
            "MESSAGEINFRA_PROVIDER": "openai",
            "DEEPSEEK_API_KEY": "deepseek-only",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env(env_file="/nonexistent/.env")
        assert cfg.provider.api_key == ""

    def test_explicit_deepseek_policy_override_wins_over_env(self):
        with patch.dict(
            os.environ,
            {"MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY": "true"},
            clear=True,
        ):
            cfg = Config.from_env(
                env_file="/nonexistent/.env",
                deepseek_offpeak_only=False,
            )
        assert cfg.deepseek_offpeak_only is False

    def test_from_env_strips_unquoted_inline_comments(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "\n".join([
                "MESSAGEINFRA_PROVIDER=openai # provider comment",
                "MESSAGEINFRA_API_KEY='sk#kept' # key comment",
                "MESSAGEINFRA_SERVER_KEY=   # required in production",
                "NEWSAPI_API_KEY= # optional source key",
            ])
        )

        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env(env_file=str(env_file))
            assert cfg.provider.name == "openai"
            assert cfg.provider.api_key == "sk#kept"
            assert os.environ["MESSAGEINFRA_SERVER_KEY"] == ""
            assert os.environ["NEWSAPI_API_KEY"] == ""

    def test_build_providers_empty(self):
        cfg = Config()
        providers = cfg.build_providers()
        # No API key set, so provider dict only has extra_providers (empty)
        assert providers == {}

    def test_build_providers_with_key(self):
        cfg = Config(provider=ProviderConfig(name="openai", api_key="sk-123"))
        providers = cfg.build_providers()
        assert providers["openai"] == "sk-123"

    def test_build_providers_with_extras(self):
        cfg = Config(
            provider=ProviderConfig(name="openai", api_key="sk-1"),
            extra_providers={"anthropic": "sk-2"},
        )
        providers = cfg.build_providers()
        assert providers["openai"] == "sk-1"
        assert providers["anthropic"] == "sk-2"


# ---------------------------------------------------------------------------
# Dedup detection via content_hash
# ---------------------------------------------------------------------------


class TestDedupLogic:
    def test_identical_content_same_hash(self):
        a = InfoItem(source="s1", content="exact same text here")
        b = InfoItem(source="s2", content="exact same text here")
        assert a.content_hash == b.content_hash

    def test_different_content_different_hash(self):
        a = InfoItem(source="s", content="alpha")
        b = InfoItem(source="s", content="beta")
        assert a.content_hash != b.content_hash

    async def test_dedup_query_in_storage(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item1 = make_processed_item(content="Breaking: major event")
            item2 = make_processed_item(content="Breaking: major event")
            await store.save_item(item1)
            await store.save_item(item2)

            dupes = await store.find_by_hash(item1.original.content_hash)
            assert len(dupes) == 2

    async def test_no_dupes_when_content_differs(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item1 = make_processed_item(content="unique content A")
            item2 = make_processed_item(content="unique content B")
            await store.save_item(item1)
            await store.save_item(item2)

            dupes_a = await store.find_by_hash(item1.original.content_hash)
            dupes_b = await store.find_by_hash(item2.original.content_hash)
            assert len(dupes_a) == 1
            assert len(dupes_b) == 1


# ---------------------------------------------------------------------------
# Pipeline with partial filter output (missing indices)
# ---------------------------------------------------------------------------


class TestPartialAgentOutput:
    async def test_filter_output_missing_some_indices(self):
        """If the filter agent only returns decisions for some items, missing ones default to failed."""
        items = [make_item(content=f"item {i}") for i in range(3)]
        # Only return filter decision for index 0
        fo = FilterOutput(
            items=[FilterItemOutput(index=0, passed=True, score=0.9, reason="good")]
        )
        runtime = build_mock_runtime(
            filter_output=fo,
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = Pipeline(Config())
        p._runtime = runtime
        resp = await p.process(ProcessRequest(items=items))

        assert resp.results[0].filter_result.passed is True
        assert resp.results[1].filter_result.passed is False  # missing -> default
        assert resp.results[2].filter_result.passed is False

    async def test_score_exactly_at_threshold(self):
        """Score exactly 0.3 at the default threshold -- agent decides pass/fail."""
        items = [make_item()]
        fo = FilterOutput(
            items=[FilterItemOutput(index=0, passed=True, score=0.3, reason="borderline")]
        )
        runtime = build_mock_runtime(
            filter_output=fo,
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = Pipeline(Config())
        p._runtime = runtime
        resp = await p.process(ProcessRequest(items=items, filter_threshold=0.3))

        assert resp.results[0].filter_result.score == 0.3
        assert resp.results[0].filter_result.passed is True


class TestTopicInsightRelated:
    """topic_insights carry clickable source-message links (related)."""

    def test_topic_insight_related_defaults_empty(self):
        from messageinfra.models import TopicInsight

        ti = TopicInsight(topic="ai", summary="s")
        assert ti.related == []

    def test_topic_insight_round_trips_related_urls(self):
        from messageinfra.models import (
            BriefingOverview,
            RelatedItem,
            TopicInsight,
        )

        ti = TopicInsight(
            topic="agent safety",
            summary="s",
            related=[
                RelatedItem(
                    title="A new eval suite",
                    url="https://example.com/a",
                    source="arxiv",
                )
            ],
        )
        briefing = BriefingOverview(topic_insights=[ti])

        # Survives JSON serialization (the form the API/dashboard consume).
        dumped = briefing.model_dump()
        rel = dumped["topic_insights"][0]["related"]
        assert rel == [
            {"title": "A new eval suite", "url": "https://example.com/a", "source": "arxiv"}
        ]

        # And round-trips back into the typed model.
        rebuilt = BriefingOverview.model_validate(dumped)
        assert rebuilt.topic_insights[0].related[0].url == "https://example.com/a"

    def test_legacy_briefing_without_related_still_loads(self):
        """Older cached briefings have no `related` key -- must not break."""
        from messageinfra.models import BriefingOverview

        legacy = {"topic_insights": [{"topic": "ai", "summary": "s"}]}
        b = BriefingOverview.model_validate(legacy)
        assert b.topic_insights[0].related == []


# ---------------------------------------------------------------------------
# Source adapter abstract base
# ---------------------------------------------------------------------------


class TestSourceBase:
    def test_cannot_instantiate_abstract_source(self):
        from messageinfra.sources.base import Source
        with pytest.raises(TypeError):
            Source()

    async def test_default_close_is_noop(self):
        from messageinfra.sources.base import Source

        class DummySource(Source):
            @property
            def name(self) -> str:
                return "dummy"

            async def fetch(self):
                return []

        src = DummySource()
        await src.close()  # should not raise

    def test_source_error_is_exception(self):
        from messageinfra.sources.base import SourceError
        err = SourceError("something broke")
        assert str(err) == "something broke"
        assert isinstance(err, Exception)
