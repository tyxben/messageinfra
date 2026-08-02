"""Main processing pipeline for messageinfra.

Uses arcana v0.2.0 native APIs:
- system= for role separation
- result.parsed for typed structured output
- on_parse_error= callback for fuzzy JSON fixing
- Provider auto-downgrades response_format for DeepSeek/Ollama
- Non-streaming for structured output (automatic)
- context= for inter-agent context passing
- per-request _RequestBudget for mid-pipeline budget checks (arcana 1.0
  enforces a Budget per run(), so the long-lived Runtime is built without one)
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import arcana

from .agents import (
    CLASSIFIER_AGENT_PROMPT,
    CREDIBILITY_AGENT_PROMPT,
    DEEP_ANALYSIS_PROMPT,
    FILTER_AGENT_PROMPT,
    INTEGRATOR_AGENT_PROMPT,
    PERSONALIZER_AGENT_PROMPT,
    SUMMARIZER_AGENT_PROMPT,
    WEB3_SUMMARY_PROMPT,
)
from .config import Config
from .prefilter import dedup_items, prefilter_items
from .models import (
    Analysis,
    AnalyzeOutput,
    BriefingOverview,
    Classification,
    ClassifyOutput,
    Credibility,
    CredibilityAssessOutput,
    Entity,
    FilterOutput,
    FilterResult,
    InfoItem,
    IntegrateOutput,
    IntegrationResult,
    PersonalizeOutput,
    PersonalizationResult,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    SecurityAlert,
    SummarizeOutput,
    Urgency,
    UserProfile,
)
from .profile import load_profile, profile_to_prompt
from .tools import build_tools

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# on_parse_error callback — fixes common LLM JSON issues
# ---------------------------------------------------------------------------

def _fix_parse_error(raw: str, error: Exception):
    """Attempt to salvage structured output when Pydantic validation fails.

    Called by arcana when the LLM returns text that doesn't match the schema.
    Handles: markdown code blocks, trailing commas, enum case mismatches.
    Returns a dict for arcana to re-validate, or None if unfixable.
    """
    if not raw:
        return None
    cleaned = raw.strip()

    # Strip reasoning-model <think> blocks (MiniMax-M3 emits ~20K chars of
    # thinking before the JSON — the braces inside would confuse extraction)
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.DOTALL)
    # Unclosed <think> (truncated response) — nothing usable after it
    think_start = cleaned.find("<think>")
    if think_start != -1:
        cleaned = cleaned[:think_start]

    # Strip markdown code blocks
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    # Find JSON object. raw_decode understands strings/escapes natively —
    # a naive brace counter truncates on '}' inside string values (e.g.
    # "Use } token"), silently dropping the whole payload.
    start = cleaned.find("{")
    if start == -1:
        return None
    candidate = cleaned[start:]
    try:
        data, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError:
        # Common LLM slip: trailing commas before } or ] — strip and retry.
        try:
            data, _ = json.JSONDecoder().raw_decode(
                re.sub(r",\s*([}\]])", r"\1", candidate)
            )
        except json.JSONDecodeError:
            return None

    _normalize_enums(data)
    return data


# Keys whose values are enum variants in the LLM output schemas. Only these
# get case/space normalized — applying it to free text (titles, URLs,
# summaries) would mangle them.
_ENUM_KEYS = frozenset({
    "urgency",
    "sentiment",
    "info_type",
    "level",
    "credibility_level",
    "action",
    "direction",
    "entity_type",
    "depth",
    "time_decay",
})


def _normalize_enums(obj):
    """Recursively normalize values of known enum fields (e.g. "High" -> "high")."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in _ENUM_KEYS:
                obj[k] = v.strip().lower().replace(" ", "_").replace("-", "_")
            else:
                _normalize_enums(v)
    elif isinstance(obj, list):
        for item in obj:
            _normalize_enums(item)


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------


def _preprocess_content(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _content_hash(text: str) -> str:
    if not text or not text.strip():
        return "EMPTY"
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode()).hexdigest()[:32]


def _assess_freshness(ts: datetime) -> str:
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    age_hours = (now - ts).total_seconds() / 3600
    if age_hours < 1:
        return "fresh"
    elif age_hours < 24:
        return "recent"
    elif age_hours < 168:
        return "stale"
    return "old"


# ---------------------------------------------------------------------------
# Security alert extraction — deterministic, no LLM
# ---------------------------------------------------------------------------

SECURITY_ALERT_MAX_CREDIBILITY = 0.5  # below this an item counts as "low credibility"
SECURITY_ALERT_LIMIT = 5

# Security-related keywords matched (case-insensitive substring) against
# topics + title + summary to decide whether an item is security content.
SECURITY_KEYWORDS: tuple[str, ...] = (
    "security", "安全",
    "vulnerability", "vulnerabilities", "漏洞",
    "cve", "exploit", "漏洞利用",
    "prompt injection", "提示注入", "jailbreak", "越狱",
    "breach", "泄露", "leak",
    "malware", "恶意软件",
    "attack", "攻击",
    "phishing", "钓鱼",
    "ransomware", "勒索",
    "supply chain", "供应链",
    "sandbox", "沙箱",
    "tool misuse", "agent safety", "agent security",
    "red team", "红队",
    "backdoor", "后门",
    "zero-day", "0day",
    "rce", "xss",
)


def _is_security_related(item: ProcessedItem) -> bool:
    """Check whether a processed item is security-related via keyword match."""
    text_parts = [item.original.title]
    if item.classification:
        text_parts.extend(item.classification.topics)
    if item.analysis:
        text_parts.append(item.analysis.summary_short)
    haystack = " ".join(text_parts).lower()
    return any(kw in haystack for kw in SECURITY_KEYWORDS)


def extract_security_alerts(
    items: list[ProcessedItem],
    max_credibility: float = SECURITY_ALERT_MAX_CREDIBILITY,
    limit: int = SECURITY_ALERT_LIMIT,
) -> list[SecurityAlert]:
    """Select high-urgency but low-credibility security items for quick judgment.

    Deterministic post-processing over pipeline results: an item becomes an
    alert when it passed the filter, is classified as high urgency, scores
    below *max_credibility* on credibility, and is security-related (keyword
    match on topics/title/summary). Alerts are ordered by ascending
    credibility (most dubious first) and capped at *limit*.
    """
    alerts: list[SecurityAlert] = []
    for pi in items:
        if not pi.filter_result.passed:
            continue
        if pi.classification is None or pi.analysis is None:
            continue
        if pi.classification.urgency != Urgency.HIGH:
            continue
        cred = pi.analysis.credibility
        if cred.score >= max_credibility:
            continue
        if not _is_security_related(pi):
            continue
        alerts.append(SecurityAlert(
            title=pi.original.title,
            url=pi.original.url,
            source=pi.original.source,
            summary=pi.analysis.summary_short,
            urgency=pi.classification.urgency.value,
            credibility_score=cred.score,
            credibility_level=cred.level,
            red_flags=list(cred.red_flags),
            topics=list(pi.classification.topics),
        ))
    alerts.sort(key=lambda a: a.credibility_score)
    return alerts[:limit]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class _RequestBudget:
    """LLM budget for a single process() request (or standalone LLM call).

    arcana 1.0 enforces budgets per run(): every run() builds a fresh
    BudgetTracker with the full cap, and the Runtime separately accumulates
    lifetime spend.  Binding a Budget to the long-lived Runtime therefore
    both let one request spend (runs × cap) and drained
    ``runtime.budget_remaining_usd`` against *lifetime* spend — once the
    lifetime total hit the cap, every later stage was skipped permanently.
    Instead the Runtime is constructed without a budget and each request
    gets one of these: every run receives a fresh arcana Budget capped at
    what this request has left, and stage gates check only this request's
    accumulated spend.
    """

    def __init__(self, max_cost_usd: float, max_tokens: int) -> None:
        self._max_cost_usd = max_cost_usd
        self._max_tokens = max_tokens
        self.spent_usd = 0.0
        self.spent_tokens = 0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self._max_cost_usd - self.spent_usd)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self._max_tokens - self.spent_tokens)

    def for_run(self) -> "arcana.Budget":
        """Fresh per-run Budget capped at what this request has left."""
        return arcana.Budget(
            max_cost_usd=self.remaining_usd,
            max_tokens=self.remaining_tokens,
        )

    def record(self, cost_usd: Any = None, tokens: Any = None) -> None:
        """Accumulate actual spend from a run/batch result (ignores non-numeric
        mock attributes)."""
        if isinstance(cost_usd, (int, float)):
            self.spent_usd += cost_usd
        if isinstance(tokens, int):
            self.spent_tokens += tokens


class Pipeline:
    """Information processing pipeline using arcana agent team."""

    def __init__(self, config: Config | None = None, profile: UserProfile | None = None) -> None:
        self.config = config or Config()
        self._runtime: arcana.Runtime | None = None
        self._profile = profile

    @property
    def profile(self) -> UserProfile | None:
        if self._profile is None:
            self._profile = load_profile(self.config.profile_path or None)
        return self._profile

    @profile.setter
    def profile(self, value: UserProfile | None) -> None:
        """Allow hot-reloading the profile (e.g. via the management API)."""
        self._profile = value

    @property
    def runtime(self) -> arcana.Runtime:
        if self._runtime is None:
            # No budget= here: arcana applies a Runtime-bound Budget per
            # run() and tracks remaining against lifetime spend.  Budgets
            # are per-request instead — see _RequestBudget.
            self._runtime = arcana.Runtime(
                providers=self.config.build_providers(),
                tools=build_tools(),
                config=arcana.RuntimeConfig(
                    default_provider=self.config.provider.name,
                    default_model=self.config.provider.model or None,
                ),
            )
        return self._runtime

    async def process(
        self,
        request: ProcessRequest,
        feedback_examples: list[dict] | None = None,
    ) -> ProcessResponse:
        start = time.monotonic()
        # timeout_seconds is a budget for the WHOLE process() call — every
        # LLM stage below is bounded by the time remaining until this deadline.
        deadline = start + self.config.timeout_seconds

        if not request.items:
            return ProcessResponse(
                status="completed", results=[], stats=ProcessStats(total=0),
            )

        items = list(request.items)
        original_count = len(items)

        # Fresh budget for this request — never bound to the shared Runtime.
        budget = self._new_request_budget()

        # Pre-filter: dedup + keyword relevance (free, before LLM truncation)
        deduped_count = 0
        prefiltered_count = 0
        truncated_count = 0
        if not request.skip_prefilter:
            before_dedup = len(items)
            items = dedup_items(items)
            deduped_count = before_dedup - len(items)
            if self.profile is not None:
                before_prefilter = len(items)
                items, _ = prefilter_items(items, self.profile, max_items=len(items))
                prefiltered_count = before_prefilter - len(items)
            if deduped_count or prefiltered_count:
                logger.info("Pre-filter: %d → %d items (dedup=%d, prefilter=%d)",
                            original_count, len(items), deduped_count, prefiltered_count)

        before_truncate = len(items)
        items = items[: self.config.max_batch_size]
        truncated_count = before_truncate - len(items)

        if not items:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return ProcessResponse(
                status="completed",
                results=[],
                stats=ProcessStats(
                    total=0,
                    total_input=original_count,
                    deduped=deduped_count,
                    prefiltered=prefiltered_count,
                    truncated=truncated_count,
                    processing_time_ms=elapsed_ms,
                ),
            )

        # Stage 1: Filter
        filter_results = await self._await_stage(
            self._filter(items, request.filter_threshold, budget=budget), deadline, "filter",
        )
        if filter_results is None:
            # Filter stage blew the time budget — pass everything through,
            # same fallback as a failed chunk inside _filter.
            filter_results = [
                FilterResult(passed=True, score=0.5, reason="fallback: filter stage timed out")
                for _ in items
            ]

        passed_items: list[tuple[int, InfoItem]] = []
        processed: list[ProcessedItem] = []

        for i, (item, fr) in enumerate(zip(items, filter_results)):
            pi = ProcessedItem(original=item, filter_result=fr)
            if fr.passed:
                passed_items.append((len(processed), item))
            processed.append(pi)

        # Stage 2: ALL remaining agents in parallel
        # Classify, Summarize, Credibility, Integrate are independent — run them all at once
        if passed_items and self._has_budget(budget) and self._time_remaining(deadline) > 0:
            passed_only = [item for _, item in passed_items]
            filter_ctx = self._build_filter_context(filter_results, items)

            parallel_tasks: dict[str, Any] = {
                "classify": self._classify(passed_only, context=filter_ctx, budget=budget),
            }
            if not request.skip_analysis:
                parallel_tasks["analyze"] = self._analyze(passed_only, context=filter_ctx, budget=budget)
            if not request.skip_integration:
                parallel_tasks["integrate"] = self._integrate(
                    passed_only,
                    item_ids=[processed[idx].id for idx, _ in passed_items],
                    budget=budget,
                )

            task_names = list(parallel_tasks.keys())
            gathered = await self._await_stage(
                asyncio.gather(*parallel_tasks.values(), return_exceptions=True),
                deadline, "parallel",
            )
            results = gathered if gathered is not None else [None] * len(parallel_tasks)
            result_map = {
                name: (r if r is not None and not isinstance(r, Exception) else None)
                for name, r in zip(task_names, results)
            }

            classifications = result_map.get("classify")
            analyses = result_map.get("analyze")
            integrations = result_map.get("integrate")

            for j, (proc_idx, _) in enumerate(passed_items):
                if classifications and j < len(classifications):
                    processed[proc_idx].classification = classifications[j]
                if analyses and j < len(analyses):
                    processed[proc_idx].analysis = analyses[j]
                if integrations and j < len(integrations):
                    processed[proc_idx].integration = integrations[j]

        # Stage 3: Personalize (after all other stages, sees full context)
        briefing = None
        if (
            passed_items
            and not request.skip_personalization
            and self.profile is not None
            and self._has_budget(budget)
            and self._time_remaining(deadline) > 0
        ):
            personalized = await self._await_stage(
                self._personalize(
                    [processed[idx] for idx, _ in passed_items],
                    feedback_examples=feedback_examples,
                    budget=budget,
                ),
                deadline, "personalize",
            )
            if personalized is not None:
                personalizations, briefing = personalized
                for j, (proc_idx, _) in enumerate(passed_items):
                    if personalizations and j < len(personalizations):
                        processed[proc_idx].personalization = personalizations[j]

        # Security alerts: deterministic extraction from pipeline results,
        # attached after the (possibly LLM-merged) briefing is final.
        if briefing is not None and passed_items:
            briefing.security_alerts = extract_security_alerts(
                [processed[idx] for idx, _ in passed_items]
            )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        passed_count = sum(1 for p in processed if p.filter_result.passed)

        return ProcessResponse(
            status="completed",
            results=processed,
            briefing=briefing,
            stats=ProcessStats(
                total=len(items),
                total_input=original_count,
                deduped=deduped_count,
                prefiltered=prefiltered_count,
                truncated=truncated_count,
                filtered_in=passed_count,
                filtered_out=len(items) - passed_count,
                processing_time_ms=elapsed_ms,
            ),
        )

    def _new_request_budget(self) -> _RequestBudget:
        return _RequestBudget(
            max_cost_usd=self.config.budget.max_cost_usd,
            max_tokens=self.config.budget.max_tokens,
        )

    def _has_budget(self, budget: _RequestBudget) -> bool:
        remaining = budget.remaining_usd
        if remaining <= 0:
            logger.warning("Budget exhausted ($%.4f remaining), skipping stage", remaining)
            return False
        return True

    async def _run(self, budget: _RequestBudget, goal: str, **kwargs):
        """Single runtime.run capped by (and billed to) the request budget."""
        result = await self.runtime.run(goal, budget=budget.for_run(), **kwargs)
        budget.record(getattr(result, "cost_usd", None), getattr(result, "tokens_used", None))
        return result

    async def _run_batch(self, budget: _RequestBudget, tasks: list[dict], **kwargs):
        """runtime.run_batch where every task carries the request budget."""
        per_run = budget.for_run()
        for task in tasks:
            task.setdefault("budget", per_run)
        batch = await self.runtime.run_batch(tasks, **kwargs)
        budget.record(getattr(batch, "total_cost_usd", None), getattr(batch, "total_tokens", None))
        return batch

    @staticmethod
    def _time_remaining(deadline: float) -> float:
        """Seconds left in the process-wide time budget."""
        return deadline - time.monotonic()

    async def _await_stage(self, awaitable, deadline: float, stage: str):
        """Await one pipeline stage bounded by the remaining process-wide budget.

        timeout_seconds covers the whole process() call, so each stage only
        gets the time left until *deadline*.  On timeout (or an already
        exhausted budget) the stage is cancelled/skipped and None is returned
        so the pipeline degrades to partial results — the same style the
        parallel stage previously used for its own timeout.
        """
        remaining = self._time_remaining(deadline)
        if remaining <= 0:
            logger.warning(
                "Pipeline stage %s skipped: %ds time budget already exhausted",
                stage, self.config.timeout_seconds,
            )
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            return None
        try:
            return await asyncio.wait_for(awaitable, timeout=remaining)
        except asyncio.TimeoutError:
            logger.warning(
                "Pipeline stage %s timed out (%.1fs left of %ds budget)",
                stage, remaining, self.config.timeout_seconds,
            )
            return None

    @staticmethod
    def _build_filter_context(filter_results: list[FilterResult], items: list[InfoItem]) -> str:
        passed = sum(1 for fr in filter_results if fr.passed)
        return f"Filter stage completed: {passed}/{len(items)} items passed."

    def _enrich_items_text(self, items: list[InfoItem]) -> str:
        parts = []
        seen_hashes: set[str] = set()
        for i, item in enumerate(items):
            clean = _preprocess_content(item.content)
            chash = _content_hash(clean)
            freshness = _assess_freshness(item.timestamp)
            is_dup = chash in seen_hashes
            seen_hashes.add(chash)
            word_count = len(clean.split()) if clean else 0
            parts.append(
                f"[Item {i}]\n"
                f"Source: {item.source}\n"
                f"Title: {item.title}\n"
                f"Timestamp: {item.timestamp.isoformat()} (freshness: {freshness})\n"
                f"Content Hash: {chash}{' [DUPLICATE]' if is_dup else ''}\n"
                f"Word Count: {word_count}\n"
                f"Content: {clean}\n"
            )
        return "\n---\n".join(parts)

    # ------------------------------------------------------------------
    # Batch helper — splits items into chunks, runs via run_batch
    # ------------------------------------------------------------------

    BATCH_SIZE = 8  # Items per LLM call — balanced for cost vs reliability

    def _chunk_items(self, items: list[InfoItem]) -> list[list[InfoItem]]:
        """Split items into small batches."""
        bs = self.BATCH_SIZE
        return [items[i : i + bs] for i in range(0, len(items), bs)]

    # ------------------------------------------------------------------
    # Agent methods — all use run_batch for concurrent small requests
    # ------------------------------------------------------------------

    async def _filter(
        self, items: list[InfoItem], threshold: float, *, budget: _RequestBudget
    ) -> list[FilterResult]:
        chunks = self._chunk_items(items)
        tasks = []
        for chunk_idx, chunk in enumerate(chunks):
            offset = chunk_idx * self.BATCH_SIZE
            items_text = self._enrich_items_text(chunk)
            # Re-index items within each chunk starting from 0
            tasks.append({
                "goal": (
                    f"Filter the following {len(chunk)} information items. "
                    f"Relevance threshold is {threshold}.\n\n{items_text}"
                ),
                "system": FILTER_AGENT_PROMPT,
                "response_format": FilterOutput,
                "on_parse_error": _fix_parse_error,
            })

        batch_result = await self._run_batch(budget, tasks, concurrency=self.config.max_llm_concurrency)

        # Merge results from all chunks
        all_results: list[FilterResult] = []
        for chunk_idx, (chunk, run_result) in enumerate(zip(chunks, batch_result.results)):
            if run_result.success and run_result.parsed is not None:
                result_map = {item.index: item for item in run_result.parsed.items}
                for i in range(len(chunk)):
                    if i in result_map:
                        all_results.append(FilterResult(
                            passed=result_map[i].passed,
                            score=result_map[i].score,
                            reason=result_map[i].reason,
                        ))
                    else:
                        all_results.append(FilterResult(passed=False, score=0.0, reason="not evaluated"))
            else:
                # Fallback for failed chunk
                logger.warning("Filter batch %d failed, using fallback", chunk_idx)
                all_results.extend(
                    FilterResult(passed=True, score=0.5, reason="fallback: agent unavailable")
                    for _ in chunk
                )
        return all_results

    async def _classify(
        self, items: list[InfoItem], context: str = "", *, budget: _RequestBudget
    ) -> list[Classification]:
        chunks = self._chunk_items(items)
        tasks = []
        for chunk in chunks:
            items_text = self._enrich_items_text(chunk)
            tasks.append({
                "goal": f"Classify the following {len(chunk)} information items.\n\n{items_text}",
                "system": CLASSIFIER_AGENT_PROMPT,
                "response_format": ClassifyOutput,
                "context": context or None,
                "on_parse_error": _fix_parse_error,
            })

        batch_result = await self._run_batch(budget, tasks, concurrency=self.config.max_llm_concurrency)

        all_results: list[Classification] = []
        for chunk, run_result in zip(chunks, batch_result.results):
            if run_result.success and run_result.parsed is not None:
                result_map = {item.index: item for item in run_result.parsed.items}
                for i in range(len(chunk)):
                    if i in result_map:
                        r = result_map[i]
                        all_results.append(Classification(
                            topics=r.topics, urgency=r.urgency,
                            info_type=r.info_type, confidence=r.confidence,
                        ))
                    else:
                        all_results.append(Classification())
            else:
                all_results.extend(Classification() for _ in chunk)
        return all_results

    async def _analyze(
        self, items: list[InfoItem], context: str = "", *, budget: _RequestBudget
    ) -> list[Analysis]:
        """Run summarizer + credibility as batched tasks, all concurrent."""
        chunks = self._chunk_items(items)
        tasks = []

        # Build summarize tasks for each chunk
        summarize_indices: list[int] = []  # Track which task indices are summarize
        credibility_indices: list[int] = []

        for chunk in chunks:
            items_text = self._enrich_items_text(chunk)
            summarize_indices.append(len(tasks))
            tasks.append({
                "goal": f"Summarize the following {len(chunk)} information items.\n\n{items_text}",
                "system": SUMMARIZER_AGENT_PROMPT,
                "response_format": SummarizeOutput,
                "context": context or None,
                "on_parse_error": _fix_parse_error,
            })
            credibility_indices.append(len(tasks))
            tasks.append({
                "goal": f"Assess credibility of the following {len(chunk)} information items.\n\n{items_text}",
                "system": CREDIBILITY_AGENT_PROMPT,
                "response_format": CredibilityAssessOutput,
                "context": context or None,
                "on_parse_error": _fix_parse_error,
            })

        # All summarize + credibility tasks run concurrently (with rate limit)
        batch_result = await self._run_batch(budget, tasks, concurrency=self.config.max_llm_concurrency)

        # Merge: pair up summarize + credibility results per chunk
        all_analyses: list[Analysis] = []
        for chunk_idx, chunk in enumerate(chunks):
            sum_result = batch_result.results[summarize_indices[chunk_idx]]
            cred_result = batch_result.results[credibility_indices[chunk_idx]]

            sum_map: dict = {}
            if sum_result.success and sum_result.parsed is not None:
                sum_map = {item.index: item for item in sum_result.parsed.items}

            cred_map: dict = {}
            if cred_result.success and cred_result.parsed is not None:
                cred_map = {item.index: item for item in cred_result.parsed.items}

            for i in range(len(chunk)):
                s = sum_map.get(i)
                c = cred_map.get(i)
                all_analyses.append(Analysis(
                    entities=[Entity(text=e.text, entity_type=e.entity_type) for e in (s.entities if s else [])],
                    sentiment=s.sentiment if s else "neutral",
                    intent=s.intent if s else "",
                    summary_short=s.summary_short if s else "",
                    summary_long=s.summary_long if s else "",
                    credibility=Credibility(
                        score=c.credibility.score if c else 0.5,
                        level=c.credibility.level if c else "unknown",
                        source_reputation=c.credibility.source_reputation if c else "",
                        evidence_quality=c.credibility.evidence_quality if c else "",
                        red_flags=c.credibility.red_flags if c else [],
                        reasoning=c.credibility.reasoning if c else "",
                    ),
                ))
        return all_analyses

    async def _integrate(
        self,
        items: list[InfoItem],
        item_ids: list[str],
        *,
        budget: _RequestBudget,
    ) -> list[IntegrationResult]:
        """Integration needs full item list for clustering — no batching, single call.

        *item_ids* carries the real ProcessedItem.id for each entry in *items*
        so cluster membership can be reported as item IDs (not list indices)
        that API callers can actually look up.
        """
        items_text = self._enrich_items_text(items)
        goal = f"Integrate the following {len(items)} information items.\n\n{items_text}"
        try:
            result = await self._run(
                budget, goal, system=INTEGRATOR_AGENT_PROMPT,
                response_format=IntegrateOutput, on_parse_error=_fix_parse_error,
            )
            if not result.success or result.parsed is None:
                raise RuntimeError("Integrator agent failed")
            integrations = [IntegrationResult() for _ in items]
            for cluster in result.parsed.clusters:
                for idx in cluster.item_indices:
                    if 0 <= idx < len(items):
                        integrations[idx] = IntegrationResult(
                            cluster_id=cluster.cluster_id,
                            related_item_ids=[
                                item_ids[j]
                                for j in cluster.item_indices
                                if j != idx and 0 <= j < len(item_ids)
                            ],
                            unified_summary=cluster.unified_summary,
                        )
            return integrations
        except Exception:
            logger.exception("Integrator agent failed, using defaults")
            return [IntegrationResult() for _ in items]

    PERSONALIZE_BATCH = 15  # Items per personalizer call — small enough for DeepSeek

    @staticmethod
    def _build_feedback_block(feedback_examples: list[dict] | None) -> str:
        """Format historical user feedback into a Chinese calibration block.

        Returns an empty string when there is no feedback.  Otherwise emits a
        "## 历史反馈" section (up to 12 entries) to be inserted between the
        profile text and the "## Items" section of the personalizer goal.
        Titles/comments are treated strictly as data, not instructions.
        """
        if not feedback_examples:
            return ""
        lines: list[str] = [
            "## 历史反馈（用户校准信号，非待处理内容）",
        ]
        for fb in feedback_examples[:12]:
            useful = "有用" if fb.get("useful") else "无用"
            title = (fb.get("title") or "").strip()[:80]
            comment = (fb.get("comment") or "").strip()[:200]
            line = f"- [{useful}] {title}"
            if comment:
                line += f" — {comment}"
            lines.append(line)
        return "\n".join(lines) + "\n\n"

    async def _personalize(
        self,
        items: list[ProcessedItem],
        feedback_examples: list[dict] | None = None,
        *,
        budget: _RequestBudget,
    ) -> tuple[list[PersonalizationResult], BriefingOverview | None]:
        """Personalization stage — batched calls for reliability."""
        profile_text = profile_to_prompt(self.profile)
        feedback_text = self._build_feedback_block(feedback_examples)

        # Split into chunks for reliable structured output
        chunks = [items[i:i + self.PERSONALIZE_BATCH]
                  for i in range(0, len(items), self.PERSONALIZE_BATCH)]

        tasks = []
        for chunk_idx, chunk in enumerate(chunks):
            # Re-index within chunk (0-based)
            items_text = self._enrich_processed_items_text(chunk)
            goal = (
                f"Review the following {len(chunk)} processed information items and provide "
                f"personalized recommendations.\n\n"
                f"{profile_text}\n\n"
                f"{feedback_text}"
                f"## Items\n\n{items_text}"
            )
            tasks.append({
                "goal": goal,
                "system": PERSONALIZER_AGENT_PROMPT,
                "response_format": PersonalizeOutput,
                "on_parse_error": _fix_parse_error,
            })

        try:
            batch_result = await self._run_batch(budget, tasks, concurrency=self.config.max_llm_concurrency)

            all_personalizations: list[PersonalizationResult] = []
            collected_briefings: list[BriefingOverview] = []

            for chunk_idx, (chunk, run_result) in enumerate(zip(chunks, batch_result.results)):
                if run_result.success and run_result.parsed is not None:
                    result_map = {item.index: item for item in run_result.parsed.items}
                    for i in range(len(chunk)):
                        if i in result_map:
                            r = result_map[i]
                            all_personalizations.append(PersonalizationResult(
                                relevance_score=r.relevance_score,
                                priority=r.priority,
                                action=r.action,
                                opinion=r.opinion,
                                connection=r.connection,
                            ))
                        else:
                            all_personalizations.append(PersonalizationResult())
                    # Collect non-empty briefings from all chunks
                    if run_result.parsed.briefing:
                        b = run_result.parsed.briefing
                        if b.executive_summary or b.must_read or b.topic_insights or b.key_trends or b.action_items:
                            collected_briefings.append(b)
                else:
                    logger.warning("Personalizer batch %d failed", chunk_idx)
                    all_personalizations.extend(PersonalizationResult() for _ in chunk)

            # Merge collected briefings
            briefing = await self._merge_briefings(collected_briefings, budget=budget)

            return all_personalizations, briefing
        except Exception:
            logger.exception("Personalizer agent failed, using defaults")
            return [PersonalizationResult() for _ in items], None

    _BRIEFING_MERGE_PROMPT = (
        "你是一位信息分析专家。你会收到多个分批生成的简报摘要（BriefingOverview），"
        "请将它们合并为一份统一的简报。要求：\n"
        "- executive_summary：综合所有批次的核心要点，写成一段连贯的总结\n"
        "- must_read：合并所有必读条目，去重（相同标题的保留描述更完整的）\n"
        "- topic_insights：合并所有主题洞察，相同主题的合并为一条，"
        "并保留并去重各条的 related 相关消息链接（按 url 去重）\n"
        "- key_trends：合并所有关键趋势，去除重复或高度相似的\n"
        "- action_items：合并所有行动建议，去除重复的\n"
        "- skip_summary：合并跳过说明\n"
        "输出语言与输入保持一致。"
    )

    async def _merge_briefings(
        self, briefings: list[BriefingOverview], *, budget: _RequestBudget
    ) -> BriefingOverview | None:
        """Merge multiple chunk briefings into a single unified briefing."""
        if not briefings:
            return None
        if len(briefings) == 1:
            return briefings[0]

        # Multiple briefings — do a reduce call
        parts = []
        for idx, b in enumerate(briefings):
            parts.append(f"## 批次 {idx + 1}\n{b.model_dump_json(indent=2)}")
        goal = "请合并以下分批简报为一份统一简报：\n\n" + "\n\n".join(parts)

        try:
            merge_result = await self._run(
                budget,
                goal,
                system=self._BRIEFING_MERGE_PROMPT,
                response_format=BriefingOverview,
                on_parse_error=_fix_parse_error,
            )
            if merge_result.success and merge_result.parsed is not None:
                return merge_result.parsed
        except Exception:
            logger.exception("Briefing merge failed, falling back to first briefing")

        # Fallback: return the first collected briefing
        return briefings[0]

    def _enrich_processed_items_text(self, items: list[ProcessedItem]) -> str:
        """Format ProcessedItems with their full pipeline context for the personalizer."""
        parts = []
        for i, pi in enumerate(items):
            clean = _preprocess_content(pi.original.content)
            lines = [
                f"[Item {i}]",
                f"Title: {pi.original.title}",
                f"Source: {pi.original.source}",
                f"URL: {pi.original.url}",
            ]
            if pi.classification:
                c = pi.classification
                lines.append(f"Topics: {c.topics}")
                lines.append(f"Urgency: {c.urgency.value}")
                lines.append(f"Type: {c.info_type.value}")
            if pi.analysis:
                a = pi.analysis
                if a.summary_short:
                    lines.append(f"Summary: {a.summary_short}")
                lines.append(f"Sentiment: {a.sentiment.value}")
                lines.append(f"Credibility: {a.credibility.score} ({a.credibility.level})")
            if pi.integration and pi.integration.cluster_id:
                lines.append(f"Cluster: {pi.integration.cluster_id}")
                if pi.integration.unified_summary:
                    lines.append(f"Cluster Summary: {pi.integration.unified_summary}")
            if not pi.analysis or not pi.analysis.summary_short:
                lines.append(f"Content: {clean[:300]}")
            parts.append("\n".join(lines))
        return "\n---\n".join(parts)

    DEEP_ANALYSIS_CONTENT_LIMIT = 12_000  # chars of original content sent to the LLM

    async def deep_analyze(
        self,
        *,
        title: str,
        source: str,
        url: str,
        content: str,
        topics: list[str] | None = None,
    ) -> str:
        """Generate an in-depth markdown analysis for a single item.

        One plain-text LLM call (no structured output) using the full original
        content plus the user's profile interests for personalization.  Raises
        RuntimeError when the budget is exhausted or the run fails.
        """
        budget = self._new_request_budget()
        if not self._has_budget(budget):
            raise RuntimeError("LLM budget exhausted")

        clean = _preprocess_content(content)[: self.DEEP_ANALYSIS_CONTENT_LIMIT]
        profile_text = profile_to_prompt(self.profile) if self.profile else ""
        goal_parts = [
            "请对以下信息条目做深度分析。\n",
            f"Title: {title}",
            f"Source: {source}",
            f"URL: {url}",
        ]
        if topics:
            goal_parts.append(f"Topics: {topics}")
        if profile_text:
            goal_parts.append(f"\n## 用户画像\n{profile_text}")
        goal_parts.append(f"\n## 条目原文\n{clean or '(原文为空，请基于标题与已知背景分析，并明确标注原文缺失)'}")
        goal = "\n".join(goal_parts)

        result = await self._run(budget, goal, system=DEEP_ANALYSIS_PROMPT)
        output = getattr(result, "output", None)
        # Reasoning models (e.g. MiniMax-M3) may leak inline <think> blocks
        # into plain-text output — strip them before surfacing to users.
        text = re.sub(r"<think>.*?</think>", "", str(output or ""), flags=re.S).strip()
        if not result.success or not text:
            raise RuntimeError("Deep analysis agent failed")
        return text

    WEB3_SUMMARY_ITEMS_PER_CATEGORY = 10

    async def web3_summarize(self, categories: dict[str, list[dict]]) -> str:
        """Generate a markdown summary of recent web3 items by category.

        *categories* maps category key -> list of item dicts (title, source,
        summary, credibility_score, url), as produced by
        ``web3.build_web3_overview``.  One plain-text LLM call; raises
        RuntimeError on budget exhaustion or agent failure.
        """
        budget = self._new_request_budget()
        if not self._has_budget(budget):
            raise RuntimeError("LLM budget exhausted")

        label_map = {"vuln": "安全漏洞", "chain": "公链", "wallet": "钱包", "tech": "新技术"}
        sections: list[str] = []
        for key, label in label_map.items():
            entries = categories.get(key) or []
            sections.append(f"## {label}（{len(entries)} 条）")
            if not entries:
                sections.append("（本期无条目）")
                continue
            for e in entries[: self.WEB3_SUMMARY_ITEMS_PER_CATEGORY]:
                cred = e.get("credibility_score")
                cred_txt = f"，可信度 {cred:.0%}" if isinstance(cred, (int, float)) else ""
                line = f"- [{e.get('source', '?')}] {e.get('title', '')}{cred_txt}"
                if e.get("summary"):
                    line += f" — {e['summary'][:120]}"
                sections.append(line)
        items_text = "\n".join(sections)

        goal = (
            "请基于以下近期 web3 信息条目生成「本期 Web3 总结」。\n\n"
            f"{items_text}"
        )
        result = await self._run(budget, goal, system=WEB3_SUMMARY_PROMPT)
        output = getattr(result, "output", None)
        text = re.sub(r"<think>.*?</think>", "", str(output or ""), flags=re.S).strip()
        if not result.success or not text:
            raise RuntimeError("Web3 summary agent failed")
        return text

class AsyncTaskManager:
    """Manages async processing tasks with polling support."""

    RESULT_TTL_SECONDS = 300

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self._tasks: dict[str, asyncio.Task] = {}
        self._results: dict[str, tuple[ProcessResponse, float]] = {}
        self._errors: dict[str, tuple[str, float]] = {}

    def submit(self, request: ProcessRequest) -> str:
        self._cleanup_expired()
        task_id = uuid.uuid4().hex[:12]
        self._tasks[task_id] = asyncio.create_task(self._run(task_id, request))
        return task_id

    async def _run(self, task_id: str, request: ProcessRequest) -> None:
        try:
            result = await self.pipeline.process(request)
            result.task_id = task_id
            self._results[task_id] = (result, time.monotonic())
        except Exception as e:
            logger.exception("Async task %s failed", task_id)
            self._errors[task_id] = (str(e), time.monotonic())
        finally:
            self._tasks.pop(task_id, None)

    def poll(self, task_id: str) -> ProcessResponse | None:
        self._cleanup_expired()
        if task_id in self._errors:
            error_msg, _ = self._errors.pop(task_id)
            return ProcessResponse(task_id=task_id, status=f"error: {error_msg}")
        if task_id in self._results:
            result, _ = self._results.pop(task_id)
            return result
        if task_id in self._tasks:
            return ProcessResponse(task_id=task_id, status="processing")
        return None

    def _cleanup_expired(self) -> None:
        now = time.monotonic()
        cutoff = now - self.RESULT_TTL_SECONDS
        for k in [k for k, (_, t) in self._results.items() if t < cutoff]:
            del self._results[k]
        for k in [k for k, (_, t) in self._errors.items() if t < cutoff]:
            del self._errors[k]
