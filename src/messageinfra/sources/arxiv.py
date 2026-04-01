"""ArXiv paper source — free structured API, no key needed."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import feedparser
import httpx

from ..models import InfoItem
from .base import Source, SourceError

ARXIV_API = "https://export.arxiv.org/api/query"


class ArxivSource(Source):
    """Fetch papers from ArXiv API (free, no key).

    Query examples:
        cat:cs.AI              — AI category
        cat:cs.LG              — Machine Learning
        cat:cs.CL              — Computation and Language (NLP)
        cat:cs.AI+OR+cat:cs.LG — multiple categories
        all:transformer+AND+all:attention — keyword search
    """

    def __init__(
        self,
        query: str = "cat:cs.AI",
        max_items: int = 20,
    ) -> None:
        self.query = query
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"arxiv:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15, follow_redirects=True)

            resp = await self._client.get(
                ARXIV_API,
                params={
                    "search_query": self.query,
                    "start": 0,
                    "max_results": self.max_items,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
            if resp.status_code == 429:
                raise SourceError("ArXiv API rate limited — wait a few seconds and retry")
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"ArXiv API failed: {e}") from e

        feed = feedparser.parse(resp.text)
        items: list[InfoItem] = []

        for entry in feed.entries:
            title = self._clean_text(entry.get("title", ""))
            abstract = self._clean_text(entry.get("summary", ""))

            # Find abs page URL and PDF URL from links
            url = entry.get("link", "")
            pdf_url = ""
            for link in entry.get("links", []):
                href = link.get("href", "")
                if link.get("type") == "text/html" or "/abs/" in href:
                    url = href
                if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                    pdf_url = href

            # Parse published datetime
            ts = self._parse_date(entry)

            # Authors
            authors = ", ".join(
                a.get("name", "") for a in entry.get("authors", [])
            )

            # Categories from tags
            categories = [
                tag["term"] for tag in entry.get("tags", []) if "term" in tag
            ]

            # Primary category
            primary_cat = ""
            if hasattr(entry, "arxiv_primary_category"):
                primary_cat = entry.arxiv_primary_category.get("term", "")

            # Extract arxiv_id from abs URL (e.g. http://arxiv.org/abs/2401.12345v1)
            arxiv_id = ""
            match = re.search(r"/abs/([^/]+?)(?:v\d+)?$", url)
            if match:
                arxiv_id = match.group(1)

            items.append(
                InfoItem(
                    source=self.name,
                    content=abstract,
                    title=title,
                    url=url,
                    timestamp=ts,
                    metadata={
                        "authors": authors,
                        "categories": categories,
                        "primary_category": primary_cat,
                        "pdf_url": pdf_url,
                        "arxiv_id": arxiv_id,
                    },
                )
            )

        return items

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _clean_text(text: str) -> str:
        """Strip newlines and collapse whitespace."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _parse_date(entry: dict) -> datetime:
        for field in ("published", "updated"):
            raw = entry.get(field)
            if raw:
                try:
                    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    return dt.astimezone(timezone.utc)
                except (ValueError, TypeError):
                    pass
        return datetime.now(timezone.utc)
