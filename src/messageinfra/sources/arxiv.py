"""ArXiv paper source — free structured API, no key needed."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone

import feedparser
import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

ARXIV_API = "https://export.arxiv.org/api/query"


class ArxivSource(BaseHTTPSource):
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
        timeout: int = 15,
    ) -> None:
        super().__init__(timeout=timeout, follow_redirects=True)
        self.query = query
        self.max_items = max_items

    @property
    def name(self) -> str:
        return f"arxiv:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            # ArXiv API requires ~3 s between requests to avoid 429
            await asyncio.sleep(3)

            resp = await self._request_with_retry(
                "GET",
                ARXIV_API,
                params={
                    "search_query": self.query,
                    "start": 0,
                    "max_results": self.max_items,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
        except Exception as e:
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
            ts = parse_date(None, "published", "updated", entry=entry)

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
                        "paper": True,
                    },
                )
            )

        return items

    @staticmethod
    def _clean_text(text: str) -> str:
        """Strip newlines and collapse whitespace."""
        return re.sub(r"\s+", " ", text).strip()
