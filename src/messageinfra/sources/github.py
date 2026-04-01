"""GitHub source — trending repos and public events, no API key needed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

GH_API = "https://api.github.com"
GH_HEADERS = {
    "Accept": "application/vnd.github.v3+json",
    "User-Agent": "messageinfra/0.1",
}

INTERESTING_EVENTS = {
    "PushEvent",
    "CreateEvent",
    "ReleaseEvent",
    "WatchEvent",
    "ForkEvent",
    "PublicEvent",
}

EVENT_ACTIONS = {
    "PushEvent": "pushed to",
    "CreateEvent": "created",
    "ReleaseEvent": "released",
    "WatchEvent": "starred",
    "ForkEvent": "forked",
    "PublicEvent": "made public",
}


class GitHubSource(Source):
    """Fetch trending repos or public events from GitHub API (free, no key)."""

    def __init__(
        self,
        mode: str = "trending",
        language: str = "",
        max_items: int = 30,
    ) -> None:
        self.mode = mode
        self.language = language
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"github:{self.mode}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15, headers=GH_HEADERS)

            if self.mode == "trending":
                return await self._fetch_trending()
            elif self.mode == "events":
                return await self._fetch_events()
            else:
                raise SourceError(f"Unknown GitHub mode: {self.mode}")

        except httpx.HTTPError as e:
            raise SourceError(f"GitHub API failed: {e}") from e

    async def _fetch_trending(self) -> list[InfoItem]:
        assert self._client is not None
        week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
        query = f"created:>{week_ago} stars:>10"
        if self.language:
            query += f" language:{self.language}"

        resp = await self._client.get(
            f"{GH_API}/search/repositories",
            params={
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": self.max_items,
            },
        )
        resp.raise_for_status()
        data = resp.json()

        items: list[InfoItem] = []
        for repo in data.get("items", []):
            full_name = repo.get("full_name", "")
            description = repo.get("description", "") or ""
            lang = repo.get("language", "") or ""
            stars = repo.get("stargazers_count", 0)
            forks = repo.get("forks_count", 0)
            html_url = repo.get("html_url", "")
            owner = repo.get("owner", {}).get("login", "")
            open_issues = repo.get("open_issues_count", 0)
            created_at = repo.get("created_at", "")

            content = f"{description}\n\nLanguage: {lang}, Stars: {stars}, Forks: {forks}"

            ts = datetime.now(timezone.utc)
            if created_at:
                try:
                    ts = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                except ValueError:
                    pass

            items.append(
                InfoItem(
                    source=self.name,
                    content=content,
                    title=full_name,
                    url=html_url,
                    timestamp=ts,
                    metadata={
                        "stars": stars,
                        "forks": forks,
                        "language": lang,
                        "owner": owner,
                        "open_issues": open_issues,
                    },
                )
            )
        return items

    async def _fetch_events(self) -> list[InfoItem]:
        assert self._client is not None
        resp = await self._client.get(
            f"{GH_API}/events",
            params={"per_page": self.max_items},
        )
        resp.raise_for_status()
        events = resp.json()

        items: list[InfoItem] = []
        for event in events:
            event_type = event.get("type", "")
            if event_type not in INTERESTING_EVENTS:
                continue

            actor = event.get("actor", {}).get("login", "")
            repo_name = event.get("repo", {}).get("name", "")
            repo_url = f"https://github.com/{repo_name}"
            action = EVENT_ACTIONS.get(event_type, event_type)
            payload = event.get("payload", {})
            created_at = event.get("created_at", "")

            content = self._event_content(event_type, payload, actor, repo_name)

            ts = datetime.now(timezone.utc)
            if created_at:
                try:
                    ts = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                except ValueError:
                    pass

            items.append(
                InfoItem(
                    source=self.name,
                    content=content,
                    title=f"{actor} {action} {repo_name}",
                    url=repo_url,
                    timestamp=ts,
                    metadata={
                        "event_type": event_type,
                        "actor": actor,
                        "repo": repo_name,
                    },
                )
            )
        return items

    @staticmethod
    def _event_content(event_type: str, payload: dict, actor: str, repo: str) -> str:
        if event_type == "PushEvent":
            commits = payload.get("commits", [])
            messages = [c.get("message", "").split("\n")[0] for c in commits[:5]]
            return f"{actor} pushed {len(commits)} commit(s) to {repo}:\n" + "\n".join(
                f"  - {m}" for m in messages
            )
        elif event_type == "ReleaseEvent":
            release = payload.get("release", {})
            name = release.get("name", "") or release.get("tag_name", "")
            body = release.get("body", "") or ""
            return f"Release: {name}\n\n{body}".strip()
        elif event_type == "CreateEvent":
            ref_type = payload.get("ref_type", "")
            ref = payload.get("ref", "") or ""
            desc = payload.get("description", "") or ""
            if ref:
                return f"{actor} created {ref_type} '{ref}' in {repo}\n{desc}".strip()
            return f"{actor} created {ref_type} {repo}\n{desc}".strip()
        elif event_type == "ForkEvent":
            forkee = payload.get("forkee", {})
            fork_name = forkee.get("full_name", "")
            return f"{actor} forked {repo} to {fork_name}"
        elif event_type == "WatchEvent":
            return f"{actor} starred {repo}"
        elif event_type == "PublicEvent":
            return f"{actor} made {repo} public"
        else:
            return f"{actor} performed {event_type} on {repo}"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
