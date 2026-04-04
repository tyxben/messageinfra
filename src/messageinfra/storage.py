"""SQLite storage for processed items and memory."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import aiosqlite

from .models import ProcessedItem

SCHEMA = """\
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    title TEXT DEFAULT '',
    original_json TEXT NOT NULL,
    filter_passed INTEGER NOT NULL,
    filter_score REAL DEFAULT 0.0,
    topics_json TEXT DEFAULT '[]',
    urgency TEXT DEFAULT 'low',
    info_type TEXT DEFAULT 'other',
    sentiment TEXT DEFAULT 'neutral',
    summary_short TEXT DEFAULT '',
    cluster_id TEXT DEFAULT '',
    relevance_score REAL DEFAULT 0.0,
    priority INTEGER DEFAULT 3,
    action TEXT DEFAULT 'skim',
    opinion TEXT DEFAULT '',
    connection TEXT DEFAULT '',
    processed_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_items_source ON items(source);
CREATE INDEX IF NOT EXISTS idx_items_content_hash ON items(content_hash);
CREATE INDEX IF NOT EXISTS idx_items_cluster_id ON items(cluster_id);
CREATE INDEX IF NOT EXISTS idx_items_processed_at ON items(processed_at);

CREATE TABLE IF NOT EXISTS memory (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feedback (
    item_id TEXT PRIMARY KEY,
    useful INTEGER NOT NULL,
    comment TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_feedback_useful ON feedback(useful);
"""

MAX_QUERY_LIMIT = 1000

# Additive migrations for existing databases
_MIGRATIONS = [
    "ALTER TABLE items ADD COLUMN relevance_score REAL DEFAULT 0.0",
    "ALTER TABLE items ADD COLUMN priority INTEGER DEFAULT 3",
    "ALTER TABLE items ADD COLUMN action TEXT DEFAULT 'skim'",
    "ALTER TABLE items ADD COLUMN opinion TEXT DEFAULT ''",
    "ALTER TABLE items ADD COLUMN connection TEXT DEFAULT ''",
]


class Storage:
    """Async SQLite storage backend."""

    def __init__(self, db_path: str = "messageinfra.db") -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.executescript(SCHEMA)
        for sql in _MIGRATIONS:
            try:
                await self._db.execute(sql)
            except Exception:
                pass  # Column already exists
        await self._db.commit()

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    async def __aenter__(self) -> Storage:
        await self.open()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Storage not opened. Use 'async with Storage(...)' or call open().")
        return self._db

    def _item_row(self, item: ProcessedItem) -> tuple:
        """Extract a row tuple from a ProcessedItem."""
        topics = item.classification.topics if item.classification else []
        urgency = item.classification.urgency if item.classification else "low"
        info_type = item.classification.info_type if item.classification else "other"
        sentiment = item.analysis.sentiment if item.analysis else "neutral"
        summary = item.analysis.summary_short if item.analysis else ""
        cluster_id = item.integration.cluster_id if item.integration else ""
        p = item.personalization

        return (
            item.id,
            item.original.source,
            item.original.content_hash,
            item.original.title,
            item.original.model_dump_json(),
            int(item.filter_result.passed),
            item.filter_result.score,
            json.dumps(topics),
            urgency,
            info_type,
            sentiment,
            summary,
            cluster_id,
            p.relevance_score if p else 0.0,
            p.priority if p else 3,
            p.action if p else "skim",
            p.opinion if p else "",
            p.connection if p else "",
            item.processed_at.isoformat(),
        )

    _INSERT_SQL = """INSERT OR REPLACE INTO items
        (id, source, content_hash, title, original_json,
         filter_passed, filter_score, topics_json, urgency, info_type,
         sentiment, summary_short, cluster_id,
         relevance_score, priority, action, opinion, connection,
         processed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

    async def save_item(self, item: ProcessedItem) -> None:
        """Save a processed item."""
        await self.db.execute(self._INSERT_SQL, self._item_row(item))
        await self.db.commit()

    async def save_batch(self, items: list[ProcessedItem]) -> int:
        """Save a batch of processed items atomically. Returns count saved."""
        if not items:
            return 0
        rows = [self._item_row(item) for item in items]
        await self.db.executemany(self._INSERT_SQL, rows)
        await self.db.commit()
        return len(rows)

    async def find_by_hash(self, content_hash: str) -> list[dict[str, Any]]:
        """Find items by content hash (for dedup)."""
        cursor = await self.db.execute(
            "SELECT id, title, source, processed_at FROM items WHERE content_hash = ?",
            (content_hash,),
        )
        rows = await cursor.fetchall()
        return [
            {"id": r[0], "title": r[1], "source": r[2], "processed_at": r[3]}
            for r in rows
        ]

    async def find_by_cluster(self, cluster_id: str) -> list[dict[str, Any]]:
        """Find items in a cluster."""
        cursor = await self.db.execute(
            "SELECT id, title, source, summary_short FROM items WHERE cluster_id = ?",
            (cluster_id,),
        )
        rows = await cursor.fetchall()
        return [
            {"id": r[0], "title": r[1], "source": r[2], "summary": r[3]}
            for r in rows
        ]

    async def recent_items(
        self, limit: int = 20, source: str | None = None
    ) -> list[dict[str, Any]]:
        """Get recent processed items."""
        limit = min(max(limit, 1), MAX_QUERY_LIMIT)
        _sql = """SELECT id, title, source, urgency, topics_json, summary_short,
                       relevance_score, priority, action, processed_at
                FROM items WHERE filter_passed = 1{extra}
                ORDER BY processed_at DESC LIMIT ?"""
        if source:
            cursor = await self.db.execute(
                _sql.format(extra=" AND source = ?"), (source, limit),
            )
        else:
            cursor = await self.db.execute(
                _sql.format(extra=""), (limit,),
            )
        rows = await cursor.fetchall()
        return [
            {
                "id": r[0],
                "title": r[1],
                "source": r[2],
                "urgency": r[3],
                "topics": json.loads(r[4]),
                "summary": r[5],
                "relevance_score": r[6],
                "priority": r[7],
                "action": r[8],
                "processed_at": r[9],
            }
            for r in rows
        ]

    async def count_items(self) -> dict[str, int]:
        """Get item counts."""
        cursor = await self.db.execute("SELECT COUNT(*) FROM items")
        total = (await cursor.fetchone())[0]
        cursor = await self.db.execute(
            "SELECT COUNT(*) FROM items WHERE filter_passed = 1"
        )
        passed = (await cursor.fetchone())[0]
        return {"total": total, "passed": passed, "filtered_out": total - passed}

    async def items_in_window(
        self, hours: int, source: str | None = None
    ) -> list[dict[str, Any]]:
        """Get items from the last N hours with full data."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        cutoff_str = cutoff.isoformat()
        if source:
            cursor = await self.db.execute(
                """SELECT id, title, source, urgency, topics_json, summary_short,
                       filter_score, processed_at
                FROM items WHERE filter_passed = 1 AND processed_at >= ? AND source = ?
                ORDER BY processed_at DESC""",
                (cutoff_str, source),
            )
        else:
            cursor = await self.db.execute(
                """SELECT id, title, source, urgency, topics_json, summary_short,
                       filter_score, processed_at
                FROM items WHERE filter_passed = 1 AND processed_at >= ?
                ORDER BY processed_at DESC""",
                (cutoff_str,),
            )
        rows = await cursor.fetchall()
        return [
            {
                "id": r[0],
                "title": r[1],
                "source": r[2],
                "urgency": r[3],
                "topics": json.loads(r[4]),
                "summary": r[5],
                "filter_score": r[6],
                "processed_at": r[7],
            }
            for r in rows
        ]

    # Memory helpers
    async def memory_get(self, key: str) -> str | None:
        cursor = await self.db.execute(
            "SELECT value FROM memory WHERE key = ?", (key,)
        )
        row = await cursor.fetchone()
        return row[0] if row else None

    # Feedback helpers
    async def mark_feedback(self, item_id: str, useful: bool, comment: str = "") -> None:
        """Record user feedback on an item."""
        await self.db.execute(
            "INSERT OR REPLACE INTO feedback (item_id, useful, comment) VALUES (?, ?, ?)",
            (item_id, int(useful), comment),
        )
        await self.db.commit()

    async def recent_feedback(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get recent feedback with item titles for few-shot examples."""
        limit = min(max(limit, 1), 100)
        cursor = await self.db.execute(
            """SELECT f.item_id, f.useful, f.comment, i.title, i.summary_short, i.topics_json
            FROM feedback f
            LEFT JOIN items i ON f.item_id = i.id
            ORDER BY f.created_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "item_id": r[0],
                "useful": bool(r[1]),
                "comment": r[2],
                "title": r[3] or "",
                "summary": r[4] or "",
                "topics": json.loads(r[5]) if r[5] else [],
            }
            for r in rows
        ]

    async def memory_set(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        await self.db.execute(
            "INSERT OR REPLACE INTO memory (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, now),
        )
        await self.db.commit()
