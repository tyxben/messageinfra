"""SQLite storage for processed items and memory."""

from __future__ import annotations

import gzip
import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from .models import ProcessedItem

logger = logging.getLogger(__name__)

SCHEMA = """\
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    title TEXT DEFAULT '',
    url TEXT DEFAULT '',
    original_json TEXT NOT NULL,
    filter_passed INTEGER NOT NULL,
    filter_score REAL DEFAULT 0.0,
    topics_json TEXT DEFAULT '[]',
    urgency TEXT DEFAULT 'low',
    info_type TEXT DEFAULT 'other',
    sentiment TEXT DEFAULT 'neutral',
    summary_short TEXT DEFAULT '',
    cluster_id TEXT DEFAULT '',
    credibility_score REAL DEFAULT 0.5,
    relevance_score REAL DEFAULT 0.0,
    priority INTEGER DEFAULT 3,
    action TEXT DEFAULT 'skim',
    opinion TEXT DEFAULT '',
    connection TEXT DEFAULT '',
    analysis_json TEXT DEFAULT '',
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

_FTS_SCHEMA = """\
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    id UNINDEXED,
    title,
    summary,
    content,
    topics,
    source UNINDEXED
);

CREATE TRIGGER IF NOT EXISTS items_fts_insert AFTER INSERT ON items BEGIN
    INSERT INTO items_fts(rowid, id, title, summary, content, topics, source)
    VALUES (new.rowid, new.id, new.title, new.summary_short,
            COALESCE(CASE WHEN json_valid(new.original_json) THEN json_extract(new.original_json, '$.content') END, ''),
            new.topics_json, new.source);
END;

CREATE TRIGGER IF NOT EXISTS items_fts_update AFTER UPDATE ON items BEGIN
    DELETE FROM items_fts WHERE rowid = old.rowid;
    INSERT INTO items_fts(rowid, id, title, summary, content, topics, source)
    VALUES (new.rowid, new.id, new.title, new.summary_short,
            COALESCE(CASE WHEN json_valid(new.original_json) THEN json_extract(new.original_json, '$.content') END, ''),
            new.topics_json, new.source);
END;

CREATE TRIGGER IF NOT EXISTS items_fts_delete AFTER DELETE ON items BEGIN
    DELETE FROM items_fts WHERE rowid = old.rowid;
END;
"""

MAX_QUERY_LIMIT = 1000

# Additive migrations for existing databases
_MIGRATIONS = [
    "ALTER TABLE items ADD COLUMN relevance_score REAL DEFAULT 0.0",
    "ALTER TABLE items ADD COLUMN priority INTEGER DEFAULT 3",
    "ALTER TABLE items ADD COLUMN action TEXT DEFAULT 'skim'",
    "ALTER TABLE items ADD COLUMN opinion TEXT DEFAULT ''",
    "ALTER TABLE items ADD COLUMN connection TEXT DEFAULT ''",
    "ALTER TABLE items ADD COLUMN url TEXT DEFAULT ''",
    "ALTER TABLE items ADD COLUMN credibility_score REAL DEFAULT 0.5",
    "ALTER TABLE items ADD COLUMN analysis_json TEXT DEFAULT ''",
]


class Storage:
    """Async SQLite storage backend."""

    def __init__(self, db_path: str = "messageinfra.db") -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        if self._db is not None:
            return
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.executescript(SCHEMA)
        for sql in _MIGRATIONS:
            try:
                await self._db.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists
        await self._db.commit()
        await self._backfill_urls()
        await self._init_fts()

    async def _init_fts(self) -> None:
        """Create FTS5 virtual table + triggers, backfill from existing items."""
        assert self._db is not None
        try:
            await self._db.executescript(_FTS_SCHEMA)
            # Backfill if FTS index is empty but items exist
            cursor = await self._db.execute("SELECT count(*) FROM items_fts")
            fts_count = (await cursor.fetchone())[0]
            cursor = await self._db.execute("SELECT count(*) FROM items")
            items_count = (await cursor.fetchone())[0]
            if items_count > 0 and fts_count == 0:
                await self._db.execute("""
                    INSERT INTO items_fts(rowid, id, title, summary, content, topics, source)
                    SELECT rowid, id, title, summary_short,
                           COALESCE(CASE WHEN json_valid(original_json) THEN json_extract(original_json, '$.content') END, ''),
                           topics_json, source
                    FROM items
                """)
                logger.info("Built FTS5 index for %d existing items", items_count)
            await self._db.commit()
        except sqlite3.OperationalError as e:
            logger.warning("FTS5 unavailable (%s) — search will fall back to LIKE", e)

    async def _backfill_urls(self) -> None:
        """One-time backfill of the ``url`` column from ``original_json``.

        Items inserted before the ``url`` column was added (or by source
        adapters that didn't populate it) have ``url=''`` even though the
        original payload typically contains a usable URL.  This sweep
        recovers those URLs so the dashboard can link to source articles.
        """
        assert self._db is not None
        try:
            cursor = await self._db.execute(
                "SELECT id, original_json FROM items "
                "WHERE (url IS NULL OR url = '') AND original_json IS NOT NULL"
            )
            rows = await cursor.fetchall()
        except sqlite3.OperationalError:
            return  # ``url`` column missing on very old DBs — nothing to do.

        updates: list[tuple[str, str]] = []
        for row_id, orig_json in rows:
            if not orig_json:
                continue
            try:
                data = json.loads(orig_json)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            url = data.get("url", "")
            if url:
                updates.append((url, row_id))

        if updates:
            await self._db.executemany(
                "UPDATE items SET url = ? WHERE id = ?", updates
            )
            await self._db.commit()
            logger.info(
                "Backfilled url for %d items from original_json", len(updates)
            )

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
        credibility_score = item.analysis.credibility.score if item.analysis else 0.5
        p = item.personalization

        return (
            item.id,
            item.original.source,
            item.original.content_hash,
            item.original.title,
            item.original.url,
            item.original.model_dump_json(),
            int(item.filter_result.passed),
            item.filter_result.score,
            json.dumps(topics),
            urgency,
            info_type,
            sentiment,
            summary,
            cluster_id,
            credibility_score,
            p.relevance_score if p else 0.0,
            p.priority if p else 3,
            p.action if p else "skim",
            p.opinion if p else "",
            p.connection if p else "",
            item.analysis.model_dump_json() if item.analysis else "",
            item.processed_at.isoformat(),
        )

    _INSERT_SQL = """INSERT OR REPLACE INTO items
        (id, source, content_hash, title, url, original_json,
         filter_passed, filter_score, topics_json, urgency, info_type,
         sentiment, summary_short, cluster_id, credibility_score,
         relevance_score, priority, action, opinion, connection,
         analysis_json, processed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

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

    async def existing_hashes(self, hashes: list[str]) -> set[str]:
        """Return the subset of content hashes that already exist in storage."""
        if not hashes:
            return set()
        placeholders = ",".join("?" * len(hashes))
        cursor = await self.db.execute(
            f"SELECT DISTINCT content_hash FROM items WHERE content_hash IN ({placeholders})",
            hashes,
        )
        rows = await cursor.fetchall()
        return {r[0] for r in rows}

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

    async def get_item(self, item_id: str) -> dict[str, Any] | None:
        """Return the full merged record for a single item, or None if absent.

        Selects the row from ``items`` and parses its JSON-encoded columns.
        ``original_json`` holds the source :class:`InfoItem` payload (content,
        title, url, metadata, …), exposed under the ``original`` key so callers
        can recover the raw content/metadata.  ``analysis_json`` holds the
        :class:`Analysis` payload (summary_long, entities, intent, …), exposed
        under the ``analysis`` key.  The flat columns carry the
        processed fields (urgency, scores, summary_short, action, …).
        """
        if not item_id:
            return None
        cursor = await self.db.execute(
            "SELECT * FROM items WHERE id = ? LIMIT 1", (item_id,)
        )
        columns = [desc[0] for desc in cursor.description]
        row = await cursor.fetchone()
        if row is None:
            return None

        record: dict[str, Any] = dict(zip(columns, row))

        # Parse the JSON-encoded columns into native structures.
        try:
            record["topics"] = json.loads(record.get("topics_json") or "[]")
        except (json.JSONDecodeError, TypeError):
            record["topics"] = []

        original: dict[str, Any] = {}
        raw = record.get("original_json")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    original = parsed
            except (json.JSONDecodeError, TypeError):
                original = {}
        record["original"] = original

        analysis: dict[str, Any] = {}
        raw_analysis = record.get("analysis_json")
        if raw_analysis:
            try:
                parsed = json.loads(raw_analysis)
                if isinstance(parsed, dict):
                    analysis = parsed
            except (json.JSONDecodeError, TypeError):
                analysis = {}
        record["analysis"] = analysis

        return record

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
        self, hours: int, source: str | None = None, limit: int = MAX_QUERY_LIMIT,
        sort_by: str = "time",
    ) -> list[dict[str, Any]]:
        """Get items from the last N hours with full data.

        *sort_by* controls result ordering:
          - ``"time"``      – most recent first (default, backwards-compatible)
          - ``"relevance"`` – high urgency first, then filter_score DESC, then
                              most recent first
        """
        limit = min(max(limit, 1), MAX_QUERY_LIMIT)
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        cutoff_str = cutoff.isoformat()

        if sort_by == "relevance":
            order_clause = (
                "ORDER BY "
                "CASE urgency WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, "
                "filter_score DESC, "
                "processed_at DESC"
            )
        else:
            order_clause = "ORDER BY processed_at DESC"

        if source:
            cursor = await self.db.execute(
                f"""SELECT id, title, url, source, urgency, topics_json, summary_short,
                       filter_score, credibility_score, processed_at, original_json
                FROM items WHERE filter_passed = 1 AND processed_at >= ? AND source = ?
                {order_clause} LIMIT ?""",
                (cutoff_str, source, limit),
            )
        else:
            cursor = await self.db.execute(
                f"""SELECT id, title, url, source, urgency, topics_json, summary_short,
                       filter_score, credibility_score, processed_at, original_json
                FROM items WHERE filter_passed = 1 AND processed_at >= ?
                {order_clause} LIMIT ?""",
                (cutoff_str, limit),
            )
        rows = await cursor.fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            metadata: dict[str, Any] = {}
            raw_original = r[10]
            if raw_original:
                try:
                    parsed = json.loads(raw_original)
                    if isinstance(parsed, dict) and isinstance(parsed.get("metadata"), dict):
                        metadata = parsed["metadata"]
                except (json.JSONDecodeError, TypeError):
                    metadata = {}
            result.append(
                {
                    "id": r[0],
                    "title": r[1],
                    "url": r[2],
                    "source": r[3],
                    "urgency": r[4],
                    "topics": json.loads(r[5]),
                    "summary": r[6],
                    "filter_score": r[7],
                    "credibility_score": r[8],
                    "processed_at": r[9],
                    "metadata": metadata,
                }
            )
        return result

    async def search_items(
        self, query: str, limit: int = 20, source: str | None = None
    ) -> list[dict[str, Any]]:
        """Full-text search using FTS5 with BM25 ranking; LIKE fallback."""
        limit = min(max(limit, 1), MAX_QUERY_LIMIT)
        if not query or not query.strip():
            return []

        # FTS5 path: quote each token defensively (handles special chars)
        tokens = [t for t in query.split() if t]
        if tokens:
            safe_query = " ".join(f'"{t.replace(chr(34), "")}"' for t in tokens)
            try:
                if source:
                    cursor = await self.db.execute(
                        """SELECT i.id, i.title, i.url, i.source, i.urgency, i.topics_json,
                               i.summary_short, i.filter_score, i.credibility_score, i.processed_at
                        FROM items_fts f
                        JOIN items i ON i.rowid = f.rowid
                        WHERE items_fts MATCH ? AND i.source = ? AND i.filter_passed = 1
                        ORDER BY bm25(items_fts) LIMIT ?""",
                        (safe_query, source, limit),
                    )
                else:
                    cursor = await self.db.execute(
                        """SELECT i.id, i.title, i.url, i.source, i.urgency, i.topics_json,
                               i.summary_short, i.filter_score, i.credibility_score, i.processed_at
                        FROM items_fts f
                        JOIN items i ON i.rowid = f.rowid
                        WHERE items_fts MATCH ? AND i.filter_passed = 1
                        ORDER BY bm25(items_fts) LIMIT ?""",
                        (safe_query, limit),
                    )
                rows = await cursor.fetchall()
                return [
                    {
                        "id": r[0], "title": r[1], "url": r[2], "source": r[3],
                        "urgency": r[4], "topics": json.loads(r[5]), "summary": r[6],
                        "filter_score": r[7], "credibility_score": r[8], "processed_at": r[9],
                    }
                    for r in rows
                ]
            except sqlite3.OperationalError as e:
                logger.warning("FTS5 query failed (%s), falling back to LIKE", e)

        # LIKE fallback (FTS5 unavailable or query failed)
        return await self._search_items_like(query, limit, source)

    async def _search_items_like(
        self, query: str, limit: int, source: str | None
    ) -> list[dict[str, Any]]:
        """Legacy LIKE-based search, used as fallback when FTS5 is unavailable."""
        pattern = f"%{query}%"
        if source:
            cursor = await self.db.execute(
                """SELECT id, title, url, source, urgency, topics_json, summary_short,
                       filter_score, credibility_score, processed_at
                FROM items WHERE filter_passed = 1
                AND (title LIKE ? OR summary_short LIKE ?)
                AND source = ?
                ORDER BY processed_at DESC LIMIT ?""",
                (pattern, pattern, source, limit),
            )
        else:
            cursor = await self.db.execute(
                """SELECT id, title, url, source, urgency, topics_json, summary_short,
                       filter_score, credibility_score, processed_at
                FROM items WHERE filter_passed = 1
                AND (title LIKE ? OR summary_short LIKE ?)
                ORDER BY processed_at DESC LIMIT ?""",
                (pattern, pattern, limit),
            )
        rows = await cursor.fetchall()
        return [
            {
                "id": r[0], "title": r[1], "url": r[2], "source": r[3],
                "urgency": r[4], "topics": json.loads(r[5]), "summary": r[6],
                "filter_score": r[7], "credibility_score": r[8], "processed_at": r[9],
            }
            for r in rows
        ]

    # Memory helpers
    async def purge_old_items(self, max_items: int) -> int:
        """Delete the oldest items keeping only the most recent *max_items*.

        Returns the number of deleted rows.
        """
        cursor = await self.db.execute(
            "DELETE FROM items WHERE id NOT IN ("
            "  SELECT id FROM items ORDER BY processed_at DESC LIMIT ?"
            ")",
            (max_items,),
        )
        deleted = cursor.rowcount
        if deleted:
            await self.db.commit()
        return deleted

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

    async def item_exists(self, item_id: str) -> bool:
        """Return True if a processed item with this id is stored."""
        cursor = await self.db.execute(
            "SELECT 1 FROM items WHERE id = ? LIMIT 1", (item_id,)
        )
        return (await cursor.fetchone()) is not None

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

    # ------------------------------------------------------------------
    # Archive helpers
    # ------------------------------------------------------------------

    async def archive(
        self, retention_days: int = 30, archive_dir: str = "archives"
    ) -> dict[str, Any]:
        """Archive items older than *retention_days* to a compressed JSON file.

        Returns stats: ``{"archived": count, "file": path, "size_bytes": size}``.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()

        # Select all columns for items older than the cutoff
        cursor = await self.db.execute(
            "SELECT * FROM items WHERE processed_at < ?", (cutoff,),
        )
        columns = [desc[0] for desc in cursor.description]
        rows = await cursor.fetchall()

        if not rows:
            return {"archived": 0, "file": None, "size_bytes": 0}

        # Build JSON-serialisable list of dicts
        items = [dict(zip(columns, row)) for row in rows]

        # Determine archive file path (handle same-day duplicates)
        os.makedirs(archive_dir, exist_ok=True)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        base_name = f"{today}_archive"
        archive_path = os.path.join(archive_dir, f"{base_name}.json.gz")
        counter = 2
        while os.path.exists(archive_path):
            archive_path = os.path.join(archive_dir, f"{base_name}_{counter}.json.gz")
            counter += 1

        # Write to a temp file first, then atomically rename it into place
        # BEFORE touching the database.  If os.replace fails or the process
        # crashes here, the rows are still in the DB and nothing is lost.
        data = json.dumps(items, ensure_ascii=False).encode("utf-8")
        tmp_path = archive_path + ".tmp"
        with gzip.open(tmp_path, "wb") as f:
            f.write(data)

        # Finalize the archive file first: once this rename succeeds the data
        # is durably stored outside the DB.
        os.replace(tmp_path, archive_path)

        # Only now delete the archived rows and commit.  A crash between the
        # rename and this commit leaves the items in both the archive and the
        # DB — the next archive cycle will simply re-archive them (restore
        # dedups via INSERT OR IGNORE), which is recoverable, unlike data loss.
        ids = [item["id"] for item in items]
        placeholders = ",".join("?" * len(ids))
        await self.db.execute(
            f"DELETE FROM items WHERE id IN ({placeholders})", ids,
        )
        await self.db.commit()

        # Reclaim space (best-effort; VACUUM can't run inside a transaction).
        try:
            await self.db.execute("VACUUM")
        except Exception as exc:
            logger.warning("VACUUM after archive failed (non-fatal): %s", exc)

        file_size = os.path.getsize(archive_path)
        return {"archived": len(items), "file": archive_path, "size_bytes": file_size}

    async def list_archives(self, archive_dir: str = "archives") -> list[dict[str, Any]]:
        """List all ``*.json.gz`` archive files in *archive_dir*."""
        if not os.path.isdir(archive_dir):
            return []

        result: list[dict[str, Any]] = []
        for entry in sorted(os.listdir(archive_dir)):
            if entry.endswith(".json.gz"):
                full_path = os.path.join(archive_dir, entry)
                stat = os.stat(full_path)
                result.append({
                    "file": entry,
                    "size_bytes": stat.st_size,
                    "created": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                })
        return result

    async def restore_archive(self, archive_path: str) -> int:
        """Restore items from a compressed archive file.

        Uses ``INSERT OR IGNORE`` so duplicates are silently skipped.
        Returns the number of rows restored.
        """
        with gzip.open(archive_path, "rb") as f:
            items: list[dict[str, Any]] = json.loads(f.read().decode("utf-8"))

        if not items:
            return 0

        # Build INSERT OR IGNORE using columns from the first item
        columns = list(items[0].keys())
        placeholders = ",".join("?" * len(columns))
        col_names = ",".join(columns)
        sql = f"INSERT OR IGNORE INTO items ({col_names}) VALUES ({placeholders})"

        rows = [tuple(item[col] for col in columns) for item in items]
        cursor = await self.db.executemany(sql, rows)
        await self.db.commit()
        return cursor.rowcount
