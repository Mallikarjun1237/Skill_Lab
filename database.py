"""SQLite persistence and query helpers for triaged support tickets."""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from llm_service import (
    CATEGORIES,
    PRIORITIES,
    SENTIMENTS,
    STATUSES,
    TEAMS,
    TicketInput,
    TriageResult,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "tickets.db"

_REF_PATTERNS = (
    re.compile(r"(?:ticket|order|ref|case)\s*#\s*([A-Za-z0-9][A-Za-z0-9-]{1,15})", re.IGNORECASE),
    re.compile(
        r"(?:ticket|order|ref|case)\s+(?:id\s+|number\s+|no\.?\s*)?([A-Z]{1,4}-\d{2,8}|\d{3,10})\b",
        re.IGNORECASE,
    ),
    re.compile(r"#([A-Za-z0-9][A-Za-z0-9-]{2,15})"),
)


def get_db_path(db_path: Optional[Path | str] = None) -> Path:
    """Resolve the active SQLite database path."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("DATABASE_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def _connect(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    resolved = get_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Optional[Path | str] = None) -> None:
    """Initialize the tickets SQLite table, indexes, and lightweight migrations."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_ref TEXT NOT NULL,
                subject TEXT,
                body TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                team TEXT NOT NULL,
                drafted_reply TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                internal_note TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category);
            CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority);
            CREATE INDEX IF NOT EXISTS idx_tickets_team ON tickets(team);
            """
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()
        }
        if "status" not in existing_cols:
            conn.execute("ALTER TABLE tickets ADD COLUMN status TEXT NOT NULL DEFAULT 'Open'")
        if "internal_note" not in existing_cols:
            conn.execute("ALTER TABLE tickets ADD COLUMN internal_note TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status)")


def resolve_ticket_ref(
    ticket_id: Optional[str],
    subject: Optional[str],
    body: str,
) -> Optional[str]:
    """Normalize an explicit ticket ID or extract an order/ticket reference from text."""
    if ticket_id:
        cleaned = ticket_id.strip().lstrip("#").strip()
        if cleaned:
            return cleaned

    combined = f"{subject or ''} {body}"
    for pattern in _REF_PATTERNS:
        match = pattern.search(combined)
        if match:
            return match.group(1).strip()
    return None


def _row_to_dict(row: sqlite3.Row) -> dict:
    keys = row.keys()
    return {
        "id": int(row["id"]),
        "ticket_ref": row["ticket_ref"],
        "subject": row["subject"],
        "body": row["body"],
        "category": row["category"],
        "priority": row["priority"],
        "sentiment": row["sentiment"],
        "team": row["team"],
        "drafted_reply": row["drafted_reply"],
        "status": row["status"] if "status" in keys and row["status"] else "Open",
        "internal_note": row["internal_note"] if "internal_note" in keys else None,
        "created_at": row["created_at"],
    }


def _insert_one(
    conn: sqlite3.Connection,
    ticket: TicketInput,
    result: TriageResult,
    created_at: str,
) -> int:
    explicit_ref = resolve_ticket_ref(ticket.ticket_id, ticket.subject, ticket.body)
    cursor = conn.execute(
        """
        INSERT INTO tickets (
            ticket_ref, subject, body, category, priority, sentiment, team, drafted_reply, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            explicit_ref or "PENDING",
            ticket.subject,
            ticket.body,
            result.category,
            result.priority,
            result.sentiment,
            result.team,
            result.drafted_reply,
            created_at,
        ),
    )
    row_id = int(cursor.lastrowid)
    if explicit_ref is None:
        generated_ref = f"TKT-{1000 + row_id}"
        conn.execute("UPDATE tickets SET ticket_ref = ? WHERE id = ?", (generated_ref, row_id))
    return row_id


def insert_ticket(
    ticket: TicketInput,
    result: TriageResult,
    db_path: Optional[Path | str] = None,
) -> dict:
    """Persist a single triaged ticket and return the stored record."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        row_id = _insert_one(conn, ticket, result, created_at)
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (row_id,)).fetchone()
        return _row_to_dict(row)


def insert_tickets_batch(
    items: Iterable[tuple[TicketInput, TriageResult]],
    db_path: Optional[Path | str] = None,
) -> list[dict]:
    """Persist a batch of triaged tickets in one transaction and return stored records."""
    item_list = list(items)
    if not item_list:
        return []

    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    inserted_ids: list[int] = []
    with _connect(db_path) as conn:
        for ticket, result in item_list:
            row_id = _insert_one(conn, ticket, result, created_at)
            inserted_ids.append(row_id)

        placeholders = ",".join("?" for _ in inserted_ids)
        rows = conn.execute(
            f"SELECT * FROM tickets WHERE id IN ({placeholders}) ORDER BY id ASC",
            inserted_ids,
        ).fetchall()
        return [_row_to_dict(row) for row in rows]


def get_tickets(
    category: Optional[str] = None,
    priority: Optional[str] = None,
    team: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> list[dict]:
    """Fetch triaged tickets ordered newest first, with optional filters and search."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if category and category.strip():
        clauses.append("category = ?")
        params.append(category.strip())
    if priority and priority.strip():
        clauses.append("priority = ?")
        params.append(priority.strip())
    if team and team.strip():
        clauses.append("team = ?")
        params.append(team.strip())
    if status and status.strip():
        clauses.append("status = ?")
        params.append(status.strip())
    if search and search.strip():
        needle = f"%{search.strip()}%"
        clauses.append("(ticket_ref LIKE ? OR COALESCE(subject, '') LIKE ? OR body LIKE ? OR team LIKE ?)")
        params.extend([needle, needle, needle, needle])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_dict(row) for row in rows]


def get_ticket_by_id(
    ticket_db_id: int,
    db_path: Optional[Path | str] = None,
) -> Optional[dict]:
    """Fetch one stored ticket by its primary key id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_db_id,)).fetchone()
        return _row_to_dict(row) if row else None


def update_ticket(
    ticket_db_id: int,
    drafted_reply: Optional[str] = None,
    status: Optional[str] = None,
    internal_note: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> Optional[dict]:
    """Update editable fields (drafted reply, status, internal note) on an existing ticket."""
    updates: list[str] = []
    params: list[object] = []

    if drafted_reply is not None:
        cleaned = drafted_reply.strip()
        if not cleaned:
            raise ValueError("Drafted reply cannot be empty.")
        updates.append("drafted_reply = ?")
        params.append(cleaned)

    if status is not None:
        cleaned_status = status.strip()
        if cleaned_status not in STATUSES:
            raise ValueError(f"Invalid status '{cleaned_status}'. Must be one of: {', '.join(STATUSES)}.")
        updates.append("status = ?")
        params.append(cleaned_status)

    if internal_note is not None:
        cleaned_note = internal_note.strip()
        updates.append("internal_note = ?")
        params.append(cleaned_note if cleaned_note else None)

    if not updates:
        return get_ticket_by_id(ticket_db_id, db_path=db_path)

    init_db(db_path)
    params.append(ticket_db_id)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            f"UPDATE tickets SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_db_id,)).fetchone()
        return _row_to_dict(row) if row else None


def update_ticket_reply(
    ticket_db_id: int,
    drafted_reply: str,
    db_path: Optional[Path | str] = None,
) -> Optional[dict]:
    """Update the drafted reply for an existing ticket record."""
    return update_ticket(ticket_db_id, drafted_reply=drafted_reply, db_path=db_path)


def get_existing_ticket_refs(db_path: Optional[Path | str] = None) -> set[str]:
    """Return the set of all stored ticket_ref values."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT ticket_ref FROM tickets").fetchall()
        return {str(row["ticket_ref"]) for row in rows}


def get_stats(db_path: Optional[Path | str] = None) -> dict:
    """Return aggregate ticket counts grouped by category, priority, sentiment, team, and status."""
    init_db(db_path)
    by_category = {cat: 0 for cat in CATEGORIES}
    by_priority = {prio: 0 for prio in PRIORITIES}
    by_sentiment = {sent: 0 for sent in SENTIMENTS}
    by_team = {team: 0 for team in TEAMS}
    by_status = {st: 0 for st in STATUSES}

    with _connect(db_path) as conn:
        total_row = conn.execute("SELECT COUNT(*) AS cnt FROM tickets").fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        aggregates = (
            ("category", by_category),
            ("priority", by_priority),
            ("sentiment", by_sentiment),
            ("team", by_team),
            ("status", by_status),
        )
        for column, bucket in aggregates:
            for row in conn.execute(
                f"SELECT {column} AS key_val, COUNT(*) AS cnt FROM tickets GROUP BY {column}"
            ).fetchall():
                if row["key_val"] in bucket:
                    bucket[row["key_val"]] = int(row["cnt"])

    return {
        "total": total,
        "by_category": by_category,
        "by_priority": by_priority,
        "by_sentiment": by_sentiment,
        "by_team": by_team,
        "by_status": by_status,
    }
