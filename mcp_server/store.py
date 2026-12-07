"""SQLite-backed mock ticket system (the business logic behind the MCP server).

Kept free of MCP so it can be unit-tested directly.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from incident_triage.schemas import LABELS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "mock_tickets.db"
STATUSES = ("open", "in_progress", "resolved", "closed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    description TEXT NOT NULL,
    type TEXT NOT NULL,
    category TEXT NOT NULL,
    queue TEXT NOT NULL,
    priority TEXT NOT NULL,
    impact TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS work_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id),
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class TicketError(ValueError):
    """Invalid request (unknown ticket, bad label, ...): reported back to the agent."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check(field: str, value: str) -> str:
    allowed = STATUSES if field == "status" else LABELS[field]
    if value not in allowed:
        raise TicketError(f"Invalid {field} {value!r}. Allowed: {', '.join(allowed)}")
    return value


def ticket_number(ticket_id: int) -> str:
    return f"INC{ticket_id:06d}"


def parse_ticket_number(ticket: str | int) -> int:
    text = str(ticket).strip().upper()
    digits = text[3:] if text.startswith("INC") else text
    if not digits.isdigit():
        raise TicketError(f"Invalid ticket number {ticket!r}; expected e.g. INC000042")
    return int(digits)


class TicketStore:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or os.getenv("TICKET_DB") or DEFAULT_DB)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def _row(self, ticket_id: int) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        if row is None:
            raise TicketError(f"Ticket {ticket_number(ticket_id)} not found")
        return row

    def _to_dict(self, row: sqlite3.Row, with_notes: bool = False) -> dict:
        d = dict(row)
        d["ticket"] = ticket_number(d.pop("id"))
        if with_notes:
            d["work_notes"] = [
                {"note": n["note"], "created_at": n["created_at"]}
                for n in self.conn.execute(
                    "SELECT note, created_at FROM work_notes WHERE ticket_id = ? ORDER BY id",
                    (row["id"],),
                )
            ]
        return d

    def create(self, summary: str, description: str, type: str, category: str, queue: str,
               priority: str, impact: str, note: str = "") -> dict:
        if not summary.strip() or not description.strip():
            raise TicketError("summary and description are required")
        values = {f: _check(f, v) for f, v in
                  dict(type=type, category=category, queue=queue, priority=priority, impact=impact).items()}
        now = _now()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO tickets (summary, description, type, category, queue, priority, impact,"
                " status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)",
                (summary.strip(), description.strip(), *values.values(), now, now),
            )
            ticket_id = cur.lastrowid
            if note.strip():
                self.conn.execute(
                    "INSERT INTO work_notes (ticket_id, note, created_at) VALUES (?, ?, ?)",
                    (ticket_id, note.strip(), now),
                )
        return self.get(ticket_id)

    def get(self, ticket: str | int) -> dict:
        return self._to_dict(self._row(parse_ticket_number(ticket)), with_notes=True)

    def list(self, status: str | None = "open", queue: str | None = None, limit: int = 10) -> list[dict]:
        sql, args = "SELECT * FROM tickets WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(_check("status", status))
        if queue:
            sql += " AND queue = ?"
            args.append(_check("queue", queue))
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 50)))
        return [self._to_dict(r) for r in self.conn.execute(sql, args)]

    def update(self, ticket: str | int, status: str | None = None, queue: str | None = None,
               priority: str | None = None, note: str = "") -> dict:
        ticket_id = parse_ticket_number(ticket)
        before = self._to_dict(self._row(ticket_id))
        requested = {f: _check(f, v) for f, v in
                     dict(status=status, queue=queue, priority=priority).items() if v}
        if not requested and not note.strip():
            raise TicketError("Nothing to update: give status, queue, priority or a note")
        changes = {f: v for f, v in requested.items() if before[f] != v}
        now = _now()
        with self.conn:
            if changes:
                sets = ", ".join(f"{f} = ?" for f in changes)
                self.conn.execute(f"UPDATE tickets SET {sets}, updated_at = ? WHERE id = ?",
                                  (*changes.values(), now, ticket_id))
                audit = "; ".join(f"{f}: {before[f]} -> {v}" for f, v in changes.items())
                self.conn.execute("INSERT INTO work_notes (ticket_id, note, created_at) VALUES (?, ?, ?)",
                                  (ticket_id, f"[change] {audit}", now))
            if note.strip():
                self.conn.execute("INSERT INTO work_notes (ticket_id, note, created_at) VALUES (?, ?, ?)",
                                  (ticket_id, note.strip(), now))
                self.conn.execute("UPDATE tickets SET updated_at = ? WHERE id = ?", (now, ticket_id))
        result = self.get(ticket_id)
        # Tell the caller what really happened, so it never reports a no-op as a change.
        result["changed"] = {f: {"from": before[f], "to": v} for f, v in changes.items()}
        result["already_set"] = sorted(set(requested) - set(changes))
        result["note_added"] = bool(note.strip())
        return result
