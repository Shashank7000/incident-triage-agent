"""Mock IT ticket system exposed as an MCP server (stdio transport).

Run standalone:  python -m mcp_server.ticket_server
The ADK coordinator starts it automatically as a subprocess via McpToolset.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from mcp_server.store import TicketError, TicketStore  # noqa: E402

server = MCPServer(
    name="mock-ticket-system",
    instructions="A mock ITSM ticket system. Ticket numbers look like INC000042.",
)
_store: TicketStore | None = None


def store() -> TicketStore:
    global _store
    if _store is None:
        _store = TicketStore()
    return _store


def _safe(fn, *args, **kwargs) -> dict:
    """Return validation problems as data so the agent can correct itself."""
    try:
        return {"status": "success", "result": fn(*args, **kwargs)}
    except TicketError as exc:
        return {"status": "error", "message": str(exc)}


@server.tool()
def create_ticket(summary: str, description: str, type: str, category: str, queue: str,
                  priority: str, impact: str, work_note: str = "") -> dict:
    """Create a ticket from a triaged request.

    Args:
        summary: One-line summary of the issue.
        description: The requester's full ticket text.
        type, category, queue, priority, impact: Triage labels (exact label values).
        work_note: Optional first work note, e.g. the triage reasoning and draft fix steps.
    """
    return _safe(store().create, summary, description, type, category, queue, priority, impact,
                 work_note)


@server.tool()
def get_ticket(ticket: str) -> dict:
    """Get one ticket with its work notes. ticket: number such as INC000042."""
    return _safe(store().get, ticket)


@server.tool()
def list_tickets(status: str = "open", queue: str = "", limit: int = 10) -> dict:
    """List recent tickets, newest first.

    Args:
        status: open | in_progress | resolved | closed, or "" for all.
        queue: Optional assignment group to filter by (exact label).
        limit: Maximum tickets to return (1-50).
    """
    return _safe(store().list, status or None, queue or None, limit)


@server.tool()
def update_ticket(ticket: str, status: str = "", queue: str = "", priority: str = "",
                  work_note: str = "") -> dict:
    """Change a ticket's status, queue or priority and/or add a work note.

    Every field change is recorded as an audit work note. The result's
    "changed" and "already_set" fields say what really changed; report a field
    in "already_set" as unchanged, not as updated.
    """
    return _safe(store().update, ticket, status or None, queue or None, priority or None, work_note)


if __name__ == "__main__":
    server.run("stdio")
