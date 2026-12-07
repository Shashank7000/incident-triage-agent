import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from mcp_server.store import TicketError, TicketStore, parse_ticket_number, ticket_number

ROOT = Path(__file__).resolve().parents[1]
LABELS = dict(type="Incident", category="Network", queue="L2 Network", priority="medium",
              impact="User")


@pytest.fixture
def store():
    return TicketStore(":memory:")


def test_create_and_get_with_note(store):
    t = store.create("VPN drops", "VPN keeps dropping", **LABELS, note="triage: L2 Network")
    assert t["ticket"] == "INC000001" and t["status"] == "open"
    got = store.get("INC000001")
    assert got["queue"] == "L2 Network"
    assert [n["note"] for n in got["work_notes"]] == ["triage: L2 Network"]


@pytest.mark.parametrize("field,bad", [("priority", "urgent"), ("queue", "l2 network"),
                                       ("impact", "Team")])
def test_invalid_labels_rejected(store, field, bad):
    with pytest.raises(TicketError, match=f"Invalid {field}"):
        store.create("s", "d", **{**LABELS, field: bad})


def test_update_records_audit_note(store):
    store.create("s", "d", **LABELS)
    t = store.update("INC000001", priority="high", status="in_progress", note="escalated by user")
    assert (t["priority"], t["status"]) == ("high", "in_progress")
    notes = [n["note"] for n in t["work_notes"]]
    assert notes[0].startswith("[change]") and "priority: medium -> high" in notes[0]
    assert notes[-1] == "escalated by user"


def test_update_reports_noop_fields_honestly(store):
    store.create("s", "d", **LABELS)  # priority already 'medium'
    t = store.update("INC000001", priority="medium", queue="Security / SOC", note="CFO affected")
    assert t["changed"] == {"queue": {"from": "L2 Network", "to": "Security / SOC"}}
    assert t["already_set"] == ["priority"] and t["note_added"] is True
    assert not any("priority:" in n["note"] for n in t["work_notes"])  # no fake audit entry


def test_update_without_changes_is_an_error(store):
    store.create("s", "d", **LABELS)
    with pytest.raises(TicketError, match="Nothing to update"):
        store.update("INC000001")


def test_list_filters_by_status_and_queue(store):
    store.create("a", "d", **LABELS)
    store.create("b", "d", **{**LABELS, "queue": "Security / SOC"})
    store.update("INC000001", status="resolved")
    assert [t["summary"] for t in store.list()] == ["b"]
    assert [t["summary"] for t in store.list(status=None, queue="L2 Network")] == ["a"]


def test_unknown_ticket(store):
    with pytest.raises(TicketError, match="not found"):
        store.get("INC000999")


@pytest.mark.parametrize("raw,num", [("INC000042", 42), ("inc42", 42), ("42", 42), (7, 7)])
def test_ticket_number_parsing(raw, num):
    assert parse_ticket_number(raw) == num and ticket_number(num).startswith("INC")


def test_bad_ticket_number():
    with pytest.raises(TicketError):
        parse_ticket_number("ticket-abc")


def test_server_over_mcp_stdio(tmp_path):
    """Start the real MCP server as a subprocess and call its tools (no LLM)."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server.ticket_server"], cwd=str(ROOT),
        env={**os.environ, "TICKET_DB": str(tmp_path / "t.db")},
    )

    def payload(result):
        if getattr(result, "structuredContent", None):
            data = result.structuredContent
            return data.get("result", data) if "status" not in data else data
        return json.loads(result.content[0].text)

    async def scenario():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                assert names == {"create_ticket", "get_ticket", "list_tickets", "update_ticket"}
                created = payload(await session.call_tool(
                    "create_ticket", {"summary": "VPN drops", "description": "VPN keeps dropping",
                                      **LABELS}))
                assert created["status"] == "success"
                assert created["result"]["ticket"] == "INC000001"
                bad = payload(await session.call_tool(
                    "update_ticket", {"ticket": "INC000001", "priority": "urgent"}))
                assert bad["status"] == "error" and "Invalid priority" in bad["message"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=60))
