"""ADK agents for IT incident triage.

incident_coordinator (root_agent)
    ├── knowledge_agent   (AgentTool) -> search_similar_incidents
    ├── triage_agent      (AgentTool) -> TriageResult (structured output)
    ├── resolution_agent  (AgentTool) -> draft fix steps
    └── McpToolset        (MCP stdio) -> mock ticket system (create/get/list/update)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from .schemas import LABELS, TriageResult
from .tools import search_similar_incidents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(find_dotenv(usecwd=True))
MODEL = os.getenv("MODEL", "gemini-3.5-flash")
THINKING_LEVEL = os.getenv("THINKING_LEVEL", "low")


def _bullets(values: tuple[str, ...]) -> str:
    return "\n".join(f"  - {v}" for v in values)


KNOWLEDGE_INSTRUCTION = """\
You retrieve similar past IT tickets.
Call `search_similar_incidents` exactly once with the ticket text you were given
(top_k=5 unless asked otherwise). Then return the results as a compact numbered
list, one ticket per item:
  summary | type | category | queue | priority | impact | score
     symptoms: the key symptoms from the ticket body in at most 25 words
Do not invent tickets or labels. If the tool returns an error or no results,
say so plainly.
"""

TRIAGE_INSTRUCTION = f"""\
You are an IT service desk triage analyst. Classify the ticket you are given.
The input may also contain similar past tickets with their labels; treat them as
evidence about how this organisation labels tickets, not as ground truth for the
new ticket. Base your decision on what the new ticket actually says.

Use only these labels.

type:
{_bullets(LABELS["type"])}
  Incident = something that worked is now broken or degraded.
  Service Request = a request for access, a new item, a change or information.
  Problem = investigation of the underlying cause of a recurring or widespread
  issue, or a request for root-cause analysis.

category:
{_bullets(LABELS["category"])}

queue (assignment group):
{_bullets(LABELS["queue"])}
  Route to the group that can resolve it. L1 Service Desk handles simple
  how-to questions and first-line fixes; L2/L3 groups handle their specialties;
  Vendor / Third-Party Support is for issues owned by an external provider.

impact (how widely the issue reaches):
  - User: one person, or a few people acting independently.
  - Department: a team, site, department or a shared business function.
  - Organization: the whole company, customers, or a company-wide system.

priority (urgency combined with impact):
  - critical: a major outage or active security incident with broad impact,
    or a core business service is down with no workaround.
  - high: significant disruption, a deadline or revenue at risk, a security
    concern, or a group of users blocked; or one user fully blocked from
    essential work with no workaround.
  - medium: degraded service or one user affected but a workaround exists;
    the default for ordinary incidents.
  - low: a question, cosmetic issue, routine request or future-dated need.
  Do not raise priority just because the requester sounds frustrated.

Return a JSON object that matches the output schema, with a short `reasoning`
(one to three sentences).
"""

RESOLUTION_INSTRUCTION = """\
You are a senior IT support engineer drafting first-response fix steps.
Your input is a new ticket, its triage labels and similar past tickets.
The knowledge base records past symptoms and labels but NOT how they were fixed,
so use the similar tickets to recognise the likely failure pattern, then apply
standard IT practice for the assigned queue.

Reply in Markdown with exactly these parts:
**Likely cause:** one sentence; say "unclear" if the ticket does not support a guess.
**Draft fix steps:** 3-6 numbered, concrete steps in the order an engineer
should try them, safest and least disruptive first. Mark any step that changes
production systems, deletes data or affects other users with "(needs approval)".
**Ask the requester:** up to two facts that would change the plan, or "none".
**Based on:** the summaries of the similar tickets you used, or "general practice".
Never invent ticket numbers, hostnames, people or past fixes.
"""

COORDINATOR_INSTRUCTION = """\
You are the incident coordinator for an IT service desk. When the user gives
you a new ticket (or describes an IT issue):
1. Call `knowledge_agent` with the full ticket text to fetch similar past tickets.
2. Call `triage_agent` with the full ticket text followed by the similar past
   tickets you received, under a heading "Similar past tickets:".
3. Call `resolution_agent` with the ticket text, the triage labels and the
   similar past tickets.
4. If ticket-system tools are available, call `create_ticket` with a one-line
   summary, the full ticket text as description, the exact triage labels, and a
   work_note containing the triage reasoning and the draft fix steps.
5. Reply with a short triage note in Markdown:
   - **Ticket:** the ticket number returned by `create_ticket` (omit if none).
   - **Type / Category / Queue / Priority / Impact** taken exactly from the
     triage result (never change a label).
   - **Why:** the triage reasoning in one or two sentences.
   - **Draft fix steps:** from the resolution agent, keeping "(needs approval)" marks.
   - **Similar tickets:** up to three summaries.

For requests about existing tickets ("show INC000003", "list open tickets for
L2 Network", "escalate INC000003 to high", "mark it resolved"), use the
ticket-system tools directly and report what changed. Labels must be exact
values from the triage label sets. If a tool returns an error, explain it and
do not pretend the change happened.
If the message is neither an IT issue nor a ticket request, ask for the ticket text.
"""

knowledge_agent = LlmAgent(
    name="knowledge_agent",
    model=MODEL,
    description="Finds similar past IT tickets and their labels in the knowledge base.",
    instruction=KNOWLEDGE_INSTRUCTION,
    tools=[search_similar_incidents],
)

def _thinking_config(level: str | None) -> types.GenerateContentConfig | None:
    """Map 'minimal'/'low'/'medium'/'high' (or 'default') to a generation config."""
    if not level or level.lower() == "default":
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level.upper())
    )


def build_triage_agent(model: str | None = None, thinking: str | None = None) -> LlmAgent:
    """Create the triage agent (also used directly by the evaluation script).

    Classification needs little reasoning, so thinking defaults to "low":
    thinking tokens are billed as output and dominate the cost per call.
    """
    return LlmAgent(
        name="triage_agent",
        model=model or MODEL,
        generate_content_config=_thinking_config(thinking or THINKING_LEVEL),
        description=(
            "Classifies an IT ticket into type, category, queue, priority and impact. "
            "Pass the ticket text, optionally followed by similar past tickets."
        ),
        instruction=TRIAGE_INSTRUCTION,
        output_schema=TriageResult,
        output_key="triage_result",
    )


triage_agent = build_triage_agent()

resolution_agent = LlmAgent(
    name="resolution_agent",
    model=MODEL,
    description=(
        "Drafts first-response fix steps for a triaged ticket. Pass the ticket text, "
        "its triage labels and the similar past tickets."
    ),
    instruction=RESOLUTION_INSTRUCTION,
)


def build_ticket_toolset():
    """Mock ticket system served over MCP (stdio subprocess), or None if disabled.

    Set ENABLE_TICKET_MCP=false to run without it.
    """
    if os.getenv("ENABLE_TICKET_MCP", "true").lower() in {"0", "false", "no"}:
        return None
    from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
    from mcp import StdioServerParameters

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,  # the venv's Python
                args=["-m", "mcp_server.ticket_server"],
                cwd=str(PROJECT_ROOT),
            ),
            timeout=30,
        ),
        tool_filter=["create_ticket", "get_ticket", "list_tickets", "update_ticket"],
    )


ticket_toolset = build_ticket_toolset()

root_agent = LlmAgent(
    name="incident_coordinator",
    model=MODEL,
    description="Coordinates retrieval, triage, fix drafting and ticket logging for IT incidents.",
    instruction=COORDINATOR_INSTRUCTION,
    tools=[
        AgentTool(agent=knowledge_agent),
        AgentTool(agent=triage_agent),
        AgentTool(agent=resolution_agent),
        *([ticket_toolset] if ticket_toolset else []),
    ],
)
