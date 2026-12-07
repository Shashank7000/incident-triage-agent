"""ADK agents for IT incident triage.

incident_coordinator (root_agent)
    ├── knowledge_agent  (AgentTool) -> search_similar_incidents
    └── triage_agent     (AgentTool) -> TriageResult (structured output)
"""
from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv
from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from .schemas import LABELS, TriageResult
from .tools import search_similar_incidents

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

COORDINATOR_INSTRUCTION = """\
You are the incident coordinator for an IT service desk. When the user gives
you a ticket (or describes an IT issue):
1. Call `knowledge_agent` with the full ticket text to fetch similar past tickets.
2. Call `triage_agent` with the full ticket text followed by the similar past
   tickets you received, under a heading "Similar past tickets:".
3. Reply to the user with a short triage note in Markdown:
   - **Type / Category / Queue / Priority / Impact** taken exactly from the
     triage result (do not change any label).
   - **Why:** the triage reasoning in one or two sentences.
   - **Similar tickets:** up to three summaries from the knowledge agent.
   - **Next step:** one suggested first action for the assigned queue.
If the message is not an IT ticket, ask the user for the ticket text instead.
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

root_agent = LlmAgent(
    name="incident_coordinator",
    model=MODEL,
    description="Coordinates retrieval and triage of IT incident tickets.",
    instruction=COORDINATOR_INSTRUCTION,
    tools=[AgentTool(agent=knowledge_agent), AgentTool(agent=triage_agent)],
)
