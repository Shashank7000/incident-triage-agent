"""Label sets and the structured triage output.

Label values match lvogel/itsm-tickets-synthesized exactly (spelling and case).
"""
from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, Field

TicketType = Literal["Incident", "Service Request", "Problem"]

Category = Literal[
    "Access Management",
    "Software",
    "Hardware",
    "Security",
    "Network",
    "Cloud & Infrastructure",
    "Email & Collaboration",
    "Service Request / Provisioning",
    "Telephony",
    "Database",
]

Queue = Literal[
    "Identity & Access Management",
    "L1 Service Desk",
    "L2 Desktop Support",
    "L2 Network",
    "L3 Server / Infrastructure",
    "L3 Database / DBA",
    "Applications / Software Engineering",
    "Cloud / DevOps",
    "Security / SOC",
    "Vendor / Third-Party Support",
]

Priority = Literal["low", "medium", "high", "critical"]

Impact = Literal["User", "Department", "Organization"]

LABELS: dict[str, tuple[str, ...]] = {
    "type": get_args(TicketType),
    "category": get_args(Category),
    "queue": get_args(Queue),
    "priority": get_args(Priority),
    "impact": get_args(Impact),
}


class TriageResult(BaseModel):
    """Structured triage decision for a single ticket."""

    type: TicketType = Field(description="Ticket type.")
    category: Category = Field(description="Technical category of the issue.")
    queue: Queue = Field(description="Assignment group that should own the ticket.")
    priority: Priority = Field(description="Urgency combined with business impact.")
    impact: Impact = Field(description="Breadth of who is affected.")
    reasoning: str = Field(description="One to three sentences justifying the labels.")
