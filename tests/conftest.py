import pandas as pd
import pytest

from incident_triage.knowledge_base import TfidfKnowledgeBase


def _ticket(cid, body, summary, type_, category, queue, priority, impact):
    return dict(custom_id=cid, body=body, summary=summary, type=type_, category=category,
                queue=queue, priority=priority, impact=impact, escalation_status=False)


@pytest.fixture
def tickets_df() -> pd.DataFrame:
    return pd.DataFrame([
        _ticket("a1", "VPN keeps dropping while working remotely, tunnel times out",
                "VPN disconnects for remote user", "Incident", "Network", "L2 Network", "medium", "User"),
        _ticket("a2", "Password reset needed, account locked after failed sign-in attempts",
                "Locked account needs reset", "Service Request", "Access Management",
                "Identity & Access Management", "low", "User"),
        _ticket("a3", "Production database replication lag causing order failures for all customers",
                "DB replication lag breaks orders", "Incident", "Database", "L3 Database / DBA",
                "critical", "Organization"),
        _ticket("a4", "Suspicious sign-in attempts from unknown location on finance portal",
                "Unknown-location sign-ins on finance portal", "Problem", "Security",
                "Security / SOC", "high", "Department"),
    ])


@pytest.fixture
def kb(tickets_df) -> TfidfKnowledgeBase:
    return TfidfKnowledgeBase(tickets_df)
