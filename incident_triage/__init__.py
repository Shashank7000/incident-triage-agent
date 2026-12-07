"""Incident triage agents.

`adk web` discovers `root_agent` through `incident_triage.agent`. The submodule
is imported lazily (PEP 562) so lightweight users such as the MCP ticket server
can import `incident_triage.schemas` without loading the whole ADK stack.
"""
import importlib


def __getattr__(name: str):
    if name == "agent":
        return importlib.import_module(".agent", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
