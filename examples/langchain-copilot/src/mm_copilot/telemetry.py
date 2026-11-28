"""LangSmith tracing wiring — the "LangChain platform" live-dashboards layer.

LangChain's ``create_agent`` auto-traces to LangSmith whenever the LangSmith
environment is set (``LANGSMITH_TRACING=true`` + ``LANGSMITH_API_KEY``); the SDK
reads those from the environment, so there is nothing to import or initialise.

What this module adds is the *labelling* that makes the live Monitoring dashboards
useful: a stable project name, tags, and per-run metadata (scenario, experiment,
model) passed as the run config to ``agent.invoke``. In LangSmith those become the
group-by / filter facets on the dashboard. With tracing off, the same config is
passed and simply ignored.
"""

from __future__ import annotations

import os
from typing import Any

# The tags every copilot run carries (dashboard facets).
BASE_TAGS = ["itsm", "it-service-desk-copilot"]


def tracing_enabled() -> bool:
    """True when the LangSmith environment is configured to export traces."""
    flag = os.environ.get("LANGSMITH_TRACING", os.environ.get("LANGCHAIN_TRACING_V2", ""))
    return flag.lower() in {"1", "true", "yes"} and bool(
        os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    )


def project_name() -> str:
    return os.environ.get("LANGSMITH_PROJECT", os.environ.get("LANGCHAIN_PROJECT", "itsm-copilot"))


def run_config(
    *,
    scenario: str,
    experiment: str,
    model: str,
    extra_tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Build the LangChain run config that labels a traced agent run.

    Safe to pass to ``agent.invoke`` whether or not tracing is enabled — the tags and
    metadata are simply ignored by the runtime when nothing is exporting them.
    """
    md = {
        "scenario": scenario,
        "experiment": experiment,
        "model": model,
    }
    if metadata:
        md.update(metadata)
    config: dict[str, Any] = {
        "tags": BASE_TAGS + (extra_tags or []),
        "metadata": md,
    }
    if run_name:
        config["run_name"] = run_name
    return config


def status_line() -> str:
    """A one-line human hint about where the traces are going."""
    if tracing_enabled():
        return f"[LangSmith tracing ON → project '{project_name()}' — view live dashboards in LangSmith]"
    return "[LangSmith tracing off — set LANGSMITH_TRACING=true + LANGSMITH_API_KEY to stream dashboards]"
