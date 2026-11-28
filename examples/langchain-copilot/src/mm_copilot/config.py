"""Runtime configuration for the IT Service Desk Copilot.

Settings come from environment variables, with a ``.env`` file in the working
directory loaded first, so the CLI, ``langgraph dev``, and a LangGraph deployment
all configure the same way.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# The public IT Service Desk scenario, as `<lab>/<workbench>/<scenario>` — the same
# path as its Studio URL, https://app.mockmachines.dev/<SCENARIO_PATH>.
SCENARIO_PATH = "business-examples/published/it-service-desk"


@dataclass(frozen=True)
class Settings:
    """Resolved copilot settings, read once from the environment."""

    api_url: str
    """Base URL of the Mock Machines REST API."""

    model: str
    """A LangChain ``init_chat_model`` spec, e.g. ``anthropic:claude-haiku-4-5``."""

    request_timeout: float
    """HTTP timeout, in seconds, for calls to the Mock Machines API."""


def load_settings() -> Settings:
    load_dotenv(".env")
    return Settings(
        api_url=os.environ.get("MM_API_URL", "https://api.mockmachines.dev").rstrip("/"),
        model=os.environ.get("MM_COPILOT_MODEL", "anthropic:claude-haiku-4-5"),
        request_timeout=float(os.environ.get("MM_REQUEST_TIMEOUT", "60")),
    )
