"""Pytest fixtures for the copilot evals.

The tool tests run against the IT Service Desk experiment with no key. The agent
(LLM) cases need a provider key for ``MM_COPILOT_MODEL`` and skip without one.
"""

from __future__ import annotations

import os

import pytest

from mm_copilot.agent import build_copilot
from mm_copilot.config import SCENARIO_PATH, load_settings
from mm_copilot.mm_client import ServiceDeskClient

_PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def client(settings):
    with ServiceDeskClient(settings.api_url, SCENARIO_PATH, settings.request_timeout) as c:
        yield c


@pytest.fixture(scope="session")
def copilot(settings):
    provider = settings.model.split(":", 1)[0].lower()
    if not os.environ.get(_PROVIDER_KEYS.get(provider, "")):
        pytest.skip(f"no provider key for model {settings.model!r}")
    return build_copilot(settings)
