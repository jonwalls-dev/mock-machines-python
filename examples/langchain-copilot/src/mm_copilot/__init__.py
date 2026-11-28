"""IT Service Desk Copilot — a LangChain agent over the Mock Machines IT Service Desk."""

from .agent import Copilot, ask, build_copilot
from .config import Settings, load_settings
from .mm_client import MockMachinesError, ServiceDeskClient

__all__ = [
    "Copilot",
    "MockMachinesError",
    "ServiceDeskClient",
    "Settings",
    "ask",
    "build_copilot",
    "load_settings",
]
