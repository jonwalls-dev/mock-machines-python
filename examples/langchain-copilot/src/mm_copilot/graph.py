"""LangGraph app entrypoint — runs the copilot on the LangChain platform.

`langgraph.json` points at ``graph``: the same `create_agent` graph the CLI builds,
compiled once when LangGraph imports this module, so ``langgraph dev`` serves it
locally in LangSmith Studio and a LangSmith Deployment runs it as a managed service.
Either way it auto-traces to LangSmith. All configuration comes from the environment
(see .env.example).
"""

from __future__ import annotations

from mm_copilot.agent import build_copilot

graph = build_copilot().agent
