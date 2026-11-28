"""The IT Service Desk Copilot: a LangChain tool-calling agent.

`build_copilot()` binds to the IT Service Desk experiment on Mock Machines,
assembles the tools (the structured REST tools plus the RAG retriever over the case
reports), and builds a LangChain `create_agent` agent. `ask()` runs one question and
returns the raw LangGraph message list; `main()` is the CLI entry point.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage

from . import telemetry
from .config import SCENARIO_PATH, Settings, load_settings
from .mm_client import ServiceDeskClient
from .rag import build_corpus, build_retriever_tool
from .tools import build_structured_tools

SYSTEM_PROMPT = """\
You are the IT Service Desk Copilot for an ITSM (IT service management) platform. \
You help service-desk managers understand and act on the live book of tickets.

The platform runs a workflow: a Requester raises a ticket (an Incident or a Service \
Request) -> it is either Deflected by a knowledge-base article at intake, or Triaged \
and assigned to an engineer at its current tier (L1) whose caseload is capped -> the \
engineer works it In Progress -> it is Resolved, or Escalated up a tier (L1->L2->L3, \
which re-routes it to the next tier's pool) -> a Resolved ticket may Reopen or Close. \
Every resolution triggers a CSAT survey. Types are Incident / Service Request; \
priorities are P1..P4 (from an impact x urgency matrix); tiers are 1/2/3 (L1/L2/L3). \
The L3 pool is a single engineer, so escalated tickets back up there.

Use the tools to answer:
- find_tickets / get_ticket for status and lookups,
- ticket_operations_metrics for backlog, deflection / escalation / reopen rates, and CSAT,
- search_ticket_reports for the narrative content of the case reports,
- advance_ticket only when explicitly asked to change a ticket's state.

Rules: never invent ticket ids, counts, or figures — ground every ticket-specific \
statement in a tool result. Cite tickets by their exact id (e.g. Ticket-00000005). \
Be concise and lead with the answer."""


@dataclass
class Copilot:
    """A built agent plus the Mock Machines experiment it is bound to."""

    agent: Any
    client: ServiceDeskClient
    model: str


def build_copilot(settings: Settings | None = None) -> Copilot:
    """Bind to the IT Service Desk experiment, assemble the tools (the structured REST
    tools plus the RAG retriever over the case reports), and build the agent."""
    settings = settings or load_settings()
    client = ServiceDeskClient(settings.api_url, SCENARIO_PATH, settings.request_timeout)
    tools = build_structured_tools(client)
    tools.append(build_retriever_tool(build_corpus(client)))
    agent = create_agent(init_chat_model(settings.model), tools=tools, system_prompt=SYSTEM_PROMPT)
    return Copilot(agent=agent, client=client, model=settings.model)


def ask(copilot: Copilot, question: str) -> list[Any]:
    """Run one question and return the full LangGraph message list.

    The run is labelled for LangSmith (tags + metadata + run name) so it shows up
    richly on the live Monitoring dashboards; the config is a no-op when tracing is
    off.
    """
    config = telemetry.run_config(
        scenario=copilot.client.scenario_path,
        experiment=copilot.client.experiment_id,
        model=copilot.model,
        run_name=question[:60],
    )
    result = copilot.agent.invoke({"messages": [HumanMessage(question)]}, config=config)
    return result["messages"]


def tool_calls_in(messages: list[Any]) -> list[str]:
    """Names of every tool the agent called, in order — the trajectory the evals check."""
    names: list[str] = []
    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            names.append(call["name"])
    return names


def final_answer(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str):
                return msg.content
            # Some providers return content as a list of blocks.
            return "".join(
                block.get("text", "") for block in msg.content if isinstance(block, dict)
            )
    return ""


# A curated batch that spans every tool, so `mm-copilot demo` populates the LangSmith
# Monitoring dashboard with a varied, comparable stream of traced runs.
DEMO_QUESTIONS = [
    "Where is the ticket backlog concentrated by tier, and which tier is the pressure point?",
    "What share of tickets are deflected by the knowledge base, and what's the escalation rate?",
    "How is CSAT trending across resolved tickets?",
    "How many P1 incidents are currently open (not Closed or Deflected)?",
    "List a few tickets currently sitting in Escalated.",
    "Summarize the reported issue for case Ticket-00000006.",
]


def _print_binding(copilot: Copilot) -> None:
    print(telemetry.status_line(), file=sys.stderr)
    print(
        f"[scenario={copilot.client.scenario_path} "
        f"experiment={copilot.client.experiment_id} model={copilot.model}]\n",
        file=sys.stderr,
    )


def _run_one(copilot: Copilot, question: str) -> int:
    try:
        messages = ask(copilot, question)
    except Exception as exc:  # surface LLM/auth errors cleanly, not as a traceback
        print(f"agent error: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "check MM_COPILOT_MODEL and the matching provider API key "
            "(e.g. ANTHROPIC_API_KEY).",
            file=sys.stderr,
        )
        return 1
    trajectory = tool_calls_in(messages)
    if trajectory:
        print(f"[tools called: {', '.join(trajectory)}]", file=sys.stderr)
    print(final_answer(messages))
    return 0


def run_demo() -> int:
    """Run the curated batch — one traced run per question — to fill the dashboards."""
    copilot = build_copilot()
    _print_binding(copilot)
    for i, question in enumerate(DEMO_QUESTIONS, 1):
        print(f"\n=== [{i}/{len(DEMO_QUESTIONS)}] {question} ===")
        _run_one(copilot, question)
    print("\n[demo complete — open your LangSmith project's Monitoring tab to see the runs]", file=sys.stderr)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "demo":
        return run_demo()

    question = " ".join(args).strip()
    if not question:
        print('usage: mm-copilot "<your question about the service desk>"', file=sys.stderr)
        print('       mm-copilot demo   # run a batch to populate the LangSmith dashboards', file=sys.stderr)
        return 2

    copilot = build_copilot()
    _print_binding(copilot)
    return _run_one(copilot, question)


if __name__ == "__main__":
    raise SystemExit(main())
