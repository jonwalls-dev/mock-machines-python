"""Evaluation cases for the IT Service Desk Copilot.

Each case pairs a question with (a) the tool(s) the agent should call and (b) a
grounding check on the final answer. The evals assert on **tool-call trajectory**
and **structural grounding** — "cites a real ticket id / states a number" — which
is what distinguishes a grounded answer from an invented one.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_TICKET_ID = re.compile(r"Ticket-\d{8}")


def _has_number(answer: str) -> bool:
    return any(ch.isdigit() for ch in answer)


def _cites_ticket(answer: str) -> bool:
    return bool(_TICKET_ID.search(answer))


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    # The agent should call at least one of these tools.
    expected_tools: frozenset[str]
    # Grounding predicate over the final answer text.
    grounding: Callable[[str], bool]
    grounding_desc: str


CASES: list[EvalCase] = [
    EvalCase(
        id="backlog_by_tier",
        question="Where is the ticket backlog concentrated by tier, and which tier is the pressure point?",
        expected_tools=frozenset({"ticket_operations_metrics", "find_tickets"}),
        grounding=_has_number,
        grounding_desc="states backlog counts",
    ),
    EvalCase(
        id="deflection_rate",
        question="What share of tickets are deflected by the knowledge base without an engineer?",
        expected_tools=frozenset({"ticket_operations_metrics"}),
        grounding=_has_number,
        grounding_desc="states a deflection figure",
    ),
    EvalCase(
        id="ticket_lookup",
        question="What are the status, priority, and current tier of ticket Ticket-00000005?",
        expected_tools=frozenset({"get_ticket"}),
        grounding=lambda a: "Ticket-00000005" in a,
        grounding_desc="cites Ticket-00000005",
    ),
    EvalCase(
        id="open_p1_incidents",
        question="How many P1 incidents are currently open (not Closed or Deflected)?",
        expected_tools=frozenset({"find_tickets", "ticket_operations_metrics"}),
        grounding=_has_number,
        grounding_desc="states a count",
    ),
    EvalCase(
        id="csat",
        question="How is customer satisfaction (CSAT) trending across resolved tickets?",
        expected_tools=frozenset({"ticket_operations_metrics"}),
        grounding=_has_number,
        grounding_desc="states a CSAT figure",
    ),
    EvalCase(
        id="case_report",
        question="Summarize the reported issue for case Ticket-00000006.",
        expected_tools=frozenset({"search_ticket_reports", "get_ticket"}),
        grounding=_cites_ticket,
        grounding_desc="cites a ticket id from the report",
    ),
]
