"""Evaluate the copilot's tools and agent against the IT Service Desk experiment.

Two layers:

* The tool tests — no LLM. They prove the tools return correct, grounded data from
  the IT Service Desk experiment (the substrate the agent reasons over).
* ``test_agent_case`` — the real agent loop, parametrized over the eval dataset.
  Each asserts the agent called an expected tool and grounded its answer. Skipped
  when no provider key is set. With the ``LANGSMITH_*`` variables set, the runs are
  traced too.
"""

from __future__ import annotations

import json

import pytest

from mm_copilot.agent import ask, final_answer, tool_calls_in
from mm_copilot.rag import build_corpus, build_retriever_tool
from mm_copilot.tools import build_structured_tools

from .dataset import CASES


# --- tool layer (no LLM) ------------------------------------------------------


@pytest.fixture(scope="session")
def tools(client):
    return {t.name: t for t in build_structured_tools(client)}


def test_find_tickets_filters(tools):
    out = json.loads(tools["find_tickets"].invoke({"state": "Triage", "ticket_type": "Incident", "limit": 5}))
    assert out["total_matching"] >= out["returned"]
    for ticket in out["tickets"]:
        assert ticket["current_state"] == "Triage"
        assert ticket["ticket_type"] == "Incident"


def test_get_ticket(tools):
    out = json.loads(tools["get_ticket"].invoke({"ticket_id": "Ticket-00000001"}))
    assert out["ID"] == "Ticket-00000001"


def test_unknown_ticket_is_returned_to_the_model(tools):
    out = tools["get_ticket"].invoke({"ticket_id": "Ticket-99999999"})
    assert "404" in out


def test_metrics_shape(tools):
    out = json.loads(tools["ticket_operations_metrics"].invoke({"group_by": "priority"}))
    assert out["total_tickets"] > 0
    assert set(out["counts_by_priority"]) <= {"P1", "P2", "P3", "P4"}
    assert 0 <= out["kb_deflection_rate"] <= 1
    assert out["csat_responses"] > 0


def test_rag_retrieval(client):
    corpus = build_corpus(client)
    assert corpus
    hit = build_retriever_tool(corpus).invoke({"query": corpus[0].page_content[:200]})
    assert corpus[0].metadata["ticket_id"] in hit


# --- agent layer (LLM) --------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_agent_case(copilot, case):
    messages = ask(copilot, case.question)
    trajectory = set(tool_calls_in(messages))
    answer = final_answer(messages)

    assert trajectory & case.expected_tools, (
        f"[{case.id}] expected one of {sorted(case.expected_tools)}, "
        f"agent called {sorted(trajectory)}"
    )
    assert case.grounding(answer), (
        f"[{case.id}] answer not grounded ({case.grounding_desc}): {answer!r}"
    )
