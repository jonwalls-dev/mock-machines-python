"""LangChain tools that let the agent operate the IT service desk.

Each tool is a thin, well-described wrapper over one Mock Machines REST call (or a
small aggregation of a few). The factory closes over a bound `ServiceDeskClient`,
so the agent never sees ids or URLs — it sees service-desk verbs (`find_tickets`,
`get_ticket`, `ticket_operations_metrics`, `advance_ticket`) whose descriptions
tell the model when to reach for each. API errors are returned to the model as the
tool result (``handle_tool_error=True``) so it can correct itself.
"""

from __future__ import annotations

import json
from collections import Counter

from langchain_core.tools import BaseTool, tool

from .mm_client import ServiceDeskClient

# Fields worth surfacing when listing a ticket compactly (keeps token cost down).
_SUMMARY_FIELDS = (
    "ID",
    "current_state",
    "ticket_type",
    "category",
    "priority",
    "impact",
    "urgency",
    "tier_level",
    "engineer_id",
)

_GROUP_BY = {"current_state", "priority", "tier_level", "ticket_type", "category"}


def _summary(ticket: dict) -> dict:
    return {k: ticket.get(k) for k in _SUMMARY_FIELDS if k in ticket}


def build_structured_tools(client: ServiceDeskClient) -> list[BaseTool]:
    """Return the structured (non-RAG) tools bound to `client`."""

    @tool
    def find_tickets(
        state: str | None = None,
        ticket_type: str | None = None,
        priority: str | None = None,
        tier_level: int | None = None,
        category: str | None = None,
        limit: int = 20,
    ) -> str:
        """Find tickets, filtered server-side. Use for questions like "how many
        tickets are in Triage at L1?" or "list open P1 incidents".

        Args:
            state: lifecycle state — New, Triage, In Progress, Escalated, Resolved,
                Closed, Deflected. Comma-separate for multiple.
            ticket_type: "Incident" or "Service Request".
            priority: P1, P2, P3, or P4.
            tier_level: current support tier as an integer (1=L1, 2=L2, 3=L3).
            category: e.g. Outage, Bug, Security, Access Request, Provisioning, How-To.
            limit: maximum tickets to return (the total matching count is always given).
        """
        predicates = {
            "ticket_type": ticket_type,
            "priority": priority,
            "category": category,
            "tier_level": None if tier_level is None else str(tier_level),
        }
        data = client.list_instances(
            "Ticket",
            state=state,
            predicates={k: v for k, v in predicates.items() if v},
            limit=limit,
        )
        instances = data["instances"]
        return json.dumps(
            {
                "total_matching": data["total"],
                "returned": len(instances),
                "tickets": [_summary(t) for t in instances],
            },
            indent=2,
        )

    @tool
    def get_ticket(ticket_id: str) -> str:
        """Get one ticket's full record by id (e.g. "Ticket-00000005"): its state,
        type, category, impact/urgency/priority, SLA target, current tier, assigned
        engineer, reopen count, and lifecycle timestamps."""
        return json.dumps(client.get_instance("Ticket", ticket_id), indent=2)

    @tool
    def ticket_operations_metrics(group_by: str = "current_state") -> str:
        """Compute service-desk analytics across ALL tickets: counts by group, the
        current backlog (Triage + Escalated), KB-deflection / escalation / reopen
        rates, and the CSAT distribution from the surveys. Use for "where's the
        backlog?", "what's the deflection rate?", "how's CSAT?", "escalation rate".

        Args:
            group_by: one of current_state, priority, tier_level, ticket_type, category.
        """
        if group_by not in _GROUP_BY:
            group_by = "current_state"
        tickets = client.list_instances("Ticket", limit=1_000_000)["instances"]
        total = len(tickets)

        by_state = Counter(str(t.get("current_state")) for t in tickets)
        escalated = sum(1 for t in tickets if int(t.get("tier_level") or 1) > 1)
        reopened = sum(1 for t in tickets if int(t.get("reopen_count") or 0) > 0)

        # CSAT lives on the Survey entity — one per resolution, scored once responded.
        surveys = client.list_instances("Survey", state="Responded", limit=1_000_000)
        scores = [int(s["csat_score"]) for s in surveys["instances"] if s.get("csat_score")]

        result = {
            "total_tickets": total,
            f"counts_by_{group_by}": dict(Counter(str(t.get(group_by)) for t in tickets)),
            "open_backlog_triage_plus_escalated": by_state["Triage"] + by_state["Escalated"],
            "kb_deflection_rate": round(by_state["Deflected"] / total, 3) if total else None,
            "escalation_rate": round(escalated / total, 3) if total else None,
            "reopen_rate": round(reopened / total, 3) if total else None,
            "csat_responses": len(scores),
            "csat_distribution": dict(sorted(Counter(scores).items())),
            "csat_mean": round(sum(scores) / len(scores), 2) if scores else None,
        }
        return json.dumps(result, indent=2)

    @tool
    def advance_ticket(ticket_id: str, event: str) -> str:
        """Fire a workflow event on a ticket to advance it (a WRITE action). The
        valid events depend on the ticket's current state — call get_ticket first
        if unsure. Examples: "Triaged", "Assign Engineer", "Resolve", "Escalate",
        "Reopen", "Close". Returns the outcome ("fired" or "stayed") and the
        ticket's new state."""
        return json.dumps(client.request_event("Ticket", ticket_id, event), indent=2)

    tools: list[BaseTool] = [find_tickets, get_ticket, ticket_operations_metrics, advance_ticket]
    for t in tools:
        t.handle_tool_error = True
    return tools
