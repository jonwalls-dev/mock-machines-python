"""A thin HTTP client for the IT Service Desk experiment on Mock Machines.

Transport only — no agent logic. `ServiceDeskClient` addresses the scenario by its
public path, binds to the scenario's ready experiment, and wraps the handful of
REST calls the LangChain tools in `tools.py` and `rag.py` compose:

    GET  /scenarios/{lab}/{workbench}/{scenario}           -> {id, api_path, ...}
    GET  {experiment}                                      -> {id, status, ...}
    GET  {experiment}/{type}?_state=&field=value&_limit=   -> {total, instances:[...]}
    GET  {experiment}/{type}/{id}                          -> {...fields}
    POST {experiment}/{type}/{id}/request   {event}        -> {previous_state, new_state, outcome, ...}
    GET  {experiment}/documents                            -> {documents:[{entity_id, title, html, ...}]}
    POST {experiment}/documents                            -> generate the case reports

where ``{experiment}`` is ``/scenarios/{lab}/{workbench}/{scenario}/experiment``, the
scenario's one experiment.
"""

from __future__ import annotations

from typing import Any

import httpx
from langchain_core.tools import ToolException

# Generating the case reports is one synchronous LLM-backed call on the server.
_GENERATE_TIMEOUT = 300.0


class MockMachinesError(ToolException):
    """A non-2xx response from the Mock Machines API.

    A `ToolException`, so a tool built with ``handle_tool_error=True`` hands the
    message back to the model instead of aborting the run.
    """


class ServiceDeskClient:
    """Synchronous REST client bound to the scenario's ready experiment."""

    def __init__(self, api_url: str, scenario_path: str, timeout: float = 60.0) -> None:
        self._http = httpx.Client(base_url=api_url, timeout=timeout)
        self.scenario_path = scenario_path
        scenario = self._request("GET", f"/scenarios/{scenario_path}").json()
        self.scenario_id: str = scenario["id"]
        self._experiment = f"{scenario['api_path']}/experiment"
        experiment = self._request("GET", self._experiment).json()
        if experiment["status"] != "ready":
            raise MockMachinesError(f"{scenario_path} has no ready experiment")
        self.experiment_id: str = experiment["id"]

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        resp = self._http.request(method, path, **kwargs)
        if resp.status_code >= 400:
            raise MockMachinesError(f"{method} {path} -> {resp.status_code}: {resp.text[:500]}")
        return resp

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ServiceDeskClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- entities ----------------------------------------------------------

    def list_instances(
        self,
        entity_type: str,
        state: str | None = None,
        predicates: dict[str, str] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """List instances of one entity type, filtered server-side.

        `state` maps to the `_state` control (comma-separated for several states);
        `predicates` are field-equality filters (`field=value`).
        """
        params: dict[str, str] = dict(predicates or {})
        if state:
            params["_state"] = state
        if limit is not None:
            params["_limit"] = str(limit)
        return self._request("GET", f"{self._experiment}/{entity_type}", params=params).json()

    def get_instance(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        return self._request("GET", f"{self._experiment}/{entity_type}/{entity_id}").json()

    def request_event(self, entity_type: str, entity_id: str, event: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"{self._experiment}/{entity_type}/{entity_id}/request",
            json={"event": event},
        ).json()

    # -- documents ---------------------------------------------------------

    def documents(self) -> list[dict[str, Any]]:
        """The experiment's generated case reports."""
        return self._request("GET", f"{self._experiment}/documents").json()["documents"]

    def generate_documents(self) -> None:
        """Generate the case reports (the server persists them for `documents()`)."""
        self._request("POST", f"{self._experiment}/documents", timeout=_GENERATE_TIMEOUT)
