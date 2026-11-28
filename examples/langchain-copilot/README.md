# IT Service Desk Copilot — a LangChain agent on Mock Machines

A tool-calling agent built with **LangChain**, packaged as a **LangGraph** app, with every
run traced to **LangSmith** for live monitoring dashboards.

The agent operates the public **IT Service Desk** scenario on Mock Machines —
[app.mockmachines.dev/business-examples/published/it-service-desk](https://app.mockmachines.dev/business-examples/published/it-service-desk)
— a simulated IT service-management desk of ~1,000 tickets, CSAT surveys and AI-written
case reports, served by the REST API at `https://api.mockmachines.dev`. No Mock Machines
account or key is needed.

```
 IT Service Desk Copilot (Python)                     Mock Machines
 create_agent(model, tools, system_prompt)            api.mockmachines.dev
   find_tickets · get_ticket                            GET  …/Ticket?_state=&priority=…
   ticket_operations_metrics           ── HTTPS ──▶     GET  …/Ticket · …/Survey
   search_ticket_reports (RAG)                          GET  …/documents
   advance_ticket (write)                               POST …/Ticket/{id}/request
   │
   └── every run traces ──▶ LangSmith: Monitoring · Traces
```

## The LangChain pieces

| Piece | Where | What it shows |
|-------|-------|---------------|
| `create_agent` + `init_chat_model` | `agent.py` | a provider-agnostic tool-calling agent; the model is one env var |
| `@tool` functions | `tools.py` | REST calls wrapped as typed tools whose docstrings steer the model; API errors return to the model (`handle_tool_error`) |
| `create_retriever_tool` over an `InMemoryVectorStore` | `rag.py`, `embeddings.py` | RAG over the case reports, with a local embedding (no embedding API key) |
| LangGraph graph factory | `graph.py`, `langgraph.json` | the same agent served by `langgraph dev` / LangSmith Studio and LangSmith Deployment |
| run config: tags + metadata | `telemetry.py` | the facets the LangSmith dashboards filter and group by |
| trajectory + grounding evals | `evals/` | pytest asserting which tools the agent called and that answers cite real data |

The tools:

| Tool | What it does |
|------|--------------|
| `find_tickets` | list/filter tickets by state, type, priority, tier, category |
| `get_ticket` | one ticket's full record |
| `ticket_operations_metrics` | backlog, KB-deflection / escalation / reopen rates, CSAT distribution |
| `search_ticket_reports` | semantic search over the case reports (the requester's issue, the engineer's resolution note) |
| `advance_ticket` *(write)* | fire a workflow event on a ticket (Resolve, Escalate, Close, …) |

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).
- An **Anthropic** API key for the agent's model (or OpenAI — see Notes).
- A **LangSmith** account (the free Developer tier is enough) and a **Service Key**:
  [smith.langchain.com](https://smith.langchain.com) → **Settings → API Keys → Create
  Service Key**. Prefer a Service Key to a Personal Access Token: it is a service principal,
  not tied to one person, and can be scoped to a workspace.

## 1. Install and configure

```bash
cd examples/langchain-copilot
uv sync --extra dev        # 'dev' adds pytest and the langgraph CLI
cp .env.example .env       # then fill in your keys
```

| Env var | Default | Meaning |
|---------|---------|---------|
| `MM_COPILOT_MODEL` | `anthropic:claude-haiku-4-5` | an `init_chat_model` spec (`provider:model`) |
| `ANTHROPIC_API_KEY` | — | the model provider's key |
| `LANGSMITH_TRACING` | — | `true` to trace runs to LangSmith |
| `LANGSMITH_API_KEY` | — | your LangSmith Service Key |
| `LANGSMITH_PROJECT` | `itsm-copilot` | the LangSmith project the runs and dashboards live under |
| `LANGSMITH_WORKSPACE_ID` | — | the workspace to trace into; required for an organisation-scoped Service Key (otherwise LangSmith answers `403 Forbidden`) |

The `.env` in this directory is loaded automatically by the CLI, the evals and `langgraph dev`.

## 2. Run the copilot — three modes, one graph

```bash
# a) CLI — one question
uv run mm-copilot "Where is the ticket backlog by tier, and is L3 the bottleneck?"
uv run mm-copilot "What's the KB-deflection rate, and how is CSAT trending?"
uv run mm-copilot "Summarize the case report for Ticket-00000006."

# b) Batch — a varied stream of runs to populate the LangSmith dashboards
uv run mm-copilot demo

# c) LangSmith Studio — serves the graph locally and opens it in Studio
uv run langgraph dev
```

## 3. Watch the dashboards

Open [smith.langchain.com](https://smith.langchain.com) → project `itsm-copilot`:

- **Traces** — each run as a waterfall: the model's tool calls, each tool's input and
  output, and the final answer. Runs are tagged `itsm` and `it-service-desk-copilot` and
  carry `scenario`, `experiment` and `model` metadata to filter and group by.
- **Monitoring** — run volume, latency (p50/p99), tokens and cost, error rate, and tool
  usage over time. Run `mm-copilot demo` a few times to fill them.

## 4. Evaluate

```bash
uv run pytest
```

The tool tests call the scenario's API directly and need no key. The agent cases run the
full agent loop and assert, per question, that an expected tool was called and the answer
is grounded (cites a real ticket id or states a figure); they need the model key and skip
without it. With the `LANGSMITH_*` variables set, the eval runs are traced too.

## 5. Run it in LangSmith (free tier)

The agent runs on your machine; LangSmith provides Studio, tracing and the dashboards. All
of this works on the free Developer plan.

1. Go to the example:

   ```bash
   cd examples/langchain-copilot
   ```

2. Install:

   ```bash
   uv sync --extra dev
   ```

3. Put your keys in `examples/langchain-copilot/.env` (copy `.env.example`; see step 1 above).
4. Start the agent server:

   ```bash
   uv run langgraph dev
   ```

   Your browser opens LangSmith Studio at
   `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`. Sign in to
   LangSmith if prompted.
5. In Studio, select the `copilot` graph, type a question into the messages input — e.g.
   *"Where is the ticket backlog by tier, and is L3 the bottleneck?"* — and press
   **Submit**. Each model call and tool call is shown as it happens.
6. See the traces: [smith.langchain.com](https://smith.langchain.com) → **Tracing
   Projects** → `itsm-copilot`. Every run from Studio is under **Traces**.
7. To fill the **Monitoring** charts, run a batch in a second terminal:

   ```bash
   uv run mm-copilot demo
   ```

Hosting the agent on LangChain's servers instead (LangSmith Deployment) needs the paid Plus
plan; the same `langgraph.json` is what it deploys.

## Notes

- **`advance_ticket` changes shared data.** The scenario is public, so an event you fire is
  visible to everyone using it until the scenario's daily reset. The agent only calls it when
  asked to change a ticket.
- **Provider-agnostic.** `openai:gpt-…` needs `OPENAI_API_KEY` and `uv sync --extra openai`.
- **Embeddings.** `HashingEmbeddings` is a small bag-of-words embedding so the RAG runs
  offline. Swap in `OpenAIEmbeddings`, `VoyageAIEmbeddings` or any LangChain `Embeddings`
  in `rag.py`.
