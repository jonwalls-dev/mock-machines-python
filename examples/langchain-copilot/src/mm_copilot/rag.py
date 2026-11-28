"""Retrieval-augmented layer: index the ticket case reports and expose a retriever.

The IT Service Desk scenario generates one case report per ticket for a sample of
tickets — structured fields plus AI-written prose (the requester's reported issue
and the engineer's resolution note). The reports are fetched once, reduced to plain
text, indexed in an `InMemoryVectorStore`, and exposed to the agent as the
`search_ticket_reports` retriever tool.
"""

from __future__ import annotations

import html
import re

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, create_retriever_tool
from langchain_core.vectorstores import InMemoryVectorStore

from .embeddings import HashingEmbeddings
from .mm_client import ServiceDeskClient

_STYLE = re.compile(r"<(style|script)\b.*?</\1>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def _html_to_text(markup: str) -> str:
    text = _TAG.sub(" ", _STYLE.sub(" ", markup))
    return _SPACE.sub(" ", html.unescape(text)).strip()


def build_corpus(client: ServiceDeskClient) -> list[Document]:
    """Fetch the case reports as LangChain `Document`s, generating them on first use."""
    reports = client.documents()
    if not reports:
        client.generate_documents()
        reports = client.documents()
    return [
        Document(
            page_content=report.get("markdown") or _html_to_text(report["html"]),
            metadata={"ticket_id": report["entity_id"], "title": report["title"]},
        )
        for report in reports
    ]


def build_retriever_tool(documents: list[Document], k: int = 4) -> BaseTool:
    """Index the corpus and wrap a similarity retriever as a LangChain tool."""
    store = InMemoryVectorStore(embedding=HashingEmbeddings())
    store.add_documents(documents)
    return create_retriever_tool(
        store.as_retriever(search_kwargs={"k": k}),
        name="search_ticket_reports",
        description=(
            "Semantic search over the IT service-desk case reports. Use this to answer "
            "questions about the narrative content of a ticket (what the requester "
            "reported, the engineer's resolution note) or to find tickets matching a "
            "description. Returns the most relevant case reports with their text."
        ),
    )
