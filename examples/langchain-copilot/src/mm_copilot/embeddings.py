"""A small, dependency-free local embedding for the demo's RAG index.

Retrieval-augmented generation needs an embedding model. Rather than require an
embedding API key or a multi-hundred-megabyte local model download just to run a
demo over a handful of case reports, this implements LangChain's
``Embeddings`` interface with a hashed bag-of-words (feature-hashing) vector plus
L2 normalisation, so cosine similarity ranks documents by shared vocabulary.

It is intentionally simple and honest: good enough to retrieve the right case
report from a small corpus, and a drop-in for a production embedding — swap this
class for ``OpenAIEmbeddings`` / ``HuggingFaceEmbeddings`` in ``rag.py`` without
touching anything else, because both sides only depend on the ``Embeddings`` shape.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbeddings(Embeddings):
    """Feature-hashing bag-of-words embeddings with L2 normalisation."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            # Sign hashing reduces collisions cancelling into systematic bias.
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
