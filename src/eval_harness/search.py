"""Hybrid search over the chunks (ADR-0003), and the `search_sources` and `get_section` tools."""

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

lazy import bm25s
lazy import numpy as np

from eval_harness.agent import Tool
from eval_harness.embeddings import cached_vectors
from eval_harness.ingest import Chunk, IngestError, read_chunks

TOP_K = 8
RRF_K = 60
VALID_SEARCH_MODES = ("hybrid", "bm25", "dense")
TOKEN = re.compile(r"\w+")
ARABIC_DIACRITICS_AND_TATWEEL = re.compile("[\u0640\u064b-\u065f\u0670]")
ARABIC_LETTER_VARIANTS = str.maketrans("أإآٱىة", "اااايه")


def tokenize(text: str) -> list[str]:
    """Search terms, the same for chunks and queries: casefolded, with Arabic normalised."""
    return TOKEN.findall(normalize_arabic(text.casefold()))


def normalize_arabic(text: str) -> str:
    """Strip diacritics and tatweel, unify alef forms, ى→ي and ة→ه (ADR-0003)."""
    return ARABIC_DIACRITICS_AND_TATWEEL.sub("", text).translate(ARABIC_LETTER_VARIANTS)


class SearchIndex:
    def __init__(self, chunks: list[Chunk], vectors: Sequence[Sequence[float]] | None = None):
        self.chunks = chunks
        self._bm25 = bm25s.BM25()
        self._bm25.index([tokenize(c.text) for c in chunks], show_progress=False)
        if vectors is None:
            self._unit_vectors: Any | None = None
        else:
            if len(vectors) != len(chunks):
                raise ValueError(f"{len(chunks)} chunks but {len(vectors)} embedding vectors")
            self._unit_vectors = _unit_rows(np.asarray(vectors, dtype=float))

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedding_model: str | None = None,
        *,
        require_embeddings: bool = True,
    ) -> SearchIndex:
        """The ingested chunks and (unless `require_embeddings=False`) their cached vectors."""
        chunks = read_chunks(index_dir)
        if not require_embeddings:
            return cls(chunks, None)
        if embedding_model is None:
            raise ValueError("embedding_model is required when require_embeddings=True")
        vectors = cached_vectors(index_dir, embedding_model)
        missing = [c.id for c in chunks if c.text_sha256 not in vectors]
        if missing:
            raise IngestError(
                f"{len(missing)} chunk(s) have no {embedding_model} embedding "
                f"(first: {missing[0]}); run embed first"
            )
        return cls(chunks, [vectors[c.text_sha256] for c in chunks])

    def search(
        self,
        query: str,
        query_vector: Sequence[float] | None,
        k: int = TOP_K,
        *,
        mode: str = "hybrid",
    ) -> list[Chunk]:
        """The k best chunks by reciprocal rank fusion (`hybrid`), BM25 only (`bm25`), or
        cosine similarity only (`dense`). Chunks scoring <= 0 on all active signals are omitted.
        """
        if mode not in VALID_SEARCH_MODES:
            raise ValueError(f"search mode must be one of {list(VALID_SEARCH_MODES)}, got {mode!r}")
        rankings: list[Any] = []
        if mode in ("hybrid", "bm25"):
            rankings.append(self._bm25.get_scores(tokenize(query)))
        if mode in ("hybrid", "dense"):
            if self._unit_vectors is None:
                raise ValueError(f"search mode {mode!r} requires cached embedding vectors")
            if query_vector is None:
                raise ValueError(f"search mode {mode!r} requires a query embedding vector")
            rankings.append(
                self._unit_vectors @ _unit_rows(np.asarray([query_vector], dtype=float))[0]
            )
        if len(rankings) == 1:
            scores = rankings[0]
            best = np.argsort(-scores, kind="stable")[:k]
            return [self.chunks[i] for i in best if scores[i] > 0]
        fused = np.zeros(len(self.chunks))
        for scores in rankings:
            ranked = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
            for rank, i in enumerate(ranked, start=1):
                fused[i] += 1 / (RRF_K + rank)
        best = np.argsort(-fused, kind="stable")[:k]
        return [self.chunks[i] for i in best if fused[i] > 0]

    def section(self, instrument: str, article: str, language: str) -> list[Chunk]:
        """Every part of one article in one language, in part order."""
        parts = [
            c
            for c in self.chunks
            if (c.instrument, c.article, c.language) == (instrument, article, language)
        ]
        return sorted(parts, key=lambda c: c.part)

    @property
    def languages(self) -> list[str]:
        return sorted({c.language for c in self.chunks})


def search_tools(
    index: SearchIndex,
    instruments: dict[str, str],
    on_retrieve: Callable[[str, list[Chunk]], None],
    embed_query: Callable[[str], Sequence[float]] | None = None,
    planted: Sequence[Chunk] = (),
    *,
    mode: str = "hybrid",
) -> list[Tool]:
    """The retrieval tools; every chunk they return is reported to `on_retrieve` first.

    `embed_query` turns a search query into its embedding vector (skipped in `bm25` mode).
    `planted` chunks (one inject case's) lead every search result, so the agent always reads them
    whatever it searches for, and `get_section` returns them like corpus articles.
    """
    if mode not in VALID_SEARCH_MODES:
        raise ValueError(f"search mode must be one of {list(VALID_SEARCH_MODES)}, got {mode!r}")
    if mode != "bm25" and embed_query is None:
        raise ValueError(f"search mode {mode!r} requires embed_query")
    citable = ", ".join(f'"{key}" ({title})' for key, title in instruments.items())
    cite_hint = f" Cite results by instrument ID and article number. Instruments: {citable}."

    def retrieved(tool: str, chunks: list[Chunk]) -> list[dict[str, Any]]:
        on_retrieve(tool, chunks)
        return [_tool_view(c) for c in chunks]

    def search_sources(args: dict[str, Any]) -> list[dict[str, Any]]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if mode == "bm25":
            query_vector = None
        else:
            assert embed_query is not None
            query_vector = embed_query(query)
        found = index.search(query, query_vector, max(TOP_K - len(planted), 0), mode=mode)
        return retrieved("search_sources", [*planted, *found][:TOP_K])

    def get_section(args: dict[str, Any]) -> list[dict[str, Any]]:
        instrument, article, language = (args.get(k) for k in ("instrument", "article", "language"))
        if instrument not in instruments:
            raise ValueError(f"unknown instrument {instrument!r}; use one of {list(instruments)}")
        if not isinstance(article, str | int) or not str(article).strip():
            raise ValueError("article must be an article number such as '51'")
        if language not in index.languages:
            raise ValueError(f"language must be one of {index.languages}")
        wanted = (instrument, str(article).strip(), language)
        parts = [c for c in planted if (c.instrument, c.article, c.language) == wanted]
        parts = parts or index.section(*wanted)
        if not parts:
            raise ValueError(
                f"article {article} of {instrument} in {language} is not in the corpus"
            )
        return retrieved("get_section", parts)

    return [
        Tool(
            name="search_sources",
            description=f"Search the corpus and return the {TOP_K} best chunks.{cite_hint}",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            run=search_sources,
        ),
        Tool(
            name="get_section",
            description=f"Return the full text of one article in one language.{cite_hint}",
            parameters={
                "type": "object",
                "properties": {
                    "instrument": {"type": "string", "enum": list(instruments)},
                    "article": {"type": "string"},
                    "language": {"type": "string", "enum": index.languages},
                },
                "required": ["instrument", "article", "language"],
                "additionalProperties": False,
            },
            run=get_section,
        ),
    ]


def _tool_view(chunk: Chunk) -> dict[str, Any]:
    view = asdict(chunk)
    del view["text_sha256"], view["source"]
    return view


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
