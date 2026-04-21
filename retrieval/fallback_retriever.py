from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass
class RetrievalHit:
    score: float
    chunk_id: str
    document_id: str
    chapter: str | None
    article_number: str | None
    clause_number: str | None
    chunk_type: str
    chunk_text: str


class FallbackRetriever:
    """Simple, dependency-light retriever for legal chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks
        self._doc_freqs: Counter[str] = Counter()
        self._chunk_tfs: list[Counter[str]] = []
        self._build_index()

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "FallbackRetriever":
        chunks: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunks.append(json.loads(line))
        if not chunks:
            raise ValueError(f"No chunks loaded from: {path}")
        return cls(chunks)

    def _build_index(self) -> None:
        for chunk in self._chunks:
            tokens = self._tokenize(chunk.get("chunk_text", ""))
            tf = Counter(tokens)
            self._chunk_tfs.append(tf)
            for t in tf.keys():
                self._doc_freqs[t] += 1

    def _tokenize(self, text: str) -> list[str]:
        return [t.lower() for t in TOKEN_RE.findall(text)]

    def _idf(self, token: str) -> float:
        n_docs = len(self._chunks)
        df = self._doc_freqs.get(token, 0)
        return math.log((1 + n_docs) / (1 + df)) + 1.0

    def _metadata_boost(self, query: str, chunk: dict[str, Any]) -> float:
        q = query.lower()
        boost = 0.0
        if "in effect" in q or "effective" in q or "hiệu lực" in q:
            if chunk.get("chunk_type") == "lifecycle":
                boost += 3.0
        if "replaced" in q or "thay thế" in q:
            if chunk.get("chunk_type") == "lifecycle":
                boost += 2.5
        if chunk.get("document_id") and chunk["document_id"].replace("_", " ") in q:
            boost += 1.0
        return boost

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        q_tf = Counter(query_tokens)
        scores: list[tuple[float, int]] = []
        for idx, chunk in enumerate(self._chunks):
            tf = self._chunk_tfs[idx]
            score = 0.0
            for token, q_count in q_tf.items():
                if token not in tf:
                    continue
                score += q_count * tf[token] * self._idf(token)
            score += self._metadata_boost(query, chunk)
            if score > 0:
                scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        hits: list[RetrievalHit] = []
        for score, idx in scores[:top_k]:
            chunk = self._chunks[idx]
            hits.append(
                RetrievalHit(
                    score=score,
                    chunk_id=chunk.get("chunk_id", ""),
                    document_id=chunk.get("document_id", ""),
                    chapter=chunk.get("chapter"),
                    article_number=chunk.get("article_number"),
                    clause_number=chunk.get("clause_number"),
                    chunk_type=chunk.get("chunk_type", "unknown"),
                    chunk_text=chunk.get("chunk_text", ""),
                )
            )
        return hits


def save_fallback_index(chunks_path: str | Path, output_path: str | Path) -> None:
    retriever = FallbackRetriever.from_jsonl(chunks_path)
    payload = {
        "index_type": "fallback_tfidf_like",
        "total_chunks": len(retriever._chunks),
        "chunks_path": str(Path(chunks_path).as_posix()),
    }
    with Path(output_path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def format_hits(hits: Iterable[RetrievalHit]) -> list[dict[str, Any]]:
    return [
        {
            "score": round(hit.score, 4),
            "chunk_id": hit.chunk_id,
            "document_id": hit.document_id,
            "chapter": hit.chapter,
            "article_number": hit.article_number,
            "clause_number": hit.clause_number,
            "chunk_type": hit.chunk_type,
            "chunk_text": hit.chunk_text,
        }
        for hit in hits
    ]
