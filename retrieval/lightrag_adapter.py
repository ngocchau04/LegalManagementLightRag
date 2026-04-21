from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.fallback_retriever import FallbackRetriever, format_hits, load_chunks

logger = logging.getLogger(__name__)


async def _local_llm_stub(*args: Any, **kwargs: Any) -> str:
    return ""


class LightRAGAdapter:
    """LightRAG adapter with transparent fallback compatibility."""

    def __init__(
        self,
        storage_dir: str | Path = "data/lightrag_store",
        chunks_path: str | Path | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._engine: Any | None = None
        self._available = False
        self._init_error: str | None = None
        self._last_chunks_path: Path | None = Path(chunks_path) if chunks_path else None
        self._chunk_lookup_path = self.storage_dir / "chunk_lookup.json"
        self._chunk_lookup: dict[str, dict[str, Any]] = {}
        self._load_chunk_lookup()
        self._try_initialize()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    def _build_local_embedding_func(self) -> Any:
        from lightrag.utils import wrap_embedding_func_with_attrs  # type: ignore

        @wrap_embedding_func_with_attrs(embedding_dim=128, max_token_size=4096, model_name="hash_bow_128")
        async def _embedding(texts: list[str], embedding_dim: int | None = None) -> np.ndarray:
            vectors: list[np.ndarray] = []
            dim = embedding_dim or 128
            for text in texts:
                vec = np.zeros(dim, dtype=np.float32)
                for token in (text or "").lower().split():
                    vec[hash(token) % dim] += 1.0
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                vectors.append(vec)
            return np.array(vectors, dtype=np.float32)

        return _embedding

    def _try_initialize(self) -> None:
        try:
            from lightrag import LightRAG  # type: ignore

            self._engine = LightRAG(
                working_dir=str(self.storage_dir),
                embedding_func=self._build_local_embedding_func(),
                llm_model_func=_local_llm_stub,
                tiktoken_model_name="gpt2",
            )
            self._get_loop().run_until_complete(self._engine.initialize_storages())
            self._available = True
            logger.info("LightRAG initialized successfully")
        except Exception as exc:  # pragma: no cover
            self._engine = None
            self._available = False
            self._init_error = str(exc)
            logger.warning("LightRAG unavailable, fallback will be used: %s", exc)

    def _load_chunk_lookup(self) -> None:
        if not self._chunk_lookup_path.exists():
            self._chunk_lookup = {}
            return
        try:
            self._chunk_lookup = json.loads(self._chunk_lookup_path.read_text(encoding="utf-8"))
        except Exception:
            self._chunk_lookup = {}

    def _save_chunk_lookup(self, chunks: list[dict[str, Any]]) -> None:
        payload = {chunk.get("chunk_id", ""): chunk for chunk in chunks if chunk.get("chunk_id")}
        self._chunk_lookup = payload
        self._chunk_lookup_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _prepare_chunk_text(self, chunk: dict[str, Any]) -> str:
        parts = [
            f"document_id: {chunk.get('document_id', '')}",
            f"chapter: {chunk.get('chapter') or ''}",
            f"article_number: {chunk.get('article_number') or ''}",
            f"clause_number: {chunk.get('clause_number') or ''}",
            f"chunk_type: {chunk.get('chunk_type') or ''}",
            "content:",
            chunk.get("chunk_text", ""),
        ]
        return "\n".join(parts).strip()

    def _reset_storage_dir(self) -> None:
        if self.storage_dir.exists():
            shutil.rmtree(self.storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    async def _upsert_naive_index(self, chunks: list[dict[str, Any]]) -> None:
        if self._engine is None:
            raise RuntimeError("LightRAG engine is not initialized")

        full_docs: dict[str, dict[str, str]] = {}
        inserting_chunks: dict[str, dict[str, Any]] = {}

        for order, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id")
            doc_id = chunk.get("document_id")
            if not chunk_id or not doc_id:
                continue

            chunk_text = self._prepare_chunk_text(chunk)
            inserting_chunks[chunk_id] = {
                "content": chunk_text,
                "full_doc_id": doc_id,
                "tokens": len(self._engine.tokenizer.encode(chunk_text)),
                "chunk_order_index": order,
                "file_path": "unknown_source",
            }

            if doc_id not in full_docs:
                full_docs[doc_id] = {
                    "content": f"Document {doc_id}",
                    "file_path": "unknown_source",
                }

        if not inserting_chunks:
            return

        await asyncio.gather(
            self._engine.full_docs.upsert(full_docs),
            self._engine.text_chunks.upsert(inserting_chunks),
            self._engine.chunks_vdb.upsert(inserting_chunks),
        )
        await self._engine._insert_done()

    def index_chunks(self, chunks: list[dict[str, Any]], chunks_path: str | Path | None = None) -> bool:
        if chunks_path:
            self._last_chunks_path = Path(chunks_path)
        if not self._available or self._engine is None:
            return False

        try:
            # Rebuild index deterministically for demo runs.
            self._reset_storage_dir()
            self._try_initialize()
            if not self._available or self._engine is None:
                return False

            self._save_chunk_lookup(chunks)
            self._get_loop().run_until_complete(self._upsert_naive_index(chunks))
            return True
        except Exception as exc:  # pragma: no cover
            logger.warning("LightRAG indexing failed: %s", exc)
            return False

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        fallback_hits: list[dict[str, Any]] = []
        if self._last_chunks_path and self._last_chunks_path.exists():
            fallback = FallbackRetriever(load_chunks(self._last_chunks_path))
            fallback_hits = format_hits(fallback.retrieve(query, top_k=top_k))

        if self._available and self._engine is not None:
            try:
                from lightrag import QueryParam  # type: ignore

                data = self._engine.query_data(
                    query,
                    QueryParam(
                        mode="naive",
                        top_k=max(top_k, 5),
                        chunk_top_k=max(top_k, 5),
                        only_need_context=False,
                        enable_rerank=False,
                    ),
                )
                raw_chunks = ((data or {}).get("data") or {}).get("chunks") or []
                hits: list[dict[str, Any]] = []
                for rank, item in enumerate(raw_chunks[:top_k], start=1):
                    chunk_id = item.get("chunk_id") or ""
                    metadata = self._chunk_lookup.get(chunk_id, {})
                    content = item.get("content", "")
                    hits.append(
                        {
                            "score": float(top_k - rank + 1),
                            "chunk_id": chunk_id or metadata.get("chunk_id", ""),
                            "document_id": metadata.get("document_id", ""),
                            "chapter": metadata.get("chapter"),
                            "article_number": metadata.get("article_number"),
                            "clause_number": metadata.get("clause_number"),
                            "chunk_type": metadata.get("chunk_type", "unknown"),
                            "chunk_text": metadata.get("chunk_text", content),
                        }
                    )
                if hits:
                    q = query.lower()
                    lifecycle_query = (
                        "in effect" in q
                        or "effective" in q
                        or "replaced" in q
                        or "replace" in q
                    )
                    if lifecycle_query and fallback_hits:
                        return fallback_hits[:top_k]

                    merged: list[dict[str, Any]] = []
                    seen_ids: set[str] = set()
                    for src in (hits, fallback_hits):
                        for hit in src:
                            chunk_id = str(hit.get("chunk_id", ""))
                            if chunk_id and chunk_id in seen_ids:
                                continue
                            if chunk_id:
                                seen_ids.add(chunk_id)
                            merged.append(hit)
                            if len(merged) >= top_k:
                                return merged
                    return merged[:top_k]
            except Exception as exc:  # pragma: no cover
                logger.warning("LightRAG retrieval failed, switching to fallback: %s", exc)

        if fallback_hits:
            return fallback_hits

        return []
