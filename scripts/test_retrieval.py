from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from retrieval.fallback_retriever import FallbackRetriever, format_hits
from retrieval.lightrag_adapter import LightRAGAdapter

CORE_QUERIES = [
    "Which Labor Code was in effect on 2020-12-15?",
    "Which document replaced Labor Code No. 10/2012/QH13?",
    "From what date did Labor Code No. 45/2019/QH14 become effective?",
]


def load_state(index_dir: Path) -> dict[str, Any]:
    state_path = index_dir / "retrieval_state.json"
    if not state_path.exists():
        raise FileNotFoundError("Missing retrieval_state.json. Run build_retrieval_index.py first.")
    return json.loads(state_path.read_text(encoding="utf-8"))


def retrieve_with_mode(state: dict[str, Any], query: str, top_k: int) -> list[dict[str, Any]]:
    mode = state.get("mode")
    chunks_path = Path(state["chunks_path"])

    if mode == "lightrag":
        adapter = LightRAGAdapter(
            storage_dir=Path(state["index_dir"]) / "lightrag_store",
            chunks_path=chunks_path,
        )
        return adapter.retrieve(query, top_k=top_k)

    retriever = FallbackRetriever.from_jsonl(chunks_path)
    return format_hits(retriever.retrieve(query, top_k=top_k))


def run(index_dir: Path, top_k: int) -> None:
    state = load_state(index_dir)
    print(f"[retrieval] mode={state.get('mode')}")

    for i, query in enumerate(CORE_QUERIES, start=1):
        print(f"\nQ{i}: {query}")
        hits = retrieve_with_mode(state, query, top_k=top_k)
        if not hits:
            print("  No hits")
            continue

        for j, hit in enumerate(hits, start=1):
            text = (hit.get("chunk_text") or "").replace("\n", " ").strip()
            snippet = text[:220] + ("..." if len(text) > 220 else "")
            print(
                "  "
                f"{j}. score={hit.get('score', 'n/a')} "
                f"doc={hit.get('document_id')} "
                f"article={hit.get('article_number')} "
                f"clause={hit.get('clause_number')} "
                f"type={hit.get('chunk_type')}"
            )
            print(f"     {snippet}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval demo queries")
    parser.add_argument("--index-dir", default="data", type=Path)
    parser.add_argument("--top-k", default=3, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.index_dir, args.top_k)
