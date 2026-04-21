from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.fallback_retriever import load_chunks, save_fallback_index
from retrieval.lightrag_adapter import LightRAGAdapter


def run(chunks_path: Path, index_dir: Path, force_fallback: bool = False) -> str:
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(chunks_path)

    mode = "fallback"
    details: dict[str, str] = {}

    if not force_fallback:
        adapter = LightRAGAdapter(storage_dir=index_dir / "lightrag_store", chunks_path=chunks_path)
        if adapter.available:
            ok = adapter.index_chunks(chunks, chunks_path=chunks_path)
            if ok:
                mode = "lightrag"
                details["engine"] = "LightRAG"
            else:
                details["lightrag_error"] = "indexing_failed"
        else:
            details["lightrag_error"] = adapter.init_error or "init_failed"

    if mode != "lightrag":
        save_fallback_index(chunks_path, index_dir / "fallback_index.json")

    state = {
        "mode": mode,
        "chunks_path": str(chunks_path.as_posix()),
        "index_dir": str(index_dir.as_posix()),
        "details": details,
    }
    state_path = index_dir / "retrieval_state.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[index] mode={mode} state={state_path}")
    return mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build retrieval index (LightRAG or fallback)")
    parser.add_argument("--chunks", default="data/chunks.jsonl", type=Path)
    parser.add_argument("--index-dir", default="data", type=Path)
    parser.add_argument("--force-fallback", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.chunks, args.index_dir, args.force_fallback)
