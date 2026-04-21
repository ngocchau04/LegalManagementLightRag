from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHAPTER_RE = re.compile(r"^(CHUONG|CHƯƠNG|Chapter)\s+([IVXLC0-9]+)[\.:\-\s]*(.*)$", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^(Điều|Dieu|Article)\s+(\d+[A-Za-z]?)\.?\s*(.*)$", re.IGNORECASE)
CLAUSE_RE = re.compile(r"^(\d+[\.)])\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    chapter: str | None
    article_number: str | None
    clause_number: str | None
    chunk_type: str
    chunk_text: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "chapter": self.chapter,
            "article_number": self.article_number,
            "clause_number": self.clause_number,
            "chunk_type": self.chunk_type,
            "chunk_text": self.chunk_text,
        }


def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    result: dict[str, dict[str, Any]] = {}
    for item in payload.get("documents", []):
        result[item["document_id"]] = item
    return result


def split_article_into_clause_chunks(article_text: str) -> list[tuple[str | None, str]]:
    lines = [ln.strip() for ln in article_text.splitlines() if ln.strip()]
    chunks: list[tuple[str | None, str]] = []
    current_clause: str | None = None
    buffer: list[str] = []

    for line in lines:
        m = CLAUSE_RE.match(line)
        if m:
            if buffer:
                chunks.append((current_clause, "\n".join(buffer).strip()))
            current_clause = m.group(1).rstrip(".)")
            buffer = [line]
        else:
            buffer.append(line)

    if buffer:
        chunks.append((current_clause, "\n".join(buffer).strip()))
    return chunks


def parse_document(document_id: str, text: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    lines = text.splitlines()

    current_chapter: str | None = None
    current_article_number: str | None = None
    article_buffer: list[str] = []
    article_counter = 0

    def flush_article() -> None:
        nonlocal article_counter, article_buffer, current_article_number
        if not article_buffer or current_article_number is None:
            article_buffer = []
            return

        article_counter += 1
        article_text = "\n".join(article_buffer).strip()
        clause_chunks = split_article_into_clause_chunks(article_text)

        has_real_clause = any(clause_no is not None for clause_no, _ in clause_chunks)
        if has_real_clause:
            for idx, (clause_no, clause_text) in enumerate(clause_chunks, start=1):
                clause_number = clause_no if clause_no else str(idx)
                chunks.append(
                    Chunk(
                        chunk_id=f"{document_id}_art{current_article_number}_cl{clause_number}",
                        document_id=document_id,
                        chapter=current_chapter,
                        article_number=current_article_number,
                        clause_number=clause_number,
                        chunk_type="article_clause",
                        chunk_text=clause_text,
                    )
                )
        else:
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}_art{current_article_number}",
                    document_id=document_id,
                    chapter=current_chapter,
                    article_number=current_article_number,
                    clause_number=None,
                    chunk_type="article",
                    chunk_text=article_text,
                )
            )

        article_buffer = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            current_chapter = chapter_match.group(2)
            continue

        article_match = ARTICLE_RE.match(line)
        if article_match:
            flush_article()
            current_article_number = article_match.group(2)
            article_buffer = [line]
            continue

        if current_article_number is not None:
            article_buffer.append(line)

    flush_article()

    if not chunks:
        # Fallback if structure is not detected.
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}_fulltext",
                document_id=document_id,
                chapter=None,
                article_number=None,
                clause_number=None,
                chunk_type="fulltext",
                chunk_text=text.strip(),
            )
        )

    return chunks


def build_lifecycle_chunk(document_id: str, meta: dict[str, Any]) -> Chunk:
    text_lines = [
        f"Document: {meta.get('title')}",
        f"Code number: {meta.get('code_number')}",
        f"Effective from: {meta.get('effective_from')}",
    ]
    if meta.get("effective_to"):
        text_lines.append(f"Effective to: {meta.get('effective_to')}")
    if meta.get("replaces"):
        text_lines.append(f"Replaces: {meta.get('replaces')}")
    if meta.get("replaced_by"):
        text_lines.append(f"Replaced by: {meta.get('replaced_by')}")

    return Chunk(
        chunk_id=f"{document_id}_lifecycle",
        document_id=document_id,
        chapter=None,
        article_number=None,
        clause_number=None,
        chunk_type="lifecycle",
        chunk_text="\n".join(text_lines),
    )


def run(clean_dir: Path, metadata_path: Path, output_path: Path) -> None:
    metadata = load_metadata(metadata_path)
    all_chunks: list[Chunk] = []

    for md_file in sorted(clean_dir.glob("*.md")):
        document_id = md_file.stem
        text = md_file.read_text(encoding="utf-8")
        parsed = parse_document(document_id, text)
        all_chunks.extend(parsed)

        meta = metadata.get(document_id)
        if meta:
            all_chunks.append(build_lifecycle_chunk(document_id, meta))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk.as_dict(), ensure_ascii=False) + "\n")

    print(f"[chunk] Wrote {len(all_chunks)} chunks -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunk cleaned legal documents")
    parser.add_argument("--clean-dir", default="documents/clean", type=Path)
    parser.add_argument("--metadata", default="data/metadata.json", type=Path)
    parser.add_argument("--output", default="data/chunks.jsonl", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.clean_dir, args.metadata, args.output)
