from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEADER_FOOTER_PATTERNS = [
    re.compile(r"^\s*Trang\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Page\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
]


@dataclass
class DocumentSpec:
    document_id: str
    title: str
    code_number: str
    raw_file_patterns: list[str]
    effective_from: str | None
    effective_to: str | None
    replaces: str | None = None
    replaced_by: str | None = None


def load_metadata(path: Path) -> list[DocumentSpec]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    docs = []
    for item in payload.get("documents", []):
        docs.append(
            DocumentSpec(
                document_id=item["document_id"],
                title=item["title"],
                code_number=item["code_number"],
                raw_file_patterns=item.get("raw_file_patterns", []),
                effective_from=item.get("effective_from"),
                effective_to=item.get("effective_to"),
                replaces=item.get("replaces"),
                replaced_by=item.get("replaced_by"),
            )
        )
    return docs


def clean_text(raw_text: str) -> str:
    lines = [line.rstrip() for line in raw_text.splitlines()]
    cleaned: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            continue
        if any(p.match(stripped) for p in HEADER_FOOTER_PATTERNS):
            continue
        # Remove repeated watermark-like separators.
        if len(set(stripped)) == 1 and stripped[0] in "_-=" and len(stripped) >= 5:
            continue
        cleaned.append(stripped)

    # Collapse redundant blank lines.
    out: list[str] = []
    prev_blank = False
    for line in cleaned:
        blank = not line
        if blank and prev_blank:
            continue
        out.append(line)
        prev_blank = blank

    return "\n".join(out).strip() + "\n"


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency 'pypdf'. Install with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def find_pdf_for_spec(raw_dir: Path, spec: DocumentSpec) -> Path | None:
    for pattern in spec.raw_file_patterns:
        matches = sorted(raw_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def synthetic_legal_text(spec: DocumentSpec, metadata_map: dict[str, Any]) -> str:
    return (
        f"# {spec.title}\n\n"
        f"Code number: {spec.code_number}\n\n"
        "## Legal Lifecycle Summary\n\n"
        f"Article 1. Document identity\n"
        f"This law is identified as {spec.title}.\n\n"
        "Article 2. Effective date\n"
        f"This law becomes effective from {metadata_map.get('effective_from')}.\n"
        + (
            f"This law is effective until {metadata_map.get('effective_to')}.\n"
            if metadata_map.get("effective_to")
            else ""
        )
        + (
            f"This law replaces {metadata_map.get('replaces')}.\n"
            if metadata_map.get("replaces")
            else ""
        )
        + (
            f"This law is replaced by {metadata_map.get('replaced_by')}.\n"
            if metadata_map.get("replaced_by")
            else ""
        )
    )


def run(raw_dir: Path, clean_dir: Path, metadata_path: Path) -> None:
    clean_dir.mkdir(parents=True, exist_ok=True)
    specs = load_metadata(metadata_path)

    for spec in specs:
        source_pdf = find_pdf_for_spec(raw_dir, spec)
        if source_pdf and source_pdf.exists():
            raw_text = extract_pdf_text(source_pdf)
            source = str(source_pdf.name)
        else:
            raw_text = synthetic_legal_text(
                spec,
                {
                    "effective_from": spec.effective_from,
                    "effective_to": spec.effective_to,
                    "replaces": spec.replaces,
                    "replaced_by": spec.replaced_by,
                },
            )
            source = "synthetic_fallback"

        cleaned = clean_text(raw_text)
        output_md = clean_dir / f"{spec.document_id}.md"
        output_md.write_text(cleaned, encoding="utf-8")

        manifest = {
            "document_id": spec.document_id,
            "title": spec.title,
            "code_number": spec.code_number,
            "source": source,
            "clean_path": str(output_md.as_posix()),
        }
        manifest_path = clean_dir / f"{spec.document_id}.manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[extract] {spec.document_id}: {source} -> {output_md}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and clean legal PDFs")
    parser.add_argument("--raw-dir", default="documents/raw", type=Path)
    parser.add_argument("--clean-dir", default="documents/clean", type=Path)
    parser.add_argument("--metadata", default="data/metadata.json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.raw_dir, args.clean_dir, args.metadata)
