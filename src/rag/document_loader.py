from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    """Représente un segment de document Markdown prêt pour l'indexation vectorielle."""

    chunk_id: str
    source: str
    section: str
    content: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def load_markdown_documents(kb_dir: str | Path) -> list[tuple[str, str]]:
    """Charge tous les fichiers Markdown (.md) d'un répertoire donné."""
    directory = Path(kb_dir)
    if not directory.exists() or not directory.is_dir():
        return []

    documents: list[tuple[str, str]] = []
    for md_file in sorted(directory.glob("*.md")):
        content = md_file.read_text(encoding="utf-8").strip()
        if content:
            documents.append((md_file.name, content))
    return documents


def _split_by_sections(text: str) -> list[tuple[str, str]]:
    """Découpe un texte Markdown par titres (# / ## / ###) en conservant le titre courant."""
    sections: list[tuple[str, str]] = []
    current_heading = "Général"
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = stripped.lstrip("#").strip() or "Général"
            buffer = []
        else:
            buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((current_heading, tail))

    return sections


def _split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Découpe un texte long en segments bornés avec chevauchement sur frontières de mots."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step_guard = max(1, chunk_size - chunk_overlap)

    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start + chunk_size // 3:
                end = last_space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        next_start = max(start + 1, end - chunk_overlap)
        if next_start <= start:
            next_start = start + step_guard
        start = next_start

    return chunks


def chunk_markdown_text(
    source: str,
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Découpe un document Markdown en chunks structurés avec métadonnées."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être compris entre 0 et chunk_size - 1.")

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section_title, section_body in _split_by_sections(text):
        for piece in _split_with_overlap(section_body, chunk_size, chunk_overlap):
            formatted_content = f"[{source} — {section_title}]\n{piece}"
            chunk_id = f"{source}::{chunk_index}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source=source,
                    section=section_title,
                    content=formatted_content,
                    metadata={
                        "source": source,
                        "section": section_title,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1

    return chunks


def load_and_chunk_knowledge_base(
    kb_dir: str | Path,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Charge et découpe l'ensemble des fichiers Markdown de la base documentaire."""
    all_chunks: list[DocumentChunk] = []
    for source, text in load_markdown_documents(kb_dir):
        all_chunks.extend(
            chunk_markdown_text(
                source=source,
                text=text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
