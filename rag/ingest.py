"""
Step 1 of the RAG pipeline: INGESTION
-------------------------------------
PDF  ->  page text  ->  cleaned text  ->  overlapping, sentence-aware chunks

Chunks never cross a page boundary, so every answer can be cited with an
exact page number.
"""

import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str       # the passage itself
    source: str     # file name of the PDF
    page: int       # 1-indexed page number
    chunk_id: int   # global position in the index


def clean_text(text: str) -> str:
    """Fix common PDF-extraction artefacts."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # re-join hyphenated line breaks
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)                # collapse whitespace
    return text.strip()


def load_pdf(file) -> list[tuple[int, str]]:
    """Return [(page_number, cleaned_text), ...] for every non-empty page.

    `file` may be a path or a file-like object (e.g. a Streamlit upload).
    """
    reader = PdfReader(file)
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append((page_no, text))
    return pages


# Split after ., ! or ? followed by a space and an uppercase letter / digit / bracket.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def chunk_pages(
    pages: list[tuple[int, str]],
    source: str,
    chunk_words: int = 180,
    overlap_words: int = 40,
    start_id: int = 0,
) -> list[Chunk]:
    """Group sentences into ~`chunk_words`-word chunks.

    Consecutive chunks share ~`overlap_words` words, so a fact that straddles
    a chunk boundary is still fully contained in at least one chunk.
    """
    chunks: list[Chunk] = []
    for page_no, text in pages:
        sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
        current: list[str] = []
        current_len = 0

        for sent in sentences:
            n = len(sent.split())
            if current and current_len + n > chunk_words:
                chunks.append(Chunk(" ".join(current), source, page_no, start_id + len(chunks)))
                # Carry the last few sentences forward as overlap.
                carried, carried_len = [], 0
                for s in reversed(current):
                    carried_len += len(s.split())
                    carried.insert(0, s)
                    if carried_len >= overlap_words:
                        break
                current, current_len = carried, carried_len
            current.append(sent)
            current_len += n

        if current:
            chunks.append(Chunk(" ".join(current), source, page_no, start_id + len(chunks)))
    return chunks


def ingest_pdf(file, source: str, start_id: int = 0, **kwargs) -> list[Chunk]:
    """Convenience wrapper: PDF -> list of Chunks."""
    return chunk_pages(load_pdf(file), source, start_id=start_id, **kwargs)
