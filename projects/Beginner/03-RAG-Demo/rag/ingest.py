"""PDF -> page-aware, section-aware chunks for technical documents."""
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz


@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _norm(line: str) -> str:
    # Normalise digits so "Page 3 of 90" and "Page 4 of 90" count as the same footer.
    return re.sub(r"\d+", "#", line.strip().lower())


def _strip_headers_footers(pages: list[list[str]]) -> list[list[str]]:
    """Drop lines that repeat at the top/bottom of many pages (running headers, footers, page numbers)."""
    if len(pages) < 4:
        return pages
    counts = Counter()
    for lines in pages:
        edge = {_norm(l) for l in lines[:2] + lines[-2:] if l.strip()}
        counts.update(edge)
    threshold = max(3, int(len(pages) * 0.4))
    repeated = {k for k, v in counts.items() if v >= threshold}
    cleaned = []
    for lines in pages:
        head, body, tail = lines[:2], lines[2:-2], lines[-2:]
        head = [l for l in head if _norm(l) not in repeated]
        tail = [l for l in tail if _norm(l) not in repeated]
        cleaned.append(head + body + tail if len(lines) > 4 else [l for l in lines if _norm(l) not in repeated])
    return cleaned


def _section_map(doc: fitz.Document) -> dict[int, str]:
    """Map each page number (1-based) to the most recent table-of-contents heading."""
    toc = doc.get_toc(simple=True)  # [level, title, page]
    mapping, current = {}, ""
    entries = sorted(((p, t) for _, t, p in toc if p > 0), key=lambda x: x[0])
    idx = 0
    for page in range(1, doc.page_count + 1):
        while idx < len(entries) and entries[idx][0] <= page:
            current = entries[idx][1].strip()
            idx += 1
        mapping[page] = current
    return mapping


def _paragraphs(text: str) -> list[str]:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate across line breaks
    paras = [p.strip() for p in re.split(r"\n\s*\n", text)]
    out = []
    for p in paras:
        if not p:
            continue
        lines = p.split("\n")
        # Keep line structure for code/tables (many short or indented lines), else reflow prose.
        looks_structured = sum(len(l) < 40 for l in lines) > len(lines) * 0.6 and len(lines) > 2
        out.append(p if looks_structured else re.sub(r"\s*\n\s*", " ", p))
    return out


def _split_long(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    sentences = re.split(r"(?<=[.!?;])\s+|\n", text)
    parts, buf = [], ""
    for s in sentences:
        while len(s) > size:  # pathological: hard split
            parts.append(s[:size])
            s = s[size:]
        if len(buf) + len(s) + 1 > size and buf:
            parts.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return parts


def load_pdf(path: str | Path, chunk_size: int = 1200, overlap: int = 200) -> tuple[list[Chunk], str]:
    path = Path(path)
    digest = file_hash(path)
    doc = fitz.open(path)
    sections = _section_map(doc)
    raw_pages = [page.get_text("text", sort=True).splitlines() for page in doc]
    pages = _strip_headers_footers(raw_pages)

    # Units = (page, section, paragraph text)
    units: list[tuple[int, str, str]] = []
    for pno, lines in enumerate(pages, start=1):
        for para in _paragraphs("\n".join(lines)):
            for piece in _split_long(para, chunk_size):
                units.append((pno, sections.get(pno, ""), piece))
    doc.close()

    chunks: list[Chunk] = []
    buf: list[tuple[int, str, str]] = []

    def flush():
        if not buf:
            return
        text = "\n\n".join(u[2] for u in buf)
        chunks.append(
            Chunk(
                text=text,
                meta={
                    "source": path.name,
                    "file_hash": digest,
                    "page": buf[0][0],
                    "page_end": buf[-1][0],
                    "section": buf[0][1],
                    "chunk": len(chunks),
                },
            )
        )

    size = 0
    for unit in units:
        if buf and size + len(unit[2]) > chunk_size:
            flush()
            # carry trailing paragraphs as overlap
            carry, carried = [], 0
            for u in reversed(buf):
                if carried + len(u[2]) > overlap:
                    break
                carry.insert(0, u)
                carried += len(u[2])
            buf, size = carry, carried
        buf.append(unit)
        size += len(unit[2])
    flush()
    return chunks, digest
