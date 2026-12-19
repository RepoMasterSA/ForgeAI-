from dataclasses import dataclass, asdict
from pathlib import Path
import csv, re, hashlib

@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    page: int | None = None
    section: str | None = None
    content_hash: str = ""

def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _split(text: str, size: int, overlap: int):
    text = _clean(text)
    if not text:
        return []
    # Prefer paragraph/sentence boundaries; preserve overlap for context continuity.
    parts, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            candidates = [text.rfind("\n\n", start + size // 2, end),
                          text.rfind(". ", start + size // 2, end),
                          text.rfind("; ", start + size // 2, end)]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return parts

def _read(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import fitz
        with fitz.open(path) as doc:
            return [(i + 1, page.get_text("text"), None) for i, page in enumerate(doc)]
    if suffix in {".txt", ".md"}:
        return [(None, path.read_text(encoding="utf-8", errors="ignore"), None)]
    if suffix == ".docx":
        from docx import Document
        doc = Document(path)
        rows, section = [], None
        for para in doc.paragraphs:
            if para.style and para.style.name.startswith("Heading"):
                section = para.text
            elif para.text.strip():
                rows.append((None, para.text, section))
        return rows
    if suffix == ".csv":
        # Keep each CSV record intact. Combining the whole file before generic
        # character splitting can separate a company's name from its eligibility
        # fields, making multi-field questions difficult to answer reliably.
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        records = []
        for row in rows:
            fields = [f"{key.strip()}: {str(value).strip()}" for key, value in row.items()
                      if key and value is not None and str(value).strip()]
            if fields:
                records.append((None, "Company record\n" + " | ".join(fields), "CSV record"))
        return records
    raise ValueError(f"Unsupported file type: {suffix}")

def load_documents(paths, chunk_size=900, overlap=140):
    chunks = []
    for item in paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(path)
        file_key = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:6]
        for page, text, section in _read(path):
            for idx, piece in enumerate(_split(text, chunk_size, overlap), 1):
                digest = hashlib.sha256(piece.encode()).hexdigest()[:12]
                chunks.append(Chunk(f"{path.stem}-{file_key}-{page or 1}-{idx}-{digest}",
                                     path.name, piece, page, section, digest))
    return chunks
