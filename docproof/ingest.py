"""Turn Markdown, text and PDF files into chunks that know where they came from."""
import io
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_WORDS = 220
OVERLAP = 40
MIN_WORDS = 60  # a shorter section is joined with the next one on the same page


class IngestError(ValueError):
    """The file cannot be used. The message is safe to show to the user."""


@dataclass
class Chunk:
    doc: str        # file path or name
    title: str
    where: str      # heading trail, or "page 3"
    text: str

    @property
    def searchable(self) -> str:
        # Title and heading go into the index: a chunk that says "it is
        # deleted" is useless without knowing what "it" is.
        return f"{self.title}\n{self.where}\n{self.text}"

    def as_dict(self) -> dict:
        return asdict(self)


def _split(text: str) -> list[str]:
    """Pack paragraphs into ~MAX_WORDS pieces, never cutting a code block."""
    paras, buf, fence = [], [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        if not line.strip() and not fence:
            if buf:
                paras.append("\n".join(buf))
            buf = []
        else:
            buf.append(line)
    if buf:
        paras.append("\n".join(buf))

    pieces = []
    for p in paras:  # a single giant paragraph (common in PDFs) is cut by words
        words = p.split()
        if len(words) > MAX_WORDS * 1.5 and "```" not in p:
            step = MAX_WORDS - OVERLAP
            pieces += [" ".join(words[i:i + MAX_WORDS]) for i in range(0, max(1, len(words) - OVERLAP), step)]
        else:
            pieces.append(p)

    out, cur, n = [], [], 0
    for p in pieces:
        w = len(p.split())
        if cur and n + w > MAX_WORDS:
            out.append("\n\n".join(cur))
            tail = cur[-1] if len(cur[-1].split()) <= OVERLAP else None
            cur, n = ([tail], len(tail.split())) if tail else ([], 0)
        cur.append(p)
        n += w
    if cur:
        out.append("\n\n".join(cur))
    return out


def from_markdown(name: str, raw: str) -> list[Chunk]:
    title, trail, body, chunks, fence = Path(name).stem, [], [], [], False

    def flush():
        text = "\n".join(body).strip()
        if len(text.split()) >= 5:
            where = " > ".join(h for _, h in trail) or "Introduction"
            chunks.extend(Chunk(name, title, where, t) for t in _split(text))
        body.clear()

    for line in raw.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"(#{1,6})\s+(.+?)\s*#*$", line)
        if not m:
            body.append(line)
            continue
        flush()
        level, head = len(m.group(1)), m.group(2).replace("`", "")
        if level == 1 and not chunks and not trail:
            title = head
        else:
            trail = [(lv, h) for lv, h in trail if lv < level] + [(level, head)]
    flush()
    return _merge_short(chunks)


def _merge_short(chunks: list[Chunk]) -> list[Chunk]:
    out: list[Chunk] = []
    for c in chunks:
        last = len(out[-1].text.split()) if out else 0
        if out and last < MIN_WORDS and last + len(c.text.split()) <= MAX_WORDS:
            head = "" if c.where == out[-1].where else f"{c.where}\n"
            out[-1].text += f"\n\n{head}{c.text}"
        else:
            out.append(c)
    return out


def from_pdf(name: str, data: bytes, max_pages: int = 300) -> list[Chunk]:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("This PDF is password protected.")
        n = len(reader.pages)
        if n > max_pages:
            raise IngestError(f"This PDF has {n} pages. The limit is {max_pages}.")
        chunks = []
        for i, page in enumerate(reader.pages, 1):
            text = re.sub(r"(\w)-\n(\w)", r"\1\2", page.extract_text() or "")
            chunks += [Chunk(name, Path(name).stem, f"page {i}", t) for t in _split(text) if len(t.split()) >= 5]
    except IngestError:
        raise
    except Exception as e:
        raise IngestError("This file could not be read as a PDF.") from e
    if not chunks:
        raise IngestError("No text found. This looks like a scanned PDF, which needs OCR first.")
    return chunks


def from_bytes(name: str, data: bytes) -> list[Chunk]:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        return from_pdf(name, data)
    if ext in (".md", ".txt"):
        try:
            chunks = from_markdown(name, data.decode("utf-8-sig"))
        except UnicodeDecodeError as e:
            raise IngestError("Text files must be UTF-8.") from e
        if not chunks:
            raise IngestError("This file has no usable text.")
        return chunks
    raise IngestError("Only .pdf, .md and .txt files are supported.")


def load_folder(folder: Path) -> list[Chunk]:
    out = []
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in (".md", ".txt", ".pdf"):
            out += from_bytes(f.relative_to(folder).as_posix(), f.read_bytes())
    return out
