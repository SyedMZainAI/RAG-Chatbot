"""Document ingestion: read files, split them into chunks, and index them."""

import hashlib
import io
from pathlib import Path
from typing import Callable

from docx import Document
from docx.table import Table
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .common import RagError
from .embeddings import BATCH_SIZE, embed_documents
from .store import Chunk, VectorStore

# About 4 characters per token in English text.
CHARS_PER_TOKEN = 4
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100

SUPPORTED_TYPES = ["pdf", "docx", "txt"]

# A page is (page number, text). Page 0 means "this format has no pages".
Page = tuple[int, str]

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_TOKENS * CHARS_PER_TOKEN,
    chunk_overlap=OVERLAP_TOKENS * CHARS_PER_TOKEN,
)


def _read_pdf(data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise RagError("this PDF is password-protected.")
    return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, 1)]


def _read_docx(data: bytes) -> list[Page]:
    # Word decides page breaks when it displays a file, so DOCX has no page numbers.
    blocks = []
    for item in Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(item, Table):
            blocks += [" | ".join(cell.text for cell in row.cells) for row in item.rows]
        else:
            blocks.append(item.text)
    return [(0, "\n".join(blocks))]


def _read_txt(data: bytes) -> list[Page]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return [(0, data.decode("utf-16", errors="replace"))]
    try:
        return [(0, data.decode("utf-8-sig"))]
    except UnicodeDecodeError:
        return [(0, data.decode("cp1252", errors="replace"))]


_READERS = {"pdf": _read_pdf, "docx": _read_docx, "txt": _read_txt}


def load_pages(filename: str, data: bytes) -> list[Page]:
    """Extract text from a file, raising RagError with a readable reason on failure."""
    extension = Path(filename).suffix.lower().lstrip(".")
    reader = _READERS.get(extension)
    if reader is None:
        raise RagError(f"{filename}: unsupported format. Use PDF, DOCX or TXT.")
    if not data:
        raise RagError(f"{filename}: the file is empty.")
    try:
        pages = reader(data)
    except RagError as exc:
        raise RagError(f"{filename}: {exc}") from exc
    except Exception as exc:
        raise RagError(f"{filename}: could not be read. It may be damaged.") from exc

    # Some PDFs yield invalid Unicode that the API and database would reject.
    pages = [(n, text.encode("utf-8", "ignore").decode("utf-8")) for n, text in pages]
    if not any(text.strip() for _, text in pages):
        hint = " It may be a scan, which needs OCR first." if extension == "pdf" else ""
        raise RagError(f"{filename}: no text found.{hint}")
    return pages


def split_pages(filename: str, file_hash: str, pages: list[Page]) -> list[Chunk]:
    """Split page by page, so every chunk belongs to exactly one page."""
    pieces = [(number, text) for number, page in pages for text in _splitter.split_text(page)]
    return [
        Chunk(text=text, filename=filename, page=number, chunk_id=f"{file_hash}-{i}")
        for i, (number, text) in enumerate(pieces)
    ]


def index_file(
    filename: str,
    data: bytes,
    store: VectorStore,
    on_progress: Callable[[float], None] = lambda fraction: None,
) -> bool:
    """Index one file. Returns False if identical content was already indexed.

    Each batch is saved as soon as it is embedded. If a rate limit stops the
    process midway, running it again continues from where it stopped.
    """
    file_hash = hashlib.sha256(data).hexdigest()
    existing = store.list_files().get(file_hash)
    if existing and existing.complete:
        return False

    chunks = split_pages(filename, file_hash, load_pages(filename, data))
    if existing and existing.total_chunks != len(chunks):
        store.delete_file(file_hash)  # chunk settings changed since the partial run

    done_ids = store.existing_ids(file_hash)
    todo = [chunk for chunk in chunks if chunk.chunk_id not in done_ids]
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start : start + BATCH_SIZE]
        vectors = embed_documents([chunk.text for chunk in batch], title=filename)
        store.add(batch, vectors, file_hash, total_chunks=len(chunks))
        on_progress((len(done_ids) + start + len(batch)) / len(chunks))
    return True
