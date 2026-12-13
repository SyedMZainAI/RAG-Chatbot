"""ChromaDB wrapper: stores chunks with their vectors and finds similar ones."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .common import CHROMA_DIR, EMBEDDING_MODEL


@dataclass
class Chunk:
    text: str
    filename: str
    page: int  # 1-based; 0 means the format has no page numbers (DOCX, TXT)
    chunk_id: str
    similarity: float = 0.0


@dataclass
class IndexedFile:
    filename: str
    chunks: int
    total_chunks: int

    @property
    def complete(self) -> bool:
        return self.chunks >= self.total_chunks


class VectorStore:
    def __init__(self, path: Path = CHROMA_DIR):
        self._client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        # Vectors from different models are not comparable, so each embedding
        # model gets its own collection.
        self._name = "docs-" + hashlib.sha256(EMBEDDING_MODEL.encode()).hexdigest()[:12]
        self._open()

    def _open(self) -> None:
        self._collection = self._client.get_or_create_collection(
            self._name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always supply our own vectors
        )

    def list_files(self) -> dict[str, IndexedFile]:
        """Return indexed files, keyed by file hash."""
        files: dict[str, IndexedFile] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            entry = files.setdefault(
                meta["file_hash"], IndexedFile(meta["filename"], 0, meta["total_chunks"])
            )
            entry.chunks += 1
        return files

    def existing_ids(self, file_hash: str) -> set[str]:
        return set(self._collection.get(where={"file_hash": file_hash}, include=[])["ids"])

    def delete_file(self, file_hash: str) -> None:
        self._collection.delete(where={"file_hash": file_hash})

    def add(
        self, chunks: list[Chunk], vectors: list[list[float]], file_hash: str, total_chunks: int
    ) -> None:
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[
                {
                    "filename": c.filename,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "file_hash": file_hash,
                    "total_chunks": total_chunks,
                }
                for c in chunks
            ],
        )

    def is_empty(self) -> bool:
        return self._collection.count() == 0

    def search(self, vector: list[float], top_k: int) -> list[Chunk]:
        """Return the most similar chunks, best first."""
        count = self._collection.count()
        if count == 0:
            return []
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        return [
            # Cosine distance is 1 - similarity.
            Chunk(text, meta["filename"], meta["page"], meta["chunk_id"], 1 - distance)
            for text, meta, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def clear(self) -> None:
        """Delete everything, including collections from other embedding models."""
        for collection in self._client.list_collections():
            self._client.delete_collection(collection.name)
        self._open()
