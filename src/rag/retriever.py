from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.rag.document_loader import DocumentChunk, load_and_chunk_knowledge_base
from src.rag.embeddings import LocalSemanticEmbedder, cosine_similarity

try:
    import chromadb  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - dépend de l'environnement (ex. Python 3.15)
    chromadb = None


@dataclass(frozen=True)
class RetrievedPassage:
    """Extrait documentaire retrouvé par recherche vectorielle avec son score."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float


class KnowledgeBaseRetriever:
    """Moteur de recherche RAG (ChromaDB si disponible, sinon store vectoriel en mémoire)."""

    def __init__(
        self,
        kb_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        collection_name: str = "helpflow_knowledge_base",
        use_chromadb: bool = True,
        auto_index: bool = True,
    ) -> None:
        default_kb = Path(__file__).resolve().parent.parent.parent / "data" / "knowledge_base"
        self.kb_dir = Path(kb_dir) if kb_dir is not None else default_kb
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.collection_name = collection_name
        self.embedder = LocalSemanticEmbedder()

        self._chunks: list[DocumentChunk] = []
        self._vectors: list[list[float]] = []
        self._chroma_collection: Any = None
        self.backend = "memory-cosine"

        if use_chromadb and chromadb is not None:
            try:
                client = (
                    chromadb.PersistentClient(path=str(self.persist_dir))
                    if self.persist_dir is not None
                    else chromadb.EphemeralClient()
                )
                self._chroma_collection = client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                self.backend = "chromadb"
            except Exception:
                self._chroma_collection = None
                self.backend = "memory-cosine"

        if auto_index and self.kb_dir.exists():
            self.index_knowledge_base()

    @property
    def chunk_count(self) -> int:
        """Retourne le nombre de chunks actuellement indexés."""
        return len(self._chunks)

    def index_knowledge_base(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
    ) -> int:
        """Charge, découpe, vectorise et indexe les documents Markdown."""
        chunks = load_and_chunk_knowledge_base(
            self.kb_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._chunks = chunks
        if not chunks:
            self._vectors = []
            return 0

        texts = [chunk.content for chunk in chunks]
        vectors = self.embedder.embed_documents(texts)
        self._vectors = vectors

        if self._chroma_collection is not None:
            try:
                existing = self._chroma_collection.get()
                existing_ids = existing.get("ids") or []
                if existing_ids:
                    self._chroma_collection.delete(ids=existing_ids)
                self._chroma_collection.add(
                    ids=[chunk.chunk_id for chunk in chunks],
                    documents=texts,
                    embeddings=vectors,
                    metadatas=[dict(chunk.metadata) for chunk in chunks],
                )
            except Exception:
                self._chroma_collection = None
                self.backend = "memory-cosine"

        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.18,
    ) -> list[RetrievedPassage]:
        """Retourne les passages les plus pertinents au-dessus du seuil de similarité."""
        if not query or not query.strip() or not self._chunks:
            return []

        query_vec = self.embedder.embed_text(query)
        limit = max(1, min(top_k, len(self._chunks)))

        if self._chroma_collection is not None:
            try:
                result = self._chroma_collection.query(
                    query_embeddings=[query_vec],
                    n_results=limit,
                    include=["documents", "metadatas", "distances"],
                )
                passages: list[RetrievedPassage] = []
                ids = (result.get("ids") or [[]])[0]
                docs = (result.get("documents") or [[]])[0]
                metas = (result.get("metadatas") or [[]])[0]
                dists = (result.get("distances") or [[]])[0]

                for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
                    similarity = max(0.0, min(1.0, 1.0 - float(dist)))
                    if similarity >= min_score:
                        passages.append(
                            RetrievedPassage(
                                chunk_id=str(chunk_id),
                                source=str(meta.get("source", "unknown")),
                                section=str(meta.get("section", "Général")),
                                content=str(doc),
                                score=round(similarity, 4),
                            )
                        )
                return passages
            except Exception:
                pass

        scored: list[tuple[float, DocumentChunk]] = []
        for chunk, vec in zip(self._chunks, self._vectors):
            sim = cosine_similarity(query_vec, vec)
            if sim >= min_score:
                scored.append((sim, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedPassage(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                section=chunk.section,
                content=chunk.content,
                score=round(score, 4),
            )
            for score, chunk in scored[:limit]
        ]
