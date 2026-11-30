# Build the Policy Retrieval Agent's search index from data/policy_docs/*.md (Mimic the Database).
#
# Produces the Qdrant + BM25 + docstore artifacts that
# src/agents/policy_retrieval.py loads at query time.
#
# Run with: uv run python scripts/build_policy_index.py
# See PLAN.md, Phase 1.
#
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from scripts.chunk.chunk import PolicyChunk, RecursiveChunker, StructureAwareChunker
from src.config import config
from src.embeddings import embed_documents
from src.text_utils import GENERIC_STOPWORDS, derive_domain_stopwords, save_domain_stopwords, tokenize

POLICIES_PATH = "data/policy_docs/"

@dataclass
class Document:
    text: str
    source_ref: str


def load_documents(path: Path) -> list[Document]:
    return [
        Document(text=file.read_text(encoding="utf-8"), source_ref=file.name)
        for file in sorted(path.glob("*.md"))
    ]


def chunk_document(document: Document) -> list[PolicyChunk]:
    """Structure-aware first; fall back to recursive chunking for any
    document that doesn't match the expected convention."""
    try:
        return StructureAwareChunker().chunk(document)
    except ValueError as e:
        print(f"[chunking] falling back to recursive for {document.source_ref}: {e}")
        return RecursiveChunker().chunk(document)


def load_and_chunk_docs() -> list[PolicyChunk]:
    docs = load_documents(Path(POLICIES_PATH))
    print(f"Found : {len(docs)} docs")

    chunks: list[PolicyChunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc))

    print(f"Produced {len(chunks)} chunks")
    return chunks


def build_index(chunks: list[PolicyChunk]) -> None:
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_documents(texts)

    domain_stopwords = derive_domain_stopwords(texts)
    stopwords = GENERIC_STOPWORDS | domain_stopwords
    tokenized_corpus = [[t for t in tokenize(text) if t not in stopwords] for text in texts]
    # BM25 (Best Matching 25) is a classic ranking algorithm used by search engines to score and rank documents based on exact keyword matches
    bm25 = BM25Okapi(tokenized_corpus)

    index_dir = Path(config.paths.qdrant_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    save_domain_stopwords(index_dir, domain_stopwords)
    collection_name = config.paths.qdrant_collection_name

    # Embedded/on-disk mode -- no separate Qdrant server needed.
    # We Can create a seprate server
    client = QdrantClient(path=str(index_dir))
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=len(embeddings[0]), distance=Distance.COSINE
            ),
        )

        client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=i,
                    vector=embeddings[i],
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "section": chunk.section,
                        "text": chunk.text,
                    },
                )
                for i, chunk in enumerate(chunks)
            ],
        )
    finally:
        client.close()

    # rank-bm25 has no native save/load, so pickle the fitted corpus.
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # chunk_id -> {document_id, section, text}, keyed the same way the
    # Qdrant payload is, so a hit from either index resolves to the same
    # record.
    docstore = {
        chunk.chunk_id: {
            "document_id": chunk.document_id,
            "section": chunk.section,
            "text": chunk.text,
        }
        for chunk in chunks
    }
    with open(index_dir / "docstore.json", "w") as f:
        json.dump(docstore, f, indent=2)

    print(
        f"Indexed {len(chunks)} chunks into Qdrant collection "
        f"'{collection_name}' at {index_dir}"
    )


if __name__ == "__main__":
    build_index(load_and_chunk_docs())
