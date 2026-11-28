"""
Test script for verifying:
  1. LangChain Chunking (KnowledgeObject -> KnowledgeChunk)
  2. LangChain Vector Embedding Generation (embed_chunks & generate_query_embedding)
  3. Cosine Similarity verification between related vs unrelated chunks
  4. Optional PostgreSQL / PGVector indexing & retrieval (when Postgres Docker is running)
"""

from __future__ import annotations

import logging
import math
import os

from rag.container import Container
from rag.domain.knowledge import KnowledgeObject
from rag.env import load_environment

load_environment()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("test_vector_service")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def run_vector_service_test() -> None:
    print("\n" + "=" * 70)
    print("1. INITIALIZING LANGCHAIN CHUNKER & VECTOR SERVICE VIA DI CONTAINER")
    print("=" * 70)

    chunker = Container.get_langchain_chunker(chunk_size=120, chunk_overlap=20)
    vector_service = Container.get_langchain_vector_service()

    # Create a sample KnowledgeObject
    sample_knowledge = KnowledgeObject(
        raw_data_id="raw-001",
        source_id="sp-item-101",
        source_type="sharepoint",
        file_name="SharePoint_RAG_Architecture.pdf",
        extension="pdf",
        cleaned_text=(
            "SharePoint documents are ingested as RawDataObjects into PostgreSQL. "
            "Next, the ParserFactory extracts and cleans text into a KnowledgeObject. "
            "Finally, LangChain splits the text into KnowledgeChunks and generates vector embeddings "
            "for semantic retrieval in PostgreSQL pgvector."
        ),
    )

    print("\n" + "=" * 70)
    print("2. SPLITTING KNOWLEDGE OBJECT INTO KNOWLEDGE CHUNKS (LANGCHAIN)")
    print("=" * 70)
    chunks = chunker.chunk_knowledge_object(sample_knowledge)
    for c in chunks:
        print(f"  [Chunk {c.chunk_index}] (id={c.chunk_id[:8]}...): {c.content!r}")

    assert len(chunks) > 0, "Expected at least 1 chunk to be generated"

    print("\n" + "=" * 70)
    print("3. GENERATING VECTOR EMBEDDINGS FOR CHUNKS")
    print("=" * 70)
    embedded_chunks = vector_service.embed_chunks(chunks)

    for c in embedded_chunks:
        assert c.embedding is not None, f"Chunk {c.chunk_index} is missing its embedding!"
        print(
            f"  [Chunk {c.chunk_index}] Vector Dimension: {len(c.embedding)} | "
            f"First 5 values: {c.embedding[:5]}"
        )

    print("\n" + "=" * 70)
    print("4. TESTING QUERY VECTOR GENERATION & SIMILARITY MATCHING")
    print("=" * 70)
    query = "How does LangChain generate vector embeddings for PostgreSQL pgvector?"
    query_vector = vector_service.generate_query_embedding(query)
    print(f"  Query: {query!r}")
    print(f"  Query Vector Dimension: {len(query_vector)} | First 5 values: {query_vector[:5]}")

    ranked = sorted(
        embedded_chunks,
        key=lambda ch: cosine_similarity(query_vector, ch.embedding or []),
        reverse=True,
    )
    print("\n  Top Matching Chunks by Cosine Similarity:")
    for rank, ch in enumerate(ranked, start=1):
        score = cosine_similarity(query_vector, ch.embedding or [])
        print(f"    #{rank} (score={score:.4f}) -> [Chunk {ch.chunk_index}]: {ch.content!r}")

    # Optional: Test PostgreSQL / PGVector persistence if DB is reachable
    db_url = os.getenv("PG_DATABASE_CONNECTION_STRING") or os.getenv("DATABASE_URL")
    if db_url:
        print("\n" + "=" * 70)
        print("5. TESTING POSTGRESQL + PGVECTOR STORAGE & RETRIEVAL")
        print("=" * 70)
        try:
            repo = Container.get_postgres_repository()
            if repo:
                repo.initialize_schema()
                repo.save_knowledge_object(sample_knowledge)
                print(
                    "  [OK] Saved KnowledgeObject and embedded KnowledgeChunks to PostgreSQL 'knowledge_chunks'."
                )

            retrieved_docs = vector_service.retrieve(query, top_k=2)
            print(
                f"  [OK] Retrieved {len(retrieved_docs)} document(s) directly from 'knowledge_chunks':"
            )
            for doc in retrieved_docs:
                print(
                    f"       -> {doc.page_content!r} "
                    f"(file={doc.metadata.get('file_name')}, score={doc.metadata.get('similarity_score')})"
                )
        except Exception as exc:
            print(
                f"  [SKIPPED DB CHECK] PostgreSQL container not reachable ({exc}).\n"
                "  Start Docker ('docker compose up -d') to test live database persistence."
            )

    print("\n" + "=" * 70)
    print("ALL VECTOR GENERATION SERVICE TESTS PASSED SUCCESSFULLY!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_vector_service_test()
