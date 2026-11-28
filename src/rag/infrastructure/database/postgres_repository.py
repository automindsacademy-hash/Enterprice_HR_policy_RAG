from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

from rag.domain.knowledge import KnowledgeChunk, KnowledgeObject, RawDataObject

logger = logging.getLogger(__name__)


class KnowledgeRepository(ABC):
    """Domain repository contract for storing RawDataObjects, KnowledgeObjects, and KnowledgeChunks."""

    @abstractmethod
    def initialize_schema(self) -> None:
        pass

    @abstractmethod
    def save_raw_data(self, raw_data: RawDataObject) -> str:
        """Persist raw binary & metadata first into raw_documents table."""
        pass

    @abstractmethod
    def save_raw_data_many(self, raw_items: list[RawDataObject]) -> int:
        pass

    @abstractmethod
    def save_knowledge_object(self, knowledge: KnowledgeObject) -> str:
        """Persist parsed & cleaned KnowledgeObject into knowledge_objects table."""
        pass

    @abstractmethod
    def save_knowledge_chunks(self, knowledge_id: str, chunks: list[KnowledgeChunk]) -> int:
        """Persist LangChain-generated KnowledgeChunks into knowledge_chunks table."""
        pass

    @abstractmethod
    def search_similar_chunks(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[KnowledgeChunk, float]]:
        """Retrieve top_k relevant KnowledgeChunks and similarity scores from knowledge_chunks using pgvector."""
        pass

    @abstractmethod
    def save_many(self, knowledge_objects: list[KnowledgeObject]) -> int:
        pass


class PostgresKnowledgeRepository(KnowledgeRepository):
    """PostgreSQL + pgvector repository implementation (Singleton connection manager).

    Tables managed:
      1. raw_documents      -> Stores RawDataObject (entire raw binary BYTEA + metadata)
      2. knowledge_objects  -> Stores KnowledgeObject (parsed raw_text, cleaned_text, linked to raw_documents)
      3. knowledge_chunks   -> Stores KnowledgeChunk (LangChain split chunks + vector embeddings)
    """

    _instance: "PostgresKnowledgeRepository | None" = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "PostgresKnowledgeRepository":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, database_url: str) -> None:
        if getattr(self, "_initialized", False):
            return
        self.database_url = database_url
        self._initialized = True

    def _get_connection(self) -> Any:
        """Connect using psycopg (v3) or psycopg2."""
        try:
            import psycopg  # type: ignore

            return psycopg.connect(self.database_url)
        except ImportError:
            try:
                import psycopg2  # type: ignore

                return psycopg2.connect(self.database_url)
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL driver not installed. Run: uv add psycopg[binary]"
                ) from exc

    def initialize_schema(self) -> None:
        """Create vector extension, drop legacy LangChain PGVector tables, and ensure the 3-tier tables exist."""
        ddl = """
        CREATE EXTENSION IF NOT EXISTS vector;

        -- Drop legacy unnecessary LangChain PGVector tables
        DROP TABLE IF EXISTS langchain_pg_embedding CASCADE;
        DROP TABLE IF EXISTS langchain_pg_collection CASCADE;

        -- 1. Raw Data Table (stores entire raw file content first)
        CREATE TABLE IF NOT EXISTS raw_documents (
            id VARCHAR(64) PRIMARY KEY,
            source_id VARCHAR(255) UNIQUE NOT NULL,
            source_type VARCHAR(64) NOT NULL,
            file_name TEXT NOT NULL,
            extension VARCHAR(32),
            mime_type VARCHAR(128),
            web_url TEXT,
            site_id VARCHAR(255),
            drive_id VARCHAR(255),
            size_bytes BIGINT,
            raw_bytes BYTEA NOT NULL,
            metadata JSONB DEFAULT '{}'::jsonb,
            ingested_at TIMESTAMPTZ DEFAULT NOW()
        );

        -- 2. Knowledge Objects Table (stores parsed & cleaned text linked to raw_documents)
        CREATE TABLE IF NOT EXISTS knowledge_objects (
            id VARCHAR(64) PRIMARY KEY,
            raw_data_id VARCHAR(64) REFERENCES raw_documents(id) ON DELETE CASCADE,
            source_id VARCHAR(255) UNIQUE NOT NULL,
            source_type VARCHAR(64) NOT NULL,
            file_name TEXT NOT NULL,
            extension VARCHAR(32),
            mime_type VARCHAR(128),
            web_url TEXT,
            site_id VARCHAR(255),
            drive_id VARCHAR(255),
            size_bytes BIGINT,
            raw_text TEXT,
            cleaned_text TEXT,
            metadata JSONB DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );

        -- 3. Knowledge Chunks Table (stores LangChain chunks & embeddings)
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            chunk_id VARCHAR(64) PRIMARY KEY,
            knowledge_id VARCHAR(64) NOT NULL REFERENCES knowledge_objects(id) ON DELETE CASCADE,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            embedding vector(1536),
            metadata JSONB DEFAULT '{}'::jsonb
        );
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()
        logger.info(
            "PostgreSQL 3-stage schema (raw_documents, knowledge_objects, knowledge_chunks) initialized."
        )

    def save_raw_data(self, raw_data: RawDataObject) -> str:
        """Step 1: Store the entire untouched raw file in PostgreSQL raw_documents table."""
        upsert_raw_sql = """
        INSERT INTO raw_documents (
            id, source_id, source_type, file_name, extension, mime_type,
            web_url, site_id, drive_id, size_bytes, raw_bytes, metadata, ingested_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (source_id) DO UPDATE SET
            file_name = EXCLUDED.file_name,
            size_bytes = EXCLUDED.size_bytes,
            raw_bytes = EXCLUDED.raw_bytes,
            metadata = EXCLUDED.metadata,
            ingested_at = EXCLUDED.ingested_at
        RETURNING id;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    upsert_raw_sql,
                    (
                        raw_data.id,
                        raw_data.source_id or raw_data.file_name,
                        raw_data.source_type,
                        raw_data.file_name,
                        raw_data.extension,
                        raw_data.mime_type,
                        raw_data.web_url,
                        raw_data.site_id,
                        raw_data.drive_id,
                        raw_data.size_bytes,
                        raw_data.raw_bytes,
                        json.dumps(raw_data.metadata),
                        raw_data.ingested_at,
                    ),
                )
                row = cur.fetchone()
                persisted_raw_id = row[0] if row else raw_data.id
            conn.commit()

        raw_data.id = persisted_raw_id
        logger.info(
            "Stored RawDataObject '%s' (%d bytes) in PostgreSQL raw_documents.",
            raw_data.file_name,
            raw_data.size_bytes,
        )
        return persisted_raw_id

    def save_raw_data_many(self, raw_items: list[RawDataObject]) -> int:
        count = 0
        for item in raw_items:
            self.save_raw_data(item)
            count += 1
        return count

    def save_knowledge_object(self, knowledge: KnowledgeObject) -> str:
        """Step 2: Store the parsed KnowledgeObject (and any attached KnowledgeChunks) in PostgreSQL."""
        upsert_doc_sql = """
        INSERT INTO knowledge_objects (
            id, raw_data_id, source_id, source_type, file_name, extension, mime_type,
            web_url, site_id, drive_id, size_bytes, raw_text, cleaned_text, metadata, created_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (source_id) DO UPDATE SET
            raw_data_id = EXCLUDED.raw_data_id,
            file_name = EXCLUDED.file_name,
            raw_text = EXCLUDED.raw_text,
            cleaned_text = EXCLUDED.cleaned_text,
            size_bytes = EXCLUDED.size_bytes,
            metadata = EXCLUDED.metadata
        RETURNING id;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    upsert_doc_sql,
                    (
                        knowledge.id,
                        knowledge.raw_data_id or None,
                        knowledge.source_id or knowledge.file_name,
                        knowledge.source_type,
                        knowledge.file_name,
                        knowledge.extension,
                        knowledge.mime_type,
                        knowledge.web_url,
                        knowledge.site_id,
                        knowledge.drive_id,
                        knowledge.size_bytes,
                        knowledge.raw_text,
                        knowledge.cleaned_text,
                        json.dumps(knowledge.metadata),
                        knowledge.created_at,
                    ),
                )
                row = cur.fetchone()
                persisted_id = row[0] if row else knowledge.id
            conn.commit()

        knowledge.id = persisted_id
        logger.info("Stored KnowledgeObject '%s' in PostgreSQL knowledge_objects.", knowledge.file_name)

        if knowledge.chunks:
            self.save_knowledge_chunks(persisted_id, knowledge.chunks)

        return persisted_id

    def save_knowledge_chunks(self, knowledge_id: str, chunks: list[KnowledgeChunk]) -> int:
        """Step 3: Store LangChain KnowledgeChunks in PostgreSQL knowledge_chunks table."""
        delete_chunks_sql = "DELETE FROM knowledge_chunks WHERE knowledge_id = %s;"
        insert_chunk_sql = """
        INSERT INTO knowledge_chunks (
            chunk_id, knowledge_id, chunk_index, content, embedding, metadata
        ) VALUES (%s, %s, %s, %s, %s::vector, %s);
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(delete_chunks_sql, (knowledge_id,))
                for chunk in chunks:
                    chunk.knowledge_id = knowledge_id
                    embedding_val = json.dumps(chunk.embedding) if chunk.embedding is not None else None
                    cur.execute(
                        insert_chunk_sql,
                        (
                            chunk.chunk_id,
                            knowledge_id,
                            chunk.chunk_index,
                            chunk.content,
                            embedding_val,
                            json.dumps(chunk.metadata),
                        ),
                    )
            conn.commit()
        logger.info(
            "Stored %d LangChain KnowledgeChunk(s) for knowledge_id=%s in PostgreSQL.",
            len(chunks),
            knowledge_id,
        )
        return len(chunks)

    def search_similar_chunks(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[KnowledgeChunk, float]]:
        """Query the consolidated knowledge_chunks table using pgvector cosine similarity."""
        search_sql = """
        SELECT
            chunk_id,
            knowledge_id,
            chunk_index,
            content,
            metadata,
            1 - (embedding <=> %s::vector) AS similarity_score
        FROM knowledge_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """
        vector_str = json.dumps(query_embedding)
        results: list[tuple[KnowledgeChunk, float]] = []
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(search_sql, (vector_str, vector_str, top_k))
                for row in cur.fetchall():
                    chunk_id, knowledge_id, chunk_index, content, metadata, score = row
                    parsed_meta = (
                        json.loads(metadata) if isinstance(metadata, str) else (metadata or {})
                    )
                    chunk = KnowledgeChunk(
                        chunk_id=chunk_id,
                        knowledge_id=knowledge_id,
                        chunk_index=chunk_index,
                        content=content,
                        metadata=parsed_meta,
                    )
                    results.append((chunk, float(score or 0.0)))
        return results

    def save_many(self, knowledge_objects: list[KnowledgeObject]) -> int:
        saved = 0
        for obj in knowledge_objects:
            self.save_knowledge_object(obj)
            saved += 1
        return saved

