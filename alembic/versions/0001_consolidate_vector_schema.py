"""Consolidate vector schema into knowledge_chunks and drop legacy langchain_pg tables

Revision ID: 0001_consolidate_vector_schema
Revises: 
Create Date: 2026-11-10 19:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0001_consolidate_vector_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the 3-tier RAG schema and drop legacy duplicate LangChain PGVector tables."""
    # 1. Enable pgvector extension
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # 2. Drop unnecessary LangChain PGVector tables (langchain_pg_embedding & langchain_pg_collection)
    op.execute("DROP TABLE IF EXISTS langchain_pg_embedding CASCADE;")
    op.execute("DROP TABLE IF EXISTS langchain_pg_collection CASCADE;")

    # 3. Ensure the 3-tier RAG tables exist (raw_documents -> knowledge_objects -> knowledge_chunks)
    op.execute(
        """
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
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            chunk_id VARCHAR(64) PRIMARY KEY,
            knowledge_id VARCHAR(64) NOT NULL REFERENCES knowledge_objects(id) ON DELETE CASCADE,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            embedding vector(1536),
            metadata JSONB DEFAULT '{}'::jsonb
        );
        """
    )


def downgrade() -> None:
    """Revert the 3-tier RAG schema and restore legacy LangChain PGVector tables."""
    op.execute("DROP TABLE IF EXISTS knowledge_chunks CASCADE;")
    op.execute("DROP TABLE IF EXISTS knowledge_objects CASCADE;")
    op.execute("DROP TABLE IF EXISTS raw_documents CASCADE;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS langchain_pg_collection (
            uuid UUID PRIMARY KEY,
            name VARCHAR UNIQUE NOT NULL,
            cmetadata JSON
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS langchain_pg_embedding (
            id VARCHAR PRIMARY KEY,
            collection_id UUID REFERENCES langchain_pg_collection(uuid) ON DELETE CASCADE,
            embedding vector,
            document VARCHAR,
            cmetadata JSONB
        );
        """
    )
