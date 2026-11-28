from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from langchain_core.embeddings import Embeddings

from guardrail.manager import GuardrailManager
from rag.env import load_environment
from rag.application.ingestion.sharepoint_ingestion import SharePointIngestionPipeline
from rag.infrastructure.sharepoint.document_source import SPDocumentSource
from rag.infrastructure.database.postgres_repository import (
    KnowledgeRepository,
    PostgresKnowledgeRepository,
)
from rag.infrastructure.langchain_service import (
    LangChainChunkerService,
    LangChainEmbeddingFactory,
    LangChainVectorRetrievalService,
)
from rag.infrastructure.observability.manager import ObservabilityManager
from rag.infrastructure.sharepoint.client import SharePointClient

load_environment()


class Container:
    """Dependency Injection (DI) Container managing Singletons and LangChain services."""

    _sp_client: SharePointClient | None = None
    _repository: KnowledgeRepository | None = None
    _chunker: LangChainChunkerService | None = None
    _embeddings: Embeddings | None = None
    _llm: Any | None = None
    _vector_service: LangChainVectorRetrievalService | None = None
    _observability: ObservabilityManager | None = None
    _guardrails: GuardrailManager | None = None

    @classmethod
    def get_guardrail_manager(cls) -> GuardrailManager:
        if cls._guardrails is None:
            cls._guardrails = GuardrailManager(
                observability=cls.get_observability_manager(start_prometheus_server=False)
            )
        return cls._guardrails

    @classmethod
    def get_observability_manager(cls, start_prometheus_server: bool = True) -> ObservabilityManager:
        if cls._observability is None:
            cls._observability = ObservabilityManager().initialize(
                start_prometheus_server=start_prometheus_server
            )
        return cls._observability

    @staticmethod
    def _get_db_url() -> str | None:
        return os.getenv("PG_DATABASE_CONNECTION_STRING") or os.getenv("DATABASE_URL")

    @classmethod
    def get_sharepoint_client(cls) -> SharePointClient:
        if cls._sp_client is None:
            cls._sp_client = SharePointClient(
                tenant_id=os.getenv("MS_TENANT_ID", ""),
                client_id=os.getenv("MS_CLIENT_ID", ""),
                client_secret=os.getenv("MS_CLIENT_SECRET", ""),
                site_url=os.getenv("SHAREPOINT_SITE_URL", ""),
                token_url=os.getenv("MS_TOKEN_URL", "https://login.microsoftonline.com/"),
            )
        return cls._sp_client

    @classmethod
    def get_postgres_repository(cls) -> KnowledgeRepository | None:
        db_url = cls._get_db_url()
        if not db_url:
            return None
        if cls._repository is None:
            cls._repository = PostgresKnowledgeRepository(database_url=db_url)
        return cls._repository

    @classmethod
    def get_langchain_chunker(
        cls,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> LangChainChunkerService:
        if cls._chunker is None:
            cls._chunker = LangChainChunkerService(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        return cls._chunker

    @classmethod
    def get_langchain_embeddings(
        cls,
        provider: str | None = None,
        dimension: int = 1536,
    ) -> Embeddings:
        if cls._embeddings is None:
            raw_dim = os.getenv("EMBEDDING_DIMENSION", "").strip()
            resolved_dim = int(raw_dim) if raw_dim.isdigit() else dimension
            cls._embeddings = LangChainEmbeddingFactory.create_embeddings(
                provider=provider,
                dimension=resolved_dim,
            )
        return cls._embeddings

    @classmethod
    def get_langchain_llm(cls) -> Any | None:
        if cls._llm is None:
            cls._llm = LangChainEmbeddingFactory.create_llm()
        return cls._llm

    @classmethod
    def get_langchain_vector_service(
        cls,
        embeddings: Embeddings | None = None,
        llm: Any | None = None,
    ) -> LangChainVectorRetrievalService:
        db_url = cls._get_db_url()
        resolved_embeddings = embeddings or cls.get_langchain_embeddings()
        resolved_llm = llm or cls.get_langchain_llm()
        resolved_repo = cls.get_postgres_repository()
        if cls._vector_service is None:
            cls._vector_service = LangChainVectorRetrievalService(
                connection_string=db_url,
                embeddings=resolved_embeddings,
                llm=resolved_llm,
                repository=resolved_repo,
                observability=cls.get_observability_manager(),
                guardrails=cls.get_guardrail_manager(),
            )
        return cls._vector_service

    @classmethod
    def get_sp_document_source(
        cls,
        download_dir: Path | None = None,
        library_name: str | None = None,
    ) -> SPDocumentSource:
        return SPDocumentSource(
            client=cls.get_sharepoint_client(),
            download_dir=download_dir or Path("Data/sharepoint_downloads"),
            library_name=library_name,
        )

    @classmethod
    def get_sharepoint_ingestion_pipeline(
        cls,
        library_name: str | None = None,
        embeddings: Embeddings | None = None,
        llm: Any | None = None,
    ) -> SharePointIngestionPipeline:
        return SharePointIngestionPipeline(
            source=cls.get_sp_document_source(library_name=library_name),
            chunker=cls.get_langchain_chunker(),
            repository=cls.get_postgres_repository(),
            vector_service=cls.get_langchain_vector_service(embeddings=embeddings, llm=llm),
            observability=cls.get_observability_manager(),
            guardrails=cls.get_guardrail_manager(),
        )
