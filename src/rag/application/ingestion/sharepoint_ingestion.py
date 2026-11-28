from __future__ import annotations

import asyncio
import logging

from rag.infrastructure.sharepoint.document_source import DocumentSource
from rag.domain.knowledge import KnowledgeChunk, KnowledgeObject, RawDataObject
from rag.domain.parser_factory import ParserFactory
from rag.infrastructure.database.postgres_repository import KnowledgeRepository
from rag.infrastructure.langchain_service import (
    LangChainChunkerService,
    LangChainVectorRetrievalService,
)
from rag.infrastructure.observability.manager import ObservabilityManager
from guardrail.manager import GuardrailManager
from guardrail.models import UserContext

logger = logging.getLogger(__name__)


class SharePointIngestionPipeline:
    """3-Stage Ingestion Pipeline with Dependency Injection.

    Stage 1 (Raw Data Object):
      - Uses custom DocumentSource (SPDocumentSource) to load untouched RawDataObjects.
      - Stores the entire raw data FIRST into PostgreSQL (`raw_documents` table).

    Stage 2 (Knowledge Object):
      - Uses ParserFactory (PDFParser, WordParser, ExcelParser, TextParser) to extract & clean text
        from each RawDataObject into a KnowledgeObject.
      - Stores the KnowledgeObject into PostgreSQL (`knowledge_objects` table).

    Stage 3 (Knowledge Chunk & Retrieval via LangChain):
      - Uses LangChain (`LangChainChunkerService` / `RecursiveCharacterTextSplitter`) for chunking.
      - Uses LangChain (`LangChainVectorRetrievalService`) for embeddings, vector storage, and retrieval.
    """

    def __init__(
        self,
        source: DocumentSource,
        chunker: LangChainChunkerService,
        repository: KnowledgeRepository | None = None,
        vector_service: LangChainVectorRetrievalService | None = None,
        observability: ObservabilityManager | None = None,
        guardrails: GuardrailManager | None = None,
    ) -> None:
        # Dependency Injection
        self.source = source
        self.chunker = chunker
        self.repository = repository
        self.vector_service = vector_service
        self.observability = observability or ObservabilityManager()
        self.guardrails = guardrails

    def parse_raw_to_knowledge(self, raw_obj: RawDataObject) -> KnowledgeObject:
        """Use ParserFactory to convert a RawDataObject into a parsed & cleaned KnowledgeObject."""
        parser = ParserFactory.get_parser(raw_obj.extension or raw_obj.file_name)
        raw_text, parser_meta = parser.parse(raw_obj.raw_bytes, file_name=raw_obj.file_name)
        cleaned_text = parser.clean(raw_text)

        return KnowledgeObject(
            raw_data_id=raw_obj.id,
            source_id=raw_obj.source_id,
            source_type=raw_obj.source_type,
            file_name=raw_obj.file_name,
            extension=raw_obj.extension,
            mime_type=raw_obj.mime_type,
            web_url=raw_obj.web_url,
            site_id=raw_obj.site_id,
            drive_id=raw_obj.drive_id,
            size_bytes=raw_obj.size_bytes,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            metadata={**raw_obj.metadata, **parser_meta},
        )

    async def run_async(
        self,
        user: UserContext | None = None,
    ) -> tuple[list[RawDataObject], list[KnowledgeObject], list[KnowledgeChunk]]:
        logger.info("=== Starting 3-Stage SharePoint Ingestion Pipeline ===")

        if self.guardrails is not None:
            acting_user = user or UserContext.admin_user()
            self.guardrails.authorize_action(acting_user, action_name="ingest")

        with self.observability.observe_ingestion_stage("total"):
            try:
                if self.repository:
                    self.repository.initialize_schema()

                # ------------------------------------------------------------------
                # STAGE 1: Load Raw Data Objects & Store Entire Raw Data in Postgres
                # ------------------------------------------------------------------
                with self.observability.observe_ingestion_stage("stage1_raw") as span1:
                    if hasattr(self.source, "fetch_raw_data_async"):
                        raw_objects: list[RawDataObject] = await getattr(
                            self.source, "fetch_raw_data_async"
                        )()
                    else:
                        raw_objects = self.source.get_raw_data_objects()

                    logger.info("Stage 1: Loaded %d RawDataObject(s).", len(raw_objects))
                    self.observability.metrics.ingested_documents_total.labels(
                        stage="stage1_raw"
                    ).inc(len(raw_objects))
                    if span1 and span1.is_recording():
                        span1.set_attribute("ingestion.raw_objects_count", len(raw_objects))

                    if self.repository and raw_objects:
                        self.repository.save_raw_data_many(raw_objects)
                        logger.info(
                            "Stage 1 Complete: Stored %d RawDataObject(s) in PostgreSQL 'raw_documents'.",
                            len(raw_objects),
                        )

                # ------------------------------------------------------------------
                # STAGE 2: Parse RawDataObjects via ParserFactory -> KnowledgeObjects
                # ------------------------------------------------------------------
                with self.observability.observe_ingestion_stage("stage2_parse") as span2:
                    knowledge_objects: list[KnowledgeObject] = []
                    for raw_obj in raw_objects:
                        knowledge_obj = self.parse_raw_to_knowledge(raw_obj)
                        if self.guardrails is not None:
                            scan_res = self.guardrails.scan_document_for_ingestion(
                                text=knowledge_obj.cleaned_text,
                                metadata={"file_name": knowledge_obj.file_name, **knowledge_obj.metadata},
                                user=user,
                            )
                            if not scan_res.allowed:
                                logger.warning(
                                    "Guardrail blocked ingestion of '%s': %s",
                                    knowledge_obj.file_name,
                                    scan_res.reason,
                                )
                                continue
                            if scan_res.sanitized_text is not None:
                                knowledge_obj.cleaned_text = scan_res.sanitized_text
                        knowledge_objects.append(knowledge_obj)

                    self.observability.metrics.ingested_documents_total.labels(
                        stage="stage2_parse"
                    ).inc(len(knowledge_objects))
                    if span2 and span2.is_recording():
                        span2.set_attribute(
                            "ingestion.knowledge_objects_count", len(knowledge_objects)
                        )
                    logger.info(
                        "Stage 2: Created %d KnowledgeObject(s) via ParserFactory.",
                        len(knowledge_objects),
                    )

                # ------------------------------------------------------------------
                # STAGE 3: Chunk via LangChain & Persist KnowledgeObjects + Chunks
                # ------------------------------------------------------------------
                with self.observability.observe_ingestion_stage("stage3_chunk") as span3:
                    all_chunks: list[KnowledgeChunk] = []
                    for knowledge_obj in knowledge_objects:
                        chunks = self.chunker.chunk_knowledge_object(knowledge_obj)

                        # Optionally embed via LangChain Embeddings before saving to Postgres
                        if self.vector_service and self.vector_service.embeddings:
                            self.vector_service.embed_chunks(chunks)

                        all_chunks.extend(chunks)

                        # Save KnowledgeObject & its embedded LangChain KnowledgeChunks to PostgreSQL (`knowledge_chunks` table)
                        if self.repository:
                            self.repository.save_knowledge_object(knowledge_obj)

                    self.observability.metrics.ingested_chunks_total.inc(len(all_chunks))
                    if span3 and span3.is_recording():
                        span3.set_attribute("ingestion.chunks_count", len(all_chunks))
                    logger.info(
                        "Stage 3 Complete: Generated and stored %d LangChain KnowledgeChunk(s) in 'knowledge_chunks'.",
                        len(all_chunks),
                    )

                self.observability.metrics.ingestion_runs_total.labels(status="success").inc()
                return raw_objects, knowledge_objects, all_chunks
            except Exception:
                self.observability.metrics.ingestion_runs_total.labels(status="error").inc()
                logger.exception("SharePoint Ingestion Pipeline failed")
                raise

    def run(
        self,
        user: UserContext | None = None,
    ) -> tuple[list[RawDataObject], list[KnowledgeObject], list[KnowledgeChunk]]:
        """Synchronous entrypoint for executing the 3-stage ingestion pipeline."""
        return asyncio.run(self.run_async(user=user))
