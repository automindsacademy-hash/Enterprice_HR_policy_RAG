from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from typing import Any

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag.domain.knowledge import KnowledgeChunk, KnowledgeObject
from rag.infrastructure.database.postgres_repository import (
    KnowledgeRepository,
    PostgresKnowledgeRepository,
)
from rag.infrastructure.observability.manager import ObservabilityManager
from guardrail.manager import GuardrailManager
from guardrail.models import GuardrailViolationError, UserContext

logger = logging.getLogger(__name__)


class DeterministicHashEmbeddings(Embeddings):
    """LangChain-compatible Embeddings model that generates normalized vectors deterministically."""

    def __init__(self, dimension: int = 1536) -> None:
        self.dimension = dimension

    def embed_query(self, text: str) -> list[float]:
        if not text:
            return [0.0] * self.dimension

        vec = [0.0] * self.dimension
        tokens = text.lower().split()
        if not tokens:
            tokens = [text]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(0, len(digest), 4):
                idx = int.from_bytes(digest[i : i + 2], "big") % self.dimension
                sign = 1.0 if (digest[i + 2] % 2 == 0) else -1.0
                weight = (digest[i + 3] / 255.0) + 0.5
                vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class LangChainEmbeddingFactory:
    """Factory Pattern: creates the configured LangChain Embeddings and Chat LLM models."""

    @staticmethod
    def create_embeddings(
        provider: str | None = None,
        dimension: int = 1536,
    ) -> Embeddings:
        provider = (provider or os.getenv("EMBEDDING_PROVIDER", "local")).lower().strip()

        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            logger.info("Using LangChain OpenAIEmbeddings (model=%s)", model)
            return OpenAIEmbeddings(model=model, dimensions=dimension)

        if provider == "huggingface":
            try:
                from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore

                model = os.getenv(
                    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
                )
                logger.info("Using LangChain HuggingFaceEmbeddings (model=%s)", model)
                return HuggingFaceEmbeddings(model_name=model)
            except ImportError:
                logger.warning(
                    "langchain-huggingface not installed; falling back to local embeddings."
                )

        if provider == "ollama":
            try:
                from langchain_ollama import OllamaEmbeddings  # type: ignore

                model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
                logger.info("Using LangChain OllamaEmbeddings (model=%s)", model)
                return OllamaEmbeddings(model=model)
            except ImportError:
                logger.warning("langchain-ollama not installed; falling back to local embeddings.")

        logger.info("Using LangChain DeterministicHashEmbeddings (dimension=%d)", dimension)
        return DeterministicHashEmbeddings(dimension=dimension)

    @staticmethod
    def create_llm(model_name: str | None = None, temperature: float = 0.0) -> Any | None:
        """Create LangChain ChatOpenAI LLM when OPENAI_API_KEY is configured."""
        if os.getenv("OPENAI_API_KEY"):
            resolved_model = model_name or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
            logger.info("Using LangChain ChatOpenAI (model=%s)", resolved_model)
            return ChatOpenAI(model=resolved_model, temperature=temperature)
        return None


class LangChainChunkerService:
    """Uses LangChain's RecursiveCharacterTextSplitter to split KnowledgeObjects into KnowledgeChunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def to_langchain_document(self, knowledge: KnowledgeObject) -> LCDocument:
        """Convert our custom-loaded KnowledgeObject into a LangChain Document."""
        text = (knowledge.cleaned_text or knowledge.raw_text).strip()
        metadata: dict[str, Any] = {
            "knowledge_id": knowledge.id,
            "raw_data_id": knowledge.raw_data_id,
            "source_id": knowledge.source_id,
            "source_type": knowledge.source_type,
            "file_name": knowledge.file_name,
            "extension": knowledge.extension,
            "web_url": knowledge.web_url,
            "site_id": knowledge.site_id,
            "drive_id": knowledge.drive_id,
            **knowledge.metadata,
        }
        return LCDocument(page_content=text, metadata=metadata)

    def chunk_knowledge_object(self, knowledge: KnowledgeObject) -> list[KnowledgeChunk]:
        """Split a KnowledgeObject using LangChain and populate its KnowledgeChunks."""
        lc_doc = self.to_langchain_document(knowledge)
        if not lc_doc.page_content:
            knowledge.chunks = []
            return knowledge.chunks

        split_docs = self.splitter.split_documents([lc_doc])

        chunks: list[KnowledgeChunk] = []
        for idx, split_doc in enumerate(split_docs):
            chunk_meta = {**split_doc.metadata, "chunk_index": idx}
            chunks.append(
                KnowledgeChunk(
                    knowledge_id=knowledge.id,
                    chunk_index=idx,
                    content=split_doc.page_content,
                    metadata=chunk_meta,
                )
            )

        knowledge.chunks = chunks
        logger.info(
            "LangChain split '%s' into %d KnowledgeChunk(s).",
            knowledge.file_name,
            len(chunks),
        )
        return chunks


class LangChainVectorRetrievalService:
    """Handles Retrieval, Augmentation, and Generation (RAG) using LangChain and the consolidated PostgreSQL `knowledge_chunks` table."""

    RAG_PROMPT_TEMPLATE = (
        "You are a helpful AI assistant answering user questions strictly using the provided "
        "SharePoint document context.\n"
        "If the answer is not in the context, state clearly that you could not find it in the SharePoint documents.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer:"
    )

    def __init__(
        self,
        connection_string: str | None = None,
        embeddings: Embeddings | None = None,
        llm: Any | None = None,
        repository: KnowledgeRepository | None = None,
        observability: ObservabilityManager | None = None,
        guardrails: GuardrailManager | None = None,
    ) -> None:
        self.connection_string = connection_string
        self.embeddings: Embeddings = embeddings or LangChainEmbeddingFactory.create_embeddings()
        self.llm = llm or LangChainEmbeddingFactory.create_llm()
        self._repository: KnowledgeRepository | None = repository
        self.observability = observability or ObservabilityManager()
        self.guardrails = guardrails

    def _get_repository(self) -> KnowledgeRepository:
        """Resolve the PostgresKnowledgeRepository targeting the single knowledge_chunks table."""
        if self._repository is None:
            if not self.connection_string:
                raise RuntimeError(
                    "PG_DATABASE_CONNECTION_STRING is required to query knowledge_chunks."
                )
            self._repository = PostgresKnowledgeRepository(database_url=self.connection_string)
        return self._repository

    def generate_query_embedding(self, query: str) -> list[float]:
        """Generate a single vector embedding for a search query using LangChain Embeddings."""
        return self.embeddings.embed_query(query)

    def embed_chunks(self, chunks: list[KnowledgeChunk]) -> list[KnowledgeChunk]:
        """Generate and populate vector embeddings on KnowledgeChunk objects using LangChain Embeddings."""
        if not chunks:
            return chunks
        texts = [c.content for c in chunks]
        vectors = self.embeddings.embed_documents(texts)
        for chunk, vector in zip(chunks, vectors):
            chunk.embedding = vector
        logger.info(
            "Generated %d vector embedding(s) (dim=%d) via LangChain.",
            len(chunks),
            len(vectors[0]) if vectors else 0,
        )
        return chunks

    # ------------------------------------------------------------------
    # 1. RETRIEVAL (R) - Directly from consolidated `knowledge_chunks`
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 5) -> list[LCDocument]:
        """Retrieve top_k relevant chunks directly from the PostgreSQL `knowledge_chunks` table."""
        with self.observability.observe_rag_stage(
            "retrieval",
            attributes={"rag.query": query, "rag.top_k": top_k},
        ) as span:
            query_vector = self.generate_query_embedding(query)
            repo = self._get_repository()
            chunks_and_scores = repo.search_similar_chunks(query_vector, top_k=top_k)

            retrieved_docs: list[LCDocument] = []
            for chunk, score in chunks_and_scores:
                meta = {
                    **chunk.metadata,
                    "chunk_id": chunk.chunk_id,
                    "knowledge_id": chunk.knowledge_id,
                    "chunk_index": chunk.chunk_index,
                    "similarity_score": round(float(score), 4),
                }
                retrieved_docs.append(LCDocument(page_content=chunk.content, metadata=meta))

            self.observability.metrics.retrieved_chunks_count.observe(len(retrieved_docs))
            if span and span.is_recording():
                span.set_attribute("rag.retrieved_count", len(retrieved_docs))
            logger.info("Retrieved %d chunk(s) for query='%s'", len(retrieved_docs), query)
            return retrieved_docs

    # ------------------------------------------------------------------
    # 2. AUGMENTATION (A)
    # ------------------------------------------------------------------
    @staticmethod
    def format_context(docs: list[LCDocument]) -> str:
        """Combine retrieved documents into a structured context string for the prompt."""
        if not docs:
            return "No matching SharePoint documents found."
        return "\n\n---\n\n".join(
            f"[Source {i + 1}: {d.metadata.get('file_name', 'Unknown')} "
            f"(Chunk #{d.metadata.get('chunk_index', 0)})]\n{d.page_content}"
            for i, d in enumerate(docs)
        )

    def augment_prompt(
        self,
        question: str,
        docs: list[LCDocument],
        context_override: str | None = None,
    ) -> str:
        """Build the augmented prompt using LangChain's ChatPromptTemplate."""
        with self.observability.observe_rag_stage(
            "augmentation",
            attributes={"rag.docs_count": len(docs)},
        ):
            prompt = ChatPromptTemplate.from_template(self.RAG_PROMPT_TEMPLATE)
            context = context_override if context_override is not None else self.format_context(docs)
            return prompt.format(context=context, question=question)

    # ------------------------------------------------------------------
    # 3. GENERATION (G) & END-TO-END RAG
    # ------------------------------------------------------------------
    def generate_answer(
        self,
        question: str,
        docs: list[LCDocument],
        context_override: str | None = None,
    ) -> str:
        """Generate the final answer using the LangChain LCEL chain (Prompt | LLM | StrOutputParser) traced with Langfuse & OpenTelemetry."""
        if not docs:
            return "No relevant or authorized documents were found in the vector database for your query."

        resolved_context = context_override if context_override is not None else self.format_context(docs)

        if self.llm is None:
            return (
                "LLM is not configured (set OPENAI_API_KEY in .env). "
                "Showing top retrieved context instead:\n\n" + self.format_context(docs)
            )

        with self.observability.observe_rag_stage(
            "generation",
            attributes={"rag.question": question, "rag.context_docs": len(docs)},
        ) as span:
            gen_start = time.perf_counter()
            prompt = ChatPromptTemplate.from_template(self.RAG_PROMPT_TEMPLATE)
            chain = prompt | self.llm
            runnable_config = self.observability.get_langchain_config(
                run_name="rag_lcel_generation",
                question=question,
                top_k=len(docs),
            )
            ai_msg = chain.invoke(
                {"context": resolved_context, "question": question},
                config=runnable_config,
            )
            gen_latency = time.perf_counter() - gen_start

            # Extract text answer and exact LLM token usage metadata
            answer = ai_msg.content if hasattr(ai_msg, "content") else str(ai_msg)
            usage = getattr(ai_msg, "usage_metadata", None) or {}
            if not usage and hasattr(ai_msg, "response_metadata"):
                usage = ai_msg.response_metadata.get("token_usage", {})

            prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            completion_tokens = int(
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            )
            total_tokens = int(
                usage.get("total_tokens") or (prompt_tokens + completion_tokens)
            )
            # Fallback token estimation if provider omits usage metadata
            if total_tokens == 0:
                prompt_tokens = max(1, len(self.format_context(docs) + question) // 4)
                completion_tokens = max(1, len(str(answer)) // 4)
                total_tokens = prompt_tokens + completion_tokens

            model_name = getattr(self.llm, "model_name", None) or getattr(
                self.llm, "model", "gpt-4o-mini"
            )
            self.observability.metrics.record_llm_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                generation_latency_seconds=gen_latency,
                model=str(model_name),
            )
            if span and span.is_recording():
                span.set_attribute("llm.model", str(model_name))
                span.set_attribute("llm.prompt_tokens", prompt_tokens)
                span.set_attribute("llm.completion_tokens", completion_tokens)
                span.set_attribute("llm.total_tokens", total_tokens)
                span.set_attribute("llm.latency_seconds", round(gen_latency, 4))

            self.observability.flush()
            return str(answer)

    def ask(
        self,
        question: str,
        top_k: int = 4,
        user: UserContext | None = None,
    ) -> dict[str, Any]:
        """Execute Guardrailed Retrieval -> Augmentation -> Generation and return all steps, telemetry & guardrail audit."""
        e2e_start = time.perf_counter()
        active_user = user or UserContext.default_employee()
        guardrail_reports: list[dict[str, Any]] = []
        request_id = self.guardrails.new_request_id() if self.guardrails else ""

        with self.observability.observe_rag_stage(
            "end_to_end",
            attributes={"rag.question": question, "rag.top_k": top_k, "user.role": active_user.role},
        ):
            try:
                effective_question = question
                if self.guardrails is not None:
                    # Guardrail Stage 8 + 2: Execution Circuit Breaker & Auth/RBAC
                    auth_res = self.guardrails.check_execution_and_auth(
                        active_user, action_name="query", request_id=request_id
                    )
                    guardrail_reports.append(auth_res.to_dict())

                    # Guardrail Stage 1: User Input Guardrail (Injection, Toxicity, Length, PII Redaction)
                    input_res = self.guardrails.validate_user_input(
                        question, active_user, request_id=request_id
                    )
                    guardrail_reports.append(input_res.to_dict())
                    if input_res.sanitized_text is not None:
                        effective_question = input_res.sanitized_text

                t0 = time.perf_counter()
                retrieved_docs = self.retrieve(effective_question, top_k=top_k)
                retrieval_latency = time.perf_counter() - t0

                isolated_context: str | None = None
                if self.guardrails is not None:
                    # Guardrail Stage 4 + 2 + 3: Retrieval, Document-Level ACL & Doc Injection
                    retrieved_docs, ret_results = self.guardrails.guard_retrieval(
                        retrieved_docs, active_user, request_id=request_id
                    )
                    guardrail_reports.extend(r.to_dict() for r in ret_results)

                    # Guardrail Stage 5: Context & Prompt Guardrail (Budget, PII Redaction, Isolation)
                    retrieved_docs, isolated_context, ctx_res = self.guardrails.guard_context(
                        effective_question, retrieved_docs, active_user, request_id=request_id
                    )
                    guardrail_reports.append(ctx_res.to_dict())

                augmented_prompt = self.augment_prompt(
                    effective_question, retrieved_docs, context_override=isolated_context
                )

                t1 = time.perf_counter()
                raw_answer = self.generate_answer(
                    effective_question, retrieved_docs, context_override=isolated_context
                )
                generation_latency = time.perf_counter() - t1

                final_answer = raw_answer
                citations: list[dict[str, Any]] = []
                if self.guardrails is not None:
                    # Guardrail Stage 6: LLM Output Guardrail (System Leakage, Toxicity, PII, Groundedness)
                    out_res = self.guardrails.guard_llm_output(
                        raw_answer, retrieved_docs, active_user, request_id=request_id
                    )
                    guardrail_reports.append(out_res.to_dict())
                    candidate_answer = out_res.sanitized_text or raw_answer

                    # Guardrail Stage 7: Response & Action Guardrail (Verified Citations)
                    final_answer, citations, resp_res = self.guardrails.guard_response(
                        candidate_answer, retrieved_docs, active_user, request_id=request_id
                    )
                    guardrail_reports.append(resp_res.to_dict())
                    self.guardrails.monitor.circuit_breaker.record_success()

                total_latency = time.perf_counter() - e2e_start
                self.observability.metrics.rag_queries_total.labels(status="success").inc()

                metrics_summary = {
                    "prompt_tokens": self.observability.metrics.last_prompt_tokens,
                    "completion_tokens": self.observability.metrics.last_completion_tokens,
                    "total_tokens": self.observability.metrics.last_total_tokens,
                    "retrieval_latency_sec": round(retrieval_latency, 3),
                    "generation_latency_sec": round(generation_latency, 3),
                    "total_latency_sec": round(total_latency, 3),
                    "tokens_per_sec": self.observability.metrics.last_tokens_per_sec,
                }
                return {
                    "question": effective_question,
                    "retrieved_docs": retrieved_docs,
                    "augmented_prompt": augmented_prompt,
                    "answer": final_answer,
                    "metrics": metrics_summary,
                    "guardrails": {
                        "request_id": request_id,
                        "user_id": active_user.user_id,
                        "user_role": active_user.role,
                        "clearance_level": active_user.clearance_level,
                        "citations": citations,
                        "stages": guardrail_reports,
                    },
                }
            except GuardrailViolationError as exc:
                self.observability.metrics.rag_queries_total.labels(status="blocked").inc()
                logger.warning("RAG query blocked by guardrail: %s", exc)
                raise
            except Exception:
                if self.guardrails is not None:
                    self.guardrails.monitor.circuit_breaker.record_failure()
                self.observability.metrics.rag_queries_total.labels(status="error").inc()
                logger.exception("RAG query failed for question='%s'", question)
                raise
