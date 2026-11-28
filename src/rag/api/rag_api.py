from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from guardrail.models import GuardrailViolationError, UserContext
from rag.api.schemas import RAGQueryRequest, RAGQueryResponse, RetrievedDocPayload
from rag.container import Container
from rag.env import load_environment

load_environment()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_prom = os.getenv("START_PROMETHEUS_SERVER", "true").lower() == "true"
    Container.get_observability_manager(start_prometheus_server=start_prom)
    Container.get_guardrail_manager()
    logger.info("RAG Query FastAPI started.")
    try:
        yield
    finally:
        logger.info("RAG Query FastAPI shut down.")


app = FastAPI(
    title="SharePoint RAG Query API",
    description="FastAPI service for executing guardrailed Retrieval-Augmented Generation queries.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    guardrails = Container.get_guardrail_manager()
    observability = Container.get_observability_manager(start_prometheus_server=False)
    return {
        "status": "ok",
        "service": "rag-api",
        "nemo_enabled": guardrails.nemo_enabled,
        "prometheus_port": observability.config.prometheus_port,
        "otel_enabled": observability.config.otel_enabled,
        "langfuse_enabled": observability.langfuse.is_enabled,
    }


def _execute_rag_query(request: RAGQueryRequest) -> RAGQueryResponse:
    acting_user = request.user.to_user_context() if request.user else UserContext.default_employee()
    vector_service = Container.get_langchain_vector_service()
    result = vector_service.ask(
        question=request.question.strip(),
        top_k=request.top_k,
        user=acting_user,
    )
    docs = [
        RetrievedDocPayload(
            page_content=doc.page_content,
            metadata=dict(doc.metadata or {}),
        )
        for doc in result.get("retrieved_docs", [])
    ]
    return RAGQueryResponse(
        question=result.get("question", request.question.strip()),
        answer=result.get("answer", ""),
        retrieved_docs=docs,
        augmented_prompt=result.get("augmented_prompt", ""),
        metrics=result.get("metrics", {}),
        guardrails=result.get("guardrails", {}),
    )


@app.post("/query", response_model=RAGQueryResponse)
@app.post("/api/v1/rag/query", response_model=RAGQueryResponse)
def query_rag(request: RAGQueryRequest) -> RAGQueryResponse:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    try:
        return _execute_rag_query(request)
    except GuardrailViolationError as exc:
        raise HTTPException(status_code=403, detail=f"Request blocked by guardrail: {exc}") from exc
    except Exception as exc:
        logger.exception("RAG query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc
