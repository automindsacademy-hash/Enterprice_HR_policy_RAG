from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from guardrail.models import UserContext


class UserContextPayload(BaseModel):
    """Serializable user identity & RBAC/DLAC attributes for API callers."""

    user_id: str = "emp-001"
    username: str = "default.employee"
    email: str = "employee@company.com"
    role: str = "employee"
    department: str = "general"
    clearance_level: str = "internal"
    groups: list[str] = Field(default_factory=lambda: ["all-employees"])
    is_authenticated: bool = True
    mfa_verified: bool = True

    def to_user_context(self) -> UserContext:
        return UserContext(
            user_id=self.user_id,
            username=self.username,
            email=self.email,
            role=self.role,
            department=self.department,
            clearance_level=self.clearance_level,
            groups=list(self.groups),
            is_authenticated=self.is_authenticated,
            mfa_verified=self.mfa_verified,
        )


class RAGQueryRequest(BaseModel):
    """Request payload for executing a RAG query."""

    question: str = Field(..., min_length=1, description="User question to answer from the knowledge base.")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of top matching chunks to retrieve.")
    user: UserContextPayload | None = Field(
        default=None,
        description="Optional user context for RBAC and document-level access control.",
    )


class RetrievedDocPayload(BaseModel):
    """Serialized retrieved document chunk."""

    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGQueryResponse(BaseModel):
    """Response payload returned by the RAG Query API."""

    question: str
    answer: str
    retrieved_docs: list[RetrievedDocPayload] = Field(default_factory=list)
    augmented_prompt: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    guardrails: dict[str, Any] = Field(default_factory=dict)


class IngestionRunRequest(BaseModel):
    """Request payload for triggering the SharePoint ingestion pipeline."""

    library_name: str | None = Field(default=None, description="Optional SharePoint document library name.")
    background: bool = Field(
        default=False,
        description="If true, schedule the ingestion in the background and return immediately.",
    )
    user: UserContextPayload | None = Field(
        default=None,
        description="Optional acting user context (defaults to admin for ingestion).",
    )


class IngestedFileSummary(BaseModel):
    """Per-file summary produced by an ingestion run."""

    file_name: str
    size_bytes: int
    cleaned_chars: int
    chunks_count: int


class IngestionRunResponse(BaseModel):
    """Result or acknowledgement of a SharePoint ingestion run."""

    status: str
    started_at: str
    finished_at: str | None = None
    raw_objects_count: int = 0
    knowledge_objects_count: int = 0
    knowledge_chunks_count: int = 0
    files: list[IngestedFileSummary] = Field(default_factory=list)
    message: str = ""


class IngestionStatusResponse(BaseModel):
    """Current state of the ingestion runner and daily scheduler."""

    is_running: bool
    scheduler_enabled: bool
    schedule_interval_hours: float
    next_scheduled_run_at: str | None = None
    last_run: IngestionRunResponse | None = None
