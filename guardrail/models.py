from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


class GuardrailStage(str, Enum):
    """All 8 security & safety stages in the RAG Guardrail pipeline."""

    USER_INPUT = "user_input"
    AUTH_RBAC = "auth_rbac"
    DOCUMENT_INJECTION = "document_injection"
    RETRIEVAL = "retrieval"
    CONTEXT_PROMPT = "context_prompt"
    LLM_OUTPUT = "llm_output"
    RESPONSE_ACTION = "response_action"
    MONITORING_EXECUTION = "monitoring_execution"


class GuardrailAction(str, Enum):
    """Outcome action taken by a guardrail check."""

    ALLOW = "allow"
    BLOCK = "block"
    REDACT = "redact"
    FILTER = "filter"
    WARN = "warn"


@dataclass(slots=True)
class UserContext:
    """Authenticated user identity and authorization attributes for RBAC & Document-Level ACL."""

    user_id: str = "anonymous"
    username: str = "Anonymous User"
    email: str = ""
    role: str = "guest"  # admin | hr | finance | engineering | employee | guest
    department: str = "general"
    clearance_level: str = "public"  # public | internal | confidential | restricted
    groups: list[str] = field(default_factory=list)
    is_authenticated: bool = False
    mfa_verified: bool = False

    @classmethod
    def default_employee(cls) -> "UserContext":
        return cls(
            user_id="emp-001",
            username="default.employee",
            email="employee@company.com",
            role="employee",
            department="general",
            clearance_level="internal",
            groups=["all-employees"],
            is_authenticated=True,
            mfa_verified=True,
        )

    @classmethod
    def admin_user(cls) -> "UserContext":
        return cls(
            user_id="adm-001",
            username="admin.user",
            email="admin@company.com",
            role="admin",
            department="security",
            clearance_level="restricted",
            groups=["admins", "all-employees"],
            is_authenticated=True,
            mfa_verified=True,
        )


@dataclass(slots=True)
class GuardrailResult:
    """Structured outcome returned by every guardrail stage."""

    allowed: bool
    action: GuardrailAction
    stage: GuardrailStage
    reason: str = "Passed"
    violations: list[str] = field(default_factory=list)
    sanitized_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "action": self.action.value,
            "stage": self.stage.value,
            "reason": self.reason,
            "violations": list(self.violations),
            "latency_ms": round(self.latency_ms, 3),
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class GuardrailAuditEvent:
    """Immutable audit record emitted to Loki, OpenTelemetry, and Prometheus."""

    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    request_id: str = ""
    user_id: str = "anonymous"
    user_role: str = "guest"
    stage: GuardrailStage = GuardrailStage.USER_INPUT
    action: GuardrailAction = GuardrailAction.ALLOW
    allowed: bool = True
    reason: str = ""
    violations: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "request_id": self.request_id,
            "user_id": self.user_id,
            "user_role": self.user_role,
            "stage": self.stage.value,
            "action": self.action.value,
            "allowed": self.allowed,
            "reason": self.reason,
            "violations": list(self.violations),
            "latency_ms": round(self.latency_ms, 3),
            "details": dict(self.details),
        }


class GuardrailViolationError(PermissionError):
    """Raised when a strict guardrail policy blocks an operation or request."""

    def __init__(self, result: GuardrailResult) -> None:
        self.result = result
        super().__init__(f"[{result.stage.value}:{result.action.value}] {result.reason}")
