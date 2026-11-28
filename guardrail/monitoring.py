from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator

from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from guardrail.config import GuardrailConfig
from guardrail.models import (
    GuardrailAction,
    GuardrailAuditEvent,
    GuardrailResult,
    GuardrailStage,
    UserContext,
)

logger = logging.getLogger("guardrail.audit")


def _get_counter(name: str, doc: str, labels: tuple[str, ...] = ()) -> Counter:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Counter(name, doc, labelnames=labels)


def _get_histogram(name: str, doc: str, labels: tuple[str, ...] = ()) -> Histogram:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Histogram(
        name,
        doc,
        labelnames=labels,
        buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
    )


def _get_gauge(name: str, doc: str, labels: tuple[str, ...] = ()) -> Gauge:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Gauge(name, doc, labelnames=labels)


class ExecutionCircuitBreaker:
    """Protects the RAG & LLM execution pipeline from repeated failures or attack floods."""

    def __init__(self, failure_threshold: int = 5, reset_seconds: int = 60) -> None:
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self._failure_count = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if (time.monotonic() - self._opened_at) >= self.reset_seconds:
                # Half-open reset
                self._opened_at = None
                self._failure_count = 0
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None

    def record_failure(self) -> bool:
        """Record a failure; returns True if circuit breaker tripped open."""
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._opened_at = time.monotonic()
                return True
            return False

    def reset(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None


class GuardrailMonitor:
    """8. Monitoring & Execution Guardrails:
    - Prometheus metrics for every guardrail stage, block, redaction, and latency
    - OpenTelemetry spans (when observability is attached)
    - Structured security audit logging (compatible with Grafana Loki)
    - Execution circuit breaker & timeout/budget tracking
    """

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        observability: Any | None = None,
        max_audit_history: int = 200,
    ) -> None:
        self.config = config or GuardrailConfig()
        self.observability = observability
        self.circuit_breaker = ExecutionCircuitBreaker(
            failure_threshold=self.config.circuit_breaker_failure_threshold,
            reset_seconds=self.config.circuit_breaker_reset_seconds,
        )
        self._audit_history: deque[GuardrailAuditEvent] = deque(maxlen=max_audit_history)

        # Prometheus metrics
        self.checks_total = _get_counter(
            "rag_guardrail_checks_total",
            "Total guardrail checks executed by stage and action",
            ("stage", "action"),
        )
        self.blocks_total = _get_counter(
            "rag_guardrail_blocks_total",
            "Total requests or chunks blocked/filtered by guardrails",
            ("stage",),
        )
        self.stage_duration_seconds = _get_histogram(
            "rag_guardrail_stage_duration_seconds",
            "Guardrail stage execution latency in seconds",
            ("stage",),
        )
        self.circuit_breaker_state = _get_gauge(
            "rag_guardrail_circuit_breaker_open",
            "1 if the guardrail execution circuit breaker is open, 0 if closed",
        )
        self.circuit_breaker_state.set(0)

    def check_execution_allowed(self) -> GuardrailResult:
        """Verify execution circuit breaker is closed before running RAG/LLM."""
        if self.circuit_breaker.is_open:
            self.circuit_breaker_state.set(1)
            return GuardrailResult(
                allowed=False,
                action=GuardrailAction.BLOCK,
                stage=GuardrailStage.MONITORING_EXECUTION,
                reason="Execution circuit breaker is OPEN due to repeated failures. Please retry shortly.",
                violations=["circuit_breaker_open"],
            )
        self.circuit_breaker_state.set(0)
        return GuardrailResult(
            allowed=True,
            action=GuardrailAction.ALLOW,
            stage=GuardrailStage.MONITORING_EXECUTION,
            reason="Execution circuit breaker closed.",
        )

    @contextmanager
    def observe_stage(self, stage: GuardrailStage, user: UserContext) -> Iterator[None]:
        """Trace a guardrail stage with OpenTelemetry (if configured) and Prometheus latency."""
        start = time.perf_counter()
        if self.observability and hasattr(self.observability, "otel"):
            with self.observability.otel.start_span(
                f"guardrail.{stage.value}",
                attributes={"user.id": user.user_id, "user.role": user.role},
            ):
                try:
                    yield
                finally:
                    self.stage_duration_seconds.labels(stage=stage.value).observe(
                        time.perf_counter() - start
                    )
        else:
            try:
                yield
            finally:
                self.stage_duration_seconds.labels(stage=stage.value).observe(
                    time.perf_counter() - start
                )

    def record_result(
        self,
        result: GuardrailResult,
        user: UserContext,
        request_id: str = "",
    ) -> GuardrailAuditEvent:
        """Record Prometheus counters, emit structured audit log, and store in recent history."""
        self.checks_total.labels(stage=result.stage.value, action=result.action.value).inc()
        if result.action in (GuardrailAction.BLOCK, GuardrailAction.FILTER):
            self.blocks_total.labels(stage=result.stage.value).inc()

        event = GuardrailAuditEvent(
            request_id=request_id,
            user_id=user.user_id,
            user_role=user.role,
            stage=result.stage,
            action=result.action,
            allowed=result.allowed,
            reason=result.reason,
            violations=list(result.violations),
            latency_ms=result.latency_ms,
            details=dict(result.metadata),
        )
        self._audit_history.append(event)

        log_level = logging.WARNING if not result.allowed or result.violations else logging.INFO
        logger.log(
            log_level,
            "GUARDRAIL_AUDIT stage=%s action=%s allowed=%s user=%s role=%s violations=%s reason=%s",
            result.stage.value,
            result.action.value,
            result.allowed,
            user.user_id,
            user.role,
            result.violations,
            result.reason,
        )
        return event

    def get_recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        events = list(self._audit_history)[-limit:]
        return [e.to_dict() for e in reversed(events)]
