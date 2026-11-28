from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace

from rag.infrastructure.observability.config import ObservabilityConfig
from rag.infrastructure.observability.langfuse_monitor import LangfuseMonitor
from rag.infrastructure.observability.loki_logger import LokiLoggerManager
from rag.infrastructure.observability.otel_tracer import OpenTelemetryTracer
from rag.infrastructure.observability.prometheus_metrics import PrometheusMetricsManager

logger = logging.getLogger(__name__)


class ObservabilityManager:
    """Unified, reusable Observability Facade coordinating Langfuse, OpenTelemetry, Prometheus, and Grafana Loki."""

    _instance: "ObservabilityManager | None" = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "ObservabilityManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.config = config or ObservabilityConfig()
        self.loki_logger = LokiLoggerManager(self.config)
        self.otel = OpenTelemetryTracer(self.config)
        self.metrics = PrometheusMetricsManager(self.config)
        self.langfuse = LangfuseMonitor(self.config)
        self._initialized = True

    def initialize(self, start_prometheus_server: bool = True) -> "ObservabilityManager":
        """Bootstrap logging (Loki), OpenTelemetry tracing, Prometheus `/metrics` server, and Langfuse LLM monitoring."""
        self.loki_logger.setup_logging()
        self.otel.initialize()
        if start_prometheus_server:
            self.metrics.start_metrics_server()
        logger.info(
            "Observability stack initialized (service=%s, env=%s, langfuse=%s, otel=%s, prometheus_port=%d, loki=%s)",
            self.config.service_name,
            self.config.environment,
            self.langfuse.is_enabled,
            self.config.otel_enabled,
            self.config.prometheus_port,
            self.config.loki_enabled,
        )
        return self

    @contextmanager
    def observe_ingestion_stage(
        self,
        stage: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        """Combined OpenTelemetry span + Prometheus duration & active gauge tracking for an Ingestion stage."""
        with self.metrics.track_ingestion_stage(stage):
            with self.otel.start_span(f"ingestion.{stage}", attributes=attributes) as span:
                yield span

    @contextmanager
    def observe_rag_stage(
        self,
        stage: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        """Combined OpenTelemetry span + Prometheus duration & active gauge tracking for a RAG stage."""
        with self.metrics.track_rag_stage(stage):
            with self.otel.start_span(f"rag.{stage}", attributes=attributes) as span:
                yield span

    def get_langchain_config(
        self,
        run_name: str = "rag_lcel_generation",
        question: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Return a LangChain RunnableConfig pre-wired with Langfuse callback and OpenTelemetry trace context."""
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = f"{span_ctx.trace_id:032x}" if (span_ctx and span_ctx.is_valid) else None

        metadata: dict[str, Any] = {}
        if question:
            metadata["question"] = question
        if top_k is not None:
            metadata["top_k"] = top_k
        if trace_id:
            metadata["otel_trace_id"] = trace_id

        return self.langfuse.build_runnable_config(
            run_name=run_name,
            metadata=metadata,
            tags=["rag", "sharepoint", self.config.environment],
        )

    def flush(self) -> None:
        """Flush buffered telemetry and Langfuse traces."""
        self.langfuse.flush()
