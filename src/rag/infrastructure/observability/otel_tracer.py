from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import Status, StatusCode

from rag.infrastructure.observability.config import ObservabilityConfig

logger = logging.getLogger(__name__)


class OpenTelemetryTracer:
    """Reusable OpenTelemetry instrumentation component for distributed tracing across Ingestion and RAG stages."""

    _instance: "OpenTelemetryTracer | None" = None
    _provider_initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> "OpenTelemetryTracer":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.config = config or ObservabilityConfig()
        self._tracer: trace.Tracer | None = None
        self._initialized = True
        self.initialize()

    def initialize(self) -> trace.Tracer:
        """Initialize the OpenTelemetry TracerProvider and OTLP / Console Span Exporters."""
        if not self._provider_initialized and self.config.otel_enabled:
            resource = Resource.create(
                {
                    "service.name": self.config.service_name,
                    "deployment.environment": self.config.environment,
                }
            )
            provider = TracerProvider(resource=resource)

            # Configure OTLP Exporter if endpoint is set (e.g., OpenTelemetry Collector / Grafana Tempo / Jaeger)
            if self.config.otel_exporter_endpoint:
                try:
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    # headers =  dict(item.split("=",1) for item in self.config.otel_exporter_headers.split(",") if "=" in item)
                    # trace_endpoint = (f"{self.config.otel_exporter_endpoint.rstrip('/')}/v1/traces")
                    # otlp_exporter = OTLPSpanExporter(endpoint= self.config.otel_exporter_endpoint,
                    #                                 )

                    otlp_exporter =  OTLPSpanExporter()
                    
                    provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
                    logger.info(
                        "OpenTelemetry OTLP exporter configured (endpoint=%s)",
                        self.config.otel_exporter_endpoint,
                    )
                except Exception as exc:
                    logger.warning("Failed to configure OTLP Span Exporter: %s", exc)

            # Optional Console exporter for local debugging
            if self.config.otel_console_export:
                provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

            trace.set_tracer_provider(provider)
            self._provider_initialized = True

        self._tracer = trace.get_tracer(self.config.service_name)
        return self._tracer

    @property
    def tracer(self) -> trace.Tracer:
        if self._tracer is None:
            return self.initialize()
        return self._tracer

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        """Context manager that creates an OpenTelemetry span, attaches attributes, and records exceptions automatically."""
        if not self.config.otel_enabled:
            yield trace.INVALID_SPAN
            return

        with self.tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    if value is not None:
                        span.set_attribute(
                            key,
                            value if isinstance(value, (str, bool, int, float)) else str(value),
                        )
            try:
                yield span
                span.set_status(Status(StatusCode.OK))
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
