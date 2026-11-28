from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ObservabilityConfig:
    """Centralized configuration for the Observability stack (Langfuse, OpenTelemetry, Prometheus, Loki)."""

    service_name: str = field(default_factory=lambda: os.getenv("OTEL_SERVICE_NAME", os.getenv("ProjectName", "rag-service")).strip())
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development").strip())

    # 1. Langfuse (LLM Monitoring & Tracing)
    langfuse_enabled: bool = field(
        default_factory=lambda: os.getenv("LANGFUSE_ENABLED", "true").lower() == "true"
        and bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    )
    langfuse_public_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", "").strip())
    langfuse_secret_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", "").strip())
    langfuse_host: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")).strip()
    )

    # 2. OpenTelemetry (Distributed Tracing & Instrumentation)
    otel_enabled: bool = field(default_factory=lambda: os.getenv("OTEL_ENABLED", "true").lower() == "true")
    otel_exporter_endpoint: str = field(
        default_factory=lambda: os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    )
    otel_exporter_headers: str = field(
        default_factory=lambda: os.getenv("OTEL_EXPORTER_OTLP_HEADERS","").strip()
    )
    otel_console_export: bool = field(
        default_factory=lambda: os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() == "true"
    )

    # 3. Prometheus (Metrics)
    prometheus_enabled: bool = field(
        default_factory=lambda: os.getenv("PROMETHEUS_ENABLED", "true").lower() == "true"
    )
    prometheus_port: int = field(
        default_factory=lambda: int(os.getenv("PROMETHEUS_PORT", "8000"))
    )

    # 4. Grafana Loki (Centralized Structured Logging)
    loki_enabled: bool = field(
        default_factory=lambda: os.getenv("LOKI_ENABLED", "true").lower() == "true"
        and bool(os.getenv("LOKI_URL", "").strip())
    )
    loki_url: str = field(
        default_factory=lambda: os.getenv("LOKI_URL", "http://localhost:3100/loki/api/v1/push").strip()
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper().strip())
