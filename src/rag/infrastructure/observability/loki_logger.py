from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace

from rag.infrastructure.observability.config import ObservabilityConfig


class OpenTelemetryLogFormatter(logging.Formatter):
    """Structured JSON / readable log formatter that injects OpenTelemetry trace_id and span_id for Grafana Loki correlation."""

    def __init__(self, service_name: str, environment: str, json_format: bool = False) -> None:
        super().__init__()
        self.service_name = service_name
        self.environment = environment
        self.json_format = json_format

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None

        trace_id = f"{span_ctx.trace_id:032x}" if (span_ctx and span_ctx.is_valid) else "0" * 32
        span_id = f"{span_ctx.span_id:016x}" if (span_ctx and span_ctx.is_valid) else "0" * 16

        setattr(record, "trace_id", trace_id)
        setattr(record, "span_id", span_id)
        setattr(record, "service_name", self.service_name)
        setattr(record, "environment", self.environment)

        if self.json_format:
            payload: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
                "service": self.service_name,
                "environment": self.environment,
                "trace_id": trace_id,
                "span_id": span_id,
            }
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload)

        timestamp = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        base_msg = (
            f"{timestamp} | {record.levelname:<8} | {self.service_name} | "
            f"trace_id={trace_id} span_id={span_id} | {record.name} - {record.getMessage()}"
        )
        if record.exc_info:
            base_msg += f"\n{self.formatException(record.exc_info)}"
        return base_msg


class LokiLoggerManager:
    """Reusable class component for configuring Python logging with Grafana Loki and OpenTelemetry trace correlation."""

    _instance: "LokiLoggerManager | None" = None
    _configured: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> "LokiLoggerManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.config = config or ObservabilityConfig()
        self._initialized = True

    def setup_logging(self) -> logging.Logger:
        """Configure root logger with Console handler and optional Grafana Loki push handler."""
        root_logger = logging.getLogger()
        if self._configured:
            return root_logger

        level = getattr(logging, self.config.log_level, logging.INFO)
        root_logger.setLevel(level)

        # Clear existing duplicate handlers
        root_logger.handlers.clear()

        # 1. Console Handler with OpenTelemetry trace_id & span_id correlation
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(
            OpenTelemetryLogFormatter(
                service_name=self.config.service_name,
                environment=self.config.environment,
                json_format=False,
            )
        )
        root_logger.addHandler(console_handler)

        # 2. Grafana Loki Handler (when LOKI_URL is configured and reachable)
        if self.config.loki_enabled and self.config.loki_url:
            try:
                import logging_loki  # type: ignore

                loki_handler = logging_loki.LokiHandler(
                    url=self.config.loki_url,
                    tags={
                        "application": self.config.service_name,
                        "environment": self.config.environment,
                    },
                    version="1",
                )
                # Suppress noisy stderr tracebacks if Loki container is temporarily offline
                loki_handler.handleError = lambda record: None  # type: ignore[method-assign]
                loki_handler.setLevel(level)
                loki_handler.setFormatter(
                    OpenTelemetryLogFormatter(
                        service_name=self.config.service_name,
                        environment=self.config.environment,
                        json_format=True,
                    )
                )
                root_logger.addHandler(loki_handler)
                root_logger.info("Grafana Loki logging handler initialized (url=%s)", self.config.loki_url)
            except Exception as exc:
                root_logger.warning("Failed to attach Grafana Loki handler: %s", exc)

        self._configured = True
        return root_logger
