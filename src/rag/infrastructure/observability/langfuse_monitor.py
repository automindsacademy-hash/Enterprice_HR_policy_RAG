from __future__ import annotations

import logging
import os
from typing import Any

from rag.infrastructure.observability.config import ObservabilityConfig

logger = logging.getLogger(__name__)


class LangfuseMonitor:
    """Reusable Langfuse component for LLM observability, prompt/generation tracing, and LangChain callback integration."""

    _instance: "LangfuseMonitor | None" = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "LangfuseMonitor":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.config = config or ObservabilityConfig()
        self._client: Any | None = None
        self._initialized = True
        self._init_client()

    def _init_client(self) -> None:
        if not self.config.langfuse_enabled:
            logger.info(
                "Langfuse LLM monitoring is disabled (set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env to enable)."
            )
            return

        # Ensure environment variables expected by Langfuse SDK v3+ are set
        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", self.config.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", self.config.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_HOST", self.config.langfuse_host)

        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=self.config.langfuse_public_key,
                secret_key=self.config.langfuse_secret_key,
                host=self.config.langfuse_host,
            )
            logger.info("Langfuse LLM monitor initialized (host=%s)", self.config.langfuse_host)
        except Exception as exc:
            logger.warning("Failed to initialize Langfuse client: %s", exc)
            self._client = None

    @property
    def is_enabled(self) -> bool:
        return self.config.langfuse_enabled and self._client is not None

    def get_langchain_callback(
        self,
        trace_name: str = "rag_query",
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Any | None:
        """Create a LangChain CallbackHandler for automatic LLM token, cost, latency, and prompt tracing in Langfuse."""
        if not self.is_enabled:
            return None

        try:
            from langfuse.langchain import CallbackHandler  # type: ignore

            return CallbackHandler()
        except ImportError:
            try:
                from langfuse.callback import CallbackHandler as LegacyCallbackHandler  # type: ignore

                return LegacyCallbackHandler(
                    public_key=self.config.langfuse_public_key,
                    secret_key=self.config.langfuse_secret_key,
                    host=self.config.langfuse_host,
                    trace_name=trace_name,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=metadata,
                    tags=tags,
                )
            except Exception as exc:
                logger.warning("Unable to create Langfuse CallbackHandler: %s", exc)
                return None
        except Exception as exc:
            logger.warning("Failed to initialize Langfuse CallbackHandler: %s", exc)
            return None

    def build_runnable_config(
        self,
        run_name: str = "rag_lcel_generation",
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a LangChain RunnableConfig dictionary containing the Langfuse CallbackHandler and trace metadata."""
        handler = self.get_langchain_callback(
            trace_name=run_name,
            user_id=user_id,
            session_id=session_id,
            metadata=metadata,
            tags=tags,
        )
        merged_meta = {
            "service": self.config.service_name,
            "environment": self.config.environment,
            **(metadata or {}),
        }
        if user_id:
            merged_meta["langfuse_user_id"] = user_id
        if session_id:
            merged_meta["langfuse_session_id"] = session_id
        if tags:
            merged_meta["langfuse_tags"] = tags

        config: dict[str, Any] = {
            "run_name": run_name,
            "metadata": merged_meta,
        }
        if handler is not None:
            config["callbacks"] = [handler]
        return config

    def flush(self) -> None:
        """Flush any buffered Langfuse events."""
        if self._client is not None and hasattr(self._client, "flush"):
            try:
                self._client.flush()
            except Exception as exc:
                logger.debug("Langfuse flush error: %s", exc)
