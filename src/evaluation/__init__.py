"""Evaluation package for Ingestion, Retrieval, and Generation."""

from __future__ import annotations

import sys
import types


def ensure_ragas_compat() -> None:
    """Register a compatibility shim for `langchain_community.chat_models.vertexai` removed in langchain-community 0.4+."""
    mod_name = "langchain_community.chat_models.vertexai"
    if mod_name not in sys.modules:
        vertex_mod = types.ModuleType(mod_name)

        class ChatVertexAI:  # pragma: no cover - used by ragas isinstance() checks
            pass

        vertex_mod.ChatVertexAI = ChatVertexAI  # type: ignore[attr-defined]
        sys.modules[mod_name] = vertex_mod


ensure_ragas_compat()

