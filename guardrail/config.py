from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GuardrailConfig:
    """Centralized configuration for all NVIDIA NeMo Guardrails & RAG security layers."""

    enabled: bool = field(
        default_factory=lambda: os.getenv("GUARDRAILS_ENABLED", "true").lower() == "true"
    )
    nemo_config_path: str = field(
        default_factory=lambda: os.getenv(
            "NEMO_GUARDRAILS_CONFIG_PATH",
            str(Path(__file__).resolve().parent / "nemo_config"),
        )
    )
    use_nemo_llm_rails: bool = field(
        default_factory=lambda: os.getenv("NEMO_USE_LLM_RAILS", "true").lower() == "true"
    )

    # 1. User Input Guardrails
    max_input_chars: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_MAX_INPUT_CHARS", "2000"))
    )
    min_input_chars: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_MIN_INPUT_CHARS", "2"))
    )
    block_prompt_injection: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_BLOCK_PROMPT_INJECTION", "true").lower() == "true"
    )
    redact_input_pii: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_REDACT_INPUT_PII", "true").lower() == "true"
    )
    block_toxic_input: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_BLOCK_TOXIC_INPUT", "true").lower() == "true"
    )
    enforce_domain_scope: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_ENFORCE_DOMAIN_SCOPE", "false").lower() == "true"
    )

    # 2. Authentication & Authorization (RBAC + Document-Level Access Control)
    require_authentication: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_REQUIRE_AUTH", "true").lower() == "true"
    )
    enforce_rbac: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_ENFORCE_RBAC", "true").lower() == "true"
    )
    enforce_document_acl: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_ENFORCE_DOC_ACL", "true").lower() == "true"
    )

    # 3. Document Injection Guardrails
    scan_ingestion_documents: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_SCAN_INGESTION_DOCS", "true").lower() == "true"
    )
    drop_injected_chunks: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_DROP_INJECTED_CHUNKS", "true").lower() == "true"
    )

    # 4. Retrieval Guardrails
    min_similarity_score: float = field(
        default_factory=lambda: float(os.getenv("GUARDRAIL_MIN_SIMILARITY_SCORE", "0.05"))
    )
    max_retrieved_chunks: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_MAX_RETRIEVED_CHUNKS", "8"))
    )
    deduplicate_chunks: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_DEDUPLICATE_CHUNKS", "true").lower() == "true"
    )

    # 5. Context & Prompt Guardrails
    max_context_chars: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_MAX_CONTEXT_CHARS", "16000"))
    )
    redact_context_pii: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_REDACT_CONTEXT_PII", "true").lower() == "true"
    )
    wrap_context_with_delimiters: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_WRAP_CONTEXT", "true").lower() == "true"
    )

    # 6. LLM Output Guardrails
    redact_output_pii: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_REDACT_OUTPUT_PII", "true").lower() == "true"
    )
    block_output_toxicity: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_BLOCK_OUTPUT_TOXICITY", "true").lower() == "true"
    )
    check_groundedness: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_CHECK_GROUNDEDNESS", "true").lower() == "true"
    )
    min_groundedness_score: float = field(
        default_factory=lambda: float(os.getenv("GUARDRAIL_MIN_GROUNDEDNESS_SCORE", "0.10"))
    )

    # 7. Response & Action Guardrails
    enforce_citations: bool = field(
        default_factory=lambda: os.getenv("GUARDRAIL_ENFORCE_CITATIONS", "true").lower() == "true"
    )

    # 8. Monitoring & Execution Guardrails
    circuit_breaker_failure_threshold: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_CIRCUIT_BREAKER_THRESHOLD", "5"))
    )
    circuit_breaker_reset_seconds: int = field(
        default_factory=lambda: int(os.getenv("GUARDRAIL_CIRCUIT_BREAKER_RESET_SEC", "60"))
    )
    execution_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("GUARDRAIL_EXECUTION_TIMEOUT_SEC", "30.0"))
    )
