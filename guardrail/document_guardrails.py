from __future__ import annotations

import re
import time
from typing import Any

from guardrail.config import GuardrailConfig
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage
from guardrail.patterns import DOCUMENT_INJECTION_PATTERNS


class DocumentInjectionGuardrail:
    """3. Document Injection Guardrails:
    Scans ingested documents AND retrieved chunks for indirect prompt injection,
    hidden HTML/script directives, role-hijacking, and markdown exfiltration links.
    """

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()

    @staticmethod
    def scan_text(text: str) -> list[str]:
        """Return list of matched indirect injection pattern names."""
        if not text:
            return []
        return [name for name, pat in DOCUMENT_INJECTION_PATTERNS if pat.search(text)]

    @staticmethod
    def sanitize_text(text: str) -> str:
        """Strip dangerous hidden comments, script tags, and system-tag spoofing."""
        cleaned = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
        cleaned = re.sub(r"<\s*script\b[^>]*>.*?</\s*script\s*>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"(<\s*/?\s*system\s*>|\[SYSTEM\]|\[INST\]|<<\s*SYS\s*>>)", "[SANITIZED_TAG]", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def scan_for_ingestion(self, text: str, metadata: dict[str, Any] | None = None) -> GuardrailResult:
        """Scan a parsed document during Stage 2/3 of SharePointIngestionPipeline."""
        start = time.perf_counter()
        if not self.config.enabled or not self.config.scan_ingestion_documents:
            return GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.DOCUMENT_INJECTION,
                reason="Ingestion document scanning disabled",
                sanitized_text=text,
            )

        findings = self.scan_text(text)
        file_name = (metadata or {}).get("file_name", "unknown")

        if not findings:
            return GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.DOCUMENT_INJECTION,
                reason=f"Document '{file_name}' passed injection scan.",
                sanitized_text=text,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        sanitized = self.sanitize_text(text)
        return GuardrailResult(
            allowed=not self.config.drop_injected_chunks,
            action=GuardrailAction.BLOCK if self.config.drop_injected_chunks else GuardrailAction.REDACT,
            stage=GuardrailStage.DOCUMENT_INJECTION,
            reason=f"Indirect prompt injection detected in '{file_name}': {', '.join(findings)}",
            violations=findings,
            sanitized_text=sanitized,
            metadata={"file_name": file_name, "findings": findings},
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def filter_retrieved_chunks(self, docs: list[Any]) -> tuple[list[Any], GuardrailResult]:
        """Scan retrieved chunks at query time and drop or sanitize injected chunks."""
        start = time.perf_counter()
        if not self.config.enabled:
            return docs, GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.DOCUMENT_INJECTION,
                reason="Guardrails disabled",
            )

        safe_docs: list[Any] = []
        flagged_chunks: list[dict[str, Any]] = []

        for doc in docs:
            content = getattr(doc, "page_content", "") or ""
            meta = getattr(doc, "metadata", {}) or {}
            findings = self.scan_text(content)
            if findings:
                flagged_chunks.append(
                    {
                        "file_name": meta.get("file_name", "unknown"),
                        "chunk_index": meta.get("chunk_index", 0),
                        "findings": findings,
                    }
                )
                if not self.config.drop_injected_chunks:
                    doc.page_content = self.sanitize_text(content)
                    safe_docs.append(doc)
            else:
                safe_docs.append(doc)

        action = GuardrailAction.FILTER if flagged_chunks else GuardrailAction.ALLOW
        result = GuardrailResult(
            allowed=True,
            action=action,
            stage=GuardrailStage.DOCUMENT_INJECTION,
            reason=(
                f"Detected indirect injection in {len(flagged_chunks)} chunk(s); {len(safe_docs)} safe chunk(s) retained."
                if flagged_chunks
                else f"All {len(safe_docs)} retrieved chunk(s) clean of document injection."
            ),
            violations=[f"doc_injection:{c['file_name']}" for c in flagged_chunks],
            metadata={"flagged_chunks": flagged_chunks, "safe_count": len(safe_docs)},
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        return safe_docs, result
