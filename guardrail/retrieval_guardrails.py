from __future__ import annotations

import hashlib
import time
from typing import Any

from guardrail.auth_guardrails import AuthAndAccessGuardrail
from guardrail.config import GuardrailConfig
from guardrail.document_guardrails import DocumentInjectionGuardrail
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage, UserContext


class RetrievalGuardrail:
    """4. Retrieval Guardrails:
    - Enforces Document-Level Access Control (DLAC) on retrieved chunks
    - Scans retrieved chunks for indirect document injection
    - Filters out low-relevance chunks below `min_similarity_score`
    - Deduplicates identical chunks and caps to `max_retrieved_chunks`
    """

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        auth_guardrail: AuthAndAccessGuardrail | None = None,
        doc_guardrail: DocumentInjectionGuardrail | None = None,
    ) -> None:
        self.config = config or GuardrailConfig()
        self.auth_guardrail = auth_guardrail or AuthAndAccessGuardrail(self.config)
        self.doc_guardrail = doc_guardrail or DocumentInjectionGuardrail(self.config)

    def apply(
        self,
        docs: list[Any],
        user: UserContext,
    ) -> tuple[list[Any], list[GuardrailResult]]:
        """Run full retrieval guardrail pipeline and return (filtered_docs, stage_results)."""
        start = time.perf_counter()
        results: list[GuardrailResult] = []

        if not self.config.enabled:
            return docs, [
                GuardrailResult(
                    allowed=True,
                    action=GuardrailAction.ALLOW,
                    stage=GuardrailStage.RETRIEVAL,
                    reason="Guardrails disabled",
                )
            ]

        initial_count = len(docs)

        # Step A: Document-Level Access Control (DLAC)
        acl_docs, denied_records, acl_result = self.auth_guardrail.filter_authorized_documents(
            docs, user
        )
        results.append(acl_result)

        # Step B: Indirect Document Injection filtering
        safe_docs, doc_inj_result = self.doc_guardrail.filter_retrieved_chunks(acl_docs)
        results.append(doc_inj_result)

        # Step C: Minimum similarity score threshold & deduplication
        filtered_docs: list[Any] = []
        seen_hashes: set[str] = set()
        dropped_low_score = 0
        dropped_duplicates = 0

        for doc in safe_docs:
            meta = getattr(doc, "metadata", {}) or {}
            score = meta.get("similarity_score")
            if score is not None and float(score) < self.config.min_similarity_score:
                dropped_low_score += 1
                continue

            if self.config.deduplicate_chunks:
                content_hash = hashlib.sha256(
                    (getattr(doc, "page_content", "") or "").strip().encode("utf-8")
                ).hexdigest()
                if content_hash in seen_hashes:
                    dropped_duplicates += 1
                    continue
                seen_hashes.add(content_hash)

            filtered_docs.append(doc)
            if len(filtered_docs) >= self.config.max_retrieved_chunks:
                break

        violations: list[str] = []
        if dropped_low_score:
            violations.append(f"low_similarity_dropped:{dropped_low_score}")
        if dropped_duplicates:
            violations.append(f"duplicates_dropped:{dropped_duplicates}")
        if denied_records:
            violations.append(f"acl_denied:{len(denied_records)}")

        action = GuardrailAction.FILTER if (len(filtered_docs) < initial_count) else GuardrailAction.ALLOW
        retrieval_result = GuardrailResult(
            allowed=True,
            action=action,
            stage=GuardrailStage.RETRIEVAL,
            reason=(
                f"Retrieval guardrails retained {len(filtered_docs)}/{initial_count} chunk(s) "
                f"(ACL denied={len(denied_records)}, low_score={dropped_low_score}, dupes={dropped_duplicates})."
            ),
            violations=violations,
            metadata={
                "initial_count": initial_count,
                "retained_count": len(filtered_docs),
                "acl_denied_count": len(denied_records),
                "dropped_low_score": dropped_low_score,
                "dropped_duplicates": dropped_duplicates,
            },
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        results.append(retrieval_result)
        return filtered_docs, results
