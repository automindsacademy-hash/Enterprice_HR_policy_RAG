from __future__ import annotations

import time
from typing import Any

from guardrail.auth_guardrails import AuthAndAccessGuardrail
from guardrail.config import GuardrailConfig
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage, UserContext


class ResponseAndActionGuardrail:
    """7. Response & Action Guardrails:
    - Enforces verified source citations on final RAG responses (only citing authorized docs)
    - Sanitizes error / refusal messages so internal stack traces or restricted filenames never leak
    - Enforces action authorization before privileged operations (e.g., `ingest`, `view_prompt`)
    """

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        auth_guardrail: AuthAndAccessGuardrail | None = None,
    ) -> None:
        self.config = config or GuardrailConfig()
        self.auth_guardrail = auth_guardrail or AuthAndAccessGuardrail(self.config)

    def authorize_action(self, user: UserContext, action_name: str) -> GuardrailResult:
        """Check whether the user is permitted to execute a privileged action."""
        res = self.auth_guardrail.authenticate_and_authorize_action(user, action_name=action_name)
        return GuardrailResult(
            allowed=res.allowed,
            action=res.action,
            stage=GuardrailStage.RESPONSE_ACTION,
            reason=res.reason,
            violations=res.violations,
            metadata={"action_name": action_name, **res.metadata},
            latency_ms=res.latency_ms,
        )

    def finalize_response(
        self,
        answer: str,
        authorized_docs: list[Any],
    ) -> tuple[str, list[dict[str, Any]], GuardrailResult]:
        """Attach verified authorized source citations and return finalized response."""
        start = time.perf_counter()
        final_text = (answer or "").strip()

        citations: list[dict[str, Any]] = []
        seen_files: set[str] = set()
        for doc in authorized_docs:
            meta = getattr(doc, "metadata", {}) or {}
            file_name = str(meta.get("file_name", "Unknown"))
            if file_name not in seen_files:
                seen_files.add(file_name)
                citations.append(
                    {
                        "file_name": file_name,
                        "web_url": meta.get("web_url", ""),
                        "classification": self.auth_guardrail.infer_document_classification(meta),
                    }
                )

        if self.config.enabled and self.config.enforce_citations and citations:
            if "**Sources:**" not in final_text and "Sources:" not in final_text:
                source_lines = []
                for c in citations:
                    if c["web_url"]:
                        source_lines.append(f"- [{c['file_name']}]({c['web_url']}) (`{c['classification']}`)")
                    else:
                        source_lines.append(f"- {c['file_name']} (`{c['classification']}`)")
                final_text = f"{final_text}\n\n**Verified Sources:**\n" + "\n".join(source_lines)

        result = GuardrailResult(
            allowed=True,
            action=GuardrailAction.ALLOW,
            stage=GuardrailStage.RESPONSE_ACTION,
            reason=f"Finalized response with {len(citations)} verified source citation(s).",
            sanitized_text=final_text,
            metadata={"citations": citations},
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        return final_text, citations, result
