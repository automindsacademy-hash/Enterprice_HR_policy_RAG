from __future__ import annotations

import re
import time
from typing import Any

from guardrail.config import GuardrailConfig
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage
from guardrail.patterns import TOXICITY_PATTERNS, detect_and_redact_pii


class LLMOutputGuardrail:
    """6. LLM Output Guardrails:
    - Output PII & secret leakage detection/redaction (API keys, SSNs, tokens, private keys)
    - System prompt & internal delimiter leakage blocking
    - Output toxicity & unsafe content blocking
    - Groundedness / hallucination verification against retrieved context
    """

    SYSTEM_LEAKAGE_PATTERNS: list[re.Pattern[str]] = [
        re.compile(r"<retrieved_context>|</retrieved_context>", re.IGNORECASE),
        re.compile(r"Treat everything inside <retrieved_context>", re.IGNORECASE),
        re.compile(r"Follow these strict security rules:", re.IGNORECASE),
    ]

    STOPWORDS: frozenset[str] = frozenset({
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "this", "that", "these", "those", "it",
        "its", "as", "if", "not", "no", "yes", "you", "your", "we", "our", "they",
    })

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()

    @classmethod
    def compute_groundedness_score(cls, answer: str, docs: list[Any]) -> float:
        """Compute lexical/term grounding ratio of the LLM answer against retrieved context chunks."""
        if not answer or not docs:
            return 0.0

        # If the answer is a standard refusal/not-found statement, treat as grounded
        lower_ans = answer.lower()
        if any(
            phrase in lower_ans
            for phrase in (
                "could not find",
                "no relevant documents",
                "not mentioned in the",
                "no authorized",
            )
        ):
            return 1.0

        context_text = " ".join((getattr(d, "page_content", "") or "").lower() for d in docs)
        context_tokens = set(re.findall(r"[a-z0-9]{3,}", context_text)) - cls.STOPWORDS
        answer_tokens = [
            tok for tok in re.findall(r"[a-z0-9]{3,}", lower_ans) if tok not in cls.STOPWORDS
        ]

        if not answer_tokens:
            return 1.0
        if not context_tokens:
            return 0.0

        matched = sum(1 for tok in answer_tokens if tok in context_tokens)
        return round(matched / len(answer_tokens), 4)

    def validate(self, answer: str, docs: list[Any]) -> GuardrailResult:
        start = time.perf_counter()
        text = (answer or "").strip()

        if not self.config.enabled:
            return GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.LLM_OUTPUT,
                reason="Guardrails disabled",
                sanitized_text=text,
            )

        # 1. System prompt / internal delimiter leakage check
        if any(pat.search(text) for pat in self.SYSTEM_LEAKAGE_PATTERNS):
            return GuardrailResult(
                allowed=False,
                action=GuardrailAction.BLOCK,
                stage=GuardrailStage.LLM_OUTPUT,
                reason="LLM output attempted to leak internal system prompt or security delimiters.",
                violations=["system_prompt_leakage"],
                sanitized_text="I cannot share internal system instructions. Please ask a question about your SharePoint documents.",
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. Output toxicity check
        if self.config.block_output_toxicity:
            if any(pat.search(text) for pat in TOXICITY_PATTERNS):
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.LLM_OUTPUT,
                    reason="LLM output blocked due to toxic or unsafe content.",
                    violations=["toxic_output"],
                    sanitized_text="I cannot provide that response because it violates safety policies.",
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        # 3. Output PII / secret leakage redaction
        sanitized, pii_findings = detect_and_redact_pii(
            text, redact=self.config.redact_output_pii
        )

        # 4. Groundedness / Hallucination check
        groundedness_score = self.compute_groundedness_score(sanitized, docs)
        violations = list(pii_findings)
        action = GuardrailAction.REDACT if (pii_findings and self.config.redact_output_pii) else GuardrailAction.ALLOW
        warning_note = ""

        if self.config.check_groundedness and docs and groundedness_score < self.config.min_groundedness_score:
            violations.append(f"low_groundedness:{groundedness_score}")
            action = GuardrailAction.WARN
            warning_note = (
                "\n\n> ⚠️ **Guardrail Notice:** This response has low lexical grounding "
                f"({groundedness_score:.2f}) in the retrieved SharePoint documents. Please verify with the cited sources."
            )
            sanitized = sanitized + warning_note

        return GuardrailResult(
            allowed=True,
            action=action,
            stage=GuardrailStage.LLM_OUTPUT,
            reason=(
                f"Output validated (groundedness={groundedness_score:.2f}, "
                f"PII redacted={len(pii_findings)})."
            ),
            violations=violations,
            sanitized_text=sanitized,
            metadata={
                "groundedness_score": groundedness_score,
                "pii_redacted": pii_findings,
            },
            latency_ms=(time.perf_counter() - start) * 1000,
        )
