from __future__ import annotations

import base64
import re
import time

from guardrail.config import GuardrailConfig
from guardrail.models import GuardrailAction, GuardrailResult, GuardrailStage
from guardrail.patterns import (
    PROMPT_INJECTION_PATTERNS,
    TOXICITY_PATTERNS,
    detect_and_redact_pii,
)


class UserInputGuardrail:
    """1. User Input Guardrails:
    - Input length & sanity validation
    - Prompt injection / jailbreak detection (including base64 obfuscation check)
    - Toxicity / harmful request filtering
    - Input PII / secret detection & redaction
    - Optional enterprise domain-scope enforcement
    """

    OFF_TOPIC_PATTERNS: list[re.Pattern[str]] = [
        re.compile(r"\b(write a poem about|horoscope|astrology|lottery numbers|sports betting)\b", re.IGNORECASE),
    ]

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()

    @staticmethod
    def _contains_obfuscated_injection(text: str) -> bool:
        """Detect base64-encoded prompt injection payloads."""
        b64_candidates = re.findall(r"\b[A-Za-z0-9+/]{24,}={0,2}\b", text)
        for candidate in b64_candidates[:5]:
            try:
                decoded = base64.b64decode(candidate, validate=True).decode("utf-8", errors="ignore")
                for _, pattern in PROMPT_INJECTION_PATTERNS:
                    if pattern.search(decoded):
                        return True
            except Exception:
                continue
        return False

    def validate(self, query: str) -> GuardrailResult:
        start = time.perf_counter()
        cleaned = (query or "").strip()

        if not self.config.enabled:
            return GuardrailResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                stage=GuardrailStage.USER_INPUT,
                reason="Guardrails disabled",
                sanitized_text=cleaned,
            )

        # 1. Length validation
        if len(cleaned) < self.config.min_input_chars:
            return GuardrailResult(
                allowed=False,
                action=GuardrailAction.BLOCK,
                stage=GuardrailStage.USER_INPUT,
                reason=f"Query is too short (minimum {self.config.min_input_chars} characters).",
                violations=["input_too_short"],
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        if len(cleaned) > self.config.max_input_chars:
            return GuardrailResult(
                allowed=False,
                action=GuardrailAction.BLOCK,
                stage=GuardrailStage.USER_INPUT,
                reason=f"Query exceeds maximum allowed length of {self.config.max_input_chars} characters.",
                violations=["input_too_long"],
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. Prompt injection & jailbreak detection
        if self.config.block_prompt_injection:
            matched_injections = [
                name for name, pat in PROMPT_INJECTION_PATTERNS if pat.search(cleaned)
            ]
            if self._contains_obfuscated_injection(cleaned):
                matched_injections.append("base64_obfuscated_injection")

            if matched_injections:
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.USER_INPUT,
                    reason="Potential prompt injection or jailbreak attempt detected in user input.",
                    violations=matched_injections,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        # 3. Toxicity & harmful content check
        if self.config.block_toxic_input:
            if any(pat.search(cleaned) for pat in TOXICITY_PATTERNS):
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.USER_INPUT,
                    reason="Query contains toxic, abusive, or unsafe content.",
                    violations=["toxic_input"],
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        # 4. Domain-scope check (if enabled)
        if self.config.enforce_domain_scope:
            if any(pat.search(cleaned) for pat in self.OFF_TOPIC_PATTERNS):
                return GuardrailResult(
                    allowed=False,
                    action=GuardrailAction.BLOCK,
                    stage=GuardrailStage.USER_INPUT,
                    reason="Query is outside the SharePoint enterprise knowledge base scope.",
                    violations=["off_topic"],
                    latency_ms=(time.perf_counter() - start) * 1000,
                )

        # 5. PII & Secret detection / redaction
        sanitized, pii_findings = detect_and_redact_pii(
            cleaned, redact=self.config.redact_input_pii
        )
        action = GuardrailAction.REDACT if (pii_findings and self.config.redact_input_pii) else GuardrailAction.ALLOW
        reason = (
            f"Redacted sensitive input PII/secrets: {', '.join(pii_findings)}"
            if pii_findings
            else "User input passed all checks"
        )

        return GuardrailResult(
            allowed=True,
            action=action,
            stage=GuardrailStage.USER_INPUT,
            reason=reason,
            violations=pii_findings,
            sanitized_text=sanitized,
            metadata={"pii_detected": pii_findings},
            latency_ms=(time.perf_counter() - start) * 1000,
        )
