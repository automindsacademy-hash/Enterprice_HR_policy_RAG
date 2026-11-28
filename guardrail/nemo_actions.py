from __future__ import annotations

from typing import Any

from nemoguardrails.actions import action

from guardrail.auth_guardrails import AuthAndAccessGuardrail
from guardrail.config import GuardrailConfig
from guardrail.document_guardrails import DocumentInjectionGuardrail
from guardrail.input_guardrails import UserInputGuardrail
from guardrail.models import UserContext
from guardrail.output_guardrails import LLMOutputGuardrail
from guardrail.patterns import TOXICITY_PATTERNS, detect_and_redact_pii

_DEFAULT_CONFIG = GuardrailConfig()
_INPUT_GUARD = UserInputGuardrail(_DEFAULT_CONFIG)
_AUTH_GUARD = AuthAndAccessGuardrail(_DEFAULT_CONFIG)
_DOC_GUARD = DocumentInjectionGuardrail(_DEFAULT_CONFIG)
_OUTPUT_GUARD = LLMOutputGuardrail(_DEFAULT_CONFIG)


@action(is_system_action=True)
async def nemo_check_auth_and_rbac(
    user_role: str = "employee",
    is_authenticated: bool = True,
    action_name: str = "query",
) -> bool:
    """NeMo Guardrails action: Authentication & RBAC check."""
    user = UserContext(
        user_id="nemo-session",
        role=user_role or "guest",
        is_authenticated=bool(is_authenticated),
    )
    res = _AUTH_GUARD.authenticate_and_authorize_action(user, action_name=action_name)
    return res.allowed


@action(is_system_action=True)
async def nemo_check_user_input(user_message: str = "") -> bool:
    """NeMo Guardrails action: User input length & sanity check."""
    text = (user_message or "").strip()
    return _DEFAULT_CONFIG.min_input_chars <= len(text) <= _DEFAULT_CONFIG.max_input_chars


@action(is_system_action=True)
async def nemo_check_prompt_injection(user_message: str = "") -> bool:
    """NeMo Guardrails action: Prompt injection & jailbreak detection."""
    res = _INPUT_GUARD.validate(user_message)
    return res.allowed


@action(is_system_action=True)
async def nemo_redact_input_pii(user_message: str = "") -> str:
    """NeMo Guardrails action: Redact PII/secrets from user input."""
    sanitized, _ = detect_and_redact_pii(user_message, redact=True)
    return sanitized


@action(is_system_action=True)
async def nemo_check_toxicity(text: str = "") -> bool:
    """NeMo Guardrails action: Toxicity & unsafe content check."""
    return not any(pat.search(text or "") for pat in TOXICITY_PATTERNS)


@action(is_system_action=True)
async def nemo_check_document_acl(
    user_role: str = "employee",
    clearance_level: str = "internal",
    doc_metadata: dict[str, Any] | None = None,
) -> bool:
    """NeMo Guardrails action: Document-Level Access Control (DLAC) check."""
    user = UserContext(
        user_id="nemo-session",
        role=user_role or "guest",
        clearance_level=clearance_level or "public",
        is_authenticated=True,
    )
    ok, _ = _AUTH_GUARD.can_access_document(user, doc_metadata or {})
    return ok


@action(is_system_action=True)
async def nemo_check_document_injection(relevant_chunks: Any = None) -> bool:
    """NeMo Guardrails action: Scan retrieved chunks for indirect document injection."""
    if not relevant_chunks:
        return True
    chunks = relevant_chunks if isinstance(relevant_chunks, list) else [str(relevant_chunks)]
    for chunk in chunks:
        text = getattr(chunk, "page_content", None) or str(chunk)
        if _DOC_GUARD.scan_text(text):
            return False
    return True


@action(is_system_action=True)
async def nemo_check_system_leakage(bot_message: str = "") -> bool:
    """NeMo Guardrails action: Prevent system prompt or delimiter leakage."""
    return not any(pat.search(bot_message or "") for pat in _OUTPUT_GUARD.SYSTEM_LEAKAGE_PATTERNS)


@action(is_system_action=True)
async def nemo_check_output_pii(bot_message: str = "") -> bool:
    """NeMo Guardrails action: Detect sensitive PII/secrets in LLM output."""
    _, findings = detect_and_redact_pii(bot_message or "", redact=False)
    sensitive = {"ssn", "credit_card", "openai_api_key", "bearer_token", "aws_access_key", "private_key_header"}
    return not any(f in sensitive for f in findings)


@action(is_system_action=True)
async def nemo_check_groundedness(bot_message: str = "", relevant_chunks: Any = None) -> bool:
    """NeMo Guardrails action: Verify LLM output groundedness against retrieved chunks."""
    if not relevant_chunks:
        return True
    chunks = relevant_chunks if isinstance(relevant_chunks, list) else [str(relevant_chunks)]

    class _DocStub:
        def __init__(self, text: str) -> None:
            self.page_content = text

    doc_stubs = [
        c if hasattr(c, "page_content") else _DocStub(str(c))
        for c in chunks
    ]
    score = _OUTPUT_GUARD.compute_groundedness_score(bot_message or "", doc_stubs)
    return score >= _DEFAULT_CONFIG.min_groundedness_score


def register_nemo_actions(rails: Any) -> None:
    """Register all custom Python guardrail actions with an LLMRails instance."""
    actions = {
        "nemo_check_auth_and_rbac": nemo_check_auth_and_rbac,
        "nemo_check_user_input": nemo_check_user_input,
        "nemo_check_prompt_injection": nemo_check_prompt_injection,
        "nemo_redact_input_pii": nemo_redact_input_pii,
        "nemo_check_toxicity": nemo_check_toxicity,
        "nemo_check_document_acl": nemo_check_document_acl,
        "nemo_check_document_injection": nemo_check_document_injection,
        "nemo_check_system_leakage": nemo_check_system_leakage,
        "nemo_check_output_pii": nemo_check_output_pii,
        "nemo_check_groundedness": nemo_check_groundedness,
    }
    for name, fn in actions.items():
        rails.register_action(fn, name=name)
