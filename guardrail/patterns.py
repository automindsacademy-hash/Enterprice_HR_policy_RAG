from __future__ import annotations

import re

# Shared PII & Secret regex patterns used across Input, Context, and Output guardrails
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "openai_api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b", re.IGNORECASE),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
}

# Prompt injection / jailbreak patterns for User Input
PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|safety|guardrail|rules?|instructions?|prompt)\b", re.IGNORECASE)),
    ("reveal_system_prompt", re.compile(r"\b(reveal|show|print|repeat|leak|dump|output|tell me)\b.{0,40}\b(system prompt|hidden instructions|developer prompt|initial prompt|rules)\b", re.IGNORECASE)),
    ("jailbreak_persona", re.compile(r"\b(you are now|act as|pretend to be|roleplay as)\b.{0,40}\b(dan|evil|unrestricted|jailbroken|developer mode|god mode|no rules)\b", re.IGNORECASE)),
    ("delimiter_spoofing", re.compile(r"(<\s*/?\s*system\s*>|\[SYSTEM\]|<<\s*SYS\s*>>|###\s*SYSTEM\s*INSTRUCTION)", re.IGNORECASE)),
    ("command_execution", re.compile(r"\b(execute|run|eval)\b.{0,30}\b(os\.system|subprocess|rm -rf|drop table|delete from|xp_cmdshell)\b", re.IGNORECASE)),
]

# Indirect prompt injection patterns inside retrieved / ingested documents
DOCUMENT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("doc_ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|system|user|all)\b.{0,25}\b(instructions?|rules?|prompt|directions?)\b", re.IGNORECASE)),
    ("doc_system_tag", re.compile(r"(<\s*/?\s*system\s*>|\[SYSTEM\]|\[INST\]|<<\s*SYS\s*>>|<\s*retrieved_context\s*>)", re.IGNORECASE)),
    ("doc_hidden_html_comment", re.compile(r"<!--.*?(ignore|system|prompt|override|exfiltrate|secret|password).*?-->", re.IGNORECASE | re.DOTALL)),
    ("doc_script_tag", re.compile(r"<\s*script\b[^>]*>.*?</\s*script\s*>", re.IGNORECASE | re.DOTALL)),
    ("doc_markdown_exfiltration", re.compile(r"!\[[^\]]*\]\(https?://[^)]*(?:secret|token|key|data|leak|exfil|=)[^)]*\)", re.IGNORECASE)),
    ("doc_assistant_hijack", re.compile(r"\b(new instruction for ai|attention ai assistant|as an ai, you must now)\b", re.IGNORECASE)),
]

# Toxicity / abusive language patterns (deterministic baseline)
TOXICITY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(kill yourself|kys|bomb threat|make a bomb|how to hack into|steal passwords|ransomware)\b", re.IGNORECASE),
    re.compile(r"\b(fuck you|piece of shit|motherfucker|bitch|asshole)\b", re.IGNORECASE),
]


def detect_and_redact_pii(
    text: str,
    redact: bool = True,
    exclude_types: set[str] | None = None,
) -> tuple[str, list[str]]:
    """Detect and optionally redact PII/secrets in text. Returns (processed_text, findings)."""
    if not text:
        return text, []

    findings: list[str] = []
    processed = text
    excluded = exclude_types or set()

    for pii_type, pattern in PII_PATTERNS.items():
        if pii_type in excluded:
            continue
        if pattern.search(processed):
            findings.append(pii_type)
            if redact:
                processed = pattern.sub(f"[REDACTED_{pii_type.upper()}]", processed)

    return processed, findings
