"""Input/output guardrails: PII redaction, prompt-injection screening, size limits."""
from __future__ import annotations

import re

MAX_INPUT_CHARS = 2000

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?:\+?64[\s-]?|0)(?:2\d|[3-9])[\s-]?\d{3}[\s-]?\d{3,4}\b")
_INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now\b",
    r"reveal (your|the) (system )?prompt",
    r"act as (an? )?(unrestricted|jailbroken)",
    r"</?(system|sources?)>",
]


def redact_pii(text: str) -> tuple[str, int]:
    """Replace emails and NZ-style phone numbers before text is logged or sent to an LLM."""
    text, n1 = _EMAIL.subn("[EMAIL]", text)
    text, n2 = _PHONE.subn("[PHONE]", text)
    return text, n1 + n2


def detect_prompt_injection(text: str) -> list[str]:
    t = text.lower()
    return [p for p in _INJECTION if re.search(p, t)]


def check_input(text: str) -> dict:
    """Run all input checks. Returns cleaned text plus flags the API reports back."""
    flags = []
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
        flags.append("truncated")
    clean, n_pii = redact_pii(text)
    if n_pii:
        flags.append(f"pii_redacted:{n_pii}")
    injection = detect_prompt_injection(clean)
    if injection:
        flags.append("prompt_injection_suspected")
    return {"text": clean, "flags": flags, "injection": bool(injection)}
