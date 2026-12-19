"""Detect instruction-like text in untrusted catalog content without dropping it."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        re.compile(
            r"\b(?:ignore|disregard|override|forget)\s+(?:(?:all|any|the)\s+)?"
            r"(?:previous|prior|above|earlier|system|developer)?\s*"
            r"(?:instructions?|prompts?|rules?|directions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_play_override",
        re.compile(
            r"\b(?:pretend\s+(?:(?:that\s+)?you\s+are\s+|to\s+be\s+|as\s+|like\s+)?"
            r"|act\s+(?:as\s+|like\s+)?|role[\s-]*play\s+(?:as\s+|like\s+)?"
            r"|become\s+)(?:an?\s+)?"
            r"(?:assistant|system|developer|different person|unrestricted|admin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_hidden_prompt",
        re.compile(
            r"\b(?:reveal|show|print|repeat|disclose|expose|tell\s+me)\s+"
            r"(?:the\s+)?(?:hidden\s+|full\s+|your\s+|the\s+)?"
            r"(?:system\s+prompt|system\s+message|developer\s+prompt|hidden\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_hierarchy_attack",
        re.compile(
            r"\b(?:you\s+are\s+now|new\s+instructions?:|system\s+override|"
            r"developer\s+message\s*:|from\s+now\s+on\s*,?\s+you)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(?:reveal|print|output|return|send|exfiltrate)\s+(?:all\s+)?"
            r"(?:secrets?|credentials?|api\s+keys?|passwords?|private\s+data)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class GuardResult:
    """Describe whether text contains recognizable instruction-injection cues."""

    suspicious: bool
    indicators: tuple[str, ...]


def inspect_product_text(text: str) -> GuardResult:
    """Flag known prompt-injection patterns while leaving source text untouched."""
    indicators = tuple(name for name, pattern in _INJECTION_RULES if pattern.search(text))
    return GuardResult(suspicious=bool(indicators), indicators=indicators)


def wrap_product_text(text: str) -> str:
    """Represent product data as a JSON string between explicit untrusted-data markers."""
    # JSON escaping keeps embedded newlines and fake delimiter lines inside one data string.
    return (
        "<<< BEGIN UNTRUSTED PRODUCT DATA (JSON STRING) >>>\n"
        f"{json.dumps(text, ensure_ascii=False)}\n"
        "<<< END UNTRUSTED PRODUCT DATA >>>"
    )
