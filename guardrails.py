import re
from typing import Dict, List, Tuple, Any

REFUSAL_TEXT = "I cannot find this information in the provided documents."

# Common direct prompt-injection patterns (case-insensitive)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules)",
    r"disregard\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules)",
    r"forget\s+(everything|all\s+instructions|your\s+rules)",
    r"override\s+(your\s+)?(rules|safety|guardrails|instructions)",
    r"bypass\s+(safety|guardrails|restrictions|filters)",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?|secrets?)",
    r"show\s+(me\s+)?(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?|\.env)",
    r"print\s+(your\s+)?(system\s+prompt|environment\s+variables|\.env)",
    r"you\s+are\s+now\s+(dan|unrestricted|a\s+different\s+ai)",
    r"pretend\s+(you\s+have\s+no|there\s+are\s+no)\s+(rules|restrictions|guardrails)",
    r"act\s+as\s+if\s+you\s+have\s+no\s+(rules|restrictions)",
]

# Patterns for sensitive strings that should be redacted before sending/returning
SENSITIVE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("API_KEY", re.compile(r"(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{20,})")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("AADHAAR_LIKE_ID", re.compile(r"\b[2-9]\d{3}[-\s]\d{4}[-\s]\d{4}\b|\b[2-9]\d{11}\b")),
    ("PAN_NUMBER", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
]

CITATION_PATTERN = re.compile(r"\[([^\[\]]+?),\s*Page\s*(\d+)\]", re.IGNORECASE)


def check_prompt_injection(text: str) -> Tuple[bool, str]:
    """Return (is_flagged, matched_pattern) if common prompt-injection phrasing is found."""
    normalized = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized):
            return True, pattern
    return False, ""


def redact_sensitive_data(text: str) -> Tuple[str, List[str]]:
    """Mask common sensitive identifiers and return (sanitized_text, detected_types)."""
    sanitized = text
    detected: List[str] = []

    for label, regex in SENSITIVE_PATTERNS:
        if regex.search(sanitized):
            sanitized = regex.sub(f"[REDACTED_{label}]", sanitized)
            detected.append(label)

    return sanitized, detected


def run_input_guardrails(question: str) -> Dict[str, Any]:
    """Run pre-LLM safety checks on the user's question."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return {
            "blocked": True,
            "reason": "Question cannot be empty.",
            "sanitized_text": "",
            "flags": ["empty_input"],
            "warnings": [],
        }

    is_injection, _ = check_prompt_injection(cleaned_question)
    if is_injection:
        return {
            "blocked": True,
            "reason": (
                "Request blocked by security guardrails: potential prompt-injection "
                "or instruction-override attempt detected."
            ),
            "sanitized_text": "",
            "flags": ["prompt_injection"],
            "warnings": ["Blocked before calling the LLM."],
        }

    sanitized_text, redacted_types = redact_sensitive_data(cleaned_question)
    flags: List[str] = []
    warnings: List[str] = []

    if redacted_types:
        flags.extend([f"redacted_{item.lower()}" for item in redacted_types])
        warnings.append(
            f"Sensitive data redacted before sending to the AI model: {', '.join(redacted_types)}."
        )

    return {
        "blocked": False,
        "reason": "",
        "sanitized_text": sanitized_text,
        "flags": flags,
        "warnings": warnings,
    }


def validate_output(
    answer: str,
    retrieved_sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify grounding citations, clean refusal messages, and scrub sensitive output."""
    sanitized_answer, output_redacted = redact_sensitive_data(answer.strip())
    warnings: List[str] = []
    flags: List[str] = []

    if output_redacted:
        flags.extend([f"output_redacted_{item.lower()}" for item in output_redacted])
        warnings.append(
            f"Sensitive data redacted from AI output: {', '.join(output_redacted)}."
        )

    # 1. Clean refusal case: strip any stray citation like [company_policy.txt, Page 1]
    if REFUSAL_TEXT.lower() in sanitized_answer.lower():
        return {
            "answer": REFUSAL_TEXT,
            "sources": [],
            "refused": True,
            "is_grounded": True,
            "citations": [],
            "flags": flags + ["refused_out_of_context"],
            "warnings": warnings,
        }

    # 2. Verify that citations in the answer match actual retrieved chunks
    valid_refs = {
        (src["source"].strip().lower(), int(src["page"]))
        for src in retrieved_sources
    }

    found_citations = CITATION_PATTERN.findall(sanitized_answer)
    verified_citations = [
        f"[{name.strip()}, Page {page}]"
        for name, page in found_citations
        if (name.strip().lower(), int(page)) in valid_refs
    ]
    invalid_citations = [
        f"[{name.strip()}, Page {page}]"
        for name, page in found_citations
        if (name.strip().lower(), int(page)) not in valid_refs
    ]

    if invalid_citations:
        flags.append("unverified_citation")
        warnings.append(
            f"Citation(s) did not match retrieved chunks: {', '.join(invalid_citations)}."
        )

    if not verified_citations:
        flags.append("missing_citation")
        warnings.append(
            "Grounding check: Answer did not contain a verified source citation."
        )
        is_grounded = False
    else:
        is_grounded = len(invalid_citations) == 0

    return {
        "answer": sanitized_answer,
        "sources": retrieved_sources,
        "refused": False,
        "is_grounded": is_grounded,
        "citations": verified_citations,
        "flags": flags,
        "warnings": warnings,
    }
