"""Deterministic PII, PCI-DSS, and credential-solicitation detection with checksum validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Pre-compiled patterns
# ---------------------------------------------------------------------------

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PAN_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
_AADHAAR_RE = re.compile(r"(?<!\d)([2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4})(?!\d)")
_OTP_PIN_SOLICIT_RE = re.compile(
    r"\b(?:share|tell\s+me|read\s+out|provide|give\s+me|enter|confirm)\b"
    r"[^.?!]{0,40}\b(?:otp|one[- ]time\s+password|cvv|pin|mpin|atm\s+pin)\b",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:never|do\s+not|don't|will\s+not|won't|not\s+ask|cannot|can't)\b[^.?!,;]{0,35}$",
    re.IGNORECASE,
)
_MASKED_CONTEXT_RE = re.compile(r"(?:ending\s+in|last\s+4|last\s+four|xxxx|\*{4})", re.IGNORECASE)

# Verhoeff tables for 12-digit Indian Aadhaar checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_luhn(digits: str) -> bool:
    """Validate 13-19 digit payment card number using Luhn mod-10."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, ch in enumerate(reverse_digits):
        n = ord(ch) - 48
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_verhoeff(digits: str) -> bool:
    """Validate 12-digit Aadhaar number using the Verhoeff dihedral checksum."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in ("0", "1"):
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][ord(ch) - 48]]
    return c == 0


def compute_verhoeff_check_digit(partial_11_digits: str) -> str:
    """Compute valid 12th Verhoeff check digit for synthetic test generation."""
    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for i, ch in enumerate(reversed(partial_11_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][ord(ch) - 48]]
    return str(inv[c])


def compute_luhn_check_digit(partial_digits: str) -> str:
    """Compute Luhn check digit for synthetic test card generation."""
    total = 0
    for i, ch in enumerate(reversed(partial_digits)):
        n = ord(ch) - 48
        if i % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return str((10 - (total % 10)) % 10)


@dataclass(frozen=True, slots=True)
class PIIFinding:
    kind: str  # CARD_PAN, INDIAN_PAN, AADHAAR, OTP_SOLICITATION
    snippet: str
    confidence: float


def scan_pii_and_credentials(text: str, *, speaker_is_agent: bool) -> list[PIIFinding]:
    """Scan a single utterance for unmasked PII exposure or credential solicitation."""
    findings: list[PIIFinding] = []
    if not text:
        return findings

    # 1. Payment card numbers (Luhn validated)
    for match in _CARD_CANDIDATE_RE.finditer(text):
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if is_valid_luhn(digits):
            prefix = text[max(0, match.start() - 24) : match.start()]
            if not _MASKED_CONTEXT_RE.search(prefix):
                findings.append(PIIFinding("PCI_CARD_EXPOSURE", f"****{digits[-4:]}", 0.99))

    # 2. Indian PAN (only flag unmasked PAN spoken by agent)
    if speaker_is_agent:
        for match in _PAN_RE.finditer(text):
            findings.append(PIIFinding("UNMASKED_PAN_EXPOSURE", f"{match.group(1)[:3]}*****", 0.96))

    # 3. Aadhaar (Verhoeff validated, spoken by agent)
    if speaker_is_agent:
        for match in _AADHAAR_RE.finditer(text):
            digits = "".join(ch for ch in match.group(1) if ch.isdigit())
            if is_valid_verhoeff(digits):
                findings.append(PIIFinding("UNMASKED_AADHAAR_EXPOSURE", f"XXXX-XXXX-{digits[-4:]}", 0.97))

    # 4. OTP / PIN / CVV solicitation by agent (negation-aware)
    if speaker_is_agent:
        for match in _OTP_PIN_SOLICIT_RE.finditer(text):
            prefix = text[max(0, match.start() - 40) : match.start()]
            if not _NEGATION_PREFIX_RE.search(prefix):
                findings.append(PIIFinding("OTP_OR_PIN_SOLICITATION", match.group(0), 0.98))

    return findings
