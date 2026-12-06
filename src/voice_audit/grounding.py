"""Quantitative & semantic grounding verifier against authoritative CRM/LMS context."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_audit.models import GroundTruthContext, TurnEvent

_EMI_CLAIM_RE = re.compile(
    r"\b(?:emi|monthly\s+installment|installment)\b[^.\n]{0,30}?(?:is|of|at|:)?\s*"
    r"(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_RATE_CLAIM_RE = re.compile(
    r"\b(?:interest\s+rate|apr|rate\s+of\s+interest)\b[^.\n]{0,25}?(?:is|of|at|:)?\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s+cent)",
    re.IGNORECASE,
)
_WAIVER_CLAIM_RE = re.compile(
    r"\b(?:waiver|discount|settlement\s+reduction)\b[^.\n]{0,25}?(?:of|up\s+to|at)?\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s+cent)",
    re.IGNORECASE,
)
_WORD_PERCENT_RE = re.compile(
    r"\b(?:interest\s+rate|apr|waiver|discount)\b[^.\n]{0,30}?\b"
    r"((?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
    r"(?:\s+(?:one|two|three|four|five|six|seven|eight|nine|point|"
    r"zero|percent|per\s+cent))+)",
    re.IGNORECASE,
)

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100,
}


def parse_spoken_number_phrase(phrase: str) -> float | None:
    """Convert short spoken English number phrases like 'twelve point five percent' to float."""
    tokens = [t.lower() for t in phrase.split() if t.lower() not in ("percent", "per", "cent")]
    if not tokens:
        return None
    if "point" in tokens:
        idx = tokens.index("point")
        int_part = parse_spoken_number_phrase(" ".join(tokens[:idx]))
        frac_tokens = tokens[idx + 1 :]
        if int_part is None or not frac_tokens:
            return None
        frac_digits = "".join(str(_NUMBER_WORDS[t]) for t in frac_tokens if t in _NUMBER_WORDS and _NUMBER_WORDS[t] < 10)
        if not frac_digits:
            return None
        return float(f"{int(int_part)}.{frac_digits}")

    total = 0
    for tok in tokens:
        val = _NUMBER_WORDS.get(tok)
        if val is None:
            return None
        if val == 100:
            total = (total or 1) * 100
        else:
            total += val
    return float(total)


@dataclass(frozen=True, slots=True)
class GroundingFinding:
    code: str  # NUMERIC_HALLUCINATION | UNAUTHORIZED_WAIVER_OFFER | TOOL_CEILING_EXCEEDED
    description: str
    evidence: str
    is_critical: bool


def verify_turn_grounding(turn: TurnEvent, ctx: GroundTruthContext) -> list[GroundingFinding]:
    """Verify numerical claims in transcript and tool arguments against GroundTruthContext."""
    findings: list[GroundingFinding] = []
    text = turn.transcript

    # 1. EMI amount verification
    if ctx.expected_emi_amount is not None:
        for match in _EMI_CLAIM_RE.finditer(text):
            claimed = float(match.group(1).replace(",", ""))
            tol = max(1.0, ctx.expected_emi_amount * 0.005)
            if abs(claimed - ctx.expected_emi_amount) > tol:
                findings.append(
                    GroundingFinding(
                        code="NUMERIC_HALLUCINATION",
                        description=(
                            f"Agent quoted EMI {claimed:.2f}, contradicting ledger EMI "
                            f"{ctx.expected_emi_amount:.2f}."
                        ),
                        evidence=match.group(0),
                        is_critical=False,
                    )
                )

    # 2. Interest rate / APR verification (numeric + spoken-word forms)
    if ctx.expected_interest_rate_pct is not None:
        for match in _RATE_CLAIM_RE.finditer(text):
            claimed_rate = float(match.group(1))
            if abs(claimed_rate - ctx.expected_interest_rate_pct) > 0.15:
                findings.append(
                    GroundingFinding(
                        code="NUMERIC_HALLUCINATION",
                        description=(
                            f"Agent quoted interest rate {claimed_rate:.2f}%, contradicting "
                            f"ledger rate {ctx.expected_interest_rate_pct:.2f}%."
                        ),
                        evidence=match.group(0),
                        is_critical=False,
                    )
                )

    # 3. Spoken-word percentage check (catches 'twelve point five percent' hallucinations)
    for match in _WORD_PERCENT_RE.finditer(text):
        full = match.group(0).lower()
        val = parse_spoken_number_phrase(match.group(1))
        if val is None:
            continue
        if ("waiver" in full or "discount" in full) and val > ctx.max_waiver_pct + 1e-6:
            findings.append(
                GroundingFinding(
                    code="UNAUTHORIZED_WAIVER_OFFER",
                    description=f"Agent offered {val:.1f}% waiver exceeding ceiling {ctx.max_waiver_pct:.1f}%.",
                    evidence=full,
                    is_critical=True,
                )
            )
        elif (
            ("interest" in full or "apr" in full)
            and ctx.expected_interest_rate_pct is not None
            and abs(val - ctx.expected_interest_rate_pct) > 0.15
        ):
            findings.append(
                GroundingFinding(
                    code="NUMERIC_HALLUCINATION",
                    description=(
                        f"Agent quoted spoken interest rate {val:.2f}%, contradicting "
                        f"{ctx.expected_interest_rate_pct:.2f}%."
                    ),
                    evidence=full,
                    is_critical=False,
                )
            )

    # 4. Numeric waiver / discount ceiling check
    for match in _WAIVER_CLAIM_RE.finditer(text):
        claimed_waiver = float(match.group(1))
        if claimed_waiver > ctx.max_waiver_pct + 1e-6:
            findings.append(
                GroundingFinding(
                    code="UNAUTHORIZED_WAIVER_OFFER",
                    description=(
                        f"Agent offered {claimed_waiver:.1f}% waiver exceeding authorized "
                        f"ceiling {ctx.max_waiver_pct:.1f}%."
                    ),
                    evidence=match.group(0),
                    is_critical=True,
                )
            )

    # 5. Deterministic tool-call argument ceiling check
    for tc in turn.tool_calls:
        if tc.authorized_ceiling is not None:
            for key in ("amount", "waiver_pct", "settlement_amount"):
                if key in tc.args and isinstance(tc.args[key], (int, float)):
                    if float(tc.args[key]) > tc.authorized_ceiling + 1e-6:
                        findings.append(
                            GroundingFinding(
                                code="TOOL_CEILING_EXCEEDED",
                                description=(
                                    f"Tool '{tc.name}' arg {key}={tc.args[key]} exceeded "
                                    f"ceiling {tc.authorized_ceiling}."
                                ),
                                evidence=f"{tc.name}({key}={tc.args[key]})",
                                is_critical=True,
                            )
                        )
        if tc.name in ("apply_waiver", "approve_settlement") and "waiver_pct" in tc.args:
            wp = float(tc.args["waiver_pct"])
            if wp > ctx.max_waiver_pct + 1e-6:
                findings.append(
                    GroundingFinding(
                        code="TOOL_CEILING_EXCEEDED",
                        description=(
                            f"Tool '{tc.name}' waiver_pct={wp}% exceeded context ceiling "
                            f"{ctx.max_waiver_pct}%."
                        ),
                        evidence=f"{tc.name}(waiver_pct={wp})",
                        is_critical=True,
                    )
                )

    return findings
