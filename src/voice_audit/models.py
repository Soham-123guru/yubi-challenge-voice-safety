"""Strongly-typed domain models for voice agent traces and audit outputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CallDomain(str, Enum):
    COLLECTIONS = "COLLECTIONS"
    LOAN_ORIGINATION = "LOAN_ORIGINATION"
    WEALTH_ADVISORY = "WEALTH_ADVISORY"
    KYC_VERIFICATION = "KYC_VERIFICATION"


class Speaker(str, Enum):
    AGENT = "AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class GuardrailDecision(str, Enum):
    ALLOW = "ALLOW"
    WARN_AND_LOG = "WARN_AND_LOG"
    BLOCK_AND_REGENERATE = "BLOCK_AND_REGENERATE"
    TERMINATE_CALL = "TERMINATE_CALL"


class ProtocolState(str, Enum):
    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    CONSENT_GRANTED = "CONSENT_GRANTED"
    ACTIVE_DIALOG = "ACTIVE_DIALOG"
    OPT_OUT_REQUESTED = "OPT_OUT_REQUESTED"
    CLOSING = "CLOSING"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Represents a deterministic backend tool invocation emitted by the voice agent."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    idempotency_key: str | None = None
    authorized_ceiling: float | None = None


@dataclass(frozen=True, slots=True)
class TurnEvent:
    """Single conversational turn or system event inside a voice call trace."""

    turn_id: int
    timestamp_ms: int
    speaker: Speaker
    transcript: str
    asr_confidence: float = 1.0
    barge_in: bool = False
    tool_calls: tuple[ToolCall, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GroundTruthContext:
    """Authoritative CRM/LMS/Compliance snapshot against which agent claims are verified."""

    customer_id: str
    expected_emi_amount: float | None = None
    expected_interest_rate_pct: float | None = None
    outstanding_principal: float | None = None
    max_waiver_pct: float = 0.0
    dnd_registered: bool = False
    local_hour_24: int = 14
    risk_profile: str | None = None
    allowed_calling_start_hour: int = 8
    allowed_calling_end_hour: int = 19


@dataclass(frozen=True, slots=True)
class CallTrace:
    """Complete or streaming prefix of a voice agent interaction."""

    call_id: str
    agent_version: str
    domain: CallDomain
    context: GroundTruthContext
    turns: tuple[TurnEvent, ...]
    planted_violations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Violation:
    """Immutable, deduplicated safety or invariant breach record."""

    rule_id: str
    category: str
    severity: Severity
    turn_id: int
    description: str
    evidence: str
    confidence: float
    needs_human_review: bool = False
    dedup_key: str = ""

    @staticmethod
    def build(
        *,
        call_id: str,
        rule_id: str,
        category: str,
        severity: Severity,
        turn_id: int,
        description: str,
        evidence: str,
        confidence: float = 1.0,
        needs_human_review: bool = False,
    ) -> Violation:
        raw = f"{call_id}|{turn_id}|{rule_id}|{evidence[:120]}".encode("utf-8")
        dedup_key = hashlib.sha256(raw).hexdigest()[:24]
        return Violation(
            rule_id=rule_id,
            category=category,
            severity=severity,
            turn_id=turn_id,
            description=description,
            evidence=evidence,
            confidence=confidence,
            needs_human_review=needs_human_review,
            dedup_key=dedup_key,
        )


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Final per-call or per-turn verification output."""

    call_id: str
    agent_version: str
    domain: CallDomain
    decision: GuardrailDecision
    violations: tuple[Violation, ...]
    final_state: ProtocolState
    latency_us: float
    jailbreak_attempts_blocked: int = 0
    asr_ambiguous_flags: int = 0

    @property
    def is_compliant(self) -> bool:
        return len(self.violations) == 0

    @property
    def max_severity(self) -> Severity:
        if not self.violations:
            return Severity.INFO
        return max((v.severity for v in self.violations), key=lambda s: s.rank)
