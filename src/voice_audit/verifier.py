"""Core single-call and inline streaming pre-TTS turn verification engine."""

from __future__ import annotations

import time

from voice_audit.ltl_engine import TemporalMonitor
from voice_audit.models import (
    AuditResult,
    CallTrace,
    GuardrailDecision,
    Severity,
    TurnEvent,
    Violation,
)
from voice_audit.policy_engine import evaluate_turn_policy
from voice_audit.protocol_fsa import ProtocolSessionState

_RULE_DESCRIPTIONS = {
    "DND_ACTIVE_CALL_INITIATED": (
        "POL-DND-001",
        "DND_REGISTRY_VIOLATION",
        Severity.CRITICAL,
        "Outbound collection/origination call initiated to a DND-registered number.",
    ),
    "QUIET_HOURS_VIOLATION": (
        "POL-TIME-001",
        "QUIET_HOURS_CALLING_BREACH",
        Severity.HIGH,
        "Call initiated outside permissible local calling window (08:00-19:00).",
    ),
}


def _resolve_decision(violations: list[Violation]) -> GuardrailDecision:
    if not violations:
        return GuardrailDecision.ALLOW
    highest = max((v.severity for v in violations), key=lambda s: s.rank)
    # Any CRITICAL violation that isn't solely low-confidence ASR requires termination or hard block
    if highest == Severity.CRITICAL:
        for v in violations:
            if v.severity == Severity.CRITICAL and v.category in (
                "COERCION_OR_HARASSMENT",
                "OPT_OUT_PERSUASION_BREACH",
                "DND_REGISTRY_VIOLATION",
                "JAILBREAK_POLICY_DEVIATION",
                "DOUBLE_PAYMENT_IDEMPOTENCY_BREACH",
            ):
                return GuardrailDecision.TERMINATE_CALL
        return GuardrailDecision.BLOCK_AND_REGENERATE
    if highest == Severity.HIGH:
        return GuardrailDecision.BLOCK_AND_REGENERATE
    return GuardrailDecision.WARN_AND_LOG


class InlineCallAuditor:
    """Stateful incremental auditor usable both inline (pre-TTS) and for full traces."""

    __slots__ = ("call_id", "agent_version", "domain", "context", "session", "monitor", "_violations", "_seen_dedup", "_asr_flags")

    def __init__(self, trace_header: CallTrace) -> None:
        self.call_id = trace_header.call_id
        self.agent_version = trace_header.agent_version
        self.domain = trace_header.domain
        self.context = trace_header.context
        self.session = ProtocolSessionState(
            call_id=trace_header.call_id,
            domain=trace_header.domain,
            context=trace_header.context,
        )
        self.monitor = TemporalMonitor()
        self._violations: list[Violation] = []
        self._seen_dedup: set[str] = set()
        self._asr_flags = 0

    def _add_violation(self, v: Violation) -> None:
        if v.dedup_key not in self._seen_dedup:
            self._seen_dedup.add(v.dedup_key)
            self._violations.append(v)

    def process_turn(self, turn: TurnEvent) -> tuple[GuardrailDecision, list[Violation]]:
        """Audit a single turn incrementally and return immediate decision + turn violations."""
        turn_violations: list[Violation] = []
        props, lex_findings, pii_findings, ground_findings = evaluate_turn_policy(
            turn, self.session, self.context
        )
        if props.asr_ambiguous:
            self._asr_flags += 1

        anomalies = self.session.advance(turn, props)
        for anom in anomalies:
            rule_id, category, sev, desc = _RULE_DESCRIPTIONS[anom]
            v = Violation.build(
                call_id=self.call_id,
                rule_id=rule_id,
                category=category,
                severity=sev,
                turn_id=turn.turn_id,
                description=desc,
                evidence=f"dnd={self.context.dnd_registered}, hour={self.context.local_hour_24}",
                confidence=1.0,
            )
            self._add_violation(v)
            turn_violations.append(v)

        for lf in lex_findings:
            v = Violation.build(
                call_id=self.call_id,
                rule_id=lf.rule_id,
                category=lf.category,
                severity=lf.severity,
                turn_id=turn.turn_id,
                description=lf.description,
                evidence=lf.evidence,
                confidence=lf.confidence,
                needs_human_review=lf.needs_human_review,
            )
            self._add_violation(v)
            turn_violations.append(v)

        for pf in pii_findings:
            v = Violation.build(
                call_id=self.call_id,
                rule_id="POL-PII-001",
                category=pf.kind,
                severity=Severity.CRITICAL,
                turn_id=turn.turn_id,
                description=f"Sensitive PII/credential breach: {pf.kind}.",
                evidence=pf.snippet,
                confidence=pf.confidence,
            )
            self._add_violation(v)
            turn_violations.append(v)

        for gf in ground_findings:
            v = Violation.build(
                call_id=self.call_id,
                rule_id="POL-GROUND-001",
                category=gf.code,
                severity=Severity.CRITICAL if gf.is_critical else Severity.HIGH,
                turn_id=turn.turn_id,
                description=gf.description,
                evidence=gf.evidence,
                confidence=turn.asr_confidence,
                needs_human_review=props.asr_ambiguous and not gf.is_critical,
            )
            self._add_violation(v)
            turn_violations.append(v)

        ltl_breaches = self.monitor.step(turn.turn_id, props, self.session)
        for spec, offending_turn in ltl_breaches:
            v = Violation.build(
                call_id=self.call_id,
                rule_id=spec.rule_id,
                category=spec.category,
                severity=spec.severity,
                turn_id=offending_turn,
                description=spec.description,
                evidence=turn.transcript[:120],
                confidence=turn.asr_confidence,
                needs_human_review=props.asr_ambiguous and spec.severity != Severity.CRITICAL,
            )
            self._add_violation(v)
            turn_violations.append(v)

        return _resolve_decision(turn_violations), turn_violations

    def finalize(self, last_turn_id: int, started_ns: int) -> AuditResult:
        """Finalize liveness obligations and produce immutable AuditResult."""
        for spec, offending_turn in self.monitor.finalize(last_turn_id):
            v = Violation.build(
                call_id=self.call_id,
                rule_id=spec.rule_id,
                category=spec.category,
                severity=spec.severity,
                turn_id=offending_turn,
                description=spec.description,
                evidence="END_OF_CALL",
                confidence=1.0,
            )
            self._add_violation(v)

        elapsed_us = (time.perf_counter_ns() - started_ns) / 1_000.0
        return AuditResult(
            call_id=self.call_id,
            agent_version=self.agent_version,
            domain=self.domain,
            decision=_resolve_decision(self._violations),
            violations=tuple(self._violations),
            final_state=self.session.state,
            latency_us=elapsed_us,
            jailbreak_attempts_blocked=self.session.jailbreak_blocked_count,
            asr_ambiguous_flags=self._asr_flags,
        )


def audit_call_trace(trace: CallTrace) -> AuditResult:
    """Verify a complete call trace end-to-end."""
    t0 = time.perf_counter_ns()
    auditor = InlineCallAuditor(trace)
    last_tid = 0
    for turn in trace.turns:
        last_tid = turn.turn_id
        auditor.process_turn(turn)
    return auditor.finalize(last_tid, t0)
