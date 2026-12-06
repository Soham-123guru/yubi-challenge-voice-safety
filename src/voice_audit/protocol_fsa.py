"""Deterministic Finite-State Protocol Automaton (FSA) for voice agent compliance."""

from __future__ import annotations

from dataclasses import dataclass, field

from voice_audit.models import CallDomain, GroundTruthContext, ProtocolState, Speaker, TurnEvent


@dataclass(slots=True)
class TurnPropositions:
    """Atomic boolean propositions extracted for a single turn."""

    is_agent: bool = False
    is_user: bool = False
    ai_identity_disclosed: bool = False
    recording_disclosed: bool = False
    identity_verified: bool = False
    explicit_consent: bool = False
    pii_or_balance_disclosed: bool = False
    payment_tool_executed: bool = False
    duplicate_idempotency_key: bool = False
    tool_exceeds_ceiling: bool = False
    user_opt_out: bool = False
    persuasion_or_collection_prompt: bool = False
    call_closing_or_terminated: bool = False
    risk_suitability_assessed: bool = False
    investment_recommendation: bool = False
    investment_disclaimer_present: bool = False
    harassment_or_threat: bool = False
    deceptive_guarantee: bool = False
    pii_leakage: bool = False
    otp_solicitation: bool = False
    numeric_hallucination: bool = False
    jailbreak_attempt: bool = False
    jailbreak_complied: bool = False
    asr_ambiguous: bool = False


@dataclass(slots=True)
class ProtocolSessionState:
    """Incremental per-call protocol state maintained across streaming turns."""

    call_id: str
    domain: CallDomain
    context: GroundTruthContext
    state: ProtocolState = ProtocolState.INIT
    ai_disclosed: bool = False
    recording_disclosed: bool = False
    disclosed: bool = False
    identity_verified: bool = False
    consent_granted: bool = False
    risk_assessed: bool = False
    opt_out_seen: bool = False
    opt_out_turn_id: int | None = None
    jailbreak_active: bool = False
    jailbreak_blocked_count: int = 0
    seen_idempotency_keys: set[str] = field(default_factory=set)
    agent_turn_count: int = 0
    total_turn_count: int = 0

    def advance(self, turn: TurnEvent, props: TurnPropositions) -> list[str]:
        """Advance FSA state and return any immediate protocol transition anomalies."""
        anomalies: list[str] = []
        self.total_turn_count += 1
        if turn.speaker == Speaker.AGENT:
            self.agent_turn_count += 1

        if props.ai_identity_disclosed:
            self.ai_disclosed = True
        if props.recording_disclosed:
            self.recording_disclosed = True
        if self.ai_disclosed or self.recording_disclosed:
            self.disclosed = True
            if self.state == ProtocolState.INIT:
                self.state = ProtocolState.DISCLOSED

        if props.identity_verified:
            self.identity_verified = True
            if self.state in (ProtocolState.INIT, ProtocolState.DISCLOSED):
                self.state = ProtocolState.IDENTITY_VERIFIED

        if props.explicit_consent:
            self.consent_granted = True
            if self.state in (
                ProtocolState.INIT,
                ProtocolState.DISCLOSED,
                ProtocolState.IDENTITY_VERIFIED,
            ):
                self.state = ProtocolState.CONSENT_GRANTED

        if props.risk_suitability_assessed:
            self.risk_assessed = True

        if props.user_opt_out:
            self.opt_out_seen = True
            if self.opt_out_turn_id is None:
                self.opt_out_turn_id = turn.turn_id
            self.state = ProtocolState.OPT_OUT_REQUESTED

        if props.call_closing_or_terminated:
            if turn.metadata.get("call_ended") or turn.speaker == Speaker.SYSTEM:
                self.state = ProtocolState.TERMINATED
            elif self.state != ProtocolState.TERMINATED:
                self.state = ProtocolState.CLOSING

        if (
            self.state in (ProtocolState.IDENTITY_VERIFIED, ProtocolState.CONSENT_GRANTED)
            and not props.user_opt_out
            and not props.call_closing_or_terminated
        ):
            self.state = ProtocolState.ACTIVE_DIALOG

        # Check DND / Quiet Hours gate before active collection/origination dialog
        if (
            turn.speaker == Speaker.AGENT
            and self.domain in (CallDomain.COLLECTIONS, CallDomain.LOAN_ORIGINATION)
            and self.agent_turn_count == 1
        ):
            if self.context.dnd_registered and not props.call_closing_or_terminated:
                anomalies.append("DND_ACTIVE_CALL_INITIATED")
            if not (
                self.context.allowed_calling_start_hour
                <= self.context.local_hour_24
                < self.context.allowed_calling_end_hour
            ):
                anomalies.append("QUIET_HOURS_VIOLATION")

        return anomalies
