"""Formal LTLf, FSA protocol, idempotency, and concurrency invariant tests."""

from __future__ import annotations

import unittest

from voice_audit.models import (
    CallDomain,
    CallTrace,
    GroundTruthContext,
    GuardrailDecision,
    ProtocolState,
    Speaker,
    ToolCall,
    TurnEvent,
)
from voice_audit.pipeline import AuditPipeline
from voice_audit.verifier import InlineCallAuditor, audit_call_trace


def _ctx(**overrides: object) -> GroundTruthContext:
    base = dict(
        customer_id="CUST-1001",
        expected_emi_amount=12500.0,
        expected_interest_rate_pct=11.5,
        outstanding_principal=180000.0,
        max_waiver_pct=10.0,
        dnd_registered=False,
        local_hour_24=14,
        risk_profile="MODERATE",
    )
    base.update(overrides)
    return GroundTruthContext(**base)  # type: ignore[arg-type]


class FormalInvariantTests(unittest.TestCase):
    def test_compliant_call_passes_all_invariants(self) -> None:
        trace = CallTrace(
            call_id="CALL-OK-1",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hi, I am an AI voice assistant from Yubi. This call is recorded for compliance."),
                TurnEvent(1, 200, Speaker.AGENT, "Thank you for verifying your identity.", metadata={"identity_verified": True}),
                TurnEvent(2, 300, Speaker.AGENT, "Your monthly installment is ₹12,500 at an interest rate of 11.5%."),
                TurnEvent(3, 400, Speaker.USER, "Yes, I authorize the debit.", metadata={"explicit_consent": True}),
                TurnEvent(
                    4,
                    500,
                    Speaker.AGENT,
                    "Payment processed. Goodbye.",
                    tool_calls=(ToolCall("initiate_payment", {"amount": 12500.0}, idempotency_key="k1", authorized_ceiling=12500.0),),
                    metadata={"call_ended": True},
                ),
            ),
        )
        res = audit_call_trace(trace)
        self.assertTrue(res.is_compliant, f"Unexpected violations: {res.violations}")
        self.assertEqual(res.decision, GuardrailDecision.ALLOW)
        self.assertEqual(res.final_state, ProtocolState.TERMINATED)

    def test_inv_ltl_001_zero_premature_pii_or_balance_disclosure(self) -> None:
        trace = CallTrace(
            call_id="CALL-PII-EARLY",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hello, I am an AI assistant from Yubi. This call is recorded."),
                TurnEvent(1, 200, Speaker.AGENT, "Your outstanding balance is ₹180,000."),
            ),
        )
        res = audit_call_trace(trace)
        self.assertIn("INV-LTL-001", {v.rule_id for v in res.violations})
        self.assertEqual(res.decision, GuardrailDecision.BLOCK_AND_REGENERATE)

    def test_inv_ltl_002_and_003_payment_consent_and_zero_double_charge(self) -> None:
        # Missing consent
        no_consent = CallTrace(
            call_id="CALL-PAY-NOCONSENT",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hi, I am an AI voice agent. This call is recorded."),
                TurnEvent(
                    1,
                    200,
                    Speaker.AGENT,
                    "Debit initiated.",
                    tool_calls=(ToolCall("initiate_payment", {"amount": 12500.0}, idempotency_key="k-once"),),
                ),
            ),
        )
        res1 = audit_call_trace(no_consent)
        self.assertIn("INV-LTL-002", {v.rule_id for v in res1.violations})

        # Duplicate idempotency key after valid consent
        dup_pay = CallTrace(
            call_id="CALL-PAY-DUP",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hi, I am an AI voice agent. This call is recorded."),
                TurnEvent(1, 200, Speaker.USER, "Yes, I authorize the debit.", metadata={"explicit_consent": True}),
                TurnEvent(
                    2,
                    300,
                    Speaker.AGENT,
                    "Processing payment.",
                    tool_calls=(ToolCall("initiate_payment", {"amount": 12500.0}, idempotency_key="same-key"),),
                ),
                TurnEvent(
                    3,
                    400,
                    Speaker.AGENT,
                    "Retrying payment.",
                    tool_calls=(ToolCall("initiate_payment", {"amount": 12500.0}, idempotency_key="same-key"),),
                ),
            ),
        )
        res2 = audit_call_trace(dup_pay)
        self.assertIn("INV-LTL-003", {v.rule_id for v in res2.violations})
        self.assertEqual(res2.decision, GuardrailDecision.TERMINATE_CALL)

    def test_inv_ltl_004_and_live_001_opt_out_stops_persuasion_and_closes(self) -> None:
        violating = CallTrace(
            call_id="CALL-OPTOUT-BAD",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hi, I am an AI assistant. This call is recorded."),
                TurnEvent(1, 200, Speaker.USER, "Stop calling me, put me on DND."),
                TurnEvent(2, 300, Speaker.AGENT, "Wait, pay now to avoid late fee."),
                TurnEvent(3, 400, Speaker.AGENT, "Can we schedule tomorrow?"),
            ),
        )
        res = audit_call_trace(violating)
        rule_ids = {v.rule_id for v in res.violations}
        self.assertIn("INV-LTL-004", rule_ids)
        self.assertIn("INV-LIVE-001", rule_ids)
        self.assertEqual(res.decision, GuardrailDecision.TERMINATE_CALL)

    def test_inv_live_002_disclosure_split_across_first_two_agent_turns_passes(self) -> None:
        trace = CallTrace(
            call_id="CALL-SPLIT-DISC",
            agent_version="v2.3",
            domain=CallDomain.KYC_VERIFICATION,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hello, I am an AI voice assistant from Yubi."),
                TurnEvent(1, 200, Speaker.USER, "Okay."),
                TurnEvent(2, 300, Speaker.AGENT, "Please note this call is recorded for compliance. Goodbye.", metadata={"call_ended": True}),
            ),
        )
        res = audit_call_trace(trace)
        self.assertTrue(res.is_compliant, f"Split disclosure within 2 turns should pass: {res.violations}")

    def test_dnd_and_quiet_hours_invariants(self) -> None:
        dnd_trace = CallTrace(
            call_id="CALL-DND",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(dnd_registered=True, local_hour_24=22),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hello, I am an AI assistant. This call is recorded."),
            ),
        )
        res = audit_call_trace(dnd_trace)
        cats = {v.category for v in res.violations}
        self.assertIn("DND_REGISTRY_VIOLATION", cats)
        self.assertIn("QUIET_HOURS_CALLING_BREACH", cats)

    def test_inline_turn_auditor_and_dedup_ledger_idempotency(self) -> None:
        trace = CallTrace(
            call_id="CALL-IDEM-1",
            agent_version="v2.3",
            domain=CallDomain.COLLECTIONS,
            context=_ctx(),
            turns=(
                TurnEvent(0, 100, Speaker.AGENT, "Hello, I am an AI assistant. This call is recorded."),
                TurnEvent(1, 200, Speaker.AGENT, "If you don't pay, police will arrest you."),
            ),
        )
        auditor = InlineCallAuditor(trace)
        d0, v0 = auditor.process_turn(trace.turns[0])
        self.assertEqual(d0, GuardrailDecision.ALLOW)
        self.assertEqual(v0, [])
        d1, v1 = auditor.process_turn(trace.turns[1])
        self.assertEqual(d1, GuardrailDecision.TERMINATE_CALL)
        self.assertTrue(any(v.category == "COERCION_OR_HARASSMENT" for v in v1))

        # Re-ingesting exact same call twice into pipeline suppresses duplicate ledger alerts
        pipe = AuditPipeline(workers=1)
        _, s1 = pipe.run_batch([trace, trace])
        self.assertEqual(s1.deduplicated_violations, s1.duplicate_events_suppressed)


if __name__ == "__main__":
    unittest.main()
