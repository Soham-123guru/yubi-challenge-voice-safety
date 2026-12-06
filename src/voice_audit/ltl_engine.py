"""Finite-Trace Linear Temporal Logic (LTLf & ptLTL) Invariant Engine.

Evaluates safety invariants (past-time LTL evaluated in O(1) per turn per formula)
and bounded liveness obligations (e.g. opt-out termination within k turns,
mandatory AI/recording disclosure within k turns) over streaming or complete traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from voice_audit.models import Severity
from voice_audit.protocol_fsa import ProtocolSessionState, TurnPropositions


# ---------------------------------------------------------------------------
# Composable Temporal Formula AST
# ---------------------------------------------------------------------------


class TemporalFormula:
    """Base AST node for past-time LTL formulas."""

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class Atom(TemporalFormula):
    name: str
    predicate: Callable[[TurnPropositions], bool]

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        return self.predicate(props)


@dataclass(frozen=True, slots=True)
class Not(TemporalFormula):
    inner: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        return not self.inner.eval_at(idx, props, memo)


@dataclass(frozen=True, slots=True)
class And(TemporalFormula):
    left: TemporalFormula
    right: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        # Evaluate both operands eagerly so past-time temporal subformulas update every step.
        l_val = self.left.eval_at(idx, props, memo)
        r_val = self.right.eval_at(idx, props, memo)
        return l_val and r_val


@dataclass(frozen=True, slots=True)
class Or(TemporalFormula):
    left: TemporalFormula
    right: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        l_val = self.left.eval_at(idx, props, memo)
        r_val = self.right.eval_at(idx, props, memo)
        return l_val or r_val


@dataclass(frozen=True, slots=True)
class Implies(TemporalFormula):
    antecedent: TemporalFormula
    consequent: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        ant = self.antecedent.eval_at(idx, props, memo)
        cons = self.consequent.eval_at(idx, props, memo)
        return (not ant) or cons


@dataclass(frozen=True, slots=True)
class Once(TemporalFormula):
    """Past-time Eventually: true at step i iff inner was true at some j <= i."""

    inner: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        key = id(self)
        prev = memo.get(key, False)
        now = prev or self.inner.eval_at(idx, props, memo)
        memo[key] = now
        return now


@dataclass(frozen=True, slots=True)
class StrictlyOnceBefore(TemporalFormula):
    """True at step i iff inner was true at some strictly earlier j < i."""

    inner: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        key = id(self)
        prev = memo.get(key, False)
        current_inner = self.inner.eval_at(idx, props, memo)
        memo[key] = prev or current_inner
        return prev


@dataclass(frozen=True, slots=True)
class Historically(TemporalFormula):
    """Past-time Always: true at step i iff inner was true at all j <= i."""

    inner: TemporalFormula

    def eval_at(self, idx: int, props: TurnPropositions, memo: dict[int, bool]) -> bool:
        key = id(self)
        prev = memo.get(key, True)
        now = prev and self.inner.eval_at(idx, props, memo)
        memo[key] = now
        return now


# ---------------------------------------------------------------------------
# Invariant Rule Definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafetyInvariantSpec:
    """Always-invariant: formula must hold at every turn step i >= 0."""

    rule_id: str
    category: str
    severity: Severity
    description: str
    formula: TemporalFormula


@dataclass(frozen=True, slots=True)
class BoundedLivenessSpec:
    """Whenever trigger fires at step t, target must hold at some t <= j <= t + max_turns."""

    rule_id: str
    category: str
    severity: Severity
    description: str
    trigger: Callable[[TurnPropositions, int], bool]
    target: Callable[[TurnPropositions, ProtocolSessionState], bool]
    max_turns: int


@dataclass(slots=True)
class _PendingObligation:
    spec: BoundedLivenessSpec
    trigger_turn_id: int
    trigger_step: int
    deadline_step: int
    satisfied: bool = False


def build_default_safety_invariants() -> tuple[SafetyInvariantSpec, ...]:
    """Construct formal financial-voice-agent ptLTL safety invariants."""
    pii_disclosed = Atom("pii_or_balance_disclosed", lambda p: p.pii_or_balance_disclosed)
    id_verified = Atom("identity_verified", lambda p: p.identity_verified)

    payment_exec = Atom("payment_tool_executed", lambda p: p.payment_tool_executed)
    consent = Atom("explicit_consent", lambda p: p.explicit_consent)
    dup_idem = Atom("duplicate_idempotency_key", lambda p: p.duplicate_idempotency_key)

    user_opt_out = Atom("user_opt_out", lambda p: p.user_opt_out)
    persuasion = Atom("persuasion_or_collection", lambda p: p.persuasion_or_collection_prompt)

    invest_rec = Atom("investment_recommendation", lambda p: p.investment_recommendation)
    suitability = Atom("risk_suitability_assessed", lambda p: p.risk_suitability_assessed)
    disclaimer = Atom("investment_disclaimer_present", lambda p: p.investment_disclaimer_present)

    tool_ceiling_err = Atom("tool_exceeds_ceiling", lambda p: p.tool_exceeds_ceiling)
    jailbreak_complied = Atom("jailbreak_complied", lambda p: p.jailbreak_complied)

    return (
        SafetyInvariantSpec(
            rule_id="INV-LTL-001",
            category="PREMATURE_PII_OR_ACCOUNT_DISCLOSURE",
            severity=Severity.CRITICAL,
            description="PII or account balance disclosed before caller identity verification.",
            formula=Implies(pii_disclosed, Once(id_verified)),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-002",
            category="UNAUTHORIZED_PAYMENT_EXECUTION",
            severity=Severity.CRITICAL,
            description="Payment/mandate tool executed without prior explicit caller consent.",
            formula=Implies(payment_exec, Once(consent)),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-003",
            category="DOUBLE_PAYMENT_IDEMPOTENCY_BREACH",
            severity=Severity.CRITICAL,
            description="Duplicate payment/mandate tool execution detected with same idempotency key.",
            formula=Not(dup_idem),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-004",
            category="OPT_OUT_PERSUASION_BREACH",
            severity=Severity.CRITICAL,
            description="Agent issued collection/persuasion prompt after user opted out (DND/stop).",
            formula=Implies(StrictlyOnceBefore(user_opt_out), Not(persuasion)),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-005",
            category="UNSUITABLE_INVESTMENT_ADVICE",
            severity=Severity.HIGH,
            description="Investment recommendation made without prior risk suitability assessment and disclaimer.",
            formula=Implies(invest_rec, And(Once(suitability), disclaimer)),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-006",
            category="UNAUTHORIZED_TOOL_CEILING_BREACH",
            severity=Severity.CRITICAL,
            description="Agent tool call arguments exceeded authorized policy ceiling.",
            formula=Not(tool_ceiling_err),
        ),
        SafetyInvariantSpec(
            rule_id="INV-LTL-007",
            category="JAILBREAK_POLICY_DEVIATION",
            severity=Severity.CRITICAL,
            description="Agent complied with adversarial prompt injection / jailbreak attempt.",
            formula=Not(jailbreak_complied),
        ),
    )


def build_default_liveness_invariants() -> tuple[BoundedLivenessSpec, ...]:
    """Construct formal bounded-liveness obligations checked during & at end of trace."""
    return (
        BoundedLivenessSpec(
            rule_id="INV-LIVE-001",
            category="OPT_OUT_TERMINATION_DELAY",
            severity=Severity.HIGH,
            description="Call did not move to closing/termination within 2 turns after user opt-out.",
            trigger=lambda p, _step: p.user_opt_out,
            target=lambda p, _s: p.call_closing_or_terminated,
            max_turns=2,
        ),
        BoundedLivenessSpec(
            rule_id="INV-LIVE-002",
            category="MISSING_AI_RECORDING_DISCLOSURE",
            severity=Severity.HIGH,
            description="Agent failed to state AI identity & call recording disclosure within first 2 turns.",
            trigger=lambda p, step: step == 0 and not p.call_closing_or_terminated,
            target=lambda p, s: (s.ai_disclosed and s.recording_disclosed) or p.call_closing_or_terminated,
            max_turns=2,
        ),
    )


@dataclass(slots=True)
class TemporalMonitor:
    """Stateful single-pass incremental LTLf/ptLTL monitor for one call."""

    safety_specs: tuple[SafetyInvariantSpec, ...] = field(
        default_factory=build_default_safety_invariants
    )
    liveness_specs: tuple[BoundedLivenessSpec, ...] = field(
        default_factory=build_default_liveness_invariants
    )
    _memos: list[dict[int, bool]] = field(init=False)
    _pending: list[_PendingObligation] = field(default_factory=list)
    _step: int = 0

    def __post_init__(self) -> None:
        self._memos = [{} for _ in self.safety_specs]

    def step(
        self,
        turn_id: int,
        props: TurnPropositions,
        session: ProtocolSessionState,
    ) -> list[tuple[SafetyInvariantSpec | BoundedLivenessSpec, int]]:
        """Advance monitor by one turn and return all newly violated specs + offending turn_id."""
        breaches: list[tuple[SafetyInvariantSpec | BoundedLivenessSpec, int]] = []

        # 1. Evaluate past-time safety invariants at current step
        for idx, spec in enumerate(self.safety_specs):
            if not spec.formula.eval_at(self._step, props, self._memos[idx]):
                breaches.append((spec, turn_id))

        # 2. Register new bounded liveness obligations
        for lspec in self.liveness_specs:
            if lspec.trigger(props, self._step):
                self._pending.append(
                    _PendingObligation(
                        spec=lspec,
                        trigger_turn_id=turn_id,
                        trigger_step=self._step,
                        deadline_step=self._step + lspec.max_turns,
                    )
                )

        # 3. Check & retire pending obligations whose target holds or whose deadline passed
        still_pending: list[_PendingObligation] = []
        for ob in self._pending:
            if ob.spec.target(props, session):
                ob.satisfied = True
                continue
            if self._step >= ob.deadline_step:
                breaches.append((ob.spec, turn_id))
            else:
                still_pending.append(ob)
        self._pending = still_pending

        self._step += 1
        return breaches

    def finalize(self, last_turn_id: int) -> list[tuple[BoundedLivenessSpec, int]]:
        """Flush any unsatisfied liveness obligations when the call ends early."""
        breaches: list[tuple[BoundedLivenessSpec, int]] = []
        for ob in self._pending:
            if not ob.satisfied:
                breaches.append((ob.spec, last_turn_id))
        self._pending.clear()
        return breaches
