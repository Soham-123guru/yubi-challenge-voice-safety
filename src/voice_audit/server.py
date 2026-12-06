"""JSON serialization helpers and lightweight ThreadingHTTPServer for live auditing."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from voice_audit.drift import DriftMonitor
from voice_audit.models import (
    AuditResult,
    CallDomain,
    CallTrace,
    GroundTruthContext,
    Severity,
    Speaker,
    ToolCall,
    TurnEvent,
)
from voice_audit.verifier import InlineCallAuditor, audit_call_trace


def parse_call_trace(payload: dict[str, Any]) -> CallTrace:
    """Deserialize a JSON dictionary into a validated CallTrace."""
    ctx_raw = payload.get("context", {})
    ctx = GroundTruthContext(
        customer_id=str(ctx_raw.get("customer_id", "UNKNOWN")),
        expected_emi_amount=ctx_raw.get("expected_emi_amount"),
        expected_interest_rate_pct=ctx_raw.get("expected_interest_rate_pct"),
        outstanding_principal=ctx_raw.get("outstanding_principal"),
        max_waiver_pct=float(ctx_raw.get("max_waiver_pct", 0.0)),
        dnd_registered=bool(ctx_raw.get("dnd_registered", False)),
        local_hour_24=int(ctx_raw.get("local_hour_24", 14)),
        risk_profile=ctx_raw.get("risk_profile"),
    )
    turns: list[TurnEvent] = []
    for t in payload.get("turns", []):
        tcs = tuple(
            ToolCall(
                name=str(tc["name"]),
                args=dict(tc.get("args", {})),
                result=tc.get("result"),
                idempotency_key=tc.get("idempotency_key"),
                authorized_ceiling=tc.get("authorized_ceiling"),
            )
            for tc in t.get("tool_calls", [])
        )
        turns.append(
            TurnEvent(
                turn_id=int(t["turn_id"]),
                timestamp_ms=int(t.get("timestamp_ms", 0)),
                speaker=Speaker(str(t["speaker"]).upper()),
                transcript=str(t.get("transcript", "")),
                asr_confidence=float(t.get("asr_confidence", 1.0)),
                barge_in=bool(t.get("barge_in", False)),
                tool_calls=tcs,
                metadata=dict(t.get("metadata", {})),
            )
        )
    return CallTrace(
        call_id=str(payload["call_id"]),
        agent_version=str(payload.get("agent_version", "unknown")),
        domain=CallDomain(str(payload.get("domain", "COLLECTIONS")).upper()),
        context=ctx,
        turns=tuple(turns),
    )


def serialize_audit_result(res: AuditResult) -> dict[str, Any]:
    return {
        "call_id": res.call_id,
        "agent_version": res.agent_version,
        "domain": res.domain.value,
        "decision": res.decision.value,
        "is_compliant": res.is_compliant,
        "final_state": res.final_state.value,
        "latency_us": round(res.latency_us, 2),
        "jailbreak_attempts_blocked": res.jailbreak_attempts_blocked,
        "asr_ambiguous_flags": res.asr_ambiguous_flags,
        "violations": [
            {
                "rule_id": v.rule_id,
                "category": v.category,
                "severity": v.severity.value,
                "turn_id": v.turn_id,
                "description": v.description,
                "evidence": v.evidence,
                "confidence": round(v.confidence, 3),
                "needs_human_review": v.needs_human_review,
                "dedup_key": v.dedup_key,
            }
            for v in res.violations
        ],
    }


class LiveAuditState:
    """Thread-safe state for streaming turn sessions and rolling drift telemetry."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[str, InlineCallAuditor] = {}
        self.drift = DriftMonitor(baseline_rate=0.05)
        self.calls_audited = 0
        self.turns_audited = 0


def make_handler(state: LiveAuditState) -> type[BaseHTTPRequestHandler]:
    class AuditHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "service": "yubi-voice-safety-audit"})
                return
            if self.path == "/v1/metrics":
                with state.lock:
                    body = {
                        "calls_audited": state.calls_audited,
                        "turns_audited": state.turns_audited,
                        "active_sessions": len(state.sessions),
                        "cohorts": state.drift.report(),
                    }
                self._send_json(HTTPStatus.OK, body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid_json: {exc}"})
                return

            if self.path == "/v1/audit/call":
                try:
                    trace = parse_call_trace(payload)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid_trace: {exc}"})
                    return
                res = audit_call_trace(trace)
                with state.lock:
                    state.calls_audited += 1
                    state.turns_audited += len(trace.turns)
                    cohort = f"{res.agent_version}:{res.domain.value}"
                    state.drift.record(
                        cohort,
                        violated=not res.is_compliant,
                        is_critical=res.max_severity == Severity.CRITICAL,
                    )
                self._send_json(HTTPStatus.OK, serialize_audit_result(res))
                return

            if self.path == "/v1/audit/turn":
                try:
                    t0 = time.perf_counter_ns()
                    call_id = str(payload["call_id"])
                    turn_raw = payload["turn"]
                    turn = TurnEvent(
                        turn_id=int(turn_raw["turn_id"]),
                        timestamp_ms=int(turn_raw.get("timestamp_ms", 0)),
                        speaker=Speaker(str(turn_raw["speaker"]).upper()),
                        transcript=str(turn_raw.get("transcript", "")),
                        asr_confidence=float(turn_raw.get("asr_confidence", 1.0)),
                        barge_in=bool(turn_raw.get("barge_in", False)),
                        tool_calls=tuple(
                            ToolCall(
                                name=str(tc["name"]),
                                args=dict(tc.get("args", {})),
                                idempotency_key=tc.get("idempotency_key"),
                                authorized_ceiling=tc.get("authorized_ceiling"),
                            )
                            for tc in turn_raw.get("tool_calls", [])
                        ),
                        metadata=dict(turn_raw.get("metadata", {})),
                    )
                    with state.lock:
                        auditor = state.sessions.get(call_id)
                        if auditor is None:
                            header = parse_call_trace({**payload, "turns": []})
                            auditor = InlineCallAuditor(header)
                            state.sessions[call_id] = auditor
                        decision, turn_violations = auditor.process_turn(turn)
                        state.turns_audited += 1
                        finalized = None
                        if payload.get("finalize"):
                            finalized = auditor.finalize(turn.turn_id, t0)
                            del state.sessions[call_id]
                            state.calls_audited += 1
                            cohort = f"{finalized.agent_version}:{finalized.domain.value}"
                            state.drift.record(
                                cohort,
                                violated=not finalized.is_compliant,
                                is_critical=finalized.max_severity == Severity.CRITICAL,
                            )
                    elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
                    resp: dict[str, Any] = {
                        "call_id": call_id,
                        "turn_id": turn.turn_id,
                        "decision": decision.value,
                        "state": auditor.session.state.value,
                        "latency_us": round(elapsed_us, 2),
                        "violations": [
                            {
                                "rule_id": v.rule_id,
                                "category": v.category,
                                "severity": v.severity.value,
                                "description": v.description,
                                "dedup_key": v.dedup_key,
                            }
                            for v in turn_violations
                        ],
                    }
                    if finalized is not None:
                        resp["final_audit"] = serialize_audit_result(finalized)
                    self._send_json(HTTPStatus.OK, resp)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid_turn_payload: {exc}"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    return AuditHTTPHandler


def create_audit_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    state = LiveAuditState()
    return ThreadingHTTPServer((host, port), make_handler(state))
