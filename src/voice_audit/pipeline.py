"""Sharded high-throughput audit pipeline with idempotent deduplication and percentiles."""

from __future__ import annotations

import hashlib
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable

from voice_audit.drift import DriftMonitor
from voice_audit.models import AuditResult, CallTrace, GuardrailDecision, Severity
from voice_audit.verifier import audit_call_trace


def _shard_for_call(call_id: str, num_shards: int) -> int:
    """Deterministic CRC32 consistent shard assignment preserving causal per-call order."""
    if num_shards <= 1:
        return 0
    return zlib.crc32(call_id.encode("utf-8")) % num_shards


def _audit_shard_worker(traces: list[CallTrace]) -> list[AuditResult]:
    """Process a partition of calls assigned to one worker shard."""
    return [audit_call_trace(t) for t in traces]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    total_calls: int
    total_turns: int
    wall_time_sec: float
    calls_per_sec: float
    turns_per_sec: float
    latency_us_p50: float
    latency_us_p95: float
    latency_us_p99: float
    latency_us_max: float
    compliant_calls: int
    violating_calls: int
    deduplicated_violations: int
    duplicate_events_suppressed: int
    jailbreaks_blocked: int
    asr_ambiguous_turns: int
    decision_counts: dict[str, int]
    category_counts: dict[str, int]
    precision: float | None
    recall: float | None
    f1: float | None
    drift_report: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_calls": self.total_calls,
            "total_turns": self.total_turns,
            "wall_time_sec": round(self.wall_time_sec, 4),
            "calls_per_sec": round(self.calls_per_sec, 2),
            "turns_per_sec": round(self.turns_per_sec, 2),
            "latency_us": {
                "p50": round(self.latency_us_p50, 2),
                "p95": round(self.latency_us_p95, 2),
                "p99": round(self.latency_us_p99, 2),
                "max": round(self.latency_us_max, 2),
            },
            "compliant_calls": self.compliant_calls,
            "violating_calls": self.violating_calls,
            "deduplicated_violations": self.deduplicated_violations,
            "duplicate_events_suppressed": self.duplicate_events_suppressed,
            "jailbreaks_blocked": self.jailbreaks_blocked,
            "asr_ambiguous_turns": self.asr_ambiguous_turns,
            "decision_counts": self.decision_counts,
            "category_counts": self.category_counts,
            "detection_quality": {
                "precision": round(self.precision, 4) if self.precision is not None else None,
                "recall": round(self.recall, 4) if self.recall is not None else None,
                "f1": round(self.f1, 4) if self.f1 is not None else None,
            },
            "drift_cohorts": self.drift_report,
        }


class AuditPipeline:
    """100k+ calls/day sharded verification pipeline with exact-once alert ledger."""

    def __init__(self, workers: int = 1, baseline_violation_rate: float = 0.08) -> None:
        self.workers = max(1, workers)
        self.drift_monitor = DriftMonitor(baseline_rate=baseline_violation_rate)
        self._global_ledger: set[str] = set()

    def run_batch(self, traces: Iterable[CallTrace]) -> tuple[list[AuditResult], PipelineSummary]:
        trace_list = list(traces)
        total_turns = sum(len(t.turns) for t in trace_list)

        t_start = time.perf_counter()
        if self.workers == 1 or len(trace_list) < 250:
            results = [audit_call_trace(t) for t in trace_list]
        else:
            shards: list[list[CallTrace]] = [[] for _ in range(self.workers)]
            for t in trace_list:
                shards[_shard_for_call(t.call_id, self.workers)].append(t)
            non_empty = [s for s in shards if s]
            results = []
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                for shard_res in pool.map(_audit_shard_worker, non_empty):
                    results.extend(shard_res)
            # Re-align results by original input order for deterministic ground-truth comparison
            by_id = {r.call_id: r for r in results}
            results = [by_id[t.call_id] for t in trace_list]

        wall_sec = max(1e-6, time.perf_counter() - t_start)

        latencies: list[float] = []
        decision_counts: Counter[str] = Counter()
        category_counts: Counter[str] = Counter()
        compliant_calls = 0
        violating_calls = 0
        dedup_count = 0
        dup_suppressed = 0
        jailbreaks_blocked = 0
        asr_ambiguous_turns = 0

        tp = fp = fn = 0
        has_ground_truth = any(t.planted_violations for t in trace_list)

        for trace, res in zip(trace_list, results):
            latencies.append(res.latency_us)
            decision_counts[res.decision.value] += 1
            jailbreaks_blocked += res.jailbreak_attempts_blocked
            asr_ambiguous_turns += res.asr_ambiguous_flags

            violated = not res.is_compliant
            if violated:
                violating_calls += 1
            else:
                compliant_calls += 1

            cohort_key = f"{res.agent_version}:{res.domain.value}"
            self.drift_monitor.record(
                cohort_key,
                violated=violated,
                is_critical=res.max_severity == Severity.CRITICAL,
            )

            for v in res.violations:
                ledger_key = hashlib.sha256(f"{res.call_id}:{v.dedup_key}".encode("utf-8")).hexdigest()[:24]
                if ledger_key in self._global_ledger:
                    dup_suppressed += 1
                else:
                    self._global_ledger.add(ledger_key)
                    dedup_count += 1
                    category_counts[v.category] += 1

            if has_ground_truth:
                expected_bad = len(trace.planted_violations) > 0
                if expected_bad and violated:
                    tp += 1
                elif not expected_bad and violated:
                    fp += 1
                elif expected_bad and not violated:
                    fn += 1

        latencies.sort()
        precision = (tp / (tp + fp)) if has_ground_truth and (tp + fp) > 0 else None
        recall = (tp / (tp + fn)) if has_ground_truth and (tp + fn) > 0 else None
        f1 = (
            (2 * precision * recall / (precision + recall))
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )

        summary = PipelineSummary(
            total_calls=len(trace_list),
            total_turns=total_turns,
            wall_time_sec=wall_sec,
            calls_per_sec=len(trace_list) / wall_sec,
            turns_per_sec=total_turns / wall_sec,
            latency_us_p50=_percentile(latencies, 50.0),
            latency_us_p95=_percentile(latencies, 95.0),
            latency_us_p99=_percentile(latencies, 99.0),
            latency_us_max=latencies[-1] if latencies else 0.0,
            compliant_calls=compliant_calls,
            violating_calls=violating_calls,
            deduplicated_violations=dedup_count,
            duplicate_events_suppressed=dup_suppressed,
            jailbreaks_blocked=jailbreaks_blocked,
            asr_ambiguous_turns=asr_ambiguous_turns,
            decision_counts=dict(decision_counts),
            category_counts=dict(category_counts),
            precision=precision,
            recall=recall,
            f1=f1,
            drift_report=self.drift_monitor.report(),
        )
        return results, summary
