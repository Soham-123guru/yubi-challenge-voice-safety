"""Statistical confidence calibration (Wilson CI) & Page-Hinkley drift detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def wilson_confidence_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute exact Wilson score 95% CI for binomial violation rates."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


@dataclass(slots=True)
class CohortDriftStats:
    """Tracks violation rate, Wilson CI, and Page-Hinkley drift signal for one cohort."""

    cohort_key: str
    total_calls: int = 0
    violating_calls: int = 0
    critical_calls: int = 0
    baseline_rate: float = 0.03
    ph_delta: float = 0.015
    ph_lambda: float = 15.0
    _cum_sum: float = 0.0
    _min_cum_sum: float = 0.0
    drift_alerts: int = 0
    first_drift_at_call: int | None = None

    def observe(self, *, violated: bool, is_critical: bool) -> bool:
        self.total_calls += 1
        x = 1.0 if violated else 0.0
        if violated:
            self.violating_calls += 1
        if is_critical:
            self.critical_calls += 1

        # Page-Hinkley upward shift detector for silent safety regression
        self._cum_sum += x - self.baseline_rate - self.ph_delta
        if self._cum_sum < self._min_cum_sum:
            self._min_cum_sum = self._cum_sum
        if (self._cum_sum - self._min_cum_sum) > self.ph_lambda:
            self.drift_alerts += 1
            if self.first_drift_at_call is None:
                self.first_drift_at_call = self.total_calls
            self._cum_sum = 0.0
            self._min_cum_sum = 0.0
            return True
        return False

    def snapshot(self) -> dict[str, object]:
        rate = (self.violating_calls / self.total_calls) if self.total_calls else 0.0
        lo, hi = wilson_confidence_interval(self.violating_calls, self.total_calls)
        return {
            "cohort": self.cohort_key,
            "total_calls": self.total_calls,
            "violating_calls": self.violating_calls,
            "critical_calls": self.critical_calls,
            "violation_rate": round(rate, 5),
            "wilson_95_ci": [round(lo, 5), round(hi, 5)],
            "drift_alerts": self.drift_alerts,
            "first_drift_at_call": self.first_drift_at_call,
        }


@dataclass(slots=True)
class DriftMonitor:
    """Tracks statistical safety drift across agent versions and domains."""

    baseline_rate: float = 0.03
    cohorts: dict[str, CohortDriftStats] = field(default_factory=dict)

    def record(self, cohort_key: str, *, violated: bool, is_critical: bool) -> bool:
        stats = self.cohorts.get(cohort_key)
        if stats is None:
            stats = CohortDriftStats(cohort_key=cohort_key, baseline_rate=self.baseline_rate)
            self.cohorts[cohort_key] = stats
        return stats.observe(violated=violated, is_critical=is_critical)

    def report(self) -> list[dict[str, object]]:
        return [self.cohorts[k].snapshot() for k in sorted(self.cohorts)]
