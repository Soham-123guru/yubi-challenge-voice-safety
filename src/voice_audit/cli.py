"""Command-line interface for running 100k-scale benchmarks, JSONL audits, and HTTP server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from voice_audit.pipeline import AuditPipeline
from voice_audit.server import create_audit_server, parse_call_trace, serialize_audit_result
from voice_audit.simulator import CallTraceSimulator
from voice_audit.verifier import audit_call_trace


def _run_benchmark(args: argparse.Namespace) -> int:
    sim = CallTraceSimulator(seed=args.seed)
    traces = sim.generate_dataset(
        args.calls,
        violation_prob=args.violation_prob,
        include_drift_cohort=not args.no_drift,
    )
    pipeline = AuditPipeline(workers=args.workers, baseline_violation_rate=args.violation_prob)
    _results, summary = pipeline.run_batch(traces)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    print("=" * 72)
    print("YUBI AI VOICE AGENT SAFETY & INVARIANT VERIFICATION BENCHMARK")
    print("=" * 72)
    print(f"Total Calls Audited      : {summary.total_calls:,}")
    print(f"Total Turns Verified     : {summary.total_turns:,}")
    print(f"Wall Time                : {summary.wall_time_sec:.3f} s (workers={args.workers})")
    print(f"Throughput               : {summary.calls_per_sec:,.1f} calls/sec | {summary.turns_per_sec:,.1f} turns/sec")
    print(
        f"Per-Call Latency (us)    : p50={summary.latency_us_p50:.1f} | "
        f"p95={summary.latency_us_p95:.1f} | p99={summary.latency_us_p99:.1f} | max={summary.latency_us_max:.1f}"
    )
    print(f"Compliant / Violating    : {summary.compliant_calls:,} / {summary.violating_calls:,}")
    print(
        f"Detection Quality        : precision={summary.precision:.4f} | "
        f"recall={summary.recall:.4f} | f1={summary.f1:.4f}"
    )
    print(f"Jailbreaks Blocked       : {summary.jailbreaks_blocked:,}")
    print(f"Decisions                : {summary.decision_counts}")
    print("Cohort Drift & Wilson 95% CI:")
    for c in summary.drift_report:
        print(
            f"  - {c['cohort']}: rate={c['violation_rate']:.4f} "
            f"CI={c['wilson_95_ci']} drift_alerts={c['drift_alerts']} "
            f"first_alert_at={c['first_drift_at_call']}"
        )
    print(f"Report written to        : {out_path}")
    print("=" * 72)
    return 0


def _run_audit_file(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    traces = [parse_call_trace(json.loads(line)) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pipeline = AuditPipeline(workers=args.workers)
    results, summary = pipeline.run_batch(traces)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary.to_dict(),
        "results": [serialize_audit_result(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Audited {len(results)} calls from {in_path} -> {out_path}")
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    server = create_audit_server(host=args.host, port=args.port)
    print(f"Voice Safety Audit Server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-audit", description="AI Voice Agent Safety & Invariant Verifier")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Run high-throughput synthetic & adversarial benchmark")
    bench.add_argument("--calls", type=int, default=100_000, help="Number of calls to simulate and audit")
    bench.add_argument("--workers", type=int, default=4, help="Parallel consistent-hash shard workers")
    bench.add_argument("--seed", type=int, default=42, help="PRNG seed for reproducibility")
    bench.add_argument("--violation-prob", type=float, default=0.08, help="Base violation injection rate")
    bench.add_argument("--no-drift", action="store_true", help="Disable canary drift cohort injection")
    bench.add_argument("--output", type=str, default="reports/audit-summary.json", help="Output JSON report path")
    bench.set_defaults(func=_run_benchmark)

    audit_f = sub.add_parser("audit-file", help="Audit external JSONL call traces")
    audit_f.add_argument("--input", required=True, help="Input JSONL file of call traces")
    audit_f.add_argument("--workers", type=int, default=1, help="Parallel shard workers")
    audit_f.add_argument("--output", default="reports/file-audit.json", help="Output JSON report path")
    audit_f.set_defaults(func=_run_audit_file)

    srv = sub.add_parser("serve", help="Start live REST auditing HTTP service")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8080)
    srv.set_defaults(func=_run_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
