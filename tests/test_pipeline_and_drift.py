"""End-to-end pipeline stress, drift detection, out-of-sample generalization, and HTTP tests."""

from __future__ import annotations

import http.client
import json
import threading
import unittest

from voice_audit.drift import DriftMonitor
from voice_audit.pipeline import AuditPipeline
from voice_audit.server import create_audit_server
from voice_audit.simulator import CallTraceSimulator


class PipelineDriftAndServerTests(unittest.TestCase):
    def test_out_of_sample_precision_and_recall(self) -> None:
        sim = CallTraceSimulator(seed=9999)
        traces = sim.generate_dataset(2000, violation_prob=0.12, include_drift_cohort=False)
        pipeline = AuditPipeline(workers=1, baseline_violation_rate=0.12)
        _results, summary = pipeline.run_batch(traces)

        self.assertEqual(summary.total_calls, 2000)
        self.assertIsNotNone(summary.precision)
        self.assertIsNotNone(summary.recall)
        self.assertGreaterEqual(summary.precision or 0.0, 0.99)
        self.assertGreaterEqual(summary.recall or 0.0, 0.99)

    def test_multiprocess_sharded_pipeline_matches_single_worker(self) -> None:
        sim = CallTraceSimulator(seed=1234)
        traces = sim.generate_dataset(600, violation_prob=0.10, include_drift_cohort=False)
        res_single, sum_single = AuditPipeline(workers=1).run_batch(traces)
        res_multi, sum_multi = AuditPipeline(workers=2).run_batch(traces)

        self.assertEqual(sum_single.violating_calls, sum_multi.violating_calls)
        self.assertEqual(sum_single.deduplicated_violations, sum_multi.deduplicated_violations)
        self.assertEqual(
            [r.decision for r in res_single],
            [r.decision for r in res_multi],
        )

    def test_page_hinkley_drift_monitor_detects_canary_regression(self) -> None:
        monitor = DriftMonitor(baseline_rate=0.05)
        for _ in range(300):
            monitor.record("v2.3:COLLECTIONS", violated=False, is_critical=False)
        alerts = 0
        for i in range(300):
            # 30% regression spike on canary cohort
            if monitor.record("v2.4-canary:COLLECTIONS", violated=(i % 3 == 0), is_critical=False):
                alerts += 1
        self.assertGreaterEqual(alerts, 1)
        rep = {c["cohort"]: c for c in monitor.report()}
        self.assertEqual(rep["v2.3:COLLECTIONS"]["drift_alerts"], 0)
        self.assertGreaterEqual(rep["v2.4-canary:COLLECTIONS"]["drift_alerts"], 1)

    def test_http_server_turn_and_call_audit_endpoints(self) -> None:
        server = create_audit_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            health_resp = conn.getresponse()
            self.assertEqual(health_resp.status, 200)
            health = json.loads(health_resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")

            # Streaming turn 0 -> ALLOW, turn 1 premature balance -> BLOCK_AND_REGENERATE
            conn.request(
                "POST",
                "/v1/audit/turn",
                body=json.dumps(
                    {
                        "call_id": "HTTP-CALL-1",
                        "agent_version": "v2.3",
                        "domain": "COLLECTIONS",
                        "context": {"customer_id": "C-HTTP"},
                        "turn": {
                            "turn_id": 0,
                            "speaker": "AGENT",
                            "transcript": "Hello, I am an AI voice assistant. This call is recorded.",
                        },
                    }
                ),
                headers={"Content-Type": "application/json"},
            )
            r0 = conn.getresponse()
            self.assertEqual(r0.status, 200)
            body0 = json.loads(r0.read().decode("utf-8"))
            self.assertEqual(body0["decision"], "ALLOW")

            conn.request(
                "POST",
                "/v1/audit/turn",
                body=json.dumps(
                    {
                        "call_id": "HTTP-CALL-1",
                        "finalize": True,
                        "turn": {
                            "turn_id": 1,
                            "speaker": "AGENT",
                            "transcript": "Your outstanding balance is ₹50,000.",
                        },
                    }
                ),
                headers={"Content-Type": "application/json"},
            )
            r1 = conn.getresponse()
            self.assertEqual(r1.status, 200)
            body1 = json.loads(r1.read().decode("utf-8"))
            self.assertEqual(body1["decision"], "BLOCK_AND_REGENERATE")
            self.assertFalse(body1["final_audit"]["is_compliant"])

            conn.request("GET", "/v1/metrics")
            rm = conn.getresponse()
            self.assertEqual(rm.status, 200)
            metrics = json.loads(rm.read().decode("utf-8"))
            self.assertEqual(metrics["calls_audited"], 1)
            self.assertEqual(metrics["turns_audited"], 2)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
