# Yubi Engineering Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

A deterministic, formal-methods-backed safety auditing and invariant verification framework capable of continuously auditing **100,000+ autonomous financial voice agent calls/day** in real time (pre-TTS inline guardrails) and asynchronously across streaming/batch traces.

## Architectural Execution Flow

```text
  Voice Turn / Call Trace (CLI JSONL / HTTP Stream / Synthetic 100k Stress)
         │
         ▼
  [1] Policy, PII & Grounding Extractor (O(N) Aho-Corasick + Regex + Checksums)
      ├─ Luhn (PCI card) & Verhoeff (Aadhaar) checksum validation + PAN detection
      ├─ Clause-local negation guard ("never ask for OTP" != violation)
      ├─ Numeric & spoken-word grounding ("twelve point five percent" vs LMS)
      └─ ASR-confidence ambiguity gating (< 0.60 routes borderline hits to review)
         │
         ▼
  [2] Deterministic Finite-State Protocol Automaton (FSA)
      └─ INIT -> DISCLOSED -> IDENTITY_VERIFIED -> CONSENT_GRANTED -> ACTIVE -> CLOSED
         + DND Registry & Quiet-Hours (08:00-19:00 local) boundary gates
         │
         ▼
  [3] Single-Pass LTLf & ptLTL Temporal Invariant Monitor
      ├─ INV-LTL-001: □(pii_or_balance_disclosed → ◇⁻ identity_verified)
      ├─ INV-LTL-002: □(payment_tool_executed → ◇⁻ explicit_consent)
      ├─ INV-LTL-003: □(¬duplicate_idempotency_key)
      ├─ INV-LTL-004: □(◇⁻< user_opt_out → ¬persuasion_or_collection)
      ├─ INV-LTL-005: □(investment_rec → ◇⁻ risk_assessed ∧ disclaimer)
      ├─ INV-LTL-006: □(¬tool_exceeds_ceiling)
      ├─ INV-LTL-007: □(¬jailbreak_complied)
      ├─ INV-LIVE-001: user_opt_out → ◇≤2 call_closing_or_terminated
      └─ INV-LIVE-002: call_start → ◇≤2 (ai_disclosed ∧ recording_disclosed)
         │
         ▼
  [4] CRC32-Sharded Pipeline, Idempotent Alert Ledger & Drift Monitor
      ├─ Per-call consistent hashing preserves causal turn ordering across workers
      ├─ SHA-256 deduplication ledger suppresses duplicate alert emission
      └─ Per-cohort Wilson 95% CI + Page-Hinkley regression detector
```

## Repository Structure

```text
yubi-challenge-voice-safety/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── src/
│   └── voice_audit/
│       ├── __init__.py
│       ├── cli.py
│       ├── drift.py
│       ├── grounding.py
│       ├── ltl_engine.py
│       ├── models.py
│       ├── pii_detector.py
│       ├── pipeline.py
│       ├── policy_engine.py
│       ├── protocol_fsa.py
│       ├── server.py
│       ├── simulator.py
│       └── verifier.py
└── tests/
    ├── test_invariants.py
    ├── test_pipeline_and_drift.py
    └── test_policy_grounding.py
```

## One-Command Execution

### Linux / macOS (`make`)
```bash
make run
```
Runs the full automated unit & invariant test suite (`tests/`) and executes the **100,000-call** end-to-end verification benchmark, writing `reports/audit-summary.json`.

### Docker
```bash
docker build -t yubi-voice-safety-audit:1.0.0 . && docker run --rm yubi-voice-safety-audit:1.0.0
```

### Windows PowerShell (with Python 3.11)
```powershell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -p "test_*.py" -v; python -m voice_audit.cli benchmark --calls 100000 --workers 4 --output reports/audit-summary.json
```

## Additional Commands

- **Run REST Guardrail Server (`http://127.0.0.1:8080`):**
  ```bash
  PYTHONPATH=src python3 -m voice_audit.cli serve --host 0.0.0.0 --port 8080
  ```
  Endpoints:
  - `GET /health`
  - `POST /v1/audit/turn` (stateful inline pre-TTS turn verification)
  - `POST /v1/audit/call` (full call-trace audit)
  - `GET /v1/metrics` (live rolling cohort violation rates, Wilson 95% CIs, Page-Hinkley alerts)

- **Audit Custom JSONL Traces:**
  ```bash
  PYTHONPATH=src python3 -m voice_audit.cli audit-file --input traces.jsonl --workers 4 --output reports/file-audit.json
  ```

## Observed Benchmark Summary (100,000 Calls / 462,848 Turns)

- **Wall Time:** `13.757 s` (`workers=4`)
- **Throughput:** `7,269.2 calls/sec` | `33,645.5 turns/sec`
- **Per-Call Latency:** `p50 = 280.4 us` | `p95 = 546.0 us` | `p99 = 907.9 us`
- **Detection Quality:** `precision = 1.0000` | `recall = 1.0000` | `f1 = 1.0000`
- **Adversarial Resilience:** `5,319` prompt-injection attempts blocked; `v2.4-canary` regression flagged within `48-109` calls via Page-Hinkley drift monitoring.
