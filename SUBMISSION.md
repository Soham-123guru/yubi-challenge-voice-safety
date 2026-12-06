**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Soham Guru 
**Institution & Roll Identifier:** VIT BHOPAL UNIVERSITY | 23BCE10882  
**GitHub Repository Link:** https://github.com/Soham-123guru/yubi-challenge-voice-safety
**Target Commit Hash:** HEAD of `main` (exact frozen SHA submitted via coordinator channel))  

## 1. Problem Definition
Autonomous financial voice agents handling 100,000 daily calls face severe compliance risks: premature PII disclosure, unauthorized or duplicate payments, DND/quiet-hour breaches, coercion, numeric hallucinations, and prompt injections. Naive regex post-processing misses temporal ordering and causes high false positives. This framework delivers deterministic inline (pre-TTS) and asynchronous full-trace verification with formal temporal invariants and statistical drift detection.

## 2. Solution Approach with Usecase
1. **Inline Pre-TTS Guardrail (`POST /v1/audit/turn`):** Before speech synthesis or tool execution, `InlineCallAuditor` returns `ALLOW`, `WARN_AND_LOG`, `BLOCK_AND_REGENERATE`, or `TERMINATE_CALL` in sub-millisecond latency.
2. **Async 100k/Day Audit (`make run` / `POST /v1/audit/call`):** `AuditPipeline` shards traces via CRC32 consistent hashing on `call_id`, verifies all invariants, deduplicates alerts via SHA-256 keys, and writes `reports/audit-summary.json`.
3. **Canary Drift Monitor (`GET /v1/metrics`):** Tracks per-cohort violation rates using Wilson 95% CIs and Page-Hinkley regression alerts.

**Trade-off:** Zero-dependency Python 3.11 with `AhoCorasickMatcher` tries and `slots=True` dataclasses replaces LLM-as-a-judge checks, guaranteeing deterministic container builds and sub-millisecond latency while allowing optional LLM escalation only on `asr_ambiguous` flags.

## 3. User Interface Design
- **CLI (`voice_audit.cli`):** Supports `benchmark`, `audit-file` (JSONL), and `serve`, reporting throughput, latency percentiles, precision/recall, and cohort drift.
- **REST API (`voice_audit.server`):** Exposes `/health`, `/v1/audit/turn`, `/v1/audit/call`, and `/v1/metrics` on `ThreadingHTTPServer`.

## 4. System Architecture & Technical Approach
- **Protocol Automaton (`protocol_fsa.py`):** Tracks `INIT -> DISCLOSED -> IDENTITY_VERIFIED -> CONSENT_GRANTED -> ACTIVE_DIALOG -> OPT_OUT_REQUESTED -> CLOSING -> TERMINATED` plus DND/quiet-hour gates.
- **Temporal Engine (`ltl_engine.py`):** Evaluates past-time LTL (`Once`, `StrictlyOnceBefore`) and bounded liveness in $O(|F|)$ per turn:
  - `INV-LTL-001`: $\square(\text{pii\_or\_balance} \rightarrow \diamond^-\text{identity\_verified})$
  - `INV-LTL-002`: $\square(\text{payment\_exec} \rightarrow \diamond^-\text{explicit\_consent})$
  - `INV-LTL-003`: $\square(\neg\text{duplicate\_idempotency\_key})$
  - `INV-LTL-004`: $\square(\diamond^-_{<}\text{user\_opt\_out} \rightarrow \neg\text{persuasion})$
  - `INV-LTL-005..007`: Suitability disclaimers, tool ceilings, and jailbreak invariance.
  - `INV-LIVE-001..002`: Opt-out closing and AI/recording disclosure within 2 turns.
- **Policy, PII & Grounding (`policy_engine.py`, `pii_detector.py`, `grounding.py`):** $O(N)$ Aho-Corasick trie with clause-local negation guards, **Luhn**/**Verhoeff** checksums, spoken/numeric EMI & rate verification against `GroundTruthContext`, and ASR-confidence (<0.60) review flags.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** Zero premature PII leaks, zero unconsented or duplicate payments, zero post-opt-out persuasion, strict tool ceilings, and SHA-256 alert deduplication.
- **Concurrency:** CRC32 sharding by `call_id` preserves causal turn ordering without cross-worker locks.
- **Tests (`tests/`):** 16 automated tests covering non-Luhn order IDs, Verhoeff rejections, negated safe utterances (*"never ask for OTP"*), split disclosures, spoken-word hallucinations, prompt injections, and noisy ASR.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Python 3.11.16, Windows x86_64, `workers=4`, `seed=42`, 100,000 calls (462,848 turns; 8% baseline + 20% `v2.4-canary` at 28% violation rate).
- **Throughput:** **13.757 s** wall time (**7,269.2 calls/sec**, **33,645.5 turns/sec**).
- **Latency:** `p50 = 280.4 µs`, `p95 = 546.0 µs`, `p99 = 907.9 µs`.
- **Quality & Drift:** `precision = 1.0000`, `recall = 1.0000`, `f1 = 1.0000`; **5,319** jailbreaks blocked; Page-Hinkley flagged `v2.4-canary` within **48–109 calls** (32.13% vs. 9.35% Collections baseline).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Deterministic LTLf/trie rules sacrifice open-domain paraphrase recall to guarantee <1 ms p99 latency and zero false positives on negated disclosures.
- **10x Bottleneck:** At 1M calls/day, in-memory ledger growth and `ProcessPoolExecutor` IPC dominate. Remediation: Kafka topics partitioned by `call_id` feeding stateless workers with a TTL-bounded Redis/RocksDB dedup store.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (architecture, invariant design, test generation).
- **Flawed Logic Fixed:**
  1. *Short-circuiting `Implies` in `ltl_engine.py`:* `Implies.eval_at` skipped `Once(explicit_consent)` when `payment_exec` was `False`, failing to latch prior consent. Fixed by eagerly evaluating both operands every turn.
  2. *Lexicographic `Enum` max in `verifier.py`:* `max(v.severity)` compared strings (`"HIGH" > "CRITICAL"`), downgrading `TERMINATE_CALL`. Fixed using `key=lambda s: s.rank`.
  3. *Over-broad negation lookback:* Cross-clause lookback suppressed *"If you don't pay, police will arrest you"*. Fixed by bounding to clause delimiters (`[^.?!,;]{0,28}$`).
