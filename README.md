# RECURSOR

RECURSOR is an execution-grounded CUDA engineering agent. It synthesizes competing kernel implementations, verifies their correctness on NVIDIA GPUs, ranks measured performance, and preserves execution and inference traces for subsequent optimization. The evaluator uses a pinned NVIDIA ComputeEval suite, private Kaggle Tesla T4 workers (`sm_75`, CUDA 13.0), and a transactional SQLite ledger.

- **Public report**: [https://recursor-lab.vercel.app](https://recursor-lab.vercel.app)
- **Current release**: Reference validation, independent multi-strategy kernel evaluation, workload-scale correctness auditing, and inference/billing observability. The next research phase is verified skill evolution.

---

## Architecture & Repository Layout

```text
recursor/
  cli.py                   # Unified `recursor` CLI (JSON output, deterministic exit codes 0-6)
  inference.py             # Stateless BackboardClient (fresh thread, memory/web-search off, fence parser)
  benchmarks.py            # Pinned ComputeEval 2026.1 20-task adapter + 30-sample CUDA-event timing
  kaggle_worker.py         # Private Kaggle kernel packager, submit/resume polling, SHA-256 verifier
  storage.py               # WAL-mode SQLite Store for runs, events, batches, and GPU budget ledger
  arena/
    baseline.py            # Resumable baseline orchestrator (`recursor run baseline`)
    generation.py          # Multi-strategy (`direct`, `memory`, `parallel`) synthesis + checkpoints
    execution.py           # Slot-aware Kaggle batch packaging, polling, and raw log collection
    audit.py               # Supplementary full-workload correctness audit (67,108,864-elem CUDA/115)
    reporting.py           # Leaderboard ranking (`runs/day2/leaderboard.json`) and HTML rendering
  observability/
    ledger.py              # SQLite `inference_usage` ledger, `inference_context`, historical backfill
    billing.py             # Read-only Backboard billing client and unique-match reconciliation
    reporting.py           # Usage aggregation (`runs/usage-summary.json`) and HTML report renderer
worker/
  runner.py                # Stdlib-only GPU case executor (source/command policy and timeouts)
```

### Key Design Invariants

- **Instrumented inference**: Live model requests use `BackboardClient` with an inference context containing run, stage, generation, task, strategy, and attempt identifiers. Successful and failed calls are recorded with elapsed time and error classification.
- **Credential & prompt isolation**: Raw prompts, API keys, and auth headers are never written to SQLite, `batch.json`, `job.json`, or `kernel.py`. The ledger stores `prompt_sha256` digests and redacts secrets from error strings; unreported token or cost fields remain explicit `null`.
- **Held-out split enforcement**: `recursor.benchmarks.prompt_for()` rejects `heldout` tasks. `worker probe` and `run validate` (without `--include-smoke`) never invoke inference.
- **Execution boundaries and budget**: Each candidate runs in an isolated case directory with restricted source and command policy, timeouts, and CUDA-event timing. The worker uses disposable private Kaggle jobs with internet disabled. The local ledger reserves GPU time before submission and preserves the resulting logs.
- **Audit-gated rankings**: Supplementary randomized workload-scale validation can disqualify candidates that pass the original tests. The CUDA/115 audit preserves the original timing trace and excludes the invalid result.

---

## Verified Baseline Results

### Reference Validation

All **20** pinned ComputeEval references (`12` `development`: 8 hard, 4 medium; `8` `heldout`: 4 hard, 4 medium across `memory_layout`, `reductions`, `tiled_numerics`, and `stencils`) compiled, passed correctness checks, and produced 30 valid CUDA-event timing samples each on Tesla T4. `CUDA/102` is isolated as a smoke-only control outside the 20-task benchmark.

### Generation-Zero Arena (`day2-baseline`)

Evaluated across the 12 `development` tasks using pinned `anthropic/claude-haiku-5-5` with zero skill retrieval or execution feedback:

| Metric | Result | Notes |
|---|---|---|
| Candidates generated | **36 / 36** | 12 tasks × 3 strategies (`direct`, `memory`, `parallel`) |
| Compiled | **36 / 36** | Zero compile failures |
| Final correct | **29 / 36** | 6 test failures + 1 audit disqualification |
| Tasks solved | **11 / 12** | Only `CUDA/115` unsolved after audit |
| Tasks faster than reference | **8 / 12** | Lower median latency on 8 of 11 comparable solved tasks |
| Peak verified speedup | **6.76x** | `CUDA/189` cooperative parallel prefix sum (`candidate-189-memory`: `1.118 ms` vs `7.561 ms`) |
| Best-per-task geomean speedup | **0.83x** | `0.8328x` across 11 comparable solved tasks (`0.54x` across all 29 valid candidates) |
| Invalid apparent speedup rejected | **319x** | `CUDA/115` (`0.0075 ms` vs `2.403 ms` measured for an incomplete output) |

On CUDA/115, a candidate passed the smaller correctness test and produced an implausible timing on the larger benchmark. A supplementary GPU audit verified all 67,108,864 output elements and confirmed the candidate failed. Its original timing samples remain in the execution trace for analysis.

---

## Setup

Requires Python **3.12+**.

1. **Install package** (include `[kaggle]` if `kaggle` CLI is not already on `PATH`):

   ```bash
   python3 -m pip install -e ".[kaggle]"
   # or: python3 -m pip install -e .
   ```

2. **Configure environment** (copy `.env.example` to `.env`; ambient environment variables take precedence, and `.env` / `kaggle.json` must remain untracked):

   - `BACKBOARD_API_KEY`: Backboard API key (required for live inference and `--sync-billing`).
   - `BACKBOARD_PROVIDER`: `anthropic`
   - `BACKBOARD_MODEL`: `claude-haiku-5-5`
   - `KAGGLE_KERNEL_ID` (as `owner/slug`) or `KAGGLE_USERNAME`
   - Kaggle auth: `KAGGLE_API_TOKEN` / `KAGGLE_KEY` or `kaggle.json` in `KAGGLE_CONFIG_DIR` (defaults to `~/.kaggle`)
   - `RECURSOR_DB`: Optional SQLite path override

3. **Verify environment** (checks credential presence only; never prints secret values):

   ```bash
   recursor doctor
   ```

---

## CLI Workflows

All CLI commands emit structured JSON to stdout.

### Validation & Worker Operations

```bash
# Verify the bundled pinned ComputeEval archive and benchmark manifest
recursor benchmark prepare

# Run 0-case private Kaggle T4 environment probe (no inference)
recursor worker probe --timeout 600

# Run 3-case smoke check on CUDA/102 (broken, incorrect, generated)
recursor run smoke --timeout 900

# Run 20-task reference validation (held-out prompts isolated from inference)
recursor run validate --timeout 1800

# Resume an interrupted Kaggle job via status/output only (no re-push)
recursor resume --batch-id <batch-id>

# Inspect recorded runs and GPU budget accounting
recursor report
```

### Kernel Arena

```bash
recursor run baseline [--phase {all,generate,gpu,report}] [--parallel {1,2,3}] [--poll-seconds N] [--once]
```

- Run the probe, smoke check and reference validation against the same SQLite database first. The arena verifies these recorded qualification results before issuing baseline inference requests.
- Resumable across `generate`, `gpu`, and `report` phases. The workload audit runs automatically after GPU completion.
- Writes per-attempt checkpoints to `runs/day2/`, leaderboard JSON to `runs/day2/leaderboard.json`, and standalone HTML to `artifacts/day2-report.html`.

### Local Telemetry & Billing Reconciliation

```bash
recursor usage --sync-billing --db runs/recursor.sqlite
```

- Backfills Day 1 (`qualification`, `smoke`) and Day 2 (`baseline_generation`) checkpoints into `runs/recursor.sqlite` without re-invoking inference.
- With `--sync-billing`, queries the read-only Backboard billing endpoint and performs conservative unique-match charge reconciliation.
- Tracks fresh input, cached input, cache-write, output, and reasoning token counts alongside provider-reported and reconciled billing costs without double-counting.
- Outputs `runs/usage-summary.json` and `artifacts/usage-report.html`.

### Exit Codes

- `0`: Success (`ok: true`)
- `1`: General, configuration, store, or missing-job error
- `2`: Check failed after execution (smoke, validation, or audit failure)
- `3`: GPU budget limit exceeded (`BudgetExceededError`)
- `4`: Backboard inference error (`BackboardError`)
- `5`: Kaggle timeout (`KaggleTimeoutError`)
- `6`: Kaggle worker or SHA-256 integrity error (`KaggleWorkerError` / `SourceIntegrityError`)

---

## Tests

Run the offline unit and integration test suite. The pinned upstream archive and compact qualification fixtures are included, and external inference and GPU execution are mocked.

```bash
python3 -m unittest discover -s tests -v
```

Verified status: **110 tests passed in a clean checkout**.

---

## Attribution

Benchmark tasks, reference implementations, and base test harnesses are derived from NVIDIA [ComputeEval](https://github.com/NVIDIA/compute-eval) (`2026-1-problems.tar.gz`, pinned commit `a7010c15104402ea085e66baf845c60cd0f9991e`, archive SHA-256 `f5c656daffea59c7212ddda7fb2204edee9f2aa06316d58dac8597381b9c3ee8`).
