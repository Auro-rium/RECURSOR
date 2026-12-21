# AGENTS.md — RECURSOR Project Instructions

Canonical private plan: `RECURSOR-Plan.html`. Keep the roadmap local and exclude it from all public deployments.

Day 1 and Day 2 are kept strictly separate (separate run IDs, manifests/checkpoints, GPU budget allocations, and HTML reports), while usage observability indexes both cleanly by `run_id`, `stage`, and `generation`.

## Subagent Policy

- Spawn subagents using **Gemini Helium (Medium)** (`Model: "Gemini Helium (Medium)"`) by default for parallel reading, research, implementation, and verification tasks unless the user explicitly requests a different model or effort level.

## Intended Package Layout

- **Root (`recursor/`)**:
  - `recursor/cli.py`: Unified `recursor` CLI emitting JSON and deterministic exit codes.
  - `recursor/inference.py`: Instrumented stateless `BackboardClient` (fresh thread, memory off, web search off, code-fence extraction).
  - `recursor/benchmarks.py`: Pinned ComputeEval 2026.1 20-task benchmark adapter (`development` / `heldout` splits, smoke-only `CUDA/102`, 30-sample `RECURSOR_TIMING_MS` instrumentation).
  - `recursor/kaggle_worker.py`: Private Kaggle GPU batch packager, job submission/resume/polling, and SHA-256/timing verification.
  - `recursor/storage.py`: WAL-mode SQLite `Store` for runs, events, SHA-256-verified batches/results, and conservative GPU budget reservations.
- **Arena (`recursor/arena/`)**:
  - `recursor/arena/baseline.py`: Day 2 baseline orchestrator (`recursor run baseline`) with Day 1 compatibility gating and resumable phase control.
  - `recursor/arena/generation.py`: Multi-strategy (`direct`, `memory`, `parallel`) generation with per-attempt checkpoints and `inference_context` attribution.
  - `recursor/arena/execution.py`: Day 2 batch packaging, Kaggle slot-aware submission/polling, raw log retention, and result collection.
  - `recursor/arena/audit.py`: Full-workload correctness audits (including the `CUDA/115` 67,108,864-element check) and failed-speedup verification without mutating original timings.
  - `recursor/arena/reporting.py`: Arena leaderboard ranking (`runs/day2/leaderboard.json`) and standalone `artifacts/day2-report.html` rendering.
- **Observability (`recursor/observability/`)**:
  - `recursor/observability/ledger.py`: SQLite usage ledger, `inference_context`, and Day 1 / Day 2 historical checkpoint backfills.
  - `recursor/observability/billing.py`: Read-only Backboard billing usage client and conservative unique-match reconciliation.
  - `recursor/observability/reporting.py`: Usage/cost summarization (`runs/usage-summary.json`) and standalone `artifacts/usage-report.html` rendering.
- **Ablation (`recursor/ablation/`) & Shared Theme**:
  - `recursor/reporting_theme.py`: Shared dark-moss + electric-lime CSS tokens, escaping, and formatting helpers across Day 1–5 reports.
  - `recursor/ablation/prompts.py`: Frozen Gen 5 verifier, sealed held-out prompt loader, and Arm A/B/C prompt composition.
  - `recursor/ablation/generation.py`: Resumable, instrumented inference generation for the 3-way ablation (`day5-ablation`).
  - `recursor/ablation/execution.py`: Blinded, deterministically interleaved Kaggle T4 batch packager and executor.
  - `recursor/ablation/analysis.py`: Paired speedups, geomean vs. matched refs, leakage audit, and sanitized static replay export.
  - `recursor/ablation/reporting.py`: Standalone `artifacts/day5-report.html` renderer.
  - `recursor/ablation/orchestrator.py`: Resumable phase runner (`recursor ablate --phase {all,generate,gpu,report}`).

## CLI Contracts

- **Day 2 baseline**: `recursor run baseline [--phase {all,generate,gpu,report}] [--parallel {1,2,3}] [--poll-seconds N] [--once]`
- **Usage & billing**: `recursor usage [--sync-billing] [--db ...]`
  - Backfills Day 1 and Day 2 checkpoints without re-invoking inference.
  - Optionally syncs and uniquely matches Backboard billing records when `--sync-billing` is passed.
  - Writes `artifacts/usage-report.html` and `runs/usage-summary.json`.

## Persistent Rules

1. **Every inference call must be instrumented**: Route every Backboard model request through the instrumented `BackboardClient` inside `inference_context(...)` with `run`, `stage`, `generation`, `task`, `strategy`, and `attempt` dimensions (`run_id`, `stage`, `generation`, `task_id`, `strategy`, `attempt_id`). Use the dedicated read-only billing client for charge reconciliation.
2. **Record all outcomes including failures**: Persist start and finish records for every inference attempt—including HTTP errors, timeouts, incomplete responses, and output-validation failures—with `error_type` and elapsed time.
3. **Track full token and cost breakdowns**: Record fresh/input (`input_tokens`), cached/cache-read (`cached_input_tokens`), cache-write (`cache_write_input_tokens`), output (`output_tokens`), and reasoning (`reasoning_tokens`) token counts, plus both provider-reported cost (`cost_usd`) and uniquely matched billing cost (`billed_cost_usd`). Never double-count provider estimates and reconciled billing.
4. **Keep missing values explicit**: Represent unknown or unreported token counts, costs, and timings explicitly as `null` / `missing`; never fabricate zeros or interpolate missing usage.
5. **No credentials or prompts in the ledger**: Never store API keys, auth headers, tokens, or raw prompt text in the usage ledger or SQLite store. Record `prompt_sha256` instead of prompts and redact secrets in error strings.
6. **Sync billing after each run**: Run `recursor usage --sync-billing [--db ...]` after every inference-bearing run so billing reconciliation and usage artifacts stay current.
7. **Preserve raw GPU logs**: Retain all raw Kaggle worker logs, `batch.json`, `job.json`, and `output/result.json` files immutably, including failed, compile-error, incorrect, and timed-out cases.
8. **Audit failed speedups**: Never accept speedups without full correctness verification; audit failed or anomalous speedups and full-workload edge cases, preserve original batch timings untouched, and disqualify any candidate failing correctness or workload audits from leaderboards.
9. **Day 1 / Day 2 separation & isolation**: Keep Day 1 (`artifacts/day1-report.html`) and Day 2 (`artifacts/day2-report.html`, `runs/day2/`) isolated; enforce `heldout` prompt isolation and conservative GPU budget reservations; keep unit/integration tests completely offline with mocked HTTP and Kaggle CLI calls.
