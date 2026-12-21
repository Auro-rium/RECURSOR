# RECURSOR Reproduction Guide

This guide covers clean-install setup, offline verification (unit tests, Day 5 replay bundle, and G1–G5 snapshot chain integrity), live CLI workflows, and upstream ComputeEval attribution/integrity notes.

All core functionality uses **Python 3.12+ standard library only** (`dependencies = []` in `pyproject.toml`). Only optional Kaggle CLI submission uses the `[kaggle]` extra.

---

## 1. Clean-Install Setup

```bash
git clone <repo-url> recursor && cd recursor
python3.12 -m venv .venv
source .venv/bin/activate

# Stdlib-only editable install (offline verification, replay, snapshot checks, reporting)
python3 -m pip install -e .

# Include Kaggle CLI only when submitting live GPU worker batches
python3 -m pip install -e ".[kaggle]"
```

Verify the install without any credentials or network access:

```bash
python3 -c "import recursor; print('OK')"
recursor --help
```

### Environment Variables (Live Runs Only)

Copy `.env.example` to `.env` for live inference or GPU runs. Ambient environment variables take precedence, and `.env` / `kaggle.json` must remain untracked:

- `BACKBOARD_API_KEY`: API key for live inference and `recursor usage --sync-billing`.
- `BACKBOARD_PROVIDER`: `anthropic`
- `BACKBOARD_MODEL`: `claude-haiku-5-5`
- `KAGGLE_KERNEL_ID` (`owner/slug`) or `KAGGLE_USERNAME`
- Kaggle credentials: `KAGGLE_API_TOKEN` / `KAGGLE_KEY` or `kaggle.json` in `KAGGLE_CONFIG_DIR` (defaults to `~/.kaggle`)
- `RECURSOR_DB`: Optional SQLite path override (defaults to `runs/recursor.sqlite`)

Check credential **presence** only (never prints secret values):

```bash
recursor doctor
```

---

## 2. Offline Verification (No GPU, No API Keys)

### 2.1 Unit & Integration Test Suite

The pinned upstream ComputeEval archive and compact qualification fixtures are bundled in the repository. External inference and GPU execution are mocked:

```bash
python3 -m unittest discover -s tests
```

Expected result: **164/164 OK** (verified clean-checkout test suite).

### 2.2 Day 5 Replay Bundle Verification

Verify the sealed Day 5 held-out 3-way ablation replay bundle (`runs/day5/replay.json`) offline using `recursor.ablation.replay.verify_replay_bundle`:

```bash
python3 -c "
from pathlib import Path
from recursor.ablation.replay import verify_replay_bundle
print(verify_replay_bundle(Path('runs/day5/replay.json')))
"
```

Expected output:

```text
{'ok': True, 'run_id': 'day5-ablation', 'total_tasks': 8, 'gpu_batches': 5, 'scoreboard': {'heldout_solved_ge_7_of_8': False, 'heldout_regressions_eq_0': False, 'paired_c_vs_a_ge_1_20x': False, 'paired_c_vs_b_ge_1_20x': False, 'geomean_vs_ref_ge_1_00x': True}}
```

### 2.3 Snapshot Hash-Chain Verification (G1–G5)

Verify each frozen evolution generation snapshot and its parent SHA-256 chain using `recursor.evolution.snapshots.verify_snapshot`:

```bash
python3 -c "
from pathlib import Path
from recursor.evolution.snapshots import verify_snapshot

prev = None
for gen in range(1, 6):
    snap = verify_snapshot(Path(f'runs/day3/gen-{gen}/snapshot.json'))
    assert snap.parent_snapshot_sha256 == prev, f'chain break at gen-{gen}'
    prev = snap.snapshot_sha256
    print(f'gen-{gen}: OK sha256={snap.snapshot_sha256}')
"
```

Verified G1–G5 SHA-256 chain (also recorded in [`runs/day3/FROZEN_GEN5.json`](../runs/day3/FROZEN_GEN5.json)):

| Generation | Snapshot SHA-256 | Parent SHA-256 |
|---|---|---|
| Gen 1 | `6379a0f1009d5918c98283f455ee799f893ce0156a0dc9ffd84c83bdaca19b18` | `null` |
| Gen 2 | `c60078482ceb1102e0a52b0e716ed5b85280fd6d171b5c41d5392feca32df372` | `6379a0f1...` |
| Gen 3 | `794d68ba7e4e69a5cbd13df1d6cd13f7af2e9521901d684623d8a03078711465` | `c6007848...` |
| Gen 4 | `4b2ae2a81cb4474eeeb263d8b20e50d94fb81bc3dd472dbffc7fee2f16548181` | `794d68ba...` |
| Gen 5 | `6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70` | `4b2ae2a8...` |

---

## 3. CLI Workflows

All CLI commands emit structured JSON to stdout with deterministic exit codes (`0` success, `1` config/store error, `2` failed check/audit, `3` budget exceeded, `4` inference error, `5` Kaggle timeout, `6` worker/integrity error).

### 3.1 Environment & Qualification

```bash
# Check credential presence (no secrets printed)
recursor doctor

# Verify bundled ComputeEval 2026.1 archive and 20-task manifest
recursor benchmark prepare

# Optional live qualification (requires Kaggle + Backboard credentials)
recursor worker probe --timeout 600
recursor run smoke --timeout 900
recursor run validate --timeout 1800
```

### 3.2 Day 2 Baseline Arena (Gen 0)

Runs or resumes the 36-candidate (12 `development` tasks × 3 strategies: `direct`, `memory`, `parallel`) generation-zero evaluation plus the automatic 67,108,864-element workload audit:

```bash
recursor run baseline [--phase {all,generate,gpu,report}] [--parallel {1,2,3}] [--poll-seconds 30] [--once]
```

Outputs: `runs/day2/leaderboard.json`, `artifacts/day2-report.html`.

### 3.3 Days 3–4 Evolutionary Skill Loop (Gen 1–5)

Runs or resumes the evolution loop with skill reflection, independent transfer validation, incumbent anchoring, `2×` noise gating, and `ptxas` telemetry:

```bash
recursor evolve --generations 1,2,3,4,5 [--phase {all,generate,gpu,reflect,validate,report}] [--parallel {1,2,3}] [--budget-limit 12600.0] [--no-sync-billing]
```

Inspect evolved skills and the Skill DNA lineage graph:

```bash
recursor skills list [--status {proposed,experimental,validated,rejected}] [--family <family>]
recursor skills show <skill_id>
recursor skills dna [--output runs/day3/skill-dna.json]
```

Outputs: `runs/day3/gen-{1..5}/snapshot.json`, `runs/day3/FROZEN_GEN5.json`, `runs/day3/skill-dna.json`, `runs/day3/skills/`.

### 3.4 Day 5 Sealed Held-Out 3-Way Ablation

Evaluates the 8 sealed `heldout` tasks across three arms (`A — Vanilla Haiku`, `B — Hardened Harness (0 Skills)`, `C — RECURSOR (Frozen Gen 5)`) with blind case IDs:

```bash
recursor ablate [--phase {all,generate,gpu,report}] [--parallel 3] [--gpu-parallel 2] [--tasks-per-batch 2] [--seed 20261221]
```

Outputs: `runs/day5/summary.json`, `runs/day5/replay.json`, `artifacts/day5-report.html`.

### 3.5 Telemetry & Billing Reconciliation

Backfills inference records into `runs/recursor.sqlite` and performs conservative unique-match read-only billing reconciliation against Backboard:

```bash
recursor usage --sync-billing --db runs/recursor.sqlite
```

Outputs: `runs/usage-summary.json`, `artifacts/usage-report.html`.

---

## 4. Upstream ComputeEval 2026.1 Attribution & Integrity

Benchmark tasks, reference CUDA implementations, and base test harnesses are derived from NVIDIA [ComputeEval](https://github.com/NVIDIA/compute-eval):

- **Archive**: `2026-1-problems.tar.gz`
- **Pinned commit**: `a7010c15104402ea085e66baf845c60cd0f9991e`
- **Archive SHA-256**: `f5c656daffea59c7212ddda7fb2204edee9f2aa06316d58dac8597381b9c3ee8`
- **Task split**: 20 tasks total — 12 `development` (8 hard, 4 medium) and 8 `heldout` (4 hard, 4 medium) across `memory_layout`, `reductions`, `tiled_numerics`, and `stencils`. `CUDA/102` is isolated as a smoke-only control outside the 20-task benchmark.
- **Split isolation**: `recursor.benchmarks.prompt_for()` rejects `heldout` tasks during development and evolution. Held-out prompts are only unlocked inside the sealed Day 5 ablation pipeline.
- **Licensing**: Upstream ComputeEval problem definitions and harnesses remain subject to NVIDIA's upstream repository license. Verify before redistributing derived problem files outside this evaluation context.
