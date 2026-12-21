# RECURSOR

RECURSOR is an execution-grounded CUDA engineering agent. It synthesizes competing kernel implementations, verifies correctness on NVIDIA GPUs, ranks measured performance, extracts and validates reusable optimization skills, and evaluates them on sealed held-out tasks. All core functionality is **Python 3.12+ stdlib-only** using a pinned NVIDIA ComputeEval 2026.1 suite, private Kaggle Tesla T4 workers (`sm_75`, CUDA 13.0), and a transactional SQLite ledger.

- **Public report**: [https://recursor-lab.vercel.app](https://recursor-lab.vercel.app)
- **Paper & Guides**: [Paper (HTML)](artifacts/recursor.html#paper) · [Paper (PDF)](docs/paper.pdf) · [Reproduction Guide](docs/reproduction-guide.md) · [Demo Walkthrough](docs/demo-walkthrough.md)
- **Unified Interactive Hub**: [All Reports & Explorer (Single File)](artifacts/recursor.html) · [Day 5 Ablation](artifacts/recursor.html#day5) · [Explainer](artifacts/recursor.html#explainer)

---

## Final Headline Results (Days 1–5)

Evaluated with pinned `anthropic/claude-haiku-5-5` on Tesla T4 (`sm_75`, CUDA 13.0) across **20 ComputeEval 2026.1 tasks** (12 `development`, 8 sealed `heldout`).

### Development Evolution (G0 → G5, 12 tasks)

Source: [`runs/day3/FROZEN_GEN5.json`](runs/day3/FROZEN_GEN5.json) (G1–G5 hash-chained snapshot `6d41c276b5cc5161...`, 1 validated skill / 9 rejected).

| Gen | Solved | Beats Ref | Single-Gen Geomean | Incumbent Floor Geomean |
|---:|---:|---:|---:|---:|
| **G0** (Baseline) | 11 / 12 | 8 / 12 | `0.833×` | `0.833×` |
| **G1** | 10 / 12 | 6 / 12 | `0.992×` | `1.057×` |
| **G2** | 10 / 12 | 5 / 12 | `0.544×` | `1.061×` |
| **G3** | 10 / 12 | 7 / 12 | `0.566×` | `1.067×` |
| **G4** | **12 / 12** | **10 / 12** | **`1.119×`** | `1.147×` |
| **G5** (Frozen) | **12 / 12** | 9 / 12 | `1.038×` | **`1.186×`** |

*Incumbent floor* = `geomean(g0_reference_median_ms / min_verified_candidate_median_ms_through_gen)` across solved tasks. `CUDA/115` was disqualified by a 67,108,864-element audit in G0 (`0.0075 ms` fake `319×` speedup) and recovered to **`2.3610 ms`** by G5.

### Sealed Held-Out 3-Way Ablation (Day 5, 8 unseen tasks)

Source: [`runs/day5/summary.json`](runs/day5/summary.json) (72 candidates, 5 GPU batches, `693.21 s` GPU time, blind case IDs).

| Arm | Solved | Beats Ref | Geomean vs Ref | Status Counts |
|---|---:|---:|---:|---|
| **A** — Vanilla Haiku (Gen 0) | **8 / 8** | 5 / 8 | `1.208×` | 22 correct, 1 incorrect, 1 timeout |
| **B** — Hardened Harness (0 Skills) | 7 / 8 | 5 / 8 | **`1.222×`** | 21 correct, 3 timeout |
| **C** — RECURSOR (Frozen Gen 5) | 6 / 8 | 4 / 8 | `1.170×` | 18 correct, 3 incorrect, 3 timeout |

- **Paired C vs B** (6 jointly solved): **`1.011×` geomean** (2 wins / 1 loss / 3 ties) — e.g. `CUDA/114` (`+14.5%`), `CUDA/136` (`+2.2%`).
- **Paired C vs A** (6 jointly solved): **`0.967×` geomean** (2 wins / 3 losses / 1 tie).
- **Honest result**: **1 / 5** scoreboard targets passed (`geomean_vs_ref >= 1.00×`). On `CUDA/99`, the injected reduction skill caused floating-point `EPSILON` (`1e-5`) assertion drift (**0/3** with skill vs **3/3** without).

### Compute & Billing Totals

- **Inference ledger** ([`runs/usage-summary.json`](runs/usage-summary.json)): `359` total calls (`356` completed, `3` started/unbilled), **`$0.706`** effective cost (`$0.705` reconciled billed across `354` calls).
- **Evolution GPU (G1–G5)**: `2,028.24 s` across `33` Kaggle batches.
- **Day 5 Ablation GPU**: `693.21 s` across `5` Kaggle batches.

---

## Quickstart

Requires Python **3.12+**. Core package has **zero** runtime dependencies.

```bash
# Clean stdlib-only install
python3 -m pip install -e .

# Offline unit & integration test suite (no GPU or API keys needed)
python3 -m unittest discover -s tests

# Verify sealed Day 5 replay bundle offline
python3 -c "from pathlib import Path; from recursor.ablation.replay import verify_replay_bundle; print(verify_replay_bundle(Path('runs/day5/replay.json')))"

# Check credential presence for live runs (never prints secrets)
recursor doctor
```

For live Kaggle/Backboard execution (`recursor run baseline`, `recursor evolve`, `recursor ablate`, `recursor usage --sync-billing`), snapshot chain verification, and upstream attribution, see the [Reproduction Guide](docs/reproduction-guide.md).

---

## Repository Layout

```text
recursor/
  cli.py                   # Unified `recursor` CLI (JSON output, deterministic exit codes 0-6)
  inference.py             # Stateless BackboardClient (fresh thread, memory/web-search off)
  benchmarks.py            # Pinned ComputeEval 2026.1 20-task adapter + 30-sample CUDA-event timing
  kaggle_worker.py         # Private Kaggle kernel packager, resume polling, SHA-256 verifier
  storage.py               # WAL-mode SQLite Store for runs, events, batches, and GPU budget ledger
  arena/                   # Day 2 baseline orchestrator, 67M CUDA/115 audit, leaderboard reporting
  evolution/               # Days 3-4 skill loop, snapshots, transfer validation, Skill DNA
  ablation/                # Day 5 sealed 8-task 3-way ablation, blind IDs, replay verifier
  observability/           # SQLite `inference_usage` ledger, billing reconciliation, reporting
worker/
  runner.py                # Stdlib-only GPU case executor (source/command policy and timeouts)
docs/
  reproduction-guide.md    # Clean-install, offline verification, CLI & licensing guide
  demo-walkthrough.md      # Narrative trace: CUDA/115, CUDA/20, CUDA/189->90, Day 5 unseen test
```

### Key Design Invariants

- **Credential & prompt isolation**: Raw prompts, API keys, and auth headers are never written to SQLite, `batch.json`, `job.json`, or `kernel.py`. Only `prompt_sha256` digests are stored.
- **Held-out split enforcement**: `recursor.benchmarks.prompt_for()` rejects `heldout` tasks during development and evolution.
- **Audit-gated rankings**: Supplementary 67M-element GPU audits disqualify shortcut candidates while preserving their original timing traces.
- **Incumbent anchoring & noise gating**: Skill promotion requires beating the incumbent anchor and clearing the `2×` timing noise margin.

---

## Attribution

Benchmark tasks, reference implementations, and base test harnesses are derived from NVIDIA [ComputeEval](https://github.com/NVIDIA/compute-eval) (`2026-1-problems.tar.gz`, pinned commit `a7010c15104402ea085e66baf845c60cd0f9991e`, archive SHA-256 `f5c656daffea59c7212ddda7fb2204edee9f2aa06316d58dac8597381b9c3ee8`).
