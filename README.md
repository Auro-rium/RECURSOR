# RECURSOR

**Execution-grounded, self-improving CUDA kernel engineering — measured honestly on real NVIDIA GPUs.**

[![Live Report](https://img.shields.io/badge/Live%20Report-recursor--lab.vercel.app-b6f56e?style=flat-square&labelColor=191f19)](https://recursor-lab.vercel.app)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B%20stdlib--only-6be5c4?style=flat-square&labelColor=191f19)](#quickstart)
[![GPU](https://img.shields.io/badge/NVIDIA-T4%20sm__75%20·%20CUDA%2013.0-efbc79?style=flat-square&labelColor=191f19)](#final-results-days-15)
[![License: MIT+NC](https://img.shields.io/badge/License-MIT%2BNC-a0afa0?style=flat-square&labelColor=191f19)](LICENSE)

![RECURSOR moving graphs — Dev Evolution (G0→G5), Sealed Day 5 Held-Out 3-Way Ablation, and Compute Telemetry](artifacts/recursor-graphs.gif)

---

## Explore the Release

- **Live Interactive Hub**: [https://recursor-lab.vercel.app](https://recursor-lab.vercel.app) *(all 9 views in one app: Overview, Paper, Explainer, Days 1–5, Usage)*
- **Paper**: [PDF (`docs/paper.pdf`)](docs/paper.pdf) · [Markdown (`docs/paper.md`)](docs/paper.md) · [Interactive HTML](artifacts/recursor.html#paper)
- **Guides**: [Reproduction Guide](docs/reproduction-guide.md) · [Demo Walkthrough](docs/demo-walkthrough.md) · [Changelog](CHANGELOG.md)
- **Local Single-File App**: [`artifacts/recursor.html`](artifacts/recursor.html) ([Day 5 Ablation](artifacts/recursor.html#day5) · [Explainer](artifacts/recursor.html#explainer))

---

## What Is RECURSOR?

RECURSOR synthesizes competing CUDA kernels with a pinned LLM (`anthropic/claude-haiku-5-5`, stateless fresh threads), compiles them with `nvcc --ptxas-options=-v`, benchmarks them on private **NVIDIA Tesla T4** workers (`sm_75`, CUDA 13.0) using 30-sample CUDA-event medians, reflects on diffs and register/shared-memory telemetry, and gates reusable optimization skills behind **incumbent anchoring**, **`2×` timing noise margins**, and **2-task transfer validation** — all with **zero external runtime Python dependencies** and a transactional SQLite ledger.

### Honest TL;DR

- **The engineering worked rigorously**: On `12` development tasks (`G0 → G5`), incumbent-anchored evolution with `ptxas` telemetry raised solve rate from `11/12` → **`12/12`** and incumbent floor geomean from `0.833×` → **`1.186×`** vs. NVIDIA references — while catching a `67,108,864`-element shortcut (`CUDA/115`) and recovering it to a valid **`2.36 ms`** kernel.
- **Total cost for the entire 5-day sprint**: **`$0.706`** effective inference spend (`359` calls) and **`45.4 min`** of Tesla T4 GPU time (`2.5%` of a 30h Kaggle quota).
- **The negative transfer finding (why we report real numbers)**: On the sealed, blinded **8-task held-out ablation**, naive cross-task Markdown skill injection did **not** beat the Vanilla or Hardened arms (`C: 6/8, 1.170×` vs `B: 7/8, 1.222×` vs `A: 8/8, 1.208×`). On `CUDA/99`, the promoted reduction skill caused floating-point `EPSILON` (`1e-5`) assertion drift (**0/3** with skill vs **3/3** without). That exact failure mode motivates **RECURSOR v2**: numerical-contract and precision gating on skill retrieval.

---

## Final Results (Days 1–5)

Evaluated with pinned `anthropic/claude-haiku-5-5` on Tesla T4 (`sm_75`, CUDA 13.0) across **20 ComputeEval 2026.1 tasks** (12 `development`, 8 sealed `heldout`).

### 1. Development Evolution (`G0 → G5`, 12 tasks)

Source: [`runs/day3/FROZEN_GEN5.json`](runs/day3/FROZEN_GEN5.json) (hash-chained snapshot `6d41c276b5cc5161...`, 1 validated skill / 9 rejected).

| Gen | Solved | Beats Ref | Single-Gen Geomean | Incumbent Floor Geomean |
|---:|---:|---:|---:|---:|
| **G0** (Baseline) | 11 / 12 | 8 / 12 | `0.833×` | `0.833×` |
| **G1** | 10 / 12 | 6 / 12 | `0.992×` | `1.057×` |
| **G2** | 10 / 12 | 5 / 12 | `0.544×` | `1.061×` |
| **G3** | 10 / 12 | 7 / 12 | `0.566×` | `1.067×` |
| **G4** *(Patch A+B)* | **12 / 12** | **10 / 12** | **`1.119×`** | `1.147×` |
| **G5** *(Frozen)* | **12 / 12** | 9 / 12 | `1.038×` | **`1.186×`** |

*Incumbent floor* = `geomean(g0_reference_median_ms / min_verified_candidate_median_ms_through_gen)` across solved tasks. `CUDA/115` was disqualified by a 67,108,864-element audit in G0 (`0.0075 ms` fake `319×` speedup) and recovered to **`2.3610 ms`** by G5.

### 2. Sealed Held-Out 3-Way Ablation (Day 5, 8 unseen tasks)

Source: [`runs/day5/summary.json`](runs/day5/summary.json) (72 candidates, 5 matched blinded T4 batches, `693.21 s` GPU time, `0` leakage findings across 17 files).

| Arm | Solved | Beats Ref | Geomean vs Ref | Status Counts |
|---|---:|---:|---:|---|
| **A** — Vanilla Haiku (Gen 0) | **8 / 8** | 5 / 8 | `1.208×` | 22 correct, 1 incorrect, 1 timeout |
| **B** — Hardened Harness (0 Skills) | 7 / 8 | 5 / 8 | **`1.222×`** | 21 correct, 3 timeout |
| **C** — RECURSOR (Frozen Gen 5) | 6 / 8 | 4 / 8 | `1.170×` | 18 correct, 3 incorrect, 3 timeout |

- **Paired C vs B** (6 jointly solved): **`1.011×` geomean** (2W / 3T / 1L) — won `CUDA/114` (`+14.5%`) and `CUDA/136` (`+2.2%`).
- **Paired C vs A** (6 jointly solved): **`0.967×` geomean** (2W / 1T / 3L).
- **Scoreboard**: `geomean_vs_ref ≥ 1.00×` **PASS** (`1.170×`) · `leakage = 0` **PASS** · `solved ≥ 7/8` **MISS** (`6/8`) · `0 regressions` **MISS** (`2`) · `paired ≥ 1.20×` **MISS**.

### 3. Compute & Billing Totals

- **Inference ledger** ([`runs/usage-summary.json`](runs/usage-summary.json)): `359` total calls (`356` completed, `3` started/unbilled), **`$0.706`** effective cost (`$0.705` reconciled billed across `354` calls).
- **Evolution GPU (`G1–G5`)**: `2,028.24 s` (`33.80 min`) across `33` Kaggle batches.
- **Day 5 Ablation GPU**: `693.21 s` (`11.55 min`) across `5` Kaggle batches.
- **Offline test suite**: `164/164` tests passing (stdlib-only, no GPU or API keys needed).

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

For live Kaggle/Backboard execution (`recursor run baseline`, `recursor evolve`, `recursor ablate`, `recursor usage --sync-billing`), snapshot chain verification, and troubleshooting, see the [Reproduction Guide](docs/reproduction-guide.md).

---

## Repository Layout

```text
recursor/
  cli.py                   # Unified `recursor` CLI (JSON output, deterministic exit codes 0-6)
  inference.py             # Stateless BackboardClient (fresh thread, memory/web-search off)
  benchmarks.py            # Pinned ComputeEval 2026.1 20-task adapter + 30-sample CUDA-event timing
  kaggle_worker.py         # Private Kaggle kernel packager, resume polling, SHA-256 verifier
  storage.py               # WAL-mode SQLite Store for runs, events, batches, and GPU budget ledger
  reporting_theme.py       # Canonical dark-moss + electric-lime report theme helpers
  arena/                   # Day 2 baseline orchestrator, 67M CUDA/115 audit, leaderboard reporting
  evolution/               # Days 3-4 skill loop, snapshots, transfer validation, Skill DNA
  ablation/                # Day 5 sealed 8-task 3-way ablation, blind IDs, replay verifier
  observability/           # SQLite `inference_usage` ledger, billing reconciliation, reporting
worker/
  runner.py                # Stdlib-only GPU case executor (source/command policy and timeouts)
artifacts/
  recursor.html            # Unified single-file interactive hub (all 9 views)
  recursor-graphs.gif      # Animated summary of moving graphs
  social/                  # 7 publication cards (2400×1350) + launch copy
docs/
  paper.md / paper.pdf     # Full technical report by Aurorium Nexus
  reproduction-guide.md    # Clean-install, offline verification, CLI & licensing guide
  demo-walkthrough.md      # Narrative trace: CUDA/115, CUDA/20, CUDA/189→90, Day 5 unseen test
```

### Key Design Invariants

- **Credential & prompt isolation**: Raw prompts, API keys, and auth headers are never written to SQLite, `batch.json`, `job.json`, or `kernel.py`. Only `prompt_sha256` digests are stored.
- **Held-out split enforcement**: `recursor.benchmarks.prompt_for()` rejects `heldout` tasks during development and evolution.
- **Audit-gated rankings**: Supplementary 67M-element GPU audits disqualify shortcut candidates while preserving their original timing traces.
- **Incumbent anchoring & noise gating**: Skill promotion requires beating `min(current_gen_base, all_time_incumbent)` and clearing `max(5%, 2× measured_noise)` across 2 transfer tasks.

---

## Attribution, Author & License

- **Author**: **Aurorium Nexus**
- **License**: **MIT+NC** (MIT License with Non-Commercial Restriction) — see [`LICENSE`](LICENSE) for full terms.
- **Benchmark attribution**: Tasks, reference implementations, and base test harnesses are derived from NVIDIA [ComputeEval](https://github.com/NVIDIA/compute-eval) (`2026-1-problems.tar.gz`, pinned commit `a7010c15104402ea085e66baf845c60cd0f9991e`, archive SHA-256 `f5c656daffea59c7212ddda7fb2204edee9f2aa06316d58dac8597381b9c3ee8`).
