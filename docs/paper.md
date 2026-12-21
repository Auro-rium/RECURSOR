# RECURSOR: Execution-Grounded Skill Evolution for Autonomous CUDA Kernel Engineering

**Author:** Aurorium Nexus  
**Date:** December 21, 2026  
**Benchmark:** NVIDIA ComputeEval 2026.1 (20-task pinned split: 12 development, 8 sealed held-out)  
**Hardware:** Private Kaggle Tesla T4 workers (`sm_75`, CUDA 13.0, internet disabled)  
**Model:** `anthropic/claude-haiku-5-5` (stateless Backboard API)  
**Frozen Artifact:** Gen 5 snapshot SHA-256 `6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70` (git commit `43703fc`)  
**Total Cost (Days 1–5):** `$0.7047` reconciled (`$0.7064` effective) across 359 inference calls

> **Navigation:** [Release Dashboard](../artifacts/release-dashboard.html) · [Explainer](../artifacts/explainer.html) · [Day 5 Final Report](../artifacts/day5-report.html) · [HTML Paper](paper.html)

---

## 1. Abstract

Autonomous CUDA kernel synthesis promises faster GPU engineering, yet LLM-driven optimization loops frequently fail in three predictable ways: accepting weak-baseline false positives as genuine speedups, passing small unit tests via incomplete or numerically divergent kernels, and silently overfitting to development tasks. We present **RECURSOR**, an execution-grounded agent and skill-evolution framework evaluated on a pinned 20-task slice of NVIDIA ComputeEval (`12` development, `8` sealed held-out) using disposable Tesla T4 workers (`sm_75`, CUDA 13.0) and a single compact model (`anthropic/claude-haiku-5-5`).

Across five evolutionary generations (`G0` → frozen `G5`), RECURSOR's hardened loop — combining an incumbent-anchored promotion gate (`min(base, incumbent, best_verified_ms)` with a `max(5%, 2× noise)` improvement bar), two-task transfer validation, `ptxas` hardware telemetry (Patch A), and incumbent CUDA source guidance (Patch B) — improved development performance from `11/12` solved at `0.833×` geomean vs. NVIDIA reference in `G0` to `12/12` solved at `1.119×` single-generation geomean in `G4` and `1.038×` single-generation / `1.186×` cumulative incumbent floor in `G5`, including a `16.2×` speedup on `CUDA/121` (`31.786 ms → 1.957 ms`). A 67,108,864-element workload audit caught and disqualified a `0.00752 ms` shortcut on `CUDA/115` that had passed the smaller harness test, while post-hoc incumbent anchoring demoted a weak-baseline false positive on `CUDA/20`. Only `1/10` proposed skills survived strict transfer validation.

On the **sealed Day 5 8-task 3-way ablation** (`72` candidates plus matched fresh NVIDIA references, `0` leakage findings across `17` audited files), Arm A (Vanilla Haiku) solved `8/8` (`1.208×` geomean), Arm B (Hardened Harness, 0 skills) solved `7/8` (`1.222×` geomean), and Arm C (Frozen Gen 5 RECURSOR) solved `6/8` (`1.170×` geomean). Paired speedups on jointly solved tasks were `C/B = 1.011×`, `C/A = 0.967×`, and `B/A = 0.948×`. Thus, four of five locked optimization targets missed, while aggregate reference parity (`1.170× ≥ 1.00×`) and leakage hygiene (`0 findings`) passed. Error analysis reveals concrete negative transfer: the single validated reduction skill caused `CUDA/99` (Hierarchical L2 norm) to fail the exact assertion `fabs(l2norm - expectedOutput[i]) <= EPSILON` in `0/3` Arm C candidates versus `3/3` passing without the skill. All five days of experimentation totaled `$0.7047` reconciled (`$0.7064` effective), demonstrating that rigorous, low-cost execution-grounded ablation exposes negative transfer before skills are deployed.

---

## 2. Motivation & Threat Model

Evaluating autonomous GPU optimization agents requires defending against failure modes that inflate apparent progress on code benchmarks:

1. **Weak-Baseline False Positives.** When a candidate skill is promoted solely by beating a weak single-generation baseline rather than the best verified historical implementation, noisy regressions masquerade as breakthroughs. Without incumbent anchoring, an evolution loop oscillates around poor baselines and retains spurious rules.
2. **Silent Correctness Bugs & Workload Shortcuts.** Small unit tests frequently fail to exercise full benchmark launch geometry or reduction scales. On `CUDA/115` (*Coalesced odd/even separation*), a `G0` candidate passed the unit test while producing an incomplete output in `0.00752 ms` — an apparent `319×` speedup against the `2.403 ms` NVIDIA reference. Only a full `67,108,864`-element randomized audit caught the discrepancy.
3. **Noisy Tesla T4 Reference Timings.** Shared cloud T4 GPUs exhibit non-trivial run-to-run latency jitter. Across the Day 5 sealed tasks, matched fresh NVIDIA reference noise ranged from `0.13%` (`CUDA/99`) and `0.14%` (`CUDA/114`) up to `5.42%` (`CUDA/126`) and `10.45%` (`CUDA/106`). Comparing candidates against stale cached reference timings corrupts speedup claims.
4. **Prompt Leakage & Evaluation Contamination.** If an evolutionary loop observes held-out task prompts, source code, or failure traces, measured generalization is meaningless. RECURSOR enforces a hard code-level firewall (`recursor.benchmarks.prompt_for()` rejects `heldout` tasks), stores only `prompt_sha256` digests in SQLite, and audits repository/run artifacts for held-out identifiers (`0` findings across `17` files).

---

## 3. System Architecture

RECURSOR separates stateless LLM synthesis from isolated GPU execution and immutable billing/evidence accounting:

- **Coordinator (`recursor/cli.py`, `recursor/arena/`, `recursor/evolution/`)**: Orchestrates multi-strategy synthesis (`direct`, `memory`, `parallel`), verifies qualification state, packages blinded worker batches, and enforces snapshot hash chains (`G1 → G5`).
- **Stateless Inference Layer (`recursor/inference.py`)**: Dispatches requests to `anthropic/claude-haiku-5-5` via Backboard with fresh threads, memory disabled, and web search disabled. Records latency, token breakdowns, and `prompt_sha256` digests in WAL-mode SQLite (`runs/recursor.sqlite`).
- **Isolated GPU Worker (`recursor/kaggle_worker.py`, `worker/runner.py`)**: Runs disposable private Kaggle Tesla T4 kernels (`sm_75`, CUDA 13.0) with internet disabled, strict command/source policy, per-case timeouts, `ptxas` compilation telemetry capture, and 30-sample CUDA-event timing interleaved with matched fresh NVIDIA references.
- **Audit & Observability Ledger (`recursor/arena/audit.py`, `recursor/observability/`)**: Executes supplementary workload-scale audits (e.g., 67,108,864-element verification on `CUDA/115`), disqualifies invalid candidates while retaining their raw timing traces, and reconciles Backboard billing records against local inference call rows.

```text
[Task Manifest: 12 Dev / 8 Sealed Held-Out Firewall]
        │
        ▼
[Stateless Synthesis (claude-haiku-5-5): direct | memory | parallel + Patch B]
        │ (prompt_sha256 only → SQLite Ledger)
        ▼
[Blinded Batch Packager + SHA-256 Verifier]
        │
        ▼
[Private Kaggle Tesla T4 Worker (sm_75, CUDA 13.0, internet off)]
  ├── Compile + Patch A ptxas parser (regs, smem, spills)
  ├── Correctness suite + 67M-element workload audit
  └── 30-sample CUDA-event timing + matched fresh NVIDIA ref
        │
        ▼
[Incumbent-Anchored Gate & Skill Evolution Loop]
  ├── Anchor: min(base, incumbent, best_verified_ms)
  ├── Bar: max(5%, 2× noise)
  └── 2-task transfer validation → Hash-chained Snapshot (G1→G5)
```

---

## 4. Hardened Skill Evolution Loop

To prevent oscillation and spurious skill accumulation, RECURSOR hardens every transition between generations:

### 4.1 Incumbent-Anchored Promotion Gate

Every candidate kernel is evaluated against a monotonically tightening anchor rather than the previous generation's mean or a single weak baseline:

$$\text{anchor}(t) = \min\!\left(\text{base\_ms}(t),\; \text{incumbent\_ms}(t),\; \text{best\_verified\_ms}(t)\right)$$

Promotion requires passing full correctness (plus workload audit where defined) **and** beating the anchor by at least the noise-aware margin:

$$\text{gain} \ge \max\!\left(5\%,\; 2 \times \text{noise\_pct}\right)$$

### 4.2 Two-Task Transfer Validation

Reflection over execution traces and `ptxas` diagnostics emits candidate skills in Markdown. Before a skill enters the active registry, it must pass **two-task transfer validation** across distinct development tasks — not merely reproduce a speedup on the originating task. Across `G1–G5`, reflection produced `59` observations and `10` candidate skills; only `1/10` (`gen2-parallel-reduction-restructuring-refinement-for-reduction-tasks-from-cuda-189-parallel-candidate`) passed validation.

### 4.3 Patch A (`ptxas` Hardware Telemetry) & Patch B (Incumbent Source Guidance)

Introduced prior to `G4` (commit `83e1133`):
- **Patch A (`ptxas` Telemetry):** Parses `ptxas` compiler output to capture registers per thread, static/dynamic shared memory bytes, and register spill store/load bytes for every candidate, grounding reflection in real hardware resource constraints rather than opaque timing deltas.
- **Patch B (Incumbent Source Guidance):** Passes the task's best verified incumbent CUDA implementation into the `parallel` strategy prompt so new candidates iterate on proven correct structure instead of rediscovering boilerplate from scratch.

---

## 5. Development Results (`G0–G5`)

Table 1 summarizes verified development performance across all 12 development tasks (8 hard, 4 medium), pulled directly from `runs/day3/FROZEN_GEN5.json`.

| Generation | Solved | Beats Ref | Single-Gen Geomean | Incumbent Floor Geomean | GPU Sec (`G1–G5`) | Billed USD |
|---:|---:|---:|---:|---:|---:|---:|
| **G0** (Baseline) | 11 / 12 | 8 / 12 | 0.833× (`0.8328`) | 0.833× (`0.8328`) | — | `$0.0734` |
| **G1** | 10 / 12 | 6 / 12 | 0.992× (`0.9917`) | 1.057× (`1.0570`) | 371.55 s | `$0.0898` |
| **G2** | 10 / 12 | 5 / 12 | 0.544× (`0.5436`) | 1.061× (`1.0606`) | 373.24 s | `$0.0791` |
| **G3** | 10 / 12 | 7 / 12 | 0.566× (`0.5662`) | 1.067× (`1.0675`) | 425.70 s | `$0.1099` |
| **G4** | **12 / 12** | **10 / 12** | **1.119×** (`1.1191`) | 1.147× (`1.1469`) | 422.71 s | `$0.1293`* |
| **G5** (Frozen) | **12 / 12** | 9 / 12 | 1.038× (`1.0381`) | **1.186×** (`1.1864`) | 435.05 s | `$0.0993` |

*\*`G4` has 62/65 requests reconciled to billed USD (3 `started`, unbilled rows). Total `G1–G5` GPU time: `2,028.24 s` across `33` batches. Prior Day 1 smoke/qualification: `$0.002595` (2 calls).*

### Key Development Highlights

- **Monotonic Incumbent Floor:** While single-generation geomean dipped in `G2` (`0.544×`) and `G3` (`0.566×`) during exploratory mutation, the cumulative incumbent floor rose monotonically from `0.833×` (`G0`) to `1.186×` (`G5`), and solved count reached `12/12` in both `G4` and `G5`.
- **`CUDA/121` (Red-black Gauss-Seidel Poisson solver, stencils, hard):** Progressed from `31.786 ms` (`candidate-121-direct`, `G0`) to `1.957 ms` (`gen5-121-parallel`, `G5`) — **16.2× faster** than `G0` (matched NVIDIA reference: `0.203 ms`).
- **`CUDA/115` (67M-element workload audit catch):** `G0` `candidate-115-direct` passed small tests in `0.00752 ms` (apparent `319×` speedup vs. `2.403 ms` reference) but failed the 67,108,864-element workload audit. By `G5`, RECURSOR achieved a verified `2.361 ms` incumbent (`gen5-115-direct`).
- **Skill Validation Funnel (`1/10`):** Out of `59` reflection observations and `10` proposed skills (`2` per generation, `G1–G5`), **9 were rejected** by the hardened transfer/verification gate and **1 was validated**: `gen2-parallel-reduction-restructuring-refinement-for-reduction-tasks-from-cuda-189-parallel-candidate`.

### Hash-Chained Snapshot Freeze (`G1 → G5`)

Frozen Gen 5 snapshot (`runs/day3/FROZEN_GEN5.json`) binds commit `43703fc` to SHA-256 `6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70` with `strategy_overrides_exists: false`:

- `G1`: `6379a0f1009d5918…` (parent: `null`)
- `G2`: `c60078482ceb1102…` (parent: `6379a0f1…`)
- `G3`: `794d68ba7e4e69a5…` (parent: `c6007848…`)
- `G4`: `4b2ae2a81cb4474e…` (parent: `794d68ba…`)
- `G5`: `6d41c276b5cc5161…` (parent: `4b2ae2a8…`)

---

## 6. Sealed Held-Out 3-Way Ablation — Day 5

To isolate the causal effect of the hardened harness versus the evolved skill, Day 5 evaluated **8 previously unseen held-out tasks** (`4` hard, `4` medium; 2 per family) across three blinded, interleaved arms (`3` strategies per task per arm = `72` evaluated candidates + matched fresh NVIDIA references) across `5` T4 batches (`693.21 s` GPU time, `$0.1230` Day 5 inference spend, `0` inference errors).

### 6.1 Aggregate Arm Comparison

| Arm | Solved @ 3 | 1st-Cand Correct | Beats Ref | Geomean vs. Ref | Mean vs. Ref | Regressions vs. A | Status Counts |
|---|---:|---:|---:|---:|---:|---:|---|
| **A — Vanilla Haiku (Gen 0)** | **8 / 8** (100.0%) | 7 / 8 | 5 / 8 | 1.208× | 1.361× | 0 | 22 ok, 1 err, 1 timeout |
| **B — Hardened Harness (0 Skills)** | 7 / 8 (87.5%) | 7 / 8 | 5 / 7 | **1.222×** | **1.373×** | 1 | 21 ok, 3 timeout |
| **C — RECURSOR (Frozen Gen 5)** | 6 / 8 (75.0%) | 6 / 8 | 4 / 6 | 1.170× | 1.322× | 2 | 18 ok, 3 err, 3 timeout |

### 6.2 Paired Speedup Matrix (Jointly Solved Tasks)

| Comparison | Joint Tasks | Geomean Speedup | Median Speedup | W / T / L | Interpretation |
|---|---:|---:|---:|---:|---|
| **C / B** (RECURSOR vs. Hardened) | 6 | **1.011×** (`1.0107`) | 1.011× | 2 / 3 / 1 | Isolated skill effect (marginal) |
| **C / A** (RECURSOR vs. Vanilla) | 6 | **0.967×** (`0.9674`) | 0.977× | 2 / 1 / 3 | Total system effect (slight loss) |
| **B / A** (Hardened vs. Vanilla) | 7 | **0.948×** (`0.9485`) | 0.960× | 2 / 0 / 5 | Harness rules alone (slight loss) |

### 6.3 Per-Task Held-Out Results (Matched Fresh NVIDIA References)

| Task ID | Title (Family, Diff.) | Ref ms (Noise) | Arm A ms (×Ref) | Arm B ms (×Ref) | Arm C ms (×Ref) |
|---|---|---:|---:|---:|---:|
| `CUDA/106` | Kronecker matrix product (`tiled_numerics`, med) | 6.441 (10.45%) | 8.381 (0.769×) | *timeout* (0/3) | *timeout* (0/3) |
| `CUDA/114` | Shared-mem bilinear interp. (`stencils`, med) | 0.829 (0.14%) | 1.150 (0.721×) | 1.290 (0.643×) | 1.126 (0.736×) |
| `CUDA/124` | 2D wave propagation (`stencils`, hard) | 0.597 (0.21%) | 0.189 (3.162×) | 0.196 (3.047×) | 0.195 (3.070×) |
| `CUDA/126` | Sparse CSR mat-vec (`tiled_numerics`, hard) | 0.171 (5.42%) | 0.154 (1.109×) | 0.142 (1.202×) | 0.157 (1.087×) |
| `CUDA/136` | Grid-stride max reduction (`reductions`, hard) | 0.314 (1.02%) | 0.253 (1.240×) | 0.310 (1.013×) | 0.303 (1.036×) |
| `CUDA/172` | Occupancy-aware pairwise dist. (`memory_layout`, hard) | 0.606 (2.36%) | 0.611 (0.991×) | 0.581 (1.042×) | 0.590 (1.027×) |
| `CUDA/22` | Tiled matrix transpose (`memory_layout`, med) | 0.854 (0.37%) | 0.849 (1.005×) | 0.885 (0.965×) | 0.872 (0.979×) |
| `CUDA/99` | Hierarchical L2 norm (`reductions`, med) | 1.097 (0.13%) | 0.580 (1.891×) | 0.646 (1.699×) | **incorrect** (0/3) |

### 6.4 Sunday Scoreboard (Locked Targets)

| Criterion | Measured | Target | Status |
|---|---:|---:|:---:|
| Held-out solved (Arm C) | **6 / 8** | ≥ 7 / 8 | **MISS** |
| Correctness regressions vs. Arm A | **2** | 0 | **MISS** |
| Paired speedup C vs. A (jointly solved) | **0.967×** | ≥ 1.20× | **MISS** |
| Paired speedup C vs. B (jointly solved) | **1.011×** | ≥ 1.20× | **MISS** |
| Aggregate geomean vs. NVIDIA ref | **1.170×** | ≥ 1.00× | **PASS** |
| Held-out leakage audit (17 files) | **0 findings** | 0 findings | **PASS** |

---

## 7. Failure Analysis & Negative Transfer

1. **`CUDA/99` — Numerical Contract Violation (Negative Transfer).** The single validated reduction skill (`gen2-parallel-reduction-restructuring-refinement-for-reduction-tasks-from-cuda-189-parallel-candidate`) was injected across all 8 held-out tasks in Arm C — including `CUDA/99` (*Hierarchical L2 norm*). While Arm A (`3/3` correct, best `0.580 ms`) and Arm B (`3/3` correct, best `0.646 ms`) passed cleanly, Arm C failed `0/3` candidates on the exact tolerance assertion: `fabs(l2norm - expectedOutput[i]) <= EPSILON`. Unconditional injection of a parallel-reduction restructuring heuristic altered floating-point accumulation order/precision enough to break strict `EPSILON` checks.
2. **`CUDA/106` — Execution Timeout (`45 s`).** On *Kronecker matrix product* (`ref = 6.441 ms`, high reference noise `10.45%`), Arm A solved `2/3` (`memory` `8.381 ms`, `parallel` `10.511 ms`, `direct` timeout), while all `3/3` candidates in both Arm B and Arm C hit the `45 s` per-case execution timeout. Because both B and C timed out identically with `0` shared memory bytes (`registers_per_thread` 38–50 vs. 29 in Arm A's fast kernel), the hardened harness prompt overhead/complexity likely steered generation toward slower non-tiled loops.
3. **`CUDA/20` — Weak-Baseline False Positive Demoted.** Earlier in development (`G2`), a stencil candidate skill appeared to improve `CUDA/20` (*One-dimensional stencil*) when compared against a weak single-generation baseline. Enforcing incumbent anchoring (`min(base, incumbent, best_verified_ms)`) and the `max(5%, 2× noise)` bar demoted the skill post-hoc to `rejected (verified_speedup)`, preventing a spurious rule from entering the frozen Gen 5 bundle.

![RECURSOR Day 4 Evolution & Gate Hardening Summary](../artifacts/day4-share.png)

![RECURSOR Day 5 Sealed 3-Way Ablation Summary](../artifacts/day5-share.png)

---

## 8. Cost Accounting, Limitations & Future Work

### 8.1 Reconciled Cost Accounting (Days 1–5)

From `runs/day5-billing-final.log`:
- **Reconciled billed total:** **`$0.7047`** (`$0.704686` across `354/359` uniquely matched billed calls)
- **Effective total:** **`$0.7064`** (`$0.70637035` across `356/359` covered calls, including `2` provider-fallback calls totaling `$0.001684`; `3` `started` rows in `G4` remain unbilled)
- **Provider-reported subtotal:** `$0.630395` (`318` calls)
- **By billing date:** `2026-12-19`: `$0.002595` (`2` calls); `2026-12-20`: `$0.242274` (`122` calls); `2026-12-21`: `$0.459817` (`230` calls)
- **Token & latency totals:** `1,243,051` total tokens (`1,966` fresh input, `1,241,085` output), `694,135` cache tokens (`28,570` cached input, `665,565` cache write), `6,183.43 s` cumulative inference wall-time (`avg 17.37 s/call`)
- **GPU execution:** `2,028.24 s` (`G1–G5`, `33` batches) + `693.21 s` (`Day 5`, `5` batches) on private Kaggle Tesla T4 workers.

### 8.2 Limitations

- **Single model family:** All experiments used `anthropic/claude-haiku-5-5`; stronger reasoning models may respond differently to `ptxas` telemetry and skill hints.
- **Unconditional skill injection:** Arm C injected the single validated reduction skill into all 8 held-out tasks (including `stencils`, `tiled_numerics`, `memory_layout`, and strict-tolerance `CUDA/99`), directly exposing cross-family and numerical-contract risk.
- **Small sample size:** 12 development and 8 held-out tasks yield wide confidence intervals on paired geomeans; single-task timeouts (`CUDA/106`) strongly move solve rates (`±12.5 pp`).
- **T4 hardware variance:** Shared Tesla T4 workers exhibited up to `10.45%` reference noise on `CUDA/106` and `5.42%` on `CUDA/126`.

### 8.3 Future Work (RECURSOR v2 Roadmap)

1. **Precision- and Contract-Gated Skill Retrieval:** Tag every validated skill with explicit applicability preconditions (operator family, reduction tolerance, `EPSILON` sensitivity, accumulation precision) and retrieve skills strictly when contracts match — preventing `CUDA/99`-style numerical regressions.
2. **Paired Fallback / Shadow Verification:** Run one skill-free candidate alongside skill-guided candidates within the same budget so regressions fall back cleanly to vanilla synthesis (`0` correctness regressions vs. Arm A).
3. **Adaptive Execution Timeouts & Early Kernel Profiling:** Detect pathological launch geometry or un-tiled `O(N^3)` loops before hitting the `45 s` hard timeout on tasks like `CUDA/106`.
4. **Multi-Model & Multi-GPU Replication:** Evaluate frontier and open-weights CUDA models across both `sm_75` (T4) and newer architectures (`sm_80`/`sm_89`/`sm_90`).

---

## Citation

```bibtex
@misc{auroriumnexus2026recursor,
  title  = {RECURSOR: Execution-Grounded Skill Evolution for Autonomous CUDA Kernel Engineering},
  author = {Aurorium Nexus},
  year   = {2026},
  note   = {Frozen Gen 5 SHA-256: 6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70}
}
```
