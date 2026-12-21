# RECURSOR — Social Copy (7 Ready-to-Post Drafts)

Strict ground truth only. Every number below comes from `runs/day3/FROZEN_GEN5.json`, `runs/day5/summary.json`, `artifacts/usage-report.html`, and `artifacts/day4-report.html`. Zero external URLs, zero hype.

---

## 01 — Thesis

We built RECURSOR to test one honest question:

Can a lightweight LLM (`claude-haiku-5-5`) optimize CUDA kernels in a self-evolving harness—extracting reusable skills from dev tasks, validating them behind strict gates, and transferring them to unseen problems—for under $1 total?

5 days, 359 LLM calls, 164/164 offline tests, and 1 sealed 8-task held-out exam later:
- Dev incumbent floor (12 tasks): **0.833× → 1.186×** (11/12 → 12/12 solved)
- Sealed held-out (8 tasks): **A 8/8 (1.208×) · B 7/8 (1.222×) · C 6/8 (1.170×)**
- Total LLM spend: **$0.7047 reconciled ($0.7064 effective)**

It improved dev performance and hit real negative transfer on held-out. Both results are in the release.

---

## 02 — Dev Evolution (G0 → G5)

Dev evolution across 12 CUDA tasks (3 strategies per task, 36 candidates per generation, Tesla T4 SM 7.5):

- **G0 (baseline):** 11/12 solved · beats ref 8/12 · single-gen 0.833× · floor **0.833×**
- **G1:** 10/12 solved · beats ref 6/12 · single-gen 0.992× · floor **1.057×**
- **G2:** 10/12 solved · beats ref 5/12 · single-gen 0.544× · floor **1.061×**
- **G3:** 10/12 solved · beats ref 7/12 · single-gen 0.566× · floor **1.067×**
- **G4:** 12/12 solved · beats ref 10/12 · single-gen 1.119× · floor **1.147×**
- **G5 (frozen):** 12/12 solved · beats ref 9/12 · single-gen 1.038× · floor **1.186×**

Single-generation geomean dipped badly in G2 (0.544×) and G3 (0.566×) before hardening + incumbent CUDA guidance pulled G4 and G5 to **12/12 solved**.

Snapshot chain G1→G5 is SHA-256 verified (`6d41c276b5cc5161…`, commit `43703fc`). G1–G5 GPU time: **2,028.24s across 33 batches**.

---

## 03 — `ptxas` Telemetry

Guessing about GPU performance from wall-clock time alone hides what the compiler actually did.

On Day 4 (Patch A), we wired `ptxas` telemetry directly into the harness so every compiled candidate reports register count, shared memory, and spill bytes.

In the Day 5 sealed run (72 evaluated candidates):
- **72/72** candidates reported register counts
- Register range: **10–72 regs/thread** (median **29**)
- Register spills: **0/72** (`spill_bytes = 0` across every candidate)

On `CUDA/99`, all three Arm C candidates compiled cleanly with zero spills (18–26 regs, 128–4,096 B smem)—proving the failure was algorithmic correctness, not register pressure.

---

## 04 — Failure Museum

Most of the value in RECURSOR came from what our gates *rejected*, not what they promoted.

Highlights from the Failure Museum:
- **`CUDA/115` (Day 2 baseline):** 3/3 candidates rejected by the 67M workload audit after taking a **0.008 ms shortcut**. Without that audit, fake speedups would have poisoned the baseline.
- **9/10 candidate skills rejected:** Between G1 and G5, **9 candidate skills were rejected** by the incumbent-anchored promotion gate, **2× noise threshold**, and **2-task transfer validation**. Only **1 skill** survived (`gen2-parallel-reduction-restructuring-refinement-for-reduction-tasks-from-cuda-189-parallel-candidate`).
- **`CUDA/106` (Day 5 Kronecker product):** Arm A solved 2/3 (8.381 ms, 0.769×); Arms B and C both hit 3/3 timeouts.

Strict rejection gates keep a self-improving loop honest.

---

## 05 — Day 5 Sealed 3-Way Ablation

Before touching any held-out task, we froze Gen 5 (`6d41c276b5cc5161…`) and ran a leakage audit: **0 findings across 17 files** covering all 8 sealed tasks.

Then we ran a matched, blinded, interleaved 3-way ablation on Tesla T4 (72 candidates + fresh NVIDIA references in the same batches, **693.21s across 5 batches**):

- **Arm A — Vanilla Haiku (Gen 0):** 8/8 solved · 7/8 first-cand · 5/8 beats ref · **1.208×** geomean
- **Arm B — Hardened Harness (0 skills):** 7/8 solved · 7/8 first-cand · 5/8 beats ref · **1.222×** geomean
- **Arm C — RECURSOR (Frozen Gen 5):** 6/8 solved · 6/8 first-cand · 4/8 beats ref · **1.170×** geomean

Paired comparisons on jointly solved tasks:
- **C vs B (n=6):** 1.011× (2W / 1L / 3T)
- **C vs A (n=6):** 0.967× (2W / 3L / 1T)
- **B vs A (n=7):** 0.948× (2W / 5L / 0T)

On jointly solved tasks, Arm C roughly tied Arm B. On overall solve rate, the frozen single-skill policy lost to both baselines.

---

## 06 — Negative Transfer on `CUDA/99`

The sharpest lesson of the entire sprint happened on **CUDA/99 (Hierarchical L2 norm, ref 1.097 ms)**:

- **Arm A (Vanilla):** 3/3 correct · best **0.580 ms** (**1.891×** vs ref)
- **Arm B (Hardened, 0 skills):** 3/3 correct · best **0.646 ms** (**1.699×** vs ref)
- **Arm C (RECURSOR, 1 reduction skill):** **0/3 correct** (all 3 strategies `incorrect`)

All three Arm C attempts compiled with zero register spills (18–26 regs/thread, 128–4,096 B smem). The single validated reduction skill derived from `CUDA/189` caused clean, deterministic **negative transfer** when injected into a different reduction kernel.

Why this matters: skill transfer is not monotonically safe. Passing a dev gate on 12 tasks does not guarantee zero regression on unseen siblings.

---

## 07 — Cost & Open-Source Release

Full observability across Days 1–5 (`usage-report.html`):

- **359 total LLM calls** (356 completed, 3 started/unbilled in G4)
- **0 inference errors**
- **1,966** input tokens · **1,241,085** output tokens · **694,135** cache tokens
- **$0.7047 reconciled billed cost** (354/359) · **$0.7064 effective cost** (356/359)
- Run split: Day 1 `$0.0026` · Day 2 `$0.0734` · Day 3–4 evolution `$0.5075` · Day 5 ablation `$0.1213` billed (`$0.1230` effective)
- Verification: **164/164 offline tests**, **0 leakage findings**, **SHA-256 chained G1–G5 snapshots**

Everything—the technical paper, interactive explainer, Days 1–5 sprint reports, usage ledger, and share cards—is linked from `artifacts/release-dashboard.html`.

Less than 71 cents to run a full, auditable, honest experiment.
