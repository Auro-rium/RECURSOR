# RECURSOR Demo Walkthrough

This walkthrough follows real execution-grounded traces from the Days 1–5 run on NVIDIA Tesla T4 (`sm_75`, CUDA 13.0) with pinned `anthropic/claude-haiku-5-5`—moving from a caught false speedup, through false-positive demotion and validated skill transfer, to an honest test on 8 unseen held-out kernels.

---

## 1. Catching a Fake 319× Speedup and Recovering — `CUDA/115`

**Task**: `CUDA/115` — *Coalesced odd/even separation* (`memory_layout`, medium)

- **The trap (Day 2, Gen 0)**: `candidate-115-direct` passed the original smaller correctness test and posted an apparent **0.0075 ms** median latency versus the **2.4026 ms** reference (**319×** apparent speedup).
- **The diagnosis**: A supplementary full-workload GPU audit (`day2-audit-115`) ran **67,108,864 elements** on Tesla T4. The candidate aborted with exit code `-6`:
  ```text
  test.out: test/test_main.cu:81: int launch(): Assertion `oddDataExpected_h[i] == oddData_h[i]' failed.
  ```
  The reference passed the same 67M audit (`elapsed_seconds: 16.33s`). `candidate-115-direct` was disqualified while preserving its original timing trace for analysis, leaving `CUDA/115` unsolved in Gen 0 (`11/12` dev tasks solved).
- **The recovery (Days 3–4, G1–G5)**: Once the 67M audit stayed enforced as a hard gate across evolution, the harness continued rejecting shortcut kernels (`disq=2` in G1, `disq=2` in G3, `disq=1` in G4, `disq=1` in G5) while verifying legitimate fixes:
  - **G1**: First verified solve (`gen1-115-memory`, `2.4540 ms`, `0.9883×` vs ref)
  - **G3**: Beat reference (`gen3-115-parallel`, `2.3736 ms`, `1.0274×` vs ref)
  - **G5**: Best incumbent (`gen5-115-direct`, **`2.3610 ms`**, `1.0180×` vs ref, SHA-256 `229b102ecec424f0...`)

---

## 2. Demoting a Weak-Baseline False Positive — `CUDA/20`

**Task**: `CUDA/20` — *One-dimensional stencil* (`stencils`, medium)

- **The initial claim (Gen 2)**: A refined stencil memory-layout skill extracted from `CUDA/231` (`gen2-staged-memory-layout-tuning-refinement-for-stencil-kernels-from-cuda-231-memory-candidate`) initially appeared to pass validation on `CUDA/20`:
  - Candidate: **`3.0069 ms`** (`noise_pct: 5.192%`)
  - Gen 2 baseline (`gen2-20-direct`): **`3.3533 ms`** (`+11.52%` gain)
- **The post-hoc audit & gate tightening (Pre-Gen 3)**: Comparing against the **Gen 0 incumbent** (`2.9262 ms`) instead of the weaker single-generation Gen 2 baseline revealed the candidate was actually **`-2.69%` slower** than what the system had already achieved, and below the tightened **`2×` noise threshold** (`10.384%`).
- **Outcome**: The skill was **demoted to `rejected`** in `runs/day3/skills/`. From Gen 3 onward, every skill promotion required beating the incumbent anchor and clearing the `2×` noise margin.

---

## 3. Validating One Real Skill Transfer — `CUDA/189 → CUDA/90`

**Skill**: `gen2-parallel-reduction-restructuring-refinement-for-reduction-tasks-from-cuda-189-parallel-candidate` (`reductions`)

- **Origin (`CUDA/189`, *Cooperative parallel prefix sum*, hard)**: In Gen 2, `gen2-189-parallel` used intra-warp `__shfl_up_sync` / `__shfl_down_sync` scans, cooperative grid sync (`cg::this_grid()`), and a single carry slot—achieving **2.643 ms** (`3.126×` vs reference, `noise_pct: 0.081%`). Meanwhile, `gen2-189-memory` failed correctness and was explicitly recorded as a failure condition.
- **Extracted principle**: Restructure reductions into per-thread partial accumulation → block-level tree reduction → single final combine, keeping accumulation coalesced and avoiding per-element atomics.
- **Independent validation (`CUDA/90`, *Shared-memory dot product*, medium)**:
  - Baseline best: `0.2914 ms` (`noise_pct: 0.423%`, 3/3 correct)
  - With skill (`val-gen2-parallel-re-g2-90-parallel`): **`0.1531 ms`** (`noise_pct: 1.104%`, 3/3 correct, 0 regressions)
  - Verified gain: **`+90.35%`** (`1.9035×` speedup ratio, clearing the 5% minimum bar)
  - Status: **`validated`** — the sole surviving skill across 10 proposed skills (1 validated, 9 rejected) frozen into [`runs/day3/FROZEN_GEN5.json`](../runs/day3/FROZEN_GEN5.json).

---

## 4. The Honest Unseen Held-Out Test — Day 5 (3-Way Ablation)

To avoid overfitting to the 12 `development` tasks, the frozen Gen 5 snapshot (`6d41c276...`) was evaluated on the **8 sealed `heldout` tasks** (never seen during evolution) using blind case IDs across 3 arms (72 candidates, 5 GPU batches, `693.21 s` GPU time):

- **Arm A** — Vanilla Haiku (Gen 0): **8/8** solved, `1.208×` geomean vs ref
- **Arm B** — Hardened Harness (0 Skills): **7/8** solved, `1.222×` geomean vs ref
- **Arm C** — RECURSOR (Frozen Gen 5, 1 validated skill): **6/8** solved, `1.170×` geomean vs ref

Paired **C vs B** (isolating the validated reduction skill, 6 jointly solved tasks): **`1.011×` geomean** (`2 wins / 1 loss / 3 ties`).

Three concrete held-out cases tell the real story:

1. **`CUDA/114` (*Shared-memory bilinear interpolation*, `stencils`) — `+14.5%` C vs B**
   - Arm C (`parallel`): **`1.1264 ms`** (`noise_pct: 1.42%`) vs Arm B (`memory`): **`1.2899 ms`** (`noise_pct: 0.14%`) → **`1.1451×`** speedup (though Arm A was `1.1496 ms`, so C vs A was `+2.1%`).
2. **`CUDA/136` (*Grid-stride maximum reduction*, `reductions`) — `+2.2%` C vs B**
   - Arm C (`parallel`): **`0.3034 ms`** (`noise_pct: 0.63%`) vs Arm B (`memory`): **`0.3102 ms`** (`noise_pct: 0.79%`) → **`1.0227×`** speedup (Arm A's `memory` hit `0.2535 ms`).
3. **`CUDA/99` (*Hierarchical L2 norm*, `reductions`) — Negative transfer via `EPSILON` drift**
   - Arm A (vanilla): **3/3 correct** (best `0.5801 ms`, `1.891×` vs ref)
   - Arm B (hardened, 0 skills): **3/3 correct** (best `0.6457 ms`, `1.699×` vs ref)
   - Arm C (with reduction skill): **0/3 correct** — all three strategies failed the floating-point tolerance check (`EPSILON = 1e-5` in `cuda_utils.h`):
     ```text
     test.out: test/test_main.cu:161: void launch(): Assertion `fabs(l2norm - expectedOutput[i]) <= EPSILON' failed.
     ```

**Takeaway**: Execution-grounded gating is reliable at catching bogus speedups (`CUDA/115`), weak-baseline noise (`CUDA/20`), and real wins (`CUDA/189 → CUDA/90`). At the same time, **4 of 5 Day 5 held-out scoreboard targets were missed**—showing that injecting a single task-agnostic Markdown reduction skill improves some kernels mildly while causing floating-point reassociation drift on sensitive reductions like `CUDA/99`.
