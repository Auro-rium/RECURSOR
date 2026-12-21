# Changelog

All notable milestones for **RECURSOR** (`Execution-Grounded Skill Evolution for Autonomous CUDA Kernel Engineering`).

## [v1.0.0] — 2026-12-21

### Frozen Benchmark & Release Summary
- **Frozen Gen 5 snapshot SHA-256:** `6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70`
- **Model:** `anthropic/claude-haiku-5-5` (fresh stateless threads, `memory="off"`, `web_search="off"`)
- **Hardware:** NVIDIA Tesla T4 (`sm_75`, CUDA 13.0, Kaggle private GPU worker)
- **Total spend (Days 1–5):** `$0.7047` reconciled (`$0.7064` effective across `359` calls)
- **Offline test suite:** `164/164 OK` (stdlib-only Python 3.12, zero runtime deps)
- **Held-out leakage audit:** `0` findings across `17` scanned files

### Added
- **Day 1:** Core CLI (`recursor`), stateless `BackboardClient`, ComputeEval 2026.1 adapter (`RECURSOR-20 v2`), WAL-mode SQLite `Store`, and private Kaggle T4 batch executor.
- **Day 2:** 36-candidate multi-strategy baseline arena (`direct`, `memory`, `parallel`), 67M-element workload audit (`CUDA/115` false speedup caught), and usage/billing observability ledger (`recursor usage --sync-billing`).
- **Day 3:** Evolution loop (`recursor/evolution/`), Skill Registry & DNA lineage, deterministic retrieval, reflection, cross-task validation, and content-addressed generation snapshots (`G1 → G2`).
- **Pre-Gen 3 Hardening:** Incumbent-anchored promotion gate (`min(base, incumbent, best_verified_ms)` + `max(5%, 2× noise)`), 2-task transfer validation, and demotion of the `CUDA/20` weak-baseline false positive.
- **Day 4:** `ptxas` hardware telemetry (`--ptxas-options=-v`, `72` captures across G4–G5), incumbent source guidance for `parallel` dev candidates, multi-task gate refinement, `G3 → G5` completion (`12/12` solved, `1.119×` G4 single-gen, `1.186×` G5 incumbent floor), and Gen 5 freeze.
- **Day 5:** Modular `recursor/ablation/` package + `recursor/reporting_theme.py` + `recursor ablate` CLI (`--gpu-parallel 2`). Sealed 8-task 3-way held-out ablation (`693.21s` / `11.55 min` T4 GPU, `$0.1230` inference):
  - Arm A (Vanilla Gen 0): `8/8` solved, `5/8` beat ref, `1.208×` geomean vs. ref.
  - Arm B (Hardened Harness, 0 skills): `7/8` solved, `5/8` beat ref, `1.222×` geomean vs. ref, `1` timeout (`CUDA/106`).
  - Arm C (RECURSOR Frozen G5): `6/8` solved, `4/8` beat ref, `1.170×` geomean vs. ref, `2` regressions (`CUDA/99` `EPSILON` drift w/ reduction skill, `CUDA/106` `45s` timeout).
  - Paired speedups: C vs B `1.011×` (`2/3/1`), C vs A `0.967×` (`2/1/3`), B vs A `0.948×` (`2/0/5`).
- **Days 6–7:** Technical paper (`docs/paper.md`, `docs/paper.html`, `docs/paper.pdf`) authored by Aurorium Nexus, `docs/reproduction-guide.md`, `docs/demo-walkthrough.md`, `artifacts/release-dashboard.html`, 7 social cards & copy (`artifacts/social/`), and static publish bundle (`dist/site/`).
