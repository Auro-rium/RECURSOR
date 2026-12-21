"""Statistical analysis, leakage audit, and sanitized replay export for Day 5."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

from recursor import benchmarks
from recursor.ablation.prompts import ARM_LABELS, ARMS, STRATEGIES


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _median_ms(case_row: dict[str, Any]) -> float | None:
    # Real worker/runner.py emits top-level median_ms; fallback to nested timing.median_ms.
    top = case_row.get("median_ms")
    if isinstance(top, (int, float)) and not isinstance(top, bool) and math.isfinite(top) and top > 0:
        return float(top)
    timing = case_row.get("timing")
    if isinstance(timing, dict):
        med = timing.get("median_ms")
        if isinstance(med, (int, float)) and not isinstance(med, bool) and math.isfinite(med) and med > 0:
            return float(med)
    return None


def _noise_pct(case_row: dict[str, Any]) -> float | None:
    samples = case_row.get("timing_samples_ms")
    med = _median_ms(case_row)
    if isinstance(samples, list) and len(samples) >= 4 and med and med > 0:
        vals = sorted(float(x) for x in samples if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x))
        if len(vals) >= 4:
            q1 = vals[len(vals) // 4]
            q3 = vals[(3 * len(vals)) // 4]
            return round(((q3 - q1) / med) * 100.0, 2)
    timing = case_row.get("timing")
    if isinstance(timing, dict):
        t_med = timing.get("median_ms")
        iqr = timing.get("iqr_ms")
        if (
            isinstance(t_med, (int, float))
            and isinstance(iqr, (int, float))
            and not isinstance(t_med, bool)
            and not isinstance(iqr, bool)
            and t_med > 0
        ):
            return round((float(iqr) / float(t_med)) * 100.0, 2)
    return None


def unblind_batch_results(
    batch_results: list[dict[str, Any]],
    unblind_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Map anonymized GPU worker results back to (task_id, arm, strategy) and matched references."""
    rows: list[dict[str, Any]] = []
    refs_by_task: dict[str, dict[str, Any]] = {}

    for bres in batch_results:
        batch_id = bres.get("batch_id")
        env = bres.get("environment") or {}
        for item in bres.get("results", []):
            cid = item.get("case_id", "")
            tid = item.get("task_id", "")
            med = _median_ms(item)
            if cid.startswith("reference-"):
                refs_by_task[tid] = {
                    "batch_id": batch_id,
                    "task_id": tid,
                    "status": item.get("status"),
                    "median_ms": med,
                    "noise_pct": _noise_pct(item),
                    "gpu_name": env.get("gpu_name"),
                }
                continue
            meta = unblind_map.get(cid)
            if meta is None:
                continue
            rows.append(
                {
                    "blind_case_id": cid,
                    "case_id": meta["case_id"],
                    "batch_id": batch_id,
                    "task_id": meta["task_id"],
                    "arm": meta["arm"],
                    "strategy": meta["strategy"],
                    "skill_ids": meta.get("skill_ids", []),
                    "prompt_sha256": meta.get("prompt_sha256"),
                    "status": item.get("status"),
                    "median_ms": med,
                    "noise_pct": _noise_pct(item),
                    "ptxas": item.get("ptxas"),
                    "compile_seconds": item.get("compile_seconds"),
                    "run_seconds": item.get("run_seconds"),
                    "error": item.get("error"),
                }
            )
    return rows, refs_by_task


def compute_ablation_metrics(
    batch_results: list[dict[str, Any]],
    unblind_map: dict[str, dict[str, Any]],
    *,
    attempts: list[dict[str, Any]] | None = None,
    root: Path = benchmarks.ROOT,
) -> dict[str, Any]:
    """Compute complete Day 5 3-way ablation scoreboard metrics."""
    rows, refs_by_task = unblind_batch_results(batch_results, unblind_map)
    manifest = json.loads((root / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    heldout_meta = {t["task_id"]: t for t in manifest.get("tasks", []) if t.get("split") == "heldout"}
    task_ids = sorted(heldout_meta.keys())

    # Organize by task -> arm -> list[row]
    grid: dict[str, dict[str, list[dict[str, Any]]]] = {
        tid: {arm: [] for arm in ARMS} for tid in task_ids
    }
    for row in rows:
        if row["task_id"] in grid and row["arm"] in grid[row["task_id"]]:
            grid[row["task_id"]][row["arm"]].append(row)

    arm_summaries: dict[str, dict[str, Any]] = {}
    task_table: list[dict[str, Any]] = []

    best_by_task_arm: dict[str, dict[str, dict[str, Any] | None]] = {
        tid: {} for tid in task_ids
    }

    for tid in task_ids:
        ref = refs_by_task.get(tid, {})
        ref_ms = ref.get("median_ms")
        meta = heldout_meta[tid]
        entry: dict[str, Any] = {
            "task_id": tid,
            "title": meta.get("title"),
            "family": meta.get("family"),
            "difficulty": meta.get("difficulty"),
            "ref_ms": ref_ms,
            "ref_noise_pct": ref.get("noise_pct"),
            "batch_id": ref.get("batch_id"),
            "arms": {},
        }
        for arm in ARMS:
            arm_rows = grid[tid][arm]
            correct = [r for r in arm_rows if r.get("status") == "correct" and r.get("median_ms") is not None]
            best = min(correct, key=lambda r: r["median_ms"]) if correct else None
            best_by_task_arm[tid][arm] = best
            direct_row = next((r for r in arm_rows if r.get("strategy") == "direct"), None)
            best_ms = best["median_ms"] if best else None
            speedup_vs_ref = (ref_ms / best_ms) if (ref_ms and best_ms) else None
            entry["arms"][arm] = {
                "solved": best is not None,
                "correct_count": len(correct),
                "total_candidates": len(arm_rows),
                "first_candidate_correct": bool(direct_row and direct_row.get("status") == "correct"),
                "best_ms": best_ms,
                "best_strategy": best.get("strategy") if best else None,
                "best_noise_pct": best.get("noise_pct") if best else None,
                "speedup_vs_ref": speedup_vs_ref,
                "skill_ids_used": sorted({sid for r in arm_rows for sid in r.get("skill_ids", [])}),
                "statuses": {r.get("strategy"): r.get("status") for r in arm_rows},
            }
        task_table.append(entry)

    for arm in ARMS:
        solved_tasks = [tid for tid in task_ids if best_by_task_arm[tid][arm] is not None]
        first_correct = sum(1 for row in task_table if row["arms"][arm]["first_candidate_correct"])
        speedups_vs_ref = [
            row["arms"][arm]["speedup_vs_ref"]
            for row in task_table
            if row["arms"][arm]["speedup_vs_ref"] is not None
        ]
        beats_ref = sum(1 for s in speedups_vs_ref if s > 1.0)
        regressions_vs_a = 0
        if arm != "arm_a_vanilla":
            regressions_vs_a = sum(
                1
                for tid in task_ids
                if best_by_task_arm[tid]["arm_a_vanilla"] is not None
                and best_by_task_arm[tid][arm] is None
            )
        arm_rows_all = [r for r in rows if r["arm"] == arm]
        status_counts: dict[str, int] = {}
        for r in arm_rows_all:
            st = str(r.get("status") or "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
        arm_summaries[arm] = {
            "label": ARM_LABELS[arm],
            "solved": len(solved_tasks),
            "total_tasks": len(task_ids),
            "solve_rate_at_3": round(len(solved_tasks) / len(task_ids), 4) if task_ids else 0.0,
            "first_candidate_correct": first_correct,
            "beats_ref": beats_ref,
            "geomean_vs_ref": _geomean(speedups_vs_ref),
            "mean_speedup_vs_ref": statistics.mean(speedups_vs_ref) if speedups_vs_ref else None,
            "regressions_vs_arm_a": regressions_vs_a,
            "status_counts": status_counts,
        }

    def _paired(num_arm: str, den_arm: str) -> dict[str, Any]:
        # Speedup of num_arm over den_arm = den_ms / num_ms (>1.0 means num_arm is faster)
        ratios: list[float] = []
        wins = 0
        losses = 0
        ties = 0
        details: list[dict[str, Any]] = []
        for tid in task_ids:
            n_best = best_by_task_arm[tid][num_arm]
            d_best = best_by_task_arm[tid][den_arm]
            if n_best is None or d_best is None:
                continue
            ratio = d_best["median_ms"] / n_best["median_ms"]
            ratios.append(ratio)
            if ratio > 1.02:
                wins += 1
            elif ratio < 0.98:
                losses += 1
            else:
                ties += 1
            details.append(
                {
                    "task_id": tid,
                    "num_ms": n_best["median_ms"],
                    "den_ms": d_best["median_ms"],
                    "speedup": ratio,
                }
            )
        return {
            "numerator_arm": num_arm,
            "denominator_arm": den_arm,
            "jointly_solved": len(ratios),
            "geomean_speedup": _geomean(ratios),
            "median_speedup": statistics.median(ratios) if ratios else None,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "per_task": details,
        }

    paired = {
        "c_vs_b": _paired("arm_c_recursor", "arm_b_hardened"),
        "c_vs_a": _paired("arm_c_recursor", "arm_a_vanilla"),
        "b_vs_a": _paired("arm_b_hardened", "arm_a_vanilla"),
    }

    gpu_seconds_total = sum(float(b.get("elapsed_seconds") or 0.0) for b in batch_results)
    arm_c = arm_summaries["arm_c_recursor"]
    scoreboard = {
        "heldout_solved_ge_7_of_8": arm_c["solved"] >= 7,
        "heldout_regressions_eq_0": arm_c["regressions_vs_arm_a"] == 0,
        "paired_c_vs_a_ge_1_20x": (paired["c_vs_a"]["geomean_speedup"] or 0.0) >= 1.20,
        "paired_c_vs_b_ge_1_20x": (paired["c_vs_b"]["geomean_speedup"] or 0.0) >= 1.20,
        "geomean_vs_ref_ge_1_00x": (arm_c["geomean_vs_ref"] or 0.0) >= 1.00,
    }

    return {
        "schema_version": 1,
        "run_id": "day5-ablation",
        "total_tasks": len(task_ids),
        "total_candidates": len(rows),
        "gpu_seconds_total": round(gpu_seconds_total, 4),
        "gpu_batches": len(batch_results),
        "arms": arm_summaries,
        "paired": paired,
        "scoreboard": scoreboard,
        "tasks": task_table,
        "candidates": rows,
        "inference_errors": [a for a in (attempts or []) if a.get("status") != "generated"],
    }


def audit_heldout_leakage(root: Path = benchmarks.ROOT) -> dict[str, Any]:
    """Audit Day 1-4 skills, snapshots, and reports for any held-out task ID leakage."""
    heldout_ids = [
        t["task_id"]
        for t in json.loads((root / "benchmarks" / "manifest.json").read_text(encoding="utf-8")).get("tasks", [])
        if t.get("split") == "heldout"
    ]
    findings: list[dict[str, str]] = []
    scan_paths: list[Path] = []
    skills_dir = root / "runs" / "day3" / "skills"
    if skills_dir.is_dir():
        scan_paths.extend(sorted(skills_dir.glob("*")))
    for gen in range(1, 6):
        snap = root / "runs" / "day3" / f"gen-{gen}" / "snapshot.json"
        if snap.is_file():
            scan_paths.append(snap)
    inc = root / "runs" / "day3" / "incumbents.json"
    if inc.is_file():
        scan_paths.append(inc)

    for path in scan_paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for tid in heldout_ids:
            if tid in text:
                findings.append({"path": str(path.relative_to(root)), "task_id": tid})

    return {
        "ok": len(findings) == 0,
        "heldout_tasks_checked": heldout_ids,
        "files_scanned": len(scan_paths),
        "findings": findings,
    }


def export_sanitized_replay(metrics: dict[str, Any], out_path: Path) -> Path:
    """Export sanitized static replay JSON (timings/statuses/hashes only; zero prompts/secrets)."""
    replay = {
        "schema_version": 1,
        "run_id": metrics.get("run_id"),
        "total_tasks": metrics.get("total_tasks"),
        "gpu_batches": metrics.get("gpu_batches"),
        "gpu_seconds_total": metrics.get("gpu_seconds_total"),
        "arms": metrics.get("arms"),
        "paired": metrics.get("paired"),
        "scoreboard": metrics.get("scoreboard"),
        "tasks": metrics.get("tasks"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    return out_path
