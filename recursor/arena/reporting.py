"""Day 2 arena ranking, verification, and technical HTML report generator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Sequence

from recursor.kaggle_worker import KaggleWorkerError, verify_batch_result

STRATEGIES: tuple[str, str, str] = ("direct", "memory", "parallel")
DEFAULT_BATCH_IDS: tuple[str, str] = ("day2-baseline-a", "day2-baseline-b")
MIN_TIMING_SAMPLES = 30
DAY2_GPU_LIMIT_SECONDS = 10800.0
RUN_ID = "day2-baseline"

_TERMINAL_JOB_FAILURES = frozenset(
    {
        "error",
        "failed",
        "cancelled",
        "canceled",
        "cancelacknowledged",
        "cancel_acknowledged",
    }
)

_SECRET_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
_HEADER_SECRET_RE = re.compile(
    r"(?i)(x-api-key|authorization|bearer)\s*[:=]\s*([^\s,;\"']+)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _safe_json_for_html(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _redact_secrets(text: str | None) -> str:
    if not text:
        return ""
    redacted = str(text)
    for key, val in os.environ.items():
        if not val or len(val) < 4:
            continue
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_ENV_SUBSTRINGS):
            redacted = redacted.replace(val, "[REDACTED]")
    redacted = _HEADER_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", redacted)
    return redacted


def _read_json(path: Path) -> tuple[Any, str | None]:
    if not path.is_file():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path.name}: {exc}"


def _is_finite_positive(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _compute_timing_stats(
    samples: Any,
    reported_median: Any = None,
) -> dict[str, Any]:
    if not isinstance(samples, list):
        return {
            "sample_count": 0,
            "all_samples_valid": False,
            "has_min_samples": False,
            "median_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "range_ms": None,
            "p10_ms": None,
            "p25_ms": None,
            "p75_ms": None,
            "p90_ms": None,
            "iqr_ms": None,
            "mad_ms": None,
            "stdev_ms": None,
            "cv_pct": None,
            "samples_ms": [],
        }

    valid_samples = all(_is_finite_positive(s) for s in samples)
    if not samples or not valid_samples:
        return {
            "sample_count": len(samples),
            "all_samples_valid": False,
            "has_min_samples": False,
            "median_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "range_ms": None,
            "p10_ms": None,
            "p25_ms": None,
            "p75_ms": None,
            "p90_ms": None,
            "iqr_ms": None,
            "mad_ms": None,
            "stdev_ms": None,
            "cv_pct": None,
            "samples_ms": [float(s) for s in samples if _is_finite_positive(s)],
        }

    vals = [float(s) for s in samples]
    sorted_vals = sorted(vals)
    median_ms = float(statistics.median(sorted_vals))
    if _is_finite_positive(reported_median) and math.isclose(
        float(reported_median), median_ms, rel_tol=1e-6, abs_tol=1e-9
    ):
        median_ms = float(reported_median)
    mean_ms = float(statistics.mean(vals))
    min_ms = sorted_vals[0]
    max_ms = sorted_vals[-1]
    p10_ms = _percentile(sorted_vals, 0.10)
    p25_ms = _percentile(sorted_vals, 0.25)
    p75_ms = _percentile(sorted_vals, 0.75)
    p90_ms = _percentile(sorted_vals, 0.90)
    iqr_ms = p75_ms - p25_ms
    mad_ms = float(statistics.median([abs(v - median_ms) for v in vals]))
    stdev_ms = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
    cv_pct = (stdev_ms / mean_ms) * 100.0 if mean_ms > 0.0 else None

    return {
        "sample_count": len(vals),
        "all_samples_valid": True,
        "has_min_samples": len(vals) >= MIN_TIMING_SAMPLES,
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "range_ms": max_ms - min_ms,
        "p10_ms": p10_ms,
        "p25_ms": p25_ms,
        "p75_ms": p75_ms,
        "p90_ms": p90_ms,
        "iqr_ms": iqr_ms,
        "mad_ms": mad_ms,
        "stdev_ms": stdev_ms,
        "cv_pct": cv_pct,
        "samples_ms": vals,
    }


def _did_compile(res: dict[str, Any] | None) -> bool:
    if not isinstance(res, dict):
        return False
    rc = res.get("compile_exit_code")
    if isinstance(rc, int) and not isinstance(rc, bool):
        return rc == 0
    return res.get("status") in ("correct", "incorrect")


def _extract_reference_number(case_id: str) -> str | None:
    if not case_id.startswith("reference-"):
        return None
    suffix = case_id.split("reference-", 1)[1]
    return suffix or None


def _load_sqlite_ledger(root: Path, run_dir: Path, batch_ids: Sequence[str]) -> dict[str, Any] | None:
    candidates = [
        run_dir.parent / "recursor.sqlite",
        root / "runs" / "recursor.sqlite",
        run_dir.parent / "recursor.db",
        root / "runs" / "recursor.db",
    ]
    db_path = next((p for p in candidates if p.is_file()), None)
    if db_path is None:
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT batch_id, run_id, reserved_seconds, actual_seconds, status, reserved_at, settled_at "
            "FROM gpu_reservations ORDER BY rowid ASC"
        ).fetchall()
        run_row = conn.execute(
            "SELECT config_json FROM runs WHERE run_id = ?",
            (RUN_ID,),
        ).fetchone()
        conn.close()
    except sqlite3.Error:
        return None

    limit_seconds = DAY2_GPU_LIMIT_SECONDS
    if run_row is not None:
        try:
            cfg = json.loads(run_row["config_json"])
            if isinstance(cfg, dict) and _is_finite_positive(cfg.get("day2_gpu_limit_seconds")):
                limit_seconds = float(cfg["day2_gpu_limit_seconds"])
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    batch_set = set(batch_ids)
    day2_rows: list[dict[str, Any]] = []
    total_reserved = 0.0
    total_settled = 0.0
    day2_reserved = 0.0
    day2_settled = 0.0

    for row in rows:
        res_sec = float(row["reserved_seconds"])
        act_sec = float(row["actual_seconds"]) if row["actual_seconds"] is not None else None
        status = str(row["status"])
        if status == "settled":
            total_settled += act_sec or 0.0
        else:
            total_reserved += res_sec

        bid = str(row["batch_id"])
        rid = str(row["run_id"])
        if rid == RUN_ID or bid in batch_set:
            if status == "settled":
                day2_settled += act_sec or 0.0
            else:
                day2_reserved += res_sec
            day2_rows.append(
                {
                    "batch_id": bid,
                    "run_id": rid,
                    "reserved_seconds": res_sec,
                    "actual_seconds": act_sec,
                    "status": status,
                    "reserved_at": str(row["reserved_at"]) if row["reserved_at"] else None,
                    "settled_at": str(row["settled_at"]) if row["settled_at"] else None,
                }
            )

    return {
        "db_path": str(db_path),
        "limit_seconds": limit_seconds,
        "total_committed_seconds": total_reserved + total_settled,
        "total_reserved_seconds": total_reserved,
        "total_settled_seconds": total_settled,
        "day2_committed_seconds": day2_reserved + day2_settled,
        "day2_reserved_seconds": day2_reserved,
        "day2_settled_seconds": day2_settled,
        "day2_reservations": day2_rows,
    }


def _load_jobs_metadata(run_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    jobs_meta: dict[str, dict[str, Any]] = {}
    job_statuses: dict[str, dict[str, Any]] = {}

    jobs_raw, jobs_err = _read_json(run_dir / "jobs.json")
    if jobs_err:
        errors.append(jobs_err)
    elif isinstance(jobs_raw, dict):
        items = jobs_raw.get("batches") if isinstance(jobs_raw.get("batches"), list) else None
        if items is not None:
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("batch_id"), str):
                    jobs_meta[item["batch_id"]] = item
        else:
            for key, val in jobs_raw.items():
                if isinstance(val, dict):
                    bid = str(val.get("batch_id") or key)
                    jobs_meta[bid] = val
    elif isinstance(jobs_raw, list):
        for item in jobs_raw:
            if isinstance(item, dict) and isinstance(item.get("batch_id"), str):
                jobs_meta[item["batch_id"]] = item

    status_raw, status_err = _read_json(run_dir / "job-status.json")
    if status_err:
        errors.append(status_err)
    elif isinstance(status_raw, dict):
        for key, val in status_raw.items():
            if isinstance(val, dict):
                job_statuses[str(key)] = val
            elif isinstance(val, str):
                job_statuses[str(key)] = {"status": val}

    return jobs_meta, job_statuses, errors


def _discover_batch_ids(
    run_dir: Path,
    jobs_meta: dict[str, dict[str, Any]],
    job_statuses: dict[str, dict[str, Any]],
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(bid: str) -> None:
        if bid and bid not in seen:
            seen.add(bid)
            ordered.append(bid)

    if jobs_meta:
        for bid in jobs_meta:
            add(bid)
    else:
        for bid in DEFAULT_BATCH_IDS:
            add(bid)

    for bid in DEFAULT_BATCH_IDS:
        if (run_dir / bid).is_dir():
            add(bid)

    for bid in job_statuses:
        if (run_dir / bid).is_dir() or bid in DEFAULT_BATCH_IDS:
            add(bid)

    return ordered


def _load_and_verify_batch(
    run_dir: Path,
    batch_id: str,
    job_meta: dict[str, Any],
    job_status_entry: dict[str, Any],
) -> dict[str, Any]:
    work_dir_raw = job_meta.get("work_dir")
    batch_dir = Path(work_dir_raw) if isinstance(work_dir_raw, str) and work_dir_raw else (run_dir / batch_id)
    if not batch_dir.is_dir() and (run_dir / batch_id).is_dir():
        batch_dir = run_dir / batch_id

    local_job_meta, local_job_err = _read_json(batch_dir / "job.json")
    local_status, local_status_err = _read_json(batch_dir / "job-status.json")
    merged_job_meta = dict(local_job_meta) if isinstance(local_job_meta, dict) else {}
    merged_job_meta.update(job_meta)

    merged_status: dict[str, Any] = {}
    if isinstance(local_status, dict):
        merged_status.update(local_status)
    merged_status.update(job_status_entry)

    batch_path = batch_dir / "batch.json"
    result_path = batch_dir / "output" / "result.json"

    batch_data, batch_err = _read_json(batch_path)
    result_data, result_err = _read_json(result_path)

    errors: list[str] = [e for e in (local_job_err, local_status_err, batch_err, result_err) if e]

    verified = False
    verification_error: str | None = None
    if isinstance(batch_data, dict) and isinstance(result_data, dict):
        try:
            verify_batch_result(batch_data, result_data)
            verified = True
        except (KaggleWorkerError, ValueError, TypeError, KeyError) as exc:
            verification_error = _redact_secrets(str(exc))
            errors.append(verification_error)
    elif batch_data is not None and not isinstance(batch_data, dict):
        verification_error = f"{batch_id}/batch.json must be a JSON object"
        errors.append(verification_error)
    elif result_data is not None and not isinstance(result_data, dict):
        verification_error = f"{batch_id}/output/result.json must be a JSON object"
        errors.append(verification_error)

    job_status_str = str(merged_status.get("status") or "").strip().lower() or None
    if verified:
        state = "verified"
    elif verification_error is not None:
        state = "verification_error"
    elif job_status_str in _TERMINAL_JOB_FAILURES:
        state = "failed"
    elif batch_data is None:
        state = "missing_batch"
    elif result_data is None:
        state = "pending_result"
    else:
        state = "incomplete"

    cases_by_id: dict[str, dict[str, Any]] = {}
    results_by_id: dict[str, dict[str, Any]] = {}
    references_by_task: dict[str, dict[str, Any]] = {}

    if isinstance(batch_data, dict):
        for case in batch_data.get("cases", []):
            if isinstance(case, dict) and isinstance(case.get("case_id"), str):
                cases_by_id[case["case_id"]] = case

    if verified and isinstance(result_data, dict):
        for res in result_data.get("results", []):
            if not isinstance(res, dict):
                continue
            cid = str(res.get("case_id") or "")
            if not cid:
                continue
            results_by_id[cid] = res
            if _extract_reference_number(cid) is not None:
                tid = str(res.get("task_id") or "")
                stats = _compute_timing_stats(res.get("timing_samples_ms"), res.get("median_ms"))
                ref_valid = res.get("status") == "correct" and stats["has_min_samples"] and stats["median_ms"] is not None
                ref_status = (
                    "correct"
                    if ref_valid
                    else ("insufficient_samples" if res.get("status") == "correct" else str(res.get("status") or "error"))
                )
                references_by_task[tid] = {
                    "batch_id": batch_id,
                    "case_id": cid,
                    "task_id": tid,
                    "status": ref_status,
                    "raw_status": res.get("status"),
                    "valid": ref_valid,
                    "source_sha256": res.get("source_sha256"),
                    "compiled": _did_compile(res),
                    "compile_exit_code": res.get("compile_exit_code"),
                    "test_exit_code": res.get("test_exit_code"),
                    "benchmark_exit_code": res.get("benchmark_exit_code"),
                    "elapsed_seconds": res.get("elapsed_seconds"),
                    "timing": stats,
                    "compile_log": _redact_secrets(res.get("compile_log")),
                    "test_log": _redact_secrets(res.get("test_log")),
                    "benchmark_log": _redact_secrets(res.get("benchmark_log")),
                }

    env = result_data.get("environment") if isinstance(result_data, dict) and isinstance(result_data.get("environment"), dict) else {}
    return {
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "kernel_id": merged_job_meta.get("kernel_id") or merged_status.get("kernel_id"),
        "job_status": job_status_str,
        "recorded": bool(merged_status.get("recorded", False)),
        "batch_present": batch_data is not None,
        "result_present": result_data is not None,
        "verified": verified,
        "state": state,
        "verification_error": verification_error,
        "errors": errors,
        "case_count": len(cases_by_id),
        "reference_count": len(references_by_task),
        "candidate_count": sum(1 for cid in cases_by_id if _extract_reference_number(cid) is None),
        "elapsed_seconds": result_data.get("elapsed_seconds") if isinstance(result_data, dict) else None,
        "environment": env,
        "cases_by_id": cases_by_id,
        "results_by_id": results_by_id,
        "references_by_task": references_by_task,
    }


def _extract_usage_metrics(attempt: dict[str, Any]) -> dict[str, Any]:
    usage = attempt.get("usage") if isinstance(attempt.get("usage"), dict) else {}
    in_tok = usage.get("input_tokens")
    if in_tok is None:
        in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("output_tokens")
    if out_tok is None:
        out_tok = usage.get("completion_tokens")
    tot_tok = usage.get("total_tokens")
    if tot_tok is None and isinstance(in_tok, int) and isinstance(out_tok, int):
        tot_tok = in_tok + out_tok

    cost_val = None
    for key in ("cost_usd", "total_cost", "cost"):
        candidate = usage.get(key) if key in usage else attempt.get(key)
        if not isinstance(candidate, bool) and isinstance(candidate, (int, float)) and math.isfinite(float(candidate)):
            cost_val = float(candidate)
            break

    return {
        "input_tokens": int(in_tok) if isinstance(in_tok, int) and not isinstance(in_tok, bool) else None,
        "output_tokens": int(out_tok) if isinstance(out_tok, int) and not isinstance(out_tok, bool) else None,
        "total_tokens": int(tot_tok) if isinstance(tot_tok, int) and not isinstance(tot_tok, bool) else None,
        "cost_usd": cost_val,
        "context_usage": usage.get("context_usage") if isinstance(usage.get("context_usage"), dict) else None,
    }


def _build_candidate_record(
    *,
    task: dict[str, Any],
    strategy: str,
    attempt: dict[str, Any] | None,
    batch_lookup: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    batches_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    task_id = task["task_id"]
    usage_metrics = _extract_usage_metrics(attempt or {})
    elapsed_inf = (
        float(attempt["elapsed_seconds"])
        if attempt and not isinstance(attempt.get("elapsed_seconds"), bool)
        and isinstance(attempt.get("elapsed_seconds"), (int, float))
        and math.isfinite(float(attempt["elapsed_seconds"]))
        else None
    )

    if attempt is None:
        return {
            "case_id": f"{task_id.lower().replace('/', '-')}-{strategy}",
            "task_id": task_id,
            "title": task.get("title") or task.get("family") or task_id,
            "family": task.get("family"),
            "difficulty": task.get("difficulty"),
            "strategy": strategy,
            "attempt_status": "missing",
            "gpu_status": None,
            "final_status": "missing",
            "valid": False,
            "compiled": False,
            "batch_id": None,
            "provider": None,
            "model": None,
            "prompt_sha256": None,
            "source_sha256": None,
            "source": None,
            "inference_error": "Attempt record missing from attempts.json",
            "inference_elapsed_seconds": None,
            "gpu_elapsed_seconds": None,
            "usage": usage_metrics,
            "compile_exit_code": None,
            "test_exit_code": None,
            "benchmark_exit_code": None,
            "timing": _compute_timing_stats([]),
            "reference": None,
            "speedup_vs_ref": None,
            "latency_ratio_vs_ref": None,
            "delta_pct_vs_ref": None,
            "beats_reference": None,
            "compile_log": "",
            "test_log": "",
            "benchmark_log": "",
            "failure_reason": "Attempt record missing from attempts.json",
        }

    case_id = str(attempt.get("case_id") or f"{task_id.lower().replace('/', '-')}-{strategy}")
    attempt_status = str(attempt.get("status") or "unknown")
    source = attempt.get("source") if isinstance(attempt.get("source"), str) else None
    source_sha = _sha256_text(source) if source is not None else None
    inf_error = _redact_secrets(attempt.get("error"))

    base = {
        "case_id": case_id,
        "task_id": task_id,
        "title": task.get("title") or task.get("family") or task_id,
        "family": task.get("family"),
        "difficulty": task.get("difficulty"),
        "strategy": strategy,
        "attempt_status": attempt_status,
        "gpu_status": None,
        "final_status": attempt_status,
        "valid": False,
        "compiled": False,
        "batch_id": None,
        "provider": attempt.get("provider"),
        "model": attempt.get("model"),
        "prompt_sha256": attempt.get("prompt_sha256"),
        "source_sha256": source_sha,
        "source": source,
        "inference_error": inf_error,
        "inference_elapsed_seconds": elapsed_inf,
        "gpu_elapsed_seconds": None,
        "usage": usage_metrics,
        "compile_exit_code": None,
        "test_exit_code": None,
        "benchmark_exit_code": None,
        "timing": _compute_timing_stats([]),
        "reference": None,
        "speedup_vs_ref": None,
        "latency_ratio_vs_ref": None,
        "delta_pct_vs_ref": None,
        "beats_reference": None,
        "compile_log": "",
        "test_log": "",
        "benchmark_log": "",
        "failure_reason": None,
    }

    if attempt_status != "generated" or not source or not source.strip():
        base["final_status"] = "inference_error" if attempt_status == "inference_error" or not source else attempt_status
        base["failure_reason"] = inf_error or f"Generation status: {attempt_status}"
        return base

    matches = batch_lookup.get(case_id, [])
    if not matches:
        base["final_status"] = "not_submitted"
        base["failure_reason"] = "Generated source not found in any batch.json"
        return base

    if len(matches) > 1:
        base["final_status"] = "verification_error"
        base["failure_reason"] = f"Duplicate case_id {case_id!r} across multiple batches"
        return base

    batch_info, batch_case = matches[0]
    batch_id = batch_info["batch_id"]
    base["batch_id"] = batch_id

    if batch_case.get("task_id") != task_id:
        base["final_status"] = "verification_error"
        base["failure_reason"] = (
            f"task_id mismatch between attempt ({task_id!r}) and batch ({batch_case.get('task_id')!r})"
        )
        return base

    batch_source = batch_case.get("candidate_source")
    if not isinstance(batch_source, str) or _sha256_text(batch_source) != source_sha:
        base["final_status"] = "verification_error"
        base["failure_reason"] = "Source SHA-256 mismatch between attempts.json and batch.json"
        return base

    if batch_info["state"] == "verification_error":
        base["final_status"] = "verification_error"
        base["failure_reason"] = batch_info["verification_error"] or "Batch result verification failed"
        return base

    if not batch_info["verified"]:
        if batch_info["state"] == "failed":
            base["final_status"] = "batch_failed"
            base["failure_reason"] = f"GPU batch {batch_id} failed ({batch_info['job_status']})"
        else:
            base["final_status"] = "pending_gpu"
            base["failure_reason"] = f"Awaiting verified GPU result for {batch_id}"
        return base

    res = batch_info["results_by_id"].get(case_id)
    if res is None:
        base["final_status"] = "verification_error"
        base["failure_reason"] = f"Case {case_id} missing from verified result.json"
        return base

    gpu_status = str(res.get("status") or "error")
    stats = _compute_timing_stats(res.get("timing_samples_ms"), res.get("median_ms"))
    compiled = _did_compile(res)
    valid = gpu_status == "correct" and stats["has_min_samples"] and stats["median_ms"] is not None

    if valid:
        final_status = "correct"
    elif gpu_status == "correct":
        final_status = "insufficient_samples"
    else:
        final_status = gpu_status

    # Strictly look up same-batch fresh reference.
    same_batch_ref = batches_by_id[batch_id]["references_by_task"].get(task_id)
    ref_summary = None
    speedup = None
    ratio = None
    delta_pct = None
    beats_ref = None

    if same_batch_ref is not None:
        ref_median = same_batch_ref["timing"]["median_ms"] if same_batch_ref["valid"] else None
        ref_summary = {
            "batch_id": batch_id,
            "case_id": same_batch_ref["case_id"],
            "status": same_batch_ref["status"],
            "valid": same_batch_ref["valid"],
            "median_ms": ref_median,
            "iqr_ms": same_batch_ref["timing"]["iqr_ms"] if same_batch_ref["valid"] else None,
            "sample_count": same_batch_ref["timing"]["sample_count"],
        }
        if valid and ref_median is not None and stats["median_ms"] > 0.0:
            speedup = ref_median / stats["median_ms"]
            ratio = stats["median_ms"] / ref_median
            delta_pct = ((stats["median_ms"] - ref_median) / ref_median) * 100.0
            beats_ref = stats["median_ms"] < ref_median

    compile_log = _redact_secrets(res.get("compile_log"))
    test_log = _redact_secrets(res.get("test_log"))
    benchmark_log = _redact_secrets(res.get("benchmark_log"))

    failure_reason = None
    if not valid:
        if final_status == "insufficient_samples":
            failure_reason = f"Only {stats['sample_count']} valid timing samples (requires >= {MIN_TIMING_SAMPLES})"
        else:
            for log_text in (test_log, compile_log, benchmark_log):
                lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
                if lines:
                    failure_reason = lines[-1][:240]
                    break
            if failure_reason is None:
                failure_reason = f"GPU execution status: {final_status}"

    base.update(
        {
            "gpu_status": gpu_status,
            "final_status": final_status,
            "valid": valid,
            "compiled": compiled,
            "gpu_elapsed_seconds": res.get("elapsed_seconds"),
            "compile_exit_code": res.get("compile_exit_code"),
            "test_exit_code": res.get("test_exit_code"),
            "benchmark_exit_code": res.get("benchmark_exit_code"),
            "timing": stats,
            "reference": ref_summary,
            "speedup_vs_ref": speedup,
            "latency_ratio_vs_ref": ratio,
            "delta_pct_vs_ref": delta_pct,
            "beats_reference": beats_ref,
            "compile_log": compile_log,
            "test_log": test_log,
            "benchmark_log": benchmark_log,
            "failure_reason": failure_reason,
        }
    )
    return base


def _summarize_group_rates(records: list[dict[str, Any]], expected_count: int | None = None) -> dict[str, Any]:
    total_slots = len(records) if expected_count is None else expected_count
    generated_count = sum(1 for r in records if r["attempt_status"] == "generated")
    inference_error_count = sum(1 for r in records if r["final_status"] == "inference_error")
    missing_count = sum(1 for r in records if r["final_status"] == "missing")
    gpu_evaluated_count = sum(1 for r in records if r["gpu_status"] is not None)
    compiled_count = sum(1 for r in records if r["compiled"])
    valid_count = sum(1 for r in records if r["valid"])
    beats_ref_count = sum(1 for r in records if r["valid"] and r["beats_reference"] is True)
    speedups = [r["speedup_vs_ref"] for r in records if r["valid"] and r["speedup_vs_ref"] is not None]

    return {
        "expected_slots": total_slots,
        "generated": generated_count,
        "inference_errors": inference_error_count,
        "missing": missing_count,
        "gpu_evaluated": gpu_evaluated_count,
        "compiled": compiled_count,
        "valid_correct": valid_count,
        "beats_reference": beats_ref_count,
        "compile_rate_of_slots": (compiled_count / total_slots) if total_slots else 0.0,
        "compile_rate_of_evaluated": (compiled_count / gpu_evaluated_count) if gpu_evaluated_count else None,
        "correct_rate_of_slots": (valid_count / total_slots) if total_slots else 0.0,
        "correct_rate_of_evaluated": (valid_count / gpu_evaluated_count) if gpu_evaluated_count else None,
        "geomean_speedup_vs_ref": (
            math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else None
        ),
    }


def _fmt_ms(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f} ms"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_speedup(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}x"


def _fmt_opt(val: Any) -> str:
    return "—" if val is None else str(val)


def _cell_class(rec: dict[str, Any]) -> str:
    status = rec["final_status"]
    if status == "correct":
        if rec["beats_reference"] is True:
            return "cell-win"
        return "cell-correct"
    if status in ("incorrect", "timeout", "insufficient_samples", "pending_gpu", "not_submitted"):
        return f"cell-{status}"
    if status == "audit_incorrect":
        return "cell-incorrect"
    if status == "audit_pending":
        return "cell-pending_gpu"
    if status in ("compile_error", "inference_error", "error", "batch_failed", "verification_error"):
        return "cell-fail"
    return "cell-missing"


def _render_html(leaderboard: dict[str, Any]) -> str:
    summary = leaderboard["summary"]
    status = leaderboard["status"]
    reasons = leaderboard["reasons"]
    tasks = leaderboard["tasks"]
    candidates = leaderboard["candidates"]
    ranked_valid = leaderboard["ranked_candidates"]
    failures = leaderboard["failures"]
    batches = leaderboard["batches"]
    inference = leaderboard["inference"]
    ledger = leaderboard.get("gpu_ledger")
    rates = leaderboard["rates"]
    best_vs_ref = leaderboard["best_vs_reference"]

    # Build lightweight replay payload (excluding raw source/logs to keep race UI snappy).
    replay_tasks = []
    for t in tasks:
        ref = t["reference"]
        lanes = [
            {
                "id": "reference",
                "label": "Reference (same-batch)",
                "strategy": "reference",
                "status": ref["status"] if ref else "missing",
                "valid": bool(ref and ref["valid"]),
                "median_ms": ref["timing"]["median_ms"] if ref and ref["valid"] else None,
                "iqr_ms": ref["timing"]["iqr_ms"] if ref and ref["valid"] else None,
                "samples": ref["timing"]["sample_count"] if ref else 0,
                "batch_id": ref["batch_id"] if ref else None,
                "speedup": 1.0 if ref and ref["valid"] else None,
            }
        ]
        for strat in STRATEGIES:
            c = t["strategies"][strat]
            lanes.append(
                {
                    "id": c["case_id"],
                    "label": strat,
                    "strategy": strat,
                    "status": c["final_status"],
                    "valid": c["valid"],
                    "median_ms": c["timing"]["median_ms"] if c["valid"] else None,
                    "iqr_ms": c["timing"]["iqr_ms"] if c["valid"] else None,
                    "samples": c["timing"]["sample_count"],
                    "batch_id": c["batch_id"],
                    "speedup": c["speedup_vs_ref"],
                    "task_rank": c.get("task_rank"),
                }
            )
        replay_tasks.append(
            {
                "task_id": t["task_id"],
                "title": t["title"],
                "family": t["family"],
                "difficulty": t["difficulty"],
                "lanes": lanes,
            }
        )

    embedded_leaderboard_json = _safe_json_for_html(leaderboard)
    embedded_replay_json = _safe_json_for_html(replay_tasks)

    # Status pill / reasons banner
    status_class = "ok" if status == "complete" else ("err" if status == "verification_error" else "warn")
    reasons_html = ""
    if reasons:
        items = "".join(f"<li>{_esc(r)}</li>" for r in reasons)
        reasons_html = f"<div class='banner {status_class}'><strong>Pipeline completeness notes ({_esc(status)}):</strong><ul>{items}</ul></div>"
    audit_html = ""
    audit = leaderboard.get("workload_audit")
    if audit:
        audit_rows = []
        for cid, verdict in audit["candidates"].items():
            candidate = next((c for c in candidates if c["case_id"] == cid), None)
            median = candidate["timing"]["median_ms"] if candidate else None
            audit_rows.append(f"<tr><td>{_esc(cid)}</td><td>{_esc(_fmt_ms(median, 6))}</td>"
                              f"<td>{_esc(verdict['status'] if verdict else 'pending')}</td>"
                              f"<td>{_esc(verdict['test_exit_code'] if verdict else '—')}</td>"
                              f"<td><pre>{_esc(_redact_secrets(verdict['test_log']) if verdict else 'Awaiting GPU result')}</pre></td></tr>")
        audit_html = (f"<section><h2>Benchmark-size correctness audit · CUDA/115</h2>"
                      f"<p>Randomized validation at {audit['elements']:,} elements, with sentinel-initialized outputs and the same launch geometry as the timed workload. Reference status {_esc(audit.get('reference_status', 'pending'))}.</p>"
                      f"<p>Only candidates that pass both the original and full-size correctness checks qualify for ranking. The original 30 timing samples remain available in their execution trace.</p>"
                      f"<div class='scroll'><table><tr><th>Candidate</th><th>Original median (ms)</th><th>Full-size result</th><th>Test exit</th><th>Audit log</th></tr>{''.join(audit_rows)}</table></div></section>")

    # 12x3 Heatmap rows
    heatmap_rows = []
    for t in tasks:
        ref = t["reference"]
        ref_cell = (
            f"<div><strong>{_esc(_fmt_ms(ref['timing']['median_ms']))}</strong></div>"
            f"<div class='micro'>IQR {_esc(_fmt_ms(ref['timing']['iqr_ms']))} · n={ref['timing']['sample_count']} · {_esc(ref['batch_id'])}</div>"
            if ref and ref["valid"]
            else f"<div class='micro'>{_esc(ref['status'] if ref else 'missing ref')}</div>"
        )
        strat_cells = []
        for strat in STRATEGIES:
            c = t["strategies"][strat]
            cls = _cell_class(c)
            rank_badge = f"<span class='rank-tag'>#{c['task_rank']}</span>" if c.get("task_rank") else ""
            if c["valid"]:
                sp = _fmt_speedup(c["speedup_vs_ref"])
                sub = f"{sp} vs ref · IQR {_fmt_ms(c['timing']['iqr_ms'])}"
                main_val = _fmt_ms(c["timing"]["median_ms"])
            else:
                main_val = c["final_status"]
                sub = f"n={c['timing']['sample_count']}" if c["timing"]["sample_count"] else (c["failure_reason"] or c["final_status"])
                if len(sub) > 54:
                    sub = sub[:51] + "..."
            strat_cells.append(
                f"<td class='hm-cell {cls}'>"
                f"<a class='hm-link' href='#case-{_esc(c['case_id'])}' data-open-case='{_esc(c['case_id'])}'>"
                f"<div class='hm-top'><span>{_esc(main_val)}</span>{rank_badge}</div>"
                f"<div class='hm-sub'>{_esc(sub)}</div>"
                f"</a></td>"
            )
        heatmap_rows.append(
            f"<tr>"
            f"<td><div class='task-id'>{_esc(t['task_id'])}</div><div class='micro'>{_esc(t['title'])}</div></td>"
            f"<td><span class='pill'>{_esc(t['family'])}</span> <span class='pill diff-{_esc(t['difficulty'])}'>{_esc(t['difficulty'])}</span></td>"
            f"<td>{ref_cell}</td>"
            f"{''.join(strat_cells)}"
            f"</tr>"
        )

    # Best vs Reference rows
    bvr_rows = []
    for t in tasks:
        ref = t["reference"]
        best = t["best_candidate"]
        ref_med = ref["timing"]["median_ms"] if ref and ref["valid"] else None
        best_med = best["timing"]["median_ms"] if best else None
        ref_bar = 0.0
        best_bar = 0.0
        if ref_med is not None and best_med is not None:
            mx = max(ref_med, best_med)
            if mx > 0:
                ref_bar = (ref_med / mx) * 100.0
                best_bar = (best_med / mx) * 100.0
        elif ref_med is not None:
            ref_bar = 100.0
        elif best_med is not None:
            best_bar = 100.0

        delta_str = f"{best['delta_pct_vs_ref']:+.1f}%" if best and best.get("delta_pct_vs_ref") is not None else "—"
        bvr_rows.append(
            f"<tr>"
            f"<td><strong>{_esc(t['task_id'])}</strong><div class='micro'>{_esc(t['title'])}</div></td>"
            f"<td>{_esc(_fmt_ms(ref_med))}<div class='micro'>IQR {_esc(_fmt_ms(ref['timing']['iqr_ms'] if ref and ref['valid'] else None))} · {_esc(ref['batch_id'] if ref else '—')}</div></td>"
            f"<td>{_esc(best['strategy']) if best else '—'}<div class='micro'>{_esc(best['case_id']) if best else 'no valid candidate'}</div></td>"
            f"<td>{_esc(_fmt_ms(best_med))}<div class='micro'>IQR {_esc(_fmt_ms(best['timing']['iqr_ms'] if best else None))}</div></td>"
            f"<td><strong>{_esc(_fmt_speedup(best['speedup_vs_ref'] if best else None))}</strong><div class='micro'>{_esc(delta_str)}</div></td>"
            f"<td class='bar-cell'>"
            f"<div class='bar-track'><span class='bar-fill ref' style='width:{ref_bar:.1f}%'></span></div>"
            f"<div class='bar-track'><span class='bar-fill cand' style='width:{best_bar:.1f}%'></span></div>"
            f"</td>"
            f"</tr>"
        )

    # Strategy / Difficulty / Family breakdown rows
    breakdown_rows = []
    for label, grp in (
        *(("Strategy: " + s, rates["by_strategy"][s]) for s in STRATEGIES),
        *(("Difficulty: " + d, rates["by_difficulty"][d]) for d in sorted(rates["by_difficulty"])),
        *(("Family: " + f, rates["by_family"][f]) for f in sorted(rates["by_family"])),
    ):
        breakdown_rows.append(
            f"<tr>"
            f"<td>{_esc(label)}</td>"
            f"<td>{grp['expected_slots']}</td>"
            f"<td>{grp['generated']}</td>"
            f"<td>{grp['inference_errors']}</td>"
            f"<td>{grp['gpu_evaluated']}</td>"
            f"<td>{grp['compiled']} ({_esc(_fmt_pct(grp['compile_rate_of_slots']))})</td>"
            f"<td>{grp['valid_correct']} ({_esc(_fmt_pct(grp['correct_rate_of_slots']))})</td>"
            f"<td>{grp['beats_reference']}</td>"
            f"<td>{_esc(_fmt_speedup(grp['geomean_speedup_vs_ref']))}</td>"
            f"</tr>"
        )

    # Valid Ranked Leaderboard rows
    ranked_rows = []
    for c in ranked_valid:
        t = c["timing"]
        ref = c["reference"]
        ranked_rows.append(
            f"<tr>"
            f"<td><strong>#{c['latency_rank']}</strong></td>"
            f"<td>#{c['task_rank']}</td>"
            f"<td><a href='#case-{_esc(c['case_id'])}' data-open-case='{_esc(c['case_id'])}'>{_esc(c['case_id'])}</a></td>"
            f"<td>{_esc(c['task_id'])}</td>"
            f"<td>{_esc(c['strategy'])}</td>"
            f"<td><strong>{_esc(_fmt_ms(t['median_ms']))}</strong></td>"
            f"<td>{_esc(_fmt_ms(t['iqr_ms']))}</td>"
            f"<td>{_esc(_fmt_ms(t['stdev_ms']))}</td>"
            f"<td>{_esc(_fmt_ms(t['min_ms']))} – {_esc(_fmt_ms(t['max_ms']))}</td>"
            f"<td>{_esc(_fmt_ms(ref['median_ms'] if ref else None))}</td>"
            f"<td><strong>{_esc(_fmt_speedup(c['speedup_vs_ref']))}</strong></td>"
            f"<td>{_esc(c['batch_id'])}</td>"
            f"</tr>"
        )
    if not ranked_rows:
        ranked_rows.append("<tr><td colspan='12' class='micro'>No valid candidates (&gt;=30 samples &amp; correct) recorded yet.</td></tr>")

    # Reference timing & dispersion table
    ref_rows = []
    for t in tasks:
        ref = t["reference"]
        if ref is None:
            ref_rows.append(
                f"<tr><td>{_esc(t['task_id'])}</td><td>—</td><td><span class='pill fail'>missing</span></td>"
                f"<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>0</td></tr>"
            )
            continue
        ts = ref["timing"]
        cv_str = f"{ts['cv_pct']:.2f}%" if ts["cv_pct"] is not None else "—"
        ref_rows.append(
            f"<tr>"
            f"<td>{_esc(t['task_id'])}</td>"
            f"<td>{_esc(ref['batch_id'])}</td>"
            f"<td><span class='pill {'ok' if ref['valid'] else 'fail'}'>{_esc(ref['status'])}</span></td>"
            f"<td><strong>{_esc(_fmt_ms(ts['median_ms']))}</strong></td>"
            f"<td>{_esc(_fmt_ms(ts['mean_ms']))}</td>"
            f"<td>{_esc(_fmt_ms(ts['iqr_ms']))}</td>"
            f"<td>{_esc(_fmt_ms(ts['stdev_ms']))} ({_esc(cv_str)})</td>"
            f"<td>{_esc(_fmt_ms(ts['min_ms']))} – {_esc(_fmt_ms(ts['max_ms']))}</td>"
            f"<td>{ts['sample_count']}</td>"
            f"</tr>"
        )

    # All failures table
    failure_rows = []
    for f in failures:
        failure_rows.append(
            f"<tr>"
            f"<td><a href='#case-{_esc(f['case_id'])}' data-open-case='{_esc(f['case_id'])}'>{_esc(f['case_id'])}</a></td>"
            f"<td>{_esc(f['task_id'])}</td>"
            f"<td>{_esc(f['strategy'])}</td>"
            f"<td><span class='pill fail'>{_esc(f['final_status'])}</span></td>"
            f"<td>{_esc(f['batch_id'] or '—')}</td>"
            f"<td>{_esc(f['compile_exit_code'] if f['compile_exit_code'] is not None else '—')} / "
            f"{_esc(f['test_exit_code'] if f['test_exit_code'] is not None else '—')} / "
            f"{_esc(f['benchmark_exit_code'] if f['benchmark_exit_code'] is not None else '—')}</td>"
            f"<td>{_esc(f['failure_reason'] or '—')}</td>"
            f"</tr>"
        )
    if not failure_rows:
        failure_rows.append("<tr><td colspan='7' class='micro'>Zero failures recorded across all candidates.</td></tr>")

    # Batch summary table
    batch_rows = []
    for b in batches:
        env = b["environment"]
        gpu_label = env.get("gpu_name") or "unavailable"
        nvcc_label = env.get("nvcc_version") or "unavailable"
        elapsed_str = f"{float(b['elapsed_seconds']):.2f}s" if b["elapsed_seconds"] is not None else "unavailable"
        batch_rows.append(
            f"<tr>"
            f"<td>{_esc(b['batch_id'])}</td>"
            f"<td><span class='pill {'ok' if b['verified'] else 'warn'}'>{_esc(b['state'])}</span></td>"
            f"<td>{_esc(b['job_status'] or '—')}</td>"
            f"<td>{b['candidate_count']} cand / {b['reference_count']} ref</td>"
            f"<td>{_esc(elapsed_str)}</td>"
            f"<td>{_esc(gpu_label)} · {_esc(nvcc_label)}</td>"
            f"<td>{_esc(b['verification_error'] or ('; '.join(b['errors']) if b['errors'] else 'sha256 verified'))}</td>"
            f"</tr>"
        )

    # Candidate raw details (<details> cards, searchable)
    detail_cards = []
    for c in candidates:
        ts = c["timing"]
        ref = c["reference"]
        samples_str = ", ".join(f"{s:.6f}" for s in ts["samples_ms"]) if ts["samples_ms"] else "none"
        cv_str = f"{ts['cv_pct']:.2f}%" if ts["cv_pct"] is not None else "—"
        inf_elapsed_str = (
            f"{c['inference_elapsed_seconds']:.2f}s"
            if c["inference_elapsed_seconds"] is not None
            else "—"
        )
        card = (
            f"<details class='cand-detail' id='case-{_esc(c['case_id'])}' "
            f"data-task='{_esc(c['task_id'])}' data-strategy='{_esc(c['strategy'])}' data-status='{_esc(c['final_status'])}'>"
            f"<summary>"
            f"<span><strong>{_esc(c['case_id'])}</strong> · {_esc(c['task_id'])} ({_esc(c['strategy'])})</span>"
            f"<span class='summary-right'>"
            f"<span class='pill {'ok' if c['valid'] else 'fail'}'>{_esc(c['final_status'])}</span>"
            f"<span>{_esc(_fmt_ms(ts['median_ms']))}</span>"
            f"<span>{_esc(_fmt_speedup(c['speedup_vs_ref']))}</span>"
            f"</span>"
            f"</summary>"
            f"<div class='detail-body'>"
            f"<div class='meta-grid'>"
            f"<div><span>Batch:</span> {_esc(c['batch_id'] or '—')}</div>"
            f"<div><span>Model:</span> {_esc(c['provider'] or '—')} / {_esc(c['model'] or '—')}</div>"
            f"<div><span>Inference:</span> {_esc(c['attempt_status'])} ({_esc(inf_elapsed_str)})</div>"
            f"<div><span>Tokens (in/out/tot):</span> {_esc(_fmt_opt(c['usage']['input_tokens']))} / {_esc(_fmt_opt(c['usage']['output_tokens']))} / {_esc(_fmt_opt(c['usage']['total_tokens']))}</div>"
            f"<div><span>Exit codes (c/t/b):</span> {_esc(_fmt_opt(c['compile_exit_code']))} / {_esc(_fmt_opt(c['test_exit_code']))} / {_esc(_fmt_opt(c['benchmark_exit_code']))}</div>"
            f"<div><span>Source SHA-256:</span> <code>{_esc(c['source_sha256'] or '—')}</code></div>"
            f"<div><span>Prompt SHA-256:</span> <code>{_esc(c['prompt_sha256'] or '—')}</code></div>"
            f"<div><span>Same-batch Ref:</span> {_esc(_fmt_ms(ref['median_ms'] if ref else None))} ({_esc(ref['case_id'] if ref else '—')})</div>"
            f"</div>"
            f"<div class='disp-line'>Timing dispersion (n={ts['sample_count']}): "
            f"median={_esc(_fmt_ms(ts['median_ms'], 6))} · mean={_esc(_fmt_ms(ts['mean_ms'], 6))} · "
            f"iqr={_esc(_fmt_ms(ts['iqr_ms'], 6))} · mad={_esc(_fmt_ms(ts['mad_ms'], 6))} · "
            f"stdev={_esc(_fmt_ms(ts['stdev_ms'], 6))} ({_esc(cv_str)}) · "
            f"p10={_esc(_fmt_ms(ts['p10_ms'], 6))} · p90={_esc(_fmt_ms(ts['p90_ms'], 6))} · "
            f"min={_esc(_fmt_ms(ts['min_ms'], 6))} · max={_esc(_fmt_ms(ts['max_ms'], 6))}</div>"
            f"<div class='sub-label'>Timing samples (ms)</div><pre class='raw-log'>{_esc(samples_str)}</pre>"
            f"<div class='sub-label'>Raw candidate source (solution.cu)</div><pre class='raw-code'>{_esc(c['source'] or 'unavailable')}</pre>"
        )
        if c["inference_error"]:
            card += f"<div class='sub-label'>Inference error</div><pre class='raw-log'>{_esc(c['inference_error'])}</pre>"
        if c["compile_log"]:
            card += f"<div class='sub-label'>Compile log</div><pre class='raw-log'>{_esc(c['compile_log'])}</pre>"
        if c["test_log"]:
            card += f"<div class='sub-label'>Test log</div><pre class='raw-log'>{_esc(c['test_log'])}</pre>"
        if c["benchmark_log"]:
            card += f"<div class='sub-label'>Benchmark log</div><pre class='raw-log'>{_esc(c['benchmark_log'])}</pre>"
        card += "</div></details>"
        detail_cards.append(card)

    task_options = "".join(
        f"<option value='{_esc(t['task_id'])}'>{_esc(t['task_id'])} · {_esc(t['title'])} ({_esc(t['difficulty'])})</option>"
        for t in tasks
    )

    total_inf_elapsed_str = f"{inference['total_elapsed_seconds']:.2f}s"
    cost_display = (
        f"${inference['recorded_cost_usd']:.4f}"
        if inference["recorded_cost_usd"] is not None
        else "not recorded in Backboard usage payload"
    )
    ledger_line = (
        f"Day 2 GPU budget: {ledger['day2_committed_seconds']:.0f}s / {ledger['limit_seconds']:.0f}s committed "
        f"({ledger['day2_settled_seconds']:.0f}s settled, {ledger['day2_reserved_seconds']:.0f}s reserved). "
        f"Total ledger: {ledger['total_committed_seconds']:.0f}s."
        if ledger is not None
        else "SQLite GPU ledger not present in this workspace."
    )
    quota = leaderboard.get("account_gpu_quota")
    if quota:
        ledger_line += (f" Kaggle account quota snapshot: {quota['used']} used, {quota['remaining']} remaining "
                        f"out of {quota['total']}. The ledger charges conservative reservation caps.")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RECURSOR Day 02 — Kernel Arena</title>
<style>
:root{{color-scheme:dark;--bg:#111611;--panel:#191f19;--panel2:#1f271f;--line:#303e30;--green:#b6f56e;--teal:#6be5c4;--amber:#efbc79;--red:#f1a092;--muted:#a0afa0;--text:#eef3ea}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif;margin:0}}
main{{max-width:1340px;margin:auto;padding:36px 24px 64px}}
h1{{font-size:clamp(2.4rem,6vw,4.5rem);line-height:1;letter-spacing:-.06em;margin:8px 0;color:var(--green)}}
h2{{font-size:1.3rem;letter-spacing:-.02em;margin:0 0 12px}}
.eyebrow{{font:12px ui-monospace,monospace;letter-spacing:.12em;color:var(--green);text-transform:uppercase}}
.muted,p{{color:var(--muted)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:20px 0}}
.card,section{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px;margin-bottom:18px}}
.card strong{{font:600 26px ui-monospace,monospace;display:block;color:var(--green)}}
.banner{{border:1px solid var(--line);border-left:4px solid var(--amber);background:var(--panel2);padding:12px 16px;border-radius:6px;margin:14px 0}}
.banner.ok{{border-left-color:var(--green)}}
.banner.err{{border-left-color:var(--red)}}
.banner ul{{margin:6px 0 0;padding-left:20px}}
.toolbar{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}}
button,select,input{{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:7px 12px;font:13px ui-monospace,monospace}}
button{{cursor:pointer}}
button:hover{{border-color:var(--green);color:var(--green)}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font:12.5px ui-monospace,monospace}}
th,td{{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600}}
.micro{{font-size:11px;color:var(--muted)}}
.task-id{{font-weight:700;color:var(--text)}}
.pill{{display:inline-block;padding:2px 7px;border-radius:999px;border:1px solid var(--line);font:11px ui-monospace,monospace;color:var(--muted)}}
.pill.ok{{color:var(--green);border-color:#4b7430;background:#1d2b16}}
.pill.warn{{color:var(--amber);border-color:#6d5127;background:#292113}}
.pill.fail{{color:var(--red);border-color:#743630;background:#2c1816}}
.pill.diff-hard{{color:#f2c97d}}
.hm-cell{{min-width:155px;border-left:1px solid var(--line)}}
.hm-link{{display:block;color:inherit;text-decoration:none}}
.hm-top{{display:flex;justify-content:space-between;align-items:center;font-weight:700}}
.hm-sub{{font-size:11px;color:var(--muted);margin-top:3px}}
.cell-win{{background:rgba(182,245,110,.16)}}
.cell-win .hm-top{{color:var(--green)}}
.cell-correct{{background:rgba(107,229,196,.10)}}
.cell-correct .hm-top{{color:var(--teal)}}
.cell-incorrect,.cell-timeout,.cell-insufficient_samples{{background:rgba(239,188,121,.10)}}
.cell-incorrect .hm-top,.cell-timeout .hm-top,.cell-insufficient_samples .hm-top{{color:var(--amber)}}
.cell-fail{{background:rgba(241,160,146,.12)}}
.cell-fail .hm-top{{color:var(--red)}}
.cell-pending_gpu,.cell-not_submitted,.cell-missing{{background:rgba(160,175,160,.06)}}
.rank-tag{{background:#111611;border:1px solid var(--line);padding:1px 5px;border-radius:4px;font-size:10px;color:var(--green)}}
.bar-cell{{min-width:180px}}
.bar-track{{height:8px;background:#111611;border-radius:4px;margin:3px 0;overflow:hidden;border:1px solid #263126}}
.bar-fill{{display:block;height:100%}}
.bar-fill.ref{{background:var(--muted)}}
.bar-fill.cand{{background:var(--green)}}
.race-box{{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:16px}}
.race-lane{{display:grid;grid-template-columns:170px 1fr 180px;gap:12px;align-items:center;margin:10px 0}}
.race-track{{position:relative;height:26px;background:#111611;border:1px solid var(--line);border-radius:5px;overflow:hidden}}
.race-bar{{position:absolute;top:0;left:0;bottom:0;width:0%;background:linear-gradient(90deg,#4c8f29,var(--green));transition:none}}
.race-bar.ref{{background:linear-gradient(90deg,#526052,#a0afa0)}}
.race-bar.dnf{{background:repeating-linear-gradient(45deg,#3e2320,#3e2320 6px,#2a1816 6px,#2a1816 12px)}}
.race-marker{{position:relative;z-index:2;padding:4px 8px;font:11.5px ui-monospace,monospace;color:#eef3ea;text-shadow:0 1px 2px #000}}
.cand-detail{{border:1px solid var(--line);border-radius:6px;margin-bottom:8px;background:var(--panel2)}}
.cand-detail summary{{cursor:pointer;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;gap:12px;font:13px ui-monospace,monospace}}
.summary-right{{display:flex;gap:10px;align-items:center}}
.detail-body{{padding:0 14px 14px;border-top:1px solid var(--line)}}
.meta-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:6px 14px;margin:10px 0;font:12px ui-monospace,monospace;color:var(--muted)}}
.meta-grid span{{color:var(--text)}}
.disp-line{{font:12px ui-monospace,monospace;color:var(--teal);margin:8px 0}}
.sub-label{{font:11px ui-monospace,monospace;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:10px 0 4px}}
pre{{margin:0;padding:10px;background:#111611;border:1px solid #263126;border-radius:5px;white-space:pre-wrap;word-break:break-word;max-height:280px;overflow:auto;font:12px/1.45 ui-monospace,monospace;color:#dce5d8}}
a{{color:var(--green)}}
</style>
</head>
<body>
<main>
  <div class="eyebrow">DAY 02 / GENERATION-ZERO DEVELOPMENT ARENA</div>
  <h1>RECURSOR ARENA</h1>
  <p>36-candidate evaluation (12 frozen development tasks &times; 3 strategies: direct, memory, parallel) verified against same-batch T4 fresh references.</p>
  <div class="toolbar">
    <span class="pill {status_class}">STATUS: {_esc(status.upper())}</span>
    <span class="pill">Model: {_esc(inference.get('model') or '—')} ({_esc(inference.get('provider') or '—')})</span>
    <button type="button" id="download-leaderboard-btn">Download leaderboard.json</button>
  </div>
  {reasons_html}
  {audit_html}
  <div class="grid">
    <div class="card"><strong>{summary['gpu_evaluated']}/{summary['expected_slots']}</strong>GPU candidate outcomes recorded</div>
    <div class="card"><strong>{summary['valid_candidates']}/{summary['expected_slots']}</strong>correct (&ge;30 samples) · {_esc(_fmt_pct(rates['overall']['correct_rate_of_slots']))}</div>
    <div class="card"><strong>{summary['compiled_candidates']}/{summary['expected_slots']}</strong>compiled · {_esc(_fmt_pct(rates['overall']['compile_rate_of_slots']))}</div>
    <div class="card"><strong>{best_vs_ref['solved_tasks']}/{summary['total_tasks']}</strong>tasks solved ({_esc(_fmt_pct(best_vs_ref['task_solve_rate']))})</div>
    <div class="card"><strong>{best_vs_ref['tasks_beating_reference']}/{best_vs_ref['comparable_tasks']}</strong>tasks beat ref ({_esc(_fmt_speedup(best_vs_ref['geomean_best_speedup']))} geomean)</div>
    <div class="card"><strong>{summary['inference_errors']}</strong>inference failures</div>
    <div class="card"><strong>{inference['total_tokens'] if inference['total_tokens'] is not None else '—'}</strong>generation tokens</div>
  </div>

  <section>
    <h2>12 &times; 3 Strategy Heatmap</h2>
    <p class="micro">Green = valid &amp; faster than same-batch reference; Teal = valid &amp; slower than reference; Amber = incorrect / timeout / &lt;30 samples; Red = compile / inference / verification error. Click any cell to inspect raw source, logs, and 30-sample dispersion.</p>
    <div class="scroll">
      <table>
        <thead><tr><th>Task</th><th>Family / Tier</th><th>Same-batch Reference</th><th>direct</th><th>memory</th><th>parallel</th></tr></thead>
        <tbody>{''.join(heatmap_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Replayable Per-Task Kernel Race</h2>
    <p class="micro">Proportional latency replay from verified 30-sample CUDA-event medians against the same-batch fresh reference. DNF indicates failed, unverified, or pending runs.</p>
    <div class="toolbar">
      <label for="race-task-select" class="micro">Task:</label>
      <select id="race-task-select">{task_options}</select>
      <button type="button" id="race-play-btn">Play</button>
      <button type="button" id="race-pause-btn">Pause</button>
      <button type="button" id="race-reset-btn">Reset</button>
      <label for="race-speed-select" class="micro">Speed:</label>
      <select id="race-speed-select">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
      </select>
      <span id="race-clock" class="pill">0.000 ms</span>
    </div>
    <div id="race-stage" class="race-box"></div>
  </section>

  <section>
    <h2>Best Candidate vs Same-Batch Reference</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Task</th><th>Reference Median</th><th>Best Strategy</th><th>Best Median</th><th>Speedup (&Delta;)</th><th>Ref (top) vs Best (bottom)</th></tr></thead>
        <tbody>{''.join(bvr_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Solve, Compilation &amp; Correctness Rates</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Slice</th><th>Slots</th><th>Generated</th><th>Inf Err</th><th>GPU Eval</th><th>Compiled</th><th>Valid (&ge;30)</th><th>Beats Ref</th><th>Geomean Speedup</th></tr></thead>
        <tbody>{''.join(breakdown_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Valid Candidate Leaderboard (Ranked by Latency)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Global</th><th>Task</th><th>Case ID</th><th>Task ID</th><th>Strategy</th><th>Median</th><th>IQR</th><th>Stdev</th><th>Min – Max</th><th>Ref Median</th><th>Speedup</th><th>Batch</th></tr></thead>
        <tbody>{''.join(ranked_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Same-Batch Reference Medians &amp; Timing Dispersion</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Task ID</th><th>Batch</th><th>Status</th><th>Median</th><th>Mean</th><th>IQR</th><th>Stdev (CV)</th><th>Min – Max</th><th>Samples</th></tr></thead>
        <tbody>{''.join(ref_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>All Failures &amp; Incomplete Slots ({len(failures)})</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Case ID</th><th>Task ID</th><th>Strategy</th><th>Status</th><th>Batch</th><th>Exit Codes (c/t/b)</th><th>Reason</th></tr></thead>
        <tbody>{''.join(failure_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Inference Metadata, Cost &amp; Batch Verification</h2>
    <p class="micro">Provider: {_esc(inference.get('provider') or '—')} · Model: {_esc(inference.get('model') or '—')} · Attempts: {inference['attempts_present']}/{summary['expected_slots']} · Total inference elapsed: {_esc(total_inf_elapsed_str)} · Tokens (in/out/total): {_esc(_fmt_opt(inference['input_tokens']))} / {_esc(_fmt_opt(inference['output_tokens']))} / {_esc(_fmt_opt(inference['total_tokens']))} · Cost: {_esc(cost_display)}</p>
    <p class="micro">{_esc(ledger_line)}</p>
    <div class="scroll">
      <table>
        <thead><tr><th>Batch ID</th><th>Verification</th><th>Job Status</th><th>Cases</th><th>Elapsed</th><th>Worker Environment</th><th>Integrity Note</th></tr></thead>
        <tbody>{''.join(batch_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Candidate-Level Raw Source, Logs &amp; Timing Details</h2>
    <div class="toolbar">
      <input type="search" id="detail-filter-input" placeholder="Filter by task, strategy, status, case_id...">
      <button type="button" id="expand-all-btn">Expand visible</button>
      <button type="button" id="collapse-all-btn">Collapse all</button>
    </div>
    <div id="details-container">{''.join(detail_cards)}</div>
  </section>
</main>

<script id="leaderboard-data" type="application/json">{embedded_leaderboard_json}</script>
<script id="replay-data" type="application/json">{embedded_replay_json}</script>
<script>
(function() {{
  const downloadBtn = document.getElementById("download-leaderboard-btn");
  const lbEl = document.getElementById("leaderboard-data");
  if (downloadBtn && lbEl) {{
    downloadBtn.addEventListener("click", function() {{
      const blob = new Blob([lbEl.textContent], {{ type: "application/json;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "leaderboard.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function() {{ URL.revokeObjectURL(url); }}, 1000);
    }});
  }}

  document.querySelectorAll("[data-open-case]").forEach(function(link) {{
    link.addEventListener("click", function() {{
      const cid = link.getAttribute("data-open-case");
      const target = document.getElementById("case-" + cid);
      if (target) target.open = true;
    }});
  }});

  const filterInput = document.getElementById("detail-filter-input");
  const details = Array.from(document.querySelectorAll(".cand-detail"));
  if (filterInput) {{
    filterInput.addEventListener("input", function() {{
      const q = filterInput.value.trim().toLowerCase();
      details.forEach(function(el) {{
        const hay = (el.id + " " + el.dataset.task + " " + el.dataset.strategy + " " + el.dataset.status).toLowerCase();
        el.style.display = (!q || hay.indexOf(q) !== -1) ? "" : "none";
      }});
    }});
  }}
  const expandBtn = document.getElementById("expand-all-btn");
  const collapseBtn = document.getElementById("collapse-all-btn");
  if (expandBtn) {{
    expandBtn.addEventListener("click", function() {{
      details.forEach(function(el) {{ if (el.style.display !== "none") el.open = true; }});
    }});
  }}
  if (collapseBtn) {{
    collapseBtn.addEventListener("click", function() {{
      details.forEach(function(el) {{ el.open = false; }});
    }});
  }}

  const replayEl = document.getElementById("replay-data");
  const selectEl = document.getElementById("race-task-select");
  const stageEl = document.getElementById("race-stage");
  const clockEl = document.getElementById("race-clock");
  const playBtn = document.getElementById("race-play-btn");
  const pauseBtn = document.getElementById("race-pause-btn");
  const resetBtn = document.getElementById("race-reset-btn");
  const speedEl = document.getElementById("race-speed-select");
  if (!replayEl || !selectEl || !stageEl) return;

  const replayTasks = JSON.parse(replayEl.textContent);
  const byTask = new Map(replayTasks.map(function(t) {{ return [t.task_id, t]; }}));
  let rafId = null;
  let progress = 0.0;
  let lastTs = null;
  let running = false;

  function renderStage(task, frac) {{
    stageEl.textContent = "";
    const validTimes = task.lanes.filter(function(l) {{ return l.valid && l.median_ms > 0; }}).map(function(l) {{ return l.median_ms; }});
    const maxMs = validTimes.length ? Math.max.apply(null, validTimes) : 1.0;
    const simMs = frac * maxMs;
    if (clockEl) clockEl.textContent = simMs.toFixed(3) + " ms / " + maxMs.toFixed(3) + " ms";

    task.lanes.forEach(function(lane) {{
      const row = document.createElement("div");
      row.className = "race-lane";

      const nameEl = document.createElement("div");
      const strong = document.createElement("strong");
      strong.textContent = lane.label;
      nameEl.appendChild(strong);
      const sub = document.createElement("div");
      sub.className = "micro";
      sub.textContent = lane.status + (lane.task_rank ? " · #" + lane.task_rank : "");
      nameEl.appendChild(sub);

      const track = document.createElement("div");
      track.className = "race-track";
      const bar = document.createElement("div");
      bar.className = "race-bar" + (lane.strategy === "reference" ? " ref" : (lane.valid ? "" : " dnf"));
      let pct = 0;
      if (lane.valid && lane.median_ms > 0) {{
        const finishFrac = lane.median_ms / maxMs;
        pct = Math.min(1.0, frac / finishFrac) * 100.0;
      }} else {{
        pct = Math.min(0.28, frac * 0.6) * 100.0;
      }}
      bar.style.width = pct.toFixed(2) + "%";
      const marker = document.createElement("div");
      marker.className = "race-marker";
      if (lane.valid && lane.median_ms > 0) {{
        const finished = simMs >= lane.median_ms - 1e-9;
        marker.textContent = finished ? lane.median_ms.toFixed(3) + " ms (FINISHED)" : Math.min(simMs, lane.median_ms).toFixed(3) + " ms";
      }} else {{
        marker.textContent = "DNF (" + lane.status + ")";
      }}
      track.appendChild(bar);
      track.appendChild(marker);

      const stat = document.createElement("div");
      stat.className = "micro";
      if (lane.valid && lane.median_ms > 0) {{
        const sp = lane.speedup != null ? lane.speedup.toFixed(2) + "x vs ref" : "—";
        const iqr = lane.iqr_ms != null ? " · IQR " + lane.iqr_ms.toFixed(3) + " ms" : "";
        stat.textContent = sp + iqr;
      }} else {{
        stat.textContent = "samples=" + lane.samples;
      }}

      row.appendChild(nameEl);
      row.appendChild(track);
      row.appendChild(stat);
      stageEl.appendChild(row);
    }});
  }}

  function currentTask() {{
    return byTask.get(selectEl.value) || replayTasks[0] || {{ lanes: [] }};
  }}

  function step(ts) {{
    if (!running) return;
    if (lastTs === null) lastTs = ts;
    const dt = (ts - lastTs) / 1000.0;
    lastTs = ts;
    const speed = parseFloat(speedEl ? speedEl.value : "1") || 1.0;
    progress = Math.min(1.0, progress + (dt * speed) / 2.6);
    renderStage(currentTask(), progress);
    if (progress < 1.0) {{
      rafId = requestAnimationFrame(step);
    }} else {{
      running = false;
      rafId = null;
    }}
  }}

  function stopAnim() {{
    running = false;
    lastTs = null;
    if (rafId !== null) {{
      cancelAnimationFrame(rafId);
      rafId = null;
    }}
  }}

  if (playBtn) {{
    playBtn.addEventListener("click", function() {{
      if (progress >= 1.0) progress = 0.0;
      if (!running) {{
        running = true;
        lastTs = null;
        rafId = requestAnimationFrame(step);
      }}
    }});
  }}
  if (pauseBtn) {{
    pauseBtn.addEventListener("click", stopAnim);
  }}
  if (resetBtn) {{
    resetBtn.addEventListener("click", function() {{
      stopAnim();
      progress = 0.0;
      renderStage(currentTask(), 0.0);
    }});
  }}
  selectEl.addEventListener("change", function() {{
    stopAnim();
    progress = 1.0;
    renderStage(currentTask(), 1.0);
  }});
  if (replayTasks.length) {{
    progress = 1.0;
    renderStage(currentTask(), 1.0);
  }}
}})();
</script>
</body>
</html>
"""


def report(root: Path, run_dir: Path, output: Path) -> dict[str, Any]:
    """Verify Day 2 batches, compute rankings/stats, and write leaderboard.json + HTML report."""
    root_path = Path(root)
    run_path = Path(run_dir)
    output_path = Path(output)

    reasons: list[str] = []
    from recursor.arena.audit import audit_evidence

    audit = audit_evidence(run_path)
    if audit is not None:
        if audit["status"] == "complete":
            reasons.append(f"CUDA/115 supplementary correctness audit: {audit['elements']:,} elements, matching the timed workload. Original timings retained; audited failures excluded from rankings.")
        else:
            reasons.append(f"CUDA/115 full-size correctness audit {audit['status']}; affected timings are excluded pending verification.")

    manifest_raw, manifest_err = _read_json(root_path / "benchmarks" / "manifest.json")
    if manifest_err:
        reasons.append(f"Failed to read manifest.json: {manifest_err}")
    elif manifest_raw is None:
        reasons.append("benchmarks/manifest.json missing")

    dev_tasks: list[dict[str, Any]] = []
    if isinstance(manifest_raw, dict) and isinstance(manifest_raw.get("tasks"), list):
        dev_tasks = [
            t for t in manifest_raw["tasks"]
            if isinstance(t, dict) and t.get("split") == "development" and isinstance(t.get("task_id"), str)
        ]
    if len(dev_tasks) != 12:
        reasons.append(f"Expected 12 development tasks in manifest, found {len(dev_tasks)}")

    dev_task_ids = {t["task_id"] for t in dev_tasks}
    expected_slots = len(dev_tasks) * len(STRATEGIES)

    attempts_raw, attempts_err = _read_json(run_path / "attempts.json")
    attempts_list: list[dict[str, Any]] = []
    if attempts_err:
        reasons.append(f"Failed to read attempts.json: {attempts_err}")
    elif attempts_raw is None:
        reasons.append("attempts.json missing")
    elif isinstance(attempts_raw, list):
        attempts_list = [a for a in attempts_raw if isinstance(a, dict)]
    elif isinstance(attempts_raw, dict) and isinstance(attempts_raw.get("attempts"), list):
        attempts_list = [a for a in attempts_raw["attempts"] if isinstance(a, dict)]
    else:
        reasons.append("attempts.json must be a JSON list")

    attempts_by_slot: dict[tuple[str, str], dict[str, Any]] = {}
    excluded_non_dev: list[str] = []
    for att in attempts_list:
        tid = str(att.get("task_id") or "")
        strat = str(att.get("strategy") or "")
        if tid not in dev_task_ids:
            if tid:
                excluded_non_dev.append(tid)
            continue
        if strat not in STRATEGIES:
            reasons.append(f"Unknown strategy {strat!r} for {tid}")
            continue
        key = (tid, strat)
        if key in attempts_by_slot:
            reasons.append(f"Duplicate attempt record for {tid} ({strat})")
        attempts_by_slot[key] = att

    if excluded_non_dev:
        reasons.append(f"Excluded {len(set(excluded_non_dev))} non-development task IDs from Day 2 report")
    if expected_slots and len(attempts_by_slot) < expected_slots:
        reasons.append(f"attempts.json has {len(attempts_by_slot)}/{expected_slots} development slots")

    jobs_meta, job_statuses, job_errors = _load_jobs_metadata(run_path)
    reasons.extend(job_errors)
    batch_ids = _discover_batch_ids(run_path, jobs_meta, job_statuses)

    batches_by_id: dict[str, dict[str, Any]] = {}
    batch_lookup: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    batch_summaries: list[dict[str, Any]] = []
    has_verification_error = False

    for bid in batch_ids:
        binfo = _load_and_verify_batch(
            run_path,
            bid,
            jobs_meta.get(bid, {}),
            job_statuses.get(bid, {}),
        )
        batches_by_id[bid] = binfo
        if binfo["state"] == "verification_error":
            has_verification_error = True
            reasons.append(f"Batch {bid} failed verification: {binfo['verification_error']}")
        elif not binfo["verified"]:
            reasons.append(f"Batch {bid} incomplete ({binfo['state']})")

        for cid, case in binfo["cases_by_id"].items():
            if _extract_reference_number(cid) is None:
                batch_lookup.setdefault(cid, []).append((binfo, case))

        batch_summaries.append(
            {
                "batch_id": binfo["batch_id"],
                "kernel_id": binfo["kernel_id"],
                "job_status": binfo["job_status"],
                "recorded": binfo["recorded"],
                "batch_present": binfo["batch_present"],
                "result_present": binfo["result_present"],
                "verified": binfo["verified"],
                "state": binfo["state"],
                "verification_error": binfo["verification_error"],
                "errors": binfo["errors"],
                "case_count": binfo["case_count"],
                "reference_count": binfo["reference_count"],
                "candidate_count": binfo["candidate_count"],
                "elapsed_seconds": binfo["elapsed_seconds"],
                "environment": binfo["environment"],
            }
        )

    candidates: list[dict[str, Any]] = []
    task_entries: list[dict[str, Any]] = []
    tasks_missing_same_batch_ref: list[str] = []

    for task in dev_tasks:
        tid = task["task_id"]
        strat_map: dict[str, dict[str, Any]] = {}
        task_valid: list[dict[str, Any]] = []

        for strat in STRATEGIES:
            rec = _build_candidate_record(
                task=task,
                strategy=strat,
                attempt=attempts_by_slot.get((tid, strat)),
                batch_lookup=batch_lookup,
                batches_by_id=batches_by_id,
            )
            if audit and rec["case_id"] in audit["candidates"]:
                verdict = audit["candidates"][rec["case_id"]]
                rec["workload_audit"] = verdict
                rec["original_gpu_status"] = rec["gpu_status"]
                if audit["status"] != "complete" or verdict is None or verdict["status"] != "correct":
                    rec["valid"] = False
                    rec["final_status"] = "audit_incorrect" if verdict and verdict["status"] == "incorrect" and audit["status"] == "complete" else "audit_pending"
                    rec["failure_reason"] = ("Benchmark-size correctness failed at 67,108,864 elements; original 30 timing samples are retained for investigation."
                                             if rec["final_status"] == "audit_incorrect" else "Awaiting benchmark-size correctness verification")
                    for key in ("speedup_vs_ref", "latency_ratio_vs_ref", "delta_pct_vs_ref", "beats_reference"):
                        rec[key] = None
            candidates.append(rec)
            strat_map[strat] = rec
            if rec["valid"]:
                task_valid.append(rec)

        # Rank valid candidates within this task by median latency ascending.
        task_valid.sort(
            key=lambda r: (
                r["timing"]["median_ms"],
                r["timing"]["iqr_ms"] if r["timing"]["iqr_ms"] is not None else float("inf"),
                r["strategy"],
                r["case_id"],
            )
        )
        for idx, rec in enumerate(task_valid, start=1):
            rec["task_rank"] = idx

        # Determine task-level same-batch reference (from candidate batches or any verified batch).
        ref_record: dict[str, Any] | None = None
        candidate_batches = [strat_map[s]["batch_id"] for s in STRATEGIES if strat_map[s]["batch_id"]]
        for bid in candidate_batches:
            bref = batches_by_id[bid]["references_by_task"].get(tid)
            if bref is not None:
                ref_record = bref
                break
        if ref_record is None:
            for binfo in batches_by_id.values():
                bref = binfo["references_by_task"].get(tid)
                if bref is not None:
                    ref_record = bref
                    break

        if any(strat_map[s]["gpu_status"] is not None for s in STRATEGIES) and (
            ref_record is None or not ref_record["valid"]
        ):
            tasks_missing_same_batch_ref.append(tid)

        best = task_valid[0] if task_valid else None
        task_entries.append(
            {
                "task_id": tid,
                "title": task.get("title") or task.get("family") or tid,
                "family": task.get("family"),
                "difficulty": task.get("difficulty"),
                "reference": ref_record,
                "strategies": strat_map,
                "valid_count": len(task_valid),
                "best_candidate": (
                    {
                        "case_id": best["case_id"],
                        "strategy": best["strategy"],
                        "batch_id": best["batch_id"],
                        "timing": best["timing"],
                        "speedup_vs_ref": best["speedup_vs_ref"],
                        "delta_pct_vs_ref": best["delta_pct_vs_ref"],
                        "beats_reference": best["beats_reference"],
                    }
                    if best is not None
                    else None
                ),
            }
        )

    if tasks_missing_same_batch_ref:
        reasons.append(
            f"Missing or invalid (<30 samples) same-batch references for tasks: {tasks_missing_same_batch_ref}"
        )

    not_submitted_count = sum(1 for c in candidates if c["final_status"] == "not_submitted")
    if not_submitted_count:
        reasons.append(f"{not_submitted_count} generated candidates are not included in any batch.json")

    verification_err_cands = sum(1 for c in candidates if c["final_status"] == "verification_error")
    if verification_err_cands:
        has_verification_error = True
        reasons.append(f"{verification_err_cands} candidates failed source/batch verification")

    # Global ranking of all valid candidates by latency ascending.
    ranked_candidates = sorted(
        [c for c in candidates if c["valid"]],
        key=lambda r: (
            r["timing"]["median_ms"],
            r["timing"]["iqr_ms"] if r["timing"]["iqr_ms"] is not None else float("inf"),
            r["task_id"],
            r["strategy"],
            r["case_id"],
        ),
    )
    for idx, rec in enumerate(ranked_candidates, start=1):
        rec["latency_rank"] = idx

    failures = [c for c in candidates if not c["valid"]]

    # Aggregate rates
    overall_rates = _summarize_group_rates(candidates, expected_slots)
    by_strategy = {
        strat: _summarize_group_rates(
            [c for c in candidates if c["strategy"] == strat],
            len(dev_tasks),
        )
        for strat in STRATEGIES
    }
    difficulties = sorted({str(t.get("difficulty") or "unspecified") for t in dev_tasks})
    by_difficulty = {
        diff: _summarize_group_rates([c for c in candidates if c["difficulty"] == diff])
        for diff in difficulties
    }
    families = sorted({str(t.get("family") or "unspecified") for t in dev_tasks})
    by_family = {
        fam: _summarize_group_rates([c for c in candidates if c["family"] == fam])
        for fam in families
    }

    solved_tasks = sum(1 for t in task_entries if t["best_candidate"] is not None)
    comparable_tasks = sum(
        1
        for t in task_entries
        if t["best_candidate"] is not None and t["best_candidate"]["speedup_vs_ref"] is not None
    )
    tasks_beating_ref = sum(
        1
        for t in task_entries
        if t["best_candidate"] is not None and t["best_candidate"]["beats_reference"] is True
    )
    best_speedups = [
        t["best_candidate"]["speedup_vs_ref"]
        for t in task_entries
        if t["best_candidate"] is not None and t["best_candidate"]["speedup_vs_ref"] is not None
    ]
    best_vs_reference = {
        "solved_tasks": solved_tasks,
        "total_tasks": len(dev_tasks),
        "task_solve_rate": (solved_tasks / len(dev_tasks)) if dev_tasks else 0.0,
        "comparable_tasks": comparable_tasks,
        "tasks_beating_reference": tasks_beating_ref,
        "beat_reference_rate": (tasks_beating_ref / comparable_tasks) if comparable_tasks else None,
        "geomean_best_speedup": (
            math.exp(sum(math.log(s) for s in best_speedups) / len(best_speedups))
            if best_speedups
            else None
        ),
    }

    # Inference metadata & cost aggregation across valid development attempts
    dev_attempts = list(attempts_by_slot.values())
    providers = sorted({str(a["provider"]) for a in dev_attempts if a.get("provider")})
    models = sorted({str(a["model"]) for a in dev_attempts if a.get("model")})
    in_toks = [c["usage"]["input_tokens"] for c in candidates if c["usage"]["input_tokens"] is not None]
    out_toks = [c["usage"]["output_tokens"] for c in candidates if c["usage"]["output_tokens"] is not None]
    tot_toks = [c["usage"]["total_tokens"] for c in candidates if c["usage"]["total_tokens"] is not None]
    costs = [c["usage"]["cost_usd"] for c in candidates if c["usage"]["cost_usd"] is not None]
    inf_times = [c["inference_elapsed_seconds"] for c in candidates if c["inference_elapsed_seconds"] is not None]

    inference_meta = {
        "attempts_present": len(dev_attempts),
        "expected_slots": expected_slots,
        "generated": sum(1 for a in dev_attempts if a.get("status") == "generated"),
        "inference_errors": sum(1 for a in dev_attempts if a.get("status") != "generated"),
        "provider": ", ".join(providers) if providers else None,
        "model": ", ".join(models) if models else None,
        "input_tokens": sum(in_toks) if in_toks else None,
        "output_tokens": sum(out_toks) if out_toks else None,
        "total_tokens": sum(tot_toks) if tot_toks else None,
        "recorded_cost_usd": sum(costs) if costs else None,
        "cost_note": (
            "Summed from recorded usage cost fields"
            if costs
            else "Not recorded in Backboard usage payload (token usage and elapsed time reported)"
        ),
        "total_elapsed_seconds": sum(inf_times),
        "median_elapsed_seconds": statistics.median(inf_times) if inf_times else None,
        "by_strategy": {
            strat: {
                "generated": sum(1 for c in candidates if c["strategy"] == strat and c["attempt_status"] == "generated"),
                "inference_errors": sum(1 for c in candidates if c["strategy"] == strat and c["final_status"] == "inference_error"),
                "total_tokens": sum(
                    c["usage"]["total_tokens"]
                    for c in candidates
                    if c["strategy"] == strat and c["usage"]["total_tokens"] is not None
                ),
            }
            for strat in STRATEGIES
        },
    }

    gpu_ledger = _load_sqlite_ledger(root_path, run_path, batch_ids)
    quota_raw, _ = _read_json(run_path / "kaggle-quota.json")
    gpu_quota = next((q for q in quota_raw if isinstance(q, dict) and q.get("resource") == "GPU"
                      and all(k in q for k in ("used", "remaining", "total"))), None) if isinstance(quota_raw, list) else None

    all_batches_verified = bool(batch_summaries) and all(b["verified"] for b in batch_summaries)
    complete = (
        len(dev_tasks) == 12
        and len(attempts_by_slot) == expected_slots
        and all_batches_verified
        and not_submitted_count == 0
        and not has_verification_error
        and not tasks_missing_same_batch_ref
        and all(task["reference"] is not None and task["reference"]["valid"] for task in task_entries)
        and not manifest_err
        and not attempts_err
        and not job_errors
        and (audit is None or audit["status"] == "complete")
    )

    if has_verification_error:
        status = "verification_error"
    elif complete:
        status = "complete"
    else:
        status = "incomplete"

    summary_counts = {
        "total_tasks": len(dev_tasks),
        "expected_slots": expected_slots,
        "attempts_present": len(attempts_by_slot),
        "generated": overall_rates["generated"],
        "inference_errors": overall_rates["inference_errors"],
        "missing_slots": overall_rates["missing"],
        "gpu_evaluated": overall_rates["gpu_evaluated"],
        "compiled_candidates": overall_rates["compiled"],
        "valid_candidates": overall_rates["valid_correct"],
        "failures": sum(c["final_status"] not in {"missing", "pending_gpu", "not_submitted", "audit_pending"} for c in failures),
        "pending_slots": sum(c["final_status"] in {"missing", "pending_gpu", "not_submitted", "audit_pending"} for c in failures),
        "batches_total": len(batch_summaries),
        "batches_verified": sum(1 for b in batch_summaries if b["verified"]),
    }

    leaderboard_path = run_path / "leaderboard.json"
    leaderboard: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": _utc_now_iso(),
        "run_id": RUN_ID,
        "status": status,
        "complete": complete,
        "reasons": reasons,
        "manifest_commit": manifest_raw.get("upstream_commit") if isinstance(manifest_raw, dict) else None,
        "min_timing_samples": MIN_TIMING_SAMPLES,
        "summary": summary_counts,
        "rates": {
            "overall": overall_rates,
            "by_strategy": by_strategy,
            "by_difficulty": by_difficulty,
            "by_family": by_family,
        },
        "best_vs_reference": best_vs_reference,
        "inference": inference_meta,
        "gpu_ledger": gpu_ledger,
        "account_gpu_quota": gpu_quota,
        "workload_audit": audit,
        "batches": batch_summaries,
        "tasks": task_entries,
        "ranked_candidates": ranked_candidates,
        "candidates": candidates,
        "failures": failures,
    }

    run_path.mkdir(parents=True, exist_ok=True)
    leaderboard_path.write_text(json.dumps(leaderboard, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_render_html(leaderboard), encoding="utf-8")

    return {
        "ok": True,
        "status": status,
        "complete": complete,
        "reasons": reasons,
        "leaderboard_path": str(leaderboard_path),
        "report_path": str(output_path),
        "summary": summary_counts,
        "rates": leaderboard["rates"],
        "best_vs_reference": best_vs_reference,
        "inference": {
            "attempts_present": inference_meta["attempts_present"],
            "generated": inference_meta["generated"],
            "inference_errors": inference_meta["inference_errors"],
            "provider": inference_meta["provider"],
            "model": inference_meta["model"],
            "total_tokens": inference_meta["total_tokens"],
            "recorded_cost_usd": inference_meta["recorded_cost_usd"],
        },
        "batches": [
            {
                "batch_id": b["batch_id"],
                "state": b["state"],
                "verified": b["verified"],
                "case_count": b["case_count"],
                "elapsed_seconds": b["elapsed_seconds"],
            }
            for b in batch_summaries
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build Day 2 arena ranking and HTML report.")
    parser.add_argument("--root", default=str(default_root), help="Project root path")
    parser.add_argument("--run-dir", default=None, help="Day 2 run directory (default: <root>/runs/day2)")
    parser.add_argument("--output", default=None, help="HTML output path (default: <root>/artifacts/day2-report.html)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = Path(args.root).resolve()
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (root / "runs" / "day2")
    output = Path(args.output).resolve() if args.output else (root / "artifacts" / "day2-report.html")
    result = report(root, run_dir, output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
