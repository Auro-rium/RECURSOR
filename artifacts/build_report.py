"""Build the Day 1 publication artifact from recorded outputs only."""
from pathlib import Path
import html
import json
import math
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[1]

T4_SPEC_URL = "https://www.nvidia.com/en-us/data-center/tesla-t4/"
T4_SINGLE_FP32_TFLOPS = 8.1
T4_DUAL_FP32_TFLOPS = 16.2
T4_RATED_BANDWIDTH_LABEL = "320+ GB/s"
MIN_TIMING_SAMPLES = 30

CUDA_14_FLOPS = 2 * (4096 ** 3)  # 137,438,953,472 FLOPs (4096x4096 FP32 matmul)
CUDA_106_FLOPS = 128 ** 4  # 268,435,456 FP32 multiplications (128^4 Kronecker)
CUDA_102_FLOPS = 2 ** 24  # 16,777,216 FP32 subtractions
CUDA_102_LOGICAL_BYTES = 12 * (2 ** 24)  # 201,326,592 bytes (2 float32 reads + 1 float32 write)


def load(path, root: Path = ROOT):
    full = Path(root) / path
    return json.loads(full.read_text()) if full.is_file() else {}


def esc(value):
    return html.escape(str(value))


def is_exact_manifest_match(new_task: dict, old_task: dict | None) -> bool:
    """Return True only when source_digest, adapted_test_digest, and build_command all match."""
    if not old_task:
        return False
    return (
        bool(new_task.get("source_digest"))
        and bool(new_task.get("adapted_test_digest"))
        and bool(new_task.get("build_command"))
        and new_task.get("source_digest") == old_task.get("source_digest")
        and new_task.get("adapted_test_digest") == old_task.get("adapted_test_digest")
        and new_task.get("build_command") == old_task.get("build_command")
    )


def _index_reference_results(payload: dict) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for res in payload.get("results", []):
        cid = str(res.get("case_id", ""))
        if cid.startswith("reference-"):
            indexed[cid] = res
    return indexed


def _load_gpu_ledger(root: Path) -> dict | None:
    db_path = Path(root) / "runs/recursor.sqlite"
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT batch_id, run_id, reserved_seconds, actual_seconds, status FROM gpu_reservations"
        ).fetchall()
        conn.close()
    except sqlite3.Error:
        return None
    reserved = sum(float(r["reserved_seconds"]) for r in rows if r["status"] != "settled")
    settled = sum(float(r["actual_seconds"] or 0.0) for r in rows if r["status"] == "settled")
    return {
        "committed_seconds": reserved + settled,
        "settled_seconds": settled,
        "reserved_seconds": reserved,
        "count": len(rows),
    }


def _load_gpu_reservations(root: Path) -> dict[str, dict]:
    """Load per-batch GPU reservation rows read-only when recursor.sqlite is present."""
    db_path = Path(root) / "runs/recursor.sqlite"
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT batch_id, run_id, reserved_seconds, actual_seconds, status, reserved_at, settled_at "
                "FROM gpu_reservations"
            ).fetchall()
        except sqlite3.Error:
            rows = conn.execute(
                "SELECT batch_id, run_id, reserved_seconds, actual_seconds, status FROM gpu_reservations"
            ).fetchall()
        conn.close()
    except sqlite3.Error:
        return {}
    by_batch: dict[str, dict] = {}
    for row in rows:
        keys = set(row.keys())
        by_batch[str(row["batch_id"])] = {
            "batch_id": str(row["batch_id"]),
            "run_id": str(row["run_id"]),
            "reserved_seconds": float(row["reserved_seconds"]),
            "actual_seconds": float(row["actual_seconds"]) if row["actual_seconds"] is not None else None,
            "status": str(row["status"]),
            "reserved_at": str(row["reserved_at"]) if "reserved_at" in keys and row["reserved_at"] else None,
            "settled_at": str(row["settled_at"]) if "settled_at" in keys and row["settled_at"] else None,
        }
    return by_batch


def _is_finite_positive(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _is_verified_timed(res: dict | None) -> bool:
    """Return True only when a result passed correctness with 30+ positive finite CUDA-event samples."""
    if not isinstance(res, dict) or res.get("status") != "correct":
        return False
    samples = res.get("timing_samples_ms")
    if not isinstance(samples, list) or len(samples) < MIN_TIMING_SAMPLES:
        return False
    if not all(_is_finite_positive(sample) for sample in samples):
        return False
    return _is_finite_positive(res.get("median_ms"))


def compute_throughput_metrics(task_id: str, res: dict | None) -> dict:
    """Compute effective throughput and logical bandwidth strictly from verified 30+ sample results."""
    spec_map = {
        "CUDA/14": {
            "work_units": CUDA_14_FLOPS,
            "work_label": "2*4096^3 FLOPs (137.439 GFLOPs)",
            "logical_bytes": None,
            "logical_bytes_label": None,
            "rate_unit": "GFLOP/s",
            "supports_fp32_pct": True,
        },
        "CUDA/106": {
            "work_units": CUDA_106_FLOPS,
            "work_label": "128^4 FP32 mults (268.435M ops)",
            "logical_bytes": None,
            "logical_bytes_label": None,
            "rate_unit": "GFLOP/s",
            "supports_fp32_pct": False,
        },
        "CUDA/102": {
            "work_units": CUDA_102_FLOPS,
            "work_label": "2^24 FP32 subs (16.777M ops)",
            "logical_bytes": CUDA_102_LOGICAL_BYTES,
            "logical_bytes_label": "12*2^24 B (201.327 MB / 192 MiB)",
            "rate_unit": "GFLOP/s",
            "supports_fp32_pct": False,
        },
    }
    if task_id not in spec_map:
        raise ValueError(f"Unsupported throughput task_id: {task_id!r}")

    spec = spec_map[task_id]
    if not _is_verified_timed(res):
        return {
            "task_id": task_id,
            "verified": False,
            "samples": len(res.get("timing_samples_ms", [])) if isinstance(res, dict) else 0,
            "median_ms": None,
            "effective_gflops": None,
            "effective_tflops": None,
            "pct_rated_single_fp32": None,
            "logical_gb_s": None,
            "work_label": spec["work_label"],
            "logical_bytes_label": spec["logical_bytes_label"],
            "rate_unit": spec["rate_unit"],
        }

    assert res is not None
    median_ms = float(res["median_ms"])
    median_s = median_ms / 1000.0
    ops_per_s = float(spec["work_units"]) / median_s
    effective_gflops = ops_per_s / 1e9
    effective_tflops = ops_per_s / 1e12
    pct_rated_single_fp32 = (
        (effective_tflops / T4_SINGLE_FP32_TFLOPS) * 100.0 if spec["supports_fp32_pct"] else None
    )
    logical_gb_s = (
        (float(spec["logical_bytes"]) / median_s) / 1e9 if spec["logical_bytes"] is not None else None
    )
    return {
        "task_id": task_id,
        "verified": True,
        "samples": len(res["timing_samples_ms"]),
        "median_ms": median_ms,
        "effective_gflops": effective_gflops,
        "effective_tflops": effective_tflops,
        "pct_rated_single_fp32": pct_rated_single_fp32,
        "logical_gb_s": logical_gb_s,
        "work_label": spec["work_label"],
        "logical_bytes_label": spec["logical_bytes_label"],
        "rate_unit": spec["rate_unit"],
    }


def _extract_probe_proof(probe: dict) -> dict:
    """Extract compile+execution returncodes and stdout proof from probe.json."""
    compile_info = probe.get("compile", {}) if isinstance(probe, dict) else {}
    exec_info = probe.get("execution", {}) if isinstance(probe, dict) else {}
    compile_rc = compile_info.get("returncode", "—") if isinstance(compile_info, dict) else "—"
    exec_rc = exec_info.get("returncode", "—") if isinstance(exec_info, dict) else "—"
    has_result = bool(probe) and ("compile" in probe or "execution" in probe)
    passed = (
        type(compile_rc) is int
        and compile_rc == 0
        and type(exec_rc) is int
        and exec_rc == 0
    )
    failed = has_result and not passed

    stdout = str(exec_info.get("stdout", "")) if isinstance(exec_info, dict) else ""
    timings: list[float] = []
    gpu_line = ""
    value_line = ""
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("GPU="):
            gpu_line = line
        elif line.startswith("value="):
            value_line = line
        elif line.startswith("RECURSOR_TIMING_MS="):
            try:
                val = float(line.split("=", 1)[1])
                if math.isfinite(val) and val > 0.0:
                    timings.append(val)
            except ValueError:
                pass

    return {
        "compile_rc": compile_rc,
        "exec_rc": exec_rc,
        "has_result": has_result,
        "passed": passed,
        "failed": failed,
        "gate_label": "PASS" if passed else "FAIL" if failed else "PENDING",
        "gpu_line": gpu_line,
        "value_line": value_line,
        "timing_count": len(timings),
        "timing_median_ms": statistics.median(timings) if timings else None,
        "elapsed_seconds": probe.get("elapsed_seconds") if isinstance(probe, dict) else None,
    }


def resolve_active_results(root: Path = ROOT) -> dict:
    """Resolve active manifest results using hard-validation first, then exact-match qualification."""
    manifest = load("benchmarks/manifest.json", root)
    qual_manifest = load("benchmarks/qualification_manifest.json", root)
    qual_result = load("runs/validation/output/result.json", root)
    hard_batch = load("runs/hard-validation/batch.json", root)
    hard_result = load("runs/hard-validation/output/result.json", root)
    status = load("runs/day1-status.json", root)

    qual_tasks = {t["task_id"]: t for t in qual_manifest.get("tasks", [])}
    qual_refs = _index_reference_results(qual_result)
    hard_refs = _index_reference_results(hard_result)
    hard_batch_ids = {
        str(c.get("case_id", ""))
        for c in hard_batch.get("cases", [])
        if str(c.get("case_id", "")).startswith("reference-")
    }

    entries = []
    for task in manifest.get("tasks", []):
        task_id = task["task_id"]
        case_id = "reference-" + task_id.split("/")[-1]
        difficulty = (task.get("difficulty") or task.get("tier") or "unspecified").lower()
        exact_match = is_exact_manifest_match(task, qual_tasks.get(task_id))

        hard_res = hard_refs.get(case_id)
        if hard_res is not None and hard_res.get("task_id", task_id) == task_id:
            entries.append({
                "task": task,
                "case_id": case_id,
                "difficulty": difficulty,
                "result": hard_res,
                "provenance": "hard-validation",
                "reused": False,
                "pending_state": hard_res.get("status", "unknown"),
            })
            continue

        qual_res = qual_refs.get(case_id)
        if exact_match and case_id not in hard_batch_ids:
            if qual_res is not None and qual_res.get("task_id", task_id) == task_id:
                entries.append({
                    "task": task,
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "result": qual_res,
                    "provenance": "qualification (reused)",
                    "reused": True,
                    "pending_state": qual_res.get("status", "unknown"),
                })
            else:
                entries.append({
                    "task": task,
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "result": {},
                    "provenance": "qualification (pending)",
                    "reused": True,
                    "pending_state": status.get("validation", "awaiting GPU result"),
                })
            continue

        entries.append({
            "task": task,
            "case_id": case_id,
            "difficulty": difficulty,
            "result": {},
            "provenance": "hard-validation (pending)",
            "reused": False,
            "pending_state": status.get("hard-validation", "awaiting GPU result"),
        })

    return {
        "manifest": manifest,
        "qual_manifest": qual_manifest,
        "qual_refs": qual_refs,
        "hard_refs": hard_refs,
        "entries": entries,
    }


def _difficulty_breakdown(entries: list[dict]) -> dict[str, dict[str, int]]:
    breakdown: dict[str, dict[str, int]] = {}
    for entry in entries:
        diff = entry["difficulty"]
        res = entry["result"]
        bucket = breakdown.setdefault(diff, {"total": 0, "development": 0, "heldout": 0, "valid": 0})
        bucket["total"] += 1
        split = entry["task"].get("split")
        if split == "development":
            bucket["development"] += 1
        elif split == "heldout":
            bucket["heldout"] += 1
        if _is_verified_timed(res):
            bucket["valid"] += 1
    return breakdown


def _format_evidence(entry: dict, hard_batch_cases: dict[str, dict]) -> str:
    task = entry["task"]
    case_id = entry["case_id"]
    res = entry["result"]
    if res:
        parts = [
            f"compile={res.get('compile_exit_code', '—')}",
            f"test={res.get('test_exit_code', '—')}",
            f"bench={res.get('benchmark_exit_code', '—')}",
        ]
        sha = str(res.get("source_sha256", ""))
        if sha:
            parts.append(f"sha256={sha[:12]}")
        elapsed = res.get("elapsed_seconds")
        if elapsed is not None:
            parts.append(f"elapsed={float(elapsed):.2f}s")
        if entry["reused"]:
            parts.append("exact-match digest reuse")
        if not _is_verified_timed(res):
            failure_tail = (
                res.get("compile_log") or res.get("test_log") or res.get("benchmark_log") or ""
            ).strip().splitlines()
            if failure_tail:
                parts.append(f"log={failure_tail[-1][:90]}")
        return " · ".join(parts)

    src_digest = str(task.get("source_digest", ""))[:12]
    test_digest = str(task.get("adapted_test_digest", ""))[:12]
    digest_note = f"src={src_digest} test={test_digest}" if src_digest and test_digest else "digest unavailable"
    if case_id in hard_batch_cases:
        return f"queued in day1-hard-validation · {digest_note} · result unavailable"
    return f"awaiting GPU result · {digest_note} · result unavailable"


def main(root: Path | None = None):
    base = ROOT if root is None else Path(root)
    generated = load("runs/generated.json", base)
    probe = load("runs/probe/output/probe.json", base)
    hard_batch = load("runs/hard-validation/batch.json", base)
    hard_batch_result = load("runs/hard-validation/output/result.json", base)
    qual_batch = load("runs/validation/batch.json", base)
    qual_batch_result = load("runs/validation/output/result.json", base)
    smoke = load("runs/haiku-smoke/output/result.json", base)
    status = load("runs/day1-status.json", base)
    quota = load("runs/kaggle-quota.json", base)
    ledger = _load_gpu_ledger(base)
    reservations = _load_gpu_reservations(base)

    resolved = resolve_active_results(base)
    manifest = resolved["manifest"]
    qual_manifest = resolved["qual_manifest"]
    entries = resolved["entries"]
    qual_refs = resolved["qual_refs"]

    gpu_quota = next((q for q in quota if q.get("resource") == "GPU"), {}) if isinstance(quota, list) else {}

    probe_proof = _extract_probe_proof(probe)

    # Smoke source and result MUST correspond to the pinned Haiku run (outside the active 20).
    smoke_results = {r["case_id"]: r for r in smoke.get("results", [])}
    smoke_pass = all(
        smoke_results.get(k, {}).get("status") == v
        for k, v in {"broken": "compile_error", "incorrect": "incorrect", "generated": "correct"}.items()
    )
    smoke_gen = smoke_results.get("generated", {})
    smoke_timed = smoke_pass and _is_verified_timed(smoke_gen)

    # Qualification smoke results (GPT-4o) remain completely separate from Haiku smoke.
    qual_all_results = {r["case_id"]: r for r in qual_batch_result.get("results", [])}
    qual_gen = qual_all_results.get("generated", {})
    qual_ref_102 = qual_all_results.get("reference-102", {})
    qual_gen_meta = load("runs/validation/generated.json", base)
    qual_model_name = str(qual_gen_meta.get("model") or "GPT-4o")

    total_tasks = len(manifest.get("tasks", []))
    valid = sum(1 for e in entries if _is_verified_timed(e["result"]))
    complete = total_tasks > 0 and valid == total_tasks

    diff_stats = _difficulty_breakdown(entries)
    hard_stats = diff_stats.get("hard", {"total": 0, "development": 0, "heldout": 0, "valid": 0})
    med_stats = diff_stats.get("medium", {"total": 0, "development": 0, "heldout": 0, "valid": 0})
    reused_count = sum(1 for e in entries if e["reused"])
    new_eval_count = total_tasks - reused_count

    qual_total = len(qual_manifest.get("tasks", []))
    qual_valid = sum(1 for r in qual_refs.values() if _is_verified_timed(r))

    any_ref_failure = any(e["result"] and not _is_verified_timed(e["result"]) for e in entries)
    smoke_received_failed = bool(smoke.get("results")) and not smoke_pass

    if any_ref_failure or smoke_received_failed or probe_proof["failed"]:
        status_text = "GPU RESULTS RECEIVED · REVIEW REQUIRED"
    elif probe_proof["passed"] and smoke_pass and complete:
        status_text = "VERIFIED ROUND TRIP"
    elif smoke_pass:
        status_text = "HAIKU SMOKE VERIFIED · REFERENCE VALIDATION PENDING"
    else:
        status_text = "GPU VERIFICATION PENDING"

    hard_batch_cases = {
        str(c.get("case_id", "")): c
        for c in hard_batch.get("cases", [])
        if str(c.get("case_id", "")).startswith("reference-")
    }
    entry_by_task_id = {e["task"]["task_id"]: e for e in entries}

    # Throughput calculations strictly from verified 30+ CUDA-event sample results.
    cuda14_entry = entry_by_task_id.get("CUDA/14", {})
    cuda106_entry = entry_by_task_id.get("CUDA/106", {})
    cuda14_tp = compute_throughput_metrics("CUDA/14", cuda14_entry.get("result"))
    cuda106_tp = compute_throughput_metrics("CUDA/106", cuda106_entry.get("result"))
    qual_gpt4o_tp = compute_throughput_metrics("CUDA/102", qual_gen)
    qual_ref102_tp = compute_throughput_metrics("CUDA/102", qual_ref_102)
    haiku_102_tp = compute_throughput_metrics("CUDA/102", smoke_gen)

    def _fmt_ms(val: float | None, fallback: str = "unavailable") -> str:
        return f"{val:.6f} ms" if val is not None else fallback

    def _fmt_gflops(tp: dict) -> str:
        if not tp["verified"] or tp["effective_gflops"] is None:
            return "unavailable"
        if tp["effective_tflops"] is not None and tp["effective_tflops"] >= 0.5:
            return f"{tp['effective_gflops']:.2f} GFLOP/s ({tp['effective_tflops']:.3f} TFLOP/s)"
        return f"{tp['effective_gflops']:.2f} {tp['rate_unit']}"

    def _fmt_pct_fp32(tp: dict) -> str:
        if tp["pct_rated_single_fp32"] is None:
            return "unavailable" if not tp["verified"] else "—"
        return f"{tp['pct_rated_single_fp32']:.2f}% of 8.1 TFLOP/s"

    def _fmt_bw(tp: dict) -> str:
        if tp["logical_gb_s"] is None:
            return "unavailable" if (tp["task_id"] == "CUDA/102" and not tp["verified"]) else "—"
        return f"{tp['logical_gb_s']:.2f} GB/s"

    def throughput_row(
        label: str,
        provenance_label: str,
        state: str,
        tp: dict,
        *,
        show_fp32_pct: bool,
        show_logical_bw: bool,
    ) -> str:
        latency_str = _fmt_ms(tp["median_ms"], fallback="unavailable")
        samples_str = str(tp["samples"]) if tp["samples"] > 0 else "unavailable"
        rate_str = _fmt_gflops(tp)
        fp32_str = _fmt_pct_fp32(tp) if show_fp32_pct else "— (no HW counters)"
        bw_str = _fmt_bw(tp) if show_logical_bw else "— (compute model)"
        bytes_or_ops = tp["work_label"]
        if tp["logical_bytes_label"]:
            bytes_or_ops = f"{tp['work_label']}; {tp['logical_bytes_label']}"
        return (
            f"<tr><td>{esc(label)}</td>"
            f"<td>{esc(provenance_label)}</td>"
            f"<td><span class='state {esc(state)}'>{esc(state)}</span></td>"
            f"<td>{esc(bytes_or_ops)}</td>"
            f"<td>{esc(latency_str)}</td>"
            f"<td>{esc(samples_str)}</td>"
            f"<td>{esc(rate_str)}</td>"
            f"<td>{esc(fp32_str)}</td>"
            f"<td>{esc(bw_str)}</td></tr>"
        )

    cuda14_state = cuda14_entry.get("pending_state", "unavailable")
    cuda106_state = cuda106_entry.get("pending_state", "unavailable")
    qual_gpt4o_state = qual_gen.get("status", status.get("validation", "unavailable"))
    qual_ref102_state = qual_ref_102.get("status", status.get("validation", "unavailable"))
    haiku_102_state = smoke_gen.get("status", status.get("haiku-smoke", "unavailable"))

    throughput_rows = "".join([
        throughput_row(
            "CUDA/14 · Shared-memory matrix multiplication",
            cuda14_entry.get("provenance", "unavailable"),
            cuda14_state,
            cuda14_tp,
            show_fp32_pct=True,
            show_logical_bw=False,
        ),
        throughput_row(
            "CUDA/106 · Kronecker matrix product",
            cuda106_entry.get("provenance", "unavailable"),
            cuda106_state,
            cuda106_tp,
            show_fp32_pct=False,
            show_logical_bw=False,
        ),
        throughput_row(
            f"CUDA/102 · Background subtraction ({qual_model_name})",
            "qualification smoke (day1-validation)",
            qual_gpt4o_state,
            qual_gpt4o_tp,
            show_fp32_pct=False,
            show_logical_bw=True,
        ),
        throughput_row(
            "CUDA/102 · Background subtraction (qualification reference-102)",
            "qualification reference (day1-validation)",
            qual_ref102_state,
            qual_ref102_tp,
            show_fp32_pct=False,
            show_logical_bw=True,
        ),
        throughput_row(
            f"CUDA/102 · Background subtraction (Haiku {generated.get('model', 'claude-haiku-5-5')})",
            "haiku smoke (day1-haiku-smoke)",
            haiku_102_state,
            haiku_102_tp,
            show_fp32_pct=False,
            show_logical_bw=True,
        ),
    ])

    def smoke_row(k, title):
        r = smoke_results.get(k, {})
        state = r.get("status", status.get("haiku-smoke", "awaiting GPU result"))
        latency = r.get("median_ms")
        timing = f"{latency:.6f} ms" if latency is not None else "—"
        return (
            f"<tr><td>{esc(title)}</td>"
            f"<td><span class='state {esc(state)}'>{esc(state)}</span></td>"
            f"<td>{timing}</td><td>{len(r.get('timing_samples_ms', []))}</td></tr>"
        )

    def qual_smoke_row(k, title):
        r = qual_all_results.get(k, {})
        state = r.get("status", status.get("validation", "unavailable"))
        latency = r.get("median_ms")
        timing = f"{latency:.6f} ms" if latency is not None else "unavailable"
        return (
            f"<tr><td>{esc(title)}</td>"
            f"<td><span class='state {esc(state)}'>{esc(state)}</span></td>"
            f"<td>{esc(timing)}</td><td>{len(r.get('timing_samples_ms', []))}</td></tr>"
        )

    def ref_row(entry):
        task = entry["task"]
        r = entry["result"]
        state = entry["pending_state"]
        latency = r.get("median_ms")
        timing = f"{latency:.6f} ms" if latency is not None else "—"
        samples = len(r.get("timing_samples_ms", []))
        task_title = task.get("title") or task["family"]
        evidence = _format_evidence(entry, hard_batch_cases)
        return (
            f"<tr><td>{esc(task['task_id'])}</td>"
            f"<td>{esc(task_title)}</td>"
            f"<td>{esc(task.get('family', '—'))}</td>"
            f"<td>{esc(task.get('split', '—'))}</td>"
            f"<td>{esc(entry['difficulty'])}</td>"
            f"<td>{esc(entry['provenance'])}</td>"
            f"<td><span class='state {esc(state)}'>{esc(state)}</span></td>"
            f"<td>{timing}</td><td>{samples}</td>"
            f"<td>{esc(evidence)}</td></tr>"
        )

    ref_rows = "".join(ref_row(entry) for entry in entries)

    job_specs = [
        (
            "probe",
            "day1-probe",
            "auroriumnexus/recursor-day-1-probe",
            "Private T4 GPU probe (compile + exec + 30-sample timer)",
            probe.get("elapsed_seconds"),
            f"compile={probe_proof['compile_rc']}, exec={probe_proof['exec_rc']}, gate={probe_proof['gate_label']}",
        ),
        (
            "validation",
            "day1-validation",
            "auroriumnexus/recursor-day1-validation",
            f"Qualification archive ({qual_total} refs + 3 GPT-4o CUDA/102 controls)",
            qual_batch_result.get("elapsed_seconds"),
            f"{qual_valid}/{qual_total} qualification refs timed" if qual_batch_result else "awaiting GPU result",
        ),
        (
            "haiku-smoke",
            "day1-haiku-smoke",
            "auroriumnexus/recursor-day1-haiku-smoke",
            f"Haiku smoke ({generated.get('model', 'claude-haiku-5-5')} on CUDA/102: 3 controls)",
            smoke.get("elapsed_seconds"),
            f"smoke={'PASS' if smoke_pass else 'pending/review'} · {len(smoke.get('results', []))}/3 cases",
        ),
        (
            "hard-validation",
            "day1-hard-validation",
            "auroriumnexus/recursor-day1-hard-validation",
            f"Active v2 new/changed hard cases ({len(hard_batch_cases)} cases)",
            hard_batch_result.get("elapsed_seconds"),
            f"{sum(1 for e in entries if not e['reused'] and _is_verified_timed(e['result']))}/{new_eval_count} new cases timed",
        ),
    ]

    timeline_rows = []
    for key, batch_id, kernel_slug, scope, elapsed_val, job_evidence in job_specs:
        job_state = status.get(key, "pending")
        recorded = bool(status.get(f"{key}_recorded", False))
        res_row = reservations.get(batch_id, {})
        if res_row:
            ledger_cell = (
                f"{res_row['status']} (res={res_row['reserved_seconds']:.0f}s"
                + (f", act={res_row['actual_seconds']:.0f}s)" if res_row["actual_seconds"] is not None else ")")
            )
            stamp = res_row.get("settled_at") or res_row.get("reserved_at") or "—"
        else:
            ledger_cell = "not recorded"
            stamp = "—"
        elapsed_str = f"{float(elapsed_val):.2f}s" if elapsed_val is not None else "unavailable"
        timeline_rows.append(
            f"<tr><td>{esc(key)}</td>"
            f"<td><a href='https://www.kaggle.com/code/{esc(kernel_slug)}'>{esc(batch_id)}</a></td>"
            f"<td>{esc(scope)}</td>"
            f"<td><span class='state {esc(job_state)}'>{esc(job_state)}</span></td>"
            f"<td>{'yes' if recorded else 'no'}</td>"
            f"<td>{esc(elapsed_str)}</td>"
            f"<td>{esc(ledger_cell)}</td>"
            f"<td>{esc(stamp)}</td>"
            f"<td>{esc(job_evidence)}</td></tr>"
        )
    timeline_html = "".join(timeline_rows)

    gpu = (
        probe.get("nvidia_smi", {}).get("stdout", "").strip()
        or hard_batch_result.get("environment", {}).get("gpu_name")
        or qual_batch_result.get("environment", {}).get("gpu_name")
        or "Awaiting recorded GPU probe"
    )
    nvcc = (
        probe.get("nvcc", {}).get("stdout", "").strip()
        or hard_batch_result.get("environment", {}).get("nvcc_version")
        or qual_batch_result.get("environment", {}).get("nvcc_version")
        or "Awaiting recorded toolkit"
    )
    probe_compile = probe_proof["compile_rc"]
    probe_exec = probe_proof["exec_rc"]
    probe_median_str = (
        f"{probe_proof['timing_median_ms']:.6f} ms ({probe_proof['timing_count']} samples)"
        if probe_proof["timing_median_ms"] is not None
        else "unavailable"
    )
    probe_proof_line = (
        f"Probe compile+exec gate: {probe_proof['gate_label']} "
        f"(compile={probe_compile}, exec={probe_exec}"
        + (f", {probe_proof['gpu_line']}" if probe_proof["gpu_line"] else "")
        + (f", {probe_proof['value_line']}" if probe_proof["value_line"] else "")
        + f", probe_timing={probe_median_str})."
    )

    usage = generated.get("usage", {})
    source = generated.get("source", "Awaiting generated source")
    ledger_line = (
        f"Conservative GPU ledger: {ledger['committed_seconds']:.0f}s / 7200s committed "
        f"({ledger['settled_seconds']:.0f}s settled, {ledger['reserved_seconds']:.0f}s reserved across {ledger['count']} jobs)."
        if ledger is not None
        else "Conservative GPU ledger: SQLite store not initialized."
    )
    difficulty_summary = (
        f"{hard_stats['total']} hard ({hard_stats['valid']}/{hard_stats['total']} validated; "
        f"{hard_stats['development']} dev, {hard_stats['heldout']} held-out) · "
        f"{med_stats['total']} medium ({med_stats['valid']}/{med_stats['total']} validated; "
        f"{med_stats['development']} dev, {med_stats['heldout']} held-out)"
    )

    output = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RECURSOR Day 01</title>
<style>:root{{color-scheme:dark;--bg:#111611;--panel:#191f19;--line:#303e30;--green:#b6f56e;--muted:#a0afa0}}*{{box-sizing:border-box}}body{{background:var(--bg);color:#eef3ea;font:16px/1.55 system-ui,sans-serif;margin:0}}main{{max-width:1280px;margin:auto;padding:42px 24px}}h1{{font-size:clamp(3rem,9vw,6rem);line-height:1;letter-spacing:-.075em;margin:8px 0;color:var(--green)}}h2{{font-size:1.45rem;letter-spacing:-.03em;margin-top:0}}p,pre,li{{color:var(--muted)}}.eyebrow{{font:13px ui-monospace,monospace;letter-spacing:.12em;color:var(--green)}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}.card,section{{background:var(--panel);border:1px solid var(--line);border-radius:7px;padding:20px;margin-bottom:16px}}.card strong{{font:600 28px ui-monospace,monospace;display:block;color:var(--green)}}pre{{white-space:pre-wrap;overflow:auto;font-size:14px}}table{{border-collapse:collapse;width:100%;font:13px ui-monospace,monospace}}th,td{{border-bottom:1px solid var(--line);padding:10px 12px;text-align:left;vertical-align:top}}th{{color:var(--muted)}}.state{{color:#efbc79}}.state.correct,.state.complete,.state.PASS{{color:var(--green)}}.state.incorrect,.state.compile_error,.state.error,.state.failed,.state.FAIL{{color:#f1a092}}.scroll{{overflow-x:auto}}a{{color:var(--green)}}.note{{border-left:3px solid var(--green);padding-left:12px;margin:12px 0}}ol{{padding-left:20px;margin:8px 0}}footer{{margin-top:20px;color:var(--muted);font-size:13px}}</style></head>
<body><main><div class="eyebrow">DAY 01 / EXECUTION GROUNDED ENGINEERING</div><h1>RECURSOR</h1><p>First CUDA generation, compilation, correctness verification and benchmark calibration.</p><div class="eyebrow">{esc(status_text)}</div>
<div class="grid"><div class="card"><strong>{total_tasks}</strong>selected challenges</div><div class="card"><strong>{valid}/{total_tasks}</strong>validated references</div><div class="card"><strong>{hard_stats['total']}H / {med_stats['total']}M</strong>difficulty split</div><div class="card"><strong>{esc(probe_proof['gate_label'])}</strong>probe compile+exec</div><div class="card"><strong>{esc(usage.get("total_tokens","—"))}</strong>generation tokens</div><div class="card"><strong>{float(generated.get("elapsed_seconds",0)):.2f}s</strong>inference time</div></div>
<section><h2>Day 1 pipeline &amp; completion gate</h2><ol><li><strong>Frozen Benchmark Manifest:</strong> ComputeEval 2026.1 pinned commit {esc(manifest.get("upstream_commit","unavailable"))} ({total_tasks} active tasks: {hard_stats['total']} hard, {med_stats['total']} medium across 4 families; CUDA/102 kept smoke-only outside the 20; held-out prompts isolated from inference).</li><li><strong>Private GPU Probe (day1-probe):</strong> Confirms Tesla T4 SM 7.5 + CUDA toolkit and requires compile=0 and exec=0 before any round-trip verification passes.</li><li><strong>Qualification Archive (day1-validation):</strong> Preserved 20-task qualification baseline plus GPT-4o CUDA/102 smoke controls; exact-match tasks (source_digest + adapted_test_digest + build_command) reuse verified qualification timings.</li><li><strong>Pinned Haiku Smoke (day1-haiku-smoke):</strong> Backboard {esc(generated.get("provider","anthropic"))} / {esc(generated.get("model","claude-haiku-5-5"))} on CUDA/102 with broken and incorrect controls.</li><li><strong>Hard-Suite Validation (day1-hard-validation):</strong> Evaluates the {new_eval_count} new/changed reference cases on single-T4 workers within the 7200s Day 1 GPU budget.</li><li><strong>Completion Gate ({esc(status_text)}):</strong> Requires probe compile+exec PASS, Haiku 3-case smoke PASS, and {total_tasks}/{total_tasks} active reference tasks verified with 30+ CUDA-event samples.</li></ol></section>
<section><h2>Timeline &amp; job status</h2><p>Account GPU quota: {esc(gpu_quota.get("remaining", "unavailable"))} remaining / {esc(gpu_quota.get("total", "unavailable"))} total. Reset: {esc(gpu_quota.get("refreshAt", "unavailable"))}. Experiment allocation: 20 hours. Requested accelerator: NVIDIA T4 ×2.</p><p>{esc(ledger_line)}</p><div class="scroll"><table><tr><th>Job</th><th>Batch / Kernel</th><th>Scope</th><th>Status</th><th>Recorded</th><th>Worker Elapsed</th><th>SQLite Ledger</th><th>Timestamp</th><th>Evidence</th></tr>{timeline_html}</table></div></section>
<section><h2>Hardware compatibility &amp; probe proof</h2><pre>{esc(gpu)}</pre><pre>{esc(nvcc)}</pre><p>Probe job: {esc(status.get("probe","submitted"))} (compile={esc(probe_compile)}, exec={esc(probe_exec)}). Qualification job: {esc(status.get("validation","pending"))}. Haiku smoke: {esc(status.get("haiku-smoke","pending"))}. Hard-validation job: {esc(status.get("hard-validation","pending"))}.</p><p class="note">{esc(probe_proof_line)}</p><p>CUDA-event timing measures benchmark iterations including any original task-specific reset/copy operations.</p></section>
<section><h2>Measured throughput vs theoretical T4 ceiling</h2><p class="note">Theoretical single NVIDIA T4 rated peak: <strong>{T4_SINGLE_FP32_TFLOPS:.1f} FP32 TFLOP/s</strong> and <strong>{T4_RATED_BANDWIDTH_LABEL}</strong> memory bandwidth (<a href="{T4_SPEC_URL}">NVIDIA Tesla T4 specifications</a>). Both GPU allocations combined have a theoretical <strong>{T4_DUAL_FP32_TFLOPS:.1f} TFLOP/s</strong> across 2x T4, however the RECURSOR worker executes <strong>one GPU per candidate</strong> (single-device ceiling applies). <strong>No hardware performance counters or hardware utilization were measured</strong>; effective throughput and minimum logical bandwidth are computed strictly from verified 30+ CUDA-event sample medians, and pending/unverified runs show unavailable (no fake hardware utilization).</p><div class="scroll"><table><tr><th>Task / Run</th><th>Provenance</th><th>Result</th><th>Work / Logical Bytes Model</th><th>Median Latency</th><th>Samples</th><th>Effective Throughput</th><th>% Rated Single-Device FP32</th><th>Logical Bandwidth</th></tr>{throughput_rows}</table></div></section>
<section><h2>First kernel (Haiku smoke)</h2><p>Backboard · {esc(generated.get("provider",""))} / {esc(generated.get("model",""))} · CUDA/102 (smoke-only outside the 20) · {"PASS (timed)" if smoke_timed else "PASS" if smoke_pass else "pending or review"}</p><pre>{esc(source)}</pre><h2>Correctness controls (Haiku smoke)</h2><div class="scroll"><table><tr><th>Implementation</th><th>Result</th><th>Median</th><th>Samples</th></tr>{smoke_row("broken","Broken control")}{smoke_row("incorrect","Incorrect control")}{smoke_row("generated","Backboard-generated (Haiku)")}</table></div></section>
<section><h2>Active benchmark compatibility (12 hard / 8 medium)</h2><p>ComputeEval 2026.1 pinned commit {esc(manifest.get("upstream_commit",""))}. Difficulty breakdown: {esc(difficulty_summary)}. Provenance: {new_eval_count} new/changed cases via hard-validation, {reused_count} exact-match cases reused from qualification (source_digest + adapted_test_digest + build_command).</p><div class="scroll"><table><tr><th>Task ID</th><th>Title</th><th>Family</th><th>Split</th><th>Difficulty</th><th>Source</th><th>Result</th><th>Median</th><th>Samples</th><th>Evidence</th></tr>{ref_rows}</table></div></section>
<section><h2>Preserved qualification archive (GPT-4o &amp; original 20)</h2><p>Qualification manifest ({esc(qual_manifest.get("name", "unavailable"))}) retains {qual_total} original reference tasks ({qual_valid}/{qual_total} validated in day1-validation). Non-matching qualification results are excluded from the active benchmark table. Qualification CUDA/102 smoke ({esc(qual_model_name)}) is tracked separately from Haiku smoke below.</p><div class="scroll"><table><tr><th>Qualification Control (CUDA/102)</th><th>Result</th><th>Median</th><th>Samples</th></tr>{qual_smoke_row("broken","Broken control")}{qual_smoke_row("incorrect","Incorrect control")}{qual_smoke_row("generated",f"Qualification smoke ({qual_model_name})")}{qual_smoke_row("reference-102","Qualification reference-102")}</table></div></section>
<footer>Recorded results only. <a href="https://github.com/NVIDIA/compute-eval">NVIDIA ComputeEval</a> · <a href="{T4_SPEC_URL}">NVIDIA Tesla T4</a> · <a href="https://www.kaggle.com/code/auroriumnexus/recursor-day-1-probe">Private probe</a> · <a href="https://www.kaggle.com/code/auroriumnexus/recursor-day1-validation">Qualification validation</a> · <a href="https://www.kaggle.com/code/auroriumnexus/recursor-day1-haiku-smoke">Haiku smoke</a> · <a href="https://www.kaggle.com/code/auroriumnexus/recursor-day1-hard-validation">Hard validation</a></footer></main></body></html>"""
    out_path = base / "artifacts/day1-report.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output)
    print("Generated artifacts/day1-report.html")


if __name__ == "__main__":
    main()
