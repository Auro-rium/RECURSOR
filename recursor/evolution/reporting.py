"""Day 3 evolutionary loop summary builder and standalone dark-mode HTML report.

Stdlib-only Python 3.12 module. Produces:
- ``build_day3_summary(...)``: read-only aggregator over ``<run_dir>/gen-*``,
  live generation checkpoints, ``incumbents.json``, ``strategy_overrides.json``,
  ``SkillRegistry.export_dna(...)``, and optional Day 2 Gen-0 ``leaderboard.json``.
- ``render_day3_report(...)``: atomic writer for a self-contained, zero-CDN,
  dark-control-room HTML report matching Day 1/2 visual identity with live
  progress banner, 12x3 task-by-strategy evolution matrix, interactive SVG
  progression chart, verified incumbents leaderboard, interactive Skill DNA
  lineage graph, Unified/Side-by-Side CUDA Diff Lab, Failure -> Reflection ->
  Proposal -> Transfer trace cards, per-generation reflection/override
  accordions, and budget/telemetry panel.
- ``write_day3_report(...)``: convenience pipeline that writes
  ``<run_dir>/summary.json``, ``<run_dir>/skill-dna.json``, and ``output_path``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import difflib
import html
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any

SCHEMA_VERSION = 1
EXPECTED_CHECKPOINTS_PER_GEN = 36
DAY3_GPU_LIMIT_SECONDS = 12600.0  # 3.5h ceiling
GLOBAL_GPU_LIMIT_SECONDS = 64800.0  # 18h soft cap
_STRATEGIES: tuple[str, ...] = ("direct", "memory", "parallel")

_GEN_DIR_RE = re.compile(r"^gen-(\d+)$")
_SECRET_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
_HEADER_SECRET_RE = re.compile(
    r"(?i)(x-api-key|authorization|bearer)\s*[:=]\s*([^\s,;\"']+)"
)
_PROMPT_KEYS = frozenset(
    {"prompt", "raw_prompt", "system_prompt", "user_prompt", "messages"}
)
_NAV_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("day1-report.html", "Day 1"),
    ("day2-report.html", "Day 2"),
    ("usage-report.html", "Usage"),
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


def _redact_secrets(text: Any) -> str:
    if text is None:
        return ""
    redacted = str(text)
    for key, val in os.environ.items():
        if not val or len(val) < 6:
            continue
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_ENV_SUBSTRINGS):
            redacted = redacted.replace(val, "[REDACTED]")
    redacted = _HEADER_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", redacted)
    return redacted


def _sanitize_for_report(value: Any) -> Any:
    """Recursively strip raw prompt fields and redact secrets from strings."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in _PROMPT_KEYS:
                continue
            cleaned[str(k)] = _sanitize_for_report(v)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_for_report(item) for item in value]
    if isinstance(value, str):
        return _redact_secrets(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    _atomic_write_text(path, text)


def _as_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _as_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


def _as_str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    s = _redact_secrets(value).strip()
    return s if s else None


def _geomean(values: list[float]) -> float | None:
    positives = [v for v in values if math.isfinite(v) and v > 0.0]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def _resolve_root(run_dir: Path, root: Path | None) -> Path:
    if root is not None:
        return Path(root)
    if run_dir.parent.name == "runs":
        return run_dir.parent.parent
    return Path.cwd()


def _load_day2_leaderboard(
    root: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, str]]:
    """Read Day 2 Gen-0 baseline summary, raw task map, and best CUDA sources read-only."""
    leaderboard_path = root / "runs" / "day2" / "leaderboard.json"
    data = _read_json(leaderboard_path)
    if not isinstance(data, dict):
        return None, {}, {}

    best = data.get("best_vs_reference")
    best = best if isinstance(best, dict) else {}
    summary = data.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    rates = data.get("rates")
    rates = rates if isinstance(rates, dict) else {}
    overall = rates.get("overall")
    overall = overall if isinstance(overall, dict) else {}
    inference = data.get("inference")
    inference = inference if isinstance(inference, dict) else {}
    gpu_ledger = data.get("gpu_ledger")
    gpu_ledger = gpu_ledger if isinstance(gpu_ledger, dict) else {}

    baseline = {
        "run_id": _as_str_or_none(data.get("run_id")) or "day2-baseline",
        "generated_at": _as_str_or_none(data.get("generated_at")),
        "status": _as_str_or_none(data.get("status")),
        "total_tasks": _as_int_or_none(
            best.get("total_tasks", summary.get("total_tasks"))
        ),
        "solved_tasks": _as_int_or_none(best.get("solved_tasks")),
        "task_solve_rate": _as_float_or_none(best.get("task_solve_rate")),
        "comparable_tasks": _as_int_or_none(best.get("comparable_tasks")),
        "tasks_beating_reference": _as_int_or_none(
            best.get("tasks_beating_reference", overall.get("beats_reference"))
        ),
        "beat_reference_rate": _as_float_or_none(best.get("beat_reference_rate")),
        "geomean_best_speedup": _as_float_or_none(best.get("geomean_best_speedup")),
        "overall_geomean_speedup": _as_float_or_none(
            overall.get("geomean_speedup_vs_ref")
        ),
        "compiled_candidates": _as_int_or_none(
            summary.get("compiled_candidates", overall.get("compiled"))
        ),
        "valid_candidates": _as_int_or_none(
            summary.get("valid_candidates", overall.get("valid_correct"))
        ),
        "total_candidates": _as_int_or_none(
            summary.get("expected_slots", overall.get("expected_slots"))
        ),
        "total_tokens": _as_int_or_none(inference.get("total_tokens")),
        "cost_usd": _as_float_or_none(inference.get("recorded_cost_usd")),
        "gpu_settled_seconds": _as_float_or_none(
            gpu_ledger.get("day2_settled_seconds")
        ),
        "source_path": str(leaderboard_path),
    }

    audit = data.get("workload_audit")
    audit_cands = (
        audit.get("candidates")
        if isinstance(audit, dict) and isinstance(audit.get("candidates"), dict)
        else {}
    )

    gen0_tasks: dict[str, dict[str, Any]] = {}
    gen0_sources: dict[str, str] = {}
    for task in data.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        tid = _as_str_or_none(task.get("task_id"))
        if not tid:
            continue
        ref = task.get("reference") if isinstance(task.get("reference"), dict) else {}
        ref_timing = ref.get("timing") if isinstance(ref.get("timing"), dict) else {}
        best_cand = (
            task.get("best_candidate")
            if isinstance(task.get("best_candidate"), dict)
            else {}
        )
        best_timing = (
            best_cand.get("timing")
            if isinstance(best_cand.get("timing"), dict)
            else {}
        )
        strats_out: dict[str, dict[str, Any]] = {}
        raw_strats = task.get("strategies") if isinstance(task.get("strategies"), dict) else {}
        for strat in _STRATEGIES:
            c = raw_strats.get(strat)
            if not isinstance(c, dict):
                continue
            cid = _as_str_or_none(c.get("case_id"))
            ctiming = c.get("timing") if isinstance(c.get("timing"), dict) else {}
            audit_entry = audit_cands.get(cid) if cid else None
            audit_status = (
                _as_str_or_none(audit_entry.get("status"))
                if isinstance(audit_entry, dict)
                else _as_str_or_none(c.get("audit_status"))
            )
            strats_out[strat] = {
                "case_id": cid,
                "status": _as_str_or_none(
                    c.get("final_status") or c.get("gpu_status") or c.get("attempt_status")
                )
                or "missing",
                "gpu_status": _as_str_or_none(c.get("gpu_status")),
                "final_status": _as_str_or_none(c.get("final_status")),
                "audit_status": audit_status,
                "valid": bool(c.get("valid")) if "valid" in c else None,
                "median_ms": _as_float_or_none(ctiming.get("median_ms")),
                "iqr_ms": _as_float_or_none(ctiming.get("iqr_ms")),
                "speedup_vs_ref": _as_float_or_none(c.get("speedup_vs_ref")),
                "beats_reference": bool(c.get("beats_reference"))
                if "beats_reference" in c
                else None,
                "failure_reason": _as_str_or_none(c.get("failure_reason")),
            }

        best_strat_name = _as_str_or_none(best_cand.get("strategy"))
        if best_strat_name and isinstance(raw_strats.get(best_strat_name), dict):
            raw_best_src = raw_strats[best_strat_name].get("source")
            if isinstance(raw_best_src, str) and raw_best_src.strip():
                gen0_sources[tid] = _redact_secrets(raw_best_src)

        gen0_tasks[tid] = {
            "task_id": tid,
            "title": _as_str_or_none(task.get("title")) or tid,
            "family": _as_str_or_none(task.get("family")) or "unknown",
            "difficulty": _as_str_or_none(task.get("difficulty")) or "unknown",
            "ref_median_ms": _as_float_or_none(ref_timing.get("median_ms")),
            "ref_iqr_ms": _as_float_or_none(ref_timing.get("iqr_ms")),
            "valid_count": _as_int_or_none(task.get("valid_count")),
            "best_ms": _as_float_or_none(best_timing.get("median_ms")),
            "best_strategy": best_strat_name,
            "best_case_id": _as_str_or_none(best_cand.get("case_id")),
            "speedup_vs_ref": _as_float_or_none(best_cand.get("speedup_vs_ref")),
            "beats_reference": bool(best_cand.get("beats_reference"))
            if "beats_reference" in best_cand
            else None,
            "strategies": strats_out,
        }

    return baseline, gen0_tasks, gen0_sources


def _discover_generation_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    if not run_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in run_dir.iterdir():
        if not entry.is_dir():
            continue
        match = _GEN_DIR_RE.match(entry.name)
        if match:
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def _extract_string_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        s = _redact_secrets(raw).strip()
        return [s] if s else []
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for item in raw:
        if isinstance(item, str):
            s = _redact_secrets(item).strip()
            if s:
                result.append(s)
        elif isinstance(item, dict):
            text = (
                item.get("summary")
                or item.get("text")
                or item.get("hypothesis")
                or item.get("observation")
                or item.get("description")
                or item.get("message")
            )
            if text is not None:
                s = _redact_secrets(text).strip()
                if s:
                    result.append(s)
    return result


def _extract_skill_id_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            s = _redact_secrets(item).strip()
            if s and s not in out:
                out.append(s)
        elif isinstance(item, dict):
            sid = (
                item.get("skill_id")
                or item.get("proposal_id")
                or item.get("id")
                or item.get("name")
            )
            if sid is not None:
                s = _redact_secrets(sid).strip()
                if s and s not in out:
                    out.append(s)
    return out


def _parse_skill_frontmatter(path: Path) -> dict[str, Any] | None:
    """Parse JSON frontmatter block from a skill markdown file read-only."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if not text.startswith("---"):
        return None
    parts = text.split("---", 2)
    if len(parts) < 3:
        return None
    header = parts[1].strip()
    if not header.startswith("{"):
        return None
    try:
        data = json.loads(header)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _load_skill_metadata_map(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Map skill_id -> frontmatter dict from ``<run_dir>/skills/*.md``."""
    skills_dir = run_dir / "skills"
    if not skills_dir.is_dir():
        return {}
    meta_map: dict[str, dict[str, Any]] = {}
    for md_path in sorted(skills_dir.glob("*.md")):
        meta = _parse_skill_frontmatter(md_path)
        if not isinstance(meta, dict):
            continue
        sid = _as_str_or_none(meta.get("skill_id")) or md_path.stem
        meta_map[sid] = meta
    return meta_map


def _build_unified_diff(
    before_source: str,
    after_source: str,
    from_label: str,
    to_label: str,
) -> str:
    before_lines = before_source.splitlines(keepends=True)
    after_lines = after_source.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_label,
            tofile=to_label,
        )
    )


def _normalize_attempts(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("attempts", "candidates", "results", "items"):
            val = raw.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
    return []


def _load_live_checkpoints(gen_dir: Path) -> list[dict[str, Any]]:
    """Read live per-candidate generation checkpoints from ``gen-*/generation/*.json``."""
    ckpt_dir = gen_dir / "generation"
    if not ckpt_dir.is_dir():
        return []
    ckpts: list[dict[str, Any]] = []
    for path in sorted(ckpt_dir.glob("*.json")):
        data = _read_json(path)
        if not isinstance(data, dict):
            continue
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        ckpts.append(
            {
                "case_id": _as_str_or_none(data.get("case_id")) or path.stem,
                "task_id": _as_str_or_none(data.get("task_id")),
                "strategy": _as_str_or_none(data.get("strategy")),
                "generation": _as_int_or_none(data.get("generation")),
                "status": (_as_str_or_none(data.get("status")) or "pending").lower(),
                "model": _as_str_or_none(data.get("model")),
                "provider": _as_str_or_none(data.get("provider")),
                "elapsed_seconds": _as_float_or_none(data.get("elapsed_seconds")),
                "input_tokens": _as_int_or_none(usage.get("input_tokens")),
                "output_tokens": _as_int_or_none(usage.get("output_tokens")),
                "total_tokens": _as_int_or_none(usage.get("total_tokens")),
                "cached_input_tokens": _as_int_or_none(usage.get("cached_input_tokens")),
                "cache_write_input_tokens": _as_int_or_none(
                    usage.get("cache_write_input_tokens")
                ),
                "cost_usd": _as_float_or_none(usage.get("cost_usd")),
                "skill_ids": _extract_skill_id_list(data.get("skill_ids")),
                "source_sha256": _as_str_or_none(data.get("source_sha256")),
                "error_type": _as_str_or_none(data.get("error_type")),
                "error": _as_str_or_none(data.get("error")),
            }
        )
    return ckpts


def _parse_generation(
    gen_num: int,
    gen_dir: Path,
    skill_meta_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    skill_meta_map = skill_meta_map or {}
    snapshot = _read_json(gen_dir / "snapshot.json")
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    snap_metrics = snapshot.get("metrics") if isinstance(snapshot.get("metrics"), dict) else {}
    attempts_raw = _read_json(gen_dir / "attempts.json")
    attempts = _normalize_attempts(attempts_raw)
    reflection = _read_json(gen_dir / "reflection.json")
    reflection = reflection if isinstance(reflection, dict) else {}
    gen_summary = _read_json(gen_dir / "summary.json")
    gen_summary = gen_summary if isinstance(gen_summary, dict) else {}
    validation_raw = _read_json(gen_dir / "validation.json")
    validation_dict: dict[str, Any] = validation_raw if isinstance(validation_raw, dict) else {}
    validation_list: list[Any] = validation_raw if isinstance(validation_raw, list) else []
    task_summaries_raw = _read_json(gen_dir / "task_summaries.json")
    task_summaries: list[dict[str, Any]] = []
    if isinstance(task_summaries_raw, list):
        task_summaries = [item for item in task_summaries_raw if isinstance(item, dict)]
    elif isinstance(task_summaries_raw, dict):
        for key in ("tasks", "task_summaries", "items"):
            val = task_summaries_raw.get(key)
            if isinstance(val, list):
                task_summaries = [item for item in val if isinstance(item, dict)]
                break

    checkpoints = _load_live_checkpoints(gen_dir)

    total_candidates: int | None = _as_int_or_none(
        gen_summary.get("total_candidates", gen_summary.get("attempts"))
    )
    compiled: int | None = _as_int_or_none(
        gen_summary.get("compiled", gen_summary.get("compiled_candidates"))
    )
    valid: int | None = _as_int_or_none(
        gen_summary.get("valid", gen_summary.get("valid_candidates"))
    )
    solved_tasks: int | None = _as_int_or_none(
        gen_summary.get("solved_tasks", snap_metrics.get("solved_tasks"))
    )
    beats_ref: int | None = _as_int_or_none(
        gen_summary.get("beats_ref", gen_summary.get("tasks_beating_reference"))
    )
    geomean_speedup: float | None = _as_float_or_none(
        gen_summary.get("geomean_speedup", gen_summary.get("geomean_best_speedup"))
    )
    incumbent_improved_count = _as_int_or_none(snap_metrics.get("incumbent_improved_count"))
    incumbent_retained_count = _as_int_or_none(snap_metrics.get("incumbent_retained_count"))
    audit_disqualified_count = _as_int_or_none(snap_metrics.get("audit_disqualified_count"))
    max_speedup = _as_float_or_none(snap_metrics.get("max_speedup"))
    mean_speedup = _as_float_or_none(snap_metrics.get("mean_speedup"))
    total_tasks_metric = _as_int_or_none(snap_metrics.get("total_tasks"))

    # Derive metrics from task_summaries.json when summary.json lacks them
    if task_summaries:
        ts_solved = sum(1 for t in task_summaries if t.get("solved") is True)
        ts_speedups = [
            _as_float_or_none(t.get("speedup_vs_ref"))
            for t in task_summaries
            if t.get("solved") is True
        ]
        ts_speedups = [s for s in ts_speedups if s is not None and s > 0]
        if solved_tasks is None:
            solved_tasks = ts_solved
        if beats_ref is None and ts_speedups:
            beats_ref = sum(1 for s in ts_speedups if s > 1.0)
        if geomean_speedup is None and ts_speedups:
            geomean_speedup = _geomean(ts_speedups)
        all_cands = [
            c
            for t in task_summaries
            for c in (t.get("candidates") or [])
            if isinstance(c, dict)
        ]
        if all_cands:
            if total_candidates is None:
                total_candidates = len(all_cands)
            if compiled is None and any("status" in c for c in all_cands):
                compiled = sum(
                    1
                    for c in all_cands
                    if str(c.get("status", "")).lower()
                    not in {"compile_error", "inference_error", "pending", "missing"}
                )
            if valid is None:
                valid = sum(
                    1
                    for c in all_cands
                    if str(c.get("status", "")).lower() == "correct"
                    and str(c.get("audit_status", "")).lower() != "incorrect"
                )

    if attempts:
        if total_candidates is None:
            total_candidates = len(attempts)
        if compiled is None and any("compiled" in a for a in attempts):
            compiled = sum(1 for a in attempts if a.get("compiled") is True)
        if valid is None and any(
            ("valid" in a or "correct" in a or "is_correct" in a) for a in attempts
        ):
            valid = sum(
                1
                for a in attempts
                if (
                    a.get("valid") is True
                    or a.get("correct") is True
                    or a.get("is_correct") is True
                )
            )
        solved_set = {
            str(a.get("task_id"))
            for a in attempts
            if a.get("task_id")
            and (
                a.get("valid") is True
                or a.get("correct") is True
                or a.get("is_correct") is True
            )
        }
        if solved_tasks is None and any(
            ("valid" in a or "correct" in a or "is_correct" in a) for a in attempts
        ):
            solved_tasks = len(solved_set)

        speedup_by_task: dict[str, float] = {}
        for a in attempts:
            sp = _as_float_or_none(a.get("speedup_vs_ref", a.get("speedup")))
            is_valid = (
                a.get("valid") is True
                or a.get("correct") is True
                or a.get("is_correct") is True
            )
            tid = a.get("task_id")
            if is_valid and sp is not None and sp > 0 and tid:
                prev = speedup_by_task.get(str(tid))
                if prev is None or sp > prev:
                    speedup_by_task[str(tid)] = sp
        if beats_ref is None and speedup_by_task:
            beats_ref = sum(1 for sp in speedup_by_task.values() if sp > 1.0)
        if geomean_speedup is None and speedup_by_task:
            geomean_speedup = _geomean(list(speedup_by_task.values()))

    proposed_skills: list[str] = []
    for candidate_list in (
        gen_summary.get("proposed_skills"),
        reflection.get("proposed_skills"),
        reflection.get("proposals"),
        snapshot.get("proposed_skill_ids"),
        validation_dict.get("proposed_skills"),
    ):
        for sid in _extract_skill_id_list(candidate_list):
            if sid not in proposed_skills:
                proposed_skills.append(sid)

    validated_skills: list[str] = []
    for candidate_list in (
        gen_summary.get("validated_skills"),
        snapshot.get("validated_skill_ids"),
        validation_dict.get("validated_skills"),
        validation_dict.get("promoted"),
    ):
        for sid in _extract_skill_id_list(candidate_list):
            if sid not in validated_skills:
                validated_skills.append(sid)

    rejected_skills: list[str] = []
    for candidate_list in (
        gen_summary.get("rejected_skills"),
        snapshot.get("rejected_skill_ids"),
        validation_dict.get("rejected_skills"),
        validation_dict.get("rejected"),
    ):
        for sid in _extract_skill_id_list(candidate_list):
            if sid not in rejected_skills:
                rejected_skills.append(sid)

    val_entries: list[Any] = validation_list or (
        validation_dict.get("results")
        or validation_dict.get("decisions")
        or validation_dict.get("validations")
        or validation_dict.get("transfers")
        or []
    )
    if isinstance(val_entries, list):
        for entry in val_entries:
            if not isinstance(entry, dict):
                continue
            sid = _as_str_or_none(entry.get("skill_id") or entry.get("id"))
            decision = (
                _as_str_or_none(entry.get("decision") or entry.get("status")) or ""
            ).lower()
            if not sid:
                continue
            if decision in {"validated", "promoted", "accepted", "pass", "passed"}:
                if sid not in validated_skills:
                    validated_skills.append(sid)
            elif decision in {"rejected", "failed", "disqualified", "rolled_back"}:
                if sid not in rejected_skills:
                    rejected_skills.append(sid)
            if sid not in proposed_skills and decision in {
                "proposed",
                "experimental",
                "validated",
                "promoted",
                "rejected",
            }:
                proposed_skills.append(sid)

    observations = _extract_string_list(
        reflection.get("observations") or gen_summary.get("observations")
    )
    hypotheses = _extract_string_list(
        reflection.get("hypotheses") or gen_summary.get("hypotheses")
    )

    cost_usd = _as_float_or_none(
        gen_summary.get("cost_usd")
        if "cost_usd" in gen_summary
        else gen_summary.get("recorded_cost_usd")
    )
    if cost_usd is None and attempts:
        costs = [
            _as_float_or_none(a.get("cost_usd"))
            for a in attempts
            if _as_float_or_none(a.get("cost_usd")) is not None
        ]
        if costs:
            cost_usd = sum(c for c in costs if c is not None)

    ckpt_generated = sum(1 for c in checkpoints if c.get("status") == "generated")
    ckpt_errors = sum(
        1 for c in checkpoints if c.get("status") not in {"generated", "pending"}
    )
    ckpt_tokens = sum(
        c["total_tokens"] for c in checkpoints if c.get("total_tokens") is not None
    )
    ckpt_has_tokens = any(c.get("total_tokens") is not None for c in checkpoints)
    ckpt_cost = sum(
        c["cost_usd"] for c in checkpoints if c.get("cost_usd") is not None
    )
    ckpt_has_cost = any(c.get("cost_usd") is not None for c in checkpoints)

    status = _as_str_or_none(gen_summary.get("status") or validation_dict.get("status"))
    if status is None:
        if gen_summary or validation_dict or validation_list or snapshot:
            status = "completed"
        elif attempts or reflection or checkpoints or task_summaries:
            status = "in_progress"
        else:
            status = "pending"

    gen_record = {
        "generation": gen_num,
        "status": status,
        "snapshot_sha256": _as_str_or_none(
            snapshot.get("snapshot_sha256") or snapshot.get("sha256")
        ),
        "parent_snapshot_sha256": _as_str_or_none(
            snapshot.get("parent_snapshot_sha256") or snapshot.get("parent_sha256")
        ),
        "compiled": compiled,
        "valid": valid,
        "total_candidates": total_candidates,
        "solved_tasks": solved_tasks,
        "total_tasks": total_tasks_metric,
        "beats_ref": beats_ref,
        "geomean_speedup": geomean_speedup,
        "mean_speedup": mean_speedup,
        "max_speedup": max_speedup,
        "incumbent_improved_count": incumbent_improved_count,
        "incumbent_retained_count": incumbent_retained_count,
        "audit_disqualified_count": audit_disqualified_count,
        "proposed_skills": proposed_skills,
        "validated_skills": validated_skills,
        "rejected_skills": rejected_skills,
        "observations": observations,
        "hypotheses": hypotheses,
        "cost_usd": cost_usd,
        "generated_checkpoints": ckpt_generated,
        "error_checkpoints": ckpt_errors,
        "checkpoint_tokens": ckpt_tokens if ckpt_has_tokens else None,
        "checkpoint_cost_usd": ckpt_cost if ckpt_has_cost else None,
        "has_snapshot": bool(snapshot),
        "_run_id": _as_str_or_none(snapshot.get("run_id")),
        "_gpu_seconds": _as_float_or_none(
            gen_summary.get("gpu_seconds", gen_summary.get("gpu_settled_seconds"))
        ),
        "_total_tokens": _as_int_or_none(gen_summary.get("total_tokens")),
    }

    # Index reflection proposals by proposal_id for trace enrichment
    proposal_by_id: dict[str, dict[str, Any]] = {}
    for prop in reflection.get("proposals") or []:
        if isinstance(prop, dict):
            pid = _as_str_or_none(prop.get("proposal_id") or prop.get("skill_id") or prop.get("id"))
            if pid:
                proposal_by_id[pid] = prop

    traces: list[dict[str, Any]] = []
    raw_traces = (
        validation_dict.get("traces")
        or gen_summary.get("traces")
        or (val_entries if isinstance(val_entries, list) else [])
    )
    if isinstance(raw_traces, list):
        for entry in raw_traces:
            if not isinstance(entry, dict):
                continue
            nested_val = entry.get("validation") if isinstance(entry.get("validation"), dict) else {}
            sid = _as_str_or_none(entry.get("skill_id") or entry.get("id"))
            meta = skill_meta_map.get(sid, {}) if sid else {}
            prop = proposal_by_id.get(sid, {}) if sid else {}

            origin_task = _as_str_or_none(
                entry.get("origin_task")
                or entry.get("source_task")
                or entry.get("origin_task_id")
                or nested_val.get("origin_task_id")
                or meta.get("origin_task_id")
                or prop.get("origin_task_id")
            )
            transfer_task = _as_str_or_none(
                entry.get("transfer_task")
                or entry.get("target_task")
                or entry.get("target_task_id")
                or entry.get("task_id")
                or nested_val.get("target_task_id")
                or meta.get("target_transfer_task_id")
                or prop.get("target_transfer_task_id")
            )

            matching_obs = [
                o
                for o in observations
                if (origin_task and origin_task in o)
                or (transfer_task and transfer_task in o)
            ]

            meta_hyps = _extract_string_list(meta.get("hypotheses") or prop.get("hypotheses"))
            hypothesis_text = _as_str_or_none(
                entry.get("hypothesis") or entry.get("reflection")
            )
            if not hypothesis_text and meta_hyps:
                hypothesis_text = " | ".join(meta_hyps)

            meta_evidence_raw = meta.get("evidence")
            meta_claims = (
                _extract_string_list(meta_evidence_raw.get("claims"))
                if isinstance(meta_evidence_raw, dict)
                else _extract_string_list(meta_evidence_raw)
            )
            if not meta_claims:
                meta_claims = _extract_string_list(prop.get("evidence_claims"))
            evidence_text = _as_str_or_none(
                entry.get("evidence") or entry.get("verified_evidence")
            )
            if not evidence_text and meta_claims:
                evidence_text = "; ".join(meta_claims)

            origin_failure = _as_str_or_none(
                entry.get("origin_failure")
                or entry.get("failure")
                or entry.get("failure_reason")
                or entry.get("error_class")
            )
            if not origin_failure and matching_obs:
                origin_failure = " | ".join(matching_obs[:2])
            if not origin_failure:
                fc = _extract_string_list(
                    meta.get("failure_conditions") or prop.get("failure_conditions")
                )
                if fc:
                    origin_failure = "; ".join(fc[:2])

            reason = _as_str_or_none(
                entry.get("reason")
                or entry.get("verdict_reason")
                or nested_val.get("reason")
            )
            tags = _extract_string_list(meta.get("tags") or prop.get("tags"))

            traces.append(
                {
                    "generation": gen_num,
                    "skill_id": sid,
                    "skill_name": _as_str_or_none(
                        entry.get("skill_name")
                        or entry.get("name")
                        or entry.get("title")
                        or meta.get("title")
                        or prop.get("title")
                    ),
                    "family": _as_str_or_none(meta.get("family") or prop.get("family")),
                    "tags": tags,
                    "origin_task": origin_task,
                    "origin_case_id": _as_str_or_none(
                        meta.get("origin_case_id") or prop.get("origin_case_id")
                    ),
                    "origin_failure": origin_failure,
                    "hypothesis": hypothesis_text,
                    "evidence": evidence_text,
                    "transfer_task": transfer_task,
                    "transfer_case_id": _as_str_or_none(
                        nested_val.get("transfer_case_id")
                        or entry.get("transfer_case_id")
                    ),
                    "decision": _as_str_or_none(
                        entry.get("decision")
                        or entry.get("status")
                        or nested_val.get("status")
                    )
                    or "unknown",
                    "reason": reason,
                    "speedup": _as_float_or_none(
                        entry.get(
                            "speedup",
                            entry.get("speedup_vs_ref", nested_val.get("speedup_ratio")),
                        )
                    ),
                    "gain_pct": _as_float_or_none(
                        entry.get(
                            "gain_pct",
                            entry.get("speedup_delta_pct", nested_val.get("gain_pct")),
                        )
                    ),
                    "noise_pct": _as_float_or_none(
                        entry.get(
                            "noise_pct",
                            entry.get("timing_noise_pct", nested_val.get("noise_pct")),
                        )
                    ),
                    "required_gain_pct": _as_float_or_none(
                        nested_val.get("required_gain_pct")
                    ),
                    "baseline_ms": _as_float_or_none(
                        entry.get("baseline_ms", nested_val.get("baseline_best_ms"))
                    ),
                    "candidate_ms": _as_float_or_none(
                        entry.get("candidate_ms", nested_val.get("candidate_best_ms"))
                    ),
                    "baseline_correct_count": _as_int_or_none(
                        nested_val.get("baseline_correct_count")
                    ),
                    "candidate_correct_count": _as_int_or_none(
                        nested_val.get("candidate_correct_count")
                    ),
                    "regression_count": _as_int_or_none(
                        nested_val.get("regression_count")
                    ),
                    "resolved_failure": (
                        bool(nested_val.get("resolved_failure"))
                        if "resolved_failure" in nested_val
                        else None
                    ),
                    "audit_status": _as_str_or_none(nested_val.get("audit_status")),
                }
            )

    return gen_record, traces, checkpoints, task_summaries


def _build_tasks_matrix(
    gen0_tasks: dict[str, dict[str, Any]],
    per_gen_ckpts: dict[int, list[dict[str, Any]]],
    per_gen_summaries: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    ordered_ids: list[str] = list(gen0_tasks.keys())
    seen = set(ordered_ids)
    for ckpts in per_gen_ckpts.values():
        for c in ckpts:
            tid = c.get("task_id")
            if tid and tid not in seen:
                ordered_ids.append(tid)
                seen.add(tid)
    for summaries in per_gen_summaries.values():
        for s in summaries:
            tid = _as_str_or_none(s.get("task_id"))
            if tid and tid not in seen:
                ordered_ids.append(tid)
                seen.add(tid)

    all_gens = sorted(set(per_gen_ckpts.keys()) | set(per_gen_summaries.keys()))
    latest_gen = max(all_gens) if all_gens else None

    rows: list[dict[str, Any]] = []
    for tid in ordered_ids:
        g0 = gen0_tasks.get(tid) or {
            "task_id": tid,
            "title": tid,
            "family": "unknown",
            "difficulty": "unknown",
            "ref_median_ms": None,
            "ref_iqr_ms": None,
            "valid_count": None,
            "best_ms": None,
            "best_strategy": None,
            "best_case_id": None,
            "speedup_vs_ref": None,
            "beats_reference": None,
            "strategies": {},
        }
        ref_ms = g0.get("ref_median_ms")
        day3_by_gen: dict[str, dict[str, Any]] = {}

        for gen_num in all_gens:
            strat_cells: dict[str, dict[str, Any]] = {}
            for c in per_gen_ckpts.get(gen_num, []):
                if c.get("task_id") != tid:
                    continue
                strat = (c.get("strategy") or "").lower()
                if not strat:
                    continue
                strat_cells[strat] = {
                    "case_id": c.get("case_id"),
                    "status": c.get("status") or "pending",
                    "source": "checkpoint",
                    "median_ms": None,
                    "speedup_vs_ref": None,
                    "audit_status": None,
                    "total_tokens": c.get("total_tokens"),
                    "input_tokens": c.get("input_tokens"),
                    "output_tokens": c.get("output_tokens"),
                    "cost_usd": c.get("cost_usd"),
                    "elapsed_seconds": c.get("elapsed_seconds"),
                    "skill_ids": c.get("skill_ids") or [],
                    "error_type": c.get("error_type"),
                    "error": c.get("error"),
                }

            for ts in per_gen_summaries.get(gen_num, []):
                if _as_str_or_none(ts.get("task_id")) != tid:
                    continue
                for cand in ts.get("candidates") or []:
                    if not isinstance(cand, dict):
                        continue
                    strat = (_as_str_or_none(cand.get("strategy")) or "").lower()
                    if not strat:
                        continue
                    existing = strat_cells.get(strat, {})
                    med = _as_float_or_none(cand.get("median_ms"))
                    sp = _as_float_or_none(cand.get("speedup_vs_ref"))
                    if sp is None and med is not None and med > 0 and ref_ms and ref_ms > 0:
                        sp = ref_ms / med
                    strat_cells[strat] = {
                        **existing,
                        "case_id": _as_str_or_none(cand.get("case_id"))
                        or existing.get("case_id"),
                        "status": _as_str_or_none(cand.get("status"))
                        or existing.get("status")
                        or "pending",
                        "source": "evaluated",
                        "median_ms": med,
                        "speedup_vs_ref": sp,
                        "audit_status": _as_str_or_none(cand.get("audit_status")),
                    }

            day3_by_gen[str(gen_num)] = {"strategies": strat_cells}

        latest_strats = (
            day3_by_gen.get(str(latest_gen), {}).get("strategies", {})
            if latest_gen is not None
            else {}
        )
        rows.append(
            {
                "task_id": tid,
                "title": g0.get("title") or tid,
                "family": g0.get("family") or "unknown",
                "difficulty": g0.get("difficulty") or "unknown",
                "ref_median_ms": ref_ms,
                "ref_iqr_ms": g0.get("ref_iqr_ms"),
                "gen0": {
                    "best_ms": g0.get("best_ms"),
                    "best_strategy": g0.get("best_strategy"),
                    "best_case_id": g0.get("best_case_id"),
                    "speedup_vs_ref": g0.get("speedup_vs_ref"),
                    "beats_reference": g0.get("beats_reference"),
                    "valid_count": g0.get("valid_count"),
                    "strategies": g0.get("strategies") or {},
                },
                "latest_gen": latest_gen,
                "day3_latest": latest_strats,
                "day3_by_gen": day3_by_gen,
            }
        )
    return rows


def _load_incumbents_enriched(
    run_dir: Path, gen0_tasks: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    raw = _read_json(run_dir / "incumbents.json")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for task_id, entry in sorted(raw.items()):
        if not isinstance(entry, dict):
            continue
        tid = _as_str_or_none(entry.get("task_id")) or str(task_id)
        med = _as_float_or_none(entry.get("median_ms"))
        gen = _as_int_or_none(entry.get("generation"))
        g0 = gen0_tasks.get(tid) or {}
        g0_ms = _as_float_or_none(g0.get("best_ms"))
        ref_ms = _as_float_or_none(g0.get("ref_median_ms"))
        delta_vs_gen0_pct: float | None = None
        if med is not None and g0_ms is not None and g0_ms > 0:
            delta_vs_gen0_pct = ((med - g0_ms) / g0_ms) * 100.0
        speedup_vs_ref: float | None = None
        if med is not None and med > 0 and ref_ms is not None and ref_ms > 0:
            speedup_vs_ref = ref_ms / med
        out[tid] = {
            "task_id": tid,
            "title": g0.get("title") or tid,
            "family": g0.get("family") or "unknown",
            "case_id": _as_str_or_none(entry.get("case_id")),
            "strategy": _as_str_or_none(entry.get("strategy")),
            "generation": gen,
            "median_ms": med,
            "gen0_median_ms": g0_ms,
            "ref_median_ms": ref_ms,
            "speedup_vs_ref": speedup_vs_ref,
            "delta_pct_vs_gen0": delta_vs_gen0_pct,
            "is_evolved_win": bool(
                gen is not None
                and gen > 0
                and delta_vs_gen0_pct is not None
                and delta_vs_gen0_pct < 0.0
            ),
            "source_sha256": _as_str_or_none(entry.get("source_sha256")),
        }
    return out


def _load_strategy_overrides(run_dir: Path) -> Any:
    raw = _read_json(run_dir / "strategy_overrides.json")
    if raw is None:
        return None
    return _sanitize_for_report(raw)


def _normalize_dna(raw_dna: Any) -> dict[str, Any]:
    if not isinstance(raw_dna, dict):
        return {"counts": {}, "nodes": [], "edges": [], "diffs": {}}
    counts = raw_dna.get("counts")
    counts = _sanitize_for_report(counts) if isinstance(counts, dict) else {}
    nodes = raw_dna.get("nodes")
    nodes = _sanitize_for_report(nodes) if isinstance(nodes, list) else []
    edges = raw_dna.get("edges")
    edges = _sanitize_for_report(edges) if isinstance(edges, list) else []
    diffs = raw_dna.get("diffs")
    if isinstance(diffs, dict):
        diffs = {str(k): _redact_secrets(v) for k, v in diffs.items() if v is not None}
    elif isinstance(diffs, list):
        mapped: dict[str, str] = {}
        for item in diffs:
            if isinstance(item, dict):
                sid = item.get("skill_id") or item.get("id")
                diff_text = item.get("diff") or item.get("unified_diff")
                if sid is not None and diff_text is not None:
                    mapped[str(sid)] = _redact_secrets(diff_text)
        diffs = mapped
    else:
        diffs = {}

    if not counts and nodes:
        tally: dict[str, int] = {}
        for node in nodes:
            if isinstance(node, dict):
                st = str(node.get("status") or "unknown").lower()
                tally[st] = tally.get(st, 0) + 1
        counts = tally

    return {
        "counts": counts,
        "nodes": nodes,
        "edges": edges,
        "diffs": diffs,
    }


def _load_candidate_sources(
    run_dir: Path,
    skill_meta_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Load redacted candidate CUDA sources keyed by both case_id and skill_id."""
    sources: dict[str, str] = {}

    raw_sources = _read_json(run_dir / "candidate_sources.json")
    if isinstance(raw_sources, dict):
        for key, value in raw_sources.items():
            key_str = str(key).strip()
            if not key_str or key_str.lower() in _PROMPT_KEYS:
                continue
            if isinstance(value, str) and value.strip():
                sources[key_str] = _redact_secrets(value)

    attempt_paths = sorted(run_dir.glob("gen-*/attempts.json")) + sorted(
        run_dir.glob("gen-*/validation/*/attempts.json")
    )
    for attempts_path in attempt_paths:
        raw_attempts = _read_json(attempts_path)
        for entry in _normalize_attempts(raw_attempts):
            if entry.get("status") != "generated":
                continue
            case_id = entry.get("case_id")
            source = entry.get("source")
            if (
                isinstance(case_id, str)
                and case_id.strip()
                and case_id.strip().lower() not in _PROMPT_KEYS
                and isinstance(source, str)
                and source.strip()
            ):
                sources.setdefault(case_id.strip(), _redact_secrets(source))

    # Map skill_id -> transfer kernel CUDA source from validation.json and skills/*.md
    skill_transfer_case: dict[str, str] = {}
    for val_path in sorted(run_dir.glob("gen-*/validation.json")):
        raw_val = _read_json(val_path)
        entries: list[Any] = []
        if isinstance(raw_val, list):
            entries = raw_val
        elif isinstance(raw_val, dict):
            entries = (
                raw_val.get("results")
                or raw_val.get("decisions")
                or raw_val.get("validations")
                or raw_val.get("transfers")
                or []
            )
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                sid = _as_str_or_none(entry.get("skill_id") or entry.get("id"))
                nested = entry.get("validation") if isinstance(entry.get("validation"), dict) else {}
                tcid = _as_str_or_none(
                    nested.get("transfer_case_id") or entry.get("transfer_case_id")
                )
                if sid and tcid:
                    skill_transfer_case[sid] = tcid

    if skill_meta_map:
        for sid, meta in skill_meta_map.items():
            val_meta = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
            tcid = _as_str_or_none(
                val_meta.get("transfer_case_id") or meta.get("transfer_case_id")
            )
            if sid and tcid:
                skill_transfer_case.setdefault(sid, tcid)

    for sid, tcid in skill_transfer_case.items():
        if tcid in sources and sid not in sources:
            sources[sid] = sources[tcid]

    return sources


def _export_dna_with_sources(registry: Any, candidate_sources: dict[str, str]) -> Any:
    try:
        return registry.export_dna(candidate_sources=candidate_sources)
    except TypeError:
        return registry.export_dna()


def _load_skill_dna(
    run_dir: Path,
    registry: Any,
    *,
    skill_meta_map: dict[str, dict[str, Any]] | None = None,
    gen0_sources: dict[str, str] | None = None,
    gen0_tasks: dict[str, dict[str, Any]] | None = None,
    incumbents: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    skill_meta_map = skill_meta_map or _load_skill_metadata_map(run_dir)
    candidate_sources = _load_candidate_sources(run_dir, skill_meta_map=skill_meta_map)
    dna: dict[str, Any]
    if registry is not None:
        if hasattr(registry, "export_dna"):
            try:
                dna = _normalize_dna(
                    _export_dna_with_sources(registry, candidate_sources)
                )
            except TypeError:
                dna = _normalize_dna(registry.export_dna(run_dir))
        elif isinstance(registry, dict):
            dna = _normalize_dna(registry)
        else:
            dna = {"counts": {}, "nodes": [], "edges": [], "diffs": {}}
    else:
        skills_dir = run_dir / "skills"
        try:
            from recursor.evolution.skills import SkillRegistry

            reg = SkillRegistry(skills_dir)
            dna = _normalize_dna(_export_dna_with_sources(reg, candidate_sources))
        except Exception:
            cached = _read_json(run_dir / "skill-dna.json")
            dna = _normalize_dna(cached)

    diffs: dict[str, str] = dict(dna.get("diffs") or {})

    # Fallback: compute unified diff directly for any skill with origin_source + transfer_source
    for sid, meta in skill_meta_map.items():
        if sid in diffs and diffs[sid]:
            continue
        origin_src = meta.get("origin_source")
        origin_cid = _as_str_or_none(meta.get("origin_case_id")) or f"{sid}-origin"
        val_meta = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
        transfer_cid = _as_str_or_none(val_meta.get("transfer_case_id"))
        transfer_src = candidate_sources.get(sid) or (
            candidate_sources.get(transfer_cid) if transfer_cid else None
        )
        if isinstance(origin_src, str) and origin_src.strip() and isinstance(transfer_src, str) and transfer_src.strip():
            diff_text = _build_unified_diff(
                _redact_secrets(origin_src),
                _redact_secrets(transfer_src),
                from_label=origin_cid,
                to_label=transfer_cid or f"{sid}-transfer",
            )
            if diff_text:
                diffs[sid] = diff_text

    # Add Gen 0 vs Gen 1+ improved incumbent CUDA diffs
    if gen0_sources and incumbents:
        for tid in sorted(incumbents.keys()):
            inc = incumbents[tid]
            gen = _as_int_or_none(inc.get("generation"))
            if gen is None or gen <= 0:
                continue
            g0_src = gen0_sources.get(tid)
            inc_cid = _as_str_or_none(inc.get("case_id"))
            inc_src = candidate_sources.get(inc_cid) if inc_cid else None
            if not (g0_src and inc_src):
                continue
            g0_info = (gen0_tasks or {}).get(tid) or {}
            g0_cid = _as_str_or_none(g0_info.get("best_case_id")) or f"gen0-{tid}"
            g0_ms = _as_float_or_none(inc.get("gen0_median_ms"))
            inc_ms = _as_float_or_none(inc.get("median_ms"))
            if g0_ms is not None and inc_ms is not None:
                key = f"incumbent:{tid} (G0 {g0_ms:.2f}ms -> G{gen} {inc_ms:.2f}ms)"
                from_lbl = f"gen0:{g0_cid} ({g0_ms:.3f} ms)"
                to_lbl = f"gen{gen}:{inc_cid} ({inc_ms:.3f} ms)"
            else:
                key = f"incumbent:{tid} (G0 -> G{gen})"
                from_lbl = f"gen0:{g0_cid}"
                to_lbl = f"gen{gen}:{inc_cid}"
            if key not in diffs:
                diff_text = _build_unified_diff(
                    _redact_secrets(g0_src),
                    _redact_secrets(inc_src),
                    from_label=from_lbl,
                    to_label=to_lbl,
                )
                if diff_text:
                    diffs[key] = diff_text

    dna["diffs"] = diffs
    return dna


def _load_sqlite_budget(
    run_dir: Path,
    root: Path,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Read Day 3 settled GPU seconds and inference usage from SQLite read-only."""
    empty: dict[str, Any] = {
        "day3_gpu_seconds": None,
        "day3_cost_usd": None,
        "day3_total_tokens": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "cache_write_input_tokens": None,
    }
    candidates = [run_dir.parent / "recursor.sqlite", root / "runs" / "recursor.sqlite"]
    db_path = next((p for p in candidates if p.is_file()), None)
    if db_path is None:
        return empty

    effective_run_id = run_id or "day3-evolution"
    con: sqlite3.Connection | None = None
    try:
        uri = f"file:{db_path.resolve()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=2.0)
        cur = con.cursor()
        row_gpu = cur.execute(
            "SELECT SUM(actual_seconds) FROM gpu_reservations "
            "WHERE run_id = ? AND status = 'settled' AND actual_seconds IS NOT NULL",
            (effective_run_id,),
        ).fetchone()
        gpu_seconds = _as_float_or_none(row_gpu[0]) if row_gpu else None

        row_inf = cur.execute(
            "SELECT SUM(total_tokens), SUM(COALESCE(billed_cost_usd, cost_usd)), "
            "SUM(input_tokens), SUM(output_tokens), "
            "SUM(cached_input_tokens), SUM(cache_write_input_tokens) "
            "FROM inference_usage WHERE run_id = ?",
            (effective_run_id,),
        ).fetchone()
        if row_inf:
            return {
                "day3_gpu_seconds": gpu_seconds,
                "day3_cost_usd": _as_float_or_none(row_inf[1]),
                "day3_total_tokens": _as_int_or_none(row_inf[0]),
                "input_tokens": _as_int_or_none(row_inf[2]),
                "output_tokens": _as_int_or_none(row_inf[3]),
                "cached_input_tokens": _as_int_or_none(row_inf[4]),
                "cache_write_input_tokens": _as_int_or_none(row_inf[5]),
            }
        empty["day3_gpu_seconds"] = gpu_seconds
        return empty
    except sqlite3.Error:
        return empty
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass


def _compute_budget(
    gen_records: list[dict[str, Any]],
    all_ckpts: list[dict[str, Any]],
    baseline_gen0: dict[str, Any] | None,
    sqlite_budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sqlite_budget = sqlite_budget or {}
    gpu_values = [
        g["_gpu_seconds"] for g in gen_records if g.get("_gpu_seconds") is not None
    ]
    cost_values = [g["cost_usd"] for g in gen_records if g.get("cost_usd") is not None]
    token_values = [
        g["_total_tokens"] for g in gen_records if g.get("_total_tokens") is not None
    ]

    in_vals = [c["input_tokens"] for c in all_ckpts if c.get("input_tokens") is not None]
    out_vals = [c["output_tokens"] for c in all_ckpts if c.get("output_tokens") is not None]
    cache_read_vals = [
        c["cached_input_tokens"]
        for c in all_ckpts
        if c.get("cached_input_tokens") is not None
    ]
    cache_write_vals = [
        c["cache_write_input_tokens"]
        for c in all_ckpts
        if c.get("cache_write_input_tokens") is not None
    ]
    ckpt_tok_vals = [c["total_tokens"] for c in all_ckpts if c.get("total_tokens") is not None]
    ckpt_cost_vals = [c["cost_usd"] for c in all_ckpts if c.get("cost_usd") is not None]

    db_gpu = _as_float_or_none(sqlite_budget.get("day3_gpu_seconds"))
    db_cost = _as_float_or_none(sqlite_budget.get("day3_cost_usd"))
    db_tokens = _as_int_or_none(sqlite_budget.get("day3_total_tokens"))

    return {
        "day3_gpu_seconds": db_gpu if db_gpu is not None else (sum(gpu_values) if gpu_values else None),
        "day3_gpu_limit_seconds": DAY3_GPU_LIMIT_SECONDS,
        "global_gpu_limit_seconds": GLOBAL_GPU_LIMIT_SECONDS,
        "day3_cost_usd": db_cost if db_cost is not None else (sum(cost_values) if cost_values else None),
        "day3_total_tokens": db_tokens if db_tokens is not None else (sum(token_values) if token_values else None),
        "live_input_tokens": _as_int_or_none(sqlite_budget.get("input_tokens")) if sqlite_budget.get("input_tokens") is not None else (sum(in_vals) if in_vals else None),
        "live_output_tokens": _as_int_or_none(sqlite_budget.get("output_tokens")) if sqlite_budget.get("output_tokens") is not None else (sum(out_vals) if out_vals else None),
        "live_cached_input_tokens": _as_int_or_none(sqlite_budget.get("cached_input_tokens")) if sqlite_budget.get("cached_input_tokens") is not None else (sum(cache_read_vals) if cache_read_vals else None),
        "live_cache_write_tokens": _as_int_or_none(sqlite_budget.get("cache_write_input_tokens")) if sqlite_budget.get("cache_write_input_tokens") is not None else (sum(cache_write_vals) if cache_write_vals else None),
        "live_total_tokens": sum(ckpt_tok_vals) if ckpt_tok_vals else None,
        "live_cost_usd": sum(ckpt_cost_vals) if ckpt_cost_vals else None,
        "baseline_gpu_settled_seconds": (
            baseline_gen0.get("gpu_settled_seconds") if baseline_gen0 else None
        ),
        "baseline_cost_usd": (
            baseline_gen0.get("cost_usd") if baseline_gen0 else None
        ),
        "baseline_total_tokens": (
            baseline_gen0.get("total_tokens") if baseline_gen0 else None
        ),
    }


def _compute_live_progress(
    raw_generations: list[dict[str, Any]],
    per_gen_ckpts: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    if not raw_generations:
        return {
            "active_gen": None,
            "generated_checkpoints": 0,
            "expected_per_gen": EXPECTED_CHECKPOINTS_PER_GEN,
            "error_checkpoints": 0,
            "pending_checkpoints": EXPECTED_CHECKPOINTS_PER_GEN,
            "has_snapshot": False,
            "generations_progress": {},
        }
    active = raw_generations[-1]
    active_gen = int(active["generation"])
    ckpts = per_gen_ckpts.get(active_gen, [])
    gen_count = sum(1 for c in ckpts if c.get("status") == "generated")
    err_count = sum(
        1 for c in ckpts if c.get("status") not in {"generated", "pending"}
    )
    pending_count = max(0, EXPECTED_CHECKPOINTS_PER_GEN - gen_count - err_count)
    gen_prog: dict[str, dict[str, Any]] = {}
    for g in raw_generations:
        gn = int(g["generation"])
        gc = per_gen_ckpts.get(gn, [])
        g_done = sum(1 for c in gc if c.get("status") == "generated")
        g_err = sum(1 for c in gc if c.get("status") not in {"generated", "pending"})
        gen_prog[str(gn)] = {
            "generated_checkpoints": g_done,
            "error_checkpoints": g_err,
            "expected_per_gen": EXPECTED_CHECKPOINTS_PER_GEN,
            "has_snapshot": bool(g.get("has_snapshot")),
        }
    return {
        "active_gen": active_gen,
        "generated_checkpoints": gen_count,
        "expected_per_gen": EXPECTED_CHECKPOINTS_PER_GEN,
        "error_checkpoints": err_count,
        "pending_checkpoints": pending_count,
        "has_snapshot": bool(active.get("has_snapshot")),
        "generations_progress": gen_prog,
    }


def build_day3_summary(
    run_dir: Path,
    *,
    registry: Any = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build a schema-v1 Day 3 evolution summary dict without mutating inputs."""
    run_path = Path(run_dir)
    repo_root = _resolve_root(run_path, root)
    baseline_gen0, gen0_tasks, gen0_sources = _load_day2_leaderboard(repo_root)
    gen_dirs = _discover_generation_dirs(run_path)
    skill_meta_map = _load_skill_metadata_map(run_path)

    raw_generations: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    per_gen_ckpts: dict[int, list[dict[str, Any]]] = {}
    per_gen_summaries: dict[int, list[dict[str, Any]]] = {}
    all_ckpts: list[dict[str, Any]] = []

    for gen_num, gen_dir in gen_dirs:
        gen_rec, gen_traces, ckpts, task_sums = _parse_generation(
            gen_num, gen_dir, skill_meta_map=skill_meta_map
        )
        raw_generations.append(gen_rec)
        traces.extend(gen_traces)
        per_gen_ckpts[gen_num] = ckpts
        per_gen_summaries[gen_num] = task_sums
        all_ckpts.extend(ckpts)

    detected_run_id = next(
        (g.get("_run_id") for g in raw_generations if g.get("_run_id")),
        None,
    )
    sqlite_budget = _load_sqlite_budget(run_path, repo_root, run_id=detected_run_id)
    budget = _compute_budget(
        raw_generations, all_ckpts, baseline_gen0, sqlite_budget=sqlite_budget
    )
    live_progress = _compute_live_progress(raw_generations, per_gen_ckpts)
    tasks_matrix = _build_tasks_matrix(gen0_tasks, per_gen_ckpts, per_gen_summaries)
    incumbents = _load_incumbents_enriched(run_path, gen0_tasks)
    strategy_overrides = _load_strategy_overrides(run_path)

    # Strip internal underscore helper keys before returning public summary
    generations = [
        {k: v for k, v in rec.items() if not k.startswith("_")}
        for rec in raw_generations
    ]

    skill_dna = _load_skill_dna(
        run_path,
        registry,
        skill_meta_map=skill_meta_map,
        gen0_sources=gen0_sources,
        gen0_tasks=gen0_tasks,
        incumbents=incumbents,
    )

    combined_solved = sum(
        1 for inc in incumbents.values() if _as_float_or_none(inc.get("median_ms")) is not None
    )
    combined_total = (
        _as_int_or_none(baseline_gen0.get("total_tasks"))
        if isinstance(baseline_gen0, dict)
        else None
    ) or len(tasks_matrix) or None

    return _sanitize_for_report(
        {
            "schema_version": SCHEMA_VERSION,
            "generated_at": _utc_now_iso(),
            "run_dir": str(run_path),
            "generations": generations,
            "baseline_gen0": baseline_gen0,
            "combined_incumbents_solved": combined_solved if incumbents else None,
            "combined_incumbents_total": combined_total if incumbents else None,
            "tasks_matrix": tasks_matrix,
            "incumbents": incumbents,
            "strategy_overrides": strategy_overrides,
            "live_progress": live_progress,
            "skill_dna": skill_dna,
            "traces": traces,
            "budget": budget,
        }
    )


def _fmt_num(value: Any, decimals: int = 2, suffix: str = "") -> str:
    if isinstance(value, bool) or value is None:
        return "missing"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.{decimals}f}{suffix}"
    return "missing"


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "missing"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float) and math.isfinite(value):
        return f"{int(value):,}"
    return "missing"


def _fmt_pct(value: Any, decimals: int = 1) -> str:
    if isinstance(value, bool) or value is None:
        return "missing"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value) * 100:.{decimals}f}%"
    return "missing"


def _fmt_ms(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "missing"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.3f} ms"
    return "missing"


def _fmt_duration(seconds: Any) -> str:
    if isinstance(seconds, bool) or seconds is None:
        return "missing"
    if not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)):
        return "missing"
    s = float(seconds)
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{s / 60:.1f}m"
    return f"{s / 3600:.2f}h"


def _status_color(status: str | None) -> str:
    st = (status or "").lower()
    if st in {"validated", "promoted", "accepted", "pass", "passed", "completed", "generated"}:
        return "green"
    if st in {"rejected", "failed", "disqualified", "rolled_back", "regression", "error", "compile_error"}:
        return "coral"
    return "amber"


def _render_nav(output_path: Path) -> str:
    parent = output_path.parent
    links: list[str] = []
    for filename, label in _NAV_CANDIDATES:
        if (parent / filename).is_file():
            links.append(f'<a class="nav-pill" href="{_esc(filename)}">{_esc(label)}</a>')
    return "".join(links)


def _cell_class_for(
    day3_cell: dict[str, Any] | None, gen0_cell: dict[str, Any] | None
) -> str:
    if day3_cell:
        st = str(day3_cell.get("status") or "").lower()
        audit = str(day3_cell.get("audit_status") or "").lower()
        sp = _as_float_or_none(day3_cell.get("speedup_vs_ref"))
        if audit == "incorrect":
            return "cell-incorrect"
        if st == "correct":
            return "cell-win" if (sp is not None and sp > 1.0) else "cell-correct"
        if st == "generated":
            return "cell-generated"
        if st in {"error", "compile_error", "inference_error", "timeout"}:
            return "cell-fail"
        if st in {"incorrect", "insufficient_samples"}:
            return "cell-incorrect"
    if gen0_cell:
        st = str(gen0_cell.get("status") or "").lower()
        audit = str(gen0_cell.get("audit_status") or "").lower()
        sp = _as_float_or_none(gen0_cell.get("speedup_vs_ref"))
        if audit == "incorrect":
            return "cell-incorrect"
        if st == "correct":
            return "cell-win" if (sp is not None and sp > 1.0) else "cell-correct"
        if st in {"incorrect", "timeout", "insufficient_samples"}:
            return "cell-incorrect"
        if st in {"compile_error", "inference_error", "error"}:
            return "cell-fail"
    return "cell-pending"


def _mini_row_tone_and_text(
    cell: dict[str, Any] | None, *, is_gen0: bool = False
) -> tuple[str, str, str]:
    """Return (css_tone, main_text, detail_text) for a compact per-gen matrix row."""
    if not cell:
        return ("grow-pending", "missing" if is_gen0 else "pending", "")
    audit = str(cell.get("audit_status") or "").lower()
    st = str(cell.get("status") or ("missing" if is_gen0 else "pending")).lower()
    med = _as_float_or_none(cell.get("median_ms"))
    sp = _as_float_or_none(cell.get("speedup_vs_ref"))
    if audit == "incorrect":
        return ("grow-incorrect", "audit_dq", _fmt_ms(med) if med is not None else "")
    if st == "correct":
        tone = "grow-win" if (sp is not None and sp > 1.0) else "grow-correct"
        main = _fmt_ms(med) if med is not None else "correct"
        detail = _fmt_num(sp, 2, "x") if sp is not None else ""
        return (tone, main, detail)
    if st == "generated":
        tok = cell.get("total_tokens")
        elap = _as_float_or_none(cell.get("elapsed_seconds"))
        parts: list[str] = []
        if tok is not None:
            parts.append(f"{_fmt_int(tok)} tok")
        if elap is not None:
            parts.append(f"{elap:.1f}s")
        return ("grow-generated", "generated", " · ".join(parts) if parts else "live")
    if st in {"error", "compile_error", "inference_error", "timeout"}:
        err = _as_str_or_none(cell.get("error_type") or cell.get("error")) or ""
        return ("grow-fail", st, err[:24])
    if st in {"incorrect", "insufficient_samples"}:
        return ("grow-incorrect", st, "")
    return ("grow-pending", st, "")


def _classify_row_status_from_cells(cells: list[dict[str, Any] | None]) -> str:
    has_win = False
    has_correct = False
    has_gen = False
    has_err = False
    for c in cells:
        if not c:
            continue
        st = str(c.get("status") or "").lower()
        audit = str(c.get("audit_status") or "").lower()
        sp = _as_float_or_none(c.get("speedup_vs_ref")) or 0.0
        if audit == "incorrect" or st in {"error", "compile_error", "inference_error", "incorrect", "timeout", "insufficient_samples"}:
            has_err = True
        elif st == "correct":
            if sp > 1.0:
                has_win = True
            else:
                has_correct = True
        elif st == "generated":
            has_gen = True
    if has_win:
        return "win"
    if has_correct:
        return "correct"
    if has_gen:
        return "generated"
    if has_err:
        return "error"
    return "pending"


def _render_generation_cards(
    generations: list[dict[str, Any]], baseline: dict[str, Any] | None
) -> str:
    """Render a horizontal grid of summary cards for Gen 0 + every Day 3 generation."""
    cards: list[str] = []
    default_total_tasks = (
        _as_int_or_none(baseline.get("total_tasks"))
        if isinstance(baseline, dict)
        else None
    ) or 12
    default_total_cands = (
        _as_int_or_none(baseline.get("total_candidates"))
        if isinstance(baseline, dict)
        else None
    ) or EXPECTED_CHECKPOINTS_PER_GEN

    if isinstance(baseline, dict):
        b_solved = _as_int_or_none(baseline.get("solved_tasks"))
        b_valid = _as_int_or_none(baseline.get("valid_candidates"))
        b_beats = _as_int_or_none(baseline.get("tasks_beating_reference"))
        b_sp = _as_float_or_none(baseline.get("geomean_best_speedup")) or _as_float_or_none(
            baseline.get("overall_geomean_speedup")
        )
        b_status = str(baseline.get("status") or "baseline")
        cards.append(
            '<article class="gen-card gen-card-base">'
            '<div class="gen-card-head">'
            '<span class="gen-card-title mono">Gen 0 <span class="micro">(Baseline)</span></span>'
            f'<span class="pill">{_esc(b_status)}</span>'
            '</div>'
            '<div class="gen-card-metrics">'
            f'<div><span class="label">Solved</span><strong class="mono">{_esc(f"{b_solved}/{default_total_tasks}" if b_solved is not None else "missing")}</strong></div>'
            f'<div><span class="label">Valid</span><strong class="mono">{_esc(f"{b_valid}/{default_total_cands}" if b_valid is not None else "missing")}</strong></div>'
            f'<div><span class="label">Beats Ref</span><strong class="mono">{_esc(_fmt_int(b_beats))}</strong></div>'
            f'<div><span class="label">Geomean</span><strong class="mono amber">{_esc(_fmt_num(b_sp, 3, "x"))}</strong></div>'
            '<div><span class="label">Incumbents &uarr;</span><strong class="mono muted">—</strong></div>'
            '<div><span class="label">Skills P/V/R</span><strong class="mono muted">—</strong></div>'
            '</div>'
            '<div class="gen-card-foot mono micro">source: day2 baseline</div>'
            '</article>'
        )

    if not generations and not cards:
        return '<div class="empty-state">No generations discovered yet.</div>'

    for g in generations:
        gn = g.get("generation")
        status = str(g.get("status") or "pending")
        tone = _status_color(status)
        pill_cls = "ok" if tone == "green" else ("fail" if tone == "coral" else "warn")
        tot_t = _as_int_or_none(g.get("total_tasks")) or default_total_tasks
        tot_c = _as_int_or_none(g.get("total_candidates")) or default_total_cands
        solved = _as_int_or_none(g.get("solved_tasks"))
        valid = _as_int_or_none(g.get("valid"))
        beats = _as_int_or_none(g.get("beats_ref"))
        sp = _as_float_or_none(g.get("geomean_speedup"))
        inc_up = _as_int_or_none(g.get("incumbent_improved_count"))
        prop_c = len(g.get("proposed_skills") or [])
        val_c = len(g.get("validated_skills") or [])
        rej_c = len(g.get("rejected_skills") or [])
        ckpt_done = _as_int_or_none(g.get("generated_checkpoints")) or 0
        ckpt_err = _as_int_or_none(g.get("error_checkpoints")) or 0
        snap = _as_str_or_none(g.get("snapshot_sha256"))
        snap_label = snap[:12] if snap else "pending"

        solved_str = f"{solved}/{tot_t}" if solved is not None else "pending"
        valid_str = (
            f"{valid}/{tot_c}"
            if valid is not None
            else (f"ckpt {ckpt_done}/{EXPECTED_CHECKPOINTS_PER_GEN}" + (f" ({ckpt_err}e)" if ckpt_err else ""))
        )
        beats_str = _fmt_int(beats) if beats is not None else "—"
        sp_str = _fmt_num(sp, 3, "x") if sp is not None else "—"
        inc_str = _fmt_int(inc_up) if inc_up is not None else "—"
        card_cls = "gen-card gen-card-done" if status.lower() == "completed" else (
            "gen-card gen-card-err" if tone == "coral" else "gen-card gen-card-live"
        )
        cards.append(
            f'<article class="{card_cls}" data-gen-card="{_esc(gn)}">'
            '<div class="gen-card-head">'
            f'<span class="gen-card-title mono">Gen {_esc(gn)}</span>'
            f'<span class="pill {pill_cls}">{_esc(status)}</span>'
            '</div>'
            '<div class="gen-card-metrics">'
            f'<div><span class="label">Solved</span><strong class="mono">{_esc(solved_str)}</strong></div>'
            f'<div><span class="label">Valid</span><strong class="mono teal">{_esc(valid_str)}</strong></div>'
            f'<div><span class="label">Beats Ref</span><strong class="mono">{_esc(beats_str)}</strong></div>'
            f'<div><span class="label">Geomean</span><strong class="mono amber">{_esc(sp_str)}</strong></div>'
            f'<div><span class="label">Incumbents &uarr;</span><strong class="mono green">{_esc(inc_str)}</strong></div>'
            f'<div><span class="label">Skills P/V/R</span><strong class="mono">{prop_c}/{val_c}/{rej_c}</strong></div>'
            '</div>'
            f'<div class="gen-card-foot mono micro">snapshot: {_esc(snap_label)}</div>'
            '</article>'
        )

    return f'<div class="gen-history-grid">{"".join(cards)}</div>'


def _render_task_matrix(
    tasks_matrix: list[dict[str, Any]],
    generations: list[dict[str, Any]] | None = None,
) -> str:
    if not tasks_matrix:
        return '<div class="empty-state">No task matrix data available yet.</div>'

    families = sorted({str(r.get("family") or "unknown") for r in tasks_matrix})
    tiers = sorted({str(r.get("difficulty") or "unknown") for r in tasks_matrix})

    gen_nums_set: set[int] = set()
    for r in tasks_matrix:
        for gk in (r.get("day3_by_gen") or {}).keys():
            try:
                gen_nums_set.add(int(gk))
            except (TypeError, ValueError):
                continue
    for g in generations or []:
        gn = _as_int_or_none(g.get("generation"))
        if gn is not None:
            gen_nums_set.add(gn)
    all_gens = sorted(gen_nums_set)

    fam_opts = "".join(f'<option value="{_esc(f)}">{_esc(f)}</option>' for f in families)
    tier_opts = "".join(f'<option value="{_esc(t)}">{_esc(t)}</option>' for t in tiers)

    gen_pills: list[str] = [
        '<button type="button" class="seg-btn active" data-gen-filter="all">All Gens</button>'
    ]
    for gn in all_gens:
        gen_pills.append(
            f'<button type="button" class="seg-btn" data-gen-filter="{gn}">Gen {gn}</button>'
        )

    rows_html: list[str] = []
    for row in tasks_matrix:
        tid = str(row.get("task_id") or "")
        title = str(row.get("title") or tid)
        family = str(row.get("family") or "unknown")
        diff = str(row.get("difficulty") or "unknown")
        ref_ms = row.get("ref_median_ms")
        g0 = row.get("gen0") or {}
        g0_strats = g0.get("strategies") or {}
        g0_best_ms = g0.get("best_ms")
        g0_sp = _as_float_or_none(g0.get("speedup_vs_ref"))
        by_gen = row.get("day3_by_gen") or {}

        all_d3_cells: list[dict[str, Any] | None] = []
        per_gen_status_attrs: list[str] = []
        for gn in all_gens:
            g_strats = (by_gen.get(str(gn)) or {}).get("strategies") or {}
            g_cells = [g_strats.get(s) for s in _STRATEGIES]
            all_d3_cells.extend(g_cells)
            per_gen_status_attrs.append(
                f'data-status-g{gn}="{_esc(_classify_row_status_from_cells(g_cells))}"'
            )

        if all_d3_cells and any(c is not None for c in all_d3_cells):
            row_status_all = _classify_row_status_from_cells(all_d3_cells)
        else:
            row_status_all = _classify_row_status_from_cells(
                [g0_strats.get(s) for s in _STRATEGIES]
            )

        diff_cls = " pill-hard" if diff == "hard" else ""
        ref_html = (
            f'<div class="mono"><strong>{_esc(_fmt_ms(ref_ms))}</strong></div>'
            f'<div class="micro">Gen 0 best: {_esc(_fmt_num(g0_sp, 2, "x"))} ({_esc(_fmt_ms(g0_best_ms))})</div>'
        )

        cells_html: list[str] = []
        for strat in _STRATEGIES:
            g0_c = g0_strats.get(strat)
            mini_rows: list[str] = []

            g0_tone, g0_main, g0_det = _mini_row_tone_and_text(g0_c, is_gen0=True)
            mini_rows.append(
                f'<div class="gen-stack-row {g0_tone}" data-gen="0">'
                f'<span class="gen-badge gen-badge-g0">G0</span>'
                f'<span class="gen-stack-main">{_esc(g0_main)}</span>'
                f'<span class="gen-stack-det">{_esc(g0_det)}</span>'
                f'</div>'
            )

            best_sp_for_bar: float | None = None
            latest_c_for_cls: dict[str, Any] | None = None
            for gn in all_gens:
                g_strats = (by_gen.get(str(gn)) or {}).get("strategies") or {}
                d3_c = g_strats.get(strat)
                if d3_c:
                    latest_c_for_cls = d3_c
                    cand_sp = _as_float_or_none(d3_c.get("speedup_vs_ref"))
                    if cand_sp is not None and (best_sp_for_bar is None or cand_sp > best_sp_for_bar):
                        best_sp_for_bar = cand_sp
                tone, main, det = _mini_row_tone_and_text(d3_c, is_gen0=False)
                mini_rows.append(
                    f'<div class="gen-stack-row {tone}" data-gen="{gn}">'
                    f'<span class="gen-badge gen-badge-g{gn}">G{gn}</span>'
                    f'<span class="gen-stack-main">{_esc(main)}</span>'
                    f'<span class="gen-stack-det">{_esc(det)}</span>'
                    f'</div>'
                )

            cls = _cell_class_for(latest_c_for_cls, g0_c)
            bar_html = ""
            if best_sp_for_bar is not None:
                pct = min(100.0, max(4.0, (best_sp_for_bar / 2.0) * 100.0))
                bar_html = f'<div class="cell-bar"><span style="width:{pct:.1f}%"></span></div>'
            elif g0_c and g0_c.get("speedup_vs_ref") is not None and str(g0_c.get("audit_status") or "").lower() != "incorrect":
                pct = min(100.0, max(4.0, (float(g0_c["speedup_vs_ref"]) / 2.0) * 100.0))
                bar_html = f'<div class="cell-bar cell-bar-muted"><span style="width:{pct:.1f}%"></span></div>'

            cells_html.append(
                f'<td class="hm-cell {cls}">'
                f'<div class="gen-stack">{"".join(mini_rows)}</div>'
                f'{bar_html}'
                f'</td>'
            )

        rows_html.append(
            f'<tr class="matrix-row" data-task="{_esc(tid.lower())}" '
            f'data-title="{_esc(title.lower())}" data-family="{_esc(family)}" '
            f'data-difficulty="{_esc(diff)}" data-status="{_esc(row_status_all)}" '
            f'data-status-all="{_esc(row_status_all)}" {" ".join(per_gen_status_attrs)}>'
            f'<td><div class="task-id">{_esc(tid)}</div><div class="micro">{_esc(title)}</div></td>'
            f'<td><span class="pill">{_esc(family)}</span> <span class="pill{diff_cls}">{_esc(diff)}</span></td>'
            f'<td>{ref_html}</td>'
            f'{"".join(cells_html)}'
            f'</tr>'
        )

    return (
        '<div class="toolbar">'
        f'<div class="seg-group" role="group" aria-label="Filter by generation">{"".join(gen_pills)}</div>'
        '<input type="search" id="matrix-search" placeholder="Search task ID or title..." aria-label="Search tasks" />'
        f'<select id="matrix-family" aria-label="Filter by family"><option value="">All families</option>{fam_opts}</select>'
        f'<select id="matrix-diff" aria-label="Filter by difficulty"><option value="">All tiers</option>{tier_opts}</select>'
        '<select id="matrix-status" aria-label="Filter by status">'
        '<option value="">All statuses</option>'
        '<option value="win">Beats ref / win</option>'
        '<option value="correct">Correct</option>'
        '<option value="generated">Generated (live)</option>'
        '<option value="error">Error / incorrect</option>'
        '<option value="pending">Pending</option>'
        '</select>'
        '<span class="micro" id="matrix-count"></span>'
        '</div>'
        '<div class="scroll"><table id="task-matrix-table">'
        '<thead><tr><th>Task</th><th>Family / Tier</th><th>Ref &amp; Gen 0 Best</th>'
        '<th>direct</th><th>memory</th><th>parallel</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


def _render_incumbents_table(incumbents: dict[str, dict[str, Any]]) -> str:
    if not incumbents:
        return '<div class="empty-state">No verified incumbents recorded yet.</div>'
    rows: list[str] = []
    for tid in sorted(incumbents.keys()):
        inc = incumbents[tid]
        med = _as_float_or_none(inc.get("median_ms"))
        g0_ms = _as_float_or_none(inc.get("gen0_median_ms"))
        ref_ms = _as_float_or_none(inc.get("ref_median_ms"))
        sp = _as_float_or_none(inc.get("speedup_vs_ref"))
        delta = _as_float_or_none(inc.get("delta_pct_vs_gen0"))
        gen = _as_int_or_none(inc.get("generation"))
        strat = inc.get("strategy") or "missing"
        is_win = bool(inc.get("is_evolved_win"))

        if delta is None:
            delta_html = '<span class="muted">missing</span>'
        elif delta < 0:
            delta_html = f'<span class="green">{delta:+.1f}%</span>'
        elif delta > 0:
            delta_html = f'<span class="coral">{delta:+.1f}%</span>'
        else:
            delta_html = '<span class="muted">0.0%</span>'

        bar_ref_w = 100.0
        bar_cand_w = 0.0
        if ref_ms and ref_ms > 0 and med and med > 0:
            denom = max(ref_ms, med)
            bar_ref_w = (ref_ms / denom) * 100.0
            bar_cand_w = (med / denom) * 100.0

        gen_badge = (
            f'<span class="pill ok">Gen {gen} WIN</span>'
            if is_win
            else f'<span class="pill">Gen {gen if gen is not None else "?"}</span>'
        )
        rows.append(
            f'<tr>'
            f'<td><div class="task-id">{_esc(tid)}</div><div class="micro">{_esc(inc.get("title") or tid)}</div></td>'
            f'<td><span class="pill">{_esc(strat)}</span> {gen_badge}</td>'
            f'<td class="mono">{_esc(_fmt_ms(g0_ms))}</td>'
            f'<td class="mono"><strong>{_esc(_fmt_ms(med))}</strong><div class="micro">{_esc(inc.get("case_id") or "")}</div></td>'
            f'<td class="mono"><strong>{_esc(_fmt_num(sp, 2, "x"))}</strong><div class="micro">{delta_html}</div></td>'
            f'<td class="bar-cell">'
            f'<div class="bar-track" title="Reference"><span class="bar-fill ref" style="width:{bar_ref_w:.1f}%"></span></div>'
            f'<div class="bar-track" title="Incumbent"><span class="bar-fill cand" style="width:{bar_cand_w:.1f}%"></span></div>'
            f'</td>'
            f'</tr>'
        )
    return (
        '<div class="scroll"><table>'
        '<thead><tr><th>Task</th><th>Strategy / Origin</th><th>Gen 0 Best</th>'
        '<th>Current Incumbent</th><th>Speedup (&Delta; vs G0)</th><th>Ref (top) vs Incumbent (bottom)</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _render_progression_svg(
    generations: list[dict[str, Any]], baseline: dict[str, Any] | None
) -> str:
    points: list[dict[str, Any]] = []
    if baseline is not None:
        points.append(
            {
                "label": "Gen 0",
                "solved": baseline.get("solved_tasks"),
                "total": baseline.get("total_tasks"),
                "valid": baseline.get("valid_candidates"),
                "beats_ref": baseline.get("tasks_beating_reference"),
                "speedup": baseline.get("geomean_best_speedup")
                or baseline.get("overall_geomean_speedup"),
                "is_baseline": True,
            }
        )
    total_tasks_hint = baseline.get("total_tasks") if baseline else None
    for g in generations:
        points.append(
            {
                "label": f"Gen {g.get('generation')}",
                "solved": g.get("solved_tasks"),
                "total": total_tasks_hint,
                "valid": g.get("valid"),
                "beats_ref": g.get("beats_ref"),
                "speedup": g.get("geomean_speedup"),
                "is_baseline": False,
            }
        )

    if not points:
        return '<div class="empty-state">No generation data recorded yet.</div>'

    return (
        '<div class="toolbar">'
        '<div class="seg-group" role="group" aria-label="Progression metric">'
        '<button type="button" class="seg-btn active" data-prog-metric="solve_rate">Solve Rate %</button>'
        '<button type="button" class="seg-btn" data-prog-metric="valid">Valid Candidates</button>'
        '<button type="button" class="seg-btn" data-prog-metric="beats_ref">Beats Ref</button>'
        '<button type="button" class="seg-btn" data-prog-metric="speedup">Mean Speedup</button>'
        '</div>'
        '<span class="micro" id="prog-legend">Dashed lime line = Gen 0 baseline reference</span>'
        '</div>'
        '<div id="prog-chart-wrap">'
        '<svg class="chart-svg" id="prog-chart-svg" viewBox="0 0 820 260" role="img" aria-label="Generation progression chart"></svg>'
        '</div>'
    )


def _render_dna_svg(skill_dna: dict[str, Any]) -> str:
    nodes = skill_dna.get("nodes") or []
    edges = skill_dna.get("edges") or []
    if not nodes:
        return '<div class="empty-state">No Skill DNA nodes recorded yet.</div>'

    by_gen: dict[int, list[dict[str, Any]]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        gen = _as_int_or_none(node.get("generation", node.get("gen"))) or 0
        by_gen.setdefault(gen, []).append(node)

    sorted_gens = sorted(by_gen.keys())
    max_rows = max((len(v) for v in by_gen.values()), default=1)
    col_step = 200
    row_step = 90
    pad_x, pad_y = 100, 62
    width = max(680, pad_x * 2 + max(len(sorted_gens) - 1, 0) * col_step)
    height = max(250, pad_y * 2 + max(max_rows - 1, 0) * row_step)

    coords: dict[str, tuple[float, float]] = {}
    for col_idx, gen in enumerate(sorted_gens):
        col_nodes = by_gen[gen]
        x = pad_x + col_idx * col_step
        col_height = (len(col_nodes) - 1) * row_step
        start_y = (height - col_height) / 2.0
        for row_idx, node in enumerate(col_nodes):
            nid = str(node.get("id") or node.get("skill_id") or f"n-{col_idx}-{row_idx}")
            coords[nid] = (x, start_y + row_idx * row_step)

    parts: list[str] = [
        f'<svg class="dna-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Skill DNA lineage graph">',
    ]
    for col_idx, gen in enumerate(sorted_gens):
        x = pad_x + col_idx * col_step
        parts.append(
            f'<text x="{x:.1f}" y="24" text-anchor="middle" fill="#a0afa0" '
            f'font-size="11" class="mono">GEN {gen}</text>'
        )

    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("source") or edge.get("from") or "")
        dst = str(edge.get("target") or edge.get("to") or "")
        if src not in coords or dst not in coords:
            continue
        x1, y1 = coords[src]
        x2, y2 = coords[dst]
        mx = (x1 + x2) / 2.0
        parts.append(
            f'<path class="dna-edge" data-src="{_esc(src)}" data-dst="{_esc(dst)}" '
            f'd="M {x1:.1f},{y1:.1f} C {mx:.1f},{y1:.1f} {mx:.1f},{y2:.1f} {x2:.1f},{y2:.1f}" '
            'fill="none" stroke="#4a5e4a" stroke-width="1.8" />'
        )

    color_map = {"green": "#b6f56e", "amber": "#efbc79", "coral": "#f1a092"}
    for col_idx, gen in enumerate(sorted_gens):
        for row_idx, node in enumerate(by_gen[gen]):
            nid = str(node.get("id") or node.get("skill_id") or f"n-{col_idx}-{row_idx}")
            label = str(node.get("name") or node.get("title") or nid)
            short_label = label if len(label) <= 20 else label[:18] + ".."
            status = str(node.get("status") or "proposed").lower()
            tone = _status_color(status)
            hex_color = color_map[tone]
            x, y = coords[nid]
            pulse_cls = " dna-pulse" if tone == "green" else ""
            parts.append(
                f'<g class="dna-node" tabindex="0" role="button" '
                f'data-node-id="{_esc(nid)}" data-status="{_esc(status)}" '
                f'aria-label="{_esc(label)} ({_esc(status)})">'
                f'<circle class="dna-halo{pulse_cls}" cx="{x:.1f}" cy="{y:.1f}" r="22" '
                f'fill="{hex_color}" fill-opacity="0.14" stroke="{hex_color}" stroke-width="2" />'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{hex_color}" />'
                f'<text x="{x:.1f}" y="{y + 36:.1f}" text-anchor="middle" '
                f'fill="#eef3ea" font-size="11">{_esc(short_label)}</text>'
                "</g>"
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_trace_cards(traces: list[dict[str, Any]]) -> str:
    if not traces:
        return (
            '<div class="empty-state">'
            "No Failure &rarr; Reflection &rarr; Transfer traces recorded yet."
            "</div>"
        )
    cards: list[str] = []
    for tr in traces:
        tone = _status_color(tr.get("decision"))
        decision = _esc(tr.get("decision") or "unknown")
        skill_id = _esc(tr.get("skill_id") or "unspecified")
        skill_name = tr.get("skill_name")
        heading = f"{skill_id} — {_esc(skill_name)}" if skill_name else skill_id
        origin = _esc(tr.get("origin_task") or "missing")
        origin_cid = tr.get("origin_case_id")
        failure = _esc(tr.get("origin_failure") or "missing")
        hypothesis = _esc(tr.get("hypothesis") or "missing")
        evidence = _esc(tr.get("evidence") or "missing")
        transfer = _esc(tr.get("transfer_task") or "missing")
        transfer_cid = tr.get("transfer_case_id")
        reason = _esc(tr.get("reason") or "missing")
        family = tr.get("family")
        tags = tr.get("tags") or []
        speedup = _fmt_num(tr.get("speedup"), 3, "x")
        gain_num = _as_float_or_none(tr.get("gain_pct"))
        noise_num = _as_float_or_none(tr.get("noise_pct"))
        req_gain_num = _as_float_or_none(tr.get("required_gain_pct"))
        gain = _fmt_num(gain_num, 1, "%")
        noise = _fmt_num(noise_num, 1, "%")
        req_gain = _fmt_num(req_gain_num, 1, "%")
        base_ms = _fmt_ms(tr.get("baseline_ms"))
        cand_ms = _fmt_ms(tr.get("candidate_ms"))
        base_ok = tr.get("baseline_correct_count")
        cand_ok = tr.get("candidate_correct_count")
        reg_count = tr.get("regression_count")
        correctness_bits: list[str] = []
        if base_ok is not None or cand_ok is not None:
            correctness_bits.append(f"correct: {base_ok if base_ok is not None else '?'}→{cand_ok if cand_ok is not None else '?'}")
        if reg_count is not None:
            correctness_bits.append(f"regressions: {reg_count}")
        if tr.get("audit_status"):
            correctness_bits.append(f"audit: {tr['audit_status']}")
        correctness_line = " · ".join(correctness_bits) if correctness_bits else "missing"

        meta_pills = ""
        if family:
            meta_pills += f' <span class="pill">{_esc(family)}</span>'
        for t in tags[:4]:
            meta_pills += f' <span class="pill">{_esc(t)}</span>'

        denom = max(abs(gain_num or 0.0), abs(noise_num or 0.0), abs(req_gain_num or 0.0), 10.0)
        gain_w = min(100.0, (abs(gain_num or 0.0) / denom) * 100.0) if gain_num is not None else 0.0
        noise_w = min(100.0, (abs(noise_num or 0.0) / denom) * 100.0) if noise_num is not None else 0.0

        origin_label = f"{origin} ({_esc(origin_cid)})" if origin_cid else origin
        transfer_label = f"{transfer} ({_esc(transfer_cid)})" if transfer_cid else transfer
        gen_num = _as_int_or_none(tr.get("generation"))
        gen_tag = (
            f'<span class="gen-badge gen-badge-g{gen_num}">G{gen_num}</span> '
            if gen_num is not None
            else ""
        )

        cards.append(
            f'<article class="trace-card tone-{tone}">'
            f'<header class="trace-head">'
            f'<div class="trace-title mono">{gen_tag}{heading}{meta_pills}</div>'
            f'<span class="badge badge-{tone}">{decision}</span>'
            f'</header>'
            f'<div class="pipeline-strip">'
            f'<span class="step-chip">1. Origin <span class="mono">{origin_label}</span></span>'
            f'<span class="step-arrow">&rarr;</span>'
            f'<span class="step-chip">2. Reflection</span>'
            f'<span class="step-arrow">&rarr;</span>'
            f'<span class="step-chip">3. Proposal <span class="mono">{skill_id}</span></span>'
            f'<span class="step-arrow">&rarr;</span>'
            f'<span class="step-chip step-{tone}">4. Transfer <span class="mono">{transfer_label}</span></span>'
            f'</div>'
            f'<div class="trace-grid">'
            f'<div><span class="label">Baseline &rarr; Candidate Latency</span><div class="mono">{_esc(base_ms)} &rarr; {_esc(cand_ms)}</div></div>'
            f'<div><span class="label">Speedup / Gain / Noise (Req)</span>'
            f'<div class="mono">{_esc(speedup)} / {_esc(gain)} / {_esc(noise)} (req {_esc(req_gain)})</div></div>'
            f'<div><span class="label">Correctness &amp; Gate</span><div class="mono">{_esc(correctness_line)}</div></div>'
            f'<div class="noise-compare">'
            f'<span class="label">Gain vs Noise Floor</span>'
            f'<div class="bar-track" title="Gain %"><span class="bar-fill cand" style="width:{gain_w:.1f}%"></span></div>'
            f'<div class="bar-track" title="Noise %"><span class="bar-fill warn" style="width:{noise_w:.1f}%"></span></div>'
            f'</div>'
            f'</div>'
            f'<div class="trace-detail"><span class="label">Observation / Failure Context:</span> {failure}</div>'
            f'<div class="trace-detail"><span class="label">Hypothesis (unverified claim):</span> {hypothesis}</div>'
            f'<div class="trace-detail"><span class="label">Verified Evidence:</span> {evidence}</div>'
            f'<div class="trace-detail"><span class="label">Verdict Reason:</span> {reason}</div>'
            f'</article>'
        )
    return "\n".join(cards)


def _render_reflection_accordions(
    generations: list[dict[str, Any]], strategy_overrides: Any
) -> str:
    blocks: list[str] = []
    if not generations:
        blocks.append(
            '<div class="empty-state">No generation reflections recorded yet.</div>'
        )
    for g in generations:
        gen = g.get("generation")
        status = _esc(g.get("status") or "unknown")
        obs = g.get("observations") or []
        hyps = g.get("hypotheses") or []
        snap = _esc(g.get("snapshot_sha256") or "missing")
        obs_html = (
            "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in obs) + "</ul>"
            if obs
            else '<p class="muted">No observations recorded.</p>'
        )
        hyp_html = (
            "<ul>"
            + "".join(
                f'<li><span class="pill warn">unverified</span> {_esc(item)}</li>'
                for item in hyps
            )
            + "</ul>"
            if hyps
            else '<p class="muted">No hypotheses recorded.</p>'
        )
        imp = _as_int_or_none(g.get("incumbent_improved_count"))
        ret = _as_int_or_none(g.get("incumbent_retained_count"))
        prop_cnt = len(g.get("proposed_skills") or [])
        val_cnt = len(g.get("validated_skills") or [])
        rej_cnt = len(g.get("rejected_skills") or [])
        solved_g = _as_int_or_none(g.get("solved_tasks"))
        tot_g = _as_int_or_none(g.get("total_tasks"))
        summary_bits: list[str] = []
        if solved_g is not None and tot_g is not None:
            summary_bits.append(f"solved {solved_g}/{tot_g}")
        if imp is not None or ret is not None:
            summary_bits.append(f"incumbents: {imp if imp is not None else 0} improved / {ret if ret is not None else 0} retained")
        summary_bits.append(f"skills: {prop_cnt} proposed / {val_cnt} validated / {rej_cnt} rejected")
        meta_line = " · ".join(summary_bits)
        blocks.append(
            f'<details class="gen-accordion">'
            f'<summary><span class="gen-badge gen-badge-g{_esc(gen)}">G{_esc(gen)}</span> '
            f'<span class="mono">Generation {gen}</span> '
            f'<span class="badge badge-{_status_color(g.get("status"))}">{status}</span> '
            f'<span class="muted mono">{_esc(meta_line)}</span> '
            f'<span class="muted mono">snapshot: {snap[:12]}</span></summary>'
            f'<div class="accordion-body">'
            f'<h4>Observations</h4>{obs_html}'
            f'<h4>Hypotheses</h4>{hyp_html}'
            f'</div></details>'
        )

    if strategy_overrides:
        override_json = json.dumps(strategy_overrides, indent=2, ensure_ascii=True)
        blocks.append(
            '<details class="gen-accordion">'
            '<summary><span class="mono">Evolved Strategy Overrides</span> '
            '<span class="badge badge-amber">strategy_overrides.json</span></summary>'
            f'<div class="accordion-body"><pre class="code-box">{_esc(override_json)}</pre></div>'
            '</details>'
        )
    return "\n".join(blocks)


def _render_budget_panel(budget: dict[str, Any]) -> str:
    day3_gpu = _as_float_or_none(budget.get("day3_gpu_seconds"))
    day3_limit = _as_float_or_none(budget.get("day3_gpu_limit_seconds")) or DAY3_GPU_LIMIT_SECONDS
    global_limit = _as_float_or_none(budget.get("global_gpu_limit_seconds")) or GLOBAL_GPU_LIMIT_SECONDS
    base_gpu = _as_float_or_none(budget.get("baseline_gpu_settled_seconds"))
    total_gpu = None
    if day3_gpu is not None or base_gpu is not None:
        total_gpu = (day3_gpu or 0.0) + (base_gpu or 0.0)

    d3_pct = min(100.0, ((day3_gpu or 0.0) / day3_limit) * 100.0) if day3_gpu is not None else 0.0
    gl_pct = min(100.0, ((total_gpu or 0.0) / global_limit) * 100.0) if total_gpu is not None else 0.0

    day3_cost = _as_float_or_none(budget.get("day3_cost_usd"))
    live_cost = _as_float_or_none(budget.get("live_cost_usd"))
    cost_label = (
        f"${day3_cost:.4f} (recorded)"
        if day3_cost is not None
        else (f"${live_cost:.4f} (checkpoint sum)" if live_cost is not None else "missing")
    )

    in_tok = _fmt_int(budget.get("live_input_tokens"))
    out_tok = _fmt_int(budget.get("live_output_tokens"))
    cr_tok = _fmt_int(budget.get("live_cached_input_tokens"))
    cw_tok = _fmt_int(budget.get("live_cache_write_tokens"))
    tot_tok = _fmt_int(budget.get("day3_total_tokens") or budget.get("live_total_tokens"))
    base_tok = _fmt_int(budget.get("baseline_total_tokens"))

    return (
        '<div class="budget-grid">'
        '<div class="budget-card">'
        '<div class="label">Day 3 GPU Time vs 3.5h Ceiling</div>'
        f'<div class="budget-val mono">{_esc(_fmt_duration(day3_gpu))} / {_esc(_fmt_duration(day3_limit))}</div>'
        f'<div class="bar-track bar-lg"><span class="bar-fill cand" style="width:{d3_pct:.1f}%"></span></div>'
        f'<div class="micro">{d3_pct:.1f}% of Day 3 ceiling ({_esc(_fmt_num(day3_gpu, 1, "s"))})</div>'
        '</div>'
        '<div class="budget-card">'
        '<div class="label">Cumulative GPU vs 18h Soft Cap</div>'
        f'<div class="budget-val mono">{_esc(_fmt_duration(total_gpu))} / {_esc(_fmt_duration(global_limit))}</div>'
        f'<div class="bar-track bar-lg"><span class="bar-fill teal" style="width:{gl_pct:.1f}%"></span></div>'
        f'<div class="micro">Gen 0 baseline: {_esc(_fmt_duration(base_gpu))} &middot; {_esc(f"{gl_pct:.1f}%")}</div>'
        '</div>'
        '<div class="budget-card">'
        '<div class="label">Inference Cost &amp; Tokens</div>'
        f'<div class="budget-val mono">{_esc(cost_label)}</div>'
        f'<div class="micro mono">Day 3 total: {_esc(tot_tok)} &middot; Gen 0: {_esc(base_tok)}</div>'
        f'<div class="micro mono">in: {_esc(in_tok)} &middot; out: {_esc(out_tok)} &middot; cache R/W: {_esc(cr_tok)}/{_esc(cw_tok)}</div>'
        '</div>'
        '</div>'
    )


def render_day3_report(
    summary: dict[str, Any], output_path: Path | str
) -> dict[str, Any]:
    """Render standalone dark-control-room HTML report atomically."""
    out_path = Path(output_path)
    safe_summary = _sanitize_for_report(summary)
    generations: list[dict[str, Any]] = safe_summary.get("generations") or []
    baseline = safe_summary.get("baseline_gen0")
    tasks_matrix: list[dict[str, Any]] = safe_summary.get("tasks_matrix") or []
    incumbents: dict[str, dict[str, Any]] = safe_summary.get("incumbents") or {}
    strategy_overrides = safe_summary.get("strategy_overrides")
    live_progress: dict[str, Any] = safe_summary.get("live_progress") or {}
    skill_dna = safe_summary.get("skill_dna") or {
        "counts": {},
        "nodes": [],
        "edges": [],
        "diffs": {},
    }
    traces: list[dict[str, Any]] = safe_summary.get("traces") or []
    budget = safe_summary.get("budget") or {}
    counts = skill_dna.get("counts") or {}
    if isinstance(counts.get("by_status"), dict):
        counts_flat = counts["by_status"]
    else:
        counts_flat = counts
    diffs = skill_dna.get("diffs") or {}

    completed_gens = sum(
        1 for g in generations if str(g.get("status", "")).lower() == "completed"
    )
    active_gen = live_progress.get("active_gen")
    gen_ckpts = _as_int_or_none(live_progress.get("generated_checkpoints")) or 0
    err_ckpts = _as_int_or_none(live_progress.get("error_checkpoints")) or 0
    expected_ckpts = _as_int_or_none(live_progress.get("expected_per_gen")) or EXPECTED_CHECKPOINTS_PER_GEN
    has_snapshot = bool(live_progress.get("has_snapshot"))

    if err_ckpts > 0 and gen_ckpts == 0:
        status_pill_cls, status_pill_text, banner_cls = "fail", "STATUS: ERROR", "err"
    elif generations and completed_gens == len(generations) and has_snapshot:
        status_pill_cls, status_pill_text, banner_cls = "ok", "STATUS: COMPLETE", "ok"
    elif generations:
        status_pill_cls, status_pill_text, banner_cls = "warn", "STATUS: LIVE / IN PROGRESS", ""
    else:
        status_pill_cls, status_pill_text, banner_cls = "warn", "STATUS: INITIALIZING", ""

    prog_pct = min(100.0, ((gen_ckpts + err_ckpts) / max(expected_ckpts, 1)) * 100.0)
    if generations:
        banner_title = (
            f"Generation {active_gen} checkpoint progress: "
            f"{gen_ckpts}/{expected_ckpts} generated"
            + (f" ({err_ckpts} error)" if err_ckpts else "")
            + (" · snapshot sealed" if has_snapshot else " · snapshot pending")
        )
    else:
        banner_title = "No generation directories discovered yet — run recursor evolve to begin."

    gen0_rate = (
        _as_float_or_none(baseline.get("task_solve_rate"))
        if isinstance(baseline, dict)
        else None
    )
    gen0_total = (
        _as_int_or_none(baseline.get("total_tasks"))
        if isinstance(baseline, dict)
        else None
    )

    best_delta_str = "missing"
    if gen0_rate is not None and gen0_total and gen0_total > 0:
        best_gen_rate: float | None = None
        for g in generations:
            solved = _as_int_or_none(g.get("solved_tasks"))
            if solved is not None:
                r = solved / gen0_total
                if best_gen_rate is None or r > best_gen_rate:
                    best_gen_rate = r
        if best_gen_rate is not None:
            delta_pp = (best_gen_rate - gen0_rate) * 100.0
            best_delta_str = f"{delta_pp:+.1f} pp"

    evolved_wins = sum(1 for inc in incumbents.values() if inc.get("is_evolved_win"))
    combined_solved = _as_int_or_none(safe_summary.get("combined_incumbents_solved"))
    combined_total = _as_int_or_none(safe_summary.get("combined_incumbents_total"))
    combined_label = (
        f"{combined_solved}/{combined_total} combined"
        if combined_solved is not None and combined_total is not None
        else f"{len(incumbents)} tracked tasks"
    )
    gen0_solved = (
        _as_int_or_none(baseline.get("solved_tasks"))
        if isinstance(baseline, dict)
        else None
    )
    gen_solve_parts: list[str] = []
    if gen0_solved is not None and gen0_total is not None:
        gen_solve_parts.append(f"Gen 0: {gen0_solved}/{gen0_total}")
    for g in generations:
        gs = _as_int_or_none(g.get("solved_tasks"))
        gt = _as_int_or_none(g.get("total_tasks")) or gen0_total
        if gs is not None and gt is not None:
            gen_solve_parts.append(f"Gen {g.get('generation')}: {gs}/{gt}")
    if combined_solved is not None and combined_total is not None:
        gen_solve_parts.append(f"Combined Incumbents: {combined_solved}/{combined_total}")
    combined_summary_line = " · ".join(gen_solve_parts) if gen_solve_parts else "fastest audit-clean kernel per task"

    validated_count = _as_int_or_none(counts_flat.get("validated"))
    if validated_count is None:
        validated_count = _as_int_or_none(counts_flat.get("promoted"))
    if validated_count is None and generations:
        val_set = {
            sid for g in generations for sid in (g.get("validated_skills") or [])
        }
        validated_count = len(val_set)

    rejected_count = _as_int_or_none(counts_flat.get("rejected"))
    if rejected_count is None and generations:
        rej_set = {
            sid for g in generations for sid in (g.get("rejected_skills") or [])
        }
        rejected_count = len(rej_set)

    speedup_candidates = [
        _as_float_or_none(g.get("geomean_speedup")) for g in generations
    ]
    speedup_candidates = [s for s in speedup_candidates if s is not None]
    peak_speedup = max(speedup_candidates) if speedup_candidates else None

    billed_cost = _as_float_or_none(budget.get("day3_cost_usd"))
    live_cost = _as_float_or_none(budget.get("live_cost_usd"))
    cost_kpi_val = (
        f"${billed_cost:.4f}"
        if billed_cost is not None
        else (f"${live_cost:.4f}" if live_cost is not None else "missing")
    )
    cost_kpi_sub = (
        "billed Day 3"
        if billed_cost is not None
        else ("live ckpt sum" if live_cost is not None else "GPU: " + _fmt_num(budget.get("day3_gpu_seconds"), 1, "s"))
    )

    node_gen_map: dict[str, int] = {}
    for n in skill_dna.get("nodes") or []:
        if isinstance(n, dict):
            nid = _as_str_or_none(n.get("id") or n.get("skill_id"))
            ng = _as_int_or_none(n.get("generation", n.get("gen")))
            if nid and ng is not None:
                node_gen_map[nid] = ng
    diff_opt_parts: list[str] = []
    for sid in sorted(diffs.keys()):
        gen_prefix = ""
        if sid in node_gen_map:
            gen_prefix = f"[G{node_gen_map[sid]}] "
        elif sid.startswith("gen") and len(sid) > 3 and sid[3].isdigit():
            m = re.match(r"^gen(\d+)", sid)
            if m:
                gen_prefix = f"[G{m.group(1)}] "
        diff_opt_parts.append(
            f'<option value="{_esc(sid)}">{_esc(gen_prefix + sid)}</option>'
        )
    diff_options_html = "".join(diff_opt_parts)
    if not diff_options_html:
        diff_options_html = '<option value="">No CUDA diffs recorded</option>'

    embedded_payload = _safe_json_for_html(
        {
            "summary": safe_summary,
            "skill_dna": skill_dna,
            "nodes": skill_dna.get("nodes") or [],
            "diffs": diffs,
            "baseline_gen0": baseline,
            "generations": generations,
        }
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RECURSOR Day 03 — Evolution &amp; Skill DNA</title>
<style>
:root{{color-scheme:dark;--bg:#111611;--panel:#191f19;--panel2:#1f271f;--line:#303e30;--green:#b6f56e;--teal:#6be5c4;--amber:#efbc79;--red:#f1a092;--muted:#a0afa0;--text:#eef3ea;--mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;--sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{background:radial-gradient(ellipse 80% 45% at 50% -10%,rgba(182,245,110,.065),transparent 65%),var(--bg);color:var(--text);font:15px/1.55 var(--sans);margin:0;font-variant-numeric:tabular-nums}}
main{{max-width:1360px;margin:auto;padding:34px 24px 68px}}
h1{{font-size:clamp(2.35rem,5.8vw,4.4rem);line-height:1;letter-spacing:-.06em;margin:8px 0;color:var(--green)}}
h2{{font-size:1.22rem;letter-spacing:-.02em;margin:0 0 10px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}}
.eyebrow{{font:12px var(--mono);letter-spacing:.12em;color:var(--green);text-transform:uppercase}}
.muted,p{{color:var(--muted)}}
.mono{{font-family:var(--mono);font-variant-numeric:tabular-nums}}
.micro{{font-size:11px;color:var(--muted)}}
.green{{color:var(--green)}}
.teal{{color:var(--teal)}}
.amber{{color:var(--amber)}}
.coral,.red{{color:var(--red)}}
.toolbar{{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:12px 0}}
button,select,input{{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:7px 11px;font:12.5px var(--mono)}}
button{{cursor:pointer}}
button:hover,button.active{{border-color:var(--green);color:var(--green)}}
.nav-pill{{display:inline-block;padding:6px 11px;border:1px solid var(--line);border-radius:6px;background:var(--panel2);color:var(--muted);text-decoration:none;font:12.5px var(--mono)}}
.nav-pill:hover{{border-color:var(--green);color:var(--green)}}
.jumpbar{{position:sticky;top:0;z-index:20;display:flex;flex-wrap:wrap;gap:6px;padding:10px 14px;margin:16px 0 18px;background:rgba(17,22,17,.92);backdrop-filter:blur(8px);border:1px solid var(--line);border-radius:8px;font:12px var(--mono)}}
.jumpbar a{{color:var(--muted);text-decoration:none;padding:4px 9px;border-radius:5px}}
.jumpbar a:hover{{background:var(--panel2);color:var(--green)}}
.banner{{border:1px solid var(--line);border-left:4px solid var(--amber);background:var(--panel2);padding:12px 16px;border-radius:6px;margin:14px 0}}
.banner.ok{{border-left-color:var(--green)}}
.banner.err{{border-left-color:var(--red)}}
.prog-track{{height:8px;background:#111611;border:1px solid #263126;border-radius:999px;margin-top:8px;overflow:hidden}}
.prog-fill{{height:100%;background:linear-gradient(90deg,#62a82e,var(--green));transition:width .3s ease}}
.prog-fill.warn{{background:linear-gradient(90deg,#b78038,var(--amber))}}
.prog-fill.err{{background:linear-gradient(90deg,#a6463f,var(--red))}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:15px 16px}}
.card .k-label{{font:11px var(--mono);text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}}
.card strong{{font:600 24px var(--mono);display:block;color:var(--green);margin-top:4px;font-variant-numeric:tabular-nums}}
.card strong.amber{{color:var(--amber)}}
.card strong.coral{{color:var(--red)}}
.card strong.teal{{color:var(--teal)}}
.card .k-sub{{font:11px var(--mono);color:var(--muted);margin-top:3px}}
section.panel{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px;margin-bottom:18px;scroll-margin-top:68px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font:12.5px var(--mono)}}
th,td{{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600;white-space:nowrap}}
.task-id{{font-weight:700;color:var(--text)}}
.pill{{display:inline-block;padding:2px 7px;border-radius:999px;border:1px solid var(--line);font:11px var(--mono);color:var(--muted)}}
.pill.ok{{color:var(--green);border-color:#4b7430;background:#1d2b16}}
.pill.warn{{color:var(--amber);border-color:#6d5127;background:#292113}}
.pill.fail{{color:var(--red);border-color:#743630;background:#2c1816}}
.pill.pill-hard{{color:#f2c97d}}
.hm-cell{{min-width:190px;border-left:1px solid var(--line)}}
.gen-history-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}
.gen-card{{background:var(--panel2);border:1px solid var(--line);border-top:3px solid var(--line);border-radius:8px;padding:13px 14px;display:flex;flex-direction:column;gap:10px}}
.gen-card-base{{border-top-color:#5f745f}}
.gen-card-done{{border-top-color:var(--green)}}
.gen-card-live{{border-top-color:var(--amber)}}
.gen-card-err{{border-top-color:var(--red)}}
.gen-card-head{{display:flex;justify-content:space-between;align-items:center;gap:8px}}
.gen-card-title{{font-weight:700;font-size:14px;color:var(--text)}}
.gen-card-metrics{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}}
.gen-card-metrics .label{{display:block;font:10px var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.05em}}
.gen-card-metrics strong{{font-size:13.5px;color:var(--text);display:block;margin-top:1px}}
.gen-card-foot{{border-top:1px solid #263126;padding-top:6px;color:var(--muted)}}
.gen-stack{{display:flex;flex-direction:column;gap:4px}}
.gen-stack-row{{display:grid;grid-template-columns:auto minmax(0,1fr) auto;align-items:center;gap:6px;padding:2px 5px;border-radius:4px;font-size:11px;background:rgba(17,22,17,.55);border:1px solid rgba(48,62,48,.55)}}
.gen-stack-row.grow-win{{background:rgba(182,245,110,.14);border-color:rgba(182,245,110,.38);color:var(--green)}}
.gen-stack-row.grow-correct{{background:rgba(107,229,196,.11);border-color:rgba(107,229,196,.30);color:var(--teal)}}
.gen-stack-row.grow-generated{{background:rgba(182,245,110,.07);border-color:rgba(182,245,110,.22);color:var(--green)}}
.gen-stack-row.grow-incorrect{{background:rgba(239,188,121,.10);border-color:rgba(239,188,121,.28);color:var(--amber)}}
.gen-stack-row.grow-fail{{background:rgba(241,160,146,.12);border-color:rgba(241,160,146,.32);color:var(--red)}}
.gen-stack-row.grow-pending{{color:var(--muted)}}
.gen-stack-row.is-dim{{opacity:.45}}
.gen-stack-main{{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.gen-stack-det{{font-size:10px;color:var(--muted);white-space:nowrap}}
.gen-badge{{display:inline-block;padding:1px 5px;border-radius:4px;font:700 10px var(--mono);background:#111611;border:1px solid var(--line);color:var(--text);line-height:1.25}}
.gen-badge-g0{{color:var(--muted);border-color:#445244}}
.gen-badge-g1{{color:var(--teal);border-color:rgba(107,229,196,.45);background:rgba(107,229,196,.08)}}
.gen-badge-g2{{color:var(--green);border-color:rgba(182,245,110,.45);background:rgba(182,245,110,.08)}}
.gen-badge-g3{{color:var(--amber);border-color:rgba(239,188,121,.45);background:rgba(239,188,121,.08)}}
.hm-top{{display:flex;justify-content:space-between;align-items:center;font-weight:700;gap:6px}}
.hm-sub{{font-size:11px;color:var(--muted);margin-top:3px}}
.hm-g0{{font-size:10.5px;color:#8fa08f;margin-top:2px}}
.cell-win{{background:rgba(182,245,110,.15)}}.cell-win .hm-top{{color:var(--green)}}
.cell-correct{{background:rgba(107,229,196,.10)}}.cell-correct .hm-top{{color:var(--teal)}}
.cell-generated{{background:rgba(182,245,110,.06)}}.cell-generated .hm-top{{color:var(--green)}}
.cell-incorrect{{background:rgba(239,188,121,.10)}}.cell-incorrect .hm-top{{color:var(--amber)}}
.cell-fail{{background:rgba(241,160,146,.12)}}.cell-fail .hm-top{{color:var(--red)}}
.cell-pending{{background:rgba(160,175,160,.05)}}
.rank-tag{{background:#111611;border:1px solid var(--line);padding:1px 5px;border-radius:4px;font-size:10px;color:var(--green)}}
.cell-bar{{height:4px;background:#111611;border-radius:2px;margin-top:5px;overflow:hidden}}
.cell-bar span{{display:block;height:100%;background:var(--green)}}
.cell-bar-muted span{{background:#596b59}}
.bar-cell{{min-width:160px}}
.bar-track{{height:8px;background:#111611;border-radius:4px;margin:3px 0;overflow:hidden;border:1px solid #263126}}
.bar-lg{{height:10px;margin:6px 0}}
.bar-fill{{display:block;height:100%}}
.bar-fill.ref{{background:var(--muted)}}
.bar-fill.cand{{background:var(--green)}}
.bar-fill.teal{{background:var(--teal)}}
.bar-fill.warn{{background:var(--amber)}}
.seg-group{{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}}
.seg-btn{{border:0;border-right:1px solid var(--line);border-radius:0;padding:6px 11px;font:12px var(--mono)}}
.seg-btn:last-child{{border-right:0}}
.seg-btn.active{{background:#1d2b16;color:var(--green)}}
.chart-svg,.dna-svg{{width:100%;height:auto;display:block}}
.dna-layout{{display:grid;grid-template-columns:minmax(0,2fr) minmax(270px,1fr);gap:14px;align-items:start}}
@media(max-width:860px){{.dna-layout{{grid-template-columns:1fr}}}}
.dna-canvas{{background:#111611;border:1px solid var(--line);border-radius:8px;padding:10px;overflow-x:auto}}
.dna-inspector{{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:14px;font-size:13px}}
.dna-node{{cursor:pointer;outline:none;transition:opacity .2s}}
.dna-node.dimmed{{opacity:.18}}
.dna-node:focus .dna-halo,.dna-node:hover .dna-halo{{stroke-width:3.2}}
@keyframes dnaDash{{from{{stroke-dashoffset:24}}to{{stroke-dashoffset:0}}}}
.dna-edge{{stroke-dasharray:6 6;animation:dnaDash 1.8s linear infinite}}
@keyframes dnaPulse{{0%,100%{{fill-opacity:.14}}50%{{fill-opacity:.30}}}}
.dna-pulse{{animation:dnaPulse 2.4s ease-in-out infinite}}
.diff-view{{background:#111611;border:1px solid var(--line);border-radius:8px;font:12px/1.48 var(--mono);overflow:auto;max-height:460px}}
.diff-line{{display:grid;grid-template-columns:46px 1fr;padding:0 8px;white-space:pre}}
.diff-ln{{color:#6b7d6b;user-select:none;text-align:right;padding-right:10px}}
.diff-add{{background:rgba(182,245,110,.14);color:var(--green)}}
.diff-del{{background:rgba(241,160,146,.12);color:var(--red)}}
.diff-hunk{{background:rgba(239,188,121,.08);color:var(--amber)}}
.diff-sbs{{display:grid;grid-template-columns:1fr 1fr;gap:0}}
.diff-sbs-col{{border-right:1px solid var(--line);min-width:0}}
.diff-sbs-col:last-child{{border-right:0}}
.diff-sbs-head{{padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--line);color:var(--muted);font-size:11px;text-transform:uppercase}}
.diff-sbs-row{{display:grid;grid-template-columns:38px 1fr;padding:0 6px;white-space:pre;min-height:1.45em}}
.trace-list{{display:grid;gap:12px}}
.trace-card{{background:var(--panel2);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:8px;padding:14px}}
.trace-card.tone-green{{border-left-color:var(--green)}}
.trace-card.tone-amber{{border-left-color:var(--amber)}}
.trace-card.tone-coral{{border-left-color:var(--red)}}
.trace-head{{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px}}
.trace-title{{font-weight:700;font-size:13.5px}}
.pipeline-strip{{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:10px;font-size:11.5px}}
.step-chip{{background:#111611;border:1px solid var(--line);border-radius:5px;padding:2px 8px;color:var(--text)}}
.step-chip.step-green{{border-color:#4b7430;color:var(--green)}}
.step-chip.step-coral{{border-color:#743630;color:var(--red)}}
.step-chip.step-amber{{border-color:#6d5127;color:var(--amber)}}
.step-arrow{{color:var(--muted)}}
.trace-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:8px;font-size:12.5px}}
.trace-grid .label,.trace-detail .label,.budget-card .label{{color:var(--muted);font:10.5px var(--mono);text-transform:uppercase;letter-spacing:.06em;display:block;margin-bottom:2px}}
.trace-detail{{font-size:12.5px;margin-top:4px}}
.badge{{font:11px var(--mono);padding:2px 8px;border-radius:999px;border:1px solid var(--line);text-transform:uppercase;letter-spacing:.05em}}
.badge-green{{color:var(--green);border-color:#4b7430;background:#1d2b16}}
.badge-amber{{color:var(--amber);border-color:#6d5127;background:#292113}}
.badge-coral{{color:var(--red);border-color:#743630;background:#2c1816}}
details.gen-accordion{{background:var(--panel2);border:1px solid var(--line);border-radius:6px;margin-bottom:8px}}
details.gen-accordion summary{{cursor:pointer;padding:10px 14px;display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-size:13px}}
.accordion-body{{padding:0 16px 14px;border-top:1px solid var(--line);font-size:13px}}
.accordion-body h4{{margin:10px 0 4px;color:var(--muted);font:11px var(--mono);text-transform:uppercase}}
.code-box{{margin:8px 0 0;padding:10px;background:#111611;border:1px solid #263126;border-radius:5px;overflow:auto;font:12px/1.45 var(--mono);max-height:300px}}
.budget-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}
.budget-card{{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:14px}}
.budget-val{{font-size:18px;font-weight:700;color:var(--text);margin:4px 0}}
.empty-state{{padding:18px;color:var(--muted);font:12.5px var(--mono);text-align:center;border:1px dashed var(--line);border-radius:8px}}
footer{{margin-top:32px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font:11.5px var(--mono);display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px}}
a{{color:var(--green)}}
</style>
</head>
<body>
<main>
  <header id="overview">
    <div class="eyebrow">DAY 03 / SKILL EVOLUTION &amp; MEMORY</div>
    <h1>RECURSOR EVOLUTION</h1>
    <p>Cross-task CUDA skill synthesis, transfer validation gates, unified/side-by-side diffs, and verified incumbent tracking vs Gen 0 baseline.</p>
    <div class="toolbar">
      <span class="pill {status_pill_cls}">{_esc(status_pill_text)}</span>
      <span class="pill">Model: claude-haiku-5-5 (anthropic)</span>
      <button type="button" id="download-summary-btn">Download summary.json</button>
      <button type="button" id="download-dna-btn">Download skill-dna.json</button>
      {_render_nav(out_path)}
    </div>
    <div class="micro mono">run_dir: {_esc(safe_summary.get("run_dir"))} &middot; generated: {_esc(safe_summary.get("generated_at"))}</div>
  </header>

  <nav class="jumpbar" aria-label="Sections">
    <a href="#overview">Overview</a>
    <a href="#gen-history">Generations</a>
    <a href="#matrix">Task Matrix</a>
    <a href="#progression">Progression</a>
    <a href="#incumbents">Incumbents</a>
    <a href="#skill-dna">Skill DNA</a>
    <a href="#diff-lab">Diff Lab</a>
    <a href="#traces">Traces</a>
    <a href="#reflections">Reflections</a>
    <a href="#budget">Budget</a>
  </nav>

  <div class="banner {banner_cls}">
    <strong>{_esc(banner_title)}</strong>
    <div class="prog-track"><div class="prog-fill {status_pill_cls if status_pill_cls != 'ok' else ''}" style="width:{prog_pct:.1f}%"></div></div>
  </div>

  <section class="grid" aria-label="Key metrics">
    <div class="card"><div class="k-label">Generations Completed</div><strong>{completed_gens}</strong><div class="k-sub">{len(generations)} discovered</div></div>
    <div class="card"><div class="k-label">Live Checkpoints</div><strong class="teal">{gen_ckpts}/{expected_ckpts}</strong><div class="k-sub">{err_ckpts} error &middot; G{active_gen if active_gen is not None else "—"}</div></div>
    <div class="card"><div class="k-label">Best Solve &Delta; vs Gen 0</div><strong class="{"green" if best_delta_str.startswith("+") else ""}">{_esc(best_delta_str)}</strong><div class="k-sub">Gen 0: {_esc(_fmt_pct(gen0_rate))}</div></div>
    <div class="card"><div class="k-label">Verified Incumbent Wins</div><strong class="green">{evolved_wins}</strong><div class="k-sub">{_esc(combined_label)}</div></div>
    <div class="card"><div class="k-label">Validated Skills</div><strong class="green">{_esc(_fmt_int(validated_count))}</strong><div class="k-sub">promoted mutations</div></div>
    <div class="card"><div class="k-label">Rejected Mutations</div><strong class="coral">{_esc(_fmt_int(rejected_count))}</strong><div class="k-sub">failed gate / transfer</div></div>
    <div class="card"><div class="k-label">Peak Speedup</div><strong class="amber">{_esc(_fmt_num(peak_speedup, 3, "x"))}</strong><div class="k-sub">Gen 0: {_esc(_fmt_num(baseline.get("geomean_best_speedup") if isinstance(baseline, dict) else None, 3, "x"))}</div></div>
    <div class="card"><div class="k-label">Total Billed / Cost</div><strong>{_esc(cost_kpi_val)}</strong><div class="k-sub">{_esc(cost_kpi_sub)}</div></div>
  </section>

  <section class="panel" id="gen-history">
    <h2><span>Generation History</span><span class="micro">Gen 0 baseline + all {len(generations)} Day 3 generation(s) side-by-side</span></h2>
    {_render_generation_cards(generations, baseline if isinstance(baseline, dict) else None)}
  </section>

  <section class="panel" id="matrix">
    <h2><span>12 &times; 3 Task-by-Strategy Evolution Matrix</span><span class="micro">Gen 0 baseline + every Day 3 generation (stacked in All Gens view)</span></h2>
    {_render_task_matrix(tasks_matrix, generations)}
  </section>

  <section class="panel" id="progression">
    <h2><span>Generation Progression</span><span class="micro">interactive metric view vs Gen 0 reference</span></h2>
    {_render_progression_svg(generations, baseline if isinstance(baseline, dict) else None)}
  </section>

  <section class="panel" id="incumbents">
    <h2><span>Verified Incumbents Leaderboard</span><span class="micro">{_esc(combined_summary_line)}</span></h2>
    {_render_incumbents_table(incumbents)}
  </section>

  <section class="panel" id="skill-dna">
    <h2><span>Interactive Skill DNA Lineage Graph</span><span class="micro"><span class="green">&#9679;</span> validated &nbsp;<span class="amber">&#9679;</span> proposed/exp &nbsp;<span class="coral">&#9679;</span> rejected</span></h2>
    <div class="toolbar">
      <div class="seg-group" role="group" aria-label="Filter Skill DNA">
        <button type="button" class="seg-btn active" data-dna-filter="all">All</button>
        <button type="button" class="seg-btn" data-dna-filter="validated">Validated</button>
        <button type="button" class="seg-btn" data-dna-filter="experimental">Experimental</button>
        <button type="button" class="seg-btn" data-dna-filter="proposed">Proposed</button>
        <button type="button" class="seg-btn" data-dna-filter="rejected">Rejected</button>
      </div>
    </div>
    <div class="dna-layout">
      <div class="dna-canvas">{_render_dna_svg(skill_dna)}</div>
      <aside class="dna-inspector" id="dna-inspector">
        <div class="micro mono">NODE INSPECTOR</div>
        <div id="dna-inspector-body" class="muted" style="margin-top:8px">Click or focus any Skill DNA node to inspect tags, origin/transfer task, failure conditions, hypotheses vs verified evidence, and linked CUDA diff.</div>
      </aside>
    </div>
  </section>

  <section class="panel" id="diff-lab">
    <h2><span>CUDA Diff Lab</span><span class="micro">Unified &amp; Side-by-Side inspector</span></h2>
    <div class="toolbar">
      <label for="diff-select" class="micro">Skill:</label>
      <select id="diff-select">{diff_options_html}</select>
      <div class="seg-group" role="group" aria-label="Diff view mode">
        <button type="button" class="seg-btn active" data-diff-mode="unified">Unified</button>
        <button type="button" class="seg-btn" data-diff-mode="sbs">Side-by-Side</button>
      </div>
      <button type="button" id="copy-diff-btn">Copy Diff</button>
    </div>
    <div id="diff-view" class="diff-view">Select a skill to inspect its CUDA diff.</div>
  </section>

  <section class="panel" id="traces">
    <h2><span>Failure &rarr; Reflection &rarr; Proposal &rarr; Transfer Traces</span><span class="micro">{len(traces)} trace(s)</span></h2>
    <div class="trace-list">{_render_trace_cards(traces)}</div>
  </section>

  <section class="panel" id="reflections">
    <h2><span>Reflections &amp; Strategy Overrides</span><span class="micro">per generation</span></h2>
    {_render_reflection_accordions(generations, strategy_overrides)}
  </section>

  <section class="panel" id="budget">
    <h2><span>Budget &amp; Telemetry</span><span class="micro">explicit missing for unreported fields</span></h2>
    {_render_budget_panel(budget)}
  </section>

  <footer>
    <span>RECURSOR Day 3 Evolution Report &middot; schema v{SCHEMA_VERSION}</span>
    <span>Self-contained dark control room &middot; zero external dependencies</span>
  </footer>
</main>
<script>
(function() {{
  const payload = {embedded_payload};

  function downloadJson(obj, filename) {{
    const blob = new Blob([JSON.stringify(obj, null, 2) + "\\n"], {{type: "application/json"}});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
  }}
  const dlSum = document.getElementById("download-summary-btn");
  if (dlSum) dlSum.addEventListener("click", function() {{ downloadJson(payload.summary, "summary.json"); }});
  const dlDna = document.getElementById("download-dna-btn");
  if (dlDna) dlDna.addEventListener("click", function() {{ downloadJson(payload.skill_dna, "skill-dna.json"); }});

  // Matrix filtering (with generation pills: All Gens | Gen 1 | Gen 2 | ...)
  const mSearch = document.getElementById("matrix-search");
  const mFam = document.getElementById("matrix-family");
  const mDiff = document.getElementById("matrix-diff");
  const mStat = document.getElementById("matrix-status");
  const mCount = document.getElementById("matrix-count");
  let activeGenFilter = "all";
  function applyMatrixFilter() {{
    const q = (mSearch && mSearch.value || "").trim().toLowerCase();
    const f = mFam ? mFam.value : "";
    const d = mDiff ? mDiff.value : "";
    const s = mStat ? mStat.value : "";
    document.querySelectorAll(".gen-stack-row").forEach(function(gr) {{
      const g = gr.getAttribute("data-gen");
      if (activeGenFilter === "all") {{
        gr.style.display = "";
        gr.classList.remove("is-dim");
      }} else if (g === activeGenFilter) {{
        gr.style.display = "";
        gr.classList.remove("is-dim");
      }} else if (g === "0") {{
        gr.style.display = "";
        gr.classList.add("is-dim");
      }} else {{
        gr.style.display = "none";
      }}
    }});
    let shown = 0, total = 0;
    document.querySelectorAll(".matrix-row").forEach(function(tr) {{
      total++;
      const rowStat = (activeGenFilter === "all")
        ? (tr.dataset.statusAll || tr.dataset.status || "")
        : (tr.getAttribute("data-status-g" + activeGenFilter) || tr.dataset.status || "");
      const okQ = !q || (tr.dataset.task || "").includes(q) || (tr.dataset.title || "").includes(q);
      const okF = !f || tr.dataset.family === f;
      const okD = !d || tr.dataset.difficulty === d;
      const okS = !s || rowStat === s;
      const vis = okQ && okF && okD && okS;
      tr.style.display = vis ? "" : "none";
      if (vis) shown++;
    }});
    if (mCount) {{
      const genLabel = activeGenFilter === "all" ? "All Gens" : ("Gen " + activeGenFilter);
      mCount.textContent = shown + "/" + total + " tasks · " + genLabel;
    }}
  }}
  document.querySelectorAll("[data-gen-filter]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-gen-filter]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      activeGenFilter = btn.dataset.genFilter || "all";
      applyMatrixFilter();
    }});
  }});
  [mSearch, mFam, mDiff, mStat].forEach(function(el) {{
    if (el) el.addEventListener("input", applyMatrixFilter);
    if (el) el.addEventListener("change", applyMatrixFilter);
  }});
  applyMatrixFilter();

  // Interactive progression chart
  const progSvg = document.getElementById("prog-chart-svg");
  function buildPoints() {{
    const pts = [];
    const b = payload.baseline_gen0;
    const totalTasks = (b && typeof b.total_tasks === "number") ? b.total_tasks : null;
    if (b) {{
      pts.push({{
        label: "Gen 0", isBase: true,
        solve_rate: (typeof b.task_solve_rate === "number") ? b.task_solve_rate * 100 : null,
        valid: (typeof b.valid_candidates === "number") ? b.valid_candidates : null,
        beats_ref: (typeof b.tasks_beating_reference === "number") ? b.tasks_beating_reference : null,
        speedup: (typeof b.geomean_best_speedup === "number") ? b.geomean_best_speedup : b.overall_geomean_speedup
      }});
    }}
    (payload.generations || []).forEach(function(g) {{
      const sr = (typeof g.solved_tasks === "number" && totalTasks) ? (g.solved_tasks / totalTasks) * 100 : null;
      pts.push({{
        label: "Gen " + g.generation, isBase: false,
        solve_rate: sr,
        valid: (typeof g.valid === "number") ? g.valid : null,
        beats_ref: (typeof g.beats_ref === "number") ? g.beats_ref : null,
        speedup: (typeof g.geomean_speedup === "number") ? g.geomean_speedup : null
      }});
    }});
    return pts;
  }}
  function svgEl(tag, attrs, text) {{
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {{}}).forEach(function(k) {{ el.setAttribute(k, String(attrs[k])); }});
    if (text !== undefined) el.textContent = text;
    return el;
  }}
  function renderProg(metric) {{
    if (!progSvg) return;
    while (progSvg.firstChild) progSvg.removeChild(progSvg.firstChild);
    const pts = buildPoints();
    if (!pts.length) return;
    const W = 820, H = 260, pL = 56, pR = 28, pT = 24, pB = 40;
    const plotW = W - pL - pR, plotH = H - pT - pB;
    const vals = pts.map(function(p) {{ return p[metric]; }}).filter(function(v) {{ return typeof v === "number" && isFinite(v); }});
    const maxV = Math.max(metric === "solve_rate" ? 100 : (metric === "speedup" ? 1.5 : 1), ...vals, 0.1) * (metric === "solve_rate" ? 1 : 1.12);
    const fmt = function(v) {{
      if (v === null || v === undefined || !isFinite(v)) return "missing";
      if (metric === "solve_rate") return v.toFixed(1) + "%";
      if (metric === "speedup") return v.toFixed(2) + "x";
      return String(Math.round(v));
    }};
    for (let i = 0; i <= 4; i++) {{
      const y = pT + (plotH * i / 4);
      const gv = maxV * (1 - i / 4);
      progSvg.appendChild(svgEl("line", {{x1: pL, y1: y, x2: W - pR, y2: y, stroke: "#303e30", "stroke-dasharray": "3,4"}}));
      progSvg.appendChild(svgEl("text", {{x: pL - 8, y: y + 4, "text-anchor": "end", fill: "#a0afa0", "font-size": 11}}, fmt(gv)));
    }}
    const base = pts.find(function(p) {{ return p.isBase; }});
    if (base && typeof base[metric] === "number") {{
      const by = pT + plotH - (base[metric] / maxV) * plotH;
      progSvg.appendChild(svgEl("line", {{x1: pL, y1: by, x2: W - pR, y2: by, stroke: "#b6f56e", "stroke-opacity": "0.55", "stroke-dasharray": "6,4", "stroke-width": 1.5}}));
    }}
    const slotW = plotW / Math.max(pts.length, 1);
    const barW = Math.min(54, slotW * 0.52);
    pts.forEach(function(p, idx) {{
      const cx = pL + slotW * (idx + 0.5);
      const v = p[metric];
      if (typeof v === "number" && isFinite(v)) {{
        const bh = Math.max(2, (v / maxV) * plotH);
        const by = pT + plotH - bh;
        const rect = svgEl("rect", {{x: cx - barW / 2, y: by, width: barW, height: bh, rx: 4, fill: p.isBase ? "#465846" : "#b6f56e", "fill-opacity": p.isBase ? 0.85 : 0.88}});
        rect.appendChild(svgEl("title", {{}}, p.label + ": " + fmt(v)));
        progSvg.appendChild(rect);
        progSvg.appendChild(svgEl("text", {{x: cx, y: Math.max(pT + 10, by - 6), "text-anchor": "middle", fill: "#eef3ea", "font-size": 11}}, fmt(v)));
      }} else {{
        progSvg.appendChild(svgEl("text", {{x: cx, y: pT + plotH - 8, "text-anchor": "middle", fill: "#a0afa0", "font-size": 10}}, "missing"));
      }}
      progSvg.appendChild(svgEl("text", {{x: cx, y: H - 14, "text-anchor": "middle", fill: "#a0afa0", "font-size": 11}}, p.label));
    }});
  }}
  document.querySelectorAll("[data-prog-metric]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-prog-metric]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      renderProg(btn.dataset.progMetric);
    }});
  }});
  renderProg("solve_rate");

  // Skill DNA inspector & filter
  const nodeMap = Object.create(null);
  (payload.nodes || []).forEach(function(n) {{
    const id = n.id || n.skill_id;
    if (id !== undefined && id !== null) nodeMap[String(id)] = n;
  }});
  const inspectorBody = document.getElementById("dna-inspector-body");
  function showNode(id) {{
    const node = nodeMap[id];
    if (!node || !inspectorBody) return;
    inspectorBody.textContent = "";
    const dl = document.createElement("dl");
    dl.style.margin = "6px 0 0";
    Object.keys(node).forEach(function(k) {{
      const v = node[k];
      if (v === null || v === undefined) return;
      const dt = document.createElement("dt");
      dt.className = "micro mono";
      dt.style.marginTop = "7px";
      dt.style.textTransform = "uppercase";
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.className = "mono";
      dd.style.margin = "0";
      dd.style.wordBreak = "break-word";
      dd.textContent = Array.isArray(v) ? v.join(", ") : (typeof v === "object" ? JSON.stringify(v) : String(v));
      dl.appendChild(dt);
      dl.appendChild(dd);
    }});
    inspectorBody.appendChild(dl);
    const selectEl = document.getElementById("diff-select");
    if (selectEl && payload.diffs && Object.prototype.hasOwnProperty.call(payload.diffs, id)) {{
      selectEl.value = id;
      renderDiff();
    }}
  }}
  document.querySelectorAll(".dna-node").forEach(function(el) {{
    el.addEventListener("click", function() {{ showNode(el.getAttribute("data-node-id")); }});
    el.addEventListener("keydown", function(ev) {{
      if (ev.key === "Enter" || ev.key === " ") {{ ev.preventDefault(); showNode(el.getAttribute("data-node-id")); }}
    }});
  }});
  document.querySelectorAll("[data-dna-filter]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-dna-filter]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      const mode = btn.dataset.dnaFilter;
      document.querySelectorAll(".dna-node").forEach(function(n) {{
        const st = (n.dataset.status || "").toLowerCase();
        const match = mode === "all" || st === mode || (mode === "validated" && st === "promoted");
        n.classList.toggle("dimmed", !match);
      }});
    }});
  }});

  // CUDA Diff Lab (Unified + Side-by-Side + Copy)
  const diffSelect = document.getElementById("diff-select");
  const diffView = document.getElementById("diff-view");
  const copyBtn = document.getElementById("copy-diff-btn");
  let diffMode = "unified";
  function renderUnified(raw) {{
    let ln = 0;
    raw.split("\\n").forEach(function(line) {{
      const row = document.createElement("div");
      row.className = "diff-line";
      if (line.startsWith("+") && !line.startsWith("+++")) row.classList.add("diff-add");
      else if (line.startsWith("-") && !line.startsWith("---")) row.classList.add("diff-del");
      else if (line.startsWith("@@")) row.classList.add("diff-hunk");
      else ln++;
      const lnum = document.createElement("span");
      lnum.className = "diff-ln";
      lnum.textContent = (line.startsWith("@@") || line.startsWith("---") || line.startsWith("+++")) ? "" : String(ln || "");
      const code = document.createElement("span");
      code.textContent = line;
      row.appendChild(lnum);
      row.appendChild(code);
      diffView.appendChild(row);
    }});
  }}
  function renderSideBySide(raw) {{
    const grid = document.createElement("div");
    grid.className = "diff-sbs";
    const left = document.createElement("div"); left.className = "diff-sbs-col";
    const right = document.createElement("div"); right.className = "diff-sbs-col";
    const lh = document.createElement("div"); lh.className = "diff-sbs-head"; lh.textContent = "Before / Origin";
    const rh = document.createElement("div"); rh.className = "diff-sbs-head"; rh.textContent = "After / Evolved";
    left.appendChild(lh); right.appendChild(rh);
    let lnL = 0, lnR = 0;
    raw.split("\\n").forEach(function(line) {{
      if (line.startsWith("---") || line.startsWith("+++")) return;
      const lr = document.createElement("div"); lr.className = "diff-sbs-row";
      const rr = document.createElement("div"); rr.className = "diff-sbs-row";
      const lNum = document.createElement("span"); lNum.className = "diff-ln";
      const rNum = document.createElement("span"); rNum.className = "diff-ln";
      const lTxt = document.createElement("span");
      const rTxt = document.createElement("span");
      if (line.startsWith("@@")) {{
        lr.classList.add("diff-hunk"); rr.classList.add("diff-hunk");
        lTxt.textContent = line; rTxt.textContent = line;
      }} else if (line.startsWith("-")) {{
        lnL++; lNum.textContent = String(lnL); lTxt.textContent = line.slice(1); lr.classList.add("diff-del");
      }} else if (line.startsWith("+")) {{
        lnR++; rNum.textContent = String(lnR); rTxt.textContent = line.slice(1); rr.classList.add("diff-add");
      }} else {{
        lnL++; lnR++; lNum.textContent = String(lnL); rNum.textContent = String(lnR);
        const body = line.startsWith(" ") ? line.slice(1) : line;
        lTxt.textContent = body; rTxt.textContent = body;
      }}
      lr.appendChild(lNum); lr.appendChild(lTxt);
      rr.appendChild(rNum); rr.appendChild(rTxt);
      left.appendChild(lr); right.appendChild(rr);
    }});
    grid.appendChild(left); grid.appendChild(right);
    diffView.appendChild(grid);
  }}
  function renderDiff() {{
    if (!diffView) return;
    diffView.textContent = "";
    const skillId = diffSelect ? diffSelect.value : "";
    const raw = (payload.diffs && skillId) ? payload.diffs[skillId] : "";
    if (!raw) {{
      diffView.textContent = "No CUDA unified diff recorded for this selection.";
      diffView.style.padding = "12px";
      return;
    }}
    diffView.style.padding = "0";
    if (diffMode === "sbs") renderSideBySide(String(raw));
    else renderUnified(String(raw));
  }}
  if (diffSelect) diffSelect.addEventListener("change", renderDiff);
  document.querySelectorAll("[data-diff-mode]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-diff-mode]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      diffMode = btn.dataset.diffMode;
      renderDiff();
    }});
  }});
  if (copyBtn) {{
    copyBtn.addEventListener("click", function() {{
      const skillId = diffSelect ? diffSelect.value : "";
      const raw = (payload.diffs && skillId) ? payload.diffs[skillId] : "";
      if (!raw || !navigator.clipboard) return;
      navigator.clipboard.writeText(String(raw)).then(function() {{
        const orig = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(function() {{ copyBtn.textContent = orig; }}, 1400);
      }});
    }});
  }}
  renderDiff();
}})();
</script>
</body>
</html>
"""
    _atomic_write_text(out_path, html_doc)
    result = dict(safe_summary)
    result["report_path"] = str(out_path)
    return result


def write_day3_report(
    run_dir: Path,
    output_path: Path | str,
    *,
    registry: Any = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build Day 3 summary, write summary.json and skill-dna.json, and render HTML."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    summary = build_day3_summary(run_path, registry=registry, root=root)
    _atomic_write_json(run_path / "summary.json", summary)
    _atomic_write_json(run_path / "skill-dna.json", summary.get("skill_dna", {}))
    return render_day3_report(summary, output_path)
