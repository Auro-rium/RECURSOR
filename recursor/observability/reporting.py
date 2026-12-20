"""Usage and cost ledger summarization and standalone HTML report generator."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Sequence

LEDGER_COLUMNS: tuple[str, ...] = (
    "request_id",
    "run_id",
    "stage",
    "generation",
    "task_id",
    "strategy",
    "attempt_id",
    "provider",
    "model",
    "started_at",
    "finished_at",
    "status",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "reasoning_tokens",
    "cost_usd",
    "cost_source",
    "billed_cost_usd",
    "billing_date",
    "credit_type",
    "elapsed_seconds",
    "error_type",
    "message_id",
    "thread_id",
    "prompt_sha256",
)

_UNSPECIFIED = "(unspecified)"
_STATUS_ORDER = {"completed": 0, "started": 1, "error": 2}
_SECRET_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
_HEADER_SECRET_RE = re.compile(r"(?i)\b(x-api-key|authorization|bearer)(?:\s*[:=]\s*|\s+)([^\s,;\"']+)")
_KEY_PATTERN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,})\b")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _redact_secrets(text: str) -> str:
    redacted = text
    for key, val in os.environ.items():
        if val and len(val) >= 4 and any(marker in key.upper() for marker in _SECRET_ENV_SUBSTRINGS):
            redacted = redacted.replace(val, "[REDACTED]")
    redacted = _HEADER_SECRET_RE.sub(lambda m: f"{m.group(1)} [REDACTED]", redacted)
    redacted = _KEY_PATTERN_RE.sub("[REDACTED]", redacted)
    return redacted


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return _redact_secrets(text)


def _opt_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = int(stripped)
            return parsed if parsed >= 0 else None
        except ValueError:
            return None
    return None


def _opt_finite_float(value: Any, *, nonneg: bool = False) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if nonneg and num < 0.0:
        return None
    return num


def _clean_generation(value: Any) -> int | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return _clean_str(value)


def _coverage(known: int, total: int) -> float | None:
    return (known / total) if total > 0 else None


def _sum_usd(values: list[float]) -> float | None:
    if not values:
        return None
    return round(math.fsum(values), 12)


def _normalize_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project strictly onto whitelisted ledger columns, redacting secrets and preserving nulls."""
    status_raw = _clean_str(raw.get("status"))
    status = status_raw.lower() if status_raw is not None else "unknown"

    cached_in = _opt_nonneg_int(raw.get("cached_input_tokens"))
    cache_write = _opt_nonneg_int(raw.get("cache_write_input_tokens"))
    cache_total = (
        (cached_in or 0) + (cache_write or 0)
        if cached_in is not None or cache_write is not None
        else None
    )

    cost_usd = _opt_finite_float(raw.get("cost_usd"))
    billed_cost_usd = _opt_finite_float(raw.get("billed_cost_usd"))
    if billed_cost_usd is not None:
        effective_cost_usd: float | None = billed_cost_usd
        effective_cost_kind = "billed"
    elif cost_usd is not None:
        effective_cost_usd = cost_usd
        effective_cost_kind = "provider"
    else:
        effective_cost_usd = None
        effective_cost_kind = "missing"

    return {
        "request_id": _clean_str(raw.get("request_id")),
        "run_id": _clean_str(raw.get("run_id")),
        "stage": _clean_str(raw.get("stage")),
        "generation": _clean_generation(raw.get("generation")),
        "task_id": _clean_str(raw.get("task_id")),
        "strategy": _clean_str(raw.get("strategy")),
        "attempt_id": _clean_generation(raw.get("attempt_id")),
        "provider": _clean_str(raw.get("provider")),
        "model": _clean_str(raw.get("model")),
        "started_at": _clean_str(raw.get("started_at")),
        "finished_at": _clean_str(raw.get("finished_at")),
        "status": status,
        "input_tokens": _opt_nonneg_int(raw.get("input_tokens")),
        "output_tokens": _opt_nonneg_int(raw.get("output_tokens")),
        "total_tokens": _opt_nonneg_int(raw.get("total_tokens")),
        "cached_input_tokens": cached_in,
        "cache_write_input_tokens": cache_write,
        "cache_tokens": cache_total,
        "reasoning_tokens": _opt_nonneg_int(raw.get("reasoning_tokens")),
        "cost_usd": cost_usd,
        "cost_source": _clean_str(raw.get("cost_source")),
        "billed_cost_usd": billed_cost_usd,
        "billing_date": _clean_str(raw.get("billing_date")),
        "credit_type": _clean_str(raw.get("credit_type")),
        "effective_cost_usd": effective_cost_usd,
        "effective_cost_kind": effective_cost_kind,
        "elapsed_seconds": _opt_finite_float(raw.get("elapsed_seconds"), nonneg=True),
        "error_type": _clean_str(raw.get("error_type")),
        "message_id": _clean_str(raw.get("message_id")),
        "thread_id": _clean_str(raw.get("thread_id")),
        "prompt_sha256": _clean_str(raw.get("prompt_sha256")),
    }


def _aggregate_token_metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    known_vals = [r[field] for r in rows if r[field] is not None]
    known = len(known_vals)
    total_calls = len(rows)
    return {
        "total": sum(known_vals) if known else None,
        "known_calls": known,
        "unknown_calls": total_calls - known,
        "coverage": _coverage(known, total_calls),
    }


def _aggregate_cost_metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    known_vals = [r[field] for r in rows if r[field] is not None]
    known = len(known_vals)
    total_calls = len(rows)
    return {
        "total_usd": _sum_usd(known_vals),
        "known_calls": known,
        "missing_calls": total_calls - known,
        "zero_calls": sum(1 for v in known_vals if v == 0.0),
        "coverage": _coverage(known, total_calls),
    }


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_calls = len(rows)
    status_counts = dict(sorted(Counter(r["status"] for r in rows).items()))
    completed_count = status_counts.get("completed", 0)
    started_count = status_counts.get("started", 0)
    failure_count = sum(
        1 for r in rows if r["status"] == "error" or (r["status"] not in ("started", "completed") and r["error_type"] is not None)
    )

    elapsed_vals = [r["elapsed_seconds"] for r in rows if r["elapsed_seconds"] is not None]
    elapsed_known = len(elapsed_vals)
    elapsed_total = round(math.fsum(elapsed_vals), 6) if elapsed_known else None

    provider_cost = _aggregate_cost_metric(rows, "cost_usd")
    billed_cost = _aggregate_cost_metric(rows, "billed_cost_usd")
    effective_vals = [r["effective_cost_usd"] for r in rows if r["effective_cost_usd"] is not None]
    effective_known = len(effective_vals)
    billed_chosen = sum(1 for r in rows if r["effective_cost_kind"] == "billed")
    provider_fallback = sum(1 for r in rows if r["effective_cost_kind"] == "provider")

    return {
        "calls": total_calls,
        "completed_count": completed_count,
        "started_count": started_count,
        "failure_count": failure_count,
        "status_counts": status_counts,
        "elapsed": {
            "total_seconds": elapsed_total,
            "avg_seconds": round(elapsed_total / elapsed_known, 6) if elapsed_total is not None else None,
            "known_calls": elapsed_known,
            "missing_calls": total_calls - elapsed_known,
            "coverage": _coverage(elapsed_known, total_calls),
        },
        "tokens": {
            "input": _aggregate_token_metric(rows, "input_tokens"),
            "output": _aggregate_token_metric(rows, "output_tokens"),
            "cache": {
                **_aggregate_token_metric(rows, "cache_tokens"),
                "cached_input_tokens": _aggregate_token_metric(rows, "cached_input_tokens"),
                "cache_write_input_tokens": _aggregate_token_metric(rows, "cache_write_input_tokens"),
            },
            "reasoning": _aggregate_token_metric(rows, "reasoning_tokens"),
            "total_tokens": _aggregate_token_metric(rows, "total_tokens"),
        },
        "costs": {
            "provider_reported": provider_cost,
            "reconciled_billed": billed_cost,
            "effective": {
                "total_usd": _sum_usd(effective_vals),
                "known_calls": effective_known,
                "missing_calls": total_calls - effective_known,
                "billed_calls": billed_chosen,
                "provider_fallback_calls": provider_fallback,
                "zero_calls": sum(1 for v in effective_vals if v == 0.0),
                "coverage": _coverage(effective_known, total_calls),
            },
        },
    }


def _group_rows(
    rows: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
    *,
    sort_fn: Callable[[str], Any] | None = None,
    extra_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(key_fn(row), []).append(row)
    ordered_keys = sorted(buckets, key=sort_fn or (lambda k: (k == _UNSPECIFIED, k)))
    result: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        agg = _aggregate_group(buckets[key])
        if extra_fn is not None:
            agg.update(extra_fn(buckets[key]))
        result[key] = agg
    return result


def _generation_sort_key(key: str) -> tuple[int, int, str]:
    if key == _UNSPECIFIED:
        return (2, 0, key)
    try:
        return (0, int(key), key)
    except ValueError:
        return (1, 0, key)


def _status_sort_key(key: str) -> tuple[int, str]:
    return (_STATUS_ORDER.get(key, 99), key)


def _cost_breakdown(rows: list[dict[str, Any]], dim_field: str, val_field: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        label = row[dim_field] if row[dim_field] is not None else _UNSPECIFIED
        buckets.setdefault(str(label), []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for label in sorted(buckets, key=lambda k: (k == _UNSPECIFIED, k)):
        group = buckets[label]
        vals = [r[val_field] for r in group if r[val_field] is not None]
        out[label] = {
            "calls": len(group),
            "known_calls": len(vals),
            "missing_calls": len(group) - len(vals),
            "total_usd": _sum_usd(vals),
        }
    return out


def summarize(rows: list[dict]) -> dict:
    """Summarize SQLite usage ledger rows without double counting or fabricated zeros."""
    if not isinstance(rows, Iterable) or isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("rows must be a list or iterable of mapping objects")
    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"rows[{idx}] must be a mapping, got {type(row).__name__}")
        normalized.append(_normalize_row(row))

    overall = _aggregate_group(normalized)
    overall["costs"]["by_cost_source"] = _cost_breakdown(normalized, "effective_cost_kind", "effective_cost_usd")
    overall["costs"]["by_credit_type"] = _cost_breakdown(normalized, "credit_type", "billed_cost_usd")
    daily = [{**r, "billing_date": r["billing_date"][:10] if r["billing_date"] else None} for r in normalized]
    overall["costs"]["by_billing_date"] = _cost_breakdown(daily, "billing_date", "billed_cost_usd")

    groups = {
        "by_day": _group_rows(normalized, lambda r: (r["finished_at"] or r["started_at"] or _UNSPECIFIED)[:10]),
        "by_run": _group_rows(normalized, lambda r: r["run_id"] or _UNSPECIFIED),
        "by_stage": _group_rows(normalized, lambda r: r["stage"] or _UNSPECIFIED),
        "by_generation": _group_rows(
            normalized,
            lambda r: str(r["generation"]) if r["generation"] is not None else _UNSPECIFIED,
            sort_fn=_generation_sort_key,
        ),
        "by_task": _group_rows(normalized, lambda r: r["task_id"] or _UNSPECIFIED),
        "by_strategy": _group_rows(normalized, lambda r: r["strategy"] or _UNSPECIFIED),
        "by_provider_model": _group_rows(
            normalized,
            lambda r: (
                f"{r['provider'] or _UNSPECIFIED} / {r['model'] or _UNSPECIFIED}"
                if (r["provider"] is not None or r["model"] is not None)
                else _UNSPECIFIED
            ),
            extra_fn=lambda grp: {
                "provider": grp[0]["provider"],
                "model": grp[0]["model"],
            },
        ),
        "by_status": _group_rows(
            normalized,
            lambda r: r["status"] or "unknown",
            sort_fn=_status_sort_key,
        ),
    }

    return {
        "schema_version": 1,
        "generated_at": _utc_now_iso(),
        "total_calls": len(normalized),
        "overall": overall,
        "groups": groups,
        "calls": normalized,
    }


def _find_day_nav_links(output_path: Path) -> list[dict[str, str]]:
    """Return relative Day 1 / Day 2 report links only when target artifacts exist."""
    resolved_out = output_path.resolve()
    out_dir = resolved_out.parent
    targets = (
        ("Day 1 Report", "day1-report.html"),
        ("Day 2 Arena", "day2-report.html"),
    )
    links: list[dict[str, str]] = []
    for label, filename in targets:
        candidates = (
            out_dir / filename,
            out_dir / "artifacts" / filename,
            out_dir.parent / "artifacts" / filename,
        )
        found = next(
            (cand for cand in candidates if cand.is_file() and cand.resolve() != resolved_out),
            None,
        )
        if found is not None:
            rel = Path(os.path.relpath(found.resolve(), out_dir)).as_posix()
            links.append({"label": label, "href": rel})
    return links


def _fmt_int(value: int | None) -> str:
    return f"{value:,}" if value is not None else "unknown"


def _fmt_usd(value: float | None) -> str:
    if value is None:
        return "missing"
    return f"${value:.6f}"


def _fmt_pct(ratio: float | None) -> str:
    return f"{ratio * 100.0:.0f}%" if ratio is not None else "—"


def _fmt_token_cell(metric: dict[str, Any]) -> str:
    total_str = _fmt_int(metric["total"])
    if metric["unknown_calls"] == 0:
        return total_str
    return f"{total_str} <span class='micro'>({metric['known_calls']} known, {metric['unknown_calls']} unk)</span>"


def _fmt_cost_cell(metric: dict[str, Any], *, extra: str = "") -> str:
    val_str = _fmt_usd(metric["total_usd"])
    cov_str = f"{metric['known_calls']}/{metric['known_calls'] + metric['missing_calls']}"
    parts = [cov_str]
    if metric["missing_calls"]:
        parts.append(f"{metric['missing_calls']} miss")
    if metric["zero_calls"]:
        parts.append(f"{metric['zero_calls']} zero")
    if extra:
        parts.append(extra)
    return f"{_esc(val_str)} <span class='micro'>({_esc(', '.join(parts))})</span>"


def _fmt_elapsed_cell(elapsed: dict[str, Any]) -> str:
    if elapsed["total_seconds"] is None:
        return f"missing <span class='micro'>(0/{elapsed['missing_calls']})</span>"
    avg = f"{elapsed['avg_seconds']:.2f}s avg" if elapsed["avg_seconds"] is not None else "—"
    miss = f", {elapsed['missing_calls']} miss" if elapsed["missing_calls"] else ""
    return f"{elapsed['total_seconds']:.2f}s <span class='micro'>({avg}{miss})</span>"


def _status_pill(status: str) -> str:
    cls = "ok" if status == "completed" else ("warn" if status == "started" else "fail")
    return f"<span class='pill {cls}'>{_esc(status)}</span>"


def _render_group_section(title: str, key_label: str, groups: dict[str, dict[str, Any]]) -> str:
    rows_html: list[str] = []
    for key, g in groups.items():
        eff = g["costs"]["effective"]
        eff_extra = ""
        if eff["billed_calls"] or eff["provider_fallback_calls"]:
            eff_extra = f"b:{eff['billed_calls']}/p:{eff['provider_fallback_calls']}"
        fail_cls = "fail" if g["failure_count"] > 0 else "ok"
        rows_html.append(
            f"<tr>"
            f"<td class='key-col'>{_esc(key)}</td>"
            f"<td>{g['calls']} <span class='micro'>(c:{g['completed_count']} s:{g['started_count']})</span></td>"
            f"<td><span class='pill {fail_cls}'>{g['failure_count']}</span></td>"
            f"<td>{_fmt_elapsed_cell(g['elapsed'])}</td>"
            f"<td>{_fmt_token_cell(g['tokens']['input'])}</td>"
            f"<td>{_fmt_token_cell(g['tokens']['output'])}</td>"
            f"<td>{_fmt_token_cell(g['tokens']['cache'])}</td>"
            f"<td>{_fmt_cost_cell(g['costs']['provider_reported'])}</td>"
            f"<td>{_fmt_cost_cell(g['costs']['reconciled_billed'])}</td>"
            f"<td>{_fmt_cost_cell(eff, extra=eff_extra)}</td>"
            f"</tr>"
        )
    if not rows_html:
        rows_html.append("<tr><td colspan='10' class='micro'>No ledger rows recorded.</td></tr>")
    return (
        f"<section><h2>{_esc(title)}</h2>"
        f"<div class='scroll'><table><thead><tr>"
        f"<th>{_esc(key_label)}</th><th>Calls</th><th>Failures</th><th>Elapsed</th>"
        f"<th>Input Tok</th><th>Output Tok</th><th>Cache Tok</th>"
        f"<th>Provider Cost</th><th>Billed Cost</th><th>Effective Cost (Billed-Pref)</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div></section>"
    )


def _render_calls_table(calls: list[dict[str, Any]]) -> str:
    rows_html: list[str] = []
    for c in calls:
        prov_model = (
            f"{c['provider'] or _UNSPECIFIED} / {c['model'] or _UNSPECIFIED}"
            if (c["provider"] is not None or c["model"] is not None)
            else _UNSPECIFIED
        )
        cost_meta = f" ({c['cost_source']})" if c["cost_source"] else ""
        billed_meta_parts = [p for p in (c["billing_date"], c["credit_type"]) if p]
        billed_meta = f" ({', '.join(billed_meta_parts)})" if billed_meta_parts else ""
        sha_short = c["prompt_sha256"][:12] if c["prompt_sha256"] else "—"
        elapsed_str = f"{c['elapsed_seconds']:.3f}s" if c["elapsed_seconds"] is not None else "missing"
        rows_html.append(
            f"<tr>"
            f"<td>{_esc(c['request_id'] or '—')}</td>"
            f"<td>{_esc(c['run_id'] or '—')}</td>"
            f"<td>{_esc(c['stage'] or '—')}</td>"
            f"<td>{_esc(c['generation'] if c['generation'] is not None else '—')}</td>"
            f"<td>{_esc(c['task_id'] or '—')}</td>"
            f"<td>{_esc(c['strategy'] or '—')}</td>"
            f"<td>{_esc(c['attempt_id'] if c['attempt_id'] is not None else '—')}</td>"
            f"<td>{_esc(prov_model)}</td>"
            f"<td>{_status_pill(c['status'])}</td>"
            f"<td>{_esc(elapsed_str)}</td>"
            f"<td>{_esc(_fmt_int(c['input_tokens']))}</td>"
            f"<td>{_esc(_fmt_int(c['output_tokens']))}</td>"
            f"<td>{_esc(_fmt_int(c['cache_tokens']))} "
            f"<span class='micro'>(r:{_esc(_fmt_int(c['cached_input_tokens']))} / w:{_esc(_fmt_int(c['cache_write_input_tokens']))})</span></td>"
            f"<td>{_esc(_fmt_int(c['reasoning_tokens']))}</td>"
            f"<td>{_esc(_fmt_int(c['total_tokens']))}</td>"
            f"<td>{_esc(_fmt_usd(c['cost_usd']))}<span class='micro'>{_esc(cost_meta)}</span></td>"
            f"<td>{_esc(_fmt_usd(c['billed_cost_usd']))}<span class='micro'>{_esc(billed_meta)}</span></td>"
            f"<td>{_esc(_fmt_usd(c['effective_cost_usd']))} <span class='micro'>({_esc(c['effective_cost_kind'])})</span></td>"
            f"<td>{_esc(c['error_type'] or '—')}</td>"
            f"<td><code>{_esc(sha_short)}</code></td>"
            f"</tr>"
        )
    if not rows_html:
        rows_html.append("<tr><td colspan='20' class='micro'>No calls recorded.</td></tr>")
    return (
        f"<section><h2>Per-Call Usage Ledger ({len(calls)})</h2>"
        f"<p class='micro'>Raw prompts, candidate source code, and credentials are never included. "
        f"Missing values remain explicit (missing/unknown); legitimate $0.00 values are preserved.</p>"
        f"<div class='scroll'><table><thead><tr>"
        f"<th>Request</th><th>Run</th><th>Stage</th><th>Gen</th><th>Task</th><th>Strategy</th>"
        f"<th>Attempt</th><th>Provider / Model</th><th>Status</th><th>Elapsed</th>"
        f"<th>Input</th><th>Output</th><th>Cache (R/W)</th><th>Reason</th><th>Total</th>"
        f"<th>Provider Cost</th><th>Billed Cost</th><th>Effective Cost</th><th>Error</th><th>Prompt SHA</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div></section>"
    )


def _render_html(summary: dict[str, Any], nav_links: list[dict[str, str]]) -> str:
    ov = summary["overall"]
    costs = ov["costs"]
    toks = ov["tokens"]
    groups = summary["groups"]

    nav_html = ""
    if nav_links:
        anchors = " ".join(
            f"<a class='nav-link' href='{_esc(item['href'])}'>{_esc(item['label'])}</a>"
            for item in nav_links
        )
        nav_html = f"<nav class='nav-bar' aria-label='Related Reports'>{anchors}</nav>"

    coverage_rows = "".join(
        [
            f"<tr><td>Provider Reported (cost_usd)</td><td>{_esc(_fmt_usd(costs['provider_reported']['total_usd']))}</td>"
            f"<td>{costs['provider_reported']['known_calls']}/{ov['calls']} ({_esc(_fmt_pct(costs['provider_reported']['coverage']))})</td>"
            f"<td>{costs['provider_reported']['missing_calls']}</td><td>{costs['provider_reported']['zero_calls']}</td></tr>",
            f"<tr><td>Reconciled Billing (billed_cost_usd)</td><td>{_esc(_fmt_usd(costs['reconciled_billed']['total_usd']))}</td>"
            f"<td>{costs['reconciled_billed']['known_calls']}/{ov['calls']} ({_esc(_fmt_pct(costs['reconciled_billed']['coverage']))})</td>"
            f"<td>{costs['reconciled_billed']['missing_calls']}</td><td>{costs['reconciled_billed']['zero_calls']}</td></tr>",
            f"<tr><td>Effective Cost (Billed Preferred, No Double Count)</td><td>{_esc(_fmt_usd(costs['effective']['total_usd']))}</td>"
            f"<td>{costs['effective']['known_calls']}/{ov['calls']} ({_esc(_fmt_pct(costs['effective']['coverage']))}; "
            f"billed={costs['effective']['billed_calls']}, fallback={costs['effective']['provider_fallback_calls']})</td>"
            f"<td>{costs['effective']['missing_calls']}</td><td>{costs['effective']['zero_calls']}</td></tr>",
        ]
    )

    token_rows = "".join(
        f"<tr><td>{_esc(label)}</td><td>{_esc(_fmt_int(metric['total']))}</td>"
        f"<td>{metric['known_calls']}/{ov['calls']} ({_esc(_fmt_pct(metric['coverage']))})</td>"
        f"<td>{metric['unknown_calls']}</td></tr>"
        for label, metric in (
            ("Input (input_tokens)", toks["input"]),
            ("Output (output_tokens)", toks["output"]),
            ("Cache Total (cached_input + cache_write)", toks["cache"]),
            ("Cache Read (cached_input_tokens)", toks["cache"]["cached_input_tokens"]),
            ("Cache Write (cache_write_input_tokens)", toks["cache"]["cache_write_input_tokens"]),
            ("Reasoning (reasoning_tokens)", toks["reasoning"]),
            ("Reported Total (total_tokens)", toks["total_tokens"]),
        )
    )

    sections = "".join(
        [
            _render_group_section("By UTC Day", "Date", groups["by_day"]),
            _render_group_section("By Run", "Run ID", groups["by_run"]),
            _render_group_section("By Stage", "Stage", groups["by_stage"]),
            _render_group_section("By Generation", "Generation", groups["by_generation"]),
            _render_group_section("By Task", "Task ID", groups["by_task"]),
            _render_group_section("By Strategy", "Strategy", groups["by_strategy"]),
            _render_group_section("By Provider / Model", "Provider / Model", groups["by_provider_model"]),
            _render_group_section("By Status", "Status", groups["by_status"]),
            _render_calls_table(summary["calls"]),
        ]
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RECURSOR — Usage &amp; Cost Ledger</title>
<style>
:root{{color-scheme:dark;--bg:#111611;--panel:#191f19;--panel2:#1f271f;--line:#303e30;--green:#b6f56e;--amber:#efbc79;--red:#f1a092;--muted:#a0afa0;--text:#eef3ea}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif;margin:0}}
main{{max-width:1380px;margin:auto;padding:34px 24px 56px}}
h1{{font-size:clamp(2rem,5vw,3.6rem);line-height:1.05;letter-spacing:-.05em;margin:8px 0;color:var(--green)}}
h2{{font-size:1.2rem;letter-spacing:-.02em;margin:0 0 12px}}
.eyebrow{{font:12px ui-monospace,monospace;letter-spacing:.12em;color:var(--green);text-transform:uppercase}}
.muted,p{{color:var(--muted)}}
.nav-bar{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 4px}}
.nav-link{{display:inline-block;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel2);color:var(--green);text-decoration:none;font:12.5px ui-monospace,monospace}}
.nav-link:hover{{border-color:var(--green)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin:18px 0}}
.card,section{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px;margin-bottom:16px}}
.card strong{{font:600 24px ui-monospace,monospace;display:block;color:var(--green)}}
.two-col{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font:12.5px ui-monospace,monospace}}
th,td{{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top;white-space:nowrap}}
th{{color:var(--muted);font-weight:600}}
tbody tr:hover{{background:rgba(182,245,110,.04)}}
.key-col{{font-weight:700;color:var(--text)}}
.micro{{font-size:11px;color:var(--muted)}}
.pill{{display:inline-block;padding:2px 7px;border-radius:999px;border:1px solid var(--line);font:11px ui-monospace,monospace;color:var(--muted)}}
.pill.ok{{color:var(--green);border-color:#4b7430;background:#1d2b16}}
.pill.warn{{color:var(--amber);border-color:#6d5127;background:#292113}}
.pill.fail{{color:var(--red);border-color:#743630;background:#2c1816}}
code{{color:var(--green)}}
</style>
</head>
<body>
<main>
  <div class="eyebrow">RECURSOR / USAGE &amp; COST LEDGER</div>
  <h1>Usage &amp; Cost Report</h1>
  <p>Generated {_esc(summary['generated_at'])} · Reconciled billing preferred over provider-reported estimates without double counting or fabricated zeros.</p>
  {nav_html}
  <div class="grid">
    <div class="card"><strong>{ov['calls']}</strong>total calls (c:{ov['completed_count']} s:{ov['started_count']})</div>
    <div class="card"><strong>{ov['failure_count']}</strong>failures (error calls)</div>
    <div class="card"><strong>{_esc(f"{ov['elapsed']['total_seconds']:.2f}s" if ov['elapsed']['total_seconds'] is not None else 'missing')}</strong>elapsed ({ov['elapsed']['known_calls']}/{ov['calls']} known)</div>
    <div class="card"><strong>{_esc(_fmt_int(toks['input']['total']))}</strong>input tokens ({toks['input']['unknown_calls']} unk)</div>
    <div class="card"><strong>{_esc(_fmt_int(toks['output']['total']))}</strong>output tokens ({toks['output']['unknown_calls']} unk)</div>
    <div class="card"><strong>{_esc(_fmt_int(toks['cache']['total']))}</strong>cache tokens ({toks['cache']['unknown_calls']} unk)</div>
    <div class="card"><strong>{_esc(_fmt_usd(costs['reconciled_billed']['total_usd']))}</strong>billed cost ({costs['reconciled_billed']['known_calls']}/{ov['calls']})</div>
    <div class="card"><strong>{_esc(_fmt_usd(costs['effective']['total_usd']))}</strong>effective cost ({costs['effective']['known_calls']}/{ov['calls']})</div>
  </div>
  <div class="two-col">
    <section>
      <h2>Cost Reconciliation &amp; Coverage</h2>
      <div class="scroll"><table><thead><tr><th>Cost View</th><th>Total USD</th><th>Known Coverage</th><th>Missing</th><th>Zero ($0)</th></tr></thead><tbody>{coverage_rows}</tbody></table></div>
    </section>
    <section>
      <h2>Token Categories &amp; Unknown Separation</h2>
      <div class="scroll"><table><thead><tr><th>Category</th><th>Known Sum</th><th>Known Coverage</th><th>Unknown Calls</th></tr></thead><tbody>{token_rows}</tbody></table></div>
    </section>
  </div>
  {sections}
</main>
</body>
</html>
"""


def render_report(rows: list[dict], output: Path) -> dict:
    """Summarize usage ledger rows, write standalone HTML to output, and return summary JSON."""
    output_path = Path(output)
    summary = summarize(rows)
    nav_links = _find_day_nav_links(output_path)
    html_text = _render_html(summary, nav_links)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return {
        "ok": True,
        "report_path": str(output_path),
        "navigation_links": nav_links,
        **summary,
    }


def _load_rows_from_sqlite(db_path: Path, table: str) -> list[dict[str, Any]]:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise ValueError(f"Invalid SQLite table name: {table!r}")
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY rowid ASC").fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize SQLite usage ledger and render HTML report.")
    parser.add_argument("--db", default="runs/recursor.sqlite", help="Path to SQLite database")
    parser.add_argument("--table", default="inference_usage", help="Usage ledger table name")
    parser.add_argument("--output", default=None, help="Optional HTML output path")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _load_rows_from_sqlite(Path(args.db), args.table)
    payload = render_report(rows, Path(args.output)) if args.output else summarize(rows)
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
