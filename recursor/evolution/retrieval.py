"""Deterministic skill retrieval and development feedback extraction for RECURSOR."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MAX_RETRIEVED_SKILLS = 3

_MAX_EXCERPT_CHARS = 400
_SLOW_SPEEDUP_THRESHOLD = 0.95

_TAG_OVERLAP_WEIGHT = 3.0
_FAMILY_MATCH_WEIGHT = 2.5
_STRATEGY_MATCH_WEIGHT = 1.0
_VALIDATION_BONUS_WEIGHT = 0.5

_PASSING_AUDIT_STATUSES = frozenset({"pass", "passed", "ok", "clean", "correct", ""})

_PRIORITY_AUDIT_FAILURE = 0
_PRIORITY_COMPILE_ERROR = 1
_PRIORITY_INCORRECT = 2
_PRIORITY_TIMEOUT_OR_ERROR = 3
_PRIORITY_SLOW_CORRECT = 4

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(BACKBOARD_API_KEY|KAGGLE_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|"
            r"GEMINI_API_KEY|API_KEY|SECRET_KEY|ACCESS_TOKEN)\s*([:=])\s*['\"]?[^\s'\",;]+"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]+"),
        r"\1 [REDACTED]",
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
        "sk-[REDACTED]",
    ),
)

_FORBIDDEN_FEEDBACK_FIELDS = frozenset(
    {"candidate_source", "reference_source", "reference_code", "hidden_tests", "source"}
)


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked skill retrieval result with scoring rationale."""

    skill: Any
    score: float
    matched_tags: tuple[str, ...]
    family_match: bool
    strategy_match: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable metadata summary without full skill body."""
        return {
            "skill_id": getattr(self.skill, "skill_id", ""),
            "title": getattr(self.skill, "title", ""),
            "version": getattr(self.skill, "version", 0),
            "status": getattr(self.skill, "status", ""),
            "content_sha256": getattr(self.skill, "content_sha256", ""),
            "score": round(float(self.score), 6),
            "matched_tags": list(self.matched_tags),
            "family_match": self.family_match,
            "strategy_match": self.strategy_match,
            "reason": self.reason,
        }


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _normalize_tags(raw_tags: Any) -> tuple[str, ...]:
    if not raw_tags or isinstance(raw_tags, (str, bytes)):
        return ()
    seen: dict[str, None] = {}
    for tag in raw_tags:
        norm = _normalize_text(tag)
        if norm:
            seen[norm] = None
    return tuple(seen.keys())


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _validation_bonus(validation: Any) -> tuple[float, float, str | None]:
    """Return (bonus_score, gain_pct, reason_fragment)."""
    if not isinstance(validation, dict):
        return 0.0, 0.0, None
    resolved_failure = bool(validation.get("resolved_failure", False))
    gain_pct_val = _safe_float(validation.get("gain_pct"))
    gain_pct = gain_pct_val if gain_pct_val is not None else 0.0
    if resolved_failure or gain_pct > 0.0:
        if resolved_failure and gain_pct > 0.0:
            desc = f"resolved failure (+{gain_pct:.1f}%)"
        elif resolved_failure:
            desc = "resolved failure"
        else:
            desc = f"positive gain (+{gain_pct:.1f}%)"
        return _VALIDATION_BONUS_WEIGHT, gain_pct, desc
    return 0.0, gain_pct, None


def retrieve_skills(
    task: dict[str, Any],
    registry: Any,
    *,
    limit: int = MAX_RETRIEVED_SKILLS,
    strategy: str | None = None,
    require_validated: bool = True,
    exclude_origin_task: bool = False,
) -> list[RetrievalResult]:
    """Deterministically retrieve up to MAX_RETRIEVED_SKILLS relevant skills for a task."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0 or limit > MAX_RETRIEVED_SKILLS:
        raise ValueError(f"limit must be an integer between 0 and {MAX_RETRIEVED_SKILLS}, got {limit!r}")
    if limit == 0 or registry is None:
        return []

    if require_validated:
        candidates = list(registry.list_skills(status="validated"))
    else:
        candidates = list(registry.list_skills())

    if not candidates:
        return []

    task_id = task.get("task_id")
    task_tags = set(_normalize_tags(task.get("tags", [])))
    task_family = _normalize_text(task.get("family"))
    norm_strategy = _normalize_text(strategy)

    scored: list[tuple[tuple[float, float, int, str], RetrievalResult]] = []

    for skill in candidates:
        if require_validated and _normalize_text(getattr(skill, "status", "")) != "validated":
            continue

        origin_task_id = getattr(skill, "origin_task_id", None)
        if exclude_origin_task and task_id is not None and origin_task_id == task_id:
            continue

        skill_tags = _normalize_tags(getattr(skill, "tags", ()))
        matched_tags = tuple(sorted(t for t in skill_tags if t in task_tags))

        skill_family = _normalize_text(getattr(skill, "family", ""))
        family_match = bool(task_family and skill_family and task_family == skill_family)

        skill_strategies = set(_normalize_tags(getattr(skill, "recommended_strategies", ())))
        strategy_match = bool(norm_strategy and norm_strategy in skill_strategies)

        relevance_score = 0.0
        reasons: list[str] = []

        if matched_tags:
            relevance_score += _TAG_OVERLAP_WEIGHT * len(matched_tags)
            reasons.append(f"tags: {', '.join(matched_tags)}")
        if family_match:
            relevance_score += _FAMILY_MATCH_WEIGHT
            reasons.append(f"family: {skill_family}")
        if strategy_match:
            relevance_score += _STRATEGY_MATCH_WEIGHT
            reasons.append(f"strategy: {norm_strategy}")

        if relevance_score <= 0.0:
            continue

        val_bonus, gain_pct, val_reason = _validation_bonus(getattr(skill, "validation", None))
        total_score = relevance_score + val_bonus
        if val_reason:
            reasons.append(f"validated ({val_reason})")

        origin_generation = _safe_int(getattr(skill, "origin_generation", 0), default=0)
        skill_id = str(getattr(skill, "skill_id", ""))

        sort_key = (-total_score, -gain_pct, origin_generation, skill_id)
        result = RetrievalResult(
            skill=skill,
            score=total_score,
            matched_tags=matched_tags,
            family_match=family_match,
            strategy_match=strategy_match,
            reason="; ".join(reasons),
        )
        scored.append((sort_key, result))

    scored.sort(key=lambda pair: pair[0])
    return [result for _, result in scored[:limit]]


def _redact_secrets(text: str) -> str:
    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def _sanitize_excerpt(raw: Any, max_chars: int = _MAX_EXCERPT_CHARS) -> str:
    if not raw:
        return ""
    text = str(raw).replace("\r\n", "\n").replace("\r", "\n")
    text = _redact_secrets(text)
    # Collapse excessive blank lines while preserving concise diagnostic structure.
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    compact = " | ".join(lines)
    if len(compact) > max_chars:
        compact = compact[: max_chars - 3].rstrip() + "..."
    return compact


def extract_dev_feedback(
    task_id: str,
    case_results: list[dict[str, Any]],
    *,
    audit_results: dict[str, Any] | None = None,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """Extract sanitized, prioritized development-task feedback items."""
    if max_items <= 0:
        return []

    matching_by_case: dict[str, dict[str, Any]] = {}
    other_task_cases: set[str] = set()

    for case in case_results or []:
        if not isinstance(case, dict):
            continue
        case_task_id = case.get("task_id")
        case_id = str(case.get("case_id", "")).strip()
        if not case_id:
            continue
        if case_task_id == task_id:
            matching_by_case[case_id] = case
        elif case_task_id is not None:
            other_task_cases.add(case_id)

    items: list[tuple[tuple[int, str], dict[str, Any]]] = []
    audited_failed_cases: set[str] = set()

    if isinstance(audit_results, dict):
        for raw_case_id, audit in audit_results.items():
            case_id = str(raw_case_id).strip()
            if not case_id or not isinstance(audit, dict):
                continue
            audit_task_id = audit.get("task_id")
            if audit_task_id is not None and audit_task_id != task_id:
                continue
            if case_id in other_task_cases and case_id not in matching_by_case:
                continue
            if matching_by_case and case_id not in matching_by_case and audit_task_id != task_id:
                continue

            audit_status = _normalize_text(audit.get("status", ""))
            if audit_status in _PASSING_AUDIT_STATUSES:
                continue

            audited_failed_cases.add(case_id)
            excerpt = _sanitize_excerpt(audit.get("test_log") or audit.get("reason") or audit.get("message"))
            item: dict[str, Any] = {
                "case_id": case_id,
                "task_id": task_id,
                "category": "audit_failure",
                "status": audit_status or "disqualified",
                "summary": f"Audit disqualification on {case_id} ({audit_status or 'disqualified'}).",
                "excerpt": excerpt,
                "is_hypothesis": True,
            }
            items.append(((_PRIORITY_AUDIT_FAILURE, case_id), item))

    for case_id in sorted(matching_by_case.keys()):
        if case_id in audited_failed_cases:
            continue
        case = matching_by_case[case_id]
        # Defensive guard: never read or propagate forbidden source/test fields.
        status = _normalize_text(case.get("status", ""))
        median_ms = _safe_float(case.get("median_ms"))
        speedup = _safe_float(case.get("speedup_vs_ref"))

        priority: int | None = None
        category = ""
        summary = ""
        excerpt = ""

        if status == "compile_error":
            priority = _PRIORITY_COMPILE_ERROR
            category = "compile_error"
            summary = f"Compilation failed on {case_id}."
            excerpt = _sanitize_excerpt(case.get("compile_log"))
        elif status == "incorrect":
            priority = _PRIORITY_INCORRECT
            category = "incorrect"
            summary = f"Correctness check failed on {case_id}."
            excerpt = _sanitize_excerpt(case.get("test_log"))
        elif status in {"timeout", "error"}:
            priority = _PRIORITY_TIMEOUT_OR_ERROR
            category = status
            summary = f"Execution {status} on {case_id}."
            excerpt = _sanitize_excerpt(case.get("test_log") or case.get("compile_log") or case.get("error"))
        elif status == "correct" and speedup is not None and speedup < _SLOW_SPEEDUP_THRESHOLD:
            priority = _PRIORITY_SLOW_CORRECT
            category = "slow_correct"
            if median_ms is not None:
                summary = (
                    f"Correct but slower than reference on {case_id} "
                    f"(speedup_vs_ref={speedup:.3f}, median_ms={median_ms:.3f})."
                )
            else:
                summary = (
                    f"Correct but slower than reference on {case_id} "
                    f"(speedup_vs_ref={speedup:.3f})."
                )
            excerpt = ""

        if priority is None:
            continue

        item = {
            "case_id": case_id,
            "task_id": task_id,
            "category": category,
            "status": status,
            "summary": summary,
            "excerpt": excerpt,
            "is_hypothesis": True,
        }
        if median_ms is not None:
            item["median_ms"] = round(median_ms, 6)
        if speedup is not None:
            item["speedup_vs_ref"] = round(speedup, 6)
        for forbidden in _FORBIDDEN_FEEDBACK_FIELDS:
            item.pop(forbidden, None)

        items.append(((priority, case_id), item))

    items.sort(key=lambda pair: pair[0])
    return [item for _, item in items[:max_items]]


def format_feedback_block(feedback_items: Sequence[dict[str, Any]]) -> str:
    """Format sanitized development feedback as Markdown bullets for prompt injection."""
    if not feedback_items:
        return ""

    lines: list[str] = [
        "### Prior Development Execution Feedback",
        "Treat unverified root causes below as hypotheses to investigate, not confirmed fixes.",
    ]

    for item in feedback_items:
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("case_id", "unknown"))
        category = str(item.get("category", item.get("status", "feedback")))
        summary = _sanitize_excerpt(item.get("summary", ""))
        excerpt = _sanitize_excerpt(item.get("excerpt", ""))
        is_hypothesis = bool(item.get("is_hypothesis", True))

        header = f"- **[{category}] `{case_id}`**: {summary}"
        if is_hypothesis:
            header += " _(hypothesis to investigate)_"
        lines.append(header)
        if excerpt:
            lines.append(f"  - Diagnostic excerpt: `{excerpt}`")

    return "\n".join(lines)
