"""Cross-task validation, noise estimation, and promotion gates for RECURSOR evolution."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

MIN_SPEEDUP_GAIN_PCT = 5.0
MIN_TIMING_SAMPLES = 30
MAX_VALIDATED_PER_GEN = 2
NOISE_MULTIPLIER = 2.0
DEFAULT_TRANSFER_TASK_COUNT = 2


@dataclass(frozen=True, slots=True)
class ValidationDecision:
    """Result of evaluating a proposed skill transfer on a target development task."""

    promoted: bool
    status: str
    reason: str
    origin_task_id: str
    target_task_id: str
    origin_correct: bool
    matched_budget: bool
    baseline_correct_count: int
    candidate_correct_count: int
    baseline_best_ms: float | None
    candidate_best_ms: float | None
    speedup_ratio: float | None
    gain_pct: float | None
    noise_pct: float | None
    required_gain_pct: float | None
    resolved_failure: bool
    regression_count: int
    audit_status: str | None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this decision to a plain JSON-compatible dictionary."""
        return asdict(self)


def _is_finite_positive(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0.0
    )


def _is_finite_non_negative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0.0
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile for a non-empty sorted list."""
    index = (len(sorted_values) - 1) * fraction
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return sorted_values[low]
    weight = index - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def measure_noise_pct(timing_samples_ms: Sequence[float] | None) -> float | None:
    """Estimate relative timing noise percentage conservatively.

    Returns ``None`` if fewer than 2 finite positive samples are available
    (never fabricates zero noise). Otherwise computes both relative IQR%
    (``(p75 - p25) / median * 100``) and sample standard-deviation CV%
    (``stdev / mean * 100``) and returns ``round(max(iqr_pct, cv_pct), 4)``.
    """
    if not timing_samples_ms:
        return None

    samples = [float(x) for x in timing_samples_ms if _is_finite_positive(x)]
    if len(samples) < 2:
        return None

    samples.sort()
    median = statistics.median(samples)
    mean = statistics.fmean(samples)
    if median <= 0.0 or mean <= 0.0:
        return None

    p25 = _percentile(samples, 0.25)
    p75 = _percentile(samples, 0.75)
    iqr_pct = ((p75 - p25) / median) * 100.0
    cv_pct = (statistics.stdev(samples) / mean) * 100.0
    return round(max(iqr_pct, cv_pct), 4)


def _audit_is_disqualified(status: Any) -> bool:
    """Return True when an explicit audit status is present and not 'correct'."""
    if status is None:
        return False
    if not isinstance(status, str):
        return True
    return status.strip().lower() != "correct"


def _extract_best_valid(
    task_result: dict[str, Any],
    *,
    audit_map: dict[str, str] | None = None,
) -> tuple[int, float | None, float | None, list[str]]:
    """Extract valid candidate metrics from a task result payload.

    Accepts either ``{"candidates": [...]}`` or ``{"results": [...]}``.
    Excludes any candidate whose ``status != "correct"`` or whose explicit
    ``audit_status`` (or ``audit_map[case_id]``) is non-``None`` and not
    ``"correct"``.

    Returns ``(valid_count, best_median_ms, best_noise_pct, valid_strategies)``.
    """
    raw_items = task_result.get("candidates")
    if raw_items is None:
        raw_items = task_result.get("results")
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return (0, None, None, [])

    valid_count = 0
    best_median_ms: float | None = None
    best_noise_pct: float | None = None
    valid_strategies: list[str] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue

        if item.get("status") != "correct":
            continue

        if _audit_is_disqualified(item.get("audit_status")):
            continue

        case_id = item.get("case_id")
        if audit_map is not None and case_id is not None and case_id in audit_map:
            if _audit_is_disqualified(audit_map[case_id]):
                continue

        valid_count += 1

        strategy = item.get("strategy")
        if isinstance(strategy, str) and strategy and strategy not in valid_strategies:
            valid_strategies.append(strategy)

        median_raw = item.get("median_ms")
        timing_samples = item.get("timing_samples_ms")
        median_ms: float | None = None
        if _is_finite_positive(median_raw):
            median_ms = float(median_raw)
        elif isinstance(timing_samples, Sequence) and not isinstance(
            timing_samples, (str, bytes)
        ):
            clean_samples = [float(x) for x in timing_samples if _is_finite_positive(x)]
            if clean_samples:
                median_ms = float(statistics.median(clean_samples))

        if median_ms is None:
            continue

        noise_raw = item.get("noise_pct")
        if _is_finite_non_negative(noise_raw):
            noise_pct: float | None = float(noise_raw)
        else:
            noise_pct = measure_noise_pct(timing_samples)

        if best_median_ms is None or median_ms < best_median_ms:
            best_median_ms = median_ms
            best_noise_pct = noise_pct

    return (valid_count, best_median_ms, best_noise_pct, valid_strategies)


def _make_decision(
    *,
    promoted: bool,
    reason: str,
    origin_task_id: str,
    target_task_id: str,
    origin_correct: bool,
    matched_budget: bool,
    baseline_correct_count: int = 0,
    candidate_correct_count: int = 0,
    baseline_best_ms: float | None = None,
    candidate_best_ms: float | None = None,
    speedup_ratio: float | None = None,
    gain_pct: float | None = None,
    noise_pct: float | None = None,
    required_gain_pct: float | None = None,
    resolved_failure: bool = False,
    regression_count: int = 0,
    audit_status: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> ValidationDecision:
    return ValidationDecision(
        promoted=promoted,
        status="validated" if promoted else "rejected",
        reason=reason,
        origin_task_id=origin_task_id,
        target_task_id=target_task_id,
        origin_correct=origin_correct,
        matched_budget=matched_budget,
        baseline_correct_count=baseline_correct_count,
        candidate_correct_count=candidate_correct_count,
        baseline_best_ms=baseline_best_ms,
        candidate_best_ms=candidate_best_ms,
        speedup_ratio=speedup_ratio,
        gain_pct=gain_pct,
        noise_pct=noise_pct,
        required_gain_pct=required_gain_pct,
        resolved_failure=resolved_failure,
        regression_count=regression_count,
        audit_status=audit_status,
        evidence=dict(evidence) if evidence is not None else {},
    )


def evaluate_transfer(
    baseline_task_result: dict[str, Any],
    candidate_task_result: dict[str, Any],
    *,
    origin_task_id: str,
    target_task_id: str,
    origin_correct: bool = True,
    audit_status: str | None = None,
    candidate_audit_map: dict[str, str] | None = None,
    min_gain_pct: float = MIN_SPEEDUP_GAIN_PCT,
    noise_multiplier: float = NOISE_MULTIPLIER,
    incumbent_best_ms: float | None = None,
    incumbent_noise_pct: float | None = None,
    mutation_type: str | None = None,
    matched_budget: bool = True,
) -> ValidationDecision:
    """Evaluate whether a mutated skill passes cross-task promotion gates.

    Inputs are never mutated. Gates are checked strictly in order:
    1. ``origin_not_correct`` (exempt when ``mutation_type == "instruction"``)
    2. ``same_origin_and_target_task``
    3. ``unmatched_budget``
    4. ``audit_disqualified``
    5. ``correctness_regression``
    6. ``resolved_failure`` (promote)
    7. ``missing_timing``
    8. ``insufficient_timing_samples`` (when all noise estimates are missing)
    9. ``verified_speedup`` (promote when ``gain_pct > max(min_gain_pct, noise_multiplier * noise_pct)``
       measured against ``min(current_gen_base, all_time_incumbent)``)
    10. ``below_gain_or_noise_threshold`` (reject)
    """
    is_instruction = str(mutation_type or "").strip().lower() == "instruction"
    if not origin_correct and not is_instruction:
        return _make_decision(
            promoted=False,
            reason="origin_not_correct",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            audit_status=audit_status,
        )

    if origin_task_id == target_task_id:
        return _make_decision(
            promoted=False,
            reason="same_origin_and_target_task",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            audit_status=audit_status,
        )

    if not matched_budget:
        return _make_decision(
            promoted=False,
            reason="unmatched_budget",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            audit_status=audit_status,
        )

    if _audit_is_disqualified(audit_status):
        return _make_decision(
            promoted=False,
            reason="audit_disqualified",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            audit_status=audit_status,
        )

    (
        baseline_correct_count,
        baseline_best_ms,
        baseline_noise_pct,
        baseline_strategies,
    ) = _extract_best_valid(baseline_task_result)

    (
        candidate_correct_count,
        candidate_best_ms,
        candidate_noise_pct,
        candidate_strategies,
    ) = _extract_best_valid(candidate_task_result, audit_map=candidate_audit_map)

    regression_count = max(0, baseline_correct_count - candidate_correct_count)
    evidence: dict[str, Any] = {
        "baseline_strategies": baseline_strategies,
        "candidate_strategies": candidate_strategies,
        "baseline_noise_pct": baseline_noise_pct,
        "candidate_noise_pct": candidate_noise_pct,
        "incumbent_best_ms": incumbent_best_ms if _is_finite_positive(incumbent_best_ms) else None,
        "incumbent_noise_pct": incumbent_noise_pct if _is_finite_non_negative(incumbent_noise_pct) else None,
        "current_gen_base_ms": baseline_best_ms,
        "min_gain_pct": min_gain_pct,
        "noise_multiplier": float(noise_multiplier),
        "min_timing_samples": MIN_TIMING_SAMPLES,
    }

    if candidate_correct_count < baseline_correct_count:
        return _make_decision(
            promoted=False,
            reason="correctness_regression",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            baseline_correct_count=baseline_correct_count,
            candidate_correct_count=candidate_correct_count,
            baseline_best_ms=baseline_best_ms,
            candidate_best_ms=candidate_best_ms,
            noise_pct=(
                max(baseline_noise_pct or 0.0, candidate_noise_pct or 0.0)
                if baseline_noise_pct is not None or candidate_noise_pct is not None
                else None
            ),
            resolved_failure=False,
            regression_count=regression_count,
            audit_status=audit_status,
            evidence=evidence,
        )

    if baseline_correct_count == 0 and candidate_correct_count > 0:
        return _make_decision(
            promoted=True,
            reason="resolved_failure",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            baseline_correct_count=baseline_correct_count,
            candidate_correct_count=candidate_correct_count,
            baseline_best_ms=baseline_best_ms,
            candidate_best_ms=candidate_best_ms,
            noise_pct=candidate_noise_pct,
            resolved_failure=True,
            regression_count=0,
            audit_status=audit_status,
            evidence=evidence,
        )

    inc_ms = float(incumbent_best_ms) if _is_finite_positive(incumbent_best_ms) else None
    inc_noise = float(incumbent_noise_pct) if _is_finite_non_negative(incumbent_noise_pct) else None
    if baseline_best_ms is not None and _is_finite_positive(baseline_best_ms):
        effective_baseline_ms: float | None = (
            min(float(baseline_best_ms), inc_ms) if inc_ms is not None else float(baseline_best_ms)
        )
    else:
        effective_baseline_ms = inc_ms
    evidence["effective_baseline_ms"] = effective_baseline_ms
    evidence["anchored_to_incumbent"] = bool(
        inc_ms is not None
        and effective_baseline_ms is not None
        and inc_ms <= effective_baseline_ms
    )

    if (
        effective_baseline_ms is None
        or candidate_best_ms is None
        or not _is_finite_positive(effective_baseline_ms)
        or not _is_finite_positive(candidate_best_ms)
    ):
        return _make_decision(
            promoted=False,
            reason="missing_timing",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            baseline_correct_count=baseline_correct_count,
            candidate_correct_count=candidate_correct_count,
            baseline_best_ms=effective_baseline_ms,
            candidate_best_ms=candidate_best_ms,
            resolved_failure=False,
            regression_count=0,
            audit_status=audit_status,
            evidence=evidence,
        )

    speedup_ratio = effective_baseline_ms / candidate_best_ms
    gain_pct = (speedup_ratio - 1.0) * 100.0

    if baseline_noise_pct is None and candidate_noise_pct is None and inc_noise is None:
        return _make_decision(
            promoted=False,
            reason="insufficient_timing_samples",
            origin_task_id=origin_task_id,
            target_task_id=target_task_id,
            origin_correct=origin_correct,
            matched_budget=matched_budget,
            baseline_correct_count=baseline_correct_count,
            candidate_correct_count=candidate_correct_count,
            baseline_best_ms=effective_baseline_ms,
            candidate_best_ms=candidate_best_ms,
            speedup_ratio=round(speedup_ratio, 6),
            gain_pct=round(gain_pct, 4),
            noise_pct=None,
            required_gain_pct=None,
            resolved_failure=False,
            regression_count=0,
            audit_status=audit_status,
            evidence=evidence,
        )

    combined_noise_pct = max(baseline_noise_pct or 0.0, candidate_noise_pct or 0.0, inc_noise or 0.0)
    required_gain_pct = max(float(min_gain_pct), float(noise_multiplier) * combined_noise_pct)
    promoted = gain_pct > required_gain_pct

    return _make_decision(
        promoted=promoted,
        reason="verified_speedup" if promoted else "below_gain_or_noise_threshold",
        origin_task_id=origin_task_id,
        target_task_id=target_task_id,
        origin_correct=origin_correct,
        matched_budget=matched_budget,
        baseline_correct_count=baseline_correct_count,
        candidate_correct_count=candidate_correct_count,
        baseline_best_ms=effective_baseline_ms,
        candidate_best_ms=candidate_best_ms,
        speedup_ratio=round(speedup_ratio, 6),
        gain_pct=round(gain_pct, 4),
        noise_pct=round(combined_noise_pct, 4),
        required_gain_pct=round(required_gain_pct, 4),
        resolved_failure=False,
        regression_count=0,
        audit_status=audit_status,
        evidence=evidence,
    )


def evaluate_multi_task_outcomes(
    target_decisions: list[dict[str, Any]],
    *,
    noise_multiplier: float = NOISE_MULTIPLIER,
) -> tuple[bool, str]:
    """Promote when: 0 correctness regressions, >=1 verified win, and no target regresses > noise_multiplier * noise."""
    if not target_decisions:
        return False, "no_valid_transfer_target"
    hard_fail_reasons = {
        "correctness_regression",
        "audit_disqualified",
        "origin_not_correct",
        "same_origin_and_target_task",
        "unmatched_budget",
    }
    for td in target_decisions:
        reason = str(td.get("reason") or "")
        if int(td.get("regression_count") or 0) > 0 or reason in hard_fail_reasons:
            return False, reason or "correctness_regression"
    wins = [td for td in target_decisions if td.get("promoted")]
    if not wins:
        return False, str(target_decisions[0].get("reason") or "below_gain_or_noise_threshold")
    for td in target_decisions:
        if td.get("promoted"):
            continue
        gain_pct = td.get("gain_pct")
        noise_pct = float(td.get("noise_pct") or 0.0)
        if gain_pct is not None and float(gain_pct) < -(float(noise_multiplier) * noise_pct):
            return False, "latency_regression_exceeds_noise"
    return True, "verified_multi_task_transfer"


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_tags(raw: Any) -> set[str]:
    if not raw or isinstance(raw, (str, bytes)):
        return set()
    return {str(tag).strip().lower() for tag in raw if str(tag).strip()}


def _is_unsolved_entry(entry: dict[str, Any] | None) -> bool:
    if not entry:
        return True
    if entry.get("solved") is False:
        return True
    if "best_correct_count" in entry:
        return (entry.get("best_correct_count") or 0) == 0
    if "correct_count" in entry:
        return (entry.get("correct_count") or 0) == 0
    if "status" in entry:
        return entry.get("status") != "correct"
    return False


def _entry_best_speedup(entry: dict[str, Any] | None) -> float | None:
    if not entry:
        return None
    for key in ("best_speedup", "speedup_ratio", "best_speedup_ratio", "speedup"):
        val = entry.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
            return float(val)
    return None


def select_transfer_targets(
    proposal: Any,
    dev_tasks: Sequence[dict[str, Any]],
    leaderboard_tasks: dict[str, dict[str, Any]] | None = None,
    *,
    count: int = DEFAULT_TRANSFER_TASK_COUNT,
) -> list[str]:
    """Deterministically select up to ``count`` distinct transfer target dev tasks."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count!r}")
    origin_task_id = str(_get_field(proposal, "origin_task_id", "") or "").strip()

    tasks_by_id: dict[str, dict[str, Any]] = {}
    for task in dev_tasks:
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id", "") or "").strip()
        if task_id:
            tasks_by_id[task_id] = task

    eligible = [
        (task_id, task)
        for task_id, task in tasks_by_id.items()
        if task_id != origin_task_id
    ]
    if not eligible:
        raise ValueError(
            f"No eligible development task available for transfer from {origin_task_id!r}"
        )

    selected: list[str] = []
    preferred = str(_get_field(proposal, "target_transfer_task_id", "") or "").strip()
    if preferred and preferred != origin_task_id and preferred in tasks_by_id:
        selected.append(preferred)

    origin_task = tasks_by_id.get(origin_task_id, {})
    origin_family = str(
        _get_field(proposal, "family")
        or origin_task.get("family")
        or ""
    ).strip().lower()
    proposal_tags = _normalize_tags(_get_field(proposal, "tags"))
    if not proposal_tags:
        proposal_tags = _normalize_tags(origin_task.get("tags"))

    lb = leaderboard_tasks or {}

    scored: list[tuple[int, str]] = []
    for task_id, task in eligible:
        if task_id in selected:
            continue
        score = 0
        task_family = str(task.get("family", "") or "").strip().lower()
        if origin_family and task_family and task_family == origin_family:
            score += 4

        task_tags = _normalize_tags(task.get("tags"))
        if proposal_tags and task_tags:
            score += 2 * len(proposal_tags & task_tags)

        lb_entry = lb.get(task_id)
        if _is_unsolved_entry(lb_entry):
            score += 3

        best_speedup = _entry_best_speedup(lb_entry)
        if best_speedup is not None and best_speedup < 1.0:
            score += 2

        scored.append((-score, task_id))

    scored.sort()
    for _, task_id in scored:
        if len(selected) >= count:
            break
        selected.append(task_id)
    return selected[:count]


def select_transfer_target(
    proposal: Any,
    dev_tasks: Sequence[dict[str, Any]],
    leaderboard_tasks: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Deterministically select a single transfer target dev task distinct from origin."""
    return select_transfer_targets(proposal, dev_tasks, leaderboard_tasks=leaderboard_tasks, count=1)[0]


def rank_and_cap_proposals(
    proposals: Sequence[Any],
    *,
    max_count: int = MAX_VALIDATED_PER_GEN,
) -> tuple[list[Any], list[Any]]:
    """Deterministically rank proposals and split into ``(selected, deferred)``.

    Priority order:
    1. Has non-empty ``evidence_claims``
    2. Has non-empty ``failure_conditions``
    3. Has valid ``target_transfer_task_id`` (non-empty and != ``origin_task_id``)
    4. Larger ``tags`` count
    5. ``title`` ascending
    """

    def _sort_key(proposal: Any) -> tuple[int, int, int, int, str]:
        evidence_claims = _get_field(proposal, "evidence_claims")
        failure_conditions = _get_field(proposal, "failure_conditions")
        origin_id = str(_get_field(proposal, "origin_task_id", "") or "").strip()
        target_id = str(_get_field(proposal, "target_transfer_task_id", "") or "").strip()
        tags = _normalize_tags(_get_field(proposal, "tags"))
        title = str(_get_field(proposal, "title", "") or "")

        has_evidence = 1 if evidence_claims else 0
        has_failures = 1 if failure_conditions else 0
        has_valid_target = 1 if (target_id and target_id != origin_id) else 0
        return (-has_evidence, -has_failures, -has_valid_target, -len(tags), title)

    ranked = sorted(proposals, key=_sort_key)
    cap = max(0, max_count)
    return (ranked[:cap], ranked[cap:])


__all__ = [
    "DEFAULT_TRANSFER_TASK_COUNT",
    "MAX_VALIDATED_PER_GEN",
    "MIN_SPEEDUP_GAIN_PCT",
    "MIN_TIMING_SAMPLES",
    "NOISE_MULTIPLIER",
    "ValidationDecision",
    "evaluate_transfer",
    "measure_noise_pct",
    "rank_and_cap_proposals",
    "select_transfer_target",
    "select_transfer_targets",
]
