"""Prompt composition utilities for RECURSOR Day 3 evolution.

Stdlib-only Python 3.12 module for building deterministic, leak-free generation
and reflection prompts while enforcing development-split isolation via
``recursor.benchmarks``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from recursor import benchmarks

STRATEGIES: tuple[str, ...] = ("direct", "memory", "parallel")

EVOLUTION_STRATEGY_INSTRUCTIONS: dict[str, str] = {
    "direct": (
        "Strategy (direct): Implement a clean, straightforward, correctness-first CUDA "
        "solution following the contract directly. Focus on exact indexing, boundary and "
        "edge-case guards, numerical accuracy, and simple global-memory accesses."
    ),
    "memory": (
        "Strategy (memory): Optimize the CUDA kernel's memory hierarchy usage while "
        "preserving exact mathematical correctness and boundary guards. Focus on coalesced "
        "global memory accesses, shared-memory tiling with bank-conflict avoidance, "
        "read-only/constant caching where applicable, and vectorized loads/stores when aligned."
    ),
    "parallel": (
        "Strategy (parallel): Optimize parallel execution and throughput while preserving "
        "exact mathematical correctness and boundary guards. Focus on warp-level primitives "
        "and shuffles where appropriate, balanced block dimensions and occupancy, thread "
        "coarsening or grid-stride loops, minimal divergence, and minimal synchronization."
    ),
}

REFLECTION_MODEL = "anthropic/claude-haiku-5-5"
VALID_FAMILIES: tuple[str, ...] = (
    "memory_layout",
    "reductions",
    "tiled_numerics",
    "stencils",
)
MAX_SKILLS_IN_PROMPT = 3
MAX_PROPOSALS_CAP = 2
MAX_INSTRUCTION_OVERRIDE_CHARS = 1200
MAX_PARENT_SOURCE_CHARS = 6000
MAX_FEEDBACK_ITEMS = 6
MAX_FEEDBACK_TEXT_CHARS = 500
MAX_SKILL_BODY_CHARS = 2400

FORBIDDEN_REFLECTION_KEYS: frozenset[str] = frozenset(
    {
        "reference_source",
        "reference_code",
        "baseline_solution",
        "test_files",
        "test_source",
        "hidden_tests",
        "hidden_test",
        "solution_reference",
        "api_key",
        "backboard_api_key",
        "kaggle_key",
        "secret",
        "token",
        "password",
        "authorization",
        "private_key",
        "credentials",
        "env",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{12,}"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret|token|password|kaggle[_-]?key)\s*([:=])\s*['\"]?[^\s'\",;]{8,}['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
)

_OUTPUT_CONTRACT_REMINDER = (
    "Output contract reminder: Return ONLY valid, complete, compilable CUDA C++ "
    "source code for `solution.cu`. Do not include markdown prose, explanations, "
    "or extra commentary outside the CUDA source file."
)


def sha256_text(text: str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a UTF-8 string."""
    if not isinstance(text, str):
        raise TypeError(f"sha256_text expects str, got {type(text).__name__}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _redact_secrets(text: str) -> str:
    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def _bound_text(text: str, limit: int) -> str:
    cleaned = _redact_secrets(text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if len(cleaned) <= limit:
        return cleaned
    suffix = "\n...[truncated]"
    return cleaned[: max(0, limit - len(suffix))].rstrip() + suffix


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _unwrap_skill(item: Any) -> Any:
    """Accept either a Skill-like object or a RetrievalResult with ``.skill``."""
    if isinstance(item, Mapping) and "skill" in item and item["skill"] is not None:
        return item["skill"]
    inner = getattr(item, "skill", None)
    if inner is not None:
        return inner
    return item


def _extract_skill_metadata(item: Any) -> dict[str, Any]:
    skill = _unwrap_skill(item)
    skill_id = str(_get_field(skill, "skill_id", "") or "").strip()
    title = _bound_text(str(_get_field(skill, "title", "") or "Untitled Skill"), 160)
    version_raw = _get_field(skill, "version", 1)
    version = str(version_raw).strip() if version_raw is not None else "1"
    family = str(_get_field(skill, "family", "") or "").strip()

    raw_tags = _get_field(skill, "tags", ()) or ()
    if isinstance(raw_tags, (str, bytes)):
        tags = [_bound_text(str(raw_tags), 64)] if str(raw_tags).strip() else []
    else:
        tags = [_bound_text(str(t), 64) for t in raw_tags if str(t).strip()][:8]

    raw_failures = _get_field(skill, "failure_conditions", ()) or ()
    if isinstance(raw_failures, (str, bytes)):
        failure_conditions = (
            [_bound_text(str(raw_failures), 240)] if str(raw_failures).strip() else []
        )
    else:
        failure_conditions = [
            _bound_text(str(fc), 240) for fc in raw_failures if str(fc).strip()
        ][:6]

    body = _bound_text(str(_get_field(skill, "body", "") or ""), MAX_SKILL_BODY_CHARS)
    digest_field = _get_field(skill, "content_sha256", None) or _get_field(
        skill, "sha256", None
    )
    if isinstance(digest_field, str) and digest_field.strip():
        skill_hash = digest_field.strip()
    else:
        hash_payload = json.dumps(
            {
                "skill_id": skill_id,
                "version": version,
                "title": title,
                "tags": tags,
                "failure_conditions": failure_conditions,
                "body": body,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        skill_hash = sha256_text(hash_payload)

    return {
        "skill_id": skill_id,
        "title": title,
        "version": version,
        "family": family,
        "tags": tags,
        "failure_conditions": failure_conditions,
        "body": body,
        "hash": skill_hash,
    }


def format_skills_block(retrieved_skills: Sequence[Any]) -> str:
    """Format up to 3 validated skills into a concise, secret-safe prompt block.

    Accepts either ``Skill`` objects or ``RetrievalResult`` objects (with a
    ``.skill`` attribute). Raw ``origin_source`` payloads are never included.
    """
    if not retrieved_skills:
        return ""

    entries: list[str] = []
    for raw_item in list(retrieved_skills)[:MAX_SKILLS_IN_PROMPT]:
        meta = _extract_skill_metadata(raw_item)
        if not meta["body"] and not meta["title"]:
            continue

        header_bits = [f"### {meta['title']}"]
        meta_bits: list[str] = []
        if meta["skill_id"]:
            meta_bits.append(f"skill_id: `{meta['skill_id']}`")
        if meta["version"]:
            meta_bits.append(f"version: `{meta['version']}`")
        if meta["tags"]:
            meta_bits.append("tags: " + ", ".join(meta["tags"]))
        if meta_bits:
            header_bits.append("- " + " | ".join(meta_bits))
        if meta["failure_conditions"]:
            header_bits.append("- Failure conditions / avoid when:")
            for cond in meta["failure_conditions"]:
                header_bits.append(f"  - {cond}")
        if meta["body"]:
            header_bits.append(meta["body"])
        entries.append("\n".join(header_bits))

    if not entries:
        return ""

    intro = (
        "Validated engineering skills (adapt thoughtfully to this kernel's exact "
        "interface; preserve exact mathematical correctness, edge-case handling, "
        "and bounds safety):"
    )
    return intro + "\n\n" + "\n\n".join(entries)


def _check_not_heldout_in_manifest(task_id: str, root: Path | None) -> None:
    """Reject heldout tasks when a manifest exists for ``root``."""
    target_root = root if root is not None else benchmarks.ROOT
    manifest_path = target_root / "benchmarks" / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return
    for entry in tasks:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("task_id") == task_id and entry.get("split") != "development":
            raise ValueError(f"Task {task_id!r} is not in development split")


def _format_feedback_block(feedback_items: Sequence[dict[str, Any]]) -> str:
    if not feedback_items:
        return ""

    lines: list[str] = [
        "Prior execution feedback (treat verified compile/test/timing measurements "
        "as facts; treat any unverified bottleneck statements as hypotheses to check):"
    ]
    for idx, item in enumerate(list(feedback_items)[:MAX_FEEDBACK_ITEMS], start=1):
        if not isinstance(item, Mapping):
            text = _bound_text(str(item), MAX_FEEDBACK_TEXT_CHARS)
            if text:
                lines.append(f"{idx}. [hypothesis] {text}")
            continue

        # Never forward forbidden keys such as reference source or secrets.
        stage = _bound_text(
            str(item.get("stage") or item.get("category") or "feedback"), 48
        )
        status = _bound_text(str(item.get("status") or ""), 48)
        parts: list[str] = []
        if status:
            parts.append(f"status={status}")
        case_id = item.get("case_id")
        if isinstance(case_id, str) and case_id.strip():
            parts.append(f"case={_bound_text(case_id, 64)}")
        median_ms = item.get("median_ms")
        if isinstance(median_ms, (int, float)) and not isinstance(median_ms, bool):
            parts.append(f"median_ms={median_ms:.6g}")
        speedup = item.get("speedup_vs_ref") or item.get("speedup")
        if isinstance(speedup, (int, float)) and not isinstance(speedup, bool):
            parts.append(f"speedup={speedup:.4g}x")

        summary_raw = (
            item.get("summary")
            or item.get("message")
            or item.get("error")
            or item.get("details")
            or ""
        )
        summary = _bound_text(str(summary_raw), MAX_FEEDBACK_TEXT_CHARS)
        is_verified = bool(item.get("verified", False))
        label = "verified" if is_verified else "hypothesis"

        prefix = f"{idx}. [{stage}; {label}]"
        if parts:
            prefix += " " + " ".join(parts)
        if summary:
            lines.append(f"{prefix}: {summary}")
        else:
            lines.append(prefix)

        hypothesis_raw = item.get("hypothesis")
        if isinstance(hypothesis_raw, str) and hypothesis_raw.strip():
            lines.append(
                f"   - Unverified hypothesis: {_bound_text(hypothesis_raw, MAX_FEEDBACK_TEXT_CHARS)}"
            )

    return "\n".join(lines)


def _format_parent_source_block(parent_source: str | None) -> str:
    if parent_source is None or not isinstance(parent_source, str):
        return ""
    bounded = _bound_text(parent_source, MAX_PARENT_SOURCE_CHARS)
    if not bounded:
        return ""
    return (
        "Prior incumbent candidate kernel (for targeted improvement; this is a "
        "previous candidate implementation, never a hidden reference solution):\n"
        f"```cuda\n{bounded}\n```"
    )


def _format_incumbent_block(incumbent_summary: Mapping[str, Any] | None) -> str:
    if not isinstance(incumbent_summary, Mapping):
        return ""
    bits: list[str] = []
    gen = incumbent_summary.get("generation")
    if isinstance(gen, int) and not isinstance(gen, bool):
        bits.append(f"gen={gen}")
    strategy = incumbent_summary.get("strategy")
    if isinstance(strategy, str) and strategy.strip():
        bits.append(f"strategy={_bound_text(strategy, 32)}")
    median_ms = incumbent_summary.get("median_ms")
    if isinstance(median_ms, (int, float)) and not isinstance(median_ms, bool) and median_ms > 0:
        bits.append(f"incumbent_median_ms={float(median_ms):.4f}")
    best_verified = incumbent_summary.get("best_verified_ms")
    if isinstance(best_verified, (int, float)) and not isinstance(best_verified, bool) and best_verified > 0:
        bits.append(f"best_verified_ms={float(best_verified):.4f}")
    if not bits:
        return ""
    return (
        "Verified incumbent anchor (this task already has a passing solution — "
        "preserve exact correctness, bounds, and large-N edge cases while aiming "
        "to match or beat the latency target):\n"
        "- " + " | ".join(bits)
    )


def compose_generation_prompt(
    task_id: str,
    strategy: str,
    *,
    root: Path | None = None,
    base_prompt: str | None = None,
    retrieved_skills: Sequence[Any] = (),
    feedback_items: Sequence[dict[str, Any]] = (),
    instruction_override: str | None = None,
    parent_source: str | None = None,
    incumbent_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose a deterministic, development-only CUDA generation prompt.

    When ``base_prompt`` is omitted, ``benchmarks.prompt_for`` is called so
    held-out tasks are strictly rejected. When ``base_prompt`` is provided, the
    manifest (if present under ``root`` or ``benchmarks.ROOT``) is still checked
    to prevent accidental held-out leakage.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"task_id must be a non-empty string, got {task_id!r}")
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unsupported strategy {strategy!r}; expected one of {STRATEGIES}"
        )

    if base_prompt is None:
        resolved_base = benchmarks.prompt_for(task_id, root=root or benchmarks.ROOT)
    else:
        if not isinstance(base_prompt, str) or not base_prompt.strip():
            raise ValueError("base_prompt must be a non-empty string when provided")
        _check_not_heldout_in_manifest(task_id, root)
        resolved_base = base_prompt

    directive = EVOLUTION_STRATEGY_INSTRUCTIONS[strategy]
    if isinstance(instruction_override, str) and instruction_override.strip():
        directive = _bound_text(instruction_override, MAX_INSTRUCTION_OVERRIDE_CHARS)

    selected_skills = list(retrieved_skills)[:MAX_SKILLS_IN_PROMPT]
    skill_ids: list[str] = []
    skill_hashes: dict[str, str] = {}
    for raw_item in selected_skills:
        meta = _extract_skill_metadata(raw_item)
        sid = meta["skill_id"]
        if sid:
            skill_ids.append(sid)
            skill_hashes[sid] = meta["hash"]

    sections: list[str] = [
        resolved_base.rstrip(),
        directive,
    ]

    skills_block = format_skills_block(selected_skills)
    if skills_block:
        sections.append(skills_block)

    incumbent_block = _format_incumbent_block(incumbent_summary)
    if incumbent_block:
        sections.append(incumbent_block)

    feedback_block = _format_feedback_block(feedback_items)
    if feedback_block:
        sections.append(feedback_block)

    parent_block = _format_parent_source_block(parent_source)
    if parent_block:
        sections.append(parent_block)

    sections.append(_OUTPUT_CONTRACT_REMINDER)

    prompt_text = "\n\n".join(sections).rstrip() + "\n"
    return {
        "prompt": prompt_text,
        "prompt_sha256": sha256_text(prompt_text),
        "task_id": task_id,
        "strategy": strategy,
        "skill_ids": skill_ids,
        "skill_hashes": skill_hashes,
        "feedback_count": len(feedback_items),
    }


def _sanitize_reflection_value(value: Any, *, key_path: str = "") -> Any:
    """Recursively drop/reject forbidden keys and redact secret-like strings."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            norm = key_str.strip().lower().replace("-", "_")
            if norm in FORBIDDEN_REFLECTION_KEYS or any(
                bad in norm for bad in ("api_key", "secret", "password", "private_key")
            ):
                raise ValueError(
                    f"Forbidden key {key_str!r} in reflection payload"
                    + (f" at {key_path}" if key_path else "")
                )
            child_path = f"{key_path}.{key_str}" if key_path else key_str
            cleaned[key_str] = _sanitize_reflection_value(v, key_path=child_path)
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_reflection_value(item, key_path=f"{key_path}[]")
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            _sanitize_reflection_value(item, key_path=f"{key_path}[]")
            for item in value
        ]
    if isinstance(value, str):
        return _bound_text(value, 1200)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _bound_text(str(value), 400)


def _format_existing_skills_catalog(existing_skills: Sequence[Any]) -> str:
    if not existing_skills:
        return "[]"
    catalog: list[dict[str, Any]] = []
    for raw_item in existing_skills:
        meta = _extract_skill_metadata(raw_item)
        catalog.append(
            {
                "skill_id": meta["skill_id"],
                "title": meta["title"],
                "version": meta["version"],
                "family": meta["family"],
                "tags": meta["tags"],
            }
        )
    return json.dumps(catalog, indent=2, sort_keys=True)


def compose_reflection_prompt(
    generation: int,
    task_summaries: Sequence[dict[str, Any]],
    *,
    existing_skills: Sequence[Any] = (),
    max_proposals: int = 2,
    valid_dev_task_ids: Sequence[str] = (),
    require_instruction_mutation: bool | None = None,
) -> dict[str, Any]:
    """Build a structured JSON-only reflection prompt for ``anthropic/claude-haiku-5-5``.

    Strictly rejects forbidden keys (reference code, hidden tests, credentials)
    and any task ID outside ``valid_dev_task_ids`` when provided.
    """
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"generation must be a non-negative int, got {generation!r}")
    if isinstance(max_proposals, bool) or not isinstance(max_proposals, int) or max_proposals < 0:
        raise ValueError(
            f"max_proposals must be a non-negative int, got {max_proposals!r}"
        )
    capped_max_proposals = min(max_proposals, MAX_PROPOSALS_CAP)

    valid_ids_list = [str(tid).strip() for tid in valid_dev_task_ids if str(tid).strip()]
    valid_ids_set = set(valid_ids_list)

    sanitized_summaries: list[Any] = []
    for idx, summary in enumerate(task_summaries):
        if not isinstance(summary, Mapping):
            raise ValueError(
                f"task_summaries[{idx}] must be a mapping, got {type(summary).__name__}"
            )
        task_id = summary.get("task_id")
        if valid_ids_set and isinstance(task_id, str) and task_id not in valid_ids_set:
            raise ValueError(
                f"task_summaries[{idx}] references non-dev or unknown task_id {task_id!r}"
            )
        sanitized_summaries.append(
            _sanitize_reflection_value(summary, key_path=f"task_summaries[{idx}]")
        )

    families_spec = "|".join(VALID_FAMILIES)
    valid_ids_text = (
        json.dumps(sorted(valid_ids_set))
        if valid_ids_set
        else "[] (use only development task IDs present in task_summaries)"
    )

    schema_example = f"""{{
  "generation": {generation},
  "observations": ["verified facts backed by metrics/logs"],
  "hypotheses": ["unverified hypotheses explicitly labeled"],
  "proposals": [
    {{
      "title": "...",
      "summary": "...",
      "body": "Reusable engineering guidance in Markdown...",
      "family": "{families_spec}",
      "tags": ["..."],
      "origin_task_id": "CUDA/...",
      "origin_case_id": "candidate-...",
      "target_transfer_task_id": "CUDA/...",
      "recommended_strategies": ["memory", "parallel"],
      "failure_conditions": ["..."],
      "evidence_claims": ["..."],
      "hypotheses": ["..."],
      "mutation_type": "new|refine|instruction",
      "parent_id": null
    }}
  ]
}}"""

    if require_instruction_mutation is None:
        has_failures = any(
            (not s.get("solved"))
            or int(s.get("audit_disqualified_count") or 0) > 0
            or bool(s.get("failure_excerpts"))
            for s in sanitized_summaries
            if isinstance(s, Mapping)
        )
    else:
        has_failures = bool(require_instruction_mutation)

    instruction_requirement = (
        "- REQUIRED: Because one or more development tasks failed compilation, correctness, "
        "or the full-size audit, emit at least one proposal with `mutation_type: \"instruction\"` "
        "targeting that failure class (e.g., boundary/grid-stride guards, explicit synchronization, "
        "or launch-config validation) with concise reusable directive guidance in `summary`/`body`.\n"
        if has_failures and capped_max_proposals >= 1
        else ""
    )

    sections = [
        (
            f"You are the RECURSOR evolution reflector ({REFLECTION_MODEL}) analyzing "
            f"generation {generation} on CUDA development tasks only."
        ),
        (
            "Strict safety and integrity rules:\n"
            "- Never reference, invent, or request reference code, hidden tests, or held-out tasks.\n"
            "- Separate verified facts (`observations`, backed by explicit metrics/logs) from "
            "unverified reasoning (`hypotheses`).\n"
            "- When candidate `ptxas` telemetry (`registers_per_thread`, `smem_bytes`, "
            "`spill_bytes` / local-memory spills) is present, ground skills in those hardware "
            "bottlenecks (e.g., register spilling, occupancy limits, shared-memory usage).\n"
            f"- Emit at most {capped_max_proposals} proposal(s) in `proposals`.\n"
            f"{instruction_requirement}"
            "- Every proposal must have `target_transfer_task_id != origin_task_id`, and both "
            "IDs must come from `valid_dev_task_ids`.\n"
            "- Do NOT re-propose a skill for an (origin_task, target_task) pair that has already "
            "been validated or rejected in a prior generation. Prioritize extracting transferable "
            "patterns from the largest new Gen 4 incumbent gains (tiled_numerics, stencils, "
            "memory_layout) and from ptxas register/shared-memory differences.\n"
            "- Use `mutation_type: \"refine\"` with a valid `parent_id` when improving an existing "
            "skill; otherwise use `mutation_type: \"new\"` (or `\"instruction\"`) with `parent_id: null`.\n"
            "- Return ONLY a single valid JSON object matching the schema below, with no prose "
            "and no surrounding markdown fences."
        ),
        f"Valid development task IDs:\n{valid_ids_text}",
        f"Existing skills catalog:\n{_format_existing_skills_catalog(existing_skills)}",
        f"Generation {generation} sanitized development task summaries:\n{json.dumps(sanitized_summaries, indent=2, sort_keys=True)}",
        f"Required JSON output schema:\n{schema_example}",
    ]

    prompt_text = "\n\n".join(sections).rstrip() + "\n"
    return {
        "prompt": prompt_text,
        "prompt_sha256": sha256_text(prompt_text),
        "generation": generation,
        "max_proposals": capped_max_proposals,
    }
