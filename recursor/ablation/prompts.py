"""Sealed held-out prompt loader and Arm A / B / C prompt composition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from recursor import benchmarks
from recursor.arena.generation import STRATEGY_INSTRUCTIONS as GEN0_STRATEGY_INSTRUCTIONS
from recursor.evolution.prompts import (
    EVOLUTION_STRATEGY_INSTRUCTIONS,
    format_skills_block,
)
from recursor.evolution.retrieval import retrieve_skills
from recursor.evolution.skills import SkillRegistry
from recursor.evolution.snapshots import verify_snapshot

ARMS: tuple[str, ...] = ("arm_a_vanilla", "arm_b_hardened", "arm_c_recursor")
ARM_LABELS: dict[str, str] = {
    "arm_a_vanilla": "A — Vanilla Haiku (Gen 0)",
    "arm_b_hardened": "B — Hardened Harness (0 Skills)",
    "arm_c_recursor": "C — RECURSOR (Frozen Gen 5)",
}
STRATEGIES: tuple[str, ...] = ("direct", "memory", "parallel")

# Evolved Gen 3-5 harness rules shared by Arm B and Arm C (no task-specific skills).
HARDENED_HARNESS_DIRECTIVE = (
    "Harness engineering rules (learned during development hardening; apply generally "
    "to this kernel without sacrificing exact correctness):\n"
    "- Bounds & large-N safety: Guard every global and shared-memory access for arbitrary "
    "sizes, non-multiples of block dimensions, zero-length inputs, and grid-stride loops.\n"
    "- Shared memory & register budget: Keep static shared memory strictly below 48 KB "
    "(SM 7.5 / Tesla T4), avoid unnecessary dynamic smem allocations, and avoid register "
    "spills to local memory (use __launch_bounds__ only when it improves occupancy cleanly).\n"
    "- Numerical & synchronization hygiene: Preserve exact output dtype/tolerance, initialize "
    "accumulators cleanly, guard __syncthreads() so all threads reach barriers uniformly, "
    "and avoid race conditions across warps/blocks.\n"
    "- Output contract reminder: Return ONLY valid, complete, compilable CUDA C++ source "
    "code for `solution.cu`. Do not include markdown prose or explanations outside the code."
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_frozen_gen5(
    root: Path = benchmarks.ROOT,
    *,
    frozen_manifest_path: Path | None = None,
    gen5_snapshot_path: Path | None = None,
) -> dict[str, Any]:
    """Verify FROZEN_GEN5.json and its content-addressed Gen 5 snapshot before unlocking heldout."""
    manifest_file = frozen_manifest_path or (root / "runs" / "day3" / "FROZEN_GEN5.json")
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Frozen Gen 5 manifest missing: {manifest_file}")
    frozen = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected_sha = frozen.get("snapshot_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("FROZEN_GEN5.json missing valid snapshot_sha256")

    snap_file = gen5_snapshot_path or (root / "runs" / "day3" / "gen-5" / "snapshot.json")
    if not snap_file.is_file():
        raise FileNotFoundError(f"Gen 5 snapshot missing: {snap_file}")
    snapshot = verify_snapshot(snap_file)
    actual_sha = snapshot.snapshot_sha256
    if actual_sha != expected_sha:
        raise ValueError(
            f"Gen 5 snapshot verification failed: expected={expected_sha} actual={actual_sha}"
        )
    return frozen


def load_heldout_tasks(root: Path = benchmarks.ROOT) -> list[dict[str, Any]]:
    """Return metadata for the 8 sealed held-out tasks in deterministic manifest order."""
    manifest = json.loads((root / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    heldout = [t for t in manifest.get("tasks", []) if t.get("split") == "heldout"]
    if len(heldout) != 8:
        raise ValueError(f"Expected 8 held-out tasks, found {len(heldout)}")
    return heldout


def load_sealed_heldout_prompt(
    task_id: str,
    root: Path = benchmarks.ROOT,
    *,
    frozen_manifest: dict[str, Any] | None = None,
) -> str:
    """Unlock one held-out prompt ONLY after Gen 5 freeze verification."""
    if frozen_manifest is None:
        verify_frozen_gen5(root)
    heldout_ids = {t["task_id"] for t in load_heldout_tasks(root)}
    if task_id not in heldout_ids:
        raise ValueError(f"Task {task_id!r} is not in the sealed held-out split")
    return benchmarks._render_prompt(task_id, root=root)


def build_arm_prompt(
    task: dict[str, Any],
    arm: str,
    strategy: str,
    base_prompt: str,
    *,
    skills_dir: Path | None = None,
    registry: SkillRegistry | None = None,
    frozen_validated_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compose a prompt for one (task, arm, strategy) cell and return metadata without raw prompt storage."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if not isinstance(base_prompt, str) or not base_prompt.strip():
        raise ValueError("base_prompt must be non-empty")

    retrieved_meta: list[dict[str, Any]] = []
    skill_ids: list[str] = []

    if arm == "arm_a_vanilla":
        prompt = f"{base_prompt.rstrip()}\n\n{GEN0_STRATEGY_INSTRUCTIONS[strategy]}\n"
    elif arm == "arm_b_hardened":
        prompt = (
            f"{base_prompt.rstrip()}\n\n"
            f"{EVOLUTION_STRATEGY_INSTRUCTIONS[strategy]}\n\n"
            f"{HARDENED_HARNESS_DIRECTIVE}\n"
        )
    else:
        reg = registry
        if reg is None and skills_dir is not None and skills_dir.is_dir():
            reg = SkillRegistry(skills_dir)
        hits = retrieve_skills(
            task,
            reg,
            limit=3,
            strategy=strategy,
            require_validated=True,
        ) if reg is not None else []
        if frozen_validated_ids is not None:
            hits = [h for h in hits if h.skill.skill_id in frozen_validated_ids]
        skill_ids = [h.skill.skill_id for h in hits]
        retrieved_meta = [h.to_dict() for h in hits]
        sections = [
            base_prompt.rstrip(),
            EVOLUTION_STRATEGY_INSTRUCTIONS[strategy],
        ]
        skills_block = format_skills_block(hits)
        if skills_block:
            sections.append(skills_block)
        sections.append(HARDENED_HARNESS_DIRECTIVE)
        prompt = "\n\n".join(sections) + "\n"

    return {
        "task_id": task["task_id"],
        "arm": arm,
        "strategy": strategy,
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "skill_ids": skill_ids,
        "retrieved_skills": retrieved_meta,
    }


def make_ablation_case_id(task_id: str, arm: str, strategy: str) -> str:
    """Build deterministic case ID such as 'day5-136-arm-c-parallel'."""
    num = task_id.split("/", 1)[1] if "/" in task_id else task_id
    arm_short = {
        "arm_a_vanilla": "arm-a",
        "arm_b_hardened": "arm-b",
        "arm_c_recursor": "arm-c",
    }[arm]
    return f"day5-{num}-{arm_short}-{strategy}"
