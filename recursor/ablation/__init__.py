"""Day 5 sealed 8-task 3-way held-out ablation package for RECURSOR."""

from recursor.ablation.prompts import (
    ARMS,
    STRATEGIES,
    build_arm_prompt,
    load_heldout_tasks,
    load_sealed_heldout_prompt,
    verify_frozen_gen5,
)
from recursor.ablation.analysis import (
    audit_heldout_leakage,
    compute_ablation_metrics,
    export_sanitized_replay,
)
from recursor.ablation.orchestrator import run_ablation
from recursor.ablation.replay import verify_replay_bundle

__all__ = [
    "ARMS",
    "STRATEGIES",
    "audit_heldout_leakage",
    "build_arm_prompt",
    "compute_ablation_metrics",
    "export_sanitized_replay",
    "load_heldout_tasks",
    "load_sealed_heldout_prompt",
    "run_ablation",
    "verify_frozen_gen5",
    "verify_replay_bundle",
]
