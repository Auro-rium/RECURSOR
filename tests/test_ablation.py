"""Offline unit and end-to-end mocked tests for the Day 5 sealed 3-way ablation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from recursor import benchmarks
from recursor.ablation import (
    ARMS,
    STRATEGIES,
    audit_heldout_leakage,
    build_arm_prompt,
    compute_ablation_metrics,
    export_sanitized_replay,
    load_heldout_tasks,
    run_ablation,
    verify_frozen_gen5,
)
from recursor.ablation.execution import build_interleaved_batches
from recursor.ablation.generation import generate_ablation_candidates
from recursor.ablation.reporting import render_day5_report
from recursor.evolution.skills import SkillRegistry


class _FakeClient:
    provider = "anthropic"
    model = "claude-haiku-5-5"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, prompt: str) -> dict:
        self.calls.append(prompt)
        return {
            "source": "__global__ void k() {}\n",
            "provider": self.provider,
            "model": self.model,
            "message_id": f"msg-{len(self.calls)}",
            "thread_id": f"thr-{len(self.calls)}",
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150, "cost_usd": 0.001},
        }


class TestDay5Ablation(unittest.TestCase):
    def test_verify_frozen_gen5_and_heldout_count(self) -> None:
        frozen = verify_frozen_gen5(benchmarks.ROOT)
        self.assertEqual(
            frozen["snapshot_sha256"],
            "6d41c276b5cc51617794d8107dc51fe7d2a467a000551c475d0b54c74daeef70",
        )
        heldout = load_heldout_tasks(benchmarks.ROOT)
        self.assertEqual(len(heldout), 8)
        heldout_ids = {t["task_id"] for t in heldout}
        self.assertEqual(
            heldout_ids,
            {"CUDA/172", "CUDA/22", "CUDA/136", "CUDA/99", "CUDA/126", "CUDA/106", "CUDA/124", "CUDA/114"},
        )

    def test_arm_prompt_isolation(self) -> None:
        heldout = load_heldout_tasks(benchmarks.ROOT)
        cuda136 = next(t for t in heldout if t["task_id"] == "CUDA/136")
        reg = SkillRegistry(benchmarks.ROOT / "runs" / "day3" / "skills")
        frozen = verify_frozen_gen5(benchmarks.ROOT)
        valid_ids = set(frozen["validated_skill_ids"])

        a = build_arm_prompt(cuda136, "arm_a_vanilla", "parallel", "BASE PROMPT", registry=reg, frozen_validated_ids=valid_ids)
        b = build_arm_prompt(cuda136, "arm_b_hardened", "parallel", "BASE PROMPT", registry=reg, frozen_validated_ids=valid_ids)
        c = build_arm_prompt(cuda136, "arm_c_recursor", "parallel", "BASE PROMPT", registry=reg, frozen_validated_ids=valid_ids)

        self.assertEqual(a["skill_ids"], [])
        self.assertNotIn("Harness engineering rules", a["prompt"])
        self.assertEqual(b["skill_ids"], [])
        self.assertIn("Harness engineering rules", b["prompt"])
        self.assertEqual(len(c["skill_ids"]), 1)
        self.assertIn("Harness engineering rules", c["prompt"])
        self.assertIn("Validated engineering skills", c["prompt"])

    def test_leakage_audit_clean_on_repo(self) -> None:
        res = audit_heldout_leakage(benchmarks.ROOT)
        self.assertTrue(res["ok"], f"Unexpected leakage findings: {res['findings']}")

    def test_generate_checkpoint_reuse_and_no_raw_prompts(self) -> None:
        heldout = load_heldout_tasks(benchmarks.ROOT)[:1]
        client = _FakeClient()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            first = generate_ablation_candidates(
                client,
                root=benchmarks.ROOT,
                out_dir=out_dir,
                parallel=2,
                arms=ARMS,
                strategies=STRATEGIES,
                tasks=heldout,
            )
            self.assertEqual(len(first), 9)
            self.assertEqual(len(client.calls), 9)

            # Second pass must reuse all 9 checkpoints (0 new API calls)
            second = generate_ablation_candidates(
                client,
                root=benchmarks.ROOT,
                out_dir=out_dir,
                parallel=2,
                arms=ARMS,
                strategies=STRATEGIES,
                tasks=heldout,
            )
            self.assertEqual(len(second), 9)
            self.assertEqual(len(client.calls), 9)

            # Ensure raw prompt text is NOT written in attempts.json
            raw_attempts = (out_dir / "attempts.json").read_text(encoding="utf-8")
            self.assertNotIn('"prompt":', raw_attempts)

    def test_interleaved_blinded_batches_and_metrics(self) -> None:
        heldout = load_heldout_tasks(benchmarks.ROOT)[:2]
        client = _FakeClient()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            attempts = generate_ablation_candidates(
                client,
                root=benchmarks.ROOT,
                out_dir=out_dir,
                parallel=2,
                arms=ARMS,
                strategies=STRATEGIES,
                tasks=heldout,
            )
            batches, unblind_map = build_interleaved_batches(
                attempts, root=benchmarks.ROOT, tasks_per_batch=2, seed=42
            )
            self.assertEqual(len(batches), 1)
            # 2 tasks * (1 ref + 9 candidates) = 20 cases
            self.assertEqual(len(batches[0]["cases"]), 20)
            for case in batches[0]["cases"]:
                cid = case["case_id"]
                self.assertNotIn("arm-a", cid)
                self.assertNotIn("arm-b", cid)
                self.assertNotIn("arm-c", cid)

            # Build fake GPU result
            fake_results = []
            for case in batches[0]["cases"]:
                cid = case["case_id"]
                tid = case["task_id"]
                if cid.startswith("reference-"):
                    ms = 1.0
                else:
                    arm = unblind_map[cid]["arm"]
                    ms = {"arm_a_vanilla": 1.2, "arm_b_hardened": 1.0, "arm_c_recursor": 0.8}[arm]
                fake_results.append(
                    {
                        "case_id": cid,
                        "task_id": tid,
                        "status": "correct",
                        "timing": {"median_ms": ms, "iqr_ms": ms * 0.02},
                    }
                )
            batch_res = [
                {
                    "batch_id": batches[0]["batch_id"],
                    "elapsed_seconds": 120.0,
                    "environment": {"gpu_name": "Tesla T4"},
                    "results": fake_results,
                }
            ]
            metrics = compute_ablation_metrics(batch_res, unblind_map, attempts=attempts, root=benchmarks.ROOT)
            self.assertAlmostEqual(metrics["paired"]["c_vs_a"]["geomean_speedup"], 1.5, places=3)
            self.assertAlmostEqual(metrics["paired"]["c_vs_b"]["geomean_speedup"], 1.25, places=3)
            self.assertAlmostEqual(metrics["arms"]["arm_c_recursor"]["geomean_vs_ref"], 1.25, places=3)

            replay_path = export_sanitized_replay(metrics, out_dir / "replay.json")
            self.assertTrue(replay_path.is_file())
            from recursor.ablation.replay import verify_replay_bundle
            verified = verify_replay_bundle(replay_path)
            self.assertTrue(verified["ok"])
            self.assertEqual(verified["total_tasks"], len(metrics["tasks"]))
            leakage = audit_heldout_leakage(benchmarks.ROOT)
            html_path = render_day5_report(metrics, leakage, frozen_manifest=verify_frozen_gen5(benchmarks.ROOT), billing_usd=0.01, out_path=out_dir / "day5-report.html")
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("Sealed 8-Task 3-Way Held-Out Ablation", html_text)
            self.assertIn("#111611", html_text)
            self.assertIn("#b6f56e", html_text)

    def test_orchestrator_end_to_end_mocked(self) -> None:
        heldout = load_heldout_tasks(benchmarks.ROOT)[:1]
        client = _FakeClient()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "day5"
            # Generate directly into out_dir for 1 task to keep fast
            attempts = generate_ablation_candidates(
                client, root=benchmarks.ROOT, out_dir=out_dir, parallel=2, tasks=heldout
            )
            self.assertEqual(len(attempts), 9)

            def fake_submit(batch, bdir, kernel_id, **kwargs):
                return {
                    "batch_id": batch["batch_id"],
                    "elapsed_seconds": 60.0,
                    "environment": {"gpu_name": "Tesla T4"},
                    "results": [
                        {
                            "case_id": c["case_id"],
                            "task_id": c["task_id"],
                            "status": "correct",
                            "timing": {"median_ms": 1.0, "iqr_ms": 0.01},
                        }
                        for c in batch["cases"]
                    ],
                }

            res = run_ablation(
                phase="gpu",
                root=benchmarks.ROOT,
                out_dir=out_dir,
                tasks_per_batch=1,
                poll_seconds=0.0,
                submit_fn=fake_submit,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["gpu_batches"], 1)


if __name__ == "__main__":
    unittest.main()
