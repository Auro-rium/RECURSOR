"""Offline unit and integration tests for RECURSOR Day 3 evolution loop."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from recursor import cli
from recursor.evolution.orchestrator import (
    PINNED_MODEL,
    PINNED_PROVIDER,
    _is_origin_verified_correct,
    _load_gen0_baseline,
    _load_incumbents,
    _register_proposals,
    _seed_incumbents_from_baseline,
    _summary_to_eval_task_result,
    _update_incumbents,
    generate_generation_candidates,
    summarize_generation_tasks,
)
from recursor.evolution.reflection import (
    parse_reflection_response,
    reflect_on_generation,
)
from recursor.evolution.reporting import (
    build_day3_summary,
    render_day3_report,
    write_day3_report,
)
from recursor.evolution.runner import (
    DAY3_GPU_LIMIT_SECONDS,
    GLOBAL_GPU_LIMIT_SECONDS,
    audit_result_map,
    build_audit_batch_from_result,
    check_budget_available,
    poll_evolution_batch,
    prepare_evolution_batches,
)
from recursor.evolution.skills import Skill, SkillRegistry
from recursor.evolution.snapshots import build_snapshot, verify_snapshot, write_snapshot
from recursor.evolution.validation import (
    evaluate_transfer,
    measure_noise_pct,
    rank_and_cap_proposals,
    select_transfer_target,
)
from recursor.storage import BudgetExceededError, Store


def _sample_proposal(
    *,
    title: str = "Vectorized Load",
    summary: str = "Coalesce float4 loads when aligned.",
    origin_task_id: str = "CUDA/185",
    target_transfer_task_id: str = "CUDA/207",
    family: str = "memory_layout",
    body: str = "Use float4 loads when aligned to 16 bytes.",
    tags: list[str] | None = None,
    evidence_claims: list[str] | None = None,
    failure_conditions: list[str] | None = None,
) -> dict:
    return {
        "title": title,
        "summary": summary,
        "origin_task_id": origin_task_id,
        "target_transfer_task_id": target_transfer_task_id,
        "family": family,
        "tags": tags if tags is not None else ["coalescing", "vectorized"],
        "body": body,
        "evidence_claims": evidence_claims if evidence_claims is not None else ["12% speedup on CUDA/185"],
        "failure_conditions": failure_conditions if failure_conditions is not None else ["unaligned pointers"],
        "hypotheses": ["Reduces memory transactions per warp."],
        "recommended_strategies": ["memory", "parallel"],
        "mutation_type": "new",
        "parent_id": None,
    }


def _task_result(
    status: str = "correct",
    *,
    case_id: str = "c1",
    median_ms: float | None = 10.0,
    noise_pct: float | None = 2.0,
    audit_status: str | None = None,
) -> dict:
    item: dict = {"case_id": case_id, "status": status}
    if median_ms is not None:
        item["median_ms"] = median_ms
    if noise_pct is not None:
        item["noise_pct"] = noise_pct
    if audit_status is not None:
        item["audit_status"] = audit_status
    return {"candidates": [item]}


class ReflectionTests(unittest.TestCase):
    def test_parse_reflection_response_raw_json_and_markdown_fence(self):
        payload = {
            "observations": ["CUDA/185 was slow"],
            "hypotheses": ["Vectorized loads may help"],
            "proposals": [_sample_proposal()],
        }
        raw = json.dumps(payload)
        obs, hyps, accepted, rejected = parse_reflection_response(
            raw,
            generation=1,
            valid_dev_task_ids=["CUDA/185", "CUDA/207"],
        )
        self.assertEqual(obs, ("CUDA/185 was slow",))
        self.assertEqual(hyps, ("Vectorized loads may help",))
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].title, "Vectorized Load")
        self.assertEqual(rejected, ())

        fenced = f"Here are my findings:\n```json\n{raw}\n```\nEnd."
        _, _, accepted_fenced, _ = parse_reflection_response(
            fenced,
            generation=1,
            valid_dev_task_ids=["CUDA/185", "CUDA/207"],
        )
        self.assertEqual(len(accepted_fenced), 1)
        self.assertEqual(accepted_fenced[0].target_transfer_task_id, "CUDA/207")

    def test_parse_reflection_rejects_held_out_unknown_self_target_and_caps_at_two(self):
        payload = {
            "proposals": [
                _sample_proposal(title="HeldOut", origin_task_id="CUDA/172", target_transfer_task_id="CUDA/207"),
                _sample_proposal(title="Unknown", origin_task_id="CUDA/999", target_transfer_task_id="CUDA/207"),
                _sample_proposal(title="SelfTarget", origin_task_id="CUDA/185", target_transfer_task_id="CUDA/185"),
                _sample_proposal(title="SecretProp", body="leaked sk-abcdefghijklmnopqrstuvwxyz123456"),
                _sample_proposal(title="Valid1", origin_task_id="CUDA/185", target_transfer_task_id="CUDA/207"),
                _sample_proposal(title="Valid2", origin_task_id="CUDA/134", target_transfer_task_id="CUDA/189", family="reductions"),
                _sample_proposal(title="Valid3", origin_task_id="CUDA/121", target_transfer_task_id="CUDA/231", family="stencils"),
            ]
        }
        _, _, accepted, rejected = parse_reflection_response(
            json.dumps(payload),
            generation=1,
            valid_dev_task_ids=["CUDA/185", "CUDA/207", "CUDA/134", "CUDA/189", "CUDA/121", "CUDA/231"],
            max_proposals=2,
        )
        self.assertEqual(len(accepted), 2)
        titles = {p.title for p in accepted}
        self.assertEqual(titles, {"Valid1", "Valid2"})
        reasons = {r["reason"] for r in rejected}
        self.assertIn("invalid_origin_task_id", reasons)
        self.assertIn("target_transfer_equals_origin", reasons)
        self.assertIn("forbidden_secret_pattern", reasons)
        self.assertIn("exceeds_max_proposals_per_gen", reasons)

    def test_reflect_on_generation_checkpoints_hash_only_and_reuses_checkpoint(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "day3"
            registry = SkillRegistry(run_dir / "skills")
            sentinel = "UNIQUE_RAW_PROMPT_SENTINEL_XYZ"
            client = MagicMock()
            client.provider = PINNED_PROVIDER
            client.model = PINNED_MODEL
            client.generate_text.return_value = {
                "text": json.dumps({"proposals": [_sample_proposal()]}),
                "usage": {"input_tokens": 10, "output_tokens": 20},
            }
            summaries = [{"task_id": "CUDA/185", "solved": True, "note": sentinel}]

            result_1 = reflect_on_generation(
                client,
                1,
                summaries,
                registry=registry,
                run_id="day3-test",
                run_dir=run_dir,
                valid_dev_task_ids=["CUDA/185", "CUDA/207"],
            )
            self.assertEqual(result_1.status, "completed")
            self.assertEqual(client.generate_text.call_count, 1)

            ckpt_path = run_dir / "gen-1" / "reflection.json"
            self.assertTrue(ckpt_path.exists())
            ckpt_text = ckpt_path.read_text(encoding="utf-8")
            ckpt = json.loads(ckpt_text)
            self.assertEqual(len(ckpt["prompt_sha256"]), 64)
            # Raw prompt text must NOT be persisted in checkpoint.
            self.assertNotIn("prompt", {k.lower() for k in ckpt.keys()} - {"prompt_sha256"})
            self.assertNotIn(sentinel, ckpt_text)

            # Second call must reuse completed checkpoint without calling client again.
            result_2 = reflect_on_generation(
                client,
                1,
                summaries,
                registry=registry,
                run_id="day3-test",
                run_dir=run_dir,
                valid_dev_task_ids=["CUDA/185", "CUDA/207"],
            )
            self.assertEqual(client.generate_text.call_count, 1)
            self.assertEqual(result_1.prompt_sha256, result_2.prompt_sha256)

    def test_reflect_on_generation_handles_malformed_json_and_inference_error(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "day3"
            registry = SkillRegistry(run_dir / "skills")
            summaries = [{"task_id": "CUDA/185", "solved": False}]

            client_bad = MagicMock()
            client_bad.provider = PINNED_PROVIDER
            client_bad.model = PINNED_MODEL
            client_bad.generate_text.return_value = {"text": "{not valid json"}
            res_bad = reflect_on_generation(
                client_bad,
                1,
                summaries,
                registry=registry,
                run_id="day3-test",
                run_dir=run_dir / "bad_json",
                valid_dev_task_ids=["CUDA/185", "CUDA/207"],
            )
            self.assertEqual(res_bad.status, "parse_error")
            self.assertTrue(res_bad.error_type)

            client_err = MagicMock()
            client_err.provider = PINNED_PROVIDER
            client_err.model = PINNED_MODEL
            client_err.generate_text.side_effect = RuntimeError("mock provider failure")
            res_err = reflect_on_generation(
                client_err,
                1,
                summaries,
                registry=registry,
                run_id="day3-test",
                run_dir=run_dir / "inf_err",
                valid_dev_task_ids=["CUDA/185", "CUDA/207"],
            )
            self.assertEqual(res_err.status, "inference_error")
            self.assertEqual(res_err.error_type, "RuntimeError")


class ValidationTests(unittest.TestCase):
    def test_measure_noise_pct_returns_none_for_fewer_than_two_samples(self):
        self.assertIsNone(measure_noise_pct([]))
        self.assertIsNone(measure_noise_pct([10.5]))
        noise = measure_noise_pct([10.0, 10.2, 9.8])
        self.assertIsNotNone(noise)
        self.assertGreater(noise, 0.0)

    def test_evaluate_transfer_rejection_rules(self):
        base_ok = _task_result("correct", median_ms=10.0, noise_pct=1.0)
        cand_fast = _task_result("correct", median_ms=8.5, noise_pct=1.0)

        cases = [
            ("origin_incorrect", base_ok, cand_fast, {"origin_correct": False}),
            ("self_target", base_ok, cand_fast, {"target_task_id": "CUDA/185"}),
            ("unmatched_budget", base_ok, cand_fast, {"matched_budget": False}),
            ("audit_incorrect", base_ok, cand_fast, {"audit_status": "incorrect"}),
            ("correctness_regression", base_ok, _task_result("incorrect"), {}),
            ("gain_below_5pct", base_ok, _task_result("correct", median_ms=9.6, noise_pct=1.0), {}),
            ("gain_below_noise", base_ok, _task_result("correct", median_ms=9.2, noise_pct=10.0), {}),
            ("missing_noise", _task_result("correct", median_ms=10.0, noise_pct=None), _task_result("correct", median_ms=8.0, noise_pct=None), {}),
        ]
        for label, b_res, c_res, overrides in cases:
            with self.subTest(label=label):
                params = {
                    "origin_task_id": "CUDA/185",
                    "target_task_id": "CUDA/207",
                    "origin_correct": True,
                    "matched_budget": True,
                    "audit_status": "correct",
                }
                params.update(overrides)
                decision = evaluate_transfer(b_res, c_res, **params)
                self.assertFalse(decision.promoted)

    def test_evaluate_transfer_promotion_rules(self):
        # Case 1: resolves previously unsolved failure with passing audit and matched budget.
        solved = evaluate_transfer(
            _task_result("compile_error", median_ms=None, noise_pct=None),
            _task_result("correct", median_ms=10.0, noise_pct=1.5),
            origin_task_id="CUDA/185",
            target_task_id="CUDA/207",
            origin_correct=True,
            matched_budget=True,
            audit_status="correct",
        )
        self.assertTrue(solved.promoted)
        self.assertEqual(solved.reason, "resolved_failure")

        # Case 2: gain > max(5%, noise) with zero regressions and passing audit.
        faster = evaluate_transfer(
            _task_result("correct", median_ms=10.0, noise_pct=4.0),
            _task_result("correct", median_ms=8.5, noise_pct=4.0),
            origin_task_id="CUDA/185",
            target_task_id="CUDA/207",
            origin_correct=True,
            matched_budget=True,
            audit_status="correct",
        )
        self.assertTrue(faster.promoted)
        self.assertEqual(faster.reason, "verified_speedup")

    def test_select_transfer_target_excludes_origin_and_caps_proposals(self):
        dev_tasks = [
            {"task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing"]},
            {"task_id": "CUDA/207", "family": "memory_layout", "tags": ["coalescing"]},
            {"task_id": "CUDA/115", "family": "reductions", "tags": ["scan"]},
        ]
        target = select_transfer_target(
            {"origin_task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing"]},
            dev_tasks,
            leaderboard_tasks={"CUDA/207": {"solved": False}},
        )
        self.assertEqual(target, "CUDA/207")

        selected, deferred = rank_and_cap_proposals(
            [
                _sample_proposal(title="NoEvidence", evidence_claims=[], failure_conditions=[]),
                _sample_proposal(title="WithEvidenceA", evidence_claims=["+10%"], failure_conditions=["unaligned"]),
                _sample_proposal(title="WithEvidenceB", evidence_claims=["+8%"], failure_conditions=["small N"]),
            ],
            max_count=2,
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(deferred), 1)
        self.assertEqual(deferred[0]["title"], "NoEvidence")


class RunnerTests(unittest.TestCase):
    def test_budget_enforcement_raises_budget_exceeded_error(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "recursor.sqlite"
            with Store(db_path) as store:
                store.create_run("day3", {"kind": "test"})
                store.reserve_gpu("day3", "b1", DAY3_GPU_LIMIT_SECONDS - 10, limit_seconds=GLOBAL_GPU_LIMIT_SECONDS)
                with self.assertRaises(BudgetExceededError):
                    check_budget_available(store, "day3", 60.0)

                store.create_run("other", {"kind": "test"})
                store.reserve_gpu("other", "b2", GLOBAL_GPU_LIMIT_SECONDS - DAY3_GPU_LIMIT_SECONDS, limit_seconds=GLOBAL_GPU_LIMIT_SECONDS)
                with self.assertRaises(BudgetExceededError):
                    check_budget_available(store, "other", 60.0)

    def test_prepare_evolution_batches_groups_same_task_together(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            db_path = Path(tmp) / "recursor.sqlite"
            cases = [
                {"case_id": "c1", "task_id": "CUDA/185", "source": "", "test_files": [], "build_command": "true", "test_command": "true", "benchmark_command": None, "timeout_seconds": 30},
                {"case_id": "c2", "task_id": "CUDA/134", "source": "", "test_files": [], "build_command": "true", "test_command": "true", "benchmark_command": None, "timeout_seconds": 30},
                {"case_id": "c3", "task_id": "CUDA/185", "source": "", "test_files": [], "build_command": "true", "test_command": "true", "benchmark_command": None, "timeout_seconds": 30},
                {"case_id": "c4", "task_id": "CUDA/134", "source": "", "test_files": [], "build_command": "true", "test_command": "true", "benchmark_command": None, "timeout_seconds": 30},
            ]
            with Store(db_path) as store:
                store.create_run("day3", {"kind": "test"})
                jobs = prepare_evolution_batches(
                    run_dir,
                    "day3",
                    "gen1",
                    cases,
                    "testowner",
                    store,
                    batch_size_tasks=1,
                    reserved_seconds=300,
                )
            self.assertEqual(len(jobs), 2)
            for job in jobs:
                batch_data = json.loads((Path(job["work_dir"]) / "batch.json").read_text(encoding="utf-8"))
                task_ids = {c["task_id"] for c in batch_data["cases"]}
                self.assertEqual(len(task_ids), 1)

    def test_poll_evolution_batch_settles_actual_elapsed_capped_at_reserved(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            db_path = Path(tmp) / "recursor.sqlite"
            cases = [
                {"case_id": "c1", "task_id": "CUDA/185", "candidate_source": "int x;", "test_files": [], "build_command": "true", "test_command": "true", "benchmark_command": None, "timeout_seconds": 30},
            ]
            with Store(db_path) as store:
                store.create_run("day3", {"kind": "test"})
                jobs = prepare_evolution_batches(
                    run_dir,
                    "day3",
                    "gen1",
                    cases,
                    "testowner",
                    store,
                    batch_size_tasks=1,
                    reserved_seconds=300,
                )
                job = jobs[0]
                batch = json.loads((Path(job["work_dir"]) / "batch.json").read_text(encoding="utf-8"))
                out_dir = Path(job["work_dir"]) / "output"
                out_dir.mkdir(parents=True, exist_ok=True)
                import hashlib
                src_sha = hashlib.sha256(b"int x;").hexdigest()
                fake_result = {
                    "batch_id": batch["batch_id"],
                    "environment": {"gpu_name": "Tesla T4"},
                    "elapsed_seconds": 42.5,
                    "results": [
                        {
                            "case_id": "c1",
                            "task_id": "CUDA/185",
                            "status": "correct",
                            "source_sha256": src_sha,
                            "median_ms": 1.2,
                            "elapsed_seconds": 4.0,
                        }
                    ],
                }
                (out_dir / "result.json").write_text(json.dumps(fake_result), encoding="utf-8")

                def fake_run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
                    return subprocess.CompletedProcess(args, 0, stdout=f"{job['kernel_id']} has status \"complete\"", stderr="")

                with patch("recursor.evolution.runner.verify_batch_result", return_value=fake_result):
                    state = poll_evolution_batch(job, store, settle_actual=True, run_cmd=fake_run_cmd)

                self.assertEqual(state["status"], "complete")
                self.assertTrue(state["recorded"])
                self.assertEqual(state["settled_seconds"], 42.5)
                res_row = next(r for r in store.gpu_reservations() if r["batch_id"] == job["batch_id"])
                self.assertEqual(res_row["status"], "settled")
                self.assertLessEqual(res_row["actual_seconds"], 300.0)

    def test_build_audit_batch_from_result_for_cuda_115_and_absent(self):
        non_audit_batch = {"batch_id": "b0", "cases": [{"case_id": "c-185", "task_id": "CUDA/185", "test_files": []}]}
        non_audit_result = {"batch_id": "b0", "results": [{"task_id": "CUDA/185", "case_id": "c-185", "status": "correct"}]}
        with patch("recursor.evolution.runner.verify_batch_result", return_value=non_audit_result):
            self.assertIsNone(build_audit_batch_from_result(non_audit_batch, non_audit_result, batch_id="audit-0"))

        test_main = (
            "int NUM_ELEMENTS = singlePassCoverage * 2;\n"
            "const int numTests = 7;\n"
            "CUDA_CHECK(cudaLaunchKernel((void*)k_separateOddEven, gridDim, blockDim, args, 0, stream));\n"
        )
        batch_115 = {
            "batch_id": "b1",
            "cases": [
                {
                    "case_id": "reference-115",
                    "task_id": "CUDA/115",
                    "test_files": [{"path": "test/test_main.cu", "content": test_main}],
                },
                {
                    "case_id": "c-115",
                    "task_id": "CUDA/115",
                    "test_files": [{"path": "test/test_main.cu", "content": test_main}],
                },
            ],
        }
        result_115 = {
            "batch_id": "b1",
            "results": [
                {"task_id": "CUDA/115", "case_id": "reference-115", "status": "correct"},
                {"task_id": "CUDA/115", "case_id": "c-115", "status": "correct"},
            ],
        }
        with patch("recursor.evolution.runner.verify_batch_result", return_value=result_115):
            audit_batch = build_audit_batch_from_result(batch_115, result_115, batch_id="audit-115")
        self.assertIsNotNone(audit_batch)
        serialized = json.dumps(audit_batch)
        self.assertIn("67108864", serialized)
        self.assertIn("cudaMemsetAsync", serialized)

        audit_result = {
            "batch_id": "audit-115",
            "results": [
                {"task_id": "CUDA/115", "case_id": "audit-reference-115", "status": "correct"},
                {"task_id": "CUDA/115", "case_id": "audit-c-115", "status": "incorrect"},
            ],
        }
        with patch("recursor.evolution.runner.verify_batch_result", return_value=audit_result):
            mapped = audit_result_map(audit_batch, audit_result)
        self.assertEqual(mapped["c-115"], "incorrect")


class ReportingTests(unittest.TestCase):
    def test_empty_run_dir_builds_and_renders_cleanly(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "empty_run"
            run_dir.mkdir()
            output_path = Path(tmp) / "artifacts" / "day3-report.html"
            summary = build_day3_summary(run_dir, root=Path(tmp))
            self.assertIsInstance(summary, dict)
            rendered = render_day3_report(summary, output_path)
            html_text = Path(rendered["report_path"]).read_text(encoding="utf-8")
            self.assertIn("no generation data recorded yet", html_text.lower())
            self.assertIn("no skill dna nodes recorded yet", html_text.lower())

            written = write_day3_report(run_dir, output_path, root=Path(tmp))
            self.assertTrue(Path(written["report_path"]).exists())
            self.assertTrue((run_dir / "summary.json").exists())
            self.assertTrue((run_dir / "skill-dna.json").exists())

    def test_report_escapes_xss_includes_svg_and_diff_and_no_secrets(self):
        with TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "day3-report.html"
            xss = '<script>alert("xss")</script>'
            secret = "sk-secret-do-not-leak-99999"
            summary = {
                "schema_version": 1,
                "generated_at": "2026-12-20T00:00:00+00:00",
                "run_dir": tmp,
                "generations": [
                    {
                        "generation": 1,
                        "status": "completed",
                        "solved_tasks": 1,
                        "observations": [f"Obs {xss}"],
                        "hypotheses": [f"Hyp {xss}"],
                    }
                ],
                "baseline_gen0": None,
                "skill_dna": {
                    "nodes": [{"skill_id": "s1", "title": f"Title {xss}", "status": "validated"}],
                    "edges": [],
                    "counts": {"by_status": {"validated": 1, "rejected": 0, "experimental": 0, "proposed": 0}},
                    "diffs": {"s1": f"-old\n+new {xss}"},
                },
                "traces": [
                    {
                        "generation": 1,
                        "skill_id": "s1",
                        "skill_name": f"Title {xss}",
                        "origin_task": "CUDA/185",
                        "transfer_task": "CUDA/207",
                        "decision": "validated",
                        "reason": f"Reason {xss}",
                        "api_key": secret,
                    }
                ],
                "budget": {},
                "prompt": f"RAW_PROMPT_SHOULD_NOT_APPEAR {secret}",
            }
            with patch.dict("os.environ", {"BACKBOARD_API_KEY": secret}):
                rendered = render_day3_report(summary, output_path)
            html_text = Path(rendered["report_path"]).read_text(encoding="utf-8")
            self.assertNotIn("<script>alert", html_text)
            self.assertIn("&lt;script&gt;", html_text)
            self.assertNotIn(secret, html_text)
            self.assertNotIn("RAW_PROMPT_SHOULD_NOT_APPEAR", html_text)
            self.assertIn("<svg", html_text.lower())
            self.assertIn("diff", html_text.lower())


class EndToEndOfflineAndCLITests(unittest.TestCase):
    def test_orchestrator_snapshot_report_and_skills_cli_dispatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            day3_dir = runs_dir / "day3"
            gen_dir = day3_dir / "gen-1"
            skills_dir = day3_dir / "skills"
            db_path = runs_dir / "recursor.sqlite"
            registry = SkillRegistry(skills_dir)

            # Seed one validated skill for retrieval & CLI inspection.
            seeded = Skill(
                skill_id="gen0-coalesced-load",
                title="Coalesced Load",
                status="validated",
                family="memory_layout",
                tags=("coalescing",),
                origin_task_id="CUDA/207",
                origin_generation=0,
                recommended_strategies=("memory", "direct", "parallel"),
                body="Use coalesced loads for contiguous threads.",
            )
            registry.save(seeded)

            dev_tasks = [{"task_id": "CUDA/185", "family": "memory_layout", "tags": ["coalescing"]}]
            fake_client = MagicMock()
            fake_client.provider = PINNED_PROVIDER
            fake_client.model = PINNED_MODEL
            fake_client.generate.return_value = {
                "source": "__global__ void k(float* x) { x[0] = 1.0f; }\n",
                "provider": PINNED_PROVIDER,
                "model": PINNED_MODEL,
                "usage": {"input_tokens": 5, "output_tokens": 5},
                "elapsed_seconds": 0.1,
            }

            with Store(db_path) as store:
                store.create_run("day3-e2e", {"kind": "test"})
                with patch(
                    "recursor.evolution.prompts.benchmarks.prompt_for",
                    return_value="Optimize CUDA/185.",
                ):
                    attempts = generate_generation_candidates(
                        root,
                        day3_dir,
                        gen_dir,
                        1,
                        dev_tasks,
                        fake_client,
                        registry,
                        store,
                        run_id="day3-e2e",
                        max_workers=1,
                    )

            self.assertEqual(len(attempts), 3)
            self.assertTrue(all(a["status"] == "generated" for a in attempts))
            self.assertTrue(all("prompt" not in a for a in attempts))

            summaries = summarize_generation_tasks(
                dev_tasks,
                [
                    {
                        "results": [
                            {"case_id": "reference-185", "task_id": "CUDA/185", "status": "correct", "median_ms": 10.0},
                            {"case_id": attempts[0]["case_id"], "task_id": "CUDA/185", "status": "correct", "median_ms": 8.0},
                        ]
                    }
                ],
            )
            self.assertEqual(len(summaries), 1)
            self.assertTrue(summaries[0]["solved"])
            self.assertEqual(summaries[0]["speedup_vs_ref"], 1.25)

            snap = build_snapshot(
                generation=1,
                run_id="day3-e2e",
                config={"model": PINNED_MODEL},
                skill_registry_hashes=registry.hashes(),
                validated_skill_ids=[seeded.skill_id],
                metrics={"solved_tasks": 1},
                tasks_summary=summaries,
            )
            snap_path = gen_dir / "snapshot.json"
            write_snapshot(snap_path, snap)
            self.assertEqual(verify_snapshot(snap_path).snapshot_sha256, snap.snapshot_sha256)

            report_path = root / "artifacts" / "day3-report.html"
            report_result = write_day3_report(day3_dir, report_path, registry=registry, root=root)
            self.assertTrue(Path(report_result["report_path"]).is_file())

            # Exercise recursor skills list|show|dna CLI dispatch end-to-end.
            common_args = ["--root", str(root), "--runs-dir", str(runs_dir), "--skills-dir", str(skills_dir)]
            for argv, check in (
                (["skills", "list", *common_args], lambda data: self.assertEqual(data["count"], 1)),
                (["skills", "show", seeded.skill_id, *common_args], lambda data: self.assertTrue(data["markdown_path"].endswith(f"{seeded.skill_id}.md"))),
                (["skills", "dna", *common_args], lambda data: self.assertEqual(data["counts"]["total"], 1)),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0)
                check(json.loads(buf.getvalue()))


class CLIEvolutionParserTests(unittest.TestCase):
    def test_cli_parser_accepts_evolve_and_skills_commands(self):
        parser = cli._build_parser()

        args_evolve = parser.parse_args(["evolve", "--generations", "1,2", "--once"])
        self.assertEqual(args_evolve.group, "evolve")
        self.assertEqual(args_evolve.generations, "1,2")
        self.assertTrue(args_evolve.once)

        args_list = parser.parse_args(["skills", "list"])
        self.assertEqual(args_list.group, "skills")
        self.assertEqual(args_list.skills_cmd, "list")

        args_show = parser.parse_args(["skills", "show", "skill-1"])
        self.assertEqual(args_show.group, "skills")
        self.assertEqual(args_show.skills_cmd, "show")
        self.assertEqual(args_show.skill_id, "skill-1")

        args_dna = parser.parse_args(["skills", "dna"])
        self.assertEqual(args_dna.group, "skills")
        self.assertEqual(args_dna.skills_cmd, "dna")

    def test_cli_parser_accepts_no_sync_billing_and_shows_12600_budget_default(self):
        parser = cli._build_parser()
        args = parser.parse_args(["evolve", "--no-sync-billing"])
        self.assertTrue(args.no_sync_billing)
        self.assertEqual(args.budget_limit, 12600.0)

        help_buf = io.StringIO()
        with redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as exc:
                parser.parse_args(["evolve", "--help"])
        self.assertEqual(exc.exception.code, 0)
        help_text = help_buf.getvalue()
        self.assertIn("12600", help_text)
        self.assertIn("3.5h", help_text)


class Day3RegressionTests(unittest.TestCase):
    def test_load_gen0_baseline_extracts_workload_audit_and_all_candidates(self):
        with TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            lb_path = runs_dir / "day2" / "leaderboard.json"
            lb_path.parent.mkdir(parents=True, exist_ok=True)
            leaderboard = {
                "candidates": [
                    {
                        "case_id": "candidate-185-direct",
                        "task_id": "CUDA/185",
                        "strategy": "direct",
                        "gpu_status": "correct",
                        "timing": {"median_ms": 10.0, "samples_ms": [9.9, 10.0, 10.1]},
                    },
                    {
                        "case_id": "candidate-185-memory",
                        "task_id": "CUDA/185",
                        "strategy": "memory",
                        "gpu_status": "correct",
                        "timing": {"median_ms": 8.0, "samples_ms": [7.9, 8.0, 8.1]},
                    },
                    {
                        "case_id": "candidate-185-parallel",
                        "task_id": "CUDA/185",
                        "strategy": "parallel",
                        "gpu_status": "correct",
                        "timing": {"median_ms": 9.0, "samples_ms": [8.9, 9.0, 9.1]},
                    },
                    {
                        "case_id": "candidate-115-direct",
                        "task_id": "CUDA/115",
                        "strategy": "direct",
                        "gpu_status": "correct",
                        "source_sha256": "abc123",
                        "timing": {"median_ms": 5.0, "samples_ms": [4.9, 5.0, 5.1]},
                    },
                ],
                "tasks": [
                    {
                        "task_id": "CUDA/185",
                        "valid_count": 3,
                        "best_candidate": {"timing": {"median_ms": 8.0}},
                        "reference": {"timing": {"median_ms": 12.0}},
                    },
                    {
                        "task_id": "CUDA/115",
                        "valid_count": 1,
                        "best_candidate": {"timing": {"median_ms": 5.0}},
                        "reference": {"timing": {"median_ms": 10.0}},
                    },
                ],
                "workload_audit": {
                    "batch_id": "audit-115",
                    "elements": 67108864,
                    "candidates": {
                        "candidate-115-direct": {
                            "status": "incorrect",
                            "test_exit_code": -6,
                            "source_sha256": "abc123",
                        }
                    },
                },
            }
            lb_path.write_text(json.dumps(leaderboard), encoding="utf-8")

            candidates, tasks_map, audit_map = _load_gen0_baseline(runs_dir)

            self.assertEqual(len(candidates), 4)
            self.assertEqual(audit_map.get("candidate-115-direct"), "incorrect")
            self.assertEqual(len(tasks_map["CUDA/185"]["candidates"]), 3)
            self.assertEqual(
                sum(1 for c in tasks_map["CUDA/185"]["candidates"] if c.get("status") == "correct"),
                3,
            )
            self.assertEqual(len(tasks_map["CUDA/115"]["candidates"]), 1)
            self.assertEqual(
                tasks_map["CUDA/115"]["candidates"][0].get("audit_status"),
                "incorrect",
            )

    def test_multi_candidate_regression_rejected_by_evaluate_transfer(self):
        baseline_task = {
            "task_id": "CUDA/185",
            "solved": True,
            "candidates": [
                {"case_id": "g0-185-direct", "task_id": "CUDA/185", "strategy": "direct", "status": "correct", "median_ms": 10.0, "noise_pct": 1.0},
                {"case_id": "g0-185-memory", "task_id": "CUDA/185", "strategy": "memory", "status": "correct", "median_ms": 8.0, "noise_pct": 1.0},
                {"case_id": "g0-185-parallel", "task_id": "CUDA/185", "strategy": "parallel", "status": "correct", "median_ms": 9.0, "noise_pct": 1.0},
            ],
        }
        val_raw_results = [
            {"case_id": "val-185-direct", "task_id": "CUDA/185", "strategy": "direct", "status": "correct", "median_ms": 5.0, "noise_pct": 1.0},
            {"case_id": "val-185-memory", "task_id": "CUDA/185", "strategy": "memory", "status": "incorrect"},
            {"case_id": "val-185-parallel", "task_id": "CUDA/185", "strategy": "parallel", "status": "compile_error"},
        ]

        decision = evaluate_transfer(
            _summary_to_eval_task_result(baseline_task, task_id="CUDA/185"),
            _summary_to_eval_task_result(None, raw_results=val_raw_results, task_id="CUDA/185"),
            origin_task_id="CUDA/207",
            target_task_id="CUDA/185",
            origin_correct=True,
            matched_budget=True,
        )

        self.assertFalse(decision.promoted)
        self.assertEqual(decision.reason, "correctness_regression")
        self.assertEqual(decision.baseline_correct_count, 3)
        self.assertEqual(decision.candidate_correct_count, 1)

    def test_is_origin_verified_correct_requires_verified_audit_clean_origin(self):
        missing_case_skill = Skill(
            skill_id="s-missing-case",
            title="Missing Case",
            origin_task_id="CUDA/185",
            origin_case_id="gen1-185-nonexistent",
            origin_generation=1,
            body="Missing origin case id.",
        )
        self.assertFalse(
            _is_origin_verified_correct(
                missing_case_skill,
                current_raw_results=[{"case_id": "gen1-185-direct", "task_id": "CUDA/185", "status": "correct"}],
                baseline_candidates=[],
                audit_map={},
                baseline_audit={},
            )
        )

        disq_skill = Skill(
            skill_id="s-disq-origin",
            title="Disqualified Origin",
            origin_task_id="CUDA/115",
            origin_case_id="gen1-115-direct",
            origin_generation=1,
            body="Audit-disqualified origin.",
        )
        self.assertFalse(
            _is_origin_verified_correct(
                disq_skill,
                current_raw_results=[{"case_id": "gen1-115-direct", "task_id": "CUDA/115", "status": "correct"}],
                baseline_candidates=[],
                audit_map={"gen1-115-direct": "incorrect"},
                baseline_audit={},
            )
        )

        valid_skill = Skill(
            skill_id="s-valid-origin",
            title="Valid Origin",
            origin_task_id="CUDA/185",
            origin_case_id="gen1-185-memory",
            origin_generation=1,
            body="Audit-clean verified origin.",
        )
        self.assertTrue(
            _is_origin_verified_correct(
                valid_skill,
                current_raw_results=[{"case_id": "gen1-185-memory", "task_id": "CUDA/185", "status": "correct"}],
                baseline_candidates=[],
                audit_map={"gen1-185-memory": "correct"},
                baseline_audit={},
            )
        )

    def test_register_proposals_populates_source_and_report_renders_unified_diff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "day3"
            skills_dir = run_dir / "skills"
            registry = SkillRegistry(skills_dir)

            origin_src = "__global__ void k(float* x) { x[threadIdx.x] = 1.0f; }\n"
            after_src = "__global__ void k(float* x) { float4 v = make_float4(1.0f,1.0f,1.0f,1.0f); ((float4*)x)[threadIdx.x] = v; }\n"
            expected_sha = hashlib.sha256(origin_src.encode("utf-8")).hexdigest()

            proposal = SimpleNamespace(
                title="Vectorized Float4 Store",
                summary="Replace scalar stores with aligned float4 writes.",
                origin_task_id="CUDA/185",
                origin_case_id="gen1-185-memory",
                origin_generation=1,
                target_transfer_task_id="CUDA/207",
                parent_id=None,
                family="memory_layout",
                tags=("vectorized", "coalescing"),
                recommended_strategies=("memory",),
                failure_conditions=("unaligned pointers",),
                hypotheses=("Fewer global memory store transactions.",),
                evidence_claims=("15% speedup on CUDA/185",),
                body="Use float4 stores when pointer alignment allows.",
                mutation_type="code",
            )
            outcome = SimpleNamespace(proposals=(proposal,))

            registered = _register_proposals(
                registry,
                outcome,
                source_by_case={"gen1-185-memory": origin_src},
            )
            self.assertEqual(len(registered), 1)
            skill = registered[0]
            self.assertEqual(skill.summary, proposal.summary)
            self.assertEqual(skill.origin_source, origin_src)
            self.assertEqual(skill.origin_source_sha256, expected_sha)
            self.assertEqual(len(skill.content_sha256), 64)

            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "candidate_sources.json").write_text(
                json.dumps({skill.skill_id: after_src}),
                encoding="utf-8",
            )

            summary = build_day3_summary(run_dir, registry=registry, root=root)
            diffs = summary["skill_dna"]["diffs"]
            self.assertEqual(len(diffs), 1)
            diff_text = next(iter(diffs.values()))
            self.assertIn("@@", diff_text)
            self.assertIn("float4", diff_text)

            report_path = root / "artifacts" / "day3-report.html"
            rendered = render_day3_report(summary, report_path)
            html_text = Path(rendered["report_path"]).read_text(encoding="utf-8")
            self.assertIn("float4", html_text)
            self.assertIn("@@", html_text)

    def test_incumbents_persistence_keeps_faster_verified_winner(self):
        with TemporaryDirectory() as tmp:
            day3_dir = Path(tmp) / "day3"
            day3_dir.mkdir(parents=True, exist_ok=True)

            gen0 = [
                {
                    "case_id": "g0-185-memory",
                    "task_id": "CUDA/185",
                    "strategy": "memory",
                    "status": "correct",
                    "median_ms": 8.0,
                    "source_sha256": "sha0",
                }
            ]
            seeded = _seed_incumbents_from_baseline(day3_dir, gen0, {})
            self.assertEqual(seeded["CUDA/185"]["case_id"], "g0-185-memory")
            self.assertEqual(seeded["CUDA/185"]["median_ms"], 8.0)

            # Slower candidate must NOT overwrite faster incumbent.
            slower_summaries = [
                {
                    "task_id": "CUDA/185",
                    "solved": True,
                    "candidates": [
                        {"case_id": "g1-185-slow", "status": "correct", "strategy": "direct", "median_ms": 10.0, "source_sha256": "sha1"},
                    ],
                }
            ]
            after_slow, improved, retained = _update_incumbents(day3_dir, slower_summaries, {}, generation=1)
            self.assertEqual(improved, 0)
            self.assertEqual(retained, 1)
            self.assertEqual(after_slow["CUDA/185"]["case_id"], "g0-185-memory")

            # Faster but failed or audit-disqualified candidates must NOT overwrite incumbent.
            bad_summaries = [
                {
                    "task_id": "CUDA/185",
                    "solved": True,
                    "candidates": [
                        {"case_id": "g2-185-fail", "status": "incorrect", "strategy": "direct", "median_ms": 2.0, "source_sha256": "sha2"},
                        {"case_id": "g2-185-disq", "status": "correct", "strategy": "parallel", "median_ms": 3.0, "source_sha256": "sha3"},
                    ],
                }
            ]
            after_bad, improved, retained = _update_incumbents(
                day3_dir,
                bad_summaries,
                {"g2-185-disq": "incorrect"},
                generation=2,
            )
            self.assertEqual(improved, 0)
            self.assertEqual(retained, 1)
            self.assertEqual(after_bad["CUDA/185"]["case_id"], "g0-185-memory")

            # Strictly faster verified audit-clean candidate updates and persists.
            faster_summaries = [
                {
                    "task_id": "CUDA/185",
                    "solved": True,
                    "candidates": [
                        {"case_id": "g3-185-fast", "status": "correct", "strategy": "memory", "median_ms": 6.5, "source_sha256": "sha4"},
                    ],
                }
            ]
            after_fast, improved, retained = _update_incumbents(
                day3_dir,
                faster_summaries,
                {"g3-185-fast": "correct"},
                generation=3,
            )
            self.assertEqual(improved, 1)
            self.assertEqual(retained, 0)
            self.assertEqual(after_fast["CUDA/185"]["case_id"], "g3-185-fast")
            persisted = _load_incumbents(day3_dir)
            self.assertEqual(persisted["CUDA/185"]["case_id"], "g3-185-fast")
            self.assertEqual(persisted["CUDA/185"]["median_ms"], 6.5)

    def test_weak_baseline_false_positive_rejected_by_incumbent_anchor(self) -> None:
        from recursor.evolution.validation import evaluate_transfer

        # Exact CUDA/20 scenario: +11.52% vs G2 base (3.3533ms), but -2.69% vs G0 incumbent (2.9262ms).
        baseline = {
            "candidates": [
                {"case_id": "g2-20-d", "status": "correct", "median_ms": 3.3533, "noise_pct": 0.1},
            ]
        }
        candidate = {
            "candidates": [
                {"case_id": "val-20-m", "status": "correct", "median_ms": 3.0069, "noise_pct": 1.0},
            ]
        }
        decision = evaluate_transfer(
            baseline,
            candidate,
            origin_task_id="CUDA/231",
            target_task_id="CUDA/20",
            origin_correct=True,
            incumbent_best_ms=2.9262,
            matched_budget=True,
        )
        self.assertFalse(decision.promoted)
        self.assertEqual(decision.reason, "below_gain_or_noise_threshold")
        self.assertTrue(decision.evidence["anchored_to_incumbent"])
        self.assertAlmostEqual(decision.baseline_best_ms, 2.9262, places=4)
        self.assertLess(decision.gain_pct, 0.0)

    def test_two_times_noise_threshold_enforced(self) -> None:
        from recursor.evolution.validation import evaluate_transfer

        baseline = {
            "candidates": [
                {"case_id": "b1", "status": "correct", "median_ms": 1.0, "noise_pct": 5.0},
            ]
        }
        # +8% gain is > 5% and > 1x noise, but BELOW 2x noise (10%) -> reject.
        cand_8pct = {
            "candidates": [
                {"case_id": "c1", "status": "correct", "median_ms": 1.0 / 1.08, "noise_pct": 1.0},
            ]
        }
        d_reject = evaluate_transfer(
            baseline, cand_8pct, origin_task_id="CUDA/189", target_task_id="CUDA/90"
        )
        self.assertFalse(d_reject.promoted)
        self.assertAlmostEqual(d_reject.required_gain_pct, 10.0, places=3)

        # +11% gain exceeds 2x noise (10%) -> promote.
        cand_11pct = {
            "candidates": [
                {"case_id": "c2", "status": "correct", "median_ms": 1.0 / 1.11, "noise_pct": 1.0},
            ]
        }
        d_promote = evaluate_transfer(
            baseline, cand_11pct, origin_task_id="CUDA/189", target_task_id="CUDA/90"
        )
        self.assertTrue(d_promote.promoted)
        self.assertEqual(d_promote.reason, "verified_speedup")

    def test_select_transfer_targets_returns_two_distinct_non_origin_tasks(self) -> None:
        from recursor.evolution.validation import select_transfer_targets

        dev_tasks = [
            {"task_id": "CUDA/189", "family": "reductions", "tags": ["scan", "warp"]},
            {"task_id": "CUDA/134", "family": "reductions", "tags": ["reduction", "warp"]},
            {"task_id": "CUDA/90", "family": "reductions", "tags": ["dot", "reduction"]},
            {"task_id": "CUDA/20", "family": "stencils", "tags": ["stencil"]},
        ]
        proposal = {
            "origin_task_id": "CUDA/189",
            "family": "reductions",
            "tags": ["warp", "reduction"],
            "target_transfer_task_id": "CUDA/90",
        }
        targets = select_transfer_targets(proposal, dev_tasks, count=2)
        self.assertEqual(len(targets), 2)
        self.assertEqual(len(set(targets)), 2)
        self.assertNotIn("CUDA/189", targets)
        self.assertEqual(targets[0], "CUDA/90")
        self.assertEqual(targets[1], "CUDA/134")

    def test_incumbent_anchored_prompt_and_forced_instruction_mutation_directive(self) -> None:
        from recursor.evolution.prompts import compose_generation_prompt, compose_reflection_prompt

        gen = compose_generation_prompt(
            "CUDA/185",
            "memory",
            base_prompt="Implement CUDA kernel.",
            incumbent_summary={
                "generation": 1,
                "strategy": "parallel",
                "median_ms": 8.6643,
                "best_verified_ms": 8.1000,
            },
        )
        self.assertIn("Verified incumbent anchor", gen["prompt"])
        self.assertIn("8.6643", gen["prompt"])
        self.assertIn("8.1000", gen["prompt"])

        refl = compose_reflection_prompt(
            3,
            [{"task_id": "CUDA/185", "solved": False, "failure_excerpts": ["invalid argument"]}],
            valid_dev_task_ids=["CUDA/185", "CUDA/207"],
            max_proposals=2,
        )
        self.assertIn('mutation_type: "instruction"', refl["prompt"])
        self.assertIn("REQUIRED:", refl["prompt"])

    def test_best_verified_ms_preserves_main_gen_median_and_lowers_floor(self) -> None:
        from recursor.evolution.orchestrator import (
            _incumbent_floor_ms,
            _load_incumbents,
            _update_best_verified_ms,
        )

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            day3_dir = Path(tmp) / "day3"
            day3_dir.mkdir(parents=True)
            (day3_dir / "incumbents.json").write_text(
                json.dumps(
                    {
                        "CUDA/90": {
                            "task_id": "CUDA/90",
                            "case_id": "candidate-90-parallel",
                            "strategy": "parallel",
                            "generation": 0,
                            "median_ms": 0.1940,
                        }
                    }
                ),
                encoding="utf-8",
            )
            _update_best_verified_ms(
                day3_dir,
                "CUDA/90",
                median_ms=0.1531,
                case_id="val-gen2-90-parallel",
                source_sha256="abc123",
                generation=2,
            )
            inc = _load_incumbents(day3_dir)["CUDA/90"]
            # Main-gen columns untouched!
            self.assertEqual(inc["generation"], 0)
            self.assertEqual(inc["median_ms"], 0.1940)
            self.assertEqual(inc["best_verified_ms"], 0.1531)
            self.assertEqual(_incumbent_floor_ms(inc), 0.1531)

            # Slower transfer run does not overwrite best_verified_ms.
            _update_best_verified_ms(
                day3_dir,
                "CUDA/90",
                median_ms=0.2200,
                case_id="val-gen3-slower",
                generation=3,
            )
            self.assertEqual(_load_incumbents(day3_dir)["CUDA/90"]["best_verified_ms"], 0.1531)

    def test_ptxas_telemetry_and_parallel_parent_source(self) -> None:
        from recursor.evolution.orchestrator import _normalize_candidate_row
        from recursor.evolution.prompts import compose_reflection_prompt

        row = _normalize_candidate_row(
            {
                "case_id": "gen4-90-parallel",
                "task_id": "CUDA/90",
                "status": "correct",
                "compile_log": (
                    "ptxas info : Used 64 registers, 1024 bytes smem, "
                    "4 bytes spill stores, 8 bytes spill loads"
                ),
            }
        )
        self.assertEqual(
            row["ptxas"],
            {"registers_per_thread": 64, "smem_bytes": 1024, "spill_bytes": 12},
        )

        rp = compose_reflection_prompt(
            4,
            [{"task_id": "CUDA/90", "solved": True, "candidates": [row]}],
            valid_dev_task_ids=["CUDA/90"],
        )
        self.assertIn("registers_per_thread", rp["prompt"])
        self.assertIn("spill_bytes", rp["prompt"])

        captured: dict[str, dict[str, object]] = {}

        class _FakeClient:
            provider = PINNED_PROVIDER
            model = PINNED_MODEL

            def generate(self, prompt: str, **kwargs: object) -> dict[str, object]:
                return {
                    "source": "__global__ void k() {}",
                    "status": "generated",
                    "prompt_sha256": "x",
                    "usage": {"total_tokens": 1},
                }

        def _fake_compose(task_id: str, strategy: str, **kwargs: object) -> dict[str, object]:
            captured[strategy] = dict(kwargs)
            return {"prompt": f"P-{strategy}", "prompt_sha256": f"h-{strategy}"}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            day3_dir = root / "runs" / "day3"
            gen_dir = day3_dir / "gen-4"
            skills_dir = day3_dir / "skills"
            skills_dir.mkdir(parents=True)
            db_path = root / "runs" / "recursor.sqlite"
            from recursor.storage import Store
            from recursor.evolution.skills import SkillRegistry

            with Store(db_path) as store:
                store.create_run("r4", {})
                with patch(
                    "recursor.evolution.orchestrator.compose_generation_prompt",
                    side_effect=_fake_compose,
                ):
                    generate_generation_candidates(
                        root,
                        day3_dir,
                        gen_dir,
                        4,
                        [{"task_id": "CUDA/90", "family": "reductions", "tags": []}],
                        _FakeClient(),
                        SkillRegistry(skills_dir),
                        store,
                        run_id="r4",
                        max_workers=1,
                        incumbents={
                            "CUDA/90": {
                                "task_id": "CUDA/90",
                                "case_id": "gen3-90-parallel",
                                "median_ms": 0.1877,
                                "best_verified_ms": 0.1499,
                                "best_verified_case_id": "val-gen3-90-fast",
                            }
                        },
                        incumbent_sources={
                            "gen3-90-parallel": "// SLOWER_MAIN",
                            "val-gen3-90-fast": "// FASTEST_VERIFIED",
                        },
                    )
        self.assertIsNone(captured["direct"]["parent_source"])
        self.assertIsNone(captured["memory"]["parent_source"])
        self.assertEqual(captured["parallel"]["parent_source"], "// FASTEST_VERIFIED")

    def test_instruction_origin_exempt_multitask_rule_and_best_verified_guard(self) -> None:
        from recursor.evolution.orchestrator import _update_best_verified_ms
        from recursor.evolution.validation import evaluate_multi_task_outcomes, evaluate_transfer

        # 1) instruction mutation is exempt from origin_correct gate
        def _cand(cid: str, med: float, status: str = "correct") -> dict[str, object]:
            return {
                "case_id": cid,
                "status": status,
                "median_ms": med,
                "timing_samples_ms": [med] * 30,
            }

        dec_instr = evaluate_transfer(
            {"candidates": [_cand("b1", 1.0), _cand("b2", 1.0), _cand("b3", 1.0)]},
            {"candidates": [_cand("c1", 0.8), _cand("c2", 0.9), _cand("c3", 0.95)]},
            origin_task_id="CUDA/115",
            target_task_id="CUDA/121",
            origin_correct=False,
            mutation_type="instruction",
        )
        self.assertTrue(dec_instr.promoted)
        self.assertEqual(dec_instr.reason, "verified_speedup")

        dec_non_instr = evaluate_transfer(
            {"candidates": [_cand("b1", 1.0), _cand("b2", 1.0), _cand("b3", 1.0)]},
            {"candidates": [_cand("c1", 0.8), _cand("c2", 0.9), _cand("c3", 0.95)]},
            origin_task_id="CUDA/115",
            target_task_id="CUDA/121",
            origin_correct=False,
            mutation_type="refine",
        )
        self.assertFalse(dec_non_instr.promoted)
        self.assertEqual(dec_non_instr.reason, "origin_not_correct")

        # 2) Multi-task rule: 1 win + 1 within 2x noise passes; >2x noise or corr regression fails
        ok, reason = evaluate_multi_task_outcomes(
            [
                {"promoted": False, "reason": "below_gain_or_noise_threshold", "regression_count": 0, "gain_pct": -10.8, "noise_pct": 11.53},
                {"promoted": True, "reason": "verified_speedup", "regression_count": 0, "gain_pct": 25.2, "noise_pct": 1.1},
            ]
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "verified_multi_task_transfer")

        bad_lat, bad_lat_reason = evaluate_multi_task_outcomes(
            [
                {"promoted": False, "reason": "below_gain_or_noise_threshold", "regression_count": 0, "gain_pct": -25.0, "noise_pct": 10.0},
                {"promoted": True, "reason": "verified_speedup", "regression_count": 0, "gain_pct": 25.2, "noise_pct": 1.1},
            ]
        )
        self.assertFalse(bad_lat)
        self.assertEqual(bad_lat_reason, "latency_regression_exceeds_noise")

        bad_corr, bad_corr_reason = evaluate_multi_task_outcomes(
            [
                {"promoted": False, "reason": "correctness_regression", "regression_count": 1, "gain_pct": None, "noise_pct": 1.0},
                {"promoted": True, "reason": "verified_speedup", "regression_count": 0, "gain_pct": 25.2, "noise_pct": 1.1},
            ]
        )
        self.assertFalse(bad_corr)
        self.assertEqual(bad_corr_reason, "correctness_regression")

        # 3) _update_best_verified_ms ignores transfer runs slower than main-gen median_ms
        with TemporaryDirectory() as tmp:
            d3 = Path(tmp) / "day3"
            d3.mkdir(parents=True)
            (d3 / "incumbents.json").write_text(
                json.dumps({"CUDA/121": {"task_id": "CUDA/121", "median_ms": 3.50, "generation": 1}}),
                encoding="utf-8",
            )
            _update_best_verified_ms(d3, "CUDA/121", median_ms=29.85, case_id="val-slow", generation=3)
            self.assertNotIn("best_verified_ms", _load_incumbents(d3)["CUDA/121"])
            _update_best_verified_ms(d3, "CUDA/121", median_ms=2.80, case_id="val-fast", generation=4)
            self.assertEqual(_load_incumbents(d3)["CUDA/121"]["best_verified_ms"], 2.80)


if __name__ == "__main__":
    unittest.main()
